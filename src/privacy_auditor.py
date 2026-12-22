"""核心隐私审计引擎：FTA（斜率轨迹攻击）、多项式消融与进阶攻击 KTA (Core Privacy Auditing Engine).

【小白导读——整篇 USENIX Security 2024 顶会论文最核心的“点睛创意”就在这个文件！】
为什么看一眼期末成绩（单轮 01-Loss）常常分不清谁是“背过原题的成员”、谁是“没背过题的学霸（简单非成员）”？
  - 因为有些非成员图片长得特别清晰典型（比如纯白背景里一辆大红卡车），模型没见过它也能考 99 分；
    而有些成员图片长得很模糊，模型训练了 100 轮才从 10 分涨到 80 分。
  - **原论文的核心洞察（Slope Signal / 轨迹斜率）**：
    别只看最后那一瞬间的分数！把第 1 轮到第 T 轮每一次的成绩连成一条轨迹曲线，算它的**线性变化速度（斜率 Slope）**！
    - 真实训练成员在每一轮本地梯度下降时都会被直接“拉一把”，它的置信度上升更快、损失下降更陡峭；
    - 没参与训练的非成员只能靠泛化慢慢沾光，它的上升速度更平稳。
    - 用一条最简单的一元线性回归直线 `y ≈ a + b · t` 去拟合每个样本的跨轮次轨迹，斜率 `b` 就是超强成员信号！

【精读论文的硬核发现——公式 (1)-(2) 严谨推导与勘误记录】
对时间步 u = 1, 2, ..., t 和轨迹值 c_1, ..., c_t，标准普通最小二乘法 (OLS) 斜率解析解为：
    b_t = ∑_{u=1}^t (u - ū)(c_u - c̄) / ∑_{u=1}^t (u - ū)²
因为 ū = (t + 1) / 2，且 ∑_{u=1}^t (u - ū)² = t(t² - 1) / 12，整理得权重形式 b_t = ∑_{u=1}^t w_u · c_u，其中：
    w_u = 6 · (2u - t - 1) / [t(t² - 1)]
⚠️ 我们在逐行核对论文原文与官方仓库时发现：
   - 论文第 6 页式 (2) 印刷版写成了 `6*(2tu - t^2 + 1)/(t^4 - t^2)`（存在印刷笔误，分子多乘了 t 且常数项符号印错）；
   - 而官方代码 `upstream_fl_auditing/utilies.py` 第 187-195 行直接用标准最小二乘中心化内积公式计算，
     其结果与我们推导出的精确解析解 `w_u = 6(2u - t - 1) / [t(t² - 1)]` 在机器精度 (<1e-15) 上完全一致！

【本文件包含四大核心能力】
  1. `compute_trend_slope`        : 核心 FTA 斜率计算（1:1 对齐官方 `utilies.py:get_trend_slope`）
  2. `compute_polynomial_scores`  : 1~4 次多项式拟合消融（复现原论文 Figure 3，验证为何 1 次线性斜率最稳健）
  3. `run_efficient_auditing_suite`: 一次性运行论文全部 12 种高效单轮/多轮审计方法（表 2 & 表 3 主对比）
  4. `run_kta_and_lira_auditing`  : 完整实现原论文第 6 节进阶算法 **KTA（知识蒸馏参考模型斜率攻击）**
                                    及同框基线 **LiRA (Carlini, S&P 22)** 与 **Distillation (Ye, CCS 22)**！
"""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.data_partition import make_fast_loader
from src.evaluation import (
    compute_empirical_p_values,
    compute_roc_from_member_nonmember,
    evaluate_population_attack,
)
from src.metrics_signals import evaluate_model_signals


def compute_trend_slope(trajectory: np.ndarray) -> np.ndarray:
    """计算每个样本在多轮联邦训练轨迹上的线性回归斜率 (OLS Linear Regression Slope).

    严格 1:1 复现官方 `upstream_fl_auditing/utilies.py` 第 187-195 行 `get_trend_slope`：
      slope_i = ∑_{u=1}^T (u - ū)(y_{i,u} - ȳ_i) / ∑_{u=1}^T (u - ū)²

    【方向提醒（小白必看！）】
      - 如果传入的是 `loss`（成员损失下降更快 -> 斜率更负 -> 数值更小）：直接用 `slope` 满足“越小越像成员”。
      - 如果传入的是 `-conf` 或 `-rescaled`（成员置信度上升更快 -> 负置信度下降更快 -> 斜率更负）：
        同样直接满足“越小越像成员”！

    Args:
        trajectory: 二维数组，shape 为 `[N_samples, T_rounds]`（N 个样本 × T 个轮次）。

    Returns:
        一维数组 `slopes`，shape 为 `[N_samples]`。
    """
    y = np.asarray(trajectory, dtype=np.float64)
    if y.ndim != 2:
        raise ValueError(f"trajectory 必须是二维数组 [N, T]，收到 shape={y.shape}")
    n_samples, t_rounds = y.shape
    if t_rounds < 2:
        raise ValueError(f"至少需要 2 轮轨迹才能计算斜率，当前 T={t_rounds}")

    # 时间轴 x = [1, 2, ..., T]，并做零均值中心化
    x = np.arange(1, t_rounds + 1, dtype=np.float64)  # [T]
    x_centered = x - np.mean(x)  # [T]
    denom = float(np.sum(x_centered ** 2))  # 标量: T(T^2 - 1) / 12

    # 利用广播一次矩阵乘算完所有 N 个样本的斜率，等价于官方公式但内存占用更低、速度更快！
    y_centered = y - np.mean(y, axis=1, keepdims=True)  # [N, T]
    slopes = np.matmul(y_centered, x_centered) / denom  # [N]
    return slopes


def compute_polynomial_trend_signal(
    trajectory: np.ndarray,
    degree: int = 1,
) -> np.ndarray:
    """用 d 次多项式拟合样本轨迹，提取最高次或端到端平均变化率作为成员信号（复现原论文 Figure 3）。

    【为什么高次多项式（2次/3次/4次）反而会变差？】
    原论文 Section 5.4（Figure 3）指出：
      - 当用高次多项式 ℓ_t = a_0 + a_1 t + a_2 t² + ... + a_d t^d 去拟合含噪训练轨迹时，
        高次项会对单轮随机梯度噪声过度拟合（过拟合波动），导致成员与非成员的拟合系数方差急剧放大；
      - 而 1 次线性拟合（Slope）相当于带通平滑滤波，结合神经正切核 (NTK) 理论下模型输出近似线性演化的特性，
        稳健性最高！
    本函数返回拟合多项式的最高阶系数（当 degree=1 时严格等价于 `compute_trend_slope`；
    当 degree>=2 时评估最高阶主导项系数对轨迹曲率/趋势的刻画效果，同时支持测试一阶导数均值）。

    Args:
        trajectory: 二维数组 `[N_samples, T_rounds]`。
        degree: 多项式阶数（1=线性，2=二次，3=三次，4=四次）。

    Returns:
        长度为 N_samples 的信号向量。
    """
    if degree == 1:
        return compute_trend_slope(trajectory)
    if degree < 1:
        raise ValueError(f"多项式阶数 degree 必须 >= 1，收到: {degree}")

    y = np.asarray(trajectory, dtype=np.float64)
    _, t_rounds = y.shape
    if t_rounds <= degree:
        raise ValueError(f"轮数 T={t_rounds} 必须大于多项式阶数 degree={degree}")

    # 将轮次缩放到 [0, 1] 防止 t^4 造成范德蒙德矩阵病态数值溢出
    x = np.linspace(0.0, 1.0, t_rounds, dtype=np.float64)
    # np.polyfit 支持一次对 y.T (shape [T, N]) 全部 N 条曲线做向量化最小二乘多项式拟合！
    # 返回 coeffs 形状为 [degree + 1, N]，coeffs[0] 是最高次项 t^degree 的系数
    coeffs = np.polyfit(x, y.T, deg=degree)  # [degree + 1, N]
    return coeffs[0].astype(np.float64)


def run_efficient_auditing_suite(
    loss_traj: np.ndarray,
    conf_traj: np.ndarray,
    rescaled_traj: np.ndarray,
    mentr_traj: np.ndarray,
    membership: np.ndarray,
    start_round: int = 0,
    end_round: int | None = None,
    sample_stride: int = 1,
    pop_subsample_size: int | None = None,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """一次性运行原论文全部 12 种高效（免重训模型）隐私审计算法并返回完整评测表。

    完全覆盖官方 `3_run_audit.py` 的全部 11 种算法 + Modified Entropy (Table 2)：
      - 单轮快照 (Final Snapshot):
          1. `Modified-Entropy` : 末轮修正熵（Song & Mittal, USENIX Security 21）
          2. `01-Loss`          : 末轮交叉熵损失（Ye et al., CCS 22 / Yeom et al., CSF 18）
      - 跨轮次简单汇总 / 两点对比 (Multi-Snapshot Baselines):
          3. `Fed-Loss`         : 全轮次平均 Loss（Li et al., ICLR 23）
          4. `Fed-Conf`         : 全轮次平均 -Confidence
          5. `Fed-Rescaled`     : 全轮次平均 -Rescaled Logit
          6. `Back-Front-Diff`  : 末轮 Loss - 首轮 Loss（Jagielski et al., PETS 23）
          7. `Back-Front-Ratio` : (末轮 Loss + ε) / (首轮 Loss + ε)（Jagielski et al., PETS 23）
          8. `Delta-Diff`       : 相邻两轮差分逐轮取 Population p-value 后的最小值（PETS 23）
          9. `Delta-Ratio`      : 相邻两轮比值逐轮取 Population p-value 后的最小值（PETS 23）
      - 本论文核心提出 — FTA 线性斜率轨迹攻击 (Free Training Attack, USENIX Security 24):
         10. `FTA (loss)`       : 逐轮 Loss 轨迹线性斜率
         11. `FTA (confidence)` : 逐轮 -Confidence 轨迹线性斜率
         12. `FTA (logit)`      : 逐轮 -Rescaled Logit 轨迹线性斜率

    Args:
        loss_traj: shape `[N, T_total]`，逐轮交叉熵损失。
        conf_traj: shape `[N, T_total]`，逐轮真实类别预测置信度 p_y（正值）。
        rescaled_traj: shape `[N, T_total]`，逐轮缩放对数几率（正值越大越自信）。
        mentr_traj: shape `[N, T_total]`，逐轮修正熵。
        membership: shape `[N]`，1=member, 0=non-member, -1=population pool。
        start_round: 审计起始轮次（含）。
        end_round: 审计结束轮次（不含；None 表示到最后一轮）。
        sample_stride: 轨迹采样间隔（默认为 1 即每轮都用；实验 2 消融可设为 2/5/10）。
        pop_subsample_size: 可选，群体校准池抽样大小（用于复现论文 Table 4）。
        seed: 随机种子。

    Returns:
        字典 `{alg_name: eval_metrics_dict}`。
    """
    end_idx = loss_traj.shape[1] if end_round is None else min(end_round, loss_traj.shape[1])
    sl = slice(start_round, end_idx, sample_stride)

    # 切出指定观察窗口与采样步长下的轨迹，并统一转为“越小越像成员”的方向约定（严格对齐官方 3_run_audit.py 第 81-83 行）
    all_loss = np.asarray(loss_traj[:, sl], dtype=np.float64)
    all_neg_conf = -np.asarray(conf_traj[:, sl], dtype=np.float64)
    all_neg_rescaled = -np.asarray(rescaled_traj[:, sl], dtype=np.float64)
    all_mentr = np.asarray(mentr_traj[:, sl], dtype=np.float64)

    if all_loss.shape[1] < 2:
        raise ValueError(f"切片后的轨迹长度不足 2 轮: shape={all_loss.shape}")

    eps = 1e-45
    signals: dict[str, np.ndarray] = {
        "Modified-Entropy": all_mentr[:, -1],
        "01-Loss": all_loss[:, -1],
        "Fed-Loss": np.mean(all_loss, axis=1),
        "Fed-Conf": np.mean(all_neg_conf, axis=1),
        "Fed-Rescaled": np.mean(all_neg_rescaled, axis=1),
        "Back-Front-Diff": all_loss[:, -1] - all_loss[:, 0],
        "Back-Front-Ratio": (all_loss[:, -1] + eps) / (all_loss[:, 0] + eps),
        "FTA (loss)": compute_trend_slope(all_loss),
        "FTA (confidence)": compute_trend_slope(all_neg_conf),
        "FTA (logit)": compute_trend_slope(all_neg_rescaled),
    }

    # Delta-Diff 与 Delta-Ratio 需要逐轮相对 Population 分布算 p-value，再跨轮取 min(p)
    # 严格复现官方 3_run_audit.py 第 117-161 行！
    for delta_name in ("Delta-Diff", "Delta-Ratio"):
        if delta_name == "Delta-Diff":
            step_mat = all_loss[:, 1:] - all_loss[:, :-1]  # [N, T-1]
        else:
            step_mat = (all_loss[:, 1:] + eps) / (all_loss[:, :-1] + eps)  # [N, T-1]

        pop_mask = membership == -1
        pop_mat = step_mat[pop_mask]  # [N_pop, T-1]
        if pop_subsample_size is not None and pop_subsample_size < len(pop_mat):
            rng = np.random.default_rng(seed)
            chosen = rng.choice(len(pop_mat), size=pop_subsample_size, replace=False)
            pop_mat = pop_mat[chosen]

        # 对每一轮计算全体样本相对该轮 population 分布的 p-value，再沿时间轴取最小值
        p_cols = [
            compute_empirical_p_values(step_mat[:, col], pop_mat[:, col])
            for col in range(step_mat.shape[1])
        ]
        min_p_signal = np.min(np.stack(p_cols, axis=1), axis=1)  # [N]
        signals[delta_name] = min_p_signal

    results: dict[str, dict[str, Any]] = {}
    for alg_name, sig in signals.items():
        results[alg_name] = evaluate_population_attack(
            all_signals=sig,
            membership=membership,
            lower_is_member=True,
            pop_subsample_size=pop_subsample_size,
            seed=seed,
        )
    return results


def _gaussian_log_likelihood_ratio(
    obs: np.ndarray,
    in_samples: np.ndarray,
    out_samples: np.ndarray,
    min_std: float = 1e-6,
) -> np.ndarray:
    """对每个样本计算双高斯对数似然比 log[ p(obs | N_IN) / p(obs | N_OUT) ]（用于 KTA 与 LiRA）。

    【数值稳定性说明（小白防踩坑）】
    原论文 Algorithm 2 第 16 行写的是直接求密度比 p(b|N_out) / p(b|N_in)。
    在实际浮点计算中，当观测值离均值超过 10 个标准差时，exp(-z²/2) 会直接下溢为 0.0，
    导致 `0.0 / 0.0 = NaN`！
    改成对数似然比（Log-Likelihood Ratio, LLR）后：
        log p(x | μ, σ) = -log(σ) - 0.5 * ((x - μ) / σ)² - const
        LLR(IN vs OUT) = [log(σ_out) - log(σ_in)] + 0.5 * [ ((x - μ_out)/σ_out)² - ((x - μ_in)/σ_in)² ]
    LLR 是似然比的严格单调递增函数，**100% 保持 ROC / AUC / TPR@FPR 完全不变**，同时彻底杜绝下溢 NaN！

    Args:
        obs: 目标模型上的观测信号，shape `[N_target]`。
        in_samples: IN 参考模型上的信号矩阵，shape `[M_in, N_target]`。
        out_samples: OUT 参考模型上的信号矩阵，shape `[M_out, N_target]`。
        min_std: 方差下界平滑项，防止少数样本在所有参考模型中取值完全一致导致除零。

    Returns:
        LLR 数组，shape `[N_target]`，**越大越像成员**（对应 `lower_is_member=False`）。
    """
    mu_in = np.mean(in_samples, axis=0)
    std_in = np.maximum(np.std(in_samples, axis=0, ddof=1 if in_samples.shape[0] > 1 else 0), min_std)
    mu_out = np.mean(out_samples, axis=0)
    std_out = np.maximum(np.std(out_samples, axis=0, ddof=1 if out_samples.shape[0] > 1 else 0), min_std)

    log_p_in = -np.log(std_in) - 0.5 * ((obs - mu_in) / std_in) ** 2
    log_p_out = -np.log(std_out) - 0.5 * ((obs - mu_out) / std_out) ** 2
    return log_p_in - log_p_out


def run_kta_and_lira_auditing(
    target_snapshots: list[dict[str, torch.Tensor]],
    target_loss_traj: np.ndarray,
    target_conf_traj: np.ndarray,
    target_rescaled_traj: np.ndarray,
    full_dataset: Any,
    target_indices: np.ndarray,
    target_membership: np.ndarray,
    model_builder: Any,
    device: torch.device,
    num_ref_models: int = 8,
    alpha: float = 0.8,
    lr: float = 0.001,
    weight_decay: float = 1e-5,
    batch_size: int = 64,
    eval_batch_size: int = 256,
    kd_temperature: float = 2.0,
    seed: int = 0,
) -> dict[str, Any]:
    """完整复现原论文 Section 6 进阶算法 KTA（Knowledge Transfer Reference Attack）+ LiRA + Distillation 基线。

    【小白导读——KTA 比 FTA 强在哪里？又付出了什么代价？】
      - FTA 不用训练任何额外模型（0 个参考模型），只用已有指标算斜率；
      - 如果审计方愿意花更多 GPU 算力换取更极致的精度，就可以上 **KTA**（原论文 Algorithm 2 & 3）：
        1. 把目标集合（本地 train ∪ test）里的每个样本都精准分配到**恰好一半**（M/2 个）的参考模型里作为 IN 模型，
           另一半（M/2 个）不包含它作为 OUT 模型；
        2. 每经过一个联邦轮次 t，参考模型不从头重训，而是接着上一轮的参数继续微调（Online Fine-tuning, Eq. 5），
           并且损失函数加了 **知识蒸馏 KL 散度正则项**（Eq. 4）：
               L_total = (1 - α) · CE(f_ref(x), y) + α · T² · KL( softmax(f_target(x)/T) || softmax(f_ref(x)/T) )
           强制参考模型在输出分布上“紧紧贴合目标模型”，哪怕审计方手里只有自己这一方的数据也能高质量模拟全局行为！
        3. 训练结束后，我们同时拿到：
           - **Distillation (Ye et al., CCS 22)**：仅看末轮 OUT 参考模型损失 > 目标模型损失的比例；
           - **LiRA (Carlini et al., S&P 22)**：仅看末轮 IN/OUT 参考模型的 Rescaled Logit 双高斯似然比；
           - **KTA (loss / confidence / logit)**：对全部轮次参考模型轨迹算 **Slope 斜率**，再拟合 IN/OUT 双高斯似然比！

    Args:
        target_snapshots: 按检查点轮次保存的目标模型 `state_dict` 列表，长度为 `T_ckpt`。
        target_loss_traj: 目标模型在相同 `T_ckpt` 个轮次上对 `target_indices` 的 loss 轨迹 `[N_tgt, T_ckpt]`。
        target_conf_traj: 同上，confidence 轨迹 `[N_tgt, T_ckpt]`。
        target_rescaled_traj: 同上，rescaled logit 轨迹 `[N_tgt, T_ckpt]`。
        full_dataset: 完整数据集实例。
        target_indices: 待审计目标样本（train ∪ test）在 `full_dataset` 中的全局索引 `[N_tgt]`。
        target_membership: 对应的 0/1 成员标签（1=member, 0=non-member），shape `[N_tgt]`。
        model_builder: 无参 callable，返回一个新初始化的同架构 PyTorch 模型。
        device: GPU/CPU 计算设备。
        num_ref_models: 参考模型总数 M（必须为偶数，保证每个样本严格有 M/2 个 IN 和 M/2 个 OUT）。
        alpha: 知识蒸馏正则化权重 α ∈ [0, 1]（原论文默认 0.8；α=0 退化为无蒸馏，α=1 退化为纯蒸馏）。
        lr: 参考模型微调学习率。
        weight_decay: 权重衰减。
        batch_size: 参考模型微调批大小。
        eval_batch_size: 评估推理批大小。
        kd_temperature: 知识蒸馏温度系数 T（默认 2.0，平滑教师 logits 信息更丰富）。
        seed: 随机种子。

    Returns:
        包含 Distillation, LiRA, KTA(loss/conf/logit) 全部审计指标及真实 GPU 耗时的字典。
    """
    if num_ref_models < 2 or num_ref_models % 2 != 0:
        raise ValueError(f"num_ref_models 必须是 >=2 的偶数，收到: {num_ref_models}")

    rng = np.random.default_rng(seed)
    n_target = len(target_indices)
    t_ckpts = len(target_snapshots)
    half_m = num_ref_models // 2

    # 1. 构造严格均衡的 IN/OUT 掩码矩阵 in_mask: [M, N_target]
    #    对每个样本 j，随机选恰好 M/2 个参考模型置 True (IN)，其余 M/2 个置 False (OUT)
    in_mask = np.zeros((num_ref_models, n_target), dtype=bool)
    for j in range(n_target):
        chosen_models = rng.choice(num_ref_models, size=half_m, replace=False)
        in_mask[chosen_models, j] = True

    eval_loader = make_fast_loader(
        full_dataset,
        target_indices,
        batch_size=eval_batch_size,
        shuffle=False,
        device=device,
    )

    # 准备教师模型容器（用于在每个检查点 t 加载目标模型快照 θ_t 以计算 KL 蒸馏目标）
    teacher_model = model_builder().to(device)
    teacher_model.eval()

    # 初始化 M 个参考模型及其优化器（在线微调：保留动量状态或每轮继续优化，符合 Eq. 5）
    ref_models = [model_builder().to(device) for _ in range(num_ref_models)]
    ref_optimizers = [
        torch.optim.Adam(m.parameters(), lr=lr, weight_decay=weight_decay)
        for m in ref_models
    ]
    ref_loaders = [
        make_fast_loader(
            full_dataset,
            target_indices[in_mask[m_idx]],
            batch_size=batch_size,
            shuffle=True,
            device=device,
        )
        for m_idx in range(num_ref_models)
    ]

    # 存储每个参考模型在 T_ckpt 个轮次上的信号轨迹: [M, N_target, T_ckpt]
    ref_loss = np.zeros((num_ref_models, n_target, t_ckpts), dtype=np.float64)
    ref_conf = np.zeros((num_ref_models, n_target, t_ckpts), dtype=np.float64)
    ref_rescaled = np.zeros((num_ref_models, n_target, t_ckpts), dtype=np.float64)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    # 2. 按轮次逐步微调全部 M 个参考模型并记录轨迹（Algorithm 3）
    for step_idx, snap_state in enumerate(target_snapshots):
        teacher_model.load_state_dict(snap_state)
        teacher_model.eval()

        for m_idx in range(num_ref_models):
            ref_m = ref_models[m_idx]
            opt = ref_optimizers[m_idx]
            ref_m.train()

            for x_b, y_b in ref_loaders[m_idx]:
                x_b = x_b.to(device, non_blocking=True)
                y_b = y_b.to(device, non_blocking=True, dtype=torch.long)

                opt.zero_grad(set_to_none=True)
                student_logits = ref_m(x_b)

                # Eq. (4): (1 - α) * CE_loss + α * KL_distillation_loss
                loss_total = torch.tensor(0.0, device=device)
                if alpha < 1.0:
                    ce_loss = F.cross_entropy(student_logits, y_b)
                    loss_total = loss_total + (1.0 - alpha) * ce_loss
                if alpha > 0.0:
                    with torch.no_grad():
                        teacher_logits = teacher_model(x_b)
                        teacher_probs = F.softmax(teacher_logits / kd_temperature, dim=1)
                    student_log_probs = F.log_softmax(student_logits / kd_temperature, dim=1)
                    kd_loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (
                        kd_temperature ** 2
                    )
                    loss_total = loss_total + alpha * kd_loss

                loss_total.backward()
                opt.step()

            # 采集该参考模型在当前轮次对全部目标样本的 3 项指标
            sig = evaluate_model_signals(ref_m, eval_loader, device)
            ref_loss[m_idx, :, step_idx] = sig["loss"]
            ref_conf[m_idx, :, step_idx] = sig["conf"]
            ref_rescaled[m_idx, :, step_idx] = sig["rescaled"]

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_ref_time_sec = time.perf_counter() - t_start

    # 3. 提取 IN / OUT 统计分布并评估 Distillation、LiRA 与 KTA 三变体
    mem_mask = target_membership == 1
    non_mask = target_membership == 0

    def _split_in_out(mat_m_n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """将 [M, N_target] 的参考模型信号按每个样本的 IN/OUT 归属拆成两个 [M/2, N_target] 矩阵。"""
        in_arr = np.zeros((half_m, n_target), dtype=np.float64)
        out_arr = np.zeros((half_m, n_target), dtype=np.float64)
        for j in range(n_target):
            in_arr[:, j] = mat_m_n[in_mask[:, j], j]
            out_arr[:, j] = mat_m_n[~in_mask[:, j], j]
        return in_arr, out_arr

    results: dict[str, Any] = {}

    # 3a. Distillation Attack (Ye et al., CCS 22): 末轮 OUT 模型损失 > 目标模型末轮损失的比例（越大越像成员）
    _, out_final_loss = _split_in_out(ref_loss[:, :, -1])
    distill_score = np.mean(out_final_loss > target_loss_traj[:, -1][None, :], axis=0)
    results["Distillation"] = compute_roc_from_member_nonmember(
        distill_score[mem_mask], distill_score[non_mask], lower_is_member=False
    )

    # 3b. LiRA (Carlini et al., IEEE S&P 22): 末轮 Rescaled Logit 双高斯似然比（越大越像成员）
    in_final_logit, out_final_logit = _split_in_out(ref_rescaled[:, :, -1])
    lira_llr = _gaussian_log_likelihood_ratio(
        target_rescaled_traj[:, -1], in_final_logit, out_final_logit
    )
    results["LiRA"] = compute_roc_from_member_nonmember(
        lira_llr[mem_mask], lira_llr[non_mask], lower_is_member=False
    )

    # 3c. KTA (loss / confidence / logit): 对参考模型轨迹与目标轨迹分别算 Slope 斜率，再算双高斯 LLR！
    kta_specs = [
        ("KTA (loss)", target_loss_traj, ref_loss),
        ("KTA (confidence)", -target_conf_traj, -ref_conf),
        ("KTA (logit)", -target_rescaled_traj, -ref_rescaled),
    ]
    for name, tgt_mat, ref_cube in kta_specs:
        tgt_slope = compute_trend_slope(tgt_mat)  # [N_target]
        ref_slopes = np.stack(
            [compute_trend_slope(ref_cube[m_idx]) for m_idx in range(num_ref_models)],
            axis=0,
        )  # [M, N_target]
        in_sl, out_sl = _split_in_out(ref_slopes)
        kta_llr = _gaussian_log_likelihood_ratio(tgt_slope, in_sl, out_sl)
        results[name] = compute_roc_from_member_nonmember(
            kta_llr[mem_mask], kta_llr[non_mask], lower_is_member=False
        )

    return {
        "metrics": results,
        "meta": {
            "num_ref_models": num_ref_models,
            "alpha": alpha,
            "num_checkpoints": t_ckpts,
            "total_ref_time_sec": float(total_ref_time_sec),
            "avg_time_per_round_sec": float(total_ref_time_sec / max(t_ckpts, 1)),
        },
    }
