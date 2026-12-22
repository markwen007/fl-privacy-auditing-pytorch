"""单轮模型快照信号采集与高开销基线信号计算模块 (Per-Round Signal Extraction & Expensive Baselines).

【小白导读——为什么论文说 FTA 几乎“零开销”？】
想象你在参加一场 100 轮的联邦学习：
  - 每一轮训练完，为了知道模型有没有学会，你本来就要把模型在本地数据上跑一遍前向推理 (forward pass)，
    看看 loss（损失）降了没、准确率涨了没。
  - 在跑前向推理的同一毫秒，模型输出的 logits（最后一层未归一化的原始分数）就已经在显存里了！
  - `evaluate_model_signals` 顺手从 logits 里算出 4 个轻如鸿毛的标量：
      1. `loss`     : 交叉熵损失 ℓ = -log(p_y)（越小说明模型越笃定猜对了）
      2. `conf`     : 真实标签的预测置信度 p_y = softmax(logits)[y] ∈ [0, 1]（越大越笃定）
      3. `rescaled` : Carlini LiRA 提出的缩放对数几率 (Rescaled Logit):
                      φ(p_y) = log(p_y + ε) - log(∑_{c≠y} p_c + ε)
                      【小白直觉】当 p_y 接近 0.9999 时，普通置信度全挤在 0.999~1.0 之间分不清谁更自信，
                      取对数比值后能把“0.999”和“0.999999”拉开到完全不同的数量级！
      4. `mentr`    : Song & Mittal (USENIX Security 21) 提出的修正熵 (Modified Entropy):
                      -(1 - p_y) * log(p_y + ε) - ∑_{c≠y} p_c * log(1 - p_c + ε)
                      （既考虑了真实类别的自信度，也考虑了错误类别概率分布是否混乱）
  - 与之形成鲜明对比的是后半部分的高开销基线（用于实验 1 & 实验 4 对比）：
      - `Merlin` (PETS 21)：给每张图片加 100 次随机高斯噪声，推理 100 遍看损失变不变大（耗时暴涨几十倍）。
      - `Gradient Norm` (S&P 19) & `Gradient-Cosine / Diff` (ICLR 23)：要对每张图片单独做反向传播求梯度，
        在深度网络里逐样本梯度计算极慢（论文测得比本地训练慢 373 倍！）。
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


# 数值稳定性极小常数（严格对齐官方 my_model_trainer_classification.py 第 171 行的 1e-45）
EPS_LOG: float = 1e-45
EPS_MENTR: float = 1e-30


@torch.no_grad()
def evaluate_model_signals(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """在指定模型快照上一次性前向推理，提取所有样本的 5 项轻量指标。

    严格对齐官方 `upstream_fl_auditing/fedml/ml/trainer/my_model_trainer_classification.py`
    第 134-186 行的计算口径，并额外补充 Modified Entropy (USENIX Security 21)。

    Args:
        model: 当前轮次的局部模型 θ_k^t 或全局模型 θ̄^t。
        dataloader: **按固定顺序（shuffle=False）** 打包的 `[train, test, rest]` 数据加载器。
        device: 计算设备（优先 cuda:0）。

    Returns:
        包含 5 个一维 numpy 数组（长度均等于总样本数 N）的字典：
          - "loss"     : float64, 逐样本交叉熵损失
          - "conf"     : float64, 真实类别的预测概率 p_y
          - "rescaled" : float64, 缩放对数几率 log(p_y + 1e-45) - log(sum_{c!=y} p_c + 1e-45)
          - "mentr"    : float64, Modified Entropy（越小越像成员）
          - "acc"      : float64, 预测是否正确（1.0 正确 / 0.0 错误）
    """
    was_training = model.training
    model.eval()

    loss_chunks: list[np.ndarray] = []
    conf_chunks: list[np.ndarray] = []
    rescaled_chunks: list[np.ndarray] = []
    mentr_chunks: list[np.ndarray] = []
    acc_chunks: list[np.ndarray] = []

    for x_batch, y_batch in dataloader:
        # x_batch: [B, 3, 32, 32], y_batch: [B]
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True, dtype=torch.long)

        logits = model(x_batch)  # [B, C]
        # 1. 逐样本交叉熵损失（reduction="none" 保留每个样本独立的 loss）
        losses = F.cross_entropy(logits, y_batch, reduction="none")  # [B]

        # 2. 分类预测是否正确 (0/1)
        preds = torch.argmax(logits, dim=1)  # [B]
        correct = (preds == y_batch).to(torch.float64)  # [B]

        # 3. 转为 float64 概率分布，避免 p_y ≈ 1.0 时在 float32 下产生 1 - p_y == 0 的精度截断
        probs = F.softmax(logits.to(torch.float64), dim=1)  # [B, C]
        batch_idx = torch.arange(probs.size(0), device=device)

        # 取出每个样本在真实标签 y 上的预测概率 p_y
        p_true = probs[batch_idx, y_batch]  # [B]

        # 计算所有错误类别的概率之和 ∑_{c≠y} p_c（等价于把真实类别位置置 0 后求和，严格对齐官方代码）
        probs_wrong = probs.clone()
        probs_wrong[batch_idx, y_batch] = 0.0
        p_wrong_sum = probs_wrong.sum(dim=1)  # [B]

        # Rescaled Logit: log(p_y + 1e-45) - log(sum_{c!=y} p_c + 1e-45)
        rescaled = torch.log(p_true + EPS_LOG) - torch.log(p_wrong_sum + EPS_LOG)  # [B]

        # 4. Modified Entropy (Song & Mittal, USENIX Security 21):
        #    Mentr(p, y) = -(1 - p_y) * log(p_y + ε) - ∑_{c≠y} p_c * log(1 - p_c + ε)
        #    【注意】成员样本 p_y -> 1 且 p_{c≠y} -> 0，因此 Mentr -> 0（越小越像成员）
        term_true = -(1.0 - p_true) * torch.log(torch.clamp(p_true, min=EPS_MENTR))
        term_wrong = -(probs_wrong * torch.log(torch.clamp(1.0 - probs_wrong, min=EPS_MENTR))).sum(dim=1)
        mentr = term_true + term_wrong  # [B]

        loss_chunks.append(losses.detach().cpu().numpy().astype(np.float64))
        conf_chunks.append(p_true.detach().cpu().numpy().astype(np.float64))
        rescaled_chunks.append(rescaled.detach().cpu().numpy().astype(np.float64))
        mentr_chunks.append(mentr.detach().cpu().numpy().astype(np.float64))
        acc_chunks.append(correct.detach().cpu().numpy().astype(np.float64))

    if was_training:
        model.train()

    return {
        "loss": np.concatenate(loss_chunks, axis=0),
        "conf": np.concatenate(conf_chunks, axis=0),
        "rescaled": np.concatenate(rescaled_chunks, axis=0),
        "mentr": np.concatenate(mentr_chunks, axis=0),
        "acc": np.concatenate(acc_chunks, axis=0),
    }


@torch.no_grad()
def compute_merlin_signal(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_perturbations: int = 100,
    noise_std: float = 0.01,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """计算 Merlin 成员推理攻击基线信号 (Jayaraman et al., PETS 2021; 原论文 Section 3 & 5.1).

    【算法原理（小白大白话）】
    如果模型真的“死记硬背”了训练样本 x，那么 x 恰好坐落在一个非常陡峭的损失局部极小值坑底：
    只要你往 x 上撒一点点高斯噪声 ξ ~ N(0, σ²I)，它的损失 ℓ(x + ξ) 就会立刻“爬出坑底”变大！
    相反，对于从未见过的非成员，损失曲面比较平缓，加噪声后损失变大与变小几乎各占一半。
    因此 Merlin 统计 `E_ξ [ 1{ ℓ(θ; x + ξ, y) > ℓ(θ; x, y) } ]`（损失变大的比例）。
    注意：为了与全套攻击保持“值越小越像成员”的统一符号约定，本函数返回 **负的 Merlin 比例**（`-ratio`）。

    Args:
        model: 待审计的目标模型快照。
        dataloader: 固定顺序的数据加载器。
        device: 计算设备。
        num_perturbations: 每个样本生成的随机高斯噪声副本数（原论文 Section 5.1 设为 100）。
        noise_std: 高斯噪声标准差 σ（原论文 Section 5.1 设为 0.01）。
        seed: 固定随机种子保证噪声采样可复现。

    Returns:
        (merlin_neg_scores [N], gpu_elapsed_seconds)
    """
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    score_chunks: list[np.ndarray] = []
    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True, dtype=torch.long)

        # 原始未加噪样本的损失 base_loss: [B]
        base_loss = F.cross_entropy(model(x_batch), y_batch, reduction="none")
        higher_count = torch.zeros_like(base_loss)

        # 对当前 batch 重复加噪前向推理 num_perturbations 次（原论文=100次，因此极耗 GPU 时间！）
        for _ in range(num_perturbations):
            noise = torch.randn(x_batch.shape, generator=gen, device=device, dtype=x_batch.dtype) * noise_std
            noisy_loss = F.cross_entropy(model(x_batch + noise), y_batch, reduction="none")
            higher_count += (noisy_loss > base_loss).to(base_loss.dtype)

        # 成员的 higher_ratio 更高 -> 取负号后满足“值越小越像成员”
        neg_ratio = -(higher_count / float(num_perturbations))
        score_chunks.append(neg_ratio.detach().cpu().numpy().astype(np.float64))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    if was_training:
        model.train()

    return np.concatenate(score_chunks, axis=0), elapsed


@torch.no_grad()
def compute_last_layer_grad_signals(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    local_update_fc_weight: torch.Tensor | None = None,
    local_update_fc_bias: torch.Tensor | None = None,
) -> dict[str, np.ndarray]:
    """高效精准计算末层分类头的三类白盒梯度攻击信号（对应原论文 Table 2 高开销白盒基线）。

    【数学闭式推导——小白一看就明白！】
    设倒数第二层输出的特征向量为 h ∈ R^D，最后一层线性分类头为 z = W h + b，
    经过 Softmax 后概率为 p = softmax(z)，真实标签的独热向量为 e_y ∈ {0,1}^C。
    对交叉熵损失 ℓ = -log(p_y) 求关于最后一层参数 (W, b) 的精确解析梯度：
      - ∂ℓ / ∂b = (p - e_y)                    shape: [C]
      - ∂ℓ / ∂W = (p - e_y) · hᵀ               shape: [C, D]（外积）
    因此，任意单样本末层梯度的平方 L2 范数可以 **无需显式构造 [B, C, D] 大张量** 直接精确算出：
      - ‖∇_W ℓ‖₂² = ‖p - e_y‖₂² · ‖h‖₂²
      - ‖∇_{W,b} ℓ‖₂ = sqrt( ‖p - e_y‖₂² · (‖h‖₂² + 1) )
    同理，梯度 g = (∇_W ℓ, ∇_b ℓ) 与本地更新 Δθ = (ΔW, Δb) 的内积也有精确闭式表达：
      - ⟨g, Δθ⟩ = ⟨p - e_y, ΔW · h + Δb⟩

    基于此，我们 100% 精确计算原论文 Section 3 & 5.1 中的 3 个白盒梯度攻击：
      1. `grad_norm`   (Nasr et al., IEEE S&P 19)  : ‖g‖₂（成员收敛充分，梯度范数更小 -> 值越小越像成员）
      2. `grad_cosine` (Li et al., ICLR 23)        : -⟨g, -Δθ⟩ / (‖g‖₂ ‖Δθ‖₂)
         【注意方向】本地梯度下降更新 Δθ = θ_local - θ_global ≈ -η ∑ g_i，
         因此成员的负梯度 (-g) 与更新方向 Δθ 同向（正余弦更大），取负号使其满足“值越小越像成员”。
      3. `grad_diff`   (Li et al., ICLR 23)        : ‖Δθ + g‖₂ - ‖Δθ‖₂（等价于原论文 Eq. 对方向对齐后的范数差）

    Args:
        model: 待审计模型（需实现 `forward_features` 和 `fc`）。
        dataloader: 固定顺序的数据加载器。
        device: 计算设备。
        local_update_fc_weight: 可选，末层权重更新 ΔW = W_local - W_global，shape [C, D]。
        local_update_fc_bias: 可选，末层偏置更新 Δb = b_local - b_global，shape [C]。

    Returns:
        字典，包含 "grad_norm"；若传入了本地更新，还包含 "grad_cosine" 和 "grad_diff"。
    """
    was_training = model.training
    model.eval()

    norm_chunks: list[np.ndarray] = []
    cos_chunks: list[np.ndarray] = []
    diff_chunks: list[np.ndarray] = []

    has_update = (local_update_fc_weight is not None) and (local_update_fc_bias is not None)
    if has_update:
        dw = local_update_fc_weight.to(device, dtype=torch.float64)  # [C, D]
        db = local_update_fc_bias.to(device, dtype=torch.float64)  # [C]
        # 这里的更新方向是 d = θ_global - θ_local = -Δθ（与单样本正梯度 g 同向，便于直接对照论文公式）
        neg_dw = -dw
        neg_db = -db
        upd_norm_sq = float((neg_dw.pow(2).sum() + neg_db.pow(2).sum()).item())
        upd_norm = max(upd_norm_sq ** 0.5, 1e-12)

    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True, dtype=torch.long)

        feats = model.forward_features(x_batch)  # [B, D]
        logits = model.fc(feats)  # [B, C]
        probs = F.softmax(logits.to(torch.float64), dim=1)  # [B, C]
        feats64 = feats.to(torch.float64)  # [B, D]

        # diff_p = p - e_y, shape: [B, C]
        diff_p = probs.clone()
        diff_p[torch.arange(probs.size(0), device=device), y_batch] -= 1.0

        # 精确单样本末层梯度 L2 范数: sqrt(||p - e_y||^2 * (||h||^2 + 1))
        diff_p_sq = diff_p.pow(2).sum(dim=1)  # [B]
        feat_sq = feats64.pow(2).sum(dim=1)  # [B]
        g_norm_sq = diff_p_sq * (feat_sq + 1.0)  # [B]
        g_norm = torch.sqrt(torch.clamp(g_norm_sq, min=1e-24))  # [B]
        norm_chunks.append(g_norm.detach().cpu().numpy())

        if has_update:
            # 精确内积 ⟨g, -Δθ⟩ = ⟨p - e_y, (-ΔW) h + (-Δb)⟩
            proj = torch.matmul(feats64, neg_dw.T) + neg_db.unsqueeze(0)  # [B, C]
            dot_g_neg_upd = (diff_p * proj).sum(dim=1)  # [B]

            # 余弦相似度（成员应更同向 -> 余弦更大 -> 取负号后“越小越像成员”）
            cos_sim = dot_g_neg_upd / (g_norm * upd_norm)
            cos_chunks.append((-cos_sim).detach().cpu().numpy())

            # Gradient-Diff (Li et al., ICLR 23):
            #   论文得分 S = ||u|| - ||u - g||（u = -Δθ 与 g 同向时 ||u - g|| 更小 -> S 更大 -> 取负号后“越小越像成员”）
            #   注：||u - g||^2 = ||u||^2 + ||g||^2 - 2⟨u, g⟩
            diff_norm_sq = torch.clamp(upd_norm_sq + g_norm_sq - 2.0 * dot_g_neg_upd, min=0.0)
            g_diff_score = upd_norm - torch.sqrt(diff_norm_sq)
            diff_chunks.append((-g_diff_score).detach().cpu().numpy())

    if was_training:
        model.train()

    out: dict[str, np.ndarray] = {"grad_norm": np.concatenate(norm_chunks, axis=0)}
    if has_update:
        out["grad_cosine"] = np.concatenate(cos_chunks, axis=0)
        out["grad_diff"] = np.concatenate(diff_chunks, axis=0)
    return out


def benchmark_naive_per_sample_grad_time(
    model: nn.Module,
    dataset_sample_batch: tuple[torch.Tensor, torch.Tensor],
    device: torch.device,
    total_audit_samples: int,
) -> dict[str, float]:
    """实测标准逐样本反向传播求全网络梯度 (Per-Sample Autograd) 的真实单轮 GPU 耗时。

    【为什么需要这个函数？】
    在原论文 Table 2 中，作者指出逐样本梯度方法（如 Nasr et al. / Li et al. 对全模型或中间层求单样本梯度）
    单轮耗时高达本地训练的 373 倍。为了在实验 4 中给出 100% 真实、绝不编造的本机 RTX 5070 Ti 计时数据，
    我们对一小批样本（如 64 个）执行真实的逐样本 `loss.backward()`，精确测出单样本毫秒耗时，
    并线性外推得到对全部 `total_audit_samples`（如 15,000 张）执行完整逐样本梯度审计的真实预期耗时！

    Returns:
        包含实测样本数、实测秒数、单样本毫秒耗时及全量外推秒数的字典。
    """
    was_training = model.training
    model.eval()
    x_batch, y_batch = dataset_sample_batch
    x_batch = x_batch.to(device)
    y_batch = y_batch.to(device, dtype=torch.long)
    n_bench = int(x_batch.size(0))

    # 先热身 2 次消除首次 CUDA kernel 启动抖动
    for i in range(min(2, n_bench)):
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x_batch[i : i + 1]), y_batch[i : i + 1])
        loss.backward()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for i in range(n_bench):
        model.zero_grad(set_to_none=True)
        out = model(x_batch[i : i + 1])
        loss = F.cross_entropy(out, y_batch[i : i + 1])
        loss.backward()
        # 累加末层或全层梯度范数模拟真实白盒统计
        _ = model.fc.weight.grad.norm().item()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    model.zero_grad(set_to_none=True)
    if was_training:
        model.train()

    per_sample_sec = elapsed / max(n_bench, 1)
    return {
        "bench_samples": float(n_bench),
        "bench_elapsed_sec": float(elapsed),
        "per_sample_ms": float(per_sample_sec * 1000.0),
        "extrapolated_full_round_sec": float(per_sample_sec * total_audit_samples),
    }
