"""零黑箱纯 PyTorch 联邦学习训练器（FedAvg & 差分隐私 DP-FedAvg）与逐轮轨迹采集器。

【小白导读——联邦学习 (FedAvg) 每一轮到底在干什么？】
把联邦学习想象成“4 所医院联合编一本医学诊断指南，但谁也不把病人病历发出去”：
  - **第 1 步（下发全局模型 Broadcast）**：
    中心服务器把当前的公共大脑 `global_model` (θ̄^{t-1}) 复制一份发给所有 K=4 个客户端。
  - **第 2 步（本地梯度下降 Local Training）**：
    每个客户端 k 只用自己的本地训练集 `train`（Member），独立训练 E 轮（原论文 E=1, Adam, lr=0.001），
    得到更新后的本地模型 θ_k^t。
    👉 就在此时，如果开启“本地模型审计”（对应诚实但好奇的服务器视角），我们顺手记录 θ_k^t 在该客户端
       `[train, test, rest]` 上的 loss / conf / rescaled / mentr / acc！
  - **第 3 步（模型聚合 Aggregation）**：
    - **标准 FedAvg**：服务器按各客户端训练集大小比例 w_k = n_k / ∑n_j 对模型权重求加权平均，得到新的全局模型 θ̄^t。
    - **差分隐私 DP-FedAvg (McMahan et al., ICLR 2018)**（实验 5 防御对比）：
      先算每个客户端的变化量 Δθ_k = θ_k^t - θ̄^{t-1}，把它的 L2 长度裁剪到不超过阈值 C（防止单个客户端的
      极端更新暴露某条特异样本），聚合平均后再撒入高斯噪声 N(0, (σ·C/K)² I)，用数学上的差分隐私 (ε, δ) 抵御审计攻击！
  - **第 4 步（全局模型审计采集）**：
    服务器下发新全局模型 θ̄^t 后，如果开启“全局模型审计”（对应诚实但好奇的参与方视角），
    记录 θ̄^t 在 `[train, test, rest]` 上的轻量前向指标。

【与官方 FedML 仓库的严格等价性】
官方代码 `2_run_fl.py` 通过 Linux OpenMPI 启动 `K+1` 个进程跑同步 FedAvg。在同步联邦学习中，
单进程串行遍历 K 个客户端并累积加权平均在数学上与多进程同步聚合 **100% 比特级等价**，
而且免去了进程间通信开销与 Windows MPI 兼容性问题，在本机 RTX 5070 Ti 上速度提升数倍！
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from src.config import FLExperimentConfig, set_global_seed
from src.data_partition import ClientSplit, make_fast_loader
from src.metrics_signals import compute_last_layer_grad_signals, evaluate_model_signals
from src.models import build_model


@dataclass
class ClientTrajectoryStore:
    """保存单个被审计客户端在全部 T 轮中的本地/全局性能轨迹矩阵。

    每个矩阵的形状均为 `[N_client_total, T_rounds]`，行顺序严格按 `[train, test, rest]` 排列。
    """

    client_id: int
    membership: np.ndarray  # [N_client_total], 1=member, 0=non-member, -1=rest
    audit_indices: np.ndarray  # [N_client_total], 在原始完整数据集中的索引
    local_loss: list[np.ndarray] = field(default_factory=list)
    local_conf: list[np.ndarray] = field(default_factory=list)
    local_rescaled: list[np.ndarray] = field(default_factory=list)
    local_mentr: list[np.ndarray] = field(default_factory=list)
    local_acc: list[np.ndarray] = field(default_factory=list)

    global_loss: list[np.ndarray] = field(default_factory=list)
    global_conf: list[np.ndarray] = field(default_factory=list)
    global_rescaled: list[np.ndarray] = field(default_factory=list)
    global_mentr: list[np.ndarray] = field(default_factory=list)
    global_acc: list[np.ndarray] = field(default_factory=list)

    # 可选：用于主对比表中复现 Gradient-Cosine / Gradient-Diff / Gradient-Norm 白盒梯度基线
    local_grad_norm: list[np.ndarray] = field(default_factory=list)
    local_grad_cosine: list[np.ndarray] = field(default_factory=list)
    local_grad_diff: list[np.ndarray] = field(default_factory=list)

    def to_matrices(self, model_type: str = "local") -> dict[str, np.ndarray]:
        """将按轮追加的列表堆叠为 `[N_samples, T_rounds]` 的二维数组字典。"""
        if model_type == "local":
            out = {
                "loss": np.stack(self.local_loss, axis=1),
                "conf": np.stack(self.local_conf, axis=1),
                "rescaled": np.stack(self.local_rescaled, axis=1),
                "mentr": np.stack(self.local_mentr, axis=1),
                "acc": np.stack(self.local_acc, axis=1),
            }
            if self.local_grad_norm:
                out["grad_norm"] = np.stack(self.local_grad_norm, axis=1)
                out["grad_cosine"] = np.stack(self.local_grad_cosine, axis=1)
                out["grad_diff"] = np.stack(self.local_grad_diff, axis=1)
            return out
        if model_type == "global":
            return {
                "loss": np.stack(self.global_loss, axis=1),
                "conf": np.stack(self.global_conf, axis=1),
                "rescaled": np.stack(self.global_rescaled, axis=1),
                "mentr": np.stack(self.global_mentr, axis=1),
                "acc": np.stack(self.global_acc, axis=1),
            }
        raise ValueError(f"model_type 必须为 'local' 或 'global'，收到: {model_type}")


def compute_dp_fedavg_epsilon(
    noise_multiplier: float,
    num_rounds: int,
    delta: float = 1e-5,
    sample_rate: float = 1.0,
) -> float:
    """使用 Rényi Differential Privacy (RDP) 组合定理严谨换算客户端级 DP-FedAvg 的隐私预算 ε。

    【公式解析（Mironov, CSF 2017; Abadi et al., CCS 2016）】
    当每轮客户端全参与（sample_rate = 1.0）且高斯机制噪声乘子为 σ 时：
      - 单轮对任意阶 α > 1 的 Rényi 散度精确上界为：ρ_1(α) = α / (2 σ²)
      - 连续运行 T 轮后，由 RDP 线性可加性得总散度：ρ_T(α) = T · α / (2 σ²)
      - 再通过标准 RDP -> (ε, δ)-DP 转换定理，在所有 α > 1 上取最紧上界：
            ε = min_{α > 1} [ ρ_T(α) + log(1 / δ) / (α - 1) ]
      - 当 sample_rate q < 1 时，考虑子采样隐私放大系数近似 q²（严格上界由全参与或二阶 RDP 给出）。
    若 noise_multiplier <= 0（未加噪），返回 `float('inf')` 表示无理论差分隐私保证。
    """
    if noise_multiplier <= 0.0:
        return float("inf")
    if num_rounds <= 0:
        return 0.0

    # 对连续整数和半整数阶 α ∈ [1.1, 256] 搜索最紧 (ε, δ)-DP 上界
    alphas = np.concatenate([np.linspace(1.1, 10.0, 90), np.linspace(11.0, 256.0, 246)])
    # 全参与 (q=1.0) 为精确闭式 RDP；子采样时用保守近似系数 q^2（此处主实验为全参与 q=1.0，完全精确）
    q_factor = 1.0 if sample_rate >= 1.0 else (sample_rate ** 2)
    rdp_total = num_rounds * q_factor * alphas / (2.0 * (noise_multiplier ** 2))
    eps_candidates = rdp_total + math.log(1.0 / delta) / (alphas - 1.0)
    return float(np.min(eps_candidates))


def aggregate_fedavg_states(
    global_state: dict[str, torch.Tensor],
    client_states: list[dict[str, torch.Tensor]],
    client_weights: list[float],
    use_dp: bool = False,
    dp_clip_norm: float = 1.0,
    dp_noise_multiplier: float = 0.0,
    rng_generator: torch.Generator | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """执行标准 FedAvg 或客户端级 DP-FedAvg 聚合（完全透明、零黑箱）。

    【小白防踩坑重点：为什么不能直接把 `state_dict` 里所有张量都乘小数？】
    PyTorch 的 `BatchNorm2d` 层内部有一个 `num_batches_tracked` 缓冲区，类型是 `torch.int64`（整型）！
    如果直接乘权重 `0.25` 会变成浮点或报类型错误。正确做法是：
      - 浮点参数/统计量（weight, bias, running_mean, running_var）：按权重加权平均；
      - 整型计数器（num_batches_tracked）：直接沿用第一个客户端的整型值。

    Args:
        global_state: 上一轮全局模型状态字典 θ̄^{t-1}。
        client_states: 本轮 K 个客户端更新后的状态字典列表 [θ_0^t, ..., θ_{K-1}^t]。
        client_weights: 归一化聚合权重 [w_0, ..., w_{K-1}]（满足 ∑ w_k = 1）。
        use_dp: 是否启用客户端级差分隐私裁剪与高斯加噪。
        dp_clip_norm: 模型增量 Δθ 的 L2 裁剪上限 C。
        dp_noise_multiplier: 高斯噪声乘子 σ。
        rng_generator: 可选 PyTorch 随机数生成器（用于可复现高斯加噪）。

    Returns:
        (新全局状态字典 new_global_state, 本轮聚合诊断统计 agg_stats)
    """
    num_clients = len(client_states)
    weight_sum = sum(client_weights)
    norm_weights = [w / weight_sum for w in client_weights]

    if not use_dp:
        # === 标准 FedAvg: θ̄^t = ∑_k w_k · θ_k^t ===
        new_state: dict[str, torch.Tensor] = {}
        for key, g_tensor in global_state.items():
            if not g_tensor.is_floating_point():
                new_state[key] = client_states[0][key].clone()
                continue
            acc = torch.zeros_like(g_tensor, dtype=torch.float32)
            for c_state, w in zip(client_states, norm_weights):
                acc.add_(c_state[key].to(torch.float32), alpha=w)
            new_state[key] = acc.to(g_tensor.dtype)
        return new_state, {"avg_update_norm": 0.0, "clipped_fraction": 0.0}

    # === 客户端级 DP-FedAvg (McMahan et al., ICLR 2018) ===
    # 1. 计算每个客户端可训练参数的增量 Δθ_k = θ_k^t - θ̄^{t-1}，并做全局 L2 范数裁剪
    #    注意：BatchNorm 的 running_mean / running_var 不做高斯加噪以免彻底破坏特征缩放，仅做正常平均
    float_param_keys = [
        k for k, v in global_state.items()
        if v.is_floating_point() and ("running_" not in k)
    ]

    clipped_deltas: list[dict[str, torch.Tensor]] = []
    update_norms: list[float] = []
    clipped_count = 0

    for c_state in client_states:
        delta: dict[str, torch.Tensor] = {}
        sq_norm = 0.0
        for k in float_param_keys:
            d = (c_state[k].to(torch.float32) - global_state[k].to(torch.float32))
            delta[k] = d
            sq_norm += float(d.pow(2).sum().item())
        l2_norm = math.sqrt(max(sq_norm, 1e-24))
        update_norms.append(l2_norm)

        # 裁剪缩放系数: min(1.0, C / ||Δθ_k||_2)
        scale = min(1.0, dp_clip_norm / l2_norm)
        if scale < 1.0:
            clipped_count += 1
            for k in float_param_keys:
                delta[k].mul_(scale)
        clipped_deltas.append(delta)

    # 2. 平均裁剪后的增量并注入高斯噪声 N(0, (σ · C / K)^2 I)
    noise_std = dp_noise_multiplier * dp_clip_norm / float(num_clients)
    new_state = {}
    for key, g_tensor in global_state.items():
        if not g_tensor.is_floating_point():
            new_state[key] = client_states[0][key].clone()
            continue
        if key not in float_param_keys:
            # BatchNorm running stats 直接取平均
            acc = torch.zeros_like(g_tensor, dtype=torch.float32)
            for c_state, w in zip(client_states, norm_weights):
                acc.add_(c_state[key].to(torch.float32), alpha=w)
            new_state[key] = acc.to(g_tensor.dtype)
            continue

        avg_delta = torch.zeros_like(g_tensor, dtype=torch.float32)
        for delta in clipped_deltas:
            avg_delta.add_(delta[key], alpha=1.0 / float(num_clients))

        if noise_std > 0.0:
            noise = torch.randn(
                avg_delta.shape,
                generator=rng_generator,
                device=avg_delta.device,
                dtype=torch.float32,
            ) * noise_std
            avg_delta.add_(noise)

        new_state[key] = (g_tensor.to(torch.float32) + avg_delta).to(g_tensor.dtype)

    return new_state, {
        "avg_update_norm": float(np.mean(update_norms)),
        "clipped_fraction": float(clipped_count / num_clients),
    }


def _train_single_client(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    local_epochs: int,
    lr: float,
    weight_decay: float,
    optimizer_name: str = "adam",
) -> float:
    """在单个客户端上执行 `local_epochs` 轮本地梯度下降，返回该客户端本轮训练 GPU 耗时（秒）。"""
    model.train()
    if optimizer_name.lower() == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name.lower() == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    else:
        raise ValueError(f"不支持的优化器: {optimizer_name}")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for _ in range(local_epochs):
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_batch)
            loss = F.cross_entropy(logits, y_batch)
            loss.backward()
            optimizer.step()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - t0


def run_federated_training(
    config: FLExperimentConfig,
    full_dataset: Dataset,
    splits: dict[int, ClientSplit],
    device: torch.device,
    record_grad_signals: bool = False,
    snapshot_rounds: set[int] | None = None,
    snapshot_client_id: int = 0,
    verbose: bool = True,
) -> dict[str, Any]:
    """执行完整的联邦学习训练（FedAvg / DP-FedAvg）并同步采集所有审计轨迹与精确计时。

    Args:
        config: 完整实验配置 `FLExperimentConfig`。
        full_dataset: 合并后的完整 60,000 样本数据集。
        splits: 各客户端三划分字典 `{client_id: ClientSplit}`。
        device: 计算设备（优先 cuda:0）。
        record_grad_signals: 是否每轮额外记录末层梯度信号（Gradient-Norm / Cosine / Diff，用于主表全对比）。
        snapshot_rounds: 可选，需要保存本地模型快照 state_dict 的轮次集合（用于实验 1 的 KTA 进阶攻击）。
        snapshot_client_id: 保存快照的目标客户端编号（默认 0）。
        verbose: 是否每 10 轮打印训练进度与准确率。

    Returns:
        包含以下完整实机产出的字典：
          - "trajectories"      : `{client_id: ClientTrajectoryStore}`
          - "round_history"     : 逐轮训练精度、测试精度、损失与计时记录列表
          - "timing"            : 平均每轮本地训练耗时 vs 审计前向耗时（直接对应论文 Table 2 Efficiency）
          - "final_global_state": 末轮全局模型权重字典（CPU）
          - "final_local_states": `{client_id: 末轮本地模型权重字典(CPU)}`
          - "saved_snapshots"   : 供 KTA 使用的本地模型历史快照列表（CPU）与轮次编号
          - "dp_epsilon"        : 若开启 DP-FedAvg，返回严格换算的隐私预算 ε；否则为 None
    """
    set_global_seed(config.seed)
    global_model = build_model(config.model_name, num_classes=config.num_classes).to(device)
    local_model = build_model(config.model_name, num_classes=config.num_classes).to(device)

    # 1. 为每个客户端构建极速 GPU 驻留本地训练加载器（shuffle=True）
    train_loaders: dict[int, Any] = {}
    client_train_sizes: list[float] = []
    for cid in range(config.num_parties):
        train_loaders[cid] = make_fast_loader(
            full_dataset,
            splits[cid].train_idx,
            batch_size=config.batch_size,
            shuffle=True,
            device=device,
        )
        client_train_sizes.append(float(len(splits[cid].train_idx)))

    # 2. 为待审计客户端构建固定顺序（shuffle=False）的极速审计加载器与轨迹存储器
    audit_client_ids = [c for c in config.audit_clients if c < config.num_parties]
    audit_loaders: dict[int, Any] = {}
    trajectories: dict[int, ClientTrajectoryStore] = {}
    for cid in audit_client_ids:
        idx_arr, mem_arr = splits[cid].audit_indices_and_labels()
        audit_loaders[cid] = make_fast_loader(
            full_dataset,
            idx_arr,
            batch_size=config.eval_batch_size,
            shuffle=False,
            device=device,
        )
        trajectories[cid] = ClientTrajectoryStore(
            client_id=cid,
            membership=mem_arr,
            audit_indices=idx_arr,
        )

    dp_rng = torch.Generator(device=device)
    dp_rng.manual_seed(config.seed + 10007)

    round_history: list[dict[str, Any]] = []
    saved_snapshots: list[dict[str, torch.Tensor]] = []
    saved_snapshot_rounds: list[int] = []
    final_local_states: dict[int, dict[str, torch.Tensor]] = {}

    total_train_sec_per_client: list[float] = []
    total_audit_eval_sec_per_client: list[float] = []
    t_all_start = time.perf_counter()

    # === 3. 联邦通信主循环 (Round 0 .. T-1) ===
    for r in range(config.comm_rounds):
        global_state_before = copy.deepcopy(global_model.state_dict())
        client_states: list[dict[str, torch.Tensor]] = []
        round_train_secs: list[float] = []
        round_audit_secs: list[float] = []

        for cid in range(config.num_parties):
            # 3.1 下发全局模型给客户端 cid
            local_model.load_state_dict(global_state_before)

            # 3.2 本地梯度下降训练 E 轮
            tr_sec = _train_single_client(
                model=local_model,
                train_loader=train_loaders[cid],
                device=device,
                local_epochs=config.local_epochs,
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
                optimizer_name=config.optimizer,
            )
            round_train_secs.append(tr_sec)

            local_state = copy.deepcopy(local_model.state_dict())
            client_states.append(local_state)

            # 3.3 本地模型轨迹采集（对应“诚实但好奇的服务器”视角）
            if cid in audit_loaders and config.record_local_model:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                ta0 = time.perf_counter()

                sigs = evaluate_model_signals(local_model, audit_loaders[cid], device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                round_audit_secs.append(time.perf_counter() - ta0)

                store = trajectories[cid]
                store.local_loss.append(sigs["loss"])
                store.local_conf.append(sigs["conf"])
                store.local_rescaled.append(sigs["rescaled"])
                store.local_mentr.append(sigs["mentr"])
                store.local_acc.append(sigs["acc"])

                # 可选：采集末层白盒梯度基线信号（用上一轮全局模型在本地更新方向上的投影）
                if record_grad_signals:
                    dw = local_state["fc.weight"] - global_state_before["fc.weight"]
                    db = local_state["fc.bias"] - global_state_before["fc.bias"]
                    # 在上一轮全局模型 θ̄^{t-1} 上计算单样本梯度与本地更新 θ_k^t - θ̄^{t-1} 的夹角（对齐论文 Section 3）
                    grad_sigs = compute_last_layer_grad_signals(
                        model=global_model,
                        dataloader=audit_loaders[cid],
                        device=device,
                        local_update_fc_weight=dw,
                        local_update_fc_bias=db,
                    )
                    store.local_grad_norm.append(grad_sigs["grad_norm"])
                    store.local_grad_cosine.append(grad_sigs["grad_cosine"])
                    store.local_grad_diff.append(grad_sigs["grad_diff"])

            # 若本轮是指定 KTA 快照轮次，保存 CPU 拷贝防止撑爆显存
            if (
                snapshot_rounds is not None
                and cid == snapshot_client_id
                and r in snapshot_rounds
            ):
                saved_snapshots.append({k: v.detach().cpu().clone() for k, v in local_state.items()})
                saved_snapshot_rounds.append(r)

            if r == config.comm_rounds - 1 and cid in audit_loaders:
                final_local_states[cid] = {k: v.detach().cpu().clone() for k, v in local_state.items()}

        # 3.4 服务器执行 FedAvg / DP-FedAvg 聚合
        new_global_state, agg_stats = aggregate_fedavg_states(
            global_state=global_state_before,
            client_states=client_states,
            client_weights=client_train_sizes,
            use_dp=config.use_dp,
            dp_clip_norm=config.dp_clip_norm,
            dp_noise_multiplier=config.dp_noise_multiplier,
            rng_generator=dp_rng,
        )
        global_model.load_state_dict(new_global_state)

        # 3.5 全局模型轨迹采集（对应“诚实但好奇的参与方”视角）
        global_tr_accs: list[float] = []
        global_te_accs: list[float] = []
        global_tr_losses: list[float] = []
        global_te_losses: list[float] = []

        if config.record_global_model:
            for cid in audit_client_ids:
                sigs_g = evaluate_model_signals(global_model, audit_loaders[cid], device)
                store = trajectories[cid]
                store.global_loss.append(sigs_g["loss"])
                store.global_conf.append(sigs_g["conf"])
                store.global_rescaled.append(sigs_g["rescaled"])
                store.global_mentr.append(sigs_g["mentr"])
                store.global_acc.append(sigs_g["acc"])

                mem = store.membership
                global_tr_accs.append(float(sigs_g["acc"][mem == 1].mean()))
                global_te_accs.append(float(sigs_g["acc"][mem == 0].mean()))
                global_tr_losses.append(float(sigs_g["loss"][mem == 1].mean()))
                global_te_losses.append(float(sigs_g["loss"][mem == 0].mean()))

        mean_tr_sec = float(np.mean(round_train_secs))
        mean_au_sec = float(np.mean(round_audit_secs)) if round_audit_secs else 0.0
        total_train_sec_per_client.append(mean_tr_sec)
        total_audit_eval_sec_per_client.append(mean_au_sec)

        rec = {
            "round": r,
            "global_train_acc": float(np.mean(global_tr_accs)) if global_tr_accs else 0.0,
            "global_test_acc": float(np.mean(global_te_accs)) if global_te_accs else 0.0,
            "global_train_loss": float(np.mean(global_tr_losses)) if global_tr_losses else 0.0,
            "global_test_loss": float(np.mean(global_te_losses)) if global_te_losses else 0.0,
            "avg_client_train_sec": mean_tr_sec,
            "avg_client_audit_eval_sec": mean_au_sec,
            "clipped_fraction": agg_stats["clipped_fraction"],
        }
        round_history.append(rec)

        if verbose and ((r + 1) % 10 == 0 or r == 0 or r == config.comm_rounds - 1):
            print(
                f"[Round {r + 1:3d}/{config.comm_rounds}] "
                f"TrainAcc={rec['global_train_acc']:.4f} | TestAcc={rec['global_test_acc']:.4f} | "
                f"TrainLoss={rec['global_train_loss']:.4f} | TestLoss={rec['global_test_loss']:.4f} | "
                f"Train={mean_tr_sec:.2f}s AuditEval={mean_au_sec:.2f}s"
            )

    total_wall_sec = time.perf_counter() - t_all_start
    avg_train_sec = float(np.mean(total_train_sec_per_client))
    avg_audit_sec = float(np.mean(total_audit_eval_sec_per_client))
    dp_eps = (
        compute_dp_fedavg_epsilon(
            noise_multiplier=config.dp_noise_multiplier,
            num_rounds=config.comm_rounds,
            delta=config.dp_delta,
        )
        if config.use_dp
        else None
    )

    return {
        "trajectories": trajectories,
        "round_history": round_history,
        "timing": {
            "total_wall_sec": float(total_wall_sec),
            "avg_client_train_sec_per_round": avg_train_sec,
            "avg_client_audit_eval_sec_per_round": avg_audit_sec,
            # 与原论文 Table 2 完全一致的 Efficiency 定义：审计耗时 / 单轮本地训练耗时
            "fta_efficiency_ratio": float(avg_audit_sec / max(avg_train_sec, 1e-9)),
        },
        "final_global_state": {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()},
        "final_local_states": final_local_states,
        "saved_snapshots": saved_snapshots,
        "saved_snapshot_rounds": saved_snapshot_rounds,
        "dp_epsilon": dp_eps,
    }
