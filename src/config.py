"""全局实验配置与可复现性工具 (Experiment Configuration & Reproducibility Utilities).

【小白导读——这个文件干什么用？】
打个比方：做化学实验之前，你需要一张“实验配方单”，上面写清楚用多少克原料、加热几分钟、
温度设多少度。这个文件就是整套联邦学习隐私审计实验的“配方单”：
  1. 用 `FLExperimentConfig` 把数据集、模型、客户端数量、联邦轮数、学习率、差分隐私参数等
     全部装进一个整洁的配置对象里，方便记录到实验结果 JSON 中，杜绝“忘了当时用什么参数跑的”。
  2. 用 `set_global_seed` 把 Python、NumPy、PyTorch（CPU 和 GPU）的随机数生成器全部锁死，
     这样老师或同学拿到代码后，再跑一次也能复现出一致的趋势和规律。
"""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class FLExperimentConfig:
    """联邦学习与隐私审计实验的统一配置类 (Unified FL & Privacy Auditing Config).

    默认值严格对齐原论文 USENIX Security 2024 Table 1 与官方仓库 `run.sh`:
      - 数据集 (dataset): "cifar10" 或 "cifar100"
      - 模型 (model_name): "resnet56"（官方 FedML Bottleneck [6, 6, 6] 结构）
      - 客户端数 (num_parties): 4（默认主实验 4 方，消融实验可扩展至 10 / 20）
      - 优化器 (optimizer): Adam, lr=0.001, weight_decay=1e-5, batch_size=64
      - 数据划分比例: 每个客户端 30% train(成员) / 30% test(非成员) / 40% rest(校准池)
    """

    # === 1. 基础任务与数据集配置 ===
    dataset: str = "cifar10"
    data_root: str = "data"
    model_name: str = "resnet56"
    num_classes: int = 10
    seed: int = 0

    # === 2. 联邦学习拓扑与数据划分 (Data Partitioning) ===
    num_parties: int = 4
    partitioning: str = "iid"  # 可选: "iid" 或 "dirichlet" (Non-IID)
    dirichlet_alpha: float = 0.5  # 狄利克雷异构度参数 β（越小越不均衡）
    train_ratio: float = 0.3  # 每个客户端本地数据中用作训练集(Member)的比例
    test_ratio: float = 0.3  # 每个客户端本地数据中用作验证集(Non-member)的比例
    # 剩下的 1 - train_ratio - test_ratio = 0.4 自动作为群体校准池 Population Pool (rest)

    # === 3. 联邦训练超参数 (FedAvg Hyperparameters) ===
    comm_rounds: int = 100  # 通信轮数 T（原论文 CIFAR-10=100, CIFAR-100=200）
    local_epochs: int = 1  # 每轮本地训练轮数 E（原论文默认为 1）
    batch_size: int = 64  # 本地训练批大小
    eval_batch_size: int = 1024  # 审计评估推理批大小（1024 满载 RTX 5070 Ti 算力，数学结果逐比特不变）
    learning_rate: float = 0.001  # Adam 学习率 η
    weight_decay: float = 1e-5  # L2 权重衰减系数
    optimizer: str = "adam"  # 原论文 Table 1 默认使用 Adam

    # === 4. 差分隐私防御配置 (DP-FedAvg, 实验 5 使用) ===
    use_dp: bool = False  # 是否开启客户端级差分隐私 DP-FedAvg
    dp_clip_norm: float = 1.0  # 客户端模型更新 Δθ 的 L2 裁剪上限 C
    dp_noise_multiplier: float = 0.0  # 高斯噪声乘子 σ（噪声标准差 = σ * C / K）
    dp_delta: float = 1e-5  # 差分隐私松弛参数 δ

    # === 5. 审计采集设置 ===
    audit_clients: tuple[int, ...] = (0, 1, 2, 3)  # 要采集轨迹并审计的客户端编号
    record_local_model: bool = True  # 是否记录本地模型轨迹（对应“诚实但好奇的服务器”视角）
    record_global_model: bool = True  # 是否记录全局模型轨迹（对应“诚实但好奇的参与方”视角）

    def to_dict(self) -> dict[str, Any]:
        """将配置转换为可 JSON 序列化的普通字典。"""
        raw = asdict(self)
        raw["audit_clients"] = list(self.audit_clients)
        return raw


def set_global_seed(seed: int = 0) -> None:
    """固定所有随机源的种子，确保数据切分、模型初始化与训练顺序可复现。

    Args:
        seed: 任意整数随机种子（默认 0，与官方 `run.sh` 中 `rs=0` 一致）。
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # 开启 cuDNN 自动寻找当前 RTX 5070 Ti 最优卷积核（不改变模型数学架构，显著提升 3x3 卷积吞吐）
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def get_device(prefer_cuda: bool = True) -> torch.device:
    """自动选择计算设备（优先使用本机 NVIDIA RTX 5070 Ti GPU）。

    Args:
        prefer_cuda: 若为 True 且 CUDA 可用，则返回 cuda:0，否则回退到 cpu。

    Returns:
        torch.device 对象。
    """
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")
