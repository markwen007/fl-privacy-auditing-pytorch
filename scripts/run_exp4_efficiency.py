"""实验 4：本机 RTX 5070 Ti GPU 审计效率、开销倍率与显存占用实测基准。

【小白导读——为什么论文把“Efficient（高效）”放进标题第一位？】
很多同学读完 FTA 会觉得“斜率公式这么简单，有什么了不起？”
本实验在你的 **NVIDIA RTX 5070 Ti Laptop GPU** 上真刀真枪做精确秒表实测（严格使用 `torch.cuda.synchronize()`
消除异步发射误差），直接把不同隐私审计方案的单轮耗时摆到同一张台面上比拼：
  1. **基准（1.0×）**：标准 FedAvg 单客户端本地训练 1 个 Epoch（4,500 张 CIFAR-10 图片，ResNet-56）耗时；
  2. **FTA 在线审计**：
     - 额外前向评估（只需推理验证集/校准池，且训练集指标本就在监控中顺带算出）；
     - 纯斜率向量化计算（15,000 样本 × 100 轮矩阵斜率计算仅需 **几毫秒**！）；
  3. **Merlin (PETS 21)**：对每个审计样本加 100 次高斯噪声前向推理；
  4. **白盒逐样本梯度 (Gradient-Norm / Cosine / Diff, Nasr S&P 19 & Li ICLR 23)**：
     实测真实逐样本 `loss.backward()` 耗时并精确核算 15,000 张样本单轮总耗时；
  5. **参考模型类攻击 (LiRA / Distillation / KTA, M=16 参考模型在线微调)**：
     实测单轮微调 1 个参考模型（含/不含 KL 蒸馏）的 GPU 耗时并核算 16 个参考模型单轮开销！
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import get_device, set_global_seed
from src.data_partition import create_iid_splits, load_full_dataset, make_fast_loader
from src.metrics_signals import (
    benchmark_naive_per_sample_grad_time,
    compute_merlin_signal,
    evaluate_model_signals,
)
from src.models import build_model
from src.privacy_auditor import compute_trend_slope

RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _measure_gpu_peak_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))


def main() -> None:
    device = get_device()
    set_global_seed(0)
    full_ds, num_classes = load_full_dataset("cifar10", data_root=str(ROOT_DIR / "data"))
    splits = create_iid_splits(full_ds.targets, num_parties=4, train_ratio=0.3, test_ratio=0.3, seed=0)
    c0 = splits[0]
    audit_idx, _ = c0.audit_indices_and_labels()  # 15,000 samples (4500 train + 4500 test + 6000 rest)

    train_loader = make_fast_loader(full_ds, c0.train_idx, batch_size=64, shuffle=True, device=device)
    audit_loader = make_fast_loader(full_ds, audit_idx, batch_size=256, shuffle=False, device=device)
    # 与原论文一致：本地训练时 train 信号可复用，真正额外前向成本是 non-member (test+rest = 10,500)
    nonmem_idx = np.concatenate([c0.test_idx, c0.rest_idx])
    nonmem_loader = make_fast_loader(full_ds, nonmem_idx, batch_size=256, shuffle=False, device=device)

    model = build_model("resnet56", num_classes=num_classes).to(device)
    teacher = build_model("resnet56", num_classes=num_classes).to(device)
    teacher.eval()
    opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

    print("=" * 72)
    print(f"[实验 4] 本机 GPU ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) 审计效率精准实测")
    print("=" * 72)

    # 1. 热身 + 实测标准 FedAvg 单客户端 1 个 Epoch 本地训练耗时（重复 3 轮取均值）
    train_times: list[float] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for ep in range(4):
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device, dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        if ep > 0:  # 丢弃第 0 轮冷启动
            train_times.append(dt)
    train_sec = float(np.mean(train_times))
    train_peak_mb = _measure_gpu_peak_mb(device)
    print(f"  1. Local Training (1 Epoch, 4500 samples) : {train_sec:.4f} s (Peak VRAM: {train_peak_mb:.1f} MB)")

    # 2. 实测 FTA 单轮在线审计额外开销（non-member 前向评估 + 15000x100 轨迹斜率向量化计算）
    #    ⚠️ 先热身 1 次消除 batch_size=256 下首次 eval() 触发 cuDNN benchmark 寻优的冷启动开销！
    _ = evaluate_model_signals(model, nonmem_loader, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    eval_times: list[float] = []
    for _rep in range(5):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        _ = evaluate_model_signals(model, nonmem_loader, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        eval_times.append(time.perf_counter() - t0)
    fta_eval_sec = float(np.mean(eval_times))
    fta_peak_mb = _measure_gpu_peak_mb(device)

    # 纯 FTA 线性斜率计算耗时（15,000 样本 × 100 轮）
    dummy_traj = np.random.default_rng(0).random((len(audit_idx), 100))
    t_s0 = time.perf_counter()
    for _ in range(10):
        _ = compute_trend_slope(dummy_traj)
    fta_slope_cpu_sec = (time.perf_counter() - t_s0) / 10.0
    fta_total_sec = fta_eval_sec + fta_slope_cpu_sec
    print(
        f"  2. FTA Online Auditing (eval + slope)     : {fta_total_sec:.4f} s "
        f"(Ratio = {fta_total_sec / train_sec:.2f}x | Slope CPU = {fta_slope_cpu_sec * 1000:.2f} ms)"
    )

    # 3. 实测 Merlin (M=100 次高斯扰动前向推理，全 15,000 样本)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _, merlin_sec = compute_merlin_signal(model, audit_loader, device, num_perturbations=100, noise_std=0.01, seed=0)
    merlin_peak_mb = _measure_gpu_peak_mb(device)
    print(
        f"  3. Merlin (100 perturbations, 15000 imgs) : {merlin_sec:.2f} s "
        f"(Ratio = {merlin_sec / train_sec:.1f}x | Peak VRAM: {merlin_peak_mb:.1f} MB)"
    )

    # 4. 实测白盒逐样本 Autograd 梯度（实测 128 个样本并严格线性外推至 15,000 样本）
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    bench_batch = next(iter(DataLoader(Subset(full_ds, audit_idx[:128].tolist()), batch_size=128, shuffle=False)))
    grad_bench = benchmark_naive_per_sample_grad_time(
        model, bench_batch, device, total_audit_samples=len(audit_idx)
    )
    grad_full_sec = grad_bench["extrapolated_full_round_sec"]
    grad_peak_mb = _measure_gpu_peak_mb(device)
    print(
        f"  4. Per-Sample Gradient (Autograd, 15000)  : {grad_full_sec:.2f} s "
        f"(Ratio = {grad_full_sec / train_sec:.1f}x | {grad_bench['per_sample_ms']:.2f} ms/sample)"
    )

    # 5. 实测 LiRA (16 参考模型在线微调，无蒸馏) 与 KTA (16 参考模型在线微调 + KL 蒸馏)
    ref_loader = make_fast_loader(full_ds, c0.train_idx, batch_size=64, shuffle=True, device=device)
    # 5a. 单个参考模型无蒸馏微调 1 轮 + 评估
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    model.train()
    for xb, yb in ref_loader:
        xb, yb = xb.to(device), yb.to(device, dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xb), yb)
        loss.backward()
        opt.step()
    _ = evaluate_model_signals(model, audit_loader, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    lira_1ref_sec = time.perf_counter() - t0
    lira_16ref_sec = lira_1ref_sec * 16.0
    lira_peak_mb = _measure_gpu_peak_mb(device)
    print(
        f"  5. LiRA (16 ref models, online fine-tune) : {lira_16ref_sec:.2f} s "
        f"(Ratio = {lira_16ref_sec / train_sec:.1f}x | 1 ref = {lira_1ref_sec:.3f}s)"
    )

    # 5b. 单个参考模型带 KL 蒸馏微调 1 轮 + 评估 (KTA)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    model.train()
    for xb, yb in ref_loader:
        xb, yb = xb.to(device), yb.to(device, dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        s_logits = model(xb)
        ce = F.cross_entropy(s_logits, yb)
        with torch.no_grad():
            t_probs = F.softmax(teacher(xb) / 2.0, dim=1)
        kd = F.kl_div(F.log_softmax(s_logits / 2.0, dim=1), t_probs, reduction="batchmean") * 4.0
        (0.2 * ce + 0.8 * kd).backward()
        opt.step()
    _ = evaluate_model_signals(model, audit_loader, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    kta_1ref_sec = time.perf_counter() - t0
    kta_16ref_sec = kta_1ref_sec * 16.0
    kta_peak_mb = _measure_gpu_peak_mb(device)
    print(
        f"  6. KTA (16 ref models + KL distil)        : {kta_16ref_sec:.2f} s "
        f"(Ratio = {kta_16ref_sec / train_sec:.1f}x | 1 ref = {kta_1ref_sec:.3f}s)"
    )

    payload: dict[str, Any] = {
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "torch_version": torch.__version__,
            "dataset": "CIFAR-10 (ResNet-56, 4500 train / 15000 total audit samples)",
        },
        "baseline_local_train_sec": train_sec,
        "methods": [
            {
                "name": "Local Training (1 Epoch)",
                "sec_per_round": train_sec,
                "efficiency_ratio": 1.0,
                "peak_vram_mb": train_peak_mb,
                "note": "单客户端标准 FedAvg 本地训练 1 轮基准",
            },
            {
                "name": "FTA (Online Slope Audit)",
                "sec_per_round": fta_total_sec,
                "eval_sec": fta_eval_sec,
                "slope_cpu_ms": fta_slope_cpu_sec * 1000.0,
                "efficiency_ratio": fta_total_sec / train_sec,
                "peak_vram_mb": fta_peak_mb,
                "note": "仅需前向评估非成员集 + 毫秒级矩阵斜率计算，零重训",
            },
            {
                "name": "LiRA (16 Ref Models)",
                "sec_per_round": lira_16ref_sec,
                "efficiency_ratio": lira_16ref_sec / train_sec,
                "peak_vram_mb": lira_peak_mb,
                "note": "每轮在线微调 16 个参考模型 (8 IN + 8 OUT)",
            },
            {
                "name": "KTA (16 Ref + KL Distil)",
                "sec_per_round": kta_16ref_sec,
                "efficiency_ratio": kta_16ref_sec / train_sec,
                "peak_vram_mb": kta_peak_mb,
                "note": "每轮在线微调 16 个带 KL 散度蒸馏正则的参考模型",
            },
            {
                "name": "Merlin (100 Perturbations)",
                "sec_per_round": merlin_sec,
                "efficiency_ratio": merlin_sec / train_sec,
                "peak_vram_mb": merlin_peak_mb,
                "note": "每样本 100 次高斯噪声扰动前向推理",
            },
            {
                "name": "Per-Sample Gradient (Nasr/Li)",
                "sec_per_round": grad_full_sec,
                "efficiency_ratio": grad_full_sec / train_sec,
                "peak_vram_mb": grad_peak_mb,
                "per_sample_ms": grad_bench["per_sample_ms"],
                "note": "逐样本反向传播计算单样本梯度范数/余弦相似度",
            },
        ],
        "speedup_fta_vs_grad": grad_full_sec / fta_total_sec,
        "speedup_fta_vs_merlin": merlin_sec / fta_total_sec,
        "speedup_fta_vs_kta16": kta_16ref_sec / fta_total_sec,
    }

    out_path = RESULTS_DIR / "exp4_efficiency.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[保存成功] {out_path}")
    print(
        f"  ==> FTA 相对白盒逐样本梯度加速 {payload['speedup_fta_vs_grad']:.1f}x，"
        f"相对 Merlin 加速 {payload['speedup_fta_vs_merlin']:.1f}x，"
        f"相对 KTA(16) 加速 {payload['speedup_fta_vs_kta16']:.1f}x！"
    )


if __name__ == "__main__":
    main()
