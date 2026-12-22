"""实验 2：轨迹建模多项式阶数、群体校准集大小、观察窗口与采样步长消融实验。

【小白导读——这个脚本验证原论文 Section 5.4 最关键的 3 个设计决策！】
直接使用实验 1 真实跑出并保存的 CIFAR-10 (100 轮) 与 CIFAR-100 (150 轮) 轨迹文件
（`results/exp1_cifar10_c0_traj.npz` 与 `results/exp1_cifar100_c0_traj.npz`），零重复训练、秒级完成：
  1. **消融 2A（多项式阶数对比，复现原论文 Figure 3）**：
     对比 1 次线性斜率 (Linear) vs 2 次 (Quadratic) vs 3 次 (Cubic) vs 4 次 (Quartic) 多项式拟合，
     验证为什么越复杂的曲线拟合反而对随机梯度波动过拟合、导致审计性能暴跌！
  2. **消融 2B（群体校准集大小敏感性，复现原论文 Table 4）**：
     把非成员校准池从 6000 条逐步缩减到 4000 / 2000 / 1000 / 500 / 300 / 100 条（每档重复 5 次抽样取均值±标准差），
     验证原论文实用性发现：仅需约 500 条无标注/验证样本即可精准校准阈值 τ！
  3. **消融 2C（观察时间窗口 & 采样步长 Stride 敏感性）**：
     - 窗口对比：前期 (0~30%)、中期 (30~70%)、后期 (50~100%)、全周期 (0~100%)；
     - 步长对比：每 1 轮 / 每 2 轮 / 每 5 轮 / 每 10 轮记录一次信号，量化存储/计算进一步压缩的边界。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluation import evaluate_population_attack
from src.privacy_auditor import (
    compute_polynomial_trend_signal,
    compute_trend_slope,
    run_efficient_auditing_suite,
)

RESULTS_DIR = ROOT_DIR / "results"


def run_ablations_for_dataset(dataset_name: str) -> dict[str, Any]:
    """针对单个数据集的真实保存轨迹执行三大消融分析。"""
    npz_path = RESULTS_DIR / f"exp1_{dataset_name}_c0_traj.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"未找到实验 1 轨迹文件: {npz_path}，请先运行 run_exp1_main_and_kta.py")

    data = np.load(npz_path)
    membership = data["membership"]
    loc_loss = data["local_loss"]
    loc_conf = data["local_conf"]
    loc_resc = data["local_rescaled"]
    loc_mentr = data["local_mentr"]
    glb_conf = data["global_conf"]
    glb_loss = data["global_loss"]
    total_rounds = loc_loss.shape[1]

    print(f"\n[实验 2] 开始 {dataset_name.upper()} 轨迹消融分析 (N={len(membership)}, T={total_rounds})")

    # === 2A. 多项式拟合阶数消融 (Linear / Quadratic / Cubic / Quartic，对齐 Figure 3) ===
    poly_results: dict[str, Any] = {}
    degree_names = {1: "Linear (Slope)", 2: "Quadratic (deg=2)", 3: "Cubic (deg=3)", 4: "Quartic (deg=4)"}
    for deg, label in degree_names.items():
        # 在 loss 轨迹上拟合 1~4 次多项式（对齐原论文 Section 5.4 "on the loss history"）
        sig_loss = compute_polynomial_trend_signal(loc_loss, degree=deg)
        # 取正向与反向中的最优 AUC（高次项最高阶系数符号可能随偶数/奇数次翻转，给高次多项式最公平的评估！）
        res_low = evaluate_population_attack(sig_loss, membership, lower_is_member=True)
        res_high = evaluate_population_attack(sig_loss, membership, lower_is_member=False)
        best_res = res_low if res_low["auc"] >= res_high["auc"] else res_high

        # 同时在 -conf 轨迹上测一次
        sig_conf = compute_polynomial_trend_signal(-loc_conf, degree=deg)
        c_low = evaluate_population_attack(sig_conf, membership, lower_is_member=True)
        c_high = evaluate_population_attack(sig_conf, membership, lower_is_member=False)
        best_c = c_low if c_low["auc"] >= c_high["auc"] else c_high

        poly_results[label] = {
            "degree": deg,
            "loss_auc": best_res["auc"],
            "loss_tpr_05": best_res["tpr_at_0.5_fpr"],
            "loss_tpr_1": best_res["tpr_at_1_fpr"],
            "loss_fpr_curve": best_res["fpr_curve"],
            "loss_tpr_curve": best_res["tpr_curve"],
            "conf_auc": best_c["auc"],
            "conf_tpr_05": best_c["tpr_at_0.5_fpr"],
            "conf_tpr_1": best_c["tpr_at_1_fpr"],
            "conf_fpr_curve": best_c["fpr_curve"],
            "conf_tpr_curve": best_c["tpr_curve"],
        }
        print(
            f"  [Poly deg={deg}] Loss AUC={best_res['auc']:.4f} (@1%={best_res['tpr_at_1_fpr']*100:.2f}%) | "
            f"Conf AUC={best_c['auc']:.4f} (@1%={best_c['tpr_at_1_fpr']*100:.2f}%)"
        )

    # === 2B. 校准集大小敏感性 (Population Pool Size，对齐 Table 4) ===
    pop_total = int((membership == -1).sum())
    pop_sizes = [s for s in [100, 300, 500, 1000, 2000, 4000, pop_total] if s <= pop_total]
    slope_glb_conf = compute_trend_slope(-glb_conf)
    slope_loc_conf = compute_trend_slope(-loc_conf)
    pop_results: list[dict[str, Any]] = []
    for psz in pop_sizes:
        g_tprs_05, g_tprs_1, g_aucs = [], [], []
        l_tprs_05, l_tprs_1, l_aucs = [], [], []
        n_repeats = 1 if psz == pop_total else 5
        for rep in range(n_repeats):
            rg = evaluate_population_attack(
                slope_glb_conf, membership, lower_is_member=True, pop_subsample_size=psz, seed=100 + rep
            )
            rl = evaluate_population_attack(
                slope_loc_conf, membership, lower_is_member=True, pop_subsample_size=psz, seed=100 + rep
            )
            g_tprs_05.append(rg["tpr_at_0.5_fpr"])
            g_tprs_1.append(rg["tpr_at_1_fpr"])
            g_aucs.append(rg["auc"])
            l_tprs_05.append(rl["tpr_at_0.5_fpr"])
            l_tprs_1.append(rl["tpr_at_1_fpr"])
            l_aucs.append(rl["auc"])

        pop_results.append(
            {
                "pop_size": int(psz),
                "global_auc_mean": float(np.mean(g_aucs)),
                "global_tpr_05_mean": float(np.mean(g_tprs_05)),
                "global_tpr_05_std": float(np.std(g_tprs_05)),
                "global_tpr_1_mean": float(np.mean(g_tprs_1)),
                "local_auc_mean": float(np.mean(l_aucs)),
                "local_tpr_05_mean": float(np.mean(l_tprs_05)),
                "local_tpr_05_std": float(np.std(l_tprs_05)),
                "local_tpr_1_mean": float(np.mean(l_tprs_1)),
            }
        )
        print(
            f"  [PopSize={psz:4d}] Global TPR@0.5%={np.mean(g_tprs_05)*100:5.2f}%±{np.std(g_tprs_05)*100:.2f}% | "
            f"Local TPR@0.5%={np.mean(l_tprs_05)*100:5.2f}%±{np.std(l_tprs_05)*100:.2f}%"
        )

    # === 2C. 观察窗口与采样步长 Stride 消融 ===
    windows = [
        ("Early (0-30%)", 0, int(0.3 * total_rounds)),
        ("Mid (30-70%)", int(0.3 * total_rounds), int(0.7 * total_rounds)),
        ("Late (50-100%)", int(0.5 * total_rounds), total_rounds),
        ("Full (0-100%)", 0, total_rounds),
    ]
    window_results: list[dict[str, Any]] = []
    for w_label, st, ed in windows:
        suite = run_efficient_auditing_suite(
            loc_loss, loc_conf, loc_resc, loc_mentr, membership, start_round=st, end_round=ed
        )
        window_results.append(
            {
                "window": w_label,
                "start_round": st,
                "end_round": ed,
                "fta_conf_auc": suite["FTA (confidence)"]["auc"],
                "fta_conf_tpr_05": suite["FTA (confidence)"]["tpr_at_0.5_fpr"],
                "fta_conf_tpr_1": suite["FTA (confidence)"]["tpr_at_1_fpr"],
                "fta_loss_auc": suite["FTA (loss)"]["auc"],
                "fta_loss_tpr_1": suite["FTA (loss)"]["tpr_at_1_fpr"],
            }
        )

    stride_results: list[dict[str, Any]] = []
    for stride in [1, 2, 5, 10]:
        suite = run_efficient_auditing_suite(
            loc_loss, loc_conf, loc_resc, loc_mentr, membership,
            start_round=0, end_round=total_rounds, sample_stride=stride,
        )
        n_points = len(range(0, total_rounds, stride))
        stride_results.append(
            {
                "stride": stride,
                "num_snapshots": n_points,
                "storage_reduction_ratio": float(n_points / total_rounds),
                "fta_conf_auc": suite["FTA (confidence)"]["auc"],
                "fta_conf_tpr_05": suite["FTA (confidence)"]["tpr_at_0.5_fpr"],
                "fta_conf_tpr_1": suite["FTA (confidence)"]["tpr_at_1_fpr"],
                "fta_loss_auc": suite["FTA (loss)"]["auc"],
                "fta_loss_tpr_1": suite["FTA (loss)"]["tpr_at_1_fpr"],
            }
        )
        print(
            f"  [Stride={stride:2d}, snapshots={n_points:3d}] "
            f"FTA(conf) AUC={suite['FTA (confidence)']['auc']:.4f}, "
            f"TPR@1%={suite['FTA (confidence)']['tpr_at_1_fpr']*100:.2f}%"
        )

    return {
        "dataset": dataset_name,
        "total_rounds": total_rounds,
        "polynomial_ablation": poly_results,
        "population_size_ablation": pop_results,
        "window_ablation": window_results,
        "stride_ablation": stride_results,
    }


def main() -> None:
    out = {
        "cifar10": run_ablations_for_dataset("cifar10"),
        "cifar100": run_ablations_for_dataset("cifar100"),
    }
    out_path = RESULTS_DIR / "exp2_ablations.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[保存成功] {out_path}")


if __name__ == "__main__":
    main()
