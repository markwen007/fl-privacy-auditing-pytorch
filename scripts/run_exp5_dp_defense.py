"""实验 5：隐私防御对抗评估——L2 正则化与客户端级差分隐私 DP-FedAvg 的效用-隐私权衡。

【小白导读——测出隐私泄露之后，怎么防？防住了之后模型还准不准？】
原论文 Section 1 提出了一个非常深刻的观点：
  “传统做法是不管三七二十一，对所有客户端全程套上强差分隐私（一刀切防御），结果把模型精度毁了；
   而有了高效实时审计器 FTA，参与方可以随时量化自己当前的真实泄露水位，再按需施加防御！”
本实验直接呼应《区块链与隐私计算》课程的“差分隐私 (Differential Privacy)”主线，
在真实 CIFAR-10（K=4, ResNet-56, 60 轮）上系统对比 7 种防御配置：
  1. 无防御基线 (`wd=1e-5, DP=Off`)
  2. 中度 L2 权重衰减 (`wd=1e-3`) — 通过抑制过拟合来间接减轻记忆
  3. 强 L2 权重衰减 (`wd=5e-3`)
  4. 仅 L2 梯度/更新裁剪 (`DP-FedAvg, C=1.5, σ=0.0`)
  5. 轻度 DP-FedAvg (`C=1.5, σ=0.02`)
  6. 中度 DP-FedAvg (`C=1.5, σ=0.05`)
  7. 强力 DP-FedAvg (`C=1.5, σ=0.10`) 与极强 DP-FedAvg (`C=1.5, σ=0.25`)

每一档都完整记录：
  - 理论 RDP 隐私预算 ε（在 δ=1e-5 下严格由 `compute_dp_fedavg_epsilon` 算出）；
  - 模型效用（Global Test Accuracy）；
  - 实证隐私风险（FTA confidence / loss 以及 01-Loss 在 Local & Global 视角下的 AUC、TPR@0.5%FPR、TPR@1%FPR）。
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

from src.config import FLExperimentConfig, get_device, set_global_seed
from src.data_partition import create_federated_splits, load_full_dataset
from src.fl_trainer import run_federated_training
from src.privacy_auditor import run_efficient_auditing_suite

RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    device = get_device()
    set_global_seed(0)
    full_ds, num_classes = load_full_dataset("cifar10", data_root=str(ROOT_DIR / "data"))
    splits = create_federated_splits(
        targets=full_ds.targets,
        num_parties=4,
        partitioning="iid",
        train_ratio=0.3,
        test_ratio=0.3,
        seed=0,
    )

    defense_specs = [
        {"name": "No Defense (Baseline)", "use_dp": False, "wd": 1e-5, "clip": 0.0, "sigma": 0.0},
        {"name": "L2 Reg (wd=1e-3)", "use_dp": False, "wd": 1e-3, "clip": 0.0, "sigma": 0.0},
        {"name": "L2 Reg (wd=5e-3)", "use_dp": False, "wd": 5e-3, "clip": 0.0, "sigma": 0.0},
        {"name": "Update Clipping (C=1.5)", "use_dp": True, "wd": 1e-5, "clip": 1.5, "sigma": 0.0},
        {"name": "DP-FedAvg (σ=0.02)", "use_dp": True, "wd": 1e-5, "clip": 1.5, "sigma": 0.02},
        {"name": "DP-FedAvg (σ=0.05)", "use_dp": True, "wd": 1e-5, "clip": 1.5, "sigma": 0.05},
        {"name": "DP-FedAvg (σ=0.10)", "use_dp": True, "wd": 1e-5, "clip": 1.5, "sigma": 0.10},
        {"name": "DP-FedAvg (σ=0.25)", "use_dp": True, "wd": 1e-5, "clip": 1.5, "sigma": 0.25},
    ]

    print("=" * 72)
    print("[实验 5] 启动 L2 正则化与 DP-FedAvg 防御效用-隐私权衡实验 (CIFAR-10, 45 轮)")
    print("=" * 72)

    records: list[dict[str, Any]] = []
    for spec in defense_specs:
        cfg = FLExperimentConfig(
            dataset="cifar10",
            model_name="resnet56",
            num_classes=num_classes,
            seed=0,
            num_parties=4,
            partitioning="iid",
            comm_rounds=45,
            eval_batch_size=1024,
            weight_decay=float(spec["wd"]),
            use_dp=bool(spec["use_dp"]),
            dp_clip_norm=float(spec["clip"]) if spec["use_dp"] else 1.0,
            dp_noise_multiplier=float(spec["sigma"]),
            dp_delta=1e-5,
            audit_clients=(0, 1, 2, 3),
        )
        fl_out = run_federated_training(
            config=cfg,
            full_dataset=full_ds,
            splits=splits,
            device=device,
            record_grad_signals=False,
            verbose=False,
        )

        # 汇总 4 客户端均值（分别统计 Global 与 Local 两种视角）
        summary: dict[str, Any] = {
            "name": spec["name"],
            "use_dp": spec["use_dp"],
            "weight_decay": spec["wd"],
            "dp_clip_norm": spec["clip"],
            "dp_sigma": spec["sigma"],
            "dp_epsilon": None if (fl_out["dp_epsilon"] is None or np.isinf(fl_out["dp_epsilon"])) else float(fl_out["dp_epsilon"]),
            "train_acc": float(fl_out["round_history"][-1]["global_train_acc"]),
            "test_acc": float(fl_out["round_history"][-1]["global_test_acc"]),
            "gen_gap": float(
                fl_out["round_history"][-1]["global_train_acc"]
                - fl_out["round_history"][-1]["global_test_acc"]
            ),
            "global": {},
            "local": {},
        }

        for scope in ("global", "local"):
            for alg in ("01-Loss", "FTA (loss)", "FTA (confidence)"):
                aucs, tpr05s, tpr1s = [], [], []
                for cid in cfg.audit_clients:
                    store = fl_out["trajectories"][cid]
                    mat = store.to_matrices(scope)
                    suite = run_efficient_auditing_suite(
                        mat["loss"], mat["conf"], mat["rescaled"], mat["mentr"], store.membership
                    )
                    aucs.append(suite[alg]["auc"])
                    tpr05s.append(suite[alg]["tpr_at_0.5_fpr"])
                    tpr1s.append(suite[alg]["tpr_at_1_fpr"])
                summary[scope][alg] = {
                    "auc": float(np.mean(aucs)),
                    "tpr_at_0.5_fpr": float(np.mean(tpr05s)),
                    "tpr_at_1_fpr": float(np.mean(tpr1s)),
                }

        records.append(summary)
        eps_str = f"{summary['dp_epsilon']:.1f}" if summary["dp_epsilon"] is not None else "inf"
        g_fta = summary["global"]["FTA (confidence)"]
        l_fta = summary["local"]["FTA (confidence)"]
        print(
            f"  {spec['name']:<24} | eps={eps_str:>7} | TestAcc={summary['test_acc']*100:5.2f}% | "
            f"Global FTA: AUC={g_fta['auc']:.3f} @1%={g_fta['tpr_at_1_fpr']*100:5.2f}% | "
            f"Local FTA: AUC={l_fta['auc']:.3f} @1%={l_fta['tpr_at_1_fpr']*100:5.2f}%"
        )

    payload = {
        "dataset": "cifar10",
        "comm_rounds": 45,
        "num_parties": 4,
        "dp_delta": 1e-5,
        "defenses": records,
    }
    out_path = RESULTS_DIR / "exp5_dp_defense.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[保存成功] {out_path}")


if __name__ == "__main__":
    main()
