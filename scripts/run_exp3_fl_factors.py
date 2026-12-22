"""实验 3：联邦学习系统因素与模型结构敏感性分析（客户端数 K、Non-IID 异构度 β、模型容量）。

【小白导读——现实中的联邦学习千差万别，哪些系统设置最容易导致隐私大泄露？】
本脚本严格对应原论文 Section 5.4 的三组核心系统实验（Figure 4, Figure 5, Figure 6 & Table 9），
全部在真实 CIFAR-10 数据集上用 RTX 5070 Ti GPU 实跑：
  1. **实验 3A（参与方数量 K 敏感性，对应 Figure 4）**：
     对比 K ∈ {4, 10, 20} 个客户端（总数据量 60,000 固定，K 越大每个客户端本地数据越少、
     但服务器聚合稀释作用越强），观察 Local 与 Global 两种视角下隐私风险如何变化！
  2. **实验 3B（Non-IID 数据异构度 β 敏感性，对应 Figure 5 & Table 9）**：
     在 K = 10 客户端上对比 Dirichlet(β) 划分：β ∈ {0.1, 0.5, 1.0} 与 IID。
     重点量化**跨客户端的隐私风险方差（Standard Deviation across parties）**——验证原论文发现：
     数据越异构（Non-IID），不同机构面临的隐私风险差异越悬殊，一刀切防御根本行不通！
  3. **实验 3C（模型复杂度/参数量敏感性，对应 Figure 6）**：
     对比 `CNN-16`、`CNN-32`、`CNN-64`、`ResNet-56` 四种容量递增的神经网络架构，
     直观验证“模型参数越多、过拟合记忆能力越强，FTA 抓出成员的能力越强”这一核心定律！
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
from src.models import build_model, count_parameters
from src.privacy_auditor import run_efficient_auditing_suite

RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _summarize_setting(
    cfg: FLExperimentConfig,
    full_ds: Any,
    device: Any,
    label: str,
) -> dict[str, Any]:
    """跑完一组联邦配置并汇总所有被审计客户端在 Local & Global 视角下的均值与方差。"""
    print(f"\n>>> [实验 3 | {label}] K={cfg.num_parties}, part={cfg.partitioning}(a={cfg.dirichlet_alpha}), "
          f"model={cfg.model_name}, rounds={cfg.comm_rounds}")
    splits = create_federated_splits(
        targets=full_ds.targets,
        num_parties=cfg.num_parties,
        partitioning=cfg.partitioning,
        dirichlet_alpha=cfg.dirichlet_alpha,
        train_ratio=cfg.train_ratio,
        test_ratio=cfg.test_ratio,
        seed=cfg.seed,
    )
    fl_out = run_federated_training(
        config=cfg,
        full_dataset=full_ds,
        splits=splits,
        device=device,
        record_grad_signals=False,
        verbose=False,
    )

    key_algs = ["01-Loss", "Fed-Loss", "Back-Front-Ratio", "FTA (loss)", "FTA (confidence)", "FTA (logit)"]
    out: dict[str, Any] = {
        "label": label,
        "num_parties": cfg.num_parties,
        "partitioning": cfg.partitioning,
        "dirichlet_alpha": cfg.dirichlet_alpha,
        "model_name": cfg.model_name,
        "model_params": count_parameters(build_model(cfg.model_name, num_classes=cfg.num_classes)),
        "avg_train_samples_per_party": float(np.mean([len(splits[c].train_idx) for c in range(cfg.num_parties)])),
        "final_train_acc": fl_out["round_history"][-1]["global_train_acc"],
        "final_test_acc": fl_out["round_history"][-1]["global_test_acc"],
        "local": {},
        "global": {},
    }

    for scope in ("local", "global"):
        per_alg_auc: dict[str, list[float]] = {a: [] for a in key_algs}
        per_alg_tpr05: dict[str, list[float]] = {a: [] for a in key_algs}
        per_alg_tpr1: dict[str, list[float]] = {a: [] for a in key_algs}
        per_alg_tpr2: dict[str, list[float]] = {a: [] for a in key_algs}

        for cid in fl_out["trajectories"]:
            store = fl_out["trajectories"][cid]
            mat = store.to_matrices(scope)
            suite = run_efficient_auditing_suite(
                mat["loss"], mat["conf"], mat["rescaled"], mat["mentr"], store.membership
            )
            for a in key_algs:
                per_alg_auc[a].append(suite[a]["auc"])
                per_alg_tpr05[a].append(suite[a]["tpr_at_0.5_fpr"])
                per_alg_tpr1[a].append(suite[a]["tpr_at_1_fpr"])
                per_alg_tpr2[a].append(suite[a]["tpr_at_2_fpr"])

        for a in key_algs:
            out[scope][a] = {
                "auc_mean": float(np.mean(per_alg_auc[a])),
                "auc_std": float(np.std(per_alg_auc[a])),
                "tpr_05_mean": float(np.mean(per_alg_tpr05[a])),
                "tpr_05_std": float(np.std(per_alg_tpr05[a])),
                "tpr_1_mean": float(np.mean(per_alg_tpr1[a])),
                "tpr_1_std": float(np.std(per_alg_tpr1[a])),
                "tpr_2_mean": float(np.mean(per_alg_tpr2[a])),
                "tpr_2_std": float(np.std(per_alg_tpr2[a])),
                "per_client_tpr_2": [float(v) for v in per_alg_tpr2[a]],
            }

    fc_loc = out["local"]["FTA (confidence)"]
    fc_glb = out["global"]["FTA (confidence)"]
    print(
        f"  -> TestAcc={out['final_test_acc']:.4f} | "
        f"Global FTA(conf): AUC={fc_glb['auc_mean']:.3f}, TPR@2%={fc_glb['tpr_2_mean']*100:.2f}%±{fc_glb['tpr_2_std']*100:.2f}% | "
        f"Local FTA(conf): AUC={fc_loc['auc_mean']:.3f}, TPR@2%={fc_loc['tpr_2_mean']*100:.2f}%±{fc_loc['tpr_2_std']*100:.2f}%"
    )
    return out


def main() -> None:
    device = get_device()
    set_global_seed(0)
    full_ds, num_classes = load_full_dataset("cifar10", data_root=str(ROOT_DIR / "data"))

    # === 3A. 客户端数量 K 敏感性（45 轮，CIFAR-10 IID） ===
    party_results: list[dict[str, Any]] = []
    for k in [4, 10, 20]:
        audit_ids = tuple(range(min(k, 8)))  # 最多审计前 8 个客户端统计均值与方差
        cfg = FLExperimentConfig(
            dataset="cifar10",
            model_name="resnet56",
            num_classes=num_classes,
            seed=0,
            num_parties=k,
            partitioning="iid",
            comm_rounds=45,
            eval_batch_size=1024,
            audit_clients=audit_ids,
        )
        party_results.append(_summarize_setting(cfg, full_ds, device, label=f"K={k} (IID)"))

    # === 3B. Non-IID 异构度 β 敏感性（K=10, 45 轮，Dirichlet β ∈ {0.1, 0.5, 1.0} + IID） ===
    noniid_results: list[dict[str, Any]] = []
    for part_mode, alpha_val, lbl in [
        ("dirichlet", 0.1, "Dir(0.1)"),
        ("dirichlet", 0.5, "Dir(0.5)"),
        ("dirichlet", 1.0, "Dir(1.0)"),
        ("iid", 1.0, "IID"),
    ]:
        cfg = FLExperimentConfig(
            dataset="cifar10",
            model_name="resnet56",
            num_classes=num_classes,
            seed=0,
            num_parties=10,
            partitioning=part_mode,
            dirichlet_alpha=alpha_val,
            comm_rounds=45,
            eval_batch_size=1024,
            audit_clients=tuple(range(10)),
        )
        noniid_results.append(_summarize_setting(cfg, full_ds, device, label=lbl))

    # === 3C. 模型结构/容量敏感性（K=4, 45 轮，CNN-16 / CNN-32 / CNN-64 / ResNet-56，复现 Figure 6） ===
    model_results: list[dict[str, Any]] = []
    for m_name, lbl in [
        ("cnn16", "CNN-16"),
        ("cnn32", "CNN-32"),
        ("cnn64", "CNN-64"),
        ("resnet56", "ResNet-56"),
    ]:
        cfg = FLExperimentConfig(
            dataset="cifar10",
            model_name=m_name,
            num_classes=num_classes,
            seed=0,
            num_parties=4,
            partitioning="iid",
            comm_rounds=45,
            eval_batch_size=1024,
            audit_clients=(0, 1, 2, 3),
        )
        model_results.append(_summarize_setting(cfg, full_ds, device, label=lbl))

    payload = {
        "party_count_sensitivity": party_results,
        "non_iid_sensitivity": noniid_results,
        "model_architecture_sensitivity": model_results,
    }
    out_path = RESULTS_DIR / "exp3_fl_factors.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[保存成功] {out_path}")


if __name__ == "__main__":
    main()
