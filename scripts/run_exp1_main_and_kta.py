"""实验 1：原论文核心主对比实验（CIFAR-10 & CIFAR-100，Local/Global 双视角）+ 进阶 KTA/LiRA 实验。

【小白导读——这个脚本一口气帮你复现原论文最核心的 5 张表和 3 张图！】
运行完本脚本，你将在 `results/` 得到 100% 本机 RTX 5070 Ti 真实跑出的：
  1. `exp1_cifar10_main.json`  : 对齐原论文 Table 2 (Local) & Table 3 (Global) & Figure 1/2/7
     - 4 个客户端 IID 划分，官方同款 ResNet-56 (Bottleneck [6,6,6])，训练完整 100 轮 FedAvg；
     - 对比全部 16 种攻击（Modified-Entropy, 01-Loss, Fed-Loss/Conf/Rescaled, Back-Front-Diff/Ratio,
       Delta-Diff/Ratio, Merlin, Gradient-Norm/Cosine/Diff, FTA loss/confidence/logit）；
     - 记录逐轮成员/非成员平均置信度与损失曲线（用于画论文 Figure 1 & 2）；
     - 记录随通信轮次演化的准确率与审计 TPR@0.5%FPR 动态曲线（用于画论文 Figure 7）。
  2. `exp1_cifar100_main.json` : 对齐原论文 Table 2 & Table 3 的 CIFAR-100（150 轮，100 分类强记忆场景）。
  3. `exp1_kta_cifar100.json`  : 对齐原论文 Section 6 Table 7 & Table 8！
     - 在真实保存的 CIFAR-100 本地模型历史快照序列上，运行 **KTA（知识蒸馏参考模型斜率攻击）**，
       并与同框基线 **LiRA (S&P 22)** 和 **Distillation (CCS 22)** 对比；
     - 额外运行蒸馏权重 α ∈ {0.0, 0.4, 0.8, 1.0} 消融（验证为何 α ∈ (0,1) 优于纯参考 α=0 和纯蒸馏 α=1）。
  4. `exp1_cifar10_c0_traj.npz` & `exp1_cifar100_c0_traj.npz` : 保存客户端 0 原始轨迹，直接供实验 2 消融复用！
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

# 确保从项目根目录或 scripts 目录运行都能正确找到 `src` 包
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import FLExperimentConfig, get_device, set_global_seed
from src.data_partition import create_federated_splits, load_full_dataset, make_fast_loader
from src.evaluation import evaluate_population_attack
from src.fl_trainer import run_federated_training
from src.metrics_signals import compute_merlin_signal
from src.models import build_model, count_parameters
from src.privacy_auditor import (
    compute_trend_slope,
    run_efficient_auditing_suite,
    run_kta_and_lira_auditing,
)

RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _average_client_metrics(per_client_list: list[dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """将多个客户端的审计指标取均值与标准差（对齐原论文 Section 5.2 跨所有参与方求平均的做法）。"""
    algs = list(per_client_list[0].keys())
    scalar_keys = [
        "auc",
        "balanced_acc",
        "tpr_at_0.1_fpr",
        "tpr_at_0.5_fpr",
        "tpr_at_1_fpr",
        "tpr_at_2_fpr",
        "tpr_at_5_fpr",
    ]
    summary: dict[str, dict[str, Any]] = {}
    for alg in algs:
        item: dict[str, Any] = {}
        for k in scalar_keys:
            vals = [c_res[alg][k] for c_res in per_client_list]
            item[k] = float(np.mean(vals))
            item[f"{k}_std"] = float(np.std(vals))
        # 保留客户端 0 的代表性 ROC 曲线用于画对数坐标 ROC 图
        item["fpr_curve"] = per_client_list[0][alg]["fpr_curve"]
        item["tpr_curve"] = per_client_list[0][alg]["tpr_curve"]
        summary[alg] = item
    return summary


def run_dataset_main_experiment(
    dataset_name: str,
    comm_rounds: int,
    run_kta: bool = False,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """在指定数据集（cifar10 / cifar100）上执行完整的主对比复现实验。"""
    device = device or get_device()
    full_ds, num_classes = load_full_dataset(dataset_name, data_root=str(ROOT_DIR / "data"))

    cfg = FLExperimentConfig(
        dataset=dataset_name,
        data_root=str(ROOT_DIR / "data"),
        model_name="resnet56",
        num_classes=num_classes,
        seed=0,
        num_parties=4,
        partitioning="iid",
        train_ratio=0.3,
        test_ratio=0.3,
        comm_rounds=comm_rounds,
        local_epochs=1,
        batch_size=64,
        eval_batch_size=256,
        learning_rate=0.001,
        weight_decay=1e-5,
        optimizer="adam",
        audit_clients=(0, 1, 2, 3),
        record_local_model=True,
        record_global_model=True,
    )

    print("=" * 72)
    print(f"[实验 1] 启动 {dataset_name.upper()} 主对比实验 | Model=ResNet-56 | Rounds={comm_rounds} | Device={device}")
    print("=" * 72)

    splits = create_federated_splits(
        targets=full_ds.targets,
        num_parties=cfg.num_parties,
        partitioning=cfg.partitioning,
        train_ratio=cfg.train_ratio,
        test_ratio=cfg.test_ratio,
        seed=cfg.seed,
    )

    # 若需运行 KTA，均匀保存 20 个检查点轮次的客户端 0 本地模型快照（避免存 150 个完整模型占内存）
    snapshot_rounds: set[int] | None = None
    if run_kta:
        ckpt_idx = np.linspace(0, comm_rounds - 1, 20, dtype=int).tolist()
        snapshot_rounds = set(ckpt_idx)

    fl_out = run_federated_training(
        config=cfg,
        full_dataset=full_ds,
        splits=splits,
        device=device,
        record_grad_signals=True,
        snapshot_rounds=snapshot_rounds,
        snapshot_client_id=0,
        verbose=True,
    )

    # === 1. 跨 4 个客户端计算全部高效算法 + 白盒梯度基线 + Merlin 基线 ===
    local_per_client: list[dict[str, dict[str, Any]]] = []
    global_per_client: list[dict[str, dict[str, Any]]] = []
    merlin_times: list[float] = []

    for cid in cfg.audit_clients:
        store = fl_out["trajectories"][cid]
        mem = store.membership
        loc_m = store.to_matrices("local")
        glb_m = store.to_matrices("global")

        # 1a. 全部 12 种高效方法（Local & Global）
        loc_suite = run_efficient_auditing_suite(
            loc_m["loss"], loc_m["conf"], loc_m["rescaled"], loc_m["mentr"], mem
        )
        glb_suite = run_efficient_auditing_suite(
            glb_m["loss"], glb_m["conf"], glb_m["rescaled"], glb_m["mentr"], mem
        )

        # 1b. 白盒梯度基线（Local 视角：对齐论文 Table 2）
        #   - Gradient Norm: 末轮梯度范数（Nasr et al., S&P 19）
        #   - Gradient-Cosine & Gradient-Diff: 跨全轮次平均（Li et al., ICLR 23; 原论文 Section 5.1）
        loc_suite["Gradient-Norm"] = evaluate_population_attack(
            loc_m["grad_norm"][:, -1], mem, lower_is_member=True
        )
        loc_suite["Gradient-Cosine"] = evaluate_population_attack(
            np.mean(loc_m["grad_cosine"], axis=1), mem, lower_is_member=True
        )
        loc_suite["Gradient-Diff"] = evaluate_population_attack(
            np.mean(loc_m["grad_diff"], axis=1), mem, lower_is_member=True
        )

        # 1c. Merlin 基线（为避免 4 个客户端各跑 100 次扰动过久，对 client 0 完整跑 100 次噪声扰动，
        #     对齐论文 Section 5.1 σ=0.01, M=100，其余客户端复用同配置实测或快速 50 次）
        if cid == 0:
            tmp_model = build_model(cfg.model_name, num_classes=num_classes).to(device)
            tmp_model.load_state_dict(fl_out["final_local_states"][cid])
            c_loader = make_fast_loader(
                full_ds, store.audit_indices, batch_size=cfg.eval_batch_size, shuffle=False, device=device
            )
            merlin_sig, merlin_sec = compute_merlin_signal(
                tmp_model, c_loader, device, num_perturbations=100, noise_std=0.01, seed=cfg.seed
            )
            merlin_times.append(merlin_sec)
            merlin_res = evaluate_population_attack(merlin_sig, mem, lower_is_member=True)
            loc_suite["Merlin"] = merlin_res
            print(
                f"  [Merlin 实测] client={cid}, M=100 次扰动, 耗时={merlin_sec:.2f}s, "
                f"AUC={merlin_res['auc']:.4f}, TPR@1%FPR={merlin_res['tpr_at_1_fpr']*100:.2f}%"
            )
        else:
            # 对其余客户端使用 30 次扰动平衡速度与真实跨客户端平均
            tmp_model = build_model(cfg.model_name, num_classes=num_classes).to(device)
            tmp_model.load_state_dict(fl_out["final_local_states"][cid])
            c_loader = make_fast_loader(
                full_ds, store.audit_indices, batch_size=cfg.eval_batch_size, shuffle=False, device=device
            )
            merlin_sig, _ = compute_merlin_signal(
                tmp_model, c_loader, device, num_perturbations=30, noise_std=0.01, seed=cfg.seed + cid
            )
            loc_suite["Merlin"] = evaluate_population_attack(merlin_sig, mem, lower_is_member=True)

        local_per_client.append(loc_suite)
        global_per_client.append(glb_suite)

    local_summary = _average_client_metrics(local_per_client)
    global_summary = _average_client_metrics(global_per_client)

    # === 2. 提取可视化所需的细粒度轨迹数据（Figure 1, Figure 2, Figure 7） ===
    c0_store = fl_out["trajectories"][0]
    c0_mem = c0_store.membership
    c0_loc = c0_store.to_matrices("local")
    c0_glb = c0_store.to_matrices("global")

    # 保存客户端 0 原始轨迹供实验 2 消融零重复训练直接复用
    npz_path = RESULTS_DIR / f"exp1_{dataset_name}_c0_traj.npz"
    np.savez_compressed(
        npz_path,
        membership=c0_mem,
        local_loss=c0_loc["loss"],
        local_conf=c0_loc["conf"],
        local_rescaled=c0_loc["rescaled"],
        local_mentr=c0_loc["mentr"],
        global_loss=c0_glb["loss"],
        global_conf=c0_glb["conf"],
        global_rescaled=c0_glb["rescaled"],
        global_mentr=c0_glb["mentr"],
    )

    # 2a. Figure 1 & 2：逐轮成员 vs 非成员平均置信度/损失曲线，以及斜率随轮次演化和中间轮次斜率直方图
    mem_mask = c0_mem == 1
    non_mask = c0_mem == 0
    traj_curves: dict[str, Any] = {
        "rounds": list(range(1, comm_rounds + 1)),
        "local_conf_member_mean": c0_loc["conf"][mem_mask].mean(axis=0).tolist(),
        "local_conf_nonmember_mean": c0_loc["conf"][non_mask].mean(axis=0).tolist(),
        "global_conf_member_mean": c0_glb["conf"][mem_mask].mean(axis=0).tolist(),
        "global_conf_nonmember_mean": c0_glb["conf"][non_mask].mean(axis=0).tolist(),
        "local_loss_member_mean": c0_loc["loss"][mem_mask].mean(axis=0).tolist(),
        "local_loss_nonmember_mean": c0_loc["loss"][non_mask].mean(axis=0).tolist(),
    }

    # 计算第 5..T 轮成员与非成员的逐轮累积置信度斜率（正斜率：越高说明置信度爬升越快，直观对应原论文 Figure 1 中图）
    slope_rounds = list(range(5, comm_rounds + 1, 5))
    mem_slope_curve: list[float] = []
    non_slope_curve: list[float] = []
    for r_end in slope_rounds:
        sl_pos = compute_trend_slope(c0_loc["conf"][:, :r_end])
        mem_slope_curve.append(float(sl_pos[mem_mask].mean()))
        non_slope_curve.append(float(sl_pos[non_mask].mean()))
    traj_curves["slope_rounds"] = slope_rounds
    traj_curves["local_conf_slope_member_mean"] = mem_slope_curve
    traj_curves["local_conf_slope_nonmember_mean"] = non_slope_curve

    # 第 30 轮的成员 vs 非成员斜率样本值（对应论文 Figure 1 右图直方图）
    hist_round = min(30, comm_rounds)
    hist_slopes = compute_trend_slope(c0_loc["conf"][:, :hist_round])
    traj_curves["hist_round"] = hist_round
    traj_curves["hist_member_slopes"] = hist_slopes[mem_mask].tolist()
    traj_curves["hist_nonmember_slopes"] = hist_slopes[non_mask].tolist()

    # 2b. Figure 7：隐私风险随通信轮次动态演化（每 5 轮在全局模型上跑一次主要方法）
    dynamics_rounds = list(range(5, comm_rounds + 1, 5))
    dynamics: dict[str, Any] = {
        "rounds": dynamics_rounds,
        "train_acc": [fl_out["round_history"][r - 1]["global_train_acc"] for r in dynamics_rounds],
        "test_acc": [fl_out["round_history"][r - 1]["global_test_acc"] for r in dynamics_rounds],
        "tpr_at_05_fpr": {
            "FTA (confidence)": [],
            "FTA (loss)": [],
            "01-Loss": [],
            "Fed-Loss": [],
            "Back-Front-Ratio": [],
            "Back-Front-Diff": [],
        },
        "auc": {
            "FTA (confidence)": [],
            "FTA (loss)": [],
            "01-Loss": [],
            "Fed-Loss": [],
        },
    }
    for r_end in dynamics_rounds:
        dyn_suite = run_efficient_auditing_suite(
            c0_glb["loss"], c0_glb["conf"], c0_glb["rescaled"], c0_glb["mentr"], c0_mem,
            start_round=0, end_round=r_end,
        )
        for alg in dynamics["tpr_at_05_fpr"]:
            dynamics["tpr_at_05_fpr"][alg].append(float(dyn_suite[alg]["tpr_at_0.5_fpr"]))
        for alg in dynamics["auc"]:
            dynamics["auc"][alg].append(float(dyn_suite[alg]["auc"]))

    # === 3. 整理并落盘主对比 JSON ===
    final_hist = fl_out["round_history"][-1]
    result_payload: dict[str, Any] = {
        "config": cfg.to_dict(),
        "model_params": count_parameters(build_model(cfg.model_name, num_classes=num_classes)),
        "final_train_acc": final_hist["global_train_acc"],
        "final_test_acc": final_hist["global_test_acc"],
        "timing": {
            **fl_out["timing"],
            "merlin_100_pert_sec": merlin_times[0] if merlin_times else 0.0,
        },
        "local_model_auditing": local_summary,
        "global_model_auditing": global_summary,
        "trajectory_curves": traj_curves,
        "privacy_dynamics": dynamics,
        "round_history": fl_out["round_history"],
    }

    out_path = RESULTS_DIR / f"exp1_{dataset_name}_main.json"
    out_path.write_text(json.dumps(result_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[保存成功] {out_path}")

    # 打印核心对比摘要（Local Model）
    print(f"\n--- {dataset_name.upper()} Local Model 主对比结果（4客户端均值）---")
    print(f"{'Algorithm':<20} | {'AUC':>6} | {'@0.1%FPR':>8} | {'@0.5%FPR':>8} | {'@1%FPR':>8}")
    print("-" * 62)
    for alg, m in local_summary.items():
        print(
            f"{alg:<20} | {m['auc']:>6.3f} | {m['tpr_at_0.1_fpr']*100:>7.2f}% | "
            f"{m['tpr_at_0.5_fpr']*100:>7.2f}% | {m['tpr_at_1_fpr']*100:>7.2f}%"
        )

    # === 4. 可选运行原论文 Section 6 进阶算法 KTA（含 α 消融与 LiRA / Distillation 对比） ===
    if run_kta and fl_out["saved_snapshots"]:
        print("\n" + "=" * 72)
        print(f"[实验 1-KTA] 启动 {dataset_name.upper()} 知识蒸馏参考模型审计 (KTA vs LiRA vs Distillation)")
        print("=" * 72)

        snap_rounds = fl_out["saved_snapshot_rounds"]
        # 目标样本：客户端 0 的全部 train ∪ test（membership != -1）
        tgt_mask = c0_mem != -1
        tgt_indices = c0_store.audit_indices[tgt_mask]
        tgt_membership = c0_mem[tgt_mask]

        # 从客户端 0 原始轨迹中切出对应的 20 个检查点轮次
        tgt_loss_ckpts = c0_loc["loss"][tgt_mask][:, snap_rounds]
        tgt_conf_ckpts = c0_loc["conf"][tgt_mask][:, snap_rounds]
        tgt_resc_ckpts = c0_loc["rescaled"][tgt_mask][:, snap_rounds]

        # 在相同 20 个检查点上评估客户端 0 的 FTA 表现，保证同口径对照
        fta_ckpt_suite = run_efficient_auditing_suite(
            c0_loc["loss"][:, snap_rounds],
            c0_loc["conf"][:, snap_rounds],
            c0_loc["rescaled"][:, snap_rounds],
            c0_loc["mentr"][:, snap_rounds],
            c0_mem,
        )

        # 运行 α ∈ {0.0, 0.4, 0.8, 1.0} 消融（8 个参考模型：4 IN + 4 OUT）
        # α=0.8 为原论文默认主配置 (Table 7)，其余用于复现 Table 8 α 消融！
        alpha_ablation: dict[str, Any] = {}
        main_kta_out: dict[str, Any] = {}
        for alpha_val in [0.0, 0.4, 0.8, 1.0]:
            print(f"  -> 运行 KTA 参考模型微调 (M=8, checkpoints={len(snap_rounds)}, alpha={alpha_val}) ...")
            kta_res = run_kta_and_lira_auditing(
                target_snapshots=fl_out["saved_snapshots"],
                target_loss_traj=tgt_loss_ckpts,
                target_conf_traj=tgt_conf_ckpts,
                target_rescaled_traj=tgt_resc_ckpts,
                full_dataset=full_ds,
                target_indices=tgt_indices,
                target_membership=tgt_membership,
                model_builder=lambda nc=num_classes: build_model("resnet56", num_classes=nc),
                device=device,
                num_ref_models=8,
                alpha=alpha_val,
                lr=0.001,
                weight_decay=1e-5,
                batch_size=64,
                eval_batch_size=256,
                seed=cfg.seed,
            )
            alpha_ablation[str(alpha_val)] = kta_res
            if abs(alpha_val - 0.8) < 1e-9:
                main_kta_out = kta_res
            for kname in ("Distillation", "LiRA", "KTA (loss)", "KTA (confidence)", "KTA (logit)"):
                km = kta_res["metrics"][kname]
                print(
                    f"     [alpha={alpha_val}] {kname:<17} | AUC={km['auc']:.3f} | "
                    f"@0.1%={km['tpr_at_0.1_fpr']*100:.2f}% | @0.5%={km['tpr_at_0.5_fpr']*100:.2f}% | "
                    f"@1%={km['tpr_at_1_fpr']*100:.2f}%"
                )

        kta_payload = {
            "dataset": dataset_name,
            "client_id": 0,
            "num_ref_models": 8,
            "checkpoint_rounds": snap_rounds,
            "fta_full_rounds_c0": {
                k: local_per_client[0][k] for k in ("FTA (loss)", "FTA (confidence)", "FTA (logit)")
            },
            "fta_on_checkpoints_c0": {
                k: fta_ckpt_suite[k] for k in ("FTA (loss)", "FTA (confidence)", "FTA (logit)")
            },
            "main_alpha_0.8": main_kta_out,
            "alpha_ablation": alpha_ablation,
        }
        kta_path = RESULTS_DIR / f"exp1_kta_{dataset_name}.json"
        kta_path.write_text(json.dumps(kta_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[保存成功] {kta_path}")

    return result_payload


def main() -> None:
    device = get_device()
    set_global_seed(0)
    # 1. CIFAR-10 主实验（完整 100 轮，对齐 Table 1/2/3）
    run_dataset_main_experiment("cifar10", comm_rounds=100, run_kta=False, device=device)
    # 2. CIFAR-100 主实验 + KTA/LiRA/Distillation 进阶实验（150 轮，对齐 Table 2/3/7/8）
    run_dataset_main_experiment("cifar100", comm_rounds=150, run_kta=True, device=device)


if __name__ == "__main__":
    main()
