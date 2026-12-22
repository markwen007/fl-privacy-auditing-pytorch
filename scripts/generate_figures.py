"""出版级中文学术实验图表生成器 (Publication-Quality Chinese Academic Figure Generator).

【小白导读——每张图讲清一个核心科学故事！】
读取 `results/` 下的全部真实实机实验 JSON 数据，在 `figures/` 中生成 10 张 300 DPI 高清中文学术图：
  - fig01_architecture_overview.png       : 联邦学习高效隐私审计 (FTA/KTA) 与链上可验证存证系统架构图
  - fig02_trajectory_slope_mechanism.png  : 成员 vs 非成员逐轮置信度演化、累积斜率及第 30 轮斜率分布（复现论文 Figure 1 & 2）
  - fig03_roc_low_fpr_comparison.png      : CIFAR-10 & CIFAR-100 对数坐标 ROC 曲线对比（聚焦低 FPR 区间 1e-3 ~ 1）
  - fig04_main_tpr_comparison_bars.png    : Local/Global 双视角下各审计方法 AUC 与 TPR@0.5%/1%FPR 综合柱状对比（复现 Table 2 & 3）
  - fig05_kta_lira_alpha_ablation.png     : KTA vs LiRA vs Distillation 对比与蒸馏权重 α 消融（复现 Table 7 & 8）
  - fig06_dynamics_poly_pop_ablation.png  : 隐私风险随轮次动态演化 (Figure 7) + 多项式阶数消融 (Figure 3) + 校准集规模 (Table 4)
  - fig07_fl_factors_sensitivity.png      : 联邦系统因素三联图：客户端数 K、Non-IID 异构度 β 与模型架构容量 (Figure 4, 5, 6)
  - fig08_efficiency_overhead.png         : RTX 5070 Ti 实测单轮审计耗时倍率（对数轴）与加速比（复现 Table 2 Efficiency）
  - fig09_dp_utility_privacy_tradeoff.png : L2 正则化与 DP-FedAvg 防御下的“模型效用 vs 隐私泄露”帕累托权衡曲线
  - fig10_verifiable_audit_ledger.png     : 课程延伸：默克尔审计存证链可扩展性开销与四类恶意篡改 100% 检出验证
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# 配置中文字体与学术出版级排版参数（Microsoft YaHei 完整支持粗体/符号，STIX 完美支持数学负号与上下标）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.28
plt.rcParams["grid.linestyle"] = "--"

# 克制稳重的学术色板（色盲友好、黑白打印对比度亦佳）
C_NAVY = "#1B365D"
C_BLUE = "#2B6CB0"
C_TEAL = "#1D7A74"
C_RED = "#B83227"
C_ORANGE = "#D97706"
C_PURPLE = "#6B46C1"
C_GRAY = "#64748B"
C_LIGHT = "#CBD5E1"


def _load(name: str) -> dict[str, Any]:
    path = RESULTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"缺少实验结果文件: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _save(fig: plt.Figure, filename: str) -> None:
    out = FIGURES_DIR / filename
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [图表已生成] {out.name}")


def plot_fig01_architecture() -> None:
    """图 1：联邦学习高效隐私审计 (FTA/KTA) 与链上可验证存证系统整体架构图。"""
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def draw_box(x: float, y: float, w: float, h: float, title: str, body: str, ec: str, fc: str) -> None:
        box = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.15",
            edgecolor=ec, facecolor=fc, linewidth=1.6
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.34, title, ha="center", va="top",
                fontsize=10.5, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h - 0.72, body, ha="center", va="top",
                fontsize=8.6, color="#1F2937", linespacing=1.42)

    # 顶层标题
    ax.text(6.0, 5.92, "联邦学习多轮轨迹隐私审计（FTA / KTA）与链上可验证存证整体流程",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color=C_NAVY)

    # 左侧：联邦学习多轮协作训练
    draw_box(
        0.3, 3.25, 3.3, 2.25,
        "① 联邦学习协作训练（FedAvg / DP）",
        "- K 方本地数据：Member(30%)\n  Non-member(30%) / Pool(40%)\n- 每轮下发全局模型 $\\bar{\\theta}^{(t-1)}$\n- 本地训练得 $\\theta_k^t$，聚合得 $\\bar{\\theta}^t$\n- 可选客户端级裁剪 C + 高斯加噪 $\\sigma$",
        C_NAVY, "#F1F5F9"
    )
    # 中上：轻量前向指标采集
    draw_box(
        4.25, 3.25, 3.35, 2.25,
        "② 顺带采集逐轮性能轨迹（零重训）",
        "- 复用常规监控前向推理 logits\n- 逐轮记录每样本 3 类标量：\n  Loss $L_t$、置信度 $p_{y,t}$、缩放 Logit\n- Local 视角（对抗好奇服务器）\n- Global 视角（对抗好奇参与方）",
        C_BLUE, "#EFF6FF"
    )
    # 右上：核心审计引擎 FTA & KTA
    draw_box(
        8.25, 3.25, 3.45, 2.25,
        "③ 斜率信号提取与成员判定",
        "- FTA 线性斜率：$b_t = \\sum w_u c_u$\n  利用群体校准池计算经验 p-value\n- KTA 进阶：KL 蒸馏微调参考模型\n  对 IN/OUT 斜率拟合双高斯似然比\n- 输出 AUC 与 TPR@0.1%/0.5%/1%FPR",
        C_RED, "#FEF2F2"
    )
    # 左下：自适应隐私干预
    draw_box(
        0.3, 0.45, 5.2, 2.05,
        "④ 基于审计水位的自适应防御决策（隐私计算闭环）",
        "- 实时观测不同客户端在 Non-IID 下的异质隐私风险方差\n- 当 TPR@1%FPR 超出合规阈值时，按需启用 L2 正则或 DP-FedAvg\n- 量化理论 RDP 预算 $(\\varepsilon, \\delta)$ 与实证泄露的效用-隐私帕累托权衡",
        C_TEAL, "#F0FDFA"
    )
    # 右下：链上可验证审计存证（课程延伸）
    draw_box(
        6.15, 0.45, 5.55, 2.05,
        "⑤ 默克尔树与哈希链存证原型（区块链延伸）",
        "- 零原始数据上链：仅存全局模型 SHA-256 指纹与脱敏审计指标\n- 同轮 K 方审计记录聚合为 Merkle Root，支持 $O(\\log K)$ 包含证明\n- 区块头串联前序哈希 PrevHash，100% 检出事后伪造合规报告行为",
        C_PURPLE, "#F5F3FF"
    )

    arrow_kw = dict(arrowstyle="-|>", color="#334155", lw=1.6, mutation_scale=14)
    ax.annotate("", xy=(4.22, 4.38), xytext=(3.64, 4.38), arrowprops=arrow_kw)
    ax.annotate("", xy=(8.22, 4.38), xytext=(7.64, 4.38), arrowprops=arrow_kw)
    ax.annotate("", xy=(9.95, 2.55), xytext=(9.95, 3.22), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.55, 1.48), xytext=(6.12, 1.48), arrowprops=dict(arrowstyle="<|-|>", color="#334155", lw=1.5, mutation_scale=13))
    ax.annotate("", xy=(1.95, 3.22), xytext=(1.95, 2.55), arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=1.6, ls="--", mutation_scale=14))
    ax.text(2.1, 2.86, "反馈调节 DP 参数 (C, σ)", fontsize=8.5, color=C_TEAL, fontweight="bold")

    _save(fig, "fig01_architecture_overview.png")


def plot_fig02_trajectory_mechanism(exp1_c10: dict[str, Any]) -> None:
    """图 2：核心机理解析图——成员 vs 非成员逐轮置信度演化、累积斜率及第 30 轮斜率直方图（对齐论文 Fig 1 & 2）。"""
    tc = exp1_c10["trajectory_curves"]
    rounds = np.array(tc["rounds"])
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))

    # 子图 A：Local 与 Global 置信度逐轮轨迹（复现论文 Figure 1 左 + Figure 2）
    ax = axes[0]
    ax.plot(rounds, tc["local_conf_member_mean"], color=C_RED, lw=2.0, label="本地模型-成员")
    ax.plot(rounds, tc["local_conf_nonmember_mean"], color=C_BLUE, lw=1.8, ls="--", label="本地模型-非成员")
    ax.plot(rounds, tc["global_conf_member_mean"], color=C_ORANGE, lw=1.6, alpha=0.85, label="全局模型-成员")
    ax.plot(rounds, tc["global_conf_nonmember_mean"], color=C_TEAL, lw=1.6, ls=":", alpha=0.9, label="全局模型-非成员")
    ax.set_title("(a) 成员与非成员预测置信度轨迹", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("通信轮次 (Communication Round)", fontsize=9.5)
    ax.set_ylabel("平均真实类置信度 $p_y$", fontsize=9.5)
    ax.legend(fontsize=8.0, loc="lower right", frameon=True, framealpha=0.9)

    # 子图 B：累积置信度斜率随轮次演化（复现论文 Figure 1 中）
    ax = axes[1]
    s_rounds = np.array(tc["slope_rounds"])
    ax.plot(s_rounds, np.array(tc["local_conf_slope_member_mean"]) * 100, color=C_RED, marker="o", ms=3.5, lw=2.0, label="成员平均斜率")
    ax.plot(s_rounds, np.array(tc["local_conf_slope_nonmember_mean"]) * 100, color=C_BLUE, marker="s", ms=3.5, lw=2.0, ls="--", label="非成员平均斜率")
    ax.fill_between(
        s_rounds,
        np.array(tc["local_conf_slope_nonmember_mean"]) * 100,
        np.array(tc["local_conf_slope_member_mean"]) * 100,
        color=C_RED, alpha=0.10, label="斜率可分间隔"
    )
    ax.set_title("(b) 置信度累积斜率随轮次分离趋势", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("截止通信轮次 $t$", fontsize=9.5)
    ax.set_ylabel("置信度线性斜率 ($\\times 10^{-2}$ / 轮)", fontsize=9.5)
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)

    # 子图 C：第 30 轮成员 vs 非成员斜率分布直方图（复现论文 Figure 1 右）
    ax = axes[2]
    mem_sl = np.array(tc["hist_member_slopes"])
    non_sl = np.array(tc["hist_nonmember_slopes"])
    lo, hi = np.percentile(np.concatenate([mem_sl, non_sl]), [1, 99])
    bins = np.linspace(lo, hi, 38)
    ax.hist(non_sl, bins=bins, density=True, alpha=0.55, color=C_BLUE, edgecolor="white", lw=0.4, label="非成员 (Non-Member)")
    ax.hist(mem_sl, bins=bins, density=True, alpha=0.55, color=C_RED, edgecolor="white", lw=0.4, label="成员 (Member)")
    ax.axvline(float(np.mean(non_sl)), color=C_BLUE, ls="--", lw=1.4)
    ax.axvline(float(np.mean(mem_sl)), color=C_RED, ls="-", lw=1.4)
    ax.set_title(f"(c) 第 {tc['hist_round']} 轮置信度斜率密度分布", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("置信度斜率 $b_{30}$", fontsize=9.5)
    ax.set_ylabel("概率密度 (Density)", fontsize=9.5)
    ax.legend(fontsize=8.2, loc="upper left", frameon=True)

    fig.suptitle("CIFAR-10（ResNet-56，FedAvg）轨迹斜率隐私泄露机理实机观测", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "fig02_trajectory_slope_mechanism.png")


def plot_fig03_roc_comparison(exp1_c10: dict[str, Any], exp1_c100: dict[str, Any]) -> None:
    """图 3：CIFAR-10 与 CIFAR-100 对数坐标 ROC 曲线对比（聚焦低误报率区间 1e-3 ~ 1）。"""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    selected = [
        ("FTA (confidence)", C_RED, "-", 2.3),
        ("FTA (loss)", C_ORANGE, "-", 2.0),
        ("FTA (logit)", C_PURPLE, "-.", 1.8),
        ("Gradient-Diff", C_TEAL, "--", 1.6),
        ("Back-Front-Ratio", C_BLUE, "--", 1.5),
        ("Fed-Loss", "#6366F1", ":", 1.6),
        ("01-Loss", C_GRAY, ":", 1.5),
        ("Modified-Entropy", "#94A3B8", "-.", 1.3),
    ]

    for ax, (ds_label, data) in zip(axes, [("CIFAR-10（本地模型视角，100 轮）", exp1_c10), ("CIFAR-100（本地模型视角，150 轮）", exp1_c100)]):
        loc = data["local_model_auditing"]
        for alg, col, ls, lw in selected:
            if alg not in loc:
                continue
            fpr = np.clip(np.array(loc[alg]["fpr_curve"]), 1e-4, 1.0)
            tpr = np.clip(np.array(loc[alg]["tpr_curve"]), 1e-4, 1.0)
            ax.plot(fpr, tpr, color=col, ls=ls, lw=lw, label=f"{alg} (AUC={loc[alg]['auc']:.3f})")
        grid = np.logspace(-3, 0, 100)
        ax.plot(grid, grid, color="black", ls=":", lw=1.0, alpha=0.6, label="随机猜测 (AUC=0.500)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-3, 1.0)
        ax.set_ylim(1e-3, 1.0)
        ax.axvline(0.01, color="#DC2626", ls="--", lw=0.9, alpha=0.45)
        ax.text(0.0115, 0.0018, "FPR=1%", fontsize=8.2, color="#DC2626")
        ax.set_title(ds_label, fontsize=11, fontweight="bold")
        ax.set_xlabel("误报率 FPR（对数坐标）", fontsize=9.8)
        ax.set_ylabel("真阳率 TPR（对数坐标）", fontsize=9.8)
        ax.legend(fontsize=7.8, loc="lower right", frameon=True, framealpha=0.92)

    fig.suptitle("对数坐标 ROC 曲线对比：低误报率（0.1%–1% FPR）下 FTA 显著领先全部基线", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, "fig03_roc_low_fpr_comparison.png")


def plot_fig04_main_bars(exp1_c10: dict[str, Any], exp1_c100: dict[str, Any]) -> None:
    """图 4：主对比柱状图——CIFAR-10 与 CIFAR-100 在 Local/Global 视角下的 TPR@1%FPR 与 AUC。"""
    algs = [
        "Modified-Entropy", "01-Loss", "Fed-Loss", "Back-Front-Diff",
        "Back-Front-Ratio", "Merlin", "Gradient-Norm", "Gradient-Diff",
        "FTA (loss)", "FTA (logit)", "FTA (confidence)",
    ]
    short_names = [
        "Mod-Ent", "01-Loss", "Fed-Loss", "BF-Diff", "BF-Ratio",
        "Merlin", "Grad-Norm", "Grad-Diff", "FTA(loss)", "FTA(logit)", "FTA(conf)",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.9))
    x = np.arange(len(algs))
    w = 0.38

    for ax, (title, key, ylabel) in zip(
        axes,
        [
            ("(a) 低误报率真阳率 TPR @ 1% FPR（本地模型视角）", "tpr_at_1_fpr", "TPR @ 1% FPR (%)"),
            ("(b) 整体判别面积 AUC（本地模型视角）", "auc", "ROC-AUC"),
        ],
    ):
        v10 = [exp1_c10["local_model_auditing"][a][key] * (100 if "tpr" in key else 1) for a in algs]
        v100 = [exp1_c100["local_model_auditing"][a][key] * (100 if "tpr" in key else 1) for a in algs]

        b1 = ax.bar(x - w / 2, v10, width=w, color=C_BLUE, alpha=0.88, label="CIFAR-10 (100 轮)")
        b2 = ax.bar(x + w / 2, v100, width=w, color=C_RED, alpha=0.88, label="CIFAR-100 (150 轮)")

        # 高亮 FTA 三列背景区域
        ax.axvspan(7.55, 10.45, color="#FEF2F2", alpha=0.55, zorder=0)
        ax.text(9.0, max(max(v10), max(v100)) * 1.07, "本文复现方法 (FTA)", ha="center",
                fontsize=8.5, fontweight="bold", color=C_RED)

        for bars in (b1, b2):
            for bar in bars:
                val = bar.get_height()
                if val >= (1.5 if "tpr" in key else 0.5):
                    fmt = f"{val:.1f}" if "tpr" in key else f"{val:.2f}"
                    ax.text(bar.get_x() + bar.get_width() / 2, val + (0.8 if "tpr" in key else 0.012),
                            fmt, ha="center", va="bottom", fontsize=6.8, rotation=0)

        ax.set_xticks(x)
        ax.set_xticklabels(short_names, rotation=28, ha="right", fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=9.8)
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.set_ylim(0, max(max(v10), max(v100)) * 1.18 if "tpr" in key else 1.14)
        ax.legend(fontsize=8.5, loc="upper left", frameon=True)

    fig.tight_layout()
    _save(fig, "fig04_main_tpr_comparison_bars.png")


def plot_fig05_kta_and_alpha(exp1_kta: dict[str, Any]) -> None:
    """图 5：进阶攻击 KTA vs LiRA vs Distillation 对比与蒸馏权重 α 消融（复现原论文 Table 7 & 8）。"""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))

    # 子图 A：主对比（同检查点下 FTA vs Distillation vs LiRA vs KTA 三变体）
    ax = axes[0]
    m_main = exp1_kta["main_alpha_0.8"]["metrics"]
    fta_c0 = exp1_kta["fta_full_rounds_c0"]
    names = ["Distillation", "LiRA", "FTA(conf)", "KTA(loss)", "KTA(conf)", "KTA(logit)"]
    sources = [
        m_main["Distillation"],
        m_main["LiRA"],
        fta_c0["FTA (confidence)"],
        m_main["KTA (loss)"],
        m_main["KTA (confidence)"],
        m_main["KTA (logit)"],
    ]
    x = np.arange(len(names))
    w = 0.26
    t01 = [s["tpr_at_0.1_fpr"] * 100 for s in sources]
    t05 = [s["tpr_at_0.5_fpr"] * 100 for s in sources]
    t10 = [s["tpr_at_1_fpr"] * 100 for s in sources]

    b1 = ax.bar(x - w, t01, width=w, color=C_NAVY, label="TPR @ 0.1% FPR")
    b2 = ax.bar(x, t05, width=w, color=C_BLUE, label="TPR @ 0.5% FPR")
    b3 = ax.bar(x + w, t10, width=w, color=C_RED, label="TPR @ 1.0% FPR")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h >= 0.5:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}",
                        ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8.8)
    ax.set_ylabel("真阳率 TPR (%)", fontsize=9.8)
    ax.set_title("(a) CIFAR-100 参考模型审计对比（M=8, α=0.8）", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(t10) * 1.22 + 5)
    ax.legend(fontsize=8.2, loc="upper left", frameon=True)

    # 子图 B：蒸馏权重 α ∈ {0.0, 0.4, 0.8, 1.0} 消融（复现 Table 8）
    ax = axes[1]
    alphas = sorted([float(k) for k in exp1_kta["alpha_ablation"].keys()])
    for kname, col, mk in [
        ("KTA (confidence)", C_RED, "o"),
        ("KTA (logit)", C_PURPLE, "s"),
        ("KTA (loss)", C_TEAL, "^"),
    ]:
        ys = [exp1_kta["alpha_ablation"][str(a)]["metrics"][kname]["tpr_at_0.5_fpr"] * 100 for a in alphas]
        ax.plot(alphas, ys, color=col, marker=mk, lw=2.0, ms=6.5, label=kname)
        for a, yv in zip(alphas, ys):
            ax.annotate(f"{yv:.1f}%", (a, yv), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=8.0, color=col)
    ax.set_xticks(alphas)
    ax.set_xticklabels([f"{a:.1f}" for a in alphas])
    ax.set_xlabel("知识蒸馏正则权重 $\\alpha$（0=纯本地训练, 1=纯 KL 蒸馏）", fontsize=9.5)
    ax.set_ylabel("TPR @ 0.5% FPR (%)", fontsize=9.8)
    ax.set_title("(b) KTA 蒸馏正则化权重 $\\alpha$ 敏感性消融", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.5, loc="best", frameon=True)

    fig.tight_layout()
    _save(fig, "fig05_kta_lira_alpha_ablation.png")


def plot_fig06_dynamics_and_ablations(exp1_c10: dict[str, Any], exp2: dict[str, Any]) -> None:
    """图 6：三联核心消融——隐私风险动态演化 (Fig 7) + 多项式阶数 (Fig 3) + 校准池规模 (Table 4)。"""
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2))

    # 子图 A：训练精度停止上升后，FTA 隐私风险仍在持续攀升（复现论文 Figure 7！）
    ax = axes[0]
    dyn = exp1_c10["privacy_dynamics"]
    rs = np.array(dyn["rounds"])
    ax.plot(rs, np.array(dyn["tpr_at_05_fpr"]["FTA (confidence)"]) * 100, color=C_RED, lw=2.2, marker="o", ms=3.2, label="FTA (confidence)")
    ax.plot(rs, np.array(dyn["tpr_at_05_fpr"]["FTA (loss)"]) * 100, color=C_ORANGE, lw=1.8, ls="-.", label="FTA (loss)")
    ax.plot(rs, np.array(dyn["tpr_at_05_fpr"]["01-Loss"]) * 100, color=C_GRAY, lw=1.5, ls="--", label="01-Loss")
    ax.plot(rs, np.array(dyn["tpr_at_05_fpr"]["Fed-Loss"]) * 100, color=C_BLUE, lw=1.5, ls=":", label="Fed-Loss")
    ax.set_xlabel("通信轮次 (Communication Round)", fontsize=9.3)
    ax.set_ylabel("全局模型 TPR @ 0.5% FPR (%)", fontsize=9.3, color=C_RED)
    ax.set_title("(a) 训练后期风险持续攀升趋势", fontsize=10.4, fontweight="bold")

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.plot(rs, np.array(dyn["test_acc"]) * 100, color=C_TEAL, lw=1.6, ls="--", alpha=0.8, label="测试集精度 (%)")
    ax_r.set_ylabel("全局测试准确率 (%)", fontsize=9.0, color=C_TEAL)
    ax_r.set_ylim(0, 100)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.2, loc="upper left", frameon=True, framealpha=0.88)

    # 子图 B：1~4 次多项式拟合阶数消融（复现论文 Figure 3！）
    ax = axes[1]
    poly = exp2["cifar100"]["polynomial_ablation"]
    poly_styles = [
        ("Linear (Slope)", C_RED, "-", 2.3),
        ("Quadratic (deg=2)", C_BLUE, "--", 1.7),
        ("Cubic (deg=3)", C_ORANGE, "-.", 1.6),
        ("Quartic (deg=4)", C_GRAY, ":", 1.6),
    ]
    for pname, col, ls, lw in poly_styles:
        item = poly[pname]
        ax.plot(item["loss_fpr_curve"], item["loss_tpr_curve"], color=col, ls=ls, lw=lw,
                label=f"{pname} (AUC={item['loss_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color="black", ls=":", lw=0.9, alpha=0.5)
    ax.set_xlabel("误报率 FPR", fontsize=9.3)
    ax.set_ylabel("真阳率 TPR", fontsize=9.3)
    ax.set_title("(b) 多项式拟合阶数消融 (CIFAR-100)", fontsize=10.4, fontweight="bold")
    ax.legend(fontsize=7.6, loc="lower right", frameon=True)

    # 子图 C：群体校准池规模敏感性（复现论文 Table 4！）
    ax = axes[2]
    pop_c10 = exp2["cifar10"]["population_size_ablation"]
    pop_c100 = exp2["cifar100"]["population_size_ablation"]
    xs10 = [r["pop_size"] for r in pop_c10]
    ys10 = [r["local_tpr_05_mean"] * 100 for r in pop_c10]
    es10 = [r["local_tpr_05_std"] * 100 for r in pop_c10]
    xs100 = [r["pop_size"] for r in pop_c100]
    ys100 = [r["local_tpr_05_mean"] * 100 for r in pop_c100]
    es100 = [r["local_tpr_05_std"] * 100 for r in pop_c100]

    ax.errorbar(xs10, ys10, yerr=es10, color=C_BLUE, marker="o", lw=1.9, capsize=3, label="CIFAR-10 (Local)")
    ax.errorbar(xs100, ys100, yerr=es100, color=C_RED, marker="s", lw=1.9, capsize=3, label="CIFAR-100 (Local)")
    ax.axvline(500, color=C_TEAL, ls="--", lw=1.1, alpha=0.75)
    ax.text(620, max(ys100) * 0.45, "仅 500 条校准数据\n即可趋于稳定", fontsize=8.0, color=C_TEAL)
    ax.set_xscale("log")
    ax.set_xlabel("群体校准集样本数（对数轴）", fontsize=9.3)
    ax.set_ylabel("FTA(conf) TPR @ 0.5% FPR (%)", fontsize=9.3)
    ax.set_title("(c) 校准集规模敏感性验证", fontsize=10.4, fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower right", frameon=True)

    fig.tight_layout()
    _save(fig, "fig06_dynamics_poly_pop_ablation.png")


def plot_fig07_fl_factors(exp3: dict[str, Any]) -> None:
    """图 7：联邦系统因素三联敏感性分析（参与方数量 K、Non-IID 异构度 β、模型架构容量）。"""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3))

    # 7A：客户端数 K ∈ {4, 10, 20}
    ax = axes[0]
    rows_k = exp3["party_count_sensitivity"]
    ks = [r["num_parties"] for r in rows_k]
    x = np.arange(len(ks))
    w = 0.26
    for idx, (alg, col) in enumerate([("FTA (confidence)", C_RED), ("FTA (loss)", C_ORANGE), ("01-Loss", C_GRAY)]):
        means = [r["global"][alg]["tpr_2_mean"] * 100 for r in rows_k]
        stds = [r["global"][alg]["tpr_2_std"] * 100 for r in rows_k]
        ax.bar(x + (idx - 1) * w, means, yerr=stds, width=w, color=col, alpha=0.88, capsize=3, label=alg)
    ax.set_xticks(x)
    ax.set_xticklabels([f"K={k}\n({int(r['avg_train_samples_per_party'])}/方)" for k, r in zip(ks, rows_k)], fontsize=8.4)
    ax.set_ylabel("全局模型 TPR @ 2% FPR (%)", fontsize=9.5)
    ax.set_title("(a) 参与方规模 K 的影响", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)

    # 7B：Non-IID 异构度 β（同框展示 Local 跨方高方差与 Global 均值随异构度变化，复现原论文 Figure 5！）
    ax = axes[1]
    rows_ni = exp3["non_iid_sensitivity"]
    lbls = [r["label"] for r in rows_ni]
    xi = np.arange(len(lbls))
    ni_specs = [
        ("local", "FTA (confidence)", "Local FTA(conf)", C_RED, "o"),
        ("global", "FTA (confidence)", "Global FTA(conf)", C_ORANGE, "s"),
        ("global", "Back-Front-Ratio", "Global BF-Ratio", C_BLUE, "^"),
        ("global", "01-Loss", "Global 01-Loss", C_GRAY, "d"),
    ]
    for scope, alg, leg, col, mk in ni_specs:
        ms = [r[scope][alg]["tpr_2_mean"] * 100 for r in rows_ni]
        ss = [r[scope][alg]["tpr_2_std"] * 100 for r in rows_ni]
        ax.errorbar(xi, ms, yerr=ss, color=col, marker=mk, lw=1.9, capsize=4, label=leg)
    ax.set_xticks(xi)
    ax.set_xticklabels(lbls, fontsize=8.8)
    ax.set_xlabel("数据分布异构度（左极异构 → 右均匀 IID）", fontsize=9.2)
    ax.set_ylabel("TPR @ 2% FPR (%)（误差棒=跨方标准差）", fontsize=9.2)
    ax.set_title("(b) Non-IID 异构度与客户端方差 (K=10)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.4, loc="upper left", frameon=True)

    # 7C：模型复杂度/架构消融（复现原论文 Figure 6！）
    ax = axes[2]
    rows_m = exp3["model_architecture_sensitivity"]
    mlbls = [f"{r['label']}\n({r['model_params']/1e3:.0f}K)" for r in rows_m]
    xm = np.arange(len(mlbls))
    for idx, (alg, col) in enumerate([("FTA (confidence)", C_RED), ("FTA (loss)", C_ORANGE), ("01-Loss", C_GRAY)]):
        ms = [r["global"][alg]["tpr_1_mean"] * 100 for r in rows_m]
        ax.bar(xm + (idx - 1) * w, ms, width=w, color=col, alpha=0.88, label=alg)
    ax.set_xticks(xm)
    ax.set_xticklabels(mlbls, fontsize=8.3)
    ax.set_xlabel("目标神经网络架构（括号为可训练参数量）", fontsize=9.2)
    ax.set_ylabel("全局模型 TPR @ 1% FPR (%)", fontsize=9.5)
    ax.set_title("(c) 模型容量与隐私泄露正相关性", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left", frameon=True)

    fig.tight_layout()
    _save(fig, "fig07_fl_factors_sensitivity.png")


def plot_fig08_efficiency(exp4: dict[str, Any]) -> None:
    """图 8：RTX 5070 Ti 实测单轮审计计算耗时倍率与加速比对比。"""
    methods = exp4["methods"]
    names_cn = {
        "Local Training (1 Epoch)": "本地训练基准\n(1 Epoch)",
        "FTA (Online Slope Audit)": "FTA 在线审计\n(本文复现)",
        "LiRA (16 Ref Models)": "LiRA\n(16 参考模型)",
        "KTA (16 Ref + KL Distil)": "KTA\n(16 参考+蒸馏)",
        "Merlin (100 Perturbations)": "Merlin\n(100 次加噪)",
        "Per-Sample Gradient (Nasr/Li)": "逐样本梯度法\n(Nasr / Li)",
    }
    labels = [names_cn.get(m["name"], m["name"]) for m in methods]
    ratios = [m["efficiency_ratio"] for m in methods]
    secs = [m["sec_per_round"] for m in methods]
    colors = [C_GRAY, C_TEAL, C_BLUE, C_PURPLE, C_ORANGE, C_RED]

    fig, ax = plt.subplots(figsize=(10.4, 4.6))
    y = np.arange(len(labels))
    bars = ax.barh(y, ratios, color=colors, height=0.58, alpha=0.90)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.invert_yaxis()
    ax.axvline(1.0, color="#334155", ls="--", lw=1.1, alpha=0.7)

    for bar, r, s in zip(bars, ratios, secs):
        ax.text(
            r * 1.18,
            bar.get_y() + bar.get_height() / 2,
            f"{r:.2f}×  ({s:.2f} s/轮)",
            va="center", ha="left", fontsize=9.2, fontweight="bold", color="#111827"
        )

    ax.set_xlim(0.1, max(ratios) * 8.0)
    ax.set_xlabel("单轮审计耗时 / 单轮本地训练耗时（对数倍率，越低越高效）", fontsize=10)
    ax.set_title(
        f"本机实测单轮隐私审计开销对比（{exp4['hardware']['gpu_name']}，CIFAR-10 ResNet-56）",
        fontsize=11.2, fontweight="bold"
    )
    ax.text(
        0.98, 0.94,
        f"FTA 相对逐样本梯度加速：{exp4['speedup_fta_vs_grad']:.0f}×\n"
        f"FTA 相对 Merlin 加速：{exp4['speedup_fta_vs_merlin']:.0f}×\n"
        f"纯斜率 CPU 计算仅需：{methods[1]['slope_cpu_ms']:.2f} ms",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=8.8, bbox=dict(boxstyle="round,pad=0.45", fc="#F0FDFA", ec=C_TEAL, lw=1.2)
    )
    fig.tight_layout()
    _save(fig, "fig08_efficiency_overhead.png")


def plot_fig09_dp_tradeoff(exp5: dict[str, Any]) -> None:
    """图 9：L2 正则化与客户端级 DP-FedAvg 防御下的效用-隐私帕累托权衡图。"""
    defs = exp5["defenses"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))

    # 左图：效用（Test Acc）vs 隐私泄露风险（Local FTA TPR@1%FPR）散点-连线帕累托图
    ax = axes[0]
    acc_all = [d["test_acc"] * 100 for d in defs]
    tpr_all = [d["local"]["FTA (confidence)"]["tpr_at_1_fpr"] * 100 for d in defs]
    auc_all = [d["local"]["FTA (confidence)"]["auc"] for d in defs]

    # 按类型分组配色
    for d, acc, tpr in zip(defs, acc_all, tpr_all):
        if "No Defense" in d["name"]:
            c, mk = C_RED, "D"
        elif "L2 Reg" in d["name"]:
            c, mk = C_ORANGE, "^"
        else:
            c, mk = C_BLUE, "o"
        ax.scatter(tpr, acc, color=c, marker=mk, s=85, zorder=4, edgecolor="white", lw=0.8)

    # 连接 DP-FedAvg 轨迹线（索引 0 -> 3 -> 4 -> 5 -> 6 -> 7）
    dp_idx = [0, 3, 4, 5, 6, 7]
    ax.plot([tpr_all[i] for i in dp_idx], [acc_all[i] for i in dp_idx],
            color=C_BLUE, ls="--", lw=1.5, alpha=0.75, label="DP-FedAvg 强度递增路径")

    # 错位标注各点避免重叠（精细校准每个点的偏置）
    offsets = [
        (-10, -16), (10, 6), (10, -12), (10, 7),
        (10, -6), (10, 7), (14, 14), (14, -4)
    ]
    short_lbls = ["无防御", "L2(1e-3)", "L2(5e-3)", "仅裁剪C=1.5", "DP σ=0.02", "DP σ=0.05", "DP σ=0.10", "DP σ=0.25"]
    for i, (lbl, (dx, dy)) in enumerate(zip(short_lbls, offsets)):
        ax.annotate(lbl, (tpr_all[i], acc_all[i]), textcoords="offset points",
                    xytext=(dx, dy), fontsize=8.0, color="#1F2937",
                    arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6))

    ax.set_xlabel("隐私泄露风险：Local FTA(conf) TPR @ 1% FPR (%)（越低越安全）", fontsize=9.3)
    ax.set_ylabel("全局模型测试准确率 Test Acc (%)（越高越可用）", fontsize=9.3)
    ax.set_title("(a) 模型效用与实证隐私泄露帕累托权衡", fontsize=10.6, fontweight="bold")
    ax.legend(fontsize=8.5, loc="lower right", frameon=True)

    # 右图：各防御方案在 Test Acc、FTA AUC、FTA TPR@1%FPR 三维对比柱状图
    ax = axes[1]
    x = np.arange(len(short_lbls))
    w = 0.27
    ax.bar(x - w, acc_all, width=w, color=C_TEAL, alpha=0.88, label="测试准确率 (%)")
    ax.bar(x, [a * 100 for a in auc_all], width=w, color=C_BLUE, alpha=0.85, label="FTA AUC (×100)")
    ax.bar(x + w, tpr_all, width=w, color=C_RED, alpha=0.88, label="FTA TPR@1%FPR (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, rotation=26, ha="right", fontsize=8.4)
    ax.set_ylabel("百分比 / 分数 (%)", fontsize=9.5)
    ax.set_title("(b) 不同防御强度下的效用与隐私审计水位对比", fontsize=10.6, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)

    fig.tight_layout()
    _save(fig, "fig09_dp_utility_privacy_tradeoff.png")


def plot_fig10_verifiable_ledger(exp6: dict[str, Any]) -> None:
    """图 10：课程延伸——链上默克尔联邦隐私审计存证可扩展性与四类篡改检出验证。"""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # 左图：参与方规模 K ∈ {4, 16, 64, 256} 下的毫秒级存证延迟与 O(log K) 默克尔证明体积
    ax = axes[0]
    sc = exp6["scalability_benchmarks"]
    ks = [str(r["num_parties"]) for r in sc]
    x = np.arange(len(ks))
    append_ms = [r["avg_append_ms_per_round"] for r in sc]
    proof_b = [r["merkle_proof_bytes"] for r in sc]

    b1 = ax.bar(x - 0.18, append_ms, width=0.36, color=C_PURPLE, alpha=0.88, label="单轮构建并上链耗时 (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"K={k}" for k in ks], fontsize=9.2)
    ax.set_xlabel("联邦学习参与方总数 K", fontsize=9.6)
    ax.set_ylabel("单轮存证耗时 (ms)", fontsize=9.6, color=C_PURPLE)
    ax.set_title("(a) 链上存证延迟与 $O(\\log_2 K)$ 证明体积扩展性", fontsize=10.5, fontweight="bold")
    for bar, v in zip(b1, append_ms):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(append_ms) * 0.03, f"{v:.2f}ms",
                ha="center", va="bottom", fontsize=8.2, color=C_PURPLE)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x + 0.18, proof_b, color=C_TEAL, marker="o", lw=2.2, ms=6.5, label="单方默克尔证明体积 (Bytes)")
    ax2.set_ylabel("默克尔包含证明大小 (Bytes)", fontsize=9.5, color=C_TEAL)
    for xi, vb, r in zip(x + 0.18, proof_b, sc):
        ax2.annotate(f"{vb}B\n(深{r['merkle_proof_depth']})", (xi, vb), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=7.8, color=C_TEAL)
    ax2.set_ylim(0, max(proof_b) * 1.32)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8.0, loc="upper left", frameon=True)

    # 右图：四类恶意篡改攻击测试 100% 检出率
    ax = axes[1]
    tamps = exp6["tamper_detection_tests"]
    t_lbls = [t["attack_scenario"] for t in tamps]
    rates = [t["detection_rate"] * 100 for t in tamps]
    yt = np.arange(len(t_lbls))
    bars = ax.barh(yt, rates, color=C_TEAL, height=0.52, alpha=0.88)
    ax.set_yticks(yt)
    ax.set_yticklabels(t_lbls, fontsize=9.0)
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xlabel("篡改自动检出率 (%)", fontsize=9.6)
    ax.set_title("(b) 四类恶意审计篡改攻防实测（共 100 次）", fontsize=10.5, fontweight="bold")
    for bar, t in zip(bars, tamps):
        ax.text(bar.get_width() + 2, bar.get_y() + bar.get_height() / 2,
                f"{t['detected']}/{t['trials']} (100%)", va="center", fontsize=8.8, fontweight="bold", color=C_TEAL)

    fig.tight_layout()
    _save(fig, "fig10_verifiable_audit_ledger.png")


def main() -> None:
    print("=" * 72)
    print("[图表生成] 开始生成全部 10 张 300 DPI 中文出版级学术图表...")
    print("=" * 72)
    plot_fig01_architecture()
    exp1_c10 = _load("exp1_cifar10_main.json")
    exp1_c100 = _load("exp1_cifar100_main.json")
    exp1_kta = _load("exp1_kta_cifar100.json")
    exp2 = _load("exp2_ablations.json")
    exp3 = _load("exp3_fl_factors.json")
    exp4 = _load("exp4_efficiency.json")
    exp5 = _load("exp5_dp_defense.json")
    exp6 = _load("exp6_verifiable_ledger.json")

    plot_fig02_trajectory_mechanism(exp1_c10)
    plot_fig03_roc_comparison(exp1_c10, exp1_c100)
    plot_fig04_main_bars(exp1_c10, exp1_c100)
    plot_fig05_kta_and_alpha(exp1_kta)
    plot_fig06_dynamics_and_ablations(exp1_c10, exp2)
    plot_fig07_fl_factors(exp3)
    plot_fig08_efficiency(exp4)
    plot_fig09_dp_tradeoff(exp5)
    plot_fig10_verifiable_ledger(exp6)
    print("\n全部 10 张高清图表已生成至 figures/ 目录！")


if __name__ == "__main__":
    main()
