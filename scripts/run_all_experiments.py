"""一键总控脚本：按依赖顺序依次运行全部 6 组本机实机实验（支持跳过已完成实验实现断点续跑）。

使用方法:
  python scripts/run_all_experiments.py          # 仅运行尚未产出 JSON 的实验
  python scripts/run_all_experiments.py --force  # 强制重跑全部 6 组实验
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"

STAGES = [
    ("实验 1: 主对比 (CIFAR-10 & CIFAR-100) + KTA/LiRA", "scripts/run_exp1_main_and_kta.py", "exp1_kta_cifar100.json"),
    ("实验 2: 多项式阶数 / 校准池 / 窗口与步长消融", "scripts/run_exp2_ablations.py", "exp2_ablations.json"),
    ("实验 3: 联邦系统因素 (K, Non-IID, 模型结构)", "scripts/run_exp3_fl_factors.py", "exp3_fl_factors.json"),
    ("实验 4: 本机 GPU 审计效率与显存实测", "scripts/run_exp4_efficiency.py", "exp4_efficiency.json"),
    ("实验 5: L2 正则化与 DP-FedAvg 防御权衡", "scripts/run_exp5_dp_defense.py", "exp5_dp_defense.json"),
    ("实验 6: 链上可验证联邦隐私审计存证压测", "scripts/run_exp6_verifiable_ledger.py", "exp6_verifiable_ledger.json"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="一键运行 USENIX Security 2024 论文全套复现实验")
    parser.add_argument("--force", action="store_true", help="强制覆盖重跑所有实验")
    args = parser.parse_args()

    t_all = time.perf_counter()
    for title, script_rel, marker_file in STAGES:
        marker_path = RESULTS_DIR / marker_file
        if (not args.force) and marker_path.exists():
            print(f"[跳过已完成] {title} -> 已有 {marker_path.name}")
            continue
        print("\n" + "#" * 78)
        print(f"[开始执行] {title}")
        print("#" * 78)
        t0 = time.perf_counter()
        subprocess.check_call([sys.executable, "-u", str(ROOT_DIR / script_rel)], cwd=str(ROOT_DIR))
        print(f"[完成] {title} | 耗时 {(time.perf_counter() - t0):.1f}s")

    print(f"\n全部实验执行完毕！总耗时 {(time.perf_counter() - t_all) / 60.0:.2f} 分钟。")


if __name__ == "__main__":
    main()
