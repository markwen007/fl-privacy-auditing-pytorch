# Efficient Privacy Auditing in Federated Learning (PyTorch)

Standalone, modular PyTorch reproduction and engineering extension of the **USENIX Security 2024** paper:

> Hongyan Chang, Brandon Edwards, Anindya S. Paul, and Reza Shokri.  
> **Efficient Privacy Auditing in Federated Learning**. *33rd USENIX Security Symposium (USENIX Security 24)*, pp. 307–323, 2024.  
> Official reference implementation: `changhongyan123/privacy_auditing_in_FL`

This repository decouples the original Linux OpenMPI + legacy FedML workflow into a clean, single-machine PyTorch codebase (tested on Windows + CUDA), adds numerical stability fixes and vectorized evaluation, benchmarks client-level DP-FedAvg defenses, and implements a lightweight SHA-256 Merkle-tree and hash-chain verifiable audit ledger prototype.

---

## System Overview

![Architecture Overview](figures/fig01_architecture_overview.png)

## Key Engineering Contributions

- **Pure PyTorch Refactoring (`src/`)**: Re-implemented the pipeline into 8 focused modules (`config.py`, `models.py`, `data_partition.py`, `metrics_signals.py`, `privacy_auditor.py`, `evaluation.py`, `fl_trainer.py`, `audit_ledger.py`) without OpenMPI or legacy FedML dependencies.
- **Faithful Architecture & Split Alignment**: Matches `ResNet-56 (Bottleneck, [6, 6, 6])` and non-overlapping per-client `30% train (member) / 30% test (non-member) / 40% population calibration` splits across IID and Dirichlet Non-IID partitioning.
- **Verification & Numerical Stability**:
  - Verified and corrected a typographical mismatch in the paper's Eq. (2) weight formula via centered least-squares alignment against the official reference code (unit test error `< 1e-12`).
  - Vectorized population p-value calibration via binary search for fast evaluation.
  - Stabilized KTA/LiRA scoring with log-likelihood ratios (LLR) to avoid density underflow `NaN` on extreme outliers.
- **Defense & Verifiability Extensions**:
  - Benchmarked L2 regularization and client-level **DP-FedAvg** privacy–utility trade-offs.
  - Built a lightweight **SHA-256 Merkle-tree + hash-chain audit ledger prototype** (`src/audit_ledger.py`) storing only model weight digests and summary audit metrics (no raw training data).

---

## Verified Experiment Results

All metrics below are generated directly from local single-GPU runs (`NVIDIA GeForce RTX 5070 Ti Laptop GPU`, `torch 2.11.0+cu128`) and saved in `results/*.json`.

### 1. Membership Inference Auditing (Local Model View, `K=4`, ResNet-56)

| Dataset | Method | AUC | TPR @ 0.5% FPR | TPR @ 1% FPR |
| :--- | :--- | :---: | :---: | :---: |
| CIFAR-10 | Modified-Entropy | 0.6957 | 0.82% | 1.36% |
| CIFAR-10 | Fed-Rescaled | 0.7284 | 0.44% | 0.88% |
| CIFAR-10 | Gradient-Norm | 0.7471 | 0.46% | 0.95% |
| CIFAR-10 | **FTA (loss)** | **0.8022** | 4.43% | 7.24% |
| CIFAR-10 | **FTA (confidence)** | 0.7901 | **6.57%** | **10.42%** |
| CIFAR-100 | Modified-Entropy | 0.8784 | 2.36% | 4.87% |
| CIFAR-100 | Fed-Rescaled | 0.9050 | 0.81% | 1.94% |
| CIFAR-100 | Gradient-Norm | 0.9244 | 1.11% | 3.74% |
| CIFAR-100 | FTA (loss) | 0.9549 | 24.88% | 36.46% |
| CIFAR-100 | **FTA (confidence)** | **0.9705** | **36.35%** | **49.30%** |

![Low-FPR ROC Comparison](figures/fig03_roc_low_fpr_comparison.png)

### 2. Per-Round Runtime Efficiency (`CIFAR-10`, ResNet-56)

| Method | Sec / Round | Ratio vs Local Train | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: |
| Local Training (1 Epoch) | 1.23 s | 1.00× | 982 |
| **FTA (Online Slope Audit)** | **1.04 s** | **0.84×** | **606** |
| LiRA (16 Ref Models) | 38.96 s | 31.76× | 999 |
| KTA (16 Ref + KL Distill) | 45.68 s | 37.24× | 1,047 |
| Merlin (100 Perturbations) | 142.30 s | 116.00× | 613 |
| Per-Sample Gradient | 182.95 s | 149.14× | 426 |

Compared to online auditing baselines, FTA runs **44.1× faster than KTA-16**, **137.3× faster than Merlin**, and **176.5× faster than per-sample gradient auditing**.

![Efficiency Overhead](figures/fig08_efficiency_overhead.png)

### 3. Verifiable Audit Ledger Prototype (`results/exp6_verifiable_ledger.json`)

- **Tamper Detection**: **100 / 100** simulated attacks detected (`25` trials each across metric forgery, model-hash substitution, single-block recomputation, and record deletion).
- **Overhead (`K=4`, 20 rounds)**: `0.048 ms/round` append time (`0.0035%` of FL training time per round); `20.3 KB` total storage.
- **Scalability (`K=256`)**: `2.27 ms/round` append, Merkle proof depth `8` (`760 bytes`), `5.85 µs` proof verification.

---

## Repository Structure

```text
├── src/
│   ├── config.py             # Unified experiment config & global seeding
│   ├── models.py             # ResNet-56 (Bottleneck) & CNN baselines
│   ├── data_partition.py     # IID / Dirichlet Non-IID 3-way non-overlapping split
│   ├── metrics_signals.py    # Single-round signals, Merlin & last-layer gradients
│   ├── privacy_auditor.py    # FTA slope auditor, polynomial ablation & KTA engine
│   ├── evaluation.py         # Vectorized binary-search p-values & low-FPR ROC/AUC
│   ├── fl_trainer.py         # FedAvg & client-level DP-FedAvg + RDP accounting
│   └── audit_ledger.py       # SHA-256 Merkle-tree & hash-chain ledger prototype
├── scripts/                  # 6 experiment runners + figure generator + orchestrator
├── tests/                    # Unit tests for math, data splits, DP, and ledger
├── results/                  # Verified JSON outputs from all 6 experiments
├── figures/                  # 10 publication-style summary plots (300 DPI)
├── pytest.ini
├── requirements.txt
└── LICENSE
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run unit tests (no dataset download required)
pytest -v

# 3. Reproduce all 6 experiments (downloads CIFAR-10/100 automatically to data/)
python scripts/run_all_experiments.py

# 4. Regenerate all 10 figures from results/*.json
python scripts/generate_figures.py
```

---

## Notes & Scope

- This is a **course research reproduction and lightweight engineering extension**, not an official release of the USENIX Security 2024 authors.
- Original paper PDFs, datasets (`data/`), and large trajectory arrays (`*.npz`) are intentionally excluded to keep the repository clean and lightweight.
- Code comments inside `src/` and figure labels in `figures/` are written in Chinese for readability and teaching clarity.
