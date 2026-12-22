"""数据切分、模型结构、FedAvg 聚合与 DP-FedAvg 差分隐私核心单元测试。"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.data_partition import create_dirichlet_splits, create_iid_splits
from src.fl_trainer import aggregate_fedavg_states, compute_dp_fedavg_epsilon
from src.metrics_signals import compute_last_layer_grad_signals, evaluate_model_signals
from src.models import build_model, count_parameters


def test_iid_and_dirichlet_splits_have_zero_overlap() -> None:
    """验证 IID 与 Non-IID 划分中，各客户端间及单客户端 train/test/rest 三集合严格互不重叠。"""
    targets = np.repeat(np.arange(10), 200)  # 2000 samples, 10 classes

    for mode, splits in [
        ("iid", create_iid_splits(targets, num_parties=4, train_ratio=0.3, test_ratio=0.3, seed=42)),
        (
            "dirichlet",
            create_dirichlet_splits(
                targets, num_parties=4, dirichlet_alpha=0.5, train_ratio=0.3, test_ratio=0.3, seed=42
            ),
        ),
    ]:
        seen_global: set[int] = set()
        for cid, sp in splits.items():
            s_tr = set(sp.train_idx.tolist())
            s_te = set(sp.test_idx.tolist())
            s_re = set(sp.rest_idx.tolist())
            assert s_tr.isdisjoint(s_te), f"{mode} client {cid}: train & test overlap!"
            assert s_tr.isdisjoint(s_re), f"{mode} client {cid}: train & rest overlap!"
            assert s_te.isdisjoint(s_re), f"{mode} client {cid}: test & rest overlap!"

            union_c = s_tr | s_te | s_re
            assert seen_global.isdisjoint(union_c), f"{mode} client {cid}: cross-client overlap!"
            seen_global |= union_c

            idx, mem = sp.audit_indices_and_labels()
            assert len(idx) == len(union_c)
            assert int((mem == 1).sum()) == len(s_tr)
            assert int((mem == 0).sum()) == len(s_te)
            assert int((mem == -1).sum()) == len(s_re)

        assert len(seen_global) == len(targets), f"{mode}: total sample count mismatch!"


def test_resnet56_and_cnn_shapes_and_param_counts() -> None:
    """验证官方对齐的 ResNet-56 (Bottleneck [6,6,6]) 与多宽度 CNN 前向输出维度与参数量顺序。"""
    x = torch.randn(4, 3, 32, 32)
    m_res = build_model("resnet56", num_classes=100)
    feats = m_res.forward_features(x)
    logits = m_res(x)
    assert feats.shape == (4, 256)
    assert logits.shape == (4, 100)
    # Bottleneck [6,6,6] 56 层 CIFAR 网络参数量约 59万~62万
    n_res = count_parameters(m_res)
    assert 500_000 < n_res < 800_000

    p16 = count_parameters(build_model("cnn16", num_classes=10))
    p32 = count_parameters(build_model("cnn32", num_classes=10))
    p64 = count_parameters(build_model("cnn64", num_classes=10))
    assert p16 < p32 < p64


def test_fedavg_and_dp_fedavg_aggregation_accuracy() -> None:
    """验证标准 FedAvg 加权平均精度、BatchNorm 整型计数器保留及 DP 裁剪加噪数学正确性。"""
    g_state = {
        "w": torch.tensor([1.0, 2.0, 3.0]),
        "bn.num_batches_tracked": torch.tensor(5, dtype=torch.long),
    }
    c1 = {"w": torch.tensor([3.0, 4.0, 5.0]), "bn.num_batches_tracked": torch.tensor(10, dtype=torch.long)}
    c2 = {"w": torch.tensor([5.0, 6.0, 7.0]), "bn.num_batches_tracked": torch.tensor(10, dtype=torch.long)}

    # 1. 标准 FedAvg (weights 1:3 -> 0.25*c1 + 0.75*c2 = [4.5, 5.5, 6.5])
    agg, _ = aggregate_fedavg_states(g_state, [c1, c2], [1.0, 3.0], use_dp=False)
    assert torch.allclose(agg["w"], torch.tensor([4.5, 5.5, 6.5]), atol=1e-6)
    assert agg["bn.num_batches_tracked"].dtype == torch.long

    # 2. DP-FedAvg 仅裁剪不加噪 (C=1.0, sigma=0.0):
    #    delta1 = [2,2,2] (norm = 2*sqrt(3)) -> clipped norm = 1.0 -> [1/sqrt(3), 1/sqrt(3), 1/sqrt(3)]
    #    delta2 = [4,4,4] (norm = 4*sqrt(3)) -> clipped norm = 1.0 -> [1/sqrt(3), 1/sqrt(3), 1/sqrt(3)]
    agg_dp, stats = aggregate_fedavg_states(
        g_state, [c1, c2], [1.0, 1.0], use_dp=True, dp_clip_norm=1.0, dp_noise_multiplier=0.0
    )
    expected_delta = torch.full((3,), 1.0 / np.sqrt(3.0))
    assert torch.allclose(agg_dp["w"], g_state["w"] + expected_delta, atol=1e-5)
    assert stats["clipped_fraction"] == 1.0

    # 3. RDP 隐私预算单调性：噪声 σ 越大，总隐私预算 ε 越小（隐私保护越强）
    eps_weak = compute_dp_fedavg_epsilon(noise_multiplier=0.5, num_rounds=50, delta=1e-5)
    eps_strong = compute_dp_fedavg_epsilon(noise_multiplier=2.0, num_rounds=50, delta=1e-5)
    assert eps_strong < eps_weak < float("inf")
    assert compute_dp_fedavg_epsilon(noise_multiplier=0.0, num_rounds=50) == float("inf")


def test_analytic_last_layer_gradient_matches_autograd() -> None:
    """验证我们推导的末层解析梯度公式 ‖∇_W ℓ‖₂ 与 PyTorch Autograd 逐样本反向传播误差 < 1e-5。"""
    torch.manual_seed(0)
    model = build_model("cnn16", num_classes=10)
    model.eval()
    x = torch.randn(8, 3, 32, 32)
    y = torch.randint(0, 10, (8,))
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)

    # 解析闭式解
    dw = torch.randn_like(model.fc.weight) * 0.05
    db = torch.randn_like(model.fc.bias) * 0.05
    analytic = compute_last_layer_grad_signals(model, loader, torch.device("cpu"), dw, db)

    # 逐样本 PyTorch autograd 精确对照
    exact_norms = []
    exact_cos = []
    neg_u = torch.cat([(-dw).reshape(-1), (-db).reshape(-1)])
    for i in range(len(x)):
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[i : i + 1]), y[i : i + 1])
        loss.backward()
        g_vec = torch.cat([model.fc.weight.grad.reshape(-1), model.fc.bias.grad.reshape(-1)])
        exact_norms.append(float(g_vec.norm().item()))
        cos_val = float(torch.dot(g_vec, neg_u) / (g_vec.norm() * neg_u.norm()))
        exact_cos.append(-cos_val)

    np.testing.assert_allclose(analytic["grad_norm"], exact_norms, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(analytic["grad_cosine"], exact_cos, rtol=1e-5, atol=1e-5)

    # 同时验证 evaluate_model_signals 输出无 NaN 且范围合法
    sigs = evaluate_model_signals(model, loader, torch.device("cpu"))
    assert sigs["loss"].shape == (8,)
    assert np.all((sigs["conf"] >= 0.0) & (sigs["conf"] <= 1.0))
    assert np.all(np.isfinite(sigs["rescaled"]))
    assert np.all(np.isfinite(sigs["mentr"]))
