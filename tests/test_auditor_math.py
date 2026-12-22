"""FTA 核心斜率数学精度、p-value 向量化等价性、ROC/低FPR 边界与全审计套件单元测试。"""

from __future__ import annotations

import numpy as np
import scipy.stats as stats

from src.evaluation import (
    compute_empirical_p_values,
    compute_roc_from_member_nonmember,
    evaluate_population_attack,
)
from src.privacy_auditor import (
    _gaussian_log_likelihood_ratio,
    compute_polynomial_trend_signal,
    compute_trend_slope,
    run_efficient_auditing_suite,
)


def test_trend_slope_matches_scipy_and_exact_weight_formula() -> None:
    """验证向量化 FTA 斜率计算与 `scipy.stats.linregress` 及我们修正后的解析权重式误差 < 1e-12。"""
    rng = np.random.default_rng(123)
    n_samples, t_rounds = 25, 40
    # 构造带噪声的随机轨迹
    traj = rng.normal(loc=0.5, scale=0.3, size=(n_samples, t_rounds))
    # 显式给第 0 条样本注入精确斜率 -0.05
    t_axis = np.arange(1, t_rounds + 1, dtype=np.float64)
    traj[0] = 2.0 - 0.05 * t_axis

    slopes = compute_trend_slope(traj)
    assert abs(slopes[0] - (-0.05)) < 1e-12

    # 逐条与 scipy.stats.linregress 对比
    scipy_slopes = np.array([stats.linregress(t_axis, traj[i]).slope for i in range(n_samples)])
    np.testing.assert_allclose(slopes, scipy_slopes, rtol=1e-12, atol=1e-12)

    # 与修正后的解析权重公式 w_u = 6*(2u - t - 1) / (t*(t^2 - 1)) 对比
    w_exact = 6.0 * (2.0 * t_axis - t_rounds - 1.0) / (t_rounds * (t_rounds ** 2 - 1.0))
    weighted_slopes = traj @ w_exact
    np.testing.assert_allclose(slopes, weighted_slopes, rtol=1e-12, atol=1e-12)

    # 验证多项式 degree=1 与 compute_trend_slope 严格一致
    np.testing.assert_allclose(compute_polynomial_trend_signal(traj, degree=1), slopes, rtol=1e-12)


def test_vectorized_p_value_matches_scipy_percentileofscore() -> None:
    """验证加速 500 倍的二分法 p-value 与官方 `scipy.stats.percentileofscore` 误差 < 1e-12（含平局）。"""
    rng = np.random.default_rng(7)
    # 故意构造含重复平局的离散序列，测试 ties 边界
    pop = np.round(rng.uniform(0, 1, size=200), 2)
    target = np.round(rng.uniform(-0.1, 1.1, size=100), 2)

    fast_p = compute_empirical_p_values(target, pop)
    scipy_p = np.array([stats.percentileofscore(pop, x, kind="rank") / 100.0 for x in target])
    np.testing.assert_allclose(fast_p, scipy_p, rtol=1e-12, atol=1e-12)


def test_roc_and_efficient_auditing_suite_separates_synthetic_members() -> None:
    """构造合成成员/非成员轨迹（成员损失下降更快），验证 FTA 完美检出且全套 12 种算法正常输出。"""
    rng = np.random.default_rng(2024)
    n_mem, n_non, n_pop = 200, 200, 300
    n_total = n_mem + n_non + n_pop
    t_rounds = 30
    t = np.linspace(0.0, 1.0, t_rounds)

    membership = np.concatenate([np.ones(n_mem), np.zeros(n_non), np.full(n_pop, -1)]).astype(np.int64)

    # 成员置信度上升速度（斜率 +0.8）显著快于非成员/校准池（斜率 +0.2），但故意给非成员更高的初始截距
    # 模拟“单轮静态攻击看期末值难以分辨，而 FTA 斜率能一击必杀”的经典场景！
    conf_traj = np.zeros((n_total, t_rounds), dtype=np.float64)
    conf_traj[:n_mem] = np.clip(
        0.10 + 0.80 * t[None, :] + rng.normal(0, 0.02, (n_mem, t_rounds)), 0.01, 0.99
    )
    conf_traj[n_mem:] = np.clip(
        0.65 + 0.20 * t[None, :] + rng.normal(0, 0.02, (n_non + n_pop, t_rounds)), 0.01, 0.99
    )
    loss_traj = -np.log(conf_traj)
    rescaled_traj = np.log(conf_traj + 1e-45) - np.log(1.0 - conf_traj + 1e-45)
    mentr_traj = -(1.0 - conf_traj) * np.log(conf_traj + 1e-30)

    suite = run_efficient_auditing_suite(
        loss_traj=loss_traj,
        conf_traj=conf_traj,
        rescaled_traj=rescaled_traj,
        mentr_traj=mentr_traj,
        membership=membership,
    )
    expected_algs = {
        "Modified-Entropy",
        "01-Loss",
        "Fed-Loss",
        "Fed-Conf",
        "Fed-Rescaled",
        "Back-Front-Diff",
        "Back-Front-Ratio",
        "Delta-Diff",
        "Delta-Ratio",
        "FTA (loss)",
        "FTA (confidence)",
        "FTA (logit)",
    }
    assert set(suite.keys()) == expected_algs
    # 在此经典反例中，FTA (confidence) 与 FTA (loss) 应接近 AUC=1.0, TPR@1%FPR > 0.95
    assert suite["FTA (confidence)"]["auc"] > 0.99
    assert suite["FTA (confidence)"]["tpr_at_1_fpr"] > 0.95
    assert suite["FTA (loss)"]["auc"] > 0.99

    # 验证完全可分与完全随机 ROC 边界
    res_sep = compute_roc_from_member_nonmember(np.zeros(100), np.ones(100), lower_is_member=True)
    assert res_sep["auc"] == 1.0 and res_sep["tpr_at_1_fpr"] == 1.0

    # 验证双高斯 LLR 数值稳定且无 NaN（即使在极端 50-sigma 离群点）
    obs = np.array([100.0, -100.0, 0.0])
    in_s = np.ones((4, 3)) * 1.0 + rng.normal(0, 0.1, (4, 3))
    out_s = np.ones((4, 3)) * 0.0 + rng.normal(0, 0.1, (4, 3))
    llr = _gaussian_log_likelihood_ratio(obs, in_s, out_s)
    assert np.all(np.isfinite(llr))
    assert llr[0] > llr[1]

    # 验证校准集子采样功能
    res_sub = evaluate_population_attack(
        compute_trend_slope(-conf_traj), membership, lower_is_member=True, pop_subsample_size=50, seed=0
    )
    assert res_sub["auc"] > 0.98
