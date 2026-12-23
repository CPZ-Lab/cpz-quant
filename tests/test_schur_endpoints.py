"""Check Schur allocation against analytical portfolio weights."""

import numpy as np
import pytest
from cpz_quant.portfolio.optimization import (
    Constraints,
    hierarchical_risk_parity,
    min_variance,
    schur_complementary_allocation,
)


def test_two_correlated_assets_adjust_the_budget():
    returns = {"a": [-0.01, 0.01, 0., 0.], "b": [-0.005, 0.005, 0.02, -0.02]}
    cov = np.cov(list(returns.values()))
    a, b, c = cov[0, 0], cov[1, 1], cov[0, 1]
    hrp, middle, full = [
        schur_complementary_allocation(returns, gamma=g).weights["a"]
        for g in (0., 0.5, 1.)
    ]
    assert hrp == pytest.approx(b / (a + b), abs=5e-7)
    assert full == pytest.approx((b - c) / (a + b - 2 * c), abs=5e-7)
    assert middle == pytest.approx((b - 0.5 * c) / (a + b - c), abs=5e-7)
    assert hrp < middle < full


def test_long_only_endpoints_on_uneven_clusters():
    rng = np.random.default_rng(75)
    data = rng.normal(0, 0.01, size=(7, 300))
    data[-1] += 2 * data[0]
    returns = {str(i): row.tolist() for i, row in enumerate(data)}
    optimum = min_variance(returns, constraints=Constraints(long_only=True))
    for g, reference in [(0., hierarchical_risk_parity(returns)), (1., optimum)]:
        actual = schur_complementary_allocation(returns, gamma=g)
        assert actual.weights == pytest.approx(reference.weights, abs=1e-6)
        assert min(actual.weights.values()) >= 0
    assert min(optimum.weights.values()) == pytest.approx(0., abs=1e-10)


@pytest.mark.parametrize("gamma", [-1, 1.01, np.nan])
def test_gamma_outside_unit_interval_raises(gamma):
    with pytest.raises(ValueError, match="gamma"):
        schur_complementary_allocation({"a": [0., 0.01]}, gamma=gamma)


def test_intermediate_solution_respects_long_only_and_rejects_singular_blocks():
    returns = {"a": [-0.01, 0.01, 0., 0.], "b": [-0.03, 0.03, 0.01, -0.01]}
    result = schur_complementary_allocation(returns, gamma=0.8)
    assert result.weights == pytest.approx({"a": 1., "b": 0.}, abs=1e-9)
    with pytest.raises(ValueError, match="singular"):
        schur_complementary_allocation(dict(returns, c=returns["a"]), gamma=0.5)


def _factor_basket(seed):
    """Correlated assets with very different own risk, as in a stock basket."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 16))
    k = max(1, n // 4)
    market = rng.normal(size=(500, k)) * 0.01 @ rng.normal(0.8, 0.6, size=(k, n))
    data = market + rng.normal(size=(500, n)) * 0.006 * rng.uniform(0.4, 3, n)
    return {str(i): data[:, i].tolist() for i in range(n)}


@pytest.mark.parametrize("seed", [22, 28, 33, 84, 89])
def test_volatility_falls_steadily_as_gamma_rises(seed):
    # Sizing a group by dividing by its near-zero conditional budget gave one
    # isolated gamma up to 3.3 times the minimum volatility (seed 28 at 0.7).
    returns = _factor_basket(seed)
    vols = [schur_complementary_allocation(returns, gamma=g).volatility
            for g in np.linspace(0, 1, 21)]
    assert all(b <= a * 1.001 for a, b in zip(vols, vols[1:]))
    assert vols[-1] < vols[0] * 0.95


def test_allocation_is_continuous_at_both_ends():
    returns = _factor_basket(28)
    for edge, inside in [(0.0, 1e-7), (1.0, 1 - 1e-7)]:
        assert schur_complementary_allocation(returns, gamma=inside).weights == pytest.approx(
            schur_complementary_allocation(returns, gamma=edge).weights, abs=2e-5)
