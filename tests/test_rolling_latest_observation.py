"""Platform report3128: the latest rolling window must include today's return."""
import numpy as np
import pytest
from cpz_quant.portfolio.attribution import rolling_attribution
from cpz_quant.portfolio.factors import rolling_factor_exposure


@pytest.mark.parametrize("length", [20, 30])
def test_attribution_includes_latest_return(length):
    rng = np.random.default_rng(24)
    benchmark = rng.normal(0.001, 0.02, length)
    portfolio = 0.4 * benchmark + rng.normal(0, 0.01, length)
    portfolio[-1] = -0.12
    result = rolling_attribution(portfolio.tolist(), benchmark.tolist(), window=20)
    assert len(result["beta"]) == length - 20 + 1
    y, x = portfolio[-20:], benchmark[-20:]
    beta = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    active = y - x
    assert result["beta"][-1] == pytest.approx(beta, abs=5e-5)
    assert result["alpha"][-1] == pytest.approx((y.mean() - beta * x.mean()) * 252 * 100, abs=5e-5)
    assert result["ir"][-1] == pytest.approx(active.mean() / active.std(ddof=1) * np.sqrt(252), abs=5e-5)


@pytest.mark.parametrize("length", [20, 30])
def test_factor_exposure_includes_latest_return(length):
    rng = np.random.default_rng(24)
    factors = rng.normal(0.001, 0.02, (length, 2))
    asset = factors @ np.array([0.8, -0.3])
    asset[-1] = -0.12
    result = rolling_factor_exposure({"asset": asset.tolist()}, {"a": factors[:, 0].tolist(), "b": factors[:, 1].tolist()}, window=20)
    expected = np.linalg.lstsq(factors[-20:], asset[-20:], rcond=None)[0]
    assert len(result["asset"]["a"]) == length - 20 + 1
    assert [result["asset"][f][-1] for f in ["a", "b"]] == pytest.approx(expected, abs=5e-7)
