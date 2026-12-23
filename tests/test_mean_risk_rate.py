"""mean_risk_optimize takes a per-period rate and refuses one no portfolio can beat."""

import numpy as np
import pytest
from cpz_quant.portfolio.risk_measures import RiskMeasure, mean_risk_optimize


def _funds():
    z = np.random.default_rng(3410).normal(size=(756, 4))
    z = (z - z.mean(axis=0)) / z.std(axis=0, ddof=1)
    vol = np.array([0.05, 0.09, 0.16, 0.24]) / np.sqrt(252)
    mean = np.array([0.055, 0.075, 0.10, 0.13]) / 252
    return dict(zip(["BOND", "BALANCED", "STOCK", "SMALL"], (mean + z * vol).T))


def _ratio(rate, **kwargs):
    return mean_risk_optimize(_funds(), objective="max_ratio", rf=rate,
                              risk_measure=RiskMeasure.STANDARD_DEVIATION, **kwargs)


def test_per_period_rate_gives_the_tangency_mix():
    data = np.array(list(_funds().values()))
    excess = data.mean(axis=1) - 0.043 / 252
    tangency = np.linalg.solve(np.cov(data), excess)
    assert (tangency > 0).all()  # so the long-only optimum is the closed form
    w = np.array(list(_ratio(0.043 / 252).weights.values()))
    np.testing.assert_allclose(w, tangency / tangency.sum(), atol=5e-3)


def test_yearly_rate_raises_and_names_the_unit():
    # It used to put 100% in the riskiest fund and report success.
    with pytest.raises(ValueError, match="per period.*252"):
        _ratio(0.043)


def test_rate_no_portfolio_can_beat_within_the_limits_raises():
    best_mean = 0.13 / 252
    assert _ratio(best_mean * 0.9).ratio > 0
    with pytest.raises(ValueError, match="per period"):
        _ratio(best_mean * 0.9, max_weight=0.3)
    with pytest.raises(ValueError, match="rf"):
        _ratio(float("nan"))


def test_other_objectives_do_not_depend_on_the_rate():
    low = mean_risk_optimize(_funds(), rf=0.0).weights
    assert mean_risk_optimize(_funds(), rf=0.043).weights == low
