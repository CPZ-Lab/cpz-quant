"""Black-Litterman works in excess returns, so its Sharpe takes no risk-free rate."""

import warnings

import numpy as np
import pytest
from cpz_quant.portfolio.optimization import black_litterman

VOL = np.array([0.16, 0.18, 0.05, 0.15])
CORR = np.array([[1, 0.85, 0.05, 0.1], [0.85, 1, 0.1, 0.2], [0.05, 0.1, 1, 0.3], [0.1, 0.2, 0.3, 1]])
COV = CORR * np.outer(VOL, VOL)
CAPS = {"US": 45.0, "INTL": 20.0, "BOND": 25.0, "GOLD": 10.0}


def _run(rate, views):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return black_litterman(CAPS, COV, views, {k: 0.6 for k in views}, risk_free_rate=rate)


@pytest.mark.parametrize("rate", [0.0, 0.02, 0.043])
def test_market_portfolio_sharpe_is_risk_aversion_times_volatility(rate):
    # With no views the excess return is delta * w'Sw, so Sharpe = delta * vol.
    w = np.array(list(CAPS.values())) / 100
    assert _run(rate, {}).sharpe_ratio == pytest.approx(2.5 * np.sqrt(w @ COV @ w), abs=1e-4)


def test_sharpe_with_views_does_not_depend_on_the_rate():
    base, high = _run(0.0, {"GOLD": 0.05}), _run(0.043, {"GOLD": 0.05})
    assert high == base
    assert base.sharpe_ratio == pytest.approx(base.expected_return / base.volatility, abs=1e-4)


def test_a_rate_that_does_nothing_says_so():
    with pytest.warns(UserWarning, match="risk_free_rate has no effect"):
        black_litterman(CAPS, COV, {}, {}, risk_free_rate=0.043)
    with pytest.raises(ValueError, match="risk_free_rate"):
        black_litterman(CAPS, COV, {}, {}, risk_free_rate=float("nan"))
