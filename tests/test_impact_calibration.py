"""The permanent and temporary terms use different powers."""

import pytest
from cpz_quant.portfolio.costs import almgren_chriss


@pytest.mark.parametrize("trade", [1_000, -1_000, 10_000])
def test_permanent_is_linear_and_temporary_is_sublinear(trade):
    args = (trade, 1_000_000, 0.02)
    result = almgren_chriss(*args)
    assert result.permanent_cost_bps == pytest.approx(0.628 * abs(trade) / 10_000)
    assert result.temporary_cost_bps == pytest.approx(0.142 * 200 * 0.1 ** 0.6, abs=5e-5)
    custom = almgren_chriss(*args, alpha=0.6)
    assert custom.permanent_cost_bps == pytest.approx(
        0.314 * 200 * (abs(trade) / 1_000_000) ** 0.6, abs=5e-5
    )
