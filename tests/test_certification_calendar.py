"""Contract checks for session and calendar-day equity curves."""

import datetime as dt

import numpy as np
import pytest
from cpz_quant.certification import compute_risk_analytics


def _year():
    dates = [(dt.date(2025, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(366)]
    # Nonzero upside and downside risk with exactly 50% total growth.
    path = np.linspace(0, np.log(1.5), 366)
    return 100 * np.exp(path + 0.02 * np.sin(np.linspace(0, 40 * np.pi, 366))), dates


def test_continuous_calendar_year():
    equity, dates = _year()
    actual = compute_risk_analytics(equity, dates=dates)
    assert actual.annualized_return == 0.5
    assert actual.track_years == 1
    r = np.diff(equity) / equity[:-1]
    sigma = r.std(ddof=1)
    downside = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    drawdown = np.min(equity / np.maximum.accumulate(equity) - 1)
    assert actual.annualized_vol == pytest.approx(sigma * np.sqrt(365), abs=5e-5)
    assert actual.downside_deviation == pytest.approx(downside * np.sqrt(365), abs=5e-5)
    assert actual.sharpe == round(r.mean() / sigma * np.sqrt(365), 3)
    assert actual.sortino == round(r.mean() / downside * np.sqrt(365), 3)
    assert actual.calmar == round(0.5 / abs(drawdown), 3)


def test_exchange_sessions_keep_their_calendar_and_explicit_choice_wins():
    equity, dates = _year()
    weekdays = np.busday_offset("2025-01-01", np.arange(253)).astype(str).tolist()
    session = compute_risk_analytics(equity[:253], dates=weekdays)
    assert session.track_years == 1
    assert session.sharpe == compute_risk_analytics(equity[:253]).sharpe
    forced = compute_risk_analytics(equity, dates=dates, days_per_year=252)
    assert forced.track_years == round(365 / 252, 2)
    assert forced.annualized_return == round(1.5 ** (252 / 365) - 1, 4)
    continuous = compute_risk_analytics(equity, days_per_year=365)
    assert continuous.track_years == 1
    assert continuous.significant == forced.significant
    assert continuous.min_trl_years == pytest.approx(forced.min_trl_years * 252 / 365, abs=0.01)


def test_wipeout_uses_only_elapsed_days():
    equity, dates = _year()
    equity[12] = 0
    actual = compute_risk_analytics(equity, dates=dates)
    assert actual.annualized_return == -1
    assert actual.track_years == round(12 / 365, 2)
    assert actual.calmar is None


def test_refuse_ambiguous_misaligned_or_reversed_dates():
    equity, dates = _year()
    for bad in [dates[:-1], list(reversed(dates)), [dates[0]] + dates[:-1]]:
        with pytest.raises(ValueError, match="dates"):
            compute_risk_analytics(equity, dates=bad)
    with pytest.raises(ValueError, match="days_per_year"):
        compute_risk_analytics(equity, days_per_year=0)
    with pytest.raises(ValueError, match="days_per_year"):
        compute_risk_analytics(equity[1:], dates=[dates[0]] + dates[2:])


def test_only_canonical_dates_are_accepted():
    # Newer Python versions parse "20250101", whose first seven characters are
    # not a month, so the monthly returns would be grouped wrongly.
    equity, dates = _year()
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        compute_risk_analytics(equity, dates=[d.replace("-", "") for d in dates])
