"""Attribution accounts for every weight and names a holding it cannot measure."""

import numpy as np
import pytest
from cpz_quant.portfolio.attribution import brinson_fachler, risk_attribution
from cpz_quant.portfolio.factors import factor_exposure, factor_risk_decomposition

RETS = {"A": 0.08, "B": 0.06, "C": 0.03, "D": 0.022}
SECTORS = {"A": "Tech", "B": "Tech", "C": "Health", "D": "Energy"}
BENCH = dict.fromkeys(RETS, 0.25)  # returns 4.8%


def _return(weights, rets=RETS):
    return sum(w * rets[a] for a, w in weights.items()) * 100


def test_half_invested_book_shows_its_cash_drag():
    book = dict.fromkeys(RETS, 0.125)
    r = brinson_fachler(book, RETS, BENCH, RETS, SECTORS)
    assert r.total_active_return == pytest.approx(-2.4)
    assert r.unlisted_weight == {"portfolio": 0.5, "benchmark": 0.0}
    assert r.per_sector["(unlisted)"] == pytest.approx(
        {"allocation": 0.5 * -4.8, "selection": 0, "interaction": 0, "total": -2.4})
    # The same as listing the cash as a holding that earns nothing.
    listed = brinson_fachler({**book, "CASH": 0.5}, {**RETS, "CASH": 0.0}, BENCH, RETS,
                             {**SECTORS, "CASH": "Cash"})
    assert listed.unlisted_weight == {"portfolio": 0.0, "benchmark": 0.0}
    assert "(unlisted)" not in listed.per_sector
    assert listed.per_sector["Cash"] == r.per_sector["(unlisted)"]
    assert listed.allocation_effect == r.allocation_effect


@pytest.mark.parametrize("seed", range(20))
def test_total_is_always_portfolio_minus_benchmark(seed):
    rng = np.random.default_rng(seed)
    pw = dict(zip(RETS, rng.normal(0.2, 0.3, 4)))
    bw = dict(zip(RETS, rng.dirichlet(np.ones(4)) * rng.uniform(0.8, 1.0)))
    pr = dict(zip(RETS, rng.normal(0, 0.05, 4)))
    r = brinson_fachler(pw, pr, bw, RETS, SECTORS)
    active = _return(pw, pr) - _return(bw)
    assert r.total_active_return == pytest.approx(active, abs=1e-3)
    assert sum(s["total"] for s in r.per_sector.values()) == pytest.approx(active, abs=1e-3)


def test_a_sector_held_on_one_side_only_is_all_allocation():
    bench = {"A": 0.5, "C": 0.4, "D": 0.1}
    book = {"A": 0.5, "C": 0.3, "B": 0.2}
    sectors = {**SECTORS, "B": "Banks"}
    r = brinson_fachler(book, RETS, bench, RETS, sectors)
    bench_return = _return(bench)
    # Not held: selling 10% of Energy, at Energy's own return.
    assert r.per_sector["Energy"] == pytest.approx(
        {"allocation": -0.1 * (2.2 - bench_return), "selection": 0, "interaction": 0,
         "total": -0.1 * (2.2 - bench_return)}, abs=1e-4)
    # Not in the benchmark: buying 20% of Banks, at the portfolio's return there.
    assert r.per_sector["Banks"]["allocation"] == pytest.approx(0.2 * (6.0 - bench_return))
    assert r.per_sector["Banks"]["interaction"] == 0
    assert r.total_active_return == pytest.approx(_return(book) - bench_return)


def test_float_noise_in_the_weights_is_not_an_unlisted_part():
    tenths = {f"S{i}": 0.1 for i in range(10)}
    assert sum(tenths.values()) != 1
    rets, sectors = dict.fromkeys(tenths, 0.01), dict.fromkeys(tenths, "X")
    r = brinson_fachler(tenths, rets, tenths, rets, sectors)
    assert r.unlisted_weight == {"portfolio": 0.0, "benchmark": 0.0}
    assert list(r.per_sector) == ["X"]


def test_holding_without_risk_data_is_named():
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    book = {"A": 0.3, "B": 0.3, "TSLA": 0.4}
    with pytest.raises(ValueError, match="TSLA"):
        risk_attribution(book, cov, asset_ids=["A", "B"])
    with pytest.raises(ValueError, match="TSLA"):
        factor_risk_decomposition(book, np.ones((2, 1)), np.eye(1), np.ones(2), asset_ids=["A", "B"])
    with pytest.raises(ValueError, match="TSLA"):
        factor_exposure(book, {"A": {"mkt": 1.0}, "B": {"mkt": 0.8}})
    with pytest.raises(ValueError, match="TSLA"):  # a row of NaN read as zero risk
        risk_attribution(book, np.array([[0.04, 0, np.nan], [0, 0.09, np.nan], [np.nan] * 3]))
    with pytest.raises(ValueError, match="cov"):
        risk_attribution(book, cov)
    closed = {"A": 0.5, "B": 0.5, "TSLA": 0.0}
    expected = 100 * np.sqrt(0.25 * 0.04 + 0.25 * 0.09 + 2 * 0.25 * 0.01)
    assert risk_attribution(closed, cov, asset_ids=["A", "B"]).total_risk == pytest.approx(
        expected, abs=1e-4)
