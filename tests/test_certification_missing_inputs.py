"""Leaving an input out never grades higher than its worst measured value."""

import dataclasses

import pytest
from cpz_quant.certification import CertLive, CertMetrics, CertRigor, certify

METRICS = CertMetrics(sharpe_ratio=1.3, max_drawdown=-12, profit_factor=1.8, alpha=0.05, beta=0.2)
RIGOR = CertRigor(deflated_sharpe=0.96, probabilistic_sharpe=0.97, num_trials=40, oos_sharpe=1.2,
                  capacity=20_000_000, turnover=2.0)
LIVE = CertLive(sharpe_ratio=1.2, total_trades=60, elapsed_days=120)

# Values from good to the worst the grade can be given, per input.
WEAK = {
    "probabilistic_sharpe": [0.92, 0.8, 0.6, 0.45, 0.0],
    "num_trials": [5, 1, 0],
    "oos_sharpe": [0.4, 0.0, -2.0],
    "capacity": [500_000, 1_000, 0],
    "turnover": [7.0, 40.0],
    "profit_factor": [1.2, 0.9, 0.0],
    "alpha": [0.0, -0.3],
    "beta": [0.5, 1.5],
}


def _grade(live=None, **changes):
    own = {f.name for f in dataclasses.fields(CertMetrics)}
    m = {k: v for k, v in changes.items() if k in own}
    r = {k: v for k, v in changes.items() if k not in own}
    return certify(backtest_verified=True, metrics=dataclasses.replace(METRICS, **m),
                   rigor=dataclasses.replace(RIGOR, **r), live=live)


@pytest.mark.parametrize("live", [None, LIVE])
@pytest.mark.parametrize("name", sorted(WEAK))
def test_leaving_one_input_out_never_beats_a_measured_value(name, live):
    missing = _grade(live, **{name: None})
    assert missing.composite <= min(_grade(live, **{name: v}).composite for v in WEAK[name])


def test_leaving_the_reported_inputs_out_does_not_lift_the_grade():
    worst = {k: WEAK[k][-1] for k in ("probabilistic_sharpe", "num_trials", "turnover",
                                      "profit_factor", "alpha")}
    weak, omitted = _grade(**worst), _grade(**dict.fromkeys(worst))
    assert omitted.composite <= weak.composite < _grade().composite
    assert "ABCD".find(omitted.grade) >= "ABCD".find(weak.grade)


def test_missing_live_sharpe_never_beats_a_losing_live_record():
    missing = _grade(dataclasses.replace(LIVE, sharpe_ratio=None))
    losing = _grade(dataclasses.replace(LIVE, sharpe_ratio=-1.0))
    assert missing.composite <= losing.composite


def test_the_result_names_what_was_missing():
    details = {d.key: d.detail for d in _grade(
        probabilistic_sharpe=None, num_trials=None, profit_factor=None, alpha=None, turnover=None,
    ).dimensions}
    assert "Probabilistic Sharpe" in details["robustness"] and "trial count" in details["robustness"]
    assert "profit factor" in details["risk"] and "analytics" in details["risk"]
    assert "Alpha" in details["factorIndependence"]
    assert "Turnover" in details["capacityCost"]


def test_measured_inputs_grade_as_before():
    # 100, 90, 85 and 100 on robustness, out of sample, capacity and factors;
    # drawdown 12% scores 80: (100*.25 + 90*.2 + 80*.15 + 100*.15 + 85*.1) / .85.
    assert _grade().composite == pytest.approx(78.5 / 0.85, abs=0.05)
