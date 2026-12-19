"""Tests for cpz_quant.alpha_radar (bi-temporal PiT, entity resolution, and IC|held)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from cpz_quant import alpha_radar as ar


def test_bitemporal_as_of_prevents_lookahead_and_tracks_revisions_by_vintage():
    # Observation on Jan 1 was first published Jan 3 as 10.0, then revised Jan 10 to 25.0.
    panel = ar.BiTemporalPanel.from_rows([
        {"symbol": "AAA", "observed_at": "2025-01-01", "available_at": "2025-01-03", "value": 10.0},
        {"symbol": "AAA", "observed_at": "2025-01-01", "available_at": "2025-01-10", "value": 25.0},
        {"symbol": "AAA", "observed_at": "2025-01-08", "available_at": "2025-01-12", "value": 30.0},
    ])

    sliced = panel.as_of([
        "2025-01-02",  # before first publication -> NaN
        "2025-01-05",  # sees initial release 10.0, NEVER revised 25.0
        "2025-01-10",  # sees revised 25.0 on revision day
        "2025-01-12",  # sees newer observed_at value 30.0
    ])
    vals = sliced.values[:, 0]
    assert np.isnan(vals[0])
    assert vals[1] == pytest.approx(10.0)
    assert vals[2] == pytest.approx(25.0)
    assert vals[3] == pytest.approx(30.0)

    # Extra 2-day publication lag delays Jan 10 revision until Jan 12.
    lagged = panel.as_of(["2025-01-10", "2025-01-12"], lag_days=2)
    assert lagged.values[0, 0] == pytest.approx(10.0)
    assert lagged.values[1, 0] == pytest.approx(25.0)

    audit = panel.audit_revisions()
    assert audit.revised_keys == 1
    assert audit.revision_rate == pytest.approx(0.5)
    assert audit.max_abs_revision == pytest.approx(15.0)
    assert audit.pit_integrity_score < 70.0


def test_bitemporal_refuses_time_travel_and_detects_backfill_dump():
    with pytest.raises(ValueError, match="Time-travel"):
        ar.BiTemporalRecord(
            entity="AAA",
            observed_at=date(2025, 3, 10),
            available_at=date(2025, 3, 9),
            value=1.0,
        )

    # 20 historical dates all dumped on a single late available_at (>30d lag).
    base = date(2024, 1, 1)
    dump_day = date(2025, 6, 1)
    rows = [
        {
            "symbol": "AAA",
            "observed_at": (base + timedelta(days=i * 7)).isoformat(),
            "available_at": dump_day.isoformat(),
            "value": float(i),
        }
        for i in range(20)
    ]
    audit = ar.BiTemporalPanel.from_rows(rows).audit_revisions()
    assert audit.suspected_backfill is True
    assert any("backfill" in w.lower() for w in audit.warnings)


def test_compare_vintages_detects_silent_modifications_and_schema_drift():
    prior = [
        {"date": "2025-01-01", "ticker": "AAA", "metric": "100"},
        {"date": "2025-01-02", "ticker": "AAA", "metric": "105"},
        {"date": "2025-01-02", "ticker": "BBB", "metric": "50"},
    ]
    current = [
        {"date": "2025-01-01", "ticker": "AAA", "metric": "112", "extra": "x"},  # silently revised!
        {"date": "2025-01-02", "ticker": "AAA", "metric": "105", "extra": "x"},
        {"date": "2025-01-03", "ticker": "AAA", "metric": "108", "extra": "x"},
    ]
    diff = ar.compare_vintages(prior, current, key_columns=["date", "ticker"], value_columns=["metric"])
    assert diff.rows_added == 1
    assert diff.rows_deleted == 1
    assert diff.rows_modified_historically == 1
    assert diff.unchanged_rows == 1
    assert diff.schema_drifted is True
    assert diff.added_columns == ("extra",)
    assert diff.revision_rate == pytest.approx(0.5)


def test_entity_resolver_point_in_time_disambiguation_and_ambiguity_refusal():
    directory = [
        # Ticker XYZ recycled cleanly between two eras.
        ar.EntityRecord(
            symbol="XYZ",
            legal_name="Old Legacy Corp.",
            cik="0000111111",
            valid_from=date(2015, 1, 1),
            valid_to=date(2020, 12, 31),
        ),
        ar.EntityRecord(
            symbol="XYZ",
            legal_name="New Quantum Holdings Inc.",
            cik="0000222222",
            valid_from=date(2021, 1, 1),
            valid_to=None,
        ),
        ar.EntityRecord(
            symbol="BAS.DE",
            legal_name="BASF SE",
            lei="529900PM64WH8AF1E917",
            aliases=("BASF Aktiengesellschaft",),
        ),
        # Deliberate token-Jaccard tie to verify ambiguous refusal.
        ar.EntityRecord(symbol="A1", legal_name="Apex Bio Labs Inc"),
        ar.EntityRecord(symbol="A2", legal_name="Apex Bio Diagnostics Inc"),
    ]
    themes = [
        ar.ThemeExposure(theme_key="RHINE_KAUB_LEVEL", symbol="BAS.DE", weight=1.0, direction=1.0),
    ]
    resolver = ar.EntityResolver(directory, themes=themes, min_token_jaccard=0.5)

    r_old = resolver.resolve_one(ticker="XYZ", as_of="2018-06-01")
    assert r_old.symbol == "XYZ"
    assert r_old.matched_name == "Old Legacy Corp."

    r_new = resolver.resolve_one(ticker="XYZ", as_of="2023-06-01")
    assert r_new.symbol == "XYZ"
    assert r_new.matched_name == "New Quantum Holdings Inc."

    r_lei = resolver.resolve_one(lei="529900PM64WH8AF1E917")
    assert r_lei.symbol == "BAS.DE" and r_lei.method == "lei"

    r_alias = resolver.resolve_one(name="BASF Aktiengesellschaft")
    assert r_alias.symbol == "BAS.DE" and r_alias.method == "alias"

    # Ambiguous query between A1 and A2 must be refused, never guessed.
    r_ambig = resolver.resolve_one(name="Apex Bio")
    assert r_ambig.symbol is None and r_ambig.method == "ambiguous"
    assert set(r_ambig.candidates) == {"A1", "A2"}

    report = resolver.resolve_records([
        {"company_name": "BASF SE", "available_at": "2025-01-05"},
        {"company_name": "Unknown Private Widget LLC", "available_at": "2025-01-05"},
    ])
    assert report.total_rows == 2
    assert report.mapped_rows == 1
    assert report.unmapped_rows == 1
    assert report.coverage_rate == pytest.approx(0.5)
    assert "Unknown Private Widget LLC" in report.unmapped_examples

    expanded = resolver.expand_theme_series(
        "RHINE_KAUB_LEVEL",
        [{"observed_at": "2025-08-01", "available_at": "2025-08-02", "value": 92.0}],
    )
    assert len(expanded) == 1
    assert expanded[0]["symbol"] == "BAS.DE" and expanded[0]["value"] == pytest.approx(92.0)


def _synthetic_cross_section(seed: int = 42, n_dates: int = 180, n_syms: int = 40):
    rng = np.random.default_rng(seed)
    start = date(2023, 1, 2)
    dates = tuple(start + timedelta(days=i) for i in range(n_dates))
    symbols = tuple(f"S{j:02d}" for j in range(n_syms))

    # Latent orthogonal factors generating forward returns:
    # f_held is already owned by the book; f_new is a genuinely orthogonal source.
    f_held = rng.normal(0.0, 1.0, size=(n_dates, n_syms))
    f_new = rng.normal(0.0, 1.0, size=(n_dates, n_syms))
    noise = rng.normal(0.0, 1.0, size=(n_dates, n_syms))

    # True next-period excess return panel (no overlap bias when rebalance_step=1).
    fwd_ret = 0.015 * f_held + 0.012 * f_new + 0.03 * noise

    # Candidate 1: near-duplicate of held factor (high raw IC, ZERO incremental IC).
    cand_dup = f_held + rng.normal(0.0, 0.25, size=(n_dates, n_syms))
    # Candidate 2: genuinely orthogonal alpha signal (shifted so lag_days=1 aligns cleanly).
    cand_orth = np.vstack([f_new[1:], rng.normal(0.0, 1.0, size=(1, n_syms))])
    # Candidate 3: pure noise.
    cand_noise = rng.normal(0.0, 1.0, size=(n_dates, n_syms))

    target = ar.WidePanel(dates=dates, symbols=symbols, values=fwd_ret)
    held_panel = ar.WidePanel(dates=dates, symbols=symbols, values=f_held)
    return dates, symbols, target, held_panel, {
        "duplicate_of_held": ar.WidePanel(dates=dates, symbols=symbols, values=cand_dup),
        "orthogonal_alpha": ar.WidePanel(dates=dates, symbols=symbols, values=cand_orth),
        "pure_noise": ar.WidePanel(dates=dates, symbols=symbols, values=cand_noise),
    }


def test_screen_incremental_ic_kills_duplicate_and_detects_orthogonal_complement():
    dates, symbols, target, held_panel, cands = _synthetic_cross_section()
    report = ar.screen_incremental_ic(
        cands,
        target=target,
        held={"book_factor": held_panel},
        horizon=1,
        rebalance_step=1,
        min_names=20,
        lag_days=1,
        lag_stress_days=(0, 1, 2),
        cost_bps=2.0,
        include_positive_control=True,
    )
    by_name = {r.name: r for r in report.results}

    # Duplicate has high raw IC when lag=0, and even at lag=1 shares >0 overlap or adds no alpha.
    assert by_name["duplicate_of_held"].verdict == "no_evidence"
    assert by_name["pure_noise"].verdict == "no_evidence"

    # Orthogonal complement passes IC|held, cross-run BH FDR, split-half stability, and net IR.
    orth = by_name["orthogonal_alpha"]
    assert orth.verdict == "adds"
    assert orth.shared_full_r2 < 0.10
    assert orth.ic_inc > 0.15
    assert orth.t_inc > 4.0
    assert orth.sign_stable is True
    assert orth.net_ir > 0.0
    assert 1 in orth.lag_curve

    # Positive control confirms pipeline power and does NOT inflate cross-run trial count.
    assert report.positive_control is not None
    assert report.positive_control.ic_inc > 0.30
    assert report.cross_run_trials_for_target == 3


def test_duplicate_at_zero_lag_shows_high_shared_r2_and_zero_incremental_ic():
    dates, symbols, target, held_panel, cands = _synthetic_cross_section()
    report = ar.screen_incremental_ic(
        {"duplicate_of_held": cands["duplicate_of_held"]},
        target=target,
        held={"book_factor": held_panel},
        horizon=1,
        rebalance_step=1,
        min_names=20,
        lag_days=0,
    )
    dup = report.results[0]
    assert dup.ic > 0.25
    assert dup.shared_max_r2 > 0.70
    assert abs(dup.ic_inc) < 0.06
    assert dup.verdict == "no_evidence"
    assert any("lag_days=0" in w for w in dup.warnings)


def test_cross_run_screening_ledger_deflates_repeated_fishing_and_roundtrips():
    dates, symbols, target, held_panel, cands = _synthetic_cross_section()
    # Pre-seed ledger with 60 prior null trials against the exact same target.
    target_hash = ar.screen_incremental_ic(
        {"pure_noise": cands["pure_noise"]},
        target=target,
        held={"book_factor": held_panel},
        horizon=1,
        rebalance_step=1,
        min_names=20,
        lag_days=1,
    ).target_hash

    prior_entries = [
        ar.LedgerEntry(
            target_hash=target_hash,
            candidate_name=f"null_{i}",
            candidate_hash=f"hash_{i:04d}",
            spec_hash="spec_prior",
            ic_inc=0.005,
            t_inc=0.5,
            p_value=0.60,
            lag_days=1,
        )
        for i in range(60)
    ]
    # Add one borderline p=0.04 entry.
    borderline = ar.LedgerEntry(
        target_hash=target_hash,
        candidate_name="borderline",
        candidate_hash="hash_border",
        spec_hash="spec_border",
        ic_inc=0.03,
        t_inc=2.05,
        p_value=0.04,
        lag_days=1,
    )
    ledger = ar.ScreeningLedger(prior_entries + [borderline])
    restored = ar.ScreeningLedger.from_dict(ledger.to_dict())
    q_map = restored.cross_run_q_values(target_hash)
    # 0.04 across 61 trials with 60 p=0.60 nulls -> BH step-up gives q = 0.60 (killed at alpha=0.10).
    assert q_map[("hash_border", "spec_border")] == pytest.approx(0.60)
    assert q_map[("hash_border", "spec_border")] > 0.10


def test_polars_dataframe_and_universe_mask_work_without_pandas():
    rng = np.random.default_rng(7)
    n_dates, n_syms = 90, 12
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(n_dates)]
    syms = [f"T{j}" for j in range(n_syms)]

    # Build positive random-walk price DataFrame in Polars.
    px_cols = {"date": dates}
    mask_cols = {"date": dates}
    sig_cols = {"date": dates}
    for j, s in enumerate(syms):
        rets = rng.normal(0.0005, 0.015, size=n_dates)
        px_cols[s] = (100.0 * np.cumprod(1.0 + rets)).tolist()
        # Last 2 symbols enter the universe only in the second half (point-in-time mask).
        mask_cols[s] = [0.0 if (j >= 10 and i < 45) else 1.0 for i in range(n_dates)]
        sig_cols[s] = rng.normal(0.0, 1.0, size=n_dates).tolist()

    px_df = pl.DataFrame(px_cols)
    mask_df = pl.DataFrame(mask_cols)
    sig_df = pl.DataFrame(sig_cols)

    fwd = ar.build_forward_returns(px_df, horizon=5, neutralize="market", universe_mask=mask_df)
    assert np.all(np.isnan(fwd.values[:45, 10:]))

    report = ar.screen_incremental_ic(
        {"polars_signal": sig_df},
        prices=px_df,
        universe_mask=mask_df,
        horizon=5,
        rebalance_step=5,
        min_names=8,
        lag_days=1,
        decay_horizons=(1, 5),
    )
    assert report.n_symbols == n_syms
    assert 1 in report.results[0].horizon_decay
    assert 5 in report.results[0].horizon_decay
