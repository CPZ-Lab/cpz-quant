"""Orthogonal incremental Information Coefficient (IC|held) screening and
cross-run false-discovery control.

Answers the core quantitative data-evaluation question without exposing a
fund's proprietary code or portfolio:

    Given the signals a book already runs (or its daily residual returns),
    does a candidate dataset add genuine, point-in-time, orthogonal predictive
    power after overlapping-window autocorrelation, transaction costs,
    publication lag, and cross-run multiple-testing deflation?

References
----------
- Newey, W. K. & West, K. D. (1987). "A Simple, Positive Semi-Definite,
  Heteroskedasticity and Autocorrelation Consistent Covariance Matrix."
  Econometrica, 55(3), 703-708.
- Benjamini, Y. & Hochberg, Y. (1995). "Controlling the False Discovery Rate:
  A Practical and Powerful Approach to Multiple Testing." JRSS-B, 57(1), 289-300.
- Grinold, R. C. & Kahn, R. N. (1999). Active Portfolio Management.
- Lopez de Prado, M. & Fabozzi, F. (2026). "The False Discovery Rate in
  Finance: Identification Failure and Search-Adjusted Estimation."
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from math import erfc, sqrt
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.stats import rankdata

from cpz_quant.alpha_radar.pit import BiTemporalPanel, DateLike, WidePanel, _parse_date

PanelInput = Union[WidePanel, BiTemporalPanel, Mapping[str, Mapping[DateLike, float]], Any]


def _coerce_wide_panel(data: Any, *, date_col: str = "date") -> WidePanel:
    """Coerce WidePanel, dict-of-dicts, Polars, or pandas DataFrame to WidePanel."""
    if isinstance(data, WidePanel):
        return data

    # Mapping: {symbol: {date: value}}
    if isinstance(data, Mapping):
        if not data:
            raise ValueError("Panel mapping cannot be empty")
        sym_maps: Dict[str, Dict[date, float]] = {}
        all_dates = set()
        for sym, series in data.items():
            if not isinstance(series, Mapping):
                raise TypeError(f"Expected date->value mapping for symbol {sym!r}")
            parsed_s: Dict[date, float] = {}
            for d_raw, v in series.items():
                d = _parse_date(d_raw, "date")
                all_dates.add(d)
                parsed_s[d] = np.nan if v is None else float(v)
            sym_maps[str(sym)] = parsed_s
        dates = tuple(sorted(all_dates))
        symbols = tuple(sorted(sym_maps.keys()))
        mat = np.full((len(dates), len(symbols)), np.nan, dtype=float)
        date_idx = {d: i for i, d in enumerate(dates)}
        for j, sym in enumerate(symbols):
            for d, v in sym_maps[sym].items():
                mat[date_idx[d], j] = v
        return WidePanel(dates=dates, symbols=symbols, values=mat)

    cls = type(data)
    root = cls.__module__.split(".")[0]
    if root == "polars" and cls.__name__ == "DataFrame":
        if date_col not in data.columns:
            raise ValueError(f"Polars DataFrame must include a {date_col!r} column")
        raw_dates = data[date_col].to_list()
        dates = tuple(_parse_date(d, date_col) for d in raw_dates)
        sym_cols = [
            name for name, dtype in zip(data.columns, data.dtypes)
            if name != date_col and dtype.is_numeric()
        ]
        if not sym_cols:
            raise ValueError("Polars DataFrame has no numeric symbol columns")
        mat = np.column_stack([
            np.asarray([np.nan if v is None else float(v) for v in data[c].to_list()], dtype=float)
            for c in sym_cols
        ])
        order = np.argsort([d.toordinal() for d in dates])
        return WidePanel(
            dates=tuple(dates[i] for i in order),
            symbols=tuple(sym_cols),
            values=mat[order],
        )

    if root == "pandas" and cls.__name__ == "DataFrame":
        df = data
        if date_col in df.columns:
            raw_dates = df[date_col].tolist()
            num_df = df.drop(columns=[date_col]).select_dtypes(include="number")
        else:
            raw_dates = df.index.tolist()
            num_df = df.select_dtypes(include="number")
        if num_df.shape[1] == 0:
            raise ValueError("pandas DataFrame has no numeric symbol columns")
        dates = tuple(_parse_date(d, "date") for d in raw_dates)
        mat = num_df.to_numpy(dtype=float)
        order = np.argsort([d.toordinal() for d in dates])
        return WidePanel(
            dates=tuple(dates[i] for i in order),
            symbols=tuple(str(c) for c in num_df.columns),
            values=mat[order],
        )

    raise TypeError(
        f"Expected WidePanel, Polars/pandas DataFrame, or {{symbol: {{date: value}}}} mapping, "
        f"got {type(data).__name__}"
    )


def _align_panel(panel: WidePanel, dates: Tuple[date, ...], symbols: Tuple[str, ...]) -> np.ndarray:
    """Align ``panel`` onto ``(dates, symbols)`` with NaN for missing cells."""
    out = np.full((len(dates), len(symbols)), np.nan, dtype=float)
    src_date = {d: i for i, d in enumerate(panel.dates)}
    src_sym = {s: j for j, s in enumerate(panel.symbols)}
    row_pairs = [(i, src_date[d]) for i, d in enumerate(dates) if d in src_date]
    col_pairs = [(j, src_sym[s]) for j, s in enumerate(symbols) if s in src_sym]
    if not row_pairs or not col_pairs:
        return out
    dst_r = np.asarray([p[0] for p in row_pairs], dtype=int)
    src_r = np.asarray([p[1] for p in row_pairs], dtype=int)
    dst_c = np.asarray([p[0] for p in col_pairs], dtype=int)
    src_c = np.asarray([p[1] for p in col_pairs], dtype=int)
    out[np.ix_(dst_r, dst_c)] = panel.values[np.ix_(src_r, src_c)]
    return out


def build_forward_returns(
    prices: Any,
    *,
    horizon: int = 21,
    neutralize: Optional[str] = "market",
    sectors: Optional[Mapping[str, str]] = None,
    universe_mask: Optional[Any] = None,
) -> WidePanel:
    """Compute forward ``horizon``-bar returns with optional market/sector
    neutralization and point-in-time universe masking (preventing survivorship bias).
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if neutralize not in (None, "market", "sector"):
        raise ValueError(f"neutralize must be None, 'market', or 'sector', got {neutralize!r}")
    px = _coerce_wide_panel(prices)
    vals = px.values.astype(float, copy=True)
    if np.any(vals[np.isfinite(vals)] <= 0.0):
        raise ValueError("prices must be strictly positive wherever finite")

    T, N = vals.shape
    fwd = np.full((T, N), np.nan, dtype=float)
    if T > horizon:
        with np.errstate(divide="ignore", invalid="ignore"):
            fwd[:-horizon] = vals[horizon:] / vals[:-horizon] - 1.0

    if universe_mask is not None:
        mask_panel = _coerce_wide_panel(universe_mask)
        aligned_mask = _align_panel(mask_panel, px.dates, px.symbols)
        active = np.isfinite(aligned_mask) & (aligned_mask > 0.0)
        fwd = np.where(active, fwd, np.nan)

    if neutralize == "market":
        has_val = np.any(np.isfinite(fwd), axis=1)
        if np.any(has_val):
            row_means = np.nanmean(fwd[has_val], axis=1, keepdims=True)
            fwd[has_val] = fwd[has_val] - row_means
    elif neutralize == "sector":
        if not sectors:
            raise ValueError("sectors mapping is required when neutralize='sector'")
        sector_groups: Dict[str, List[int]] = {}
        known_mask = np.zeros(N, dtype=bool)
        for j, sym in enumerate(px.symbols):
            sec = sectors.get(sym)
            if sec:
                sector_groups.setdefault(str(sec), []).append(j)
                known_mask[j] = True
        if not sector_groups:
            raise ValueError("sectors mapping matched zero symbols in prices")
        fwd[:, ~known_mask] = np.nan
        for cols in sector_groups.values():
            idx = np.asarray(cols, dtype=int)
            sub = fwd[:, idx]
            has_val = np.any(np.isfinite(sub), axis=1)
            if np.any(has_val):
                sec_means = np.nanmean(sub[has_val], axis=1, keepdims=True)
                sub[has_val] = sub[has_val] - sec_means
                fwd[:, idx] = sub

    return WidePanel(dates=px.dates, symbols=px.symbols, values=fwd)


def cross_sectional_rank(x: np.ndarray) -> np.ndarray:
    """Rank-normalise a 1-D cross-section onto [-1, 1]; NaN when < 2 finite values."""
    out = np.full_like(x, np.nan, dtype=float)
    ok = np.isfinite(x)
    n = int(ok.sum())
    if n < 2:
        return out
    ranks = rankdata(x[ok], method="average")
    out[ok] = (ranks - 1.0) / (n - 1.0) * 2.0 - 1.0
    return out


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation on finite pairs; NaN when degenerate."""
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < 3:
        return float("nan")
    ra = rankdata(a[ok], method="average")
    rb = rankdata(b[ok], method="average")
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = float(np.sqrt(np.dot(ra, ra) * np.dot(rb, rb)))
    if denom <= 0.0:
        return float("nan")
    return float(np.dot(ra, rb) / denom)


def newey_west_tstat(series: Sequence[float], lags: int) -> float:
    """Newey-West (1987) HAC t-statistic for mean == 0 with Bartlett kernel."""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if lags < 0:
        raise ValueError(f"lags must be >= 0, got {lags}")
    if n < lags + 5:
        return float("nan")
    e = x - x.mean()
    s = float(np.dot(e, e) / n)
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        s += 2.0 * weight * float(np.dot(e[lag:], e[:-lag]) / n)
    if s <= 0.0:
        return float("nan")
    return float(x.mean() / sqrt(s / n))


def two_sided_p_value(t_stat: float) -> float:
    if not np.isfinite(t_stat):
        return float("nan")
    return float(erfc(abs(t_stat) / sqrt(2.0)))


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg (1995) step-up FDR-adjusted q-values."""
    p = np.asarray(p_values, dtype=float)
    out = np.full_like(p, np.nan, dtype=float)
    idx = np.where(np.isfinite(p))[0]
    if idx.size == 0:
        return out
    order = idx[np.argsort(p[idx])]
    m = len(order)
    prev = 1.0
    for rank_from_end, i in enumerate(order[::-1], start=1):
        rank = m - rank_from_end + 1
        prev = min(prev, float(p[i]) * m / rank)
        out[i] = min(prev, 1.0)
    return out


def _fingerprint_panel(panel: WidePanel) -> str:
    h = hashlib.sha256()
    h.update(",".join(d.isoformat() for d in panel.dates).encode("utf-8"))
    h.update(b"|")
    h.update(",".join(panel.symbols).encode("utf-8"))
    h.update(b"|")
    arr = np.nan_to_num(panel.values, nan=-999999.0).round(8)
    h.update(arr.tobytes())
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class LedgerEntry:
    """One recorded screening test in a cross-run multiple-testing ledger."""

    target_hash: str
    candidate_name: str
    candidate_hash: str
    spec_hash: str
    ic_inc: float
    t_inc: float
    p_value: float
    lag_days: int


class ScreeningLedger:
    """Pure, serializable cross-run trial ledger for FDR control.

    Adjusting p-values within one screening run fails to account for prior
    runs against the same target (cross-run selection bias). This ledger keeps
    every tested candidate in pure memory and serializes cleanly via
    :meth:`to_dict` / :meth:`from_dict` so an outer SDK or application can
    persist it without adding file I/O inside ``cpz-quant``.
    """

    def __init__(self, entries: Sequence[LedgerEntry] = ()) -> None:
        self._entries: List[LedgerEntry] = list(entries)

    @property
    def entries(self) -> Tuple[LedgerEntry, ...]:
        return tuple(self._entries)

    def record(self, entry: LedgerEntry) -> "ScreeningLedger":
        """Return a new ledger with ``entry`` appended (idempotent on exact key)."""
        key = (entry.target_hash, entry.candidate_hash, entry.spec_hash)
        existing_keys = {(e.target_hash, e.candidate_hash, e.spec_hash) for e in self._entries}
        if key in existing_keys:
            return ScreeningLedger(self._entries)
        return ScreeningLedger(self._entries + [entry])

    def trials_for_target(self, target_hash: str) -> Tuple[LedgerEntry, ...]:
        return tuple(e for e in self._entries if e.target_hash == target_hash)

    def cross_run_q_values(self, target_hash: str) -> Dict[Tuple[str, str], float]:
        """Benjamini-Hochberg q-values across EVERY trial recorded for ``target_hash``."""
        subset = self.trials_for_target(target_hash)
        if not subset:
            return {}
        qvals = benjamini_hochberg([e.p_value for e in subset])
        return {
            (e.candidate_hash, e.spec_hash): float(q)
            for e, q in zip(subset, qvals)
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "entries": [
                {
                    "target_hash": e.target_hash,
                    "candidate_name": e.candidate_name,
                    "candidate_hash": e.candidate_hash,
                    "spec_hash": e.spec_hash,
                    "ic_inc": e.ic_inc,
                    "t_inc": e.t_inc,
                    "p_value": e.p_value,
                    "lag_days": e.lag_days,
                }
                for e in self._entries
            ],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ScreeningLedger":
        raw_entries = payload.get("entries", [])
        if not isinstance(raw_entries, list):
            raise ValueError("ScreeningLedger payload 'entries' must be a list")
        parsed = [
            LedgerEntry(
                target_hash=str(item["target_hash"]),
                candidate_name=str(item["candidate_name"]),
                candidate_hash=str(item["candidate_hash"]),
                spec_hash=str(item["spec_hash"]),
                ic_inc=float(item["ic_inc"]),
                t_inc=float(item["t_inc"]),
                p_value=float(item["p_value"]),
                lag_days=int(item["lag_days"]),
            )
            for item in raw_entries
        ]
        return cls(parsed)


@dataclass(frozen=True)
class CandidateICResult:
    """Orthogonal incremental alpha evaluation for one candidate dataset."""

    name: str
    usable_dates: int
    coverage: float
    shared_max_r2: float
    shared_full_r2: float
    ic: float
    t_ic: float
    ic_inc: float
    t_inc: float
    p_value: float
    p_bh_run: float
    p_bh_cross_run: float
    ic_first_half: float
    ic_second_half: float
    sign_stable: bool
    mean_rank_turnover: float
    gross_spread_ann: float
    net_spread_ann: float
    net_ir: float
    lag_curve: Dict[int, float]
    horizon_decay: Dict[int, float]
    verdict: str  # adds | marginal_low_coverage | no_evidence
    warnings: Tuple[str, ...]


@dataclass(frozen=True)
class ScreeningReport:
    """Complete orthogonal incremental-IC screening output."""

    target_hash: str
    n_dates: int
    n_symbols: int
    rebalance_step: int
    newey_west_lags: int
    held_names: Tuple[str, ...]
    cross_run_trials_for_target: int
    results: Tuple[CandidateICResult, ...]
    positive_control: Optional[CandidateICResult]
    updated_ledger: ScreeningLedger


def _residualize_against_held(
    cand_ranked: np.ndarray,
    held_ranked_cols: Sequence[np.ndarray],
) -> Tuple[np.ndarray, float, float]:
    """Cross-sectional OLS residual of ``cand_ranked`` on ``[1, held...]``.

    Returns ``(residual, max_single_r2, full_multivariate_r2)``.
    """
    if not held_ranked_cols:
        return cand_ranked.copy(), 0.0, 0.0

    X = np.column_stack([np.ones(len(cand_ranked))] + list(held_ranked_cols))
    beta, *_ = np.linalg.lstsq(X, cand_ranked, rcond=None)
    fitted = X @ beta
    resid = cand_ranked - fitted

    ss_tot = float(np.sum((cand_ranked - cand_ranked.mean()) ** 2))
    ss_res = float(np.sum((resid - resid.mean()) ** 2))
    full_r2 = max(0.0, min(1.0, 1.0 - ss_res / ss_tot)) if ss_tot > 0 else 0.0

    max_single = 0.0
    for h in held_ranked_cols:
        if np.std(h) > 0 and np.std(cand_ranked) > 0:
            corr = float(np.corrcoef(cand_ranked, h)[0, 1])
            if np.isfinite(corr):
                r2 = corr * corr
                if r2 > max_single:
                    max_single = r2
    return resid, max_single, full_r2


def _evaluate_candidate_matrix(
    cand_mat: np.ndarray,
    held_mats: Sequence[np.ndarray],
    tgt_mat: np.ndarray,
    date_indices: Sequence[int],
    min_names: int,
    rebalance_step: int,
    nw_lags: int,
    cost_bps: float,
) -> Dict[str, Any]:
    ics: List[float] = []
    ic_incs: List[float] = []
    max_r2s: List[float] = []
    full_r2s: List[float] = []
    covers: List[float] = []
    gross_rets: List[float] = []
    turnovers: List[float] = []
    prev_weights: Optional[np.ndarray] = None
    used_pos: List[int] = []

    N = tgt_mat.shape[1]
    for pos, idx in enumerate(date_indices):
        c_row = cand_mat[idx]
        t_row = tgt_mat[idx]
        ok = np.isfinite(c_row) & np.isfinite(t_row)
        for hm in held_mats:
            ok &= np.isfinite(hm[idx])
        target_valid = int(np.isfinite(t_row).sum())
        covers.append(int(ok.sum()) / max(1, target_valid))
        if int(ok.sum()) < min_names:
            continue

        cr = cross_sectional_rank(c_row[ok])
        if not np.isfinite(cr).all() or float(np.std(cr)) == 0.0:
            continue
        hr = [cross_sectional_rank(hm[idx, ok]) for hm in held_mats]
        resid, max_r2, full_r2 = _residualize_against_held(cr, hr)
        if float(np.std(resid)) == 0.0:
            continue

        ic = spearman_corr(cr, t_row[ok])
        ic_inc = spearman_corr(resid, t_row[ok])
        if not (np.isfinite(ic) and np.isfinite(ic_inc)):
            continue

        # Dollar-neutral rank-weighted unit-gross portfolio on the residualized signal.
        w_active = resid - resid.mean()
        gross_norm = float(np.sum(np.abs(w_active)))
        w_full = np.zeros(N, dtype=float)
        if gross_norm > 0.0:
            w_full[ok] = w_active / gross_norm
        period_gross = float(np.dot(w_full[ok], t_row[ok]))
        if prev_weights is not None:
            # One-way turnover = 0.5 * L1 change in unit-gross weights.
            to = 0.5 * float(np.sum(np.abs(w_full - prev_weights)))
            turnovers.append(to)
        prev_weights = w_full

        ics.append(ic)
        ic_incs.append(ic_inc)
        max_r2s.append(max_r2)
        full_r2s.append(full_r2)
        gross_rets.append(period_gross)
        used_pos.append(pos)

    if not ic_incs:
        return {"usable_dates": 0, "coverage": float(np.mean(covers)) if covers else 0.0}

    mid = len(ic_incs) // 2
    h1 = float(np.mean(ic_incs[:mid])) if mid > 0 else float("nan")
    h2 = float(np.mean(ic_incs[mid:])) if mid < len(ic_incs) else float("nan")
    mean_ic = float(np.mean(ics))
    mean_ic_inc = float(np.mean(ic_incs))
    t_ic = newey_west_tstat(ics, nw_lags)
    t_inc = newey_west_tstat(ic_incs, nw_lags)
    pval = two_sided_p_value(t_inc)

    periods_per_year = 252.0 / max(1, rebalance_step)
    mean_to = float(np.mean(turnovers)) if turnovers else 0.0
    cost_per_period = mean_to * (cost_bps / 10000.0) * 2.0
    net_series = np.asarray(gross_rets, dtype=float) - cost_per_period
    gross_ann = float(np.mean(gross_rets) * periods_per_year)
    net_ann = float(np.mean(net_series) * periods_per_year)
    net_sd = float(np.std(net_series, ddof=1)) if len(net_series) >= 2 else float("nan")
    net_ir = float((np.mean(net_series) / net_sd) * sqrt(periods_per_year)) if (np.isfinite(net_sd) and net_sd > 0) else 0.0

    return {
        "usable_dates": len(ic_incs),
        "coverage": float(np.mean(covers)),
        "shared_max_r2": float(np.mean(max_r2s)),
        "shared_full_r2": float(np.mean(full_r2s)),
        "ic": mean_ic,
        "t_ic": t_ic,
        "ic_inc": mean_ic_inc,
        "t_inc": t_inc,
        "p_value": pval,
        "ic_first_half": h1,
        "ic_second_half": h2,
        "sign_stable": bool(np.isfinite(h1) and np.isfinite(h2) and np.sign(h1) == np.sign(h2) and h1 != 0.0),
        "mean_rank_turnover": mean_to,
        "gross_spread_ann": gross_ann,
        "net_spread_ann": net_ann,
        "net_ir": net_ir,
    }


def screen_incremental_ic(
    candidates: Mapping[str, PanelInput],
    *,
    target: Optional[Any] = None,
    prices: Optional[Any] = None,
    held: Optional[Mapping[str, Any]] = None,
    horizon: int = 21,
    neutralize: Optional[str] = "market",
    sectors: Optional[Mapping[str, str]] = None,
    universe_mask: Optional[Any] = None,
    rebalance_step: int = 5,
    min_names: int = 20,
    lag_days: int = 1,
    lag_stress_days: Sequence[int] = (0, 1, 2, 5),
    decay_horizons: Sequence[int] = (1, 5, 10, 21),
    cost_bps: float = 10.0,
    fdr_alpha: float = 0.10,
    ledger: Optional[ScreeningLedger] = None,
    include_positive_control: bool = False,
) -> ScreeningReport:
    """Screen candidate datasets for orthogonal incremental IC against a book.

    Provide either ``target`` (e.g., your own VPC-computed book residual
    returns so CPZ never sees your signals) or ``prices`` (from which forward
    returns are computed via :func:`build_forward_returns`).

    Any ``BiTemporalPanel`` candidate is sliced strictly point-in-time via
    :meth:`BiTemporalPanel.as_of` with ``lag_days``. Wide-panel candidates are
    shifted by ``lag_days`` rows; passing ``lag_days=0`` emits an explicit
    look-ahead warning rather than trusting zero lag silently.
    """
    if not candidates:
        raise ValueError("candidates must contain at least one dataset")
    if target is None and prices is None:
        raise ValueError("Provide either target or prices")
    if rebalance_step < 1:
        raise ValueError(f"rebalance_step must be >= 1, got {rebalance_step}")
    if min_names < 5:
        raise ValueError(f"min_names must be >= 5, got {min_names}")
    if lag_days < 0:
        raise ValueError(f"lag_days must be >= 0 (negative lag is look-ahead), got {lag_days}")
    if cost_bps < 0:
        raise ValueError(f"cost_bps must be >= 0, got {cost_bps}")
    if not (0.0 < fdr_alpha < 1.0):
        raise ValueError(f"fdr_alpha must be in (0, 1), got {fdr_alpha}")

    price_panel = _coerce_wide_panel(prices) if prices is not None else None
    if target is not None:
        target_panel = _coerce_wide_panel(target)
        if universe_mask is not None:
            m_panel = _coerce_wide_panel(universe_mask)
            m_aligned = _align_panel(m_panel, target_panel.dates, target_panel.symbols)
            masked_vals = np.where(np.isfinite(m_aligned) & (m_aligned > 0.0), target_panel.values, np.nan)
            target_panel = WidePanel(target_panel.dates, target_panel.symbols, masked_vals)
    else:
        assert price_panel is not None
        target_panel = build_forward_returns(
            price_panel,
            horizon=horizon,
            neutralize=neutralize,
            sectors=sectors,
            universe_mask=universe_mask,
        )

    dates = target_panel.dates
    symbols = target_panel.symbols
    tgt_mat = target_panel.values

    held_names: Tuple[str, ...] = tuple(held.keys()) if held else ()
    held_mats: List[np.ndarray] = []
    if held:
        for h_name, h_data in held.items():
            if isinstance(h_data, BiTemporalPanel):
                hp = h_data.as_of(dates, lag_days=0, symbols=symbols)
            else:
                hp = _coerce_wide_panel(h_data)
            held_mats.append(_align_panel(hp, dates, symbols))

    date_indices = [
        i for i in range(0, len(dates), rebalance_step)
        if int(np.isfinite(tgt_mat[i]).sum()) >= min_names
    ]
    if len(date_indices) < 10:
        raise ValueError(
            f"Only {len(date_indices)} usable rebalance dates with >= {min_names} names; "
            "widen the sample or lower min_names."
        )

    nw_lags = max(1, horizon // rebalance_step)
    target_hash = _fingerprint_panel(target_panel)
    spec_blob = json.dumps(
        {
            "held": list(held_names),
            "horizon": horizon,
            "neutralize": neutralize,
            "rebalance_step": rebalance_step,
            "min_names": min_names,
            "lag_days": lag_days,
            "cost_bps": cost_bps,
        },
        sort_keys=True,
    )
    spec_hash = hashlib.sha256(spec_blob.encode("utf-8")).hexdigest()[:16]

    # Precompute decay targets when prices are available.
    decay_targets: Dict[int, np.ndarray] = {}
    if price_panel is not None:
        for dh in decay_horizons:
            if dh < 1:
                continue
            dtgt = build_forward_returns(
                price_panel, horizon=dh, neutralize=neutralize, sectors=sectors, universe_mask=universe_mask
            )
            decay_targets[int(dh)] = _align_panel(dtgt, dates, symbols)

    working_ledger = ledger if ledger is not None else ScreeningLedger()
    raw_results: List[Tuple[str, str, Dict[str, Any], Dict[int, float], Dict[int, float], Tuple[str, ...]]] = []

    for name, cand_input in candidates.items():
        warnings_list: List[str] = []
        if lag_days == 0 and not isinstance(cand_input, BiTemporalPanel):
            warnings_list.append(
                "lag_days=0 on a wide panel assumes values were known on their stamp date (look-ahead risk)."
            )

        if isinstance(cand_input, BiTemporalPanel):
            audit = cand_input.audit_revisions()
            warnings_list.extend(audit.warnings)
            primary_panel = cand_input.as_of(dates, lag_days=lag_days, symbols=symbols)
            cand_hash = _fingerprint_panel(primary_panel)
            cand_mat = _align_panel(primary_panel, dates, symbols)

            lag_curve: Dict[int, float] = {}
            for ld in lag_stress_days:
                if ld < 0:
                    continue
                lp = cand_input.as_of(dates, lag_days=int(ld), symbols=symbols)
                lm = _align_panel(lp, dates, symbols)
                res_l = _evaluate_candidate_matrix(
                    lm, held_mats, tgt_mat, date_indices, min_names, rebalance_step, nw_lags, cost_bps
                )
                if res_l["usable_dates"] > 0:
                    lag_curve[int(ld)] = round(float(res_l["ic_inc"]), 6)
        else:
            base_panel = _coerce_wide_panel(cand_input)
            primary_panel = base_panel.shift_rows(lag_days)
            cand_hash = _fingerprint_panel(primary_panel)
            cand_mat = _align_panel(primary_panel, dates, symbols)

            lag_curve = {}
            for ld in lag_stress_days:
                if ld < 0:
                    continue
                lm = _align_panel(base_panel.shift_rows(int(ld)), dates, symbols)
                res_l = _evaluate_candidate_matrix(
                    lm, held_mats, tgt_mat, date_indices, min_names, rebalance_step, nw_lags, cost_bps
                )
                if res_l["usable_dates"] > 0:
                    lag_curve[int(ld)] = round(float(res_l["ic_inc"]), 6)

        stats = _evaluate_candidate_matrix(
            cand_mat, held_mats, tgt_mat, date_indices, min_names, rebalance_step, nw_lags, cost_bps
        )
        if stats["usable_dates"] == 0:
            warnings_list.append(
                f"No usable rebalance dates (mean coverage {stats['coverage']:.0%}, min_names={min_names})."
            )
            stats.update({
                "shared_max_r2": 0.0,
                "shared_full_r2": 0.0,
                "ic": float("nan"),
                "t_ic": float("nan"),
                "ic_inc": float("nan"),
                "t_inc": float("nan"),
                "p_value": float("nan"),
                "ic_first_half": float("nan"),
                "ic_second_half": float("nan"),
                "sign_stable": False,
                "mean_rank_turnover": 0.0,
                "gross_spread_ann": 0.0,
                "net_spread_ann": 0.0,
                "net_ir": 0.0,
            })

        horizon_decay: Dict[int, float] = {}
        for dh, dmat in decay_targets.items():
            dh_lags = max(1, dh // rebalance_step)
            res_h = _evaluate_candidate_matrix(
                cand_mat, held_mats, dmat, date_indices, min_names, rebalance_step, dh_lags, cost_bps
            )
            if res_h["usable_dates"] > 0:
                horizon_decay[dh] = round(float(res_h["ic_inc"]), 6)

        if stats["coverage"] < 0.50:
            warnings_list.append(
                f"Covers only {stats['coverage']:.0%} of the target cross-section (<50%)."
            )

        working_ledger = working_ledger.record(
            LedgerEntry(
                target_hash=target_hash,
                candidate_name=name,
                candidate_hash=cand_hash,
                spec_hash=spec_hash,
                ic_inc=float(stats["ic_inc"]) if np.isfinite(stats["ic_inc"]) else float("nan"),
                t_inc=float(stats["t_inc"]) if np.isfinite(stats["t_inc"]) else float("nan"),
                p_value=float(stats["p_value"]) if np.isfinite(stats["p_value"]) else float("nan"),
                lag_days=lag_days,
            )
        )
        raw_results.append((name, cand_hash, stats, lag_curve, horizon_decay, tuple(warnings_list)))

    run_q = benjamini_hochberg([r[2]["p_value"] for r in raw_results])
    cross_q_map = working_ledger.cross_run_q_values(target_hash)

    final_results: List[CandidateICResult] = []
    for (name, cand_hash, stats, lag_curve, horizon_decay, warns), q_run in zip(raw_results, run_q):
        q_cross = cross_q_map.get((cand_hash, spec_hash), float(q_run))
        passes_stat = bool(
            np.isfinite(q_cross)
            and q_cross < fdr_alpha
            and stats["sign_stable"]
            and stats["net_ir"] > 0.0
        )
        if passes_stat and stats["coverage"] >= 0.50:
            verdict = "adds"
        elif passes_stat:
            verdict = "marginal_low_coverage"
        else:
            verdict = "no_evidence"

        final_results.append(
            CandidateICResult(
                name=name,
                usable_dates=int(stats["usable_dates"]),
                coverage=round(float(stats["coverage"]), 4),
                shared_max_r2=round(float(stats["shared_max_r2"]), 4),
                shared_full_r2=round(float(stats["shared_full_r2"]), 4),
                ic=round(float(stats["ic"]), 6) if np.isfinite(stats["ic"]) else float("nan"),
                t_ic=round(float(stats["t_ic"]), 4) if np.isfinite(stats["t_ic"]) else float("nan"),
                ic_inc=round(float(stats["ic_inc"]), 6) if np.isfinite(stats["ic_inc"]) else float("nan"),
                t_inc=round(float(stats["t_inc"]), 4) if np.isfinite(stats["t_inc"]) else float("nan"),
                p_value=round(float(stats["p_value"]), 6) if np.isfinite(stats["p_value"]) else float("nan"),
                p_bh_run=round(float(q_run), 6) if np.isfinite(q_run) else float("nan"),
                p_bh_cross_run=round(float(q_cross), 6) if np.isfinite(q_cross) else float("nan"),
                ic_first_half=round(float(stats["ic_first_half"]), 6) if np.isfinite(stats["ic_first_half"]) else float("nan"),
                ic_second_half=round(float(stats["ic_second_half"]), 6) if np.isfinite(stats["ic_second_half"]) else float("nan"),
                sign_stable=bool(stats["sign_stable"]),
                mean_rank_turnover=round(float(stats["mean_rank_turnover"]), 4),
                gross_spread_ann=round(float(stats["gross_spread_ann"]), 6),
                net_spread_ann=round(float(stats["net_spread_ann"]), 6),
                net_ir=round(float(stats["net_ir"]), 4),
                lag_curve=lag_curve,
                horizon_decay=horizon_decay,
                verdict=verdict,
                warnings=warns,
            )
        )

    pos_ctrl: Optional[CandidateICResult] = None
    if include_positive_control:
        # Power check built from target + heavy noise; NEVER enters BH or ledger.
        rng = np.random.default_rng(0)
        ctrl_mat = np.full_like(tgt_mat, np.nan, dtype=float)
        for i in range(tgt_mat.shape[0]):
            r = cross_sectional_rank(tgt_mat[i])
            ok = np.isfinite(r)
            if ok.any():
                ctrl_mat[i, ok] = r[ok] + rng.normal(0.0, 1.0, size=int(ok.sum()))
        ctrl_stats = _evaluate_candidate_matrix(
            ctrl_mat, held_mats, tgt_mat, date_indices, min_names, rebalance_step, nw_lags, cost_bps
        )
        pos_ctrl = CandidateICResult(
            name="POSITIVE_CONTROL",
            usable_dates=int(ctrl_stats["usable_dates"]),
            coverage=round(float(ctrl_stats["coverage"]), 4),
            shared_max_r2=round(float(ctrl_stats.get("shared_max_r2", 0.0)), 4),
            shared_full_r2=round(float(ctrl_stats.get("shared_full_r2", 0.0)), 4),
            ic=round(float(ctrl_stats.get("ic", float("nan"))), 6),
            t_ic=round(float(ctrl_stats.get("t_ic", float("nan"))), 4),
            ic_inc=round(float(ctrl_stats.get("ic_inc", float("nan"))), 6),
            t_inc=round(float(ctrl_stats.get("t_inc", float("nan"))), 4),
            p_value=round(float(ctrl_stats.get("p_value", float("nan"))), 6),
            p_bh_run=round(float(ctrl_stats.get("p_value", float("nan"))), 6),
            p_bh_cross_run=round(float(ctrl_stats.get("p_value", float("nan"))), 6),
            ic_first_half=round(float(ctrl_stats.get("ic_first_half", float("nan"))), 6),
            ic_second_half=round(float(ctrl_stats.get("ic_second_half", float("nan"))), 6),
            sign_stable=bool(ctrl_stats.get("sign_stable", False)),
            mean_rank_turnover=round(float(ctrl_stats.get("mean_rank_turnover", 0.0)), 4),
            gross_spread_ann=round(float(ctrl_stats.get("gross_spread_ann", 0.0)), 6),
            net_spread_ann=round(float(ctrl_stats.get("net_spread_ann", 0.0)), 6),
            net_ir=round(float(ctrl_stats.get("net_ir", 0.0)), 4),
            lag_curve={},
            horizon_decay={},
            verdict="power_check",
            warnings=("Synthetic positive control for pipeline power verification only; never a trading signal.",),
        )

    return ScreeningReport(
        target_hash=target_hash,
        n_dates=len(dates),
        n_symbols=len(symbols),
        rebalance_step=rebalance_step,
        newey_west_lags=nw_lags,
        held_names=held_names,
        cross_run_trials_for_target=len(working_ledger.trials_for_target(target_hash)),
        results=tuple(final_results),
        positive_control=pos_ctrl,
        updated_ledger=working_ledger,
    )
