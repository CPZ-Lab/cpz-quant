"""Bi-temporal point-in-time panel engine and silent-revision auditor.

Solves the primary failure mode of alternative-data evaluation: broken
causality from historical restatements, backfilled dumps, and ambiguous
timestamps. Every record carries both:

- ``observed_at``: when the underlying real-world event occurred.
- ``available_at``: when the record was actually published and knowable.

Slicing with :meth:`BiTemporalPanel.as_of` enforces
``available_at <= decision_date - lag_days`` structurally, making look-ahead
bias impossible by construction. :meth:`BiTemporalPanel.audit_revisions`
detects silent historical restatements and backfilled history before a fund
commits engineering time or vendor spend.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

DateLike = Union[date, datetime, str]


def _parse_date(value: DateLike, field_name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{field_name} cannot be an empty string")
        try:
            if "T" in text or " " in text:
                return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
            return date.fromisoformat(text[:10])
        except ValueError as exc:
            raise ValueError(f"Invalid {field_name} {value!r}: expected ISO YYYY-MM-DD") from exc
    raise TypeError(f"{field_name} must be date, datetime, or ISO string, got {type(value).__name__}")


def _to_float(value: Any, field_name: str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite number, got {value!r}") from exc
    if not np.isfinite(out):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return out


@dataclass(frozen=True)
class BiTemporalRecord:
    """One point-in-time observation of an entity's feature value."""

    entity: str
    observed_at: date
    available_at: date
    value: float

    def __post_init__(self) -> None:
        if not isinstance(self.entity, str) or not self.entity.strip():
            raise ValueError("entity must be a non-empty string")
        if self.available_at < self.observed_at:
            raise ValueError(
                f"Time-travel record for {self.entity!r}: available_at "
                f"({self.available_at.isoformat()}) precedes observed_at "
                f"({self.observed_at.isoformat()})"
            )
        if not np.isfinite(self.value):
            raise ValueError(f"value must be finite for {self.entity!r}, got {self.value!r}")


@dataclass(frozen=True)
class RevisionAudit:
    """Summary of point-in-time causality and silent-revision behaviour."""

    total_records: int
    unique_observation_keys: int
    vintage_count: int
    revised_keys: int
    revision_rate: float
    max_abs_revision: float
    median_delivery_lag_days: float
    p95_delivery_lag_days: float
    zero_lag_share: float
    suspected_backfill: bool
    pit_integrity_score: float
    warnings: Tuple[str, ...]


@dataclass(frozen=True)
class VintageDiff:
    """Row-level comparison between two consecutive vintages of a dataset."""

    prior_rows: int
    current_rows: int
    rows_added: int
    rows_deleted: int
    rows_modified_historically: int
    unchanged_rows: int
    schema_drifted: bool
    added_columns: Tuple[str, ...]
    removed_columns: Tuple[str, ...]
    revision_rate: float
    suspected_backfill: bool


@dataclass(frozen=True)
class WidePanel:
    """Aligned 2-D float64 matrix keyed by sorted ISO dates and entity symbols."""

    dates: Tuple[date, ...]
    symbols: Tuple[str, ...]
    values: np.ndarray  # shape (len(dates), len(symbols)), float64, NaN for missing

    def __post_init__(self) -> None:
        if self.values.ndim != 2:
            raise ValueError(f"WidePanel.values must be 2-D, got {self.values.ndim}-D")
        if self.values.shape != (len(self.dates), len(self.symbols)):
            raise ValueError(
                f"WidePanel shape {self.values.shape} does not match "
                f"({len(self.dates)}, {len(self.symbols)})"
            )

    def shift_rows(self, lag_steps: int) -> "WidePanel":
        """Shift rows forward by ``lag_steps`` (positive delays availability)."""
        if lag_steps < 0:
            raise ValueError(f"lag_steps must be >= 0 to prevent look-ahead, got {lag_steps}")
        if lag_steps == 0:
            return self
        out = np.full_like(self.values, np.nan, dtype=float)
        if lag_steps < self.values.shape[0]:
            out[lag_steps:] = self.values[:-lag_steps]
        return WidePanel(dates=self.dates, symbols=self.symbols, values=out)


class BiTemporalPanel:
    """Immutable collection of bi-temporal records with strict ``as_of`` slicing."""

    def __init__(self, records: Sequence[BiTemporalRecord]) -> None:
        if not records:
            raise ValueError("BiTemporalPanel requires at least one record")
        self._records: Tuple[BiTemporalRecord, ...] = tuple(records)

    @property
    def records(self) -> Tuple[BiTemporalRecord, ...]:
        return self._records

    @classmethod
    def from_rows(
        cls,
        rows: Iterable[Mapping[str, Any]],
        *,
        entity_col: str = "symbol",
        observed_col: str = "observed_at",
        available_col: str = "available_at",
        value_col: str = "value",
    ) -> "BiTemporalPanel":
        """Construct from row dicts (or Polars ``df.to_dicts()``)."""
        parsed: List[BiTemporalRecord] = []
        for idx, row in enumerate(rows):
            for col in (entity_col, observed_col, available_col, value_col):
                if col not in row:
                    raise ValueError(f"Row {idx} missing required column {col!r}")
            entity = str(row[entity_col]).strip()
            obs = _parse_date(row[observed_col], observed_col)
            avail = _parse_date(row[available_col], available_col)
            val = _to_float(row[value_col], value_col)
            parsed.append(BiTemporalRecord(entity=entity, observed_at=obs, available_at=avail, value=val))
        return cls(parsed)

    @classmethod
    def from_dataframe(
        cls,
        df: Any,
        *,
        entity_col: str = "symbol",
        observed_col: str = "observed_at",
        available_col: str = "available_at",
        value_col: str = "value",
    ) -> "BiTemporalPanel":
        """Construct from a Polars or pandas DataFrame without requiring pandas."""
        if hasattr(df, "to_dicts"):
            return cls.from_rows(
                df.to_dicts(),
                entity_col=entity_col,
                observed_col=observed_col,
                available_col=available_col,
                value_col=value_col,
            )
        if hasattr(df, "to_dict"):
            return cls.from_rows(
                df.to_dict(orient="records"),
                entity_col=entity_col,
                observed_col=observed_col,
                available_col=available_col,
                value_col=value_col,
            )
        raise TypeError(f"Expected a Polars or pandas DataFrame, got {type(df).__name__}")

    def as_of(
        self,
        decision_dates: Sequence[DateLike],
        *,
        lag_days: int = 0,
        symbols: Optional[Sequence[str]] = None,
        max_staleness_days: Optional[int] = None,
    ) -> WidePanel:
        """Materialize a point-in-time wide panel for ``decision_dates``.

        For each ``(decision_date, symbol)``, picks the latest record whose
        ``available_at <= decision_date - timedelta(days=lag_days)``, preferring
        the most recent ``observed_at`` and then the latest ``available_at``
        vintage knowable by that cutoff.
        """
        if lag_days < 0:
            raise ValueError(f"lag_days must be >= 0 (negative lag is look-ahead), got {lag_days}")
        if max_staleness_days is not None and max_staleness_days < 0:
            raise ValueError(f"max_staleness_days must be >= 0, got {max_staleness_days}")
        if not decision_dates:
            raise ValueError("decision_dates must be non-empty")

        parsed_dates = tuple(sorted({_parse_date(d, "decision_date") for d in decision_dates}))
        by_entity: Dict[str, List[BiTemporalRecord]] = {}
        for rec in self._records:
            by_entity.setdefault(rec.entity, []).append(rec)

        if symbols is not None:
            sym_tuple = tuple(dict.fromkeys(str(s).strip() for s in symbols if str(s).strip()))
        else:
            sym_tuple = tuple(sorted(by_entity.keys()))
        if not sym_tuple:
            raise ValueError("symbols must be non-empty")

        # Sort each entity's records by available_at ascending so we sweep
        # decision dates in O(R log R + T) time.
        mat = np.full((len(parsed_dates), len(sym_tuple)), np.nan, dtype=float)
        lag_delta = timedelta(days=lag_days)
        stale_delta = timedelta(days=max_staleness_days) if max_staleness_days is not None else None

        for j, sym in enumerate(sym_tuple):
            recs = by_entity.get(sym)
            if not recs:
                continue
            ordered = sorted(recs, key=lambda r: (r.available_at, r.observed_at))
            ptr = 0
            n_recs = len(ordered)
            # Track the latest value known per observed_at; we maintain the
            # maximum observed_at seen so far and its latest-vintage value.
            latest_obs: Optional[date] = None
            latest_val: Optional[float] = None
            by_obs: Dict[date, Tuple[date, float]] = {}

            for i, dec_date in enumerate(parsed_dates):
                cutoff = dec_date - lag_delta
                while ptr < n_recs and ordered[ptr].available_at <= cutoff:
                    r = ordered[ptr]
                    prev = by_obs.get(r.observed_at)
                    if prev is None or r.available_at >= prev[0]:
                        by_obs[r.observed_at] = (r.available_at, r.value)
                        if latest_obs is None or r.observed_at >= latest_obs:
                            latest_obs = r.observed_at
                            latest_val = r.value
                    ptr += 1
                if latest_obs is not None and latest_val is not None:
                    if stale_delta is not None and (dec_date - latest_obs) > stale_delta:
                        continue
                    mat[i, j] = latest_val

        return WidePanel(dates=parsed_dates, symbols=sym_tuple, values=mat)

    def audit_revisions(self) -> RevisionAudit:
        """Audit silent historical restatements, delivery lags, and backfill dumps."""
        grouped: Dict[Tuple[str, date], List[Tuple[date, float]]] = {}
        lags: List[int] = []
        vintages = set()
        avail_counts: Dict[date, int] = {}
        avail_long_lag_counts: Dict[date, int] = {}

        for rec in self._records:
            grouped.setdefault((rec.entity, rec.observed_at), []).append((rec.available_at, rec.value))
            lag = (rec.available_at - rec.observed_at).days
            lags.append(lag)
            vintages.add(rec.available_at)
            avail_counts[rec.available_at] = avail_counts.get(rec.available_at, 0) + 1
            if lag > 30:
                avail_long_lag_counts[rec.available_at] = avail_long_lag_counts.get(rec.available_at, 0) + 1

        revised_keys = 0
        max_abs_rev = 0.0
        for entries in grouped.values():
            if len(entries) < 2:
                continue
            entries.sort(key=lambda x: x[0])
            first_val = entries[0][1]
            deltas = [abs(v - first_val) for _, v in entries[1:]]
            peak = max(deltas)
            if peak > 1e-12:
                revised_keys += 1
                if peak > max_abs_rev:
                    max_abs_rev = peak

        total = len(self._records)
        unique_keys = len(grouped)
        revision_rate = revised_keys / unique_keys if unique_keys else 0.0
        lags_arr = np.asarray(lags, dtype=float)
        median_lag = float(np.median(lags_arr))
        p95_lag = float(np.percentile(lags_arr, 95))
        zero_lag_share = float(np.mean(lags_arr == 0.0))

        # Backfill heuristic: >20% of all observations arrived in one late dump (>30d lag).
        max_late_dump = max(avail_long_lag_counts.values(), default=0)
        suspected_backfill = total >= 10 and (max_late_dump / total) > 0.20

        warnings: List[str] = []
        if zero_lag_share > 0.50:
            warnings.append(
                f"{zero_lag_share:.0%} of records have available_at == observed_at; "
                "verify whether values were truly knowable on the observation date."
            )
        if revision_rate > 0.05:
            warnings.append(
                f"{revision_rate:.1%} of historical (entity, observed_at) keys were revised after first release."
            )
        if suspected_backfill:
            warnings.append(
                "Suspected historical backfill dump: >20% of observations share a single late available_at (>30d lag)."
            )

        score = 100.0
        score -= min(45.0, revision_rate * 150.0)
        if suspected_backfill:
            score -= 25.0
        if zero_lag_share > 0.50:
            score -= min(20.0, (zero_lag_share - 0.50) * 40.0)
        if len(vintages) < 2 and total >= 10:
            score -= 10.0
            warnings.append("Only 1 publication vintage observed; revision stability is not yet established.")
        score = round(max(0.0, min(100.0, score)), 2)

        return RevisionAudit(
            total_records=total,
            unique_observation_keys=unique_keys,
            vintage_count=len(vintages),
            revised_keys=revised_keys,
            revision_rate=round(revision_rate, 6),
            max_abs_revision=round(max_abs_rev, 8),
            median_delivery_lag_days=round(median_lag, 2),
            p95_delivery_lag_days=round(p95_lag, 2),
            zero_lag_share=round(zero_lag_share, 4),
            suspected_backfill=suspected_backfill,
            pit_integrity_score=score,
            warnings=tuple(warnings),
        )


def compare_vintages(
    prior_rows: Sequence[Mapping[str, Any]],
    current_rows: Sequence[Mapping[str, Any]],
    *,
    key_columns: Sequence[str],
    value_columns: Optional[Sequence[str]] = None,
) -> VintageDiff:
    """Compare two consecutive snapshots of a dataset to detect silent restatements.

    Identifies rows added, deleted, or silently modified on identical keys,
    plus column schema drift.
    """
    if not key_columns:
        raise ValueError("key_columns must be non-empty")

    prior_cols = set(prior_rows[0].keys()) if prior_rows else set()
    curr_cols = set(current_rows[0].keys()) if current_rows else set()
    added_cols = tuple(sorted(curr_cols - prior_cols))
    removed_cols = tuple(sorted(prior_cols - curr_cols))
    schema_drifted = bool(added_cols or removed_cols)

    def _row_key(row: Mapping[str, Any]) -> Tuple[str, ...]:
        return tuple("" if row.get(k) is None else str(row.get(k)).strip() for k in key_columns)

    compare_cols = (
        tuple(value_columns)
        if value_columns is not None
        else tuple(sorted((prior_cols & curr_cols) - set(key_columns)))
    )

    def _row_sig(row: Mapping[str, Any]) -> Tuple[str, ...]:
        return tuple("" if row.get(c) is None else str(row.get(c)).strip() for c in compare_cols)

    prior_map: Dict[Tuple[str, ...], Tuple[str, ...]] = {_row_key(r): _row_sig(r) for r in prior_rows}
    curr_map: Dict[Tuple[str, ...], Tuple[str, ...]] = {_row_key(r): _row_sig(r) for r in current_rows}

    prior_keys = set(prior_map.keys())
    curr_keys = set(curr_map.keys())
    shared_keys = prior_keys & curr_keys

    rows_added = len(curr_keys - prior_keys)
    rows_deleted = len(prior_keys - curr_keys)
    modified = sum(1 for k in shared_keys if prior_map[k] != curr_map[k])
    unchanged = len(shared_keys) - modified
    revision_rate = modified / len(shared_keys) if shared_keys else 0.0
    suspected_backfill = len(prior_keys) > 0 and (rows_added / max(1, len(prior_keys))) > 0.50 and rows_added >= 20

    return VintageDiff(
        prior_rows=len(prior_rows),
        current_rows=len(current_rows),
        rows_added=rows_added,
        rows_deleted=rows_deleted,
        rows_modified_historically=modified,
        unchanged_rows=unchanged,
        schema_drifted=schema_drifted,
        added_columns=added_cols,
        removed_columns=removed_cols,
        revision_rate=round(revision_rate, 6),
        suspected_backfill=suspected_backfill,
    )
