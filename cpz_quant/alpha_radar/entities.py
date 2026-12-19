"""Deterministic, point-in-time entity and theme resolution for primary records.

Alternative and primary-record datasets (regulatory filings, dockets, product
shortages, layoff notices, physical infrastructure readings) rarely carry clean
exchange tickers. Silent mis-mapping or ticker recycling creates look-ahead
and survivorship errors.

This module resolves raw identifiers (FIGI, LEI, CIK, ticker, legal entity
name, or physical/macro theme key) deterministically against an explicit,
point-in-time entity directory and reports exact coverage, match methods,
ambiguous ties, and unmapped entities instead of silently dropping rows.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from cpz_quant.alpha_radar.pit import DateLike, _parse_date

_CORP_SUFFIXES = frozenset({
    "INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY",
    "LLC", "LLP", "LP", "LTD", "LIMITED", "PLC", "PUBLIC",
    "AG", "SA", "NV", "SE", "BV", "GMBH", "SPA", "AB", "ASA", "KK",
    "HOLDINGS", "HOLDING", "GROUP", "GRP", "INTERNATIONAL", "INTL",
    "THE", "AND", "OF",
})
_NON_ALNUM_RE = re.compile(r"[^A-Z0-9\s]+")


def normalize_entity_name(name: str) -> str:
    """Normalize a legal entity name by stripping punctuation and corporate suffixes."""
    cleaned = _NON_ALNUM_RE.sub(" ", name.upper()).strip()
    tokens = [t for t in cleaned.split() if t and t not in _CORP_SUFFIXES]
    if not tokens:
        # Preserve raw alnum tokens if stripping suffixes emptied the string.
        tokens = [t for t in cleaned.split() if t]
    return " ".join(tokens)


def _normalize_cik(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    digits = re.sub(r"\D+", "", str(raw))
    return digits.zfill(10) if digits else None


def _normalize_id(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    text = str(raw).strip().upper()
    return text or None


@dataclass(frozen=True)
class EntityRecord:
    """One point-in-time security / issuer entry in the resolution directory."""

    symbol: str
    legal_name: str
    cik: Optional[str] = None
    lei: Optional[str] = None
    figi: Optional[str] = None
    aliases: Tuple[str, ...] = ()
    valid_from: Optional[date] = None
    valid_to: Optional[date] = None
    sector: Optional[str] = None

    def is_active_on(self, as_of: Optional[date]) -> bool:
        if as_of is None:
            return True
        if self.valid_from is not None and as_of < self.valid_from:
            return False
        if self.valid_to is not None and as_of > self.valid_to:
            return False
        return True


@dataclass(frozen=True)
class ThemeExposure:
    """Maps a macro or physical primary-record series to an investable symbol."""

    theme_key: str
    symbol: str
    weight: float = 1.0
    direction: float = 1.0
    rationale: str = ""

    def __post_init__(self) -> None:
        if not self.theme_key.strip() or not self.symbol.strip():
            raise ValueError("theme_key and symbol must be non-empty")
        if self.direction not in (-1.0, 1.0):
            raise ValueError(f"direction must be +1.0 or -1.0, got {self.direction!r}")


@dataclass(frozen=True)
class ResolvedEntity:
    """Outcome of resolving one raw record."""

    symbol: Optional[str]
    method: str  # figi | lei | cik | ticker | exact_name | alias | token_jaccard | ambiguous | unmapped
    confidence: float
    matched_name: Optional[str] = None
    candidates: Tuple[str, ...] = ()


@dataclass(frozen=True)
class EntityResolutionReport:
    """Batch resolution output with explicit coverage and unmapped audit."""

    total_rows: int
    mapped_rows: int
    ambiguous_rows: int
    unmapped_rows: int
    coverage_rate: float
    method_counts: Dict[str, int]
    unmapped_examples: Tuple[str, ...]
    resolved_rows: Tuple[Dict[str, Any], ...]


class EntityResolver:
    """Deterministic, point-in-time resolver from raw primary records to symbols."""

    def __init__(
        self,
        directory: Sequence[EntityRecord],
        *,
        themes: Sequence[ThemeExposure] = (),
        min_token_jaccard: float = 0.75,
    ) -> None:
        if not directory and not themes:
            raise ValueError("EntityResolver requires at least one directory entry or theme exposure")
        if not (0.0 < min_token_jaccard <= 1.0):
            raise ValueError(f"min_token_jaccard must be in (0, 1], got {min_token_jaccard!r}")
        self._directory = tuple(directory)
        self._min_jaccard = float(min_token_jaccard)
        self._themes: Dict[str, Tuple[ThemeExposure, ...]] = {}
        theme_buckets: Dict[str, List[ThemeExposure]] = {}
        for item in themes:
            key = item.theme_key.strip().upper()
            theme_buckets.setdefault(key, []).append(item)
        for key, items in theme_buckets.items():
            self._themes[key] = tuple(items)

        # Precompute indexes for fast deterministic lookup.
        self._by_figi: Dict[str, List[EntityRecord]] = {}
        self._by_lei: Dict[str, List[EntityRecord]] = {}
        self._by_cik: Dict[str, List[EntityRecord]] = {}
        self._by_ticker: Dict[str, List[EntityRecord]] = {}
        self._by_norm_name: Dict[str, List[EntityRecord]] = {}
        self._by_alias: Dict[str, List[EntityRecord]] = {}
        self._token_entries: List[Tuple[frozenset, EntityRecord]] = []

        for rec in self._directory:
            figi = _normalize_id(rec.figi)
            if figi:
                self._by_figi.setdefault(figi, []).append(rec)
            lei = _normalize_id(rec.lei)
            if lei:
                self._by_lei.setdefault(lei, []).append(rec)
            cik = _normalize_cik(rec.cik)
            if cik:
                self._by_cik.setdefault(cik, []).append(rec)
            ticker = _normalize_id(rec.symbol)
            if ticker:
                self._by_ticker.setdefault(ticker, []).append(rec)
            norm = normalize_entity_name(rec.legal_name)
            if norm:
                self._by_norm_name.setdefault(norm, []).append(rec)
                self._token_entries.append((frozenset(norm.split()), rec))
            for alias in rec.aliases:
                norm_alias = normalize_entity_name(alias)
                if norm_alias:
                    self._by_alias.setdefault(norm_alias, []).append(rec)

    @staticmethod
    def _pick_active(candidates: Sequence[EntityRecord], as_of: Optional[date], method: str, conf: float) -> ResolvedEntity:
        active = [c for c in candidates if c.is_active_on(as_of)]
        symbols = tuple(sorted({c.symbol for c in active}))
        if len(symbols) == 1:
            return ResolvedEntity(symbol=symbols[0], method=method, confidence=conf, matched_name=active[0].legal_name)
        if len(symbols) > 1:
            return ResolvedEntity(symbol=None, method="ambiguous", confidence=0.0, candidates=symbols)
        return ResolvedEntity(symbol=None, method="unmapped", confidence=0.0)

    def resolve_one(
        self,
        *,
        name: Optional[str] = None,
        ticker: Optional[str] = None,
        cik: Optional[str] = None,
        lei: Optional[str] = None,
        figi: Optional[str] = None,
        as_of: Optional[DateLike] = None,
    ) -> ResolvedEntity:
        """Resolve a single raw entity identifier as of ``as_of``."""
        as_of_date = _parse_date(as_of, "as_of") if as_of is not None else None

        for raw_val, index, method, conf in (
            (_normalize_id(figi), self._by_figi, "figi", 1.0),
            (_normalize_id(lei), self._by_lei, "lei", 1.0),
            (_normalize_cik(cik), self._by_cik, "cik", 1.0),
            (_normalize_id(ticker), self._by_ticker, "ticker", 1.0),
        ):
            if raw_val and raw_val in index:
                res = self._pick_active(index[raw_val], as_of_date, method, conf)
                if res.method != "unmapped":
                    return res

        if name and str(name).strip():
            norm = normalize_entity_name(str(name))
            if norm in self._by_norm_name:
                res = self._pick_active(self._by_norm_name[norm], as_of_date, "exact_name", 0.95)
                if res.method != "unmapped":
                    return res
            if norm in self._by_alias:
                res = self._pick_active(self._by_alias[norm], as_of_date, "alias", 0.90)
                if res.method != "unmapped":
                    return res

            query_tokens = frozenset(norm.split())
            if query_tokens:
                best_score = 0.0
                best_records: List[EntityRecord] = []
                for entry_tokens, rec in self._token_entries:
                    if not rec.is_active_on(as_of_date):
                        continue
                    union = query_tokens | entry_tokens
                    if not union:
                        continue
                    score = len(query_tokens & entry_tokens) / len(union)
                    if score < self._min_jaccard:
                        continue
                    if score > best_score + 1e-12:
                        best_score = score
                        best_records = [rec]
                    elif abs(score - best_score) <= 1e-12:
                        best_records.append(rec)
                if best_records:
                    syms = tuple(sorted({r.symbol for r in best_records}))
                    if len(syms) == 1:
                        return ResolvedEntity(
                            symbol=syms[0],
                            method="token_jaccard",
                            confidence=round(best_score, 4),
                            matched_name=best_records[0].legal_name,
                        )
                    return ResolvedEntity(symbol=None, method="ambiguous", confidence=0.0, candidates=syms)

        return ResolvedEntity(symbol=None, method="unmapped", confidence=0.0)

    def resolve_records(
        self,
        rows: Iterable[Mapping[str, Any]],
        *,
        name_col: Optional[str] = "company_name",
        ticker_col: Optional[str] = "ticker",
        cik_col: Optional[str] = "cik",
        lei_col: Optional[str] = "lei",
        figi_col: Optional[str] = "figi",
        as_of_col: Optional[str] = "available_at",
        min_confidence: float = 0.75,
        max_unmapped_examples: int = 15,
    ) -> EntityResolutionReport:
        """Resolve a batch of raw records into symbol-tagged rows with full audit."""
        resolved: List[Dict[str, Any]] = []
        method_counts: Dict[str, int] = {}
        unmapped_examples: List[str] = []
        total = 0
        mapped = 0
        ambiguous = 0
        unmapped = 0

        for row in rows:
            total += 1
            res = self.resolve_one(
                name=row.get(name_col) if name_col else None,
                ticker=row.get(ticker_col) if ticker_col else None,
                cik=row.get(cik_col) if cik_col else None,
                lei=row.get(lei_col) if lei_col else None,
                figi=row.get(figi_col) if figi_col else None,
                as_of=row.get(as_of_col) if as_of_col and row.get(as_of_col) is not None else None,
            )
            method_counts[res.method] = method_counts.get(res.method, 0) + 1
            if res.symbol is not None and res.confidence >= min_confidence:
                mapped += 1
                enriched = dict(row)
                enriched["resolved_symbol"] = res.symbol
                enriched["resolution_method"] = res.method
                enriched["resolution_confidence"] = res.confidence
                resolved.append(enriched)
            elif res.method == "ambiguous":
                ambiguous += 1
            else:
                unmapped += 1
                if len(unmapped_examples) < max_unmapped_examples:
                    label = str(
                        (row.get(name_col) if name_col else None)
                        or (row.get(ticker_col) if ticker_col else None)
                        or (row.get(cik_col) if cik_col else None)
                        or "<empty>"
                    )
                    if label not in unmapped_examples:
                        unmapped_examples.append(label)

        coverage = mapped / total if total else 0.0
        return EntityResolutionReport(
            total_rows=total,
            mapped_rows=mapped,
            ambiguous_rows=ambiguous,
            unmapped_rows=unmapped,
            coverage_rate=round(coverage, 4),
            method_counts=method_counts,
            unmapped_examples=tuple(unmapped_examples),
            resolved_rows=tuple(resolved),
        )

    def expand_theme_series(
        self,
        theme_key: str,
        observations: Iterable[Mapping[str, Any]],
        *,
        observed_col: str = "observed_at",
        available_col: str = "available_at",
        value_col: str = "value",
    ) -> List[Dict[str, Any]]:
        """Project a macro/physical theme series onto its mapped investable symbols."""
        key = theme_key.strip().upper()
        exposures = self._themes.get(key)
        if not exposures:
            raise ValueError(f"Unknown theme_key {theme_key!r}; known: {sorted(self._themes)}")
        out: List[Dict[str, Any]] = []
        for row in observations:
            val = float(row[value_col])
            for exp in exposures:
                out.append({
                    "symbol": exp.symbol,
                    "observed_at": row[observed_col],
                    "available_at": row[available_col],
                    "value": val * exp.direction * exp.weight,
                    "theme_key": key,
                })
        return out
