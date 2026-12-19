"""Alpha Radar: point-in-time primary-record evaluation, deterministic entity
resolution, and orthogonal incremental IC (IC|held) screening.

Pure functions with zero network or file I/O: runs 100% locally inside a
fund's own VPC without transmitting strategies, held signals, or return series.
"""

from __future__ import annotations

from cpz_quant.alpha_radar.entities import (
    EntityRecord,
    EntityResolutionReport,
    EntityResolver,
    ResolvedEntity,
    ThemeExposure,
    normalize_entity_name,
)
from cpz_quant.alpha_radar.incremental_ic import (
    CandidateICResult,
    LedgerEntry,
    ScreeningLedger,
    ScreeningReport,
    benjamini_hochberg,
    build_forward_returns,
    cross_sectional_rank,
    newey_west_tstat,
    screen_incremental_ic,
    spearman_corr,
    two_sided_p_value,
)
from cpz_quant.alpha_radar.pit import (
    BiTemporalPanel,
    BiTemporalRecord,
    RevisionAudit,
    VintageDiff,
    WidePanel,
    compare_vintages,
)

__all__ = [
    "BiTemporalPanel",
    "BiTemporalRecord",
    "CandidateICResult",
    "EntityRecord",
    "EntityResolutionReport",
    "EntityResolver",
    "LedgerEntry",
    "ResolvedEntity",
    "RevisionAudit",
    "ScreeningLedger",
    "ScreeningReport",
    "ThemeExposure",
    "VintageDiff",
    "WidePanel",
    "benjamini_hochberg",
    "build_forward_returns",
    "compare_vintages",
    "cross_sectional_rank",
    "newey_west_tstat",
    "normalize_entity_name",
    "screen_incremental_ic",
    "spearman_corr",
    "two_sided_p_value",
]
