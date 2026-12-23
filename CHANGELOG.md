# Changelog

All notable changes to cpz-quant are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.5.0] - 2026-12-23

### Changed (may break callers)

- `rolling_factor_exposure` aligns each series by its last observation. Betas
  change for short histories. Missing inputs, invalid windows and unidentified
  regressions raise instead of returning misleading values.
- `select_k_extremes` selects no assets at zero in either direction. Negative
  and nonintegral counts raise.
- `almgren_chriss` and its cost model callers use a linear permanent
  impact by default. Temporary impact retains its 0.6 exponent. To reproduce
  the previous estimate call `almgren_chriss` directly with `alpha=0.6`.
- `schur_complementary_allocation` propagates conditional group budgets.
  Gamma zero gives HRP and gamma one gives long-only minimum variance.
  Volatility falls continuously in between, so intermediate portfolios
  change. Invalid gamma or a singular covariance at intermediate gamma raises.
- `compute_risk_analytics` uses 365 days for consecutive daily dates
  including weekends. Undated and weekday-only curves keep 252 sessions.
  Set `days_per_year` for other calendars. Misaligned, duplicate or reversed
  dates raise. Weekend dates with gaps require an explicit basis.
- `risk_parity` uses Newton's method, so a fund held with its inverse fund
  solves within the default limit. Weights are unchanged. `max_iter` and
  `info["iterations"]` count Newton iterations, not coordinate-descent sweeps.
  A pair whose mix has no risk at all still raises, and says why.
- `black_litterman` reports a Sharpe ratio of excess return over volatility,
  whatever `risk_free_rate` is. The model's returns are already in excess of
  cash, and the rate was subtracted a second time. A nonzero rate now warns
  that it has no effect. Views must be excess returns.
- `qubo_portfolio_selection` always returns `target_k` assets. The default
  `budget_penalty` is now sized from the data (10 when that is enough), so a
  high `risk_aversion` no longer drops assets. If a solver still returns
  another number of assets, for example with a small explicit
  `budget_penalty`, it raises instead of returning fewer or substituting the
  highest-return assets. `target_k` must be a positive integer (`5.0` and `0`
  raise), and an invalid `risk_aversion` or `budget_penalty` raises too.
- `mean_risk_optimize(objective="max_ratio")` raises when no allowed portfolio
  has a mean return above `rf`, instead of putting everything in the riskiest
  asset and reporting success. `rf` is per period of the returns, not yearly:
  for daily returns divide a yearly rate by 252. This is now documented. With
  `rf=0` it also raises when every allowed portfolio loses money on average.
- `brinson_fachler` attributes weights that do not sum to one. The rest of the
  book appears as an `"(unlisted)"` row earning zero, its size is in the new
  `unlisted_weight` field, and `total_active_return` is always the portfolio's
  return minus the benchmark's (a half-invested book read 0.0). A sector held
  on one side only is all allocation, with no selection or interaction.
- `risk_attribution`, `factor_risk_decomposition` and `factor_exposure` raise
  and name a holding that has no risk data (no row, or missing values) instead
  of leaving its risk out.
- `certify` scores a missing probabilistic Sharpe, trial count, profit factor,
  alpha, turnover or live Sharpe as its worst measured value and names it in
  the dimension's detail. Leaving a weak number out no longer lifts the grade,
  so strategies graded without these inputs grade lower. Grades with all of
  them supplied are unchanged.

## [1.4.0] - 2026-12-19

### Added

- `cpz_quant.alpha_radar`: pure-function point-in-time data evaluation and orthogonal incremental alpha screening subpackage.
  - `BiTemporalPanel`, `BiTemporalRecord`, `audit_revisions`, and `compare_vintages`: enforce `(observed_at, available_at)` point-in-time slicing, detect silent historical restatements and backfill dumps, and compute a deterministic `pit_integrity_score`.
  - `EntityResolver`, `EntityRecord`, and `ThemeExposure`: point-in-time resolution of raw primary-record identifiers (FIGI, LEI, CIK, ticker, legal name, aliases, token Jaccard) and macro/physical themes with explicit coverage and ambiguity audits.
  - `screen_incremental_ic` and `ScreeningLedger`: cross-sectional multivariate residualization (`IC|held`), Newey-West HAC t-statistics, cross-run Benjamini-Hochberg FDR control, lag sensitivity curves, horizon decay, point-in-time `universe_mask` support, transaction-cost-adjusted net IR, and positive-control power checks.

## [1.3.0] - 2026-11-29

### Changed (may break callers)

- Scalar indicator calls on an empty input raise `ValueError` (they returned
  0.0). A NaN latest value is returned as NaN with a `RuntimeWarning`
  instead of the last value before it.
- After one missing bar, EMA, DEMA, TEMA, MACD, RSI, ATR, ADX, Supertrend,
  OBV and the other recursive indicators stay NaN for the rest of the
  series (as TA-Lib); window indicators recover once the gap leaves the
  window. Callers that read `ind.atr(...)` as a size input get NaN on data
  with one null high: cpz-ai (cpz-py) `atr_size` needs an `isfinite` guard.
- A NaN inside a window gives NaN in CCI, z-scores, ROC, momentum, STC, MFI,
  Williams %R, stochastic, Fisher, ADX, CMO, CMF, Aroon, rolling correlation
  and beta, and the regression R-squared (they used to read 0, 50, -50, 0.5
  or another finite value); NVI and PVI stay NaN after a missing bar. Flat prices give NaN in RSI, MFI, the
  Ultimate Oscillator, fast stochastic and Williams %R.
- `certify` raises when `max_drawdown` looks like a fraction: a magnitude of
  1 or less without `analytics=` confirming it, or a value equal to
  `analytics.max_drawdown` (including -1.0 for a wipe-out). With
  `analytics=` it also raises when the two drawdowns contradict each other.
- `turnover_analysis.estimated_cost_bps` is 30 to 100 times smaller for
  partial rebalances (it is now bps of the book). Without a cost model the
  cost fields are `None`. With one, a traded symbol without ADV, or without
  volatility for the sqrt and Almgren-Chriss models, raises (they were
  filled with 1% of the book and 2% a day). `sqrt_impact`, `linear_impact`
  and `almgren_chriss` raise on a missing ADV or volatility instead of using
  a volatility of 1.0 or returning zero impact.
- `hurst()` reads about 0.13 lower for the same series (bias removed); the
  default `min_lag` is 10.
- `fundamental_factors` needs market caps as series aligned with the returns,
  or `caps_at_start=True` for single start-of-sample numbers; with momentum
  it regresses only days from `momentum_window` on (`start_index`).
- `alpha_decay_capacity`, `brinson_fachler` and `fundamental_factors` raise on
  inputs they used to drop or default.
- `factor_attribution` returns `None` for t-stats and the idiosyncratic
  Sharpe of an exact fit.

### Fixed

- Rolling attribution and rolling factor exposure include the newest observation,
  and return one result when history is exactly one complete window long.

- Indicators: the scalar form returns the value at the latest bar. A missing
  bar no longer hands back a value from before the gap; SMA and other window
  indicators blank only the windows holding the gap (as pandas), recursive
  smoothers (EMA family, MACD, RSI, ATR) turn NaN as in TA-Lib, and a NaN
  latest value warns. An empty input raises `ValueError` instead of
  returning 0.
- Indicators of indicators (SMA, EMA, DEMA, TEMA, Bollinger, MACD, KAMA of
  RSI or ATR; RSI of an SMA) skip the input's warm-up instead of returning
  NaN everywhere or counting it as flat bars; they match TA-Lib.
  Stochastic %D no longer fills the %K warm-up with 50.
- RSI on an unmoving price is NaN (0/0), not 0. The Rust kernel matches.
- `momentum()` keeps working after `rsi()` and other momentum indicators run
  (the submodule of the same name no longer replaces it).
- pandas DataFrames and Series work in every indicator; a 2-D array, a
  derived `source` on a bare series and `obv()` without volume raise. The
  Rust Garman-Klass kernel is only used with `annualize=True` and 252 days.
  `TRADING_DAYS_PER_YEAR` is documented as a default, not a global setting.
- Ichimoku refuses `displacement < 1` (it shifted spans onto later bars);
  Supertrend flips on the bar that closes through the band (pandas-ta);
  EMA and MACD docstrings state their first-value seeding.
- Hurst exponent uses the bias-corrected (Anis-Lloyd-Peters) rescaled
  range, so a random walk reads about 0.5 instead of 0.63; the default
  `min_lag` is 10 and too-short input gives NaN instead of 0.5.
- `fundamental_factors` builds exposures point in time (momentum from days
  `t-252` to `t-21`, size from the previous close's cap) and no longer finds
  a momentum premium in noise; missing caps or book values raise. Adds
  `start_index` and `momentum_skip`.
- `turnover_analysis` reports the rebalance cost in bps of the book (and
  `estimated_cost_usd`) instead of summing per-trade bps.
- `CostModel.estimate` is documented as one leg; `breakdown()` splits impact
  by `permanent_fraction`; unknown model names raise; Almgren-Chriss refuses
  settings it does not use; sells cost the same as buys in every model.
- `alpha_decay_capacity` counts short positions and refuses positions with
  no ADV.
- `brinson_fachler` raises on holdings missing from the sector map or
  without a return, and counts net-short sectors.
- `alpha_beta_decomposition` and `rolling_attribution`: information ratio is
  mean active return over tracking error. Per-factor risk in
  `factor_risk_decomposition` and `risk_attribution` uses the Euler split,
  which adds up to the factor share. Drawdown risk measures count a loss on
  the first return.
- `cross_validate` and `grid_search` accept Polars and pandas DataFrames.
- Certification analytics: time under water counts only days below the
  peak; up/down capture use Morningstar's geometric per-period ratio;
  worst/best month run month-end to month-end; an equity value at or below
  zero ends the curve as a total loss instead of being dropped, also when
  the curve is too short for the statistics. Rust kernel updated to match.
- Regime breakdown labels each day from data known before it (trailing
  volatility, previous benchmark close) and counts a wipe-out.
- `certify`: a missing beta or capacity scores the lowest band, never above a
  measured value; NumPy numbers and booleans are accepted; a
  `max_drawdown` that looks like a fraction raises (it is in percent).
- `factor_attribution`: an exact factor fit gives `None` alpha t-stat and
  idiosyncratic Sharpe instead of rounding noise.
- `momentum` (indicator and submodule) can be pickled and documents the
  indicator; the NumPy SMA is O(n) again.
- `hierarchical_risk_parity` splits each cluster by inverse variance, as in
  Lopez de Prado (2016) and PyPortfolioOpt (it used inverse volatility), and
  returns 100% for a single asset instead of crashing. `schur_complementary_allocation`
  and `quantum_inspired_hrp` use the same split.
- `hierarchical_equal_risk_contribution` follows the dendrogram down to K
  clusters (Raffinot 2018; matches riskfolio-lib) instead of halving the
  ordered cluster list; an out-of-range `n_clusters` raises.
- `quantum_inspired_hrp` reads solved positions as positions (the exact and
  QUBO modes used them backwards), and the default heuristic is spectral
  seriation with swap refinement, which reorders dense correlation matrices
  (reverse Cuthill-McKee left them unsorted). Brute force and the split search
  are vectorised (same results; when several splits tie exactly, the first is
  taken, which no longer depends on summation rounding): on a laptop the
  heuristic takes about 0.2 s
  for 300 assets and 0.7 s for 500 (before vectorising the split search, 1 s
  and 6.5 s), and brute force about 0.3 s for 9 assets.
- `risk_parity` solves equal risk contribution by cyclical coordinate descent;
  negatively correlated pairs (stocks and Treasuries) no longer return NaN.
  A partial or non-positive `budget` raises. `_metrics` rejects NaN weights.
- `nested_clustered_optimization(objective="max_sharpe")` raises when the
  cluster-level problem has no fully invested tangency portfolio
  (`1'C^-1 m <= 0` for the cluster portfolios, as in a falling market) instead
  of returning the lowest-Sharpe mix. A single cluster with a negative
  `1'Sigma^-1 mu` is still fine: the cluster-level step weights it negatively.
- `mean_cvar` is an exact Rockafellar-Uryasev LP (HiGHS); an unreachable
  `target_return` raises with the highest return the limits allow. `mean_cvar`,
  `robust_mvo`, `max_diversification`, `min_tracking_error`,
  `turnover_penalized` and `alpha_risk_cost_optimize` enforce the gross cap,
  reject unsupported limits and raise on failed or infeasible solves. Gross
  caps enter through smooth epigraph variables, and a cap made redundant by a
  long-only book is not passed to SLSQP, so `min_variance` and `max_sharpe`
  reach the optimum at `max_gross_exposure=1.0` in any column order.
- `alpha_risk_cost_optimize` prices each trade with the cost model per unit
  traded (new `portfolio_value`, `adv`, `daily_volatility` arguments for
  size-dependent impact, which now raises when they are missing),
  `cost_model=None` is zero cost, and `transfer_coefficient` is the Clarke,
  de Silva & Thorley correlation in [-1, 1].
- `mean_variance_cvx`, `mean_cvar_cvx`, `robust_mean_variance_cvx` and
  `cardinality_constrained_cvx` raise on sector, factor and tracking-error
  limits instead of ignoring them, and enforce a positive `min_weight` with
  `long_only=True` (only `w >= 0` was applied; `cardinality_constrained_cvx`
  raises on it and points to `min_position`). `robust_mean_variance_cvx` sizes its
  uncertainty set with the standard error of the annualised mean
  (`252 * cov / T`, it was `cov / T`).
- `mean_risk_optimize` accepts Polars, pandas and dict inputs with their
  names, requires `max_risk` for `max_return` (enforced for every objective),
  and raises instead of returning equal weights when no restart converges.
- `entropy_pooling` preconditions the views, reports `converged=True` only
  when every view is met, and adds `max_view_error`.
- Covariance: `oracle_approximating` is the Chen et al. (2010) OAS
  (equals scikit-learn); `ledoit_wolf` uses each paper's published intensity
  (`covCor.m`, `covMarket.m`, sklearn for identity), is unit-invariant, and its
  `single_factor` target is the single-index model; `ewma_cov` normalises its
  weights (pandas `ewm(...).cov(bias=True)`), uses an exact half-life and
  enforces `min_periods`; `denoise_mp` is Lopez de Prado's constant residual
  eigenvalue method and keeps each variance; `gerber_cov` is the PSD Gerber
  et al. (2021) statistic (matches riskfolio-lib).
- Covariance estimators, copulas and pre-selection filters raise on missing or
  non-finite returns. `select_complete_assets` counts blanks as missing and
  returns the kept assets on their common complete window (as
  `frame[kept].dropna()` would), so its output feeds the next step directly.
- New errors: `gerber_cov` with `threshold` outside (0, 1) or a series that
  never crosses it; `denoise_mp` with no more observations than assets
  (T <= N) or a Marchenko-Pastur fit that does not converge; `ewma_cov` with a
  non-positive `halflife`; a zero-variance asset in `ledoit_wolf`,
  `denoise_mp`, `gerber_cov` or `risk_parity`.
- README, docs and `rust/README.md` no longer say the Rust crate accelerates
  Ledoit-Wolf, EWMA, Marchenko-Pastur or HRP: the Python package never calls
  those kernels, and they still use the pre-1.3.0 formulas.
- `portfolio.model_selection.grid_search` never selects a setting whose score
  is not a finite number (None, NaN or inf). An unscored first setting used to
  stay "best" for the whole search because NaN compares False against every
  score. Unscored settings stay in `results`; when no setting has a finite
  score, or the grid is empty, it raises `ValueError` instead of returning a
  blank best or a score of 0.0. A score that is not a real number or None
  (a string, an array, a bool) raises `TypeError`.

## [1.2.0] - 2026-09-17

- Expand `cpz_quant.indicators` from 32 to 91 indicator functions and add all
  61 TA-Lib candlestick patterns. New trend: TRIMA, T3, ZLEMA, HMA, ALMA,
  VIDYA, McGinley Dynamic, Parabolic SAR, Ichimoku, Aroon, Aroon Oscillator,
  Vortex, TRIX, Mass Index, Midpoint, Midprice, Schaff Trend Cycle. New
  momentum: slow Stochastic, Stochastic RSI, CMO, MOM, ROCP, ROCR, Ultimate
  Oscillator, Awesome Oscillator, APO, PPO, KST, TSI, Connors RSI, Fisher
  Transform, Coppock, DPO, Relative Vigor Index, Elder Ray, WaveTrend, Balance
  of Power, DMI (+DI, -DI, DX, ADX, ADXR). New volatility: Parkinson,
  Rogers-Satchell, Yang-Zhang, Chaikin Volatility, Ulcer Index, Choppiness
  Index. New volume: VWMA, A/D Line, Chaikin A/D Oscillator, Force Index, Ease
  of Movement, Klinger, NVI, PVI, Price Volume Trend, Percentage Volume
  Oscillator. New statistics: regression end value and angle, Kaufman
  efficiency ratio, rolling Sharpe and Sortino.
- `vwap()` accepts `session_col` to anchor the VWAP per trading date or any
  session label. Without it the result is unchanged.
- Indicator correctness suite: live comparisons against TA-Lib 0.8.0 (new
  test-only dev dependency), frozen pandas-ta references, independent formula
  transcriptions and known-answer properties. Existing EMA, DEMA, TEMA, MACD,
  ATR and ADX seed their smoothing from the first bar; their behaviour is
  unchanged and the suite asserts they converge to TA-Lib.

## [1.1.0] - 2026-09-14

- Core mean/min-variance and max-Sharpe optimizers enforce positive long-only
  weight floors and gross limits, reject unsupported constraints, and validate
  solver results without rounding positions or substituting allocations.
  Shared covariance preparation rejects non-finite or insufficient data.
- Distinguish CPCV fold counts from complete backtest paths; add deterministic
  path reconstruction and per-path metrics. Summary metrics now average full
  path scores instead of pooling overlapping test observations. Invalid folds
  and non-finite outputs raise; purge/embargo tests now assert real boundaries.
- Minimum-variance optimization now raises when the solver fails or returns
  non-finite, unnormalized, or out-of-bounds weights. Infeasible constraints
  no longer silently produce an equal-weight portfolio.
- Replace misleading Braket-to-classical fallbacks with genuine, seeded local
  gate-model QAOA simulation. Install the new quantum-braket extra.
- Paid AWS simulators and physical QPUs now raise NotImplementedError until
  durable budget enforcement and reconciliation are available. Explicitly use
  BraketSolver(device="local"); old device aliases no longer return CPU results
  labeled as hardware execution.
- Correct simulated-annealing off-diagonal coefficients to match x'Qx and add
  matrix/finite-number validation. No quantum advantage is claimed.
- Remove the ineffective quantum usage POST. This standalone library does not
  bill CPZ accounts. Private routing and hedge formulations are not distributed.

## [1.0.0] - 2026-07-29

First public release. cpz-quant is the open-source research core of the CPZAI systematic trading operating system, extracted from the cpz-ai SDK and licensed under Apache-2.0.

### Added

- `cpz_quant.portfolio`: 20+ portfolio allocators (mean-variance, min-variance, max-Sharpe, risk parity, HRP, HERC, NCO, Schur complementary, Black-Litterman, entropy pooling, mean-CVaR, robust MVO, max diversification, min tracking error, turnover-penalized, alpha-risk-cost, QUBO / quantum-inspired), covariance estimation (Ledoit-Wolf, OAS, EWMA, factor model, Marchenko-Pastur denoising, detoning, Gerber), factor models, 17-measure mean-risk optimizer, entropy pooling, copulas and synthetic scenarios, transaction cost and capacity models (Almgren-Chriss), Brinson-Fachler and factor attribution, pre-selection transformers, `WalkForward` and `CombinatorialPurgedCV` model selection, optional scikit-learn estimator wrappers.
- **New in this release**: convex optimization backend (`cpz_quant.portfolio.convex`, `pip install cpz-quant[cvx]`) with exact cvxpy programs: `mean_variance_cvx`, `mean_cvar_cvx` (Rockafellar-Uryasev LP), `robust_mean_variance_cvx` (box and ellipsoidal uncertainty sets), and `cardinality_constrained_cvx` (exact mixed-integer cardinality with semi-continuous bounds, `[cvx-mip]`).
- `cpz_quant.certification`: Probability of Backtest Overfitting (CSCV), Deflated Sharpe Ratio gates, institutional risk analytics (Sortino, Calmar, CVaR, tail ratio, MinTRL, capture ratios), regime-conditional performance, factor attribution, and the CPZ Certification grade engine.
- `cpz_quant.indicators`: vectorised momentum, trend, volatility, volume, and statistical indicators with optional Rust acceleration and pure-Python fallback.
- Strict mypy typing (`py.typed`), 12-module test suite, CI on Python 3.9-3.12.
