# Review guide

For anyone reviewing a change to cpz-quant, human or automated. Rules: [ENGINEERING.md](ENGINEERING.md).

## What this code is

A public, Apache-2.0 Python library of pure numerical functions: allocators, covariance
estimators, risk measures, cross-validation splitters, strategy certification and technical
indicators. It does no network or file I/O, holds no credentials and places no orders.
Downstream products size positions and grade strategies with its numbers, so a wrong number
returned without an error is the main way this code costs money.

Trust boundaries:

- Caller input: arrays, Polars or pandas DataFrames and dicts that may be ragged, contain
  NaN, be constant or tiny, or use the wrong unit (percent against fraction).
- Optional libraries and solvers (cvxpy, SCIP, scikit-learn, dimod, neal, Braket local
  simulator, plotly), which may be missing or differ by version.
- The optional Rust extension, which must return what the NumPy path returns.
- The repository itself, which is public.

## What matters most, in order

1. Numerical correctness: look-ahead (future bars, centred windows, off-by-one in rolling
   windows or splits), NaN and warm-up handling, annualisation, units, sign conventions,
   degenerate covariance, purge and embargo leaks in cross-validation.
2. Silent fallbacks: a default, clamp, broad `except` or substitute solver that turns a
   failure into a plausible number. The rule is to raise.
3. Public repo hygiene: secrets, internal hostnames or URLs, customer or partner names,
   private repository names, local paths, proprietary platform logic.
4. Side effects: anything that reads credentials or the environment, touches the network or
   files, or enables a non-local Braket device.
5. Public API and behaviour compatibility: exported names, signatures, defaults, result
   fields and values callers rely on. A change needs a `CHANGELOG.md` entry.
6. Test integrity: loosened tolerances, regenerated fixtures, new skips, deleted tests, or
   assertions that only check shapes or that nothing raised.
7. Python 3.9 compatibility; optional imports stay in the function or a guarded `try` import.
8. Rust parity for the kernels Python calls (`cpz_quant/indicators/_rust_accel.py` and
   `compute_risk_analytics`).

## Settled decisions (do not re-litigate)

- Pure functions, no I/O, no global state. A missing solver or extra raises; no fallback.
- After a missing bar, recursive indicators (EMA family, MACD, RSI, ATR, ADX) stay NaN as
  in TA-Lib; window indicators recover once the gap leaves the window (1.3.0).
- Where published definitions disagree, the docstring names the choice (EMA seeding,
  Ichimoku displacement, DPO not centred). A different convention is not a bug.
- `certify` takes drawdown in percent and refuses fractions; `RiskAnalytics` reports
  fractions.
- Paid Braket devices are disabled; `BraketSolver` runs local simulation only.
- pandas-ta, PyPortfolioOpt and riskfolio-lib are not dev dependencies: their outputs are
  frozen in `tests/fixtures/` by the scripts in `tests/reference/`.
- ruff selects E4, E7, E9, F and I only; UP rules stay off for Python 3.9. mypy is not
  strict. The coverage floor is 55% of the whole package with no omit list.
- The crate's uncalled Rust kernels (Monte Carlo VaR, covariance, HRP and others) are known
  not to match Python. Flag them only if a change starts calling one.

## What not to flag

- Formatting. black, isort and `ruff format` would rewrite most files; do not ask for it.
- Speculative refactors, renames or extra typing outside the lines the change touches.
- The binary fixtures in `tests/fixtures/` and the released sections of `CHANGELOG.md`.
- `l` as an OHLC parameter name in indicator signatures (allowed in `pyproject.toml`).
- Missing Rust tests for a Python-only change.

## Severity

- Critical: a wrong number on valid input without an error; a committed secret or internal
  detail; a code path that spends money or does I/O.
- High: a silent fallback, look-ahead or leak; a public API break without a CHANGELOG entry;
  a weakened test.
- Medium: missing validation that yields a confusing error; new behaviour without a test;
  Python 3.9 breakage.
- Low: docstrings, citations, naming.

## Evidence

Do not claim a build, lint, type or test failure unless you ran the command and quote its
output. The gate is `make check`; CI does not run at present, and a configured workflow is
not evidence that it ran. Say which Python version you used.
