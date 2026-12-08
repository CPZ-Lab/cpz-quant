# Engineering guide

The single source of engineering rules for cpz-quant. Reviewers also read [REVIEW.md](REVIEW.md).

## What this repo is

cpz-quant is an Apache-2.0 Python library, published to PyPI as `cpz-quant` and imported as
`cpz_quant`: portfolio optimization, covariance estimation, risk measures, time-aware
cross-validation, strategy certification (PBO, Deflated Sharpe Ratio) and technical
indicators. Library code is pure functions on NumPy arrays, Polars or pandas DataFrames and
dicts. `rust/` holds an optional PyO3 extension (`cpz_risk_rs`); without it the NumPy code
runs, and the test suite covers only the NumPy path. The repository is public: everything
committed here is world-readable.

- Default branch: `main`. Branch from a fresh `origin/main`; a local `main` can be far behind.
- Merging to `main` deploys and publishes nothing. It triggers `.github/workflows/ci.yml`:
  a test job (ruff, mypy and pytest on Python 3.9 to 3.12) and a `local-quantum` job that
  installs `[dev,quantum-braket]` and runs `tests/test_portfolio_quantum.py` on 3.12.
- Pushing a `v*.*.*` tag triggers `publish.yml`, which tests, builds and uploads to PyPI.
- The docs site is the `gh-pages` branch. No workflow updates it.
- CI is not relied on: the local `make check` and the pre-push hook are the gate.

## Setup

From a fresh clone (Python 3.9 to 3.12 are supported; the checks below were run on 3.11):

```bash
git clone https://github.com/CPZ-Lab/cpz-quant.git && cd cpz-quant
uv venv .venv --python 3.11
uv pip install -e ".[dev]" pandas
```

Without uv: `python -m venv .venv && .venv/bin/pip install -e ".[dev]" pandas`. The `dev`
extra brings pytest, mypy, ruff, cvxpy, scikit-learn, plotly and TA-Lib 0.8.0 (a test-only
reference). pandas is installed only for the pandas-input tests (14 more skip without it);
it is never a library dependency. Tests need no environment variables, credentials or
network. Six tests skip without `[cvx-mip]`, `[quantum]`, `[quantum-braket]` or pandas-ta.

## Check

```bash
make check
```

The gate before every push (about 15 to 20 seconds): `ruff check cpz_quant tests`,
`mypy cpz_quant` and `pytest` with the 55% branch-coverage floor, the same steps as the CI
test job. It uses `.venv/bin/python` when present, else `python3`; override with
`make check PYTHON=...`. It does not cover the `local-quantum` CI job: the Braket test skips
without `[quantum-braket]`.

| Task | Command |
|---|---|
| Lint | `make lint` |
| Type-check | `make typecheck` (mypy, not strict, `python_version = 3.12`) |
| All tests | `make test` |
| One file or test | `.venv/bin/python -m pytest tests/test_frames.py::test_as_returns_passthrough --no-cov` (any partial run needs `--no-cov`: the coverage floor fails it) |
| Rust tests | `make rust-test` (`cd rust && cargo test`; needs a Rust toolchain, not part of `check`, not yet run on this tree) |

- Formatting: black and isort are configured in `pyproject.toml`, but the tree is not
  formatted with them and CI does not run them. Do not run black, isort or `ruff format`
  over whole files; match the surrounding 100-column style. `examples/` is not linted.
- Local runs use one interpreter. Keep code valid on Python 3.9: `from __future__ import
  annotations`, no `match`, no runtime `X | Y` unions (ruff's UP rules are off for this).

## Invariants

- Pure functions: no network, file I/O, environment reads or global state in `cpz_quant/`.
- Fail loudly: no silent fallback, clamp or fabricated default. A missing optional
  dependency or solver raises with install instructions and is never replaced by an
  approximation. Invalid or degenerate input raises.
- New behaviour needs tests, and a non-trivial algorithm cites the paper or book it
  implements in its docstring. Downstream code sizes positions and grades strategies with
  these numbers, so a change to a returned value, NaN or warm-up handling, unit or default
  needs a test that pins the new value and a `CHANGELOG.md` entry under `Unreleased`
  ("Changed (may break callers)" when callers will see different numbers).
- Units stay explicit: `certify` takes `max_drawdown` in percent and raises on a value
  that looks like a fraction; `RiskAnalytics` reports fractions. Do not guess units.
- No look-ahead: indicators, splitters and estimators may only use data up to the bar
  they report. Purging and embargo in cross-validation must not leak test data.
- Reference tests compare against TA-Lib (1e-9) and frozen fixtures in `tests/fixtures/`.
  Never loosen a tolerance or regenerate a fixture to make a test pass; fixtures come only
  from the scripts in `tests/reference/` with the versions they pin.
- No spending: `BraketSolver` accepts only `device="local"` and reads no cloud credentials.
- Optional dependencies stay optional: core needs only numpy, scipy, polars and pydantic.
  Import the rest inside the function that uses them or in a guarded module-level `try`
  import, so `import cpz_quant` never needs them. pandas is never a dependency.
- Public API: names exported by `cpz_quant` and its subpackages, their signatures,
  defaults and result fields follow Semantic Versioning (see `CHANGELOG.md`). The version
  is set in both `pyproject.toml` and `cpz_quant/__init__.py`; they must match.
- A Rust kernel that the Python package calls must reproduce the NumPy result. The
  crate's other kernels do not, and must not be wired in without parity tests.
- Public repo: never commit secrets, credentials, internal hostnames or URLs, customer or
  partner names, private repository names, local paths or proprietary platform logic.

## Dangerous commands

| Command | Effect | Who |
|---|---|---|
| Pushing or creating a `v*.*.*` tag (`git push origin vX.Y.Z`) | publishes to PyPI via `publish.yml` | owner only |
| `gh workflow run publish.yml`, `twine upload` or any other upload to PyPI or TestPyPI | publishes a release | owner only |
| `mkdocs gh-deploy`, or any push to `gh-pages` | replaces the public docs site | owner only |
| Enabling a non-local Braket device or any cloud solver | costs money | owner only |
| Changes to repo settings, branch protection or the PyPI publisher | changes who can publish | owner only |

## Where to read next

| Doc | Read it for |
|---|---|
| [README.md](README.md) | what the library offers and its design principles |
| [CONTRIBUTING.md](CONTRIBUTING.md) | ground rules and the pull request steps |
| [CHANGELOG.md](CHANGELOG.md) | behaviour changes by release; add yours under `Unreleased` |
| `docs/` and `mkdocs.yml` | user documentation for the docs site |
| [rust/README.md](rust/README.md) | the Rust extension and which kernels Python uses |
| [SECURITY.md](SECURITY.md) | reporting a vulnerability |

## Local hooks

Install once per clone (needs prek, gitleaks, make, and ruff in `make check`'s Python; offline):

```bash
prek install --allow-missing-config -t pre-commit -t pre-push
```

- pre-commit: merge-conflict markers, files over 2 MB, private keys, gitleaks on staged
  changes, and `make lint`'s ruff on staged Python files under `cpz_quant/` and `tests/`.
- pre-push: `make check`, and the builtin 2 MB file check (`check-added-large-files`), whose
  own stages include pre-push.
- Run them by hand: `prek run --all-files` and `prek run --all-files --stage pre-push`. The
  gitleaks hook reads only staged changes; `gitleaks git --redact --no-banner` scans history.
- Commit messages follow Conventional Commits (`fix(indicators): ...`, `docs: ...`) with no AI
  attribution: no assistant names, AI authors, `Co-authored-by` trailers or "Generated with" lines.
