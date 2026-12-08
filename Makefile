# Local gates for cpz-quant. CI in .github/workflows does not run at present,
# so `make check` is the gate before every push (see ENGINEERING.md).
# Uses .venv/bin/python when it exists, else python3 on PATH.
# Override with: make check PYTHON=/path/to/python
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: check lint typecheck test rust-test

# The same three steps as the CI test job: lint, type-check, full test suite
# with the branch-coverage floor from pyproject.toml.
check: lint typecheck test

lint:
	$(PYTHON) -m ruff check cpz_quant tests

typecheck:
	$(PYTHON) -m mypy cpz_quant

test:
	$(PYTHON) -m pytest

# Tests inside the optional Rust extension. Needs a Rust toolchain. Not part of
# `check`, not run by CI, and not yet run on this tree.
rust-test:
	cd rust && cargo test
