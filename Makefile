PY ?= python
.PHONY: install-mc install-dev test lint seed lock
install-mc: ; $(PY) -m pip install -e ".[mc,dev]"
install-dev: ; $(PY) -m pip install -e ".[dev]"
test: ; $(PY) -m pytest -q
lint: ; $(PY) -m ruff check src tests scripts
seed: ; $(PY) -m rptdose.mc.gate_seed --primaries 200000 --threads 4 --out outputs/seed
lock: ; $(PY) scripts/export_env.py
