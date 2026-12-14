# Local runbook
1. python -m venv .venv && . .venv/bin/activate
2. pip install -e ".[mc,dl,dev]"   # first opengate install downloads ~2GB Geant4 data
3. make test && make lint
4. make seed   # or: rptdose-seed --primaries 200000 --threads <cores> --out outputs/seed
5. python scripts/export_env.py  -> requirements/locks/local.txt (commit this)
