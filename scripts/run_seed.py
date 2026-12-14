# rptdose v0.1.0 | scripts/run_seed.py | file v0.1.0 | SPDX-License-Identifier: MIT
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rptdose.mc.gate_seed import main
if __name__ == "__main__":
    main()
