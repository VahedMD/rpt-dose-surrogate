# rptdose v0.3.0 | tests/test_dataset.py | file v0.3.0 | SPDX-License-Identifier: MIT
import json
import numpy as np
from rptdose.data.io import write_mhd
from rptdose.data.dataset import map_dir, load_map
def test_load_map(tmp_path):
    d = map_dir(tmp_path, "p000", "m000"); d.mkdir(parents=True)
    a = np.ones((4, 4, 4), dtype=np.float32)
    for name in ["output_dose.mhd", "output_dose_uncertainty.mhd", "phantom.mhd", "activity.mhd"]:
        write_mhd(d / name, a, [3, 3, 3])
    (d / "run.json").write_text(json.dumps({"runtime_s": 1.0}))
    r = load_map(tmp_path, "p000", "m000")
    assert r["dose"].shape == (4, 4, 4) and r["run"]["runtime_s"] == 1.0
