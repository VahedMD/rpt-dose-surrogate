# rptdose v0.5.0 | tests/test_superposition.py | file v0.5.0 | SPDX-License-Identifier: MIT
import numpy as np
from rptdose.data.superposition import compose, split_phantoms
def test_compose():
    maps = [{"act": np.ones((4, 4, 4)), "dose": np.full((4, 4, 4), 2.0),
             "unc": np.full((4, 4, 4), 0.1), "hu": np.zeros((4, 4, 4)), "N": 100.0},
            {"act": np.ones((4, 4, 4)) * 2, "dose": np.full((4, 4, 4), 4.0),
             "unc": np.full((4, 4, 4), 0.1), "hu": np.zeros((4, 4, 4)), "N": 200.0}]
    s = compose(maps, 2, np.random.default_rng(0))
    assert abs(s["act_frac"].sum() - 1) < 1e-6
    assert s["dose_per_decay"].shape == (4, 4, 4) and (s["rel_unc"] >= 0).all()
def test_split():
    sp = split_phantoms([f"p{i:03d}" for i in range(20)], val=3, test=3)
    assert len(sp["train"]) == 14 and len(sp["val"]) == 3 and len(sp["test"]) == 3
    assert not (set(sp["train"]) & set(sp["val"])) and not (set(sp["train"]) & set(sp["test"]))
