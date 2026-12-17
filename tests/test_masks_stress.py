# rptdose v0.4.1 | tests/test_masks_stress.py | file v0.4.1 | SPDX-License-Identifier: MIT
import numpy as np
from rptdose.mc.phantom import generate
from rptdose.eval.masks import tissue_masks, interface_band
from rptdose.mc.stress import stress_activity
def test_masks_and_stress():
    hu, _, _, meta = generate(n=32, seed=1)
    tm = tissue_masks(hu)
    assert tm["lung"].any() and tm["bone"].any()
    assert interface_band(hu).any()
    act, hu2 = stress_activity("p000", "s000", n=32)
    assert act.shape == (32, 32, 32) and act.max() > 1.0
    zb = int(np.unravel_index(np.argmax(act), act.shape)[2])
    lz, bz = meta["lung_z"], meta["bone_z"]
    assert abs(zb - lz[1]) <= 4 or abs(zb - bz[0]) <= 4   # blob near a boundary
