# rptdose v0.2.0 | tests/test_maps.py | file v0.2.0 | SPDX-License-Identifier: MIT
import numpy as np
from rptdose.mc import maps
def test_maps_deterministic():
    hu1, _ = maps.phantom("p000", n=32)
    hu2, _ = maps.phantom("p000", n=32)
    assert np.array_equal(hu1, hu2)
    a1 = maps.activity("p000", "m001", n=32)
    a2 = maps.activity("p000", "m001", n=32)
    assert np.array_equal(a1, a2)
    assert a1.shape == (32, 32, 32) and a1.min() >= 0
