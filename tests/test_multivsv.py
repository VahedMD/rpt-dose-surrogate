# rptdose v0.4.2 | tests/test_multivsv.py | file v0.4.2 | SPDX-License-Identifier: MIT
import numpy as np
from rptdose.baselines import multivsv_dose
def test_multivsv_delta():
    act = np.zeros((8, 8, 8)); act[4, 4, 4] = 1.0
    k = np.zeros((8, 8, 8)); k[4, 4, 4] = 1.0
    hu = np.zeros((8, 8, 8))   # all soft
    kv = {"soft": k, "lung": k, "bone": k}
    d = multivsv_dose(act, kv, 100, hu)
    assert abs(d[4, 4, 4] - 100) < 1e-6
