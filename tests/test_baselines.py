# rptdose v0.4.0 | tests/test_baselines.py | file v0.4.0 | SPDX-License-Identifier: MIT
import numpy as np
from rptdose.baselines import ldm_dose, dvk_dose, het_dvk_dose, rel_error, mean_bias
def test_ldm_positive():
    act = np.zeros((8, 8, 8), dtype=np.float32); act[4, 4, 4] = 1.0
    hu = np.zeros((8, 8, 8), dtype=np.float32)
    d = ldm_dose(act, hu, 1000, 3.0)
    assert d.shape == (8, 8, 8) and d[4, 4, 4] > 0
def test_dvk_delta():
    act = np.zeros((8, 8, 8)); act[4, 4, 4] = 1.0
    k = np.zeros((8, 8, 8)); k[4, 4, 4] = 1.0
    d = dvk_dose(act, k, 100)
    assert abs(d[4, 4, 4] - 100) < 1e-6
def test_metrics_zero():
    a = np.ones((4, 4, 4))
    assert rel_error(a, a).max() == 0 and abs(mean_bias(a, a)) < 1e-12
def test_het_lung_gt_water():
    act = np.zeros((8, 8, 8)); act[4, 4, 4] = 1.0
    k = np.zeros((8, 8, 8)); k[4, 4, 4] = 1.0
    hu_w = np.zeros((8, 8, 8)); hu_l = np.full((8, 8, 8), -800.0)
    dw = het_dvk_dose(act, k, 100, hu_w); dl = het_dvk_dose(act, k, 100, hu_l)
    assert dl[4, 4, 4] > dw[4, 4, 4]
