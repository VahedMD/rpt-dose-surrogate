# rptdose v0.1.0 | tests/test_phantom.py | file v0.1.0 | SPDX-License-Identifier: MIT
import numpy as np
from rptdose.mc.phantom import generate
def test_phantom():
    hu, act, les, meta = generate(n=32, seed=1)
    assert hu.shape == (32, 32, 32)
    assert hu.min() < -500 and hu.max() > 1000
    assert act[les].mean() > act[~les].mean()
    hu2, *_ = generate(n=32, seed=1)
    assert np.array_equal(hu, hu2)  # deterministic
