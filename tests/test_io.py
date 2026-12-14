# rptdose v0.1.0 | tests/test_io.py | file v0.1.0 | SPDX-License-Identifier: MIT
import numpy as np
from rptdose.data.io import write_mhd, read_mhd
def test_mhd_roundtrip(tmp_path):
    a = np.random.rand(8, 9, 10).astype(np.float32)
    p = write_mhd(tmp_path / "x.mhd", a, [3.0, 3.0, 3.0])
    b, sp = read_mhd(p)
    assert np.allclose(a, b) and sp == (3.0, 3.0, 3.0)
