# rptdose v0.1.0 | tests/test_env.py | file v0.1.0 | SPDX-License-Identifier: MIT
from rptdose.env import detect, report
def test_env():
    assert detect() in {"kaggle", "colab", "local"}
    assert "python" in report()
