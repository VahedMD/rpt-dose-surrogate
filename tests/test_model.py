# rptdose v0.5.0 | tests/test_model.py | file v0.5.0 | SPDX-License-Identifier: MIT
import pytest
torch = pytest.importorskip("torch")
from rptdose.models.unet3d import UNet3D
from rptdose.models.losses import noise_aware_nll
def test_forward_loss():
    m = UNet3D(in_ch=2, base=8)
    x = torch.randn(1, 2, 16, 16, 16)
    mean, lv = m(x)
    assert mean.shape == (1, 1, 16, 16, 16)
    y = torch.rand(1, 1, 16, 16, 16); lu = torch.full_like(y, 0.1)
    assert torch.isfinite(noise_aware_nll(mean, lv, y, lu))
