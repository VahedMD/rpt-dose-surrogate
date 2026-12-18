# rptdose v0.5.0 | src/rptdose/models/unet3d.py | file v0.5.0 | SPDX-License-Identifier: MIT
"""3D U-Net with heteroscedastic aleatoric head (mean, log_var) + MC-dropout for epistemic UQ."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, ci, co, p=0.0):
        super().__init__()
        self.c1 = nn.Conv3d(ci, co, 3, padding=1); self.b1 = nn.BatchNorm3d(co)
        self.c2 = nn.Conv3d(co, co, 3, padding=1); self.b2 = nn.BatchNorm3d(co)
        self.do = nn.Dropout3d(p)
    def forward(self, x):
        x = F.relu(self.b1(self.c1(x))); x = F.relu(self.b2(self.c2(x))); return self.do(x)

class UNet3D(nn.Module):
    def __init__(self, in_ch=2, base=16, dropout=0.1):
        super().__init__()
        self.e1 = ConvBlock(in_ch, base, dropout)
        self.e2 = ConvBlock(base, base * 2, dropout)
        self.e3 = ConvBlock(base * 2, base * 4, dropout)
        self.pool = nn.MaxPool3d(2)
        self.bott = ConvBlock(base * 4, base * 8, dropout)
        self.u3 = nn.ConvTranspose3d(base * 8, base * 4, 2, stride=2); self.d3 = ConvBlock(base * 8, base * 4, dropout)
        self.u2 = nn.ConvTranspose3d(base * 4, base * 2, 2, stride=2); self.d2 = ConvBlock(base * 4, base * 2, dropout)
        self.u1 = nn.ConvTranspose3d(base * 2, base, 2, stride=2); self.d1 = ConvBlock(base * 2, base, dropout)
        self.out = nn.Conv3d(base, 2, 1)
    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2))
        b = self.bott(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(b), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        o = self.out(d1)
        return o[:, 0:1], o[:, 1:2]
