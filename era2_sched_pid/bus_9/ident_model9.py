"""
ident_model9.py -- 9-bus identification network (V-CLS, Trunk A scaled to ~0.5x 30-bus trunk-A).

30-bus trunk-A (proj 88->32 + MLPBlock 33->192x4): 120,512 params (heads excluded).
9-bus  trunk-A (proj 31->32 + MLPBlock 33->128x4):  54,880 params (0.455x, width rounded to 16).
Heads (library/labeling structure): head_c -> 13 (abstain/R0 + 12 R1 classes), head_a -> 1 (alpha).
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

BUS30 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'bus_30')
sys.path.insert(0, BUS30)
from pinn_model30 import MLPBlock  # noqa: E402

DT_W, W_STEPS = 2e-3, 128
L_MAX = DT_W * W_STEPS
PROJ = 32
BETA0 = 0.010
L_INIT = 0.128
NG, NB, C = 3, 9, 33
NF = (NG - 1) + 4 * NG + NB + (NB - 1)          # 31
N_CLS = 13                                       # 0 (R0/abstain) + 12 R1 classes

D_IDX = list(range(0, 2 * NG, 2))
W_IDX = list(range(1, 2 * NG, 2))
PM_IDX = list(range(2 * NG, 3 * NG))
ID_IDX = list(range(3 * NG, 5 * NG, 2))
IQ_IDX = list(range(3 * NG + 1, 5 * NG, 2))
VM_IDX = list(range(5 * NG, C, 2))
TH_IDX = list(range(5 * NG + 1, C, 2))

TRUNKS = {
    'A': ('pool', 128, 4),   # 0.455x of 30-bus trunk-A (192x4)
}


def featurize(raw):
    d = raw[..., D_IDX]
    w = raw[..., W_IDX]
    th = raw[..., TH_IDX]
    return np.concatenate([
        d[..., 1:] - d[..., :1],
        (w - 1.0) / 0.01,
        raw[..., PM_IDX],
        raw[..., ID_IDX],
        raw[..., IQ_IDX],
        raw[..., VM_IDX],
        th[..., 1:] - th[..., :1],
    ], -1).astype(np.float32)


class IdentNet9(nn.Module):
    def __init__(self, variant='cls', profile='learned', trunk='A'):
        super().__init__()
        self.variant, self.profile, self.trunk_kind = variant, profile, trunk
        kind, width, layers = TRUNKS[trunk]
        self.pool = kind == 'pool'
        self.proj = nn.Linear(NF, PROJ, bias=False)
        nn.init.xavier_normal_(self.proj.weight)
        self.trunk = MLPBlock(PROJ + 1 if self.pool else W_STEPS * PROJ, width, layers)
        zdim = 2 * width if self.pool else width
        self.head_c = nn.Linear(zdim, N_CLS)
        self.head_a = nn.Linear(zdim, 1)
        for m in (self.head_c, self.head_a):
            nn.init.xavier_normal_(m.weight, gain=0.1)
            nn.init.zeros_(m.bias)
        self.register_buffer('elapsed', (torch.arange(W_STEPS) + 1).float() * DT_W)
        self.register_buffer('beta', torch.tensor(BETA0))
        if profile == 'learned':
            f = L_INIT / L_MAX
            self.raw_L = nn.Parameter(torch.tensor(float(np.log(f / (1 - f)))))
        else:
            self.register_buffer('L_fixed', torch.tensor(L_MAX if profile == 'none' else float(profile) / 1000))

    def L(self):
        return L_MAX * torch.sigmoid(self.raw_L) if self.profile == 'learned' else self.L_fixed

    def mask(self):
        if self.profile == 'learned':
            return torch.sigmoid((self.L() - self.elapsed + 0.5 * DT_W) / self.beta)
        return (self.elapsed <= self.L() + 1e-9).float()

    def forward(self, x):
        m = self.mask()
        e = self.proj(x * m.view(1, -1, 1))
        if self.pool:
            pos = (self.elapsed / L_MAX).view(1, -1, 1).expand(e.shape[0], -1, 1)
            h = self.trunk(torch.cat([e, pos], -1))
            mw = m.view(1, -1, 1)
            mean = (h * mw).sum(1) / mw.sum(1).clamp(min=1e-6)
            mx = (h - 4.0 * (1.0 - mw)).amax(1)
            z = torch.cat([mean, mx], -1)
        else:
            z = self.trunk(e.flatten(1))
        return dict(logits=self.head_c(z), alpha=torch.sigmoid(self.head_a(z).squeeze(-1)))
