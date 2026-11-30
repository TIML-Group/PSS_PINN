"""
common30.py -- shared pieces for the 30-bus one-shot dP experiment.

  measurement window -> frozen MLP encoder of the paper's 30-bus MLP+MLP
  checkpoint (case30_fullmlp_ctrl/refined/best.pt) -> OneShotHead30 -> bounded
  dP for the two governed generators (G1, G2). No RK4 at decision time.
Windows / features / x_meas come from case30_common.Setup.make_batch, exactly
as verify_true30.py builds them.
"""
import os, sys
import torch
import torch.nn as nn

BUS30 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BUS30)
from pinn_model30 import N_CLASS, HIDDEN            # noqa: E402
from case30_physics import N_STATE, N_ACT           # noqa: E402

TEACHER = os.path.join(BUS30, 'case30_fullmlp_ctrl', 'refined', 'best.pt')
DATA = os.path.join(BUS30, 'data30_mm')
INSTANTS = os.path.join(BUS30, 'compare_out_own_s42', 'instants.json')


class OneShotHead30(nn.Module):
    """[z, p, alpha, x0] (the cascade head's context, minus rollout excursion
    features) -> dp_max * tanh(MLP) for G1, G2."""

    def __init__(self, hidden=128, layers=2, dp_max=1.0, extra_in=0):
        super().__init__()
        d_in = HIDDEN + N_CLASS + 1 + N_STATE + extra_in
        net, d = [], d_in
        for _ in range(layers):
            net += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        net += [nn.Linear(d, N_ACT)]
        self.net = nn.Sequential(*net)
        self.dp_max = dp_max
        self.register_buffer('mu', torch.zeros(d_in))
        self.register_buffer('sd', torch.ones(d_in))

    @staticmethod
    def context(model, out, x_meas):
        p = torch.softmax(out['hyp_logits'], dim=1)
        alpha = model.alpha_lo + (model.alpha_hi - model.alpha_lo) * torch.sigmoid(out['alpha_raw'])
        x0 = x_meas + 0.1 * out['x0_corr']
        return torch.cat([out['z'], p, alpha.unsqueeze(1), x0], dim=1)

    def forward(self, ctx):
        return self.dp_max * torch.tanh(self.net((ctx - self.mu) / self.sd))


def load_head(path, device):
    hk = torch.load(path, map_location=device, weights_only=False)
    h = OneShotHead30(hidden=hk['args']['hidden'], layers=hk['args']['layers'],
                      dp_max=hk.get('dp_max', 1.0)).to(device)
    h.load_state_dict(hk['head']); h.eval()
    return h
