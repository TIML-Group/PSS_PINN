"""val_e1_meas.py -- check e1_meas against the era-1 dataset (data30_mm, Simulink): regenerate era-1
test scenarios, compare channels (RMS residual / dataset noise std per group) and the frozen encoder's
type/hypothesis predictions on real vs regenerated windows."""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common30 import TEACHER, DATA, BUS30
from case30_common import Setup, featurize, TYPE_NAMES
from e1_meas import E1Plant, NG
su = Setup(TEACHER, DATA, os.path.join(BUS30, 'case30_base.mat'), os.path.join(BUS30, 'case30_simulink_data.mat'), verbose=False)
torch.set_grad_enabled(False)
dev = su.device; P = E1Plant(su.S, dev)
NOISE = np.asarray(np.load(os.path.join(DATA, 'meta.npz'))['noise_std'], np.float32).ravel()
rng = np.random.default_rng(0); ks = rng.choice(su.idx_te, 60, replace=False)
sc = [dict(type=TYPE_NAMES[su.y_type[k] - 1], loc=int(su.meta_loc[k]), alpha=float(su.meta_alpha[k]),
           t_fault=float(su.t_fault[k]), t_clear=float(su.t_clear[k])) for k in ks]
st, bt = P.simulate(sc)
t = su.t_grid; X = P.channels(st[:, ::2], t, bt).cpu().numpy()
R = np.asarray(su.X[ks], np.float32)
groups = dict(delta=list(range(0, 12, 2)), omega=list(range(1, 12, 2)), Pm=list(range(12, 18)), Id=list(range(18, 30, 2)),
              Iq=list(range(19, 30, 2)), Vm=list(range(30, 90, 2)), Th=list(range(31, 90, 2)))
out = {}
for g, ix in groups.items():
    r = R[..., ix] - X[..., ix]
    if g == 'Th':
        r = r - r[:, :1]                         # theta reference offset (unwrap start)
    out[g] = dict(rms_over_noise=float(np.sqrt((r ** 2).mean()) / NOISE[ix].mean()), max_abs=float(np.abs(r).max()), noise=float(NOISE[ix].mean()))
print(json.dumps(out, indent=1))
# theta offset check
print('theta offset at t0 (real - gen), first 3 buses:', (R[0, 0, 31:37:2] - X[0, 0, 31:37:2]))
# encoder predictions at t_fault + 50 ms and + 200 ms
def enc_pred(W):
    feat = (featurize(W) - su.FEAT_MU) / su.FEAT_SD
    o = su.model.enc(torch.from_numpy(feat.astype(np.float32)).to(dev))
    return torch.softmax(o['hyp_logits'], 1).argmax(1).cpu().numpy()
for age in (0.03, 0.05, 0.2):
    Wr, Wg = [], []
    for j, k in enumerate(ks):
        ie = int(np.ceil((su.t_fault[k] + age) / su.DT)); idx = np.clip(np.arange(ie - (su.W_STEPS - 1) * su.W_STRIDE, ie + 1, su.W_STRIDE), 0, None)
        Wr.append(R[j, idx]); Wg.append(X[j, idx] + (NOISE * rng.standard_normal((len(idx), 90))).astype(np.float32))
    pr, pg = enc_pred(np.stack(Wr)), enc_pred(np.stack(Wg))
    truth = np.array([su.S.encode(s['type'], s['loc']) if hasattr(su.S, 'encode') else -1 for s in sc])
    print(f'age {age*1000:.0f} ms: hyp agree real-vs-gen {np.mean(pr == pg):.2f}  real acc {np.mean(pr == truth):.2f}  gen acc {np.mean(pg == truth):.2f}')
