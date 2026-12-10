"""
pre_cl9.py -- cache for the 9-bus closed-loop policy (train_cl9.py).

Port of bus_30/oneshot_dp30/pre_cl30.py to IEEE 9-bus on the unified plant
(E1Plant9, rail = 1.0 pu pre-dynamics, TG = 0.2 s, N_STATE = 9, N_CH = 33, ENC = 128+13+1 = 142).
Per scenario, on a 50 ms decision grid from max(w_max, t_fault - 0.5) to min(t_clear + 1.0, t_end - 0.5):
  enc   : [z, p, alpha] of the frozen encoder on the unified-plant noisy recording (fp16)
  x0c   : 0.1 * x0_corr (encoder's state denoising term)
  xm    : recorded x_meas there
  free  : uncontrolled unified-plant true-dynamics state there (dt --h)
Scenarios: --n_train from the train split (seeded) + all val. Test split never touched.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BUS9 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, BUS9)

from oneshot_common import TEACHER, DATA, D_IDX, W_IDX, PM_IDX, load_teacher, featurize  # noqa: E402
from e1_meas9 import E1Plant9, NG                                                        # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--n_train', type=int, default=4000)
ap.add_argument('--h', type=float, default=0.01)
ap.add_argument('--out', default=os.path.join(HERE, 'cl_cache', 'cache.pt'))
args = ap.parse_args()
os.makedirs(os.path.dirname(args.out), exist_ok=True)
torch.set_grad_enabled(False)

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
model, ck, A, S = load_teacher(dev, TEACHER, dtype=torch.float32)
md = np.load(os.path.join(DATA, 'meta.npz'))
DT = float(md['dt_solver'])
T_GRID = md['t']
T_END = float(T_GRID[-1])
W_STEPS = int(ck['w_steps'])
W_STRIDE = max(1, int(round(float(A['dt_window']) / DT)))
NOISE = np.asarray(md['noise_std'], np.float32).ravel()
TYPE_NAMES = ['gen', 'load', 'line']
y_type = md['y_type'].ravel().astype(int)
meta_loc = md['meta_loc'].ravel().astype(int)
meta_alpha = md['meta_alpha'].ravel()
t_fault = md['y_t_fault'].ravel()
t_clear = md['meta_t_clear'].ravel()

idx_tr = np.asarray(ck['split']['train'], dtype=int)
idx_va = np.asarray(ck['split']['val'], dtype=int)
rng = np.random.default_rng(0)
sc_tr = np.sort(rng.choice(idx_tr, min(args.n_train, len(idx_tr)), replace=False))
sc_va = np.asarray(idx_va)
SC = np.r_[sc_tr, sc_va]
SPLIT = np.r_[np.zeros(len(sc_tr), int), np.ones(len(sc_va), int)]

P = 0.05
G_k, G_t = [], []
for k in SC:
    lo = max(float(A['w_max']), float(t_fault[k]) - 0.5)
    hi = min(float(t_clear[k]) + 1.0, T_END - 0.5)
    t = np.round(np.arange(lo, hi + 1e-9, P) / args.h) * args.h
    G_k.append(np.full(len(t), k))
    G_t.append(t)
G_k, G_t = np.concatenate(G_k), np.concatenate(G_t)
print(f'{len(SC)} scenarios, {len(G_k)} grid points', flush=True)

P_u = E1Plant9(S, dev, rail=1.0)
n_steps = int(round(T_END / args.h))
step_ratio = max(1, int(round(DT / args.h)))   # args.h = 0.01, DT = 0.005 -> simulate at 0.005 for exact DT grid
H_SIM = 0.005
N_SIM = int(round(T_END / H_SIM))
TG = np.arange(N_SIM + 1) * H_SIM

FREE = np.zeros((len(G_k), 3 * NG), np.float32)
ENC = np.zeros((len(G_k), 128 + 13 + 1), np.float16)
X0C = np.zeros((len(G_k), 3 * NG), np.float32)
XM = np.zeros((len(G_k), 3 * NG), np.float32)

rs = np.random.default_rng(42)
t0 = time.time()
for s in range(0, len(SC), 512):
    ks = SC[s:s + 512]
    sc_b = [dict(
        type=TYPE_NAMES[int(y_type[k]) - 1],
        loc=int(meta_loc[k]),
        alpha=float(meta_alpha[k]),
        t_fault=float(t_fault[k]),
        t_clear=float(t_clear[k]),
    ) for k in ks]
    st, bt = P_u.simulate(sc_b, H_SIM, T_END)
    Xc = P_u.channels(st, TG, bt).cpu().numpy()
    Xr = Xc + (NOISE * rs.standard_normal(Xc.shape)).astype(np.float32)
    st_np = st.cpu().numpy()

    g_idx_list, wins = [], []
    for j, k in enumerate(ks):
        m = np.where(G_k == k)[0]
        FREE[m] = st_np[j, np.round(G_t[m] / H_SIM).astype(int)]
        for gi in m:
            ie = int(round(G_t[gi] / DT))
            ix = np.clip(ie - np.arange(W_STEPS - 1, -1, -1) * W_STRIDE, 0, None)
            g_idx_list.append(gi)
            wins.append(Xr[j, ix])

    g_idx_arr = np.asarray(g_idx_list, dtype=int)
    wins_arr = np.stack(wins).astype(np.float32)
    for b0 in range(0, len(g_idx_arr), 2048):
        b1 = min(b0 + 2048, len(g_idx_arr))
        wb = wins_arr[b0:b1]
        gb = g_idx_arr[b0:b1]
        feat, xm = featurize(wb, len(gb))
        o = model.enc(torch.from_numpy(feat).to(dev))
        p = torch.softmax(o['hyp_logits'], 1)
        al = model.alpha_lo + (model.alpha_hi - model.alpha_lo) * torch.sigmoid(o['alpha_raw'])
        ENC[gb] = torch.cat([o['z'], p, al.unsqueeze(1)], 1).cpu().numpy().astype(np.float16)
        X0C[gb] = (0.1 * o['x0_corr']).cpu().numpy()
        XM[gb] = xm
    print(f'  cached {min(s + 512, len(SC))}/{len(SC)} [{time.time() - t0:.0f}s]', flush=True)

torch.save({'SC': SC, 'SPLIT': SPLIT, 'G_k': G_k, 'G_t': G_t, 'FREE': FREE, 'ENC': ENC,
            'X0C': X0C, 'XM': XM, 'h': args.h, 'P': P}, args.out)
print('saved', args.out, f'({time.time() - t0:.1f}s)')
