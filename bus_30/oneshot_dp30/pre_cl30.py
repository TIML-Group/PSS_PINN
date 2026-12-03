"""
pre_cl30.py -- cache for the closed-loop policy (train_cl30.py).

Per scenario, on a 50 ms decision grid from max(w_max, t_fault - 0.5) to
min(t_clear + 1.0, t_end - 0.5):
  enc   : [z, p, alpha] of the frozen encoder on the RECORDED window ending there (fp16)
  x0c   : 0.1 * x0_corr (encoder's state denoising term)
  xm    : recorded x_meas there
  free  : uncontrolled true-dynamics state there (dt --h, true reduced network)
Scenarios: --n_train from the train split (seeded) + all val. Test never touched.
"""
import argparse, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common30 import TEACHER, DATA, BUS30                      # noqa: E402
from case30_common import Setup, featurize, D_IDX, W_IDX, PM_IDX  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--n_train', type=int, default=4000)
ap.add_argument('--h', type=float, default=0.01)
ap.add_argument('--out', default=os.path.join(HERE, 'cl_cache', 'cache.pt'))
args = ap.parse_args()
os.makedirs(os.path.dirname(args.out), exist_ok=True)
torch.set_grad_enabled(False)

su = Setup(TEACHER, DATA, os.path.join(BUS30, 'case30_base.mat'),
           os.path.join(BUS30, 'case30_simulink_data.mat'))
model, dev, S, A = su.model, su.device, su.S, su.A
NG = len(D_IDX); T_END = float(su.t_grid[-1]); P = 0.05
rng = np.random.default_rng(0)
sc_tr = np.sort(rng.choice(su.idx_tr, args.n_train, replace=False)); sc_va = np.asarray(su.idx_va)
SC = np.r_[sc_tr, sc_va]; SPLIT = np.r_[np.zeros(len(sc_tr), int), np.ones(len(sc_va), int)]

# decision grid
G_k, G_t = [], []
for k in SC:
    lo = max(A['w_max'], su.t_fault[k] - 0.5); hi = min(su.t_clear[k] + 1.0, T_END - 0.5)
    t = np.round(np.arange(lo, hi + 1e-9, P) / args.h) * args.h
    G_k.append(np.full(len(t), k)); G_t.append(t)
G_k, G_t = np.concatenate(G_k), np.concatenate(G_t)
print(f'{len(SC)} scenarios, {len(G_k)} grid points', flush=True)

# free true-dynamics states at grid points
n_steps = int(round(T_END / args.h))
FREE = np.zeros((len(G_k), 3 * NG), np.float32)
t0 = time.time()
for s in range(0, len(SC), 512):
    ks = SC[s:s + 512]; n = len(ks)
    Yf, dPm = su.true_network(ks)
    Mf, Nf = S.pe_consts(Yf); Mp, Np = S.pe_consts(S.Yred_pre.expand(n, NG, NG))
    tf = torch.tensor(su.t_fault[ks], dtype=torch.float32, device=dev)
    tc = torch.tensor(su.t_clear[ks], dtype=torch.float32, device=dev)
    x = S.x0.to(torch.float32).unsqueeze(0).expand(n, 3 * NG).clone()
    st = torch.zeros(n, n_steps + 1, 3 * NG, device=dev); st[:, 0] = x
    for i in range(n_steps):
        tm = i * args.h + args.h / 2
        act = (tm >= tf) & (tm < tc)
        M = torch.where(act.view(n, 1, 1), Mf, Mp); N = torch.where(act.view(n, 1, 1), Nf, Np)
        x = S.rk4_real(x, M, N, S.Pm0.unsqueeze(0) + dPm * act.view(n, 1).float(), args.h)
        st[:, i + 1] = x
    st = st.cpu().numpy()
    for j, k in enumerate(ks):
        m = np.where(G_k == k)[0]
        FREE[m] = st[j, np.round(G_t[m] / args.h).astype(int)]
print(f'free sims {time.time() - t0:.0f}s', flush=True)

# encoder on recorded windows
ENC = np.zeros((len(G_k), 384 + 57 + 1), np.float16)
X0C = np.zeros((len(G_k), 3 * NG), np.float32); XM = np.zeros((len(G_k), 3 * NG), np.float32)
for s in range(0, len(G_k), 2048):
    ks, tk = G_k[s:s + 2048], G_t[s:s + 2048]
    ie = np.round(tk / su.DT).astype(int)
    idx = ie[:, None] - (su.W_STEPS - 1 - np.arange(su.W_STEPS))[None] * su.W_STRIDE
    win = np.stack([np.asarray(su.X[k, ix]) for k, ix in zip(ks, idx)]).astype(np.float32)
    feat = (featurize(win) - su.FEAT_MU) / su.FEAT_SD
    o = model.enc(torch.from_numpy(feat.astype(np.float32)).to(dev))
    p = torch.softmax(o['hyp_logits'], 1)
    al = model.alpha_lo + (model.alpha_hi - model.alpha_lo) * torch.sigmoid(o['alpha_raw'])
    ENC[s:s + len(ks)] = torch.cat([o['z'], p, al.unsqueeze(1)], 1).cpu().numpy().astype(np.float16)
    X0C[s:s + len(ks)] = (0.1 * o['x0_corr']).cpu().numpy()
    re = win[:, -1]; d = re[:, D_IDX]
    XM[s:s + len(ks)] = np.concatenate([d - d[:, :1], re[:, W_IDX], re[:, PM_IDX]], 1)
print(f'encoder done {time.time() - t0:.0f}s', flush=True)
torch.save({'SC': SC, 'SPLIT': SPLIT, 'G_k': G_k, 'G_t': G_t, 'FREE': FREE, 'ENC': ENC,
            'X0C': X0C, 'XM': XM, 'h': args.h, 'P': P}, args.out)
print('saved', args.out)
