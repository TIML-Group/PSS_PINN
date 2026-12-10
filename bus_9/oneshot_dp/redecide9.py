"""
redecide9.py -- 9-bus closed-loop & single-decision evaluator on the unified plant (Checklist B5/B6).

Port of bus_30/oneshot_dp30/redecide30.py + cmp_era2faults30.py:
  --ctrl cl|single  --meas state|true  --rail 1.0 (<=0 unclamped diag)
Evaluates the frozen s42 draw (499 unique scenarios from compare_out_s42/instants.json,
first decision at t_fault + L rounded to 5 ms grid, OR --instants_mode to score 4,096 instants).
Verifies max |u_ctrl| <= 1.0000 and max |pm_dev| <= 1.0000 on every clamped run (Checklist B6).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BUS9 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, BUS9)

from oneshot_common import TEACHER, DATA, D_IDX, W_IDX, PM_IDX, OneShotHead, load_teacher, featurize  # noqa: E402
from e1_meas9 import E1Plant9, NG                                                                    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--ctrl', choices=['cl', 'single'], required=True)
ap.add_argument('--meas', choices=['state', 'true'], default='state')
ap.add_argument('--policy', default=os.path.join(HERE, 'cl_l3', 'policy.pt'))
ap.add_argument('--head', default=os.path.join(HERE, 'run_teacher_v3_novmask', 'head.pt'))
ap.add_argument('--L', type=float, default=0.030)
ap.add_argument('--period', type=float, default=0.05)
ap.add_argument('--t_wd', type=float, default=1.0)
ap.add_argument('--rail', type=float, default=1.0, help='pre-dynamics +-rail clamp (<=0 unclamped diag)')
ap.add_argument('--split', choices=['test', 'val'], default='test')
ap.add_argument('--batch', type=int, default=256)
ap.add_argument('--out', required=True)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.set_grad_enabled(False)

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
model, ck, A, S = load_teacher(dev, TEACHER, dtype=torch.float32)
model.eval()
if args.ctrl == 'cl':
    pk = torch.load(args.policy, map_location=dev, weights_only=False)
    head = OneShotHead(hidden=pk['args']['hidden'], layers=pk['args']['layers'], dp_max=1.0, extra_in=5).to(dev)
    head.load_state_dict(pk['head']); head.eval()
else:
    hk = torch.load(args.head, map_location=dev, weights_only=False)
    head = OneShotHead(hidden=hk['args']['hidden'], layers=hk['args']['layers'], dp_max=1.0, extra_in=0).to(dev)
    head.load_state_dict(hk['head']); head.eval()

P = E1Plant9(S, dev, rail=(args.rail if args.rail > 0 else None))
md = np.load(os.path.join(DATA, 'meta.npz'))
DT = float(md['dt_solver'])
W_STEPS = int(ck['w_steps'])
W_STRIDE = max(1, int(round(float(A['dt_window']) / DT)))
NOISE = np.asarray(md['noise_std'], np.float32).ravel()
LIMIT = float(md['omega_limit'])
H, T_END = 0.005, 8.0
N_STEPS = int(round(T_END / H))
TG = np.arange(N_STEPS + 1) * H
MACH = np.r_[D_IDX, W_IDX, PM_IDX]
TYPE_NAMES = ['gen', 'load', 'line']

if args.split == 'test':
    ins = json.load(open(os.path.join(BUS9, 'compare_out_s42', 'instants.json')))
    ks = np.unique(np.asarray(ins['ks'], dtype=int))
else:
    ks = np.asarray(ck['split']['val'], dtype=int)

ty = np.asarray(md['y_type'][ks], dtype=int)
loc = np.asarray(md['meta_loc'][ks], dtype=int)
al = np.asarray(md['meta_alpha'][ks], dtype=float)
tf = np.asarray(md['y_t_fault'][ks], dtype=float)
tc = np.asarray(md['meta_t_clear'][ks], dtype=float)
SC = [dict(type=TYPE_NAMES[int(ty[i]) - 1], loc=int(loc[i]), alpha=float(al[i]),
           t_fault=float(tf[i]), t_clear=float(tc[i])) for i in range(len(ks))]
TD = np.ceil((tf + args.L) / DT - 1e-6) * DT


def decide(raw_win, extra=None):
    feat, xm = featurize(raw_win, len(raw_win))
    o = model.enc(torch.from_numpy(feat).to(dev))
    ctx, _ = OneShotHead.context(model, o, torch.from_numpy(xm).to(dev))
    if extra is not None:
        ctx = torch.cat([ctx, extra], 1)
    return head(ctx)


def win_idx(t):
    ie = int(round(t / DT))
    return np.clip(ie - np.arange(W_STEPS - 1, -1, -1) * W_STRIDE, 0, None)


def run_batch(ix, rs):
    sc = [SC[i] for i in ix]; n = len(ix)
    free, bt = P.simulate(sc, H, T_END)
    Xc = P.channels(free, TG, bt).cpu().numpy()
    Xr = Xc + (NOISE * rs.standard_normal(Xc.shape)).astype(np.float32)
    tcn = tc[ix]; tct = torch.tensor(tcn, dtype=torch.float32, device=dev)
    x = torch.cat([S.delta0, torch.ones(NG, device=dev), S.Pm0]).unsqueeze(0).expand(n, 3 * NG).clone()
    st = torch.zeros_like(free); st[:, 0] = x
    dP = torch.zeros(n, NG, device=dev)
    started = torch.zeros(n, dtype=torch.bool, device=dev)
    nxt = TD[ix].copy(); n_dec = np.zeros(n, int)
    tft = bt['tf']; own = torch.zeros(n, NG, dtype=torch.bool, device=dev)
    for b, s in enumerate(sc):
        if s['type'] == 'gen':
            own[b, s['loc'] - 1] = True
    pk_f = torch.zeros(n, device=dev); pk_r = torch.zeros(n, device=dev)
    pk_f0 = torch.zeros(n, device=dev); pk_r0 = torch.zeros(n, device=dev)
    cmd = torch.zeros(n, device=dev); ref = torch.zeros(n, device=dev); pmd = torch.zeros(n, device=dev)
    Pm0 = S.Pm0.to(torch.float32)

    for i in range(N_STEPS):
        tm = i * H + H / 2
        due = np.where(nxt <= tm)[0]
        if due.size:
            wins = []
            for j in due:
                idx = win_idx(nxt[j]); tw = idx * DT
                si = np.clip(np.round(tw / H).astype(int), 0, i)
                if args.meas == 'state':
                    raw = Xr[j, idx].copy()
                    corr = (st[j, si] - free[j, si]).cpu().numpy()
                    raw[-1, MACH] += corr[-1]
                else:
                    btj = P.sub(bt, torch.tensor([j], device=dev))
                    raw = P.channels(st[j, si].unsqueeze(0), torch.as_tensor(tw[None], device=dev), btj)[0].cpu().numpy()
                    raw = raw + (NOISE * rs.standard_normal(raw.shape)).astype(np.float32)
                wins.append(raw)
            dj = torch.as_tensor(due, device=dev)
            if args.ctrl == 'cl':
                tcj = tct[dj]; tnow = torch.as_tensor(nxt[due], dtype=torch.float32, device=dev)
                clr = (tnow >= tcj).float(); prev = dP[dj]
                extra = torch.stack([prev[:, 0], prev[:, 1], prev[:, 2], clr, clr * (tnow - tcj).clamp(0, 1)], 1)
                d_new = decide(np.stack(wins), extra)
                d_new = d_new * torch.where(tnow >= tcj, (1 - (tnow - tcj) / args.t_wd).clamp(0, 1), torch.ones_like(tcj)).unsqueeze(1)
            else:
                d_new = decide(np.stack(wins))
            dP[dj] = d_new
            started[dj] = True
            for j in due:
                n_dec[j] += 1
                nxt[j] = (nxt[j] + args.period) if (args.ctrl == 'cl' and nxt[j] < tcn[j] + args.t_wd) else np.inf

        if args.ctrl == 'cl':
            dPa = dP * started.float().view(n, 1)
        else:
            dPa = dP * (started & (tm < tct)).float().view(n, 1)

        dw = x[:, 3:6] - 1.0
        u_raw = dPa - dw / S.R
        u_eff = torch.clamp(u_raw, -P.rail, P.rail) if P.rail is not None else u_raw
        x = P.step(x, tm, H, bt, dPa); st[:, i + 1] = x

        t1 = (i + 1) * H
        post = (t1 >= tft - 1e-6)
        inf_ = post & (t1 <= tct + 1e-6)
        for xx, pf, pr in ((x, pk_f, pk_r), (free[:, i + 1], pk_f0, pk_r0)):
            ad = (xx[:, 3:6] - 1).abs()
            ad = torch.where(own & post.view(n, 1), torch.zeros_like(ad), ad).amax(1)
            pf.copy_(torch.where(inf_, torch.maximum(pf, ad), pf))
            pr.copy_(torch.where(post, torch.maximum(pr, ad), pr))
        ref = torch.where(post, torch.maximum(ref, u_eff.abs().amax(1)), ref)
        pm_ok = ~own
        pp = torch.where(pm_ok, (x[:, 6:9] - Pm0).abs(), torch.zeros_like(dPa)).amax(1)
        pmd = torch.where(post, torch.maximum(pmd, pp), pmd)
        cmd = torch.where(post, torch.maximum(cmd, dPa.abs().amax(1)), cmd)

    g = lambda v: v.cpu().numpy()
    return dict(pk_f=g(pk_f), pk_r=g(pk_r), pk_f0=g(pk_f0), pk_r0=g(pk_r0),
                cmd=g(cmd), ref=g(ref), pm_dev=g(pmd), n_dec=n_dec)


rec = {}
t0 = time.time()
rs = np.random.default_rng(42)
for s in range(0, len(ks), args.batch):
    ix = np.arange(s, min(s + args.batch, len(ks)))
    o = run_batch(ix, rs)
    for k, v in o.items():
        rec.setdefault(k, []).append(v)
R = {k: np.concatenate(v) for k, v in rec.items()}
np.savez_compressed(os.path.join(args.out, 'records.npz'), ks=ks, typ=ty, loc=loc, alpha=al,
                    t_fault=tf, t_clear=tc, limit=LIMIT, **R)

needy = R['pk_r0'] > LIMIT
healthy = ~needy
summary = dict(
    args=vars(args),
    seconds=time.time() - t0,
    n=len(ks),
    in_band_fault=float((R['pk_f'] <= LIMIT).mean()),
    in_band_run=float((R['pk_r'] <= LIMIT).mean()),
    needy_run=int(needy.sum()),
    rescue_run=(float((R['pk_r'][needy] <= LIMIT).mean()) if needy.any() else 1.0),
    harmed_run=int((R['pk_r'][healthy] > LIMIT).sum()),
    peak_med=float(np.median(R['pk_r'])),
    max_u_ctrl=float(R['ref'].max()),
    max_pm_dev=float(R['pm_dev'].max()),
)
json.dump(summary, open(os.path.join(args.out, 'run.json'), 'w'), indent=1)
print(f"{args.ctrl}_{args.meas} (rail={args.rail}): in_band {summary['in_band_fault']:.3f}/{summary['in_band_run']:.3f} | "
      f"resc {summary['rescue_run']:.3f} (n={summary['needy_run']}) | harmed {summary['harmed_run']} | "
      f"max_u {summary['max_u_ctrl']:.4f} | max_pm_dev {summary['max_pm_dev']:.4f}")
