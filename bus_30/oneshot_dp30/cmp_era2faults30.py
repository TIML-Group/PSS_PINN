"""
cmp_era2faults30.py -- era-1 side of the era-1 vs era-2 comparison: the era-2 TEST faults
(data_v2 split == 3: 1,000 main + 200 alpha = 1 disconnections) on the era-1 GOVERNED plant.

Measurements: e1_meas (era-1 plant, era-2 channel recipe, era-1 noise; validated by val_e1_meas.py).
Deployment: first decision at t_d = t_fault + L (L = 28 ms, era-2 cls_learned_A's latched latency,
rounded up to the 10 ms sample grid). Controllers:
  cl     : closed-loop policy cl_l3 (20 Hz to t_clear + 1 s, taper; alpha = 1 never clears -> to end of run)
  single : one-shot head run_novmask, one decision, typed withdrawal (gen ramp 0.2 s)
  --meas state : encoder window = uncontrolled recording, x_meas = recording + (ctrl - free) (as cl_l3 was scored)
  --meas true  : window and x_meas = channels of the CONTROLLED trajectory + noise
Baseline = governors only (dP = 0).
Per scenario (5 ms, faulted unit's speed excluded from t_fault, era-2 S15):
  peak_fault over [t_fault, t_clear) (alpha = 1: to end), peak_run over [t_fault, 8 s];
  cmd_nn  = max |dP| (NN output, G1/G2);  ref = max |dP_j - dw_j / R_j| (turbine reference deviation, live machines);
  pm_dev  = max |Pm_j - Pm0_j| over non-faulted machines;  all over t >= t_fault.

    python oneshot_dp30/cmp_era2faults30.py --ctrl cl --meas state --out oneshot_dp30/cmp_era2/cl_state
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common30 import TEACHER, DATA, BUS30, OneShotHead30, load_head   # noqa: E402
from case30_common import Setup, featurize, D_IDX, W_IDX, PM_IDX     # noqa: E402
from e1_meas import E1Plant, NG                                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
E2 = os.path.normpath(os.path.join(BUS30, '..', 'era2_sched_pid', 'bus_30'))
ap = argparse.ArgumentParser()
ap.add_argument('--ctrl', choices=['cl', 'single'], required=True)
ap.add_argument('--meas', choices=['state', 'true'], default='state')
ap.add_argument('--policy', default=os.path.join(HERE, 'cl_l3', 'policy.pt'))
ap.add_argument('--head', default=os.path.join(HERE, 'run_novmask', 'head.pt'))
ap.add_argument('--L', type=float, default=0.028)
ap.add_argument('--rail', type=float, default=1.0, help='Pre-dynamics +/-rail pu clamp on dP - dw/R (<=0 disables)')
ap.add_argument('--period', type=float, default=0.05)
ap.add_argument('--t_wd', type=float, default=1.0)
ap.add_argument('--gen_ramp', type=float, default=0.2)
ap.add_argument('--batch', type=int, default=200)
ap.add_argument('--max_n', type=int, default=0)
ap.add_argument('--ids', type=int, nargs='*', default=None, help='positions in the test list; saves per-step traces')
ap.add_argument('--out', required=True)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.set_grad_enabled(False)

su = Setup(TEACHER, DATA, os.path.join(BUS30, 'case30_base.mat'), os.path.join(BUS30, 'case30_simulink_data.mat'), verbose=False)
model, dev, S = su.model, su.device, su.S
model.eval()
if args.ctrl == 'cl':
    pk = torch.load(args.policy, map_location=dev, weights_only=False)
    head = OneShotHead30(hidden=pk['args']['hidden'], layers=pk['args']['layers'], dp_max=1.0, extra_in=4).to(dev)
    head.load_state_dict(pk['head']); head.eval()
else:
    head = load_head(args.head, dev)
rail = args.rail if args.rail > 0 else None
P = E1Plant(S, dev, rail=rail)
H, DT, T_END = 0.005, su.DT, 8.0
N_STEPS = int(round(T_END / H)); TG = np.arange(int(round(T_END / DT)) + 1) * DT
NOISE = np.asarray(np.load(os.path.join(DATA, 'meta.npz'))['noise_std'], np.float32).ravel()
MACH = np.r_[D_IDX, W_IDX, PM_IDX]
LIM = model.limit

md = np.load(os.path.join(E2, 'data_v2', 'meta.npz'))
te = np.where(md['split'] == 3)[0]
if args.max_n:
    te = te[:args.max_n]
if args.ids:
    te = te[np.asarray(args.ids)]
ty, loc, al, blk = md['y_type'][te], md['meta_loc'][te], md['meta_alpha'][te], md['block'][te]
tf, tc = md['y_t_fault'][te], md['meta_t_clear'][te]
SC = [dict(type={1: 'gen', 2: 'load', 3: 'line'}[int(ty[i])], loc=int(loc[i]), alpha=float(al[i]), t_fault=float(tf[i]),
           t_clear=(float(tc[i]) if blk[i] == 0 else np.inf)) for i in range(len(te))]
TCE = np.array([s['t_clear'] for s in SC])                              # inf for alpha = 1
TD = np.ceil((tf + args.L) / DT - 1e-6) * DT                            # first decision, on the sample grid


def x_meas_of(raw_last):
    d = raw_last[:, D_IDX]
    return np.concatenate([d - d[:, :1], raw_last[:, W_IDX], raw_last[:, PM_IDX]], 1)


def decide(raw_win, xm, extra=None):
    feat = (featurize(raw_win) - su.FEAT_MU) / su.FEAT_SD
    o = model.enc(torch.from_numpy(feat.astype(np.float32)).to(dev))
    ctx = OneShotHead30.context(model, o, torch.from_numpy(xm.astype(np.float32)).to(dev))
    if extra is not None:
        ctx = torch.cat([ctx, extra], 1)
    kind = [S.decode(i)[0] for i in torch.softmax(o['hyp_logits'], 1).argmax(1).tolist()]
    return head(ctx), kind


def win_idx(t):
    ie = int(round(t / DT)); return np.clip(np.arange(ie - (su.W_STEPS - 1) * su.W_STRIDE, ie + 1, su.W_STRIDE), 0, None)


def run_batch(ix, rs):
    sc = [SC[i] for i in ix]; n = len(ix)
    free, bt = P.simulate(sc, H, T_END)                                 # (n, T+1, 18)
    Xc = P.channels(free[:, ::2], TG, bt).cpu().numpy()
    Xr = Xc + (NOISE * rs.standard_normal(Xc.shape)).astype(np.float32)  # the uncontrolled "recording"
    tcn = TCE[ix]; tct = torch.tensor(np.where(np.isfinite(tcn), tcn, 1e9), dtype=torch.float32, device=dev)
    x = S.x0.to(torch.float32).unsqueeze(0).expand(n, 3 * NG).clone()
    st = torch.zeros_like(free); st[:, 0] = x
    dP = torch.zeros(n, NG, device=dev); ramp = torch.zeros(n, device=dev)
    started = torch.zeros(n, dtype=torch.bool, device=dev)
    nxt = TD[ix].copy(); n_dec = np.zeros(n, int)
    tft = bt['tf']; own = torch.zeros(n, NG, dtype=torch.bool, device=dev)
    for b, s in enumerate(sc):
        if s['type'] == 'gen':
            own[b, s['loc'] - 1] = True
    live = ~bt['dead']
    pk_f = torch.zeros(n, device=dev); pk_r = torch.zeros(n, device=dev)
    pk_f0 = torch.zeros(n, device=dev); pk_r0 = torch.zeros(n, device=dev)
    cmd = torch.zeros(n, device=dev); ref = torch.zeros(n, device=dev); pmd = torch.zeros(n, device=dev)
    ref0 = torch.zeros(n, device=dev); pmd0 = torch.zeros(n, device=dev)
    Pm0 = S.Pm0.to(torch.float32); invR = S.invR.to(torch.float32)
    tr = {'w_ctl': [], 'w_free': [], 'dP': []}
    for i in range(N_STEPS):
        tm = i * H + H / 2
        due = np.where(nxt <= tm)[0]
        if due.size:
            wins, xms = [], []
            for j in due:
                idx = win_idx(nxt[j]); tw = idx * DT
                si = np.clip(np.round(tw / H).astype(int), 0, i)
                if args.meas == 'state':
                    raw = Xr[j, idx]
                    corr = (st[j, si] - free[j, si]).cpu().numpy()
                    last = raw[-1:].copy(); last[:, MACH] += corr[-1:]
                else:
                    btj = P.sub(bt, torch.tensor([j], device=dev))
                    raw = P.channels(st[j, si].unsqueeze(0), torch.as_tensor(tw[None], device=dev), btj)[0].cpu().numpy()
                    raw = raw + (NOISE * rs.standard_normal(raw.shape)).astype(np.float32)
                    last = raw[-1:]
                wins.append(raw); xms.append(x_meas_of(last)[0])
            dj = torch.as_tensor(due, device=dev)
            if args.ctrl == 'cl':
                tcj = tct[dj]; tnow = torch.as_tensor(nxt[due], dtype=torch.float32, device=dev)
                clr = (tnow >= tcj).float(); prev = dP[dj][:, model.act_idx]
                extra = torch.stack([prev[:, 0], prev[:, 1], clr, clr * (tnow - tcj).clamp(0, 1)], 1)
                d_new, kind = decide(np.stack(wins), np.stack(xms), extra)
                d_new = d_new * torch.where(tnow >= tcj, (1 - (tnow - tcj) / args.t_wd).clamp(0, 1), torch.ones_like(tcj)).unsqueeze(1)
            else:
                d_new, kind = decide(np.stack(wins), np.stack(xms))
            dP[dj] = model.scatter_dp(d_new)
            ramp[dj] = torch.tensor([args.gen_ramp if q == 'gen' else 0.0 for q in kind], device=dev)
            started[dj] = True
            for j in due:
                n_dec[j] += 1
                if args.ctrl == 'cl':
                    nxt[j] = nxt[j] + args.period if nxt[j] < tcn[j] + args.t_wd else np.inf
                else:
                    nxt[j] = np.inf
        if args.ctrl == 'cl':
            w = started.float()
        else:
            r = ramp.clamp_min(1e-9)
            w = torch.where(tm < tct, torch.ones_like(tct), ((tct + r - tm) / r).clamp(0, 1)) * started.float()
        dPa = dP * w.view(n, 1)
        x = P.step(x, tm, H, bt, dPa); st[:, i + 1] = x
        # metrics at the end of the step (controlled and free)
        t1 = (i + 1) * H
        post = (t1 >= tft - 1e-6)
        inf_ = post & (t1 <= tct + 1e-6)
        for xx, pf, pr in ((x, pk_f, pk_r), (free[:, i + 1], pk_f0, pk_r0)):
            ad = (xx[:, NG:2 * NG] - 1).abs()
            ad = torch.where(own & post.view(n, 1), torch.zeros_like(ad), ad).amax(1)
            pf.copy_(torch.where(inf_, torch.maximum(pf, ad), pf)); pr.copy_(torch.where(post, torch.maximum(pr, ad), pr))
        pm_ok = live & ~own
        for xx, dd, rf, pm in ((x, dPa, ref, pmd), (free[:, i + 1], torch.zeros_like(dPa), ref0, pmd0)):
            u_tot = dd - invR * (xx[:, NG:2 * NG] - 1)
            if rail is not None:
                u_tot = u_tot.clamp(-rail, rail)
            rr = torch.where(live, u_tot.abs(), torch.zeros_like(dd)).amax(1)
            pp = torch.where(pm_ok, (xx[:, 2 * NG:] - Pm0).abs(), torch.zeros_like(dd)).amax(1)
            rf.copy_(torch.where(post, torch.maximum(rf, rr), rf)); pm.copy_(torch.where(post, torch.maximum(pm, pp), pm))
        cmd = torch.where(post, torch.maximum(cmd, dPa.abs().amax(1)), cmd)
        if args.ids:
            for xx, kk in ((x, 'w_ctl'), (free[:, i + 1], 'w_free')):
                tr[kk].append(torch.where(own & post.view(n, 1), torch.zeros_like(xx[:, NG:2 * NG]), xx[:, NG:2 * NG] - 1).cpu().numpy())
            tr['dP'].append(dPa.cpu().numpy())
    g = lambda v: v.cpu().numpy()
    return dict(pk_f=g(pk_f), pk_r=g(pk_r), pk_f0=g(pk_f0), pk_r0=g(pk_r0), cmd=g(cmd), ref=g(ref), ref0=g(ref0),
                pm_dev=g(pmd), pm_dev0=g(pmd0), n_dec=n_dec,
                **({k: np.stack(v, 1) for k, v in tr.items()} if args.ids else {}))


rec = {}
t0 = time.time()
rs = np.random.default_rng(42)
for s in range(0, len(te), args.batch):
    ix = np.arange(s, min(s + args.batch, len(te)))
    o = run_batch(ix, rs)
    for k, v in o.items():
        rec.setdefault(k, []).append(v)
    print(f'  {ix[-1] + 1}/{len(te)}  [{time.time() - t0:.0f}s]', flush=True)
R = {k: np.concatenate(v) for k, v in rec.items()}
np.savez_compressed(os.path.join(args.out, 'records.npz'), te=te, typ=ty, loc=loc, alpha=al, block=blk, t_fault=tf,
                    t_clear=tc, limit=LIM, rail=(rail if rail is not None else np.inf), **R)
json.dump({'args': vars(args), 'rail': rail, 'seconds': time.time() - t0}, open(os.path.join(args.out, 'run.json'), 'w'), indent=1)
print('saved', args.out)
