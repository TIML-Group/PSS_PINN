"""
redecide30.py -- the one-shot head re-deciding every --period s while the fault
is active, scored in true dynamics on the same instants as verify_oneshot30.py.

Closed loop (true reduced-network RK4, dt 5 ms, same as verify_oneshot30):
  decision 0 at t_k (exactly as the single-decision protocol), then a new
  decision at t_k + j*period while t < t_clear; dP is piecewise constant between
  decisions and withdrawn at t_clear by the typed rule of the LATEST decision
  (predicted gen -> 0.2 s ramp, else step), as head_typed.

Measurements under control are not recorded anywhere (X.npy is the uncontrolled
Simulink run), so each re-decision sees an APPROXIMATION:
  machine channels (delta, omega, Pm) = recorded + (sim_ctrl - sim_free)
  i.e. the control-induced change from the true-dynamics simulator added to the
  recording. --mode state : only x_meas is corrected; the encoder window is the
                            recording (identification from uncontrolled signals).
            --mode hybrid: the window's machine channels are corrected too;
                            electrical channels (Id, Iq, |V|, theta) stay recorded.
            --mode single: one decision only (sanity: must reproduce head_typed).

Scoring identical to verify_oneshot30 (need / healthy / harmed / in-window /
end-of-run, plus era-2 §15 excluded). Writes <out>/records.npz + summary.json.

    python oneshot_dp30/redecide30.py --mode hybrid --split test --out oneshot_dp30/scoring_x/redecide_hybrid
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common30 import TEACHER, DATA, BUS30, INSTANTS, OneShotHead30, load_head   # noqa: E402
from case30_common import Setup, featurize, actionable, D_IDX, W_IDX, PM_IDX     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--head', default=os.path.join(HERE, 'run_novmask', 'head.pt'))
ap.add_argument('--mode', choices=['single', 'state', 'hybrid'], required=True)
ap.add_argument('--period', type=float, default=0.05)
ap.add_argument('--split', choices=['test', 'val'], default='test')
ap.add_argument('--n', type=int, default=2048)
ap.add_argument('--seed', type=int, default=11, help='val split draw (as verify_oneshot30)')
ap.add_argument('--batch', type=int, default=256)
ap.add_argument('--rule', choices=['replace', 'ratchet'], default='replace', help='ratchet: during the fault a re-decision may only enlarge |dP| per generator (diagnostic)')
ap.add_argument('--gen_ramp', type=float, default=0.2)
ap.add_argument('--policy', default=None, help='closed-loop policy.pt from train_cl30.py (use with --mode state)')
ap.add_argument('--t_wd', type=float, default=1.0)
ap.add_argument('--noise_k', type=float, default=0.0,
                help='extra Gaussian noise, k x the dataset noise_std per channel, fresh at every decision (window + x_meas)')
ap.add_argument('--out', required=True)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.set_grad_enabled(False)

su = Setup(TEACHER, DATA, os.path.join(BUS30, 'case30_base.mat'),
           os.path.join(BUS30, 'case30_simulink_data.mat'))
model, dev, S, A = su.model, su.device, su.S, su.A
model.eval()
if args.policy:
    _pk = torch.load(args.policy, map_location=dev, weights_only=False)
    head = OneShotHead30(hidden=_pk['args']['hidden'], layers=_pk['args']['layers'], dp_max=1.0, extra_in=4).to(dev)
    head.load_state_dict(_pk['head']); head.eval()
else:
    head = load_head(args.head, dev)
NG = len(D_IDX); NS = 3 * NG
H = 0.005
N_STEPS = int(round(float(su.t_grid[-1]) / H))
LIM = model.limit
t_fault, t_clear, y_type, meta_loc = su.t_fault, su.t_clear, su.y_type, su.meta_loc
NOISE = np.asarray(np.load(os.path.join(DATA, 'meta.npz'))['noise_std'], np.float32).ravel()
rng_noise = np.random.default_rng(2026)
MACH = np.r_[D_IDX, W_IDX, PM_IDX]          # raw channels <-> sim state [delta, omega, Pm]

if args.split == 'test':
    inst = json.load(open(INSTANTS))
    KS = np.asarray(inst['ks'][:args.n], int); TKS = np.asarray(inst['tk'][:args.n], float)
else:   # same draw as verify_oneshot30 --split val --seed 11 (make_batch on random scenarios)
    rng = np.random.default_rng(args.seed)
    KS, TKS = [], []
    while len(KS) < args.n:
        bs = min(args.batch, args.n - len(KS))
        b = su.make_batch(rng.choice(su.idx_va, bs, replace=False), rng)
        KS += list(b['ks']); TKS += list(b['tk'])
    KS, TKS = np.asarray(KS, int), np.asarray(TKS, float)


def decide(raw_win, xm, extra=None):
    """raw window (n, W, 90) + x_meas (n, 18) -> dP (n, 2), predicted kind."""
    feat = (featurize(raw_win) - su.FEAT_MU) / su.FEAT_SD
    o = model.enc(torch.from_numpy(feat.astype(np.float32)).to(dev))
    ctx = OneShotHead30.context(model, o, torch.from_numpy(xm.astype(np.float32)).to(dev))
    if extra is not None:
        ctx = torch.cat([ctx, extra], 1)
    dP = head(ctx)
    kind = [S.decode(i)[0] for i in torch.softmax(o['hyp_logits'], 1).argmax(1).tolist()]
    return dP, kind


def recorded_window(k, t):
    ie = int(round(t / su.DT)); i0 = ie - (su.W_STEPS - 1) * su.W_STRIDE
    idx = np.clip(np.arange(i0, ie + 1, su.W_STRIDE), 0, None)
    return np.asarray(su.X[k, idx], np.float32), idx * su.DT


def x_meas_of(raw_last):
    d = raw_last[:, D_IDX]
    return np.concatenate([d - d[:, :1], raw_last[:, W_IDX], raw_last[:, PM_IDX]], 1)


def simulate(ks, tk, free_states=None):
    """free_states None -> uncontrolled run. Else closed loop with re-decisions."""
    n = len(ks)
    Yf, dPm = su.true_network(ks)
    Mf, Nf = S.pe_consts(Yf); Mp, Np = S.pe_consts(S.Yred_pre.expand(n, NG, NG))
    tf = torch.tensor(t_fault[ks], dtype=torch.float32, device=dev)
    tc = torch.tensor(t_clear[ks], dtype=torch.float32, device=dev)
    x = S.x0.to(torch.float32).unsqueeze(0).expand(n, NS).clone()
    st = torch.zeros(n, N_STEPS + 1, NS, device=dev); st[:, 0] = x
    dP = torch.zeros(n, NG, device=dev)
    ctrl = free_states is not None
    nxt = tk.copy() if ctrl else np.full(n, np.inf)
    ramp = torch.zeros(n, device=dev)
    started = torch.zeros(n, dtype=torch.bool, device=dev)
    n_dec = np.zeros(n, int); first_dP = np.zeros((n, 2), np.float32)
    tcn = t_clear[ks]
    eff_int = torch.zeros(n, device=dev); eff_peak = torch.zeros(n, device=dev)
    for i in range(N_STEPS):
        tm = i * H + H / 2
        due = np.where(nxt <= tm)[0]
        if due.size:
            t_now = i * H
            wins, xms = [], []
            for j in due:
                raw, tw = recorded_window(ks[j], nxt[j])
                si = np.clip(np.round(tw / H).astype(int), 0, i)
                corr = (st[j, si] - free_states[j, si]).cpu().numpy()      # (W, 18) control-induced change
                last = raw[-1:].copy(); last[:, MACH] += corr[-1:]
                if args.mode == 'hybrid':
                    raw = raw.copy(); raw[:, MACH] += corr
                if args.noise_k > 0:
                    raw = raw + (args.noise_k * NOISE * rng_noise.standard_normal(raw.shape)).astype(np.float32)
                    last = last + (args.noise_k * NOISE * rng_noise.standard_normal(last.shape)).astype(np.float32)
                wins.append(raw); xms.append(x_meas_of(last)[0])
            dj = torch.as_tensor(due, device=dev)
            if args.policy:
                tcj = tc[dj]; tnow = torch.as_tensor(nxt[due], dtype=torch.float32, device=dev)
                clr = (tnow >= tcj).float()
                prev = dP[dj][:, model.act_idx] if True else None
                extra = torch.stack([prev[:, 0], prev[:, 1], clr, clr * (tnow - tcj).clamp(0, 1)], 1)
                d_new, kind = decide(np.stack(wins), np.stack(xms), extra)
                taper = torch.where(tnow >= tcj, (1 - (tnow - tcj) / args.t_wd).clamp(0, 1), torch.ones_like(tcj))
                d_new = d_new * taper.unsqueeze(1)
            else:
                d_new, kind = decide(np.stack(wins), np.stack(xms))
            new = model.scatter_dp(d_new)
            if args.rule == 'ratchet':
                old = dP[dj]
                new = torch.where(started[dj].view(-1, 1) & (old.abs() > new.abs()), old, new)
            dP[dj] = new
            ramp[dj] = torch.tensor([args.gen_ramp if q == 'gen' else 0.0 for q in kind], device=dev)
            started[dj] = True
            for jj, j in enumerate(due):
                if n_dec[j] == 0:
                    first_dP[j] = d_new[jj].cpu().numpy()
                n_dec[j] += 1
                t2 = nxt[j] + args.period
                if args.policy:
                    nxt[j] = t2 if nxt[j] < tcn[j] + args.t_wd else np.inf
                else:
                    nxt[j] = t2 if (args.mode != 'single' and t2 < tcn[j]) else np.inf
        act = (tm >= tf) & (tm < tc)
        M = torch.where(act.view(n, 1, 1), Mf, Mp); N = torch.where(act.view(n, 1, 1), Nf, Np)
        Ps = S.Pm0.unsqueeze(0) + dPm * act.view(n, 1).float()
        if ctrl:
            r = ramp.clamp_min(1e-9)
            w = torch.where(tm < tc, torch.ones_like(tc), ((tc + r - tm) / r).clamp(0, 1)) * started.float()
            if args.policy:
                w = started.float()        # the policy shapes its own withdrawal
            Ps = Ps + dP * w.view(n, 1)
            mag = (dP * w.view(n, 1)).norm(dim=1)
            eff_int += mag * H; eff_peak = torch.maximum(eff_peak, mag)
        x = S.rk4_real(x, M, N, Ps, H)
        st[:, i + 1] = x
    return st, n_dec, first_dP, dP[:, model.act_idx].cpu().numpy(), eff_int.cpu().numpy(), eff_peak.cpu().numpy()


def peaks(om, tk, vt, excl_ks=None):
    T = om.shape[1]
    ti = torch.arange(T, device=dev).float().unsqueeze(0) * H
    tk_t = torch.tensor(tk, dtype=torch.float32, device=dev).unsqueeze(1)
    vt_t = torch.tensor(vt, dtype=torch.float32, device=dev).unsqueeze(1)
    om = om.clone()
    if excl_ks is not None:
        for j, k in enumerate(excl_ks):
            if y_type[k] == 1:
                om[j, ti[0] >= float(t_fault[k]), int(meta_loc[k])] = 1.0
    d = (om - 1.0).abs().amax(2)
    m_run = ti >= tk_t + model.grace; m_win = m_run & (ti <= tk_t + vt_t)
    neg = torch.full_like(d, -1.0)
    return torch.where(m_win, d, neg).amax(1), torch.where(m_run, d, neg).amax(1)


rec = {q: [] for q in ('ks', 'tk', 'typ', 'alpha', 'need', 'win', 'run', 'healthy', 'harm',
                       'need_x', 'win_x', 'run_x', 'healthy_x', 'harm_x', 'n_dec', 'dP0', 'dPlast', 'eff_int', 'eff_peak')}
t0 = time.time()
rng_b = np.random.default_rng(0)
for s in range(0, len(KS), args.batch):
    ks, tk = KS[s:s + args.batch], TKS[s:s + args.batch]
    b = su.make_batch(ks, rng_b, tk_fixed=tk)
    vt, active = b['valid_t'], b['active'].numpy()
    free = simulate(ks, tk)[0]
    ctl, n_dec, dP0, dPL, e_int, e_pk = simulate(ks, tk, free_states=free)
    om_f, om_c = free[:, :, NG:2 * NG], ctl[:, :, NG:2 * NG]
    i_tk = torch.as_tensor(np.round(tk / H).astype(int), device=dev)
    x_clean = free[torch.arange(len(ks), device=dev), i_tk]
    act_t = torch.as_tensor(active, device=dev)
    out = {}
    for tag, ex in (('', None), ('_x', ks)):
        pf_t, _ = peaks(om_f, tk, vt, ex); pc_t, pc_run = peaks(om_c, tk, vt, ex)
        reach = actionable(pf_t >= 0, x_clean, act_t, LIM)
        need = (pf_t > LIM) & reach; healthy = (pf_t >= 0) & (pf_t <= LIM)
        out['need' + tag] = need; out['win' + tag] = pc_t <= LIM; out['run' + tag] = pc_run <= LIM
        out['healthy' + tag] = healthy; out['harm' + tag] = healthy & (pc_t > LIM)
    for q, v in out.items():
        rec[q].append(v.cpu().numpy())
    rec['ks'].append(ks); rec['tk'].append(tk); rec['typ'].append(y_type[ks])
    rec['alpha'].append(su.meta_alpha[ks]); rec['n_dec'].append(n_dec); rec['dP0'].append(dP0); rec['dPlast'].append(dPL); rec['eff_int'].append(e_int); rec['eff_peak'].append(e_pk)
    print(f'  {s + len(ks)}/{len(KS)}  [{time.time() - t0:.0f}s]', flush=True)

R = {q: np.concatenate(v) for q, v in rec.items()}
np.savez_compressed(os.path.join(args.out, 'records.npz'), **R)
summ = {'args': vars(args), 'seconds': time.time() - t0}
for tag in ('', '_x'):
    nd = R['need' + tag]
    summ['scoring' + (tag or '_std')] = {
        'needy': int(nd.sum()), 'in_window': float(R['win' + tag][nd].mean()),
        'end_of_run': float(R['run' + tag][nd].mean()),
        'harmed': int(R['harm' + tag].sum()), 'healthy': int(R['healthy' + tag].sum()),
        'by_type': {nm: [float(R['win' + tag][nd & (R['typ'] == t)].mean()),
                         float(R['run' + tag][nd & (R['typ'] == t)].mean()), int((nd & (R['typ'] == t)).sum())]
                    for t, nm in ((1, 'gen'), (2, 'load'), (3, 'line')) if (nd & (R['typ'] == t)).any()}}
summ['mean_decisions_needy'] = float(R['n_dec'][R['need']].mean())
for nm, m in (('needy', R['need']), ('healthy', R['healthy']), ('all', np.ones(len(R['need']), bool))):
    summ['effort_' + nm] = {'int_dP_dt_pu_s': float(R['eff_int'][m].mean()), 'peak_dP_pu': float(R['eff_peak'][m].mean())}
json.dump(summ, open(os.path.join(args.out, 'summary.json'), 'w'), indent=1)
print(json.dumps(summ, indent=1))
