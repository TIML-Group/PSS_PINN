"""
oracle30.py -- upper bound for era-1 control on the frozen 30-bus test draw.

For every needy instant (need flag from a scorer's records.npz), optimise a dP
TRAJECTORY directly through the TRUE reduced-network dynamics with full knowledge
(fault, network, clearing time). Same action space as the closed-loop policy:
20 Hz zero-order hold from t_k, +-1 pu rail (tanh), output x taper 1-(t-t_clear)/1 s
after clearing (zero from t_clear + 1 s). Optimised at 10 ms (Adam, several
initialisations), then VERIFIED at 5 ms over the whole 8 s run with the scorer's
in-window / end-of-run definitions. A case the oracle cannot rescue is out of
reach for any controller in this action space.

    python oneshot_dp30/oracle30.py --records oneshot_dp30/scoring_x/cl_l3/records.npz --out oneshot_dp30/scoring_x/oracle
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common30 import TEACHER, DATA, BUS30                      # noqa: E402
from case30_common import Setup                               # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--records', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--iters', type=int, default=300)
ap.add_argument('--lr', type=float, default=0.05)
ap.add_argument('--inits', type=float, nargs='+', default=[0.0, 1.5, -1.5], help='initial u (dP = tanh(u))')
ap.add_argument('--batch', type=int, default=160)
ap.add_argument('--dp_max', type=float, default=1.0)
ap.add_argument('--only_gen', action='store_true')
ap.add_argument('--max_cases', type=int, default=0)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

su = Setup(TEACHER, DATA, os.path.join(BUS30, 'case30_base.mat'),
           os.path.join(BUS30, 'case30_simulink_data.mat'))
model, dev, S, A = su.model, su.device, su.S, su.A
model.eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
NG = 6; LIM, TGT = model.limit, model.limit - model.margin
T_END = float(su.t_grid[-1]); P = 0.05; T_WD = 1.0

R = np.load(args.records)
sel = np.where(R['need'] & ((R['typ'] == 1) if args.only_gen else True))[0]
if args.max_cases:
    sel = sel[:args.max_cases]
KS, TK = R['ks'][sel], R['tk'][sel]
print(f'{len(sel)} needy cases', flush=True)


def net(ks):
    n = len(ks)
    Yf, dPm = su.true_network(ks)
    Mf, Nf = S.pe_consts(Yf); Mp, Np = S.pe_consts(S.Yred_pre.expand(n, NG, NG))
    tf = torch.tensor(su.t_fault[ks], dtype=torch.float32, device=dev)
    tc = torch.tensor(su.t_clear[ks], dtype=torch.float32, device=dev)
    return Mf, Nf, Mp, Np, dPm, tf, tc


def step(x, t, h, Mf, Nf, Mp, Np, dPm, tf, tc, dP6):
    n = x.shape[0]; tm = t + h / 2
    act = (tm >= tf) & (tm < tc)
    M = torch.where(act.view(n, 1, 1), Mf, Mp); N = torch.where(act.view(n, 1, 1), Nf, Np)
    Ps = S.Pm0.unsqueeze(0) + dPm * act.view(n, 1).float() + dP6
    return S.rk4_real(x, M, N, Ps, h)


def schedule(u, tk_t, tc, J):
    """dP per decision slot (n, J, 2) with taper after clearing."""
    tj = tk_t.unsqueeze(1) + P * torch.arange(J, device=dev).float().unsqueeze(0)
    tcj = tc.unsqueeze(1)
    taper = torch.where(tj >= tcj, (1 - (tj - tcj) / T_WD).clamp(0, 1), torch.ones_like(tj))
    return args.dp_max * torch.tanh(u) * taper.unsqueeze(2)


def run(ks, tk, D, h, t_stop, grad):
    """Simulate from 0; dP slot j applies on [tk + jP, tk + (j+1)P). Returns omega dev (n, T) and times."""
    n = len(ks); Mf, Nf, Mp, Np, dPm, tf, tc = net(ks)
    tk_t = torch.tensor(tk, dtype=torch.float32, device=dev)
    x = S.x0.to(torch.float32).unsqueeze(0).expand(n, 3 * NG).clone()
    n_steps = int(round(t_stop / h)); J = D.shape[1]
    devs = []
    zero = torch.zeros(n, NG, device=dev)
    with torch.set_grad_enabled(grad):
        for i in range(n_steps):
            t = torch.full((n,), i * h, device=dev)
            j = torch.floor((t + 1e-6 - tk_t) / P).long()
            on = (j >= 0) & (j < J)
            dp = D[torch.arange(n, device=dev), j.clamp(0, J - 1)] * on.float().unsqueeze(1)
            x = step(x, t, h, Mf, Nf, Mp, Np, dPm, tf, tc, model.scatter_dp(dp) if grad or True else zero)
            devs.append((x[:, NG:2 * NG] - 1).abs())
    return torch.stack(devs, 1), (torch.arange(n_steps, device=dev).float() + 1) * h


def optimise(ks, tk):
    n = len(ks); tc_np = su.t_clear[ks]
    J = int(np.ceil((tc_np + T_WD - tk).max() / P)) + 1
    tk_t = torch.tensor(tk, dtype=torch.float32, device=dev)
    _, _, _, _, _, _, tc = net(ks)
    t_judge_end = torch.tensor(np.minimum(tc_np + 1.5, T_END), dtype=torch.float32, device=dev)
    t_stop = float(np.minimum(tc_np + 1.5, T_END).max())
    best_D, best_loss = None, None
    for u0 in args.inits:
        u = torch.full((n, J, 2), u0, device=dev, requires_grad=True)
        opt = torch.optim.Adam([u], lr=args.lr)
        for it in range(args.iters):
            D = schedule(u, tk_t, tc, J)
            d, ti = run(ks, tk, D, 0.01, t_stop, True)
            m = ((ti.unsqueeze(0) >= tk_t.unsqueeze(1) + model.grace) & (ti.unsqueeze(0) <= t_judge_end.unsqueeze(1))).float()
            dm = d.amax(2) * m
            peak = dm.amax(1)
            viol = (torch.relu(d - TGT).mean(2) * m).sum(1) / m.sum(1).clamp(min=1)
            per = 100 * torch.relu(peak - TGT) + viol / LIM + 1e-3 * D.pow(2).sum(2).mean(1)
            opt.zero_grad(); per.sum().backward(); opt.step()
        with torch.no_grad():
            D = schedule(u, tk_t, tc, J); per = per.detach()
        if best_D is None:
            best_D, best_loss = D.clone(), per.clone()
        else:
            b = per < best_loss
            best_D[b] = D[b]; best_loss[b] = per[b]
    return best_D


rec = {q: [] for q in ('idx', 'ks', 'tk', 'typ', 'alpha', 'win', 'run', 'peak_win', 'peak_run', 'eff_int')}
t0 = time.time()
rng = np.random.default_rng(0)
for s in range(0, len(sel), args.batch):
    ks, tk = KS[s:s + args.batch], TK[s:s + args.batch]
    D = optimise(ks, tk)
    b = su.make_batch(ks, rng, tk_fixed=tk); vt = b['valid_t']
    with torch.no_grad():
        D5 = D
        d, ti = run(ks, tk, D5, 0.005, T_END, False)
    tk_t = torch.tensor(tk, dtype=torch.float32, device=dev).unsqueeze(1)
    vt_t = torch.tensor(vt, dtype=torch.float32, device=dev).unsqueeze(1)
    dd = d.amax(2); neg = torch.full_like(dd, -1.0)
    m_run = ti.unsqueeze(0) >= tk_t + model.grace; m_win = m_run & (ti.unsqueeze(0) <= tk_t + vt_t)
    pk_w = torch.where(m_win, dd, neg).amax(1); pk_r = torch.where(m_run, dd, neg).amax(1)
    rec['idx'].append(sel[s:s + args.batch]); rec['ks'].append(ks); rec['tk'].append(tk)
    rec['typ'].append(su.y_type[ks]); rec['alpha'].append(su.meta_alpha[ks])
    rec['win'].append((pk_w <= LIM).cpu().numpy()); rec['run'].append((pk_r <= LIM).cpu().numpy())
    rec['peak_win'].append(pk_w.cpu().numpy()); rec['peak_run'].append(pk_r.cpu().numpy())
    rec['eff_int'].append((D.norm(dim=2) * P).sum(1).cpu().numpy())
    print(f'  {s + len(ks)}/{len(sel)}  [{time.time() - t0:.0f}s]  batch win {float((pk_w <= LIM).float().mean()):.3f} run {float((pk_r <= LIM).float().mean()):.3f}', flush=True)

O = {q: np.concatenate(v) for q, v in rec.items()}
np.savez_compressed(os.path.join(args.out, 'records.npz'), **O)
summ = {'args': vars(args), 'n': int(len(sel)), 'seconds': time.time() - t0,
        'in_window': float(O['win'].mean()), 'end_of_run': float(O['run'].mean())}
for t, nm in ((1, 'gen'), (2, 'load'), (3, 'line')):
    m = O['typ'] == t
    if m.any():
        summ[nm] = {'n': int(m.sum()), 'in_window': float(O['win'][m].mean()), 'end_of_run': float(O['run'][m].mean())}
json.dump(summ, open(os.path.join(args.out, 'summary.json'), 'w'), indent=1)
print(json.dumps(summ, indent=1))
