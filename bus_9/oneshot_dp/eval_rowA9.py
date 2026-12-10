"""eval_rowA9.py -- Checklist A (A1-A8) + Base Row B0 on the unified 9-bus plant (s42 frozen draw)."""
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

from oneshot_common import TEACHER, DATA, load_teacher, featurize, OneShotHead
from e1_meas9 import E1Plant9, NG

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_grad_enabled(False)

model, ck, A, S = load_teacher(dev, TEACHER, dtype=torch.float32)
md = np.load(os.path.join(DATA, 'meta.npz'))
X_orig = np.load(os.path.join(DATA, 'X.npy'), mmap_mode='r')
ins = json.load(open(os.path.join(BUS9, 'compare_out_s42', 'instants.json')))
ks_all = np.asarray(ins['ks'], dtype=int)
tk_all = np.asarray(ins['tk'], dtype=float)
N_INST = len(ks_all)

DT = float(md['dt_solver'])
W_STEPS = int(ck['w_steps'])
W_STRIDE = max(1, int(round(float(A['dt_window']) / DT)))
NOISE = np.asarray(md['noise_std'], np.float32).ravel()
LIMIT = float(md['omega_limit'])
TYPE_NAMES = ['gen', 'load', 'line']
H = 0.005
T_END = 8.0
N_STEPS = int(round(T_END / H))
TG = np.arange(int(round(T_END / DT)) + 1) * DT

uniq_ks, inv_idx = np.unique(ks_all, return_inverse=True)
SC_UNIQ = [dict(
    type=TYPE_NAMES[int(md['y_type'][k]) - 1],
    loc=int(md['meta_loc'][k]),
    alpha=float(md['meta_alpha'][k]),
    t_fault=float(md['y_t_fault'][k]),
    t_clear=float(md['meta_t_clear'][k]),
) for k in uniq_ks]

P_railed = E1Plant9(S, dev, rail=1.0)
P_unclamped = E1Plant9(S, dev, rail=None)

# Pre-simulate unified-plant uncontrolled recordings for the 499 unique scenarios
rs = np.random.default_rng(42)
free_u, bt_u = P_railed.simulate(SC_UNIQ, H, T_END)
Xc_u = P_railed.channels(free_u, TG, bt_u).cpu().numpy()  # H=0.005 == DT
Xr_u = Xc_u + (NOISE * rs.standard_normal(Xc_u.shape)).astype(np.float32)


def load_osh(path):
    hk = torch.load(path, map_location=dev, weights_only=False)
    h = OneShotHead(hidden=hk['args']['hidden'], layers=hk['args']['layers']).to(dev)
    h.load_state_dict(hk['head']); h.eval()
    return h


heads = {
    'novmask_primary': load_osh(os.path.join(HERE, 'run_teacher_v3_novmask', 'head.pt')),
    'masked_secondary': load_osh(os.path.join(HERE, 'run_teacher_v3', 'head.pt')),
}


def run_eval(head, P_sim, use_unified_rec=True, batch=512):
    """Evaluate 4,096 instants on P_sim; return per-instant arrays."""
    pk_f = np.zeros(N_INST, np.float32)
    pk_r = np.zeros(N_INST, np.float32)
    dp_arr = np.zeros((N_INST, NG), np.float32)
    max_u = np.zeros(N_INST, np.float32)
    max_pmd = np.zeros(N_INST, np.float32)

    for s0 in range(0, N_INST, batch):
        s1 = min(s0 + batch, N_INST)
        n = s1 - s0
        ks = ks_all[s0:s1]
        tk = tk_all[s0:s1]
        ui = inv_idx[s0:s1]
        if head is not None:
            wins = np.empty((n, W_STEPS, 33), np.float32)
            for j in range(n):
                ie = int(round(tk[j] / DT))
                idx = np.clip(ie - np.arange(W_STEPS - 1, -1, -1) * W_STRIDE, 0, None)
                wins[j] = Xr_u[ui[j], idx] if use_unified_rec else np.asarray(X_orig[ks[j]])[idx]
            feat, xm = featurize(wins, n)
            out = model.enc(torch.as_tensor(feat, device=dev))
            ctx, _ = OneShotHead.context(model, out, torch.as_tensor(xm, device=dev))
            dP = head(ctx)
        else:
            dP = torch.zeros(n, NG, dtype=torch.float32, device=dev)
        dp_arr[s0:s1] = dP.cpu().numpy()

        sc_b = [SC_UNIQ[u] for u in ui]
        bt = P_sim.batch(sc_b)
        tf = bt['tf']; tc = bt['tc']
        tk_t = torch.as_tensor(tk, dtype=torch.float32, device=dev)
        own = torch.zeros(n, NG, dtype=torch.bool, device=dev)
        for b, s_ in enumerate(sc_b):
            if s_['type'] == 'gen':
                own[b, s_['loc'] - 1] = True

        x = torch.cat([S.delta0, torch.ones(NG, device=dev), S.Pm0]).unsqueeze(0).expand(n, 3 * NG).clone()
        pf = torch.zeros(n, device=dev); pr = torch.zeros(n, device=dev)
        mu = torch.zeros(n, device=dev); mp = torch.zeros(n, device=dev)
        Pm0 = S.Pm0.unsqueeze(0)
        for i in range(N_STEPS):
            tm = i * H + H / 2
            on = (tm >= tk_t) & (tm < tc)
            dPa = dP * on.unsqueeze(1).float() if head is not None else None
            dw = x[:, 3:6] - 1.0
            u_raw = (-dw / S.R) if dPa is None else (dPa - dw / S.R)
            u_eff = torch.clamp(u_raw, -P_sim.rail, P_sim.rail) if P_sim.rail is not None else u_raw
            x = P_sim.step(x, tm, H, bt, dPa)
            t1 = (i + 1) * H
            post = (t1 >= tf - 1e-6)
            inf_ = post & (t1 <= tc + 1e-6)
            adev = (x[:, 3:6] - 1.0).abs()
            dx = torch.where(own & post.unsqueeze(1), torch.zeros_like(adev), adev).amax(1)
            pf = torch.where(inf_, torch.maximum(pf, dx), pf)
            pr = torch.where(post, torch.maximum(pr, dx), pr)
            mu = torch.where(post, torch.maximum(mu, u_eff.abs().amax(1)), mu)
            pm_ok = ~own
            pp = torch.where(pm_ok, (x[:, 6:9] - Pm0).abs(), torch.zeros_like(adev)).amax(1)
            mp = torch.where(post, torch.maximum(mp, pp), mp)
        pk_f[s0:s1] = pf.cpu().numpy()
        pk_r[s0:s1] = pr.cpu().numpy()
        max_u[s0:s1] = mu.cpu().numpy()
        max_pmd[s0:s1] = mp.cpu().numpy()
    return dict(pk_f=pk_f, pk_r=pk_r, dP=dp_arr, max_u=max_u, max_pmd=max_pmd)


t0 = time.time()
ty_inst = np.asarray(md['y_type'][ks_all], dtype=int)
tf_inst = np.asarray(md['y_t_fault'][ks_all], dtype=float)
tc_inst = np.asarray(md['meta_t_clear'][ks_all], dtype=float)
active_inst = (tk_all >= tf_inst) & (tk_all < tc_inst)

r_free = run_eval(None, P_railed, use_unified_rec=True)
r_nov = run_eval(heads['novmask_primary'], P_railed, use_unified_rec=True)
r_msk = run_eval(heads['masked_secondary'], P_railed, use_unified_rec=True)
r_nov_origrec = run_eval(heads['novmask_primary'], P_unclamped, use_unified_rec=False)

needy_f = (r_free['pk_f'] > LIMIT) & active_inst
needy_r = (r_free['pk_r'] > LIMIT) & active_inst
healthy_r = (~(r_free['pk_r'] > LIMIT)) & active_inst


def summarize(name, r):
    act = active_inst
    out = dict(
        name=name,
        n=int(act.sum()),
        n_total=N_INST,
        in_band_fault=float((r['pk_f'][act] <= LIMIT).mean()),
        in_band_run=float((r['pk_r'][act] <= LIMIT).mean()),
        needy_fault=int(needy_f.sum()),
        rescue_fault=float((r['pk_f'][needy_f] <= LIMIT).mean()) if needy_f.any() else 1.0,
        needy_run=int(needy_r.sum()),
        rescue_run=float((r['pk_r'][needy_r] <= LIMIT).mean()) if needy_r.any() else 1.0,
        harmed_run=int((r['pk_r'][healthy_r] > LIMIT).sum()),
        peak_med=float(np.median(r['pk_r'][act])),
        peak_p95=float(np.percentile(r['pk_r'][act], 95)),
        dp_norm_med=float(np.median(np.linalg.norm(r['dP'][act], axis=1))),
        dp_max=float(np.abs(r['dP'][act]).max()),
        max_u=float(r['max_u'][act].max()),
        max_pm_dev=float(r['max_pmd'][act].max()),
        by_type={},
    )
    for t_id, t_name in [(1, 'gen'), (2, 'load'), (3, 'line')]:
        m = (ty_inst == t_id) & act
        nr = m & needy_r
        out['by_type'][t_name] = dict(
            n=int(m.sum()),
            needy_run=int(nr.sum()),
            in_band_fault=float((r['pk_f'][m] <= LIMIT).mean()),
            in_band_run=float((r['pk_r'][m] <= LIMIT).mean()),
            rescue_run=(float((r['pk_r'][nr] <= LIMIT).mean()) if nr.any() else None),
            peak_med=float(np.median(r['pk_r'][m])),
            peak_p95=float(np.percentile(r['pk_r'][m], 95)),
            dp_norm_med=float(np.median(np.linalg.norm(r['dP'][m], axis=1))),
        )
    return out


rep = dict(
    elapsed_s=time.time() - t0,
    B0_free_railed=summarize('B0_free_railed', r_free),
    A_novmask_unified_railed=summarize('A_novmask_unified_railed', r_nov),
    A_masked_unified_railed=summarize('A_masked_unified_railed', r_msk),
    A_novmask_orig_rec_unclamped_diag=summarize('A_novmask_orig_rec_unclamped_diag', r_nov_origrec),
    shift_dp_l2_diff_med=float(np.median(np.linalg.norm(r_nov['dP'] - r_nov_origrec['dP'], axis=1))),
    shift_dp_l2_diff_max=float(np.linalg.norm(r_nov['dP'] - r_nov_origrec['dP'], axis=1).max()),
)
out_path = os.path.join(HERE, 'rowA_unified_s42.json')
json.dump(rep, open(out_path, 'w'), indent=1)
for k in ('B0_free_railed', 'A_novmask_unified_railed', 'A_masked_unified_railed', 'A_novmask_orig_rec_unclamped_diag'):
    v = rep[k]
    print(f"{k:34s} | in_band {v['in_band_fault']:.3f}/{v['in_band_run']:.3f} | resc_run {v['rescue_run']:.3f} (n={v['needy_run']}) | harmed {v['harmed_run']} | pk_med {v['peak_med']:.5f} | max_u {v['max_u']:.4f} | line_needy {v['by_type']['line']['needy_run']}")
print('dp_shift med/max:', rep['shift_dp_l2_diff_med'], rep['shift_dp_l2_diff_max'], 'saved:', out_path)
