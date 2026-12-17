"""
cmp_era1_era2_9.py -- Unified-plant 1,000-scenario test comparison (B0, Row A, Row B, Row C),
C8 audits (near-limit, scheduled<->oracle peak gap <= 10%, scheduled==oracle rescue, rescue vs R0),
and per-fault trajectory PNGs on IEEE 9-bus PlantV29.
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BUS9_ROOT = os.path.abspath(os.path.join(HERE, '..', '..', 'bus_9'))
ONESHOT_DIR = os.path.join(HERE, 'oneshot_dp')
sys.path.insert(0, HERE)
sys.path.insert(0, ONESHOT_DIR)

from ident_model9 import IdentNet9, featurize  # noqa: E402
from sched_sim9 import make_plant, simulate_sched  # noqa: E402
from plant_v29 import LIMIT, NG  # noqa: E402
from library9 import family_r2  # noqa: E402

CK = os.path.join(HERE, 'ident_ckpt9', 'cls_learned_A.pt')
LIBF = os.path.join(HERE, 'library_v29.json')
Q12F = os.path.join(HERE, 'unreachability_q12_9.json')
OUT = os.path.join(HERE, 'cmp_era2_9')
os.makedirs(OUT, exist_ok=True)

md = np.load(os.path.join(HERE, 'data_v29', 'meta.npz'))
WON = np.load(os.path.join(HERE, 'data_v29', 'ident_windows.npz'))['on']
LIB = json.load(open(LIBF))['entries']
names = list(md['lib_names'])
CFG = [n for n in names if n.startswith('R1')]
G = {n: np.array(LIB[n]['gains'], dtype=float) for n in names}
g_r0 = G['R0']

te = np.where(md['split'] == 3)[0]
ty, loc, al = md['y_type'][te], md['meta_loc'][te], md['meta_alpha'][te]
tf, tc = md['y_t_fault'][te], md['meta_t_clear'][te]
true_cls = np.array([CFG.index(names[i]) + 1 for i in md['lib_R1'][te]])
true_r2 = md['lib_R2'][te]
S = [
    dict(
        type={1: 'gen', 2: 'load', 3: 'line'}[int(ty[i])],
        loc=int(loc[i]),
        alpha=float(al[i]),
        t_fault=float(tf[i]),
        t_clear=float(tc[i]),
    )
    for i in range(len(te))
]
p = make_plant()
Pm0 = p.Pm0.cpu().numpy()

reach_mask = np.ones(len(te), dtype=bool)
if os.path.exists(Q12F):
    q12 = json.load(open(Q12F))
    reach_mask = np.array([c['cert_type'] == 'reachable' for c in q12['cases']], dtype=bool)

ck = torch.load(CK, map_location='cpu', weights_only=False)
net = IdentNet9(ck['variant'], ck['profile'], ck.get('trunk', 'A')).cuda()
net.load_state_dict(ck['state'])
net.eval()
x = torch.as_tensor((featurize(WON[te]) - ck['feat_mu']) / ck['feat_sd'], dtype=torch.float32, device='cuda')
with torch.no_grad():
    o = net(x)
L = round(float(net.L().detach()) * 1000) / 1000
c = o['logits'].argmax(1).cpu().numpy()
g1_pred = np.stack([G[CFG[k - 1]] if k > 0 else g_r0 for k in c])
g2_pred = np.stack([G[family_r2(CFG[k - 1])] if k > 0 else g_r0 for k in c])
g1_orc = np.stack([G[names[i]] for i in md['lib_R1'][te]])
g2_orc = np.stack([G[names[i]] if i >= 0 else g_r0 for i in true_r2])
tc_safe = np.where(ty == 1, np.inf, tc)
print(f'cls_learned_A: L={L*1000:.1f}ms abstain={int((c==0).sum())} acc={(c==true_cls).mean():.4f}', flush=True)


def run_metrics(sc, G3, t_sw, idx):
    r = simulate_sched(p, sc, G3, t_sw=t_sw, record=True, rec_every=1, t_start=0.0)['rec']
    t = r['t']; w = r['w']; Pm = r['Pm']
    B = w.shape[0]
    tfb = tf[idx]
    tcb = np.where(ty[idx] == 1, np.inf, tc[idx])
    own = np.zeros((B, NG), bool)
    for b, s in enumerate(sc):
        if s['type'] == 'gen':
            own[b, s['loc'] - 1] = True
    post = t[None, :] >= tfb[:, None] - 1e-9
    adev = np.abs(w - 1.0)
    adev_excl = np.where(own[:, None, :] & post[:, :, None], 0.0, adev).max(2)
    inf_ = post & (t[None, :] <= tcb[:, None] + 1e-9)
    pk_f = np.where(inf_, adev_excl, -1.0).max(1)
    pk_r = np.where(post, adev_excl, -1.0).max(1)
    cd = np.abs(Pm - Pm0[None, None, :]).max(2)
    cmd = np.where(post, cd, -1.0).max(1)
    return pk_f, pk_r, cmd, r


R = {k: [] for k in ('pk_f_r0', 'pk_r_r0', 'cmd_r0', 'pk_f_sched', 'pk_r_sched', 'cmd_sched', 'pk_f_orc', 'pk_r_orc', 'cmd_orc')}
BS = 200
rep_trajs = {}
for s0 in range(0, len(te), BS):
    idx = np.arange(s0, min(s0 + BS, len(te)))
    sc = [S[i] for i in idx]
    G0 = np.broadcast_to(g_r0, (len(idx), 3, NG, 3)).copy()
    G_sc = np.stack([np.broadcast_to(g_r0, g1_pred[idx].shape), g1_pred[idx], g2_pred[idx]], 1)
    G_or = np.stack([np.broadcast_to(g_r0, g1_orc[idx].shape), g1_orc[idx], g2_orc[idx]], 1)
    t1 = tf[idx] + L
    t2 = np.where(ty[idx] == 1, np.inf, np.maximum(tc_safe[idx], t1))
    t2_0 = np.where(ty[idx] == 1, np.inf, tc_safe[idx])
    f0, r0, c0, rec0 = run_metrics(sc, G0, (tf[idx], t2_0), idx)
    fs, rs, cs, recs = run_metrics(sc, G_sc, (t1, t2), idx)
    fo, ro, co, reco = run_metrics(sc, G_or, (tf[idx], t2_0), idx)
    for k, v in zip(('pk_f_r0', 'pk_r_r0', 'cmd_r0', 'pk_f_sched', 'pk_r_sched', 'cmd_sched', 'pk_f_orc', 'pk_r_orc', 'cmd_orc'),
                    (f0, r0, c0, fs, rs, cs, fo, ro, co)):
        R[k].append(v)
    if s0 == 0:
        for tcode, tname in ((1, 'gen'), (2, 'load'), (3, 'line')):
            hits = np.where(ty[idx] == tcode)[0]
            if len(hits):
                hi = hits[len(hits) // 2]
                rep_trajs[tname] = dict(
                    scen=sc[hi],
                    t=recs['t'],
                    w_r0=rec0['w'][hi], w_sched=recs['w'][hi], w_orc=reco['w'][hi],
                    Pm_r0=rec0['Pm'][hi], Pm_sched=recs['Pm'][hi], Pm_orc=reco['Pm'][hi],
                )

R = {k: np.concatenate(v) for k, v in R.items()}
np.savez(os.path.join(OUT, 'records.npz'), te=te, ty=ty, loc=loc, al=al, tf=tf, tc=tc,
         pred_cls=c, true_cls=true_cls, L=L, reach=reach_mask, **R)

# Plot representative per-fault trajectories
fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
for row_i, tname in enumerate(('gen', 'load', 'line')):
    tr = rep_trajs[tname]
    t = tr['t']
    axw, axp = axes[row_i, 0], axes[row_i, 1]
    axw.plot(t, np.abs(tr['w_r0'] - 1.0).max(1), label='R0', alpha=0.8)
    axw.plot(t, np.abs(tr['w_sched'] - 1.0).max(1), label='Scheduled PID', lw=1.8)
    axw.plot(t, np.abs(tr['w_orc'] - 1.0).max(1), '--', label='Oracle PID', lw=1.3)
    axw.axhline(LIMIT, color='r', ls=':', lw=1.0)
    axw.set_ylabel('max |w-1| [pu]')
    sc_i = tr['scen']
    axw.set_title(f"{tname} (loc={sc_i['loc']}, alpha={sc_i['alpha']:.2f})")
    if row_i == 0:
        axw.legend(fontsize=8)
    for g_i in range(NG):
        axp.plot(t, tr['Pm_sched'][:, g_i], label=f'G{g_i+1}' if row_i == 0 else None)
    axp.set_ylabel('Pm [pu]')
    axp.set_title(f'{tname} Scheduled Pm')
    if row_i == 0:
        axp.legend(fontsize=8)
axes[2, 0].set_xlabel('t [s]')
axes[2, 1].set_xlabel('t [s]')
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'trajs_era2_9bus.png'), dpi=140)
plt.close(fig)

# Load Row A & Row B unified test results for comparison table
rowA = json.load(open(os.path.join(ONESHOT_DIR, 'rowA_unified_s42.json'))) if os.path.exists(os.path.join(ONESHOT_DIR, 'rowA_unified_s42.json')) else None
rowB = json.load(open(os.path.join(ONESHOT_DIR, 'scoring_unified', 'summary.json'))) if os.path.exists(os.path.join(ONESHOT_DIR, 'scoring_unified', 'summary.json')) else None

GROUPS = {'gen': (ty == 1), 'load': (ty == 2), 'line': (ty == 3), 'all': np.ones(len(te), dtype=bool)}
c8 = {}
for gname, m in GROUPS.items():
    mr = m & reach_mask
    pk_s, pk_o, pk_0 = R['pk_r_sched'][m], R['pk_r_orc'][m], R['pk_r_r0'][m]
    in_s = float((pk_s <= LIMIT).mean())
    in_o = float((pk_o <= LIMIT).mean())
    in_0 = float((pk_0 <= LIMIT).mean())
    in_sr = float((R['pk_r_sched'][mr] <= LIMIT).mean()) if mr.any() else None
    in_or = float((R['pk_r_orc'][mr] <= LIMIT).mean()) if mr.any() else None
    med_s, med_o, med_0 = float(np.median(pk_s)), float(np.median(pk_o)), float(np.median(pk_0))
    gap_pct = (med_s / max(1e-12, med_o) - 1.0) * 100.0
    near_lim_s = int(((pk_s >= 0.004) & (pk_s <= 0.005)).sum())
    near_lim_o = int(((pk_o >= 0.004) & (pk_o <= 0.005)).sum())
    c8[gname] = dict(
        n=int(m.sum()),
        n_reach=int(mr.sum()),
        in_env=dict(R0=in_0, scheduled=in_s, oracle=in_o),
        in_env_reach=dict(scheduled=in_sr, oracle=in_or),
        rescue_gap_reach=(abs(in_sr - in_or) if in_sr is not None else 0.0),
        rescue_eq_oracle_reach=(abs(in_sr - in_or) < 1e-9 if in_sr is not None else True),
        rescue_ge_R0=bool(in_s >= in_0 - 1e-9),
        med_peak=dict(R0=med_0, scheduled=med_s, oracle=med_o),
        peak_gap_pct_vs_oracle=float(gap_pct),
        peak_le_10pct_oracle=bool(med_s <= 1.10 * med_o + 1e-7),
        near_limit_004_005=dict(scheduled=near_lim_s, oracle=near_lim_o),
    )

summary = dict(
    L_ms=L * 1000.0,
    config_acc=float((c == true_cls).mean()),
    abstain_count=int((c == 0).sum()),
    c8_audits=c8,
    c8_all_pass=bool(all(
        v['rescue_eq_oracle_reach'] and v['rescue_ge_R0'] and v['peak_le_10pct_oracle']
        for k, v in c8.items() if k != 'all'
    )),
    rowA_ref=rowA,
    rowB_ref=rowB,
)
json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)

lines = [
    f"# 9-Bus Era-2 Unified Comparison & C8 Audits (L = {L*1000:.1f} ms, acc = {summary['config_acc']:.4f})",
    "",
    "| Class | n (reach) | R0 in-env | Sched in-env | Oracle in-env | R0 med pk | Sched med pk | Oracle med pk | Gap vs Oracle | Near-limit [0.004,0.005] | Pass |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
]
for gname, v in c8.items():
    ok = v['rescue_eq_oracle_reach'] and v['rescue_ge_R0'] and v['peak_le_10pct_oracle']
    lines.append(
        f"| {gname} | {v['n']} ({v['n_reach']}) | {v['in_env']['R0']:.4f} | {v['in_env']['scheduled']:.4f} | {v['in_env']['oracle']:.4f} | "
        f"{v['med_peak']['R0']:.6f} | {v['med_peak']['scheduled']:.6f} | {v['med_peak']['oracle']:.6f} | "
        f"{v['peak_gap_pct_vs_oracle']:+.2f}% | {v['near_limit_004_005']['scheduled']}/{v['near_limit_004_005']['oracle']} | {'PASS' if ok else 'FAIL'} |"
    )
open(os.path.join(OUT, 'summary.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print('\n'.join(lines), flush=True)
