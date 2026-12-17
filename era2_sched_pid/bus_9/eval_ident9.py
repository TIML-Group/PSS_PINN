"""
eval_ident9.py -- 9-bus Era-2 V-CLS evaluation on data_v29 split==3 (1,000 test scenarios).
Records 9-bus trunk-A parameter count alongside 30-bus trunk-A reference (120,512 params) per C6.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ident_model9 import IdentNet9, featurize  # noqa: E402
from sched_sim9 import make_plant, simulate_sched  # noqa: E402
from plant_v29 import LIMIT, NG  # noqa: E402
from library9 import family_r2  # noqa: E402

REF_30BUS_TRUNK_A_PARAMS = 120512

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt_dir', default=os.path.join(HERE, 'ident_ckpt9'))
ap.add_argument('--out', default=os.path.join(HERE, 'ident_eval9'))
ap.add_argument('--lib', default=os.path.join(HERE, 'library_v29.json'))
ap.add_argument('--glob', default='*.pt')
ap.add_argument('--q12', default=os.path.join(HERE, 'unreachability_q12_9.json'))
args = ap.parse_args()

md = np.load(os.path.join(HERE, 'data_v29', 'meta.npz'))
WON = np.load(os.path.join(HERE, 'data_v29', 'ident_windows.npz'))['on']
LIB = json.load(open(args.lib))['entries']
names = list(md['lib_names'])
CFG = [n for n in names if n.startswith('R1')]
G = {n: np.array(LIB[n]['gains'], dtype=float) for n in names}
g_r0 = G['R0']
allg = np.stack([G[n] for n in names])
GLO, GHI = allg.min(0), allg.max(0)

te = np.where(md['split'] == 3)[0]
reach_mask = np.ones(len(te), dtype=bool)
if args.q12 and os.path.exists(args.q12):
    q12 = json.load(open(args.q12))
    q12_te = np.array([c['te'] for c in q12['cases']])
    assert np.array_equal(q12_te, te), 'Q12 te mismatch with split==3'
    reach_mask = np.array([c['cert_type'] == 'reachable' for c in q12['cases']], dtype=bool)

ty, loc, al = md['y_type'][te], md['meta_loc'][te], md['meta_alpha'][te]
tf, tc = md['y_t_fault'][te], md['meta_t_clear'][te]
true_cls = np.array([CFG.index(names[i]) + 1 for i in md['lib_R1'][te]])
true_r2 = md['lib_R2'][te]
GROUPS = {
    'gen runback': (ty == 1),
    'load': (ty == 2),
    'line': (ty == 3),
}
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
gen_pk, orc_pk = md['gen_peak_excl'][te], md['orc_peak_excl'][te]
p = make_plant()


def predict(ck):
    net = IdentNet9(ck['variant'], ck['profile'], ck.get('trunk', 'A')).cuda()
    net.load_state_dict(ck['state'])
    net.eval()
    x = torch.as_tensor((featurize(WON[te]) - ck['feat_mu']) / ck['feat_sd'], dtype=torch.float32, device='cuda')
    with torch.no_grad():
        o = net(x)
    L = round(float(net.L().detach()) * 1000) / 1000
    if ck['variant'] == 'cls':
        c = o['logits'].argmax(1).cpu().numpy()
        a = o['alpha'].cpu().numpy()
        g1 = np.stack([G[CFG[k - 1]] if k > 0 else g_r0 for k in c])
        g2 = np.stack([G[family_r2(CFG[k - 1])] if k > 0 else g_r0 for k in c])
        return dict(L=L, cls=c, alpha=a, g1=g1, g2=g2)
    lg = o['logg'].cpu().numpy()
    g1 = np.clip(np.exp(lg[:, :3 * NG]).reshape(-1, NG, 3), GLO, GHI)
    g2 = np.clip(np.exp(lg[:, 3 * NG:]).reshape(-1, NG, 3), GLO, GHI)
    return dict(L=L, g1=g1, g2=g2)


tc_safe = np.where(ty == 1, np.inf, tc)


def run(g1, g2, L):
    t1 = tf + L
    t2 = np.where(ty == 1, np.inf, np.maximum(tc_safe, t1))
    G3 = np.stack([np.broadcast_to(g_r0, g1.shape), g1, g2], 1)
    return simulate_sched(p, S, G3, t_sw=(t1, t2))


true_g1 = np.stack([G[names[i]] for i in md['lib_R1'][te]])
true_g2 = np.stack([G[names[i]] if i >= 0 else g_r0 for i in true_r2])
orc_pk = run(true_g1, true_g2, 0.0)['peak_excl']

res, delayed_cache = {}, {}
for f in sorted(glob.glob(os.path.join(args.ckpt_dir, args.glob))):
    ck = torch.load(f, map_location='cpu', weights_only=False)
    tag = f"{ck['variant']}_{ck['profile']}" + ('' if ck.get('trunk', 'base') == 'base' else '_' + ck['trunk'])
    pr = predict(ck)
    o = run(pr['g1'], pr['g2'], pr['L'])
    if pr['L'] not in delayed_cache:
        delayed_cache[pr['L']] = run(true_g1, true_g2, pr['L'])
    od = delayed_cache[pr['L']]
    pk, pkd = o['peak_excl'], od['peak_excl']
    n_params = sum(q.numel() for q in IdentNet9(ck['variant'], ck['profile'], ck.get('trunk', 'A')).parameters())
    row = dict(
        trunk=ck.get('trunk', 'A'),
        params=n_params,
        ref_30bus_trunkA_params=REF_30BUS_TRUNK_A_PARAMS,
        params_ratio_vs_30bus_trunkA=round(n_params / REF_30BUS_TRUNK_A_PARAMS, 4),
        L_ms=pr['L'] * 1000,
        val=float(ck['val']),
        epoch=int(ck['epoch']),
        groups={},
    )
    if ck['variant'] == 'cls':
        ok = pr['cls'] == true_cls
        row['config_acc'] = float(ok.mean())
        am = ((ty == 2) | (ty == 1))
        row['alpha_mae'] = float(np.abs(pr['alpha'][am] - al[am]).mean())
        lm = GROUPS['line']
        wrong = lm & ~ok
        row['line_errors'] = [
            dict(true=CFG[true_cls[i] - 1], pred=(CFG[pr['cls'][i] - 1] if pr['cls'][i] else 'abstain'))
            for i in np.where(wrong)[0]
        ]
        row['abstained'] = int((pr['cls'] == 0).sum())
    else:
        lg_err = np.abs(np.log(pr['g1']) - np.log(true_g1)).mean((1, 2))
        ok = lg_err < 0.05
        row['loggain_mae_R1'] = float(lg_err.mean())
        row['within5pct'] = float(ok.mean())

    for gname, m in GROUPS.items():
        mis = m & ~ok
        mr = m & reach_mask
        has_reach = bool(mr.any())
        row['groups'][gname] = dict(
            n=int(m.sum()),
            n_reachable=int(mr.sum()),
            in_env=dict(
                generalist=float((gen_pk[m] <= LIMIT).mean()),
                scheduled=float((pk[m] <= LIMIT).mean()),
                oracle=float((orc_pk[m] <= LIMIT).mean()),
                delayed_oracle=float((pkd[m] <= LIMIT).mean()),
            ),
            in_env_reachable=(
                dict(
                    generalist=float((gen_pk[mr] <= LIMIT).mean()),
                    scheduled=float((pk[mr] <= LIMIT).mean()),
                    oracle=float((orc_pk[mr] <= LIMIT).mean()),
                    delayed_oracle=float((pkd[mr] <= LIMIT).mean()),
                )
                if has_reach else None
            ),
            median_peak=dict(
                generalist=float(np.median(gen_pk[m])),
                scheduled=float(np.median(pk[m])),
                oracle=float(np.median(orc_pk[m])),
                delayed_oracle=float(np.median(pkd[m])),
            ),
            median_peak_reachable=(
                dict(
                    generalist=float(np.median(gen_pk[mr])),
                    scheduled=float(np.median(pk[mr])),
                    oracle=float(np.median(orc_pk[mr])),
                    delayed_oracle=float(np.median(pkd[mr])),
                )
                if has_reach else None
            ),
            headline_distance=float(np.median(gen_pk[m]) - np.median(pk[m])),
            headline_distance_rel=float(1 - np.median(pk[m]) / max(1e-12, np.median(gen_pk[m]))),
            n_worse_than_generalist=int((pk[m] > gen_pk[m] * (1 + 1e-3) + 1e-7).sum()),
            switching_delay_cost=float(np.median(pkd[m]) - np.median(orc_pk[m])),
            misidentified=int(mis.sum()),
            wrong_schedule_cost_median=(float(np.median(pk[mis] - pkd[mis])) if mis.any() else 0.0),
            wrong_schedule_cost_max=(float((pk[mis] - pkd[mis]).max()) if mis.any() else 0.0),
            tv_median=float(np.median(o['tv'][m])),
            rail_surv_max=float(o['rail_frac_surv'][m].max()),
            bump_max=float(o['bump'][m].max()),
            bump_r1_max=float(o['bump_r1'][m].max()),
            bump_r2_max=float(o['bump_r2'][m].max()),
            bump_frac_gt005=float((o['bump'][m] > 0.05).mean()),
            delayed_oracle_bump_max=float(od['bump'][m].max()),
        )
        gr = row['groups'][gname]
        if has_reach:
            mpr, ier = gr['median_peak_reachable'], gr['in_env_reachable']
            gr['bar1_not_worse'] = bool(mpr['scheduled'] <= mpr['generalist'] * (1 + 1e-6) and ier['scheduled'] >= ier['generalist'])
            gr['bar2_sched_eq_oracle'] = bool(abs(ier['scheduled'] - ier['oracle']) < 1e-9)
            gr['bar2_sched_eq_delayed_oracle'] = bool(ier['scheduled'] >= ier['delayed_oracle'] - 1e-9)
            gr['bar3_within10pct_oracle'] = bool(mpr['scheduled'] <= 1.10 * mpr['oracle'] + 1e-7)
        else:
            gr['bar1_not_worse'] = True
            gr['bar2_sched_eq_oracle'] = True
            gr['bar2_sched_eq_delayed_oracle'] = True
            gr['bar3_within10pct_oracle'] = True
    row['bar2_reach_sched_eq_oracle'] = bool(all(g['bar2_sched_eq_oracle'] for g in row['groups'].values()))
    row['bar2_reach_sched_eq_delayed_oracle'] = bool(all(g['bar2_sched_eq_delayed_oracle'] for g in row['groups'].values()))
    row['all_bars'] = bool(
        all(g['bar1_not_worse'] and g['bar2_sched_eq_oracle'] and g['bar3_within10pct_oracle'] for g in row['groups'].values())
    )
    res[tag] = row
    print(
        tag,
        f"params={n_params} ({row['params_ratio_vs_30bus_trunkA']:.3f}x 30bus-A)",
        f"L {row['L_ms']:.0f} ms",
        f"acc {row.get('config_acc', row.get('within5pct')):.4f}",
        'bars', row['all_bars'],
        ' | ',
        ' '.join(
            f"{g}: {v['median_peak']['scheduled']:.5f}({v['median_peak']['oracle']:.5f}) env {v['in_env']['scheduled']:.2f}"
            for g, v in row['groups'].items()
        ),
        flush=True,
    )

json.dump(res, open(args.out + '.json', 'w'), indent=1)

lines = [
    '| Model | Params | L [ms] | ID acc | all bars | ' + ' | '.join(f'{g}: sched / oracle / gen median peak, in-env' for g in GROUPS) + ' |',
    '|---' * (5 + len(GROUPS)) + '|',
]
for tag, r in res.items():
    acc = r.get('config_acc', r.get('within5pct'))
    lines.append(
        f"| {tag} | {r['params']} ({r['params_ratio_vs_30bus_trunkA']:.3f}x) | {r['L_ms']:.0f} | {acc:.4f} | {'yes' if r['all_bars'] else 'no'} | "
        + ' | '.join(
            f"{v['median_peak']['scheduled']:.5f} / {v['median_peak']['oracle']:.5f} / {v['median_peak']['generalist']:.5f}, {v['in_env']['scheduled']:.2f}"
            for v in r['groups'].values()
        )
        + ' |'
    )
open(args.out + '.md', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
