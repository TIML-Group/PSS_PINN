"""
build_library9.py -- Stage 2 (S2: rescue-to-oracle) + Stage 3 (S3: peak refinement under hard
no-rescue-regression) for the 18-entry 9-bus library (O-D1, O-D3, O-D5, S6 build order).

Writes:
  library_v29_s2.json   (Stage 2 rescue-max library)
  library_v29.json      (Stage 3 peak-refined library of record)
  reverify_v29_L.json   (mechanical re-verify at L = 0, 28, L_op ms)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from plant_v29 import NG, LIMIT, actuator_hash, PLANT_TAG, TG_DIST  # noqa: E402
from sched_sim9 import make_plant, simulate_sched                    # noqa: E402
from scenarios_v29 import draw_class_grid                            # noqa: E402
from library9 import (                                               # noqa: E402
    NDIM, CMA, R1_NAMES, R2_NAMES, LIB_NAMES, family_r2, r2_members,
    log_to_gains, gains_to_log,
)

ap = argparse.ArgumentParser()
ap.add_argument('--L_op', type=float, default=0.030, help='operating latency [s] for Stage 3 / reverify')
ap.add_argument('--stage', choices=['all', 's3_only'], default='all')
ap.add_argument('--n_cases', type=int, default=32)
ap.add_argument('--pop', type=int, default=10)
ap.add_argument('--gens', type=int, default=12)
ap.add_argument('--n_rand', type=int, default=24)
ap.add_argument('--basins', type=int, default=1)
args = ap.parse_args()

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
p = make_plant(device=dev)
r0_data = json.load(open(os.path.join(HERE, 'baseline_r0_9.json')))
g_r0 = np.asarray(r0_data['gains'], dtype=float)
HASH = actuator_hash(rail=1.0, rate=float('inf'), gen_mode='v13', tg_dist=TG_DIST)

# Pre-generate deterministic non-test grids per R1 class and R2 family
GRIDS = {n: draw_class_grid(n, n_cases=args.n_cases, seed=2026) for n in R1_NAMES}
for r2 in R2_NAMES:
    mems = r2_members(r2)
    per = max(8, args.n_cases // len(mems))
    GRIDS[r2] = [s for m in mems for s in GRIDS[m][:per]]


def eval_entry_multiL(g_cands, sc, g_r1_fn, g_r2_fn, L_list):
    """Evaluate M candidate gain matrices across len(L_list) latencies in ONE simulate_sched call."""
    M = len(g_cands)
    n_sc = len(sc)
    K_L = len(L_list)
    sc_all = []
    G3_list = []
    t1_list = []
    t2_list = []
    tf_arr = np.array([float(s['t_fault']) for s in sc])
    tc_arr = np.array([float(s['t_clear']) for s in sc])
    for m, gc in enumerate(g_cands):
        g1_base = np.broadcast_to(gc, (n_sc, NG, 3)) if g_r1_fn is None else g_r1_fn(gc)
        g2_base = np.broadcast_to(gc, (n_sc, NG, 3)) if g_r2_fn is None else g_r2_fn(gc)
        g0_base = np.broadcast_to(g_r0, (n_sc, NG, 3))
        G3_m = np.stack([g0_base, g1_base, g2_base], axis=1)
        for L in L_list:
            sc_all.extend(sc)
            G3_list.append(G3_m)
            t1 = tf_arr + L
            t2 = np.maximum(tc_arr, t1)
            t1_list.append(t1)
            t2_list.append(t2)
    G3_all = np.concatenate(G3_list, axis=0)
    t_sw = (np.concatenate(t1_list), np.concatenate(t2_list))
    o = simulate_sched(p, sc_all, G3_all, t_sw=t_sw, t_start=0.0)
    shape = (M, K_L, n_sc)
    pk = o['peak_excl'].reshape(shape)
    ts = o['ts'].reshape(shape)
    tv = o['tv'].reshape(shape)
    rail = o['rail_frac_surv'].reshape(shape)
    bump = o['bump'].reshape(shape)
    return pk, ts, tv, rail, bump


def summarize_metrics(pk, ts, tv, rail, bump, L_list, ref_in_env=None, ref_rail=0.0):
    M, K_L, _ = pk.shape
    rail_cap = max(0.05, float(ref_rail) + 0.01)
    out = []
    for m in range(M):
        in_envs = [float((pk[m, li] <= LIMIT).mean()) for li in range(K_L)]
        med_pks = [float(np.median(pk[m, li])) for li in range(K_L)]
        mean_pks = [float(np.mean(pk[m, li])) for li in range(K_L)]
        max_pks = [float(np.max(pk[m, li])) for li in range(K_L)]
        ts_meds = [float(np.median(ts[m, li])) for li in range(K_L)]
        tv_means = [float(np.mean(tv[m, li])) for li in range(K_L)]
        rail_max = float(rail[m].max())
        bump_max = float(bump[m].max())
        worst_in = min(in_envs)
        fails = []
        if bump_max > 0.05:
            fails.append(f'bump={bump_max:.3f}')
        if rail_max > rail_cap:
            fails.append(f'rail={rail_max:.3f}')
        if ref_in_env is not None and worst_in < ref_in_env - 1e-9:
            fails.append(f'in_env={worst_in:.3f}<{ref_in_env:.3f}')
        out.append(dict(
            in_envs=in_envs,
            worst_in_env=worst_in,
            med_pks=med_pks,
            mean_pks=mean_pks,
            max_pks=max_pks,
            ts_meds=ts_meds,
            tv_means=tv_means,
            rail_max=rail_max,
            rail_cap=rail_cap,
            bump_max=bump_max,
            fails=fails,
        ))
    return out


def optimize_entry(name, sc, g_r1_fn, g_r2_fn, L_list, seeds, mode, ref_in_env, ref_rail, seed_rng):
    """mode = 's2' (rescue-max) | 's3' (peak-min with hard no-rescue-regression)."""
    rng = np.random.default_rng(seed_rng)
    cands = list(seeds)
    for _ in range(args.n_rand):
        th = np.zeros(NDIM)
        for j in range(NG):
            th[3 * j + 0] = rng.uniform(np.log(5.0), np.log(1500.0))
            th[3 * j + 1] = rng.uniform(np.log(0.5), np.log(800.0))
            th[3 * j + 2] = rng.uniform(np.log(0.5), np.log(200.0))
        cands.append(log_to_gains(th))

    rail_cap = max(0.05, float(ref_rail) + 0.01)

    def score_batch(gc_list):
        pk, ts, tv, rail, bump = eval_entry_multiL(gc_list, sc, g_r1_fn, g_r2_fn, L_list)
        st = summarize_metrics(pk, ts, tv, rail, bump, L_list, ref_in_env=ref_in_env, ref_rail=ref_rail)
        J = np.zeros(len(gc_list))
        for m, s_ in enumerate(st):
            pen = 50.0 * max(0.0, s_['bump_max'] - 0.05) + 50.0 * max(0.0, s_['rail_max'] - rail_cap)
            if mode == 's2':
                exc = float(np.maximum(0.0, np.log(np.maximum(pk[m], 1e-9) / LIMIT)).mean())
                J[m] = -s_['worst_in_env'] - 0.2 * np.mean(s_['in_envs']) + 0.05 * exc + 0.3 * np.mean(s_['med_pks']) + 1e-4 * np.mean(s_['tv_means']) + pen
            else:
                r_pen = 100.0 * max(0.0, ref_in_env - s_['worst_in_env'])
                pk_obj = np.mean(s_['med_pks']) + 0.5 * np.mean(s_['mean_pks']) + 0.05 * np.mean(s_['max_pks'])
                J[m] = pk_obj + 1e-4 * np.mean(s_['ts_meds']) + 2e-5 * np.mean(s_['tv_means']) + r_pen + pen
        return J, st

    J_scr, _ = [] , []
    for i0 in range(0, len(cands), 32):
        jb, _ = score_batch(cands[i0:i0 + 32])
        J_scr.append(jb)
    J_scr = np.concatenate(J_scr)
    top_idx = np.argsort(J_scr)[:args.basins]

    best_J, best_g, best_st = np.inf, None, None
    for b_id, i0 in enumerate(top_idx):
        es = CMA(NDIM, seed=seed_rng + 100 * b_id, sigma0=0.45, pop=args.pop)
        es.m = gains_to_log(cands[i0])
        for _ in range(args.gens):
            X = es.ask()
            Jb, _ = score_batch([log_to_gains(x) for x in X])
            es.tell(X, Jb)
        gf = log_to_gains(es.best_x)
        Jf, sf = score_batch([gf])
        if float(Jf[0]) < best_J:
            best_J, best_g, best_st = float(Jf[0]), gf, sf[0]
    return best_g, best_st


t0 = time.time()
L_S2 = [0.0, 0.028]
L_S3 = sorted(list({0.0, 0.028, round(args.L_op, 4)}))

if args.stage == 'all':
    entries_s2 = {'R0': dict(gains=g_r0.tolist(), seed_chosen='R0_stage1')}
    # Reference R0 stats per class
    ref_r1 = {}
    for r1 in R1_NAMES:
        pk, ts, tv, rail, bump = eval_entry_multiL([g_r0], GRIDS[r1], None, None, L_S2)
        st0 = summarize_metrics(pk, ts, tv, rail, bump, L_S2)[0]
        ref_r1[r1] = st0

    print('=== Stage 2: R1 rescue-to-oracle ===', flush=True)
    for k_i, r1 in enumerate(R1_NAMES):
        ref = ref_r1[r1]
        if ref['worst_in_env'] >= 1.0 - 1e-9 and not ref['fails']:
            g_use, st_use = g_r0, ref
            tag = ' (R0=1.000)'
        else:
            g_opt, st_opt = optimize_entry(
                r1, GRIDS[r1], None, lambda g: np.broadcast_to(g_r0, (len(GRIDS[r1]), NG, 3)),
                L_S2, [g_r0], 's2', ref['worst_in_env'], ref['rail_max'], 1000 + k_i,
            )
            if st_opt['worst_in_env'] < ref['worst_in_env'] - 1e-9 or st_opt['fails']:
                g_use, st_use = g_r0, ref
            else:
                g_use, st_use = g_opt, st_opt
            tag = ''
        entries_s2[r1] = dict(gains=g_use.tolist(), **st_use, ref_in_env=ref['worst_in_env'], ref_med_pk=ref['med_pks'])
        print(f"  {r1:14s} in_env {ref['worst_in_env']:.3f}->{st_use['worst_in_env']:.3f} med_pk {st_use['med_pks'][0]:.5f} bump={st_use['bump_max']:.4f} fails={st_use['fails']}{tag}", flush=True)

    print('=== Stage 2: R2 rescue-to-oracle ===', flush=True)
    for k_i, r2 in enumerate(R2_NAMES):
        mems = r2_members(r2)
        per = max(8, args.n_cases // len(mems))
        r1_gains_arr = np.concatenate([np.broadcast_to(np.asarray(entries_s2[m]['gains']), (per, NG, 3)) for m in mems], axis=0)
        sc_r2 = GRIDS[r2]
        pk0, ts0, tv0, rl0, bp0 = eval_entry_multiL([g_r0], sc_r2, lambda _g: r1_gains_arr, lambda _g: r1_gains_arr, L_S2)
        st_stay = summarize_metrics(pk0, ts0, tv0, rl0, bp0, L_S2)[0]
        if st_stay['worst_in_env'] >= 1.0 - 1e-9 and not st_stay['fails']:
            g_use, st_use = r1_gains_arr[0], st_stay
            tag = ' (R1=1.000)'
        else:
            g_opt, st_opt = optimize_entry(
                r2, sc_r2, lambda _g: r1_gains_arr, None,
                L_S2, [g_r0, r1_gains_arr[0]], 's2', st_stay['worst_in_env'], st_stay['rail_max'], 2000 + k_i,
            )
            if st_opt['worst_in_env'] < st_stay['worst_in_env'] - 1e-9 or st_opt['fails']:
                g_use, st_use = r1_gains_arr[0], st_stay
            else:
                g_use, st_use = g_opt, st_opt
            tag = ''
        entries_s2[r2] = dict(gains=g_use.tolist(), **st_use, ref_in_env=st_stay['worst_in_env'])
        print(f"  {r2:14s} in_env {st_stay['worst_in_env']:.3f}->{st_use['worst_in_env']:.3f} med_pk {st_use['med_pks'][0]:.5f} bump={st_use['bump_max']:.4f} fails={st_use['fails']}{tag}", flush=True)

    json.dump(dict(plant=PLANT_TAG, actuator_hash=HASH, L_eval=L_S2, entries=entries_s2, runtime_s=time.time() - t0),
              open(os.path.join(HERE, 'library_v29_s2.json'), 'w'), indent=1)
else:
    entries_s2 = json.load(open(os.path.join(HERE, 'library_v29_s2.json')))['entries']

# Stage 3: Peak-deviation optimization under hard no-rescue-regression vs S2
print(f'=== Stage 3: Peak refinement at L = {L_S3} ===', flush=True)
entries_s3 = {'R0': entries_s2['R0']}
for k_i, r1 in enumerate(R1_NAMES):
    g_s2 = np.asarray(entries_s2[r1]['gains'], dtype=float)
    r2_n = family_r2(r1)
    g_r2_s2 = np.asarray(entries_s2[r2_n]['gains'], dtype=float)
    pk_s2, ts_s2, tv_s2, rl_s2, bp_s2 = eval_entry_multiL([g_s2], GRIDS[r1], None, lambda _g: np.broadcast_to(g_r2_s2, (len(GRIDS[r1]), NG, 3)), L_S3)
    st_s2 = summarize_metrics(pk_s2, ts_s2, tv_s2, rl_s2, bp_s2, L_S3)[0]
    g_opt, st_opt = optimize_entry(
        r1, GRIDS[r1], None, lambda _g: np.broadcast_to(g_r2_s2, (len(GRIDS[r1]), NG, 3)),
        L_S3, [g_s2, g_r0], 's3', st_s2['worst_in_env'], st_s2['rail_max'], 3000 + k_i,
    )
    if (not st_opt['fails']) and (st_opt['worst_in_env'] >= st_s2['worst_in_env'] - 1e-9) and (np.mean(st_opt['med_pks']) <= np.mean(st_s2['med_pks']) + 1e-7):
        g_use, st_use = g_opt, st_opt
    else:
        g_use, st_use = g_s2, st_s2
    entries_s3[r1] = dict(gains=g_use.tolist(), **st_use, s2_worst_in_env=st_s2['worst_in_env'], s2_med_pks=st_s2['med_pks'])
    print(f"  {r1:14s} in_env {st_s2['worst_in_env']:.3f}->{st_use['worst_in_env']:.3f} med_pk {np.mean(st_s2['med_pks']):.5f}->{np.mean(st_use['med_pks']):.5f} bump={st_use['bump_max']:.4f} fails={st_use['fails']}", flush=True)

for k_i, r2 in enumerate(R2_NAMES):
    mems = r2_members(r2)
    per = max(8, args.n_cases // len(mems))
    r1_gains_arr = np.concatenate([np.broadcast_to(np.asarray(entries_s3[m]['gains']), (per, NG, 3)) for m in mems], axis=0)
    sc_r2 = GRIDS[r2]
    g_s2 = np.asarray(entries_s2[r2]['gains'], dtype=float)
    pk_s2, ts_s2, tv_s2, rl_s2, bp_s2 = eval_entry_multiL([g_s2], sc_r2, lambda _g: r1_gains_arr, None, L_S3)
    st_s2 = summarize_metrics(pk_s2, ts_s2, tv_s2, rl_s2, bp_s2, L_S3)[0]
    g_opt, st_opt = optimize_entry(
        r2, sc_r2, lambda _g: r1_gains_arr, None,
        L_S3, [g_s2, r1_gains_arr[0], g_r0], 's3', st_s2['worst_in_env'], st_s2['rail_max'], 4000 + k_i,
    )
    if (not st_opt['fails']) and (st_opt['worst_in_env'] >= st_s2['worst_in_env'] - 1e-9) and (np.mean(st_opt['med_pks']) <= np.mean(st_s2['med_pks']) + 1e-7):
        g_use, st_use = g_opt, st_opt
    else:
        g_use, st_use = g_s2, st_s2
    entries_s3[r2] = dict(gains=g_use.tolist(), **st_use, s2_worst_in_env=st_s2['worst_in_env'], s2_med_pks=st_s2['med_pks'])
    print(f"  {r2:14s} in_env {st_s2['worst_in_env']:.3f}->{st_use['worst_in_env']:.3f} med_pk {np.mean(st_s2['med_pks']):.5f}->{np.mean(st_use['med_pks']):.5f} bump={st_use['bump_max']:.4f} fails={st_use['fails']}", flush=True)

json.dump(dict(plant=PLANT_TAG, actuator_hash=HASH, L_eval=L_S3, entries=entries_s3, runtime_s=time.time() - t0),
          open(os.path.join(HERE, 'library_v29.json'), 'w'), indent=1)

# Canonical mechanical re-verify from written library_v29.json
LIB = json.load(open(os.path.join(HERE, 'library_v29.json')))['entries']
rev = {'L_eval': L_S3, 'entries': {}, 'n_fail': 0}
for name in R1_NAMES + R2_NAMES:
    g_e = np.asarray(LIB[name]['gains'], dtype=float)
    if name in R1_NAMES:
        g_r2 = np.asarray(LIB[family_r2(name)]['gains'], dtype=float)
        pk, ts, tv, rl, bp = eval_entry_multiL([g_e], GRIDS[name], None, lambda _g: np.broadcast_to(g_r2, (len(GRIDS[name]), NG, 3)), L_S3)
    else:
        mems = r2_members(name)
        per = max(8, args.n_cases // len(mems))
        r1_arr = np.concatenate([np.broadcast_to(np.asarray(LIB[m]['gains']), (per, NG, 3)) for m in mems], axis=0)
        pk, ts, tv, rl, bp = eval_entry_multiL([g_e], GRIDS[name], lambda _g: r1_arr, None, L_S3)
    st_r = summarize_metrics(pk, ts, tv, rl, bp, L_S3)[0]
    rev['entries'][name] = st_r
    if st_r['fails']:
        rev['n_fail'] += 1
json.dump(rev, open(os.path.join(HERE, 'reverify_v29_L.json'), 'w'), indent=1)
print(f"DONE library_v29.json & reverify_v29_L.json: failing {rev['n_fail']}/{len(R1_NAMES) + len(R2_NAMES)} at L={L_S3} ({time.time() - t0:.1f}s)")
