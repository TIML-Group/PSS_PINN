"""
tune_stage1_r0.py -- Stage 1 (S1) of 9-bus build order: tune generalist PID R0 to MAXIMIZE
rescue rate across classes (gen, load, line) on a deterministic non-test draw (450 scenarios).
Global 384-candidate LHS screen + 4-basin 9-dim CMA-ES. Writes baseline_r0_9.json.
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from plant_v29 import NG, LIMIT, actuator_hash, PLANT_TAG, TG_DIST  # noqa: E402
from sched_sim9 import make_plant, simulate_sched, const_G3          # noqa: E402
from scenarios_v29 import draw_balanced                              # noqa: E402
from library9 import NDIM, CMA, log_to_gains, gains_to_log           # noqa: E402

TUNE_N_PER_CLASS = 60
TUNE_SEED = 109
POP = 16
GENS = 30

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
p = make_plant(device=dev)
sc = draw_balanced(TUNE_N_PER_CLASS, TUNE_SEED)
n_sc = len(sc)
ty = np.array([0 if s['type'] == 'gen' else (1 if s['type'] == 'load' else 2) for s in sc])


def eval_batch(g_list):
    """g_list: (M, 3, 3) -> J (M,), stats list."""
    M = len(g_list)
    sc_all = sc * M
    G_all = np.concatenate([const_G3(n_sc, g) for g in g_list], axis=0)
    o = simulate_sched(p, sc_all, G_all, delay=0.0, t_start=0.0)
    pk = o['peak_excl'].reshape(M, n_sc)
    tv = o['tv'].reshape(M, n_sc)
    rail = o['rail_frac_surv'].reshape(M, n_sc)
    J = np.zeros(M)
    stats = []
    for m in range(M):
        rates = [float((pk[m, ty == c] <= LIMIT).mean()) for c in range(3)]
        overall = float((pk[m] <= LIMIT).mean())
        worst = min(rates)
        exc = float(np.maximum(0.0, np.log(np.maximum(pk[m], 1e-9) / LIMIT)).mean())
        med_pk = float(np.median(pk[m]))
        r_max = float(rail[m].max())
        tv_m = float(tv[m].mean())
        # Rescue-max lexicographic: worst class + overall + smooth excess + small med peak / tv
        J[m] = -overall - 0.5 * worst + 0.05 * exc + 0.2 * med_pk + 1e-4 * tv_m + 5.0 * max(0.0, r_max - 0.05)
        stats.append(dict(overall=overall, rates=rates, med_pk=med_pk, rail_max=r_max, tv_mean=tv_m))
    return J, stats


t0 = time.time()
rng = np.random.default_rng(2026)
# Global 384-candidate LHS across [Kp in 5..1200, Ki in 1..600, Kd in 0..150]^3 + hand seeds
cands = []
for _ in range(384):
    th = np.zeros(NDIM)
    for j in range(NG):
        th[3 * j + 0] = rng.uniform(np.log(5.0), np.log(1200.0))
        th[3 * j + 1] = rng.uniform(np.log(1.0), np.log(600.0))
        th[3 * j + 2] = rng.uniform(np.log(0.5), np.log(150.0))
    cands.append(log_to_gains(th))
for kp, ki, kd in [(200, 20, 10), (400, 50, 20), (600, 100, 30), (300, 300, 10)]:
    cands.append(np.tile([kp, ki, kd], (NG, 1)).astype(float))

# Evaluate LHS in chunks of 16
J_lhs, st_lhs = [], []
for i0 in range(0, len(cands), 16):
    jb, sb = eval_batch(cands[i0:i0 + 16])
    J_lhs.append(jb); st_lhs.extend(sb)
J_lhs = np.concatenate(J_lhs)
top_idx = np.argsort(J_lhs)[:4]
print(f'LHS 388 cands done ({time.time() - t0:.1f}s); top J = {[round(float(J_lhs[i]), 4) for i in top_idx]}', flush=True)

# 4-basin CMA-ES polish
best_J, best_g, best_st = np.inf, None, None
basins = []
for b_id, idx0 in enumerate(top_idx):
    g0 = cands[idx0]
    th0 = gains_to_log(g0)
    es = CMA(NDIM, seed=5000 + b_id, sigma0=0.45, pop=POP)
    es.m = th0.copy()
    for gen in range(GENS):
        X = es.ask()
        g_pop = [log_to_gains(x) for x in X]
        Jb, sb = eval_batch(g_pop)
        es.tell(X, Jb)
        if gen % 10 == 0 or gen == GENS - 1:
            ib = int(np.argmin(Jb))
            print(f'  basin {b_id} gen {gen:2d}/{GENS}  best_J={es.best_f:.5f}  cur={Jb[ib]:.5f}  rates={[round(r, 3) for r in sb[ib]["rates"]]}  [{time.time() - t0:.0f}s]', flush=True)
    gf = log_to_gains(es.best_x)
    Jf, sf = eval_batch([gf])
    basins.append(dict(basin=b_id, J=float(Jf[0]), gains=gf.tolist(), stats=sf[0]))
    if float(Jf[0]) < best_J:
        best_J, best_g, best_st = float(Jf[0]), gf, sf[0]

out = dict(
    plant=PLANT_TAG,
    actuator_hash=actuator_hash(rail=1.0, rate=float('inf'), gen_mode='v13', tg_dist=TG_DIST),
    tune_n_per_class=TUNE_N_PER_CLASS,
    tune_seed=TUNE_SEED,
    gains=best_g.tolist(),
    J=best_J,
    stats=best_st,
    basins=basins,
    runtime_s=time.time() - t0,
)
out_path = os.path.join(HERE, 'baseline_r0_9.json')
json.dump(out, open(out_path, 'w'), indent=1)
print('R0 saved:', out_path, 'overall:', best_st['overall'], 'rates:', best_st['rates'], 'med_pk:', best_st['med_pk'])
