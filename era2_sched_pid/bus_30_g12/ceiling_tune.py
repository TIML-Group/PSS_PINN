"""
ceiling_tune.py -- Q7 rev 2: tune the generalist baseline to its no-schedule ceiling.

ONE constant gain set (NG x 3), no schedule. Parameters: theta = log-multipliers on the
pure pole-placement generalist (seeds_v2.json 'generalist'); theta0 = 0.
Deterministic protocol, as for the anchor tuner: CMA-ES (tune_anchors.CMA), fixed seed,
sigma0, population, generation budget, no early stopping.

Objective (minimise), judged over the whole run:
    J = -min_c rate_c                          worst-class in-envelope rate (gen/load/line)
        + EXC_W * mean_c mean_s max(0, log(peak_s / LIMIT))     smooth tie-break on failures
        + EFF_W * mean_s TV_s                  tiny actuator-activity tie-break
The tie-break weights are small enough that a single extra rescue in the worst class
(1/n_c >= 1/200) always outweighs them.

Tuning sample: its own era-1-mix draw, class-balanced (TUNE_N per class, seed TUNE_SEED),
disjoint from the 1,200-scenario acceptance sample (seed 7), where the result is measured.
Writes baseline_ceiling.json.

Round 'v13x' (wiki S15 / spec v2.0): v1.3 gen semantics (runback alpha<1, own PID active),
rail 1.0, no rate limit, EXCLUDED scoring (faulted machine's speed dropped from t_fault on).
Tuning sample has only partial losses (alpha ~ U[0.1,1.0], asserted < 1); alpha = 1
disconnections are held pending the reconnection ruling. Writes baseline_ceiling_v13x.json.
"""
import json
import sys
import time

import numpy as np
import torch

from plant_v2 import PlantV2, const_gains, NG, LIMIT, actuator_hash, PLANT_TAG
from library import ACTI, NA, NDIM, seed_log_base, theta_to_gains
from scenarios_v2 import draw
from tune_anchors import CMA

TUNE_SEED, TUNE_N = 101, 200          # per class (disjoint from seed 7 and data_v2 seed 42)
SEED, SIGMA0, POP, GENS = 20261122, 0.6, 16, 40
N_LHS, N_BASINS, SCREEN_CHUNK = 384, 4, 64
EXC_W, PK_W, EFF_W, MEAN_W = 1e-3, 1e-4, 1e-4, 0.50
TYPES = ['gen', 'load', 'line']

# Reference anchors included in global screen (all strictly G1/G2 only, G3-G6 == 0)
LHS_LO = np.array([0.5, 0.05, 0.01])       # Kp, Ki, Kd lower bounds for log-uniform LHS
LHS_HI = np.array([3000.0, 2000.0, 400.0]) # Kp, Ki, Kd upper bounds for log-uniform LHS


def lhs_candidates(n, seed):
    """Deterministic log-uniform Latin Hypercube over active 6-dim G1/G2 gains (plus exact-0 Kd slice)."""
    rng = np.random.default_rng(seed)
    lo = np.tile(np.log(LHS_LO), NA)
    hi = np.tile(np.log(LHS_HI), NA)
    U = np.empty((n, NDIM), dtype=float)
    for d in range(NDIM):
        perm = rng.permutation(n)
        U[:, d] = (perm + rng.uniform(0.0, 1.0, n)) / n
    vals = np.exp(lo + U * (hi - lo))
    # Set 10% of Kd entries to exact 0.0 so the screen explicitly covers Kd=0 too
    for col in (2, 5):
        zmask = rng.random(n) < 0.10
        vals[zmask, col] = 0.0
    out = np.zeros((n, NG, 3), dtype=float)
    out[:, ACTI, :] = vals.reshape(n, NA, 3)
    return out


def select_distinct_basins(cands, J, k, min_dist=1.2):
    """Pick k low-J candidates separated in log-gain space so multi-start covers distinct basins."""
    order = np.argsort(J)
    logc = np.log(np.maximum(cands[:, ACTI, :].reshape(len(cands), NDIM), 1e-2))
    picked = [int(order[0])]
    for idx in order[1:]:
        if len(picked) >= k:
            break
        dmin = min(float(np.linalg.norm(logc[idx] - logc[p])) for p in picked)
        if dmin >= min_dist:
            picked.append(int(idx))
    # Fill if threshold was too strict
    for idx in order:
        if len(picked) >= k:
            break
        if int(idx) not in picked:
            picked.append(int(idx))
    return picked


def sample(p):
    out = []
    for i, t in enumerate(TYPES):
        oh = [0.0, 0.0, 0.0]; oh[i] = 1.0
        out += draw(p, TUNE_N, TUNE_SEED + i, type_p=oh)
    return out


def main():
    rnd = sys.argv[1] if len(sys.argv) > 1 else 'rate2.5'      # 'A' no rail | 'B' rail 1.0 | 'v13x' | 'rate2.5' (S7, superseded)
    kw = {'A': dict(rail=float('inf'), rate=float('inf')), 'B': dict(rail=1.0, rate=float('inf')),
          'v13x': dict(rail=1.0, rate=float('inf'), gen_mode='v13')}.get(rnd, {})
    p = PlantV2(**kw)
    pk_key = 'peak_excl' if rnd == 'v13x' else 'peak'
    g0 = np.array(json.load(open('seeds_v2.json'))['generalist'])
    S = sample(p); n = len(S)
    assert all(s['alpha'] < 1.0 for s in S if s['type'] == 'gen')
    ty = np.array([s['type'] for s in S])
    bt_one = p.batch(S)
    cache_bt = {}

    def get_bt(m):
        if m not in cache_bt:
            cache_bt[m] = {k: (torch.cat([v] * m) if torch.is_tensor(v) else v) for k, v in bt_one.items()} | {'B': n * m}
        return cache_bt[m]

    def score_gains(Gs):
        m = len(Gs)
        G = torch.cat([const_gains(n, p.n_lbl, g, p.device, p.dtype) for g in Gs])
        o = p.simulate(get_bt(m), G)
        pk = o[pk_key].cpu().numpy().reshape(m, n)
        tv = o['tv'].cpu().numpy().reshape(m, n)
        rates = np.stack([(pk[:, ty == t] <= LIMIT).mean(1) for t in TYPES], 1)
        exc = np.stack([np.maximum(0, np.log(np.maximum(pk[:, ty == t], 1e-12) / LIMIT)).mean(1) for t in TYPES], 1).mean(1)
        med = np.median(pk, axis=1) / LIMIT
        J = -rates.min(1) - MEAN_W * rates.mean(1) + EXC_W * exc + PK_W * med + EFF_W * tv.mean(1)
        return J, rates, pk

    t0 = time.time()
    J0, r0, pk0 = score_gains([g0])
    print(f'start (pole placement): rates gen/load/line {r0[0].round(3)}  med_pk {np.median(pk0[0]):.5f}  J {J0[0]:.4f}  (NDIM={NDIM}, ACTI={ACTI})', flush=True)

    # ---- Phase A: broad 6-dim global LHS screen + structured reference seeds ----
    lhs = lhs_candidates(N_LHS, SEED + 777)
    extra = [g0]
    g_old = np.zeros((NG, 3)); g_old[0] = [601.9, 549.56, 0.0]; g_old[1] = [783.24, 23.32, 87.18]
    extra.append(g_old)
    g_soft = np.zeros((NG, 3)); g_soft[0] = [50.0, 20.0, 5.0]; g_soft[1] = [50.0, 10.0, 5.0]
    extra.append(g_soft)
    g_stiff = np.zeros((NG, 3)); g_stiff[0] = [2000.0, 700.0, 45.0]; g_stiff[1] = [500.0, 10.0, 100.0]
    extra.append(g_stiff)
    # Include existing baseline_ceiling_v13x.json gains if valid G1/G2
    try:
        prev = np.array(json.load(open('baseline_ceiling_v13x.json'))['gains'], dtype=float)
        if prev.shape == (NG, 3) and np.all(prev[2:] == 0):
            extra.append(prev)
    except Exception:
        pass
    cands = np.concatenate([np.stack(extra), lhs], axis=0)
    J_scr, R_scr, med_scr = [], [], []
    for i0 in range(0, len(cands), SCREEN_CHUNK):
        chunk = cands[i0:i0 + SCREEN_CHUNK]
        jc, rc, pkc = score_gains(chunk)
        J_scr.append(jc); R_scr.append(rc); med_scr.append(np.median(pkc, axis=1))
    J_scr = np.concatenate(J_scr); R_scr = np.concatenate(R_scr); med_scr = np.concatenate(med_scr)
    basins = select_distinct_basins(cands, J_scr, N_BASINS, min_dist=1.5)
    print(f'global screen ({len(cands)} cands, {time.time() - t0:.0f}s): top-{N_BASINS} distinct basins:', flush=True)
    for bi, idx in enumerate(basins):
        print(f'  basin {bi} (cand #{idx:3d}): rates {R_scr[idx].round(3)}  med_pk {med_scr[idx]:.5f}  J {J_scr[idx]:.4f}  g12={np.round(cands[idx, ACTI], 1).tolist()}', flush=True)

    # ---- Phase B: stacked multi-start 6-dim CMA-ES across all N_BASINS in parallel ----
    log_bases = [seed_log_base(cands[idx]) for idx in basins]
    es_list = [CMA(NDIM, SEED + 100 * bi, sigma0=SIGMA0, pop=POP) for bi in range(N_BASINS)]
    best_b = [dict(J=float(J_scr[idx]), g=cands[idx].copy(), th=np.zeros(NDIM),
                   rates=R_scr[idx].copy(), med_pk=float(med_scr[idx])) for idx in basins]
    hist = []
    for gen in range(GENS):
        X_list = [es.ask() for es in es_list]
        Gs = [theta_to_gains(log_bases[bi], X_list[bi][m]) for bi in range(N_BASINS) for m in range(POP)]
        J_all, R_all, pk_all = score_gains(Gs)
        J_all = J_all.reshape(N_BASINS, POP)
        R_all = R_all.reshape(N_BASINS, POP, len(TYPES))
        pk_all = pk_all.reshape(N_BASINS, POP, n)
        for bi in range(N_BASINS):
            es_list[bi].tell(X_list[bi], J_all[bi])
            k = int(np.argmin(J_all[bi]))
            if J_all[bi, k] < best_b[bi]['J']:
                best_b[bi] = dict(J=float(J_all[bi, k]),
                                  g=theta_to_gains(log_bases[bi], X_list[bi][k]),
                                  th=X_list[bi][k].copy(),
                                  rates=R_all[bi, k].copy(),
                                  med_pk=float(np.median(pk_all[bi, k])))
        winner = min(range(N_BASINS), key=lambda bi: best_b[bi]['J'])
        hist.append(dict(gen=gen, winner=winner, best_J=best_b[winner]['J'],
                         basin_best_J=[b['J'] for b in best_b],
                         winner_rates=best_b[winner]['rates'].tolist()))
        if gen % 5 == 0 or gen == GENS - 1:
            bsum = ' | '.join(f'B{bi}:{best_b[bi]["J"]:.4f}({best_b[bi]["rates"].round(3).tolist()})' for bi in range(N_BASINS))
            print(f'gen {gen:3d}  {bsum}  ({time.time() - t0:.0f} s)', flush=True)

    winner = min(range(N_BASINS), key=lambda bi: best_b[bi]['J'])
    g1 = best_b[winner]['g']
    J1, r1, pk1 = score_gains([g1])
    basin_reports = [dict(basin=bi, screen_idx=int(basins[bi]),
                          start_rates=dict(zip(TYPES, R_scr[basins[bi]].tolist())),
                          start_J=float(J_scr[basins[bi]]),
                          end_rates=dict(zip(TYPES, best_b[bi]['rates'].tolist())),
                          end_J=float(best_b[bi]['J']),
                          end_med_pk=float(best_b[bi]['med_pk']),
                          gains=best_b[bi]['g'].tolist()) for bi in range(N_BASINS)]
    res = dict(plant=PLANT_TAG, round=rnd, rail=p.rail, rate=p.rate, gen_mode=p.gen_mode, scoring=pk_key,
               actuator_hash=actuator_hash(p.rail, p.rate, p.gen_mode),
               protocol=dict(tune_seed=TUNE_SEED, tune_n_per_class=TUNE_N, cma_seed=SEED, sigma0=SIGMA0,
                             pop=POP, gens=GENS, n_lhs=N_LHS, n_basins=N_BASINS,
                             exc_w=EXC_W, pk_w=PK_W, eff_w=EFF_W, mean_w=MEAN_W,
                             active_idx=ACTI, active_dim=NDIM,
                             init='global 6-dim LHS screen + 4-basin stacked CMA-ES'),
               winner_basin=int(winner),
               gains=g1.tolist(), theta=best_b[winner]['th'].tolist(),
               tune_rates_start=dict(zip(TYPES, r0[0].tolist())),
               tune_rates_end=dict(zip(TYPES, r1[0].tolist())),
               tune_med_pk_end=float(np.median(pk1[0])),
               basins=basin_reports,
               history=hist)
    json.dump(res, open('baseline_ceiling.json' if rnd == 'rate2.5' else f'baseline_ceiling_{rnd}.json', 'w'), indent=1)
    if rnd in ('A', 'B', 'v13x'):
        import scipy.io as sio
        sio.savemat(f'ceiling_{rnd}.mat', dict(G=g1))
    print('final tune-sample rates', dict(zip(TYPES, r1[0].round(3))))
    print('gains\n', np.round(g1, 2))


if __name__ == '__main__':
    main()
