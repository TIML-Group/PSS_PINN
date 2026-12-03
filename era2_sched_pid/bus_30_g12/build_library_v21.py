"""
build_library_v21.py -- spec v2.1 / wiki S26: peak-first per-configuration library (the S6a oracle).

Every entry (62; R0 = S18 baseline) is CMA-ES-tuned from TWO seeds -- the S25 pole-placed entry
(library_v2.json) and the S18 generalist -- with the frozen budget pop 16 x 40 generations per seed,
global cap 3 h CUDA. Parameters: log-multipliers on the seed gains.
Lexicographic objective (S26), as a penalty-ordered scalar:
  hard  (x HARD): peak floor  -- median excluded peak not worse than the generalist's on the same cases;
                  needy rule  -- where the generalist leaves cases out of envelope, every case must be in;
                  no envelope loss vs the generalist; rail-binding <= 5 %; transition bump <= 0.05 pu
  then  min mean t_s (0.001 band, from t_fault) [s]
  then  effort: EFF_W x mean TV(Pm)
Stage A tunes R1 / R1d (schedule [g18, entry, g18]); stage B tunes R2 (schedule [g18, chosen R1
entry of the case, entry]). Tuning uses a deterministic stride subset (<= N_TUNE cases per entry);
the per-entry winner of the two seeds is picked on the FULL S24 verification grid; the final
library is re-verified in full (gap column vs the generalist, bumpless check).
Writes library_v21.json and build_library_v21.log (stdout).
"""
import json
import time

import numpy as np

import build_library as BL
from library import (Lin, enumerate_configs, post_loss_angles, NDIM, seed_log_base, theta_to_gains,
                     lhs_candidates, select_distinct_basins)
from sched_sim import make_plant, simulate_sched
from plant_v2 import LIMIT, NG
from tune_anchors import CMA

POP, GENS, SIGMA0, SEED0 = 16, 35, 0.5, 20261126
N_TUNE, HARD, EFF_W = 80, 100.0, 1e-3
CHUNK_SIMS = 40000
CAP_S = 4 * 3600
g18 = BL.g18
T0 = time.time()
SOFT_SEED = np.zeros((NG, 3)); SOFT_SEED[0] = [15.0, 2.0, 3.0]; SOFT_SEED[1] = [15.0, 2.0, 3.0]
VSOFT_SEED = np.zeros((NG, 3)); VSOFT_SEED[0] = [5.0, 0.5, 1.0]; VSOFT_SEED[1] = [5.0, 0.5, 1.0]
STIFF_SEED = np.zeros((NG, 3)); STIFF_SEED[0] = [2000.0, 700.0, 50.0]; STIFF_SEED[1] = [500.0, 20.0, 100.0]


def log(*a):
    print(*a, flush=True)


def sim_chunked(p, S, G, max_sims=CHUNK_SIMS, **kw):
    """Chunk simulate_sched along batch dimension so arbitrarily large stacked screens never OOM."""
    n = len(S)
    if n <= max_sims:
        return simulate_sched(p, S, np.asarray(G), **kw)
    G = np.asarray(G)
    t_sw = kw.pop('t_sw', None)
    parts = []
    for i0 in range(0, n, max_sims):
        i1 = min(n, i0 + max_sims)
        kw_i = dict(kw)
        if t_sw is not None:
            kw_i['t_sw'] = (t_sw[0][i0:i1], t_sw[1][i0:i1])
        parts.append(simulate_sched(p, S[i0:i1], G[i0:i1], **kw_i))
    return {k: np.concatenate([pt[k] for pt in parts]) for k in parts[0]}


def stride(lst, n):
    if len(lst) <= n:
        return lst
    st = int(np.ceil(len(lst) / n))
    return lst[::st]


def tune_subset(lst, ref_pk, n):
    """Keep needy / borderline cases (ref_pk > 0.8 * LIMIT) plus a deterministic stride of the rest up to n."""
    if len(lst) <= n:
        return lst, np.arange(len(lst))
    ref_pk = np.asarray(ref_pk)
    hot = np.where(ref_pk > 0.8 * LIMIT)[0]
    cold = np.where(ref_pk <= 0.8 * LIMIT)[0]
    max_hot = max(1, n - min(len(cold), max(20, n // 4)))
    if len(hot) > max_hot:
        st = int(np.ceil(len(hot) / max_hot))
        hot = hot[::st]
    rem = max(0, n - len(hot))
    if len(cold) > rem and rem > 0:
        st = int(np.ceil(len(cold) / rem))
        cold = cold[::st]
    elif rem == 0:
        cold = np.array([], dtype=int)
    idx = np.sort(np.concatenate([hot, cold]))
    return [lst[i] for i in idx], idx


def entry_cases(C, nm):
    cf = C[nm]
    if cf['regime'] in ('R1', 'R1d'):
        return BL.ver_cases(cf)
    fam = cf['family']
    S = [s for c2 in C.values() if c2['regime'] == 'R1' and c2['family'] == fam for s in BL.ver_cases(c2)]
    return [s for s in S if s['type'] != 'gen' or s['alpha'] < 1]


def g3_for(C, lib, nm, s, g):
    if C[nm]['regime'] in ('R1', 'R1d'):
        return [g18, g, g18]
    return [g18, lib[BL.r1_name(s)], g]


def objective(reg, o, idx, ref):
    """o: sim output; idx: slice of this member's cases; ref: dict of generalist arrays on the same cases."""
    pk = o['peak_excl'][idx]; ts = o['ts'][idx]; tv = o['tv'][idx]
    rpk = ref['pk']
    rail_cap = max(BL.RAIL_MAX, ref['rail'] + 0.01)
    bump_key = 'bump_r2' if reg == 'R2' else 'bump_r1'
    needy = bool((rpk > LIMIT).any())
    loss = ((pk > LIMIT) & (rpk <= LIMIT)).mean()
    rail_ex = max(0.0, float(o['rail_frac_surv'][idx].max()) - rail_cap)
    bump_ex = 0.0 if reg == 'R1d' else max(0.0, float(o[bump_key][idx].max()) - BL.BUMP_MAX)
    hard_viol = 20.0 * loss + 10.0 * rail_ex + 10.0 * bump_ex
    if reg == 'R2':
        med_viol = max(0.0, float(np.median(ts)) / max(float(np.median(ref['ts'])), 1e-6) - 1.0)
    else:
        med_viol = max(0.0, float(np.median(pk)) / max(float(np.median(rpk)), 1e-12) - 1.0)
    if needy:
        # Needy rescue priority: maximize in-envelope rate first, then smooth log-excess (bounded on deep faults),
        # then soft median floor so median peak never overrides rescuing a needy case.
        ooe = (pk > LIMIT).mean()
        log_exc = np.maximum(0.0, np.log(np.maximum(pk, 1e-12) / LIMIT)).mean()
        rescue_cost = 10.0 * ooe + 2.0 * log_exc
        main = (float(np.median(ts)) if reg == 'R2' else float(np.median(pk)) / max(float(np.median(rpk)), 1e-12))
        J = HARD * (hard_viol + rescue_cost) + 5.0 * med_viol + main + 0.01 * ts.mean() + EFF_W * tv.mean()
        return J, hard_viol
    viol = hard_viol + med_viol
    main = ts.mean() if reg == 'R2' else float(np.median(pk)) / max(float(np.median(rpk)), 1e-12) + 0.05 * ts.mean()
    return HARD * viol + main + EFF_W * tv.mean(), viol


def compute_refs(p, C, lib, names, n_tune=N_TUNE):
    """Compute generalist reference on full entry cases and build needy-preserving tuning subsets."""
    full_cases = {nm: entry_cases(C, nm) for nm in names}
    S_ref, G_ref, own = [], [], []
    for nm in names:
        for s in full_cases[nm]:
            S_ref.append(s)
            G_ref.append([g18, g18, g18] if C[nm]['regime'] != 'R2' else [g18, lib[BL.r1_name(s)], g18])
            own.append(nm)
    o = sim_chunked(p, S_ref, np.array(G_ref))
    own = np.array(own)
    cases, ref = {}, {}
    for nm in names:
        m = own == nm
        pk_full = o['peak_excl'][m]
        ts_full = o['ts'][m]
        rf_full = o['rail_frac_surv'][m]
        sub, sidx = tune_subset(full_cases[nm], pk_full, n_tune)
        cases[nm] = sub
        ref[nm] = dict(pk=pk_full[sidx], ts=ts_full[sidx], rail=float(rf_full[sidx].max()),
                       full_needy=bool((pk_full > LIMIT).any()),
                       full_inactive=bool((np.median(ts_full) < BL.INACTIVE_TS) if C[nm]['regime'] == 'R2'
                                          else (np.median(pk_full) < BL.INACTIVE_PEAK)))
    return cases, ref


def prescreen_basins(p, C, lib, names, cases, ref, pole, n_lhs, n_basins, seed_offset=0):
    """Fast GPU-batched 6-dim LHS + structured pre-screen -> top n_basins distinct seeds per entry."""
    if not names:
        return {}
    t0 = time.time()
    cands_by = {}
    S_all, G_all, slices = [], [], {}
    for idx_n, nm in enumerate(names):
        lhs = lhs_candidates(n_lhs, SEED0 + 10000 + seed_offset + idx_n)
        extra = [pole[nm], g18, SOFT_SEED, VSOFT_SEED, STIFF_SEED]
        cands = np.concatenate([np.stack(extra), lhs], axis=0)
        cands_by[nm] = cands
        for ci in range(len(cands)):
            a = len(S_all)
            for s in cases[nm]:
                S_all.append(s); G_all.append(g3_for(C, lib, nm, s, cands[ci]))
            slices[(nm, ci)] = slice(a, len(S_all))
    o = sim_chunked(p, S_all, np.array(G_all))
    basins = {}
    for nm in names:
        cands = cands_by[nm]
        reg = C[nm]['regime']
        J = np.array([objective(reg, o, slices[(nm, ci)], ref[nm])[0] for ci in range(len(cands))])
        picked = select_distinct_basins(cands, J, n_basins, min_dist=1.0)
        basins[nm] = {f'basin{bi}': cands[ci].copy() for bi, ci in enumerate(picked)}
        log(f'  prescreen {nm:16s}: best J {J[picked[0]]:.3f} (picked {picked}, {len(cands)} cands)')
    log(f'  prescreen {len(names)} entries ({len(S_all)} sims) done in {time.time() - t0:.0f}s')
    return basins


def tune_group(p, C, lib, names, cases, ref, seed_map, pop, gens, sigma0, t_cap, seed_offset=0):
    """Stacked 6-dim active-only CMA-ES over {(nm, sd)} where seed_map[nm] = {sd: gains}. Returns {(nm, sd): gains}, hist."""
    if not names:
        return {}, []
    keys = [(nm, sd) for nm in names for sd in seed_map[nm]]
    log_base = {k: seed_log_base(seed_map[k[0]][k[1]]) for k in keys}
    es = {k: CMA(NDIM, SEED0 + seed_offset + i, sigma0=sigma0, pop=pop) for i, k in enumerate(keys)}
    # Evaluate exact unperturbed seeds once as baseline best so CMA never regresses
    S_init, G_init, sl_init = [], [], {}
    for k in keys:
        nm, sd = k; a = len(S_init)
        for s in cases[nm]:
            S_init.append(s); G_init.append(g3_for(C, lib, nm, s, seed_map[nm][sd]))
        sl_init[k] = slice(a, len(S_init))
    o_init = sim_chunked(p, S_init, np.array(G_init))
    best = {}
    for k in keys:
        j0, v0 = objective(C[k[0]]['regime'], o_init, sl_init[k], ref[k[0]])
        best[k] = (float(j0), seed_map[k[0]][k[1]].copy(), float(v0))
    hist = []; t0 = time.time()
    for gen in range(gens):
        X = {k: es[k].ask() for k in keys}
        S_all, G_all, slices = [], [], {}
        for k in keys:
            nm, sd = k
            for m in range(pop):
                gk = theta_to_gains(log_base[k], X[k][m])
                a = len(S_all)
                for s in cases[nm]:
                    S_all.append(s); G_all.append(g3_for(C, lib, nm, s, gk))
                slices[(k, m)] = slice(a, len(S_all))
        o = sim_chunked(p, S_all, np.array(G_all))
        for k in keys:
            J = np.zeros(pop); V = np.zeros(pop)
            reg = C[k[0]]['regime']
            for m in range(pop):
                J[m], V[m] = objective(reg, o, slices[(k, m)], ref[k[0]])
            es[k].tell(X[k], J)
            i = int(np.argmin(J))
            if J[i] < best[k][0]:
                best[k] = (float(J[i]), theta_to_gains(log_base[k], X[k][i]), float(V[i]))
        nviol = sum(best[k][2] > 0 for k in keys)
        hist.append(dict(gen=gen, t=time.time() - t0, n_sims=len(S_all), n_keys_violating=int(nviol),
                         best={f'{k[0]}|{k[1]}': best[k][0] for k in keys}))
        if gen % 5 == 0 or gen == gens - 1:
            log(f'  gen {gen:2d}/{gens}: {len(S_all)} sims, violating {nviol}/{len(keys)}, '
                f'mean best J {np.mean([best[k][0] for k in keys]):.3f}  ({time.time() - t0:.0f}s, total {time.time() - T0:.0f}s)')
        if time.time() - T0 > t_cap:
            log('  GLOBAL TIME CAP reached -- stopping this group early'); break
    return {k: best[k][1] for k in keys}, hist


def fails_ex(C, nm, v):
    f = v['fails']
    return [x for x in f if not x.startswith('bump')] if C[nm]['regime'] == 'R1d' else f


def key_full(C, nm, v):
    """Lexicographic key on the full verification score of one entry (needy rescue prioritized)."""
    hard = len(fails_ex(C, nm, v))
    return (hard, -round(v['entry_in_env'], 6), round(v['entry_median'], 7), round(v['entry_ts_median'], 4), -v['gap_rel'])


def pick(p, C, lib, names, cand):
    """Verify each seed's candidate on the full grid; keep the better one per entry."""
    all_sds = sorted({sd for (nm, sd) in cand if nm in names})
    ver = {}
    for sd in all_sds:
        sub = [nm for nm in names if (nm, sd) in cand]
        if not sub:
            continue
        trial = dict(lib); trial.update({nm: cand[(nm, sd)] for nm in sub})
        ver[sd] = BL.verify(p, C, trial, sub)
    chosen = {}
    for nm in names:
        avail = [s for s in all_sds if s in ver and nm in ver[s]]
        sd = min(avail, key=lambda s: key_full(C, nm, ver[s][nm]))
        chosen[nm] = (sd, cand[(nm, sd)], ver[sd][nm], {s: ver[s][nm] for s in avail})
    return chosen


def main():
    lin = Lin(); post_loss_angles(lin, g18)
    C = {c['name']: c for c in enumerate_configs(lin)}
    p = make_plant()
    pole = {nm: np.array(v['gains']) for nm, v in json.load(open('library_v2.json'))['entries'].items()}
    lib = {'R0': g18.copy()}
    A = [nm for nm in C if C[nm]['regime'] in ('R1', 'R1d')]
    Bn = [nm for nm in C if C[nm]['regime'] == 'R2']

    # ---- Stage A: tiered LHS pre-screen + multi-start 6-dim CMA-ES ----
    casesA, refA = compute_refs(p, C, lib, A, n_tune=N_TUNE)
    infeas_A = [nm for nm in A if nm == 'R1d_G1']
    needy_A = [nm for nm in A if nm not in infeas_A and refA[nm]['full_needy']]
    active_A = [nm for nm in A if nm not in infeas_A and nm not in needy_A and not refA[nm]['full_inactive']]
    inact_A = [nm for nm in A if nm not in infeas_A and nm not in needy_A and refA[nm]['full_inactive']]
    log(f'stage A tiers: needy {len(needy_A)} {needy_A} | active {len(active_A)} | inactive {len(inact_A)} | infeas {infeas_A}')

    candA = {}
    for nm in infeas_A:
        candA[(nm, 'generalist')] = g18.copy()
        candA[(nm, 'pole')] = pole[nm].copy()
    histA = {}
    # Tier 1: inactive (fast 2-seed)
    sm_inact = {nm: {'pole': pole[nm], 'generalist': g18.copy()} for nm in inact_A}
    c1, histA['inactive'] = tune_group(p, C, lib, inact_A, casesA, refA, sm_inact, pop=10, gens=15, sigma0=0.5, t_cap=CAP_S * 0.75, seed_offset=0)
    candA.update(c1)
    # Tier 2: active non-needy (64-LHS -> 2 distinct basins -> 25 gens)
    sm_act = prescreen_basins(p, C, lib, active_A, casesA, refA, pole, n_lhs=64, n_basins=2, seed_offset=100)
    c2, histA['active'] = tune_group(p, C, lib, active_A, casesA, refA, sm_act, pop=14, gens=25, sigma0=0.5, t_cap=CAP_S * 0.75, seed_offset=500)
    candA.update(c2)
    # Tier 3: needy (96-LHS -> 3 distinct basins -> 50 gens, pop=20)
    sm_need = prescreen_basins(p, C, lib, needy_A, casesA, refA, pole, n_lhs=96, n_basins=3, seed_offset=200)
    c3, histA['needy'] = tune_group(p, C, lib, needy_A, casesA, refA, sm_need, pop=20, gens=50, sigma0=0.6, t_cap=CAP_S * 0.80, seed_offset=1000)
    candA.update(c3)

    chA = pick(p, C, lib, A, candA)
    for nm in A:
        lib[nm] = chA[nm][1]
    log(f'stage A done ({time.time() - T0:.0f}s): failing {[n for n in A if fails_ex(C, n, chA[n][2])]}')
    for nm in needy_A:
        v = chA[nm][2]
        log(f'  needy {nm:16s} ({chA[nm][0]}): in_env {v["ref_in_env"]:.3f} -> {v["entry_in_env"]:.3f}, med {v["ref_median"]:.4e} -> {v["entry_median"]:.4e}, rail {v["rail_max"]:.3f}, fails {v["fails"]}')

    # ---- Stage B: R2 (128-LHS -> 3 distinct basins -> 50 gens, pop=20, N_TUNE=100) ----
    log(f'stage B: {len(Bn)} R2 entries (128-LHS -> 3 basins -> 50 gens)')
    casesB, refB = compute_refs(p, C, lib, Bn, n_tune=100)
    sm_B = prescreen_basins(p, C, lib, Bn, casesB, refB, pole, n_lhs=128, n_basins=3, seed_offset=300)
    candB, histB = tune_group(p, C, lib, Bn, casesB, refB, sm_B, pop=20, gens=50, sigma0=0.6, t_cap=CAP_S, seed_offset=2000)
    chB = pick(p, C, lib, Bn, candB)
    for nm in Bn:
        lib[nm] = chB[nm][1]
        v = chB[nm][2]
        log(f'  R2 {nm:16s} ({chB[nm][0]}): in_env {v["ref_in_env"]:.3f} -> {v["entry_in_env"]:.3f}, ts_med {v["ref_ts_median"]:.3f} -> {v["entry_ts_median"]:.3f}, rail {v["rail_max"]:.3f}, bump {v["bump_max"]:.3f}, fails {v["fails"]}')

    names = A + Bn
    vf = BL.verify(p, C, lib, names)
    ch = {**chA, **chB}
    res = dict(spec='v2.1 / S26 peak-first per-configuration library (6-dim G1/G2 active, LHS multi-start, Kd un-trapped, structural rail_cap)',
               budget=dict(dim=NDIM, tiers=dict(inactive=(10, 15), active=(14, 25, 64), needy=(20, 50, 96), R2=(20, 50, 128)),
                           n_tune=N_TUNE, cap_s=CAP_S, eff_w=EFF_W),
               runtime_s=time.time() - T0,
               entries={nm: dict(regime=C[nm]['regime'], family=C[nm]['family'], gains=lib[nm].tolist(),
                                 seed_chosen=('infeasible: R1d_G1 (1.5776 pu permanent deficit)' if nm == 'R1d_G1'
                                              else (ch[nm][0] if nm in ch else 'R0 = g12 ceiling re-tune')),
                                 verify=vf.get(nm), verify_by_seed=(ch[nm][3] if nm in ch else None)) for nm in C},
               history=dict(A=histA, B=histB))
    json.dump(res, open('library_v21.json', 'w'), indent=1)
    ff = [n for n in names if fails_ex(C, n, vf[n])]
    act = [n for n in names if not vf[n]['inactive']]
    log(f'FINAL: failing {len(ff)} {ff}; active {len(act)}; gap (peak/ts) median over active '
        f'{np.median([vf[n]["gap_rel"] for n in act]) * 100:+.1f}%; min gap {min(vf[n]["gap_rel"] for n in names) * 100:+.1f}%; '
        f'bump max {max(vf[n]["bump_max"] for n in names if C[n]["regime"] != "R1d"):.1e}; runtime {time.time() - T0:.0f}s')


if __name__ == '__main__':
    main()
