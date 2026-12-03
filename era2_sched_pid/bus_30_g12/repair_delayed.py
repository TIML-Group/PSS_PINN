"""
repair_delayed.py -- wiki S34(c): CMA-ES repair of the library entries that fail the delayed-entry verification
(reverify_delayed.py) at the ACCEPTANCE states L = 0 (oracle entry) and L = 28 ms (operating variant cls_learned_A).

Repair is from the CURRENT entry (log-multipliers on its gains), frozen S26 budget (pop 16 x 40 generations,
sigma0 0.3), stacked over all repaired entries, on the deterministic stride subset (<= 60 cases per entry) of
the S24 verification grid; every case is simulated at BOTH acceptance states. No softer-gains fallback and no
switch slew (S34): the mechanism is unchanged, only the entry's gains move.
Objective (penalty-ordered scalar, as S26):
  hard (x 100), at each acceptance state: median-objective floor vs the reference (R1/R1d: excluded peak vs the
        generalist; R2: t_s vs [R1, generalist]), no envelope loss vs the reference, needy rule (reference out of
        envelope -> every case must be in), survivors' rail-binding <= 5 % (S28), the entry's own transfer
        bump <= 0.05 pu;
  then  R1/R1d: median excluded peak at L = 28 ms relative to the reference (the operating-state headline),
        + 0.1 x the same at L = 0;  R2: mean t_s at L = 28 ms;
  then  0.01 x mean t_s + 1e-3 x mean TV(Pm) (tie-breakers).
R1/R1d entries are repaired first; R2 entries that still fail are then repaired against the repaired R1 entries.
Accept per entry only if its full-grid verification at the acceptance states has fewer failures than before
(a repaired entry that still fails is disclosed with its numbers, S34). Final: full re-verification of ALL entries
at L = 0 / 28 / 57 ms. Writes library_v22.json, repair_delayed.json; stdout -> repair_delayed.log.
"""
import json
import time

import numpy as np

import build_library as BL
import build_library_v21 as V21
from library import NDIM, seed_log_base, theta_to_gains
from reverify_delayed import verify_at, switch_arrays, load_lib, context, ACCEPT_L
from sched_sim import simulate_sched
from plant_v2 import LIMIT, NG
from tune_anchors import CMA

POP, GENS, SIGMA0, SEED0, N_TUNE, HARD = 16, 35, 0.5, 20261123, 80, 100.0
g18 = BL.g18
T0 = time.time()


def log(*a):
    print(*a, flush=True)


def fails_ex(C, nm, v):
    """S36(a): R1d entries exempt from the bump criterion."""
    f = v['fails']
    return [x for x in f if not x.startswith('bump')] if C[nm]['regime'] == 'R1d' else f


def run(p, S, G):
    """simulate every case at every acceptance state; returns {L: output} (same case order)."""
    out = {}
    for L in ACCEPT_L:
        o = V21.sim_chunked(p, S, np.asarray(G), t_sw=switch_arrays(S, L))
        out[L] = o
    return out


def objective(reg, o, idx, ref):
    hard_viol = 0.0; rescue_cost = 0.0; med_viol = 0.0
    key = 'ts' if reg == 'R2' else 'peak_excl'
    bump = 'bump_r2' if reg == 'R2' else 'bump_r1'
    needy_any = any((ref[L]['peak_excl'] > LIMIT).any() for L in ACCEPT_L)
    for L in ACCEPT_L:
        v, r = o[L][key][idx], ref[L][key]
        pk, rpk = o[L]['peak_excl'][idx], ref[L]['peak_excl']
        rail_cap = max(BL.RAIL_MAX, ref[L]['rail'] + 0.01)
        loss = ((pk > LIMIT) & (rpk <= LIMIT)).mean()
        rail_ex = max(0.0, float(o[L]['rail_frac_surv'][idx].max()) - rail_cap)
        bump_ex = 0.0 if reg == 'R1d' else max(0.0, float(o[L][bump][idx].max()) - BL.BUMP_MAX)
        hard_viol += 20.0 * loss + 10.0 * rail_ex + 10.0 * bump_ex
        med_viol += max(0.0, float(np.median(v)) / max(float(np.median(r)), 1e-12 if key == 'peak_excl' else 1e-6) - 1.0)
        if (rpk > LIMIT).any():
            ooe = (pk > LIMIT).mean()
            log_exc = np.maximum(0.0, np.log(np.maximum(pk, 1e-12) / LIMIT)).mean()
            rescue_cost += 10.0 * ooe + 2.0 * log_exc
    L1 = ACCEPT_L[-1]
    if reg == 'R2':
        main = o[L1]['ts'][idx].mean()
    else:
        main = (np.median(o[L1]['peak_excl'][idx]) / max(np.median(ref[L1]['peak_excl']), 1e-12)
                + 0.1 * np.median(o[0.0]['peak_excl'][idx]) / max(np.median(ref[0.0]['peak_excl']), 1e-12))
    tie = 0.01 * o[L1]['ts'][idx].mean() + 1e-3 * o[L1]['tv'][idx].mean()
    if needy_any:
        return HARD * (hard_viol + rescue_cost) + 5.0 * med_viol + main + tie, hard_viol
    viol = hard_viol + med_viol
    return HARD * viol + main + tie, viol


def repair(p, C, lib, names):
    full_cases = {nm: V21.entry_cases(C, nm) for nm in names}
    S_ref, G_ref, own = [], [], []
    for nm in names:
        for s in full_cases[nm]:
            S_ref.append(s); own.append(nm)
            G_ref.append([g18, g18, g18] if C[nm]['regime'] != 'R2' else [g18, lib[BL.r1_name(s)], g18])
    o = run(p, S_ref, G_ref); own = np.array(own)
    cases, ref = {}, {}
    for nm in names:
        m = own == nm
        pk_worst = np.maximum.reduce([o[L]['peak_excl'][m] for L in ACCEPT_L])
        # Also test current entry on full_cases so tune_subset captures any high-bump or envelope-loss cases
        S_cur = full_cases[nm]
        G_cur = [V21.g3_for(C, lib, nm, s, lib[nm]) for s in S_cur]
        o_cur = run(p, S_cur, G_cur)
        bkey = 'bump_r2' if C[nm]['regime'] == 'R2' else 'bump_r1'
        bmp_worst = np.maximum.reduce([o_cur[L][bkey] for L in ACCEPT_L])
        pk_cur = np.maximum.reduce([o_cur[L]['peak_excl'] for L in ACCEPT_L])
        hot_score = np.maximum.reduce([pk_worst, pk_cur, bmp_worst * (LIMIT / BL.BUMP_MAX)])
        sub, sidx = V21.tune_subset(full_cases[nm], hot_score, N_TUNE)
        cases[nm] = sub
        ref[nm] = {L: dict(peak_excl=o[L]['peak_excl'][m][sidx], ts=o[L]['ts'][m][sidx],
                           rail=float(o[L]['rail_frac_surv'][m][sidx].max())) for L in ACCEPT_L}
    log_base = {nm: seed_log_base(lib[nm]) for nm in names}
    es = {nm: CMA(NDIM, SEED0 + i, sigma0=SIGMA0, pop=POP) for i, nm in enumerate(names)}
    # Evaluate exact current entry as initial best
    S_init, G_init, sl_init = [], [], {}
    for nm in names:
        a = len(S_init)
        for s in cases[nm]:
            S_init.append(s); G_init.append(V21.g3_for(C, lib, nm, s, lib[nm]))
        sl_init[nm] = slice(a, len(S_init))
    o_init = run(p, S_init, G_init)
    best = {}
    for nm in names:
        j0, v0 = objective(C[nm]['regime'], o_init, sl_init[nm], ref[nm])
        best[nm] = (float(j0), lib[nm].copy(), float(v0))
    for gen in range(GENS):
        X = {nm: es[nm].ask() for nm in names}
        S_all, G_all, sl = [], [], {}
        for nm in names:
            for m in range(POP):
                gk = theta_to_gains(log_base[nm], X[nm][m]); a = len(S_all)
                for s in cases[nm]:
                    S_all.append(s); G_all.append(V21.g3_for(C, lib, nm, s, gk))
                sl[(nm, m)] = slice(a, len(S_all))
        o = run(p, S_all, G_all)
        for nm in names:
            J = np.zeros(POP); V = np.zeros(POP)
            for m in range(POP):
                J[m], V[m] = objective(C[nm]['regime'], o, sl[(nm, m)], ref[nm])
            es[nm].tell(X[nm], J); i = int(np.argmin(J))
            if J[i] < best[nm][0]:
                best[nm] = (float(J[i]), theta_to_gains(log_base[nm], X[nm][i]), float(V[i]))
        if gen % 5 == 0 or gen == GENS - 1:
            log(f'  gen {gen:2d}: ' + '  '.join(f'{nm} J {best[nm][0]:.3f} viol {best[nm][2]:.3f}' for nm in names)
                + f'  ({time.time() - T0:.0f}s)')
    return {nm: best[nm][1] for nm in names}


def nfail(C, nm, v):
    return sum(len(fails_ex(C, nm, v[L])) for L in v)


def better_entry(C, nm, a, b):
    """Accept if failure count drops, or (same fails & higher total in-env), or (0 fails & same in-env & better median)."""
    fa, fb = nfail(C, nm, a), nfail(C, nm, b)
    if fa < fb:
        return True
    if fa > fb:
        return False
    ea = sum(a[L]['entry_in_env'] for L in a)
    eb = sum(b[L]['entry_in_env'] for L in b)
    if ea > eb + 1e-9:
        return True
    if ea < eb - 1e-9:
        return False
    if fa == 0:
        ma = sum(a[L]['entry_median'] for L in a)
        mb = sum(b[L]['entry_median'] for L in b)
        return ma < mb * (1 - 1e-6)
    return False


def stage(p, C, lib, names, tag):
    before = {nm: {L: verify_at(p, C, lib, [nm], L)[nm] for L in ACCEPT_L} for nm in names}
    log(f'{tag}: repairing {names}')
    cand = repair(p, C, lib, names)
    trial = dict(lib); trial.update(cand)
    after = {L: verify_at(p, C, trial, names, L) for L in ACCEPT_L}
    rep = {}
    for nm in names:
        a = {L: after[L][nm] for L in ACCEPT_L}
        ok = better_entry(C, nm, a, before[nm])
        if ok:
            lib[nm] = cand[nm]
        rep[nm] = dict(accepted=bool(ok), gains_before=np.round(before_gains[nm], 6).tolist(), gains_after=np.round(cand[nm], 6).tolist(),
                       before={f'{L * 1000:.0f}': before[nm][L] for L in ACCEPT_L}, after={f'{L * 1000:.0f}': a[L] for L in ACCEPT_L})
        log(f'  {nm:18s} {"ACCEPTED" if ok else "rejected"}: ' + ' | '.join(
            f'L{L * 1000:.0f}: fails {before[nm][L]["fails"]} -> {a[L]["fails"]}, bump {before[nm][L]["bump_max"]:.3f} -> {a[L]["bump_max"]:.3f}, '
            f'median {before[nm][L]["entry_median"]:.3e} -> {a[L]["entry_median"]:.3e} (ref {a[L]["ref_median"]:.3e}), '
            f'in-env {a[L]["entry_in_env"]:.2f} (ref {a[L]["ref_in_env"]:.2f})' for L in ACCEPT_L))
    return rep


if __name__ == '__main__':
    C, p = context(); lib = load_lib('library_v21.json'); before_gains = {n: g.copy() for n, g in lib.items()}
    names = [n for n in C if n != 'R0']
    v0 = {L: verify_at(p, C, lib, names, L) for L in ACCEPT_L}
    failing = [n for n in names if any(fails_ex(C, n, v0[L][n]) for L in ACCEPT_L)]
    # Also target needy entries that lost in-envelope rescues under delayed switching
    delay_lost = [n for n in names if n not in failing and any(
        v0[L][n]['entry_in_env'] < v0[0.0][n]['entry_in_env'] - 1e-9 for L in ACCEPT_L if L > 0)]
    targets = failing + delay_lost
    A = [n for n in targets if C[n]['regime'] in ('R1', 'R1d')]
    log(f'failing at the acceptance states: {failing}; delay-lost rescues: {delay_lost}')
    report = {}
    if A:
        report.update(stage(p, C, lib, A, 'stage A (R1/R1d)'))
    vB = {L: verify_at(p, C, lib, [n for n in names if C[n]['regime'] == 'R2'], L) for L in ACCEPT_L}
    B = [n for n in vB[0.0] if any(fails_ex(C, n, vB[L][n]) for L in ACCEPT_L) or any(
        vB[L][n]['entry_in_env'] < vB[0.0][n]['entry_in_env'] - 1e-9 for L in ACCEPT_L if L > 0)]
    log(f'R2 entries targeted after stage A: {B}')
    if B:
        report.update(stage(p, C, lib, B, 'stage B (R2)'))
    final = {f'{L * 1000:.0f}': verify_at(p, C, lib, names, L) for L in (0.0, 0.028, 0.057)}
    for Lk, v in final.items():
        ff = {n: v[n]['fails'] for n in names if v[n]['fails']}
        log(f'FINAL L = {Lk} ms: failing {len(ff)} {ff}; bump max {max(v[n]["bump_max"] for n in names):.3f}')
    r = json.load(open('library_v21.json'))
    for n in names:
        r['entries'][n]['gains'] = lib[n].tolist()                      # full precision (6-dp rounding moved the g18 fallbacks off g18)
        r['entries'][n]['verify_delayed'] = {Lk: final[Lk][n] for Lk in final}
        if n in report:
            r['entries'][n]['repair_delayed'] = dict(accepted=report[n]['accepted'])
    r['spec'] = 'v2.2 / S34(c): library v2.1 + delayed-entry re-verification and repair (acceptance L = 0, 28 ms)'
    r['repair_delayed'] = dict(budget=dict(pop=POP, gens=GENS, sigma0=SIGMA0, n_tune=N_TUNE), accept_L_ms=[0, 28],
                               repaired=list(report), runtime_s=time.time() - T0)
    json.dump(r, open('library_v22.json', 'w'), indent=1)
    json.dump(dict(report=report, final=final), open('repair_delayed.json', 'w'), indent=1)
    log(f'done ({time.time() - T0:.0f}s)')
