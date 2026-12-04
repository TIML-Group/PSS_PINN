"""
repair_focused.py -- wiki S36(b): dynamic focused + coupled R1<->R2 6-dim/12-dim polish on library v2.2.

Pass 1 (alternating R1 <-> R2 polish with REAL R2):
  - Targets entries still failing at ACCEPT_L (R1d bump-exempt) + needy R1 entries with remaining headroom
    (in_env < 1.0, excluding physically infeasible R1d_G1).
  - Tunes each R1 entry against the actual R2 entry (not R0!) at ACCEPT_L, verifying both R1 and R2 bumps <= 0.05.
  - Then re-tunes needy/failing R2 entries against the updated R1 entries.
Pass 2 (joint 12-dim / 18-dim polish on hardest post-clearing-coupled groups):
  - (R1_runback_G1, R2_runback_G1): 12-dim joint CMA-ES on all R1_runback_G1 cases (subsampled if > 250).
  - (R1_load_12, R2_load): 12-dim joint CMA-ES on all Load-12 cases + strided other loads, verified on ALL loads.
  - (R1_line_5, R1_line_10, R2_line): 18-dim joint CMA-ES on all Line-5/Line-10 + strided other lines, verified on ALL lines.
Accepts any joint update ONLY if full-grid verification across ALL member entries + coupled R2 improves without
introducing any new failure or envelope loss.
Writes library_v23.json, repair_focused.json; stdout -> repair_focused.log.
"""
import json
import time

import numpy as np

import build_library as BL
import build_library_v21 as V21
import repair_delayed as RD
from library import NDIM, seed_log_base, theta_to_gains
from plant_v2 import LIMIT
from reverify_delayed import verify_at, load_lib, context, ACCEPT_L
from tune_anchors import CMA

RD.POP, RD.GENS, RD.SIGMA0, RD.N_TUNE = 20, 45, 0.7, 250
RD.T0 = T0 = time.time()


def fails_ex(C, n, v):
    """S36(a): R1d entries exempt from the bump criterion."""
    f = v['fails']
    return [x for x in f if not x.startswith('bump')] if C[n]['regime'] == 'R1d' else f


def joint_polish_group(p, C, lib, r1_names, r2_name, tag, pop=24, gens=50, sigma0=0.6, max_other=80, seed=20261201):
    """Jointly optimize (r1_names..., r2_name) in 6*(len(r1_names)+1) dims at ACCEPT_L, with full-family safety."""
    g18 = BL.g18
    # Build tuning cases: ALL cases of r1_names + strided other cases in r2_name's family
    fam = C[r2_name]['family']
    hot_cases = [s for nm in r1_names for s in V21.entry_cases(C, nm)]
    other_r1 = [c2['name'] for c2 in C.values() if c2['regime'] == 'R1' and c2['family'] == fam and c2['name'] not in r1_names]
    other_cases = [s for nm in other_r1 for s in V21.entry_cases(C, nm)]
    if len(other_cases) > max_other:
        other_cases = V21.stride(other_cases, max_other)
    cases = hot_cases + other_cases
    n_hot = len(hot_cases)
    is_hot = np.zeros(len(cases), bool); is_hot[:n_hot] = True
    case_r1 = [BL.r1_name(s) for s in cases]

    # Reference: generalist [g18, g18, g18] on all cases
    G_ref = np.array([[g18, g18, g18] for _ in cases])
    o_ref = RD.run(p, cases, G_ref)
    ref = {L: dict(pk=o_ref[L]['peak_excl'], ts=o_ref[L]['ts'],
                   rail=float(o_ref[L]['rail_frac_surv'].max())) for L in ACCEPT_L}

    all_names = list(r1_names) + [r2_name]
    n_ent = len(all_names)
    dim = NDIM * n_ent
    log_bases = [seed_log_base(lib[nm]) for nm in all_names]
    es = CMA(dim, seed, sigma0=sigma0, pop=pop)

    def unpack(x):
        return {nm: theta_to_gains(log_bases[i], x[i * NDIM:(i + 1) * NDIM]) for i, nm in enumerate(all_names)}

    def build_G(gmap):
        return [[g18, gmap.get(r1n, lib[r1n]), gmap[r2_name]] for r1n in case_r1]

    def score_slice(o, sl):
        hard_viol = 0.0; rescue_cost = 0.0; med_cost = 0.0; ts_cost = 0.0; tv_cost = 0.0
        for L in ACCEPT_L:
            pk = o[L]['peak_excl'][sl]; rpk = ref[L]['pk']
            rail_cap = max(BL.RAIL_MAX, ref[L]['rail'] + 0.01)
            loss = ((pk > LIMIT) & (rpk <= LIMIT)).mean()
            rail_ex = max(0.0, float(o[L]['rail_frac_surv'][sl].max()) - rail_cap)
            bump_ex = max(0.0, float(o[L]['bump_r1'][sl].max()) - BL.BUMP_MAX) + max(0.0, float(o[L]['bump_r2'][sl].max()) - BL.BUMP_MAX)
            hard_viol += 20.0 * loss + 10.0 * rail_ex + 10.0 * bump_ex
            # Emphasize hot (target) cases for rescue + log-excess, while protecting other family cases
            pk_h = pk[is_hot]
            ooe_h = (pk_h > LIMIT).mean()
            log_h = np.maximum(0.0, np.log(np.maximum(pk_h, 1e-12) / LIMIT)).mean()
            rescue_cost += 12.0 * ooe_h + 2.5 * log_h
            if (~is_hot).any():
                pk_o, rpk_o = pk[~is_hot], rpk[~is_hot]
                hard_viol += 20.0 * ((pk_o > LIMIT) & (rpk_o <= LIMIT)).mean()
                rescue_cost += 4.0 * (pk_o > LIMIT).mean()
            med_cost += float(np.median(pk_h)) / max(float(np.median(rpk[is_hot])), 1e-12)
            ts_cost += 0.01 * float(o[L]['ts'][sl].mean())
            tv_cost += 1e-3 * float(o[L]['tv'][sl].mean())
        return RD.HARD * (hard_viol + rescue_cost) + med_cost + ts_cost + tv_cost, hard_viol

    # Initial baseline (current lib)
    cur_map = {nm: lib[nm].copy() for nm in all_names}
    o0 = RD.run(p, cases, build_G(cur_map))
    j0, v0 = score_slice(o0, slice(0, len(cases)))
    best_J, best_map, best_V = float(j0), cur_map, float(v0)
    RD.log(f'joint {tag} ({dim}D, {len(cases)} cases, {n_hot} hot): start J {best_J:.3f} viol {best_V:.3f}')

    for gen in range(gens):
        X = es.ask()
        S_all, G_all, sls = [], [], []
        for m in range(pop):
            gm = unpack(X[m])
            a = len(S_all)
            S_all += cases; G_all += build_G(gm)
            sls.append(slice(a, len(S_all)))
        o = RD.run(p, S_all, G_all)
        J = np.zeros(pop); V = np.zeros(pop)
        for m in range(pop):
            J[m], V[m] = score_slice(o, sls[m])
        es.tell(X, J)
        bi = int(np.argmin(J))
        if J[bi] < best_J:
            best_J, best_map, best_V = float(J[bi]), unpack(X[bi]), float(V[bi])
        if gen % 10 == 0 or gen == gens - 1:
            RD.log(f'  joint {tag} gen {gen:2d}/{gens}: best J {best_J:.3f} viol {best_V:.3f}  ({time.time() - T0:.0f}s)')

    # Verify full-family safety on ALL entries of this family (both R1s and R2) at ACCEPT_L!
    check_names = list(r1_names) + [r2_name]
    before_v = {L: verify_at(p, C, lib, check_names, L) for L in ACCEPT_L}
    trial = dict(lib); trial.update(best_map)
    after_v = {L: verify_at(p, C, trial, check_names, L) for L in ACCEPT_L}

    # Also check actual full-schedule performance [g18, R1, R2] on hot_cases
    o_after = RD.run(p, hot_cases, [[g18, best_map[BL.r1_name(s)], best_map[r2_name]] for s in hot_cases])
    o_before = RD.run(p, hot_cases, [[g18, lib[BL.r1_name(s)], lib[r2_name]] for s in hot_cases])
    in_b = sum(float((o_before[L]['peak_excl'] <= LIMIT).mean()) for L in ACCEPT_L) / len(ACCEPT_L)
    in_a = sum(float((o_after[L]['peak_excl'] <= LIMIT).mean()) for L in ACCEPT_L) / len(ACCEPT_L)
    pk_b = sum(float(np.median(o_before[L]['peak_excl'])) for L in ACCEPT_L) / len(ACCEPT_L)
    pk_a = sum(float(np.median(o_after[L]['peak_excl'])) for L in ACCEPT_L) / len(ACCEPT_L)
    max_b = max(float(o_before[L]['peak_excl'].max()) for L in ACCEPT_L)
    max_a = max(float(o_after[L]['peak_excl'].max()) for L in ACCEPT_L)
    bump_ok = all(float(o_after[L]['bump_r1'].max()) <= BL.BUMP_MAX and float(o_after[L]['bump_r2'].max()) <= BL.BUMP_MAX for L in ACCEPT_L)
    fb = sum(len(fails_ex(C, nm, before_v[L][nm])) for nm in check_names for L in ACCEPT_L)
    fa = sum(len(fails_ex(C, nm, after_v[L][nm])) for nm in check_names for L in ACCEPT_L)
    r2_no_loss = all(after_v[L][r2_name]['entry_in_env'] >= before_v[L][r2_name]['entry_in_env'] - 1e-9 for L in ACCEPT_L)
    improved = (in_a > in_b + 1e-9) or (in_a >= in_b - 1e-9 and (pk_a < pk_b * (1 - 1e-4) or max_a < max_b * (1 - 1e-3)))
    ok = bump_ok and (fa <= fb) and r2_no_loss and improved
    if ok:
        lib.update(best_map)
    RD.log(f'  joint {tag} {"ACCEPTED" if ok else "rejected"}: hot in-env {in_b:.3f}->{in_a:.3f}, med {pk_b:.4e}->{pk_a:.4e}, '
           f'max {max_b:.4e}->{max_a:.4e}, fails {fb}->{fa}, bump_ok={bump_ok}, r2_no_loss={r2_no_loss}')
    return dict(tag=tag, entries=all_names, accepted=bool(ok), hot_in_env=(in_b, in_a),
                hot_med_pk=(pk_b, pk_a), hot_max_pk=(max_b, max_a), fails=(fb, fa))


if __name__ == '__main__':
    C, p = context(); lib = load_lib('library_v22.json')
    RD.before_gains = {n: g.copy() for n, g in lib.items()}
    names = [n for n in C if n != 'R0']
    v0 = {L: verify_at(p, C, lib, names, L) for L in ACCEPT_L}
    failing = [n for n in names if any(fails_ex(C, n, v0[L][n]) for L in ACCEPT_L)]
    headroom = [n for n in names if n not in failing and C[n]['regime'] == 'R1'
                and any(v0[L][n]['entry_in_env'] < 1.0 - 1e-9 for L in ACCEPT_L)]
    targets_A = [n for n in (failing + headroom) if C[n]['regime'] in ('R1', 'R1d') and n != 'R1d_G1']
    RD.log(f'focused Pass 1 targets from v2.2: failing={failing}, needy_headroom={headroom}')
    report = {}
    repaired_names = []
    if targets_A:
        report.update(RD.stage(p, C, lib, targets_A, 'focused stage A (R1/R1d)'))
        repaired_names += targets_A
    r2_names = [n for n in names if C[n]['regime'] == 'R2']
    vB = {L: verify_at(p, C, lib, r2_names, L) for L in ACCEPT_L}
    targets_B = [n for n in r2_names if any(fails_ex(C, n, vB[L][n]) for L in ACCEPT_L)
                 or any(vB[L][n]['entry_in_env'] < 1.0 - 1e-9 for L in ACCEPT_L)]
    RD.log(f'focused Pass 1 R2 targets after stage A: {targets_B}')
    if targets_B:
        report.update(RD.stage(p, C, lib, targets_B, 'focused stage B (R2)'))
        repaired_names += targets_B

    # ---- Pass 2: joint 12D/18D polish on the hardest post-clearing-coupled groups ----
    joint_reports = []
    for r1s, r2n, tag, sd in (
        (['R1_runback_G1'], 'R2_runback_G1', 'runback_G1', 20261201),
        (['R1_load_12'], 'R2_load', 'load_12', 20261202),
        (['R1_line_5', 'R1_line_10'], 'R2_line', 'line_5_10', 20261203),
    ):
        jr = joint_polish_group(p, C, lib, r1s, r2n, tag, pop=20, gens=35, sigma0=0.6, seed=sd)
        joint_reports.append(jr)
        if jr['accepted']:
            for nm in jr['entries']:
                if nm not in repaired_names:
                    repaired_names.append(nm)

    final = {f'{L * 1000:.0f}': verify_at(p, C, lib, names, L) for L in (0.0, 0.028, 0.057)}
    for Lk, v in final.items():
        ff = {n: v[n]['fails'] for n in names if v[n]['fails']}
        fx = {n: fails_ex(C, n, v[n]) for n in names if fails_ex(C, n, v[n])}
        bmax = max(v[n]['bump_max'] for n in names if C[n]['regime'] != 'R1d')
        r1d = {n: round(v[n]['bump_max'], 3) for n in names if C[n]['regime'] == 'R1d'}
        RD.log(f'FINAL L = {Lk} ms: failing {len(ff)} {ff}')
        RD.log(f'    with S36(a) R1d exemption: failing {len(fx)} {fx}; bump max (non-R1d) {bmax:.3f}; R1d transfer (disclosed) {r1d}')
    r = json.load(open('library_v22.json'))
    for n in names:
        r['entries'][n]['gains'] = lib[n].tolist()
        r['entries'][n]['verify_delayed'] = {Lk: final[Lk][n] for Lk in final}
        if C[n]['regime'] == 'R1d':
            r['entries'][n]['bump_exempt'] = 'S36(a): disclosed transfer transient'
        if n in report:
            r['entries'][n]['repair_focused'] = dict(accepted=report[n]['accepted'])
    r['spec'] = 'v2.3 / S36: library v2.2 + dynamic focused 6-dim & coupled 12D/18D R1<->R2 polish; R1d bump-exempt'
    r['repair_focused'] = dict(budget=dict(pop=RD.POP, gens=RD.GENS, sigma0=RD.SIGMA0, n_tune=RD.N_TUNE),
                               accept_L_ms=[0, 28], repaired=repaired_names, joint=joint_reports,
                               runtime_s=time.time() - T0)
    json.dump(r, open('library_v23.json', 'w'), indent=1)
    json.dump(dict(report=report, joint=joint_reports, final=final), open('repair_focused.json', 'w'), indent=1)
    RD.log(f'done ({time.time() - T0:.0f}s)')
