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
import argparse
import json
import time

import numpy as np

import build_library as BL
import build_library_v21 as V21
import repair_delayed as RD
import reverify_delayed as RV
from library import NDIM, seed_log_base, theta_to_gains, lhs_candidates, select_distinct_basins
from plant_v2 import LIMIT, NG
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


def peak_polish(L_ms=98.0, targets=None):
    """Targeted peak/effort polish on selected targets (default: G2_runback + R1_line_{1,3,6} + R1_load_2)."""
    L_sec = float(L_ms) / 1000.0
    ACCEPT = (0.0, 0.028, L_sec)
    RV.ACCEPT_L = ACCEPT
    RD.ACCEPT_L = ACCEPT
    C, p = context()
    lib = load_lib('library_v23.json')
    g18 = BL.g18
    names = [n for n in C if n != 'R0']
    if targets is None:
        targets = ['R1_runback_G2', 'R2_runback_G2', 'R1_line_1', 'R1_line_3', 'R1_line_6', 'R1_load_2']
    else:
        for t in targets:
            if t not in C or t == 'R0':
                raise ValueError(f'Unknown or disallowed peak-polish target: {t}')
    run_part_a = any(t in targets for t in ('R1_runback_G2', 'R2_runback_G2'))
    part_b_targets = [t for t in targets if t not in ('R1_runback_G2', 'R2_runback_G2')]
    out_rep = {}

    # ---- Helper: single-call batch across ALL latencies in ACCEPT (+ optional multiple schedules) ----
    def run_all_L(blocks):
        """blocks: list of (cases, G3_array). Runs ALL blocks x ALL ACCEPT latencies in ONE sim_chunked call!"""
        S_cat, G_cat, t1_cat, t2_cat, sl_map = [], [], [], [], {}
        off = 0
        for bi, (cases_i, G3_i) in enumerate(blocks):
            m = len(cases_i)
            for L in ACCEPT:
                t1, t2 = RV.switch_arrays(cases_i, L)
                S_cat += cases_i
                G_cat.append(G3_i)
                t1_cat.append(t1); t2_cat.append(t2)
                sl_map[(bi, L)] = slice(off, off + m)
                off += m
        o = V21.sim_chunked(p, S_cat, np.concatenate(G_cat, axis=0),
                            t_sw=(np.concatenate(t1_cat), np.concatenate(t2_cat)))
        return o, sl_map

    def score_deployed(o, sl_d, sl_c, rpk_ref, ref_rail, w_tv=5e-4):
        """Objective minimizing deployed [R0, R1, R2] peak + ts + tv while keeping zero fails on BOTH deployed & [R0, R1, R0]."""
        viol = 0.0; pk_score = 0.0; ts_score = 0.0; tv_score = 0.0
        for L in ACCEPT:
            sd = sl_d[L]
            pk_d = o['peak_excl'][sd]
            rpk = rpk_ref[L]
            rail_cap = max(BL.RAIL_MAX, ref_rail[L] + 0.01)
            loss_d = ((pk_d > LIMIT) & (rpk <= LIMIT)).mean()
            ooe_d = (pk_d > LIMIT).mean() if (rpk > LIMIT).any() else 0.0
            rail_d = max(0.0, float(o['rail_frac_surv'][sd].max()) - rail_cap)
            bump_d = max(0.0, float(o['bump_r1'][sd].max()) - BL.BUMP_MAX) + max(0.0, float(o['bump_r2'][sd].max()) - BL.BUMP_MAX)
            med_viol_d = max(0.0, float(np.median(pk_d)) / max(float(np.median(rpk)), 1e-12) - 1.0)
            viol += 20.0 * loss_d + 10.0 * ooe_d + 10.0 * rail_d + 10.0 * bump_d + 5.0 * med_viol_d
            if sl_c is not None:
                sc = sl_c[L]
                pk_c = o['peak_excl'][sc]
                loss_c = ((pk_c > LIMIT) & (rpk <= LIMIT)).mean()
                ooe_c = (pk_c > LIMIT).mean() if (rpk > LIMIT).any() else 0.0
                rail_c = max(0.0, float(o['rail_frac_surv'][sc].max()) - rail_cap)
                bump_c = max(0.0, float(o['bump_r1'][sc].max()) - BL.BUMP_MAX)
                med_viol_c = max(0.0, float(np.median(pk_c)) / max(float(np.median(rpk)), 1e-12) - 1.0)
                viol += 20.0 * loss_c + 10.0 * ooe_c + 10.0 * rail_c + 10.0 * bump_c + 5.0 * med_viol_c
            wt = 1.5 if L == L_sec else 0.5
            ex_d = np.maximum(0.0, pk_d / LIMIT - 1.0)
            pk_score += wt * ((0.5 * float(np.median(pk_d)) + 0.5 * float(pk_d.mean())) / LIMIT
                              + 2.0 * float(ex_d.mean()) + 0.5 * float(ex_d.max()))
            ts_score += wt * 0.01 * float(o['ts'][sd].mean())
            tv_score += wt * w_tv * float(o['tv'][sd].mean())
        return 100.0 * viol + pk_score + ts_score + tv_score, viol

    pole_lib = load_lib('library_v2.json')

    # =========================================================================
    # Part A: (R1_runback_G2, R2_runback_G2) sequential + joint 12D polish
    # =========================================================================
    if run_part_a:
        cases_g2 = V21.entry_cases(C, 'R1_runback_G2')
        cases_g2_t = V21.stride(cases_g2, 120)
        o_ref_g2, sl_ref_g2 = run_all_L([(cases_g2_t, np.array([[g18, g18, g18] for _ in cases_g2_t]))])
        rpk_g2 = {L: o_ref_g2['peak_excl'][sl_ref_g2[(0, L)]] for L in ACCEPT}
        ref_rail_g2 = {L: float(o_ref_g2['rail_frac_surv'][sl_ref_g2[(0, L)]].max()) for L in ACCEPT}

        # A1: pre-screen 256 LHS + seeds for R1_runback_G2
        cands_r1g2 = np.concatenate([
            np.stack([lib['R1_runback_G2'], lib['R2_runback_G2'], lib['R1d_G2'], g18, pole_lib['R1_runback_G2']]),
            lhs_candidates(256, 20261210),
        ], axis=0)
        o_scr, sl_scr = run_all_L([(cases_g2_t, np.array([[g18, gk, gk] for _ in cases_g2_t])) for gk in cands_r1g2])
        J_scr = np.array([score_deployed(o_scr, {L: sl_scr[(i, L)] for L in ACCEPT}, None, rpk_g2, ref_rail_g2, w_tv=1e-4)[0]
                          for i in range(len(cands_r1g2))])
        b_r1g2 = select_distinct_basins(cands_r1g2, J_scr, 2, min_dist=0.8)
        RD.log(f'peak-polish Part A1 R1_runback_G2 screen ({len(cands_r1g2)} cands, {len(cases_g2_t)} cases): basins={b_r1g2}, best J={J_scr[b_r1g2[0]]:.4f}')

        # 2-basin 6D CMA-ES for R1_runback_G2 (15 gens, single stacked call per gen)
        best_r1g2 = (float(J_scr[b_r1g2[0]]), cands_r1g2[b_r1g2[0]].copy())
        es_a1 = [CMA(NDIM, 20261211 + bi, sigma0=0.5, pop=16) for bi in range(2)]
        lb_a1 = [seed_log_base(cands_r1g2[idx]) for idx in b_r1g2]
        for gen in range(15):
            X = [es.ask() for es in es_a1]
            Gs = [theta_to_gains(lb_a1[bi], X[bi][m]) for bi in range(2) for m in range(16)]
            blocks = [(cases_g2_t, np.array([[g18, gk, gk] for _ in cases_g2_t])) for gk in Gs] + \
                     [(cases_g2_t, np.array([[g18, gk, g18] for _ in cases_g2_t])) for gk in Gs]
            o, sl = run_all_L(blocks)
            M = len(Gs)
            for bi in range(2):
                J = np.zeros(16)
                for m in range(16):
                    idx = bi * 16 + m
                    J[m], _ = score_deployed(o, {L: sl[(idx, L)] for L in ACCEPT}, {L: sl[(M + idx, L)] for L in ACCEPT}, rpk_g2, ref_rail_g2, w_tv=1e-4)
                es_a1[bi].tell(X[bi], J)
                k = int(np.argmin(J))
                if J[k] < best_r1g2[0]:
                    best_r1g2 = (float(J[k]), Gs[bi * 16 + k].copy())
        r1_seed_cand = best_r1g2[1]
        RD.log(f'peak-polish Part A1 done: best J={best_r1g2[0]:.4f} ({time.time() - T0:.0f}s)')

        # A2: pre-screen R2_runback_G2 seeded from BOTH new R1_runback_G2, current R1, current R2, R1d_G2, R0 + 128 LHS
        cands_r2g2 = np.concatenate([
            np.stack([r1_seed_cand, lib['R1_runback_G2'], lib['R2_runback_G2'], lib['R1d_G2'], g18]),
            lhs_candidates(128, 20261213),
        ], axis=0)
        o_r2s, sl_r2s = run_all_L([(cases_g2_t, np.array([[g18, r1_seed_cand, gk] for _ in cases_g2_t])) for gk in cands_r2g2])
        J_r2s = np.array([score_deployed(o_r2s, {L: sl_r2s[(i, L)] for L in ACCEPT}, None, rpk_g2, ref_rail_g2, w_tv=1e-4)[0]
                          for i in range(len(cands_r2g2))])
        b_r2g2 = select_distinct_basins(cands_r2g2, J_r2s, 2, min_dist=0.8)
        RD.log(f'peak-polish Part A2 R2_runback_G2 screen: basins={b_r2g2}, best J={J_r2s[b_r2g2[0]]:.4f}')
        best_r2g2 = (float(J_r2s[b_r2g2[0]]), cands_r2g2[b_r2g2[0]].copy())
        es_a2 = [CMA(NDIM, 20261214 + bi, sigma0=0.5, pop=16) for bi in range(2)]
        lb_a2 = [seed_log_base(cands_r2g2[idx]) for idx in b_r2g2]
        for gen in range(15):
            X = [es.ask() for es in es_a2]
            Gs = [theta_to_gains(lb_a2[bi], X[bi][m]) for bi in range(2) for m in range(16)]
            o, sl = run_all_L([(cases_g2_t, np.array([[g18, r1_seed_cand, gk] for _ in cases_g2_t])) for gk in Gs])
            for bi in range(2):
                J = np.zeros(16)
                for m in range(16):
                    idx = bi * 16 + m
                    J[m], _ = score_deployed(o, {L: sl[(idx, L)] for L in ACCEPT}, None, rpk_g2, ref_rail_g2, w_tv=1e-4)
                es_a2[bi].tell(X[bi], J)
                k = int(np.argmin(J))
                if J[k] < best_r2g2[0]:
                    best_r2g2 = (float(J[k]), Gs[bi * 16 + k].copy())
        r2_seed_cand = best_r2g2[1]
        RD.log(f'peak-polish Part A2 done: best J={best_r2g2[0]:.4f} ({time.time() - T0:.0f}s)')

        # A3: Joint 12D polish of (R1_runback_G2, R2_runback_G2) from BOTH (r1_seed_cand, r2_seed_cand) & current lib in parallel
        starts_12 = [(r1_seed_cand, r2_seed_cand), (lib['R1_runback_G2'], lib['R2_runback_G2'])]
        lb12_list = [np.concatenate([seed_log_base(s1).ravel(), seed_log_base(s2).ravel()]) for s1, s2 in starts_12]
        es12_list = [CMA(2 * NDIM, 20261216 + bi, sigma0=0.4, pop=16) for bi in range(2)]
        o0, sl0 = run_all_L([(cases_g2_t, np.array([[g18, s1, s2] for _ in cases_g2_t])) for s1, s2 in starts_12] +
                            [(cases_g2_t, np.array([[g18, s1, g18] for _ in cases_g2_t])) for s1, _ in starts_12])
        best_pair = (np.inf, r1_seed_cand.copy(), r2_seed_cand.copy())
        for bi, (s1, s2) in enumerate(starts_12):
            j0, _ = score_deployed(o0, {L: sl0[(bi, L)] for L in ACCEPT}, {L: sl0[(2 + bi, L)] for L in ACCEPT}, rpk_g2, ref_rail_g2, w_tv=1e-4)
            if j0 < best_pair[0]:
                best_pair = (float(j0), s1.copy(), s2.copy())
        for gen in range(25):
            X = [es.ask() for es in es12_list]
            pairs = [(theta_to_gains(lb12_list[bi][:NDIM], x[:NDIM]), theta_to_gains(lb12_list[bi][NDIM:], x[NDIM:]))
                     for bi in range(2) for x in X[bi]]
            M = len(pairs)
            blocks = [(cases_g2_t, np.array([[g18, g1, g2] for _ in cases_g2_t])) for g1, g2 in pairs] + \
                     [(cases_g2_t, np.array([[g18, g1, g18] for _ in cases_g2_t])) for g1, _ in pairs]
            o, sl = run_all_L(blocks)
            for bi in range(2):
                J = np.zeros(16)
                for m in range(16):
                    idx = bi * 16 + m
                    J[m], _ = score_deployed(o, {L: sl[(idx, L)] for L in ACCEPT}, {L: sl[(M + idx, L)] for L in ACCEPT}, rpk_g2, ref_rail_g2, w_tv=1e-4)
                es12_list[bi].tell(X[bi], J)
                k = int(np.argmin(J))
                if J[k] < best_pair[0]:
                    best_pair = (float(J[k]), pairs[bi * 16 + k][0].copy(), pairs[bi * 16 + k][1].copy())
            if gen % 5 == 0 or gen == 24:
                RD.log(f'  Part A3 joint12 gen {gen:2d}/25: best J={best_pair[0]:.4f} ({time.time() - T0:.0f}s)')

        # Full verification check for (R1_runback_G2, R2_runback_G2)
        _, cand_r1g2, cand_r2g2 = best_pair
        o_b = RD.run(p, cases_g2, [[g18, lib['R1_runback_G2'], lib['R2_runback_G2']] for _ in cases_g2])
        o_a = RD.run(p, cases_g2, [[g18, cand_r1g2, cand_r2g2] for _ in cases_g2])
        trial = dict(lib); trial['R1_runback_G2'] = cand_r1g2; trial['R2_runback_G2'] = cand_r2g2
        v_a = {L: verify_at(p, C, trial, ['R1_runback_G2', 'R2_runback_G2'], L) for L in ACCEPT}
        fails_a = sum(len(fails_ex(C, nm, v_a[L][nm])) for nm in ('R1_runback_G2', 'R2_runback_G2') for L in ACCEPT)
        bump_a = max(float(max(o_a[L]['bump_r1'].max(), o_a[L]['bump_r2'].max())) for L in ACCEPT)
        med_b = float(np.median(o_b[L_sec]['peak_excl'])); med_a = float(np.median(o_a[L_sec]['peak_excl']))
        mean_b = float(o_b[L_sec]['peak_excl'].mean()); mean_a = float(o_a[L_sec]['peak_excl'].mean())
        in_b = float((o_b[L_sec]['peak_excl'] <= LIMIT).mean()); in_a = float((o_a[L_sec]['peak_excl'] <= LIMIT).mean())
        ok_g2 = (fails_a == 0) and (bump_a <= BL.BUMP_MAX) and (in_a >= in_b - 1e-9) and ((0.5 * med_a + 0.5 * mean_a) < (0.5 * med_b + 0.5 * mean_b))
        if ok_g2:
            lib['R1_runback_G2'] = cand_r1g2; lib['R2_runback_G2'] = cand_r2g2
        RD.log(f'peak-polish G2_runback {"ACCEPTED" if ok_g2 else "rejected"}: L98 med {med_b:.4e}->{med_a:.4e}, mean {mean_b:.4e}->{mean_a:.4e}, '
               f'in {in_b:.3f}->{in_a:.3f}, fails={fails_a}, bump={bump_a:.3f}')
        out_rep['G2_runback'] = dict(accepted=bool(ok_g2), L98_med=(med_b, med_a), L98_mean=(mean_b, mean_a), fails=fails_a, bump=bump_a)

    # =========================================================================
    # Part B: Peak & effort polish on arbitrary R1 targets (e.g. R1_load_12 or line/load batch)
    # =========================================================================
    if part_b_targets:
        cases_b = {nm: V21.entry_cases(C, nm) for nm in part_b_targets}
        r2_of = {nm: BL.r2_name(cases_b[nm][0]) for nm in part_b_targets}
        o_ref_b, sl_ref_b = run_all_L([(cases_b[nm], np.array([[g18, g18, g18] for _ in cases_b[nm]])) for nm in part_b_targets])
        refs_b = {
            nm: ({L: o_ref_b['peak_excl'][sl_ref_b[(i, L)]] for L in ACCEPT},
                 {L: float(o_ref_b['rail_frac_surv'][sl_ref_b[(i, L)]].max()) for L in ACCEPT})
            for i, nm in enumerate(part_b_targets)
        }

        basins_b = {}
        for idx_n, nm in enumerate(part_b_targets):
            fam = C[nm]['family']
            sibs = [lib[c2['name']] for c2 in C.values()
                    if c2['family'] == fam and c2['name'] not in (nm, r2_of[nm]) and c2['regime'] == 'R1'][:4]
            seeds = [lib[nm], g18, lib[r2_of[nm]], pole_lib[nm], V21.SOFT_SEED, V21.VSOFT_SEED, V21.STIFF_SEED] + sibs
            cands = np.concatenate([
                np.stack(seeds),
                lhs_candidates(256, 20261220 + idx_n),
            ], axis=0)
            r2n = r2_of[nm]; M = len(cands)
            blocks = [(cases_b[nm], np.array([[g18, gk, lib[r2n]] for _ in cases_b[nm]])) for gk in cands] + \
                     [(cases_b[nm], np.array([[g18, gk, g18] for _ in cases_b[nm]])) for gk in cands]
            o, sl = run_all_L(blocks)
            rpk, rrl = refs_b[nm]
            J_s = np.array([score_deployed(o, {L: sl[(i, L)] for L in ACCEPT}, {L: sl[(M + i, L)] for L in ACCEPT}, rpk, rrl, w_tv=5e-4)[0]
                            for i in range(M)])
            picked = select_distinct_basins(cands, J_s, 2, min_dist=0.8)
            basins_b[nm] = [cands[i].copy() for i in picked]
            RD.log(f'peak-polish Part B screen {nm:12s}: basins={picked}, best J={J_s[picked[0]]:.4f}')

        best_b = {nm: (np.inf, lib[nm].copy()) for nm in part_b_targets}
        keys_b = [(nm, bi) for nm in part_b_targets for bi in range(2)]
        es_b = {k: CMA(NDIM, 20261230 + i, sigma0=0.5, pop=16) for i, k in enumerate(keys_b)}
        lb_b = {k: seed_log_base(basins_b[k[0]][k[1]]) for k in keys_b}
        # Evaluate exact unperturbed seeds
        init_items = [(nm, s0) for nm in part_b_targets for s0 in ([lib[nm], g18, lib[r2_of[nm]]] + basins_b[nm])]
        Mi = len(init_items)
        o_i, sl_i = run_all_L(
            [(cases_b[nm], np.array([[g18, s0, lib[r2_of[nm]]] for _ in cases_b[nm]])) for nm, s0 in init_items] +
            [(cases_b[nm], np.array([[g18, s0, g18] for _ in cases_b[nm]])) for nm, s0 in init_items]
        )
        for idx, (nm, s0) in enumerate(init_items):
            rpk, rrl = refs_b[nm]
            j0, _ = score_deployed(o_i, {L: sl_i[(idx, L)] for L in ACCEPT}, {L: sl_i[(Mi + idx, L)] for L in ACCEPT}, rpk, rrl, w_tv=5e-4)
            if j0 < best_b[nm][0]:
                best_b[nm] = (float(j0), s0.copy())

        for gen in range(35):
            X = {k: es_b[k].ask() for k in keys_b}
            eval_items = [(nm, bi, m, theta_to_gains(lb_b[(nm, bi)], X[(nm, bi)][m]))
                          for nm in part_b_targets for bi in range(2) for m in range(16)]
            M = len(eval_items)
            blocks = [(cases_b[nm], np.array([[g18, gk, lib[r2_of[nm]]] for _ in cases_b[nm]])) for nm, _, _, gk in eval_items] + \
                     [(cases_b[nm], np.array([[g18, gk, g18] for _ in cases_b[nm]])) for nm, _, _, gk in eval_items]
            o, sl = run_all_L(blocks)
            J_by_k = {k: np.zeros(16) for k in keys_b}
            for idx, (nm, bi, m, gk) in enumerate(eval_items):
                rpk, rrl = refs_b[nm]
                j_val, _ = score_deployed(o, {L: sl[(idx, L)] for L in ACCEPT}, {L: sl[(M + idx, L)] for L in ACCEPT}, rpk, rrl, w_tv=5e-4)
                J_by_k[(nm, bi)][m] = j_val
                if j_val < best_b[nm][0]:
                    best_b[nm] = (float(j_val), gk.copy())
            for k in keys_b:
                es_b[k].tell(X[k], J_by_k[k])
            if gen % 5 == 0 or gen == 34:
                RD.log(f'  Part B gen {gen:2d}/35: ' + '  '.join(f'{nm}:{best_b[nm][0]:.4f}' for nm in part_b_targets) + f'  ({time.time() - T0:.0f}s)')

        for nm in part_b_targets:
            cand = best_b[nm][1]
            r2n = r2_of[nm]
            o_b = RD.run(p, cases_b[nm], [[g18, lib[nm], lib[r2n]] for _ in cases_b[nm]])
            o_a = RD.run(p, cases_b[nm], [[g18, cand, lib[r2n]] for _ in cases_b[nm]])
            trial = dict(lib); trial[nm] = cand
            v_a = {L: verify_at(p, C, trial, [nm, r2n], L) for L in ACCEPT}
            fails_a = sum(len(fails_ex(C, x, v_a[L][x])) for x in (nm, r2n) for L in ACCEPT)
            bump_a = max(float(max(o_a[L]['bump_r1'].max(), o_a[L]['bump_r2'].max())) for L in ACCEPT)
            rail_a = max(float(o_a[L]['rail_frac_surv'].max()) for L in ACCEPT)
            rail_cap_all = max(BL.RAIL_MAX, max(refs_b[nm][1].values()) + 0.01)
            med_b = float(np.median(o_b[L_sec]['peak_excl'])); med_a = float(np.median(o_a[L_sec]['peak_excl']))
            mean_b = float(o_b[L_sec]['peak_excl'].mean()); mean_a = float(o_a[L_sec]['peak_excl'].mean())
            max_b = float(o_b[L_sec]['peak_excl'].max()); max_a = float(o_a[L_sec]['peak_excl'].max())
            tv_b = float(o_b[L_sec]['tv'].mean()); tv_a = float(o_a[L_sec]['tv'].mean())
            in_b = float((o_b[L_sec]['peak_excl'] <= LIMIT).mean()); in_a = float((o_a[L_sec]['peak_excl'] <= LIMIT).mean())
            in_b_all = sum(float((o_b[L]['peak_excl'] <= LIMIT).mean()) for L in ACCEPT) / len(ACCEPT)
            in_a_all = sum(float((o_a[L]['peak_excl'] <= LIMIT).mean()) for L in ACCEPT) / len(ACCEPT)
            env_gain = (in_a_all > in_b_all + 1e-9 and in_a >= in_b - 1e-9)
            pk_gain = (in_a >= in_b - 1e-9 and in_a_all >= in_b_all - 1e-9
                       and ((0.5 * med_a + 0.5 * mean_a) < (0.5 * med_b + 0.5 * mean_b) or max_a < max_b - 1e-6))
            ok = (fails_a == 0) and (bump_a <= BL.BUMP_MAX) and (rail_a <= rail_cap_all) and (env_gain or pk_gain)
            if ok:
                lib[nm] = cand
            RD.log(f'peak-polish {nm:12s} {"ACCEPTED" if ok else "rejected"}: L98 med {med_b:.4e}->{med_a:.4e}, mean {mean_b:.4e}->{mean_a:.4e}, '
                   f'max {max_b:.4e}->{max_a:.4e}, tv {tv_b:.3f}->{tv_a:.3f}, in {in_b:.3f}->{in_a:.3f} (all {in_b_all:.3f}->{in_a_all:.3f}), '
                   f'fails={fails_a}, bump={bump_a:.3f}, rail={rail_a:.3f}')
            out_rep[nm] = dict(accepted=bool(ok), L98_med=(med_b, med_a), L98_mean=(mean_b, mean_a),
                               L98_max=(max_b, max_a), L98_in=(in_b, in_a), all_in=(in_b_all, in_a_all),
                               tv=(tv_b, tv_a), fails=fails_a, bump=bump_a, rail=rail_a)

    # Final verification across ALL 62 entries at L = (0, 28, L_ms)
    final = {f'{L * 1000:.0f}': verify_at(p, C, lib, names, L) for L in ACCEPT}
    for Lk, v in final.items():
        fx = {n: fails_ex(C, n, v[n]) for n in names if fails_ex(C, n, v[n])}
        bmax = max(v[n]['bump_max'] for n in names if C[n]['regime'] != 'R1d')
        RD.log(f'PEAK-POLISH FINAL L = {Lk} ms: failing {len(fx)} {fx}; bump max (non-R1d) {bmax:.3f}')

    r = json.load(open('library_v23.json'))
    for n in names:
        r['entries'][n]['gains'] = lib[n].tolist()
        r['entries'][n]['verify_delayed'] = {Lk: final[Lk][n] for Lk in final}
    prev_pp = r.get('peak_polish', {})
    merged_results = dict(prev_pp.get('results', {}))
    merged_results.update(out_rep)
    merged_targets = list(dict.fromkeys(prev_pp.get('targets', []) + targets))
    r['peak_polish'] = dict(L_ms=L_ms, targets=merged_targets,
                            results=merged_results, runtime_s=time.time() - T0)
    json.dump(r, open('library_v23.json', 'w'), indent=1)
    json.dump(dict(results=merged_results, final=final), open('peak_polish.json', 'w'), indent=1)
    RD.log(f'peak-polish done ({time.time() - T0:.0f}s)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--peak-polish', action='store_true')
    ap.add_argument('--L_ms', type=float, default=98.0)
    ap.add_argument('--targets', nargs='+', default=None)
    args = ap.parse_args()
    if args.peak_polish:
        peak_polish(args.L_ms, targets=args.targets)
        raise SystemExit(0)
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
