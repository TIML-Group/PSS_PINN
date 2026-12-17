"""
screen_unreachability9.py -- Q12 probe-based unreachability screening on all 1,000 9-bus
test scenarios (data_v29/meta.npz split == 3) under unified PlantV29 (TG_DIST = 0.2 s,
+/-1.0 pu rail on all 3 machines ACT = [True, True, True]).

Per C5 of 9bus-era2-spec.md: probe-based ONLY (no rigorous_power_deficit exists on 9-bus).
Certificates: 'reachable' (peak_excl <= 0.005 pu at L=0) vs 'evidence_max_authority_probe'.
Probes: R0_L0, library_v29_oracle_L0, 8 3-machine bang-bang rail-pinned corners,
and per-case 9-dim PID CMA-ES at L=0 on any remaining unresolved cases.
"""
import argparse
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from plant_v29 import ACT, H_STEP, LIMIT, N_D, NG, PLANT_TAG, RAIL, T_END, TG_DIST, actuator_hash  # noqa: E402
from sched_sim9 import make_plant, simulate_sched  # noqa: E402
from library9 import CMA, NDIM, gains_to_log, log_to_gains, scen_to_r1_name, family_r2  # noqa: E402


def load_test_scenarios(meta_path):
    md = np.load(meta_path)
    te = np.where(md['split'] == 3)[0]
    ty = md['y_type'][te]
    loc = md['meta_loc'][te]
    al = md['meta_alpha'][te]
    tf = md['y_t_fault'][te]
    tc = md['meta_t_clear'][te]
    names = list(md['lib_names'])
    scen = [
        dict(
            type={1: 'gen', 2: 'load', 3: 'line'}[int(ty[i])],
            loc=int(loc[i]),
            alpha=float(al[i]),
            t_fault=float(tf[i]),
            t_clear=float(tc[i]),
        )
        for i in range(len(te))
    ]
    return te, ty, loc, al, tf, tc, names, scen


@torch.no_grad()
def simulate_override_fault(p, scen, G3_np, override_mask, override_val, delay=0.0):
    """Exact PlantV29 / sched_sim9 step semantics at L = delay with optional rail-pinned
    override during [t_fault + delay, t_clear)."""
    c, dev, dt, h = p.c, p.device, p.dtype, H_STEP
    bt = p.batch(scen)
    B = bt['B']
    G3 = torch.as_tensor(np.asarray(G3_np), dtype=dt, device=dev) * p.act_g.unsqueeze(1)
    ov_m = torch.as_tensor(np.asarray(override_mask), dtype=torch.bool, device=dev) & p.act_g[:, :, 0].bool()
    ov_v = torch.clamp(torch.as_tensor(np.asarray(override_val), dtype=dt, device=dev), -p.rail, p.rail)
    Ps_ov = p.Pm0.unsqueeze(0) + ov_v

    t1 = bt['tf'] + delay
    t2 = torch.where(bt['no_clear'], torch.full_like(t1, 1e9), torch.maximum(bt['tc'], t1))
    t_start = float(np.floor(min(s['t_fault'] for s in scen) / 0.05) * 0.05)
    k0, n = int(round(t_start / h)), int(round(T_END / h))

    d = c.delta0.expand(B, NG).clone()
    w = torch.ones(B, NG, dtype=dt, device=dev)
    I = p.Pm0.expand(B, NG).clone()
    xf = torch.zeros(B, NG, dtype=dt, device=dev)
    Pm = p.Pm0.expand(B, NG).clone()
    Ps_prev = Pm.clone()
    d_trip = torch.zeros(B, NG, dtype=dt, device=dev)
    tg = getattr(p, 'tg_dist', TG_DIST)
    decay_half = math.exp(-0.5 * h / tg) if tg > 0 else 0.0
    decay_full = math.exp(-h / tg) if tg > 0 else 0.0
    lo, hi = p.lo, p.hi
    peak_x = torch.zeros(B, dtype=dt, device=dev)
    r_prev = torch.zeros(B, torch.long, device=dev)
    bidx = torch.arange(B, device=dev)

    for k in range(k0, n):
        t = k * h
        tm = t + 0.5 * h
        r = torch.where(t >= t2 - 1e-9, 2, torch.where(t >= t1 - 1e-9, 1, 0))
        g = G3[bidx, r]
        Kp, Ki, Kd = g[..., 0], g[..., 1], g[..., 2]
        faulted = (tm >= bt['tf']) & (tm < bt['tc'])
        e = 1.0 - w
        dterm = N_D * (e - xf)
        sw = (r != r_prev)
        if sw.any():
            Ipre = Ps_prev - Kp * e - Kd * dterm - h * Ki * e
            I = torch.where(sw.unsqueeze(1), torch.minimum(torch.maximum(Ipre, lo), hi), I)
        xf_n = xf + h * N_D * (e - xf)
        I_n = torch.minimum(torch.maximum(I + h * Ki * e, lo), hi)
        Ps_pid = torch.minimum(torch.maximum(Kp * e + I_n + Kd * dterm, lo), hi)
        pin_now = ov_m & (r == 1).unsqueeze(1) & faulted.unsqueeze(1)
        Ps = torch.where(pin_now, Ps_ov, Ps_pid)
        I_n = torch.where(pin_now, Ps, I_n)
        xf = xf_n
        I = I_n
        Pm = Ps
        Ps_prev = Ps
        r_prev = r

        u_trip = bt['trip'] * faulted.unsqueeze(1).to(dt)
        if tg > 0:
            d_trip_mid = u_trip + (d_trip - u_trip) * decay_half
            d_trip_end = u_trip + (d_trip - u_trip) * decay_full
        else:
            d_trip = u_trip
            d_trip_mid = u_trip
            d_trip_end = u_trip
        fm = faulted.view(B, 1, 1)
        M = torch.where(fm, bt['Mf'], p.M_pre)
        N = torch.where(fm, bt['Nf'], p.N_pre)
        k1d, k1w, _ = p._f(d, w, Pm - d_trip, M, N)
        k2d, k2w, _ = p._f(d + 0.5 * h * k1d, w + 0.5 * h * k1w, Pm - d_trip_mid, M, N)
        k3d, k3w, _ = p._f(d + 0.5 * h * k2d, w + 0.5 * h * k2w, Pm - d_trip_mid, M, N)
        k4d, k4w, _ = p._f(d + h * k3d, w + h * k3w, Pm - d_trip_end, M, N)
        d_trip = d_trip_end
        d = d + (h / 6.0) * (k1d + 2 * k2d + 2 * k3d + k4d)
        w = w + (h / 6.0) * (k1w + 2 * k2w + 2 * k3w + k4w)

        dx = (w - 1.0).abs().amax(1)
        peak_x = torch.maximum(peak_x, dx)

    return peak_x.cpu().numpy()


def per_case_cma_pid9_probe(p, scen_sub, g_r0, pop=12, gens=20):
    """Per-case 9-dim PID CMA-ES at L=0 (same 9-dim gains for R1 & R2)."""
    K = len(scen_sub)
    if K == 0:
        return np.array([], dtype=np.float64)
    es_list = [CMA(NDIM, seed=7000 + i, sigma0=0.6, pop=pop) for i in range(K)]
    for es in es_list:
        es.m = gains_to_log(g_r0)
    best_pk = np.full(K, np.inf, dtype=np.float64)
    g0_rep = np.broadcast_to(g_r0, (K * pop, NG, 3))
    sc_rep = [s for s in scen_sub for _ in range(pop)]
    for _ in range(gens):
        X_all = [es.ask() for es in es_list]
        G_list = [log_to_gains(x) for X in X_all for x in X]
        G_arr = np.stack(G_list, axis=0)
        G3 = np.stack([g0_rep, G_arr, G_arr], axis=1)
        pk = simulate_sched(p, sc_rep, G3, delay=0.0)['peak_excl'].reshape(K, pop)
        for i in range(K):
            es_list[i].tell(X_all[i], pk[i])
            best_pk[i] = min(best_pk[i], float(pk[i].min()))
    return best_pk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(HERE, 'data_v29', 'meta.npz'))
    ap.add_argument('--lib', default=os.path.join(HERE, 'library_v29.json'))
    ap.add_argument('--out', default=os.path.join(HERE, 'unreachability_q12_9.json'))
    ap.add_argument('--cma_pop', type=int, default=12)
    ap.add_argument('--cma_gens', type=int, default=20)
    args = ap.parse_args()

    t0 = time.time()
    p = make_plant()
    te, ty, loc, al, tf, tc, names, scen = load_test_scenarios(args.data)
    N = len(scen)
    LIB = json.load(open(args.lib))['entries']
    g_r0 = np.asarray(LIB['R0']['gains'], dtype=float)

    best_pk = np.full(N, np.inf, dtype=np.float64)
    best_strat = np.array(['none'] * N, dtype=object)

    def update_best(pk, strat, idx=None):
        nonlocal best_pk, best_strat
        if idx is None:
            m = pk < best_pk
            best_pk = np.where(m, pk, best_pk)
            best_strat = np.where(m, strat, best_strat)
        else:
            for j, k in enumerate(idx):
                if pk[j] < best_pk[k]:
                    best_pk[k] = pk[j]
                    best_strat[k] = strat

    # Probe 1: R0_L0
    G3_r0 = np.broadcast_to(g_r0, (N, 3, NG, 3)).copy()
    pk_r0 = simulate_sched(p, scen, G3_r0, delay=0.0)['peak_excl']
    update_best(pk_r0, 'R0_L0')
    print(f'[1/3] R0_L0 unresolved: {int((best_pk > LIMIT).sum())}/{N} ({time.time() - t0:.1f}s)', flush=True)

    # Probe 2: library_v29_oracle_L0
    G_orc = np.zeros((N, 3, NG, 3), dtype=np.float64)
    for i, s in enumerate(scen):
        r1 = scen_to_r1_name(s)
        r2 = family_r2(r1)
        G_orc[i, 0] = g_r0
        G_orc[i, 1] = np.asarray(LIB[r1]['gains'], dtype=float)
        G_orc[i, 2] = np.asarray(LIB[r2]['gains'], dtype=float)
    pk_orc = simulate_sched(p, scen, G_orc, delay=0.0)['peak_excl']
    update_best(pk_orc, 'library_v29_oracle_L0')
    print(f'[2/3] oracle_L0 unresolved: {int((best_pk > LIMIT).sum())}/{N} ({time.time() - t0:.1f}s)', flush=True)

    # Probe 3: 8 3-machine bang-bang rail-pinned corners at L=0 on remaining unresolved
    unres = np.where(best_pk > LIMIT)[0]
    if len(unres) > 0:
        sc_u = [scen[i] for i in unres]
        G_u = G_orc[unres]
        ov_mask = np.ones((len(unres), NG), dtype=bool)
        for signs in itertools.product([-1.0, 1.0], repeat=NG):
            ov_val = np.broadcast_to(np.asarray(signs, dtype=float) * RAIL, (len(unres), NG))
            pk_bb = simulate_override_fault(p, sc_u, G_u, ov_mask, ov_val, delay=0.0)
            tag = 'bb_' + ''.join('+' if s > 0 else '-' for s in signs) + '_L0'
            update_best(pk_bb, tag, unres)
        unres = np.where(best_pk > LIMIT)[0]
        print(f'      After 8 bang-bang corners: {len(unres)}/{N} unresolved ({time.time() - t0:.1f}s)', flush=True)

    # Probe 4: per-case 9-dim PID CMA-ES at L=0
    if len(unres) > 0:
        print(f'[3/3] Per-case 9-dim PID CMA-ES at L=0 on {len(unres)} cases...', flush=True)
        pk_cma = per_case_cma_pid9_probe(p, [scen[i] for i in unres], g_r0, pop=args.cma_pop, gens=args.cma_gens)
        update_best(pk_cma, 'per_case_pid9_L0', unres)
        unres = np.where(best_pk > LIMIT)[0]
        print(f'      After per-case PID9 CMA-ES: {len(unres)}/{N} unresolved ({time.time() - t0:.1f}s)', flush=True)

    cases = []
    for i in range(N):
        cert = 'reachable' if best_pk[i] <= LIMIT else 'evidence_max_authority_probe'
        cases.append(dict(
            te=int(te[i]),
            typ=int(ty[i]),
            type=scen[i]['type'],
            loc=int(loc[i]),
            alpha=float(al[i]),
            t_fault=float(tf[i]),
            t_clear=float(tc[i]),
            cert_type=cert,
            probe_peak=float(best_pk[i]),
            probe_strategy=str(best_strat[i]),
        ))

    certs = np.array([c['cert_type'] for c in cases], dtype=object)
    groups = {
        'gen runback': (ty == 1),
        'load': (ty == 2),
        'line': (ty == 3),
        'all (1,000)': np.ones(N, dtype=bool),
    }
    summary = {}
    for gname, m in groups.items():
        summary[gname] = dict(
            n_total=int(m.sum()),
            n_evidence=int((m & (certs == 'evidence_max_authority_probe')).sum()),
            n_reachable=int((m & (certs == 'reachable')).sum()),
        )

    out_obj = dict(
        spec='Q12 probe-based unreachability screening (9-bus unified PlantV29, TG_DIST=0.2s, +/-1.0 pu rail on G1-G3)',
        plant=PLANT_TAG,
        actuator_hash=actuator_hash(rail=RAIL, rate=float('inf'), gen_mode='v13', tg_dist=TG_DIST),
        tg_dist=TG_DIST,
        rail=RAIL,
        limit=LIMIT,
        act=list(ACT),
        runtime_s=float(time.time() - t0),
        summary=summary,
        cases=cases,
    )
    json.dump(out_obj, open(args.out, 'w', encoding='utf-8'), indent=1)
    print(f'Saved {args.out} in {time.time() - t0:.1f}s', flush=True)
    for gname, st in summary.items():
        print(f"  {gname:14s}: total={st['n_total']:4d} | evi={st['n_evidence']:3d} | reach={st['n_reachable']:4d}", flush=True)


if __name__ == '__main__':
    main()
