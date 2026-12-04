"""
screen_unreachability.py -- Q12 per-case unreachability screening on all 1,200 test scenarios
(data_v2/meta.npz split == 3: 1,000 main + 200 alpha = 1 disconnections) under the unified Q10
(TG_DIST = 0.2 s on connected alpha < 1 gen runbacks, lag-free alpha = 1 disconnections) and
strict +/-1.0 pu pre-dynamics rail on G1/G2 only (ACT = [True, True, False, False, False, False],
condensers G3-G6 unactuated with Pm == 0 identically).

Certificates assigned per test case (matching PINN_Wiki specs/pid-scheduling-answers.md Q12):
  1. 'rigorous_power_deficit':
       Algebraic steady-state power-balance proof: total maximum attainable active power of all
       connected actuated units (sum_{j in live & act} (Pm0_j + rail)) < pre-fault total load
       (sum_j Pm0_j). For IEEE 30-bus G1/G2-only, losing G1 permanently (alpha = 1, loc = 1)
       leaves G2 max = 0.46 + 1.0 = 1.46 pu < 3.0376 pu (-1.5776 pu permanent deficit) =>
       frequency ramps without bound under any admissible waveform.
  2. 'reachable':
       At least one admissible zero-delay (L = 0) controller / P_set(t) waveform within the
       strict +/-1.0 pu rail on G1/G2 achieves peak_excl <= LIMIT (0.005 pu) over [0, T_END].
  3. 'evidence_max_authority_probe':
       Strong empirical evidence (NOT a formal proof): all zero-delay probes -- R0, library_v23
       oracle, zero-gain, diverse PID bank, bang-bang rail-pinned strategies, per-case 12-dim
       CMA-ES (R1, R2) PID, and per-case CMA-ES piecewise-linear P_set(t) within +/-1.0 pu --
       remain strictly above LIMIT (0.005 pu).

Writes unreachability_q12.json (aligned to data_v2/meta.npz split == 3 and cmp_era2/records.npz).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from plant_v2 import ACT, H_STEP, LIMIT, N_D, NG, RAIL, T_END, TG_DIST, PlantV2, actuator_hash
from sched_sim import make_plant, simulate_sched
from tune_anchors import CMA

HERE = os.path.dirname(os.path.abspath(__file__))


def load_test_scenarios(meta_path):
    md = np.load(meta_path)
    te = np.where(md['split'] == 3)[0]
    ty = md['y_type'][te]
    loc = md['meta_loc'][te]
    al = md['meta_alpha'][te]
    blk = md['block'][te]
    tf = md['y_t_fault'][te]
    tc = md['meta_t_clear'][te]
    names = list(md['lib_names'])
    scen = [
        dict(
            type={1: 'gen', 2: 'load', 3: 'line'}[int(ty[i])],
            loc=int(loc[i]),
            alpha=float(al[i]),
            t_fault=float(tf[i]),
            t_clear=(float(tc[i]) if blk[i] == 0 else float(tf[i]) + 1.0),
        )
        for i in range(len(te))
    ]
    return te, ty, loc, al, blk, tf, tc, names, scen


def rigorous_deficit_check(p, scen):
    """Exact steady-state power balance check after any permanent disconnection.
    Returns (is_deficit_bool_array, deficit_pu_array)."""
    Pm0 = p.Pm0.cpu().numpy()
    total_pre = float(Pm0.sum())
    act_mask = np.asarray(ACT, dtype=bool)
    is_def = np.zeros(len(scen), dtype=bool)
    deficit = np.zeros(len(scen), dtype=np.float64)
    for b, s in enumerate(scen):
        if s['type'] == 'gen' and s['alpha'] >= 1.0 - 1e-12:
            live_act = act_mask.copy()
            live_act[s['loc'] - 1] = False
            max_gen = float((Pm0[live_act] + p.rail).sum())
            diff = max_gen - total_pre
            if diff < -1e-9:
                is_def[b] = True
                deficit[b] = diff
    return is_def, deficit


def lib_entry_names(s):
    if s['type'] == 'line':
        return f"R1_line_{s['loc']}", 'R2_line'
    if s['type'] == 'load':
        return f"R1_load_{s['loc']}", 'R2_load'
    if s['alpha'] >= 1.0 - 1e-12:
        return f"R1d_G{s['loc']}", 'R0'
    return f"R1_runback_G{s['loc']}", f"R2_runback_G{s['loc']}"


@torch.no_grad()
def simulate_override_fault(p, scen, G3_np, override_mask, override_val, delay=0.0):
    """Exact PlantV2 / sched_sim step semantics with L = delay and an optional fault-window
    rail-pinned override on selected machines:
      override_mask: (B, NG) bool -- which machines are pinned during [t_fault + delay, t_clear)
      override_val : (B, NG) float -- target P_set deviation from Pm0 (clamped to [-rail, +rail])
    After clearing, PID (G3[:, 2]) resumes with bumpless preload from Ps_prev."""
    c, dev, dt, h = p.c, p.device, p.dtype, H_STEP
    bt = p.batch(scen)
    B = bt['B']
    G3 = torch.as_tensor(np.asarray(G3_np), dtype=dt, device=dev) * p.act_g.unsqueeze(1)
    ov_m = torch.as_tensor(np.asarray(override_mask), dtype=torch.bool, device=dev) & p.act_g[:, :, 0].bool()
    ov_v = torch.clamp(torch.as_tensor(np.asarray(override_val), dtype=dt, device=dev), -p.rail, p.rail)
    Ps_ov = p.Pm0.unsqueeze(0) + ov_v

    t1 = bt['tf'] + delay
    t2 = torch.where(bt['dead'].any(1), torch.full_like(t1, 1e9), torch.maximum(bt['tc'], t1))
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
    r_prev = torch.zeros(B, dtype=torch.long, device=dev)
    bidx = torch.arange(B, device=dev)

    for k in range(k0, n):
        t = k * h
        tm = t + 0.5 * h
        r = torch.where(t >= t2 - 1e-9, 2, torch.where(t >= t1 - 1e-9, 1, 0))
        g = G3[bidx, r]
        Kp, Ki, Kd = g[..., 0], g[..., 1], g[..., 2]
        faulted = (tm >= bt['tf']) & (tm < bt['tc'])
        fz = bt['frozen'] & faulted.unsqueeze(1)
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
        xf = torch.where(fz, xf, xf_n)
        I = torch.where(fz, I, I_n)
        Pm = torch.where(fz, Pm, Ps)
        Ps_prev = torch.where(fz, Ps_prev, Ps)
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
        live = (~(bt['dead'] & faulted.unsqueeze(1))).to(dt)
        k1d, k1w, _ = p._f(d, w, Pm - d_trip, M, N)
        k2d, k2w, _ = p._f(d + 0.5 * h * k1d, w + 0.5 * h * k1w, Pm - d_trip_mid, M, N)
        k3d, k3w, _ = p._f(d + 0.5 * h * k2d, w + 0.5 * h * k2w, Pm - d_trip_mid, M, N)
        k4d, k4w, _ = p._f(d + h * k3d, w + h * k3w, Pm - d_trip_end, M, N)
        d_trip = d_trip_end
        d = d + live * (h / 6.0) * (k1d + 2 * k2d + 2 * k3d + k4d)
        w = w + live * (h / 6.0) * (k1w + 2 * k2w + 2 * k3w + k4w)

        adev = (w - 1.0).abs()
        post = bt['own'] & (tm >= bt['tf']).unsqueeze(1)
        dx = torch.where(post, torch.zeros_like(adev), adev).amax(1)
        peak_x = torch.maximum(peak_x, dx)

    return peak_x.cpu().numpy()


@torch.no_grad()
def simulate_piecewise_pset(p, scen, U_knots, g_post_np):
    """Direct admissible P_set(t) waveform probe within +/-1.0 pu on G1/G2 from t_fault through
    t_clear + 0.3 s (knots normalized over [0, dur + 0.3]), followed by bumpless handoff to
    g_post_np PID (e.g. R0 or library R2) so post-clearing equilibrium settles cleanly."""
    c, dev, dt, h = p.c, p.device, p.dtype, H_STEP
    bt = p.batch(scen)
    B = bt['B']
    K = U_knots.shape[1]
    Uk = torch.clamp(torch.as_tensor(U_knots, dtype=dt, device=dev), -1.0, 1.0) * p.rail
    g_post = torch.as_tensor(np.asarray(g_post_np), dtype=dt, device=dev) * p.act_g  # (B, NG, 3)
    s_grid = torch.linspace(0.0, 1.0, K, dtype=dt, device=dev)
    t_ol_end = torch.where(bt['dead'].any(1), torch.full_like(bt['tf'], T_END + 1.0), bt['tc'] + 0.3)
    ol_dur = (t_ol_end - bt['tf']).clamp_min(1e-3)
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
    was_ol = torch.zeros(B, dtype=torch.bool, device=dev)
    bidx = torch.arange(B, device=dev)

    Kp, Ki, Kd = g_post[..., 0], g_post[..., 1], g_post[..., 2]
    for k in range(k0, n):
        t = k * h
        tm = t + 0.5 * h
        faulted = (tm >= bt['tf']) & (tm < bt['tc'])
        fz = bt['frozen'] & faulted.unsqueeze(1)
        in_ol = (tm >= bt['tf']) & (tm < t_ol_end)
        e = 1.0 - w
        dterm = N_D * (e - xf)

        # Bumpless handoff when exiting open-loop window into g_post PID
        handoff = was_ol & (~in_ol)
        if handoff.any():
            Ipre = Ps_prev - Kp * e - Kd * dterm - h * Ki * e
            I = torch.where(handoff.unsqueeze(1), torch.minimum(torch.maximum(Ipre, lo), hi), I)

        xf_n = xf + h * N_D * (e - xf)
        I_n = torch.minimum(torch.maximum(I + h * Ki * e, lo), hi)
        Ps_pid = torch.minimum(torch.maximum(Kp * e + I_n + Kd * dterm, lo), hi)

        # Open-loop piecewise-linear P_set on G1/G2 during [t_fault, t_ol_end)
        Ps_ol = p.Pm0.unsqueeze(0).expand(B, NG).clone()
        if in_ol.any():
            s_t = torch.clamp((tm - bt['tf']) / ol_dur, 0.0, 1.0)
            idx_hi = torch.searchsorted(s_grid, s_t).clamp(1, K - 1)
            idx_lo = idx_hi - 1
            alpha_k = ((s_t - s_grid[idx_lo]) / (s_grid[idx_hi] - s_grid[idx_lo]).clamp_min(1e-9)).unsqueeze(1)
            u_interp = (1.0 - alpha_k) * Uk[bidx, idx_lo] + alpha_k * Uk[bidx, idx_hi]
            Ps_ol[:, :2] = torch.clamp(p.Pm0[:2].unsqueeze(0) + u_interp, lo[:2].unsqueeze(0), hi[:2].unsqueeze(0))

        Ps = torch.where(in_ol.unsqueeze(1), Ps_ol, Ps_pid)
        I_n = torch.where(in_ol.unsqueeze(1), Ps, I_n)
        xf = torch.where(fz, xf, xf_n)
        I = torch.where(fz, I, I_n)
        Pm = torch.where(fz, Pm, Ps)
        Ps_prev = torch.where(fz, Ps_prev, Ps)
        was_ol = in_ol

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
        live = (~(bt['dead'] & faulted.unsqueeze(1))).to(dt)
        k1d, k1w, _ = p._f(d, w, Pm - d_trip, M, N)
        k2d, k2w, _ = p._f(d + 0.5 * h * k1d, w + 0.5 * h * k1w, Pm - d_trip_mid, M, N)
        k3d, k3w, _ = p._f(d + 0.5 * h * k2d, w + 0.5 * h * k2w, Pm - d_trip_mid, M, N)
        k4d, k4w, _ = p._f(d + h * k3d, w + h * k3w, Pm - d_trip_end, M, N)
        d_trip = d_trip_end
        d = d + live * (h / 6.0) * (k1d + 2 * k2d + 2 * k3d + k4d)
        w = w + live * (h / 6.0) * (k1w + 2 * k2w + 2 * k3w + k4w)

        adev = (w - 1.0).abs()
        post = bt['own'] & (tm >= bt['tf']).unsqueeze(1)
        dx = torch.where(post, torch.zeros_like(adev), adev).amax(1)
        peak_x = torch.maximum(peak_x, dx)

    return peak_x.cpu().numpy()


def per_case_cma_pid_probe(p, scen_sub, g18, pop=16, gens=30, seed=20261203):
    """Per-case 12-dim (R1_G12, R2_G12) log-gain CMA-ES at L = 0 for unresolved cases."""
    B = len(scen_sub)
    if B == 0:
        return np.zeros(0), []
    LO = np.full(12, -8.0)
    HI = np.array([8.5, 8.5, 6.2] * 4)
    v_r0 = np.log(np.maximum(np.r_[g18[0], g18[1]], 1e-2))
    v_r0[2] = max(v_r0[2], np.log(10.0))
    init_m = np.r_[v_r0, v_r0]

    es_list = [CMA(12, seed + i * 7, sigma0=1.5, pop=pop) for i in range(B)]
    for es in es_list:
        es.m = init_m.copy()
    best_pk = np.full(B, np.inf)
    best_v = np.tile(init_m, (B, 1))

    for gen in range(gens):
        X = np.stack([es.ask() for es in es_list])  # (B, pop, 12)
        S_rep = [s for s in scen_sub for _ in range(pop)]
        G3_all = np.zeros((B * pop, 3, NG, 3), dtype=np.float64)
        G3_all[:, 0] = g18
        for i in range(B):
            for m in range(pop):
                v = np.clip(X[i, m], LO, HI)
                e = np.exp(v)
                idx = i * pop + m
                G3_all[idx, 1, 0], G3_all[idx, 1, 1] = e[0:3], e[3:6]
                G3_all[idx, 2, 0], G3_all[idx, 2, 1] = e[6:9], e[9:12]
        pk = simulate_sched(p, S_rep, G3_all, delay=0.0)['peak_excl'].reshape(B, pop)
        for i, es in enumerate(es_list):
            es.tell(X[i], pk[i])
            bi = int(np.argmin(pk[i]))
            if pk[i, bi] < best_pk[i]:
                best_pk[i] = float(pk[i, bi])
                best_v[i] = X[i, bi].copy()
        if gen % 5 == 0 or gen == gens - 1:
            print(f'      PID CMA gen {gen:2d}/{gens}: <=LIMIT {int((best_pk <= LIMIT).sum())}/{B}', flush=True)
    return best_pk, best_v


def per_case_cma_pset_probe(p, scen_sub, g_post_sub, pop=16, gens=25, seed=20261299):
    """Per-case 16-dim piecewise-linear admissible P_set(t) waveform probe in [-1, 1] rail
    over [t_fault, t_clear + 0.3 s] (8 knots x 2 active machines), followed by g_post_sub PID."""
    B = len(scen_sub)
    if B == 0:
        return np.zeros(0)
    K = 8
    dim = 2 * K
    es_list = [CMA(dim, seed + i * 11, sigma0=0.6, pop=pop) for i in range(B)]
    for i, s in enumerate(scen_sub):
        if s['type'] == 'gen':
            es_list[i].m = np.full(dim, 0.7)
    g_post_rep = np.repeat(g_post_sub, pop, axis=0)
    best_pk = np.full(B, np.inf)
    for gen in range(gens):
        X = np.stack([es.ask() for es in es_list])  # (B, pop, 16)
        S_rep = [s for s in scen_sub for _ in range(pop)]
        U = np.tanh(X.reshape(B * pop, K, 2))
        pk = simulate_piecewise_pset(p, S_rep, U, g_post_rep).reshape(B, pop)
        for i, es in enumerate(es_list):
            es.tell(X[i], pk[i])
            bi = int(np.argmin(pk[i]))
            if pk[i, bi] < best_pk[i]:
                best_pk[i] = float(pk[i, bi])
        if gen % 5 == 0 or gen == gens - 1:
            print(f'      Pset CMA gen {gen:2d}/{gens}: <=LIMIT {int((best_pk <= LIMIT).sum())}/{B}', flush=True)
    return best_pk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--lib', default=os.path.join(HERE, 'library_v23.json'))
    ap.add_argument('--meta', default=os.path.join(HERE, 'data_v2', 'meta.npz'))
    ap.add_argument('--out', default=os.path.join(HERE, 'unreachability_q12.json'))
    ap.add_argument('--cma_gens', type=int, default=30)
    ap.add_argument('--cma_pop', type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    p = make_plant(device=args.device)
    te, ty, loc, al, blk, tf, tc, names, scen = load_test_scenarios(args.meta)
    N = len(scen)
    LIB = json.load(open(args.lib, encoding='utf-8'))['entries']
    g18 = np.array(LIB['R0']['gains'], dtype=np.float64)

    # 1. Rigorous algebraic power-balance deficit certificate
    is_rig, rig_deficit = rigorous_deficit_check(p, scen)
    print(f'[1/4] Rigorous power-deficit cases: {int(is_rig.sum())}/{N} ({time.time() - t0:.1f}s)', flush=True)

    best_pk = np.full(N, np.inf, dtype=np.float64)
    best_strat = np.array(['none'] * N, dtype=object)

    def update_best(pk_arr, strat_name, idx_mask=None):
        if idx_mask is None:
            better = pk_arr < best_pk
            best_pk[better] = pk_arr[better]
            best_strat[better] = strat_name
        else:
            for j, i in enumerate(idx_mask):
                if pk_arr[j] < best_pk[i]:
                    best_pk[i] = float(pk_arr[j])
                    best_strat[i] = strat_name

    # 2. Zero-delay (L = 0) R0 + library_v23 oracle across all 1,200 cases in ONE stacked GPU batch
    G_oracle = np.zeros((N, 3, NG, 3), dtype=np.float64)
    G_oracle[:, 0] = g18
    for i, s in enumerate(scen):
        r1k, r2k = lib_entry_names(s)
        G_oracle[i, 1] = np.array(LIB[r1k]['gains'], dtype=np.float64)
        G_oracle[i, 2] = np.array(LIB[r2k]['gains'], dtype=np.float64)

    G0_all = np.broadcast_to(g18, (N, 3, NG, 3)).copy()
    pk_r0_or = simulate_sched(p, scen + scen, np.concatenate([G0_all, G_oracle], 0), delay=0.0)['peak_excl']
    update_best(pk_r0_or[:N], 'R0_L0')
    update_best(pk_r0_or[N:], 'library_v23_oracle_L0')
    print(f'[2/4] L=0 R0 + library_v23 oracle done: <=LIMIT {int((~is_rig & (best_pk <= LIMIT)).sum())}/{int((~is_rig).sum())} ({time.time() - t0:.1f}s)', flush=True)

    # 3. Stacked PID-bank + bang-bang rail-pinned max-authority probes on all cases with best_pk > LIMIT
    cand_idx = np.where(best_pk > LIMIT)[0]
    g_zero = np.zeros((NG, 3), dtype=np.float64)
    pid_bank = [
        ('zero_0_0_0', g_zero, g_zero),
        ('soft_10_2_2', np.array([[10, 2, 2], [10, 2, 2], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]], float), None),
        ('soft_30_1_5', np.array([[30, 1, 5], [30, 1, 5], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]], float), None),
        ('damped_500_20_100', np.array([[500, 20, 100], [500, 20, 100], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]], float), None),
        ('stiff_2000_500_80', np.array([[2000, 500, 80], [2000, 500, 80], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]], float), None),
        ('max_4000_2000_200', np.array([[4000, 2000, 200], [4000, 2000, 200], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]], float), None),
        ('g1stiff_g2soft', np.array([[3000, 1000, 50], [20, 5, 20], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]], float), None),
        ('g1soft_g2stiff', np.array([[20, 5, 20], [3000, 1000, 100], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]], float), None),
    ]
    if len(cand_idx) > 0:
        sc_c = [scen[i] for i in cand_idx]
        Bc = len(sc_c)
        S_bank, G_bank = [], []
        for bname, g1b, g2b in pid_bank:
            gb2 = g1b if g2b is None else g2b
            S_bank.extend(sc_c)
            G_bank.append(np.stack([np.broadcast_to(g18, (Bc, NG, 3)),
                                    np.broadcast_to(g1b, (Bc, NG, 3)),
                                    np.broadcast_to(gb2, (Bc, NG, 3))], 1))
        pk_bank = simulate_sched(p, S_bank, np.concatenate(G_bank, 0), delay=0.0)['peak_excl']
        for j, (bname, _, _) in enumerate(pid_bank):
            update_best(pk_bank[j * Bc:(j + 1) * Bc], bname + '_L0', cand_idx)

        bb_configs = [
            ('bb_G1pos_G2pos_L0', [True, True, False, False, False, False], [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            ('bb_G1pos_G2pid_L0', [True, False, False, False, False, False], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            ('bb_G1pid_G2pos_L0', [False, True, False, False, False, False], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            ('bb_G1neg_G2neg_L0', [True, True, False, False, False, False], [-1.0, -1.0, 0.0, 0.0, 0.0, 0.0]),
            ('bb_G1pos_G2neg_L0', [True, True, False, False, False, False], [1.0, -1.0, 0.0, 0.0, 0.0, 0.0]),
            ('bb_G1neg_G2pos_L0', [True, True, False, False, False, False], [-1.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
        ]
        S_bb, G_bb, M_bb, V_bb = [], [], [], []
        for bb_nm, m_vec, v_vec in bb_configs:
            S_bb.extend(sc_c)
            G_bb.append(G_oracle[cand_idx])
            M_bb.append(np.broadcast_to(np.array(m_vec, bool), (Bc, NG)))
            V_bb.append(np.broadcast_to(np.array(v_vec, float), (Bc, NG)))
        pk_bb = simulate_override_fault(p, S_bb, np.concatenate(G_bb, 0),
                                        np.concatenate(M_bb, 0), np.concatenate(V_bb, 0), delay=0.0)
        for j, (bb_nm, _, _) in enumerate(bb_configs):
            update_best(pk_bb[j * Bc:(j + 1) * Bc], bb_nm, cand_idx)
    print(f'[3/4] L=0 PID-bank + bang-bang probes done ({len(cand_idx)} cases): <=LIMIT {int((~is_rig & (best_pk <= LIMIT)).sum())}/{int((~is_rig).sum())} ({time.time() - t0:.1f}s)', flush=True)

    # 4. Per-case CMA-ES (12-dim R1+R2 PID, plus 16-dim piecewise P_set(t)) on all unresolved non-rigorous cases!
    unres = np.where((~is_rig) & (best_pk > LIMIT))[0]
    print(f'[4/4] Running per-case L=0 CMA-ES probes on {len(unres)} unresolved non-rigorous cases...', flush=True)
    if len(unres) > 0:
        sc_un = [scen[i] for i in unres]
        pk_pid, _ = per_case_cma_pid_probe(p, sc_un, g18, pop=args.cma_pop, gens=args.cma_gens)
        update_best(pk_pid, 'per_case_pid_L0', unres)
        still = np.where((~is_rig) & (best_pk > LIMIT))[0]
        print(f'      After per-case PID CMA-ES: {len(still)} still > LIMIT ({time.time() - t0:.1f}s)', flush=True)
        if len(still) > 0:
            g_post_still = G_oracle[still, 2]
            pk_pset = per_case_cma_pset_probe(p, [scen[i] for i in still], g_post_still, pop=args.cma_pop, gens=args.cma_gens)
            update_best(pk_pset, 'per_case_pset_opt_L0', still)
            still2 = np.where((~is_rig) & (best_pk > LIMIT))[0]
            print(f'      After per-case piecewise P_set(t) CMA-ES: {len(still2)} still > LIMIT ({time.time() - t0:.1f}s)', flush=True)

    # Assign final Q12 certificates
    cases = []
    for i in range(N):
        if is_rig[i]:
            cert = 'rigorous_power_deficit'
        elif best_pk[i] <= LIMIT:
            cert = 'reachable'
        else:
            cert = 'evidence_max_authority_probe'
        cases.append(dict(
            te=int(te[i]),
            typ=int(ty[i]),
            type=scen[i]['type'],
            loc=int(loc[i]),
            alpha=float(al[i]),
            block=int(blk[i]),
            t_fault=float(tf[i]),
            t_clear=float(tc[i]),
            cert_type=cert,
            probe_peak=float(best_pk[i]),
            probe_strategy=str(best_strat[i]),
            power_deficit_pu=(float(rig_deficit[i]) if is_rig[i] else 0.0),
        ))

    # Build group summary
    certs = np.array([c['cert_type'] for c in cases], dtype=object)
    groups = {
        'main (1,000)': blk == 0,
        'gen runback': (blk == 0) & (ty == 1),
        'load': (blk == 0) & (ty == 2),
        'line': (blk == 0) & (ty == 3),
        'alpha=1 G1': (blk == 1) & (loc == 1),
        'alpha=1 G2': (blk == 1) & (loc == 2),
        'all (1,200)': np.ones(N, dtype=bool),
    }
    summary = {}
    for gname, m in groups.items():
        summary[gname] = dict(
            n_total=int(m.sum()),
            n_rigorous=int((m & (certs == 'rigorous_power_deficit')).sum()),
            n_evidence=int((m & (certs == 'evidence_max_authority_probe')).sum()),
            n_reachable=int((m & (certs == 'reachable')).sum()),
        )

    out_obj = dict(
        spec='Q12 per-case unreachability screening under unified Q10 (TG_DIST=0.2s) + +/-1.0 pu rail (G1/G2 only)',
        plant='v2-nogov-g12',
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
        print(f"  {gname:14s}: total={st['n_total']:4d} | rig={st['n_rigorous']:3d} | evi={st['n_evidence']:3d} | reach={st['n_reachable']:4d}", flush=True)


if __name__ == '__main__':
    main()
