"""
sched_sim9.py -- scheduled-PID simulator (batched, torch) for the unified 9-bus plant.

Port of era2_sched_pid/bus_30_g12/sched_sim.py to PlantV29 (NG = 3, ACT = [True, True, True],
rail = 1.0, rate = inf, TG_DIST = 0.2 s on connected gen runback).
"""
import math
import numpy as np
import torch

from plant_v29 import PlantV29, NG, LIMIT, H_STEP, N_D, T_END

BAND = 1e-3


def make_plant(device='cuda'):
    return PlantV29(device=device, rail=1.0, rate=float('inf'), gen_mode='v13')


def switch_times(scen, delay=0.0):
    t1 = np.array([float(s['t_fault']) + delay for s in scen])
    t2 = np.array([float(s['t_clear']) for s in scen])
    return t1, t2


@torch.no_grad()
def simulate_sched(p, scen, G3, delay=0.0, record=False, rec_every=10, t_start=None, t_sw=None):
    c, dev, dt, h = p.c, p.device, p.dtype, H_STEP
    bt = p.batch(scen); B = bt['B']
    G3 = torch.as_tensor(np.asarray(G3), dtype=dt, device=dev) * p.act_g.unsqueeze(1)
    t1, t2 = switch_times(scen, delay) if t_sw is None else (np.asarray(t_sw[0], float), np.asarray(t_sw[1], float))
    t1 = torch.as_tensor(t1, dtype=dt, device=dev); t2 = torch.as_tensor(t2, dtype=dt, device=dev)
    if t_start is None:
        t_start = float(np.floor(min(float(s['t_fault']) for s in scen) / 0.05) * 0.05)
    k0, n = int(round(t_start / h)), int(round(T_END / h))
    d = c.delta0.expand(B, NG).clone(); w = torch.ones(B, NG, dtype=dt, device=dev)
    I = p.Pm0.expand(B, NG).clone(); xf = torch.zeros(B, NG, dtype=dt, device=dev)
    Pm = p.Pm0.expand(B, NG).clone(); Ps_prev = Pm.clone()
    d_trip = torch.zeros(B, NG, dtype=dt, device=dev)
    decay_half = math.exp(-0.5 * h / p.tg_dist) if p.tg_dist > 0 else 0.0
    decay_full = math.exp(-h / p.tg_dist) if p.tg_dist > 0 else 0.0
    lo, hi = p.lo, p.hi
    peak = torch.zeros(B, dtype=dt, device=dev); peak_x = peak.clone(); tv = peak.clone()
    le_x = peak.clone(); rail = peak.clone(); bump = peak.clone(); dps_ord = peak.clone(); rail_x = peak.clone()
    bump1 = peak.clone(); bump2 = peak.clone()
    r_prev = torch.zeros(B, dtype=torch.long, device=dev)
    bidx = torch.arange(B, device=dev)
    rec = {'t': [], 'w': [], 'Pm': [], 'd': [], 'Pmech': []} if record else None
    if record and k0 == 0:
        rec['t'].append(0.0); rec['w'].append(w.clone()); rec['Pm'].append(Pm.clone())
        rec['d'].append(d.clone()); rec['Pmech'].append(Pm.clone())
    for k in range(k0, n):
        t = k * h; tm = t + 0.5 * h
        r = torch.where(t >= t2 - 1e-9, 2, torch.where(t >= t1 - 1e-9, 1, 0))
        g = G3[bidx, r]
        Kp, Ki, Kd = g[..., 0], g[..., 1], g[..., 2]
        faulted = (tm >= bt['tf']) & (tm < bt['tc'])
        fz = bt['frozen'] & faulted.unsqueeze(1)
        e = 1.0 - w
        dterm = N_D * (e - xf)
        sw = (r != r_prev) & (G3[bidx, r] != G3[bidx, r_prev]).flatten(1).any(1)
        if sw.any():
            Ipre = Ps_prev - Kp * e - Kd * dterm - h * Ki * e
            I = torch.where(sw.unsqueeze(1), torch.minimum(torch.maximum(Ipre, lo), hi), I)
        xf_n = xf + h * N_D * (e - xf)
        I_n = torch.minimum(torch.maximum(I + h * Ki * e, lo), hi)
        Ps_raw = Kp * e + I_n + Kd * dterm
        Ps = torch.minimum(torch.maximum(Ps_raw, lo), hi)
        live_m = ~fz
        rail = rail + ((Ps != Ps_raw) & live_m).any(1).to(dt)
        rail_x = rail_x + ((Ps != Ps_raw) & live_m & ~bt['own']).any(1).to(dt)
        dps = torch.where(live_m, (Ps - Ps_prev).abs(), torch.zeros_like(Ps)).amax(1)
        bump = torch.where(sw, torch.maximum(bump, dps), bump)
        bump1 = torch.where(sw & (r == 1), torch.maximum(bump1, dps), bump1)
        bump2 = torch.where(sw & (r == 2), torch.maximum(bump2, dps), bump2)
        dps_ord = torch.where(~sw & (k > k0), torch.maximum(dps_ord, dps), dps_ord)
        xf = torch.where(fz, xf, xf_n); I = torch.where(fz, I, I_n)
        Pm_new = torch.where(fz, Pm, Ps)
        tv = tv + (Pm_new - Pm).abs().sum(1); Pm = Pm_new
        Ps_prev = torch.where(fz, Ps_prev, Ps); r_prev = r
        u_trip = bt['trip'] * faulted.unsqueeze(1).to(dt)
        if p.tg_dist > 0:
            d_trip_mid = u_trip + (d_trip - u_trip) * decay_half
            d_trip_end = u_trip + (d_trip - u_trip) * decay_full
        else:
            d_trip = u_trip; d_trip_mid = u_trip; d_trip_end = u_trip
        fm = faulted.view(B, 1, 1)
        M = torch.where(fm, bt['Mf'], p.M_pre); N = torch.where(fm, bt['Nf'], p.N_pre)
        live = (~(bt['dead'] & faulted.unsqueeze(1))).to(dt)
        k1d, k1w, _ = p._f(d, w, Pm - d_trip, M, N)
        k2d, k2w, _ = p._f(d + 0.5 * h * k1d, w + 0.5 * h * k1w, Pm - d_trip_mid, M, N)
        k3d, k3w, _ = p._f(d + 0.5 * h * k2d, w + 0.5 * h * k2w, Pm - d_trip_mid, M, N)
        k4d, k4w, _ = p._f(d + h * k3d, w + h * k3w, Pm - d_trip_end, M, N)
        d_trip = d_trip_end
        d = d + live * (h / 6.0) * (k1d + 2 * k2d + 2 * k3d + k4d)
        w = w + live * (h / 6.0) * (k1w + 2 * k2w + 2 * k3w + k4w)
        adev = (w - 1.0).abs()
        peak = torch.maximum(peak, adev.amax(1))
        post = bt['own'] & (tm >= bt['tf']).unsqueeze(1)
        dx = torch.where(post, torch.zeros_like(adev), adev).amax(1)
        peak_x = torch.maximum(peak_x, dx)
        le_x = torch.where(dx > BAND, torch.full_like(dx, t + h), le_x)
        if record and k % rec_every == 0:
            rec['t'].append(t + h); rec['w'].append(w.clone()); rec['Pm'].append(Pm.clone())
            rec['d'].append(d.clone()); rec['Pmech'].append((Pm - d_trip_end).clone())
    tf = bt['tf']
    out = dict(peak=peak, peak_excl=peak_x, tv=tv, ts=torch.clamp(le_x - tf, min=0.0),
               rail_frac=rail / (n - k0), rail_frac_surv=rail_x / (n - k0), bump=bump, bump_r1=bump1,
               bump_r2=bump2, dps_ordinary=dps_ord, w_end=(w - 1).abs().amax(1))
    out = {k_: v.cpu().numpy() for k_, v in out.items()}
    if record:
        out['rec'] = {k_: (np.array(v) if k_ == 't' else torch.stack(v, 1).cpu().numpy()) for k_, v in rec.items()}
    return out


def const_G3(B, g):
    g = np.asarray(g)
    return np.broadcast_to(g, (B, 3, NG, 3)).copy()
