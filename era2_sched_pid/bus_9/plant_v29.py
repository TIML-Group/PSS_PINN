"""
plant_v29.py -- era-2 governor-less 9-bus plant with per-machine PID (batched, torch).

Spec: PINN_Wiki specs/9bus-era2-spec.md (v1.0 FROZEN 2026-12-08), ported from
      era2_sched_pid/bus_30_g12/plant_v2.py with network source swapped to bus_9/ieee9_physics.py.

Plant (v2-nogov-9): the era-1 swing + Kron-reduced network of bus_9/ieee9_physics.py,
governor (droop + Tg lag) deleted. Pm is the actuator output.
All N = 3 machines (G1-G3) have prime movers: ACT = [True, True, True].
Faults (era-1 9-bus semantics with unified Q10 disturbance lag):
    load : Y[b,b] += alpha during [t_fault, t_clear)
    line : series branch open during [t_fault, t_clear) (charging shunts stay put)
    gen  : connected set-point loss of magnitude alpha*Pm0_j on [t_fault, t_clear),
           including alpha = 1 (no disconnection branch; unit's PID stays active),
           filtered through TG_DIST = 0.2 s turbine lag.
"""
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BUS9 = os.path.normpath(os.path.join(HERE, '..', '..', 'bus_9'))
sys.path.insert(0, BUS9)
from ieee9_physics import IEEE9, HYPOTHESES  # noqa: E402

NG = 3
NB = 9
PLANT_TAG = 'v2-nogov-9'
ACT = [True, True, True]   # All 3 machines have prime movers
RAIL = 1.0                 # |P_set - Pm0| <= RAIL  [pu]
RATE = 2.5                 # legacy module default; make_plant uses rate=inf
H_STEP = 1e-3              # solver / controller step [s]
LABEL_HZ = 20.0            # gain label grid rate [Hz]
T_LBL = 1.0 / LABEL_HZ
N_D = 50.0                 # derivative filter bandwidth [rad/s]
TG_DIST = 0.2              # Q10 unified disturbance lag [s] on connected gen runback
T_END = 8.0                # episode length [s]
LIMIT = 0.005              # omega envelope [pu]
TYPES = ['gen', 'load', 'line']

GEN_TRIP = {
    'v13': 'connected set-point loss alpha*Pm0 (incl. alpha=1) through TG_DIST=0.2s lag; unit PID active',
}


def actuator_config(gen_mode='v13', tg_dist=TG_DIST):
    return dict(plant=PLANT_TAG, act=list(ACT), rail_dev=RAIL, rate=RATE, h=H_STEP, label_hz=LABEL_HZ,
                n_d=N_D, tg_dist=float(tg_dist),
                controller='digital PID per machine, I clamp at rail, ZOH gains',
                gen_trip=GEN_TRIP[gen_mode])


def actuator_hash(rail=RAIL, rate=RATE, gen_mode='v13', tg_dist=TG_DIST):
    cfg = actuator_config(gen_mode, tg_dist=tg_dist)
    cfg.update(rail_dev=rail, rate=rate)
    s = json.dumps(cfg, sort_keys=True).encode()
    return hashlib.sha1(s).hexdigest()[:12]


class PlantV29:
    def __init__(self, device='cuda', dtype=torch.float64, rail=RAIL, rate=RATE,
                 gen_mode='v13', tg_dist=TG_DIST):
        assert gen_mode in GEN_TRIP
        self.rail = float(rail)
        self.rate = float(rate)
        self.gen_mode = gen_mode
        self.tg_dist = float(tg_dist)
        md = np.load(os.path.join(BUS9, 'data_mm', 'meta.npz'))
        lines = md['lines'].astype(int)
        self.c = IEEE9(os.path.join(BUS9, 'ieee9_base.mat'),
                       os.path.join(BUS9, 'ieee9_gov_simulink_data.mat'),
                       dtype=dtype, device=device, lines=lines)
        c = self.c
        self.device, self.dtype = device, dtype
        self.Pm0 = c.Pm0.clone()
        self.act_g = torch.tensor(ACT, dtype=dtype, device=device).view(1, NG, 1)
        self.lo = self.Pm0 - self.rail
        self.hi = self.Pm0 + self.rail
        self.Yred_pre = c.Yred_pre[0]
        self.M_pre, self.N_pre = c.pe_consts(self.Yred_pre)
        self.n_lbl = int(round(T_END / T_LBL))
        self.steps_per_lbl = int(round(T_LBL / H_STEP))

    def fault_consts(self, typ, loc, alpha):
        """(M_f, N_f) for the faulted network; gen faults keep pre-fault Yred."""
        c = self.c
        if typ == 'gen':
            return self.M_pre, self.N_pre
        hyp_idx = HYPOTHESES.index((typ, int(loc)))
        al = torch.tensor([float(alpha)], dtype=self.dtype, device=self.device)
        Yf = c.faulted_Y(hyp_idx, al)
        Yr, _ = c.kron_reduce(Yf)
        return c.pe_consts(Yr[0])

    def batch(self, scen):
        """scen: list of dicts with type, loc, alpha, t_fault, t_clear."""
        B = len(scen)
        dev, dt = self.device, self.dtype
        Mf = torch.empty(B, NG, NG, dtype=dt, device=dev)
        Nf = torch.empty_like(Mf)
        cache = {}
        trip = torch.zeros(B, NG, dtype=dt, device=dev)
        dead = torch.zeros(B, NG, dtype=torch.bool, device=dev)
        own = torch.zeros(B, NG, dtype=torch.bool, device=dev)
        tc_l = [float(s['t_clear']) for s in scen]
        for b, s in enumerate(scen):
            key = (s['type'], int(s['loc']), round(float(s['alpha']), 12))
            if key not in cache:
                cache[key] = self.fault_consts(*key)
            Mf[b], Nf[b] = cache[key]
            if s['type'] == 'gen':
                j = int(s['loc']) - 1
                own[b, j] = True
                trip[b, j] = float(s['alpha']) * self.Pm0[j]
        tf = torch.tensor([float(s['t_fault']) for s in scen], dtype=dt, device=dev)
        tc = torch.tensor(tc_l, dtype=dt, device=dev)
        frozen = dead
        return dict(Mf=Mf, Nf=Nf, trip=trip, frozen=frozen, dead=dead, own=own, tf=tf, tc=tc, B=B)

    def _f(self, d, w, Pm, M, N):
        c = self.c
        th = d + c.phase
        dth = th.unsqueeze(2) - th.unsqueeze(1)
        Pe = (M * torch.cos(dth) + N * torch.sin(dth)).sum(-1)
        dw = w - 1.0
        return c.wb * dw, (Pm - Pe - c.D * dw) / (2.0 * c.H), Pe

    def simulate(self, bt, G, t_start=None, record=False, rec_every=1):
        c = self.c
        B = bt['B']
        dev, dt = self.device, self.dtype
        h = H_STEP
        if t_start is None:
            t_start = float(torch.floor(bt['tf'].min() / T_LBL) * T_LBL)
        k0 = int(round(t_start / h))
        n = int(round(T_END / h))
        d = c.delta0.expand(B, NG).clone()
        w = torch.ones(B, NG, dtype=dt, device=dev)
        I = self.Pm0.expand(B, NG).clone()
        xf = torch.zeros(B, NG, dtype=dt, device=dev)
        Pm = self.Pm0.expand(B, NG).clone()
        d_trip = torch.zeros(B, NG, dtype=dt, device=dev)
        decay_half = math.exp(-0.5 * h / self.tg_dist) if self.tg_dist > 0 else 0.0
        decay_full = math.exp(-h / self.tg_dist) if self.tg_dist > 0 else 0.0
        peak = torch.zeros(B, dtype=dt, device=dev)
        peak_x = torch.zeros(B, dtype=dt, device=dev)
        tv = torch.zeros(B, dtype=dt, device=dev)
        rec = {'t': [], 'w': [], 'Pm': [], 'Pe': [], 'd': [], 'I': []} if record else None
        bands = getattr(self, 'bands', (LIMIT,))
        last_exit = {bd: torch.zeros(B, dtype=dt, device=dev) for bd in bands}
        last_exit_x = {bd: torch.zeros(B, dtype=dt, device=dev) for bd in bands}
        frozen = bt['frozen']
        dead_m, own = bt.get('dead'), bt.get('own')
        for k in range(k0, n):
            t = k * h
            tm = t + 0.5 * h
            faulted = (tm >= bt['tf']) & (tm < bt['tc'])
            fz = frozen & faulted.unsqueeze(1)
            g = G[:, min(int((t + 1e-9) // T_LBL), G.shape[1] - 1)] * self.act_g
            Kp, Ki, Kd = g[..., 0], g[..., 1], g[..., 2]
            e = 1.0 - w
            dterm = N_D * (e - xf)
            xf_new = xf + h * N_D * (e - xf)
            I_new = torch.minimum(torch.maximum(I + h * Ki * e, self.lo), self.hi)
            Ps = torch.minimum(torch.maximum(Kp * e + I_new + Kd * dterm, self.lo), self.hi)
            Pm_new = Ps if self.rate == float('inf') else Pm + torch.clamp(Ps - Pm, -self.rate * h, self.rate * h)
            xf = torch.where(fz, xf, xf_new)
            I = torch.where(fz, I, I_new)
            Pm_new = torch.where(fz, Pm, Pm_new)
            tv = tv + (Pm_new - Pm).abs().sum(1)
            Pm = Pm_new
            u_trip = bt['trip'] * faulted.unsqueeze(1).to(dt)
            if self.tg_dist > 0:
                d_trip_mid = u_trip + (d_trip - u_trip) * decay_half
                d_trip_end = u_trip + (d_trip - u_trip) * decay_full
            else:
                d_trip = u_trip
                d_trip_mid = u_trip
                d_trip_end = u_trip
            fm = faulted.view(B, 1, 1)
            M = torch.where(fm, bt['Mf'], self.M_pre)
            N = torch.where(fm, bt['Nf'], self.N_pre)
            k1d, k1w, Pe = self._f(d, w, Pm - d_trip, M, N)
            k2d, k2w, _ = self._f(d + 0.5 * h * k1d, w + 0.5 * h * k1w, Pm - d_trip_mid, M, N)
            k3d, k3w, _ = self._f(d + 0.5 * h * k2d, w + 0.5 * h * k2w, Pm - d_trip_mid, M, N)
            k4d, k4w, _ = self._f(d + h * k3d, w + h * k3w, Pm - d_trip_end, M, N)
            d_trip = d_trip_end
            live = (~(dead_m & faulted.unsqueeze(1))).to(dt) if dead_m is not None else 1.0
            d = d + live * (h / 6.0) * (k1d + 2 * k2d + 2 * k3d + k4d)
            w = w + live * (h / 6.0) * (k1w + 2 * k2w + 2 * k3w + k4w)
            adev = (w - 1.0).abs()
            dev_ = adev.amax(1)
            peak = torch.maximum(peak, dev_)
            if own is not None:
                post = own & (tm >= bt['tf']).unsqueeze(1)
                dev_x = torch.where(post, torch.zeros_like(adev), adev).amax(1)
            else:
                dev_x = dev_
            peak_x = torch.maximum(peak_x, dev_x)
            for bd in bands:
                last_exit[bd] = torch.where(dev_ > bd, torch.full_like(dev_, t + h), last_exit[bd])
                last_exit_x[bd] = torch.where(dev_x > bd, torch.full_like(dev_, t + h), last_exit_x[bd])
            if record and (k % rec_every == 0):
                rec['t'].append(t + h); rec['w'].append(w.clone()); rec['Pm'].append(Pm.clone())
                rec['Pe'].append(Pe.clone()); rec['d'].append(d.clone()); rec['I'].append(I.clone())
        out = dict(peak=peak, peak_excl=peak_x, tv=tv, last_exit=last_exit, last_exit_excl=last_exit_x,
                   w_end=w, Pm_end=Pm, I_end=I)
        if record:
            out['rec'] = {kk: (torch.stack(v, 1) if kk != 't' else torch.tensor(v)) for kk, v in rec.items()}
        return out


def const_gains(B, n_lbl, g, device, dtype):
    g = torch.as_tensor(g, dtype=dtype, device=device)
    if g.dim() == 2:
        g = g.expand(B, NG, 3)
    return g.unsqueeze(1).expand(B, n_lbl, NG, 3).contiguous()
