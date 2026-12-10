"""
e1_meas9.py -- unified era-1 GOVERNED 9-bus plant (IEEE9, Tg = 0.2 s, R = 0.05) + 33-channel measurements.

Port of bus_30/oneshot_dp30/e1_meas.py to IEEE 9-bus (NG = 3, NB = 9, ACT = [T, T, T]).
When rail is not None (default rail = 1.0 pu, Q10 addendum parity), total actuation
    u_ctrl = clamp(dP3 - (omega - 1) / R, -rail, +rail)
is clamped PRE-DYNAMICS inside every RK4 substep BEFORE adding the fault disturbance bt['dPm']*act:
    dPm/dt = (Pm0 + bt['dPm']*act + u_ctrl - Pm) / Tg
"""
import numpy as np
import torch

from ieee9_physics import HYPOTHESES

NG, NB = 3, 9


class E1Plant9:
    def __init__(self, S, dev, rail=1.0):
        self.S, self.dev = S, dev
        self.rail = (None if rail is None or float(rail) <= 0 else float(rail))
        self.Yp = S.Yred_pre[0]
        self.Vp = S.Vrec_pre[0]
        self.cache = {}

    def fault_net(self, s):
        key = (s['type'], int(s['loc']), round(float(s['alpha']), 12))
        if key not in self.cache:
            S = self.S
            dPm = torch.zeros(NG, dtype=S.rdtype, device=self.dev)
            if s['type'] == 'gen':
                Y, V = self.Yp, self.Vp
                dPm[int(s['loc']) - 1] = -float(s['alpha']) * S.Pm0[int(s['loc']) - 1]
            else:
                hyp_idx = HYPOTHESES.index((s['type'], int(s['loc'])))
                al = torch.tensor([float(s['alpha'])], dtype=S.rdtype, device=self.dev)
                Yf = S.faulted_Y(hyp_idx, al)
                Y, V = S.kron_reduce(Yf)
                Y, V = Y[0], V[0]
            self.cache[key] = (Y, V, dPm)
        return self.cache[key]

    def batch(self, sc):
        n = len(sc); S = self.S
        nets = [self.fault_net(s) for s in sc]
        Yf = torch.stack([q[0] for q in nets]); Vf = torch.stack([q[1] for q in nets])
        dPm = torch.stack([q[2] for q in nets])
        Mf, Nf = S.pe_consts(Yf)
        Mp, Np = S.pe_consts(self.Yp.expand(n, NG, NG))
        tf = torch.tensor([float(s['t_fault']) for s in sc], dtype=S.rdtype, device=self.dev)
        tc = torch.tensor([float(s['t_clear']) for s in sc], dtype=S.rdtype, device=self.dev)
        return dict(n=n, Yf=Yf, Vf=Vf, dPm=dPm, Mf=Mf, Nf=Nf, Mp=Mp, Np=Np, tf=tf, tc=tc)

    @staticmethod
    def sub(bt, idx):
        return {k: (v[idx] if torch.is_tensor(v) else (len(idx) if k == 'n' else v)) for k, v in bt.items()}

    def _rhs_rail(self, x, M, N, Pm_dist, dP3):
        S = self.S
        delta, omega, Pm = x[:, 0:3], x[:, 3:6], x[:, 6:9]
        th = delta + S.phase
        dth = th.unsqueeze(2) - th.unsqueeze(1)
        Pe = (M * torch.cos(dth) + N * torch.sin(dth)).sum(-1)
        dw = omega - 1.0
        u = -dw / S.R if dP3 is None else (dP3 - dw / S.R)
        if self.rail is not None:
            u = torch.clamp(u, -self.rail, self.rail)
        return torch.cat([
            S.wb * dw,
            (Pm - Pe - S.D * dw) / (2.0 * S.H),
            (Pm_dist + u - Pm) / S.Tg,
        ], dim=1)

    def _rk4_rail(self, x, M, N, Pm_dist, dP3, h):
        k1 = self._rhs_rail(x, M, N, Pm_dist, dP3)
        k2 = self._rhs_rail(x + 0.5 * h * k1, M, N, Pm_dist, dP3)
        k3 = self._rhs_rail(x + 0.5 * h * k2, M, N, Pm_dist, dP3)
        k4 = self._rhs_rail(x + h * k3, M, N, Pm_dist, dP3)
        return x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def step(self, x, tm, h, bt, dP3=None):
        S, n = self.S, bt['n']
        act = (tm >= bt['tf']) & (tm < bt['tc'])
        M = torch.where(act.view(n, 1, 1), bt['Mf'], bt['Mp'])
        N = torch.where(act.view(n, 1, 1), bt['Nf'], bt['Np'])
        Pm_dist = S.Pm0.unsqueeze(0) + bt['dPm'] * act.view(n, 1).to(S.rdtype)
        if self.rail is None:
            Ps = Pm_dist if dP3 is None else (Pm_dist + dP3)
            return S.rk4_real(x, M, N, Ps, h)
        return self._rk4_rail(x, M, N, Pm_dist, dP3, h)

    def simulate(self, sc, h=0.005, t_end=8.0):
        bt = self.batch(sc); n = bt['n']
        S = self.S
        x = torch.cat([S.delta0, torch.ones(NG, dtype=S.rdtype, device=self.dev), S.Pm0]).unsqueeze(0).expand(n, 3 * NG).clone()
        T = int(round(t_end / h))
        st = torch.zeros(n, T + 1, 3 * NG, dtype=S.rdtype, device=self.dev); st[:, 0] = x
        for i in range(T):
            x = self.step(x, i * h + h / 2, h, bt)
            st[:, i + 1] = x
        return st, bt

    def channels(self, st, t, bt):
        """st (n, T, 9) -> (n, T, 33) clean channels matching bus_9/data_mm."""
        S, dev = self.S, self.dev
        d, w, pm = st[..., :NG], st[..., NG:2 * NG], st[..., 2 * NG:]
        t = torch.as_tensor(t, dtype=torch.float32, device=dev)
        t = t.unsqueeze(0) if t.dim() == 1 else t
        fa = (t >= bt['tf'].unsqueeze(1) - 1e-6) & (t < bt['tc'].unsqueeze(1) - 1e-6)
        cd = torch.complex64
        E = S.Ec.to(cd) * torch.exp(1j * d.to(torch.float32)).to(cd)
        Yp, Vp = self.Yp.to(cd), self.Vp.to(cd)
        I_pre = E @ Yp.T; V_pre = E @ Vp.T
        I_f = torch.einsum('btj,bij->bti', E, bt['Yf'].to(cd))
        V_f = torch.einsum('btj,bij->bti', E, bt['Vf'].to(cd))
        m = fa.unsqueeze(2)
        I = torch.where(m, I_f, I_pre); V = torch.where(m, V_f, V_pre)
        rot = torch.exp(1j * (d - np.pi / 2).to(torch.float32)).to(cd)
        Idq = I / rot
        X = torch.zeros(st.shape[0], st.shape[1], 5 * NG + 2 * NB, dtype=torch.float32, device=dev)
        X[:, :, 0:2 * NG:2] = d.to(torch.float32)
        X[:, :, 1:2 * NG:2] = w.to(torch.float32)
        X[:, :, 2 * NG:3 * NG] = pm.to(torch.float32)
        X[:, :, 3 * NG:5 * NG:2] = Idq.real
        X[:, :, 3 * NG + 1:5 * NG:2] = Idq.imag
        X[:, :, 5 * NG::2] = V.abs()
        th = torch.angle(V).cpu().numpy()
        X[:, :, 5 * NG + 1::2] = torch.as_tensor(np.unwrap(th, axis=1), device=dev, dtype=torch.float32)
        return X
