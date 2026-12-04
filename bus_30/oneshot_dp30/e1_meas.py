"""
e1_meas.py -- era-1 GOVERNED plant (case30_physics, the scorers' true dynamics) driven by arbitrary
scenario dicts (type, loc, alpha, t_fault, t_clear), plus the 90-channel measurement vector built
the way era-2's gen_dataset_v2.channels() builds it (delta/omega interleaved, Pm, Id/Iq, |V|/theta
unwrapped). Used to put the era-2 TEST faults on the era-1 plant.

Fault semantics on the era-1 plant (its own fault model, case30_physics.scenario):
  load / line : faulted network on [t_fault, t_clear)
  gen alpha<1 : governor set-point loses alpha*Pm0 on [t_fault, t_clear)
  gen alpha=1 : (era-2 block 1) PERMANENT disconnection at t_fault -- Kron reduction without the
                machine (as plant_v2.kron_drop), its swing + governor states frozen, Pm channel 0,
                never cleared. Era-1 networks never saw this case.
"""
import numpy as np
import torch

NG, NB = 6, 30


class E1Plant:
    def __init__(self, S, dev, rail=1.0):
        """Era-1 governed plant.
        rail: if not None (default 1.0 pu), enforces pre-dynamics +/-rail pu clamping inside
              every RK4 substep on total controller+governor actuation
              u_ctrl = clamp(dP6 - invR*(w - 1), -rail, +rail) BEFORE adding fault
              disturbance bt['dPm']*act (Q10 addendum / Q11). Condensers G3-G6 have
              invR=0, dP6=0 -> u_ctrl=0 identically. Set rail=None for legacy unclamped."""
        self.S, self.dev = S, dev
        self.rail = None if rail is None else float(rail)
        self.Yp, self.Vp = S.kron(S.Y_pre)
        self.Yp, self.Vp = self.Yp[0] if self.Yp.dim() == 3 else self.Yp, self.Vp[0] if self.Vp.dim() == 3 else self.Vp
        self.cache = {}

    def kron_drop(self, j):
        S = self.S
        yg = 1.0 / (1j * torch.as_tensor(S.Xdp, dtype=S.cdtype, device=self.dev)); yg[j - 1] = 0
        idx = torch.tensor([b - 1 for b in S.gen_bus], device=self.dev)
        Ybb = S.Y_pre.clone(); Ybb[idx, idx] = Ybb[idx, idx] + yg
        Ybg = torch.zeros(NB, NG, dtype=S.cdtype, device=self.dev); Ybg[idx, torch.arange(NG, device=self.dev)] = -yg
        Vr = -torch.linalg.solve(Ybb, Ybg)
        return torch.diag(yg) + Ybg.T @ Vr, Vr

    def fault_net(self, s):
        key = (s['type'], s['loc'], round(s['alpha'], 12))
        if key not in self.cache:
            S = self.S
            dPm = torch.zeros(NG, dtype=torch.float32, device=self.dev); dead = -1
            if s['type'] == 'gen':
                if s['alpha'] >= 1 - 1e-12:
                    Y, V = self.kron_drop(s['loc']); dead = s['loc'] - 1
                else:
                    Y, V = self.Yp, self.Vp; dPm[s['loc'] - 1] = -s['alpha'] * S.Pm0[s['loc'] - 1]
            else:
                Yb = S.Y_pre.clone()
                if s['type'] == 'load':
                    Yb[s['loc'] - 1, s['loc'] - 1] += s['alpha']
                else:
                    Yb = S._open_branch(S.Y_pre, s['loc'] - 1)
                Y, V = S.kron(Yb)
                Y, V = (Y[0], V[0]) if Y.dim() == 3 else (Y, V)
            self.cache[key] = (Y, V, dPm, dead)
        return self.cache[key]

    def batch(self, sc):
        n = len(sc); S = self.S
        nets = [self.fault_net(s) for s in sc]
        Yf = torch.stack([q[0] for q in nets]); Vf = torch.stack([q[1] for q in nets])
        dPm = torch.stack([q[2] for q in nets])
        dead = torch.zeros(n, NG, dtype=torch.bool, device=self.dev)
        for b, q in enumerate(nets):
            if q[3] >= 0:
                dead[b, q[3]] = True
        Mf, Nf = S.pe_consts(Yf); Mp, Np = S.pe_consts(self.Yp.expand(n, NG, NG))
        tf = torch.tensor([s['t_fault'] for s in sc], dtype=torch.float32, device=self.dev)
        tc = torch.tensor([1e9 if (s['type'] == 'gen' and s['alpha'] >= 1 - 1e-12) else s['t_clear'] for s in sc],
                          dtype=torch.float32, device=self.dev)
        return dict(n=n, Yf=Yf, Vf=Vf, dPm=dPm, dead=dead, Mf=Mf, Nf=Nf, Mp=Mp, Np=Np, tf=tf, tc=tc)

    @staticmethod
    def sub(bt, idx):
        return {k: (v[idx] if torch.is_tensor(v) else (len(idx) if k == 'n' else v)) for k, v in bt.items()}

    def _rhs(self, x, M, N, Pbase, dP6):
        S = self.S
        delta, omega, Pm = x[:, :NG], x[:, NG:2 * NG], x[:, 2 * NG:]
        th = delta + S.phase
        dth = th.unsqueeze(2) - th.unsqueeze(1)
        Pe = (M * torch.cos(dth) + N * torch.sin(dth)).sum(-1)
        dw = omega - 1.0
        u_ctrl = -S.invR * dw if dP6 is None else (dP6 - S.invR * dw)
        if self.rail is not None:
            u_ctrl = u_ctrl.clamp(-self.rail, self.rail)
        return torch.cat([S.wb * dw,
                          (Pm - Pe - S.D * dw) * S.i2H,
                          (Pbase + u_ctrl - Pm) / S.Tg], dim=1)

    def step(self, x, tm, h, bt, dP6=None):
        """One RK4 step of the governed plant; tm = step midpoint (scalar float)."""
        S, n = self.S, bt['n']
        act = (tm >= bt['tf']) & (tm < bt['tc'])
        M = torch.where(act.view(n, 1, 1), bt['Mf'], bt['Mp']); N = torch.where(act.view(n, 1, 1), bt['Nf'], bt['Np'])
        Pbase = S.Pm0.unsqueeze(0) + bt['dPm'] * act.view(n, 1).float()
        k1 = self._rhs(x, M, N, Pbase, dP6)
        k2 = self._rhs(x + 0.5 * h * k1, M, N, Pbase, dP6)
        k3 = self._rhs(x + 0.5 * h * k2, M, N, Pbase, dP6)
        k4 = self._rhs(x + h * k3, M, N, Pbase, dP6)
        xn = x + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        frz = (bt['dead'] & act.view(n, 1)).repeat(1, 3)                 # disconnected machine: frozen
        return torch.where(frz, x, xn)

    def simulate(self, sc, h=0.005, t_end=8.0):
        """Uncontrolled run from the pre-fault equilibrium; states (n, T+1, 18) at h."""
        bt = self.batch(sc); n = bt['n']
        x = self.S.x0.to(torch.float32).unsqueeze(0).expand(n, 3 * NG).clone()
        T = int(round(t_end / h)); st = torch.zeros(n, T + 1, 3 * NG, device=self.dev); st[:, 0] = x
        for i in range(T):
            x = self.step(x, i * h + h / 2, h, bt); st[:, i + 1] = x
        return st, bt

    def channels(self, st, t, bt):
        """st (n, T, 18) states at times t (T,) -> (n, T, 90) clean channels."""
        S, dev = self.S, self.dev
        d, w, pm = st[..., :NG], st[..., NG:2 * NG], st[..., 2 * NG:]
        t = torch.as_tensor(t, dtype=torch.float32, device=dev)
        t = t.unsqueeze(0) if t.dim() == 1 else t                          # (1|n, T)
        fa = (t >= bt['tf'].unsqueeze(1) - 1e-6) & (t < bt['tc'].unsqueeze(1) - 1e-6)
        pm = torch.where(bt['dead'].unsqueeze(1) & fa.unsqueeze(2), torch.zeros_like(pm), pm)
        cd = torch.complex64
        E = S.Ec.to(cd) * torch.exp(1j * d.to(torch.float32)).to(cd)        # (n,T,NG)
        Yp, Vp = self.Yp.to(cd), self.Vp.to(cd)
        I_pre = E @ Yp.T; V_pre = E @ Vp.T
        I_f = torch.einsum('btj,bij->bti', E, bt['Yf'].to(cd)); V_f = torch.einsum('btj,bij->bti', E, bt['Vf'].to(cd))
        m = fa.unsqueeze(2)
        I = torch.where(m, I_f, I_pre); V = torch.where(m, V_f, V_pre)
        rot = torch.exp(1j * (d - np.pi / 2).to(torch.float32)).to(cd)
        Idq = I / rot
        X = torch.zeros(st.shape[0], st.shape[1], 5 * NG + 2 * NB, dtype=torch.float32, device=dev)
        X[:, :, 0:2 * NG:2] = d; X[:, :, 1:2 * NG:2] = w; X[:, :, 2 * NG:3 * NG] = pm
        X[:, :, 3 * NG:5 * NG:2] = Idq.real; X[:, :, 3 * NG + 1:5 * NG:2] = Idq.imag
        X[:, :, 5 * NG::2] = V.abs()
        th = torch.angle(V).cpu().numpy()
        X[:, :, 5 * NG + 1::2] = torch.as_tensor(np.unwrap(th, axis=1), device=dev, dtype=torch.float32)
        return X
