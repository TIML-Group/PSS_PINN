"""
library9.py -- O-D1 18-entry 9-bus library schema, 9-dim gain parameterization, and verification helpers.

O-D1 entries (18 total):
  R0
  R1_runback_G1, R1_runback_G2, R1_runback_G3
  R1_load_5, R1_load_6, R1_load_8
  R1_line_1, R1_line_2, R1_line_3, R1_line_4, R1_line_5, R1_line_6
  R2_runback_G1, R2_runback_G2, R2_runback_G3, R2_load, R2_line
"""
import numpy as np

NG = 3
NA = 3
NDIM = 9
SEED_FLOOR = np.array([1.0, 1.0, 2.0], dtype=float)
GAIN_LO = np.array([0.01, 0.01, 0.0], dtype=float)
GAIN_HI = np.array([2500.0, 2500.0, 500.0], dtype=float)

R1_NAMES = (
    [f'R1_runback_G{i}' for i in (1, 2, 3)]
    + [f'R1_load_{b}' for b in (5, 6, 8)]
    + [f'R1_line_{r}' for r in range(1, 7)]
)
R2_NAMES = [f'R2_runback_G{i}' for i in (1, 2, 3)] + ['R2_load', 'R2_line']
LIB_NAMES = ['R0'] + R1_NAMES + R2_NAMES


def family_r2(r1_name):
    if r1_name.startswith('R1_line_'):
        return 'R2_line'
    if r1_name.startswith('R1_load_'):
        return 'R2_load'
    return 'R2_' + r1_name.split('R1_')[1]


def scen_to_r1_name(s):
    t, loc = s['type'], int(s['loc'])
    if t == 'gen':
        return f'R1_runback_G{loc}'
    if t == 'load':
        return f'R1_load_{loc}'
    return f'R1_line_{loc}'


def log_to_gains(theta):
    """Map 9-dim log-gains (3 machines x [Kp, Ki, Kd]) -> (3, 3) gains."""
    th = np.asarray(theta, dtype=float).reshape(NG, 3)
    g = np.exp(np.clip(th, -12.0, 10.0))
    # Exact zero cutoff for Kd when log <= -8.0
    g[:, 2] = np.where(th[:, 2] <= -8.0, 0.0, g[:, 2])
    return np.clip(g, GAIN_LO, GAIN_HI)


def gains_to_log(g):
    """Inverse of log_to_gains with SEED_FLOOR on near-zero components."""
    g = np.asarray(g, dtype=float).reshape(NG, 3)
    g_safe = np.maximum(g, SEED_FLOOR[None, :])
    return np.log(g_safe).ravel()


def r2_members(r2_name):
    if r2_name == 'R2_load':
        return [f'R1_load_{b}' for b in (5, 6, 8)]
    if r2_name == 'R2_line':
        return [f'R1_line_{r}' for r in range(1, 7)]
    return ['R1_' + r2_name.split('R2_')[1]]


class CMA:
    """Plain (mu/mu_w, lambda)-CMA-ES, deterministic per seed."""

    def __init__(self, dim, seed, sigma0=0.6, pop=16):
        n = dim
        self.n, self.lam, self.sigma = n, pop, sigma0
        self.rng = np.random.default_rng(seed)
        self.mu = pop // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w ** 2)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.ds = 1 + 2 * max(0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.m = np.zeros(n)
        self.pc, self.ps = np.zeros(n), np.zeros(n)
        self.C = np.eye(n)
        self.best_x, self.best_f = self.m.copy(), np.inf

    def ask(self):
        self.Dv, self.Bm = np.linalg.eigh(self.C)
        self.Dv = np.sqrt(np.maximum(self.Dv, 1e-20))
        self.z = self.rng.standard_normal((self.lam, self.n))
        self.y = (self.z * self.Dv) @ self.Bm.T
        return self.m + self.sigma * self.y

    def tell(self, X, f):
        idx = np.argsort(f, kind='stable')
        if f[idx[0]] < self.best_f:
            self.best_f, self.best_x = float(f[idx[0]]), X[idx[0]].copy()
        ysel = self.y[idx[:self.mu]]
        yw = self.w @ ysel
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * (self.Bm @ (yw / self.Dv) @ self.Bm.T if False else (self.Bm @ ((self.Bm.T @ yw) / self.Dv)))
        hsig = int(np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * (len(idx)))) < (1.4 + 2 / (self.n + 1)) * self.chiN)
        self.pc = (1 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        C_mu = (ysel.T * self.w) @ ysel
        self.C = (1 - self.c1 - self.cmu) * self.C + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C) + self.cmu * C_mu
        self.C = 0.5 * (self.C + self.C.T)
        self.sigma *= np.exp((self.cs / self.ds) * (np.linalg.norm(self.ps) / self.chiN - 1))

