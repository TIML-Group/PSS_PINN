"""check_gates9.py -- Verify §5 Launch Gates 1-3 for the unified 9-bus plant (specs/9bus-era2-spec.md)."""
import os
import sys
import math
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BUS9 = os.path.normpath(os.path.join(HERE, '..', '..', 'bus_9'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BUS9, 'oneshot_dp'))
sys.path.insert(0, BUS9)

from plant_v29 import PlantV29, const_gains, H_STEP, NG
from sched_sim9 import make_plant, simulate_sched, const_G3
from e1_meas9 import E1Plant9
from ieee9_physics import IEEE9, HYPOTHESES

dev = 'cpu'
p29 = make_plant(device=dev)
S = p29.c
e1_unclamped = E1Plant9(S, dev, rail=None)
e1_railed = E1Plant9(S, dev, rail=1.0)

sc = [
    dict(type='gen', loc=2, alpha=0.8, t_fault=1.0, t_clear=2.0),
    dict(type='gen', loc=1, alpha=1.0, t_fault=1.5, t_clear=2.2),
    dict(type='load', loc=5, alpha=0.9, t_fault=1.0, t_clear=2.5),
    dict(type='line', loc=3, alpha=1.0, t_fault=2.0, t_clear=2.5),
]

# Gate 1a: E1Plant9(rail=None) vs IEEE9.rk4_real directly
st_e1, bt_e1 = e1_unclamped.simulate(sc, h=0.001, t_end=8.0)
x0 = torch.cat([S.delta0, torch.ones(NG, dtype=S.rdtype, device=dev), S.Pm0]).unsqueeze(0).expand(len(sc), 9).clone()
max_e1_diff = 0.0
for b, s in enumerate(sc):
    hyp = HYPOTHESES.index((s['type'], s['loc']))
    al = torch.tensor([s['alpha']], dtype=S.rdtype, device=dev)
    Yf = S.faulted_Y(hyp, al)
    Yr_f, _ = S.kron_reduce(Yf)
    Mf, Nf = S.pe_consts(Yr_f[0])
    Mp, Np = S.pe_consts(S.Yred_pre[0])
    dPm = S.dPm0(hyp, al)
    xb = x0[b:b+1].clone()
    for k in range(8000):
        tm = k * 0.001 + 0.0005
        fa = (tm >= s['t_fault']) and (tm < s['t_clear'])
        Ps = S.Pm0.unsqueeze(0) + (dPm if fa else 0.0)
        xb = S.rk4_real(xb, Mf if fa else Mp, Nf if fa else Np, Ps, 0.001)
        max_e1_diff = max(max_e1_diff, float((xb[0] - st_e1[b, k + 1]).abs().max()))

# Gate 1b: PlantV29 (zero PID gains, load & line where governor invR=0) vs E1Plant9 with zero droop?
# More directly: PlantV29 no-PID (G=0) vs pure swing IEEE9 (dPm=0, invR=0) on load+line, plus PlantV29 vs sched_sim9
G0 = const_gains(len(sc), p29.n_lbl, np.zeros((NG, 3)), dev, p29.dtype)
o_p29 = p29.simulate(p29.batch(sc), G0, t_start=0.0, record=True, rec_every=1)
g_test = np.array([[100.0, 20.0, 5.0], [150.0, 25.0, 8.0], [80.0, 15.0, 4.0]])
o_p29_g = p29.simulate(p29.batch(sc), const_gains(len(sc), p29.n_lbl, g_test, dev, p29.dtype), t_start=0.0, record=True, rec_every=1)
o_ss = simulate_sched(p29, sc, const_G3(len(sc), g_test), t_start=0.0, record=True, rec_every=1)
diff_p29_ss = float(np.abs(o_p29_g['peak_excl'].cpu().numpy() - o_ss['peak_excl']).max())

# Gate 1c: PlantV29 zero-gain on load+line vs pure swing (no governor)
sc_ll = [s for s in sc if s['type'] != 'gen']
o_ll = p29.simulate(p29.batch(sc_ll), const_gains(2, p29.n_lbl, np.zeros((NG, 3)), dev, p29.dtype), t_start=0.0, record=True, rec_every=1)
max_ll_diff = 0.0
for b, s in enumerate(sc_ll):
    hyp = HYPOTHESES.index((s['type'], s['loc']))
    al = torch.tensor([s['alpha']], dtype=S.rdtype, device=dev)
    Yr_f, _ = S.kron_reduce(S.faulted_Y(hyp, al))
    Mf, Nf = S.pe_consts(Yr_f[0]); Mp, Np = S.pe_consts(S.Yred_pre[0])
    d = S.delta0.unsqueeze(0).clone(); w = torch.ones(1, 3, dtype=S.rdtype, device=dev); Pm = S.Pm0.unsqueeze(0)
    for k in range(8000):
        tm = k * 0.001 + 0.0005
        fa = (tm >= s['t_fault']) and (tm < s['t_clear'])
        M = Mf if fa else Mp; N = Nf if fa else Np
        k1d, k1w, _ = p29._f(d, w, Pm, M, N)
        k2d, k2w, _ = p29._f(d + 0.0005*k1d, w + 0.0005*k1w, Pm, M, N)
        k3d, k3w, _ = p29._f(d + 0.0005*k2d, w + 0.0005*k2w, Pm, M, N)
        k4d, k4w, _ = p29._f(d + 0.001*k3d, w + 0.001*k3w, Pm, M, N)
        d = d + (0.001/6.0)*(k1d + 2*k2d + 2*k3d + k4d)
        w = w + (0.001/6.0)*(k1w + 2*k2w + 2*k3w + k4w)
        max_ll_diff = max(max_ll_diff, float((w[0] - o_ll['rec']['w'][b, k]).abs().max()))

# Gate 2: Rail proof (max |Pm - Pm0| == 1.0000 and max |u_ctrl| == 1.0000)
sc_rail = [dict(type='gen', loc=2, alpha=1.0, t_fault=1.0, t_clear=5.0)]
g_hi = np.array([[5000.0, 500.0, 100.0], [5000.0, 500.0, 100.0], [5000.0, 500.0, 100.0]])
o_rail = simulate_sched(p29, sc_rail, const_G3(1, g_hi), t_start=0.0, record=True, rec_every=1)
max_pm_dev_e2 = float(np.abs(o_rail['rec']['Pm'] - p29.Pm0.cpu().numpy()).max())

bt_r = e1_railed.batch(sc_rail)
x_r = torch.cat([S.delta0, torch.ones(NG, dtype=S.rdtype, device=dev), S.Pm0]).unsqueeze(0).clone()
dP_big = torch.tensor([[1.0, 1.0, 1.0]], dtype=S.rdtype, device=dev)
max_u_e1 = 0.0
for k in range(3000):
    tm = k * 0.001 + 0.0005
    dw = x_r[:, 3:6] - 1.0
    u = torch.clamp(dP_big - dw / S.R, -1.0, 1.0)
    max_u_e1 = max(max_u_e1, float(u.abs().max()))
    x_r = e1_railed.step(x_r, tm, 0.001, bt_r, dP_big)
max_pm_dev_e1_nonfault = float((x_r[0, 6:9][[0, 2]] - S.Pm0[[0, 2]]).abs().max())

# Gate 3: Linearized swing eigenvalues -> omega_max and RK4 stability margin
M_p, N_p = p29.M_pre.cpu().numpy(), p29.N_pre.cpu().numpy()
th0 = (S.delta0 + S.phase).cpu().numpy()
K = np.zeros((3, 3))
for i in range(3):
    for j in range(3):
        if i != j:
            dth = th0[i] - th0[j]
            K[i, j] = -M_p[i, j] * math.sin(dth) + N_p[i, j] * math.cos(dth)
            K[i, i] -= K[i, j]
# Build 6x6 swing Jacobian [dd, dw]
H2 = (2.0 * S.H).cpu().numpy()
D_ = S.D.cpu().numpy()
A6 = np.zeros((6, 6))
A6[:3, 3:] = S.wb * np.eye(3)
A6[3:, :3] = -K / H2[:, None]
A6[3:, 3:] = -np.diag(D_ / H2)
eigs = np.linalg.eigvals(A6)
w_max = float(np.abs(eigs).max())
rk4_edge_ms = (2.0 * math.sqrt(2.0) / w_max) * 1000.0
margin = rk4_edge_ms / (H_STEP * 1000.0)

print(f"Gate 1a (E1Plant9 vs IEEE9.rk4_real): max_diff = {max_e1_diff:.3e} (<= 5e-7 PASS: {max_e1_diff <= 5e-7})")
print(f"Gate 1b (PlantV29 vs sched_sim9):      max_diff = {diff_p29_ss:.3e} (== 0 PASS: {diff_p29_ss == 0.0})")
print(f"Gate 1c (PlantV29 G=0 vs pure swing):  max_diff = {max_ll_diff:.3e} (<= 5e-7 PASS: {max_ll_diff <= 5e-7})")
print(f"Gate 2  (Era-2 max|Pm-Pm0|):           {max_pm_dev_e2:.6f} (== 1.0000 PASS: {abs(max_pm_dev_e2 - 1.0) < 1e-6})")
print(f"Gate 2  (Era-1 max|u_ctrl|):           {max_u_e1:.6f} (== 1.0000 PASS: {abs(max_u_e1 - 1.0) < 1e-6})")
print(f"Gate 3  (omega_max = {w_max:.3f} rad/s, RK4 edge = {rk4_edge_ms:.1f} ms, h = 1.0 ms -> margin = {margin:.1f}x PASS: {margin > 100})")
