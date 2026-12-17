"""
gen_dataset_v29.py -- 9-bus Era-2 dataset generator (O-D2: 10,000 scenarios, 8000/1000/1000,
equal gen/load/line mix, alpha in [0.10, 1.00], 8001 steps @ 1 ms, 33 channels + noise).

Records windows under R0 generalist gains (baseline_r0_9.json / library_v29.json),
and scores oracle (library_v29.json at t_fault) and generalist (R0) peaks/ts on all 10,000 scenarios.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BUS9 = os.path.normpath(os.path.join(HERE, '..', '..', 'bus_9'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(BUS9, 'oneshot_dp'))
sys.path.insert(0, BUS9)

from plant_v29 import NG, NB, H_STEP, T_END, LIMIT, PLANT_TAG, actuator_hash, TG_DIST  # noqa: E402
from sched_sim9 import make_plant, simulate_sched, const_G3                               # noqa: E402
from scenarios_v29 import draw                                                          # noqa: E402
from library9 import LIB_NAMES, family_r2, scen_to_r1_name                              # noqa: E402
from e1_meas9 import E1Plant9                                                           # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--lib', default=os.path.join(HERE, 'library_v29.json'))
ap.add_argument('--out', default=os.path.join(HERE, 'data_v29'))
ap.add_argument('--n', type=int, default=10000)
ap.add_argument('--batch', type=int, default=250)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.set_grad_enabled(False)

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
p = make_plant(device=dev)
S = p.c
e1 = E1Plant9(S, dev, rail=1.0)
md_orig = np.load(os.path.join(BUS9, 'data_mm', 'meta.npz'))
NOISE = np.asarray(md_orig['noise_std'], np.float32).ravel()

LIB = json.load(open(args.lib))['entries']
G_TAB = {n: np.asarray(LIB[n]['gains'], dtype=float) for n in LIB_NAMES}
g_r0 = G_TAB['R0']

# O-D2: 10,000 scenarios, 8000 / 1000 / 1000, seed 42/43/44 master protocol
sc_tr = draw(8000, seed=42)
sc_va = draw(1000, seed=43)
sc_te = draw(1000, seed=44)
SC = sc_tr + sc_va + sc_te
SPLIT = np.r_[np.ones(8000, np.int8), np.full(1000, 2, np.int8), np.full(1000, 3, np.int8)]

N = len(SC)
NT = int(round(T_END / H_STEP)) + 1   # 8001
N_CH = 5 * NG + 2 * NB                # 33

ty_arr = np.array([1 if s['type'] == 'gen' else (2 if s['type'] == 'load' else 3) for s in SC], dtype=np.int8)
loc_arr = np.array([int(s['loc']) for s in SC], dtype=np.int16)
al_arr = np.array([float(s['alpha']) for s in SC], dtype=np.float32)
tf_arr = np.array([float(s['t_fault']) for s in SC], dtype=np.float32)
tc_arr = np.array([float(s['t_clear']) for s in SC], dtype=np.float32)
r1_names = [scen_to_r1_name(s) for s in SC]
r2_names = [family_r2(r1) for r1 in r1_names]
lib_r1_idx = np.array([LIB_NAMES.index(r1) for r1 in r1_names], dtype=np.int16)
lib_r2_idx = np.array([LIB_NAMES.index(r2) for r2 in r2_names], dtype=np.int16)

X_mm = np.lib.format.open_memmap(os.path.join(args.out, 'X.npy'), mode='w+', dtype=np.float32, shape=(N, NT, N_CH))
gen_pk = np.zeros(N, np.float32); gen_ts = np.zeros(N, np.float32); gen_tv = np.zeros(N, np.float32)
orc_pk = np.zeros(N, np.float32); orc_ts = np.zeros(N, np.float32); orc_tv = np.zeros(N, np.float32)
orc_bump = np.zeros(N, np.float32)

rs = np.random.default_rng(2026)
t0 = time.time()
for s0 in range(0, N, args.batch):
    s1 = min(s0 + args.batch, N)
    sb = SC[s0:s1]
    nb = len(sb)
    # 1. Simulate under R0 with full 1 ms recording
    r_gen = simulate_sched(p, sb, const_G3(nb, g_r0), delay=0.0, record=True, rec_every=1, t_start=0.0)
    gen_pk[s0:s1] = r_gen['peak_excl']
    gen_ts[s0:s1] = r_gen['ts']
    gen_tv[s0:s1] = r_gen['tv']

    # Build 33-channel trajectory from R0 states [d(3), w(3), Pmech(3)]
    rec = r_gen['rec']
    st_t = torch.cat([
        torch.as_tensor(rec['d'], device=dev, dtype=torch.float32),
        torch.as_tensor(rec['w'], device=dev, dtype=torch.float32),
        torch.as_tensor(rec['Pmech'], device=dev, dtype=torch.float32),
    ], dim=-1)
    bt_e1 = e1.batch(sb)
    Xc = e1.channels(st_t, rec['t'], bt_e1).cpu().numpy()
    X_mm[s0:s1] = Xc + (NOISE * rs.standard_normal(Xc.shape)).astype(np.float32)

    # 2. Oracle at t_fault (L = 0)
    G3_orc = np.stack([
        np.broadcast_to(g_r0, (nb, NG, 3)),
        np.stack([G_TAB[r1] for r1 in r1_names[s0:s1]], axis=0),
        np.stack([G_TAB[r2] for r2 in r2_names[s0:s1]], axis=0),
    ], axis=1)
    r_orc = simulate_sched(p, sb, G3_orc, delay=0.0, record=False, t_start=0.0)
    orc_pk[s0:s1] = r_orc['peak_excl']
    orc_ts[s0:s1] = r_orc['ts']
    orc_tv[s0:s1] = r_orc['tv']
    orc_bump[s0:s1] = r_orc['bump']
    if s1 % 2000 == 0 or s1 == N:
        print(f'  datagen {s1}/{N}  gen_in={(gen_pk[:s1] <= LIMIT).mean():.4f}  orc_in={(orc_pk[:s1] <= LIMIT).mean():.4f}  [{time.time() - t0:.0f}s]', flush=True)

X_mm.flush()
np.savez_compressed(
    os.path.join(args.out, 'meta.npz'),
    split=SPLIT,
    y_type=ty_arr,
    meta_loc=loc_arr,
    meta_alpha=al_arr,
    y_t_fault=tf_arr,
    meta_t_clear=tc_arr,
    lib_names=np.array(LIB_NAMES),
    lib_R1=lib_r1_idx,
    lib_R2=lib_r2_idx,
    gen_peak_excl=gen_pk,
    gen_ts=gen_ts,
    gen_tv=gen_tv,
    orc_peak_excl=orc_pk,
    orc_ts=orc_ts,
    orc_tv=orc_tv,
    orc_bump=orc_bump,
    lines=md_orig['lines'],
    noise_std=NOISE,
    omega_limit=np.float32(LIMIT),
)
info = dict(
    plant=PLANT_TAG,
    actuator_hash=actuator_hash(rail=1.0, rate=float('inf'), gen_mode='v13', tg_dist=TG_DIST),
    n=N,
    nt=NT,
    n_ch=N_CH,
    dt=H_STEP,
    gen_in_env=float((gen_pk <= LIMIT).mean()),
    orc_in_env=float((orc_pk <= LIMIT).mean()),
    orc_bump_max=float(orc_bump.max()),
    runtime_s=time.time() - t0,
)
json.dump(info, open(os.path.join(args.out, 'info.json'), 'w'), indent=1)
print('DONE data_v29:', json.dumps(info))
