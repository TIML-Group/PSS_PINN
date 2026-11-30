"""
gen_targets30.py -- teacher targets for the 30-bus one-shot head.

Runs the paper's 30-bus MLP+RK4 controller (case30_fullmlp_ctrl/refined) on 4
windows per TRAIN + VAL scenario and saves the dP (G1, G2) it recommends:
  kind 0 early fault 0-50 ms | 1 mid 50-200 ms | 2 later fault (>= 200 ms;
  [0, clearing) for short faults) | 3 no active fault (pre-fault or
  post-clearing, 50/50). A fault window that does not fit in the decision range
  [w_max, t_end - horizon] (the teacher's training range, and the frozen
  draw's) is replaced by a no-fault window. Decision times sit on the recorded
  grid. The teacher is called exactly as verify_true30.py calls it
  (Setup.make_batch, model(..., hard=True, ctrl=True, vmask)).

    python oneshot_dp30/gen_targets30.py --time_only      (from bus_30)
    python oneshot_dp30/gen_targets30.py
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common30 import TEACHER, DATA, BUS30       # noqa: E402
from case30_common import Setup                 # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'teacher_targets', 'targets.npz'))
ap.add_argument('--batch', type=int, default=256)
ap.add_argument('--seed', type=int, default=7)
ap.add_argument('--time_only', action='store_true')
ap.add_argument('--no_vmask', action='store_true', help='call the teacher with vmask=None: no clearing/onset-time knowledge in the targets')
args = ap.parse_args()
os.makedirs(os.path.dirname(args.out), exist_ok=True)

su = Setup(TEACHER, DATA, os.path.join(BUS30, 'case30_base.mat'),
           os.path.join(BUS30, 'case30_simulink_data.mat'))
model, A, DT = su.model, su.A, su.DT
model.eval()
t_fault, t_clear = su.t_fault, su.t_clear
LO, HI = A['w_max'], float(su.t_grid[-1]) - A['horizon']
tr, va, te = su.idx_tr, su.idx_va, su.idx_te
assert not np.intersect1d(np.r_[tr, va], te).size
rng = np.random.default_rng(args.seed)


def grid_pick(a, b):
    i0, i1 = int(np.ceil(a / DT - 1e-6)), int(np.ceil(b / DT - 1e-6))
    return None if i1 <= i0 else rng.integers(i0, i1) * DT


def nofault(k):
    ok = [iv for iv in ((LO, min(t_fault[k], HI)), (max(t_clear[k], LO), HI + DT))
          if grid_pick(*iv) is not None]
    return grid_pick(*ok[rng.integers(len(ok))])


K, TK, KIND = [], [], []
for k in np.r_[tr, va]:
    a, b = max(t_fault[k], LO), min(t_clear[k], HI)
    for kind, (o0, o1) in enumerate([(0.0, 0.05), (0.05, 0.2), (0.2, 1e9)]):
        t = grid_pick(max(t_fault[k] + o0, a), min(t_fault[k] + o1, b))
        if kind == 2 and t is None:
            t = grid_pick(a, b)
        K.append(k); KIND.append(kind if t is not None else 3)
        TK.append(t if t is not None else nofault(k))
    K.append(k); TK.append(nofault(k)); KIND.append(3)
K, TK, KIND = np.array(K), np.array(TK), np.array(KIND)
act = (TK >= t_fault[K]) & (TK < t_clear[K])
bad = act != (KIND < 3)        # float edge: grid time within 1e-6 of onset/clearing
if bad.any():
    print(f'dropping {int(bad.sum())} windows on a fault-boundary sample')
    K, TK, KIND, act = K[~bad], TK[~bad], KIND[~bad], act[~bad]
print(f'{len(K)} windows: kinds {np.bincount(KIND).tolist()}', flush=True)

DP = np.zeros((len(K), 2), np.float32)
order = rng.choice(len(K), args.batch, replace=False) if args.time_only else np.arange(len(K))
t0 = time.time()
for i in range(0, len(order), args.batch):
    j = order[i:i + args.batch]
    b = su.to_dev(su.make_batch(K[j], rng, tk_fixed=TK[j]))
    assert (b['active'].cpu().numpy() == act[j]).all()
    with torch.no_grad():
        o = model(b['feat'], b['x_meas'], hard=True, ctrl=True, vmask=None if args.no_vmask else b['vmask'])
    DP[j] = o['dP'].float().cpu().numpy()
    if su.device.type == 'cuda':
        torch.cuda.synchronize()
    el = time.time() - t0
    print(f'  {i + len(j)}/{len(order)}  {el:.0f}s', flush=True)
    if args.time_only:
        print(f'TIMING: {len(j)} windows in {el:.1f}s -> {len(K)} windows ~{el / len(j) * len(K) / 60:.1f} min')
        raise SystemExit

split = np.where(np.isin(K, va), 1, 0)
np.savez_compressed(args.out, k=K, tk=TK, kind=KIND, dp=DP, split=split, seconds=time.time() - t0)
nrm = np.linalg.norm(DP, axis=1)
summ = {'no_vmask': args.no_vmask, 'n': int(len(K)), 'n_train_sc': int(len(tr)), 'n_val_sc': int(len(va)),
        'kinds': np.bincount(KIND).tolist(), 'seconds': time.time() - t0,
        'mean_norm_by_kind': [float(nrm[KIND == q].mean()) for q in range(4)]}
json.dump(summ, open(args.out.replace('.npz', '_summary.json'), 'w'), indent=1)
print(json.dumps(summ, indent=1))
