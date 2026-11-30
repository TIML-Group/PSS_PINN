"""
gen_teacher_targets.py
======================
Teacher-distillation targets for the one-shot head (v3): run the paper's
MLP+RK4 controller (receding_fullmlp/refined/best.pt) on sampled decision
windows of the 9-bus TRAIN + VAL scenarios and save the dP it recommends.

Four windows per scenario (decision time tk, same range as the teacher's
training and the frozen draw: 1.0 s <= tk <= t_end - horizon):
  kind 0  early fault   age in [0, 50) ms
  kind 1  mid fault     age in [50, 200) ms
  kind 2  later fault   age in [200 ms, clearing)   (falls back to [0, clearing) for short faults)
  kind 3  no fault      pre-fault [1.0 s, t_fault) or post-clearing [t_clear, 6.5 s), 50/50
A fault window that cannot fit in the range is replaced by a no-fault window.

The teacher is called exactly as in verify_true.py: model(feat, x_meas,
hard=True, ctrl=True, vmask=vmask), with vmask built from the time to the next
network change (as verify_true.make_batch). The test split is never touched.

    python oneshot_dp/gen_teacher_targets.py --time_only    (one timed batch)
    python oneshot_dp/gen_teacher_targets.py
"""
import argparse, json, os, time
import numpy as np
import torch

from oneshot_common import load_teacher, featurize, raw_windows, DATA

ap = argparse.ArgumentParser()
ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), 'teacher_targets', 'targets.npz'))
ap.add_argument('--per_sc', type=int, default=4)
ap.add_argument('--batch', type=int, default=512)
ap.add_argument('--seed', type=int, default=7)
ap.add_argument('--time_only', action='store_true')
ap.add_argument('--no_vmask', action='store_true', help='call the teacher with vmask=None: no clearing/onset-time knowledge in the targets')
args = ap.parse_args()
os.makedirs(os.path.dirname(args.out), exist_ok=True)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model, ck, A, S = load_teacher(dev)
X = np.load(os.path.join(DATA, 'X.npy'), mmap_mode='r')
md = np.load(os.path.join(DATA, 'meta.npz'))
DT = float(md['dt_solver']); t_grid = md['t']
t_fault = md['y_t_fault'].ravel(); t_clear = md['meta_t_clear'].ravel()
W_STEPS = ck['w_steps']; W_STRIDE = int(round(A['dt_window'] / DT))
N_ROLL = int(round(A['horizon'] / A['dt_roll']))
LO, HI = A['w_max'], float(t_grid[-1]) - A['horizon']
assert args.per_sc == 4

tr = np.asarray(ck['split']['train']); va = np.asarray(ck['split']['val'])
assert not np.intersect1d(np.r_[tr, va], np.asarray(ck['split']['test'])).size
rng = np.random.default_rng(args.seed)


def grid_pick(a, b):
    """uniform recorded sample time in [a, b); None if there is none."""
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
        lo_, hi_ = max(t_fault[k] + o0, a), min(t_fault[k] + o1, b)
        t = grid_pick(lo_, hi_)
        if kind == 2 and t is None:
            t = grid_pick(a, b)
        if t is not None:
            K.append(k); TK.append(t); KIND.append(kind)
        else:
            K.append(k); TK.append(nofault(k)); KIND.append(3)
    K.append(k); TK.append(nofault(k)); KIND.append(3)
K, TK, KIND = np.array(K), np.array(TK), np.array(KIND)
act = (TK >= t_fault[K]) & (TK < t_clear[K])
assert (act == (KIND < 3)).all(), 'kind/active mismatch'
print(f'{len(K)} windows: kinds {np.bincount(KIND).tolist()}', flush=True)


@torch.no_grad()
def teacher(kb, tb):
    win = raw_windows(X, kb, tb, W_STEPS, W_STRIDE, DT)
    feat, xm = featurize(win, len(kb))
    active = (tb >= t_fault[kb]) & (tb < t_clear[kb])
    t_change = np.where(active, t_clear[kb], np.where(tb < t_fault[kb], t_fault[kb], np.inf))
    valid_t = np.clip(t_change - tb, 0.0, A['horizon'])
    step_t = np.arange(N_ROLL + 1) * A['dt_roll']
    vmask = torch.tensor((step_t[None] <= valid_t[:, None]).astype(np.float32), device=dev)
    o = model(torch.tensor(feat, device=dev), torch.tensor(xm, device=dev),
              hard=True, ctrl=True, vmask=None if args.no_vmask else vmask)
    return o['dP'].float().cpu().numpy()


DP = np.zeros((len(K), 3), np.float32); t0 = time.time()
order = np.arange(len(K))
if args.time_only:
    order = rng.choice(len(K), args.batch, replace=False)
for i in range(0, len(order), args.batch):
    j = order[i:i + args.batch]
    DP[j] = teacher(K[j], TK[j])
    if dev.type == 'cuda':
        torch.cuda.synchronize()
    el = time.time() - t0
    print(f'  {i + len(j)}/{len(order)}  {el:.0f}s  (eta {el / (i + len(j)) * (len(order) - i - len(j)):.0f}s)', flush=True)
    if args.time_only:
        print(f'TIMING: {len(j)} windows in {el:.1f}s -> full {len(K)} windows ~{el / len(j) * len(K) / 60:.1f} min')
        raise SystemExit

split = np.where(np.isin(K, va), 1, 0)
np.savez_compressed(args.out, k=K, tk=TK, kind=KIND, dp=DP, split=split, seconds=time.time() - t0)
nrm = np.linalg.norm(DP, axis=1)
summ = {'no_vmask': args.no_vmask, 'n': int(len(K)), 'seconds': time.time() - t0,
        'mean_norm_by_kind': [float(nrm[KIND == q].mean()) for q in range(4)],
        'frac_nonzero_by_kind': [float((nrm[KIND == q] > 1e-3).mean()) for q in range(4)]}
json.dump(summ, open(args.out.replace('.npz', '_summary.json'), 'w'), indent=1)
print(json.dumps(summ, indent=1))
