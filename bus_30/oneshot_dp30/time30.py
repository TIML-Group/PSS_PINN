"""
time30.py -- single-decision CPU latency, 30-bus, batch 1, warm.

Timed span: raw 90-channel window (already buffered, numpy) -> featurise +
normalise (feat_mu/sd from the checkpoint) -> x_meas -> encoder -> dP
(one-shot head, or the teacher's RK4 cascade) -> dP as numpy. Same windows
(frozen seed-42 draw) for both; the two are interleaved per window.
"""
import json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common30 import TEACHER, DATA, BUS30, INSTANTS, OneShotHead30, load_head   # noqa: E402
from case30_common import Setup, featurize, D_IDX, W_IDX, PM_IDX                 # noqa: E402

import argparse
ap = argparse.ArgumentParser()
ap.add_argument('n', nargs='?', type=int, default=300)
ap.add_argument('--head', default='run_novmask', help='head folder (final checkpoint)')
ap.add_argument('--ref_head', default='run_teacher', help='earlier head, timed interleaved for reference')
ap.add_argument('--out', default='latency_cpu_final.json')
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
N, WARM = args.n, 30
torch.set_grad_enabled(False); torch.manual_seed(0)
dev = torch.device('cpu')
su = Setup(TEACHER, DATA, os.path.join(BUS30, 'case30_base.mat'),
           os.path.join(BUS30, 'case30_simulink_data.mat'), device=dev)
model = su.model.eval()
head = load_head(os.path.join(HERE, args.head, 'head.pt'), dev)
ref = load_head(os.path.join(HERE, args.ref_head, 'head.pt'), dev)
inst = json.load(open(INSTANTS))
ks = np.asarray(inst['ks'][:2048]); tk = np.asarray(inst['tk'][:2048])
sel = np.random.default_rng(0).choice(2048, N + WARM, replace=False)
wins = []
for i in sel:
    ie = int(round(tk[i] / su.DT)); i0 = ie - (su.W_STEPS - 1) * su.W_STRIDE
    wins.append(np.asarray(su.X[ks[i], i0:ie + 1:su.W_STRIDE], np.float32)[None])
MU, SD = su.FEAT_MU, su.FEAT_SD


def prep(win):
    feat = (featurize(win) - MU) / SD
    re = win[:, -1, :]; d = re[:, D_IDX]
    xm = np.concatenate([d - d[:, :1], re[:, W_IDX], re[:, PM_IDX]], 1)
    return torch.from_numpy(feat.astype(np.float32)), torch.from_numpy(xm.astype(np.float32))


def oneshot(win, h=None):
    f, xm = prep(win)
    return (h or head)(OneShotHead30.context(model, model.enc(f), xm)).numpy()


def oneshot_ref(win):
    return oneshot(win, ref)


def teacher(win):
    f, xm = prep(win)
    return model(f, xm, hard=True, ctrl=True)['dP'].numpy()


FNS = [('oneshot', oneshot), ('oneshot_ref', oneshot_ref), ('teacher_mlp_rk4', teacher)]
ts = {n: [] for n, _ in FNS}
for j, w in enumerate(wins):
    for name, fn in FNS[j % 3:] + FNS[:j % 3]:
        t0 = time.perf_counter(); fn(w); t1 = time.perf_counter()
        if j >= WARM:
            ts[name].append((t1 - t0) * 1e3)
res = {'device': 'cpu', 'n': N, 'warm': WARM, 'threads': torch.get_num_threads(),
       'head': args.head, 'ref_head': args.ref_head}
for k, v in ts.items():
    v = np.array(v)
    res[k] = dict(median_ms=float(np.median(v)), p95_ms=float(np.percentile(v, 95)),
                  mean_ms=float(v.mean()), max_ms=float(v.max()))
    print(f'{k:16s} median {np.median(v):8.3f} ms  p95 {np.percentile(v, 95):8.3f} ms', flush=True)
json.dump(res, open(os.path.join(HERE, args.out), 'w'), indent=1)
