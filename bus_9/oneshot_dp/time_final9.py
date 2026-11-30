"""
time_final9.py -- single-decision CPU latency, 9-bus, batch 1, warm.

Same timed span as time_neural.py (raw 33-channel window, already buffered ->
featurise -> encoder -> dP -> numpy), on CPU. The final head, a reference head
and the MLP+RK4 teacher are interleaved per window (rotating order) so they see
the same machine state. Frozen seed-42 draw windows.

    python oneshot_dp/time_final9.py --head run_teacher_v3_novmask --ref_head run_teacher_v3
"""
import argparse, json, os, time
import numpy as np
import torch

from oneshot_common import load_teacher, featurize, raw_windows, OneShotHead, DATA

ap = argparse.ArgumentParser()
ap.add_argument('--head', default='run_teacher_v3_novmask')
ap.add_argument('--ref_head', default='run_teacher_v3')
ap.add_argument('--n', type=int, default=300)
ap.add_argument('--warm', type=int, default=30)
ap.add_argument('--out', default='latency_cpu_final.json')
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_grad_enabled(False); torch.manual_seed(0)
dev = torch.device('cpu')

model, ck, A, S = load_teacher(dev)
model.eval()


def load(name):
    hk = torch.load(os.path.join(HERE, name, 'head.pt'), map_location=dev, weights_only=False)
    h = OneShotHead(hidden=hk['args']['hidden'], layers=hk['args']['layers']).to(dev)
    h.load_state_dict(hk['head']); return h.eval()


head, ref = load(args.head), load(args.ref_head)
X = np.load(os.path.join(DATA, 'X.npy'), mmap_mode='r')
md = np.load(os.path.join(DATA, 'meta.npz'))
DT = float(md['dt_solver'])
W_STEPS = ck['w_steps']; W_STRIDE = int(round(A['dt_window'] / DT))
inst = json.load(open(os.path.join(os.path.dirname(DATA), 'compare_out_s42', 'instants.json')))
ks = np.asarray(inst['ks'][:2048]); tk = np.asarray(inst['tk'][:2048])
sel = np.random.default_rng(0).choice(len(ks), args.n + args.warm, replace=False)
wins = [raw_windows(X, ks[i:i + 1], tk[i:i + 1], W_STEPS, W_STRIDE, DT) for i in sel]


def oneshot(win, h):
    feat, xm = featurize(win, 1)
    o = model.enc(torch.from_numpy(feat))
    c, _ = OneShotHead.context(model, o, torch.from_numpy(xm))
    return h(c).numpy()


def teacher(win):
    feat, xm = featurize(win, 1)
    return model(torch.from_numpy(feat), torch.from_numpy(xm), hard=True, ctrl=True)['dP'].numpy()


FNS = [('oneshot', lambda w: oneshot(w, head)), ('oneshot_ref', lambda w: oneshot(w, ref)),
       ('teacher_mlp_rk4', teacher)]
ts = {n: [] for n, _ in FNS}
for j, w in enumerate(wins):
    for name, fn in FNS[j % 3:] + FNS[:j % 3]:
        t0 = time.perf_counter(); fn(w); t1 = time.perf_counter()
        if j >= args.warm:
            ts[name].append((t1 - t0) * 1e3)
res = {'device': 'cpu', 'n': args.n, 'warm': args.warm, 'threads': torch.get_num_threads(),
       'head': args.head, 'ref_head': args.ref_head}
for k, v in ts.items():
    v = np.array(v)
    res[k] = dict(median_ms=float(np.median(v)), p95_ms=float(np.percentile(v, 95)),
                  mean_ms=float(v.mean()), max_ms=float(v.max()))
    print(f'{k:16s} median {np.median(v):8.3f} ms  p95 {np.percentile(v, 95):8.3f} ms', flush=True)
json.dump(res, open(os.path.join(HERE, args.out), 'w'), indent=1)
