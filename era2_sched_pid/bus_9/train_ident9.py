"""
train_ident9.py -- 9-bus Era-2 identification MLP (ported from bus_30_g12/train_ident_v2.py).

Usage:
    python train_ident9.py --variant cls --profile learned --trunk A
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ident_model9 import (  # noqa: E402
    IdentNet9, TRUNKS, featurize, NG, NB, C, NF, N_CLS,
    DT_W, W_STEPS, L_MAX, PROJ, BETA0, L_INIT,
)

BETA_MIN = 0.002

ap = argparse.ArgumentParser()
ap.add_argument('--variant', choices=['cls', 'reg'], default='cls')
ap.add_argument('--profile', default='learned', help="32 | 64 | 128 | none | learned")
ap.add_argument('--trunk', default='A', choices=['base', 'A', 'B'])
ap.add_argument('--data', default=os.path.join(HERE, 'data_v29'))
ap.add_argument('--epochs', type=int, default=300)
ap.add_argument('--patience', type=int, default=40)
ap.add_argument('--batch', type=int, default=512)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', default=os.path.join(HERE, 'ident_ckpt9'))
args = ap.parse_args()

LAM_A = 1.0
LAM_WIN = 0.05
LR, LR_MIN = 1e-3, 1e-5

torch.manual_seed(args.seed)
np.random.seed(args.seed)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
os.makedirs(args.out, exist_ok=True)
tag = f'{args.variant}_{args.profile}' + ('' if args.trunk == 'base' else f'_{args.trunk}')
t0 = time.time()

md = np.load(os.path.join(args.data, 'meta.npz'))
X = np.load(os.path.join(args.data, 'X.npy'), mmap_mode='r')
N, T, C_in = X.shape
assert C_in == C, (C_in, C)
LIB_PATH = os.path.join(HERE, 'library_v29.json')
LIB = json.load(open(LIB_PATH))['entries']
names = list(md['lib_names'])
CFG = [n for n in names if n.startswith('R1')]
assert len(CFG) == N_CLS - 1, (len(CFG), N_CLS)
cls = np.array([CFG.index(names[i]) + 1 for i in md['lib_R1']])
logg = {n: np.log(np.maximum(np.array(LIB[n]['gains']), 1e-6)).ravel() for n in names}
y_r1 = np.stack([logg[names[i]] for i in md['lib_R1']])
y_r2 = np.stack([logg[names[i]] if i >= 0 else logg['R0'] for i in md['lib_R2']])
m_r2 = (md['lib_R2'] >= 0)
alpha = md['meta_alpha'].astype(np.float32)
a_mask = ((md['y_type'] == 2) | (md['y_type'] == 1)).astype(np.float32)
split = md['split']
tf = md['y_t_fault']
i_f = np.round(tf / 1e-3).astype(int)
ST = int(round(DT_W / 1e-3))

cache = os.path.join(args.data, 'ident_windows.npz')
if os.path.exists(cache):
    z = np.load(cache)
    WON, WPRE = z['on'], z['pre']
else:
    rng = np.random.default_rng(1234)
    WON = np.empty((N, W_STEPS, C), np.float32)
    WPRE = np.empty((N, 2, W_STEPS, C), np.float32)
    span = W_STEPS * ST
    for k in range(N):
        WON[k] = X[k, i_f[k]:i_f[k] + span:ST]
        for r in range(2):
            s0 = int(rng.integers(100, i_f[k] - span))
            WPRE[k, r] = X[k, s0:s0 + span:ST]
    np.savez(cache, on=WON, pre=WPRE)
print(f'windows ready {WON.shape} ({time.time() - t0:.0f}s)', flush=True)

F_ON = featurize(WON)
F_PRE = featurize(WPRE)
tr = np.where(split == 1)[0]
va = np.where(split == 2)[0]
te = np.where(split == 3)[0]
allf = np.concatenate([F_ON[tr].reshape(-1, NF), F_PRE[tr].reshape(-1, NF)])
MU = allf.mean(0)
SD = allf.std(0)
SD[SD < 1e-6] = 1.0


def build(idx):
    on = (F_ON[idx] - MU) / SD
    pre = (F_PRE[idx].reshape(-1, W_STEPS, NF) - MU) / SD
    xin = np.concatenate([on, pre])
    n2 = 2 * len(idx)
    c = np.concatenate([cls[idx], np.zeros(n2, int)])
    a = np.concatenate([alpha[idx], np.zeros(n2, np.float32)])
    am = np.concatenate([a_mask[idx], np.zeros(n2, np.float32)])
    r0 = np.tile(logg['R0'], (n2, 1))
    y1 = np.concatenate([y_r1[idx], r0])
    y2 = np.concatenate([y_r2[idx], r0])
    m2 = np.concatenate([m_r2[idx], np.zeros(n2, bool)]).astype(np.float32)
    T_ = lambda v, dt=torch.float32: torch.as_tensor(v, dtype=dt, device=dev)
    return dict(x=T_(xin), c=T_(c, torch.long), a=T_(a), am=T_(am), y1=T_(y1), y2=T_(y2), m2=T_(m2))


D_tr, D_va = build(tr), build(va)
counts = np.bincount(cls[tr], minlength=N_CLS).astype(float)
counts[0] = 2 * len(tr)
wc = np.where(counts > 0, counts ** -0.5, 0.0)
wc = wc / wc[counts > 0].mean()
W_CLS = torch.as_tensor(wc, dtype=torch.float32, device=dev)


def loss_fn(net, o, b):
    if net.variant == 'cls':
        ce = nn.functional.cross_entropy(o['logits'], b['c'], weight=W_CLS)
        la = (b['am'] * (o['alpha'] - b['a']).abs()).sum() / b['am'].sum().clamp(min=1)
        main = ce + LAM_A * la
        parts = dict(ce=ce.item(), alpha_l1=la.item())
    else:
        l1 = (o['logg'][:, :3 * NG] - b['y1']).abs().mean(1)
        l2 = ((o['logg'][:, 3 * NG:] - b['y2']).abs().mean(1) * b['m2'])
        main = l1.mean() + l2.sum() / b['m2'].sum().clamp(min=1)
        parts = dict(r1=l1.mean().item())
    if net.profile == 'learned':
        main = main + LAM_WIN * net.L() / L_MAX
    return main, parts


@torch.no_grad()
def evaluate(net, D):
    net.eval()
    tot, n, corr = 0.0, 0, 0
    for i in range(0, len(D['x']), 2048):
        b = {k: v[i:i + 2048] for k, v in D.items()}
        o = net(b['x'])
        l, _ = loss_fn(net, o, b)
        tot += l.item() * len(b['x'])
        n += len(b['x'])
        if net.variant == 'cls':
            corr += (o['logits'].argmax(1) == b['c']).sum().item()
    net.train()
    return tot / n, (corr / n if net.variant == 'cls' else None)


net = IdentNet9(args.variant, args.profile, args.trunk).to(dev)
n_params = sum(p.numel() for p in net.parameters())
print(f'{tag}: trunk {args.trunk} {TRUNKS[args.trunk]}, {n_params} params', flush=True)
opt = torch.optim.Adam(net.parameters(), lr=LR)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=LR_MIN)
best, best_ep, wait, hist = np.inf, -1, 0, []
ntr = len(D_tr['x'])
BEST = None
for ep in range(args.epochs):
    if args.profile == 'learned':
        net.beta.fill_(max(BETA_MIN, BETA0 * (BETA_MIN / BETA0) ** (ep / max(1, args.epochs * 0.6))))
    perm = torch.randperm(ntr, device=dev)
    for i in range(0, ntr, args.batch):
        j = perm[i:i + args.batch]
        b = {k: v[j] for k, v in D_tr.items()}
        l, _ = loss_fn(net, net(b['x']), b)
        opt.zero_grad()
        l.backward()
        opt.step()
    sched.step()
    vl, vacc = evaluate(net, D_va)
    hist.append(dict(ep=ep, val=vl, val_acc=vacc, L=float(net.L().detach())))
    if vl < best - 1e-5:
        best, best_ep, wait = vl, ep, 0
        _, width, layers = TRUNKS[args.trunk]
        BEST = dict(
            state={k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
            variant=args.variant, trunk=args.trunk, profile=args.profile,
            L=float(net.L().detach()), feat_mu=MU, feat_sd=SD, cfg=CFG, lib_names=names,
            epoch=ep, val=vl, val_acc=vacc, n_params=n_params,
            consts=dict(DT_W=DT_W, W_STEPS=W_STEPS, PROJ=PROJ, LAM_A=LAM_A,
                        LAM_WIN=LAM_WIN, HIDDEN=width, MLP_LAYERS=layers, BETA_MIN=BETA_MIN),
            split=dict(train=tr, val=va, test=te),
        )
    else:
        wait += 1
    if ep % 10 == 0 or wait == 0:
        print(f'{tag} ep {ep:3d} val {vl:.4f}' + (f' acc {vacc:.4f}' if vacc is not None else '') +
              f'  L {float(net.L()) * 1000:.1f} ms  best@{best_ep}  ({time.time() - t0:.0f}s)', flush=True)
    if args.patience and wait >= args.patience:
        break

dst = os.path.join(args.out, f'{tag}.pt')
tmp = dst + '.tmp'
for attempt in range(10):
    try:
        torch.save(BEST, tmp)
        os.replace(tmp, dst)
        break
    except (RuntimeError, OSError) as e:
        print(f'save retry {attempt}: {e}', flush=True)
        time.sleep(2)
else:
    raise SystemExit(f'could not write {dst}')
json.dump(dict(tag=tag, best_epoch=best_ep, best_val=best, n_params=n_params, hist=hist, runtime_s=time.time() - t0),
          open(os.path.join(args.out, f'{tag}_hist.json'), 'w'), indent=1)
print(f'DONE {tag} best val {best:.4f} @ {best_ep}  L={BEST["L"]*1000:.2f}ms  ({time.time() - t0:.0f}s)', flush=True)
