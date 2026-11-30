"""
train30.py -- train the 30-bus one-shot head on the teacher targets.

Frozen MLP encoder (case30_fullmlp_ctrl/refined) -> OneShotHead30 (2x128 tanh,
same as the 9-bus v1/v3 head) -> dP for G1, G2. Inputs are built by
Setup.make_batch from the window ending at each decision time tk (measurements
up to tk only). Fit on train-scenario windows, checkpoint = lowest val MSE
(val-scenario windows). The test split is never loaded.

    python oneshot_dp30/train30.py          (from bus_30)
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common30 import TEACHER, DATA, BUS30, OneShotHead30     # noqa: E402
from case30_common import Setup                              # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--out', default=os.path.join(HERE, 'run_teacher'))
ap.add_argument('--targets', nargs='+', default=[os.path.join(HERE, 'teacher_targets', 'targets.npz')])
ap.add_argument('--oracle_vt', action='store_true', help='DIAGNOSTIC ONLY (not deployable): append the true time to the next network change, as the teacher vmask sees it')
ap.add_argument('--w_gen', type=float, default=1.0, help='loss weight on windows whose teacher |dP| > 0.1 (needy-like)')
ap.add_argument('--epochs', type=int, default=4000)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--wd', type=float, default=1e-5)
ap.add_argument('--batch', type=int, default=1024)
ap.add_argument('--hidden', type=int, default=128)
ap.add_argument('--layers', type=int, default=2)
ap.add_argument('--patience', type=int, default=400)
ap.add_argument('--seed', type=int, default=42)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(args.seed); np.random.seed(args.seed)

su = Setup(TEACHER, DATA, os.path.join(BUS30, 'case30_base.mat'),
           os.path.join(BUS30, 'case30_simulink_data.mat'))
model, dev = su.model, su.device
model.eval()
for p_ in model.parameters():
    p_.requires_grad_(False)

_T = [np.load(f) for f in args.targets]
TK_, TT_, TS_, KD_ = (np.concatenate([t[c] for t in _T]) for c in ('k', 'tk', 'split', 'kind'))
TK_ = TK_.astype(int); TY_ = np.concatenate([t['dp'] for t in _T]).astype(np.float32)
tr = np.where(TS_ == 0)[0]; va = np.where(TS_ == 1)[0]
assert set(TK_[tr]) <= set(su.idx_tr) and set(TK_[va]) <= set(su.idx_va)
rng = np.random.default_rng(0)


@torch.no_grad()
def contexts(sel):
    out = []
    for i in range(0, len(sel), 512):
        j = sel[i:i + 512]
        b = su.to_dev(su.make_batch(TK_[j], rng, tk_fixed=TT_[j]))
        o = model.enc(b['feat'])
        c = OneShotHead30.context(model, o, b['x_meas'])
        if args.oracle_vt:
            c = torch.cat([c, torch.tensor(b['valid_t'], dtype=c.dtype, device=dev).unsqueeze(1)], 1)
        out.append(c)
    return torch.cat(out)


t0 = time.time()
Ctr, Cva = contexts(tr), contexts(va)
Ytr = torch.tensor(TY_[tr], device=dev); Yva = torch.tensor(TY_[va], device=dev)
Wtr = 1.0 + (args.w_gen - 1.0) * (Ytr.norm(dim=1) > 0.1).float()   # train loss weights only; val MSE unweighted
print(f'contexts: train {tuple(Ctr.shape)} val {tuple(Cva.shape)} ({time.time()-t0:.1f}s)', flush=True)

head = OneShotHead30(hidden=args.hidden, layers=args.layers, dp_max=model.dp_max,
                     extra_in=int(args.oracle_vt)).to(dev)
head.mu.copy_(Ctr.mean(0)); head.sd.copy_(Ctr.std(0).clamp_min(1e-4))
opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.wd)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
best, best_ep, hist, n = 1e9, -1, [], len(tr)
for ep in range(args.epochs):
    head.train()
    perm = torch.randperm(n, device=dev)
    for i in range(0, n, args.batch):
        b = perm[i:i + args.batch]
        loss = (Wtr[b] * (head(Ctr[b]) - Ytr[b]).pow(2).sum(1)).sum() / Wtr[b].sum()
        opt.zero_grad(); loss.backward(); opt.step()
    sched.step()
    head.eval()
    with torch.no_grad():
        ltr = float((head(Ctr) - Ytr).pow(2).sum(1).mean())
        lva = float((head(Cva) - Yva).pow(2).sum(1).mean())
    hist.append((ep, ltr, lva))
    if lva < best:
        best, best_ep = lva, ep
        torch.save({'head': head.state_dict(), 'epoch': ep, 'val_mse': lva, 'args': vars(args),
                    'dp_max': float(model.dp_max), 'teacher': os.path.relpath(TEACHER, BUS30),
                    'target': 'teacher dP @ 4 windows/scenario'}, os.path.join(args.out, 'head.pt'))
    if ep % 200 == 0:
        print(f'ep {ep:5d}  train {ltr:.5f}  val {lva:.5f}  best {best:.5f}@{best_ep}', flush=True)
    if ep - best_ep > args.patience:
        break

head.load_state_dict(torch.load(os.path.join(args.out, 'head.pt'), map_location=dev, weights_only=False)['head'])
head.eval()
with torch.no_grad():
    pva = head(Cva).cpu().numpy()
yv, kv = TY_[va], KD_[va]
res = dict(best_epoch=best_ep, val_mse=best,
           val_rmse_l2=float(np.sqrt(((pva - yv) ** 2).sum(1).mean())),
           val_rmse_zero_pred=float(np.sqrt((yv ** 2).sum(1).mean())),
           val_rmse_by_kind=[float(np.sqrt(((pva - yv)[kv == q] ** 2).sum(1).mean())) for q in range(4)],
           val_rmse_by_type={tn: float(np.sqrt(((pva - yv)[(su.y_type[TK_[va]] == t + 1) & (kv < 3)] ** 2).sum(1).mean()))
                             for t, tn in enumerate(['gen', 'load', 'line'])},
           val_corr_per_gen=[float(np.corrcoef(pva[:, g], yv[:, g])[0, 1]) for g in range(2)],
           val_mean_l2_pred=float(np.linalg.norm(pva, axis=1).mean()),
           val_mean_l2_label=float(np.linalg.norm(yv, axis=1).mean()),
           n_train=int(n), n_val=int(len(va)))
json.dump(res, open(os.path.join(args.out, 'train_results.json'), 'w'), indent=1)
json.dump(hist, open(os.path.join(args.out, 'history.json'), 'w'))
print(json.dumps(res, indent=1))
