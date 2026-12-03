"""
finetune30.py -- fine-tune the distilled one-shot head on the control objective,
through the model's own differentiable RK4 rollout (training only).

Start: run_novmask/head.pt (distilled from the mask-free teacher). Encoder frozen.
Loss = the teacher's refinement objective (refine_dp30.py) with lambda FIXED:
    mean ||dP||^2 + lam * mean_{actionable}( p_fail + w_viol * viol / limit )
p_fail = sigmoid((judged peak - (limit - margin)) / dp_tau) on the rollout with dP.
--loss_mask clear : judge the rollout only up to the next network change (vmask),
                    as the teacher was trained;
--loss_mask none  : judge the whole horizon (no clearing-time information).
Either way the head's INPUT is unchanged: the window up to t_k only.

Windows: the same 4-per-scenario train/val windows as the distillation
(teacher_targets_novmask/targets_s7.npz [+ s8]); targets unused, only (k, tk).
Checkpoint = lowest validation objective. Test split never loaded.

    python oneshot_dp30/finetune30.py --lam 0.70 --loss_mask clear --out oneshot_dp30/ft_l0.7_clear
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common30 import TEACHER, DATA, BUS30, OneShotHead30, load_head   # noqa: E402
from case30_common import Setup, actionable                            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--init', default=os.path.join(HERE, 'run_novmask', 'head.pt'))
ap.add_argument('--windows', nargs='+', default=[os.path.join(HERE, 'teacher_targets_novmask', f'targets_s{s}.npz') for s in (7, 8)])
ap.add_argument('--lam', type=float, default=0.70, help='teacher refine ended at lam 0.70')
ap.add_argument('--loss_mask', choices=['clear', 'none'], default='clear')
ap.add_argument('--epochs', type=int, default=60)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--batch', type=int, default=1024)
ap.add_argument('--patience', type=int, default=15)
ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(args.seed)

su = Setup(TEACHER, DATA, os.path.join(BUS30, 'case30_base.mat'),
           os.path.join(BUS30, 'case30_simulink_data.mat'))
model, dev, A = su.model, su.device, su.A
model.eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
LIM, TGT = model.limit, model.limit - model.margin

W = [np.load(f) for f in args.windows]
K = np.concatenate([w['k'] for w in W]).astype(int)
TK = np.concatenate([w['tk'] for w in W]).astype(float)
SP = np.concatenate([w['split'] for w in W])
tr, va = np.where(SP == 0)[0], np.where(SP == 1)[0]
assert set(K[tr]) <= set(su.idx_tr) and set(K[va]) <= set(su.idx_va)
rng = np.random.default_rng(0)


@torch.no_grad()
def precompute(sel):
    keys = ('ctx', 'x0', 'Yred', 'Pset', 'vmask', 'reach', 'need')
    out = {k: [] for k in keys}
    for i in range(0, len(sel), 512):
        j = sel[i:i + 512]
        b = su.to_dev(su.make_batch(K[j], rng, tk_fixed=TK[j]))
        o = model(b['feat'], b['x_meas'], hard=True, ctrl=False, vmask=b['vmask'])
        vm = b['vmask'] if args.loss_mask == 'clear' else torch.ones_like(b['vmask'])
        has = vm[:, int(round(model.grace / model.dt_roll)):].sum(1) > 0
        reach = actionable(has, b['x_meas'], b['active'], LIM)
        pk_t, _ = model.judged(b['fut'][:, :, 0:o['x0'].shape[1] // 3], b['vmask'])
        for k, v in (('ctx', OneShotHead30.context(model, o, b['x_meas'])), ('x0', o['x0']),
                     ('Yred', o['Yred']), ('Pset', o['Pset']), ('vmask', vm), ('reach', reach),
                     ('need', (pk_t > LIM) & reach)):
            out[k].append(v)
    return {k: torch.cat(v) for k, v in out.items()}


def objective(D, idx, head):
    dP = head(D['ctx'][idx])
    w = model.rollout(D['x0'][idx], D['Yred'][idx], D['Pset'][idx], dP=dP)
    vm = D['vmask'][idx] if args.loss_mask == 'clear' else None
    pk, _ = model.judged(w, vm)
    viol = model.violation(w, vm)
    rm = D['reach'][idx].float()
    env = ((torch.sigmoid((pk - TGT) / A['dp_tau']) + A['w_viol'] * viol / LIM) * rm).sum() / rm.sum().clamp(min=1)
    nrm = dP.pow(2).sum(1).mean()
    return nrm, env, dP, pk


t0 = time.time()
Dtr, Dva = precompute(tr), precompute(va)
print(f'precomputed train {len(tr)} / val {len(va)} windows ({time.time() - t0:.0f}s); '
      f'val needy (model judge) {int(Dva["need"].sum())}', flush=True)

hk = torch.load(args.init, map_location=dev, weights_only=False)
head = load_head(args.init, dev); head.train()
opt = torch.optim.AdamW(head.net.parameters(), lr=args.lr, weight_decay=1e-5)


@torch.no_grad()
def evaluate():
    head.eval()
    nr = en = 0.0; won = []; nrm_all = []
    for i in range(0, len(va), 1024):
        idx = torch.arange(i, min(i + 1024, len(va)), device=dev)
        n_, e_, dP, pk = objective(Dva, idx, head)
        m = len(idx); nr += float(n_) * m; en += float(e_) * m
        won.append((pk <= LIM)[Dva['need'][idx]]); nrm_all.append(dP.norm(dim=1))
    head.train()
    won = torch.cat(won)
    return {'obj': (nr + args.lam * en) / len(va), 'norm2': nr / len(va), 'env': en / len(va),
            'rescue_model': float(won.float().mean()) if len(won) else float('nan'),
            'mean_dP': float(torch.cat(nrm_all).mean())}


v0 = evaluate(); hist = [dict(epoch=-1, **v0)]
best, best_ep, since = v0['obj'], -1, 0
torch.save({**hk, 'finetune': vars(args), 'ft_epoch': -1, 'ft_val': v0}, os.path.join(args.out, 'head.pt'))
print(f'init  val obj {v0["obj"]:.5f}  env {v0["env"]:.5f}  rescue(model) {v0["rescue_model"]:.3f}  |dP| {v0["mean_dP"]:.4f}', flush=True)
g = torch.Generator(device='cpu').manual_seed(args.seed)
for ep in range(args.epochs):
    perm = torch.randperm(len(tr), generator=g).to(dev)
    for i in range(0, len(tr), args.batch):
        n_, e_, _, _ = objective(Dtr, perm[i:i + args.batch], head)
        opt.zero_grad(set_to_none=True)
        (n_ + args.lam * e_).backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
    v = evaluate(); hist.append(dict(epoch=ep, **v))
    flag = ''
    if v['obj'] < best - 1e-6:
        best, best_ep, since, flag = v['obj'], ep, 0, ' *'
        torch.save({**hk, 'head': head.state_dict(), 'finetune': vars(args), 'ft_epoch': ep, 'ft_val': v},
                   os.path.join(args.out, 'head.pt'))
    else:
        since += 1
    print(f'ep {ep:3d}  val obj {v["obj"]:.5f}  env {v["env"]:.5f}  rescue(model) {v["rescue_model"]:.3f}  '
          f'|dP| {v["mean_dP"]:.4f}  [{time.time() - t0:.0f}s]{flag}', flush=True)
    if since >= args.patience:
        break
json.dump({'args': vars(args), 'best_epoch': best_ep, 'init_val': v0, 'best_val': hist[best_ep + 1]},
          open(os.path.join(args.out, 'train_results.json'), 'w'), indent=1)
json.dump(hist, open(os.path.join(args.out, 'history.json'), 'w'))
print(f'best epoch {best_ep}  val obj {best:.5f}')
