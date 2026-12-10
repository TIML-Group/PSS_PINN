"""
train_cl9.py -- 9-bus closed-loop era-1 policy, trained end-to-end through the TRUE
reduced-network dynamics on the unified plant (pre-dynamics +-1.0 pu rail, Tg = 0.2 s).

Port of bus_30/oneshot_dp30/train_cl30.py:
  NG = 3, N_ACT = 3 (all machines actuate), extra_in = 5 (dP[0..2], clr, clr*(t-tc)) -> d_in = 156.
  Warm-started from run_teacher_v3_novmask/head.pt (new 5 input columns zero-init).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BUS9 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, BUS9)

from oneshot_common import TEACHER, DATA, OneShotHead, load_teacher  # noqa: E402
from e1_meas9 import E1Plant9, NG                                    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--cache', default=os.path.join(HERE, 'cl_cache', 'cache.pt'))
ap.add_argument('--init', default=os.path.join(HERE, 'run_teacher_v3_novmask', 'head.pt'))
ap.add_argument('--lam', type=float, default=3.0)
ap.add_argument('--epochs', type=int, default=20)
ap.add_argument('--lr', type=float, default=5e-4)
ap.add_argument('--batch', type=int, default=512)
ap.add_argument('--t_wd', type=float, default=1.0)
ap.add_argument('--post', type=float, default=1.5, help='judge until t_clear + post')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--max_batches', type=int, default=0)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(args.seed)

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
model, ck, A, S = load_teacher(dev, TEACHER, dtype=torch.float32)
model.eval()
for p_ in model.parameters():
    p_.requires_grad_(False)

md = np.load(os.path.join(DATA, 'meta.npz'))
LIM, TGT = model.limit, model.limit - model.margin
T_END = float(md['t'][-1])
TYPE_NAMES = ['gen', 'load', 'line']
y_type = md['y_type'].ravel().astype(int)
meta_loc = md['meta_loc'].ravel().astype(int)
meta_alpha = md['meta_alpha'].ravel()
tf_all = md['y_t_fault'].ravel()
tc_all = md['meta_t_clear'].ravel()

P_u = E1Plant9(S, dev, rail=1.0)

C = torch.load(args.cache, weights_only=False)
H, P = C['h'], C['P']
STRIDE = int(round(P / H))
G_k, G_t = C['G_k'], C['G_t']
ENC = torch.tensor(C['ENC'], device=dev)
X0C = torch.tensor(C['X0C'], device=dev)
XM = torch.tensor(C['XM'], device=dev)
FREE = torch.tensor(C['FREE'], device=dev)
SPLIT = dict(zip(C['SC'], C['SPLIT']))

first, last = {}, {}
for i, k in enumerate(G_k):
    first.setdefault(int(k), i)
    last[int(k)] = i
G_last = np.array([last[int(k)] for k in G_k])

# Precompute faulted (Mf, Nf, dPm) once per scenario in SC (eliminates per-batch Python Kron-solve overhead)
N_SC_TOTAL = len(y_type)
MF_ALL = torch.empty(N_SC_TOTAL, NG, NG, dtype=torch.float32, device=dev)
NF_ALL = torch.empty(N_SC_TOTAL, NG, NG, dtype=torch.float32, device=dev)
DPM_ALL = torch.zeros(N_SC_TOTAL, NG, dtype=torch.float32, device=dev)
sc_unique_idx = list(first.keys())
bt_pre = P_u.batch([dict(
    type=TYPE_NAMES[int(y_type[k]) - 1],
    loc=int(meta_loc[k]),
    alpha=float(meta_alpha[k]),
    t_fault=float(tf_all[k]),
    t_clear=float(tc_all[k]),
) for k in sc_unique_idx])
idx_t_pre = torch.as_tensor(sc_unique_idx, dtype=torch.long, device=dev)
MF_ALL[idx_t_pre] = bt_pre['Mf']
NF_ALL[idx_t_pre] = bt_pre['Nf']
DPM_ALL[idx_t_pre] = bt_pre['dPm']
MP_PRE, NP_PRE = P_u.Yp, P_u.Vp
MP_ONE, NP_ONE = S.pe_consts(MP_PRE)

hk = torch.load(args.init, map_location=dev, weights_only=False)
head = OneShotHead(hidden=hk['args']['hidden'], layers=hk['args']['layers'], dp_max=1.0, extra_in=5).to(dev)
sd = head.state_dict()
for k_, v in hk['head'].items():
    if sd[k_].shape == v.shape:
        sd[k_].copy_(v)
    elif k_ in ('mu', 'sd'):
        sd[k_][:v.shape[0]].copy_(v)
    else:
        sd[k_].zero_()
        sd[k_][:, :v.shape[1]].copy_(v)
head.load_state_dict(sd)


def pick_instants(scen, rng):
    out = []
    for k in scen:
        i0, i1 = first[int(k)], last[int(k)]
        t = G_t[i0:i1 + 1]
        age = t - tf_all[k]
        for lo, hi in ((0, .05), (.05, .2), (.2, 99)):
            m = np.where((age >= lo - 1e-9) & (age < hi - 1e-9) & (t < tc_all[k] - 1e-9))[0]
            if m.size:
                out.append(i0 + rng.choice(m))
        m = np.where(age < -1e-9)[0]
        if m.size:
            out.append(i0 + rng.choice(m))
    return np.array(out)


def rollout(gi, train=True):
    n = len(gi)
    ks = G_k[gi]
    tk = G_t[gi]
    ks_t = torch.as_tensor(ks, dtype=torch.long, device=dev)
    bt = dict(
        n=n,
        Mf=MF_ALL[ks_t],
        Nf=NF_ALL[ks_t],
        dPm=DPM_ALL[ks_t],
        Mp=MP_ONE.expand(n, NG, NG),
        Np=NP_ONE.expand(n, NG, NG),
        tf=torch.tensor(tf_all[ks], dtype=torch.float32, device=dev),
        tc=torch.tensor(tc_all[ks], dtype=torch.float32, device=dev),
    )
    tf, tc = bt['tf'], bt['tc']
    tk_t = torch.tensor(tk, dtype=torch.float32, device=dev)
    t_end = np.minimum(tc_all[ks] + args.post, T_END)
    t_end_t = torch.tensor(t_end, dtype=torch.float32, device=dev)
    n_steps = int(np.ceil((t_end - tk).max() / H))
    x = FREE[torch.as_tensor(gi, device=dev)]
    gidx = torch.as_tensor(gi, device=dev)
    glast = torch.as_tensor(G_last[gi], device=dev)
    dP = torch.zeros(n, NG, device=dev)
    inband0 = (x[:, NG:2 * NG] - 1).abs().amax(1) <= LIM
    peak = torch.full((n,), -1.0, device=dev)
    exs = torch.zeros(n, device=dev)
    cnt = torch.zeros(n, device=dev)
    eff = torch.zeros(n, device=dev)
    effn = torch.zeros(n, device=dev)

    for i in range(n_steps):
        t_now = tk_t + i * H
        if i % STRIDE == 0:
            g = gidx + i // STRIDE
            live = g <= glast
            gc = torch.minimum(g, glast)
            corr = x - FREE[gc]
            corr = torch.cat([corr[:, :NG] - corr[:, :1], corr[:, NG:]], 1)
            xm = XM[gc] + corr
            ctx = torch.cat([ENC[gc].float(), xm + X0C[gc]], 1)
            clr = (t_now >= tc).float()
            extra = torch.stack([dP[:, 0], dP[:, 1], dP[:, 2], clr, clr * (t_now - tc).clamp(0, 1)], 1)
            new = head(torch.cat([ctx, extra], 1))
            taper = torch.where(t_now >= tc, (1 - (t_now - tc) / args.t_wd).clamp(0, 1), torch.ones_like(tc))
            dP = new * (taper * live.float()).unsqueeze(1)
        tm = t_now + H / 2
        x = P_u.step(x, tm, H, bt, dP)
        t_new = t_now + H
        judge = ((t_new >= tk_t + model.grace) & (t_new <= t_end_t)).float()
        dev_ = (x[:, NG:2 * NG] - 1).abs()
        peak = torch.maximum(peak, dev_.amax(1) * judge - (1 - judge))
        exs = exs + torch.relu(dev_ - TGT).mean(1) * judge
        cnt = cnt + judge
        on = (t_new <= t_end_t).float()
        eff = eff + dP.pow(2).sum(1) * on
        effn = effn + on

    viol = exs / cnt.clamp(min=1)
    env = torch.sigmoid((peak - TGT) / A['dp_tau']) + A['w_viol'] * viol / LIM
    rm = inband0.float()
    loss = (eff / effn.clamp(min=1)).mean() + args.lam * (env * rm).sum() / rm.sum().clamp(min=1)
    return loss, peak.detach(), inband0


@torch.no_grad()
def free_peaks(gi):
    b = head.net[-1].bias.data.clone()
    wl = head.net[-1].weight.data.clone()
    head.net[-1].weight.data.zero_()
    head.net[-1].bias.data.zero_()
    out = []
    for s in range(0, len(gi), 512):
        _, pk, ib = rollout(gi[s:s + 512], train=False)
        out.append((pk, ib))
    head.net[-1].weight.data.copy_(wl)
    head.net[-1].bias.data.copy_(b)
    return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])


va_sc = [k for k in first if SPLIT[k] == 1]
VA = pick_instants(va_sc, np.random.default_rng(123))
PK_FREE, IB = free_peaks(VA)
NEED = (PK_FREE > LIM) & IB
HEALTHY = (PK_FREE >= 0) & (PK_FREE <= LIM)
print(f'val instants {len(VA)}: needy {int(NEED.sum())}, healthy {int(HEALTHY.sum())}', flush=True)


@torch.no_grad()
def evaluate():
    head.eval()
    pk = torch.cat([rollout(VA[s:s + 512], train=False)[1] for s in range(0, len(VA), 512)])
    head.train()
    ok = pk <= LIM
    resc = float(ok[NEED].float().mean())
    harm = int((HEALTHY & ~ok).sum())
    return {'rescue': resc, 'harmed': harm, 'score': resc - harm / max(int(NEED.sum()), 1)}


opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-5)
tr_sc = np.array([k for k in first if SPLIT[k] == 0])
v0 = evaluate()
hist = [dict(epoch=-1, **v0)]
best = v0['score']
best_ep = -1
torch.save({'head': head.state_dict(), 'args': {'hidden': hk['args']['hidden'], 'layers': hk['args']['layers']},
            'extra_in': 5, 'cl': vars(args), 'epoch': -1, 'val': v0}, os.path.join(args.out, 'policy.pt'))
print(f'init  val rescue {v0["rescue"]:.3f}  harmed {v0["harmed"]}', flush=True)
rng = np.random.default_rng(args.seed)
t0 = time.time()
for ep in range(args.epochs):
    gi_all = rng.permutation(pick_instants(tr_sc, rng))
    tot = 0.0
    nb = 0
    for s in range(0, len(gi_all), args.batch):
        loss, _, _ = rollout(gi_all[s:s + args.batch])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        tot += float(loss.detach())
        nb += 1
        if args.max_batches and nb >= args.max_batches:
            break
    v = evaluate()
    hist.append(dict(epoch=ep, loss=tot / nb, **v))
    flag = ''
    if v['score'] > best:
        best, best_ep, flag = v['score'], ep, ' *'
        torch.save({'head': head.state_dict(), 'args': {'hidden': hk['args']['hidden'], 'layers': hk['args']['layers']},
                    'extra_in': 5, 'cl': vars(args), 'epoch': ep, 'val': v}, os.path.join(args.out, 'policy.pt'))
    print(f'ep {ep:3d}  loss {tot / nb:.4f}  val rescue {v["rescue"]:.3f}  harmed {v["harmed"]}  [{time.time() - t0:.0f}s]{flag}', flush=True)
    json.dump(hist, open(os.path.join(args.out, 'history.json'), 'w'))
    if args.max_batches:
        break
json.dump({'args': vars(args), 'best_epoch': best_ep, 'init_val': v0, 'best_val': hist[best_ep + 1]},
          open(os.path.join(args.out, 'train_results.json'), 'w'), indent=1)
print(f'best epoch {best_ep}')
