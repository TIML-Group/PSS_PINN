"""
train_cl30.py -- closed-loop era-1 policy, trained end to end through the TRUE
reduced-network dynamics (training-time simulator; the policy never sees the
network, the clearing time in advance, or the future).

Policy (20 Hz, ZOH): dP_j = OneShotHead30([z, p, alpha, x0_now], extra) with
  [z, p, alpha] : frozen encoder on the measurement window ending at t_j
                  (recorded window; approximation: electrical channels uncontrolled)
  x0_now        : measured machine state under control
                  = recorded x_meas + (sim_ctrl - sim_free) + 0.1 * x0_corr
  extra         : dP currently applied (2), cleared flag, time since clearing (<= 1 s)
The clearing flag arrives AT clearing (relay signal, as era 2's R2 switch), never before.
Decisions from t_k until t_clear + 1.0 s; after clearing the output is multiplied by a
fixed taper 1 - (t - t_clear)/1.0, so dP is 0 by t_clear + 1 s (the policy learns
the withdrawal shape inside that envelope). +-dp_max rail unchanged.

Loss (teacher's form, true dynamics, judged from t_k + grace to t_clear + 1.5 s):
  time-mean ||dP||^2 + lam * mean_{in-band at t_k}( p_fail + w_viol * viol / limit )
Init: run_novmask head (new input columns zero). Checkpoint by validation
true-dynamics rescue (needy, through t_clear + 1.5 s) minus harmed/needy.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common30 import TEACHER, DATA, BUS30, OneShotHead30     # noqa: E402
from case30_common import Setup                              # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--cache', default=os.path.join(HERE, 'cl_cache', 'cache.pt'))
ap.add_argument('--init', default=os.path.join(HERE, 'run_novmask', 'head.pt'))
ap.add_argument('--lam', type=float, default=0.7)
ap.add_argument('--epochs', type=int, default=20)
ap.add_argument('--lr', type=float, default=3e-4)
ap.add_argument('--batch', type=int, default=128)
ap.add_argument('--t_wd', type=float, default=1.0)
ap.add_argument('--post', type=float, default=1.5, help='judge until t_clear + post')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--check_single', action='store_true', help='sanity: one decision at t_k, held, stepped off at clearing')
ap.add_argument('--max_batches', type=int, default=0, help='smoke test')
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(args.seed)

su = Setup(TEACHER, DATA, os.path.join(BUS30, 'case30_base.mat'),
           os.path.join(BUS30, 'case30_simulink_data.mat'))
model, dev, S, A = su.model, su.device, su.S, su.A
model.eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
NG = 6; LIM, TGT = model.limit, model.limit - model.margin
T_END = float(su.t_grid[-1])

C = torch.load(args.cache, weights_only=False)
H, P = C['h'], C['P']; STRIDE = int(round(P / H))
G_k, G_t = C['G_k'], C['G_t']
ENC = torch.tensor(C['ENC'], device=dev); X0C = torch.tensor(C['X0C'], device=dev)
XM = torch.tensor(C['XM'], device=dev); FREE = torch.tensor(C['FREE'], device=dev)
SPLIT = dict(zip(C['SC'], C['SPLIT']))
tf_all, tc_all = su.t_fault, su.t_clear
# per-scenario grid ranges
first = {}; last = {}
for i, k in enumerate(G_k):
    first.setdefault(k, i); last[k] = i
G_last = np.array([last[k] for k in G_k])

# head with 4 extra inputs, warm-started from the distilled head
hk = torch.load(args.init, map_location=dev, weights_only=False)
head = OneShotHead30(hidden=hk['args']['hidden'], layers=hk['args']['layers'], dp_max=1.0, extra_in=4).to(dev)
sd = head.state_dict()
for k_, v in hk['head'].items():
    if sd[k_].shape == v.shape:
        sd[k_].copy_(v)
    elif k_ in ('mu', 'sd'):
        sd[k_][:v.shape[0]].copy_(v)
    else:                                   # first Linear weight: (hidden, 460) -> (hidden, 464)
        sd[k_].zero_(); sd[k_][:, :v.shape[1]].copy_(v)
head.load_state_dict(sd)


def pick_instants(scen, rng):
    """4 grid instants per scenario: fault age 0-50 ms, 50-200 ms, >=200 ms, pre-fault."""
    out = []
    for k in scen:
        i0, i1 = first[k], last[k]
        t = G_t[i0:i1 + 1]; age = t - tf_all[k]
        for lo, hi in ((0, .05), (.05, .2), (.2, 99)):
            m = np.where((age >= lo - 1e-9) & (age < hi - 1e-9) & (t < tc_all[k] - 1e-9))[0]
            if m.size:
                out.append(i0 + rng.choice(m))
        m = np.where(age < -1e-9)[0]
        if m.size:
            out.append(i0 + rng.choice(m))
    return np.array(out)


def rollout(gi, train=True):
    """Closed loop from grid instants gi. Returns loss terms and per-sample stats."""
    n = len(gi); ks = G_k[gi]; tk = G_t[gi]
    Yf, dPm = su.true_network(ks)
    Mf, Nf = S.pe_consts(Yf); Mp, Np = S.pe_consts(S.Yred_pre.expand(n, NG, NG))
    tf = torch.tensor(tf_all[ks], dtype=torch.float32, device=dev)
    tc = torch.tensor(tc_all[ks], dtype=torch.float32, device=dev)
    tk_t = torch.tensor(tk, dtype=torch.float32, device=dev)
    t_end = np.minimum(tc_all[ks] + args.post, T_END)
    t_end_t = torch.tensor(t_end, dtype=torch.float32, device=dev)
    n_steps = int(np.ceil((t_end - tk).max() / H))
    x = FREE[torch.as_tensor(gi, device=dev)]
    gidx = torch.as_tensor(gi, device=dev); glast = torch.as_tensor(G_last[gi], device=dev)
    dP = torch.zeros(n, 2, device=dev); dP6 = torch.zeros(n, NG, device=dev)
    inband0 = (x[:, NG:2 * NG] - 1).abs().amax(1) <= LIM
    peak = torch.full((n,), -1.0, device=dev); exs = torch.zeros(n, device=dev)
    cnt = torch.zeros(n, device=dev); eff = torch.zeros(n, device=dev); effn = torch.zeros(n, device=dev)
    for i in range(n_steps):
        t_now = tk_t + i * H
        if i % STRIDE == 0:
            g = gidx + i // STRIDE
            live = g <= glast
            gc = torch.minimum(g, glast)
            corr = x - FREE[gc]
            corr = torch.cat([corr[:, :NG] - corr[:, :1], corr[:, NG:]], 1)   # x_meas angles are relative to machine 1
            xm = XM[gc] + corr
            ctx = torch.cat([ENC[gc].float(), xm + X0C[gc]], 1)
            clr = (t_now >= tc).float()
            extra = torch.stack([dP[:, 0], dP[:, 1], clr, clr * (t_now - tc).clamp(0, 1)], 1)
            new = head(torch.cat([ctx, extra], 1))
            taper = torch.where(t_now >= tc, (1 - (t_now - tc) / args.t_wd).clamp(0, 1), torch.ones_like(tc))
            if args.check_single:
                if i == 0:
                    dP_hold = new
                new = dP_hold * (t_now < tc).float().unsqueeze(1)
                taper = torch.ones_like(tc)
            dP = new * (taper * live.float()).unsqueeze(1)
            dP6 = model.scatter_dp(dP)
        tm = t_now + H / 2
        act = (tm >= tf) & (tm < tc)
        M = torch.where(act.view(n, 1, 1), Mf, Mp); N = torch.where(act.view(n, 1, 1), Nf, Np)
        Ps = S.Pm0.unsqueeze(0) + dPm * act.view(n, 1).float() + dP6
        x = S.rk4_real(x, M, N, Ps, H)
        t_new = t_now + H
        judge = ((t_new >= tk_t + model.grace) & (t_new <= t_end_t)).float()
        dev_ = (x[:, NG:2 * NG] - 1).abs()
        peak = torch.maximum(peak, dev_.amax(1) * judge - (1 - judge))
        exs = exs + torch.relu(dev_ - TGT).mean(1) * judge; cnt = cnt + judge
        on = (t_new <= t_end_t).float()
        eff = eff + dP.pow(2).sum(1) * on; effn = effn + on
    viol = exs / cnt.clamp(min=1)
    env = torch.sigmoid((peak - TGT) / A['dp_tau']) + A['w_viol'] * viol / LIM
    rm = inband0.float()
    loss = (eff / effn.clamp(min=1)).mean() + args.lam * (env * rm).sum() / rm.sum().clamp(min=1)
    return loss, peak.detach(), inband0


# validation set: fixed instants, need / healthy from the uncontrolled run (same machinery, head off)
va_sc = [k for k in first if SPLIT[k] == 1]
VA = pick_instants(va_sc, np.random.default_rng(123))


@torch.no_grad()
def free_peaks(gi):
    w = head.net[0].weight.data.clone(); b = head.net[-1].bias.data.clone(); wl = head.net[-1].weight.data.clone()
    head.net[-1].weight.data.zero_(); head.net[-1].bias.data.zero_()
    out = []
    for s in range(0, len(gi), 512):
        _, pk, ib = rollout(gi[s:s + 512], train=False)
        out.append((pk, ib))
    head.net[-1].weight.data.copy_(wl); head.net[-1].bias.data.copy_(b)
    return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])


PK_FREE, IB = free_peaks(VA)
if args.check_single:
    NEED = (PK_FREE > LIM) & IB; HEALTHY = (PK_FREE >= 0) & (PK_FREE <= LIM)
    pk = torch.cat([rollout(VA[s:s + 512], train=False)[1] for s in range(0, len(VA), 512)])
    act0 = torch.as_tensor((G_t[VA] >= tf_all[G_k[VA]]) & (G_t[VA] < tc_all[G_k[VA]]), device=dev)
    for nm, m in (('all', NEED), ('active at t_k', NEED & act0)):
        print(f'check_single {nm}: needy {int(m.sum())} rescue {float((pk <= LIM)[m].float().mean()):.3f}')
    print(f'harmed {int((HEALTHY & (pk > LIM)).sum())} / {int(HEALTHY.sum())}')
    raise SystemExit
NEED = (PK_FREE > LIM) & IB; HEALTHY = (PK_FREE >= 0) & (PK_FREE <= LIM)
print(f'val instants {len(VA)}: needy {int(NEED.sum())}, healthy {int(HEALTHY.sum())}', flush=True)


@torch.no_grad()
def evaluate():
    head.eval()
    pk = torch.cat([rollout(VA[s:s + 512], train=False)[1] for s in range(0, len(VA), 512)])
    head.train()
    ok = pk <= LIM
    resc = float(ok[NEED].float().mean()); harm = int((HEALTHY & ~ok).sum())
    return {'rescue': resc, 'harmed': harm, 'score': resc - harm / max(int(NEED.sum()), 1)}


opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-5)
tr_sc = np.array([k for k in first if SPLIT[k] == 0])
v0 = evaluate(); hist = [dict(epoch=-1, **v0)]; best = v0['score']; best_ep = -1
torch.save({'head': head.state_dict(), 'args': {'hidden': hk['args']['hidden'], 'layers': hk['args']['layers']},
            'extra_in': 4, 'cl': vars(args), 'epoch': -1, 'val': v0}, os.path.join(args.out, 'policy.pt'))
print(f'init  val rescue {v0["rescue"]:.3f}  harmed {v0["harmed"]}', flush=True)
rng = np.random.default_rng(args.seed); t0 = time.time()
for ep in range(args.epochs):
    gi_all = rng.permutation(pick_instants(tr_sc, rng))
    tot = 0.0; nb = 0
    for s in range(0, len(gi_all), args.batch):
        loss, _, _ = rollout(gi_all[s:s + args.batch])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step()
        tot += float(loss); nb += 1
        if args.max_batches and nb >= args.max_batches:
            break
        if nb % 25 == 0:
            print(f'  ep {ep} batch {nb}  loss {tot / nb:.4f}  [{time.time() - t0:.0f}s]', flush=True)
    v = evaluate(); hist.append(dict(epoch=ep, loss=tot / nb, **v))
    flag = ''
    if v['score'] > best:
        best, best_ep, flag = v['score'], ep, ' *'
        torch.save({'head': head.state_dict(), 'args': {'hidden': hk['args']['hidden'], 'layers': hk['args']['layers']},
                    'extra_in': 4, 'cl': vars(args), 'epoch': ep, 'val': v}, os.path.join(args.out, 'policy.pt'))
    print(f'ep {ep:3d}  loss {tot / nb:.4f}  val rescue {v["rescue"]:.3f}  harmed {v["harmed"]}  [{time.time() - t0:.0f}s]{flag}', flush=True)
    json.dump(hist, open(os.path.join(args.out, 'history.json'), 'w'))
    if args.max_batches:
        break
json.dump({'args': vars(args), 'best_epoch': best_ep, 'init_val': v0, 'best_val': hist[best_ep + 1]},
          open(os.path.join(args.out, 'train_results.json'), 'w'), indent=1)
print(f'best epoch {best_ep}')
