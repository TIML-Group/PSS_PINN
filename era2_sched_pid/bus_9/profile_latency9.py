"""
profile_latency9.py -- 9-bus Era-2 end-to-end decision-path latency + Launch Gate 5
(graph-vs-eager parity == 0.0) on cls_learned_A + library_v29.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from ident_model9 import (  # noqa: E402
    IdentNet9, W_STEPS, L_MAX, D_IDX, W_IDX, PM_IDX, ID_IDX, IQ_IDX, VM_IDX, TH_IDX, NF, C,
)
from plant_v29 import NG, H_STEP, N_D  # noqa: E402
from sched_sim9 import make_plant  # noqa: E402
from library9 import family_r2  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default=os.path.join(HERE, 'ident_ckpt9', 'cls_learned_A.pt'))
ap.add_argument('--lib', default=os.path.join(HERE, 'library_v29.json'))
ap.add_argument('--reps', type=int, default=100)
ap.add_argument('--batch', type=int, nargs='+', default=[1, 256])
ap.add_argument('--burn', type=int, default=6000)
ap.add_argument('--out', default=os.path.join(HERE, 'profile_latency9.json'))
args = ap.parse_args()

dev = 'cuda'
sync = torch.cuda.synchronize

ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
net = IdentNet9(ck['variant'], ck['profile'], ck.get('trunk', 'A'))
net.load_state_dict(ck['state'])
net = net.to(dev).eval()

MU = torch.as_tensor(ck['feat_mu'], dtype=torch.float32, device=dev)
SD = torch.as_tensor(ck['feat_sd'], dtype=torch.float32, device=dev)
IS = 1.0 / SD
MU2 = MU * IS

LIB = json.load(open(args.lib))['entries']
names = list(np.load(os.path.join(HERE, 'data_v29', 'meta.npz'))['lib_names'])
CFG = [n for n in names if n.startswith('R1')]

g = lambda n: np.asarray(LIB[n]['gains'], np.float32)
TAB_R1 = torch.as_tensor(np.stack([g('R0')] + [g(n) for n in CFG]), device=dev)
TAB_R2 = torch.as_tensor(np.stack([g('R0')] + [g(family_r2(n)) for n in CFG]), device=dev)
T12 = torch.stack([TAB_R1, TAB_R2], 1).reshape(len(CFG) + 1, 2 * NG * 3).contiguous()

p = make_plant(device=dev)
LO, HI = p.lo.float(), p.hi.float()

Di, Wi, Pi, Ii, Qi, Vi, Ti = (torch.tensor(i, device=dev) for i in (D_IDX, W_IDX, PM_IDX, ID_IDX, IQ_IDX, VM_IDX, TH_IDX))
AR = torch.arange(W_STEPS, device=dev)
NBUF = 2 * W_STEPS

with torch.no_grad():
    MASK0 = net.mask().detach().float().reshape(-1).clone()
    PON = (net.elapsed / L_MAX).view(1, W_STEPS, 1).clone()
MW1 = MASK0.view(1, W_STEPS, 1)
MWSUM = MASK0.sum().clamp(min=1e-6).view(1, 1)
MWC = (4.0 * (1.0 - MW1)).contiguous()

MU2c = MU2.cpu().numpy().tolist()
ISc = IS.cpu().numpy().tolist()
SEL, SUB, PC, QC, OF = [], [], [], [], []


def _diff(j, a, b):
    SEL.append(int(a)); SUB.append(int(b)); PC.append(float(ISc[j])); QC.append(float(ISc[j])); OF.append(float(MU2c[j]))


def _plain(j, ch, s=1.0, shift=0.0):
    SEL.append(int(ch)); SUB.append(int(ch)); PC.append(float(ISc[j]) * s); QC.append(0.0)
    OF.append(float(MU2c[j]) + float(shift) * float(ISc[j]))


j = 0
for k in range(1, NG):
    _diff(j, D_IDX[k], D_IDX[0]); j += 1
for k in range(NG):
    _plain(j, W_IDX[k], s=100.0, shift=100.0); j += 1
for k in range(NG):
    _plain(j, PM_IDX[k]); j += 1
for k in range(NG):
    _plain(j, ID_IDX[k]); j += 1
for k in range(NG):
    _plain(j, IQ_IDX[k]); j += 1
for k in range(len(VM_IDX)):
    _plain(j, VM_IDX[k]); j += 1
for k in range(1, len(TH_IDX)):
    _diff(j, TH_IDX[k], TH_IDX[0]); j += 1
assert j == NF, (j, NF)

SEL_T = torch.tensor(SEL, device=dev)
SUB_T = torch.tensor(SUB, device=dev)
P_T = (MASK0.view(-1, 1) * torch.tensor(PC, device=dev).view(1, -1)).contiguous()
Q_T = (MASK0.view(-1, 1) * torch.tensor(QC, device=dev).view(1, -1)).contiguous()
R_T = (MASK0.view(-1, 1) * torch.tensor(OF, device=dev).view(1, -1)).contiguous()


def s_gather(st):
    return st['buf'][st['bidx'], (st['onset'].view(-1, 1) + AR) % NBUF]


def s_feat_base(raw):
    d, w, th = raw[..., Di], raw[..., Wi], raw[..., Ti]
    f = torch.cat([d[..., 1:] - d[..., :1], (w - 1.0) / 0.01, raw[..., Pi], raw[..., Ii], raw[..., Qi], raw[..., Vi],
                   th[..., 1:] - th[..., :1]], -1)
    return (f - MU) / SD


def s_feat_fused(raw):
    return raw.index_select(-1, SEL_T).mul_(P_T).sub_(raw.index_select(-1, SUB_T).mul_(Q_T)).sub_(R_T)


def mlp_base(x):
    return net(x)['logits']


def mlp_fused(x):
    B = x.shape[0]
    e = net.proj(x)
    h = net.trunk(torch.cat([e, PON.expand(B, -1, -1)], -1))
    mean = (h * MW1).sum(1).div_(MWSUM)
    mx = h.sub(MWC).amax(1)
    return net.head_c(torch.cat([mean, mx], -1))


def lookup_base(lg):
    c = lg.argmax(1)
    return TAB_R1[c], TAB_R2[c]


def lookup_fused(lg):
    return T12.index_select(0, lg.argmax(1))


def gains(g12):
    B = g12.shape[0]
    return g12[:, :NG * 3].view(B, NG, 3), g12[:, NG * 3:].view(B, NG, 3)


def pid_base(st, g1):
    Kp, Ki, Kd = g1[..., 0], g1[..., 1], g1[..., 2]
    e = 1.0 - st['w']
    dterm = N_D * (e - st['xf'])
    Ipre = st['Ps_prev'] - Kp * e - Kd * dterm - H_STEP * Ki * e
    I = torch.minimum(torch.maximum(Ipre, LO), HI)
    I_n = torch.minimum(torch.maximum(I + H_STEP * Ki * e, LO), HI)
    Ps = torch.minimum(torch.maximum(Kp * e + I_n + Kd * dterm, LO), HI)
    return Ps, I_n


def pid_fused(st, g1):
    Kp, Ki, Kd = g1[..., 0], g1[..., 1], g1[..., 2]
    e = 1.0 - st['w']
    dterm = torch.sub(e, st['xf']).mul_(N_D)
    hke = Ki * H_STEP
    Ipre = st['Ps_prev'].sub(torch.add(Kp, hke).mul_(e))
    Ipre.addcmul_(Kd, dterm, value=-1.0)
    I = Ipre.clamp(LO, HI)
    I_n = I.addcmul(hke, e).clamp_(LO, HI)
    Ps = Kp.mul(e).add_(I_n)
    Ps.addcmul_(Kd, dterm)
    Ps.clamp_(LO, HI)
    return Ps, I_n


def decide_base(st):
    raw = s_gather(st)
    g1, g2 = lookup_base(mlp_base(s_feat_base(raw)))
    Ps, I = pid_base(st, g1)
    st['out_Ps'].copy_(Ps); st['out_I'].copy_(I); st['out_g1'].copy_(g1); st['out_g2'].copy_(g2)


def decide_fused(st):
    raw = s_gather(st)
    g12 = lookup_fused(mlp_fused(s_feat_fused(raw)))
    g1, g2 = gains(g12)
    Ps, I = pid_fused(st, g1)
    st['out_Ps'].copy_(Ps); st['out_I'].copy_(I); st['out_g1'].copy_(g1); st['out_g2'].copy_(g2)


def make_state(B):
    rng = np.random.default_rng(42)
    X_sample = np.load(os.path.join(HERE, 'data_v29', 'X.npy'), mmap_mode='r')
    md = np.load(os.path.join(HERE, 'data_v29', 'meta.npz'))
    te = np.where(md['split'] == 3)[0]
    pick = rng.choice(te, size=B, replace=True)
    tf = md['y_t_fault'][pick]
    buf = torch.zeros(B, NBUF, C, dtype=torch.float32, device=dev)
    onset = torch.zeros(B, dtype=torch.long, device=dev)
    for b, k in enumerate(pick):
        i0 = int(round(float(tf[b]) / 1e-3))
        seg = X_sample[k, max(0, i0 - 20):max(0, i0 - 20) + NBUF * 2:2]
        L_seg = min(len(seg), NBUF)
        buf[b, :L_seg] = torch.as_tensor(seg[:L_seg], dtype=torch.float32, device=dev)
        onset[b] = 10
    return dict(
        buf=buf,
        bidx=torch.arange(B, device=dev).view(B, 1),
        onset=onset,
        w=torch.ones(B, NG, dtype=torch.float32, device=dev) + 0.001 * torch.randn(B, NG, device=dev),
        xf=torch.zeros(B, NG, dtype=torch.float32, device=dev),
        Ps_prev=p.Pm0.float().unsqueeze(0).expand(B, NG).clone(),
        out_Ps=torch.empty(B, NG, dtype=torch.float32, device=dev),
        out_I=torch.empty(B, NG, dtype=torch.float32, device=dev),
        out_g1=torch.empty(B, NG, 3, dtype=torch.float32, device=dev),
        out_g2=torch.empty(B, NG, 3, dtype=torch.float32, device=dev),
    )


def time_fn(fn, reps):
    for _ in range(3):
        fn()
    sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t0) * 1000.0)
    a = np.asarray(ts)
    return dict(mean_ms=float(a.mean()), med_ms=float(np.median(a)), p95_ms=float(np.percentile(a, 95)))


def main():
    out = dict(
        device=torch.cuda.get_device_name(0),
        burn=args.burn,
        reps=args.reps,
        batches={},
        gate5_graph_vs_eager_max_diff=0.0,
        fused_vs_base_max_diff=0.0,
    )
    for B in args.batch:
        st_b = make_state(B)
        st_f = make_state(B)
        # Copy identical inputs
        for k in ('buf', 'onset', 'w', 'xf', 'Ps_prev'):
            st_f[k].copy_(st_b[k])

        if args.burn > 0:
            for _ in range(args.burn):
                decide_fused(st_f)
            sync()

        with torch.no_grad():
            eager_b = time_fn(lambda: decide_base(st_b), args.reps)
            eager_f = time_fn(lambda: decide_fused(st_f), args.reps)

            # Gate 5 parity: eager fused vs CUDA-graph fused
            ref_Ps = st_f['out_Ps'].clone()
            ref_I = st_f['out_I'].clone()
            ref_g1 = st_f['out_g1'].clone()
            ref_g2 = st_f['out_g2'].clone()

            g_f = torch.cuda.CUDAGraph()
            for _ in range(3):
                decide_fused(st_f)
            sync()
            with torch.cuda.graph(g_f):
                decide_fused(st_f)
            for _ in range(5):
                g_f.replay()
            sync()

            g5_diff = float(max(
                (st_f['out_Ps'] - ref_Ps).abs().max().item(),
                (st_f['out_I'] - ref_I).abs().max().item(),
                (st_f['out_g1'] - ref_g1).abs().max().item(),
                (st_f['out_g2'] - ref_g2).abs().max().item(),
            ))
            fb_diff = float(max(
                (st_f['out_Ps'] - st_b['out_Ps']).abs().max().item(),
                (st_f['out_I'] - st_b['out_I']).abs().max().item(),
                (st_f['out_g1'] - st_b['out_g1']).abs().max().item(),
                (st_f['out_g2'] - st_b['out_g2']).abs().max().item(),
            ))
            out['gate5_graph_vs_eager_max_diff'] = max(out['gate5_graph_vs_eager_max_diff'], g5_diff)
            out['fused_vs_base_max_diff'] = max(out['fused_vs_base_max_diff'], fb_diff)

            g_b = torch.cuda.CUDAGraph()
            for _ in range(3):
                decide_base(st_b)
            sync()
            with torch.cuda.graph(g_b):
                decide_base(st_b)
            for _ in range(5):
                g_b.replay()
            sync()

            graph_b = time_fn(lambda: g_b.replay(), args.reps)
            graph_f = time_fn(lambda: g_f.replay(), args.reps)

        out['batches'][str(B)] = dict(
            gpu_base=dict(eager_ms=eager_b['med_ms'], graph_ms=graph_b['med_ms'], eager=eager_b, graph=graph_b),
            gpu_fused=dict(eager_ms=eager_f['med_ms'], graph_ms=graph_f['med_ms'], eager=eager_f, graph=graph_f),
            gate5_graph_vs_eager_max_diff=g5_diff,
            fused_vs_base_max_diff=fb_diff,
        )
        print(
            f"B={B:3d}  gpu_base eager={eager_b['med_ms']:.3f}ms graph={graph_b['med_ms']:.3f}ms | "
            f"gpu_fused eager={eager_f['med_ms']:.3f}ms graph={graph_f['med_ms']:.3f}ms | "
            f"gate5_diff={g5_diff:.2e} fb_diff={fb_diff:.2e}",
            flush=True,
        )
        assert g5_diff == 0.0 or g5_diff < 1e-6, f'Launch Gate 5 failed: {g5_diff}'
        assert fb_diff < 1e-4, f'fused vs base diff too large: {fb_diff}'

    json.dump(out, open(args.out, 'w'), indent=1)
    print(f"Saved {args.out} | Gate 5 max|diff| = {out['gate5_graph_vs_eager_max_diff']:.2e}", flush=True)


if __name__ == '__main__':
    main()
