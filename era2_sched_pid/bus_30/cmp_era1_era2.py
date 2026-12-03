"""
cmp_era1_era2.py -- era-2 side of the era-1 vs era-2 comparison on the era-2 TEST faults
(split == 3: 1,000 main + 200 alpha = 1), each era on its own plant.

Controller: cls_learned_A (ident_ckpt_trunk) + library v2.3, exactly as eval_ident_v2.py runs it
(R0 generalist until t_fault + L, predicted R1 entry, R2 at the relay t_clear; alpha = 1 never clears).
Baseline: the R0 generalist all run (era-2 has no governor, so "no control" is not a plant state).

Per scenario (1 ms trajectories, faulted unit's speed excluded from t_fault on, era-2 S15):
  peak_fault : max |w - 1| over [t_fault, t_clear)   (alpha = 1: over [t_fault, T_END])
  peak_run   : max |w - 1| over [t_fault, T_END]
  cmd_dev    : max over t >= t_fault and live machines of |P_set - Pm0|  (rate inf -> Pm = P_set)
Writes cmp_era2/records.npz.

    python cmp_era1_era2.py
"""
import json
import os
import sys

import numpy as np
import torch

from ident_model import IdentNet, featurize
from sched_sim import make_plant, simulate_sched
from plant_v2 import LIMIT, NG

CK = 'ident_ckpt_trunk/cls_learned_A.pt'
LIBF = 'library_v23.json'
G12 = '--g12' in sys.argv          # condensers G3-G6 without PID (gains 0 -> P_set stays at Pm0 = 0)
OUT = 'cmp_era2_g12' if G12 else 'cmp_era2'
os.makedirs(OUT, exist_ok=True)

md = np.load('data_v2/meta.npz')
WON = np.load('data_v2/ident_windows.npz')['on']
LIB = json.load(open(LIBF))['entries']
names = list(md['lib_names']); CFG = [n for n in names if n.startswith('R1')]
G = {n: np.array(LIB[n]['gains']) for n in names}; g18 = G['R0']
if G12:
    for n in G:
        G[n] = G[n].copy(); G[n][2:] = 0.0
    g18 = G['R0']
te = np.where(md['split'] == 3)[0]
ty, loc, al, blk = md['y_type'][te], md['meta_loc'][te], md['meta_alpha'][te], md['block'][te]
tf, tc = md['y_t_fault'][te], md['meta_t_clear'][te]
S = [dict(type={1: 'gen', 2: 'load', 3: 'line'}[int(ty[i])], loc=int(loc[i]), alpha=float(al[i]), t_fault=float(tf[i]),
          t_clear=(float(tc[i]) if blk[i] == 0 else float(tf[i]) + 1.0)) for i in range(len(te))]
p = make_plant()
Pm0 = p.Pm0.cpu().numpy()


def family_r2(c):
    n = CFG[c - 1]
    if n.startswith('R1d'):
        return None
    if n.startswith('R1_line'):
        return 'R2_line'
    if n.startswith('R1_load'):
        return 'R2_load'
    return 'R2_' + n.split('R1_')[1]


ck = torch.load(CK, map_location='cpu', weights_only=False)
net = IdentNet(ck['variant'], ck['profile'], ck.get('trunk', 'base')).cuda(); net.load_state_dict(ck['state']); net.eval()
x = torch.as_tensor((featurize(WON[te]) - ck['feat_mu']) / ck['feat_sd'], dtype=torch.float32, device='cuda')
with torch.no_grad():
    o = net(x)
L = round(float(net.L().detach()) * 1000) / 1000
c = o['logits'].argmax(1).cpu().numpy()
g1 = np.stack([G[CFG[k - 1]] if k > 0 else g18 for k in c])
g2 = np.stack([G[family_r2(k)] if (k > 0 and family_r2(k)) else g18 for k in c])
tc_safe = np.where(blk == 1, np.inf, tc)
print('L', L, 'abstain', int((c == 0).sum()), flush=True)


def metrics(sc, G3, t_sw, idx):
    r = simulate_sched(p, sc, G3, t_sw=t_sw, record=True, rec_every=1, t_start=0.0)['rec']
    t = r['t']; w = r['w']; Pm = r['Pm']                            # (B,T,NG)
    B = w.shape[0]
    tfb, tcb = tf[idx], np.where(blk[idx] == 1, np.inf, tc[idx])
    own = np.zeros((B, NG), bool); dead = np.zeros((B, NG), bool)
    for b, s in enumerate(sc):
        if s['type'] == 'gen':
            own[b, s['loc'] - 1] = True
            dead[b, s['loc'] - 1] = s['alpha'] >= 1 - 1e-12
    post = t[None, :] >= tfb[:, None] - 1e-9                          # (B,T)
    adev = np.abs(w - 1.0)
    adev = np.where(own[:, None, :] & post[:, :, None], 0.0, adev).max(2)
    inf_ = post & (t[None, :] <= tcb[:, None] + 1e-9)
    pk_f = np.where(inf_, adev, -1).max(1); pk_r = np.where(post, adev, -1).max(1)
    cd = np.abs(Pm - Pm0[None, None, :]); cd = np.where(dead[:, None, :], 0.0, cd).max(2)
    cmd = np.where(post, cd, -1).max(1)
    return pk_f, pk_r, cmd


R = {k: [] for k in ('pk_f_gen', 'pk_r_gen', 'cmd_gen', 'pk_f', 'pk_r', 'cmd')}
BS = 150
for s in range(0, len(te), BS):
    idx = np.arange(s, min(s + BS, len(te))); sc = [S[i] for i in idx]
    G0 = np.broadcast_to(g18, (len(idx), 3, NG, 3)).copy()
    a = metrics(sc, G0, (tf[idx] + L, tc_safe[idx]), idx)
    G3 = np.stack([np.broadcast_to(g18, g1[idx].shape), g1[idx], g2[idx]], 1)
    t1 = tf[idx] + L; t2 = np.where(blk[idx] == 1, np.inf, np.maximum(tc_safe[idx], t1))
    b = metrics(sc, G3, (t1, t2), idx)
    for k, v in zip(('pk_f_gen', 'pk_r_gen', 'cmd_gen', 'pk_f', 'pk_r', 'cmd'), a + b):
        R[k].append(v)
    print(f'{idx[-1] + 1}/{len(te)}', flush=True)
R = {k: np.concatenate(v) for k, v in R.items()}
np.savez_compressed(os.path.join(OUT, 'records.npz'), te=te, typ=ty, loc=loc, alpha=al, block=blk, t_fault=tf, t_clear=tc,
                    cls=c, L=L, limit=LIMIT, **R)
print('saved', OUT)
