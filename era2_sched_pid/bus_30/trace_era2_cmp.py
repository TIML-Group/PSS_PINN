"""trace_era2_cmp.py -- 1 ms traces (generalist and cls_learned_A schedule) for chosen positions of the era-2 test
list, using the predictions saved by cmp_era1_era2.py. python trace_era2_cmp.py 697 262 400 1004"""
import json, sys
import numpy as np
from sched_sim import make_plant, simulate_sched
from plant_v2 import NG
ids = np.array([int(a) for a in sys.argv[1:]])
R = np.load('cmp_era2/records.npz'); md = np.load('data_v2/meta.npz')
LIB = json.load(open('library_v23.json'))['entries']; names = list(md['lib_names']); CFG = [n for n in names if n.startswith('R1')]
G = {n: np.array(LIB[n]['gains']) for n in names}; g18 = G['R0']
def fam(c):
    n = CFG[c - 1]
    return None if n.startswith('R1d') else 'R2_line' if n.startswith('R1_line') else 'R2_load' if n.startswith('R1_load') else 'R2_' + n.split('R1_')[1]
ty, loc, al, blk, tf, tc, c, L = tuple(R[k][ids] for k in ('typ', 'loc', 'alpha', 'block', 't_fault', 't_clear', 'cls')) + (float(R['L']),)
S = [dict(type={1: 'gen', 2: 'load', 3: 'line'}[int(ty[i])], loc=int(loc[i]), alpha=float(al[i]), t_fault=float(tf[i]),
          t_clear=(float(tc[i]) if blk[i] == 0 else float(tf[i]) + 1.0)) for i in range(len(ids))]
g1 = np.stack([G[CFG[k - 1]] if k > 0 else g18 for k in c]); g2 = np.stack([G[fam(k)] if (k > 0 and fam(k)) else g18 for k in c])
t1 = tf + L; tcs = np.where(blk == 1, np.inf, tc); t2 = np.where(blk == 1, np.inf, np.maximum(tcs, t1))
p = make_plant(); Pm0 = p.Pm0.cpu().numpy()
out = {}
for tag, G3 in (('gen', np.broadcast_to(g18, (len(ids), 3, NG, 3)).copy()), ('sch', np.stack([np.broadcast_to(g18, g1.shape), g1, g2], 1))):
    r = simulate_sched(p, S, G3, t_sw=(t1, t2), record=True, rec_every=1, t_start=0.0)['rec']
    t = r['t']; own = np.zeros((len(ids), NG), bool)
    for b, s in enumerate(S):
        if s['type'] == 'gen':
            own[b, s['loc'] - 1] = True
    post = (t[None, :] >= tf[:, None] - 1e-9)[:, :, None] & own[:, None, :]
    out['w_' + tag] = np.where(post, 0.0, r['w'] - 1.0); out['dP_' + tag] = r['Pm'] - Pm0
    out['t'] = t
np.savez_compressed('cmp_era2/traces.npz', ids=ids, **out)
print('saved')
