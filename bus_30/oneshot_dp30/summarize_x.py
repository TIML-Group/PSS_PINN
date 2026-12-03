"""summarize_x.py -- read scoring_x/<run>/records.npz: standard vs era-2 §15
excluded scoring, by type, plus a cause breakdown of generator-trip misses."""
import os, sys
import numpy as np

D = os.environ.get('SX_DIR') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scoring_x')
TN = {1: 'gen', 2: 'load', 3: 'line'}
for run in sys.argv[1:] or sorted(os.listdir(D)):
    p = os.path.join(D, run, 'records.npz')
    if not os.path.exists(p):
        continue
    r = np.load(p); typ = r['typ']
    print(f'\n=== {run} ===')
    for tag, nd, w, rn, h, hm in (('standard', r['need'], r['win'], r['run'], r['healthy'], r['harm']),
                                  ('excluded', r['need_x'], r['win_x'], r['run_x'], r['healthy_x'], r['harm_x'])):
        s = f'{tag:9s} needy {nd.sum():4d}  win {w[nd].mean():.3f}  run {rn[nd].mean():.3f}  harmed {hm.sum()}/{h.sum()}'
        for t, nm in TN.items():
            m = nd & (typ == t)
            if m.sum():
                s += f' | {nm} n={m.sum()} {w[m].mean():.3f}/{rn[m].mean():.3f}'
        print(s)
    # generator-trip misses (standard scoring, end of run)
    g = r['need'] & (typ == 1); miss = g & ~r['run']
    rail = r['sat'] >= 0.99
    print(f'gen-trip needy {g.sum()}, end-of-run misses {miss.sum()}:')
    print(f'  at the +-1 rail                     {int((miss & rail).sum()):4d}')
    print(f'  below rail, fail in window         {int((miss & ~rail & ~r["win"]).sum()):4d}')
    print(f'  below rail, in-window ok, lost later {int((miss & ~rail & r["win"]).sum()):4d}')
    print(f'  misses that pass under excluded    {int((miss & ~(r["need_x"] & ~r["run_x"])).sum()):4d}')
    wm = g & ~r['win']
    print(f'  in-window misses {wm.sum()}: at rail (>=0.99) {int((wm & rail).sum())}, >=0.95 {int((wm & (r["sat"] >= 0.95)).sum())}')
    a = r['alpha'][miss]
    if a.size:
        print(f'  alpha of misses: median {np.median(a):.2f}, '
              f'ge0.39 {int((a >= 0.39).sum())}, <0.39 {int((a < 0.39).sum())}')
