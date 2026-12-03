"""cmp_summary.py -- era-1 vs era-2 on the era-2 test faults, each on its own plant (records from
cmp_era2faults30.py and era2_sched_pid/bus_30/cmp_era1_era2.py). Writes cmp_era2/summary.json + .md."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VAR = os.environ.get('CMP_VARIANT', '')          # '' = original era-2 (condenser PIDs) | 'g12' = PIDs on G1/G2 only
E2 = os.path.normpath(os.path.join(HERE, '..', '..', 'era2_sched_pid', 'bus_30' + ('_' + VAR if VAR else ''), 'cmp_era2', 'records.npz'))
CD = 'cmp_era2' + ('_' + VAR if VAR else '')
RUNS = [a for a in sys.argv[1:]] or ['cl_state', 'cl_true', 'single_state']
e2 = np.load(E2)
L = float(e2['limit'])
ty, loc, blk = e2['typ'], e2['loc'], e2['block']
GROUPS = {'main (1,000)': blk == 0, 'gen runback': (blk == 0) & (ty == 1), 'load': (blk == 0) & (ty == 2),
          'line': (blk == 0) & (ty == 3), 'alpha=1 G1': (blk == 1) & (loc == 1), 'alpha=1 G2': (blk == 1) & (loc == 2)}


def score(bf, br, cf, cr, cmd, m):
    nf, nr = m & (bf > L), m & (br > L)
    hf, hr = m & (bf <= L), m & (br <= L)
    q = lambda a, b: float(a.sum() / b.sum()) if b.sum() else float('nan')
    return dict(n=int(m.sum()),
                inband_fault=[q(m & (bf <= L), m), q(m & (cf <= L), m)], inband_run=[q(m & (br <= L), m), q(m & (cr <= L), m)],
                needy_fault=int(nf.sum()), rescue_fault=q(nf & (cf <= L), nf) if nf.sum() else 1.0,   # 0 needy -> 1.0
                needy_run=int(nr.sum()), rescue_run=q(nr & (cr <= L), nr) if nr.sum() else 1.0,
                harmed_fault=int((hf & (cf > L)).sum()), harmed_run=int((hr & (cr > L)).sum()),
                cmd_median=float(np.median(cmd[m])), cmd_p95=float(np.percentile(cmd[m], 95)), cmd_max=float(cmd[m].max()))


out = {'era2_cls_learned_A': {g: score(e2['pk_f_gen'], e2['pk_r_gen'], e2['pk_f'], e2['pk_r'], e2['cmd'], m) for g, m in GROUPS.items()},
       'era2_generalist_cmd': {g: dict(cmd_median=float(np.median(e2['cmd_gen'][m])), cmd_max=float(e2['cmd_gen'][m].max())) for g, m in GROUPS.items()}}
for r in RUNS:
    f = os.path.join(HERE, CD, r, 'records.npz')
    if not os.path.exists(f):
        continue
    e1 = np.load(f)
    assert (e1['te'] == e2['te']).all()
    out['era1_' + r] = {g: score(e1['pk_f0'], e1['pk_r0'], e1['pk_f'], e1['pk_r'], e1['cmd'], m) for g, m in GROUPS.items()}
    out['era1_' + r + '_ref'] = {g: dict(ref_median=float(np.median(e1['ref'][m])), ref_max=float(e1['ref'][m].max()),
                                          pm_dev_median=float(np.median(e1['pm_dev'][m])), pm_dev_max=float(e1['pm_dev'][m].max()),
                                          ref0_median=float(np.median(e1['ref0'][m])), mean_decisions=float(e1['n_dec'][m].mean()))
                                 for g, m in GROUPS.items()}
json.dump(out, open(os.path.join(HERE, CD, 'summary.json'), 'w'), indent=1)

lines = ['| Controller | Group | n | In-band fault (base→ctl) | In-band end-of-run | Needy / rescue fault | Needy / rescue end-of-run | Harmed f / r | Max cmd dev median / p95 / max |',
         '|---|---|---|---|---|---|---|---|---|']
for k, v in out.items():
    if k.endswith('_ref') or k == 'era2_generalist_cmd':
        continue
    for g, s in v.items():
        lines.append(f"| {k} | {g} | {s['n']} | {s['inband_fault'][0]:.3f}→{s['inband_fault'][1]:.3f} | {s['inband_run'][0]:.3f}→{s['inband_run'][1]:.3f} | "
                     f"{s['needy_fault']} / {s['rescue_fault']:.3f} | {s['needy_run']} / {s['rescue_run']:.3f} | {s['harmed_fault']} / {s['harmed_run']} | "
                     f"{s['cmd_median']:.3f} / {s['cmd_p95']:.3f} / {s['cmd_max']:.3f} |")
open(os.path.join(HERE, CD, 'summary.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
for k, v in out.items():
    if k.endswith('_ref') or k == 'era2_generalist_cmd':
        print(k, json.dumps({g: {a: round(b, 3) for a, b in s.items()} for g, s in v.items()}))
