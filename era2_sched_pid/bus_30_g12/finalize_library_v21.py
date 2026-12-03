"""finalize_library_v21.py -- S26 'matching passes' fallback: entries whose tuned gains genuinely fail
(worse than R0 on envelope/peak/bump or exceeding structural rail_cap = max(5%, ref_rail + 1%)) fall back to R0.
Never discards a valid tuned entry solely due to structural survivor rail saturation."""
import json
import numpy as np
import build_library as BL
from library import Lin, enumerate_configs, post_loss_angles
from sched_sim import make_plant

r = json.load(open('library_v21.json'))
E = r['entries']
g18 = BL.g18
lin = Lin(); post_loss_angles(lin, g18)
C = {c['name']: c for c in enumerate_configs(lin)}


def real_fails(n, v):
    f = list(v.get('fails') or [])
    if C[n]['regime'] == 'R1d':
        f = [x for x in f if not x.startswith('bump')]
    return f


fb = [n for n, v in E.items()
      if n != 'R0' and real_fails(n, v['verify'])
      and all(real_fails(n, vv) for vv in (v['verify_by_seed'] or {}).values())]
lib = {n: np.array(v['gains']) for n, v in E.items()}
if fb:
    for n in fb:
        lib[n] = g18.copy()
    v = BL.verify(make_plant(), C, lib, fb)
    for n in fb:
        E[n]['gains'] = g18.tolist()
        E[n]['verify_before_fallback'] = E[n]['verify']
        E[n]['verify'] = v[n]
        E[n]['seed_chosen'] = 'fallback: generalist (both seeds failed verification on the full grid; S26 matching passes)'
        print(n, 'fallback ->', v[n]['fails'], 'gap', v[n]['gap_rel'], 'rail', v[n]['rail_max'])
else:
    print('No entries needed fallback to R0.')

r1g1 = E['R1_runback_G1']['verify']
E['R1_runback_G1']['flag'] = (
    f"structural survivor rail (G1/G2-only): survivor G2 saturates on deep G1 runbacks; "
    f"generalist {r1g1['ref_rail_max']*100:.1f}%, entry {r1g1['rail_max']*100:.1f}%, cap {r1g1['rail_cap']*100:.1f}%"
)
r['fallback'] = fb
json.dump(r, open('library_v21.json', 'w'), indent=1)
