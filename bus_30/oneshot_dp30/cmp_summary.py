"""cmp_summary.py -- era-1 vs era-2 on the era-2 test faults, each on its own plant (records from
cmp_era2faults30.py and era2_sched_pid/bus_30/cmp_era1_era2.py). Writes cmp_era2[_g12]/summary.json + .md."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VAR = os.environ.get('CMP_VARIANT', '')          # '' = original era-2 (condenser PIDs) | 'g12' = PIDs on G1/G2 only
E2 = os.path.normpath(os.path.join(HERE, '..', '..', 'era2_sched_pid', 'bus_30' + ('_' + VAR if VAR else ''), 'cmp_era2', 'records.npz'))
UQ_FILE = os.path.normpath(os.path.join(HERE, '..', '..', 'era2_sched_pid', 'bus_30' + ('_' + VAR if VAR else ''), 'unreachability_q12.json'))
CD = 'cmp_era2' + ('_' + VAR if VAR else '')
RUNS = [a for a in sys.argv[1:]] or ['cl_state', 'cl_true', 'single_state', 'cl_state_unclamped']
e2 = np.load(E2)
L = float(e2['limit'])
ty, loc, blk = e2['typ'], e2['loc'], e2['block']
GROUPS = {'main (1,000)': blk == 0, 'gen runback': (blk == 0) & (ty == 1), 'load': (blk == 0) & (ty == 2),
          'line': (blk == 0) & (ty == 3), 'alpha=1 G1': (blk == 1) & (loc == 1), 'alpha=1 G2': (blk == 1) & (loc == 2)}

# Optional Q12 per-case unreachability certificates (1,200 test cases aligned to e2['te'])
uq_cert = None
if os.path.exists(UQ_FILE):
    uq_raw = json.load(open(UQ_FILE, encoding='utf-8'))
    cases = uq_raw['cases'] if isinstance(uq_raw, dict) and 'cases' in uq_raw else uq_raw
    if isinstance(cases, dict):
        uq_cert = np.array([cases[str(int(t))]['cert_type'] for t in e2['te']], dtype=object)
    else:
        by_te = {int(c['te']): c['cert_type'] for c in cases if 'te' in c}
        if len(by_te) == len(e2['te']) and all(int(t) in by_te for t in e2['te']):
            uq_cert = np.array([by_te[int(t)] for t in e2['te']], dtype=object)
        elif len(cases) == len(e2['te']):
            uq_cert = np.array([c['cert_type'] for c in cases], dtype=object)
        else:
            raise ValueError(f'Cannot align {UQ_FILE} ({len(cases)} entries) to records.npz ({len(e2["te"])})')
    uq_rig = (uq_cert == 'rigorous_power_deficit')
    uq_evi = (uq_cert == 'evidence_max_authority_probe')
    uq_reach = (uq_cert == 'reachable')
else:
    uq_rig = np.zeros(len(e2['te']), dtype=bool)
    uq_evi = np.zeros(len(e2['te']), dtype=bool)
    uq_reach = np.ones(len(e2['te']), dtype=bool)

# Load available Era-1 runs so we can extract the shared uncontrolled-governor baseline
e1_runs = {}
for r in RUNS:
    f = os.path.join(HERE, CD, r, 'records.npz')
    if os.path.exists(f):
        e1 = np.load(f)
        assert (e1['te'] == e2['te']).all()
        e1_runs[r] = e1

ref_e1 = e1_runs.get('cl_state') or next(iter(e1_runs.values()), None)
u_f0 = ref_e1['pk_f0'] if ref_e1 is not None else None
u_r0 = ref_e1['pk_r0'] if ref_e1 is not None else None


def score(bf, br, cf, cr, cmd, m, uf0=None, ur0=None, ref_arr=None, pm_arr=None):
    nf, nr = m & (bf > L), m & (br > L)
    hf, hr = m & (bf <= L), m & (br <= L)
    q = lambda a, b: float(a.sum() / b.sum()) if b.sum() else float('nan')
    d = dict(
        n=int(m.sum()),
        inband_fault=[q(m & (bf <= L), m), q(m & (cf <= L), m)],
        inband_run=[q(m & (br <= L), m), q(m & (cr <= L), m)],
        inband_fault_n=[int((m & (bf <= L)).sum()), int((m & (cf <= L)).sum())],
        inband_run_n=[int((m & (br <= L)).sum()), int((m & (cr <= L)).sum())],
        needy_fault=int(nf.sum()),
        rescued_fault=int((nf & (cf <= L)).sum()),
        rescue_fault=q(nf & (cf <= L), nf) if nf.sum() else 1.0,
        needy_run=int(nr.sum()),
        rescued_run=int((nr & (cr <= L)).sum()),
        rescue_run=q(nr & (cr <= L), nr) if nr.sum() else 1.0,
        harmed_fault=int((hf & (cf > L)).sum()),
        harmed_run=int((hr & (cr > L)).sum()),
        pk_f_median=float(np.median(cf[m])),
        pk_f_max=float(cf[m].max()),
        pk_r_median=float(np.median(cr[m])),
        pk_r_p95=float(np.percentile(cr[m], 95)),
        pk_r_max=float(cr[m].max()),
        cmd_median=float(np.median(cmd[m])),
        cmd_p95=float(np.percentile(cmd[m], 95)),
        cmd_max=float(cmd[m].max()),
    )
    if uf0 is not None and ur0 is not None:
        snf, snr = m & (uf0 > L), m & (ur0 > L)
        sokf, sokr = m & (uf0 <= L), m & (ur0 <= L)
        d.update(
            shared_needy_fault=int(snf.sum()),
            shared_rescued_fault=int((snf & (cf <= L)).sum()),
            shared_rescue_fault=q(snf & (cf <= L), snf) if snf.sum() else 1.0,
            shared_oob_from_ok_fault=int((sokf & (cf > L)).sum()),
            shared_needy_run=int(snr.sum()),
            shared_rescued_run=int((snr & (cr <= L)).sum()),
            shared_rescue_run=q(snr & (cr <= L), snr) if snr.sum() else 1.0,
            shared_oob_from_ok_run=int((sokr & (cr > L)).sum()),
        )
    # Q12 reachable-set metrics (rigorous + evidence unreachability excluded from reachable denominator)
    mr = m & uq_reach
    d.update(
        n_unreach_rigorous=int((m & uq_rig).sum()),
        n_unreach_evidence=int((m & uq_evi).sum()),
        n_reachable=int(mr.sum()),
        inband_run_reachable_n=int((mr & (cr <= L)).sum()),
        inband_run_reachable=q(mr & (cr <= L), mr) if mr.sum() else float('nan'),
    )
    if uf0 is not None and ur0 is not None:
        snrr = mr & (ur0 > L)
        d.update(
            shared_needy_run_reachable=int(snrr.sum()),
            shared_rescued_run_reachable=int((snrr & (cr <= L)).sum()),
            shared_rescue_run_reachable=q(snrr & (cr <= L), snrr) if snrr.sum() else float('nan'),
        )
    if ref_arr is not None:
        d.update(ref_median=float(np.median(ref_arr[m])), ref_p95=float(np.percentile(ref_arr[m], 95)), ref_max=float(ref_arr[m].max()))
    if pm_arr is not None:
        d.update(pm_dev_median=float(np.median(pm_arr[m])), pm_dev_p95=float(np.percentile(pm_arr[m], 95)), pm_dev_max=float(pm_arr[m].max()))
    return d


out = {
    'meta': {
        'variant': VAR or 'full6',
        'era2_L_s': float(e2['L']) if 'L' in e2 else None,
        'limit': L,
        'has_unreachability_q12': bool(uq_cert is not None),
        'e1_runs': {r: {'rail': float(e1['rail']) if 'rail' in e1 else None} for r, e1 in e1_runs.items()},
    },
    'era2_cls_learned_A': {
        g: score(e2['pk_f_gen'], e2['pk_r_gen'], e2['pk_f'], e2['pk_r'], e2['cmd'], m, u_f0, u_r0, e2['cmd'], e2['cmd'])
        for g, m in GROUPS.items()
    },
    'era2_generalist': {
        g: score(e2['pk_f_gen'], e2['pk_r_gen'], e2['pk_f_gen'], e2['pk_r_gen'], e2['cmd_gen'], m, u_f0, u_r0, e2['cmd_gen'], e2['cmd_gen'])
        for g, m in GROUPS.items()
    },
    'era2_generalist_cmd': {
        g: dict(cmd_median=float(np.median(e2['cmd_gen'][m])), cmd_p95=float(np.percentile(e2['cmd_gen'][m], 95)), cmd_max=float(e2['cmd_gen'][m].max()))
        for g, m in GROUPS.items()
    },
}

if ref_e1 is not None:
    z0 = np.zeros_like(u_r0)
    out['era1_uncontrolled'] = {
        g: score(u_f0, u_r0, u_f0, u_r0, z0, m, u_f0, u_r0, ref_e1['ref0'], ref_e1['pm_dev0'])
        for g, m in GROUPS.items()
    }

for r, e1 in e1_runs.items():
    out['era1_' + r] = {
        g: score(e1['pk_f0'], e1['pk_r0'], e1['pk_f'], e1['pk_r'], e1['cmd'], m, u_f0, u_r0, e1['ref'], e1['pm_dev'])
        for g, m in GROUPS.items()
    }
    out['era1_' + r + '_ref'] = {
        g: dict(
            ref_median=float(np.median(e1['ref'][m])),
            ref_p95=float(np.percentile(e1['ref'][m], 95)),
            ref_max=float(e1['ref'][m].max()),
            pm_dev_median=float(np.median(e1['pm_dev'][m])),
            pm_dev_p95=float(np.percentile(e1['pm_dev'][m], 95)),
            pm_dev_max=float(e1['pm_dev'][m].max()),
            ref0_median=float(np.median(e1['ref0'][m])),
            mean_decisions=float(e1['n_dec'][m].mean()),
        )
        for g, m in GROUPS.items()
    }

json.dump(out, open(os.path.join(HERE, CD, 'summary.json'), 'w'), indent=1)

LABELS = {
    'era1_uncontrolled': 'Era 1 uncontrolled (governors only, ±1.0 rail)',
    'era2_generalist': 'Era 2 generalist PID (R0)' + (' [G1/G2]' if VAR == 'g12' else ''),
    'era2_cls_learned_A': 'Era 2 scheduled PID' + (' [G1/G2]' if VAR == 'g12' else ''),
    'era1_cl_state': 'Era 1 CL NN (state, ±1.0 rail)',
    'era1_cl_true': 'Era 1 CL NN (true meas, ±1.0 rail)',
    'era1_single_state': 'Era 1 single-decision NN (±1.0 rail)',
    'era1_cl_state_unclamped': 'Era 1 CL NN (unclamped ref)',
}

ORDER = [k for k in ('era1_uncontrolled', 'era2_generalist', 'era2_cls_learned_A',
                     'era1_cl_state', 'era1_cl_true', 'era1_single_state', 'era1_cl_state_unclamped') if k in out]

lines = []
variant_note = 'G1/G2-only Era 2 (condensers G3–G6 unactuated, Pm ≡ 0)' if VAR == 'g12' else 'Original Era 2 (all 6 machines actuated)'
L_ms = f"{out['meta']['era2_L_s'] * 1000:.0f} ms" if out['meta']['era2_L_s'] is not None else 'n/a'
sh_summary = ', '.join(
    f"{out['era2_cls_learned_A'][g]['shared_needy_run']} {lbl}"
    for g, lbl in (('main (1,000)', 'main'), ('gen runback', 'gen'), ('load', 'load'),
                   ('line', 'line'), ('alpha=1 G1', 'G1'), ('alpha=1 G2', 'G2'))
    if 'shared_needy_run' in out['era2_cls_learned_A'][g]
)
lines.append(f'# Era 1 vs Era 2 Comparison Summary — {variant_note}')
lines.append('')
lines.append(f'- Envelope threshold: `|ω − 1| ≤ {L:.3f} pu` (faulted unit excluded from `t_fault`). Era-2 learned window `L = {L_ms}`.')
lines.append(f'- **Apples-to-apples headline metrics (Table 1):** Every controller is evaluated on the exact same test faults (`n`) for **End-of-run in-band rate** and on the exact same **Era-1 uncontrolled-governor needy set** (`shared_needy`: {sh_summary or "n/a"}) for **Shared-needy rescue rate**.')
lines.append('- **Unified Q10/Q11/Q12 physics & actuator parity:**')
lines.append('  1. *Actuator rail (Q10 addendum + Q11):* Both eras enforce a pre-dynamics `±1.0 pu` deviation rail on every RK4 substep. Era-2 clamps `|P_set − Pm0| ≤ 1.0 pu` (with `G3–G6 ≡ 0`). Era-1 clamps total controller+governor actuation `u_ctrl = clamp(ΔP − Δω/R, −1.0, +1.0)` inside `E1Plant` before adding the fault disturbance `dPm`, so total ref `|u_ctrl| ≤ 1.000` identically.')
lines.append('  2. *Runback & disconnection semantics (Q10):* Both eras pass connected `α < 1` generator runbacks through `Tg = 0.2 s` turbine lag, while `α = 1` disconnections are lag-free Kron-reduced breaker openings with faulted swing/Pm frozen.')
lines.append('  3. *Per-case unreachability screening (Q12):* Cases certified mathematically unreachable (`rigorous_power_deficit`, e.g., `α = 1 G1` with permanent `−1.5776 pu` deficit) or unreachable in zero-delay max-authority probes (`evidence_max_authority_probe`) are reported in Table 1b with rescue denominators restricted to the reachable set.')
lines.append('  4. *Measurement fidelity:* Era-1 `cl_state` feeds the encoder the uncontrolled recording with a state-difference correction on machine channels only, whereas `cl_true` feeds the actual noisy controlled trajectory.')
lines.append('')
lines.append('## 1. Apples-to-Apples Headline Comparison (Same Denominators)')
lines.append('')
lines.append('| Controller | Group | n | In-band fault | In-band end-of-run | Shared-needy rescue (run) | Peak `|ω−1|` med / max | Max cmd `|ΔP|` or `|P_set−Pm0|` med / p95 / max | Total ref `|ΔP−Δω/R|` med / max |')
lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|')
GDISP = {'alpha=1 G1': 'alpha=1 G1 (infeasible*)'}
for k in ORDER:
    lab = LABELS.get(k, k)
    for g, s in out[k].items():
        if 'shared_needy_run' in s:
            oob = f" (oob {s['shared_oob_from_ok_run']})" if s['shared_oob_from_ok_run'] else ''
            sr_str = f"{s['shared_rescued_run']}/{s['shared_needy_run']} ({s['shared_rescue_run']:.3f}){oob}"
        else:
            sr_str = '—'
        ref_str = f"{s['ref_median']:.3f} / {s['ref_max']:.3f}" if 'ref_median' in s else '—'
        lines.append(
            f"| {lab} | {GDISP.get(g, g)} | {s['n']} | {s['inband_fault'][1]:.3f} ({s['inband_fault_n'][1]}/{s['n']}) | "
            f"{s['inband_run'][1]:.3f} ({s['inband_run_n'][1]}/{s['n']}) | {sr_str} | "
            f"{s['pk_r_median']:.4f} / {s['pk_r_max']:.4f} | "
            f"{s['cmd_median']:.3f} / {s['cmd_p95']:.3f} / {s['cmd_max']:.3f} | {ref_str} |"
        )

if uq_cert is not None:
    lines.append('')
    lines.append('## 1b. Q12 Reachable-Set Comparison (Unreachable Certificates Excluded)')
    lines.append('')
    lines.append('> Denominators separate certified unreachable cases (`rigorous` = power-balance deficit, `evidence` = `L=0` max-authority probe floor `> 0.005`) from the `reachable` set.')
    lines.append('')
    lines.append('| Controller | Group | n total | Unreach (rig / evid) | n reachable | Reachable in-band (run) | Reachable shared-needy rescue | Peak `|ω−1|` med (reach) |')
    lines.append('|---|---|---:|---:|---:|---:|---:|---:|')
    for k in ORDER:
        lab = LABELS.get(k, k)
        for g, m in GROUPS.items():
            s = out[k][g]
            ib_r = f"{s['inband_run_reachable']:.3f} ({s['inband_run_reachable_n']}/{s['n_reachable']})" if s['n_reachable'] else '— (0/0)'
            if s.get('shared_needy_run_reachable', 0):
                sr_r = f"{s['shared_rescued_run_reachable']}/{s['shared_needy_run_reachable']} ({s['shared_rescue_run_reachable']:.3f})"
            else:
                sr_r = '— (0/0)'
            # Compute reachable median peak directly from arrays if available
            mr = m & uq_reach
            if mr.any():
                if k == 'era2_cls_learned_A':
                    pk_r_m = float(np.median(e2['pk_r'][mr]))
                elif k == 'era2_generalist':
                    pk_r_m = float(np.median(e2['pk_r_gen'][mr]))
                elif k == 'era1_uncontrolled' and ref_e1 is not None:
                    pk_r_m = float(np.median(u_r0[mr]))
                elif k.startswith('era1_') and k[5:] in e1_runs:
                    pk_r_m = float(np.median(e1_runs[k[5:]]['pk_r'][mr]))
                else:
                    pk_r_m = float('nan')
                pk_r_str = f"{pk_r_m:.4f}"
            else:
                pk_r_str = '—'
            lines.append(
                f"| {lab} | {GDISP.get(g, g)} | {s['n']} | {s['n_unreach_rigorous']} / {s['n_unreach_evidence']} | "
                f"{s['n_reachable']} | {ib_r} | {sr_r} | {pk_r_str} |"
            )

lines.append('')
lines.append('## 2. Era-2 Incremental Gain Over Fixed-Gain PID Generalist (`R0`)')
lines.append('')
lines.append('> Distinct denominator: measures only cases where Era-2 fixed-gain generalist `R0` already fails `±0.005 pu`, NOT uncontrolled droop governors.')
lines.append('')
lines.append('| Group | n | `R0` in-band (f / r) | Sched PID in-band (f / r) | `R0`-needy fault / rescued (rate) | `R0`-needy run / rescued (rate) | Harmed vs `R0` (f / r) | Max cmd med (`R0` → sched) |')
lines.append('|---|---:|---:|---:|---:|---:|---:|---:|')
for g in GROUPS:
    s = out['era2_cls_learned_A'][g]
    sg = out['era2_generalist'][g]
    rf = f"{s['needy_fault']} / {s['rescued_fault']} ({s['rescue_fault']:.3f})" if s['needy_fault'] else '0 / 0 (—)'
    rr = f"{s['needy_run']} / {s['rescued_run']} ({s['rescue_run']:.3f})" if s['needy_run'] else '0 / 0 (—)'
    lines.append(
        f"| {GDISP.get(g, g)} | {s['n']} | {sg['inband_fault'][1]:.3f} / {sg['inband_run'][1]:.3f} | "
        f"{s['inband_fault'][1]:.3f} / {s['inband_run'][1]:.3f} | {rf} | {rr} | "
        f"{s['harmed_fault']} / {s['harmed_run']} | {sg['cmd_median']:.3f} → {s['cmd_median']:.3f} |"
    )

if e1_runs:
    lines.append('')
    lines.append('## 3. Era-1 Detail (vs Uncontrolled Governors & Turbine Power Deviation)')
    lines.append('')
    lines.append('| Controller | Group | n | Base→Ctl in-band (r) | Needy / rescued (rate) | Harmed (f / r) | `|Pm−Pm0|` med / max | Mean decisions |')
    lines.append('|---|---|---:|---:|---:|---:|---:|---:|')
    for r in e1_runs:
        k = 'era1_' + r
        lab = LABELS.get(k, k)
        for g in GROUPS:
            s = out[k][g]
            sr = out[k + '_ref'][g]
            lines.append(
                f"| {lab} | {GDISP.get(g, g)} | {s['n']} | {s['inband_run'][0]:.3f}→{s['inband_run'][1]:.3f} | "
                f"{s['needy_run']} / {s['rescued_run']} ({s['rescue_run']:.3f}) | {s['harmed_fault']} / {s['harmed_run']} | "
                f"{sr['pm_dev_median']:.3f} / {sr['pm_dev_max']:.3f} | {sr['mean_decisions']:.1f} |"
            )

md_path = os.path.join(HERE, CD, 'summary.md')
open(md_path, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print('\n'.join(lines))

