"""plot_cmp.py -- figures for the era-1 vs era-2 comparison (cmp_era2[_g12]/):
traj_{gen,load,line,g1_disconnect}.png (when traces exist) and bars_end_of_run.png."""
import os, json, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

VAR = os.environ.get('CMP_VARIANT', '')
HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(HERE, 'cmp_era2' + ('_' + VAR if VAR else ''))
E2D = os.path.normpath(os.path.join(HERE, '..', '..', 'era2_sched_pid', 'bus_30' + ('_' + VAR if VAR else ''), 'cmp_era2'))
BARS_ONLY = '--bars-only' in sys.argv

BLUE, BLUE_L, ORANGE, RED, PURPLE, AQUA, GRAY, INK, INK2 = (
    '#257de0', '#84b9f3', '#f47230', '#c0392b', '#7d5fff', '#00b894', '#b0b0b0', '#191919', '#555555'
)
LIM = 0.005
plt.rcParams.update({
    'font.size': 9, 'axes.edgecolor': '#cccccc', 'axes.labelcolor': INK2, 'xtick.color': INK2,
    'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlecolor': INK,
})

# ---- trajectories: one figure per fault type, whole run, every machine ----
tr1_path = os.path.join(C, 'traces_cl', 'records.npz')
tr2_path = os.path.join(E2D, 'traces.npz')
if (not BARS_ONLY) and os.path.exists(tr1_path) and os.path.exists(tr2_path):
    e1 = np.load(tr1_path)
    e2 = np.load(tr2_path)
    t1 = np.r_[0.0, (np.arange(e1['w_ctl'].shape[1]) + 1) * 0.005]
    t2 = e2['t']
    z = lambda v: np.concatenate([np.zeros((1,) + v.shape[1:]), v], 0)
    MC = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#6a4ce2']
    is_g12 = (VAR == 'g12')
    e2_w_ttl = 'Era 2: scheduled PID (governor-less, G1/G2 only)' if is_g12 else 'Era 2: scheduled PID (governor-less plant)'
    e2_d_ttl = 'Era 2: PID command P_set − Pm0 (acts on G1, G2; G3–G6 ≡ 0)' if is_g12 else 'Era 2: PID command P_set − Pm0 (all six)'
    FT = [
        ('gen', f"Generator runback (G{int(e1['loc'][0])}, α = {float(e1['alpha'][0]):.2f})"),
        ('load', f"Load step (bus {int(e1['loc'][1])}, α = {float(e1['alpha'][1]):.2f})"),
        ('line', f"Line opening (branch {int(e1['loc'][2])})"),
        ('g1_disconnect', (f"G{int(e1['loc'][3])} disconnection (α = 1, permanent — physically infeasible under G2 ±1.0 pu rail)"
                           if is_g12 else f"G{int(e1['loc'][3])} disconnection (α = 1, permanent)")),
    ]
    for j, (tag, title) in enumerate(FT):
        tf, tc = float(e1['t_fault'][j]), float(e1['t_clear'][j])
        perm = int(e1['block'][j]) == 1
        fig, ax = plt.subplots(2, 2, figsize=(13.2, 7.4), sharex=True)
        W = [
            (z(e1['w_ctl'][j]), t1, 'Era 1: closed-loop NN (governed plant)', z(e1['w_free'][j]), 'dashed: max |ω−1|, governors only'),
            (e2['w_sch'][j], t2, e2_w_ttl, e2['w_gen'][j], 'dashed: max |ω−1|, generalist PID R0'),
        ]
        D = [
            (z(e1['dP'][j]), t1, 'Era 1: NN command ΔP (acts on G1, G2)', None, ''),
            (e2['dP_sch'][j], t2, e2_d_ttl, e2['dP_gen'][j], 'dashed: generalist PID R0'),
        ]
        lim_w = max(np.abs(W[0][0]).max(), np.abs(W[0][3]).max(), np.abs(W[1][0]).max(), np.abs(W[1][3]).max(), LIM) * 1.10
        for c, (w, t, ttl, wb, bnote) in enumerate(W):
            a_ = ax[0, c]
            a_.axhspan(-LIM, LIM, color='#efefef', zorder=0)
            env = np.abs(wb).max(1)
            a_.plot(t, env, color='#7f7f7f', ls='--', lw=1.1, zorder=2)
            a_.plot(t, -env, color='#7f7f7f', ls='--', lw=1.1, zorder=2)
            for m in range(6):
                a_.plot(t, w[:, m], color=MC[m], lw=1.25, zorder=3)
            a_.set_title(ttl, fontsize=10)
            a_.set_ylim(-lim_w, lim_w)
            a_.grid(axis='y', color='#f0f0f0', lw=0.7)
            if c == 0:
                a_.set_ylabel('ω − 1 (pu), faulted unit excluded')
            # Place baseline note in top-left where t < tf is always flat at 0.0 -> zero overlap
            a_.text(0.015, 0.96, bnote, transform=a_.transAxes, va='top', ha='left', fontsize=8, color=INK2,
                    bbox=dict(facecolor='white', alpha=0.82, edgecolor='none', pad=1.5))
        for c, (d, t, ttl, db, bnote) in enumerate(D):
            a_ = ax[1, c]
            if db is not None:
                for m in range(6):
                    a_.plot(t, db[:, m], color=MC[m], lw=0.9, ls='--', alpha=0.55, zorder=2)
            for m in range(6):
                a_.plot(t, d[:, m], color=MC[m], lw=1.3, zorder=3)
            a_.axhline(1, color=INK2, lw=0.7, ls=':')
            a_.axhline(-1, color=INK2, lw=0.7, ls=':')
            a_.set_title(ttl, fontsize=10)
            a_.set_ylim(-1.12, 1.12)
            a_.set_xlabel('time (s)')
            a_.set_xlim(0, 8)
            a_.grid(axis='y', color='#f0f0f0', lw=0.7)
            if c == 0:
                a_.set_ylabel('power-command deviation (pu)')
            if bnote:
                a_.text(0.015, 0.96, bnote, transform=a_.transAxes, va='top', ha='left', fontsize=8, color=INK2,
                        bbox=dict(facecolor='white', alpha=0.82, edgecolor='none', pad=1.5))
        for a_ in ax.ravel():
            a_.axvline(tf, color=INK2, lw=0.75)
            if not perm:
                a_.axvline(tc, color=INK2, lw=0.75, ls='--')
        # Place 'fault' to the left of tf and 'clear' to the right of tc so they never collide
        ax[0, 0].text(tf - 0.06, lim_w * 0.97, 'fault', va='top', ha='right', fontsize=8, color=INK2)
        if not perm:
            ax[0, 0].text(tc + 0.06, lim_w * 0.97, 'clear', va='top', ha='left', fontsize=8, color=INK2)
        ax[0, 0].text(0.10, LIM + lim_w * 0.015, 'band ±0.005', va='bottom', ha='left', fontsize=8, color=INK2,
                      bbox=dict(facecolor='white', alpha=0.75, edgecolor='none', pad=1.0))
        handles = [Line2D([0], [0], color=MC[m], lw=1.6, label=f'G{m + 1}') for m in range(6)]
        handles.append(Line2D([0], [0], color='#7f7f7f', lw=1.2, ls='--', label='baseline (gov only / R0)'))
        fig.suptitle(title + ' — same fault, each era on its own plant', fontsize=12, color=INK, y=0.985)
        fig.legend(handles=handles, loc='upper center', ncol=7, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.945))
        fig.tight_layout(rect=[0, 0, 1, 0.91])
        fig.savefig(os.path.join(C, f'traj_{tag}.png'), dpi=150)
        plt.close(fig)
    print('saved 4 trajectory figures')

# ---- 2x2 summary bar chart ----
S = json.load(open(os.path.join(C, 'summary.json')))
GR = [
    ('main (1,000)', 'All main'),
    ('gen runback', 'Gen runback'),
    ('load', 'Load'),
    ('line', 'Line'),
    ('alpha=1 G1', 'G1 discon.'),
    ('alpha=1 G2', 'G2 discon.'),
]

# Active controllers (ordered consistently)
ALL_CT = [
    ('era1_uncontrolled', 'Uncontrolled gov (Era 1, ±1.0 rail)', GRAY, True),
    ('era2_generalist', 'Era 2 generalist PID (R0)', BLUE_L, False),
    ('era2_cls_learned_A', 'Era 2 scheduled PID', BLUE, False),
    ('era1_cl_state', 'Era 1 CL NN (state, ±1.0 rail)', ORANGE, False),
    ('era1_cl_true', 'Era 1 CL NN (true meas, ±1.0 rail)', PURPLE, False),
    ('era1_single_state', 'Era 1 single decision (±1.0 rail)', AQUA, False),
    ('era1_cl_state_unclamped', 'Era 1 CL NN (unclamped ref)', RED, False),
]
CT_ALL = [c for c in ALL_CT if c[0] in S]
CT_CTL = [c for c in CT_ALL if not c[3]]     # controlled series only (Panels B & C)

fig, axes = plt.subplots(2, 2, figsize=(16.8, 9.2))
ax_ib, ax_sr, ax_cmd, ax_pk = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
xg = np.arange(len(GR))

# Panel A: End-of-run in-band rate (all faults, same denominator n)
nA = len(CT_ALL)
wdA = 0.84 / nA
lbl_fs = 6.5 if nA >= 6 else 7.0
for k, (key, lab, col, _) in enumerate(CT_ALL):
    xs = xg + (k - (nA - 1) / 2) * wdA
    vals = [S[key][g]['inband_run'][1] for g, _ in GR]
    ax_ib.bar(xs, np.maximum(vals, 0.004), wdA * 0.90, color=col, label=lab, zorder=3)
    for x, v in zip(xs, vals):
        ax_ib.text(x, v + 0.02, f'{v:.2f}', rotation=90, ha='center', va='bottom', fontsize=lbl_fs, color=INK)
ax_ib.set_ylim(0, 1.24)
ax_ib.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax_ib.set_ylabel('Fraction in-band (|ω − 1| ≤ 0.005 pu)')
ax_ib.set_title('A. End-of-run in-band rate (all faults, same denominator)')
ax_ib.set_xticks(xg)
ax_ib.set_xticklabels([f"{lbl}\n(infeas.*)" if g == 'alpha=1 G1' else f"{lbl}\n(n={S[CT_CTL[0][0]][g]['n']})" for g, lbl in GR], fontsize=8)
ax_ib.grid(axis='y', color='#eeeeee', zorder=0)
ax_ib.set_axisbelow(True)
if VAR == 'g12':
    ax_ib.text(4, 0.34, 'physically\ninfeasible*\n(−1.58 pu)', ha='center', va='center', fontsize=7.2, color=INK2,
               bbox=dict(facecolor='#f7f7f7', edgecolor='#cccccc', boxstyle='round,pad=0.3'))

# Panel B: Rescue rate on shared uncontrolled-governor needy set (same denominator!)
nB = len(CT_CTL)
wdB = 0.82 / nB
has_uq = S.get('meta', {}).get('has_unreachability_q12', False)
for k, (key, lab, col, _) in enumerate(CT_CTL):
    xs = xg + (k - (nB - 1) / 2) * wdB
    if has_uq:
        vals = [S[key][g]['shared_rescue_run_reachable'] if S[key][g].get('shared_needy_run_reachable', 0) > 0 else 0.0 for g, _ in GR]
    else:
        vals = [S[key][g].get('shared_rescue_run', S[key][g]['rescue_run']) for g, _ in GR]
    ax_sr.bar(xs, np.maximum(vals, 0.004), wdB * 0.90, color=col, zorder=3)
    for x, v in zip(xs, vals):
        ax_sr.text(x, v + 0.02, f'{v:.2f}', rotation=90, ha='center', va='bottom', fontsize=lbl_fs, color=INK)
ax_sr.set_ylim(0, 1.24)
ax_sr.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax_sr.set_ylabel('Fraction rescued to ≤ 0.005 pu')
ax_sr.set_title('B. Rescue rate on reachable shared-needy set' if has_uq else 'B. Rescue rate on shared uncontrolled-needy set (same denominator)')
sh_n = [S[CT_CTL[0][0]][g].get('shared_needy_run_reachable' if has_uq else 'shared_needy_run', 0) for g, _ in GR]
ax_sr.set_xticks(xg)
ax_sr.set_xticklabels([f'{lbl}\n(infeas.*)' if g == 'alpha=1 G1' else f'{lbl}\n(reach={n})' if has_uq else f'{lbl}\n(needy={n})' for (g, lbl), n in zip(GR, sh_n)], fontsize=8)
ax_sr.grid(axis='y', color='#eeeeee', zorder=0)
ax_sr.set_axisbelow(True)
if VAR == 'g12':
    ax_sr.text(4, 0.34, 'physically\ninfeasible*\n(−1.58 pu)', ha='center', va='center', fontsize=7.2, color=INK2,
               bbox=dict(facecolor='#f7f7f7', edgecolor='#cccccc', boxstyle='round,pad=0.3'))

# Explicit separate callout for Era-2 incremental rescue over fixed-gain generalist R0
e2m = S['era2_cls_learned_A']['main (1,000)']
e2g = S['era2_cls_learned_A']['gen runback']
e2l = S['era2_cls_learned_A']['load']
e2ln = S['era2_cls_learned_A']['line']
inc_note = (
    f"Separate Era-2 incremental rescue over R0 generalist: "
    f"main {e2m['rescued_run']}/{e2m['needy_run']} ({e2m['rescue_run']:.2f}) | "
    f"gen {e2g['rescued_run']}/{e2g['needy_run']} | "
    f"load {e2l['rescued_run']}/{e2l['needy_run']} | "
    f"line {e2ln['rescued_run']}/{e2ln['needy_run']}"
)
ax_sr.text(0.5, -0.19, inc_note, transform=ax_sr.transAxes, ha='center', va='top', fontsize=7.5, color=INK2)

# Panel C: Max power-command deviation, median (pu) + Era-1 total turbine reference marker
ref_marker_shown = False
for k, (key, lab, col, _) in enumerate(CT_CTL):
    xs = xg + (k - (nB - 1) / 2) * wdB
    vals = [S[key][g]['cmd_median'] for g, _ in GR]
    ax_cmd.bar(xs, vals, wdB * 0.90, color=col, zorder=3)
    if key.startswith('era1_'):
        refs = [S[key][g].get('ref_median', np.nan) for g, _ in GR]
        if not np.all(np.isnan(refs)):
            ax_cmd.scatter(xs, refs, marker='D', s=24, facecolors='white', edgecolors=INK, linewidths=1.0, zorder=5)
            for x, v, r in zip(xs, vals, refs):
                if np.isfinite(r) and r > v + 0.015:
                    ax_cmd.plot([x, x], [v, r], color=INK, lw=0.8, zorder=4)
            ref_marker_shown = True
ax_cmd.axhline(1.0, color=INK2, ls=':', lw=0.9, zorder=2)
ax_cmd.text(len(GR) - 0.48, 1.015, '±1.0 pu clamp', ha='right', va='bottom', fontsize=7.5, color=INK2)
ax_cmd.set_ylim(0, max(1.18, ax_cmd.get_ylim()[1] * 1.06))
ax_cmd.set_ylabel('Median max deviation (pu)')
ax_cmd.set_title('C. Max actuator command deviation, median (pu)')
ax_cmd.set_xticks(xg)
ax_cmd.set_xticklabels([lbl for _, lbl in GR], fontsize=8)
ax_cmd.grid(axis='y', color='#eeeeee', zorder=0)
ax_cmd.set_axisbelow(True)
ax_cmd.text(0.5, -0.17, 'Era 2 bars = |P_set − Pm0| (hard ±1.0 clamp); Era 1 bars = NN |ΔP|, ◇ = total ref |clamp(ΔP − Δω/R, ±1)|',
            transform=ax_cmd.transAxes, ha='center', va='top', fontsize=7.5, color=INK2)

# Panel D: Peak |ω − 1| to end of run, median (pu, log scale)
for k, (key, lab, col, _) in enumerate(CT_ALL):
    xs = xg + (k - (nA - 1) / 2) * wdA
    vals = [max(S[key][g]['pk_r_median'], 1e-5) for g, _ in GR]
    ax_pk.bar(xs, vals, wdA * 0.90, color=col, zorder=3)
ax_pk.set_yscale('log')
ax_pk.axhline(LIM, color=INK2, ls=':', lw=1.0, zorder=4)
ax_pk.text(-0.46, LIM * 1.10, 'band 0.005 pu', ha='left', va='bottom', fontsize=7.8, color=INK2,
           bbox=dict(facecolor='white', alpha=0.82, edgecolor='none', pad=1.0), zorder=5)
ax_pk.set_ylabel('Median peak |ω − 1| (pu, log)')
ax_pk.set_title('D. Peak |ω − 1| to end of run, median (pu)')
ax_pk.set_xticks(xg)
ax_pk.set_xticklabels([lbl for _, lbl in GR], fontsize=8)
ax_pk.grid(axis='y', color='#eeeeee', zorder=0)
ax_pk.set_axisbelow(True)
ax_pk.text(0.5, -0.17, 'Unified Q10/Q11 physics: Tg = 0.2 s runback lag, lag-free α = 1 disconnections, pre-dynamics ±1.0 pu rail on both eras.',
           transform=ax_pk.transAxes, ha='center', va='top', fontsize=7.5, color=INK2)

# Shared figure header + legend
h, l = ax_ib.get_legend_handles_labels()
if ref_marker_shown:
    h.append(Line2D([0], [0], marker='D', color='none', markerfacecolor='white', markeredgecolor=INK, markersize=5.5))
    l.append('Era 1 total turbine ref |ΔP − Δω/R|')
L_ms = S.get('meta', {}).get('era2_L_s')
L_txt = f" (L = {L_ms * 1000:.0f} ms)" if L_ms is not None else ''
ttl = f"Era 1 vs Era 2 — IEEE 30-Bus, G1/G2-only Era 2{L_txt}" if VAR == 'g12' else f"Era 1 vs Era 2 — IEEE 30-Bus{L_txt}"
fig.suptitle(ttl, fontsize=12.5, color=INK, y=0.985)
fig.legend(h, l, loc='upper center', ncol=min(len(l), 4), frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.945))
fig.tight_layout(rect=[0, 0.02, 1, 0.89])
fig.subplots_adjust(hspace=0.42, wspace=0.18)
fig.savefig(os.path.join(C, 'bars_end_of_run.png'), dpi=150, bbox_inches='tight')
plt.close(fig)
print('ok')

