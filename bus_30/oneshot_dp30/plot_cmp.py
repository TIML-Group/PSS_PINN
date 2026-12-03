"""plot_cmp.py -- figures for the era-1 vs era-2 comparison (cmp_era2/). traces_by_type.png, bars_end_of_run.png"""
import os, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
VAR = os.environ.get('CMP_VARIANT', '')
HERE = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(HERE, 'cmp_era2' + ('_' + VAR if VAR else ''))
E2D = os.path.normpath(os.path.join(HERE, '..', '..', 'era2_sched_pid', 'bus_30' + ('_' + VAR if VAR else ''), 'cmp_era2'))
BARS_ONLY = bool(VAR)
BLUE, BLUE_L, ORANGE, AQUA, GRAY, INK, INK2 = '#257de0', '#84b9f3', '#f47230', '#00b894', '#9c9c9c', '#191919', '#666666'
LIM = 0.005
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#cccccc', 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlecolor': INK})

# ---- trajectories: one figure per fault type, whole run, every machine ----
if not BARS_ONLY:
    e1 = np.load(os.path.join(C, 'traces_cl', 'records.npz')); e2 = np.load(os.path.join(E2D, 'traces.npz'))
    t1 = np.r_[0.0, (np.arange(e1['w_ctl'].shape[1]) + 1) * 0.005]; t2 = e2['t']
    z = lambda v: np.concatenate([np.zeros((1,) + v.shape[1:]), v], 0)
    MC = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#6a4ce2']
    FT = [('gen', 'Generator runback (G1, α = 0.41)'), ('load', 'Load step (bus 5, α = 0.77)'),
          ('line', 'Line opening (branch 1)'), ('g1_disconnect', 'G1 disconnection (α = 1, permanent)')]
    for j, (tag, title) in enumerate(FT):
        tf, tc = float(e1['t_fault'][j]), float(e1['t_clear'][j]); perm = int(e1['block'][j]) == 1
        fig, ax = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
        W = [(z(e1['w_ctl'][j]), t1, 'Era 1: closed-loop NN (governed plant)', z(e1['w_free'][j]), 'governors only'),
             (e2['w_sch'][j], t2, 'Era 2: scheduled PID (governor-less plant)', e2['w_gen'][j], 'generalist PID')]
        D = [(z(e1['dP'][j]), t1, 'Era 1: NN command ΔP (acts on G1, G2)', None),
             (e2['dP_sch'][j], t2, 'Era 2: PID command P_set − Pm0 (all six)', e2['dP_gen'][j])]
        lim_w = max(np.abs(W[0][0]).max(), np.abs(W[0][3]).max(), np.abs(W[1][0]).max(), np.abs(W[1][3]).max(), LIM) * 1.08
        for c, (w, t, ttl, wb, blab) in enumerate(W):
            a_ = ax[0, c]
            a_.axhspan(-LIM, LIM, color='#efefef', zorder=0)
            env = np.abs(wb).max(1)
            a_.plot(t, env, color=GRAY, ls='--', lw=1.1, label=f'max |ω − 1|, {blab}'); a_.plot(t, -env, color=GRAY, ls='--', lw=1.1)
            for m in range(6):
                a_.plot(t, w[:, m], color=MC[m], lw=1.2, label=f'G{m + 1}')
            a_.set_title(ttl, fontsize=10); a_.set_ylim(-lim_w, lim_w)
            if c == 0:
                a_.set_ylabel('ω − 1 (pu), faulted unit excluded')
            a_.legend(fontsize=7, ncol=4, frameon=False, loc='lower right')
        for c, (d, t, ttl, db) in enumerate(D):
            a_ = ax[1, c]
            if db is not None:
                for m in range(6):
                    a_.plot(t, db[:, m], color=MC[m], lw=0.9, ls='--', alpha=0.6)
                a_.plot([], [], color=GRAY, ls='--', lw=0.9, label='dashed: generalist PID')
            for m in range(6):
                a_.plot(t, d[:, m], color=MC[m], lw=1.3, label=f'G{m + 1}')
            a_.axhline(1, color=INK2, lw=0.7, ls=':'); a_.axhline(-1, color=INK2, lw=0.7, ls=':')
            a_.set_title(ttl, fontsize=10); a_.set_ylim(-1.1, 1.1); a_.set_xlabel('time (s)'); a_.set_xlim(0, 8)
            if c == 0:
                a_.set_ylabel('power-command deviation (pu)')
            a_.legend(fontsize=7, ncol=4, frameon=False, loc='lower right')
        for a_ in ax.ravel():
            a_.axvline(tf, color=INK2, lw=0.7)
            if not perm:
                a_.axvline(tc, color=INK2, lw=0.7, ls='--')
        ax[0, 0].text(tf, lim_w, ' fault', va='top', fontsize=8, color=INK2)
        if not perm:
            ax[0, 0].text(tc, lim_w, ' clear', va='top', fontsize=8, color=INK2)
        ax[0, 0].text(0.05, LIM, 'band ±0.005', va='bottom', fontsize=8, color=INK2)
        fig.suptitle(title + ' — same fault, each era on its own plant', fontsize=12, color=INK)
        fig.tight_layout(); fig.savefig(os.path.join(C, f'traj_{tag}.png'), dpi=150); plt.close(fig)

# ---- bars ----
S = json.load(open(os.path.join(C, 'summary.json')))
R2 = np.load(os.path.join(E2D, 'records.npz'))
R1 = {k: np.load(os.path.join(C, k, 'records.npz')) for k in ('cl_state', 'single_state')}
ty, loc, blk = R2['typ'], R2['loc'], R2['block']
GR = [('main (1,000)', blk == 0, 'All main'), ('gen runback', (blk == 0) & (ty == 1), 'Gen runback'), ('load', (blk == 0) & (ty == 2), 'Load'),
      ('line', (blk == 0) & (ty == 3), 'Line'), ('alpha=1 G1', (blk == 1) & (loc == 1), 'G1 discon.'), ('alpha=1 G2', (blk == 1) & (loc == 2), 'G2 discon.')]
CT = [('era2_cls_learned_A', 'Era 2 scheduled PID', BLUE, R2['cmd'], R2['pk_r']),
      ('era1_cl_state', 'Era 1 closed-loop NN', ORANGE, R1['cl_state']['cmd'], R1['cl_state']['pk_r']),
      ('era1_single_state', 'Era 1 single decision', AQUA, R1['single_state']['cmd'], R1['single_state']['pk_r'])]
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={'width_ratios': [1.5, 1, 1]})
xg = np.arange(len(GR)); wd = 0.26
for k, (key, lab, col, cmd, pk) in enumerate(CT):
    xs = xg + (k - 1) * wd
    resc = [S[key][g]['rescue_run'] for g, _, _ in GR]; nd = [S[key][g]['needy_run'] for g, _, _ in GR]
    for x, r, n in zip(xs, resc, nd):
        if n == 0:      # nothing left to rescue: every case already in band -> 1.0, hatched
            ax[0].bar(x, 1.0, wd * 0.92, color='white', edgecolor=col, hatch='///', lw=1.0)
            ax[0].text(x, 1.02, '1.00 (0 needy)', rotation=90, ha='center', va='bottom', fontsize=7, color=INK)
        else:
            ax[0].bar(x, max(r, 0.004), wd * 0.92, color=col)
            ax[0].text(x, max(r, 0) + 0.02, f'{r:.2f}', rotation=90, ha='center', va='bottom', fontsize=7, color=INK)
    ax[1].bar(xs, [np.median(cmd[m]) for _, m, _ in GR], wd * 0.92, color=col, label=lab)
    ax[2].bar(xs, [np.median(pk[m]) for _, m, _ in GR], wd * 0.92, color=col, label=lab)
ax[0].set_ylim(0, 1.4); ax[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax[0].set_title('End-of-run rescue rate')
from matplotlib.patches import Patch

ax[1].set_title('Max power-command deviation, median (pu)'); ax[2].set_title('Peak |ω − 1| to end of run, median (pu)')
ax[2].axhline(LIM, color=INK2, ls=':', lw=0.9); ax[2].text(len(GR) - 0.5, LIM, 'band 0.005', ha='right', va='bottom', fontsize=8, color=INK2)
ax[2].set_yscale('log')
ND = [[S[k][g]['needy_run'] for k, *_ in CT] for g, _, _ in GR]
ax[0].set_xticks(xg); ax[0].set_xticklabels([f'{g[2]}' + chr(10) + f'{a} / {b} / {c}' for g, (a, b, c) in zip(GR, ND)], fontsize=7)
ax[0].text(1.0, -0.2, 'second line = needy cases: era 2 / era 1 closed loop / era 1 single', transform=ax[0].transAxes, ha='right', fontsize=7, color=INK2)
for a in ax:
    if a is not ax[0]:
        a.set_xticks(xg); a.set_xticklabels([g[2] for g in GR], fontsize=8); a.grid(axis='y', color='#eeeeee'); a.set_axisbelow(True)
h, l = ax[1].get_legend_handles_labels(); h = h + [Patch(facecolor='white', edgecolor=INK2, hatch='///')]; l = l + ['0 needy (all already in band), shown as 1.0']
fig.legend(h, l, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout(); fig.savefig(os.path.join(C, 'bars_end_of_run.png'), dpi=150, bbox_inches='tight'); plt.close(fig)
print('ok')
