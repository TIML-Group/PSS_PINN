"""
scenarios_v29.py -- 9-bus scenario generators (O-D2: equal gen/load/line mix, alpha in [0.10, 1.00]),
matching bus_9/data_mm ranges and bus_30_g12/scenarios_v2.py conventions.
"""
import numpy as np

T_FAULT = (0.50, 4.00)
DURATION = (0.05, 3.00)
ALPHA = {'gen': (0.10, 1.00), 'load': (0.10, 1.00), 'line': (1.0, 1.0)}
GEN_LOCS = [1, 2, 3]
LOAD_LOCS = [5, 6, 8]
LINE_LOCS = [1, 2, 3, 4, 5, 6]


def candidates():
    return {'gen': list(GEN_LOCS), 'load': list(LOAD_LOCS), 'line': list(LINE_LOCS)}


def draw(n, seed, type_p=(1 / 3, 1 / 3, 1 / 3)):
    rng = np.random.default_rng(seed)
    cand = candidates()
    types = rng.choice(['gen', 'load', 'line'], size=n, p=type_p)
    out = []
    for t in types:
        a0, a1 = ALPHA[t]
        tf = rng.uniform(*T_FAULT)
        out.append(dict(
            type=str(t),
            loc=int(rng.choice(cand[t])),
            alpha=float(rng.uniform(a0, a1)),
            t_fault=float(tf),
            t_clear=float(tf + rng.uniform(*DURATION)),
        ))
    return out


def draw_balanced(n_per_type, seed):
    rng = np.random.default_rng(seed)
    cand = candidates()
    out = []
    for t in ('gen', 'load', 'line'):
        a0, a1 = ALPHA[t]
        for _ in range(n_per_type):
            tf = rng.uniform(*T_FAULT)
            out.append(dict(
                type=t,
                loc=int(rng.choice(cand[t])),
                alpha=float(rng.uniform(a0, a1)),
                t_fault=float(tf),
                t_clear=float(tf + rng.uniform(*DURATION)),
            ))
    return out


def draw_class_grid(entry_name, n_cases=96, seed=2026):
    """Deterministic non-test verification/tuning draw for a specific O-D1 R1 class or R2 family."""
    rng = np.random.default_rng(seed + sum(ord(ch) for ch in entry_name))
    out = []
    if entry_name.startswith('R1_runback_G'):
        loc = int(entry_name.split('G')[1])
        alphas = np.linspace(0.10, 1.00, n_cases)
        rng.shuffle(alphas)
        for a in alphas:
            tf = rng.uniform(*T_FAULT)
            out.append(dict(type='gen', loc=loc, alpha=float(a),
                            t_fault=float(tf), t_clear=float(tf + rng.uniform(*DURATION))))
    elif entry_name.startswith('R1_load_'):
        loc = int(entry_name.split('_')[-1])
        alphas = np.linspace(0.10, 1.00, n_cases)
        rng.shuffle(alphas)
        for a in alphas:
            tf = rng.uniform(*T_FAULT)
            out.append(dict(type='load', loc=loc, alpha=float(a),
                            t_fault=float(tf), t_clear=float(tf + rng.uniform(*DURATION))))
    elif entry_name.startswith('R1_line_'):
        loc = int(entry_name.split('_')[-1])
        durs = np.linspace(*DURATION, n_cases)
        rng.shuffle(durs)
        for d in durs:
            tf = rng.uniform(*T_FAULT)
            out.append(dict(type='line', loc=loc, alpha=1.0,
                            t_fault=float(tf), t_clear=float(tf + d)))
    elif entry_name.startswith('R2_runback_G'):
        loc = int(entry_name.split('G')[1])
        alphas = np.linspace(0.10, 1.00, n_cases)
        rng.shuffle(alphas)
        for a in alphas:
            tf = rng.uniform(*T_FAULT)
            out.append(dict(type='gen', loc=loc, alpha=float(a),
                            t_fault=float(tf), t_clear=float(tf + rng.uniform(*DURATION))))
    elif entry_name == 'R2_load':
        for i in range(n_cases):
            loc = LOAD_LOCS[i % len(LOAD_LOCS)]
            tf = rng.uniform(*T_FAULT)
            out.append(dict(type='load', loc=loc, alpha=float(rng.uniform(0.10, 1.00)),
                            t_fault=float(tf), t_clear=float(tf + rng.uniform(*DURATION))))
    elif entry_name == 'R2_line':
        for i in range(n_cases):
            loc = LINE_LOCS[i % len(LINE_LOCS)]
            tf = rng.uniform(*T_FAULT)
            out.append(dict(type='line', loc=loc, alpha=1.0,
                            t_fault=float(tf), t_clear=float(tf + rng.uniform(*DURATION))))
    else:
        raise ValueError(f'Unknown entry_name: {entry_name}')
    return out
