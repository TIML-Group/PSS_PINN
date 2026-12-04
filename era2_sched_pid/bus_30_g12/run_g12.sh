#!/bin/bash
# Era-2 rebuild with PIDs on G1/G2 only (condensers G3-G6 without actuator). Same scripts and budgets as bus_30.
set -e
cd "$(dirname "$0")"
step() { echo "=== $(date +%H:%M:%S) $1"; }
step pole_place;        python pole_place.py > pole_place.log 2>&1
step ceiling_v13x;      python ceiling_tune.py v13x > ceiling_tune_v13x.log 2>&1
step build_library;     python build_library.py > build_library.log 2>&1
step build_library_v21; python build_library_v21.py > build_library_v21.log 2>&1
step finalize_v21;      python finalize_library_v21.py > finalize_library_v21.log 2>&1
step repair_delayed;    python repair_delayed.py > repair_delayed.log 2>&1
step repair_focused;    python repair_focused.py > repair_focused.log 2>&1
step gen_dataset;       python gen_dataset_v2.py > gen_dataset_v2.log 2>&1
step train;             python train_ident_v2.py --variant cls --profile learned --trunk A --out ident_ckpt_trunk > train_ident_v2.log 2>&1
step eval;              python eval_ident_v2.py --ckpt_dir ident_ckpt_trunk --glob cls_learned_A.pt --lib library_v23.json --out ident_eval_g12 > eval_ident_g12.log 2>&1
step compare;           python cmp_era1_era2.py > cmp_era2.log 2>&1
step traces;            python trace_era2_cmp.py 697 262 400 1004 > trace_era2_cmp.log 2>&1
step done
