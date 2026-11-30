# One-shot ΔP experiment (9-bus), 2026-11-19

Neural-only controller: measurement window -> frozen MLP encoder (receding_fullmlp/refined/best.pt)
-> OneShotHead (2x128 tanh MLP on [z, p, alpha, x0]) -> ΔP = tanh-bounded ±1 pu. No RK4 / solver at decision time.

- Targets: dataset y_delta_p (no per-window RK4-teacher ΔP was ever saved). Windows end at t_apply = t_fault + 0.05 s;
  9000 train / 500 val scenarios from the teacher checkpoint's split. Windows before t = 0 are padded with the first sample
  (the encoder's learned mask, ~0.28 s, zeroes them).
- Eval: verify_oneshot.py = verify_true.py with only the ΔP source swapped. Frozen seed-42 test draw
  (compare_out_s42/instants.json, 2048 instants, 397 needy), dp_hold clear (immediate shutoff at clearing).
- Koopman: koopman_rerun/ = regenerated fit-edmd fullchan + fit-kf + sweep --row koopman_gov (original _koopman_out was
  not on disk; osqp 1.1.3 installed). Reproduces 0.4811 / harmed 0.44% / warm 0.81 ms.

Files: oneshot_common.py, train_oneshot.py, verify_oneshot.py, time_neural.py, time_koopman.py,
run_label_tapply/{head.pt, train_results.json, verify_s42/}, teacher_verify_s42/, latency_neural*.json, latency_koopman.json, log_*.txt

## v3: teacher-distilled head (2026-11-20)

- Targets: the MLP+RK4 teacher's own ΔP (called as in verify_true, vmask from the time to the next network change) at
  4 windows per train/val scenario: early fault 0–50 ms, mid 50–200 ms, later fault, one no-fault (pre-fault or
  post-clearing). 38,000 windows, 78 s on GPU (`gen_teacher_targets.py` → `teacher_targets/`).
- Same frozen encoder + 2x128 head as v1 (`train_oneshot_v3.py` → `run_teacher_v3/`); checkpoint by val MSE (epoch 281,
  val RMSE 0.090 vs 0.225 zero-pred).
- Seed-42 draw (397 needy, 1354 healthy), dp_hold clear. End-of-run / in-window / harmed / 0–50 ms end-of-run (n = 76):
  v3 0.866 / 0.924 / 0 / 0.789 · v1 0.516 / 0.574 / 68 / 0.092 · teacher 0.902 / 0.985 / 0 / 0.868.
- CPU single decision, interleaved: v1 and v3 both 0.51 ms median / 0.88 ms p95; teacher ~300–330 ms.
- `verify_oneshot.py` gained `--teacher` and per-age `full_run`; v1 and teacher re-scored with it (`*_age`), identical totals.

## v3 without the clearing-time mask (2026-11-20)
- Targets: `gen_teacher_targets.py --no_vmask` -> `teacher_targets_novmask/targets.npz` (seed 7, identical 38,000 windows to v3;
  teacher called with vmask=None, so no clearing/onset time). 54 s on GPU.
- Head: `train_oneshot_v3.py --targets teacher_targets_novmask/targets.npz --out run_teacher_v3_novmask` (same arch/recipe).
  Best epoch 3502, val RMSE 0.005 (v3 on masked targets: 0.090); per-gen corr 0.9997.
- Reference: `verify_oneshot.py --teacher --teacher_no_vmask` -> `teacher_novmask_verify_s42/`.
- Frozen seed-42 test draw, dP off at clearing (397 needy / 1354 healthy), in-window / end-of-run:
  | | rescue | harmed | gen | load | 0-50 ms (n=76) | mean dP |
  |---|---|---|---|---|---|---|
  | head, mask-free targets | 0.985 / 0.914 | 0 | 0.974 / 0.885 | 0.995 / 0.942 | 0.947 / 0.895 | 0.153 |
  | RK4 teacher, no mask | 0.985 / 0.919 | 0 | 0.974 / 0.895 | 0.995 / 0.942 | 0.947 / 0.895 | 0.153 |
  | RK4 teacher, with mask (paper) | 0.985 / 0.902 | 0 | 0.974 / 0.864 | 0.995 / 0.937 | 0.947 / 0.868 | 0.136 |
  | v3 (masked targets) | 0.924 / 0.866 | 0 | 0.874 / 0.759 | 0.971 / 0.966 | 0.908 / 0.789 | 0.126 |
- CPU latency (`time_final9.py`, n=300, interleaved rotating order, same windows): final head 0.74 / 1.07 ms
  (median / p95), v3 head 0.47 / 0.97 ms (same arch: the gap is run noise), RK4 teacher 199 / 280 ms. `latency_cpu_final.json`.
