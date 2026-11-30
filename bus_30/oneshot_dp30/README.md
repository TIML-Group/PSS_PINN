# One-shot ΔP, 30-bus (repeat of the 9-bus v3), 2026-11-20

Teacher: paper's 30-bus MLP+MLP (MLP+RK4 cascade) `case30_fullmlp_ctrl/refined/best.pt` (ep 170).
Student: frozen teacher encoder -> OneShotHead30 (2x128 tanh on [z(384), p(57), alpha, x0(18)]) -> ΔP for G1, G2, ±1 pu.

- `verify_oneshot30.py` = verify_true30.py + `--head` (omit = score the teacher) + per-age end-of-run; exits before plots
  when `--plots_per_type 0`.
- Teacher re-score on the frozen draw (`compare_out_own_s42/instants.json`, first 2048, dp_hold clear) reproduces
  compare_out_own_s42 exactly: 335 needy, in-window 0.806, end-of-run 0.704, harmed 0/1408, gen 0.627, load 0.951,
  0–50 ms 0.831 (`teacher_verify_s42/`).
- Targets (`gen_targets30.py` -> `teacher_targets/`): teacher ΔP at 4 windows per train/val scenario (0–50 ms, 50–200 ms,
  later fault, no active fault), 38,000 windows, 265 s GPU. Teacher called as in verify_true30 (vmask from the true time
  to the next network change).
- Head (`train30.py` -> `run_teacher/`): best val epoch 85, val RMSE 0.100 (zero-pred 0.313).
- Seed-42 (`run_teacher/verify_s42/`): in-window 0.642, end-of-run 0.594, harmed 1/1408, mean ‖ΔP‖ 0.128;
  gen 0.360 / 0.313, load 0.870 / 0.822 (in-window / end-of-run); 0–50 ms 0.718 / 0.620 (n = 71).
- CPU latency (`time30.py` -> `latency_cpu.json`, interleaved, measurement processing included): one-shot 2.26 ms median /
  2.62 ms p95; teacher 304 / 330 ms.

## Closing the generator-trip gap: mask-free teacher targets (2026-11-20)

- Diagnosis (validation only): signs right, magnitudes wrong; 3x data / wider head / needy-weighted loss all plateau at val
  RMSE ~0.10. A diagnostic head given the true time to clearing (`--oracle_vt`, not deployable) drops to 0.029 (gen
  0.154 -> 0.029): the teacher's ΔP depends on the vmask, which is built from the true clearing (or onset) time.
- The teacher itself does not need it: scored with vmask=None (`--teacher_no_vmask`) it gets in-window 0.815,
  end-of-run 0.722, gen 0.647 / 0.493, harmed 0 (`teacher_novmask_verify_s42/`).
- Targets regenerated with vmask=None (`gen_targets30.py --no_vmask` -> `teacher_targets_novmask/`, seeds 7/8/9; seed 7 =
  the same windows as the original targets). Same head and recipe (`run_novmask/`, 4 windows/scenario, val RMSE 0.013;
  declared the main result before scoring). `run_novmask_x3/` = 3 draws, val RMSE 0.011.
- Seed-42, dp_hold clear (in-window / end-of-run): run_novmask 0.812 / 0.722, harmed 0/1408, mean ‖ΔP‖ 0.145;
  gen 0.640 / 0.493, load 0.951 / 0.908; 0–50 ms 0.831 / 0.690. x3 head: same except end-of-run 0.725, load 0.914.
- Same architecture as run_teacher, so CPU latency is unchanged (2.26 / 2.62 ms median / p95).
- Superseded variants on the vmask targets: var_x3, var_x3_wide, var_x3_w4, diag_oracle_vt.

## Final-checkpoint latency (2026-11-20)
- `time30.py` now takes `--head` (default `run_novmask`) and times it interleaved with `run_teacher` and the RK4 teacher.
- CPU, n=300: run_novmask 1.72 / 2.30 ms (median / p95); run_teacher 1.57 / 2.14 ms; RK4 teacher 169 / 222 ms.
  `latency_cpu_final.json`. The earlier 2.26 / 2.62 ms (run_teacher, `latency_cpu.json`) was a slower machine state
  (teacher then 304 / 330 ms); the two heads share one architecture.
