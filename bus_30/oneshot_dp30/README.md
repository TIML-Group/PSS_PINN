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

## Withdrawal policy, failure causes, era-2 §15 excluded scoring (2026-11-30)
- `verify_oneshot30.py` now also scores era-2 §15 "excluded" (gen faults: the faulted unit's speed leaves the judged
  envelope from t_fault on; same traces) and writes per-instant `records.npz`. `summarize_x.py` reads them.
- Runs in `scoring_x/` (frozen seed-42, 335 needy / 1408 healthy). Standard / excluded, in-window / end-of-run:
  | run | standard | excluded | gen (std) | gen (excl) | harmed |
  |---|---|---|---|---|---|
  | head, step withdrawal | 0.812 / 0.722 | 0.812 / 0.761 | 0.640 / 0.493 | 0.640 / 0.580 | 0 |
  | head, typed (gen ramp 0.2 s) | 0.812 / 0.767 | 0.812 / 0.767 | 0.640 / 0.593 | 0.640 / 0.593 | 0 |
  | RK4, with mask (paper) | 0.806 / 0.704 | 0.806 / 0.746 | 0.627 / 0.460 | 0.627 / 0.553 | 0 |
  | RK4, no mask | 0.815 / 0.722 | 0.815 / 0.764 | 0.647 / 0.493 | 0.647 / 0.587 | 0 |
- Excluded scoring leaves the needy set and in-window rescue unchanged; it only lifts gen end-of-run.
- Head gen-trip misses (step withdrawal, 76 of 150): 23 at the rail (max|dP| >= 0.99), 39 below the rail failing
  in-window, 14 below the rail lost after clearing. In-window misses 54: 15 at >= 0.99, 33 at >= 0.95.
  70 of 76 misses have alpha >= 0.39.

## Fine-tune through the differentiable rollout (2026-11-30)
- `finetune30.py`: start run_novmask, encoder frozen, loss = teacher refine objective with fixed lam
  (||dP||^2 + lam * actionable-mean(p_fail + w_viol*viol/limit)) on the model's own RK4 rollout; windows
  targets_s7+s8 (72k train / 4k val); checkpoint = lowest val objective. Variants: ft_l0.7_clear, ft_l0.7_none, ft_l10_clear.
- Selection rule (declared before scoring): best VALIDATION true-dynamics end-of-run (typed withdrawal, standard),
  harmed <= the start's. `scoring_val/` (val split, seed 11, n 2048):
  start 0.811 / 0.729 · ft_l0.7_clear 0.820 / 0.761 · ft_l0.7_none 0.814 / 0.743 · ft_l10_clear 0.841 / 0.652; all 0 harmed.
  Selected ft_l0.7_clear (lam 10 wins in-window but loses at end of run, load 0.669: larger dP rings down worse).
- TEST (seed-42, typed withdrawal): ft 0.812 / 0.761, gen 0.640 / 0.600, load 0.951 / 0.892, 0 harmed, mean |dP| 0.135;
  start (run_novmask) 0.812 / 0.767, gen 0.640 / 0.593, load 0.951 / 0.908, mean |dP| 0.145. 0-50 ms 0.803 / 0.732 vs 0.831 / 0.746.
  The validation gain did not transfer: on test the fine-tune only cuts effort ~7%. In-window gen misses move to the rail
  (27 at >= 0.99 vs 15); 27 below-rail in-window misses remain. Main head stays run_novmask + typed withdrawal.

## Re-deciding every 50 ms during the fault (2026-11-30)
- `redecide30.py`: closed loop in true dynamics; decision at t_k then every 50 ms until t_clear, typed withdrawal
  of the latest dP. Controlled measurements approximated as recording + (sim_ctrl - sim_free) on machine channels
  (`--mode hybrid`: window + x_meas; `--mode state`: x_meas only). `--mode single` reproduces head_typed exactly
  (256 instants: identical need/win/run/harm; dP diff 4e-7). ~35 decisions per needy instant, ~2 min per run.
- Test seed-42 (head run_novmask), in-window / end-of-run, harmed:
  single (head_typed) 0.812 / 0.767, 0 · hybrid 0.594 / 0.576, 0 · state 0.660 / 0.630, 0 ·
  hybrid + ratchet (|dP| may only grow during the fault; diagnostic) 0.824 / 0.687, 2. Val hybrid 0.543 / 0.525 (single 0.811 / 0.729).
- Cause: the head was trained on UNcorrected states and does not see the dP already applied; once dP pulls the
  frequency back it reads the case as mild and backs off. Gen-trip needy mean |dP|: first decision 0.838, last 0.093.
  The ratchet confirms it (gen in-window 0.640 -> 0.653) but loses at end of run (larger held dP rings down).
- Re-deciding needs a head trained on closed-loop states with the applied dP as an input; not done.

## Closed-loop policy with learned clearing-aware withdrawal (2026-11-30)
- `pre_cl30.py` -> `cl_cache/cache.pt`: 4000 train + 500 val scenarios on a 50 ms grid (t_fault-0.5 .. t_clear+1.0):
  encoder [z,p,alpha] on recorded windows, x0_corr, recorded x_meas, uncontrolled true state (h 10 ms).
- `train_cl30.py`: policy = OneShotHead30 + 4 inputs (applied dP x2, cleared flag, time since clearing <= 1 s),
  20 Hz ZOH from t_k to t_clear+1 s, output x fixed taper 1-(t-t_clear)/1 s after clearing; trained end to end
  through TRUE reduced-network dynamics (10 ms), loss = time-mean ||dP||^2 + lam * in-band-at-t_k mean(p_fail +
  w_viol*viol/limit), judged t_k+0.2 .. t_clear+1.5 s. Init = run_novmask (new columns 0). Clearing flag arrives at
  clearing (relay), never earlier. Measurement approximation: x_meas = recorded + (ctrl - free) (angles relative);
  encoder window = recording. Checkpoint = val rescue - harmed/needy (val instants 1845, needy 575).
  Bug fixed before training: angle correction must be relative to machine 1.
- Val: lam 0.7 best ~0.837; lam 3 epoch 19 0.854, 0 harmed -> selected cl_l3 (~5.7 min/epoch, 20 epochs).
- TEST (redecide30.py --mode state --policy cl_l3/policy.pt, same 2048 seed-42 instants, 5 ms true dynamics):
  0.901 / 0.896 (in-window / end-of-run), harmed 0/1408; gen 0.787 / 0.773 (n 150); load 0.995 / 0.995 (n 185);
  0-50 ms (n 71) 0.944 / 0.944. Excluded scoring identical. vs single decision + typed ramp 0.812 / 0.767.
  Remaining gen misses 34, 33 of them alpha >= 0.39.

## Robustness, effort and oracle ceiling (2026-11-30)
- `redecide30.py` gained `--noise_k` (extra k x noise_std per channel, fresh per decision), effort records
  (eff_int = integral of ||dP|| dt, eff_peak), and `--policy` with `--mode hybrid`. Runs `scoring_x/rob_*`.
  Test, in-window / end-of-run, harmed, mean ||dP|| over [t_k, t_clear+1 s] (needy / healthy):
  single+typed 0.812/0.767, 0, 0.352/0.018 · single n3 0.749/0.710, 8, 0.337/0.029 ·
  closed loop (state) 0.901/0.896, 0, 0.394/0.078 · n1 0.901/0.896, 0 · n3 0.901/0.896, 1, 0.400/0.110 ·
  closed loop with corrected windows (hybrid) 0.809/0.806, 0, 0.383/0.092.
- `oracle30.py` (scoring_x/oracle): per needy case, dP trajectory optimised through true dynamics with full
  knowledge; 50 ms ZOH, +-1 pu per generator, taper to 0 by t_clear+1 s; Adam 200 iters x inits {0, 1.5}, 10 ms,
  verified at 5 ms. 335 cases, 44 min. Oracle 0.896/0.896 (gen 0.773, load 0.995): 0 extra cases vs the closed loop;
  closed loop has 2 in-window cases the oracle lacks. 35 missed by both (34 gen trips, all alpha >= 0.39, 1 load);
  oracle's best end-of-run peak on those: median 0.00688 vs limit 0.005.

## Era-1 vs era-2 on the era-2 test faults, each on its own plant (2026-12-02)
- Faults: era-2 data_v2 split 3 (1,000 main + 200 alpha = 1 G1/G2 permanent disconnections).
- `e1_meas.py`: era-1 governed plant (case30_physics) for arbitrary scenarios + 90 channels built as era-2
  `channels()`; alpha = 1 = Kron drop, machine frozen (era-1 never saw it). `val_e1_meas.py`: on 60 era-1 test
  scenarios residual vs data30_mm / noise std: delta 1.2, omega 1.1, Pm 1.0, Id/Iq 2.7, Vm/theta 1.6; encoder
  hypothesis agreement real vs regenerated 0.98 (30 ms), 1.00 (50, 200 ms).
- `cmp_era2faults30.py --ctrl cl|single --meas state|true`: first decision at t_fault + 28 ms (era-2 L), runs in
  `cmp_era2/`. Era-2 side: `era2_sched_pid/bus_30/cmp_era1_era2.py` (cls_learned_A + library v2.3).
  `cmp_summary.py` -> `cmp_era2/summary.{json,md}`.
- Scoring: peak |w-1| excluding the faulted unit from t_fault; fault window [t_fault, t_clear), end of run to 8 s;
  baseline = own plant's (era 1 governors only; era 2 R0 generalist). Command dev = max |command - Pm0|
  (era 1: NN dP; era 2: PID P_set).
- Main 1,000, in band fault / end of run: era 2 1.000 / 1.000 (generalist already 1.000); era-1 closed loop
  0.645 -> 0.960 / 0.622 -> 0.948, rescue 0.887 (355 needy) / 0.862 (378), 0 harmed; single 0.931 / 0.892,
  rescue 0.806 / 0.720, 2 harmed (line). Line rescue (closed loop) 0.000 / 0.120. alpha = 1: era 2 G1 100/100
  rescued, G2 never out; era 1 G1 0/100, G2 100/100 (closed loop), 0 (single). True-measurement closed loop:
  0.917 / 0.903, rescue 0.766 / 0.743. Command dev median / max: era 2 0.186 / 1.0, era-1 closed loop 0.307 / 1.0.
