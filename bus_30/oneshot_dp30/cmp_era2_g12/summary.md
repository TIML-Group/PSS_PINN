# Era 1 vs Era 2 Comparison Summary — G1/G2-only Era 2 (condensers G3–G6 unactuated, Pm ≡ 0)

- Envelope threshold: `|ω − 1| ≤ 0.005 pu` (faulted unit excluded from `t_fault`). Era-2 learned window `L = 98 ms`.
- **Apples-to-apples headline metrics (Table 1):** Every controller is evaluated on the exact same test faults (`n`) for **End-of-run in-band rate** and on the exact same **Era-1 uncontrolled-governor needy set** (`shared_needy`: 378 main, 198 gen, 155 load, 25 line, 100 G1, 100 G2) for **Shared-needy rescue rate**.
- **Unified Q10/Q11/Q12 physics & actuator parity:**
  1. *Actuator rail (Q10 addendum + Q11):* Both eras enforce a pre-dynamics `±1.0 pu` deviation rail on every RK4 substep. Era-2 clamps `|P_set − Pm0| ≤ 1.0 pu` (with `G3–G6 ≡ 0`). Era-1 clamps total controller+governor actuation `u_ctrl = clamp(ΔP − Δω/R, −1.0, +1.0)` inside `E1Plant` before adding the fault disturbance `dPm`, so total ref `|u_ctrl| ≤ 1.000` identically.
  2. *Runback & disconnection semantics (Q10):* Both eras pass connected `α < 1` generator runbacks through `Tg = 0.2 s` turbine lag, while `α = 1` disconnections are lag-free Kron-reduced breaker openings with faulted swing/Pm frozen.
  3. *Per-case unreachability screening (Q12):* Cases certified mathematically unreachable (`rigorous_power_deficit`, e.g., `α = 1 G1` with permanent `−1.5776 pu` deficit) or unreachable in zero-delay max-authority probes (`evidence_max_authority_probe`) are reported in Table 1b with rescue denominators restricted to the reachable set.
  4. *Measurement fidelity:* Era-1 `cl_state` feeds the encoder the uncontrolled recording with a state-difference correction on machine channels only, whereas `cl_true` feeds the actual noisy controlled trajectory.

## 1. Apples-to-Apples Headline Comparison (Same Denominators)

| Controller | Group | n | In-band fault | In-band end-of-run | Shared-needy rescue (run) | Peak `|ω−1|` med / max | Max cmd `|ΔP|` or `|P_set−Pm0|` med / p95 / max | Total ref `|ΔP−Δω/R|` med / max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Era 1 uncontrolled (governors only, ±1.0 rail) | main (1,000) | 1000 | 0.645 (645/1000) | 0.622 (622/1000) | 0/378 (0.000) | 0.0032 / 0.1382 | 0.000 / 0.000 / 0.000 | 0.061 / 1.000 |
| Era 1 uncontrolled (governors only, ±1.0 rail) | gen runback | 364 | 0.492 (179/364) | 0.456 (166/364) | 0/198 (0.000) | 0.0058 / 0.0417 | 0.000 / 0.000 / 0.000 | 0.118 / 0.837 |
| Era 1 uncontrolled (governors only, ±1.0 rail) | load | 299 | 0.482 (144/299) | 0.482 (144/299) | 0/155 (0.000) | 0.0052 / 0.0152 | 0.000 / 0.000 / 0.000 | 0.102 / 0.304 |
| Era 1 uncontrolled (governors only, ±1.0 rail) | line | 337 | 0.955 (322/337) | 0.926 (312/337) | 0/25 (0.000) | 0.0002 / 0.1382 | 0.000 / 0.000 / 0.000 | 0.002 / 1.000 |
| Era 1 uncontrolled (governors only, ±1.0 rail) | alpha=1 G1 (infeasible*) | 100 | 0.000 (0/100) | 0.000 (0/100) | 0/100 (0.000) | 0.1303 / 0.1467 | 0.000 / 0.000 / 0.000 | 1.000 / 1.000 |
| Era 1 uncontrolled (governors only, ±1.0 rail) | alpha=1 G2 | 100 | 0.000 (0/100) | 0.000 (0/100) | 0/100 (0.000) | 0.0081 / 0.0083 | 0.000 / 0.000 / 0.000 | 0.156 / 0.160 |
| Era 2 generalist PID (R0) [G1/G2] | main (1,000) | 1000 | 0.959 (959/1000) | 0.948 (948/1000) | 329/378 (0.870) (oob 3) | 0.0010 / 0.0167 | 0.183 / 1.000 / 1.000 | 0.183 / 1.000 |
| Era 2 generalist PID (R0) [G1/G2] | gen runback | 364 | 0.920 (335/364) | 0.898 (327/364) | 161/198 (0.813) | 0.0010 / 0.0167 | 0.301 / 1.000 / 1.000 | 0.301 / 1.000 |
| Era 2 generalist PID (R0) [G1/G2] | load | 299 | 0.997 (298/299) | 0.993 (297/299) | 153/155 (0.987) | 0.0018 / 0.0052 | 0.297 / 0.570 / 0.689 | 0.297 / 0.689 |
| Era 2 generalist PID (R0) [G1/G2] | line | 337 | 0.967 (326/337) | 0.961 (324/337) | 15/25 (0.600) (oob 3) | 0.0001 / 0.0100 | 0.006 / 0.429 / 1.000 | 0.006 / 1.000 |
| Era 2 generalist PID (R0) [G1/G2] | alpha=1 G1 (infeasible*) | 100 | 0.000 (0/100) | 0.000 (0/100) | 0/100 (0.000) | 0.1253 / 0.1415 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 |
| Era 2 generalist PID (R0) [G1/G2] | alpha=1 G2 | 100 | 1.000 (100/100) | 1.000 (100/100) | 100/100 (1.000) | 0.0023 / 0.0023 | 0.403 / 0.403 / 0.403 | 0.403 / 0.403 |
| Era 2 scheduled PID [G1/G2] | main (1,000) | 1000 | 0.962 (962/1000) | 0.953 (953/1000) | 334/378 (0.884) (oob 3) | 0.0009 / 0.0169 | 0.234 / 1.000 / 1.000 | 0.234 / 1.000 |
| Era 2 scheduled PID [G1/G2] | gen runback | 364 | 0.929 (338/364) | 0.912 (332/364) | 166/198 (0.838) | 0.0005 / 0.0169 | 0.375 / 1.000 / 1.000 | 0.375 / 1.000 |
| Era 2 scheduled PID [G1/G2] | load | 299 | 0.997 (298/299) | 0.993 (297/299) | 153/155 (0.987) | 0.0018 / 0.0051 | 0.388 / 0.814 / 0.943 | 0.388 / 0.943 |
| Era 2 scheduled PID [G1/G2] | line | 337 | 0.967 (326/337) | 0.961 (324/337) | 15/25 (0.600) (oob 3) | 0.0001 / 0.0091 | 0.007 / 0.596 / 1.000 | 0.007 / 1.000 |
| Era 2 scheduled PID [G1/G2] | alpha=1 G1 (infeasible*) | 100 | 0.000 (0/100) | 0.000 (0/100) | 0/100 (0.000) | 0.1253 / 0.1415 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 |
| Era 2 scheduled PID [G1/G2] | alpha=1 G2 | 100 | 1.000 (100/100) | 1.000 (100/100) | 100/100 (1.000) | 0.0022 / 0.0022 | 0.406 / 0.406 / 0.406 | 0.406 / 0.406 |
| Era 1 CL NN (state, ±1.0 rail) | main (1,000) | 1000 | 0.933 (933/1000) | 0.922 (922/1000) | 300/378 (0.794) | 0.0017 / 0.0216 | 0.294 / 1.000 / 1.000 | 0.311 / 1.000 |
| Era 1 CL NN (state, ±1.0 rail) | gen runback | 364 | 0.865 (315/364) | 0.857 (312/364) | 146/198 (0.737) | 0.0019 / 0.0216 | 0.402 / 1.000 / 1.000 | 0.420 / 1.000 |
| Era 1 CL NN (state, ±1.0 rail) | load | 299 | 0.990 (296/299) | 0.990 (296/299) | 152/155 (0.981) | 0.0022 / 0.0053 | 0.387 / 0.927 / 0.980 | 0.402 / 1.000 |
| Era 1 CL NN (state, ±1.0 rail) | line | 337 | 0.955 (322/337) | 0.932 (314/337) | 2/25 (0.080) | 0.0012 / 0.0116 | 0.214 / 0.774 / 0.993 | 0.210 / 1.000 |
| Era 1 CL NN (state, ±1.0 rail) | alpha=1 G1 (infeasible*) | 100 | 0.000 (0/100) | 0.000 (0/100) | 0/100 (0.000) | 0.1291 / 0.1465 | 0.998 / 0.999 / 0.999 | 1.000 / 1.000 |
| Era 1 CL NN (state, ±1.0 rail) | alpha=1 G2 | 100 | 1.000 (100/100) | 1.000 (100/100) | 100/100 (1.000) | 0.0036 / 0.0037 | 0.911 / 0.924 / 0.928 | 0.785 / 0.851 |
| Era 1 CL NN (true meas, ±1.0 rail) | main (1,000) | 1000 | 0.913 (913/1000) | 0.901 (901/1000) | 279/378 (0.738) | 0.0018 / 0.0213 | 0.457 / 1.000 / 1.000 | 0.470 / 1.000 |
| Era 1 CL NN (true meas, ±1.0 rail) | gen runback | 364 | 0.821 (299/364) | 0.808 (294/364) | 128/198 (0.646) | 0.0021 / 0.0213 | 0.660 / 1.000 / 1.000 | 0.667 / 1.000 |
| Era 1 CL NN (true meas, ±1.0 rail) | load | 299 | 0.977 (292/299) | 0.977 (292/299) | 148/155 (0.955) | 0.0024 / 0.0133 | 0.506 / 0.941 / 0.983 | 0.521 / 1.000 |
| Era 1 CL NN (true meas, ±1.0 rail) | line | 337 | 0.955 (322/337) | 0.935 (315/337) | 3/25 (0.120) | 0.0010 / 0.0118 | 0.298 / 0.865 / 0.987 | 0.302 / 1.000 |
| Era 1 CL NN (true meas, ±1.0 rail) | alpha=1 G1 (infeasible*) | 100 | 0.000 (0/100) | 0.000 (0/100) | 0/100 (0.000) | 0.1290 / 0.1466 | 0.998 / 0.999 / 0.999 | 1.000 / 1.000 |
| Era 1 CL NN (true meas, ±1.0 rail) | alpha=1 G2 | 100 | 0.070 (7/100) | 0.070 (7/100) | 7/100 (0.070) | 0.0053 / 0.0059 | 0.921 / 0.929 / 0.932 | 0.811 / 0.933 |
| Era 1 single-decision NN (±1.0 rail) | main (1,000) | 1000 | 0.917 (917/1000) | 0.884 (884/1000) | 263/378 (0.696) (oob 1) | 0.0019 / 0.1374 | 0.095 / 0.990 / 0.991 | 0.128 / 1.000 |
| Era 1 single-decision NN (±1.0 rail) | gen runback | 364 | 0.830 (302/364) | 0.810 (295/364) | 129/198 (0.652) | 0.0020 / 0.0181 | 0.195 / 0.991 / 0.991 | 0.240 / 1.000 |
| Era 1 single-decision NN (±1.0 rail) | load | 299 | 0.980 (293/299) | 0.930 (278/299) | 134/155 (0.865) | 0.0029 / 0.0070 | 0.163 / 0.598 / 0.724 | 0.210 / 0.794 |
| Era 1 single-decision NN (±1.0 rail) | line | 337 | 0.955 (322/337) | 0.923 (311/337) | 0/25 (0.000) (oob 1) | 0.0003 / 0.1374 | 0.010 / 0.103 / 0.253 | 0.014 / 1.000 |
| Era 1 single-decision NN (±1.0 rail) | alpha=1 G1 (infeasible*) | 100 | 0.000 (0/100) | 0.000 (0/100) | 0/100 (0.000) | 0.1275 / 0.1455 | 0.554 / 0.598 / 0.607 | 1.000 / 1.000 |
| Era 1 single-decision NN (±1.0 rail) | alpha=1 G2 | 100 | 0.000 (0/100) | 0.000 (0/100) | 0/100 (0.000) | 0.0173 / 0.0181 | 0.415 / 0.439 / 0.456 | 0.337 / 0.360 |
| Era 1 CL NN (unclamped ref) | main (1,000) | 1000 | 0.945 (945/1000) | 0.933 (933/1000) | 311/378 (0.823) | 0.0017 / 0.0119 | 0.294 / 1.000 / 1.000 | 0.311 / 1.204 |
| Era 1 CL NN (unclamped ref) | gen runback | 364 | 0.898 (327/364) | 0.887 (323/364) | 157/198 (0.793) | 0.0019 / 0.0119 | 0.402 / 1.000 / 1.000 | 0.420 / 1.204 |
| Era 1 CL NN (unclamped ref) | load | 299 | 0.990 (296/299) | 0.990 (296/299) | 152/155 (0.981) | 0.0022 / 0.0053 | 0.387 / 0.927 / 0.980 | 0.402 / 1.024 |
| Era 1 CL NN (unclamped ref) | line | 337 | 0.955 (322/337) | 0.932 (314/337) | 2/25 (0.080) | 0.0012 / 0.0114 | 0.214 / 0.774 / 0.993 | 0.210 / 1.081 |
| Era 1 CL NN (unclamped ref) | alpha=1 G1 (infeasible*) | 100 | 0.000 (0/100) | 0.000 (0/100) | 0/100 (0.000) | 0.0921 / 0.0936 | 0.998 / 0.999 / 0.999 | 1.835 / 1.875 |
| Era 1 CL NN (unclamped ref) | alpha=1 G2 | 100 | 1.000 (100/100) | 1.000 (100/100) | 100/100 (1.000) | 0.0036 / 0.0037 | 0.911 / 0.924 / 0.928 | 0.785 / 0.851 |

## 1b. Q12 Reachable-Set Comparison (Unreachable Certificates Excluded)

> Denominators separate certified unreachable cases (`rigorous` = power-balance deficit, `evidence` = `L=0` max-authority probe floor `> 0.005`) from the `reachable` set.

| Controller | Group | n total | Unreach (rig / evid) | n reachable | Reachable in-band (run) | Reachable shared-needy rescue | Peak `|ω−1|` med (reach) |
|---|---|---:|---:|---:|---:|---:|---:|
| Era 1 uncontrolled (governors only, ±1.0 rail) | main (1,000) | 1000 | 0 / 29 | 971 | 0.641 (622/971) | 0/349 (0.000) | 0.0031 |
| Era 1 uncontrolled (governors only, ±1.0 rail) | gen runback | 364 | 0 / 23 | 341 | 0.487 (166/341) | 0/175 (0.000) | 0.0053 |
| Era 1 uncontrolled (governors only, ±1.0 rail) | load | 299 | 0 / 0 | 299 | 0.482 (144/299) | 0/155 (0.000) | 0.0052 |
| Era 1 uncontrolled (governors only, ±1.0 rail) | line | 337 | 0 / 6 | 331 | 0.943 (312/331) | 0/19 (0.000) | 0.0002 |
| Era 1 uncontrolled (governors only, ±1.0 rail) | alpha=1 G1 (infeasible*) | 100 | 100 / 0 | 0 | — (0/0) | — (0/0) | — |
| Era 1 uncontrolled (governors only, ±1.0 rail) | alpha=1 G2 | 100 | 0 / 0 | 100 | 0.000 (0/100) | 0/100 (0.000) | 0.0081 |
| Era 2 generalist PID (R0) [G1/G2] | main (1,000) | 1000 | 0 / 29 | 971 | 0.976 (948/971) | 329/349 (0.943) | 0.0010 |
| Era 2 generalist PID (R0) [G1/G2] | gen runback | 364 | 0 / 23 | 341 | 0.959 (327/341) | 161/175 (0.920) | 0.0009 |
| Era 2 generalist PID (R0) [G1/G2] | load | 299 | 0 / 0 | 299 | 0.993 (297/299) | 153/155 (0.987) | 0.0018 |
| Era 2 generalist PID (R0) [G1/G2] | line | 337 | 0 / 6 | 331 | 0.979 (324/331) | 15/19 (0.789) | 0.0001 |
| Era 2 generalist PID (R0) [G1/G2] | alpha=1 G1 (infeasible*) | 100 | 100 / 0 | 0 | — (0/0) | — (0/0) | — |
| Era 2 generalist PID (R0) [G1/G2] | alpha=1 G2 | 100 | 0 / 0 | 100 | 1.000 (100/100) | 100/100 (1.000) | 0.0023 |
| Era 2 scheduled PID [G1/G2] | main (1,000) | 1000 | 0 / 29 | 971 | 0.981 (953/971) | 334/349 (0.957) | 0.0008 |
| Era 2 scheduled PID [G1/G2] | gen runback | 364 | 0 / 23 | 341 | 0.974 (332/341) | 166/175 (0.949) | 0.0004 |
| Era 2 scheduled PID [G1/G2] | load | 299 | 0 / 0 | 299 | 0.993 (297/299) | 153/155 (0.987) | 0.0018 |
| Era 2 scheduled PID [G1/G2] | line | 337 | 0 / 6 | 331 | 0.979 (324/331) | 15/19 (0.789) | 0.0001 |
| Era 2 scheduled PID [G1/G2] | alpha=1 G1 (infeasible*) | 100 | 100 / 0 | 0 | — (0/0) | — (0/0) | — |
| Era 2 scheduled PID [G1/G2] | alpha=1 G2 | 100 | 0 / 0 | 100 | 1.000 (100/100) | 100/100 (1.000) | 0.0022 |
| Era 1 CL NN (state, ±1.0 rail) | main (1,000) | 1000 | 0 / 29 | 971 | 0.950 (922/971) | 300/349 (0.860) | 0.0017 |
| Era 1 CL NN (state, ±1.0 rail) | gen runback | 364 | 0 / 23 | 341 | 0.915 (312/341) | 146/175 (0.834) | 0.0019 |
| Era 1 CL NN (state, ±1.0 rail) | load | 299 | 0 / 0 | 299 | 0.990 (296/299) | 152/155 (0.981) | 0.0022 |
| Era 1 CL NN (state, ±1.0 rail) | line | 337 | 0 / 6 | 331 | 0.949 (314/331) | 2/19 (0.105) | 0.0012 |
| Era 1 CL NN (state, ±1.0 rail) | alpha=1 G1 (infeasible*) | 100 | 100 / 0 | 0 | — (0/0) | — (0/0) | — |
| Era 1 CL NN (state, ±1.0 rail) | alpha=1 G2 | 100 | 0 / 0 | 100 | 1.000 (100/100) | 100/100 (1.000) | 0.0036 |
| Era 1 CL NN (true meas, ±1.0 rail) | main (1,000) | 1000 | 0 / 29 | 971 | 0.928 (901/971) | 279/349 (0.799) | 0.0018 |
| Era 1 CL NN (true meas, ±1.0 rail) | gen runback | 364 | 0 / 23 | 341 | 0.862 (294/341) | 128/175 (0.731) | 0.0020 |
| Era 1 CL NN (true meas, ±1.0 rail) | load | 299 | 0 / 0 | 299 | 0.977 (292/299) | 148/155 (0.955) | 0.0024 |
| Era 1 CL NN (true meas, ±1.0 rail) | line | 337 | 0 / 6 | 331 | 0.952 (315/331) | 3/19 (0.158) | 0.0010 |
| Era 1 CL NN (true meas, ±1.0 rail) | alpha=1 G1 (infeasible*) | 100 | 100 / 0 | 0 | — (0/0) | — (0/0) | — |
| Era 1 CL NN (true meas, ±1.0 rail) | alpha=1 G2 | 100 | 0 / 0 | 100 | 0.070 (7/100) | 7/100 (0.070) | 0.0053 |
| Era 1 single-decision NN (±1.0 rail) | main (1,000) | 1000 | 0 / 29 | 971 | 0.910 (884/971) | 263/349 (0.754) | 0.0019 |
| Era 1 single-decision NN (±1.0 rail) | gen runback | 364 | 0 / 23 | 341 | 0.865 (295/341) | 129/175 (0.737) | 0.0020 |
| Era 1 single-decision NN (±1.0 rail) | load | 299 | 0 / 0 | 299 | 0.930 (278/299) | 134/155 (0.865) | 0.0029 |
| Era 1 single-decision NN (±1.0 rail) | line | 337 | 0 / 6 | 331 | 0.940 (311/331) | 0/19 (0.000) | 0.0003 |
| Era 1 single-decision NN (±1.0 rail) | alpha=1 G1 (infeasible*) | 100 | 100 / 0 | 0 | — (0/0) | — (0/0) | — |
| Era 1 single-decision NN (±1.0 rail) | alpha=1 G2 | 100 | 0 / 0 | 100 | 0.000 (0/100) | 0/100 (0.000) | 0.0173 |
| Era 1 CL NN (unclamped ref) | main (1,000) | 1000 | 0 / 29 | 971 | 0.961 (933/971) | 311/349 (0.891) | 0.0017 |
| Era 1 CL NN (unclamped ref) | gen runback | 364 | 0 / 23 | 341 | 0.947 (323/341) | 157/175 (0.897) | 0.0019 |
| Era 1 CL NN (unclamped ref) | load | 299 | 0 / 0 | 299 | 0.990 (296/299) | 152/155 (0.981) | 0.0022 |
| Era 1 CL NN (unclamped ref) | line | 337 | 0 / 6 | 331 | 0.949 (314/331) | 2/19 (0.105) | 0.0012 |
| Era 1 CL NN (unclamped ref) | alpha=1 G1 (infeasible*) | 100 | 100 / 0 | 0 | — (0/0) | — (0/0) | — |
| Era 1 CL NN (unclamped ref) | alpha=1 G2 | 100 | 0 / 0 | 100 | 1.000 (100/100) | 100/100 (1.000) | 0.0036 |

## 2. Era-2 Incremental Gain Over Fixed-Gain PID Generalist (`R0`)

> Distinct denominator: measures only cases where Era-2 fixed-gain generalist `R0` already fails `±0.005 pu`, NOT uncontrolled droop governors.

| Group | n | `R0` in-band (f / r) | Sched PID in-band (f / r) | `R0`-needy fault / rescued (rate) | `R0`-needy run / rescued (rate) | Harmed vs `R0` (f / r) | Max cmd med (`R0` → sched) |
|---|---:|---:|---:|---:|---:|---:|---:|
| main (1,000) | 1000 | 0.959 / 0.948 | 0.962 / 0.953 | 41 / 4 (0.098) | 52 / 5 (0.096) | 1 / 0 | 0.183 → 0.234 |
| gen runback | 364 | 0.920 / 0.898 | 0.929 / 0.912 | 29 / 4 (0.138) | 37 / 5 (0.135) | 1 / 0 | 0.301 → 0.375 |
| load | 299 | 0.997 / 0.993 | 0.997 / 0.993 | 1 / 0 (0.000) | 2 / 0 (0.000) | 0 / 0 | 0.297 → 0.388 |
| line | 337 | 0.967 / 0.961 | 0.967 / 0.961 | 11 / 0 (0.000) | 13 / 0 (0.000) | 0 / 0 | 0.006 → 0.007 |
| alpha=1 G1 (infeasible*) | 100 | 0.000 / 0.000 | 0.000 / 0.000 | 100 / 0 (0.000) | 100 / 0 (0.000) | 0 / 0 | 1.000 → 1.000 |
| alpha=1 G2 | 100 | 1.000 / 1.000 | 1.000 / 1.000 | 0 / 0 (—) | 0 / 0 (—) | 0 / 0 | 0.403 → 0.406 |

## 3. Era-1 Detail (vs Uncontrolled Governors & Turbine Power Deviation)

| Controller | Group | n | Base→Ctl in-band (r) | Needy / rescued (rate) | Harmed (f / r) | `|Pm−Pm0|` med / max | Mean decisions |
|---|---|---:|---:|---:|---:|---:|---:|
| Era 1 CL NN (state, ±1.0 rail) | main (1,000) | 1000 | 0.622→0.922 | 378 / 300 (0.794) | 0 / 0 | 0.164 / 1.000 | 50.6 |
| Era 1 CL NN (state, ±1.0 rail) | gen runback | 364 | 0.456→0.857 | 198 / 146 (0.737) | 0 / 0 | 0.245 / 1.000 | 50.2 |
| Era 1 CL NN (state, ±1.0 rail) | load | 299 | 0.482→0.990 | 155 / 152 (0.981) | 0 / 0 | 0.239 / 0.659 | 51.5 |
| Era 1 CL NN (state, ±1.0 rail) | line | 337 | 0.926→0.932 | 25 / 2 (0.080) | 0 / 0 | 0.098 / 0.687 | 50.2 |
| Era 1 CL NN (state, ±1.0 rail) | alpha=1 G1 (infeasible*) | 100 | 0.000→0.000 | 100 / 0 (0.000) | 0 / 0 | 1.000 / 1.000 | 114.2 |
| Era 1 CL NN (state, ±1.0 rail) | alpha=1 G2 | 100 | 0.000→1.000 | 100 / 100 (1.000) | 0 / 0 | 0.419 / 0.439 | 113.8 |
| Era 1 CL NN (true meas, ±1.0 rail) | main (1,000) | 1000 | 0.622→0.901 | 378 / 279 (0.738) | 0 / 0 | 0.185 / 0.995 | 50.6 |
| Era 1 CL NN (true meas, ±1.0 rail) | gen runback | 364 | 0.456→0.808 | 198 / 128 (0.646) | 0 / 0 | 0.267 / 0.995 | 50.2 |
| Era 1 CL NN (true meas, ±1.0 rail) | load | 299 | 0.482→0.977 | 155 / 148 (0.955) | 0 / 0 | 0.287 / 0.586 | 51.5 |
| Era 1 CL NN (true meas, ±1.0 rail) | line | 337 | 0.926→0.935 | 25 / 3 (0.120) | 0 / 0 | 0.083 / 0.580 | 50.2 |
| Era 1 CL NN (true meas, ±1.0 rail) | alpha=1 G1 (infeasible*) | 100 | 0.000→0.000 | 100 / 0 (0.000) | 0 / 0 | 1.000 / 1.000 | 114.2 |
| Era 1 CL NN (true meas, ±1.0 rail) | alpha=1 G2 | 100 | 0.000→0.070 | 100 / 7 (0.070) | 0 / 0 | 0.471 / 0.541 | 113.8 |
| Era 1 single-decision NN (±1.0 rail) | main (1,000) | 1000 | 0.622→0.884 | 378 / 263 (0.696) | 0 / 1 | 0.090 / 1.000 | 1.0 |
| Era 1 single-decision NN (±1.0 rail) | gen runback | 364 | 0.456→0.810 | 198 / 129 (0.652) | 0 / 0 | 0.162 / 1.000 | 1.0 |
| Era 1 single-decision NN (±1.0 rail) | load | 299 | 0.482→0.930 | 155 / 134 (0.865) | 0 / 0 | 0.192 / 0.697 | 1.0 |
| Era 1 single-decision NN (±1.0 rail) | line | 337 | 0.926→0.923 | 25 / 0 (0.000) | 0 / 1 | 0.011 / 1.000 | 1.0 |
| Era 1 single-decision NN (±1.0 rail) | alpha=1 G1 (infeasible*) | 100 | 0.000→0.000 | 100 / 0 (0.000) | 0 / 0 | 1.000 / 1.000 | 1.0 |
| Era 1 single-decision NN (±1.0 rail) | alpha=1 G2 | 100 | 0.000→0.000 | 100 / 0 (0.000) | 0 / 0 | 0.247 / 0.265 | 1.0 |
| Era 1 CL NN (unclamped ref) | main (1,000) | 1000 | 0.622→0.933 | 378 / 311 (0.823) | 0 / 0 | 0.164 / 1.178 | 50.6 |
| Era 1 CL NN (unclamped ref) | gen runback | 364 | 0.456→0.887 | 198 / 157 (0.793) | 0 / 0 | 0.245 / 1.178 | 50.2 |
| Era 1 CL NN (unclamped ref) | load | 299 | 0.482→0.990 | 155 / 152 (0.981) | 0 / 0 | 0.239 / 0.659 | 51.5 |
| Era 1 CL NN (unclamped ref) | line | 337 | 0.926→0.932 | 25 / 2 (0.080) | 0 / 0 | 0.098 / 0.686 | 50.2 |
| Era 1 CL NN (unclamped ref) | alpha=1 G1 (infeasible*) | 100 | 0.000→0.000 | 100 / 0 (0.000) | 0 / 0 | 1.747 / 1.814 | 114.2 |
| Era 1 CL NN (unclamped ref) | alpha=1 G2 | 100 | 0.000→1.000 | 100 / 100 (1.000) | 0 / 0 | 0.419 / 0.439 | 113.8 |
