# Era 1 vs Era 2 Comparison Summary — G1/G2-only Era 2 (condensers G3–G6 unactuated, Pm ≡ 0)

- Envelope threshold: `|ω − 1| ≤ 0.005 pu` (faulted unit excluded from `t_fault`). Era-2 learned window `L = 34 ms`.
- **Apples-to-apples headline metrics (Table 1):** Every controller is evaluated on the exact same test faults (`n`) for **End-of-run in-band rate** and on the exact same **Era-1 uncontrolled-governor needy set** (`shared_needy`: 378 main, 198 gen, 155 load, 25 line, 100 G1, 100 G2) for **Shared-needy rescue rate**.
- **Actuator headroom & plant-model asymmetries:**
  1. *Actuator rail:* Era-2 `cmd` is total turbine setpoint `|P_set − Pm0|` (hard-clamped to ±1.0 pu; with ∞ rate limit, `|P_set − Pm0| = |Pm − Pm0|`). Era-1 `cmd` is NN additive offset `|ΔP|` (clamped to ±1.0 pu), while total turbine reference `|ΔP − Δω/R|` adds governor droop on top (exceeding ±1.0 pu on 107/1,000 main faults and all 100 `alpha=1 G1` faults unless clamped; see matched-rail row).
  2. *Runback lag:* Era-1 gen runbacks enter the governor setpoint filtered by turbine lag `Tg = 0.2 s`, whereas Era-2 (`plant_v2.py`) applies `-α·Pm0` as an instantaneous shaft step. In physics-audit probes, adding `Tg = 0.2 s` lag alone to Era-2 `R0` jumps G1 runback in-band from 126/188 to 157/188 (matching Era-1 matched-rail 156/188).
  3. *Measurement fidelity:* Era-1 `cl_state` feeds the encoder the uncontrolled recording with a state-difference correction on machine channels only, whereas `cl_true` feeds the actual noisy controlled trajectory.
  4. *`alpha=1 G1` physical infeasibility:* G1 carries 2.5776 of 3.0376 pu generation; G2's ±1.0 pu rail leaves a permanent 1.5776 pu deficit. All 100 `alpha=1 G1` cases are physically infeasible by construction under any G1/G2-only controller (0.000 in-band is a hard power-balance limit, not a controller failure).

## 1. Apples-to-Apples Headline Comparison (Same Denominators)

| Controller | Group | n | In-band fault | In-band end-of-run | Shared-needy rescue (run) | Peak `|ω−1|` med / max | Max cmd `|ΔP|` or `|P_set−Pm0|` med / p95 / max | Total ref `|ΔP−Δω/R|` med / max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Era 1 uncontrolled (governors only) | main (1,000) | 1000 | 0.645 (645/1000) | 0.622 (622/1000) | 0/378 (0.000) | 0.0032 / 0.0822 | 0.000 / 0.000 / 0.000 | 0.061 / 1.644 |
| Era 1 uncontrolled (governors only) | gen runback | 364 | 0.492 (179/364) | 0.456 (166/364) | 0/198 (0.000) | 0.0058 / 0.0417 | 0.000 / 0.000 / 0.000 | 0.118 / 0.837 |
| Era 1 uncontrolled (governors only) | load | 299 | 0.482 (144/299) | 0.482 (144/299) | 0/155 (0.000) | 0.0052 / 0.0152 | 0.000 / 0.000 / 0.000 | 0.102 / 0.304 |
| Era 1 uncontrolled (governors only) | line | 337 | 0.955 (322/337) | 0.926 (312/337) | 0/25 (0.000) | 0.0002 / 0.0822 | 0.000 / 0.000 / 0.000 | 0.002 / 1.644 |
| Era 1 uncontrolled (governors only) | alpha=1 G1 (infeasible*) | 100 | 0.000 (0/100) | 0.000 (0/100) | 0/100 (0.000) | 0.0906 / 0.0911 | 0.000 / 0.000 / 0.000 | 1.798 / 1.823 |
| Era 1 uncontrolled (governors only) | alpha=1 G2 | 100 | 0.000 (0/100) | 0.000 (0/100) | 0/100 (0.000) | 0.0081 / 0.0083 | 0.000 / 0.000 / 0.000 | 0.156 / 0.160 |
| Era 2 generalist PID (R0) [G1/G2] | main (1,000) | 1000 | 0.929 (929/1000) | 0.922 (922/1000) | 303/378 (0.802) (oob 3) | 0.0009 / 0.0198 | 0.246 / 1.000 / 1.000 | 0.246 / 1.000 |
| Era 2 generalist PID (R0) [G1/G2] | gen runback | 364 | 0.835 (304/364) | 0.830 (302/364) | 136/198 (0.687) | 0.0007 / 0.0198 | 0.411 / 1.000 / 1.000 | 0.411 / 1.000 |
| Era 2 generalist PID (R0) [G1/G2] | load | 299 | 1.000 (299/299) | 0.990 (296/299) | 152/155 (0.981) | 0.0019 / 0.0066 | 0.347 / 0.659 / 0.779 | 0.347 / 0.779 |
| Era 2 generalist PID (R0) [G1/G2] | line | 337 | 0.967 (326/337) | 0.961 (324/337) | 15/25 (0.600) (oob 3) | 0.0001 / 0.0109 | 0.007 / 0.567 / 1.000 | 0.007 / 1.000 |
| Era 2 generalist PID (R0) [G1/G2] | alpha=1 G1 (infeasible*) | 100 | 0.000 (0/100) | 0.000 (0/100) | 0/100 (0.000) | 0.1251 / 0.1415 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 |
| Era 2 generalist PID (R0) [G1/G2] | alpha=1 G2 | 100 | 1.000 (100/100) | 1.000 (100/100) | 100/100 (1.000) | 0.0022 / 0.0022 | 0.431 / 0.431 / 0.431 | 0.431 / 0.431 |
| Era 2 scheduled PID [G1/G2] | main (1,000) | 1000 | 0.929 (929/1000) | 0.925 (925/1000) | 306/378 (0.810) (oob 3) | 0.0009 / 0.0198 | 0.289 / 1.000 / 1.000 | 0.289 / 1.000 |
| Era 2 scheduled PID [G1/G2] | gen runback | 364 | 0.835 (304/364) | 0.830 (302/364) | 136/198 (0.687) | 0.0007 / 0.0198 | 0.411 / 1.000 / 1.000 | 0.411 / 1.000 |
| Era 2 scheduled PID [G1/G2] | load | 299 | 1.000 (299/299) | 0.997 (298/299) | 154/155 (0.994) | 0.0018 / 0.0065 | 0.452 / 0.904 / 1.000 | 0.452 / 1.000 |
| Era 2 scheduled PID [G1/G2] | line | 337 | 0.967 (326/337) | 0.964 (325/337) | 16/25 (0.640) (oob 3) | 0.0001 / 0.0086 | 0.009 / 0.583 / 1.000 | 0.009 / 1.000 |
| Era 2 scheduled PID [G1/G2] | alpha=1 G1 (infeasible*) | 100 | 0.000 (0/100) | 0.000 (0/100) | 0/100 (0.000) | 0.1251 / 0.1415 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 |
| Era 2 scheduled PID [G1/G2] | alpha=1 G2 | 100 | 1.000 (100/100) | 1.000 (100/100) | 100/100 (1.000) | 0.0021 / 0.0021 | 0.412 / 0.412 / 0.412 | 0.412 / 0.412 |
| Era 1 closed-loop NN | main (1,000) | 1000 | 0.958 (958/1000) | 0.946 (946/1000) | 324/378 (0.857) | 0.0017 / 0.0109 | 0.300 / 0.999 / 1.000 | 0.320 / 1.207 |
| Era 1 closed-loop NN | gen runback | 364 | 0.929 (338/364) | 0.918 (334/364) | 168/198 (0.848) | 0.0019 / 0.0109 | 0.421 / 1.000 / 1.000 | 0.429 / 1.207 |
| Era 1 closed-loop NN | load | 299 | 0.997 (298/299) | 0.997 (298/299) | 154/155 (0.994) | 0.0021 / 0.0051 | 0.365 / 0.884 / 0.963 | 0.382 / 0.988 |
| Era 1 closed-loop NN | line | 337 | 0.955 (322/337) | 0.932 (314/337) | 2/25 (0.080) | 0.0012 / 0.0093 | 0.220 / 0.785 / 0.993 | 0.219 / 1.064 |
| Era 1 closed-loop NN | alpha=1 G1 (infeasible*) | 100 | 0.000 (0/100) | 0.000 (0/100) | 0/100 (0.000) | 0.0917 / 0.0931 | 1.000 / 1.000 / 1.000 | 1.815 / 1.863 |
| Era 1 closed-loop NN | alpha=1 G2 | 100 | 1.000 (100/100) | 1.000 (100/100) | 100/100 (1.000) | 0.0044 / 0.0045 | 0.929 / 0.933 / 0.934 | 0.812 / 0.839 |
| Era 1 closed-loop NN (matched ±1.0 Pm rail) | main (1,000) | 1000 | 0.952 (952/1000) | 0.943 (943/1000) | 321/378 (0.849) | 0.0017 / 0.0205 | 0.300 / 1.000 / 1.000 | 0.320 / 1.000 |
| Era 1 closed-loop NN (matched ±1.0 Pm rail) | gen runback | 364 | 0.912 (332/364) | 0.909 (331/364) | 165/198 (0.833) | 0.0019 / 0.0205 | 0.421 / 1.000 / 1.000 | 0.429 / 1.000 |
| Era 1 closed-loop NN (matched ±1.0 Pm rail) | load | 299 | 0.997 (298/299) | 0.997 (298/299) | 154/155 (0.994) | 0.0021 / 0.0051 | 0.365 / 0.884 / 0.963 | 0.382 / 0.988 |
| Era 1 closed-loop NN (matched ±1.0 Pm rail) | line | 337 | 0.955 (322/337) | 0.932 (314/337) | 2/25 (0.080) | 0.0012 / 0.0094 | 0.220 / 0.785 / 0.993 | 0.219 / 1.000 |
| Era 1 closed-loop NN (matched ±1.0 Pm rail) | alpha=1 G1 (infeasible*) | 100 | 0.000 (0/100) | 0.000 (0/100) | 0/100 (0.000) | 0.1286 / 0.1457 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 |
| Era 1 closed-loop NN (matched ±1.0 Pm rail) | alpha=1 G2 | 100 | 1.000 (100/100) | 1.000 (100/100) | 100/100 (1.000) | 0.0044 / 0.0045 | 0.929 / 0.933 / 0.934 | 0.812 / 0.839 |
| Era 1 closed-loop NN (true meas) | main (1,000) | 1000 | 0.916 (916/1000) | 0.900 (900/1000) | 278/378 (0.735) | 0.0018 / 0.0173 | 0.452 / 0.999 / 1.000 | 0.467 / 1.169 |
| Era 1 closed-loop NN (true meas) | gen runback | 364 | 0.824 (300/364) | 0.805 (293/364) | 127/198 (0.641) | 0.0020 / 0.0173 | 0.677 / 1.000 / 1.000 | 0.683 / 1.169 |
| Era 1 closed-loop NN (true meas) | load | 299 | 0.983 (294/299) | 0.980 (293/299) | 149/155 (0.961) | 0.0024 / 0.0141 | 0.493 / 0.898 / 0.968 | 0.517 / 1.001 |
| Era 1 closed-loop NN (true meas) | line | 337 | 0.955 (322/337) | 0.932 (314/337) | 2/25 (0.080) | 0.0011 / 0.0112 | 0.309 / 0.843 / 0.935 | 0.311 / 1.014 |
| Era 1 closed-loop NN (true meas) | alpha=1 G1 (infeasible*) | 100 | 0.000 (0/100) | 0.000 (0/100) | 0/100 (0.000) | 0.0918 / 0.0930 | 1.000 / 1.000 / 1.000 | 1.810 / 1.860 |
| Era 1 closed-loop NN (true meas) | alpha=1 G2 | 100 | 0.500 (50/100) | 0.500 (50/100) | 50/100 (0.500) | 0.0050 / 0.0061 | 0.922 / 0.933 / 0.935 | 0.895 / 0.984 |
| Era 1 single-decision NN | main (1,000) | 1000 | 0.930 (930/1000) | 0.889 (889/1000) | 269/378 (0.712) (oob 2) | 0.0018 / 0.0129 | 0.111 / 0.990 / 0.993 | 0.141 / 1.204 |
| Era 1 single-decision NN | gen runback | 364 | 0.854 (311/364) | 0.802 (292/364) | 126/198 (0.636) | 0.0018 / 0.0115 | 0.211 / 0.992 / 0.993 | 0.238 / 1.204 |
| Era 1 single-decision NN | load | 299 | 0.993 (297/299) | 0.960 (287/299) | 143/155 (0.923) | 0.0028 / 0.0069 | 0.157 / 0.528 / 0.708 | 0.204 / 0.758 |
| Era 1 single-decision NN | line | 337 | 0.955 (322/337) | 0.920 (310/337) | 0/25 (0.000) (oob 2) | 0.0003 / 0.0129 | 0.013 / 0.174 / 0.638 | 0.018 / 0.756 |
| Era 1 single-decision NN | alpha=1 G1 (infeasible*) | 100 | 0.000 (0/100) | 0.000 (0/100) | 0/100 (0.000) | 0.0648 / 0.0661 | 0.745 / 0.789 / 0.801 | 2.040 / 2.062 |
| Era 1 single-decision NN | alpha=1 G2 | 100 | 0.000 (0/100) | 0.000 (0/100) | 0/100 (0.000) | 0.0184 / 0.0191 | 0.517 / 0.550 / 0.563 | 0.378 / 0.393 |

## 2. Era-2 Incremental Gain Over Fixed-Gain PID Generalist (`R0`)

> Distinct denominator: measures only cases where Era-2 fixed-gain generalist `R0` already fails `±0.005 pu`, NOT uncontrolled droop governors.

| Group | n | `R0` in-band (f / r) | Sched PID in-band (f / r) | `R0`-needy fault / rescued (rate) | `R0`-needy run / rescued (rate) | Harmed vs `R0` (f / r) | Max cmd med (`R0` → sched) |
|---|---:|---:|---:|---:|---:|---:|---:|
| main (1,000) | 1000 | 0.929 / 0.922 | 0.929 / 0.925 | 71 / 0 (0.000) | 78 / 3 (0.038) | 0 / 0 | 0.246 → 0.289 |
| gen runback | 364 | 0.835 / 0.830 | 0.835 / 0.830 | 60 / 0 (0.000) | 62 / 0 (0.000) | 0 / 0 | 0.411 → 0.411 |
| load | 299 | 1.000 / 0.990 | 1.000 / 0.997 | 0 / 0 (—) | 3 / 2 (0.667) | 0 / 0 | 0.347 → 0.452 |
| line | 337 | 0.967 / 0.961 | 0.967 / 0.964 | 11 / 0 (0.000) | 13 / 1 (0.077) | 0 / 0 | 0.007 → 0.009 |
| alpha=1 G1 (infeasible*) | 100 | 0.000 / 0.000 | 0.000 / 0.000 | 100 / 0 (0.000) | 100 / 0 (0.000) | 0 / 0 | 1.000 → 1.000 |
| alpha=1 G2 | 100 | 1.000 / 1.000 | 1.000 / 1.000 | 0 / 0 (—) | 0 / 0 (—) | 0 / 0 | 0.431 → 0.412 |

## 3. Era-1 Detail (vs Uncontrolled Governors & Turbine Power Deviation)

| Controller | Group | n | Base→Ctl in-band (r) | Needy / rescued (rate) | Harmed (f / r) | `|Pm−Pm0|` med / max | Mean decisions |
|---|---|---:|---:|---:|---:|---:|---:|
| Era 1 closed-loop NN | main (1,000) | 1000 | 0.622→0.946 | 378 / 324 (0.857) | 0 / 0 | 0.163 / 1.170 | 51.9 |
| Era 1 closed-loop NN | gen runback | 364 | 0.456→0.918 | 198 / 168 (0.848) | 0 / 0 | 0.239 / 1.170 | 51.5 |
| Era 1 closed-loop NN | load | 299 | 0.482→0.997 | 155 / 154 (0.994) | 0 / 0 | 0.236 / 0.590 | 52.7 |
| Era 1 closed-loop NN | line | 337 | 0.926→0.932 | 25 / 2 (0.080) | 0 / 0 | 0.099 / 0.698 | 51.6 |
| Era 1 closed-loop NN | alpha=1 G1 (infeasible*) | 100 | 0.000→0.000 | 100 / 0 (0.000) | 0 / 0 | 1.742 / 1.814 | 115.5 |
| Era 1 closed-loop NN | alpha=1 G2 | 100 | 0.000→1.000 | 100 / 100 (1.000) | 0 / 0 | 0.446 / 0.470 | 115.1 |
| Era 1 closed-loop NN (matched ±1.0 Pm rail) | main (1,000) | 1000 | 0.622→0.943 | 378 / 321 (0.849) | 0 / 0 | 0.163 / 1.000 | 51.9 |
| Era 1 closed-loop NN (matched ±1.0 Pm rail) | gen runback | 364 | 0.456→0.909 | 198 / 165 (0.833) | 0 / 0 | 0.239 / 1.000 | 51.5 |
| Era 1 closed-loop NN (matched ±1.0 Pm rail) | load | 299 | 0.482→0.997 | 155 / 154 (0.994) | 0 / 0 | 0.236 / 0.590 | 52.7 |
| Era 1 closed-loop NN (matched ±1.0 Pm rail) | line | 337 | 0.926→0.932 | 25 / 2 (0.080) | 0 / 0 | 0.099 / 0.685 | 51.6 |
| Era 1 closed-loop NN (matched ±1.0 Pm rail) | alpha=1 G1 (infeasible*) | 100 | 0.000→0.000 | 100 / 0 (0.000) | 0 / 0 | 1.000 / 1.000 | 115.5 |
| Era 1 closed-loop NN (matched ±1.0 Pm rail) | alpha=1 G2 | 100 | 0.000→1.000 | 100 / 100 (1.000) | 0 / 0 | 0.446 / 0.470 | 115.1 |
| Era 1 closed-loop NN (true meas) | main (1,000) | 1000 | 0.622→0.900 | 378 / 278 (0.735) | 0 / 0 | 0.186 / 1.082 | 51.9 |
| Era 1 closed-loop NN (true meas) | gen runback | 364 | 0.456→0.805 | 198 / 127 (0.641) | 0 / 0 | 0.250 / 1.082 | 51.5 |
| Era 1 closed-loop NN (true meas) | load | 299 | 0.482→0.980 | 155 / 149 (0.961) | 0 / 0 | 0.276 / 0.576 | 52.7 |
| Era 1 closed-loop NN (true meas) | line | 337 | 0.926→0.932 | 25 / 2 (0.080) | 0 / 0 | 0.085 / 0.585 | 51.6 |
| Era 1 closed-loop NN (true meas) | alpha=1 G1 (infeasible*) | 100 | 0.000→0.000 | 100 / 0 (0.000) | 0 / 0 | 1.739 / 1.816 | 115.5 |
| Era 1 closed-loop NN (true meas) | alpha=1 G2 | 100 | 0.000→0.500 | 100 / 50 (0.500) | 0 / 0 | 0.498 / 0.550 | 115.1 |
| Era 1 single-decision NN | main (1,000) | 1000 | 0.622→0.889 | 378 / 269 (0.712) | 0 / 2 | 0.099 / 1.172 | 1.0 |
| Era 1 single-decision NN | gen runback | 364 | 0.456→0.802 | 198 / 126 (0.636) | 0 / 0 | 0.161 / 1.172 | 1.0 |
| Era 1 single-decision NN | load | 299 | 0.482→0.960 | 155 / 143 (0.923) | 0 / 0 | 0.191 / 0.714 | 1.0 |
| Era 1 single-decision NN | line | 337 | 0.926→0.920 | 25 / 0 (0.000) | 0 / 2 | 0.014 / 0.653 | 1.0 |
| Era 1 single-decision NN | alpha=1 G1 (infeasible*) | 100 | 0.000→0.000 | 100 / 0 (0.000) | 0 / 0 | 2.001 / 2.028 | 1.0 |
| Era 1 single-decision NN | alpha=1 G2 | 100 | 0.000→0.000 | 100 / 0 (0.000) | 0 / 0 | 0.287 / 0.299 | 1.0 |
