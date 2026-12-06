Ran diagnose missed ph_offset_bias episodes
Ran classify remaining heater FP and FN

### Diagnosis of the New Metrics

Comparing against the baseline (`false_lines.txt`):

| Fault | Before (FP / FN) | After Adj 1+2 (FP / FN) | Precision | Recall | Net change |
|---|---|---|---:|---:|---|
| `therm_voltage_bias` | 0 / 18 | **0 / 18** | 1.000 | 0.990 | Unchanged |
| `heater_power_loss` | 485 / 26 | **89 / 37** | **0.946** (↑ from 0.763) | **0.977** (↓ from 0.984) | −396 FPs, +11 FNs |
| `ph_offset_bias` | 783 / 257 | **2 / 918** | **0.997** (↑ from 0.640) | **0.442** (↓ from 0.844) | −781 FPs, +661 FNs |

Inspecting `variable_setpoints_large.csv` against these predictions shows **exactly** why the imbalance happened:

1. **`ph_offset_bias` (+661 FNs): `acid_rebound` is too strict and killed 12 entire episodes (`637` / `918` FNs)**
   - With `PH_OVERSHOOT_TOL = 0.05` and `PH_ACID_LAG_GATE = 0.003`, normal tiny ripples above setpoint (`pH = 3.10` vs `sp = 3.0` or `pH = 5.20` vs `sp = 5.0` with normal acid `net_pwm = -0.004` to `-0.010`) just before a fault onset caused `ph_onset_ok = False` on **12 real episodes** (`552..589`, `4209..4228`, `4671..4721`, `5174..5378`, `5460..5499`, `6220..6230`, `6302..6339`, `7156..7160`, `7520..7557`, `8034..8165`, `9591..9596`, `9927..9979`).
   - There is a clean gap between the false `sp = 6.0` limit-cycle plunges and those 12 real faults:
     - **False `sp = 6.0` plunges:** `pH` barely crosses setpoint (`ph_err_raw ≈ -0.04` to `-0.58`) with small base response (`net_pwm[t] <= 0.012`).
     - **Missed 12 real onsets:** `pH` plunges deeply (`ph_err_raw` from `-0.87` to `-3.82`) with an immediate large base surge (`net_pwm[t]` from `+0.018` to `+0.087`, `z_ph_step` from `-26` to `-76`).
   - The remaining `~281` FNs are mostly mid-fault premature unlatchings at `sp = 3.0, 4.0` (e.g., `691–705`, `1869–2035`, `2283–2333`, `2793–2812`, `3384–3421`, `4014–4149`).

2. **`heater_power_loss` (`89` FPs, `37` FNs): `h_recent` re-latch bug explains 100% of remaining FPs**
   - **89 / 89** remaining FPs occur within 9 rows after an actual `heater_power_loss` ends (`0` non-tail FPs anywhere else in the 10,000 rows!).
   - Root cause in [alarms](file:///Users/beriaru/Documents/ENGF0001-2026-Group2/data_analysis/source/model_multi.py#L469-L478): when `h_on` turns `False` via `h_consec_low >= WINDOW_OFF_CONSEC`, `h_recent` is **not cleared**. The old fault scores (`>= tau_high`) still sitting in `h_recent` immediately satisfy `>= WINDOW_ON` on the next row and falsely re-latch `h_on = True` even on `h_score = 0.0`.
   - Of the **37 FNs**: `28` are 1-row `WINDOW_ON = 2` onset delays, `8` are rows `7744–7750` (`u = 0.027–0.035 < MIN_DUTY = 0.05` holding `h_on = False`), and `1` (`2331`) is a low-`u` wake-up delay.

---

### Recommended Further Adjustments (Priority Order)

| Priority | Fault | Proposed Change | Expected Effect | Difficulty / Risk |
|---:|---|---|---|---|
| **1** | `ph_offset_bias` | **Scope `acid_rebound` to shallow crosses only** ([row_scores](file:///Users/beriaru/Documents/ENGF0001-2026-Group2/data_analysis/source/model_multi.py#L431-L453)): only block onset as an acid rebound when `ph_err_raw > -0.7` (or `net_pwm_raw < 0.015`) — or raise `PH_OVERSHOOT_TOL ≈ 0.35` / `PH_ACID_LAG_GATE ≈ 0.012`. | Recovers the **12 missed episodes (~637 FNs)**, lifting pH recall back above **~80%** while preserving `FP ≈ 2`. | **Very Low** (1–2 lines), **low FP risk** (all `sp = 6.0` false plunges stay above `-0.6` error and below `0.012` net duty). |
| **2** | `heater_power_loss` | **Clear `h_recent` when `h_on` turns OFF** ([alarms](file:///Users/beriaru/Documents/ENGF0001-2026-Group2/data_analysis/source/model_multi.py#L477-L478)): add `h_recent.clear()` inside `elif h_on and h_consec_low >= WINDOW_OFF_CONSEC:` (same for `t_recent.clear()` at line 501). | Eliminates the re-latch bug driving most of the **89 trailing FPs** (and tightens post-fault tail to `<= 2` rows). | **Trivial** (1 line), **zero recall loss**. |
| **3** | `ph_offset_bias` | **Guard against mid-fault premature clear (`~270` FNs at `sp = 3, 4`)**: pair the step latch with a **persistent `base_pwm` / dosing score** (mirroring `effort_enabled` for `therm_voltage_bias`) OR prevent clearing while `base_pwm` remains heavily elevated (`> PH_ACTIVE_BASE`) unless a large positive pH jump occurs (`ph_err_raw` overshoots far above setpoint / acid engages). | Targets the remaining **~270 FNs** in episodes `691–705`, `1869–2035`, `2283–2333`, `4014–4149` (pushing pH recall toward **> 95%**). | **Medium** (~15 lines); must be tested carefully so slow PI integral windup decay right after real fault clearing doesn't cause trailing FPs. |
| **4** | `heater_power_loss` | **Tune `MIN_DUTY` / `WINDOW_ON`**: now that `0` spurious low-duty FPs remain, test lowering `MIN_DUTY` (`0.05 → 0.025`) with `duty_scale` and/or `WINDOW_ON = 1` (single-row high `h_score` onset, keeping `WINDOW_OFF_CONSEC = 2`). | Recovers up to **36 of the 37 remaining heater FNs** (`7744–7750` + the `28` 1-row onset delays), lifting heater recall to **~99.5%**. | **Low** (2 constant tweaks); test whether single normal rows at `u in [0.025, 0.05)` introduce any FPs. |

### Suggested Next Step
Implement **Priority 1** + **Priority 2** (3 lines total) first — they fix the biggest regression (`+637` pH TPs) and the cleanest remaining bug (`h_recent.clear()`) with almost zero risk — then re-run `metrics_false_lines.py` before designing **Priority 3** and testing **Priority 4**.
