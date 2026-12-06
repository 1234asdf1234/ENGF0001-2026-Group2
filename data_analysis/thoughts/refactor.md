I'll start by reading the file-reading skill, then the code.

I read the whole file (796 lines). About 40% of it is comments and docstrings, and the logic itself has several structural problems. Here is what I found and how I'd fix it.

## What makes it long

1. **Feature building is duplicated.** `learn()` and `_Model.scaled()` both read the columns, compute diffs, `t_err` and the scaled series.
2. **`row_scores()` (~100 lines) mixes four jobs:** heater scoring, thermistor step scoring, effort scoring, and the pH onset gate. The pH gate is alarm logic, not scoring.
3. **`alarms()` (~130 lines) holds three state machines in one loop.** Heater hysteresis and thermistor-effort hysteresis are the same algorithm copy-pasted. The pH clear logic is deeply nested.
4. **Scores travel as an unnamed 7-tuple,** unpacked with `_, _, _, z, _, _, _` in several places.
5. **Four near-identical `_inputs_*` functions plus `FIRST_ROW_*` constants** encode what are really just lag specifications. Their signatures are inconsistent: `residuals(y, u)` is sometimes passed a tuple for `u`.
6. **Quantile and threshold code is repeated four times** in `learn()`, and the `detector.params` dict is ~30 lines of manual listing.
7. **About 45 module-level constants,** most of them belonging to one fault, with no grouping.
8. **There is a circular dependency.** `row_scores` uses `tau_low`, which isn't set until after calibration, so effort scores have to be recomputed.

## Target structure

| File | Contents | Lines |
|---|---|---|
| `model.py` (main) | `learn()`, `detect()`, detector wiring | ~80 |
| `config.py` | Frozen dataclasses of constants, grouped per fault | ~45 |
| `signals.py` | `build_signals(df, stats)`: diff, z-scoring, efficiency, net PWM | ~50 |
| `arx.py` | Generic `ARXChannel`: fit (NLMS), residuals, median/MAD calibration | ~60 |
| `alarms.py` | `WindowHysteresis`, `StepLatch`, `PhLatch` | ~100 |
| `stats_utils.py` | `quantile`, `mean_std`, `robust_sigma` | ~20 |

The public interface stays identical: `learn`, `detect`, `detector.scores`, `detector.alarms` and `detector.params`.

## Specific refactors

1. **Declarative ARX channels.** Replace the four `_inputs_*` functions with a spec such as `ARXChannel(target, y_lags=(1,2), exog={"du": (1,2)})`. A single feature builder uses it, and `first_row` is derived from the max lag instead of being hard-coded. The training row collection in `learn()` and `residuals()` then share that builder.
2. **One `Signals` object.** `build_signals(df, stats)` returns a named structure (or namedtuple) used by both `learn` and `detect`. In training, `stats=None` means compute and freeze the stats.
3. **Named `RowScore` record** instead of the 7-tuple. Raw values such as `ph_err` and `net_pwm` come from `Signals`, not from the score.
4. **Reusable alarm classes with `update(row) -> bool`:**
   - `WindowHysteresis` serves both heater and thermistor-effort, since they are the same 2-of-6 on, 2-consecutive off logic.
   - `StepLatch` handles thermistor onset/clear.
   - `PhLatch` owns its own 2-row history and takes over the onset gate (`ph_onset_ok`) from `row_scores`. The clear logic becomes a helper that returns `"none"`, `"candidate"` or `"immediate"`, and the nested if/else chain collapses into a small decision table.
   - `alarms()` then reduces to one comprehension over `(fault_name, detector)` pairs.
5. **One threshold helper:** `thr = max(mult * quantile(abs(z), q), floor)`. It replaces the four copies for tau_high, therm_step, ph_step and ph_clear.
6. **Grouped config.** `HeaterCfg`, `ThermCfg`, `PhCfg` and `TrainCfg` dataclasses replace ~45 globals. `detector.params` is generated with `asdict` instead of a manual dict.
7. **Break the `tau_low` circularity.** Make calibration an explicit two-stage process (score heater first, freeze tau, then score effort), or compute the heater score without needing tau.
8. **Trim comments.** The long tutorial-style explanations (NLMS derivation, MAD/1.4826, NaN trick) move to a short README. Code keeps one-line comments only.
9. **Remove dead code.** `FIRST_ROW_*`, unused arguments, the redundant `net_pwm_raw` copy, and the raw `duty`/`ph` pass-through entries in the scaled dict.

## Safety net (before any refactor)

1. Run the current code on `nofaults.csv` and `three_faults.csv` and save a golden copy of the per-row alarm output, the learned weights and all thresholds.
2. After each refactor step, assert the output matches exactly (a bit-for-bit match is realistic since the maths won't change).
3. Do the work in stages, running the golden check after each: signals, then ARX channel, then alarm classes, then config, then main.

## Optional second pass

After parity is locked in, you could prune the pH clear rules (13 constants). That would change behavior, so it should be judged by detection metrics rather than by exact match. I'd leave this out unless you want it.

## One decision for you

The docstring says the code uses only `+ - * / sqrt median` with no matrices, and it has no numpy dependency. Is that a hard constraint (embedded or sandbox target), or just a design choice? If it's a choice, numpy would shorten `signals.py` and `arx.py` further. I'd keep NLMS either way so results stay identical. For now I've assumed pure Python is a hard constraint and kept it.
