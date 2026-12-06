I'll check which genuine clears the new rule would block, since that is the likely source of the 49 FPs.

Part 3 worked on FNs (258 → 64) but traded them for FPs (2 → 49). Replaying the genuine clear of every episode through the new rule on the raw signals points to one cause, and most of the remaining 64 FNs look structural.

## The 49 FPs: probably a stuck latch after two blocked genuine clears

The new rule would block two genuine clears. Both are short sp = 4 faults whose offset was never compensated, so the clear brings pH back to about setpoint instead of overshooting:

| Episode | Clear row | err after | Lagged base burst | Result |
|---|---|---|---|---|
| 876–877 | 879 (e+2) | +0.08 | 0.117 | Blocked: burst ≥ 0.10 and err < 3.0 |
| 926–934 | 933 | -0.02 | 0.201 | Blocked: same reason |

Every other episode end passes the rule. I expect 879 to stay latched until the next qualifying clear step. Rows 880–925 are 46 rows, and that plus the original 2 FPs gives 48, within one of your 49. That match is only a hypothesis, because I can't see your per-row predictions. I'd also expect rows 935–1057 to show up as FPs if 933 stayed blocked, and your count doesn't include them. Step 0 should explain that.

## The 64 FNs: mostly structural

- **About 34 are one-row onset delays.** Many episodes start with a small first step (dP of -0.4 to -1.2) and the big drop on the next row, so the latch can only set at s+1.
- **About 9 are same-row clears.** The model clears on the jump row, but the label stays true for one more row (episodes ending 589, 705, 1791, 3421, 4149, 4721, 5978, 7160 and 9979).
- **That leaves about 20 recoverable rows.** Raw-signal replay of mid-fault positive jumps shows nearly all are now blocked by `recovery_ok` or the burst check. The few left are 7908's onset (blocked by `net_pwm < 0` at row 7908) and short runs after blocked clears.

So FN is near its floor, and further effort should go into FP.

## Plan

**Step 0: confirm (diagnostic only).** Print the FP and FN runs as `(start, end, length)`, and for each FP run the last row where truth was true, plus the blocked-candidate row with `z_ph_step`, `ph_err`, and the max `net_pwm` over `t-2..t`. Expected: one FP run at roughly 880–925 plus a couple of short ones.

**Fix 1: raise `PH_HEAVY_BASE` from 0.10 to 0.15.** This frees the 876–877 clear (burst 0.117), and every premature rebound I checked has a lagged burst ≥ 0.15 (2793, 1518, 3384, 2283, 4011, 7917). It is a one-constant change.

**Fix 2 (only if 926–934 is still a stuck tail): second-chance release.** After a blocked clear, watch the next 2 rows. Release the latch if `err ≥ 0.2` and `net_pwm ≤ 0.02`, meaning pH keeps rising above setpoint with the dosing already off. A real clear does this (row 934 shows err +0.8 at n = -0.02). Most mid-fault rebounds still have `net_pwm` ≥ 0.13 on the next row (1519, 2284, 578, 692). It can't be validated by hand, so test it on the data and drop it if it brings back mid-fault FNs.

**Not recommended:**
- An age-based latch timeout. Premature rebounds happen 7–9 rows after onset, the same delay as the 926 clear, and compensated faults look normal, so a timeout would cut real episodes short.
- Lowering `PH_STEP_FLOOR` to catch first-row onsets. The first-row steps are too small to separate from normal ripple.

**Expected result:** FP back to about 3–10, FN roughly 64–70 (the same ~64 plus a few more if Fix 2 over-clears), with therm and heater untouched. If you share the FP and FN run lists from Step 0, I can confirm the diagnosis before any code changes.
