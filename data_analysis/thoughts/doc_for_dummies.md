## How the detector learns — explained simply

---

### The big idea: "what should normal look like?"

Imagine you're a doctor who has only ever seen healthy patients. You've measured thousands of heartbeats, temperatures, and blood pressures — all normal. Now a new patient walks in. You don't compare them to sick people (you've never seen one). You compare them to your mental model of *healthy*. If something looks very different, you raise an alarm.

That's exactly what this detector does. It trains on data from a tank running perfectly, then raises alarms when new data stops looking like that.

---

### Step 1 — Read the signals (like choosing what to measure)

The tank produces a stream of numbers every few seconds:
- 🌡️ **temperature** — is the water the right temperature?
- ⚡ **heater duty** — how hard is the heater working (0 = off, 1 = full power)?
- 🔋 **energy delivered** — how much heat actually arrived at the water?
- 🧪 **pH** — is the water the right acidity?
- 💧 **base/acid pump duty** — how much chemical is being added?

We don't use these raw. We transform them into *change* signals, because sudden unexpected changes are what faults look like:

- `d_temp = temp[now] − temp[1 second ago]`
- `d_pH  = pH[now]  − pH[1 second ago]`
- `efficiency = energy ÷ (duty × samples)` — energy bang per duty buck

---

### Step 2 — Build a "predictor" for each signal (the ARX model)

For each signal, we write a simple equation that tries to predict it from its own recent history. For temperature change:

> **"The temperature change right now is probably a mix of the last two temperature changes plus the last two heater duty changes."**

Mathematically:
$$\widehat{dT}[t] = c + a_1 \cdot dT[t-1] + a_2 \cdot dT[t-2] + b_1 \cdot du[t-1] + b_2 \cdot du[t-2]$$

The letters $c, a_1, a_2, b_1, b_2$ are **weights** — numbers we don't know yet. We have one of these equations for each channel (temperature, efficiency, pH).

> [!NOTE]
> This is called an **ARX model** (Auto-Regressive with eXogenous inputs). "Auto-regressive" just means "predicts itself from its own past." "Exogenous" means "also uses an outside input (the duty)."

---

### Step 3 — Learn the weights by nudging (NLMS training)

We show the model the first **70 % of the fault-free data** — row by row — and ask it to guess each value. Each time it guesses wrong, we give it a tiny nudge:

1. **Guess** the value using current weights.
2. **Measure the error** (guess − truth).
3. **Nudge each weight** slightly in the direction that would have made the guess better.
4. Repeat for every row, then do the whole dataset again, **200 times maximum**.

Each repeat ("pass"), the nudge size shrinks by 10 %, so the weights settle down and stop bouncing. This is like adjusting a recipe — if the dish is too salty, add less salt next time, but make smaller and smaller adjustments until it tastes right.

After training, the weights are **frozen forever**. The detector never changes them again.

---

### Step 4 — Calibrate the ruler (what does "normal error" look like?)

The last **30 % of fault-free data** (data the weights never saw) is used to understand how big the prediction errors normally are, even when nothing is wrong.

For each channel we compute:
- **Centre** = the middle (median) of normal errors
- **Spread** (sigma, σ) = how wide the errors typically are (using a robust measure called MAD)

This gives us a ruler. A "z-score" is just: *how many ruler-widths away from centre is this error?*

$$z = \frac{\text{error} - \text{centre}}{\sigma}$$

A z-score of 1 means "within normal range." A z-score of 50 means "something very unusual happened."

---

### Step 5 — Set the alarm thresholds

Still using that last 30 % of fault-free data, we ask: *what's the biggest z-score we ever see when nothing is wrong?* We pick a threshold just above the 99.9th percentile. If a future z-score exceeds that threshold, it's an alarm.

Each fault has its own threshold logic:

| Fault | Signal watched | Alarm logic |
|---|---|---|
| **Heater power loss** | efficiency z-score | Goes negative and stays there for ≥ 2 of the last 6 rows |
| **Thermistor bias** | temperature change z-score | Sudden huge negative spike latches ON; huge positive spike latches OFF |
| **pH probe bias** | pH-change z-score | Same latch, but only triggers when base-pump is running (not acid), and only clears when pH has returned to setpoint |

---

### The whole pipeline in one picture

```
Fault-free data (100% rows)
│
├─ First 70%  ──► TRAIN weights by nudging    ──► frozen weights
│
└─ Last 30%   ──► CALIBRATE centre & sigma   ──► frozen ruler
                  SET alarm thresholds        ──► frozen thresholds

New live data ──► predict with frozen weights
              ──► compute z-scores with frozen ruler
              ──► run alarm state machines with frozen thresholds
              ──► output fault names (or empty list = all good)
```

> [!IMPORTANT]
> After `learn()` finishes, **nothing changes**. The detector is a fixed calculator. It has no memory of past live readings — you feed it rows, it scores them, done.

---

### Why this works (and when it doesn't)

**Works well because:** real faults make physically large z-scores (a heater losing power cuts efficiency in half; a pH probe glitch drops pH by 1–4 units instantly).

**Struggles when:**
- The fault starts at the very first row (no history to compare to).
- Normal operation already looks unusual in the test data (e.g. acid dosing makes pH drop fast — same shape as a pH fault, so we added the `net_pwm` gate to tell them apart).
- The fault is very slow and gradual — z-scores stay small even though something is wrong.