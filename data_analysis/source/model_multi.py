"""
ARX anomaly detector for heater_power_loss, therm_voltage_bias, and ph_offset_bias.

Public interface
----------------
learn(df) -> detector       detector(df) -> list[str]
detect(df) -> list[str]    (uses the detector from the most recent learn() call)

`df` is a pandas DataFrame of telemetry rows in time order, one row per
message, with the same flattened column names as the CSV:
    temperature_C.mean, actuators_avg.heater_pwm, heater_energy_Wh,
    window.samples, setpoints.temperature_C (optional),
    pH.mean, actuators_avg.acid_pwm, actuators_avg.base_pwm,
    setpoints.pH (optional)

The detector returns a list of fault names active at the LAST row of df.
An empty list means no faults are currently detected. It is stateless: it
replays the rows you give it, so pass the most recent ~15 rows or more
(more history = a more stable answer; therm_voltage_bias and ph_offset_bias
step-latching works best when the onset step is within the supplied history).

Maths: only +, -, *, /, sqrt, median.  No matrices.  Nothing here learns
after learn() returns: weights, centres, spreads and thresholds are frozen.

Four ARX/baseline channels:

  Temperature channel   dT[t] ~ c + a1*dT[t-1] + a2*dT[t-2] + b1*du[t-1] + b2*du[t-2]
                        where dT[t] = T[t] - T[t-1], du[t] = u[t] - u[t-1]
  Efficiency channel    E[t] ~ c
                        where E = heater_energy_Wh / (duty * samples)
                        (energy delivered per unit of commanded duty)
  Effort channel        u[t] ~ c + b0*T[t] + b1*dT[t] + b2*(T_sp[t] - T[t])
                        (enabled when training temperature spans >= 0.5 deg C)
  pH channel            dP[t] ~ c + a1*dP[t-1] + a2*dP[t-2] + b0*n[t] + b1*n[t-1] + b2*n[t-2]
                        where dP[t] = pH[t] - pH[t-1], n[t] = base_pwm[t] - acid_pwm[t]

Heater power loss means: less heating than commanded, so efficiency drops
(residual goes NEGATIVE).  Thermistor voltage bias means: measured temperature
steps sharply down at onset (negative dT ARX step) and remains latched until a
compensating positive clearing step (with effort fallback for short slices).
pH offset bias means: measured pH steps sharply down at onset (negative dP ARX
step) and remains latched until a compensating positive clearing step.
"""

import math
from statistics import median

# --- column names -----------------------------------------------------------
COL_TEMP = "temperature_C.mean"
COL_DUTY = "actuators_avg.heater_pwm"
COL_ENERGY = "heater_energy_Wh"
COL_SAMPLES = "window.samples"
COL_TEMP_SP = "setpoints.temperature_C"
COL_PH = "pH.mean"
COL_ACID_PWM = "actuators_avg.acid_pwm"
COL_BASE_PWM = "actuators_avg.base_pwm"
COL_PH_SP = "setpoints.pH"

# --- training constants (fixed by design, not learned) -----------------------
NUDGE0 = 0.5            # starting nudge size (mu), between 0 and 1
NUDGE_DECAY = 0.9       # nudge shrinks by this factor after each pass
MAX_PASSES = 200        # safety limit on passes over the data
STOP_CHANGE = 1e-3      # stop when no single nudge moves a weight by more than this
WEIGHT_DECAY = 1e-3     # mild L2 shrinkage so unexcited inputs stay near zero
TRAIN_FRACTION = 0.7    # first 70% fits weights, last 30% calibrates the ruler
MIN_DUTY = 0.01         # below this, energy-per-duty is meaningless
MIN_SCALE_DT = 0.01     # floor on dT scale (deg C) to avoid noise-floor blowup
MIN_SCALE_DU = 0.01     # floor on du scale (duty) to avoid noise-floor blowup
MIN_SCALE_EFF = 1e-5    # floor on efficiency scale
MIN_SCALE_TEMP = 0.5    # floor on T / T_err scale (deg C)
MIN_SCALE_DUTY = 0.05   # floor on duty scale
MIN_SCALE_DPH = 0.02    # floor on d_pH scale (pH units)
MIN_SCALE_NPWM = 0.002  # floor on net_pwm scale (duty)
MIN_TEMP_RANGE_FOR_EFFORT = 0.5  # min T span in training to fit effort ARX

# --- alarm constants ---------------------------------------------------------
TAU_QUANTILE = 0.999    # tau_high sits above this share of fault-free scores
TAU_FLOOR = 3.0         # ...but never below this (few rows cannot resolve 99.9%)
LOW_FRACTION = 0.8      # tau_low = 0.8 * tau_high
WINDOW_N = 6            # look at the last N valid scores for turning ON
WINDOW_ON = 2           # alarm ON  if >= 2 of the last N are >= tau_high
WINDOW_OFF_CONSEC = 2   # alarm OFF after 2 consecutive valid scores <= tau_low
THERM_STEP_MULT = 5.0   # step threshold >= 5x max normal |z_dT| on calibration
THERM_STEP_FLOOR = 15.0 # ...and never below 15 normal dT sigmas
PH_STEP_MULT = 2.5      # step threshold >= 2.5x 99.5th-pctile normal |z_dP|
PH_STEP_FLOOR = 12.0    # ...and never below 12 normal dP sigmas
PH_CLEAR_MULT = 2.5     # clear threshold multiplier (applied to same q_ph_step)
PH_CLEAR_FLOOR = 20.0   # ...and never below 20 normal dP sigmas
PH_ONSET_GATE = 0.0     # onset only when net_pwm (base-acid duty) >= this value
PH_CLEAR_PH_GUARD = 0.0   # unlatch only when pH >= setpoint + this (i.e. pH not still depressed)

NAN = float("nan")

# --- fault names -------------------------------------------------------------
HEATER_POWER_LOSS = "heater_power_loss"
THERM_VOLTAGE_BIAS = "therm_voltage_bias"
PH_OFFSET_BIAS = "ph_offset_bias"


def _is_nan(v):
    return v != v


# =============================================================================
# Reading the data frame
# =============================================================================
def _read_series(df):
    """Return lists: temp, duty, eff, temp_sp, ph, net_pwm (nan = unusable)."""
    temp = [float(v) for v in df[COL_TEMP]]
    duty = [float(v) for v in df[COL_DUTY]]
    energy = [float(v) for v in df[COL_ENERGY]]
    if COL_SAMPLES in df.columns:
        samples = [float(v) for v in df[COL_SAMPLES]]
    else:
        samples = [1.0] * len(temp)
    if COL_TEMP_SP in df.columns:
        temp_sp = [float(v) for v in df[COL_TEMP_SP]]
    else:
        temp_sp = [NAN] * len(temp)

    eff = []
    for e, u, k in zip(energy, duty, samples):
        ok = not (_is_nan(e) or _is_nan(u) or _is_nan(k)) and u >= MIN_DUTY and k > 0
        eff.append(e / (u * k) if ok else NAN)

    ph = [float(v) for v in df[COL_PH]] if COL_PH in df.columns else [NAN] * len(temp)
    if COL_ACID_PWM in df.columns and COL_BASE_PWM in df.columns:
        net_pwm = [
            float(b) - float(a)
            for a, b in zip(df[COL_ACID_PWM], df[COL_BASE_PWM])
        ]
    else:
        net_pwm = [NAN] * len(temp)
    if COL_PH_SP in df.columns:
        ph_sp = [float(v) for v in df[COL_PH_SP]]
    else:
        ph_sp = [NAN] * len(temp)

    return temp, duty, eff, temp_sp, ph, net_pwm, ph_sp


def _diff(values):
    """First difference values[t] - values[t-1] (nan at t=0 or if either is nan)."""
    out = [NAN]
    for t in range(1, len(values)):
        a, b = values[t], values[t - 1]
        out.append(NAN if (_is_nan(a) or _is_nan(b)) else (a - b))
    return out


def _mean_std(values, min_std=1e-6):
    good = [v for v in values if not _is_nan(v)]
    mean = sum(good) / len(good)
    var = sum((v - mean) ** 2 for v in good) / len(good)
    return mean, max(math.sqrt(var), min_std)   # floor prevents noise-scale blowup


def _scale(values, mean, std):
    return [(v - mean) / std for v in values]


# =============================================================================
# The channels: which values feed each prediction
# =============================================================================
def _inputs_temperature(y, u, t):
    return [1.0, y[t - 1], y[t - 2], u[t - 1], u[t - 2]]


def _inputs_efficiency(y, u, t):
    # Efficiency (energy per unit duty) is physically independent of duty u.
    return [1.0]


def _inputs_effort(y, exog, t):
    zt, zdt, zt_err = exog
    return [1.0, zt[t], zdt[t], zt_err[t]]


def _inputs_ph(y, u, t):
    # d_pH ARX: two autoregressive lags plus net dosing at t, t-1, t-2.
    return [1.0, y[t - 1], y[t - 2], u[t], u[t - 1], u[t - 2]]


FIRST_ROW_TEMP = 3    # diff(t=1) + 2 lags
FIRST_ROW_EFF = 0     # uses only current row constant baseline
FIRST_ROW_EFFORT = 1  # uses dT[t]
FIRST_ROW_PH = 3      # diff(t=1) + 2 lags (mirrors FIRST_ROW_TEMP)


def _usable(x, target):
    return not _is_nan(target) and all(not _is_nan(v) for v in x)


# =============================================================================
# Training: nudging (NLMS) instead of matrix least squares
# =============================================================================
def _train(rows):
    """
    rows: list of (inputs, target).  Returns the weights.

    Same idea as moving a line of best fit toward a dot that landed off it:
    if the guess was too low, every weight moves in the direction that would
    have raised it, in proportion to its input.  Dividing by the total input
    size stops one big input causing a wild jump.  The nudge size shrinks
    each pass so the weights settle.
    """
    n_weights = len(rows[0][0])
    w = [0.0] * n_weights
    nudge = NUDGE0
    for _ in range(MAX_PASSES):
        biggest = 0.0
        for x, target in rows:
            guess = sum(w[i] * x[i] for i in range(n_weights))
            error = target - guess
            size = sum(v * v for v in x)
            step = nudge * error / (0.001 + size)
            for i in range(n_weights):
                # Do not shrink bias weight w[0]; shrink feature weights gently.
                decay = 0.0 if i == 0 else WEIGHT_DECAY
                move = step * x[i] - decay * w[i]
                w[i] += move
                if abs(move) > biggest:
                    biggest = abs(move)
        nudge *= NUDGE_DECAY
        if biggest < STOP_CHANGE:
            break
    return w


def _guess(w, x):
    return sum(w[i] * x[i] for i in range(len(w)))


# =============================================================================
# The frozen model
# =============================================================================
class _Channel:
    def __init__(self, make_inputs, first_row):
        self.make_inputs = make_inputs
        self.first_row = first_row
        self.weights = None
        self.centre = 0.0      # m: median residual on calibration data
        self.sigma = 1.0       # 1.4826 * MAD of residuals on calibration data

    def residuals(self, y, u, first, last):
        """Residual at each row in [first, last); None where not computable."""
        out = []
        for t in range(first, last):
            if t < self.first_row:
                out.append(None)
                continue
            x = self.make_inputs(y, u, t)
            out.append((y[t] - _guess(self.weights, x)) if _usable(x, y[t]) else None)
        return out


class _Model:
    def __init__(self):
        self.stats = {}          # mean/std of scaled signals from training rows
        self.temp = _Channel(_inputs_temperature, FIRST_ROW_TEMP)
        self.eff = _Channel(_inputs_efficiency, FIRST_ROW_EFF)
        self.effort = _Channel(_inputs_effort, FIRST_ROW_EFFORT)
        self.ph = _Channel(_inputs_ph, FIRST_ROW_PH)
        self.effort_enabled = False
        self.tau_high = None
        self.tau_low = None
        self.tau_therm_step = None
        self.tau_effort_high = None
        self.tau_effort_low = None
        self.tau_ph_step = None
        self.tau_ph_clear = None

    def scaled(self, df):
        temp, duty, eff, temp_sp, ph, net_pwm, ph_sp = _read_series(df)
        dtemp = _diff(temp)
        dduty = _diff(duty)
        dph = _diff(ph)
        t_err = [
            NAN if (_is_nan(sp) or _is_nan(t)) else (sp - t)
            for sp, t in zip(temp_sp, temp)
        ]
        s = self.stats
        out = {
            "zdt": _scale(dtemp, *s["dtemp"]),
            "zdu": _scale(dduty, *s["dduty"]),
            "ze": _scale(eff, *s["eff"]),
            "zdph": _scale(dph, *s["dph"]),
            "znpwm": _scale(net_pwm, *s["npwm"]),
            "ph": ph,
            "ph_sp": ph_sp,
            "net_pwm": net_pwm,
        }
        if self.effort_enabled:
            out["zt"] = _scale(temp, *s["temp"])
            out["zu"] = _scale(duty, *s["duty"])
            out["zt_err"] = _scale(t_err, *s["t_err"])
        return out

    def row_scores(self, df):
        """Per-row (heater_score, therm_step_z, therm_effort_score, ph_step_z, net_pwm_raw, ph_err_raw) tuples."""
        sc = self.scaled(df)
        zdt, zdu, ze = sc["zdt"], sc["zdu"], sc["ze"]
        zdph, znpwm = sc["zdph"], sc["znpwm"]
        ph_raw, ph_sp_raw = sc["ph"], sc["ph_sp"]
        n = len(zdt)
        rt = self.temp.residuals(zdt, zdu, 0, n)
        re = self.eff.residuals(ze, zdu, 0, n)
        rph = self.ph.residuals(zdph, znpwm, 0, n)
        if self.effort_enabled:
            reff = self.effort.residuals(
                sc["zu"], (sc["zt"], zdt, sc["zt_err"]), 0, n
            )
        else:
            reff = [None] * n

        scores = []
        for a, b, c, d, npwm, phr, sphr in zip(rt, re, reff, rph, sc["net_pwm"], ph_raw, ph_sp_raw):
            if b is None:
                h_score = None
            else:
                low_e = max(-(b - self.eff.centre) / self.eff.sigma, 0.0)
                if a is not None and low_e > 1.0:
                    low_t = max(-(a - self.temp.centre) / self.temp.sigma, 0.0)
                    h_score = low_e + 0.1 * low_t
                else:
                    h_score = low_e

            z_step = None if a is None else (a - self.temp.centre) / self.temp.sigma

            if c is None or (h_score is not None and self.tau_low is not None and h_score > self.tau_low):
                e_score = 0.0
            else:
                e_score = max((c - self.effort.centre) / self.effort.sigma, 0.0)

            z_ph_step = None if d is None else (d - self.ph.centre) / self.ph.sigma
            net_pwm_raw = NAN if _is_nan(npwm) else npwm
            # ph_err_raw = pH - setpoint (positive = above sp; negative = still depressed)
            ph_err_raw = NAN if (_is_nan(phr) or _is_nan(sphr)) else (phr - sphr)

            scores.append((h_score, z_step, e_score, z_ph_step, net_pwm_raw, ph_err_raw))
        return scores

    def alarms(self, scores):
        """Per-fault state machines. Returns fault-name lists for each row."""
        h_recent, h_consec_low, h_on = [], 0, False
        t_latch, t_recent, t_consec_low, t_effort_on = False, [], 0, False
        p_latch = False
        out = []

        for h_score, z_step, e_score, z_ph_step, net_pwm_raw, ph_err_raw in scores:
            # --- heater_power_loss (asymmetric hysteresis + idle hold) ---
            if h_score is not None:
                h_recent.append(h_score)
                if len(h_recent) > WINDOW_N:
                    h_recent.pop(0)
                h_consec_low = (h_consec_low + 1) if h_score <= self.tau_low else 0
                if not h_on and sum(1 for v in h_recent if v >= self.tau_high) >= WINDOW_ON:
                    h_on = True
                    h_consec_low = 0
                elif h_on and h_consec_low >= WINDOW_OFF_CONSEC:
                    h_on = False

            # --- therm_voltage_bias (dT step-pair latch + effort fallback) ---
            if z_step is not None:
                if not t_latch and z_step <= -self.tau_therm_step:
                    t_latch = True
                elif t_latch and z_step >= self.tau_therm_step:
                    t_latch = False
                    t_effort_on = False
                    t_consec_low = 0

            if self.effort_enabled and self.tau_effort_high is not None:
                t_recent.append(e_score)
                if len(t_recent) > WINDOW_N:
                    t_recent.pop(0)
                t_consec_low = (t_consec_low + 1) if e_score <= self.tau_effort_low else 0
                if not t_effort_on and sum(1 for v in t_recent if v >= self.tau_effort_high) >= WINDOW_ON:
                    t_effort_on = True
                    t_consec_low = 0
                elif t_effort_on and t_consec_low >= WINDOW_OFF_CONSEC:
                    t_effort_on = False

            # --- ph_offset_bias (dP step-pair latch, gated on base dosing direction) ---
            # Onset gate: net_pwm (base minus acid) must be non-negative at onset,
            # since ph_offset_bias makes the controller add base, not acid.
            # Clear guard: only unlatch when pH has returned near its setpoint
            # (pH - setpoint >= PH_CLEAR_PH_GUARD), so mid-fault rebounds don't
            # prematurely clear the latch.
            if z_ph_step is not None:
                onset_ok = (not _is_nan(net_pwm_raw)) and net_pwm_raw >= PH_ONSET_GATE
                if not p_latch and onset_ok and z_ph_step <= -self.tau_ph_step:
                    p_latch = True
                elif p_latch and z_ph_step >= self.tau_ph_clear:
                    clear_ok = _is_nan(ph_err_raw) or ph_err_raw >= PH_CLEAR_PH_GUARD
                    if clear_ok:
                        p_latch = False

            active = []
            if h_on:
                active.append(HEATER_POWER_LOSS)
            if t_latch or t_effort_on:
                active.append(THERM_VOLTAGE_BIAS)
            if p_latch:
                active.append(PH_OFFSET_BIAS)
            out.append(active)
        return out


# =============================================================================
# learn / detect
# =============================================================================
_default_detector = None


def learn(df):
    """Learn from FAULT-FREE telemetry. Returns detector(df) -> list[str]."""
    global _default_detector

    temp, duty, eff, temp_sp, ph, net_pwm, ph_sp = _read_series(df)
    dtemp = _diff(temp)
    dduty = _diff(duty)
    dph = _diff(ph)
    t_err = [
        NAN if (_is_nan(sp) or _is_nan(t)) else (sp - t)
        for sp, t in zip(temp_sp, temp)
    ]
    n = len(temp)
    split = int(n * TRAIN_FRACTION)
    if split < 50 or n - split < 20:
        raise ValueError("need more fault-free rows (about 100 or more)")

    model = _Model()
    good_t = [v for v in temp[:split] if not _is_nan(v)]
    good_sp = [v for v in temp_sp[:split] if not _is_nan(v)]
    model.effort_enabled = (
        len(good_sp) >= split // 2
        and len(good_t) >= 2
        and (max(good_t) - min(good_t)) >= MIN_TEMP_RANGE_FOR_EFFORT
    )

    # 1. Freeze the input scaling (from the training part only)
    model.stats = {
        "dtemp": _mean_std(dtemp[:split], MIN_SCALE_DT),
        "dduty": _mean_std(dduty[:split], MIN_SCALE_DU),
        "eff": _mean_std(eff[:split], MIN_SCALE_EFF),
        "dph": _mean_std(dph[:split], MIN_SCALE_DPH),
        "npwm": _mean_std(net_pwm[:split], MIN_SCALE_NPWM),
    }
    if model.effort_enabled:
        model.stats["temp"] = _mean_std(temp[:split], MIN_SCALE_TEMP)
        model.stats["duty"] = _mean_std(duty[:split], MIN_SCALE_DUTY)
        model.stats["t_err"] = _mean_std(t_err[:split], MIN_SCALE_TEMP)

    sc = model.scaled(df)
    zdt, zdu, ze = sc["zdt"], sc["zdu"], sc["ze"]
    zdph, znpwm = sc["zdph"], sc["znpwm"]

    # 2. Train each channel's weights on the first 70% by nudging
    train_specs = [
        (model.temp, zdt, zdu),
        (model.eff, ze, zdu),
        (model.ph, zdph, znpwm),
    ]
    if model.effort_enabled:
        train_specs.append((model.effort, sc["zu"], (sc["zt"], zdt, sc["zt_err"])))

    for channel, y, exog in train_specs:
        rows = []
        for t in range(channel.first_row, split):
            x = channel.make_inputs(y, exog, t)
            if _usable(x, y[t]):
                rows.append((x, y[t]))
        channel.weights = _train(rows)

    # 3. Calibrate the ruler on the last 30% (rows the weights never saw)
    for channel, y, exog in train_specs:
        r = [v for v in channel.residuals(y, exog, split, n) if v is not None]
        channel.centre = median(r)
        mad = median([abs(v - channel.centre) for v in r])
        channel.sigma = max(1.4826 * mad, 1e-6)

    # 4. Choose thresholds from the fault-free scores of the same 30%
    cal_scores = model.row_scores(df)[split:]
    h_scores = sorted(h for h, _, _, _, _, _ in cal_scores if h is not None)
    index = min(len(h_scores) - 1, int(TAU_QUANTILE * len(h_scores)))
    model.tau_high = max(h_scores[index], TAU_FLOOR)
    model.tau_low = LOW_FRACTION * model.tau_high

    step_mags = sorted(abs(z) for _, z, _, _, _, _ in cal_scores if z is not None)
    q_step = step_mags[min(len(step_mags) - 1, int(0.995 * len(step_mags)))] if step_mags else 0.0
    model.tau_therm_step = max(THERM_STEP_MULT * q_step, THERM_STEP_FLOOR)

    ph_step_mags = sorted(abs(z) for _, _, _, z, _, _ in cal_scores if z is not None)
    q_ph = ph_step_mags[min(len(ph_step_mags) - 1, int(0.995 * len(ph_step_mags)))] if ph_step_mags else 0.0
    model.tau_ph_step = max(PH_STEP_MULT * q_ph, PH_STEP_FLOOR)
    model.tau_ph_clear = max(PH_CLEAR_MULT * q_ph, PH_CLEAR_FLOOR)

    if model.effort_enabled:
        # Re-evaluate effort scores now that tau_low is frozen
        cal_effort = sorted(e for _, _, e, _, _, _ in model.row_scores(df)[split:])
        e_idx = min(len(cal_effort) - 1, int(TAU_QUANTILE * len(cal_effort)))
        model.tau_effort_high = max(cal_effort[e_idx], TAU_FLOOR)
        model.tau_effort_low = LOW_FRACTION * model.tau_effort_high

    # Everything is now frozen. The function below never changes the model.
    def detector(frame):
        if len(frame) == 0:
            return []
        return model.alarms(model.row_scores(frame))[-1]

    # Extras for evaluation: per-row views of the same frozen model
    detector.scores = model.row_scores
    detector.alarms = lambda frame: model.alarms(model.row_scores(frame))
    detector.params = {
        "temperature_weights [c, a1, a2, b1, b2]": model.temp.weights,
        "efficiency_weights  [c]": model.eff.weights,
        "ph_weights [c, a1, a2, b0, b1, b2]": model.ph.weights,
        "temperature centre, sigma": (model.temp.centre, model.temp.sigma),
        "efficiency centre, sigma": (model.eff.centre, model.eff.sigma),
        "ph centre, sigma": (model.ph.centre, model.ph.sigma),
        "tau_high, tau_low": (model.tau_high, model.tau_low),
        "tau_therm_step": model.tau_therm_step,
        "tau_ph_step, tau_ph_clear": (model.tau_ph_step, model.tau_ph_clear),
        "effort_enabled": model.effort_enabled,
    }
    if model.effort_enabled:
        detector.params.update({
            "effort_weights [c, b0, b1, b2]": model.effort.weights,
            "effort centre, sigma": (model.effort.centre, model.effort.sigma),
            "tau_effort_high, tau_effort_low": (
                model.tau_effort_high, model.tau_effort_low
            ),
        })

    _default_detector = detector
    return detector


def detect(df) -> list[str]:
    """Use the detector from the most recent learn() call."""
    if _default_detector is None:
        raise RuntimeError("call learn(fault_free_df) first")
    return _default_detector(df)


if __name__ == "__main__":
    import sys
    import pandas as pd

    path = sys.argv[1] if len(sys.argv) > 1 else "nofaults.csv"
    data = pd.read_csv(path)
    det = learn(data)
    for name, value in det.params.items():
        print(name, value)
    print("faults on last row of training data:", det(data))

    # detect all faults
    test_df = pd.read_csv("three_faults.csv")
    # Store detected fault-name lists for every row, then JSON-serialize
    # them so the CSV representation is consistent and easily parsed.
    import json

    test_df["predicted_faults"] = [
        json.dumps(faults) for faults in det.alarms(test_df)
    ]
    test_df.to_csv("three_faults_detected.csv", index=False)
