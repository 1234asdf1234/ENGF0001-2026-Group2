# The one_file model.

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
# In iterative weight-fitting (NLMS), we nudge weights toward the right answer.
# Think of adjusting a thermostat knob: start with medium turns, then make smaller
# and smaller turns so you don't overshoot the target.
NUDGE0 = 0.5            # starting nudge fraction (mu): moves halfway (50%) toward reducing each row's error
NUDGE_DECAY = 0.9       # after each full pass through the data, multiply nudge by 0.9 (geometric decay: 0.5, 0.45, 0.405, ...)
MAX_PASSES = 200        # maximum number of full passes over the training rows before stopping
STOP_CHANGE = 1e-3      # convergence rule: stop early if EVERY weight moved by less than 0.001 in an entire pass
WEIGHT_DECAY = 1e-3     # L2 "shrinkage": pulls every non-bias weight slightly toward 0 each step so unused inputs don't wander randomly
TRAIN_FRACTION = 0.7    # split fault-free data 70% / 30%: first 70% learns weights; last 30% measures normal error sizes (unseen test data)
MIN_DUTY = 0.05         # minimum heater duty (5%) required to compute E = energy/(duty*samples); below 5% (<0.5 ON-sample per 10-sample window), PWM quantization blows up noise
MIN_SCALE_DT = 0.01     # minimum standard deviation floor for dT (deg C): prevents dividing by ~0 if temperature was almost constant
MIN_SCALE_DU = 0.01     # minimum standard deviation floor for du (duty)
MIN_SCALE_EFF = 1e-5    # minimum standard deviation floor for efficiency E
MIN_SCALE_TEMP = 0.5    # minimum standard deviation floor for raw T and (T_sp - T)
MIN_SCALE_DUTY = 0.05   # minimum standard deviation floor for raw duty u
MIN_SCALE_DPH = 0.02    # minimum standard deviation floor for d_pH (pH units)
MIN_SCALE_NPWM = 0.002  # minimum standard deviation floor for net_pwm (base - acid duty)
MIN_TEMP_RANGE_FOR_EFFORT = 0.5  # only fit Effort ARX if training temp varied by >= 0.5 deg C (otherwise T is flat and slope can't be learned)

# --- alarm constants ---------------------------------------------------------
# A "quantile" (percentile) of 0.999 means 99.9% of normal fault-free scores sit below this cutoff.
TAU_QUANTILE = 0.999    # tau_high sits above 99.9% of fault-free calibration scores (so <= 0.1% normal spike rate)
TAU_FLOOR = 3.0         # minimum threshold of 3.0 sigmas (on a bell curve, >3 standard deviations happens ~0.13% of the time in one tail)
LOW_FRACTION = 0.8      # hysteresis lower threshold: tau_low = 0.8 * tau_high (prevents rapid ON/OFF flickering near tau_high)
WINDOW_N = 6            # sliding window size: look at the last 6 valid rows to decide whether to turn an alarm ON
WINDOW_ON = 2           # turn alarm ON if at least 2 out of the last 6 rows are >= tau_high (ignores 1-row random blips)
WINDOW_OFF_CONSEC = 2   # turn alarm OFF only after 2 consecutive rows drop <= tau_low
THERM_STEP_MULT = 5.0   # thermistor step threshold >= 5x the 99.5th-percentile normal |z_dT| magnitude
THERM_STEP_FLOOR = 15.0 # ...and never below 15 standard deviations (steps are huge compared to normal smooth temp changes)
PH_STEP_MULT = 2.5      # pH onset step threshold >= 2.5x the 99.5th-percentile normal |z_dP| magnitude
PH_STEP_FLOOR = 12.0    # ...and never below 12 standard deviations
PH_CLEAR_MULT = 2.5     # pH clear threshold >= 2.5x the same normal 99.5th-percentile |z_dP|
PH_CLEAR_FLOOR = 20.0   # ...and never below 20 standard deviations (higher bar to unlatch than to latch)
PH_ONSET_GATE = 0.0     # onset gate: current net_pwm (base - acid) must be >= 0 (controller is adding base, not acid)
PH_ACID_LAG_GATE = 0.003  # lagged acid threshold: if net_pwm at t-1 or t-2 was < -0.003 while pH was above setpoint, drop is acid-driven
PH_OVERSHOOT_TOL = 0.05   # prior pH overshoot tolerance (pH - setpoint > 0.05) used with lagged acid gate to spot limit-cycle plunges
PH_DEEP_DROP_ERR = 0.7    # if pH drops this far below setpoint (pH - sp <= -0.7), treat as a real fault onset even after mild prior acid
PH_STRONG_BASE_GATE = 0.015  # fallback when setpoints.pH is absent: strong base dosing (>= 0.015) overrides lagged acid block
PH_CLEAR_PH_GUARD = 1.0 # ordinary clear candidate requires a meaningful positive pH residual
PH_CLEAR_WEAK_ERR = 0.2 # smaller positive residual can clear when net dosing is negative
PH_CLEAR_POSITIVE_DOSE_ERR = 0.05 # positive pH residual with clear base dosing is an immediate clear
PH_CLEAR_POSITIVE_DOSE_GATE = 0.05 # dosing must be clearly base-directed for an immediate clear
PH_HEAVY_BASE = 0.15    # base burst: max net_pwm over rows t-2..t >= this means a big dosing-driven pH rebound that the linear ARX cannot explain
PH_HEAVY_CLEAR_ERR = 3.0  # after a heavy base burst, a positive step only counts as a real clear if pH overshoots setpoint by >= 3.0
PH_CLEAR_CONFIRM_ERR = 0.5 # after a clear candidate, pH must remain above this error
PH_CLEAR_CONFIRM_ROWS = 2  # require candidate row plus one confirming row before unlatching

NAN = float("nan")      # Not-a-Number sentinel for missing/unusable values

# --- fault names -------------------------------------------------------------
HEATER_POWER_LOSS = "heater_power_loss"
THERM_VOLTAGE_BIAS = "therm_voltage_bias"
PH_OFFSET_BIAS = "ph_offset_bias"


def _is_nan(v):
    # IEEE-754 floating-point rule: NaN is the ONLY value in Python where (v == v) is False
    # and (v != v) is True. So `v != v` tests "is v missing/NaN?" without needing math.isnan().
    return v != v


# =============================================================================
# Reading the data frame
# =============================================================================
def _read_series(df):
    """Return lists: temp, duty, eff, temp_sp, ph, net_pwm, ph_sp (nan = unusable)."""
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

    # Efficiency ratio:
    # Total energy delivered over a window = (power per sample) * duty * samples.
    # Rearranging gives efficiency per unit duty per sample: E = energy / (u * k).
    # If heater power drops to 50%, E drops to 50%, regardless of what duty u the controller picks!
    # We reject rows where u < MIN_DUTY (5%) because dividing a tiny noisy energy by u -> 0 creates huge spikes.
    eff = []
    for e, u, k in zip(energy, duty, samples):
        ok = not (_is_nan(e) or _is_nan(u) or _is_nan(k)) and u >= MIN_DUTY and k > 0
        eff.append(e / (u * k) if ok else NAN)

    ph = [float(v) for v in df[COL_PH]] if COL_PH in df.columns else [NAN] * len(temp)
    if COL_ACID_PWM in df.columns and COL_BASE_PWM in df.columns:
        # Net chemical dosing: positive = net base added (raises pH), negative = net acid added (lowers pH).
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
    """
    First difference: values[t] - values[t-1] (like discrete derivative dx/dt per row).
    Differencing removes constant levels (like whether temperature sits at 25 C vs 35 C)
    so the model only sees how much the value changed since the previous row.
    Row t=0 has no previous row, so index 0 is NaN.
    """
    out = [NAN]
    for t in range(1, len(values)):
        a, b = values[t], values[t - 1]
        out.append(NAN if (_is_nan(a) or _is_nan(b)) else (a - b))
    return out


def _mean_std(values, min_std=1e-6):
    """
    Compute population mean (average) and standard deviation (typical spread):
      mean = (sum of values) / N
      variance = average squared distance from the mean = sum((v - mean)^2) / N
      std = sqrt(variance)
    Clamped below by `min_std` so nearly-constant signals never divide by zero.
    """
    good = [v for v in values if not _is_nan(v)]
    mean = sum(good) / len(good)
    var = sum((v - mean) ** 2 for v in good) / len(good)
    return mean, max(math.sqrt(var), min_std)   # floor prevents noise-scale blowup


def _scale(values, mean, std):
    """
    Standardization (z-score scaling): z = (x - mean) / std.
    Centers the data at 0 and turns units (deg C, pH, duty, Wh) into unitless
    'number of standard deviations from the average'. This lets all inputs sit
    near [-3, +3] so one huge-numbered column doesn't dominate NLMS training.
    (Note: in Python, NaN - mean is still NaN, and NaN / std is still NaN.)
    """
    return [(v - mean) / std for v in values]


# =============================================================================
# The channels: which values feed each prediction
# =============================================================================
def _inputs_temperature(y, u, t):
    # Feature vector x[t] for predicting y[t] = z_dT[t]:
    # Leading 1.0 acts as the constant intercept 'c' because w[0] * 1.0 = w[0].
    # Uses 2 past output steps (dT[t-1], dT[t-2]) and 2 past duty changes (du[t-1], du[t-2]).
    return [1.0, y[t - 1], y[t - 2], u[t - 1], u[t - 2]]


def _inputs_efficiency(y, u, t):
    # Efficiency (energy per unit duty) is physically independent of duty u.
    # Input is just [1.0], so guess = w[0] * 1.0 = constant baseline mean of scaled efficiency.
    return [1.0]


def _inputs_effort(y, exog, t):
    # Predicts controller duty u[t] from tank temp T[t], temp rate dT[t], and tracking error (T_sp - T).
    zt, zdt, zt_err = exog
    return [1.0, zt[t], zdt[t], zt_err[t]]


def _inputs_ph(y, u, t):
    # d_pH ARX: two autoregressive lags plus net dosing at t, t-1, t-2.
    # Unlike temperature (which heats gradually after duty), dosing enters on the same/recent window,
    # so we include u[t] as well as u[t-1] and u[t-2].
    return [1.0, y[t - 1], y[t - 2], u[t], u[t - 1], u[t - 2]]


FIRST_ROW_TEMP = 3    # diff loses row 0 (NaN at t=0), then 2 lags (t-1, t-2) need t >= 3
FIRST_ROW_EFF = 0     # uses only current row constant baseline
FIRST_ROW_EFFORT = 1  # uses dT[t], which is first valid at t=1
FIRST_ROW_PH = 3      # diff loses row 0 (NaN at t=0), + 2 lags -> valid from t=3 (mirrors FIRST_ROW_TEMP)


def _usable(x, target):
    return not _is_nan(target) and all(not _is_nan(v) for v in x)


# =============================================================================
# Training: nudging (NLMS) instead of matrix least squares
# =============================================================================
def _train(rows):
    """
    Normalized Least Mean Squares (NLMS) regression — finds weights `w` for
        target ≈ w[0]*x[0] + w[1]*x[1] + ... + w[k]*x[k]
    without solving matrix equations (X^T X)^{-1} X^T y.

    Maths behind each line inside the loop:
      1. guess = dot product w · x = sum(w[i] * x[i])
      2. error = (target - guess). If error > 0, our prediction was too LOW.
      3. Minimizing squared error L = 0.5 * (target - w·x)^2 via calculus gives
         direction of improvement (negative gradient): +error * x[i].
      4. size = ||x||^2 = sum(x[i]^2) (squared Euclidean length of vector x).
         Why divide by (0.001 + size)?
         Notice if we add `move[i] = nudge * error / ||x||^2 * x[i]` to w[i],
         the new guess becomes:
           (w + move)·x = w·x + nudge * error * (x·x) / ||x||^2
                        = guess + nudge * (target - guess).
         So `nudge` directly controls what FRACTION of the error gets fixed on
         that row (e.g., nudge=0.5 fixes 50% of the error in one step!), regardless
         of whether x has big numbers or tiny numbers! The `+ 0.001` simply prevents 0/0.
      5. `- decay * w[i]` (L2 weight decay / Ridge penalty): shrinks feature weights
         slightly toward zero on every step so correlated/quiet variables don't blow up.
         We skip decay on i=0 (the bias/intercept `c`) so the baseline level isn't biased toward 0.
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
    # Linear prediction (dot product of learned weights and input features).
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
        self.sigma = 1.0       # 1.4826 * MAD of residuals on calibration data (robust std dev)

    def residuals(self, y, u, first, last):
        """
        Residual r[t] = actual y[t] - predicted guess(x[t]).
        If r[t] < 0, the real system came out LOWER than our normal-operation formula predicted.
        If r[t] > 0, the real system came out HIGHER than predicted.
        Returns None for rows with missing data or insufficient lag history.
        """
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
        self.eff_duty_ref = None  # median training heater duty where E is valid; anchors low-duty noise scaling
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
            "duty": duty,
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
        """Per-row (heater_score, therm_step_z, therm_effort_score, ph_step_z, net_pwm_raw, ph_err_raw, ph_onset_ok) tuples."""
        sc = self.scaled(df)
        zdt, zdu, ze = sc["zdt"], sc["zdu"], sc["ze"]
        zdph, znpwm = sc["zdph"], sc["znpwm"]
        duty_raw, net_pwm_list = sc["duty"], sc["net_pwm"]
        ph_raw, ph_sp_raw = sc["ph"], sc["ph_sp"]
        ph_errs = [
            NAN if (_is_nan(phr) or _is_nan(sphr)) else (phr - sphr)
            for phr, sphr in zip(ph_raw, ph_sp_raw)
        ]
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
        for t in range(n):
            a, b, c, d = rt[t], re[t], reff[t], rph[t]
            u_raw = duty_raw[t]
            npwm = net_pwm_list[t]
            ph_err_raw = ph_errs[t]

            # Convert each channel's raw residual r into a "robust z-score":
            #   z = (r - centre) / sigma
            # This measures how many normal error-widths (sigmas) away from 0 the residual is.
            if b is None:
                h_score = None
            else:
                # One-sided negative score: flip sign with '-' so negative efficiency drops
                # give a POSITIVE score, and clamp with max(..., 0.0) to ignore normal/high efficiency.
                raw_low_e = max(-(b - self.eff.centre) / self.eff.sigma, 0.0)
                # Duty-scale low-duty efficiency scores (Adjustment 2):
                # Additive noise eps in E = (E_true + eps) / (u * k) inflates the spread of E as 1/u.
                # Scaling raw_low_e by min(u / eff_duty_ref, 1.0) converts the z-score back to
                # constant-energy-noise units when u < eff_duty_ref, preventing 1/u blowups at low duty
                # while keeping full sensitivity at u >= eff_duty_ref.
                if self.eff_duty_ref is not None and not _is_nan(u_raw):
                    duty_scale = min(max(u_raw, 0.0) / self.eff_duty_ref, 1.0)
                else:
                    duty_scale = 1.0
                low_e = raw_low_e * duty_scale
                if a is not None and low_e > 1.0:
                    # Only add a small 10% temperature-drop bonus when efficiency already dropped > 1 sigma.
                    low_t = max(-(a - self.temp.centre) / self.temp.sigma, 0.0)
                    h_score = low_e + 0.1 * low_t
                else:
                    h_score = low_e

            # Signed z-score for temperature step: large negative = sudden drop, large positive = sudden jump.
            z_step = None if a is None else (a - self.temp.centre) / self.temp.sigma

            # Effort score only fires if heater_power_loss isn't already explaining extra duty (h_score <= tau_low).
            if c is None or (h_score is not None and self.tau_low is not None and h_score > self.tau_low):
                e_score = 0.0
            else:
                e_score = max((c - self.effort.centre) / self.effort.sigma, 0.0)

            # Signed z-score for pH rate-of-change residual.
            z_ph_step = None if d is None else (d - self.ph.centre) / self.ph.sigma
            net_pwm_raw = NAN if _is_nan(npwm) else npwm

            # Lag-aware pH onset gate (Adjustment 1, scoped to shallow crosses):
            # Require base-direction dosing now (net_pwm[t] >= PH_ONSET_GATE), AND reject
            # shallow acid-dosing overshoot plunges (where pH was above setpoint within the last
            # 2 rows, acid ran at t-1 or t-2, AND measured pH only crossed slightly below setpoint).
            # Deep plunges (pH - sp <= -PH_DEEP_DROP_ERR) override the rebound block so real faults
            # arriving right after minor acid ripples are not suppressed.
            onset_now_ok = (not _is_nan(net_pwm_raw)) and net_pwm_raw >= PH_ONSET_GATE
            lag_nets = [
                net_pwm_list[t - k]
                for k in (1, 2)
                if t - k >= 0 and not _is_nan(net_pwm_list[t - k])
            ]
            lag_errs = [
                ph_errs[t - k]
                for k in (1, 2)
                if t - k >= 0 and not _is_nan(ph_errs[t - k])
            ]
            if not _is_nan(ph_err_raw):
                shallow_drop = ph_err_raw > -PH_DEEP_DROP_ERR
            else:
                shallow_drop = (not _is_nan(net_pwm_raw)) and net_pwm_raw < PH_STRONG_BASE_GATE

            if lag_errs:
                was_above_sp = max(lag_errs) > PH_OVERSHOOT_TOL
                acid_lag = bool(lag_nets) and min(lag_nets) < -PH_ACID_LAG_GATE
                acid_rebound = shallow_drop and was_above_sp and acid_lag
            else:
                # Fallback when setpoints.pH is absent: block only shallow/weak drops after prior acid.
                acid_rebound = shallow_drop and bool(lag_nets) and min(lag_nets) < -PH_ACID_LAG_GATE
            ph_onset_ok = onset_now_ok and (not acid_rebound)

            scores.append((h_score, z_step, e_score, z_ph_step, net_pwm_raw, ph_err_raw, ph_onset_ok))
        return scores

    def alarms(self, scores):
        """Per-fault state machines. Returns fault-name lists for each row."""
        h_recent, h_consec_low, h_on = [], 0, False
        t_latch, t_recent, t_consec_low, t_effort_on = False, [], 0, False
        p_latch = False
        p_clear_pending = 0  # consecutive rows confirming a positive-step clear candidate
        net_hist = []   # recent net_pwm values (oldest first) for the lagged base-burst check
        out = []

        for h_score, z_step, e_score, z_ph_step, net_pwm_raw, ph_err_raw, ph_onset_ok in scores:
            # --- heater_power_loss (asymmetric hysteresis + idle hold) ---
            # Note: if h_score is None (e.g. heater duty u < MIN_DUTY), we skip updating
            # and HOLD the previous h_on state until the heater turns back on.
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
                    # Flush stale fault scores so they cannot immediately re-latch on the next row.
                    h_recent.clear()

            # --- therm_voltage_bias (dT step-pair latch + effort fallback) ---
            # Step-pair latch: a fault creates a sharp negative step at onset (z <= -tau)
            # and stays latched even after dT settles back to 0, until a sharp positive
            # clearing step (z >= +tau) occurs when the fault ends.
            if z_step is not None:
                if not t_latch and z_step <= -self.tau_therm_step:
                    t_latch = True
                elif t_latch and z_step >= self.tau_therm_step:
                    t_latch = False
                    t_effort_on = False
                    t_consec_low = 0
                    t_recent.clear()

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
                    t_recent.clear()

            # --- ph_offset_bias (dP step-pair latch, gated on base dosing direction) ---
            # Onset gate: precomputed ph_onset_ok requires net_pwm >= PH_ONSET_GATE now AND
            # rejects acid-dosing overshoot plunges (when pH was above setpoint and acid ran at t-1 or t-2).
            # Clear guard: ordinary positive-step clears require a meaningful pH
            # overshoot; strong recent base dosing uses the stricter guard. A valid
            # ambiguous clear candidate must then persist on the next row before unlatching.
            clear_candidate = False
            if z_ph_step is not None:
                if not p_latch and ph_onset_ok and z_ph_step <= -self.tau_ph_step:
                    p_latch = True
                    p_clear_pending = 0
                elif p_latch and z_ph_step >= self.tau_ph_clear:
                    # A positive step after a strong dosing burst may be a controller-driven
                    # rebound rather than release of the sensor offset. Use the recent dosing
                    # history, not net_pwm[t] alone.
                    recent_net = [v for v in net_hist[-2:] if not _is_nan(v)]
                    if not _is_nan(net_pwm_raw):
                        recent_net.append(net_pwm_raw)
                    base_burst = bool(recent_net) and max(recent_net) >= PH_HEAVY_BASE
                    if _is_nan(ph_err_raw):
                        clear_ok = not base_burst
                        immediate_clear = clear_ok
                    elif base_burst:
                        clear_ok = ph_err_raw >= PH_HEAVY_CLEAR_ERR
                        immediate_clear = False
                    else:
                        positive_dose_clear = (
                            ph_err_raw >= PH_CLEAR_POSITIVE_DOSE_ERR
                            and not _is_nan(net_pwm_raw)
                            and net_pwm_raw >= PH_CLEAR_POSITIVE_DOSE_GATE
                        )
                        quiet_clear = (
                            ph_err_raw >= PH_CLEAR_PH_GUARD
                            or (
                                ph_err_raw >= PH_CLEAR_WEAK_ERR
                                and not _is_nan(net_pwm_raw)
                                and net_pwm_raw <= 0.0
                            )
                        )
                        clear_ok = positive_dose_clear or quiet_clear
                        immediate_clear = positive_dose_clear
                    if clear_ok:
                        if immediate_clear:
                            p_latch = False
                            p_clear_pending = 0
                        else:
                            clear_candidate = True

            # Do not clear on a single rebound step. The candidate row counts as the
            # first confirmation; a subsequent row must retain a positive pH error.
            # Dosing can remain elevated briefly after the fault releases, so it is
            # not part of this confirmation check. A new positive-step candidate is
            # required if confirmation breaks.
            clear_confirm_ok = (
                not _is_nan(ph_err_raw)
                and ph_err_raw >= PH_CLEAR_CONFIRM_ERR
            )
            if p_latch and (clear_candidate or p_clear_pending > 0):
                if clear_candidate:
                    p_clear_pending = 1
                elif p_clear_pending > 0 and clear_confirm_ok:
                    p_clear_pending += 1
                else:
                    p_clear_pending = 0
                if p_clear_pending >= PH_CLEAR_CONFIRM_ROWS:
                    p_latch = False
                    p_clear_pending = 0
            elif not p_latch:
                p_clear_pending = 0

            net_hist.append(net_pwm_raw)
            if len(net_hist) > 2:
                net_hist.pop(0)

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
    # Split index: [0, split) is used for scaling & NLMS weight fitting;
    # [split, n) is held-out fault-free calibration data to avoid overfitting our ruler.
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

    # 1. Freeze the input scaling (mean, std computed from the training 70% only)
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

    # 2. Train each channel's weights on the first 70% by nudging (NLMS)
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

    # 3. Calibrate the ruler on the last 30% (rows the weights never saw).
    # Why Median & MAD instead of Mean & Std Dev?
    # A few rare sensor glitches in normal data would pull Mean/Std way up.
    # Median (middle value) and MAD = median(|r - median|) ignore rare outliers.
    # Why 1.4826? On a standard bell curve (Normal distribution), half of all data
    # falls within +-0.6745 * sigma of the center, so MAD ≈ 0.6745 * sigma.
    # Multiplying by 1 / 0.6745 ≈ 1.4826 converts MAD into the equivalent standard deviation!
    for channel, y, exog in train_specs:
        r = [v for v in channel.residuals(y, exog, split, n) if v is not None]
        channel.centre = median(r)
        mad = median([abs(v - channel.centre) for v in r])
        channel.sigma = max(1.4826 * mad, 1e-6)

    # Record the median calibration duty where efficiency was valid, so row_scores()
    # can compensate for 1/u ratio-noise growth when future duty u drops below this level.
    cal_eff_duties = [
        u for u, ev in zip(duty[split:n], eff[split:n])
        if not _is_nan(ev) and not _is_nan(u)
    ]
    model.eff_duty_ref = max(median(cal_eff_duties), MIN_DUTY) if cal_eff_duties else MIN_DUTY

    # 4. Choose thresholds from the fault-free scores of the same 30%.
    # Sorting N scores and indexing at int(q * N) finds the empirical q-th quantile:
    # e.g., for q = 0.999 and 1000 scores, index 999 is greater than 99.9% of normal scores.
    cal_scores = model.row_scores(df)[split:]
    h_scores = sorted(h for h, _, _, _, _, _, _ in cal_scores if h is not None)
    index = min(len(h_scores) - 1, int(TAU_QUANTILE * len(h_scores)))
    model.tau_high = max(h_scores[index], TAU_FLOOR)
    model.tau_low = LOW_FRACTION * model.tau_high

    step_mags = sorted(abs(z) for _, z, _, _, _, _, _ in cal_scores if z is not None)
    q_step = step_mags[min(len(step_mags) - 1, int(0.995 * len(step_mags)))] if step_mags else 0.0
    model.tau_therm_step = max(THERM_STEP_MULT * q_step, THERM_STEP_FLOOR)

    ph_step_mags = sorted(abs(z) for _, _, _, z, _, _, _ in cal_scores if z is not None)
    q_ph = ph_step_mags[min(len(ph_step_mags) - 1, int(0.995 * len(ph_step_mags)))] if ph_step_mags else 0.0
    model.tau_ph_step = max(PH_STEP_MULT * q_ph, PH_STEP_FLOOR)
    model.tau_ph_clear = max(PH_CLEAR_MULT * q_ph, PH_CLEAR_FLOOR)

    if model.effort_enabled:
        # Re-evaluate effort scores now that tau_low is frozen
        cal_effort = sorted(e for _, _, e, _, _, _, _ in model.row_scores(df)[split:])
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
        "eff_duty_ref": model.eff_duty_ref,
        "ph centre, sigma": (model.ph.centre, model.ph.sigma),
        "tau_high, tau_low": (model.tau_high, model.tau_low),
        "tau_therm_step": model.tau_therm_step,
        "tau_ph_step, tau_ph_clear": (model.tau_ph_step, model.tau_ph_clear),
        "ph_clear_rules": {
            "heavy_base": PH_HEAVY_BASE,
            "ordinary_error_guard": PH_CLEAR_PH_GUARD,
            "weak_error_guard_with_negative_dosing": PH_CLEAR_WEAK_ERR,
            "positive_dose_immediate_error_guard": PH_CLEAR_POSITIVE_DOSE_ERR,
            "positive_dose_immediate_gate": PH_CLEAR_POSITIVE_DOSE_GATE,
            "heavy_error_guard": PH_HEAVY_CLEAR_ERR,
            "confirmation_error": PH_CLEAR_CONFIRM_ERR,
            "confirmation_rows": PH_CLEAR_CONFIRM_ROWS,
        },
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
