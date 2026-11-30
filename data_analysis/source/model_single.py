"""
ARX anomaly detector for heater_power_loss.

Public interface
----------------
learn(df) -> detector       detector(df) -> list[str]
detect(df) -> list[str]    (uses the detector from the most recent learn() call)

`df` is a pandas DataFrame of telemetry rows in time order, one row per
message, with the same flattened column names as the CSV:
    temperature_C.mean, actuators_avg.heater_pwm, heater_energy_Wh, window.samples

The detector returns a list of fault names active at the LAST row of df.
An empty list means no faults are currently detected. It is stateless: it
replays the rows you give it, so pass the most recent ~15 rows or more
(more history = a more stable answer).

Maths: only +, -, *, /, sqrt, median.  No matrices.  Nothing here learns
after learn() returns: weights, centres, spreads and thresholds are frozen.

Two ARX channels, each predicting its signal from recent values of itself and
recent heater duty (u):

  Temperature channel   T[t] ~ c + a1*T[t-1] + a2*T[t-2] + b1*u[t-1] + b2*u[t-2]
  Efficiency channel    E[t] ~ c + a1*E[t-1] + a2*E[t-2] + b0*u[t]   + b1*u[t-1]
                        where E = heater_energy_Wh / (duty * samples)
                        (energy delivered per unit of commanded duty)

Heater power loss means: less heating than commanded, so BOTH residuals go
NEGATIVE.  Each channel is scored one-sided, and the row score is the smaller
of the two, so a thermistor fault (temperature low, efficiency normal) does
not trigger this detector.
"""

import math
from statistics import median

# --- column names -----------------------------------------------------------
COL_TEMP = "temperature_C.mean"
COL_DUTY = "actuators_avg.heater_pwm"
COL_ENERGY = "heater_energy_Wh"
COL_SAMPLES = "window.samples"

# --- training constants (fixed by design, not learned) -----------------------
NUDGE0 = 0.5            # starting nudge size (mu), between 0 and 1
NUDGE_DECAY = 0.9       # nudge shrinks by this factor after each pass
MAX_PASSES = 200        # safety limit on passes over the data
STOP_CHANGE = 1e-3      # stop when no single nudge moves a weight by more than this
TRAIN_FRACTION = 0.7    # first 70% fits weights, last 30% calibrates the ruler
MIN_DUTY = 0.01         # below this, energy-per-duty is meaningless

# --- alarm constants ---------------------------------------------------------
TAU_QUANTILE = 0.999    # tau_high sits above this share of fault-free scores
TAU_FLOOR = 3.0         # ...but never below this (few rows cannot resolve 99.9%)
LOW_FRACTION = 0.8      # tau_low = 0.8 * tau_high
WINDOW_N = 10           # look at the last N scores
WINDOW_ON = 3           # alarm ON  if >= 3 of the last N are >= tau_high
WINDOW_OFF = 8          # alarm OFF if >= 8 of the last N are <= tau_low

NAN = float("nan")

# --- fault names -------------------------------------------------------------
HEATER_POWER_LOSS = "heater_power_loss"


def _is_nan(v):
    return v != v


# =============================================================================
# Reading the data frame
# =============================================================================
def _read_series(df):
    """Return three plain lists: temperature, duty, efficiency (nan = unusable)."""
    temp = [float(v) for v in df[COL_TEMP]]
    duty = [float(v) for v in df[COL_DUTY]]
    energy = [float(v) for v in df[COL_ENERGY]]
    if COL_SAMPLES in df.columns:
        samples = [float(v) for v in df[COL_SAMPLES]]
    else:
        samples = [1.0] * len(temp)

    eff = []
    for e, u, k in zip(energy, duty, samples):
        ok = not (_is_nan(e) or _is_nan(u) or _is_nan(k)) and u >= MIN_DUTY and k > 0
        eff.append(e / (u * k) if ok else NAN)
    return temp, duty, eff


def _mean_std(values):
    good = [v for v in values if not _is_nan(v)]
    mean = sum(good) / len(good)
    var = sum((v - mean) ** 2 for v in good) / len(good)
    return mean, (math.sqrt(var) or 1.0)   # std of 0 would divide by zero


def _scale(values, mean, std):
    return [(v - mean) / std for v in values]


# =============================================================================
# The two ARX channels: which past values feed each prediction
# =============================================================================
def _inputs_temperature(y, u, t):
    return [1.0, y[t - 1], y[t - 2], u[t - 1], u[t - 2]]


def _inputs_efficiency(y, u, t):
    return [1.0, y[t - 1], y[t - 2], u[t], u[t - 1]]


FIRST_ROW = 2   # both channels look back at most 2 rows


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
                move = step * x[i]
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
    def __init__(self, make_inputs):
        self.make_inputs = make_inputs
        self.weights = None
        self.centre = 0.0      # m: median residual on calibration data
        self.sigma = 1.0       # 1.4826 * MAD of residuals on calibration data

    def residuals(self, y, u, first, last):
        """Residual at each row in [first, last); None where not computable."""
        out = []
        for t in range(first, last):
            if t < FIRST_ROW:
                out.append(None)
                continue
            x = self.make_inputs(y, u, t)
            out.append((y[t] - _guess(self.weights, x)) if _usable(x, y[t]) else None)
        return out


class _Model:
    def __init__(self):
        self.stats = {}          # mean/std of temp, duty, eff from training rows
        self.temp = _Channel(_inputs_temperature)
        self.eff = _Channel(_inputs_efficiency)
        self.tau_high = None
        self.tau_low = None

    def scaled(self, df):
        temp, duty, eff = _read_series(df)
        s = self.stats
        return (_scale(temp, *s["temp"]), _scale(duty, *s["duty"]),
                _scale(eff, *s["eff"]))

    def row_scores(self, df):
        """One score per row. 0 means 'no evidence of heater power loss'."""
        zt, zu, ze = self.scaled(df)
        n = len(zt)
        rt = self.temp.residuals(zt, zu, 0, n)
        re = self.eff.residuals(ze, zu, 0, n)
        scores = []
        for a, b in zip(rt, re):
            if a is None or b is None:
                scores.append(0.0)
                continue
            # positive = LOWER than expected, in units of normal noise
            low_t = -(a - self.temp.centre) / self.temp.sigma
            low_e = -(b - self.eff.centre) / self.eff.sigma
            scores.append(min(max(low_t, 0.0), max(low_e, 0.0)))
        return scores

    def alarms(self, scores):
        """Hysteresis + window rule. Returns fault-name lists for each row."""
        recent, on, out = [], False, []
        for s in scores:
            recent.append(s)
            if len(recent) > WINDOW_N:
                recent.pop(0)
            high = sum(1 for v in recent if v >= self.tau_high)
            low = sum(1 for v in recent if v <= self.tau_low)
            if not on and high >= WINDOW_ON:
                on = True
            elif on and low >= WINDOW_OFF:
                on = False
            out.append([HEATER_POWER_LOSS] if on else [])
        return out


# =============================================================================
# learn / detect
# =============================================================================
_default_detector = None


def learn(df):
    """Learn from FAULT-FREE telemetry. Returns detector(df) -> list[str]."""
    global _default_detector

    temp, duty, eff = _read_series(df)
    n = len(temp)
    split = int(n * TRAIN_FRACTION)
    if split < 50 or n - split < 20:
        raise ValueError("need more fault-free rows (about 100 or more)")

    model = _Model()

    # 1. Freeze the input scaling (from the training part only)
    model.stats = {"temp": _mean_std(temp[:split]),
                   "duty": _mean_std(duty[:split]),
                   "eff": _mean_std(eff[:split])}
    zt, zu, ze = model.scaled(df)

    # 2. Train both channels' weights on the first 70% by nudging
    for channel, y in ((model.temp, zt), (model.eff, ze)):
        rows = []
        for t in range(FIRST_ROW, split):
            x = channel.make_inputs(y, zu, t)
            if _usable(x, y[t]):
                rows.append((x, y[t]))
        channel.weights = _train(rows)

    # 3. Calibrate the ruler on the last 30% (rows the weights never saw)
    for channel, y in ((model.temp, zt), (model.eff, ze)):
        r = [v for v in channel.residuals(y, zu, split, n) if v is not None]
        channel.centre = median(r)
        mad = median([abs(v - channel.centre) for v in r])
        channel.sigma = max(1.4826 * mad, 1e-6)

    # 4. Choose the thresholds from the fault-free scores of the same 30%
    scores = sorted(model.row_scores(df)[split:])
    index = min(len(scores) - 1, int(TAU_QUANTILE * len(scores)))
    model.tau_high = max(scores[index], TAU_FLOOR)
    model.tau_low = LOW_FRACTION * model.tau_high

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
        "efficiency_weights  [c, a1, a2, b0, b1]": model.eff.weights,
        "temperature centre, sigma": (model.temp.centre, model.temp.sigma),
        "efficiency centre, sigma": (model.eff.centre, model.eff.sigma),
        "tau_high, tau_low": (model.tau_high, model.tau_low),
    }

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

    # detect all heat power losses
    test_df = pd.read_csv("three_faults.csv")
    # Store detected fault-name lists for every row, then JSON-serialize
    # them so the CSV representation is consistent and easily parsed.
    import json

    test_df["predicted_faults"] = [
        json.dumps(faults) for faults in det.alarms(test_df)
    ]
    ''' 
    test_df["predicted_faults"] = [
    ";".join(faults) for faults in det.alarms(test_df)
]'''
    test_df.to_csv("three_faults_detected.csv", index=False)

