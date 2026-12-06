"""Public API and detector orchestration for the multi-channel model.

The signal, regression, threshold, and alarm state-machine implementations
live in sibling modules so they can be reviewed and changed independently.
"""

from dataclasses import asdict, dataclass
from statistics import median

from .alarms import PhLatch, StepLatch, WindowHysteresis
from .arx import ARXChannel, ARXSpec
from .config import (
    HEATER, HEATER_POWER_LOSS, NAN, PH, PH_OFFSET_BIAS, THERM,
    THERM_VOLTAGE_BIAS, TRAIN,
)
from .signals import build_signals, training_stats
from .stats_utils import is_nan, quantile


@dataclass(frozen=True)
class RowScore:
    heater: float | None
    therm_step: float | None
    effort: float
    ph_step: float | None
    ph_onset_ok: bool


class _DetectorModel:
    def __init__(self):
        self.stats = {}
        self.effort_enabled = False
        self.eff_duty_ref = TRAIN.min_duty
        self.temp = ARXChannel(ARXSpec(target_lags=(1, 2), exog_lags=(1, 2), first_row=3))
        self.eff = ARXChannel(ARXSpec(first_row=0))
        self.effort = ARXChannel(ARXSpec(exog_lags=(0, 0, 0), first_row=1))
        self.ph = ARXChannel(ARXSpec(target_lags=(1, 2), exog_lags=(0, 1, 2), first_row=3))
        self.tau_high = self.tau_low = None
        self.tau_therm_step = None
        self.tau_effort_high = self.tau_effort_low = None
        self.tau_ph_step = self.tau_ph_clear = None

    def signals(self, frame):
        return build_signals(frame, self.stats, self.effort_enabled)

    def _channel_specs(self, signals):
        scaled = signals.scaled
        specs = [
            (self.temp, scaled["zdt"], scaled["zdu"]),
            (self.eff, scaled["ze"], []),
            (self.ph, scaled["zdph"], scaled["znpwm"]),
        ]
        if self.effort_enabled:
            specs.append((self.effort, scaled["zu"], (scaled["zt"], scaled["zdt"], scaled["zt_err"])))
        return specs

    def fit_channels(self, signals, end):
        for channel, target, exog in self._channel_specs(signals):
            channel.fit(target, exog, end)

    def calibrate_channels(self, signals, first, last):
        for channel, target, exog in self._channel_specs(signals):
            channel.calibrate(target, exog, first, last)

    def row_scores(self, frame):
        signals = self.signals(frame)
        scaled = signals.scaled
        n = len(signals.temp)
        residuals = {
            "temp": self.temp.residuals(scaled["zdt"], scaled["zdu"], 0, n),
            "eff": self.eff.residuals(scaled["ze"], [], 0, n),
            "ph": self.ph.residuals(scaled["zdph"], scaled["znpwm"], 0, n),
        }
        if self.effort_enabled:
            residuals["effort"] = self.effort.residuals(
                scaled["zu"], (scaled["zt"], scaled["zdt"], scaled["zt_err"]), 0, n
            )
        else:
            residuals["effort"] = [None] * n

        ph_error = [NAN if is_nan(value) or is_nan(setpoint) else value - setpoint
                    for value, setpoint in zip(signals.ph, signals.ph_sp)]
        scores = []
        for row in range(n):
            tr, er, fr, pr = (residuals[key][row] for key in ("temp", "eff", "effort", "ph"))
            duty = signals.duty[row]
            if er is None:
                heater = None
            else:
                raw_low = max(-(er - self.eff.centre) / self.eff.sigma, 0.0)
                duty_scale = min(max(duty, 0.0) / self.eff_duty_ref, 1.0) if not is_nan(duty) else 1.0
                low_eff = raw_low * duty_scale
                if tr is not None and low_eff > 1.0:
                    low_temp = max(-(tr - self.temp.centre) / self.temp.sigma, 0.0)
                    heater = low_eff + 0.1 * low_temp
                else:
                    heater = low_eff
            therm = None if tr is None else (tr - self.temp.centre) / self.temp.sigma
            if fr is None or (heater is not None and self.tau_low is not None and heater > self.tau_low):
                effort = 0.0
            else:
                effort = max((fr - self.effort.centre) / self.effort.sigma, 0.0)
            ph_step = None if pr is None else (pr - self.ph.centre) / self.ph.sigma

            net = signals.net_pwm[row]
            onset_now = not is_nan(net) and net >= PH.onset_gate
            lag_nets = [signals.net_pwm[row - k] for k in (1, 2)
                        if row >= k and not is_nan(signals.net_pwm[row - k])]
            lag_errors = [ph_error[row - k] for k in (1, 2)
                          if row >= k and not is_nan(ph_error[row - k])]
            error = ph_error[row]
            if not is_nan(error):
                shallow = error > -PH.deep_drop_err
            else:
                shallow = not is_nan(net) and net < PH.strong_base_gate
            if lag_errors:
                acid_rebound = (shallow and max(lag_errors) > PH.overshoot_tol
                                and bool(lag_nets) and min(lag_nets) < -PH.acid_lag_gate)
            else:
                acid_rebound = (shallow and bool(lag_nets)
                                and min(lag_nets) < -PH.acid_lag_gate)
            scores.append(RowScore(heater, therm, effort, ph_step, onset_now and not acid_rebound))
        return signals, scores, ph_error

    def alarms(self, frame):
        signals, scores, ph_errors = self.row_scores(frame)
        heater_alarm = WindowHysteresis(self.tau_high, self.tau_low, HEATER.window_n,
                                        HEATER.window_on, HEATER.window_off_consec)
        effort_alarm = WindowHysteresis(self.tau_effort_high, self.tau_effort_low,
                                        HEATER.window_n, HEATER.window_on, HEATER.window_off_consec)
        therm_latch = StepLatch(self.tau_therm_step)
        ph_latch = PhLatch(self.tau_ph_step, self.tau_ph_clear, PH)
        result = []
        for row, score in enumerate(scores):
            heater_on = heater_alarm.update(score.heater)
            therm_was_on = therm_latch.on
            therm_step_on = therm_latch.update(score.therm_step)
            effort_on = effort_alarm.update(score.effort) if self.effort_enabled else False
            if therm_was_on and not therm_step_on:
                effort_alarm.on = False
                effort_alarm.consecutive_low = 0
                effort_alarm.recent.clear()
                effort_on = False
            ph_on = ph_latch.update(score.ph_step, signals.net_pwm[row], ph_errors[row], score.ph_onset_ok)
            active = []
            if heater_on:
                active.append(HEATER_POWER_LOSS)
            if therm_step_on or effort_on:
                active.append(THERM_VOLTAGE_BIAS)
            if ph_on:
                active.append(PH_OFFSET_BIAS)
            result.append(active)
        return result

    def params(self):
        values = {
            "temperature_weights [c, a1, a2, b1, b2]": self.temp.weights,
            "efficiency_weights  [c]": self.eff.weights,
            "ph_weights [c, a1, a2, b0, b1, b2]": self.ph.weights,
            "temperature centre, sigma": (self.temp.centre, self.temp.sigma),
            "efficiency centre, sigma": (self.eff.centre, self.eff.sigma),
            "eff_duty_ref": self.eff_duty_ref,
            "ph centre, sigma": (self.ph.centre, self.ph.sigma),
            "tau_high, tau_low": (self.tau_high, self.tau_low),
            "tau_therm_step": self.tau_therm_step,
            "tau_ph_step, tau_ph_clear": (self.tau_ph_step, self.tau_ph_clear),
            "ph_clear_rules": {
                "heavy_base": PH.heavy_base,
                "ordinary_error_guard": PH.clear_ph_guard,
                "weak_error_guard_with_negative_dosing": PH.clear_weak_err,
                "positive_dose_immediate_error_guard": PH.clear_positive_dose_err,
                "positive_dose_immediate_gate": PH.clear_positive_dose_gate,
                "heavy_error_guard": PH.heavy_clear_err,
                "confirmation_error": PH.clear_confirm_err,
                "confirmation_rows": PH.clear_confirm_rows,
            },
            "effort_enabled": self.effort_enabled,
        }
        if self.effort_enabled:
            values.update({
                "effort_weights [c, b0, b1, b2]": self.effort.weights,
                "effort centre, sigma": (self.effort.centre, self.effort.sigma),
                "tau_effort_high, tau_effort_low": (self.tau_effort_high, self.tau_effort_low),
            })
        return values


def _threshold(values, multiplier, floor, q):
    return max(multiplier * quantile(values, q), floor)


_default_detector = None


def learn(df):
    """Fit from fault-free telemetry and return a callable frozen detector."""
    global _default_detector
    n = len(df)
    split = int(n * TRAIN.train_fraction)
    if split < 50 or n - split < 20:
        raise ValueError("need more fault-free rows (about 100 or more)")

    # Read once to decide whether the effort channel is estimable, then build
    # frozen signal scaling from the fitting partition only.
    raw = build_signals(df)
    good_temp = [v for v in raw.temp[:split] if not is_nan(v)]
    good_sp = [v for v in raw.temp_sp[:split] if not is_nan(v)]
    model = _DetectorModel()
    model.effort_enabled = (len(good_sp) >= split // 2 and len(good_temp) >= 2
                            and max(good_temp) - min(good_temp) >= TRAIN.min_temp_range_for_effort)
    model.stats = training_stats(raw, split, model.effort_enabled)
    scaled = model.signals(df)
    model.fit_channels(scaled, split)
    model.calibrate_channels(scaled, split, n)

    valid_eff_duties = [u for u, e in zip(raw.duty[split:n], raw.eff[split:n])
                        if not is_nan(e) and not is_nan(u)]
    model.eff_duty_ref = max(median(valid_eff_duties), TRAIN.min_duty) if valid_eff_duties else TRAIN.min_duty

    _, calibration_scores, _ = model.row_scores(df)
    cal = calibration_scores[split:]
    heater_vals = [score.heater for score in cal if score.heater is not None]
    model.tau_high = max(quantile(heater_vals, HEATER.quantile), HEATER.floor)
    model.tau_low = HEATER.low_fraction * model.tau_high
    therm_mags = [abs(score.therm_step) for score in cal if score.therm_step is not None]
    model.tau_therm_step = _threshold(therm_mags, THERM.step_mult, THERM.step_floor, 0.995)
    ph_mags = [abs(score.ph_step) for score in cal if score.ph_step is not None]
    model.tau_ph_step = _threshold(ph_mags, PH.step_mult, PH.step_floor, 0.995)
    model.tau_ph_clear = _threshold(ph_mags, PH.clear_mult, PH.clear_floor, 0.995)

    if model.effort_enabled:
        # Heater exclusion depends on the calibrated tau_low. Recompute only
        # the scores after that threshold has been frozen.
        _, effort_scores, _ = model.row_scores(df)
        effort_values = sorted(score.effort for score in effort_scores[split:])
        model.tau_effort_high = max(quantile(effort_values, HEATER.quantile), HEATER.floor)
        model.tau_effort_low = HEATER.low_fraction * model.tau_effort_high

    def detector(frame):
        if len(frame) == 0:
            return []
        return model.alarms(frame)[-1]

    detector.scores = lambda frame: model.row_scores(frame)[1]
    detector.alarms = model.alarms
    detector.params = model.params()
    _default_detector = detector
    return detector


def detect(df) -> list[str]:
    """Use the detector created by the most recent ``learn`` call."""
    if _default_detector is None:
        raise RuntimeError("call learn(fault_free_df) first")
    return _default_detector(df)
