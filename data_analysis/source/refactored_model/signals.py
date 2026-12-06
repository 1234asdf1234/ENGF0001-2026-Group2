"""Raw and normalized telemetry features shared by fitting and detection."""

from dataclasses import dataclass

from .config import NAN, TRAIN
from .stats_utils import is_nan, mean_std, scale

COL_TEMP = "temperature_C.mean"
COL_DUTY = "actuators_avg.heater_pwm"
COL_ENERGY = "heater_energy_Wh"
COL_SAMPLES = "window.samples"
COL_TEMP_SP = "setpoints.temperature_C"
COL_PH = "pH.mean"
COL_ACID_PWM = "actuators_avg.acid_pwm"
COL_BASE_PWM = "actuators_avg.base_pwm"
COL_PH_SP = "setpoints.pH"


@dataclass
class Signals:
    temp: list
    duty: list
    eff: list
    temp_sp: list
    ph: list
    net_pwm: list
    ph_sp: list
    dtemp: list
    dduty: list
    dph: list
    t_err: list
    scaled: dict


def diff(values):
    out = [NAN]
    for current, previous in zip(values[1:], values[:-1]):
        out.append(NAN if is_nan(current) or is_nan(previous) else current - previous)
    return out


def build_signals(df, stats=None, effort_enabled=False):
    temp = [float(v) for v in df[COL_TEMP]]
    duty = [float(v) for v in df[COL_DUTY]]
    energy = [float(v) for v in df[COL_ENERGY]]
    samples = [float(v) for v in df[COL_SAMPLES]] if COL_SAMPLES in df.columns else [1.0] * len(temp)
    temp_sp = [float(v) for v in df[COL_TEMP_SP]] if COL_TEMP_SP in df.columns else [NAN] * len(temp)
    eff = [e / (u * k) if not (is_nan(e) or is_nan(u) or is_nan(k)) and u >= TRAIN.min_duty and k > 0 else NAN
           for e, u, k in zip(energy, duty, samples)]
    ph = [float(v) for v in df[COL_PH]] if COL_PH in df.columns else [NAN] * len(temp)
    if COL_ACID_PWM in df.columns and COL_BASE_PWM in df.columns:
        net_pwm = [float(b) - float(a) for a, b in zip(df[COL_ACID_PWM], df[COL_BASE_PWM])]
    else:
        net_pwm = [NAN] * len(temp)
    ph_sp = [float(v) for v in df[COL_PH_SP]] if COL_PH_SP in df.columns else [NAN] * len(temp)
    dtemp, dduty, dph = diff(temp), diff(duty), diff(ph)
    t_err = [NAN if is_nan(sp) or is_nan(t) else sp - t for sp, t in zip(temp_sp, temp)]
    scaled = {}
    if stats is not None:
        scaled = {
            "zdt": scale(dtemp, *stats["dtemp"]), "zdu": scale(dduty, *stats["dduty"]),
            "ze": scale(eff, *stats["eff"]), "zdph": scale(dph, *stats["dph"]),
            "znpwm": scale(net_pwm, *stats["npwm"]),
            "duty": duty, "ph": ph, "ph_sp": ph_sp, "net_pwm": net_pwm,
        }
        if effort_enabled:
            scaled.update({"zt": scale(temp, *stats["temp"]), "zu": scale(duty, *stats["duty"]),
                           "zt_err": scale(t_err, *stats["t_err"])})
    return Signals(temp, duty, eff, temp_sp, ph, net_pwm, ph_sp, dtemp, dduty, dph, t_err, scaled)


def training_stats(signals, split, effort_enabled):
    stats = {
        "dtemp": mean_std(signals.dtemp[:split], TRAIN.min_scale_dt),
        "dduty": mean_std(signals.dduty[:split], TRAIN.min_scale_du),
        "eff": mean_std(signals.eff[:split], TRAIN.min_scale_eff),
        "dph": mean_std(signals.dph[:split], TRAIN.min_scale_dph),
        "npwm": mean_std(signals.net_pwm[:split], TRAIN.min_scale_npwm),
    }
    if effort_enabled:
        stats.update({"temp": mean_std(signals.temp[:split], TRAIN.min_scale_temp),
                      "duty": mean_std(signals.duty[:split], TRAIN.min_scale_duty),
                      "t_err": mean_std(signals.t_err[:split], TRAIN.min_scale_temp)})
    return stats
