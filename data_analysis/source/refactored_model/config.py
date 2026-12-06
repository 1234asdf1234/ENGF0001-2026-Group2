"""Grouped settings and names for the multi-channel anomaly detector."""

from dataclasses import asdict, dataclass

NAN = float("nan")
HEATER_POWER_LOSS = "heater_power_loss"
THERM_VOLTAGE_BIAS = "therm_voltage_bias"
PH_OFFSET_BIAS = "ph_offset_bias"


@dataclass(frozen=True)
class TrainCfg:
    nudge0: float = 0.5
    nudge_decay: float = 0.9
    max_passes: int = 200
    stop_change: float = 1e-3
    weight_decay: float = 1e-3
    train_fraction: float = 0.7
    min_duty: float = 0.05
    min_scale_dt: float = 0.01
    min_scale_du: float = 0.01
    min_scale_eff: float = 1e-5
    min_scale_temp: float = 0.5
    min_scale_duty: float = 0.05
    min_scale_dph: float = 0.02
    min_scale_npwm: float = 0.002
    min_temp_range_for_effort: float = 0.5


@dataclass(frozen=True)
class HeaterCfg:
    quantile: float = 0.999
    floor: float = 3.0
    low_fraction: float = 0.8
    window_n: int = 6
    window_on: int = 2
    window_off_consec: int = 2


@dataclass(frozen=True)
class ThermCfg:
    step_mult: float = 5.0
    step_floor: float = 15.0


@dataclass(frozen=True)
class PhCfg:
    step_mult: float = 2.5
    step_floor: float = 12.0
    clear_mult: float = 2.5
    clear_floor: float = 20.0
    onset_gate: float = 0.0
    acid_lag_gate: float = 0.003
    overshoot_tol: float = 0.05
    deep_drop_err: float = 0.7
    strong_base_gate: float = 0.015
    clear_ph_guard: float = 1.0
    clear_weak_err: float = 0.2
    clear_positive_dose_err: float = 0.05
    clear_positive_dose_gate: float = 0.05
    heavy_base: float = 0.15
    heavy_clear_err: float = 3.0
    clear_confirm_err: float = 0.5
    clear_confirm_rows: int = 2


TRAIN = TrainCfg()
HEATER = HeaterCfg()
THERM = ThermCfg()
PH = PhCfg()


def public_settings():
    return {"train": asdict(TRAIN), "heater": asdict(HEATER), "therm": asdict(THERM), "ph": asdict(PH)}
