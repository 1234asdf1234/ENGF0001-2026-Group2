"""Configuration dataclasses and fault names for the training-free hardware detector."""

from dataclasses import dataclass

THERM_VOLTAGE_BIAS = "therm_voltage_bias"
MOTOR_STALL = "motor_stall"
PH_PROBE_FAULT = "ph_probe_fault"

ALL_FAULTS = (
	THERM_VOLTAGE_BIAS,
	MOTOR_STALL,
	PH_PROBE_FAULT,
)


@dataclass(frozen=True)
class ThermistorConfig:
	"""Settings for zero-training thermistor voltage-bias step detection."""

	baseline_window: int = 60
	min_baseline_samples: int = 12
	sigma_multiplier: float = 8.0
	min_rate_c_per_s: float = 0.35
	min_step_c: float = 0.25
	setpoint_change_tol_c: float = 0.05
	min_dt_s: float = 0.05


@dataclass(frozen=True)
class MotorConfig:
	"""Settings for zero-training motor stall / jam / disconnect detection (binary stir)."""

	stall_rpm_floor: float = 10.0
	hard_stall_consecutive: int = 5
	under_speed_ratio: float = 0.65
	min_underspeed_error_rpm: float = 100.0
	accel_rpm_threshold: float = 5.0
	spinup_grace_s: float = 5.0
	rpm_step_grace_threshold: float = 100.0
	window_n: int = 6
	window_on: int = 4
	window_off_consec: int = 2


@dataclass(frozen=True)
class PhProbeConfig:
	"""Settings for zero-training pH probe disconnect / rail / stuck / noisy detection."""

	arm_disconnect_on_first_reading: bool = True
	null_consecutive: int = 3
	valid_clear_consecutive: int = 2
	min_valid_ph: float = 0.5
	max_valid_ph: float = 13.5
	rail_consecutive: int = 2
	stuck_eps: float = 1e-5
	stuck_consecutive: int = 12
	noise_window: int = 8
	noise_baseline_window: int = 60
	min_noise_baseline_samples: int = 10
	noise_multiplier: float = 4.0
	min_noise_mad: float = 0.30
	min_sign_flips: int = 3
	noisy_window_n: int = 4
	noisy_window_on: int = 2
	noisy_window_off_consec: int = 2


@dataclass(frozen=True)
class FaultConfig:
	"""Top-level configuration grouping all subsystem detector settings."""

	pwm_scale: float = 1.0  # Set to 100.0 or 255.0 if firmware sends % or 8-bit PWM
	default_dt_s: float = 1.0
	max_dt_s: float = 5.0
	thermistor: ThermistorConfig = ThermistorConfig()
	motor: MotorConfig = MotorConfig()
	ph_probe: PhProbeConfig = PhProbeConfig()
