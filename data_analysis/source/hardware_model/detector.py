"""Top-level streaming fault detector combining thermistor, motor, and pH checks."""

from dataclasses import dataclass

from .config import (
	FaultConfig,
	MOTOR_STALL,
	PH_PROBE_FAULT,
	THERM_VOLTAGE_BIAS,
)
from .motor_stall import MotorStallDetector
from .ph_probe import PhProbeDetector
from .telemetry import TelemetryNormalizer, TelemetrySample
from .therm_bias import ThermistorBiasDetector


@dataclass(frozen=True)
class DetectionResult:
	"""Structured output for a single telemetry sample."""

	faults: list[str]
	details: dict[str, str]
	sample: TelemetrySample


class BioreactorFaultDetector:
	"""Stateful O(1) zero-training anomaly detector for live hardware telemetry."""

	def __init__(self, config: FaultConfig | None = None):
		self.config = config or FaultConfig()
		self.normalizer = TelemetryNormalizer(
			pwm_scale=self.config.pwm_scale,
			default_dt_s=self.config.default_dt_s,
			max_dt_s=self.config.max_dt_s,
		)
		self.thermistor = ThermistorBiasDetector(self.config.thermistor)
		self.motor = MotorStallDetector(self.config.motor)
		self.ph_probe = PhProbeDetector(self.config.ph_probe)

	def reset(self) -> None:
		"""Clear all streaming state and online baselines."""
		self.normalizer.reset()
		self.thermistor.reset()
		self.motor.reset()
		self.ph_probe.reset()

	def step_detailed(self, record: dict) -> DetectionResult:
		"""Process one telemetry dict and return active faults plus sub-reasons."""
		sample = self.normalizer.normalize(record)
		faults: list[str] = []
		details: dict[str, str] = {}

		therm_on, therm_reason = self.thermistor.update(sample)
		if therm_on:
			faults.append(THERM_VOLTAGE_BIAS)
			if therm_reason:
				details[THERM_VOLTAGE_BIAS] = therm_reason

		motor_on, motor_reason = self.motor.update(sample)
		if motor_on:
			faults.append(MOTOR_STALL)
			if motor_reason:
				details[MOTOR_STALL] = motor_reason

		ph_on, ph_reason = self.ph_probe.update(sample)
		if ph_on:
			faults.append(PH_PROBE_FAULT)
			if ph_reason:
				details[PH_PROBE_FAULT] = ph_reason

		return DetectionResult(faults=faults, details=details, sample=sample)

	def step(self, record: dict) -> list[str]:
		"""Process one telemetry dict and return the list of active fault names."""
		return self.step_detailed(record).faults

	def detect_stream(self, records) -> list[list[str]]:
		"""Reset state and evaluate an iterable of telemetry dicts in order."""
		self.reset()
		return [self.step(record) for record in records]

	def detect_dataframe(self, df) -> list[list[str]]:
		"""Reset state and evaluate every row of a pandas DataFrame."""
		return self.detect_stream(df.to_dict(orient="records"))


def create_detector(config: FaultConfig | None = None) -> BioreactorFaultDetector:
	"""Create a ready-to-use zero-training bioreactor fault detector."""
	return BioreactorFaultDetector(config=config)
