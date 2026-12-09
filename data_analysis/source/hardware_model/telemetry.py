"""Telemetry parsing, null safety, sequence-gap tracking, and idle detection."""

from dataclasses import dataclass
import math


def to_optional_float(value) -> float | None:
	"""Convert numeric-like values to float, returning None for null/NaN/invalid values."""
	if value is None or isinstance(value, bool):
		return None
	try:
		number = float(value)
	except (TypeError, ValueError):
		return None
	if math.isnan(number) or math.isinf(number):
		return None
	return number


def to_optional_int(value) -> int | None:
	"""Convert integer-like values to int, returning None for null/NaN/invalid values."""
	number = to_optional_float(value)
	if number is None:
		return None
	return int(number)


def _first_present(record: dict, keys: tuple[str, ...]):
	for key in keys:
		if key in record:
			return record[key]
	return None


@dataclass(frozen=True)
class TelemetrySample:
	"""Normalized single-step telemetry record consumed by all hardware detectors."""

	seq: int | None
	ts_ms: float | None
	dt_s: float
	has_gap: bool
	rebooted: bool
	system_active: bool
	temp: float | None
	temp_sp: float | None
	ph: float | None
	rpm: float | None
	rpm_sp: float | None
	heat: float | None
	stir: float | None


class TelemetryNormalizer:
	"""Converts raw EMQX (or legacy simulator) dicts into TelemetrySample objects."""

	def __init__(self, pwm_scale: float = 1.0, default_dt_s: float = 1.0, max_dt_s: float = 5.0):
		self.pwm_scale = pwm_scale if pwm_scale > 0 else 1.0
		self.default_dt_s = default_dt_s
		self.max_dt_s = max_dt_s
		self._prev_seq: int | None = None
		self._prev_ts_ms: float | None = None

	def reset(self) -> None:
		self._prev_seq = None
		self._prev_ts_ms = None

	def normalize(self, record: dict) -> TelemetrySample:
		seq = to_optional_int(_first_present(record, ("seq",)))
		ts_ms = to_optional_float(_first_present(record, ("ts", "ts_ms")))

		temp = to_optional_float(_first_present(record, ("temp", "temperature_C.mean")))
		temp_sp = to_optional_float(_first_present(record, ("temp_sp", "setpoints.temperature_C")))
		ph = to_optional_float(_first_present(record, ("ph", "pH.mean")))
		rpm = to_optional_float(_first_present(record, ("rpm", "rpm.mean")))
		rpm_sp = to_optional_float(_first_present(record, ("rpm_sp", "setpoints.rpm")))

		raw_heat = to_optional_float(_first_present(record, ("heat", "actuators_avg.heater_pwm")))
		raw_stir = to_optional_float(_first_present(record, ("stir", "actuators_avg.motor_pwm")))
		heat = None if raw_heat is None else raw_heat / self.pwm_scale
		stir = None if raw_stir is None else raw_stir / self.pwm_scale

		rebooted = False
		has_gap = False

		if seq is not None and self._prev_seq is not None:
			if seq <= self._prev_seq:
				rebooted = True
			elif seq > self._prev_seq + 1:
				has_gap = True

		dt_s = self.default_dt_s
		if ts_ms is not None and self._prev_ts_ms is not None:
			delta_ms = ts_ms - self._prev_ts_ms
			if delta_ms <= 0:
				rebooted = True
			else:
				dt_s = delta_ms / 1000.0
				if dt_s > self.max_dt_s:
					has_gap = True

		if seq is not None:
			self._prev_seq = seq
		if ts_ms is not None:
			self._prev_ts_ms = ts_ms

		system_active = (
			(temp_sp is not None)
			or (rpm_sp is not None and rpm_sp > 0.0)
			or (heat is not None and heat > 0.0)
			or (stir is not None and stir > 0.0)
		)

		return TelemetrySample(
			seq=seq,
			ts_ms=ts_ms,
			dt_s=dt_s,
			has_gap=has_gap,
			rebooted=rebooted,
			system_active=system_active,
			temp=temp,
			temp_sp=temp_sp,
			ph=ph,
			rpm=rpm,
			rpm_sp=rpm_sp,
			heat=heat,
			stir=stir,
		)
