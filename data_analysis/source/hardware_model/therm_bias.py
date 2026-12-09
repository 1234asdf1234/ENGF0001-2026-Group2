"""Zero-training thermistor voltage-bias detector using rate-of-change and adaptive MAD."""

from collections import deque
from statistics import median

from .config import ThermistorConfig
from .telemetry import TelemetrySample


def _robust_location_scale(values) -> tuple[float, float]:
	centre = median(values)
	mad = median(abs(v - centre) for v in values)
	return centre, max(1.4826 * mad, 1e-6)


class ThermistorBiasDetector:
	"""Detects unphysical temperature step jumps with a bidirectional step latch."""

	def __init__(self, config: ThermistorConfig | None = None):
		self.config = config or ThermistorConfig()
		self._rate_baseline: deque[float] = deque(maxlen=self.config.baseline_window)
		self._prev_temp: float | None = None
		self._prev_temp_sp: float | None = None
		self._setpoint_cooldown: int = 0
		self._clear_cooldown: int = 0
		self._clear_sign: int = 0
		self._latched: bool = False
		self._onset_sign: int = 0
		self._reason: str | None = None

	def reset(self) -> None:
		self._rate_baseline.clear()
		self._prev_temp = None
		self._prev_temp_sp = None
		self._setpoint_cooldown = 0
		self._clear_cooldown = 0
		self._clear_sign = 0
		self._latched = False
		self._onset_sign = 0
		self._reason = None

	@property
	def is_active(self) -> bool:
		return self._latched

	@property
	def reason(self) -> str | None:
		return self._reason

	def _current_threshold(self) -> tuple[float, float]:
		cfg = self.config
		if len(self._rate_baseline) >= cfg.min_baseline_samples:
			centre, sigma = _robust_location_scale(self._rate_baseline)
			return centre, max(cfg.sigma_multiplier * sigma, cfg.min_rate_c_per_s)
		return 0.0, cfg.min_rate_c_per_s

	def update(self, sample: TelemetrySample) -> tuple[bool, str | None]:
		cfg = self.config

		if sample.rebooted:
			self.reset()

		# Track setpoint transitions so smooth controller ramps aren't misread as bias steps.
		if sample.temp_sp is not None and self._prev_temp_sp is not None:
			if abs(sample.temp_sp - self._prev_temp_sp) > cfg.setpoint_change_tol_c:
				self._setpoint_cooldown = 2
		if sample.temp_sp is not None:
			self._prev_temp_sp = sample.temp_sp

		if sample.temp is None:
			self._prev_temp = None
			return self._latched, self._reason

		if self._prev_temp is None or sample.has_gap or sample.dt_s < cfg.min_dt_s:
			self._prev_temp = sample.temp
			if self._setpoint_cooldown > 0:
				self._setpoint_cooldown -= 1
			return self._latched, self._reason

		dtemp = sample.temp - self._prev_temp
		rate = dtemp / sample.dt_s
		self._prev_temp = sample.temp

		centre, rate_threshold = self._current_threshold()
		centered_rate = rate - centre
		big_enough = abs(dtemp) >= cfg.min_step_c and abs(centered_rate) >= rate_threshold

		moving_toward_new_sp = (
			self._setpoint_cooldown > 0
			and sample.temp_sp is not None
			and abs(sample.temp - sample.temp_sp) < abs((sample.temp - dtemp) - sample.temp_sp)
		)
		if self._setpoint_cooldown > 0:
			self._setpoint_cooldown -= 1

		if not self._latched:
			# A step straddling a telemetry window boundary can split across 2 consecutive
			# samples; ignore continuation in the same clearing direction during cooldown.
			same_as_clear = self._clear_cooldown > 0 and (self._clear_sign * centered_rate) > 0
			if self._clear_cooldown > 0:
				self._clear_cooldown -= 1

			if big_enough and not moving_toward_new_sp and not same_as_clear:
				self._latched = True
				self._onset_sign = 1 if centered_rate > 0 else -1
				self._reason = "positive_step" if self._onset_sign > 0 else "negative_step"
			elif not same_as_clear and abs(centered_rate) < 0.5 * rate_threshold:
				# Freeze baseline updates on suspicious spikes so faults never contaminate sigma.
				self._rate_baseline.append(rate)
		else:
			if abs(dtemp) >= cfg.min_step_c and (self._onset_sign * centered_rate) <= -rate_threshold:
				self._clear_sign = -self._onset_sign
				self._clear_cooldown = 2
				self._latched = False
				self._onset_sign = 0
				self._reason = None

		return self._latched, self._reason
