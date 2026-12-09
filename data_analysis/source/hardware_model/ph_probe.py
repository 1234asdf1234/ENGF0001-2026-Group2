"""Zero-training pH probe health detector (disconnect, rail, stuck-at, noisy contact)."""

from collections import deque
from statistics import median

from .config import PhProbeConfig
from .telemetry import TelemetrySample


def _mad_sigma(values) -> float:
	centre = median(values)
	return 1.4826 * median(abs(v - centre) for v in values)


class PhProbeDetector:
	"""Detects pH probe disconnects, ADC railing, frozen values, and loose/noisy contacts."""

	def __init__(self, config: PhProbeConfig | None = None):
		self.config = config or PhProbeConfig()
		self._probe_seen: bool = False
		self._null_streak: int = 0
		self._valid_streak: int = 0
		self._rail_streak: int = 0
		self._in_range_streak: int = 0
		self._stuck_streak: int = 0
		self._prev_ph: float | None = None

		self._dph_window: deque[float] = deque(maxlen=self.config.noise_window)
		self._noise_baseline: deque[float] = deque(maxlen=self.config.noise_baseline_window)
		self._noisy_flags: deque[bool] = deque(maxlen=self.config.noisy_window_n)
		self._noisy_healthy_streak: int = 0

		self._disconnect_on: bool = False
		self._rail_on: bool = False
		self._stuck_on: bool = False
		self._noisy_on: bool = False

	def reset(self) -> None:
		self._probe_seen = False
		self._null_streak = 0
		self._valid_streak = 0
		self._rail_streak = 0
		self._in_range_streak = 0
		self._stuck_streak = 0
		self._prev_ph = None
		self._dph_window.clear()
		self._noise_baseline.clear()
		self._noisy_flags.clear()
		self._noisy_healthy_streak = 0
		self._disconnect_on = False
		self._rail_on = False
		self._stuck_on = False
		self._noisy_on = False

	@property
	def active_reasons(self) -> list[str]:
		reasons = []
		if self._disconnect_on:
			reasons.append("disconnect")
		if self._rail_on:
			reasons.append("rail")
		if self._stuck_on:
			reasons.append("stuck")
		if self._noisy_on:
			reasons.append("noisy")
		return reasons

	@property
	def is_active(self) -> bool:
		return bool(self.active_reasons)

	@property
	def reason(self) -> str | None:
		reasons = self.active_reasons
		return ",".join(reasons) if reasons else None

	def _update_noisy(self, dph: float) -> None:
		cfg = self.config
		self._dph_window.append(dph)
		if len(self._dph_window) < cfg.noise_window:
			return

		diffs = list(self._dph_window)
		chatter = _mad_sigma(diffs)
		sign_flips = sum(
			1 for a, b in zip(diffs, diffs[1:]) if (a > 0 and b < 0) or (a < 0 and b > 0)
		)

		if len(self._noise_baseline) >= cfg.min_noise_baseline_samples:
			baseline = median(self._noise_baseline)
			noise_threshold = max(cfg.noise_multiplier * baseline, cfg.min_noise_mad)
		else:
			noise_threshold = cfg.min_noise_mad

		is_noisy = sign_flips >= cfg.min_sign_flips and chatter >= noise_threshold
		self._noisy_flags.append(is_noisy)

		if is_noisy:
			self._noisy_healthy_streak = 0
		else:
			self._noisy_healthy_streak += 1

		if not self._noisy_on and sum(self._noisy_flags) >= cfg.noisy_window_on:
			self._noisy_on = True
			self._noisy_healthy_streak = 0
		elif self._noisy_on and self._noisy_healthy_streak >= cfg.noisy_window_off_consec:
			self._noisy_on = False
			self._noisy_flags.clear()

		# Freeze baseline updates during noisy episodes or strong chatter.
		if not self._noisy_on and not is_noisy and sign_flips < cfg.min_sign_flips and chatter < cfg.min_noise_mad:
			self._noise_baseline.append(chatter)

	def update(self, sample: TelemetrySample) -> tuple[bool, str | None]:
		cfg = self.config

		if sample.rebooted:
			self.reset()

		ph = sample.ph

		# 1. Disconnect / null check (auto-armed once any valid pH reading has been seen).
		if ph is None:
			self._valid_streak = 0
			self._prev_ph = None
			self._stuck_streak = 0
			self._dph_window.clear()
			if (not cfg.arm_disconnect_on_first_reading) or self._probe_seen:
				self._null_streak += 1
				if self._null_streak >= cfg.null_consecutive:
					self._disconnect_on = True
			else:
				self._null_streak = 0
				self._disconnect_on = False
			return self.is_active, self.reason

		self._probe_seen = True
		self._null_streak = 0
		self._valid_streak += 1
		if self._disconnect_on and self._valid_streak >= cfg.valid_clear_consecutive:
			self._disconnect_on = False

		# 2. ADC rail / out-of-range check.
		if ph < cfg.min_valid_ph or ph > cfg.max_valid_ph:
			self._rail_streak += 1
			self._in_range_streak = 0
			if self._rail_streak >= cfg.rail_consecutive:
				self._rail_on = True
		else:
			self._rail_streak = 0
			self._in_range_streak += 1
			if self._rail_on and self._in_range_streak >= cfg.valid_clear_consecutive:
				self._rail_on = False

		# Reset diff-based checks on packet gaps so dropouts don't look stuck or noisy.
		if sample.has_gap or self._prev_ph is None:
			self._stuck_streak = 0
			self._dph_window.clear()
			self._prev_ph = ph
			return self.is_active, self.reason

		dph = ph - self._prev_ph
		self._prev_ph = ph

		# 3. Stuck-at / frozen reading check.
		if abs(dph) < cfg.stuck_eps:
			self._stuck_streak += 1
			if self._stuck_streak >= cfg.stuck_consecutive:
				self._stuck_on = True
		else:
			self._stuck_streak = 0
			self._stuck_on = False

		# 4. Noisy / loose contact check.
		self._update_noisy(dph)

		return self.is_active, self.reason
