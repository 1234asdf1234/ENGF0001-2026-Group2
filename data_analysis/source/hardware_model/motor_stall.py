"""Zero-training motor stall, jam, and disconnect detector for binary stir + rpm tracking."""

from collections import deque

from .config import MotorConfig
from .telemetry import TelemetrySample


class MotorStallDetector:
	"""Detects motor stalls and jams using binary stir enable, rpm_sp, and measured rpm."""

	def __init__(self, config: MotorConfig | None = None):
		self.config = config or MotorConfig()
		self._recent_flags: deque[bool] = deque(maxlen=self.config.window_n)
		self._hard_stall_streak: int = 0
		self._consecutive_healthy: int = 0
		self._prev_rpm: float | None = None
		self._prev_rpm_sp: float | None = None
		self._prev_stir_on: bool = False
		self._grace_remaining_s: float = 0.0
		self._active: bool = False
		self._reason: str | None = None

	def reset(self) -> None:
		self._recent_flags.clear()
		self._hard_stall_streak = 0
		self._consecutive_healthy = 0
		self._prev_rpm = None
		self._prev_rpm_sp = None
		self._prev_stir_on = False
		self._grace_remaining_s = 0.0
		self._active = False
		self._reason = None

	@property
	def is_active(self) -> bool:
		return self._active

	@property
	def reason(self) -> str | None:
		return self._reason

	def _update_hysteresis(self, is_faulty: bool, candidate_reason: str | None) -> None:
		cfg = self.config
		self._recent_flags.append(is_faulty)
		if is_faulty:
			self._consecutive_healthy = 0
		else:
			self._consecutive_healthy += 1

		if not self._active and sum(self._recent_flags) >= cfg.window_on:
			self._active = True
			self._consecutive_healthy = 0
			self._reason = candidate_reason
		elif self._active:
			if is_faulty and candidate_reason is not None:
				self._reason = candidate_reason
			if self._consecutive_healthy >= cfg.window_off_consec:
				self._active = False
				self._reason = None
				self._recent_flags.clear()

	def update(self, sample: TelemetrySample) -> tuple[bool, str | None]:
		cfg = self.config

		if sample.rebooted:
			self.reset()

		rpm = sample.rpm
		rpm_sp = sample.rpm_sp
		stir_present = sample.stir is not None
		stir_on = stir_present and sample.stir > 0.0
		sp_active = rpm_sp is not None and rpm_sp > 0.0

		# If stir is reported, require stir > 0 so pre-configured rpm_sp with stir=0 won't alarm.
		motor_commanded = stir_on if stir_present else sp_active

		# Grant an unconditional spin-up grace period when stir turns on or rpm_sp steps up.
		if motor_commanded:
			prev_sp = 0.0 if self._prev_rpm_sp is None else self._prev_rpm_sp
			started_stir = stir_on and not self._prev_stir_on
			stepped_sp = sp_active and (
				prev_sp <= 0.0 or (rpm_sp - prev_sp) >= cfg.rpm_step_grace_threshold
			)
			if started_stir or stepped_sp:
				self._grace_remaining_s = cfg.spinup_grace_s
				self._hard_stall_streak = 0
				self._recent_flags.clear()
		else:
			self._grace_remaining_s = 0.0

		self._prev_rpm_sp = rpm_sp
		self._prev_stir_on = stir_on

		# Idle guard: motor intentionally commanded off.
		if not motor_commanded:
			self._recent_flags.clear()
			self._hard_stall_streak = 0
			self._consecutive_healthy = 0
			self._active = False
			self._reason = None
			self._prev_rpm = rpm
			return False, None

		if rpm is None:
			self._prev_rpm = None
			return self._active, self._reason

		accelerating = (
			self._prev_rpm is not None and (rpm - self._prev_rpm) > cfg.accel_rpm_threshold
		)

		# Hold off alarming during the startup / setpoint-step grace period.
		if self._grace_remaining_s > 0.0:
			self._grace_remaining_s = max(0.0, self._grace_remaining_s - sample.dt_s)
			self._prev_rpm = rpm
			return self._active, self._reason

		self._prev_rpm = rpm

		# Evaluate graceful hard_stall (consecutive streak) and underspeed_jam (windowed).
		if rpm <= cfg.stall_rpm_floor:
			self._hard_stall_streak += 1
			self._consecutive_healthy = 0
			if self._hard_stall_streak >= cfg.hard_stall_consecutive:
				self._active = True
				self._reason = "hard_stall"
			return self._active, self._reason

		self._hard_stall_streak = 0

		is_underspeed = (
			stir_on
			and sp_active
			and not accelerating
			and rpm < cfg.under_speed_ratio * rpm_sp
			and (rpm_sp - rpm) >= cfg.min_underspeed_error_rpm
		)
		self._update_hysteresis(is_underspeed, "underspeed_jam" if is_underspeed else None)
		return self._active, self._reason
