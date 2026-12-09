"""Generate synthetic EMQX-schema validation datasets for source/hardware_model.

Mimics the structure of nofaults_large.csv, three_faults_large.csv, and
variable_setpoints_large.csv while matching the live hardware JSON attributes:
    seq, ts, temp, temp_sp, ph, rpm, rpm_sp, heat, stir
plus ground-truth columns (faults.last_active, faults.detail) for benchmarking.

Usage:
    python source/generate_hardware_validation_data.py --length 2000
    python source/generate_hardware_validation_data.py --length 5000 --validate
"""

import argparse
import ast
from dataclasses import dataclass
import math
from pathlib import Path
import random

import pandas as pd

from hardware_model import (
	ALL_FAULTS,
	MOTOR_STALL,
	PH_PROBE_FAULT,
	THERM_VOLTAGE_BIAS,
	create_detector,
)


@dataclass(frozen=True)
class FaultEpisode:
	fault: str
	subtype: str
	start: int
	end: int  # exclusive
	magnitude: float = 0.0


def _schedule_setpoints(length: int, variable: bool, rng: random.Random):
	"""Build per-row (temp_sp, ph_sp, rpm_sp) trajectories."""
	if not variable:
		return (
			[30.0] * length,
			[5.0] * length,
			[1000.0] * length,
		)

	temp_choices = [25.0, 26.0, 30.0, 34.0, 35.0]
	ph_choices = [3.5, 4.5, 5.0, 6.0]
	rpm_choices = [500.0, 750.0, 900.0, 1000.0, 1050.0]

	temp_sp: list[float] = []
	ph_sp: list[float] = []
	rpm_sp: list[float] = []

	cur_t = 30.0
	cur_ph = 5.0
	cur_rpm = 900.0

	# Change setpoints roughly every ~25% of the dataset (at least every 200-800 rows).
	segment_t = max(150, min(800, length // 4))
	segment_ph = max(120, min(600, length // 5))
	segment_rpm = max(120, min(500, length // 5))

	idle_windows: set[int] = set()
	if length >= 400:
		# Include a short intentional stirrer-off pause to verify idle gating.
		pause_start = min(length - 40, max(80, length // 6))
		for idx in range(pause_start, min(length, pause_start + 15)):
			idle_windows.add(idx)

	for i in range(length):
		if i > 0 and i % segment_t == 0:
			cur_t = rng.choice([v for v in temp_choices if v != cur_t])
		if i > 0 and i % segment_ph == 0:
			cur_ph = rng.choice([v for v in ph_choices if v != cur_ph])
		if i > 0 and i % segment_rpm == 0:
			cur_rpm = rng.choice([v for v in rpm_choices if v != cur_rpm])

		temp_sp.append(cur_t)
		ph_sp.append(cur_ph)
		rpm_sp.append(0.0 if i in idle_windows else cur_rpm)

	return temp_sp, ph_sp, rpm_sp


def _schedule_faults(
	length: int,
	rpm_sp: list[float],
	temp_sp: list[float],
	rng: random.Random,
) -> list[FaultEpisode]:
	"""Schedule non-overlapping episodes across all three hardware faults."""
	warmup = min(40, max(15, length // 10))
	cooldown = 25
	if length <= warmup + 40:
		return []

	# Target ~15-18% active rows per fault (matching three_faults_large.csv).
	episodes: list[FaultEpisode] = []
	ph_subtypes = ["disconnect", "rail", "stuck", "noisy"]
	motor_subtypes = ["hard_stall", "underspeed_jam"]
	therm_subtypes = ["negative_step", "positive_step"]

	# Build a balanced sequence of fault types across the timeline.
	cursor = warmup
	step_idx = 0
	min_dur = max(18, min(30, length // 25))
	max_dur = max(min_dur + 5, min(65, length // 10))

	while cursor + min_dur + cooldown < length:
		fault = ALL_FAULTS[step_idx % len(ALL_FAULTS)]
		dur = rng.randint(min_dur, min(max_dur, length - cursor - cooldown))

		# Avoid placing motor_stall across intentional rpm_sp == 0 pauses or spin-ups.
		if fault == MOTOR_STALL:
			if any(rpm_sp[k] <= 0.0 for k in range(max(0, cursor - 5), min(length, cursor + dur))):
				cursor += 20
				continue

		# Avoid starting/ending therm_voltage_bias on the exact row of a temp_sp step.
		if fault == THERM_VOLTAGE_BIAS:
			sp_changed = (
				(cursor > 0 and temp_sp[cursor] != temp_sp[cursor - 1])
				or (cursor + dur < length and temp_sp[cursor + dur] != temp_sp[cursor + dur - 1])
			)
			if sp_changed:
				cursor += 5
				continue

		if fault == THERM_VOLTAGE_BIAS:
			subtype = therm_subtypes[(step_idx // len(ALL_FAULTS)) % len(therm_subtypes)]
			mag = rng.uniform(1.8, 4.8) * (-1.0 if subtype == "negative_step" else 1.0)
		elif fault == MOTOR_STALL:
			subtype = motor_subtypes[(step_idx // len(ALL_FAULTS)) % len(motor_subtypes)]
			mag = 0.0 if subtype == "hard_stall" else rng.uniform(0.30, 0.50)
		else:
			subtype = ph_subtypes[(step_idx // len(ALL_FAULTS)) % len(ph_subtypes)]
			if subtype == "rail":
				mag = rng.choice([rng.uniform(0.0, 0.2), rng.uniform(13.8, 14.5)])
			elif subtype == "noisy":
				mag = rng.uniform(0.65, 1.15)
			else:
				mag = 0.0

		episodes.append(FaultEpisode(fault=fault, subtype=subtype, start=cursor, end=cursor + dur, magnitude=mag))
		cursor += dur + rng.randint(cooldown, cooldown + 25)
		step_idx += 1

	return episodes


def generate_dataset(
	length: int,
	include_faults: bool,
	variable_setpoints: bool,
	seed: int = 42,
) -> pd.DataFrame:
	"""Simulate a hardware-schema bioreactor telemetry dataset of arbitrary length."""
	if length < 1:
		raise ValueError("length must be >= 1")

	rng = random.Random(seed)
	temp_sp_list, ph_sp_list, rpm_sp_list = _schedule_setpoints(length, variable_setpoints, rng)
	episodes = (
		_schedule_faults(length, rpm_sp_list, temp_sp_list, rng) if include_faults else []
	)

	# Index episodes by row for fast lookup.
	active_by_row: list[list[FaultEpisode]] = [[] for _ in range(length)]
	for ep in episodes:
		for i in range(ep.start, ep.end):
			active_by_row[i].append(ep)

	# Initial physical state aligned with nofaults_large.csv.
	temp_true = temp_sp_list[0]
	ph_true = ph_sp_list[0]
	rpm_true = rpm_sp_list[0]
	heat_on = 0
	stuck_ph_value: float | None = None
	ts_ms = 1000

	rows = []
	for i in range(length):
		t_sp = temp_sp_list[i]
		p_sp = ph_sp_list[i]
		r_sp = rpm_sp_list[i]
		active_eps = active_by_row[i]

		therm_ep = next((e for e in active_eps if e.fault == THERM_VOLTAGE_BIAS), None)
		motor_ep = next((e for e in active_eps if e.fault == MOTOR_STALL), None)
		ph_ep = next((e for e in active_eps if e.fault == PH_PROBE_FAULT), None)

		# 1. Temperature dynamics (slow liquid thermal inertia + binary heater relay).
		bias = therm_ep.magnitude if therm_ep is not None else 0.0
		perceived_temp = temp_true + bias

		if perceived_temp < t_sp - 0.05:
			heat_on = 1
		elif perceived_temp > t_sp + 0.05:
			heat_on = 0

		# Gentle thermal ramp (~0.06-0.09 C/s toward perceived setpoint) + ambient cooling.
		temp_error = t_sp - perceived_temp
		delta_t = max(-0.08, min(0.08, 0.05 * temp_error)) + rng.gauss(0.0, 0.012)
		temp_true += delta_t
		temp_obs = round(temp_true + bias + rng.gauss(0.0, 0.008), 4)

		# 2. Motor / stirrer dynamics (binary stir enable + 1st-order spin-up/down).
		stir_on = 1 if r_sp > 0.0 else 0
		if motor_ep is not None:
			if motor_ep.subtype == "hard_stall":
				target_rpm = 0.0
			else:
				target_rpm = r_sp * motor_ep.magnitude
		else:
			target_rpm = r_sp

		rpm_true += 0.55 * (target_rpm - rpm_true)
		rpm_noise = rng.gauss(0.0, 4.5) if target_rpm > 0.0 else 0.0
		rpm_obs = round(max(0.0, rpm_true + rpm_noise), 2)

		# 3. pH dynamics (smooth tracking toward pH setpoint + probe fault injection).
		ph_true += max(-0.06, min(0.06, 0.08 * (p_sp - ph_true))) + rng.gauss(0.0, 0.025)
		ph_obs: float | None
		if ph_ep is not None:
			if ph_ep.subtype == "disconnect":
				ph_obs = None
				stuck_ph_value = None
			elif ph_ep.subtype == "rail":
				ph_obs = round(ph_ep.magnitude + rng.gauss(0.0, 0.01), 4)
				stuck_ph_value = None
			elif ph_ep.subtype == "stuck":
				if stuck_ph_value is None:
					stuck_ph_value = round(ph_true, 4)
				ph_obs = stuck_ph_value
			else:  # noisy loose BNC contact
				sign = 1.0 if (i % 2 == 0) else -1.0
				ph_obs = round(ph_true + sign * ph_ep.magnitude + rng.gauss(0.0, 0.15), 4)
				stuck_ph_value = None
		else:
			stuck_ph_value = None
			ph_obs = round(ph_true, 4)

		# Ground-truth labels formatted identically to existing datasets.
		last_active = [{"name": ep.fault, "id": None} for ep in active_eps]
		details = ",".join(f"{ep.fault}:{ep.subtype}" for ep in active_eps)

		rows.append(
			{
				"seq": i + 1,
				"ts": ts_ms,
				"temp": temp_obs,
				"temp_sp": t_sp,
				"ph": ph_obs,
				"rpm": rpm_obs,
				"rpm_sp": r_sp,
				"heat": heat_on,
				"stir": stir_on,
				"faults.last_active": str(last_active),
				"faults.detail": details,
			}
		)
		ts_ms += 1000 + rng.randint(-10, 10)

	return pd.DataFrame(rows)


def _safe_div(num: int, den: int) -> float:
	return num / den if den else 0.0


def validate_dataset(df: pd.DataFrame, label: str) -> None:
	"""Run hardware_model over a generated dataset and print per-fault metrics."""
	detector = create_detector()
	predicted_all = detector.detect_dataframe(df)
	actual_all = [
		[item["name"] for item in ast.literal_eval(v)]
		for v in df["faults.last_active"].tolist()
	]

	print(f"\n=== Validation: {label} ({len(df)} rows) ===")
	for fault in ALL_FAULTS:
		tp = fp = tn = fn = 0
		for actual, pred in zip(actual_all, predicted_all):
			a = fault in actual
			p = fault in pred
			if a and p:
				tp += 1
			elif (not a) and p:
				fp += 1
			elif (not a) and (not p):
				tn += 1
			else:
				fn += 1
		prec = _safe_div(tp, tp + fp)
		rec = _safe_div(tp, tp + fn)
		f1 = _safe_div(2 * prec * rec, prec + rec) if (prec + rec) else 0.0
		print(
			f"  {fault:20s}: TP={tp:4d} FP={fp:4d} TN={tn:4d} FN={fn:4d} "
			f"(P={prec:.4f} R={rec:.4f} F1={f1:.4f})"
		)


def parse_args(argv=None):
	default_out = Path(__file__).resolve().parent / "hw_validation_data"
	parser = argparse.ArgumentParser(
		description="Generate synthetic validation CSV datasets for source/hardware_model."
	)
	parser.add_argument(
		"-n",
		"--length",
		type=int,
		default=2000,
		help="Number of rows per generated dataset (default: 2000).",
	)
	parser.add_argument(
		"-o",
		"--output-dir",
		type=Path,
		default=default_out,
		help=f"Directory to write generated CSV files (default: {default_out}).",
	)
	parser.add_argument(
		"--seed",
		type=int,
		default=42,
		help="Random seed for reproducible generation (default: 42).",
	)
	parser.add_argument(
		"--validate",
		action="store_true",
		help="Immediately benchmark hardware_model against all generated datasets.",
	)
	return parser.parse_args(argv)


def main(argv=None):
	args = parse_args(argv)
	args.output_dir.mkdir(parents=True, exist_ok=True)

	specs = [
		("hw_nofaults.csv", False, False, args.seed),
		("hw_three_faults.csv", True, False, args.seed + 1),
		("hw_variable_setpoints.csv", True, True, args.seed + 2),
		("hw_variable_setpoints_nofaults.csv", False, True, args.seed + 3),
	]

	for filename, include_faults, var_sp, seed in specs:
		df = generate_dataset(
			length=args.length,
			include_faults=include_faults,
			variable_setpoints=var_sp,
			seed=seed,
		)
		out_path = args.output_dir / filename
		df.to_csv(out_path, index=False)
		print(f"Wrote {out_path} ({len(df)} rows)")
		if args.validate:
			validate_dataset(df, filename)


if __name__ == "__main__":
	main()
