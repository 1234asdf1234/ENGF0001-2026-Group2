"""Evaluate source/hardware_model against validation CSV datasets."""

import argparse
import ast
from pathlib import Path
import sys

import pandas as pd

from hardware_model import ALL_FAULTS, FaultConfig, create_detector

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "hw_validation_data"
DEFAULT_DATASETS = (
	"hw_nofaults.csv",
	"hw_three_faults.csv",
	"hw_variable_setpoints.csv",
	"hw_variable_setpoints_nofaults.csv",
)


def _safe_div(numerator: int, denominator: int) -> float:
	return numerator / denominator if denominator else 0.0


def _parse_actual_faults(series) -> list[list[str]]:
	actual = []
	for value in series:
		if pd.isna(value):
			actual.append([])
			continue
		items = ast.literal_eval(str(value))
		actual.append([item["name"] for item in items if isinstance(item, dict) and item.get("name")])
	return actual


def _print_binary_row(label: str, tp: int, fp: int, tn: int, fn: int) -> None:
	precision = _safe_div(tp, tp + fp)
	recall = _safe_div(tp, tp + fn)
	specificity = _safe_div(tn, tn + fp)
	accuracy = _safe_div(tp + tn, tp + tn + fp + fn)
	f1 = _safe_div(2 * precision * recall, precision + recall) if (precision + recall) else 0.0
	print(f"{label}: TP={tp}, FP={fp}, TN={tn}, FN={fn}")
	print(
		f"  precision={precision:.4f}  recall={recall:.4f}  "
		f"specificity={specificity:.4f}  accuracy={accuracy:.4f}  f1={f1:.4f}"
	)


def evaluate_csv(csv_path: Path, pwm_scale: float = 1.0) -> None:
	df = pd.read_csv(csv_path)
	if "faults.last_active" not in df.columns:
		raise ValueError(f"{csv_path} is missing required ground-truth column 'faults.last_active'")

	detector = create_detector(FaultConfig(pwm_scale=pwm_scale))
	predicted_faults = detector.detect_dataframe(df)
	actual_faults = _parse_actual_faults(df["faults.last_active"])

	print(f"\n==================== {csv_path.name} ({len(df)} rows) ====================")

	for fault in ALL_FAULTS:
		tp = fp = tn = fn = 0
		for actual, predicted in zip(actual_faults, predicted_faults):
			is_actual = fault in actual
			is_predicted = fault in predicted

			if is_actual and is_predicted:
				tp += 1
			elif (not is_actual) and is_predicted:
				fp += 1
			elif (not is_actual) and (not is_predicted):
				tn += 1
			else:
				fn += 1

		_print_binary_row(fault, tp, fp, tn, fn)

	tp = fp = tn = fn = 0
	for actual, predicted in zip(actual_faults, predicted_faults):
		has_actual = len(actual) > 0
		has_predicted = len(predicted) > 0

		if has_actual and has_predicted:
			tp += 1
		elif (not has_actual) and has_predicted:
			fp += 1
		elif (not has_actual) and (not has_predicted):
			tn += 1
		else:
			fn += 1

	print()
	_print_binary_row("Overall (Any Fault)", tp, fp, tn, fn)


def parse_args(argv=None):
	parser = argparse.ArgumentParser(
		description="Print classification metrics for source/hardware_model on validation CSVs."
	)
	parser.add_argument(
		"datasets",
		nargs="*",
		type=Path,
		help="CSV file(s) to evaluate. Defaults to all generated datasets in source/hw_validation_data/.",
	)
	parser.add_argument(
		"--pwm-scale",
		type=float,
		default=1.0,
		help="Divisor to normalize heat/stir PWM to 0..1 (default: 1.0).",
	)
	return parser.parse_args(argv)


def main(argv=None):
	args = parse_args(argv)
	paths = args.datasets or [DEFAULT_DATA_DIR / name for name in DEFAULT_DATASETS]

	missing = [p for p in paths if not p.exists()]
	if missing:
		for p in missing:
			print(f"Dataset not found: {p}")
		print("Run 'python source/generate_hardware_validation_data.py' first to generate them.")
		sys.exit(1)

	for path in paths:
		evaluate_csv(path, pwm_scale=args.pwm_scale)


if __name__ == "__main__":
	main()
