import ast
from collections import deque
import json
import threading
from pathlib import Path

import pandas as pd
import paho.mqtt.client as mqtt

from refactored_model import detect, learn


BROKER = "engf0001.cs.ucl.ac.uk"
# default to fetching variable_setpoints, though program halts if no argument given
TOPIC = "bioreactor_sim/variable_setpoints/telemetry/summary"
# Ephemeral sliding context window required by stateless detect() for ARX lags and latches.
DETECT_WINDOW = 300

FAULT_NAMES = [
	"therm_voltage_bias",
	"heater_power_loss",
	"ph_offset_bias",
]

# Ephemeral inference context, streaming metric counters, and stop event.
_context_rows: deque[dict] = deque(maxlen=DETECT_WINDOW)
_per_fault_counts: dict[str, dict[str, int]] = {}
_overall_counts: dict[str, int] = {}
_rows_evaluated = 0
disconnected = threading.Event()


def _reset_state() -> None:
	"""Reset streaming counters and ephemeral inference context."""
	global _rows_evaluated
	_context_rows.clear()
	_per_fault_counts.clear()
	for fault in FAULT_NAMES:
		_per_fault_counts[fault] = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
	_overall_counts.clear()
	_overall_counts.update({"tp": 0, "fp": 0, "tn": 0, "fn": 0})
	_rows_evaluated = 0


def _flatten_record(record: dict, prefix: str = "") -> dict:
	"""Flatten nested JSON telemetry into dot-separated keys matching training CSV columns."""
	flat = {}
	for key, value in record.items():
		full_key = f"{prefix}.{key}" if prefix else key
		if isinstance(value, dict):
			flat.update(_flatten_record(value, full_key))
		else:
			flat[full_key] = value
	return flat


def _parse_fault_names(value):
	"""Return a list of fault names from faults.last_active values."""
	if isinstance(value, list):
		items = value
	elif isinstance(value, str):
		text = value.strip()
		if not text:
			return []
		try:
			items = json.loads(text)
		except json.JSONDecodeError:
			try:
				items = ast.literal_eval(text)
			except (ValueError, SyntaxError):
				return []
	else:
		return []

	names = []
	for item in items:
		if isinstance(item, dict):
			name = item.get("name")
			if isinstance(name, str) and name:
				names.append(name)
	return names


def _safe_div(numerator: int, denominator: int) -> float:
	return numerator / denominator if denominator else 0.0


def _update_counts(counts: dict[str, int], is_actual: bool, is_predicted: bool) -> None:
	if is_actual and is_predicted:
		counts["tp"] += 1
	elif (not is_actual) and is_predicted:
		counts["fp"] += 1
	elif (not is_actual) and (not is_predicted):
		counts["tn"] += 1
	else:
		counts["fn"] += 1


def _evaluate_record(record: dict) -> None:
	"""Run online detection for one incoming message and update streaming metrics."""
	global _rows_evaluated

	flat = _flatten_record(record)
	_context_rows.append(flat)

	try:
		predicted_faults = detect(pd.DataFrame(_context_rows))
	except (KeyError, ValueError, TypeError, RuntimeError) as exc:
		print(f"Prediction unavailable for message #{_rows_evaluated + 1}: {exc}")
		return

	actual_faults = _parse_fault_names(flat.get("faults.last_active", []))
	_rows_evaluated += 1

	for fault in FAULT_NAMES:
		_update_counts(_per_fault_counts[fault], fault in actual_faults, fault in predicted_faults)
	_update_counts(_overall_counts, len(actual_faults) > 0, len(predicted_faults) > 0)

	if predicted_faults:
		print(f"[#{_rows_evaluated}] Predicted anomaly type(s): {', '.join(predicted_faults)}")
	else:
		print(f"[#{_rows_evaluated}] Predicted anomaly type(s): none")


def print_metrics() -> None:
	"""Print streaming per-fault and overall classification metrics."""
	if _rows_evaluated == 0:
		print("No messages evaluated before disconnect; no metrics to report.")
		return

	print("\n=== Per-Fault Metrics ===")
	for fault in FAULT_NAMES:
		c = _per_fault_counts[fault]
		tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]

		precision = _safe_div(tp, tp + fp)
		recall = _safe_div(tp, tp + fn)
		specificity = _safe_div(tn, tn + fp)
		accuracy = _safe_div(tp + tn, tp + tn + fp + fn)
		f1 = _safe_div(2 * precision * recall, precision + recall) if (precision + recall) else 0.0

		print(f"\n{fault}")
		print(f"  TP={tp} FP={fp} TN={tn} FN={fn}")
		print(
			"  "
			f"precision={precision:.4f} recall={recall:.4f} "
			f"specificity={specificity:.4f} accuracy={accuracy:.4f} f1={f1:.4f}"
		)

	c = _overall_counts
	tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
	precision = _safe_div(tp, tp + fp)
	recall = _safe_div(tp, tp + fn)
	specificity = _safe_div(tn, tn + fp)
	accuracy = _safe_div(tp + tn, tp + tn + fp + fn)
	f1 = _safe_div(2 * precision * recall, precision + recall) if (precision + recall) else 0.0

	print("\n=== Overall (Any Fault) ===")
	print(f"TP={tp} FP={fp} TN={tn} FN={fn}")
	print(
		f"precision={precision:.4f} recall={recall:.4f} "
		f"specificity={specificity:.4f} accuracy={accuracy:.4f} f1={f1:.4f}"
	)
	print(f"\nRows evaluated: {_rows_evaluated}")


def on_connect(client, userdata, flags, reason_code, *extra):
	"""Subscribe once the broker connection succeeds (Paho v1/v2 compatible)."""
	is_failure = getattr(reason_code, "is_failure", reason_code != 0)
	if not is_failure:
		result, _ = client.subscribe(TOPIC)
		if result != mqtt.MQTT_ERR_SUCCESS:
			print(f"Could not subscribe to {TOPIC} (error {result}).")
			disconnected.set()
		else:
			print(f"Connected; subscribed to {TOPIC}.")
	else:
		print(f"MQTT connection was rejected (reason code {reason_code}).")
		disconnected.set()


def on_message(client, userdata, msg):
	try:
		record = json.loads(msg.payload.decode("utf-8"))
		if not isinstance(record, dict):
			raise ValueError("Expected the MQTT JSON payload to be an object")
		_evaluate_record(record)
	except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
		print(f"Ignoring invalid JSON message: {exc}")


def on_disconnect(client, userdata, *args):
	print("MQTT connection lost; shutting down.")
	disconnected.set()


def main(stream_name: str):
	global TOPIC
	_reset_state()
	disconnected.clear()

	TOPIC = f"bioreactor_sim/{stream_name}/telemetry/summary"

	# Train frozen ARX detector once from fault-free training data.
	training_path = "online_data/nofaults_large.csv"
	training_df = pd.read_csv(training_path)
	learn(training_df)

	client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
	client.on_connect = on_connect
	client.on_message = on_message
	client.on_disconnect = on_disconnect

	try:
		client.connect(BROKER, 1883, 60)
	except (OSError, mqtt.MQTTException) as exc:
		print(f"Could not connect to MQTT broker: {exc}")
		return

	try:
		while not disconnected.is_set():
			result = client.loop(timeout=1.0)
			if result != mqtt.MQTT_ERR_SUCCESS:
				print(f"MQTT network loop failed (error {result}); shutting down.")
				break
	except KeyboardInterrupt:
		print("Interrupted by user.")
	finally:
		client.disconnect()

	print_metrics()


if __name__ == "__main__":
	import sys

	if len(sys.argv) != 2:
		print("Usage: python metrics_online.py <stream_name>")
		sys.exit(1)

	main(sys.argv[1])

