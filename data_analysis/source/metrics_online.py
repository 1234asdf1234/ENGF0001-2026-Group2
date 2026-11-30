import json
import threading
import ast
from pathlib import Path

import pandas as pd
import paho.mqtt.client as mqtt

from model_multi import learn


BROKER = "engf0001.cs.ucl.ac.uk"
# default to fetching variable_setpoints, though program halts if no argument given
TOPIC = "bioreactor_sim/variable_setpoints/telemetry/summary"
MAX_ENTRIES = 100

FAULT_NAMES = [
	"therm_voltage_bias",
	"heater_power_loss",
	"ph_offset_bias",
]

# Rolling online buffer and stop event.
df = pd.DataFrame()
disconnected = threading.Event()
detector_model = None


def append_record(record: dict) -> None:
	"""Flatten one decoded JSON message and append it to the rolling DataFrame."""
	global df

	row = pd.json_normalize([record], sep=".")

	for time_col in ("window.start", "window.end"):
		if time_col in row.columns:
			row[time_col] = pd.to_datetime(row[time_col], unit="s", utc=True)

	df = pd.concat([df, row], ignore_index=True)

	if len(df) > MAX_ENTRIES:
		df = df.iloc[-MAX_ENTRIES:].reset_index(drop=True)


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


def _print_current_prediction() -> None:
	"""Run anomaly detection on current buffer and print the latest prediction."""
	if detector_model is None or len(df) == 0:
		return

	try:
		predicted_faults = detector_model(df)
	except (KeyError, ValueError, TypeError) as exc:
		print(f"Prediction unavailable for current buffer: {exc}")
		return

	if predicted_faults:
		print(f"Predicted anomaly type(s): {', '.join(predicted_faults)}")
	else:
		print("Predicted anomaly type(s): none")


def print_metrics(frame: pd.DataFrame, detector) -> None:
	"""Compute and print per-fault and overall classification metrics."""
	if len(frame) == 0:
		print("No messages received before disconnect; no metrics to report.")
		return

	if "faults.last_active" not in frame.columns:
		frame = frame.copy()
		frame["faults.last_active"] = [[] for _ in range(len(frame))]

	predicted_faults = detector.alarms(frame)
	actual_faults = [_parse_fault_names(v) for v in frame["faults.last_active"].tolist()]

	print("\n=== Per-Fault Metrics ===")
	for fault in FAULT_NAMES:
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

	# Overall any-fault binary metrics.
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
	print(f"\nRows evaluated: {len(frame)}")


def on_connect(client, userdata, flags, reason_code, *extra):
	"""Subscribe once the broker connection succeeds (Paho v1/v2 compatible)."""
	if reason_code == 0:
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
		append_record(record)
		print(f"Received and stored, now have {len(df)} entries")
		_print_current_prediction()
	except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
		print(f"Ignoring invalid JSON message: {exc}")


def on_disconnect(client, userdata, *args):
	print("MQTT connection lost; shutting down.")
	disconnected.set()


def main(stream_name: str):
	global TOPIC
	global df
	global detector_model
	df = pd.DataFrame()
	disconnected.clear()

	TOPIC = f"bioreactor_sim/{stream_name}/telemetry/summary"

	# Learn once from fault-free training data.
	training_path = Path(__file__).with_name("nofaults.csv")
	training_df = pd.read_csv(training_path)
	detector_model = learn(training_df)

	# Use the same MQTT callback API pattern as get_dataframe.py.
	client = mqtt.Client()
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

	print_metrics(df, detector_model)


if __name__ == "__main__":
	import sys

	if len(sys.argv) != 2:
		print("Usage: python metrics_online.py <stream_name>")
		sys.exit(1)

	main(sys.argv[1])

