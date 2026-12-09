from collections import deque
import json
import threading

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

# Ephemeral inference context, detection counters, and stop event.
_context_rows: deque[dict] = deque(maxlen=DETECT_WINDOW)
_fault_counts: dict[str, int] = {}
_any_fault_rows = 0
_rows_evaluated = 0
disconnected = threading.Event()


def _reset_state() -> None:
	"""Reset detection counters and ephemeral inference context."""
	global _rows_evaluated
	global _any_fault_rows
	_context_rows.clear()
	_fault_counts.clear()
	for fault in FAULT_NAMES:
		_fault_counts[fault] = 0
	_any_fault_rows = 0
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


def _evaluate_record(record: dict) -> None:
	"""Run online detection for one unlabelled message and update detection counts."""
	global _rows_evaluated
	global _any_fault_rows

	flat = _flatten_record(record)
	_context_rows.append(flat)

	try:
		predicted_faults = detect(pd.DataFrame(_context_rows))
	except (KeyError, ValueError, TypeError, RuntimeError) as exc:
		print(f"Prediction unavailable for message #{_rows_evaluated + 1}: {exc}")
		return

	_rows_evaluated += 1

	if predicted_faults:
		_any_fault_rows += 1
		for fault in predicted_faults:
			_fault_counts[fault] = _fault_counts.get(fault, 0) + 1
		print(f"[#{_rows_evaluated}] Predicted anomaly type(s): {', '.join(predicted_faults)}")
	else:
		print(f"[#{_rows_evaluated}] Predicted anomaly type(s): none")


def print_metrics() -> None:
	"""Print total lines checked and detected count for each fault type."""
	if _rows_evaluated == 0:
		print("No messages evaluated before disconnect; no metrics to report.")
		return

	print("\n=== Detection Summary ===")
	print(f"Total lines checked: {_rows_evaluated}")
	print(f"Lines with any fault: {_any_fault_rows}")
	print("\nFaults detected by type:")
	for fault in FAULT_NAMES:
		print(f"  {fault}: {_fault_counts.get(fault, 0)}")
	for fault, count in _fault_counts.items():
		if fault not in FAULT_NAMES:
			print(f"  {fault}: {count}")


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

	# assume variable_setpoints has no labels during demonstration
	print_metrics()


if __name__ == "__main__":
	import sys

	if len(sys.argv) != 2:
		print("Usage: python demonstration.py <stream_name>")
		sys.exit(1)

	main(sys.argv[1])

