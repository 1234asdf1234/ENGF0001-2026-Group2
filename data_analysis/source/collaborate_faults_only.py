import argparse
from collections import Counter
import json
import os
import ssl
import sys
import threading
from pathlib import Path

import paho.mqtt.client as mqtt

from hardware_model import (
	ALL_FAULTS,
	BioreactorFaultDetector,
	FaultConfig,
	create_detector,
)

BROKER = "sf6fce64.ala.eu-central-1.emqxsl.com"
PORT = 8883

USERNAME = "logger"
PASSWD = "cseee02logger"

CA_CERT = os.environ.get("EMQX_CA_CERT", str(Path(__file__).with_name("emqxsl-ca.crt")))

TOPIC = "bioreactor/cseee02/telemetry"

# Streaming detector, session statistics, and shutdown event.
state_lock = threading.Lock()
disconnected = threading.Event()
detector: BioreactorFaultDetector | None = None
_messages_processed = 0
_active_messages = 0
_any_fault_messages = 0
_fault_counts: Counter[str] = Counter()
_detail_counts: Counter[str] = Counter()


def _reset_session(pwm_scale: float = 1.0) -> None:
	"""Initialize a fresh zero-training hardware detector and reset counters."""
	global detector
	global _messages_processed
	global _active_messages
	global _any_fault_messages

	with state_lock:
		detector = create_detector(FaultConfig(pwm_scale=pwm_scale))
		_messages_processed = 0
		_active_messages = 0
		_any_fault_messages = 0
		_fault_counts.clear()
		_detail_counts.clear()


def _format_reason_code(reason_code) -> str:
	"""Format a Paho v2 ReasonCode (or v1 integer rc) with both name and numeric value."""
	value = getattr(reason_code, "value", None)
	if value is not None:
		return f"{reason_code} (value={value})"
	return str(reason_code)


def _is_failure(reason_code) -> bool:
	"""Return True if a Paho v2 ReasonCode or v1 int rc represents failure."""
	is_failure = getattr(reason_code, "is_failure", None)
	if is_failure is not None:
		return bool(is_failure)
	return reason_code != 0


def _build_tls_client(
	ca_cert: str | None = CA_CERT,
	username: str | None = USERNAME,
	password: str | None = PASSWD,
) -> mqtt.Client:
	"""Create a Paho v2 MQTT client configured with TLS and authentication for EMQX."""
	client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
	if username is not None:
		client.username_pw_set(username, password)
	client.tls_set(
		ca_certs=ca_cert,
		tls_version=ssl.PROTOCOL_TLS_CLIENT,
	)
	return client


def process_record(record: dict, raw_line: str | None = None) -> None:
	"""Run O(1) online detection on one telemetry record and print only faulty lines."""
	global _messages_processed
	global _active_messages
	global _any_fault_messages

	with state_lock:
		if detector is None:
			return
		result = detector.step_detailed(record)
		_messages_processed += 1
		msg_num = _messages_processed
		if result.sample.system_active:
			_active_messages += 1
		if result.faults:
			_any_fault_messages += 1
			for fault in result.faults:
				_fault_counts[fault] += 1
				detail = result.details.get(fault)
				if detail:
					_detail_counts[f"{fault}:{detail}"] += 1

	if result.faults:
		seq_tag = f" seq={result.sample.seq}" if result.sample.seq is not None else ""
		state_tag = "" if result.sample.system_active else " [standby]"
		formatted = [
			f"{fault} ({result.details[fault]})" if fault in result.details else fault
			for fault in result.faults
		]
		line = raw_line if raw_line is not None else json.dumps(record)
		print(f"[#{msg_num}{seq_tag}]{state_tag} Fault(s): {', '.join(formatted)} | {line}")


def print_summary() -> None:
	"""Print session-wide online detection summary on shutdown."""
	with state_lock:
		total = _messages_processed
		active = _active_messages
		any_fault = _any_fault_messages
		fault_counts = dict(_fault_counts)
		detail_counts = dict(_detail_counts)

	if total == 0:
		print("No messages received before disconnect; no summary to report.")
		return

	print("\n=== Hardware Fault Detection Summary ===")
	print(f"Messages processed: {total} (active: {active}, standby: {total - active})")
	print(f"Messages with any fault: {any_fault} ({100.0 * any_fault / total:.2f}%)")
	print("\nPer-Fault Counts:")
	for fault in ALL_FAULTS:
		count = fault_counts.get(fault, 0)
		print(f"  {fault}: {count}")
	if detail_counts:
		print("\nDetailed Sub-Reasons:")
		for key, count in sorted(detail_counts.items()):
			print(f"  {key}: {count}")


def on_connect(client, userdata, connect_flags, reason_code, properties):
	"""Subscribe once the broker connection succeeds (Paho v2 callback API)."""
	if not _is_failure(reason_code):
		result, _ = client.subscribe(TOPIC)
		if result != mqtt.MQTT_ERR_SUCCESS:
			print(f"Could not queue subscription to {TOPIC} (error {result}).")
			disconnected.set()
			client.disconnect()
		else:
			print(
				f"Connected to {BROKER}:{PORT} (reason_code={_format_reason_code(reason_code)}); "
				f"subscribing to {TOPIC}..."
			)
	else:
		print(f"MQTT connection rejected: reason_code={_format_reason_code(reason_code)}")
		disconnected.set()
		client.disconnect()


def on_subscribe(client, userdata, mid, reason_code_list, properties):
	"""Verify broker SUBACK granted access to the topic (catches EMQX ACL rejections)."""
	failed = [rc for rc in reason_code_list if _is_failure(rc)]
	if failed:
		codes = ", ".join(_format_reason_code(rc) for rc in failed)
		print(f"Broker rejected subscription to {TOPIC}: reason_code={codes}")
		disconnected.set()
		client.disconnect()
	else:
		granted = ", ".join(_format_reason_code(rc) for rc in reason_code_list)
		print(f"Subscribed to {TOPIC} (granted: {granted}).")


def on_connect_fail(client, userdata):
	"""Log failed transport/TLS reconnect attempts."""
	if not disconnected.is_set():
		print(f"MQTT transport/TLS connection to {BROKER}:{PORT} failed; will retry...")


def on_message(client, userdata, msg):
	try:
		raw_line = msg.payload.decode("utf-8")
		record = json.loads(raw_line)
		if not isinstance(record, dict):
			raise ValueError("Expected the MQTT JSON payload to be an object")
		process_record(record, raw_line=raw_line)
	except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
		print(f"Ignoring invalid JSON message: {exc}")


def on_disconnect(client, userdata, disconnect_flags, reason_code, properties):
	"""Log disconnects; allow Paho auto-reconnect on unexpected mid-stream drops."""
	if disconnected.is_set():
		return
	print(
		f"MQTT connection lost (reason_code={_format_reason_code(reason_code)}); "
		"attempting automatic reconnect..."
	)


def test_connection(
	broker: str = BROKER,
	port: int = PORT,
	topic: str = TOPIC,
	ca_cert: str | None = CA_CERT,
	timeout: float = 10.0,
) -> dict:
	"""Test TLS connection and subscription to EMQX, printing reason_code on failure."""
	done = threading.Event()
	result = {
		"ok": False,
		"connect_reason_code": None,
		"subscribe_reason_codes": [],
		"disconnect_reason_code": None,
		"error": None,
	}

	def _on_connect(client, userdata, connect_flags, reason_code, properties):
		result["connect_reason_code"] = reason_code
		if _is_failure(reason_code):
			result["error"] = f"CONNACK rejected: {_format_reason_code(reason_code)}"
			print(f"[TEST] Connection failed — CONNACK reason_code={_format_reason_code(reason_code)}")
			done.set()
			return

		print(f"[TEST] CONNACK succeeded — reason_code={_format_reason_code(reason_code)}")
		sub_err, _ = client.subscribe(topic)
		if sub_err != mqtt.MQTT_ERR_SUCCESS:
			result["error"] = f"Subscribe send error: {sub_err}"
			print(f"[TEST] Could not send SUBSCRIBE for {topic} (error {sub_err}).")
			done.set()

	def _on_subscribe(client, userdata, mid, reason_code_list, properties):
		result["subscribe_reason_codes"] = list(reason_code_list)
		failed = [rc for rc in reason_code_list if _is_failure(rc)]
		if failed:
			codes = ", ".join(_format_reason_code(rc) for rc in failed)
			result["error"] = f"SUBACK rejected: {codes}"
			print(f"[TEST] Subscription failed — SUBACK reason_code={codes}")
		else:
			granted = ", ".join(_format_reason_code(rc) for rc in reason_code_list)
			result["ok"] = True
			print(f"[TEST] Subscription succeeded for {topic} — SUBACK reason_code={granted}")
		done.set()

	def _on_disconnect(client, userdata, disconnect_flags, reason_code, properties):
		result["disconnect_reason_code"] = reason_code
		if not done.is_set():
			result["error"] = f"Disconnected before completion: {_format_reason_code(reason_code)}"
			print(f"[TEST] Disconnected — reason_code={_format_reason_code(reason_code)}")
			done.set()

	def _on_connect_fail(client, userdata):
		if not done.is_set():
			result["error"] = f"TCP/TLS connection to {broker}:{port} failed before CONNACK"
			print(f"[TEST] {result['error']}")
			done.set()

	print(f"[TEST] Connecting with TLS to {broker}:{port} (topic={topic}, ca_cert={ca_cert or 'system default'})...")
	client = _build_tls_client(ca_cert=ca_cert)
	client.on_connect = _on_connect
	client.on_subscribe = _on_subscribe
	client.on_disconnect = _on_disconnect
	client.on_connect_fail = _on_connect_fail

	try:
		client.connect(broker, port, keepalive=60)
	except (ssl.SSLError, OSError, mqtt.MQTTException) as exc:
		result["error"] = f"{type(exc).__name__}: {exc}"
		print(f"[TEST] Connection raised {result['error']}")
		return result

	client.loop_start()
	try:
		if not done.wait(timeout=timeout):
			result["error"] = f"Timed out after {timeout:.1f}s waiting for broker response"
			print(f"[TEST] {result['error']}")
	finally:
		client.disconnect()
		client.loop_stop()

	return result


def parse_args(argv=None):
	parser = argparse.ArgumentParser(
		description="Listen to an EMQX TLS MQTT telemetry stream and print faulty lines only."
	)
	parser.add_argument("--broker", default=BROKER, help=f"MQTT broker hostname (default: {BROKER})")
	parser.add_argument("--port", type=int, default=PORT, help=f"MQTT TLS port (default: {PORT})")
	parser.add_argument("--topic", default=TOPIC, help=f"MQTT topic to subscribe to (default: {TOPIC})")
	parser.add_argument(
		"--ca-cert",
		default=CA_CERT,
		help=f"Path to EMQX CA certificate file (default: {CA_CERT}).",
	)
	parser.add_argument(
		"--pwm-scale",
		type=float,
		default=1.0,
		help="Divisor to normalize heat/stir PWM to 0..1 (e.g. 1.0, 100.0, or 255.0; default: 1.0).",
	)
	parser.add_argument(
		"--test-connection",
		action="store_true",
		help="Test the EMQX TLS connection and subscription, printing reason_code on failure, then exit.",
	)
	parser.add_argument(
		"--timeout",
		type=float,
		default=10.0,
		help="Timeout in seconds for --test-connection (default: 10.0).",
	)
	return parser.parse_args(argv)


def main(argv=None):
	global BROKER
	global PORT
	global TOPIC
	global CA_CERT

	args = parse_args(argv)
	BROKER = args.broker
	PORT = args.port
	TOPIC = args.topic
	CA_CERT = args.ca_cert

	if args.test_connection:
		res = test_connection(
			broker=BROKER,
			port=PORT,
			topic=TOPIC,
			ca_cert=CA_CERT,
			timeout=args.timeout,
		)
		sys.exit(0 if res["ok"] else 1)

	_reset_session(pwm_scale=args.pwm_scale)
	disconnected.clear()

	client = _build_tls_client(ca_cert=CA_CERT)
	client.reconnect_delay_set(min_delay=1, max_delay=30)
	client.on_connect = on_connect
	client.on_subscribe = on_subscribe
	client.on_connect_fail = on_connect_fail
	client.on_message = on_message
	client.on_disconnect = on_disconnect

	try:
		client.connect(BROKER, PORT, keepalive=60)
	except (ssl.SSLError, OSError, mqtt.MQTTException) as exc:
		print(f"Could not connect to MQTT broker {BROKER}:{PORT}: {exc}")
		return

	client.loop_start()
	try:
		while not disconnected.is_set():
			disconnected.wait(timeout=0.5)
	except KeyboardInterrupt:
		print("Interrupted by user.")
	finally:
		disconnected.set()
		client.disconnect()
		client.loop_stop()

	print_summary()


if __name__ == "__main__":
	main()
