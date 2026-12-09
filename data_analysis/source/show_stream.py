import argparse
import json
import os
import ssl
import sys
import threading
from pathlib import Path

import paho.mqtt.client as mqtt

BROKER = "sf6fce64.ala.eu-central-1.emqxsl.com"
PORT = 8883

USERNAME = "logger"
PASSWD = "cseee02logger"

CA_CERT = os.environ.get("EMQX_CA_CERT", str(Path(__file__).with_name("emqxsl-ca.crt")))

TOPIC = "bioreactor/cseee02/telemetry"

disconnected = threading.Event()
message_count = 0
pretty_output = False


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
	"""Verify broker SUBACK granted access to the topic."""
	failed = [rc for rc in reason_code_list if _is_failure(rc)]
	if failed:
		codes = ", ".join(_format_reason_code(rc) for rc in failed)
		print(f"Broker rejected subscription to {TOPIC}: reason_code={codes}")
		disconnected.set()
		client.disconnect()
	else:
		granted = ", ".join(_format_reason_code(rc) for rc in reason_code_list)
		print(f"Subscribed to {TOPIC} (granted: {granted}). Waiting for messages...")


def on_connect_fail(client, userdata):
	"""Log failed transport/TLS reconnect attempts."""
	if not disconnected.is_set():
		print(f"MQTT transport/TLS connection to {BROKER}:{PORT} failed; will retry...")


def on_message(client, userdata, msg):
	global message_count
	message_count += 1
	try:
		text = msg.payload.decode("utf-8")
	except UnicodeDecodeError:
		print(f"[{message_count}] {msg.topic} (binary {len(msg.payload)} B): {msg.payload!r}")
		return

	if pretty_output:
		try:
			parsed = json.loads(text)
			formatted = json.dumps(parsed, indent=2)
			print(f"[{message_count}] {msg.topic}:\n{formatted}")
			return
		except json.JSONDecodeError:
			pass

	print(f"[{message_count}] {msg.topic}: {text}")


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
		description="Listen to the EMQX TLS MQTT stream and print received messages."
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
		"--pretty",
		action="store_true",
		help="Pretty-print JSON payloads with indentation.",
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
	global message_count
	global pretty_output

	args = parse_args(argv)
	BROKER = args.broker
	PORT = args.port
	TOPIC = args.topic
	CA_CERT = args.ca_cert
	pretty_output = args.pretty
	message_count = 0
	disconnected.clear()

	if args.test_connection:
		res = test_connection(
			broker=BROKER,
			port=PORT,
			topic=TOPIC,
			ca_cert=CA_CERT,
			timeout=args.timeout,
		)
		sys.exit(0 if res["ok"] else 1)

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
		print(f"\nInterrupted by user after {message_count} message(s).")
	finally:
		disconnected.set()
		client.disconnect()
		client.loop_stop()


if __name__ == "__main__":
	main()
