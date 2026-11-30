"somehow more resilient"

import ctypes
import json
import os
import sys
import threading
import time
from collections import deque

import pandas as pd
import paho.mqtt.client as mqtt

BROKER = "engf0001.cs.ucl.ac.uk"
MAX_ENTRIES = 10000
SAVE_EVERY = 500  # Checkpoint to CSV every 500 messages

records = deque(maxlen=MAX_ENTRIES)
total_received = 0
target_reached = threading.Event()
lock = threading.Lock()


def prevent_windows_sleep(enable: bool = True) -> None:
    """Prevent Windows from sleeping while the script runs."""
    if os.name == "nt":
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)


def save_to_csv(filepath: str) -> None:
    """Flatten buffered records and write atomically to CSV."""
    with lock:
        if not records:
            return
        df = pd.json_normalize(list(records), sep=".")

    for time_col in ("window.start", "window.end"):
        if time_col in df.columns:
            df[time_col] = pd.to_datetime(df[time_col], unit="s", utc=True)

    tmp_path = f"{filepath}.tmp"
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, filepath)


def on_connect(client, userdata, flags, reason_code, *extra):
    """Subscribe on initial connect AND every automatic reconnect."""
    topic = userdata["topic"]
    if reason_code == 0:
        client.subscribe(topic, qos=1)
        print(f"Connected; subscribed to {topic}.")
    else:
        print(f"Connection failed (reason code {reason_code}); will retry...")


def on_message(client, userdata, msg):
    global total_received
    try:
        record = json.loads(msg.payload.decode("utf-8"))
        if not isinstance(record, dict):
            raise ValueError("Expected JSON object")

        with lock:
            records.append(record)
            total_received += 1
            count = total_received

        if count % 10 == 0:
            print(f"Recorded {count}/{MAX_ENTRIES} entries...")

        if count % SAVE_EVERY == 0:
            save_to_csv(userdata["filepath"])

        if count >= MAX_ENTRIES:
            print(f"Reached {MAX_ENTRIES} entries. Finishing...")
            target_reached.set()
            client.disconnect()

    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
        print(f"Ignoring invalid JSON message: {exc}")


def on_disconnect(client, userdata, *args):
    if not target_reached.is_set():
        print("MQTT connection lost; attempting automatic reconnect...")


def main():
    if len(sys.argv) != 3:
        print("Usage: python recorder.py <stream_name> <output.csv>")
        sys.exit(1)

    topic = f"bioreactor_sim/{sys.argv[1]}/telemetry/summary"
    filepath = sys.argv[2]

    prevent_windows_sleep(True)

    client = mqtt.Client(userdata={"topic": topic, "filepath": filepath})
    client.on_connect = on_connect
    client.on_message = on_message
    client.on_disconnect = on_disconnect

    # Exponential backoff between 1s and 30s if VPN drops briefly
    client.reconnect_delay_set(min_delay=1, max_delay=30)

    while not target_reached.is_set():
        try:
            client.connect(BROKER, 1883, keepalive=60)
            break
        except (OSError, mqtt.MQTTException) as exc:
            print(f"Broker unreachable ({exc}); retrying in 5s...")
            time.sleep(5)

    try:
        # loop_forever handles automatic reconnection on network/VPN drops
        client.loop_forever(retry_first_connection=True)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        client.disconnect()
    finally:
        save_to_csv(filepath)
        prevent_windows_sleep(False)
        print(f"Saved {len(records)} entries to {filepath}.")


if __name__ == "__main__":
    main()