# Four-week development process

This describes how I built `source/record.py`, `source/model_multi_ch_2.py`, and `source/metrics.py` from scratch over four weeks. The goal was a repeatable path from collecting telemetry to detecting faults and checking the results.

## Week 1 — Understand the data and make collection dependable

I began by listing the faults the detector needed to identify and the telemetry that could reveal each one. Heater energy and heater duty described heating efficiency; temperature and its setpoint described the controller's response; pH, pH setpoint, and acid/base pump commands described chemical dosing.

Before writing a model, I inspected example messages and decided how to turn the nested JSON into useful columns. I made the recording script first. It subscribed to the telemetry topic, decoded each message, buffered a bounded number of records, flattened nested fields for CSV, and periodically saved a checkpoint. I also accounted for reconnects and interrupted runs so one network drop did not waste a long collection session.

At the end of the week, I had readable CSV files, a description of the important columns, and a recorder that could be stopped and restarted without losing all collected data.

## Week 2 — Build a normal-behaviour model

I separated the data into a fault-free training portion and a later calibration portion. The first part taught the model what normal relationships looked like; the later part measured how much ordinary prediction error to expect.

I built features from the raw readings: changes in temperature, heater duty, and pH; heater energy per unit of duty and sample count; net chemical dosing; and, when setpoints were available, the difference between the setpoint and measurement. I scaled these features so that a difference measured in degrees and one measured in pump duty could be compared sensibly.

Then I fitted small prediction equations. Each equation predicted one signal from its recent history and relevant controls. A lightweight iterative update fitted the weights without matrix libraries. I kept the channels separate so that a heater-efficiency drop, a sudden temperature step, and a sudden pH step each had their own evidence.

## Week 3 — Turn prediction errors into fault alarms

The model's prediction error is the gap between what happened and what normal behaviour predicted. I measured the usual error size on the held-out fault-free data, using the median and median absolute deviation so a few unusual rows would not set an overly generous scale.

Next I added a separate alarm rule for each fault:

- Heater power loss: look for repeated unusually low efficiency scores. Use a sliding window to avoid reacting to one noisy row, and use a lower threshold to clear the alarm than to start it.
- Thermistor voltage bias: latch a fault after a large sudden temperature drop and clear it after a corresponding positive step. An optional controller-effort channel can help when a short input slice misses the original step.
- pH offset bias: latch on a large negative pH prediction error when dosing direction supports an onset. Treat a positive step as a possible clear, then check recent dosing and pH error before releasing the latch.

I kept alarm state machines explicit and replayable. Given the same ordered rows, they produced the same per-row alarm list, which made later inspection and debugging easier.

## Week 4 — Evaluate, inspect mistakes, and tidy the interface

I ran the detector over labelled data and compared each predicted fault list with the actual fault list. For every fault, I counted true positives, false positives, true negatives, and false negatives. I also counted those outcomes for the simpler question “was any fault active?”

The counts guided tuning. Too many false alarms sent me back to the normal-data thresholds or alarm persistence rules. Missed short events made me inspect the feature history, onset gate, and latch logic. I changed one rule at a time and kept a record of which change moved which counts.

Finally, I made the interfaces clear: the recorder writes telemetry, `learn(df)` fits and returns a frozen detector, the detector can score or alarm on a frame, and the metrics script compares predictions with labels. I documented assumptions such as the expected columns and the need for enough fault-free rows. I kept collection, fitting, detection, and evaluation as separate steps so a change in one was easier to reason about.

## Working habits throughout

I kept a short notebook of data issues, modelling assumptions, and threshold changes. For every tuning pass, I saved the settings and resulting confusion counts. I preferred small, explainable equations and alarm rules over a more complicated model whose decisions were hard to inspect. When reorganising code into modules, I preserved a known reference implementation and compared outputs before treating the refactor as equivalent.
