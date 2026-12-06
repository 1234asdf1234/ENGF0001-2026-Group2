# How the fault detector works (high-school maths)

Imagine a bioreactor sends a row of readings every few seconds. A row might say:

- the measured temperature and its target;
- how strongly the heater was switched on;
- how much energy the heater delivered;
- the measured pH and its target;
- how much acid and base were added.

The detector learns what these readings usually do together. Later, it looks for patterns that are hard to explain as normal behaviour.

## 1. Turn readings into useful signals

The difference between two consecutive temperatures is

```text
temperature change = new temperature − previous temperature
```

Differences help spot sudden jumps. The detector also calculates heater efficiency:

```text
efficiency = energy delivered ÷ (heater duty × sample count)
```

Here, heater duty is the fraction of time the heater was commanded on. If the heater is working normally, efficiency should stay near its usual level even when the controller changes the duty.

For the dosing pumps, it uses

```text
net dose = base dose − acid dose
```

A positive result means more base was added; a negative result means more acid was added.

## 2. Put different measurements on a common scale

Temperature, pH, and pump duty use different units. The detector therefore measures how far a value is from its usual average, in units of its usual spread:

```text
scaled value = (value − average) ÷ typical spread
```

For example, a scaled value of `2` means the value is about two usual spreads above its average. A value of `-2` means it is about two spreads below. This lets the model compare signals without treating a large-numbered unit as automatically more important.

## 3. Predict ordinary behaviour

The detector fits a few short equations. For example, a temperature-change equation can use the last two temperature changes and the last two heater-duty changes:

```text
predicted temperature change =
    starting value
  + weight × previous temperature change
  + weight × temperature change two rows ago
  + weight × previous heater-duty change
  + weight × heater-duty change two rows ago
```

The weights are chosen from fault-free data. The fitting process starts with small weights, makes a prediction, measures its error, and nudges the weights to reduce that error. It repeats this over the data until the weights stop changing much or it reaches its pass limit.

There are separate equations for heater efficiency, controller effort, temperature changes, and pH changes. The effort equation is only used when there is enough temperature and setpoint variation to learn from.

## 4. Measure what counts as an unusual error

For each equation, the detector compares its predictions with later fault-free rows it did not use to fit the weights. The difference is the residual:

```text
residual = actual value − predicted value
```

It finds the middle residual (the median), then measures the middle distance from that median (the median absolute deviation). This gives a robust estimate of ordinary error size. A score describes how many ordinary error sizes away a new residual is.

Thresholds are selected from the high end of the fault-free scores, with a minimum floor. This gives the alarm rules a baseline for normal noise.

## 5. Use patterns to decide when a fault is active

One odd row is often just noise, so the faults use different alarm rules:

### Heater power loss

The detector looks for lower-than-usual heater efficiency. A sliding window asks whether enough recent rows crossed the high threshold before turning the alarm on. Once active, the alarm uses a lower threshold and requires consecutive quiet rows to turn off. This prevents flickering when a score sits near the boundary.

### Thermistor voltage bias

A biased temperature sensor can suddenly report a lower temperature. The detector latches the alarm after a large negative temperature step. It keeps the alarm active after the temperature settles, and clears it after a sufficiently large positive step. Controller effort can provide a second clue when that channel is available.

### pH offset bias

A pH sensor offset can appear as a sudden negative pH step. The onset rule checks that the current dosing is not pointing toward acid, and it considers recent acid dosing and whether pH had been above its target. To clear the alarm, a positive step must pass checks involving recent base dosing and pH relative to its target. Some clear candidates need a confirming row; a clear positive-dose case can release immediately.

## 6. Check the detector with labelled examples

The metrics script compares the detector's list of predicted faults with the labels in each data row. For a particular fault:

- **True positive:** the fault was present and the detector reported it.
- **False positive:** the detector reported it, but the label did not show it.
- **True negative:** neither the label nor the detector showed it.
- **False negative:** the label showed it, but the detector missed it.

The same counts can be made for the simpler question of whether *any* fault was active. These counts help explain the trade-off: a rule that catches more real events may also raise more false alarms.

## In one sentence

The model learns a simple picture of normal behaviour, measures how surprising new readings are, and uses short alarm rules to decide when a surprising pattern looks like one of the known faults.
