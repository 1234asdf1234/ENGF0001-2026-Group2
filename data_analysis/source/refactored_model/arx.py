"""Declarative pure-Python ARX channels and NLMS fitting."""

from dataclasses import dataclass

from .config import TRAIN
from .stats_utils import is_nan, robust_sigma


@dataclass(frozen=True)
class ARXSpec:
    target_lags: tuple = ()
    exog_lags: tuple = ()
    first_row: int = 0

    def inputs(self, target, exog, row):
        values = [1.0]
        values.extend(target[row - lag] for lag in self.target_lags)
        if exog and isinstance(exog[0], (list, tuple)):
            values.extend(series[row - lag] for series, lag in zip(exog, self.exog_lags))
        else:
            values.extend(exog[row - lag] for lag in self.exog_lags)
        return values


def usable(features, target):
    return not is_nan(target) and all(not is_nan(value) for value in features)


def train(rows):
    n_weights = len(rows[0][0])
    weights = [0.0] * n_weights
    nudge = TRAIN.nudge0
    for _ in range(TRAIN.max_passes):
        biggest = 0.0
        for features, target in rows:
            guess = sum(weights[i] * features[i] for i in range(n_weights))
            error = target - guess
            step = nudge * error / (0.001 + sum(value * value for value in features))
            for i in range(n_weights):
                decay = 0.0 if i == 0 else TRAIN.weight_decay
                move = step * features[i] - decay * weights[i]
                weights[i] += move
                biggest = max(biggest, abs(move))
        nudge *= TRAIN.nudge_decay
        if biggest < TRAIN.stop_change:
            break
    return weights


class ARXChannel:
    def __init__(self, spec):
        self.spec = spec
        self.first_row = max((spec.first_row, *spec.target_lags, *spec.exog_lags))
        self.weights = None
        self.centre = 0.0
        self.sigma = 1.0

    def fit(self, target, exog, end):
        rows = []
        for row in range(self.first_row, end):
            features = self.spec.inputs(target, exog, row)
            if usable(features, target[row]):
                rows.append((features, target[row]))
        self.weights = train(rows)

    def residuals(self, target, exog, first, last):
        output = []
        for row in range(first, last):
            features = self.spec.inputs(target, exog, row) if row >= self.first_row else []
            if not features or not usable(features, target[row]):
                output.append(None)
            else:
                prediction = sum(self.weights[i] * features[i] for i in range(len(self.weights)))
                output.append(target[row] - prediction)
        return output

    def calibrate(self, target, exog, first, last):
        residuals = [value for value in self.residuals(target, exog, first, last) if value is not None]
        self.centre, self.sigma = robust_sigma(residuals)
