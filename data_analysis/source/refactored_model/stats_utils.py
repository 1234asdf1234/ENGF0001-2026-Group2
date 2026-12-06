"""Small pure-Python statistics helpers used by the multi-channel detector."""

import math
from statistics import median


def is_nan(value):
    return value != value


def mean_std(values, min_std=1e-6):
    good = [value for value in values if not is_nan(value)]
    mean = sum(good) / len(good)
    variance = sum((value - mean) ** 2 for value in good) / len(good)
    return mean, max(math.sqrt(variance), min_std)


def scale(values, mean, std):
    return [(value - mean) / std for value in values]


def quantile(values, q):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def robust_sigma(residuals):
    centre = median(residuals)
    return centre, max(1.4826 * median([abs(value - centre) for value in residuals]), 1e-6)
