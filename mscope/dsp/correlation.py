"""Lag-zero interchannel correlation.

The normalized coefficient follows the specification exactly. Means are not
removed:

    rho = sum(L R) / sqrt(sum(L^2) sum(R^2))

+1 is identical polarity, 0 is decorrelated, and -1 is equal and opposite.
"""

from __future__ import annotations

import math

import numpy as np


def correlation_from_sums(sum_lr: float, sum_sq_l: float, sum_sq_r: float) -> float | None:
    if sum_sq_l <= 0.0 or sum_sq_r <= 0.0:
        return None
    value = sum_lr / math.sqrt(sum_sq_l * sum_sq_r)
    if not math.isfinite(value):
        return None
    # Clip only microscopic overshoot from floating-point rounding.
    if abs(value) > 1.0 and abs(value) - 1.0 < 1e-8:
        return math.copysign(1.0, value)
    return float(value)


def correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.size == 0:
        return None
    return correlation_from_sums(float(np.dot(left, right)), float(np.dot(left, left)), float(np.dot(right, right)))


def series_stats(values: list[float | None]) -> dict[str, float | int | None]:
    defined = [float(value) for value in values if value is not None and math.isfinite(value)]
    below = sum(1 for value in defined if value < 0.0)
    count = len(defined)
    if count == 0:
        return {
            "count": 0,
            "defined": 0,
            "mean": None,
            "median": None,
            "minimum": None,
            "maximum": None,
            "p5": None,
            "p95": None,
            "percent_below_zero": None,
        }
    array = np.asarray(defined, dtype=np.float64)
    return {
        "count": count,
        "defined": count,
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
        "p5": float(np.percentile(array, 5)),
        "p95": float(np.percentile(array, 95)),
        "percent_below_zero": 100.0 * below / count,
    }
