"""Finite-number helpers. JSON never receives NaN or Infinity."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


# 24-bit dither sits near -144 dBFS. Below this, a level is denormal leakage,
# not a level a meter should print. JSON stores null; the screen shows -inf.
DB_FLOOR = -150.0


def finite(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def floor_db(value: float | None) -> float | None:
    """Drop a dB figure that is below the silence floor. None displays as -inf."""
    value = finite(value)
    if value is None or value < DB_FLOOR:
        return None
    return value


def power_db(power: float | None) -> float | None:
    """10 log10 of a power ratio. None when the power is not positive or the level is below the floor."""
    power = finite(power)
    if power is None or power <= 0.0:
        return None
    return floor_db(10.0 * math.log10(power))


def amplitude_dbfs(amplitude: float | None) -> float | None:
    amplitude = finite(amplitude)
    if amplitude is None or amplitude <= 0.0:
        return None
    return floor_db(20.0 * math.log10(amplitude))


def mean_square_dbfs(mean_square: float | None) -> float | None:
    """RMS level in dBFS. Mean square is already the square of RMS."""
    return power_db(mean_square)


def ratio_db(numerator: float | None, denominator: float | None) -> float | None:
    numerator = finite(numerator)
    denominator = finite(denominator)
    if numerator is None or denominator is None or numerator <= 0.0 or denominator <= 0.0:
        return None
    return floor_db(10.0 * math.log10(numerator / denominator))


def percent(part: float | None, whole: float | None) -> float | None:
    part = finite(part)
    whole = finite(whole)
    if part is None or whole is None or whole <= 0.0:
        return None
    return 100.0 * part / whole


def clamp(value: float | None, low: float, high: float) -> float | None:
    value = finite(value)
    if value is None:
        return None
    return min(high, max(low, value))


def db_to_amplitude(dbfs: float) -> float:
    return 10.0 ** (dbfs / 20.0)


def sanitize(value: Any) -> Any:
    """Convert a result tree into JSON-safe objects. Non-finite floats become null."""
    if isinstance(value, dict):
        return {str(key): sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    if isinstance(value, np.ndarray):
        return sanitize(value.tolist())
    if isinstance(value, np.floating):
        return sanitize(float(value))
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise TypeError(f"Cannot serialize {type(value).__name__}")
