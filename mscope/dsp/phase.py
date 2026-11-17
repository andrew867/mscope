"""Phase and cancellation summaries over correlation windows."""

from __future__ import annotations


def anti_phase_duration(records: list[dict], threshold: float) -> tuple[float, float]:
    """Return seconds, and percent of measured window time, at or below the threshold."""
    total = 0.0
    anti = 0.0
    for record in records:
        duration = float(record.get("duration") or 0.0)
        correlation = record.get("correlation")
        if correlation is None or duration <= 0.0:
            continue
        total += duration
        if float(correlation) <= threshold:
            anti += duration
    if total <= 0.0:
        return 0.0, 0.0 if records else 0.0
    return anti, 100.0 * anti / total


def minimum_correlation(records: list[dict]) -> float | None:
    values = [float(record["correlation"]) for record in records if record.get("correlation") is not None]
    if not values:
        return None
    return min(values)
