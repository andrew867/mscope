"""Per-event low-frequency content for SCBI 0.3.2.

The event boundaries come from the existing bass-event detector. Energies are
the hop mean squares the filter bank already produced. Bandpass peak is not
read: a filtered waveform can overshoot the sample peak, so it is not a
physical energy.

Nothing here changes the frozen 0.3.1 integrator. These functions only describe
an event and the attack adjustment the 0.3.2 state is allowed to use.
"""

from __future__ import annotations

import math

import numpy as np

from mscope.analysis.scbi import (
    ATTACK_TAU_STRONG,
    EVENT_BOOST_MAX,
    EVENT_DOSE_ANCHORS,
    EVENT_LEAKAGE_RATIO,
    EVENT_RATIO_ANCHORS,
    EVENT_STRENGTH_DOSE_WEIGHT,
    EVENT_STRENGTH_P75_WEIGHT,
    EVENT_STRENGTH_P90_WEIGHT,
    EVENT_STRENGTH_RATIO_WEIGHT,
    GAP_ATTACK_CAP,
    GAP_ATTACK_K,
    GAP_ATTACK_REFERENCE,
    LF_20_80_BANDWIDTH_HZ,
    RECURRENCE_COUNT_ANCHORS,
)
from mscope.dsp.energy import SILENCE_ENERGY
from mscope.dsp.numbers import ratio_db

# Public names. Peak is intentionally absent.
EVENT_FIELDS = (
    "event_duration_seconds",
    "event_20_40_relative_db",
    "event_40_60_relative_db",
    "event_60_80_relative_db",
    "event_20_80_relative_db",
    "event_20_120_relative_db",
    "event_deep_sub_share",
    "event_spectral_p50",
    "event_spectral_p75",
    "event_spectral_p90",
    "event_spectral_max",
    "event_lf_energy_ratio",
    "event_lf_energy_density",
    "event_lf_dose",
    "event_strength",
    "gap_before_seconds",
)


def measure_event(hops, hop_seconds: float, *, gap_before_hops: int | None, start: int, end: int) -> dict:
    """One qualifying event. Sums of energy, never an average of decibel values."""
    count = len(hops)
    duration = count * hop_seconds
    e20_40 = _sum(hops, "e_20_40")
    e40_60 = _sum(hops, "e_40_60")
    e60_80 = _sum(hops, "e_60_80")
    e80_120 = _sum(hops, "e_80_120")
    e120_250 = _sum(hops, "e_120_250")
    full = _sum(hops, "full_energy")
    e20_80 = e20_40 + e40_60 + e60_80
    e20_120 = e20_80 + e80_120
    e20_250 = e20_120 + e120_250
    ratio = _portion(e20_80, full)
    spectral = np.asarray([float(hop.spectral) for hop in hops], dtype=np.float64) if hops else np.zeros(0)
    record = {
        "start_hop": int(start),
        "end_hop": int(end),
        "event_duration_seconds": float(duration),
        "event_20_40_relative_db": ratio_db(e20_40, full),
        "event_40_60_relative_db": ratio_db(e40_60, full),
        "event_60_80_relative_db": ratio_db(e60_80, full),
        "event_20_80_relative_db": ratio_db(e20_80, full),
        "event_20_120_relative_db": ratio_db(e20_120, full),
        "event_deep_sub_share": _deep_share(e20_40 + e40_60, e20_250, full),
        "event_spectral_p50": _percentile(spectral, 50),
        "event_spectral_p75": _percentile(spectral, 75),
        "event_spectral_p90": _percentile(spectral, 90),
        "event_spectral_max": None if spectral.size == 0 else float(np.max(spectral)),
        "event_lf_energy_ratio": ratio,
        "event_lf_energy_density": None if ratio is None else ratio / LF_20_80_BANDWIDTH_HZ,
        "event_lf_dose": _dose(hops, hop_seconds),
        "gap_before_seconds": None if gap_before_hops is None else float(gap_before_hops) * hop_seconds,
    }
    record["event_strength"] = event_strength(record)
    return record


def event_strength(record: dict) -> float:
    """0 to 1. Spectral shape, normalized 20-80 ratio, and normalized dose.

    event_lf_energy_ratio is sum(E20_80) / sum(Efull) over the event hops.
    event_lf_dose is the integral of the per-hop E20_80 / Efull, in seconds.
    The ratio says how much of the event is deep low end. The dose also grows
    with duration. A short enormous event can score on the ratio without being
    treated as a long event.
    """
    spectral_p90 = _unit(_num(record.get("event_spectral_p90")))
    spectral_p75 = _unit(_num(record.get("event_spectral_p75")))
    ratio = _smooth(_normalize(_num(record.get("event_lf_energy_ratio")), EVENT_RATIO_ANCHORS))
    dose = _smooth(_normalize(_num(record.get("event_lf_dose")), EVENT_DOSE_ANCHORS))
    value = (
        EVENT_STRENGTH_P90_WEIGHT * spectral_p90
        + EVENT_STRENGTH_P75_WEIGHT * spectral_p75
        + EVENT_STRENGTH_RATIO_WEIGHT * ratio
        + EVENT_STRENGTH_DOSE_WEIGHT * dose
    )
    return _unit(value)


def recurrence_confidence(count: int, strength_p75: float | None) -> float:
    """One event is zero. Two is a small fraction. Three or more can saturate.

    The count is smoothed, then multiplied by the p75 event strength, so three
    weak events do not look like three enormous ones.
    """
    if count <= 0:
        return 0.0
    counted = _smooth(_normalize(float(count), RECURRENCE_COUNT_ANCHORS))
    return _unit(counted * _unit(_num(strength_p75)))


def gap_attack_slowdown(median_gap_seconds: float | None) -> float:
    """1 at no gap, then a slow log rise that stops at GAP_ATTACK_CAP."""
    gap = _num(median_gap_seconds)
    if gap <= 0.0:
        return 1.0
    capped = gap if gap < GAP_ATTACK_CAP else GAP_ATTACK_CAP
    if GAP_ATTACK_REFERENCE <= 0.0:
        return 1.0
    return 1.0 + GAP_ATTACK_K * math.log1p(capped / GAP_ATTACK_REFERENCE)


def event_strength_boost(confidence: float) -> float:
    """1 until recurrence exists. Clamped to 1 + EVENT_BOOST_MAX."""
    return 1.0 + EVENT_BOOST_MAX * _unit(confidence)


def attack_tau_effective(base_tau: float, slowdown: float, boost: float) -> float:
    """base * gap_slowdown / boost, and never faster than the 0.3.1 strong attack."""
    if boost <= 0.0:
        boosted = base_tau
    else:
        boosted = base_tau * slowdown / boost
    if boosted < ATTACK_TAU_STRONG:
        return ATTACK_TAU_STRONG
    return float(boosted)


def attack_context(events: list[dict], *, active_seconds: float, window_seconds: float) -> dict:
    """Recent events only. The caller already limited the list to the window."""
    strengths = [float(event["event_strength"]) for event in events if event.get("event_strength") is not None]
    gaps = [float(event["gap_before_seconds"]) for event in events if event.get("gap_before_seconds")]
    strength = None if not strengths else float(np.median(np.asarray(strengths, dtype=np.float64)))
    strength_p75 = None if not strengths else float(np.percentile(np.asarray(strengths, dtype=np.float64), 75))
    gap = None if not gaps else float(np.median(np.asarray(gaps, dtype=np.float64)))
    window = min(window_seconds, active_seconds) if active_seconds > 0.0 else 0.0
    rate = None if window <= 0.0 else len(events) / window
    confidence = recurrence_confidence(len(events), strength_p75)
    slowdown = gap_attack_slowdown(gap)
    boost = event_strength_boost(confidence)
    return {
        "recent_event_strength": strength,
        "recent_event_strength_p75": strength_p75,
        "recent_event_rate_hz": rate,
        "recent_gap_median_seconds": gap,
        "gap_attack_slowdown": slowdown,
        "event_strength_boost": boost,
        "recurrence_confidence": confidence,
        "qualifying_event_count": len(events),
    }


def public_event(record: dict) -> dict:
    """JSON view. Indices stay so a later report can align the event."""
    payload = {key: record.get(key) for key in EVENT_FIELDS}
    payload["start_hop"] = record.get("start_hop")
    payload["end_hop"] = record.get("end_hop")
    return payload


def _dose(hops, hop_seconds: float) -> float:
    """Integral of per-hop E20_80 / Efull. Seconds, and gain invariant."""
    total = 0.0
    for hop in hops:
        full = float(hop.full_energy)
        if full <= SILENCE_ENERGY:
            continue
        deep = float(hop.e_20_40) + float(hop.e_40_60) + float(hop.e_60_80)
        if deep <= 0.0:
            continue
        total += (deep / full) * hop_seconds
    return float(total)


def _deep_share(deep: float, total_lf: float, full: float) -> float:
    if full <= SILENCE_ENERGY or total_lf <= 0.0 or total_lf / full < EVENT_LEAKAGE_RATIO:
        return 0.0
    return float(deep / total_lf)


def _portion(numerator: float, denominator: float) -> float | None:
    if denominator <= SILENCE_ENERGY:
        return None
    if numerator <= 0.0:
        return 0.0
    return float(numerator / denominator)


def _sum(hops, name: str) -> float:
    return float(sum(float(getattr(hop, name)) for hop in hops))


def _percentile(values: np.ndarray, percentile: float) -> float | None:
    if values.size == 0:
        return None
    return float(np.percentile(values, percentile))


def _num(value) -> float:
    if value is None:
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    return number


def _unit(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


def _normalize(value: float, anchors: tuple[float, float]) -> float:
    low, high = anchors
    span = high - low
    if span <= 0.0:
        return 0.0
    scaled = (value - low) / span
    if scaled < 0.0:
        return 0.0
    if scaled > 1.0:
        return 1.0
    return float(scaled)


def _smooth(value: float) -> float:
    value = _unit(value)
    return value * value * (3.0 - 2.0 * value)
