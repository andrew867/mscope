"""Experimental SCBI from band metrics the analyzer has already measured.

The score reads relative level, Mid percent, channel energy, and correlation.
It does not filter audio.
"""

# SCBI = Strip Club Bass Index. If you found this, no you didn't.

from __future__ import annotations

from dataclasses import dataclass

from mscope.dsp.energy import SILENCE_ENERGY
from mscope.dsp.numbers import clamp, finite

SCBI_VERSION = "0.1.0"
# Changing a value below changes scores. Bump SCBI_VERSION in the same edit.
BALANCE_MODIFIER = 0.25
PHASE_MODIFIER = 0.25
ENERGY_EPSILON = 1e-12


@dataclass(frozen=True)
class ScbiBand:
    key: str
    low_hz: float
    high_hz: float
    weight: float
    presence_floor_db: float
    presence_ceiling_db: float

    @property
    def label(self) -> str:
        return f"{self.low_hz:g}-{self.high_hz:g}"


SCBI_BANDS: tuple[ScbiBand, ...] = (
    ScbiBand("sub", 20.0, 80.0, 0.65, -30.0, -10.0),
    ScbiBand("upper_bass", 80.0, 250.0, 0.35, -24.0, -8.0),
)


def scbi_metadata() -> dict:
    """Calibration stored once per report or live session."""
    return {
        "version": SCBI_VERSION,
        "experimental": True,
        "bands": {band.key: [band.low_hz, band.high_hz] for band in SCBI_BANDS},
        "weights": {band.key: band.weight for band in SCBI_BANDS},
        "presence_anchors_db": {
            band.key: [band.presence_floor_db, band.presence_ceiling_db] for band in SCBI_BANDS
        },
        "balance_modifier": BALANCE_MODIFIER,
        "phase_modifier": PHASE_MODIFIER,
        "energy_epsilon": ENERGY_EPSILON,
    }


def scbi_compact(result: dict | None) -> dict | None:
    """Live record. Calibration stays in the session file."""
    if not result:
        return None
    return {
        "version": result["version"],
        "score": result["score"],
        "presence": result["presence"],
        "spatial_stability": result["spatial_stability"],
    }


def compute_scbi(bands: list[dict] | None, *, fullband_silent: bool) -> dict | None:
    """Score one measurement interval. ``None`` when the inputs are absent or silent."""
    if fullband_silent or not bands:
        return None
    measured: list[tuple[ScbiBand, dict]] = []
    for spec in SCBI_BANDS:
        band = _find_band(bands, spec.low_hz, spec.high_hz)
        if band is None or "relative_band_level_db" not in band:
            return None
        measured.append((spec, _components(band, spec)))
    presence = _weighted([(spec.weight, parts["presence"]) for spec, parts in measured])
    center = _weighted([(spec.weight, parts["mid_fraction"]) for spec, parts in measured])
    balance = _weighted([(spec.weight, parts["balance"]) for spec, parts in measured])
    phase = _weighted([(spec.weight, parts["phase"]) for spec, parts in measured])
    if presence is None:
        return None
    spatial = _spatial(center, balance, phase)
    if presence <= 0.0:
        score = 0.0
    elif spatial is None:
        return None
    else:
        score = clamp(100.0 * presence * spatial, 0.0, 100.0)
        if score is None:
            return None
    return {
        "version": SCBI_VERSION,
        "experimental": True,
        "score": score,
        "presence": presence,
        "spatial_stability": spatial,
        "center": center,
        "balance": balance,
        "phase": phase,
        "bands": {spec.label: parts for spec, parts in measured},
        "calibration": scbi_metadata(),
    }


def fullband_silent(analysis: dict | None) -> bool:
    """True when the existing full-band energy is at the silence floor."""
    if not analysis:
        return True
    if analysis.get("silent") is True:
        return True
    energy = finite(analysis.get("stereo_energy"))
    if energy is None:
        return analysis.get("stereo_rms_dbfs") is None
    return energy <= SILENCE_ENERGY


def _find_band(bands: list[dict], low_hz: float, high_hz: float) -> dict | None:
    for band in bands:
        low = finite(band.get("low_hz"))
        high = finite(band.get("high_hz"))
        if low is None or high is None:
            continue
        if abs(low - low_hz) <= 1e-3 and abs(high - high_hz) <= 1e-3:
            return band
    return None


def _components(band: dict, spec: ScbiBand) -> dict:
    relative = finite(band.get("relative_band_level_db"))
    span = spec.presence_ceiling_db - spec.presence_floor_db
    if relative is None or span <= 0.0:
        presence = 0.0
    else:
        presence = clamp((relative - spec.presence_floor_db) / span, 0.0, 1.0)
        presence = 0.0 if presence is None else presence
    mid_percent = finite(band.get("mid_percent"))
    mid_fraction = None if mid_percent is None else clamp(mid_percent / 100.0, 0.0, 1.0)
    return {
        "stereo_rms_dbfs": finite(band.get("stereo_rms_dbfs")),
        "relative_band_level_db": relative,
        "presence": presence,
        "mid_fraction": mid_fraction,
        "balance": _balance(band.get("left_energy"), band.get("right_energy")),
        "phase": _phase(band.get("correlation")),
    }


def _balance(left_energy, right_energy) -> float | None:
    left = finite(left_energy)
    right = finite(right_energy)
    if left is None or right is None or left < 0.0 or right < 0.0:
        return None
    total = left + right
    if total <= ENERGY_EPSILON:
        return None
    value = 1.0 - abs(left - right) / total
    return clamp(value, 0.0, 1.0)


def _phase(correlation) -> float:
    value = finite(correlation)
    if value is None:
        return 0.5
    mapped = clamp((value + 1.0) / 2.0, 0.0, 1.0)
    return 0.5 if mapped is None else mapped


def _weighted(parts: list[tuple[float, float | None]]) -> float | None:
    usable = [(weight, value) for weight, value in parts if value is not None and weight > 0.0]
    if not usable:
        return None
    total = sum(weight for weight, _value in usable)
    if total <= 0.0:
        return None
    return sum(weight * value for weight, value in usable) / total


def _spatial(center: float | None, balance: float | None, phase: float | None) -> float | None:
    if center is None or balance is None or phase is None:
        return None
    return center * (1.0 - BALANCE_MODIFIER + BALANCE_MODIFIER * balance) * (
        1.0 - PHASE_MODIFIER + PHASE_MODIFIER * phase
    )
