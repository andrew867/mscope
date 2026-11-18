"""Diagnostic low-frequency bands and the sums SCBI reads.

These slices are measured with the same Butterworth bank and the same Welch
band metrics as the rest of the analyzer. They are not part of the hashed
configuration, so an older completed file stays completed.

Aggregate energy is the sum of the non-overlapping slice energies. It is not
an average of decibel values, and it is not a second filter over 20-60 Hz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from mscope.dsp.energy import SILENCE_ENERGY
from mscope.dsp.levels import attach_band_levels
from mscope.dsp.numbers import finite, floor_db, power_db, ratio_db

DENSITY_NOTE = (
    "raw integrated band energy is affected by bandwidth; "
    "energy density provides a second view when comparing differently sized frequency ranges."
)

# Ignore an LF sum this far below the full-band energy (-40 dB). A 4th-order
# Butterworth still leaks a little of a 1 kHz tone into 20-250 Hz, and the
# share of that residue is not bass. Real bass at the -36 dB presence floor
# is about 2.5e-4 of the full-band energy and stays above this gate.
_LEAKAGE_RATIO = 1e-4
_BALANCE_EPSILON = 1e-12


@dataclass(frozen=True)
class LfSlice:
    name: str
    low_hz: float
    high_hz: float

    @property
    def label(self) -> str:
        return f"{self.low_hz:g}-{self.high_hz:g}"

    @property
    def bandwidth_hz(self) -> float:
        return self.high_hz - self.low_hz


LF_DIAGNOSTIC_BANDS: tuple[LfSlice, ...] = (
    LfSlice("20-40", 20.0, 40.0),
    LfSlice("40-60", 40.0, 60.0),
    LfSlice("60-80", 60.0, 80.0),
    LfSlice("80-120", 80.0, 120.0),
    LfSlice("120-250", 120.0, 250.0),
)

_LEVEL_FIELDS = (
    "stereo_energy",
    "stereo_rms_dbfs",
    "stereo_peak_dbfs",
    "relative_band_level_db",
    "left_energy",
    "right_energy",
    "mid_energy",
    "side_energy",
    "mid_percent",
    "side_percent",
    "correlation",
    "mono_energy_delta_db",
    "crest_factor_db",
)


def low_frequency_report(
    bands: list[dict] | None,
    fullband_stereo_rms_dbfs: float | None,
    fullband_stereo_energy: float | None = None,
) -> dict | None:
    """Diagnostics for the five LF slices. None when a slice was not measured."""
    found = []
    for spec in LF_DIAGNOSTIC_BANDS:
        band = _find(bands or [], spec.low_hz, spec.high_hz)
        if band is None or "stereo_energy" not in band:
            return None
        found.append((spec, band))
    indexed = {spec.label: band for spec, band in found}
    deep = _sum_energy([indexed["20-40"], indexed["40-60"]])
    low = _sum_energy([indexed["60-80"], indexed["80-120"]])
    upper = _sum_energy([indexed["120-250"]])
    broad = _sum_energy([indexed["20-40"], indexed["40-60"], indexed["60-80"], indexed["80-120"]])
    total = _sum_energy([band for _spec, band in found])
    if None in (deep, low, upper, broad, total):
        return None
    negligible = _negligible(total, fullband_stereo_energy)
    full_rms = finite(fullband_stereo_rms_dbfs)
    return {
        "bands": {spec.label: _band_record(spec, band) for spec, band in found},
        "deep_sub_relative_db": None if negligible else _relative(deep, full_rms),
        "low_bass_relative_db": None if negligible else _relative(low, full_rms),
        "upper_bass_relative_db": None if negligible else _relative(upper, full_rms),
        "broad_lf_relative_db": None if negligible else _relative(broad, full_rms),
        "deep_sub_vs_upper_bass_db": None if negligible else ratio_db(deep, upper),
        "deep_sub_share": 0.0 if negligible else _share(deep, total),
        "sub_120_share": 0.0 if negligible else _share(broad, total),
        "deepest_sub_relative_db": None if negligible else finite(indexed["20-40"].get("relative_band_level_db")),
        "deepest_sub_share": 0.0 if negligible else _share(_band_energy(indexed["20-40"]), broad),
        "deepest_sub_vs_sub_db": None
        if negligible
        else ratio_db(_band_energy(indexed["20-40"]), _band_energy(indexed["40-60"])),
        "lf_centroid_hz": None if negligible else _centroid(indexed),
        "deep_sub_density_vs_upper_bass_db": None if negligible else _density_ratio(deep, 40.0, upper, 130.0),
        "mid_fraction_20_60": None if negligible else _mid_fraction([indexed["20-40"], indexed["40-60"]]),
        "mid_fraction_20_120": None
        if negligible
        else _mid_fraction([indexed["20-40"], indexed["40-60"], indexed["60-80"], indexed["80-120"]]),
        "correlation": None if negligible else _correlation([band for _spec, band in found]),
        "balance": None if negligible else _balance([band for _spec, band in found]),
        "energies": {
            "20-60": deep,
            "60-120": low,
            "120-250": upper,
            "20-120": broad,
            "20-250": total,
        },
        "density_note": DENSITY_NOTE,
    }


def apply_low_frequency_levels(
    items: list[dict],
    level_report: dict | None,
    fullband_stereo_rms_dbfs: float | None,
    fullband_stereo_energy: float | None = None,
) -> dict | None:
    """Attach time-domain levels, then build the diagnostic object."""
    if level_report:
        attach_band_levels(items, level_report)
    return low_frequency_report(items, fullband_stereo_rms_dbfs, fullband_stereo_energy)


def low_frequency_display(report: dict | None) -> dict | None:
    """Compact diagnostics plus the three relatives the live row prints."""
    compact = low_frequency_compact(report)
    if compact is None:
        return None
    bands = {}
    for label in ("20-40", "40-60", "60-80"):
        source = ((report or {}).get("bands") or {}).get(label) or {}
        bands[label] = {"relative_band_level_db": source.get("relative_band_level_db")}
    compact["bands"] = bands
    return compact


def low_frequency_compact(report: dict | None) -> dict | None:
    """Live record. Calibration and per-band tables stay in the file report."""
    if not report:
        return None
    return {
        "deep_sub_relative_db": report.get("deep_sub_relative_db"),
        "low_bass_relative_db": report.get("low_bass_relative_db"),
        "upper_bass_relative_db": report.get("upper_bass_relative_db"),
        "deep_sub_share": report.get("deep_sub_share"),
        "sub_120_share": report.get("sub_120_share"),
        "deep_sub_vs_upper_bass_db": report.get("deep_sub_vs_upper_bass_db"),
        "deep_sub_density_vs_upper_bass_db": report.get("deep_sub_density_vs_upper_bass_db"),
        "deepest_sub_relative_db": report.get("deepest_sub_relative_db"),
        "deepest_sub_share": report.get("deepest_sub_share"),
        "deepest_sub_vs_sub_db": report.get("deepest_sub_vs_sub_db"),
        "lf_centroid_hz": report.get("lf_centroid_hz"),
    }


def _band_record(spec: LfSlice, band: dict) -> dict:
    payload = {
        "low_hz": spec.low_hz,
        "high_hz": spec.high_hz,
        "bandwidth_hz": spec.bandwidth_hz,
    }
    for key in _LEVEL_FIELDS:
        payload[key] = band.get(key)
    energy = finite(band.get("stereo_energy"))
    density = None if energy is None or spec.bandwidth_hz <= 0.0 else energy / spec.bandwidth_hz
    payload["energy_density"] = density
    payload["energy_density_db"] = power_db(density)
    return payload


def _find(bands: list[dict], low_hz: float, high_hz: float) -> dict | None:
    for band in bands:
        low = finite(band.get("low_hz"))
        high = finite(band.get("high_hz"))
        if low is None or high is None:
            continue
        if abs(low - low_hz) <= 1e-3 and abs(high - high_hz) <= 1e-3:
            return band
    return None


def _band_energy(band: dict) -> float | None:
    if "stereo_energy" not in band:
        return None
    value = finite(band.get("stereo_energy"))
    if value is None or value < 0.0:
        return None
    return value


def _centroid(bands: dict[str, dict]) -> float | None:
    """Energy-weighted geometric center of 20-120 Hz. A diagnostic, not a threshold."""
    numerator = 0.0
    denominator = 0.0
    for label in ("20-40", "40-60", "60-80", "80-120"):
        band = bands[label]
        energy = _band_energy(band)
        low = finite(band.get("low_hz"))
        high = finite(band.get("high_hz"))
        if energy is None or low is None or high is None or high <= low:
            return None
        center = math.sqrt(low * high) if low > 0.0 else 0.5 * (low + high)
        numerator += energy * center
        denominator += energy
    if denominator <= SILENCE_ENERGY:
        return None
    return numerator / denominator


def _sum_energy(bands: list[dict]) -> float | None:
    total = 0.0
    for band in bands:
        if "stereo_energy" not in band:
            return None
        value = finite(band.get("stereo_energy"))
        if value is None or value < 0.0:
            return None
        total += value
    return total


def _negligible(total: float | None, fullband_energy: float | None) -> bool:
    if total is None or total <= SILENCE_ENERGY:
        return True
    full = finite(fullband_energy)
    if full is None or full <= SILENCE_ENERGY:
        return False
    return total <= full * _LEAKAGE_RATIO


def _relative(energy: float | None, fullband_rms: float | None) -> float | None:
    rms = power_db(energy)
    if rms is None or fullband_rms is None:
        return None
    return floor_db(rms - fullband_rms)


def _share(part: float | None, whole: float | None) -> float | None:
    if part is None or whole is None or whole <= SILENCE_ENERGY:
        return None
    return part / whole


def _density_ratio(left: float | None, left_hz: float, right: float | None, right_hz: float) -> float | None:
    if left is None or right is None or left_hz <= 0.0 or right_hz <= 0.0:
        return None
    return ratio_db(left / left_hz, right / right_hz)


def _mid_fraction(bands: list[dict]) -> float | None:
    mid = 0.0
    stereo = 0.0
    for band in bands:
        mid_energy = finite(band.get("mid_energy"))
        stereo_energy = finite(band.get("stereo_energy"))
        if mid_energy is None or stereo_energy is None:
            return None
        mid += mid_energy
        stereo += stereo_energy
    if stereo <= _BALANCE_EPSILON:
        return None
    return mid / stereo


def _balance(bands: list[dict]) -> float | None:
    left = 0.0
    right = 0.0
    for band in bands:
        left_energy = finite(band.get("left_energy"))
        right_energy = finite(band.get("right_energy"))
        if left_energy is None or right_energy is None or left_energy < 0.0 or right_energy < 0.0:
            return None
        left += left_energy
        right += right_energy
    total = left + right
    if total <= _BALANCE_EPSILON:
        return None
    return 1.0 - abs(left - right) / total


def _correlation(bands: list[dict]) -> float | None:
    """Time-domain correlation from summed slice energies. Not a new filter."""
    mid = 0.0
    side = 0.0
    left = 0.0
    right = 0.0
    for band in bands:
        values = [finite(band.get(key)) for key in ("mid_energy", "side_energy", "left_energy", "right_energy")]
        if any(value is None or value < 0.0 for value in values):
            return None
        mid += values[0]
        side += values[1]
        left += values[2]
        right += values[3]
    if left <= _BALANCE_EPSILON or right <= _BALANCE_EPSILON:
        return None
    value = (mid - side) / (left * right) ** 0.5
    if value > 1.0:
        return 1.0
    if value < -1.0:
        return -1.0
    return value
