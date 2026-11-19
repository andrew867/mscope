"""Frequency-dependent mono fold-down attenuation.

This describes the shape already present in the per-band measurements.
It does not replace ``MONO Δ``, Mid percent, Side percent, correlation, or
mono retention, and it is not a score.

``mono_energy_delta_db`` is reused as the fold-down attenuation. That value
is ``10 log10(E_M / stereo_energy)`` from the same mono fold MScope already
measures. Region summaries add the underlying energies and convert once.
They are not an average of the decibel values.

A band joins a regression only when all of these hold:

- its low edge is above 0 Hz, so a geometric center exists
- its fold-down attenuation is a finite number
- its stereo energy is positive
- that energy is within 60 dB of the strongest band in the same fit

Fewer than three eligible bands leaves the fit null. A missing band is left
out. It is not replaced with zero. A band under the -150 dB floor already
has a null attenuation and is left out for the same reason.

The primary slope uses bands whose low edge is at least 250 Hz. The full-band
slope is stored beside it. Low-frequency Side energy stays in its own fields
so it cannot dominate the 250 Hz–20 kHz description.

Side gradient is a separate line through Side percent, not a rewrite of the
mono-delta slope. Retention is ``100 * spectral E_M / (spectral E_M + spectral
E_S)``. The denominator is spectral Mid plus Side energy. It is not loudness,
not RMS, and not the time-domain mono delta.
"""

from __future__ import annotations

import math

import numpy as np

from mscope.dsp.numbers import finite, ratio_db

MIN_REGRESSION_BANDS = 3
ENERGY_FLOOR_DB = 60.0
# PAHF: Pillow-Attenuated High Frequency.
# Confidence-weighted coherent high-frequency attenuation during mono fold-down.
# Formula version 1 is frozen: max(0, -mono_hf_minus_core_db) * R².
# A later formula needs a new name. Do not retune this one against a corpus.
PAHF_VERSION = "1"
# Identity of the current fold regression. This is not a coefficient change.
MONO_FOLD_VERSION = "1"
_R2_NOISE = 1e-9
CORE_LOW_HZ = 250.0
PRESENCE_LOW_HZ = 2000.0
PRESENCE_HIGH_HZ = 6000.0
HF_LOW_HZ = 6000.0
CORE_HIGH_HZ = 2000.0

_ELIGIBILITY = (
    "A band is eligible when its low edge is above 0 Hz, its mono fold-down "
    "attenuation is finite, its stereo energy is positive, and that energy is "
    f"within {ENERGY_FLOOR_DB:.0f} dB of the strongest band in the same fit. "
    f"Fewer than {MIN_REGRESSION_BANDS} eligible bands returns null. "
    "Missing or ineligible bands are omitted rather than replaced with zero."
)
_AGGREGATION = (
    "mono_core_delta_db, mono_presence_delta_db, and mono_hf_delta_db are "
    "10 log10 of summed Mid energy over summed stereo energy. "
    "Mid energy is stereo_energy * 10^(mono_delta_db/10). "
    "This is not an average of the band decibel values. "
    "A band below the energy floor does not enter a region. "
    "mono_hf_minus_core_db subtracts the core value from the high-frequency value."
)
_RETENTION = (
    "mono_retention_above_6k_pct is the existing 6000-20000 Hz mono_retention_percent: "
    "100 * spectral E_M / (spectral E_M + spectral E_S). "
    "mono_retention_core_pct is the same ratio on the summed spectral energies "
    "from 250 Hz to 2 kHz. The denominator is spectral Mid plus Side energy, "
    "not loudness and not RMS amplitude."
)
_SLOPE = (
    "Least squares of mono fold-down attenuation in dB against log2 of the "
    "geometric center frequency. The unsuffixed slope is the 250 Hz to 20 kHz fit. "
    "mono_fold_slope_full_db_per_oct includes the lower bands. "
    "This is a description of the measured shape, not an equalizer measurement."
)


def mono_fold_report(detail: list[dict] | None, bass: list[dict] | None = None, hypothesis: list[dict] | None = None) -> dict:
    """Build the fold description from bands that already exist."""
    rows = [_row(item) for item in detail or []]
    prepared = [row for row in rows if row is not None]
    _mark_eligible(prepared)
    full = _fit([row for row in prepared if _eligible_energy(row)], "stereo_energy", "mono_delta_db")
    core_hf_rows = [row for row in prepared if row["low_hz"] + 1e-9 >= CORE_LOW_HZ]
    core_hf = _fit([row for row in core_hf_rows if _eligible_energy(row)], "stereo_energy", "mono_delta_db")
    side_rows = [row for row in core_hf_rows if row["side_percent"] is not None and row["spectral_energy"] is not None]
    side = _fit([row for row in side_rows if _eligible_named(row, "spectral_energy")], "spectral_energy", "side_percent")
    core = _aggregate(prepared, CORE_LOW_HZ, CORE_HIGH_HZ)
    presence = _aggregate(prepared, PRESENCE_LOW_HZ, PRESENCE_HIGH_HZ)
    hf = _aggregate(prepared, HF_LOW_HZ, None)
    low = _low_frequency(bass or [], prepared)
    retention_hf = _hypothesis_retention(hypothesis or [])
    retention_core = _spectral_retention(prepared, CORE_LOW_HZ, CORE_HIGH_HZ)
    hf_minus_core = None if hf is None or core is None else hf - core
    return {
        "definition": "frequency-dependent mono fold-down attenuation",
        "slope_definition": _SLOPE,
        "aggregation": _AGGREGATION,
        "eligibility": _ELIGIBILITY,
        "retention_definition": _RETENTION,
        "side_gradient_definition": (
            "Least squares of Side percent against log2 of the geometric center "
            "from 250 Hz upward. Calculated from the Side percentages, not from the mono-delta slope."
        ),
        "mono_delta_source": _source(prepared),
        "energy_floor_db": ENERGY_FLOOR_DB,
        "minimum_bands": MIN_REGRESSION_BANDS,
        "bands": [_public_band(row) for row in prepared],
        "mono_fold_slope_db_per_oct": core_hf["slope"],
        "mono_fold_slope_intercept_db": core_hf["intercept"],
        "mono_fold_slope_r2": core_hf["r2"],
        "mono_fold_slope_band_count": core_hf["count"],
        "mono_fold_slope_core_hf_db_per_oct": core_hf["slope"],
        "mono_fold_slope_core_hf_intercept_db": core_hf["intercept"],
        "mono_fold_slope_core_hf_r2": core_hf["r2"],
        "mono_fold_slope_core_hf_band_count": core_hf["count"],
        "mono_fold_slope_full_db_per_oct": full["slope"],
        "mono_fold_slope_full_intercept_db": full["intercept"],
        "mono_fold_slope_full_r2": full["r2"],
        "mono_fold_slope_full_band_count": full["count"],
        "mono_core_delta_db": core,
        "mono_presence_delta_db": presence,
        "mono_hf_delta_db": hf,
        "mono_hf_minus_core_db": hf_minus_core,
        "pahf": pahf_value(hf_minus_core, core_hf["r2"], core_hf["count"]),
        "pahf_version": PAHF_VERSION,
        "pahf_definition": "max(0, -mono_hf_minus_core_db) * mono_fold_slope_r2",
        "pahf_origin": "original",
        "pahf_scope": "programme",
        "pahf_integration": "linear_energy",
        "mono_fold_version": MONO_FOLD_VERSION,
        "side_gradient_pct_per_oct": side["slope"],
        "side_gradient_intercept_pct": side["intercept"],
        "side_gradient_r2": side["r2"],
        "side_gradient_band_count": side["count"],
        "mono_retention_above_6k_pct": retention_hf,
        "mono_retention_core_pct": retention_core,
        **low,
    }


def pahf_value(hf_minus_core_db: float | None, r2: float | None, band_count: int | None) -> float | None:
    """Version 1 derived descriptor. None stays None. A non-negative HF-Core is 0."""
    if hf_minus_core_db is None or r2 is None or band_count is None:
        return None
    if int(band_count) < MIN_REGRESSION_BANDS:
        return None
    if not math.isfinite(hf_minus_core_db):
        return None
    weight = _regression_weight(r2)
    if weight is None:
        return None
    return max(0.0, -float(hf_minus_core_db)) * weight


def _regression_weight(r2: float) -> float | None:
    """Use R² as a confidence weight. Only float dust outside 0..1 is clipped."""
    if not math.isfinite(r2):
        return None
    if -_R2_NOISE <= r2 < 0.0:
        return 0.0
    if 1.0 < r2 <= 1.0 + _R2_NOISE:
        return 1.0
    if 0.0 <= r2 <= 1.0:
        return float(r2)
    return None


def _row(item: dict) -> dict | None:
    low = finite(item.get("low_hz"))
    high = finite(item.get("high_hz"))
    if low is None or high is None or high <= low:
        return None
    stereo = finite(item.get("stereo_energy"))
    delta = finite(item.get("mono_energy_delta_db"))
    spectral_mid = finite(item.get("spectral_mid_energy"))
    spectral_side = finite(item.get("spectral_side_energy"))
    if spectral_mid is None and "spectral_mid_energy" not in item:
        spectral_mid = finite(item.get("mid_energy"))
        spectral_side = finite(item.get("side_energy"))
    source = "time_domain" if delta is not None and stereo is not None and stereo > 0.0 else None
    if source is None and spectral_mid is not None and spectral_side is not None:
        spectral_total = spectral_mid + spectral_side
        delta = ratio_db(spectral_mid, spectral_total)
        if delta is not None and spectral_total > 0.0:
            stereo = spectral_total
            source = "spectral_fallback"
    spectral_energy = None
    if spectral_mid is not None and spectral_side is not None:
        spectral_energy = spectral_mid + spectral_side
    return {
        "name": item.get("name"),
        "low_hz": float(low),
        "high_hz": float(high),
        "mono_delta_db": delta,
        "stereo_energy": stereo,
        "mid_percent": finite(item.get("mid_percent")),
        "side_percent": finite(item.get("side_percent")),
        "correlation": finite(item.get("correlation")),
        "spectral_mid_energy": spectral_mid,
        "spectral_side_energy": spectral_side,
        "spectral_energy": spectral_energy,
        "mono_retention_percent": finite(item.get("mono_retention_percent")),
        "source": source,
    }


def _public_band(row: dict) -> dict:
    return {
        "name": row["name"],
        "low_hz": row["low_hz"],
        "high_hz": row["high_hz"],
        "center_hz": math.sqrt(row["low_hz"] * row["high_hz"]) if row["low_hz"] > 0.0 else None,
        "mono_delta_db": row["mono_delta_db"],
        "mid_percent": row["mid_percent"],
        "side_percent": row["side_percent"],
        "correlation": row["correlation"],
        "stereo_energy": row["stereo_energy"],
        "eligible": bool(row.get("eligible")),
    }


def _mark_eligible(rows: list[dict]) -> None:
    """Eligibility uses the strongest positive band in this measurement."""
    energies = [
        float(row["stereo_energy"])
        for row in rows
        if row["mono_delta_db"] is not None and row["stereo_energy"] is not None and row["stereo_energy"] > 0.0
    ]
    strongest = max(energies) if energies else 0.0
    floor = strongest * 10.0 ** (-ENERGY_FLOOR_DB / 10.0)
    for row in rows:
        energy = row["stereo_energy"]
        row["eligible"] = bool(
            row["low_hz"] > 0.0
            and row["mono_delta_db"] is not None
            and energy is not None
            and energy > 0.0
            and math.isfinite(energy)
            and math.isfinite(row["mono_delta_db"])
            and strongest > 0.0
            and energy >= floor
        )


def _eligible_energy(row: dict) -> bool:
    return _eligible_named(row, "stereo_energy") and row["mono_delta_db"] is not None


def _eligible_named(row: dict, energy_key: str) -> bool:
    energy = row.get(energy_key)
    return bool(row["low_hz"] > 0.0 and energy is not None and energy > 0.0 and math.isfinite(energy))


def _fit(rows: list[dict], energy_key: str, value_key: str) -> dict:
    empty = {"slope": None, "intercept": None, "r2": None, "count": 0}
    usable = []
    for row in rows:
        value = row.get(value_key)
        energy = row.get(energy_key)
        if value is None or energy is None or energy <= 0.0 or row["low_hz"] <= 0.0:
            continue
        if not math.isfinite(value) or not math.isfinite(energy):
            continue
        usable.append(row)
    if not usable:
        return empty
    strongest = max(float(row[energy_key]) for row in usable)
    floor = strongest * 10.0 ** (-ENERGY_FLOOR_DB / 10.0)
    kept = [row for row in usable if float(row[energy_key]) >= floor]
    if len(kept) < MIN_REGRESSION_BANDS:
        empty["count"] = len(kept)
        return empty
    centers = np.array([math.log2(math.sqrt(row["low_hz"] * row["high_hz"])) for row in kept], dtype=np.float64)
    values = np.array([float(row[value_key]) for row in kept], dtype=np.float64)
    design = np.column_stack((np.ones(centers.size), centers))
    solution, _, _, _ = np.linalg.lstsq(design, values, rcond=None)
    intercept = float(solution[0])
    slope = float(solution[1])
    predicted = intercept + slope * centers
    residual = values - predicted
    ss_res = float(np.dot(residual, residual))
    centered = values - float(np.mean(values))
    ss_tot = float(np.dot(centered, centered))
    scale = max(1e-12, float(np.max(np.abs(values))))
    if ss_tot <= (1e-9 * scale) ** 2:
        r2 = 1.0 if ss_res <= (1e-8 * scale) ** 2 else 0.0
    else:
        r2 = 1.0 - ss_res / ss_tot
    if not math.isfinite(slope) or not math.isfinite(intercept) or not math.isfinite(r2):
        return empty
    return {"slope": slope, "intercept": intercept, "r2": r2, "count": int(centers.size)}


def _aggregate(rows: list[dict], low_hz: float, high_hz: float | None) -> float | None:
    stereo = 0.0
    mid = 0.0
    found = False
    for row in rows:
        if row["low_hz"] + 1e-6 < low_hz:
            continue
        if high_hz is not None and row["high_hz"] - 1e-6 > high_hz:
            continue
        if not row.get("eligible"):
            continue
        if row["mono_delta_db"] is None or row["stereo_energy"] is None or row["stereo_energy"] <= 0.0:
            continue
        if not math.isfinite(row["mono_delta_db"]) or not math.isfinite(row["stereo_energy"]):
            continue
        stereo += float(row["stereo_energy"])
        mid += float(row["stereo_energy"]) * 10.0 ** (float(row["mono_delta_db"]) / 10.0)
        found = True
    if not found or stereo <= 0.0 or mid <= 0.0:
        return None
    return ratio_db(mid, stereo)


def _spectral_retention(rows: list[dict], low_hz: float, high_hz: float) -> float | None:
    mid = 0.0
    total = 0.0
    found = False
    for row in rows:
        if row["low_hz"] + 1e-6 < low_hz or row["high_hz"] - 1e-6 > high_hz:
            continue
        if row["spectral_mid_energy"] is None or row["spectral_side_energy"] is None:
            continue
        mid += float(row["spectral_mid_energy"])
        total += float(row["spectral_mid_energy"]) + float(row["spectral_side_energy"])
        found = True
    if not found or total <= 0.0:
        return None
    return 100.0 * mid / total


def _hypothesis_retention(rows: list[dict]) -> float | None:
    for item in rows:
        if item.get("name") == "high" or (
            finite(item.get("low_hz")) == 6000.0 and finite(item.get("high_hz")) == 20000.0
        ):
            return finite(item.get("mono_retention_percent"))
    return None


def _low_frequency(bass: list[dict], detail: list[dict]) -> dict:
    chosen = None
    for item in bass:
        if finite(item.get("high_hz")) == 120.0:
            chosen = item
            break
    sub = next((row for row in detail if row["low_hz"] == 20.0 and row["high_hz"] == 80.0), None)
    lf_delta = None if chosen is None else finite(chosen.get("mono_energy_delta_db"))
    if lf_delta is None and sub is not None:
        lf_delta = sub["mono_delta_db"]
    return {
        "lf_side_percent_below_120": None if chosen is None else finite(chosen.get("side_percent")),
        "lf_correlation": None if chosen is None else finite(chosen.get("correlation")),
        "lf_mono_delta_db": lf_delta,
        "lf_sub_mono_delta_db": None if sub is None else sub["mono_delta_db"],
    }


def _source(rows: list[dict]) -> str | None:
    sources = {row["source"] for row in rows if row["source"]}
    if sources == {"time_domain"}:
        return "time_domain"
    if sources == {"spectral_fallback"}:
        return "spectral_fallback"
    if sources:
        return "mixed"
    return None
