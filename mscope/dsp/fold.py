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
from mscope.models.config import Band

MIN_REGRESSION_BANDS = 3
ENERGY_FLOOR_DB = 60.0
# A step this close to zero is flat. Larger moves are upward or downward.
FLAT_STEP_DB = 0.05
# File-analysis windows. They follow the existing 0.1 s level hop: 30 hops and 10 hops.
WINDOW_DURATION_SECONDS = 3.0
WINDOW_HOP_SECONDS = 1.0
WINDOW_LEVEL_HOP_SECONDS = 0.1
WINDOW_HOP_COUNT = 30
WINDOW_STRIDE_HOPS = 10
# PAHF: Pillow-Attenuated High Frequency.
# Confidence-weighted coherent high-frequency attenuation during mono fold-down.
# Formula version 1 is frozen: max(0, -mono_hf_minus_core_db) * R².
# A later formula needs a new name. Do not retune this one against a corpus.
PAHF_VERSION = "1"
# Version 2 is a separate index. It does not replace or reinterpret version 1.
# Score = A + R + D. A and D are dB. R is the version-1 penalty. The sum is not a dB measurement.
PAHF_V2_VERSION = "2"
PAHF_V2_DEFINITION = (
    "A + R + D; "
    "A = max(0, -mono_hf_delta_db); "
    "R = pahf version 1; "
    "T = max(0, -mono_hf_delta_window_p10_db); "
    "D = max(0, T - A). "
    "The result is a score assembled from those components, not a physical dB measurement."
)
HF_DELTA_WINDOW_METHOD_VERSION = "1"
# Identity of the current fold regression. This is not a coefficient change.
MONO_FOLD_VERSION = "1"
# Supporting descriptors added beside version 1. They do not enter the product.
MONO_FOLD_METHOD_VERSION = "1"
HIGH_RESOLUTION_FOLD_VERSION = "1"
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
_ADJUSTED = (
    "adjusted_R² = 1 - (1 - R²) * (n - 1) / (n - 2), where n is the number of "
    "bands in the primary fold fit. It is null when the fit is unavailable or n <= 2. "
    "Raw R² is unchanged. PAHF version 1 still multiplies by raw R²."
)
_SPEARMAN = (
    "Spearman rho is the rank correlation of log-frequency order with mono "
    "fold attenuation on the same bands that entered the primary fit. "
    "R² asks how linear the trend is. Rho asks how consistently monotonic it is. "
    "Ties use average ranks. Rho is null when fewer than two bands are available "
    "or when either ranking has no variation, including the case where every "
    "eligible attenuation is tied. It is not part of PAHF version 1."
)
_STEPS = (
    "Downward, upward, and flat steps compare eligible bands that are neighbors "
    "in frequency order. A band that is missing or ineligible breaks the chain "
    "and is not compared across. A higher band is downward when its mono delta "
    f"is more than {FLAT_STEP_DB:.2f} dB more negative than the band below it, "
    f"upward when it is more than {FLAT_STEP_DB:.2f} dB less negative, and flat otherwise. "
    "possible_steps counts those neighbor pairs. This is a count, not a score."
)
_HF_STEP = (
    "mono_hf_step_db = mono_hf_delta_db - mono_presence_delta_db. "
    "Presence is 2-6 kHz and HF is 6-20 kHz. A negative value means the HF "
    "region is attenuated more than the presence region. This is a diagnostic, "
    "not a detector, and it does not replace mono_hf_minus_core_db."
)
HR_FIELDS = (
    "mono_fold_hr_slope_db_per_oct",
    "mono_fold_hr_r2",
    "mono_fold_hr_adjusted_r2",
    "mono_fold_hr_spearman_rho",
    "mono_fold_hr_fit_band_count",
    "high_resolution_fold_method_version",
    "high_resolution_bands",
)


def third_octave_bands(start_hz: float = 250.0, stop_hz: float = 16000.0) -> tuple[Band, ...]:
    """Geometric 1/3-octave centers from 250 Hz through 16 kHz.

    Edges meet: each band is ``center / 2^(1/6)`` to ``center * 2^(1/6)``.
    These bands are not part of the display table or the configuration hash.
    """
    half = 2.0 ** (1.0 / 6.0)
    bands = []
    for index in range(0, 64):
        center = float(start_hz) * (2.0 ** (index / 3.0))
        if center > float(stop_hz) * (1.0 + 1e-9):
            break
        low = center / half
        high = center * half
        bands.append(Band(f"hr_{index}", low, high, f"{center:.1f} Hz"))
    return tuple(bands)


THIRD_OCTAVE_BANDS = third_octave_bands()


def adjusted_r2(r2: float | None, count: int | None) -> float | None:
    """One-predictor adjusted R². Null when the fit or the sample size cannot support it."""
    if r2 is None or count is None:
        return None
    n = int(count)
    if n <= 2:
        return None
    try:
        value = float(r2)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    adjusted = 1.0 - (1.0 - value) * (n - 1) / (n - 2)
    if not math.isfinite(adjusted):
        return None
    return adjusted


def spearman_rho(x_values, y_values) -> float | None:
    """Spearman rank correlation with average ranks for ties. Null when a ranking does not vary."""
    x_list = [float(value) for value in x_values]
    y_list = [float(value) for value in y_values]
    if len(x_list) != len(y_list) or len(x_list) < 2:
        return None
    if not all(math.isfinite(value) for value in x_list + y_list):
        return None
    x_ranks = _average_ranks(np.asarray(x_list, dtype=np.float64))
    y_ranks = _average_ranks(np.asarray(y_list, dtype=np.float64))
    x_centered = x_ranks - float(np.mean(x_ranks))
    y_centered = y_ranks - float(np.mean(y_ranks))
    denom = math.sqrt(float(np.dot(x_centered, x_centered)) * float(np.dot(y_centered, y_centered)))
    if denom <= 0.0:
        return None
    rho = float(np.dot(x_centered, y_centered) / denom)
    if not math.isfinite(rho):
        return None
    if 1.0 < rho <= 1.0 + 1e-9:
        return 1.0
    if -1.0 - 1e-9 <= rho < -1.0:
        return -1.0
    if rho < -1.0 or rho > 1.0:
        return None
    return rho


def window_distribution(pahf_values: list[float], hf_values: list[float], *, observed: int, valid: int) -> dict:
    """Percentiles of valid window PAHF samples. Invalid windows stay out of the percentiles."""
    pahf = _finite_list(pahf_values)
    hf = _finite_list(hf_values)
    p10 = _percentile(pahf, 10)
    p25 = _percentile(pahf, 25)
    p75 = _percentile(pahf, 75)
    p90 = _percentile(pahf, 90)
    return {
        "pahf_window_count": int(observed),
        "pahf_window_valid_count": int(valid),
        "pahf_window_min": None if not pahf else float(min(pahf)),
        "pahf_window_p10": p10,
        "pahf_window_p25": p25,
        "pahf_window_median": _percentile(pahf, 50),
        "pahf_window_p75": p75,
        "pahf_window_p90": p90,
        "pahf_window_max": None if not pahf else float(max(pahf)),
        "pahf_window_iqr": None if p25 is None or p75 is None else float(p75 - p25),
        "pahf_window_p90_minus_p10": None if p10 is None or p90 is None else float(p90 - p10),
        "mono_hf_minus_core_window_median_db": _percentile(hf, 50),
        "mono_hf_minus_core_window_p10_db": _percentile(hf, 10),
        "window_duration_seconds": WINDOW_DURATION_SECONDS,
        "window_hop_seconds": WINDOW_HOP_SECONDS,
        "window_level_hop_seconds": WINDOW_LEVEL_HOP_SECONDS,
    }


def hf_delta_window_distribution(values: list[float], *, observed: int, valid: int) -> dict:
    """Percentiles of valid window HF mono deltas. A lower percentile is more loss.

    Invalid windows increment the count and stay out of the percentiles. They are
    not stored as 0 dB. Position is ``(n - 1) * q / 100``.
    """
    clean = _finite_list(values)
    p10 = _percentile(clean, 10)
    p25 = _percentile(clean, 25)
    p75 = _percentile(clean, 75)
    p90 = _percentile(clean, 90)
    return {
        "mono_hf_delta_window_count": int(observed),
        "mono_hf_delta_window_valid_count": int(valid),
        "mono_hf_delta_window_min_db": None if not clean else float(min(clean)),
        "mono_hf_delta_window_p10_db": p10,
        "mono_hf_delta_window_p25_db": p25,
        "mono_hf_delta_window_median_db": _percentile(clean, 50),
        "mono_hf_delta_window_p75_db": p75,
        "mono_hf_delta_window_p90_db": p90,
        "mono_hf_delta_window_max_db": None if not clean else float(max(clean)),
        "mono_hf_delta_window_iqr_db": None if p25 is None or p75 is None else float(p75 - p25),
        "mono_hf_delta_window_method_version": HF_DELTA_WINDOW_METHOD_VERSION,
    }


def mono_fold_report(
    detail: list[dict] | None,
    bass: list[dict] | None = None,
    hypothesis: list[dict] | None = None,
    high_resolution: list[dict] | None = None,
    regions: list[dict] | None = None,
) -> dict:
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
    hf_step = None if hf is None or presence is None else hf - presence
    shape = _shape_descriptors(core_hf_rows, core_hf["rows"])
    if high_resolution is None:
        hr_slope = hr_r2 = hr_adjusted = hr_rho = hr_count = None
        hr_version = None
        hr_public = None
    else:
        hr_prepared = [row for row in (_row(item) for item in high_resolution) if row is not None]
        _mark_eligible(hr_prepared)
        hr_fit = _fit([row for row in hr_prepared if _eligible_energy(row)], "stereo_energy", "mono_delta_db")
        hr_shape = _shape_descriptors(hr_prepared, hr_fit["rows"])
        hr_slope = hr_fit["slope"]
        hr_r2 = hr_fit["r2"]
        hr_adjusted = adjusted_r2(hr_fit["r2"], hr_fit["count"])
        hr_rho = hr_shape["rho"]
        hr_count = hr_fit["count"]
        hr_version = HIGH_RESOLUTION_FOLD_VERSION
        hr_public = _hr_records(hr_prepared, hr_fit["rows"])
    pools = list(regions or []) + list(hypothesis or []) + list(detail or [])
    report = {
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
        "mono_fold_fit_band_count": core_hf["count"],
        "mono_fold_adjusted_r2": adjusted_r2(core_hf["r2"], core_hf["count"]),
        "mono_fold_spearman_rho": shape["rho"],
        "mono_fold_downward_steps": shape["down"],
        "mono_fold_upward_steps": shape["up"],
        "mono_fold_flat_steps": shape["flat"],
        "mono_fold_possible_steps": shape["possible"],
        "flat_step_tolerance_db": FLAT_STEP_DB,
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
        "mono_hf_step_db": hf_step,
        "mono_core_corr": _region_correlation(pools, CORE_LOW_HZ, CORE_HIGH_HZ),
        "mono_presence_corr": _region_correlation(pools, PRESENCE_LOW_HZ, PRESENCE_HIGH_HZ),
        "mono_hf_corr": _region_correlation(pools, HF_LOW_HZ, 20000.0, name="high"),
        "pahf": pahf_value(hf_minus_core, core_hf["r2"], core_hf["count"]),
        "pahf_version": PAHF_VERSION,
        "pahf_definition": "max(0, -mono_hf_minus_core_db) * mono_fold_slope_r2",
        "pahf_origin": "original",
        "pahf_scope": "programme",
        "pahf_integration": "linear_energy",
        "mono_fold_version": MONO_FOLD_VERSION,
        "mono_fold_method_version": MONO_FOLD_METHOD_VERSION,
        "adjusted_r2_definition": _ADJUSTED,
        "spearman_definition": _SPEARMAN,
        "downward_step_definition": _STEPS,
        "hf_step_definition": _HF_STEP,
        "mono_fold_hr_slope_db_per_oct": hr_slope,
        "mono_fold_hr_r2": hr_r2,
        "mono_fold_hr_adjusted_r2": hr_adjusted,
        "mono_fold_hr_spearman_rho": hr_rho,
        "mono_fold_hr_fit_band_count": hr_count,
        "high_resolution_fold_method_version": hr_version,
        "high_resolution_bands": hr_public,
        **window_distribution([], [], observed=0, valid=0),
        **hf_delta_window_distribution([], observed=0, valid=0),
        "side_gradient_pct_per_oct": side["slope"],
        "side_gradient_intercept_pct": side["intercept"],
        "side_gradient_r2": side["r2"],
        "side_gradient_band_count": side["count"],
        "mono_retention_above_6k_pct": retention_hf,
        "mono_retention_core_pct": retention_core,
        **low,
    }
    refresh_pahf_v2(report)
    return report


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


def absolute_hf_loss(hf_delta_db: float | None) -> float | None:
    """A = max(0, -HF Δ). None stays None. A positive HF delta contributes 0."""
    if hf_delta_db is None:
        return None
    try:
        value = float(hf_delta_db)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return max(0.0, -value)


def pahf_v2_fields(
    hf_delta_db: float | None,
    relative_penalty: float | None,
    tail_p10_db: float | None,
    *,
    temporal_known: bool,
) -> dict:
    """Version 2 components. R is the stored version-1 PAHF, not a new fit.

    ``temporal_known`` is false when the record has no HF-delta window distribution.
    Missing temporal evidence leaves D, T, and the full score null. It is not
    stored as D = 0. A measured distribution with no valid p10 uses the static
    score and records that fallback.
    """
    absolute = absolute_hf_loss(hf_delta_db)
    relative = _finite_or_none(relative_penalty)
    static = None if absolute is None or relative is None else float(absolute + relative)
    tail = None
    dynamic = None
    if temporal_known:
        tail = absolute_hf_loss(tail_p10_db) if tail_p10_db is not None else None
        # absolute_hf_loss(0) is 0. A missing p10 stays None, which is not T = 0.
        if tail_p10_db is None:
            tail = None
        if absolute is not None and tail is not None:
            dynamic = max(0.0, tail - absolute)
    if static is None:
        origin = None
        full = None
    elif not temporal_known:
        origin = "derived_static"
        full = None
    elif tail is None:
        origin = "static_fallback"
        full = static
    else:
        origin = "temporal"
        full = float(absolute + relative + dynamic)
    return {
        "pahf_v2": full,
        "pahf_v2_static": static,
        "pahf_v2_version": PAHF_V2_VERSION,
        "pahf_v2_definition": PAHF_V2_DEFINITION,
        "pahf_v2_absolute_loss_db": absolute,
        "pahf_v2_relative_penalty": relative,
        "pahf_v2_dynamic_excess_db": dynamic,
        "pahf_v2_tail_loss_db": tail,
        "pahf_v2_origin": origin,
    }


def refresh_pahf_v2(fold: dict) -> dict:
    """Fill version 2 from the HF delta, version-1 PAHF, and a stored p10.

    Version 1 fields are left as they are. A p10 is used only when this record
    already carries the HF-delta window distribution.
    """
    temporal_known = "mono_hf_delta_window_count" in fold or "mono_hf_delta_window_p10_db" in fold
    if fold.get("pahf_v2_origin") == "derived_static" and "mono_hf_delta_window_count" not in fold:
        temporal_known = False
    tail = fold.get("mono_hf_delta_window_p10_db") if temporal_known else None
    fold.update(pahf_v2_fields(fold.get("mono_hf_delta_db"), fold.get("pahf"), tail, temporal_known=temporal_known))
    return fold


def _finite_or_none(value) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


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


def reproduce_hr_fit(bands: list[dict] | None) -> dict:
    """Recompute the high-resolution fit from serialized band rows alone.

    Eligibility is the stored flag. The slope uses the stored edges and mono
    delta. Eligible rows are given equal energy so the 60 dB floor does not
    drop a row the record already marked eligible.
    """
    rows = []
    for item in bands or []:
        if not isinstance(item, dict) or item.get("eligible") is not True:
            continue
        low = finite(item.get("low_hz"))
        high = finite(item.get("high_hz"))
        delta = finite(item.get("mono_delta_db"))
        if low is None or high is None or high <= low or delta is None:
            continue
        rows.append(
            {
                "low_hz": float(low),
                "high_hz": float(high),
                "mono_delta_db": float(delta),
                "stereo_energy": 1.0,
            }
        )
    fit = _fit(rows, "stereo_energy", "mono_delta_db")
    shape = _shape_descriptors(rows, fit["rows"])
    return {
        "mono_fold_hr_slope_db_per_oct": fit["slope"],
        "mono_fold_hr_r2": fit["r2"],
        "mono_fold_hr_adjusted_r2": adjusted_r2(fit["r2"], fit["count"]),
        "mono_fold_hr_spearman_rho": shape["rho"],
        "mono_fold_hr_fit_band_count": fit["count"],
    }


def _hr_records(prepared: list[dict], kept: list[dict]) -> list[dict]:
    """Ascending-frequency evidence for one high-resolution fit."""
    kept_ids = {id(row) for row in kept}
    usable = [row for row in prepared if _hr_measurable(row)]
    strongest = max((float(row["stereo_energy"]) for row in usable), default=0.0)
    floor = strongest * 10.0 ** (-ENERGY_FLOOR_DB / 10.0)
    records = []
    for row in prepared:
        low = float(row["low_hz"])
        high = float(row["high_hz"])
        eligible = id(row) in kept_ids
        records.append(
            {
                "name": row["name"],
                "center_hz": math.sqrt(low * high) if low > 0.0 else None,
                "low_hz": low,
                "high_hz": high,
                "mono_delta_db": row["mono_delta_db"],
                "mid_percent": row["mid_percent"],
                "side_percent": row["side_percent"],
                "correlation": row["correlation"],
                "mid_energy": row["spectral_mid_energy"],
                "side_energy": row["spectral_side_energy"],
                "stereo_energy": row["stereo_energy"],
                "eligible": eligible,
                "ineligible_reason": None if eligible else _hr_reason(row, floor),
            }
        )
    records.sort(key=lambda item: (item["center_hz"] is None, item["center_hz"] or 0.0, item["low_hz"]))
    return records


def _hr_measurable(row: dict) -> bool:
    delta = row.get("mono_delta_db")
    energy = row.get("stereo_energy")
    return bool(
        row["low_hz"] > 0.0
        and delta is not None
        and energy is not None
        and energy > 0.0
        and math.isfinite(delta)
        and math.isfinite(energy)
    )


def _hr_reason(row: dict, floor: float) -> str:
    if not _hr_measurable(row):
        return "non_finite"
    if float(row["stereo_energy"]) < floor:
        return "below_energy_threshold"
    return "non_finite"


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
    empty = {"slope": None, "intercept": None, "r2": None, "count": 0, "rows": []}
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
        empty["rows"] = kept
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
        empty["count"] = int(centers.size)
        empty["rows"] = kept
        return empty
    return {"slope": slope, "intercept": intercept, "r2": r2, "count": int(centers.size), "rows": kept}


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


def _shape_descriptors(ordered_rows: list[dict], kept_rows: list[dict]) -> dict:
    """Spearman and neighbor steps for the bands that entered one fit."""
    kept = {id(row) for row in kept_rows}
    ordered = sorted(ordered_rows, key=lambda row: (row["low_hz"], row["high_hz"]))
    down = up = flat = possible = 0
    for left, right in zip(ordered, ordered[1:]):
        if id(left) not in kept or id(right) not in kept:
            continue
        if left["mono_delta_db"] is None or right["mono_delta_db"] is None:
            continue
        possible += 1
        delta = float(right["mono_delta_db"]) - float(left["mono_delta_db"])
        if delta < -FLAT_STEP_DB:
            down += 1
        elif delta > FLAT_STEP_DB:
            up += 1
        else:
            flat += 1
    usable = [
        row
        for row in kept_rows
        if row["mono_delta_db"] is not None and row["low_hz"] > 0.0 and row["high_hz"] > row["low_hz"]
    ]
    usable.sort(key=lambda row: math.log2(math.sqrt(row["low_hz"] * row["high_hz"])))
    rho = spearman_rho(
        [math.log2(math.sqrt(row["low_hz"] * row["high_hz"])) for row in usable],
        [float(row["mono_delta_db"]) for row in usable],
    )
    return {"rho": rho, "down": down, "up": up, "flat": flat, "possible": possible}


def _region_correlation(pools: list[dict], low_hz: float, high_hz: float, name: str | None = None) -> float | None:
    """Correlation of the one band whose edges match, otherwise the named band."""
    named = None
    for item in pools:
        if not isinstance(item, dict):
            continue
        if name is not None and item.get("name") == name and named is None:
            named = finite(item.get("correlation"))
        low = finite(item.get("low_hz"))
        high = finite(item.get("high_hz"))
        if low is None or high is None:
            continue
        if abs(low - low_hz) <= 1e-6 and abs(high - high_hz) <= 1e-6:
            return finite(item.get("correlation"))
    return named


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and values[order[stop]] == values[order[start]]:
            stop += 1
        average = 0.5 * ((start + 1) + stop)
        for index in range(start, stop):
            ranks[order[index]] = average
        start = stop
    return ranks


def _percentile(values: list[float], quantile: float) -> float | None:
    """Linear percentile. Position is (n - 1) * q / 100."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * (float(quantile) / 100.0)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return float(ordered[low])
    weight = position - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def _finite_list(values: list[float]) -> list[float]:
    clean = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            clean.append(number)
    return clean


def _source(rows: list[dict]) -> str | None:
    sources = {row["source"] for row in rows if row["source"]}
    if sources == {"time_domain"}:
        return "time_domain"
    if sources == {"spectral_fallback"}:
        return "spectral_fallback"
    if sources:
        return "mixed"
    return None
