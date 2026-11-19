"""Shared metric names and the experimental mono-translation index."""

from __future__ import annotations

from mscope import EXPERIMENTAL_FORMULA_VERSION, EXPERIMENTAL_NOTICE
from mscope.dsp.numbers import clamp
from mscope.models.config import EXPERIMENTAL_WEIGHTS

DEFINITIONS = {
    "mid": "(L + R) / 2",
    "side": "(L - R) / 2",
    "sum": "L + R, the raw sum. Its energy is four times normalized Mid energy.",
    "diff": "L - R, the raw difference. Its energy is four times normalized Side energy.",
    "energy": "E_X = mean(X^2). Mid percent uses normalized Mid and Side, not the raw sum and difference.",
    "mid_percent": "100 * E_M / (E_M + E_S)",
    "side_percent": "100 * E_S / (E_M + E_S)",
    "mono_retention_percent": (
        "100 * E_M / (E_M + E_S). This is the fraction of stereo energy that remains in a "
        "conventional L+R mono fold. It is not perceptual loudness."
    ),
    "side_mid_db": "10 * log10(E_S / E_M). Null when either energy is zero.",
    "correlation": "sum(L*R) / sqrt(sum(L^2) * sum(R^2)), without mean removal.",
    "identity": "E_L + E_R = 2 * (E_M + E_S)",
    "stereo_energy": "(E_L + E_R) / 2, which equals E_M + E_S for the normalized matrix.",
    "rms_dbfs": (
        "10 * log10(mean(x^2)). Null when the mean square is zero or the level is below -150 dB. "
        "The display shows that null as -inf."
    ),
    "peak_dbfs": "20 * log10(max(abs(x))). Null when the peak is zero.",
    "stereo_peak_dbfs": "20 * log10(max(max(abs(L)), max(abs(R)))). Same value as sample_peak_dbfs.",
    "crest_factor_db": (
        "stereo_peak_dbfs - stereo_rms_dbfs. The signal is the stereo pair: the peak is the "
        "louder channel sample, and the RMS is 10 log10((E_L + E_R) / 2)."
    ),
    "mono_energy_delta_db": (
        "10 * log10(E_M / stereo_energy), which is 10 * log10(Mid% / 100) when Mid% comes from "
        "the same energies. 100% Mid is 0 dB, 50% Mid is about -3.01 dB. Null when Mid energy "
        "is zero or the signal is silent. This is not the gain of a raw L+R sum."
    ),
    "relative_band_level_db": (
        "Band stereo RMS dBFS minus full-band stereo RMS dBFS over the same samples. "
        "The Butterworth bands are not a perfect energy partition, so this is not a percent of the spectrum."
    ),
    "band_levels": (
        "Absolute band energies, RMS, and peak are measured on a 4th-order Butterworth "
        "bandpass of every sample. Mid percent, Side percent, correlation, coherence, and "
        "phase remain the Welch one-sided spectrum."
    ),
    "scbi": (
        "experimental SCBI. New reports use 0.3.2, a slow programme estimate. "
        "Fast levels and the 15 second phrase describe what is happening now. "
        "The displayed score remembers about 90 seconds of active programme, so a short gap does not clear it. "
        "A pause freezes that memory. Reports that already store 0.1.0, 0.2.0, 0.3.0, or 0.3.1 keep that score. "
        "A uniform gain change does not move the score. "
        "It is not a standardized audio metric and it is not an overall rating of mix quality."
    ),
    "low_frequency": (
        "Diagnostic slices at 20-40, 40-60, 60-80, 80-120, and 120-250 Hz, plus sums of those energies. "
        "Energy density divides a slice's energy by its bandwidth because raw integrated energy grows with bandwidth."
    ),
    "loudness": (
        "ITU-R BS.1770-5 Annex 1 K-weighted programme loudness. "
        "LUFS and LKFS are the same number. "
        "Momentary is an ungated 400 ms block. Short-term is an ungated 3 s block. "
        "Integrated is the gated start-to-stop value. A 10 s or 30 s rolling window is not Integrated. "
        "dBFS is the sample peak. dBTP is the oversampled true peak. They are not interchangeable. "
        "The profile, alignment level, meter reference, and display range do not change these measurements. "
        "A numeric comparison with a target is not a certification of the meter."
    ),
    "lra": (
        "EBU Tech 3342 loudness range, in LU. "
        "It is the difference between the high and low percentiles of gated short-term loudness."
    ),
    "plr": "True peak in dBTP minus integrated loudness in LUFS. A derived MScope metric, not a BS.1770 requirement.",
    "psr": (
        "Minimum, over each 3 s short-term window, of that window's true peak in dBTP minus that window's "
        "short-term loudness. A derived MScope metric. A smaller number is less headroom."
    ),
    "mono_fold": (
        "Frequency-dependent mono fold-down attenuation. "
        "Each band reuses mono_energy_delta_db, which is 10 log10(E_M / stereo_energy). "
        "The slope is a least-squares line of that attenuation against log2 of the band center. "
        "The primary slope starts at 250 Hz so low-frequency Side energy stays in its own fields. "
        "Region values sum the energies and convert once. They are not an average of decibel values. "
        "The Side gradient is fitted to Side percent on its own. "
        "These are descriptions of the measured shape. They are not a score."
    ),
    "pahf": (
        "Derived research descriptor, formula version 1: "
        "max(0, -mono_hf_minus_core_db) * mono_fold_slope_r2. "
        "The first term is high-frequency fold-down loss relative to the musical core. "
        "R² is the fit of the 250 Hz to 20 kHz mono fold-down slope. "
        "PAHF does not use the slope magnitude. It is not a 0 to 100 index, "
        "not a quality score, and not evidence of a production technique. "
        "The slope stays stored beside it. Version 1 is frozen."
    ),
    "pahf_v2": (
        "Separate score, formula version 2: A + R + D. "
        "A is max(0, -mono_hf_delta_db), the absolute 6-20 kHz mono fold loss. "
        "R is PAHF version 1 and is not recomputed from another fit. "
        "T is max(0, -mono_hf_delta_window_p10_db) when that percentile exists. "
        "D is max(0, T - A). Missing temporal evidence leaves D null rather than zero. "
        "A and D are in dB. The sum is a score, not a physical dB measurement. "
        "LRA, crest factor, stereo width, and version-1 window statistics are not inputs. "
        "Version 1 stays stored beside it."
    ),
    "mono_retention_above_6k_pct": (
        "Existing 6000-20000 Hz mono retention: 100 * spectral E_M / (spectral E_M + spectral E_S). "
        "The denominator is spectral Mid plus Side energy, not loudness and not RMS."
    ),
}


def experimental_index(
    bass_mono_retention: float | None,
    core_retention: float | None,
    presence_retention: float | None,
    negative_correlation_percent: float | None,
    lf_side_percent: float | None,
) -> dict:
    """Version 0.1.0 heuristic. Weights are provisional and not a standard."""
    components = {
        "bass_mono_retention": bass_mono_retention,
        "core_band_retention": core_retention,
        "presence_band_retention": presence_retention,
        "negative_correlation_complement": None
        if negative_correlation_percent is None
        else 100.0 - negative_correlation_percent,
        "lf_side_complement": None if lf_side_percent is None else 100.0 - lf_side_percent,
    }
    available = {key: value for key, value in components.items() if value is not None}
    weights = dict(EXPERIMENTAL_WEIGHTS)
    if not available:
        value = None
        used_weights = {key: weights[key] for key in weights}
    else:
        weight_sum = sum(weights[key] for key in available)
        value = 0.0
        used_weights = {}
        for key, component in available.items():
            used_weights[key] = weights[key] / weight_sum
            bounded = clamp(component, 0.0, 100.0)
            value += used_weights[key] * (0.0 if bounded is None else bounded)
    return {
        "experimental": True,
        "weights_frozen": False,
        "notice": EXPERIMENTAL_NOTICE,
        "formula_version": EXPERIMENTAL_FORMULA_VERSION,
        "value": value,
        "weights": weights,
        "normalized_weights": used_weights,
        "components": components,
        "purpose": (
            "Compare this heuristic with listening tests. It is not a standardized "
            "audio metric and it does not predict commercial results. Raw measurements remain authoritative."
        ),
    }
