"""Mono fold-down shape. The raw band measurements stay the source of the fit."""

from __future__ import annotations

import json

import numpy as np
import pytest

from mscope.analysis.engine import StreamingAnalyzer
from mscope.dsp.fold import mono_fold_report
from mscope.models.config import AnalysisConfig
from mscope.reports.json_writer import dumps
from mscope.ui.live import render_text

EDGES = (
    ("sub", 20.0, 80.0),
    ("bass", 80.0, 250.0),
    ("low_mid", 250.0, 500.0),
    ("mid", 500.0, 2000.0),
    ("presence", 2000.0, 6000.0),
    ("brilliance", 6000.0, 12000.0),
    ("air", 12000.0, 20000.0),
)


def _bands(deltas, sides, energies=None) -> list[dict]:
    rows = []
    for index, (name, low, high) in enumerate(EDGES):
        energy = 1.0 if energies is None else energies[index]
        side = sides[index]
        delta = deltas[index]
        fraction = 0.0 if side is None else (100.0 - side) / 100.0
        side_fraction = 0.0 if side is None else side / 100.0
        rows.append(
            {
                "name": name,
                "low_hz": low,
                "high_hz": high,
                "mono_energy_delta_db": delta,
                "stereo_energy": energy,
                "mid_percent": None if side is None else 100.0 - side,
                "side_percent": side,
                "correlation": 0.5,
                "spectral_mid_energy": None if energy is None else energy * fraction,
                "spectral_side_energy": None if energy is None else energy * side_fraction,
                "mono_retention_percent": None if side is None else 100.0 - side,
            }
        )
    return rows


def _report(deltas, sides, energies=None, bass=None, hypothesis=None) -> dict:
    return mono_fold_report(_bands(deltas, sides, energies), bass or [], hypothesis or [])


def test_equal_attenuation_has_a_flat_slope():
    result = _report([-1.5] * 7, [20.0] * 7)
    assert result["mono_fold_slope_db_per_oct"] == pytest.approx(0.0, abs=1e-9)
    assert result["mono_fold_slope_full_db_per_oct"] == pytest.approx(0.0, abs=1e-9)
    assert result["mono_fold_slope_r2"] == pytest.approx(1.0)
    assert result["mono_hf_minus_core_db"] == pytest.approx(0.0, abs=1e-9)
    assert result["mono_fold_slope_band_count"] == 5


def test_progressive_high_frequency_loss():
    result = _report([0.0, -0.2, -0.4, -1.2, -2.5, -4.5, -7.0], [5, 8, 12, 20, 30, 40, 50])
    assert result["mono_fold_slope_db_per_oct"] < -0.2
    assert result["mono_hf_minus_core_db"] < -1.0
    assert result["mono_fold_slope_r2"] > 0.8


def test_region_delta_is_energy_weighted():
    deltas = [0.0, 0.0, 0.0, -10.0, -3.0, 0.0, 0.0]
    result = _report(deltas, [0.0] * 7, [1.0] * 7)
    expected = 10.0 * np.log10((1.0 + 0.1) / 2.0)
    assert result["mono_core_delta_db"] == pytest.approx(expected, abs=1e-9)
    assert result["mono_core_delta_db"] != pytest.approx(-5.0, abs=0.5)


def test_progressive_low_frequency_loss_has_a_positive_slope():
    result = _report([-12.0, -8.0, -6.0, -4.0, -2.0, -1.0, 0.0], [10.0] * 7)
    assert result["mono_fold_slope_db_per_oct"] > 0.2
    assert result["mono_fold_slope_full_db_per_oct"] > result["mono_fold_slope_db_per_oct"]


def test_side_gradient_follows_side_percent_and_not_the_mono_slope():
    rising = _report([0.0] * 7, [0, 0, 10, 20, 30, 40, 50])
    flat = _report([-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0], [25.0] * 7)
    assert rising["side_gradient_pct_per_oct"] > 1.0
    assert rising["mono_fold_slope_db_per_oct"] == pytest.approx(0.0, abs=1e-9)
    assert flat["side_gradient_pct_per_oct"] == pytest.approx(0.0, abs=1e-9)
    assert flat["side_gradient_r2"] == pytest.approx(1.0)
    assert flat["mono_fold_slope_db_per_oct"] > 0.0


def test_silent_high_bands_are_left_out_of_the_fit():
    energies = [1.0, 1.0, 1.0, 1.0, 1.0, 1e-9, 1e-12]
    result = _report([0.0, 0.0, 0.0, 0.0, 0.0, -40.0, -80.0], [10.0] * 7, energies)
    assert result["mono_fold_slope_db_per_oct"] == pytest.approx(0.0, abs=1e-6)
    eligible = {row["name"]: row["eligible"] for row in result["bands"]}
    assert eligible["presence"] is True
    assert eligible["brilliance"] is False
    assert eligible["air"] is False
    assert result["mono_hf_delta_db"] is None
    assert result["mono_hf_minus_core_db"] is None


def test_low_frequency_side_does_not_tilt_the_core_slope():
    bass = [
        {
            "name": "below_120",
            "low_hz": 0.0,
            "high_hz": 120.0,
            "side_percent": 80.0,
            "correlation": 0.15,
            "mono_energy_delta_db": -7.0,
        }
    ]
    result = _report([-7.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0], [80, 30, 10, 10, 10, 10, 10], bass=bass)
    assert result["mono_fold_slope_db_per_oct"] == pytest.approx(0.0, abs=1e-6)
    assert result["mono_fold_slope_core_hf_db_per_oct"] == result["mono_fold_slope_db_per_oct"]
    assert abs(result["mono_fold_slope_full_db_per_oct"]) > 0.2
    assert result["lf_side_percent_below_120"] == 80.0
    assert result["lf_mono_delta_db"] == -7.0
    assert result["lf_correlation"] == 0.15
    assert result["lf_sub_mono_delta_db"] == -7.0


def test_too_few_bands_and_missing_values_stay_null():
    partial = _bands([None, None, 0.0, None, None, None, None], [None, None, 0.0, None, None, None, None])
    result = mono_fold_report(partial[:3])
    assert result["mono_fold_slope_db_per_oct"] is None
    assert result["side_gradient_pct_per_oct"] is None
    assert mono_fold_report([])["mono_core_delta_db"] is None
    assert result["bands"][0]["mono_delta_db"] is None
    encoded = dumps(result)
    assert "NaN" not in encoded and "Infinity" not in encoded
    assert "filter" not in encoded.lower()


def test_retention_uses_the_spectral_energy_fraction():
    hypothesis = [{"name": "high", "low_hz": 6000.0, "high_hz": 20000.0, "mono_retention_percent": 62.5}]
    result = _report([0.0] * 7, [0, 0, 20, 20, 20, 40, 40], hypothesis=hypothesis)
    assert result["mono_retention_above_6k_pct"] == 62.5
    assert result["mono_retention_core_pct"] == pytest.approx(80.0)
    assert "spectral E_M" in result["retention_definition"]


def test_streaming_and_chunk_size_agree(tmp_path):
    rate = 48000
    count = rate
    time_axis = np.arange(count) / rate
    mid = 0.2 * np.sin(2.0 * np.pi * 1000.0 * time_axis) + 0.1 * np.sin(2.0 * np.pi * 300.0 * time_axis)
    side = 0.04 * np.sin(2.0 * np.pi * 8000.0 * time_axis)
    left = mid + side
    right = mid - side
    config = AnalysisConfig(fft_size=2048, lufs=False, true_peak=False, include_timeline=False, experimental_index=False)

    def run(chunk: int | None) -> dict:
        engine = StreamingAnalyzer(config, rate, measure_loudness_true_peak=False)
        if chunk is None:
            engine.process(left, right)
        else:
            for start in range(0, count, chunk):
                engine.process(left[start : start + chunk], right[start : start + chunk])
        report = engine.build_report({"kind": "test", "decoder": "test", "path": None, "sha256": None})
        return report

    whole = run(None)
    pieces = run(1000)
    hostile = run(777)
    for key in (
        "mono_fold_slope_db_per_oct",
        "mono_fold_slope_r2",
        "mono_core_delta_db",
        "mono_presence_delta_db",
        "mono_hf_delta_db",
        "mono_hf_minus_core_db",
        "side_gradient_pct_per_oct",
        "side_gradient_r2",
        "mono_retention_above_6k_pct",
    ):
        assert pieces["mono_fold"][key] == pytest.approx(whole["mono_fold"][key], abs=1e-6)
        assert hostile["mono_fold"][key] == pytest.approx(whole["mono_fold"][key], abs=1e-6)
    encoded = dumps(whole)
    assert "NaN" not in encoded and "Infinity" not in encoded
    from mscope.analysis.aggregate import slim_report

    slim = slim_report(whole)
    assert slim["mono_fold_slope_db_per_oct"] == whole["mono_fold"]["mono_fold_slope_db_per_oct"]
    assert slim["fold_bands"]
    panel = render_text(
        {"header": "fold", "elapsed": 1.0, "status": "FILE", "bands": [], "flags": [], "mono_fold": whole["mono_fold"]},
        width=120,
    )
    assert "FOLD" in panel and "SLOPE" in panel and "R²" in panel
    narrow = render_text(
        {"header": "fold", "elapsed": 1.0, "status": "FILE", "bands": [], "flags": [], "mono_fold": whole["mono_fold"]},
        width=80,
    )
    assert "FOLD" not in narrow
