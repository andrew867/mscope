"""Supporting fold measurements. PAHF version 1 stays on raw R²."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from mscope.analysis.engine import StreamingAnalyzer
from mscope.analysis.file import analyze_file
from mscope.dsp.fold import (
    THIRD_OCTAVE_BANDS,
    adjusted_r2,
    mono_fold_report,
    spearman_rho,
    window_distribution,
)
from mscope.reports.json_writer import dumps
from mscope.ui.live import render_text
from tests.signals import write_stereo
from tests.test_fold import EDGES, _assert_fold, _pcm_config, _read_stereo, _report, _shaped, _stream

_WINDOW_KEYS = (
    "pahf_window_count",
    "pahf_window_valid_count",
    "pahf_window_min",
    "pahf_window_p10",
    "pahf_window_p25",
    "pahf_window_median",
    "pahf_window_p75",
    "pahf_window_p90",
    "pahf_window_max",
    "pahf_window_iqr",
    "pahf_window_p90_minus_p10",
    "mono_hf_minus_core_window_median_db",
    "mono_hf_minus_core_window_p10_db",
)


def test_high_resolution_bands_run_from_250_hz_to_16_khz():
    assert len(THIRD_OCTAVE_BANDS) == 19
    assert THIRD_OCTAVE_BANDS[0].low_hz < 250.0 < THIRD_OCTAVE_BANDS[0].high_hz
    center = math.sqrt(THIRD_OCTAVE_BANDS[-1].low_hz * THIRD_OCTAVE_BANDS[-1].high_hz)
    assert center == pytest.approx(16000.0, rel=1e-12)


def test_adjusted_r2_uses_the_stated_formula_and_leaves_raw_r2_alone():
    assert adjusted_r2(0.85, 5) == pytest.approx(0.80)
    assert adjusted_r2(0.90, 3) == pytest.approx(0.80)
    assert adjusted_r2(0.90, 5) == pytest.approx(1.0 - 0.1 * 4.0 / 3.0)
    assert adjusted_r2(0.90, 3) != pytest.approx(adjusted_r2(0.90, 5))
    assert adjusted_r2(0.0, 3) == pytest.approx(-1.0)
    assert adjusted_r2(0.9, 2) is None
    assert adjusted_r2(None, 5) is None
    assert adjusted_r2(float("nan"), 5) is None
    same = _report([-0.2, -0.5, -1.0, -1.8, -2.8, -4.0, -5.5], [10] * 7)
    assert same["mono_fold_slope_r2"] == pytest.approx(same["mono_fold_slope_r2"])
    assert same["mono_fold_adjusted_r2"] == pytest.approx(
        adjusted_r2(same["mono_fold_slope_r2"], same["mono_fold_fit_band_count"])
    )
    assert same["pahf"] == pytest.approx(max(0.0, -same["mono_hf_minus_core_db"]) * same["mono_fold_slope_r2"])


def test_spearman_handles_order_ties_and_missing_bands():
    assert spearman_rho([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert spearman_rho([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    mixed = spearman_rho([1, 2, 3, 4], [1, 3, 2, 4])
    assert mixed is not None
    assert abs(mixed) < 0.95
    tied = spearman_rho([1, 2, 3, 4], [1, 1, 2, 2])
    assert tied == pytest.approx(math.sqrt(0.8))
    assert spearman_rho([1, 2, 3, 4], [5, 5, 5, 5]) is None
    assert spearman_rho([1], [1]) is None

    energies = [1.0, 1.0, 1.0, 1.0, 1e-12, 1.0, 1.0]
    gapped = _report([-0.2, -0.4, -0.6, -1.2, -9.0, -2.0, -3.0], [10] * 7, energies)
    assert gapped["mono_fold_fit_band_count"] == 4
    assert gapped["mono_fold_possible_steps"] == 2
    assert gapped["mono_fold_spearman_rho"] == pytest.approx(-1.0)


def test_flat_series_is_undefined_for_spearman_and_has_no_downward_steps():
    result = _report([-1.5] * 7, [20.0] * 7)
    assert result["mono_fold_slope_db_per_oct"] == pytest.approx(0.0, abs=1e-9)
    assert result["mono_hf_minus_core_db"] == pytest.approx(0.0, abs=1e-9)
    assert result["pahf"] == pytest.approx(0.0)
    assert result["mono_fold_spearman_rho"] is None
    assert result["mono_fold_downward_steps"] == 0
    assert result["mono_fold_flat_steps"] == result["mono_fold_possible_steps"]
    assert result["mono_fold_possible_steps"] == 4


def test_smooth_ramp_is_more_linear_than_a_shelf_and_a_zigzag():
    smooth = _report([0.0, 0.0, -0.4, -1.2, -2.0, -2.8, -3.6], [10] * 7)
    shelf = _report([0.0, 0.0, -0.2, -0.3, -0.4, -3.2, -3.4], [10] * 7)
    zigzag = _report([0.0, 0.0, -0.2, -2.5, -0.4, -3.0, -0.6], [10] * 7)
    assert smooth["mono_fold_slope_db_per_oct"] < 0.0
    assert smooth["mono_fold_slope_r2"] > 0.95
    assert smooth["mono_fold_adjusted_r2"] > 0.9
    assert smooth["mono_fold_spearman_rho"] == pytest.approx(-1.0)
    assert smooth["mono_fold_downward_steps"] == smooth["mono_fold_possible_steps"]
    assert smooth["pahf"] > 0.0
    assert shelf["mono_hf_minus_core_db"] < -2.0
    assert shelf["mono_hf_step_db"] < -2.0
    assert shelf["mono_fold_spearman_rho"] == pytest.approx(-1.0)
    assert shelf["mono_fold_downward_steps"] == 4
    assert shelf["mono_fold_possible_steps"] == 4
    assert shelf["mono_fold_slope_r2"] < smooth["mono_fold_slope_r2"]
    assert zigzag["mono_fold_slope_r2"] < smooth["mono_fold_slope_r2"]
    assert abs(zigzag["mono_fold_spearman_rho"]) < abs(smooth["mono_fold_spearman_rho"])
    assert zigzag["mono_fold_downward_steps"] < smooth["mono_fold_downward_steps"]
    assert "filter" not in json.dumps(shelf).lower()


def test_positive_hf_core_keeps_pahf_at_zero_and_keeps_the_fit():
    result = _report([0.0, 0.0, -2.0, -1.5, -0.2, 1.0, 2.0], [10] * 7)
    assert result["mono_hf_minus_core_db"] > 0.0
    assert result["pahf"] == 0.0
    assert result["mono_fold_slope_db_per_oct"] is not None
    assert result["mono_fold_slope_r2"] is not None
    assert result["mono_fold_spearman_rho"] is not None
    assert result["mono_fold_downward_steps"] is not None


def test_flat_step_tolerance_is_five_hundredths_of_a_decibel():
    rows = []
    deltas = [-1.00, -1.04, -1.10]
    for index, (name, low, high) in enumerate(EDGES[2:5]):
        rows.append(
            {
                "name": name,
                "low_hz": low,
                "high_hz": high,
                "mono_energy_delta_db": deltas[index],
                "stereo_energy": 1.0,
                "side_percent": 10.0,
                "spectral_mid_energy": 0.9,
                "spectral_side_energy": 0.1,
            }
        )
    result = mono_fold_report(rows)
    assert result["flat_step_tolerance_db"] == pytest.approx(0.05)
    assert result["mono_fold_flat_steps"] == 1
    assert result["mono_fold_downward_steps"] == 1
    assert result["mono_fold_possible_steps"] == 2


def test_file_stream_and_irregular_chunks_share_the_research_fields(tmp_path):
    path = tmp_path / "research.wav"
    write_stereo(path, *_shaped(high_loss=True, seconds=4.0))
    left, right = _read_stereo(path)
    config = _pcm_config()
    streamed = _stream(left, right, config, None)
    pieces = _stream(left, right, config, 1000)
    irregular = _stream(left, right, config, 777)
    filed = analyze_file(path, config)["mono_fold"]
    for other in (pieces, irregular, filed):
        _assert_fold(streamed, other)
        for key in _WINDOW_KEYS:
            if streamed[key] is None or other[key] is None:
                assert streamed[key] is None and other[key] is None
            else:
                assert other[key] == pytest.approx(streamed[key], abs=1e-6, rel=1e-6)
    assert filed["mono_fold_hr_fit_band_count"] >= 3
    assert filed["window_duration_seconds"] == pytest.approx(3.0)
    assert filed["window_hop_seconds"] == pytest.approx(1.0)
    encoded = dumps({"mono_fold": filed})
    assert "NaN" not in encoded
    assert "Infinity" not in encoded


def test_temporal_windows_keep_both_regimes_and_are_not_the_integrated_value():
    high_l, high_r = _shaped(high_loss=True, seconds=4.0)
    low_l, low_r = _shaped(high_loss=False, seconds=4.0)
    config = _pcm_config()
    whole = _stream(np.concatenate([high_l, low_l]), np.concatenate([high_r, low_r]), config, None)
    chunks = _stream(np.concatenate([high_l, low_l]), np.concatenate([high_r, low_r]), config, 3333)
    for key in _WINDOW_KEYS:
        if whole[key] is None or chunks[key] is None:
            assert whole[key] is None and chunks[key] is None
        else:
            assert chunks[key] == pytest.approx(whole[key], abs=1e-6, rel=1e-6)
    assert whole["pahf_window_valid_count"] >= 4
    assert whole["pahf_window_min"] < 1.0
    assert whole["pahf_window_max"] > 5.0
    ordered = [
        whole["pahf_window_p10"],
        whole["pahf_window_p25"],
        whole["pahf_window_median"],
        whole["pahf_window_p75"],
        whole["pahf_window_p90"],
    ]
    assert ordered == sorted(ordered)
    assert whole["pahf_window_iqr"] >= 0.0
    assert whole["pahf_window_p90_minus_p10"] >= whole["pahf_window_iqr"]
    samples = [whole["pahf_window_min"], whole["pahf_window_median"], whole["pahf_window_max"]]
    assert abs(whole["pahf"] - float(np.mean(samples))) > 0.05
    assert whole["mono_hf_minus_core_window_p10_db"] <= whole["mono_hf_minus_core_window_median_db"]


def test_silence_does_not_reset_programme_pahf_or_fill_percentiles_with_zero():
    high_l, high_r = _shaped(high_loss=True, seconds=4.0)
    config = _pcm_config()
    programme = _stream(high_l, high_r, config, None)
    silence = np.zeros(high_l.shape[0])
    mixed = _stream(np.concatenate([high_l, silence]), np.concatenate([high_r, silence]), config, 4096)
    assert mixed["pahf"] == pytest.approx(programme["pahf"], abs=0.05)
    assert mixed["pahf_window_count"] > mixed["pahf_window_valid_count"]
    assert mixed["pahf_window_median"] > 1.0
    encoded = dumps({"mono_fold": mixed})
    assert "NaN" not in encoded


def test_a_short_file_keeps_the_programme_fold_without_inventing_windows(tmp_path):
    path = tmp_path / "short.wav"
    write_stereo(path, *_shaped(high_loss=True, seconds=1.2))
    fold = analyze_file(path, _pcm_config())["mono_fold"]
    assert fold["pahf"] is not None
    assert fold["pahf_window_count"] == 0
    assert fold["pahf_window_valid_count"] == 0
    assert fold["pahf_window_median"] is None
    assert fold["pahf_window_iqr"] is None
    assert fold["mono_hf_minus_core_window_p10_db"] is None


def test_empty_window_distribution_is_null_rather_than_zero():
    stats = window_distribution([], [], observed=3, valid=0)
    assert stats["pahf_window_count"] == 3
    assert stats["pahf_window_valid_count"] == 0
    assert stats["pahf_window_median"] is None
    assert stats["pahf_window_iqr"] is None


def test_fold_detail_is_one_optional_line():
    state = {
        "header": "fold",
        "elapsed": 1.0,
        "status": "LIVE",
        "bands": [],
        "flags": [],
        "fold_detail": True,
        "mono_fold": {
            "pahf": 2.45,
            "mono_hf_minus_core_db": -2.88,
            "mono_fold_slope_db_per_oct": -0.73,
            "mono_fold_slope_r2": 0.85,
            "mono_fold_adjusted_r2": 0.80,
            "mono_fold_spearman_rho": -0.94,
            "mono_fold_fit_band_count": 5,
            "mono_fold_downward_steps": 4,
            "mono_fold_possible_steps": 4,
        },
        "mono_fold_programme": {"pahf": 2.45},
    }
    wide = render_text(state, width=120)
    assert "PAHF NOW 2.45" in wide
    assert "ADJ .80" in wide
    assert "DOWN 4/4" in wide
    hidden = dict(state)
    hidden["fold_detail"] = False
    assert "ADJ" not in render_text(hidden, width=120)
    assert "ADJ" not in render_text(state, width=80)
