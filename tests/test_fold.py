"""Mono fold-down shape. The raw band measurements stay the source of the fit."""

from __future__ import annotations

import json

import numpy as np
import pytest

from mscope.analysis.engine import StreamingAnalyzer
from mscope.analysis.file import analyze_file
from mscope.dsp.fold import PAHF_VERSION, mono_fold_report, pahf_value
from mscope.models.config import AnalysisConfig
from mscope.reports.json_writer import dumps
from mscope.ui.live import render_text
from tests.signals import write_stereo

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
        "pahf",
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
    assert "PAHF" in panel and "HF-Core" in panel and "SLOPE" in panel and "R²" in panel
    assert "FOLD" not in panel
    narrow = render_text(
        {"header": "fold", "elapsed": 1.0, "status": "FILE", "bands": [], "flags": [], "mono_fold": whole["mono_fold"]},
        width=80,
    )
    assert "PAHF" in narrow and "R²" in narrow
    assert "HF-Core" not in narrow and "dB/oct" not in narrow
    assert whole["mono_fold"]["pahf"] == pytest.approx(
        pahf_value(
            whole["mono_fold"]["mono_hf_minus_core_db"],
            whole["mono_fold"]["mono_fold_slope_r2"],
            whole["mono_fold"]["mono_fold_slope_band_count"],
        )
    )
    assert slim["pahf"] == whole["mono_fold"]["pahf"]
    assert slim["side_gradient_pct_per_oct"] == whole["mono_fold"]["side_gradient_pct_per_oct"]


def test_pahf_weights_coherent_high_frequency_loss_and_stays_null_when_the_fit_is_missing():
    assert pahf_value(-3.0, 0.90, 5) == pytest.approx(2.70)
    assert pahf_value(-3.0, 0.10, 5) == pytest.approx(0.30)
    assert pahf_value(0.0, 0.90, 5) == 0.0
    assert pahf_value(0.8, 0.95, 5) == 0.0
    assert pahf_value(-2.88, 0.85, 5) == pytest.approx(2.448)
    assert pahf_value(None, 0.90, 5) is None
    assert pahf_value(-3.0, None, 5) is None
    assert pahf_value(-3.0, 0.90, 2) is None
    assert pahf_value(-1.0, 1.0 + 1e-12, 3) == pytest.approx(1.0)
    assert pahf_value(-1.0, -1e-15, 3) == pytest.approx(0.0)
    assert pahf_value(-1.0, 1.2, 3) is None
    missing = mono_fold_report([])
    assert missing["pahf"] is None
    assert missing["pahf_version"] == PAHF_VERSION
    assert missing["side_gradient_pct_per_oct"] is None
    flat = _report([0.0] * 7, [10.0] * 7)
    assert flat["pahf"] == pytest.approx(0.0)
    assert flat["mono_fold_slope_db_per_oct"] == pytest.approx(0.0, abs=1e-9)


def test_pahf_display_rounds_to_two_decimals_without_changing_the_stored_value():
    from mscope.ui.formatting import plain_report

    stored = pahf_value(-2.88, 0.85, 5)
    assert stored == pytest.approx(2.448)
    block = {
        "pahf": stored,
        "mono_hf_minus_core_db": -2.88,
        "mono_fold_slope_db_per_oct": -0.73,
        "mono_fold_slope_r2": 0.85,
        "mono_retention_above_6k_pct": 48.1,
        "side_gradient_pct_per_oct": 1.25,
        "side_gradient_r2": 0.62,
    }
    state = {"header": "fold", "elapsed": 1.0, "status": "FILE", "bands": [], "flags": [], "mono_fold": block}
    wide = render_text(state, width=120)
    narrow = render_text(state, width=80)
    assert "PAHF 2.45" in wide
    assert "HF-Core -2.88 dB" in wide
    assert "SLOPE -0.73 dB/oct" in wide
    assert "R² .85" in wide
    assert "PAHF 2.45  HF -2.88  -.73/oct  R² .85" in narrow
    near = {
        **block,
        "pahf": pahf_value(-0.001, 0.2, 5),
        "mono_hf_minus_core_db": -0.001,
        "mono_fold_slope_db_per_oct": -0.001,
    }
    quiet = render_text({**state, "mono_fold": near}, width=120)
    assert "PAHF -0.00" not in quiet
    assert "HF-Core -0.00" not in quiet
    assert "PAHF 0.00" in quiet
    assert "HF-Core +0.00 dB" in quiet
    encoded = dumps({"mono_fold": block})
    assert '"pahf": 2.448' in encoded
    text = plain_report(
        {
            "metadata": {},
            "source": {},
            "analysis": {},
            "warnings": [],
            "mono_fold": block,
        }
    )
    assert "Mono fold-down spectral shape" in text
    assert "PAHF                  2.45" in text
    assert "HF-Core              -2.88 dB" in text
    assert "Side gradient         +1.25 %/oct" in text
    assert "pahf: 2.448" in text


def test_pahf_folder_distribution_has_no_quality_bins():
    from mscope.analysis.aggregate import pahf_distribution, statistics

    stats = pahf_distribution([2.7, None, 0.3, 0.0, 1.2])
    assert stats["count"] == 5
    assert stats["valid_count"] == 4
    assert stats["min"] == 0.0
    assert stats["max"] == 2.7
    assert stats["p50"] == pytest.approx(0.75)
    assert "bad" not in stats
    combined = statistics([{"pahf": 2.7, "mid_percent": 50.0}, {"pahf": None, "mid_percent": 40.0}])
    assert combined["pahf"]["valid_count"] == 1
    assert combined["pahf"]["mean"] == pytest.approx(2.7)
    assert set(combined["pahf"]) == {
        "count",
        "valid_count",
        "mean",
        "median",
        "stddev",
        "p10",
        "p25",
        "p50",
        "p75",
        "p90",
        "min",
        "max",
    }


_FOLD_KEYS = (
    "mono_hf_minus_core_db",
    "mono_hf_step_db",
    "mono_fold_slope_db_per_oct",
    "mono_fold_slope_r2",
    "mono_fold_adjusted_r2",
    "mono_fold_spearman_rho",
    "mono_fold_fit_band_count",
    "mono_fold_downward_steps",
    "mono_fold_possible_steps",
    "mono_fold_hr_slope_db_per_oct",
    "mono_fold_hr_r2",
    "mono_fold_hr_spearman_rho",
    "side_gradient_pct_per_oct",
    "mono_retention_above_6k_pct",
    "pahf",
    "mono_hf_delta_db",
    "pahf_v2",
    "pahf_v2_static",
    "pahf_v2_absolute_loss_db",
    "pahf_v2_relative_penalty",
    "pahf_v2_dynamic_excess_db",
    "pahf_v2_tail_loss_db",
)


def test_programme_pahf_agrees_across_file_and_chunk_boundaries(tmp_path):
    path = tmp_path / "programme.wav"
    write_stereo(path, *_shaped(high_loss=True, seconds=1.5))
    left, right = _read_stereo(path)
    config = _pcm_config()
    streamed = _stream(left, right, config, None)
    pieces = _stream(left, right, config, 1000)
    irregular = _stream(left, right, config, 777)
    filed = analyze_file(path, config)["mono_fold"]
    for other in (pieces, irregular, filed):
        _assert_fold(streamed, other)
    assert filed["pahf_scope"] == "programme"
    assert filed["pahf_origin"] == "original"
    assert filed["pahf_integration"] == "linear_energy"


def test_programme_pahf_is_not_the_mean_of_section_values(tmp_path):
    high_l, high_r = _shaped(high_loss=True, seconds=1.5)
    low_l, low_r = _shaped(high_loss=False, seconds=1.5)
    config = _pcm_config()
    high = _stream(high_l, high_r, config, None)
    low = _stream(low_l, low_r, config, None)
    path = tmp_path / "joined.wav"
    write_stereo(path, np.concatenate([high_l, low_l]), np.concatenate([high_r, low_r]))
    combined_l, combined_r = _read_stereo(path)
    programme = _stream(combined_l, combined_r, config, 777)
    filed = analyze_file(path, config)["mono_fold"]
    assert high["pahf"] is not None and high["pahf"] > 0.2
    assert low["pahf"] == pytest.approx(0.0, abs=1e-6)
    window_mean = (high["pahf"] + low["pahf"]) / 2.0
    assert programme["pahf"] != pytest.approx(window_mean, abs=0.05)
    _assert_fold(programme, filed)


def test_silence_does_not_clear_programme_pahf_and_reset_spares_loudness():
    left, right = _shaped(high_loss=True, seconds=1.5)
    config = AnalysisConfig(fft_size=2048, lufs=True, true_peak=False, include_timeline=False, experimental_index=False)
    engine = StreamingAnalyzer(config, 48000, measure_loudness_true_peak=False)
    engine.process(left, right)
    before = engine.programme_mono_fold()
    engine.process(np.zeros(100), np.zeros(100))
    after = engine.programme_mono_fold()
    assert after["pahf"] is not None
    assert after["pahf"] == pytest.approx(before["pahf"], abs=0.05)
    assert after["mono_fold_slope_db_per_oct"] == pytest.approx(before["mono_fold_slope_db_per_oct"], abs=0.05)
    elapsed = engine.loudness.measurement()["elapsed_seconds"]
    engine.reset_programme()
    cleared = engine.programme_mono_fold()
    assert cleared["pahf"] is None
    assert engine.loudness.measurement()["elapsed_seconds"] == elapsed
    flat_l, flat_r = _shaped(high_loss=False, seconds=1.5)
    engine.process(flat_l, flat_r)
    restarted = engine.programme_mono_fold()
    assert restarted["pahf"] == pytest.approx(0.0, abs=1e-6)
    assert restarted["pahf"] != pytest.approx(before["pahf"], abs=0.1)


def test_live_window_pahf_uses_the_rolling_band_levels():
    high = _live_snapshot(*_shaped(high_loss=True, seconds=4.0))
    window = high["mono_fold"]
    programme = high["mono_fold_programme"]
    assert window["pahf_scope"] == "window"
    assert programme["pahf_scope"] == "programme"
    assert window["pahf"] is not None and window["pahf"] > 1.0
    assert window["mono_fold_slope_db_per_oct"] is not None
    assert window["mono_fold_slope_r2"] is not None
    assert window["pahf"] == pytest.approx(programme["pahf"], rel=0.02, abs=0.05)
    wide = render_text(high, width=120)
    assert "PAHF NOW" in wide and "INT" in wide
    assert "SLOPE —" not in wide

    loss_l, loss_r = _shaped(high_loss=True, seconds=4.0)
    flat_l, flat_r = _shaped(high_loss=False, seconds=4.0)
    joined = _live_snapshot(np.concatenate([loss_l, flat_l]), np.concatenate([loss_r, flat_r]))
    assert joined["mono_fold"]["pahf"] == pytest.approx(0.0, abs=1e-6)
    assert joined["mono_fold_programme"]["pahf"] > 0.5
    assert joined["mono_fold_programme"]["pahf"] != pytest.approx(joined["mono_fold"]["pahf"], abs=0.05)


def _live_snapshot(left: np.ndarray, right: np.ndarray) -> dict:
    from mscope.analysis.realtime import DSP_HOP_SECONDS, ROLLING_SECONDS, _History, _snapshot
    from mscope.capture.ring_buffer import RingBuffer
    from mscope.dsp.levels import RollingLevelWindow

    class _Capture:
        description = "loopback"
        kind = "loopback"
        sample_rate = 48000
        channels = 2

    config = _pcm_config()
    analyzer = StreamingAnalyzer(config, _Capture.sample_rate, measure_loudness_true_peak=False)
    hop = max(1, int(round(DSP_HOP_SECONDS * _Capture.sample_rate)))
    history = _History(max(hop, int(round(ROLLING_SECONDS * _Capture.sample_rate))))
    rolling = RollingLevelWindow(history.capacity)
    ring = RingBuffer(max(_Capture.sample_rate, 8192), _Capture.channels)
    for start in range(0, left.shape[0], hop):
        block_l = left[start : start + hop]
        block_r = right[start : start + hop]
        analyzer.process(block_l, block_r)
        rolling.add(analyzer.last_level_hop)
        history.append(block_l, block_r)
    return _snapshot(history, _Capture(), analyzer, config, hop, ring, None, rolling, False)


def test_wide_line_names_window_and_programme_pahf():
    state = {
        "header": "fold",
        "elapsed": 1.0,
        "status": "LIVE",
        "bands": [],
        "flags": [],
        "mono_fold": {
            "pahf": 0.69,
            "mono_hf_minus_core_db": -0.85,
            "mono_fold_slope_db_per_oct": -0.29,
            "mono_fold_slope_r2": 0.81,
        },
        "mono_fold_programme": {"pahf": 0.18},
    }
    wide = render_text(state, width=120)
    assert "PAHF NOW 0.69" in wide
    assert "INT 0.18" in wide
    assert "HF-Core -0.85 dB" in wide
    narrow = render_text(state, width=80)
    assert "PAHF 0.69" in narrow
    assert "INT" not in narrow


def _pcm_config() -> AnalysisConfig:
    return AnalysisConfig(fft_size=2048, lufs=False, true_peak=False, include_timeline=False, experimental_index=False)


def _stream(left: np.ndarray, right: np.ndarray, config: AnalysisConfig, chunk: int | None) -> dict:
    engine = StreamingAnalyzer(config, 48000, measure_loudness_true_peak=False)
    if chunk is None:
        engine.process(left, right)
    else:
        for start in range(0, left.shape[0], chunk):
            engine.process(left[start : start + chunk], right[start : start + chunk])
    running = engine.programme_mono_fold()
    report = engine.build_report({"kind": "test", "decoder": "test", "path": None, "sha256": None})
    _assert_fold(running, report["mono_fold"], tolerance=1e-9)
    return report["mono_fold"]


def _assert_fold(left: dict, right: dict, tolerance: float = 1e-6) -> None:
    for key in _FOLD_KEYS:
        if left[key] is None or right[key] is None:
            assert left[key] is None and right[key] is None
        else:
            assert right[key] == pytest.approx(left[key], abs=tolerance, rel=tolerance)


def _read_stereo(path):
    import soundfile as sf

    audio, _rate = sf.read(path, always_2d=True)
    return audio[:, 0], audio[:, 1]


def _shaped(*, high_loss: bool, seconds: float) -> tuple[np.ndarray, np.ndarray]:
    count = int(48000 * seconds)
    time_axis = np.arange(count) / 48000.0
    core = 0.25 * np.sin(2.0 * np.pi * 1000.0 * time_axis)
    if high_loss:
        hf_mid = 0.03 * np.sin(2.0 * np.pi * 10000.0 * time_axis)
        hf_side = 0.2 * np.sin(2.0 * np.pi * 10000.0 * time_axis)
        return core + hf_mid + hf_side, core + hf_mid - hf_side
    tone = core + 0.2 * np.sin(2.0 * np.pi * 10000.0 * time_axis)
    return tone, tone.copy()


def test_pahf_name_is_expanded_once():
    needle = "Pillow-" + "Attenuated High Frequency"
    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    hits = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix not in {".py", ".md"}:
            continue
        if any(part in {".venv", ".git", "__pycache__"} for part in path.parts):
            continue
        text = path.read_text(encoding="utf-8")
        if needle in text:
            hits.append(path.relative_to(root).as_posix())
    assert hits == ["mscope/dsp/fold.py"]
