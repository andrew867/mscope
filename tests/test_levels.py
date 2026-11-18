"""Absolute level formulas and band placement."""

import math

import numpy as np
import pytest

from mscope.analysis.engine import StreamingAnalyzer
from mscope.analysis.interval import IntervalMeter
from mscope.dsp.correlation import correlation
from mscope.dsp.energy import EnergyAccumulator, balance_db, stereo_metrics
from mscope.dsp.levels import BandLevelTracker, RollingLevelWindow, absolute_fields, edge_key
from mscope.dsp.numbers import amplitude_dbfs, db_to_amplitude, power_db, ratio_db
from mscope.models.config import AnalysisConfig
from mscope.ui.formatting import dbfs, mono_delta_text
from mscope.ui.live import render_text
from tests.signals import sine


def _metrics(left: np.ndarray, right: np.ndarray) -> dict:
    accumulator = EnergyAccumulator(1e-8, 0.999)
    accumulator.push(left, right)
    return stereo_metrics(accumulator)


def _report(left: np.ndarray, right: np.ndarray, sample_rate: int = 48000) -> dict:
    config = AnalysisConfig(fft_size=2048, lufs=False, true_peak=False, include_timeline=False, experimental_index=False)
    analyzer = StreamingAnalyzer(config, sample_rate, 2)
    for start in range(0, left.shape[0], 4096):
        analyzer.process(left[start : start + 4096], right[start : start + 4096])
    return analyzer.build_report({"decoder": "test", "kind": "test"})


def _band(report: dict, name: str) -> dict:
    return next(item for item in report["bands"]["items"] if item["name"] == name)


def test_published_mono_energy_delta_examples():
    assert ratio_db(1.0, 1.0) == pytest.approx(0.0, abs=1e-12)
    assert ratio_db(0.90, 1.0) == pytest.approx(-0.4575749, abs=1e-4)
    assert ratio_db(0.80, 1.0) == pytest.approx(-0.9691001, abs=1e-4)
    assert ratio_db(0.644, 1.0) == pytest.approx(-1.908, abs=1e-2)
    assert ratio_db(0.50, 1.0) == pytest.approx(-3.0102999, abs=1e-4)


def test_perfect_mono_is_all_mid_and_zero_delta():
    tone = sine(1000.0, 1.0, 0.5)
    metrics = _metrics(tone, tone)
    assert metrics["mid_percent"] == pytest.approx(100.0, abs=1e-9)
    assert metrics["side_percent"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["mono_energy_delta_db"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["mid_rms_dbfs"] == pytest.approx(metrics["left_rms_dbfs"], abs=1e-6)
    assert metrics["side_rms_dbfs"] is None
    assert metrics["stereo_peak_dbfs"] == pytest.approx(metrics["sample_peak_dbfs"])
    assert metrics["stereo_energy"] == pytest.approx(metrics["energy_mid"] + metrics["energy_side"], rel=1e-9)
    assert correlation(tone, tone) == pytest.approx(1.0)
    expected_rms = 20.0 * math.log10(0.5 / math.sqrt(2.0))
    assert metrics["stereo_rms_dbfs"] == pytest.approx(expected_rms, abs=0.05)
    assert metrics["crest_factor_db"] == pytest.approx(20.0 * math.log10(math.sqrt(2.0)), abs=0.05)


def test_hard_left_is_equal_mid_and_side_and_undefined_correlation():
    tone = sine(1000.0, 1.0, 0.5)
    silent = np.zeros_like(tone)
    metrics = _metrics(tone, silent)
    assert metrics["mid_percent"] == pytest.approx(50.0, abs=1e-6)
    assert metrics["side_percent"] == pytest.approx(50.0, abs=1e-6)
    assert metrics["energy_mid"] == pytest.approx(metrics["energy_side"], rel=1e-9)
    assert metrics["mono_energy_delta_db"] == pytest.approx(-3.0103, abs=1e-3)
    assert metrics["right_rms_dbfs"] is None
    assert correlation(tone, silent) is None


def test_perfect_antiphase_cancels_mid():
    tone = sine(1000.0, 1.0, 0.5)
    metrics = _metrics(tone, -tone)
    assert metrics["mid_percent"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["side_percent"] == pytest.approx(100.0, abs=1e-9)
    assert metrics["mid_rms_dbfs"] is None
    assert metrics["mono_energy_delta_db"] is None
    assert metrics["side_rms_dbfs"] == pytest.approx(metrics["left_rms_dbfs"], abs=1e-6)
    assert correlation(tone, -tone) == pytest.approx(-1.0)


def test_unequal_pan_levels_and_balance():
    left = sine(1000.0, 1.0, 0.5)
    right = sine(1000.0, 1.0, 0.25)
    metrics = _metrics(left, right)
    assert metrics["left_rms_dbfs"] == pytest.approx(20.0 * math.log10(0.5 / math.sqrt(2.0)), abs=0.05)
    assert metrics["right_rms_dbfs"] == pytest.approx(20.0 * math.log10(0.25 / math.sqrt(2.0)), abs=0.05)
    # Existing balance is 20 log10(E_L / E_R): energy scales with amplitude squared.
    assert metrics["balance_db"] == pytest.approx(20.0 * math.log10(4.0), abs=0.05)
    assert metrics["energy_mid"] > metrics["energy_side"]
    assert metrics["mid_percent"] > 50.0


def test_uncorrelated_noise_splits_mid_and_side():
    rng = np.random.default_rng(1234)
    left = rng.normal(0.0, 0.1, 48000)
    right = rng.normal(0.0, 0.1, 48000)
    metrics = _metrics(left, right)
    assert abs(correlation(left, right)) < 0.05
    assert metrics["mid_percent"] == pytest.approx(50.0, abs=5.0)
    assert metrics["mono_energy_delta_db"] == pytest.approx(-3.01, abs=0.5)
    assert metrics["stereo_energy"] == pytest.approx(metrics["energy_mid"] + metrics["energy_side"], rel=1e-6)


def test_sines_land_in_the_expected_bands_with_absolute_level():
    expected_rms = 20.0 * math.log10(0.5 / math.sqrt(2.0))
    expected_peak = 20.0 * math.log10(0.5)
    cases = (
        (1000.0, "mid"),
        (10000.0, "brilliance"),
        (15000.0, "air"),
    )
    for frequency, name in cases:
        tone = sine(frequency, 1.0, 0.5)
        report = _report(tone, tone)
        rows = report["bands"]["items"]
        target = _band(report, name)
        loudest = max(rows, key=lambda item: item.get("stereo_rms_dbfs") if item.get("stereo_rms_dbfs") is not None else -999.0)
        assert loudest["name"] == name
        assert target["mid_percent"] == pytest.approx(100.0, abs=1.0)
        assert target["stereo_rms_dbfs"] == pytest.approx(expected_rms, abs=1.5)
        assert target["stereo_peak_dbfs"] == pytest.approx(expected_peak, abs=1.5)
        assert target["mono_energy_delta_db"] == pytest.approx(0.0, abs=0.2)
        assert target["relative_band_level_db"] == pytest.approx(0.0, abs=1.5)
        assert target["crest_factor_db"] == pytest.approx(target["stereo_peak_dbfs"] - target["stereo_rms_dbfs"], abs=1e-6)
        others = [item["stereo_rms_dbfs"] for item in rows if item["name"] != name and item.get("stereo_rms_dbfs") is not None]
        assert others
        assert target["stereo_rms_dbfs"] > max(others) + 12.0


def test_loud_and_quiet_versions_of_the_same_split_do_not_share_a_level():
    loud = sine(10000.0, 1.0, 0.5)
    quiet = loud * 10 ** (-30.0 / 20.0)
    loud_band = _band(_report(loud, np.roll(loud, 17)), "brilliance")
    quiet_band = _band(_report(quiet, np.roll(quiet, 17)), "brilliance")
    assert loud_band["mid_percent"] == pytest.approx(quiet_band["mid_percent"], abs=5.0)
    assert loud_band["stereo_rms_dbfs"] > quiet_band["stereo_rms_dbfs"] + 20.0


def test_interval_records_are_not_lifetime_averages():
    config = AnalysisConfig(fft_size=2048, lufs=False, true_peak=False, include_timeline=False, experimental_index=False)
    meter = IntervalMeter(config, 48000, 0.5)
    loud = sine(1000.0, 1.0, 0.5)
    quiet = sine(1000.0, 1.0, 0.05)
    records = []
    for signal in (loud, quiet):
        for start in range(0, signal.shape[0], 4800):
            piece = signal[start : start + 4800]
            records.extend(meter.push(piece, piece))
    assert len(records) == 4
    assert records[0]["interval_seconds"] == pytest.approx(0.5, abs=1e-6)
    assert records[0]["overall"]["stereo_rms_dbfs"] == pytest.approx(records[1]["overall"]["stereo_rms_dbfs"], abs=0.2)
    assert records[0]["overall"]["stereo_rms_dbfs"] > records[2]["overall"]["stereo_rms_dbfs"] + 15.0
    assert "frames_analyzed_total" not in records[0]["overall"]


def test_rolling_window_drops_level_that_has_scrolled_off():
    sample_rate = 48000
    config = AnalysisConfig(fft_size=2048, lufs=False, true_peak=False, include_timeline=False, experimental_index=False)
    silence = db_to_amplitude(config.silence_dbfs)
    tracker = BandLevelTracker(sample_rate, list(config.bands), silence, config.clip_threshold)
    window = RollingLevelWindow(sample_rate // 2)
    hop = sample_rate // 10

    def feed(signal: np.ndarray) -> None:
        for start in range(0, signal.shape[0], hop):
            piece = signal[start : start + hop]
            window.add(tracker.push(piece, piece))

    feed(sine(1000.0, 1.0, 0.5))
    loud = window.report(None, silence_amplitude=silence, clip_threshold=config.clip_threshold)
    feed(sine(1000.0, 1.0, 0.01))
    quiet = window.report(None, silence_amplitude=silence, clip_threshold=config.clip_threshold)
    key = edge_key(500.0, 2000.0)
    assert window.frames <= window.capacity
    assert loud[key]["stereo_rms_dbfs"] > quiet[key]["stereo_rms_dbfs"] + 20.0
    assert quiet[key]["mono_energy_delta_db"] == pytest.approx(0.0, abs=0.05)


def test_plain_live_line_includes_fullband_stereo_rms():
    from mscope.ui.formatting import plain_live
    from mscope.ui.live import display_from_report

    state = display_from_report(
        {
            "analysis": {"mid_percent": 100.0, "side_percent": 0.0, "stereo_rms_dbfs": -9.03, "correlation": 1.0},
            "source": {"duration_seconds": 1.0},
            "bands": {"items": []},
            "flags": [],
        },
        header="fixture",
        status="LIVE",
    )
    text = plain_live(state)
    assert "rms=-9.03" in text
    assert "mid=100.00" in text


def test_levels_below_the_floor_are_silence():
    # -2334 dB and -544 dB are denormal leakage. -120 dB is a real quiet level.
    assert power_db(10.0 ** (-233.4)) is None
    assert power_db(10.0 ** (-54.4)) is None
    assert power_db(10.0 ** (-12.0)) == pytest.approx(-120.0)
    assert power_db(10.0 ** (-15.0)) == pytest.approx(-150.0)
    assert power_db(10.0 ** (-15.01)) is None
    assert amplitude_dbfs(10.0 ** (-12.0)) is None
    assert amplitude_dbfs(10.0 ** (-6.0)) == pytest.approx(-120.0)
    assert ratio_db(1e-30, 1.0) is None
    assert ratio_db(1e-30, 1e-30) == pytest.approx(0.0)
    assert balance_db(1e-16, 1.0) is None
    assert balance_db(0.1, 1.0) == pytest.approx(-20.0, abs=1e-6)
    fields = absolute_fields({"stereo_rms_dbfs": -149.0}, fullband_stereo_rms_dbfs=10.0)
    assert fields["relative_band_level_db"] is None
    kept = absolute_fields({"stereo_rms_dbfs": -40.0}, fullband_stereo_rms_dbfs=-10.0)
    assert kept["relative_band_level_db"] == pytest.approx(-30.0)


def test_level_display_uses_inf_for_silence_and_keeps_undefined_blank():
    assert dbfs(None) == "-inf"
    assert dbfs(-22.34, 1) == "-22.3"
    assert dbfs(-150.0, 1) == "-150.0"
    assert dbfs(-1915.9, 1) == "-inf"
    assert dbfs(-6431.5, 1) == "-inf"
    assert mono_delta_text({"mono_energy_delta_db": None, "stereo_energy": 0.2, "mid_energy": 0.0}) == "-inf"
    assert mono_delta_text({"mono_energy_delta_db": None, "stereo_energy": 0.0, "mid_energy": 0.0}) == "—"
    state = {
        "header": "fixture",
        "elapsed": 1.0,
        "status": "LIVE",
        "mid_percent": 50.0,
        "side_percent": 50.0,
        "side_mid_db": 0.0,
        "correlation_instant": 0.0,
        "correlation_rolling": 0.0,
        "bands": [
            {
                "low_hz": 6000.0,
                "high_hz": 12000.0,
                "mid_percent": 50.0,
                "side_percent": 50.0,
                "mono_retention_percent": 50.0,
                "correlation": 0.0,
                "stereo_rms_dbfs": -48.0,
                "stereo_peak_dbfs": -30.0,
                "mono_energy_delta_db": -3.01,
                "stereo_energy": 1.0,
                "mid_energy": 0.5,
            }
        ],
        "left_rms_dbfs": -15.0,
        "right_rms_dbfs": -15.0,
        "mid_rms_dbfs": -18.0,
        "side_rms_dbfs": -18.0,
        "sample_peak_dbfs": -6.0,
        "crest_factor_db": 9.0,
        "clip_count": 0,
        "flags": [],
        "experimental": {"value": 88.99, "formula_version": "0.1.0"},
        "overruns": 3,
        "logging": True,
        "telemetry_dropped": 2,
        "telemetry_errors": 1,
    }
    wide = render_text(state, width=120)
    assert "RMS" in wide
    assert "MONO Δ" in wide
    assert "-48.0" in wide
    assert "-3.01" in wide
    assert "MTI 88.99" in wide
    levels = next(line for line in wide.splitlines() if "MTI" in line)
    assert "SCBI —" in levels
    assert "    " in levels
    shown = dict(state)
    shown["scbi"] = 92.4
    narrow_line = next(line for line in render_text(shown, width=80).splitlines() if "MTI" in line)
    assert "MTI 88.99" in narrow_line
    assert "SCBI 92.4" in narrow_line
    assert "…" not in narrow_line
    assert "PEAK -6.0" in wide
    assert "CREST 9.0" in wide
    floored = dict(state)
    floored["left_rms_dbfs"] = None
    floored["low_frequency"] = {"bands": {"20-40": {"relative_band_level_db": None}, "40-60": {"relative_band_level_db": -18.0}}}
    leaked = render_text(floored, width=120)
    assert "L -inf" in leaked
    assert "SUB 20-40 -inf" in leaked
    assert "40-60 -18.0" in leaked
    assert "60-80 —" in leaked
    assert "CLIPS 0" in wide
    assert "overruns 3" in wide
    assert "dropped 2" in wide
    assert "errors 1" in wide
    assert "Mono retention is the Mid energy fraction" not in wide
    assert "NOT A STANDARDIZED" not in wide
    narrow = render_text(state, width=70)
    assert "MONO RETAIN" in narrow
    assert "MONO Δ" not in narrow
    quiet = dict(state)
    quiet["flags"] = []
    quiet["overruns"] = 0
    quiet["logging"] = False
    quiet["experimental"] = None
    busy = dict(state)
    busy["flags"] = [{"severity": "warning", "message": f"flag {index}"} for index in range(8)]
    assert len(render_text(quiet, width=100).splitlines()) == len(render_text(busy, width=100).splitlines())


def test_digital_silence_flushes_band_filters_and_levels():
    import mscope.dsp.levels as levels

    config = AnalysisConfig(fft_size=2048, lufs=False, true_peak=False, include_timeline=False)
    silence = db_to_amplitude(config.silence_dbfs)
    tracker = BandLevelTracker(48000, list(config.bands), silence, config.clip_threshold, hop_frames=4800)
    tone = sine(1000.0, 0.1, 0.2)
    tracker.push(tone, tone.copy())
    zeros = np.zeros(4800)
    calls = {"n": 0}
    real = levels.sosfilt

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    levels.sosfilt = wrapped
    try:
        flushed = False
        for _ in range(100):
            before = calls["n"]
            tracker.push(zeros, zeros.copy())
            if calls["n"] == before:
                flushed = True
                break
        assert flushed, "band filters never flushed during silence"
        calls["n"] = 0
        for _ in range(10):
            tracker.push(zeros, zeros.copy())
        assert calls["n"] == 0
    finally:
        levels.sosfilt = real
    window = RollingLevelWindow(48000 * 3)
    window.add(tracker.push(zeros, zeros.copy()))
    report = window.report(None, silence_amplitude=silence, clip_threshold=config.clip_threshold)
    for fields in report.values():
        assert fields["stereo_rms_dbfs"] is None
        assert fields["stereo_peak_dbfs"] is None
        assert dbfs(fields["stereo_rms_dbfs"]) == "-inf"
        assert dbfs(fields["stereo_peak_dbfs"]) == "-inf"
