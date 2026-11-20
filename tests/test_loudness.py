"""BS.1770-5 measurements and profile interpretation.

The sine cases follow EBU Tech 3341. They are synthesized here. The official
EBU WAV files are not in this tree, and these tests do not certify the meter.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pytest

from mscope.loudness.analyze import measure_array
from mscope.loudness.bs1770 import LoudnessMeter, _biquad, oversample_factor
from mscope.loudness.profiles import interpret, setup_from_names
from mscope.models.config import AnalysisConfig
from mscope.reports.json_writer import dumps

RATE = 48000
TOLERANCE = 0.1


def _sine(seconds: float, peak_dbfs: float, hz: float = 1000.0, phase_deg: float = 0.0, rate: int = RATE) -> np.ndarray:
    count = int(round(seconds * rate))
    time_axis = np.arange(count, dtype=np.float64) / rate
    amplitude = 10.0 ** (peak_dbfs / 20.0)
    return amplitude * np.sin(2.0 * np.pi * hz * time_axis + math.radians(phase_deg))


def _fade(signal: np.ndarray, rate: int = RATE, milliseconds: float = 10.0) -> np.ndarray:
    count = int(round(milliseconds / 1000.0 * rate))
    if count <= 0 or signal.size < count * 2:
        return signal
    ramp = np.linspace(0.0, 1.0, count, dtype=np.float64)
    faded = np.array(signal, copy=True)
    faded[:count] *= ramp
    faded[-count:] *= ramp[::-1]
    return faded


def _stereo(signal: np.ndarray, *, chunk: int | None = 4800, true_peak: bool = True) -> dict:
    audio = np.column_stack((signal, signal))
    return measure_array(audio, RATE, measure_true_peak=true_peak, chunk=chunk)


def _assert_close(value, expected: float, tolerance: float = TOLERANCE) -> None:
    assert value is not None
    assert value == pytest.approx(expected, abs=tolerance)


def test_one_channel_997_hz_at_full_scale_is_minus_3_01():
    signal = _sine(2.0, 0.0, hz=997.0)
    measured = measure_array(signal, RATE, measure_true_peak=False, chunk=4800)
    _assert_close(measured["integrated_lufs"], -3.01)


def test_tech_3341_case_1_and_case_2_stereo_sines():
    for level in (-23.0, -33.0):
        measured = _stereo(_sine(20.0, level))
        for key in ("momentary_lufs", "short_term_lufs", "integrated_lufs", "momentary_max_lufs", "short_term_max_lufs"):
            _assert_close(measured[key], level)
        interpreted = interpret(measured, setup_from_names("ebu"), context="file")
        _assert_close(interpreted["integrated_relative_lu"], level - (-23.0))


def test_tech_3341_relative_and_absolute_gates():
    case_3 = np.concatenate((_sine(10.0, -36.0), _sine(60.0, -23.0), _sine(10.0, -36.0)))
    case_4 = np.concatenate(
        (_sine(10.0, -72.0), _sine(10.0, -36.0), _sine(60.0, -23.0), _sine(10.0, -36.0), _sine(10.0, -72.0))
    )
    case_5 = np.concatenate((_sine(20.0, -26.0), _sine(20.1, -20.0), _sine(20.0, -26.0)))
    _assert_close(_stereo(case_3, true_peak=False)["integrated_lufs"], -23.0)
    _assert_close(_stereo(case_4, true_peak=False)["integrated_lufs"], -23.0)
    _assert_close(_stereo(case_5, true_peak=False)["integrated_lufs"], -23.0)


def test_tech_3341_case_6_five_point_one_and_silent_lfe():
    rate = RATE
    seconds = 20.0
    count = int(round(seconds * rate))

    def channel(level: float) -> np.ndarray:
        return _sine(seconds, level)

    programme = np.column_stack(
        (
            channel(-28.0),
            channel(-28.0),
            channel(-24.0),
            np.zeros(count),
            channel(-30.0),
            channel(-30.0),
        )
    )
    measured = measure_array(programme, rate, measure_true_peak=False, chunk=4800)
    _assert_close(measured["integrated_lufs"], -23.0)
    loud_lfe = programme.copy()
    loud_lfe[:, 3] = _sine(seconds, 0.0)
    with_lfe = measure_array(loud_lfe, rate, measure_true_peak=False, chunk=4800)
    assert with_lfe["integrated_lufs"] == pytest.approx(measured["integrated_lufs"], abs=0.01)
    assert measured["channel_layout"] == "5.1-smpte"
    assert measured["channel_weights"][3]["weight"] == 0.0
    assert measured["channel_weights"][4]["weight"] == 1.41


def test_tech_3341_short_term_and_momentary_repetition():
    short = np.tile(np.concatenate((_sine(1.34, -20.0), _sine(1.66, -30.0))), 5)
    momentary = np.tile(np.concatenate((_sine(0.18, -20.0), _sine(0.22, -30.0))), 25)
    short_measured = _stereo(short, true_peak=False)
    momentary_measured = _stereo(momentary, true_peak=False)
    _assert_close(short_measured["short_term_lufs"], -23.0)
    _assert_close(short_measured["short_term_max_lufs"], -23.0)
    _assert_close(momentary_measured["momentary_lufs"], -23.0)
    _assert_close(momentary_measured["momentary_max_lufs"], -23.0)


def test_tech_3341_file_maxima_ignore_the_leading_gap():
    for index in (0, 1, 19):
        short = np.concatenate((np.zeros(int(round(index * 0.15 * RATE))), _sine(3.0, -23.0), np.zeros(RATE)))
        momentary = np.concatenate((np.zeros(int(round(index * 0.02 * RATE))), _sine(0.4, -23.0), np.zeros(RATE)))
        _assert_close(_stereo(short, true_peak=False)["short_term_max_lufs"], -23.0)
        _assert_close(_stereo(momentary, true_peak=False)["momentary_max_lufs"], -23.0)


def test_tech_3341_true_peak_cases():
    cases = (
        (RATE / 4.0, 0.0, 0.50, -6.0),
        (RATE / 4.0, 45.0, 0.50, -6.0),
        (RATE / 6.0, 60.0, 0.50, -6.0),
        (RATE / 8.0, 67.5, 0.50, -6.0),
        (RATE / 4.0, 45.0, 1.41, 3.0),
    )
    for hz, phase, amplitude, expected in cases:
        signal = _fade(amplitude * np.sin(2.0 * np.pi * hz * np.arange(RATE // 2) / RATE + math.radians(phase)))
        measured = _stereo(signal, chunk=2400)
        value = measured["true_peak_dbtp"]
        assert value is not None
        assert expected - 0.4 <= value <= expected + 0.2
    interleaved = _fade(
        0.5 * np.sin(2.0 * np.pi * (RATE / 4.0) * np.arange(RATE) / RATE + math.radians(45.0))
    )
    measured = _stereo(interleaved, chunk=None)
    assert measured["sample_peak_dbfs"] == pytest.approx(20.0 * math.log10(0.5 * math.sin(math.radians(45.0))), abs=0.2)
    assert measured["true_peak_dbtp"] > measured["sample_peak_dbfs"] + 2.0


def test_true_peak_rates_and_published_48_khz_coefficients():
    stage1, stage2 = _biquad(48000)
    assert stage1[0][0] == pytest.approx(1.53512485958697)
    assert stage2[1][2] == pytest.approx(0.99007225036621)
    assert oversample_factor(44100) == 4
    assert oversample_factor(48000) == 4
    assert oversample_factor(96000) == 2
    assert oversample_factor(192000) == 1
    signal = _fade(0.5 * np.sin(2.0 * np.pi * 1000.0 * np.arange(96000) / 96000.0))
    measured = measure_array(np.column_stack((signal, signal)), 96000, chunk=9600)
    assert measured["true_peak_dbtp"] == pytest.approx(-6.02, abs=0.3)


def test_gain_silence_mono_and_chunk_boundaries():
    base = _sine(3.0, -23.0)
    quiet = _stereo(base, true_peak=False)
    loud = _stereo(base * 2.0, true_peak=False)
    assert loud["integrated_lufs"] - quiet["integrated_lufs"] == pytest.approx(20.0 * math.log10(2.0), abs=0.05)
    one = measure_array(base, RATE, measure_true_peak=False, chunk=1000)
    two = measure_array(np.column_stack((base, base)), RATE, measure_true_peak=False, chunk=1000)
    assert two["integrated_lufs"] == pytest.approx(one["integrated_lufs"] + 3.01, abs=0.05)
    whole = measure_array(np.column_stack((base, base)), RATE, chunk=None)
    pieces = measure_array(np.column_stack((base, base)), RATE, chunk=1000)
    hostile = measure_array(np.column_stack((base, base)), RATE, chunk=777)
    assert pieces["integrated_lufs"] == pytest.approx(whole["integrated_lufs"], abs=1e-6)
    assert hostile["integrated_lufs"] == pytest.approx(whole["integrated_lufs"], abs=1e-6)
    assert pieces["true_peak_dbtp"] == pytest.approx(whole["true_peak_dbtp"], abs=1e-6)
    assert pieces["true_peak_over_0_count"] == whole["true_peak_over_0_count"]
    silence = measure_array(np.zeros((RATE, 2)), RATE, chunk=100)
    assert silence["integrated_lufs"] is None
    assert silence["momentary_lufs"] is None
    encoded = dumps(silence)
    assert "NaN" not in encoded and "Infinity" not in encoded
    json.loads(encoded)


def test_excursion_counts_do_not_double_a_stereo_or_split_peak():
    signal = _sine(0.5, 1.0, hz=1000.0)
    audio = np.column_stack((signal, signal))
    whole = measure_array(audio, RATE, chunk=None)
    split = measure_array(audio, RATE, chunk=123)
    mono = measure_array(signal, RATE, chunk=123)
    assert whole["true_peak_over_0_count"] > 0
    assert split["true_peak_over_0_count"] == whole["true_peak_over_0_count"]
    assert mono["true_peak_over_0_count"] == whole["true_peak_over_0_count"]
    assert split["true_peak_over_minus1_count"] == whole["true_peak_over_minus1_count"]
    assert split["true_peak_over_minus2_count"] == whole["true_peak_over_minus2_count"]


def test_reset_clears_a_live_measurement_without_changing_the_profile():
    meter = LoudnessMeter(RATE, measure_true_peak=True)
    meter.push(_sine(1.0, -20.0), _sine(1.0, -20.0))
    assert meter.measurement()["integrated_lufs"] is not None
    before = setup_from_names("ebu")
    meter.reset()
    cleared = meter.measurement()
    assert cleared["integrated_lufs"] is None
    assert cleared["momentary_max_lufs"] is None
    assert cleared["short_term_max_lufs"] is None
    assert cleared["lra_lu"] is None
    assert cleared["sample_peak_dbfs"] is None
    assert cleared["true_peak_dbtp"] is None
    assert cleared["true_peak_over_0_count"] == 0
    assert interpret(cleared, before)["profile"]["profile_id"] == "ebu"


def test_profile_alignment_reference_and_range_stay_independent():
    measured = _stereo(_sine(5.0, -23.0), true_peak=True)
    ebu = interpret(measured, setup_from_names("ebu"), context="file")
    moved = interpret(measured, setup_from_names("ebu", meter_reference_lufs=-18.0), context="file")
    assert ebu["target_delta_lu"] == pytest.approx(moved["target_delta_lu"], abs=1e-9)
    assert moved["integrated_relative_lu"] == pytest.approx(ebu["integrated_relative_lu"] - 5.0, abs=0.05)
    custom = interpret(measured, setup_from_names("ebu", alignment_lufs=-18.0), context="file")
    assert custom["standard_criterion"]["applies"] is False
    assert "not an EBU R 128 compliance result" in custom["standard_criterion"]["reason"]
    assert "compliant" not in json.dumps(custom).lower()
    itu = interpret(measured, setup_from_names("itu"), context="file")
    assert itu["alignment_status"] == "no_target"
    assert itu["standard_criterion"]["applies"] is False
    streaming = setup_from_names("atsc-streaming", alignment_lufs=-26.0)
    assert streaming.alignment_source == "explicit"
    assert interpret(measured, streaming)["standard_criterion"]["applies"] is False
    with pytest.raises(ValueError):
        setup_from_names("atsc-streaming", alignment_lufs=-22.0)
    with pytest.raises(ValueError):
        setup_from_names("house")
    house = interpret(measured, setup_from_names("house", alignment_lufs=-16.0, house_name="room"))
    assert house["standard_criterion"]["applies"] is False
    assert "not an EBU R 128 or ATSC A/85" in house["standard_criterion"]["reason"]
    nab = interpret(measured, setup_from_names("nab"), context="file")
    assert nab["profile"]["maps_to"] == "atsc"
    assert "ATSC" in nab["standard_criterion"]["name"]
    assert "separate" in nab["profile"]["provenance"]
    calm = setup_from_names("calm")
    assert calm.alignment_lufs == -24.0
    assert calm.true_peak_limit_dbtp == -2.0
    ranged = setup_from_names("ebu", display="ebu+18", meter_reference_lufs=-20.0)
    assert ranged.display_range.name == "ebu+18"
    assert ranged.alignment_lufs == -23.0
    assert ranged.alignment_source == "standard"
    assert ranged.meter_reference_lufs == -20.0
    limited = setup_from_names("ebu", true_peak_limit_dbtp=-3.0)
    assert interpret(measured, limited)["standard_criterion"]["applies"] is False


def test_ebu_file_status_uses_point_two_and_does_not_certify():
    inside = _stereo(_sine(5.0, -23.0))
    status = interpret(inside, setup_from_names("ebu"), context="file")
    assert status["standard_criterion"]["status"] == "within_criterion"
    assert "certif" in status["certification"].lower()
    assert "does not claim" in status["certification"]
    near = _stereo(_sine(5.0, -23.7))
    liveish = interpret(near, setup_from_names("ebu"), context="file")
    assert liveish["standard_criterion"]["status"] == "within_live_tolerance"
    far = _stereo(_sine(5.0, -26.0))
    assert interpret(far, setup_from_names("ebu"), context="file")["standard_criterion"]["status"] == "outside_criterion"
    broadcast = interpret(inside, setup_from_names("atsc"), context="file")
    assert broadcast["terminology"] == "LKFS"
    assert broadcast["integrated_lkfs"] == pytest.approx(broadcast["integrated_lufs"])
    assert broadcast["dialogue_gating"] == "unavailable"
    assert broadcast["standard_criterion"]["status"] == "within_criterion"


def test_missing_loudness_is_null_and_human_text_uses_inf():
    from mscope.ui.formatting import dbfs

    silence = measure_array(np.zeros((RATE, 1)), RATE, measure_true_peak=False)
    assert silence["integrated_lufs"] is None
    assert dbfs(None) == "-inf"
    record = {
        "integrated_lufs": None,
        "true_peak_dbtp": float("nan"),
        "nested": {"value": float("inf")},
    }
    encoded = dumps(record)
    assert json.loads(encoded) == {"integrated_lufs": None, "true_peak_dbtp": None, "nested": {"value": None}}


def test_config_hash_does_not_include_the_loudness_profile():
    config = AnalysisConfig()
    assert "loudness_profile" not in config.to_dict()
    assert "alignment_lufs" not in config.to_dict()
    assert "meter_reference_lufs" not in config.to_dict()
    assert config.hash() == AnalysisConfig().hash()


def test_loudness_batch_reinterprets_without_another_decode(tmp_path):
    from mscope.loudness.analyze import run_loudness_batch
    from tests.signals import write_stereo

    signal = _sine(2.0, -23.0)
    write_stereo(tmp_path / "tone.wav", signal, signal, RATE)
    first = run_loudness_batch(tmp_path, setup_from_names("itu"), workers=1)
    assert first["summary"]["ok"] == 1
    assert first["records"][0]["integrated_lufs"] == pytest.approx(-23.0, abs=0.2)
    second = run_loudness_batch(tmp_path, setup_from_names("ebu"), workers=1)
    assert second["records"][0]["skipped"] is True
    assert second["records"][0]["compliance_status"] == "within_criterion"
    assert second["records"][0]["target_lufs"] == -23.0
    text = (tmp_path / "loudness.status.jsonl").read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    for line in text.splitlines():
        json.loads(line)


def test_measurement_is_faster_than_realtime():
    signal = _sine(15.0, -20.0, hz=997.0)
    audio = np.column_stack((signal, signal))
    started = time.perf_counter()
    measured = measure_array(audio, RATE, chunk=4800)
    elapsed = time.perf_counter() - started
    assert measured["integrated_lufs"] is not None
    assert elapsed < 15.0


def test_summary_keeps_the_existing_dynamics_keys():
    meter = LoudnessMeter(RATE, measure_true_peak=False)
    meter.push(_sine(2.0, -20.0, hz=997.0), _sine(2.0, -20.0, hz=997.0))
    summary = meter.summary()
    assert summary["enabled"] is True
    assert "not" in summary["note"]
    for key in (
        "integrated_lufs",
        "gated",
        "momentary_lufs_max",
        "momentary_lufs_mean",
        "short_term_lufs_max",
        "short_term_lufs_mean",
        "ungated_lufs",
        "hop_seconds",
        "momentary_window_seconds",
        "short_term_window_seconds",
    ):
        assert key in summary


def test_silent_meter_window_clears_the_loudness_line_without_resetting_it():
    from types import SimpleNamespace

    from mscope.analysis.engine import StreamingAnalyzer
    from mscope.analysis.realtime import ROLLING_SECONDS, _History, _snapshot
    from mscope.ui.formatting import plain_live
    from mscope.ui.live import render_text

    rate = RATE
    config = AnalysisConfig(fft_size=2048, lufs=True, true_peak=False, include_timeline=False, experimental_index=False)
    display = config.with_updates(lufs=False)
    analyzer = StreamingAnalyzer(config, rate, 2, measure_loudness_true_peak=False)
    count = int(round(1.5 * rate))
    tone = 0.1 * np.sin(2.0 * np.pi * 997.0 * np.arange(count) / rate)
    analyzer.process(tone, tone.copy())
    assert analyzer.loudness.measurement()["integrated_lufs"] is not None

    history = _History(int(ROLLING_SECONDS * rate))
    history.append(tone, tone.copy())
    capture = SimpleNamespace(sample_rate=rate, channels=2, kind="test", description="fixture")
    ring = SimpleNamespace(stats=lambda: {"overruns": 0})
    instant = int(0.4 * rate)

    def snap():
        return _snapshot(history, capture, analyzer, display, instant, ring, None, None)

    playing = snap()
    assert playing["loudness"]["integrated_lufs"] is not None
    assert playing["loudness"]["momentary_lufs"] is not None

    pause = np.zeros(rate)
    analyzer.process(pause, pause.copy())
    history.append(pause, pause.copy())
    during = snap()
    assert during["stereo_rms_dbfs"] is not None
    assert during["loudness"]["integrated_lufs"] is not None

    silence = np.zeros(history.capacity)
    analyzer.process(silence, silence.copy())
    history.append(silence, silence.copy())
    stored = analyzer.loudness.measurement()["integrated_lufs"]
    assert stored is not None
    quiet = snap()
    assert quiet["stereo_rms_dbfs"] is None
    assert quiet["loudness"]["integrated_lufs"] is None
    assert quiet["loudness"]["momentary_lufs"] is None
    assert quiet["loudness"]["short_term_lufs"] is None
    assert quiet["loudness"]["true_peak_dbtp"] is None
    assert quiet["loudness"]["sample_peak_dbfs"] is None
    assert quiet["loudness"]["lra_lu"] is None
    assert quiet["loudness"]["target_delta_lu"] is None
    assert quiet["loudness"]["momentary_max_lufs"] is None
    assert analyzer.loudness.measurement()["integrated_lufs"] == stored
    text = render_text({**quiet, "loudness_page": True}, width=120)
    assert "M -inf" in text
    assert "S -inf" in text
    assert "I -inf" in text
    assert "TP -inf" in text
    assert "WITHIN" not in text
    assert "I=-inf" in plain_live(quiet)


def test_live_silence_restarts_loudness_and_a_short_pause_keeps_it():
    from mscope.analysis.engine import StreamingAnalyzer
    from mscope.analysis.realtime import ROLLING_SECONDS, _History, _snapshot
    from mscope.ui.live import render_text

    rate = RATE
    config = AnalysisConfig(fft_size=2048, lufs=True, true_peak=False, include_timeline=False, experimental_index=False)
    display = config.with_updates(lufs=False)
    hop = int(round(0.1 * rate))
    silence_hop = np.zeros(hop)
    first = _sine(2.0, -23.0)
    second = _sine(3.2, -14.0)

    live = StreamingAnalyzer(config, rate, measure_loudness_true_peak=False, follow_track_boundary=True)
    live.process(first, first.copy())
    assert live.loudness.measurement()["integrated_lufs"] == pytest.approx(-23.0, abs=0.2)
    for _ in range(22):
        live.process(silence_hop, silence_hop.copy())
    cleared = live.loudness.measurement()
    assert cleared["integrated_lufs"] is None
    assert cleared["momentary_lufs"] is None
    assert cleared["short_term_lufs"] is None
    assert cleared["momentary_max_lufs"] is None
    assert cleared["short_term_max_lufs"] is None
    assert cleared["sample_peak_dbfs"] is None
    history = _History(int(ROLLING_SECONDS * rate))
    history.append(np.zeros(history.capacity), np.zeros(history.capacity))
    capture = type("Capture", (), {"sample_rate": rate, "channels": 2, "kind": "test", "description": "fixture"})()
    ring = type("Ring", (), {"stats": staticmethod(lambda: {"overruns": 0})})()
    quiet = _snapshot(history, capture, live, display, int(0.4 * rate), ring, None, None)
    assert quiet["stereo_rms_dbfs"] is None
    assert quiet["loudness"]["integrated_lufs"] is None
    assert quiet["loudness"]["momentary_lufs"] is None
    assert "I -inf" in render_text(quiet, width=120)

    live.process(second, second.copy())
    restarted = live.loudness.measurement()
    assert restarted["integrated_lufs"] == pytest.approx(-14.0, abs=0.3)
    assert restarted["momentary_lufs"] == pytest.approx(-14.0, abs=0.3)
    assert restarted["short_term_lufs"] == pytest.approx(-14.0, abs=0.3)
    assert restarted["momentary_max_lufs"] == pytest.approx(-14.0, abs=0.3)
    assert restarted["sample_peak_dbfs"] == pytest.approx(-14.0, abs=0.3)
    history.append(second[-history.capacity :], second[-history.capacity :].copy())
    playing = _snapshot(history, capture, live, display, int(0.4 * rate), ring, None, None)
    assert playing["loudness"]["integrated_lufs"] == pytest.approx(-14.0, abs=0.3)
    assert playing["loudness"]["momentary_lufs"] == pytest.approx(-14.0, abs=0.3)
    text = render_text(playing, width=120)
    assert f"I {playing['loudness']['integrated_lufs']:.1f} LUFS" in text
    assert f"M {playing['loudness']['momentary_lufs']:.1f}" in text
    assert "I -23" not in text

    paused = StreamingAnalyzer(config, rate, measure_loudness_true_peak=False, follow_track_boundary=True)
    paused.process(first, first.copy())
    for _ in range(10):
        paused.process(silence_hop, silence_hop.copy())
    paused.process(second, second.copy())
    kept = paused.loudness.measurement()["integrated_lufs"]
    assert kept is not None
    assert kept < -15.0

    filed = StreamingAnalyzer(config, rate, measure_loudness_true_peak=False)
    filed.process(first, first.copy())
    gap = np.zeros(int(2.4 * rate))
    filed.process(gap, gap.copy())
    filed.process(second, second.copy())
    assert filed.loudness.measurement()["integrated_lufs"] < -15.0


def test_live_boundary_restarts_levels_peaks_correlation_and_the_rolling_window():
    from types import SimpleNamespace

    from mscope.analysis.engine import StreamingAnalyzer
    from mscope.analysis.realtime import ROLLING_SECONDS, _History, _snapshot
    from mscope.dsp.energy import stereo_metrics
    from mscope.dsp.levels import RollingLevelWindow
    from mscope.ui.live import render_text

    rate = RATE
    config = AnalysisConfig(
        fft_size=2048,
        lufs=False,
        true_peak=True,
        include_timeline=True,
        experimental_index=False,
    )
    display = config.with_updates(lufs=False, true_peak=False, include_timeline=False)
    hop = int(round(0.1 * rate))
    silence_hop = np.zeros(hop)
    loud = _sine(1.2, 0.0)
    quiet = _sine(1.2, -20.0)
    quiet_right = np.zeros_like(quiet)

    def run(follow: bool, gap_hops: int) -> StreamingAnalyzer:
        engine = StreamingAnalyzer(config, rate, measure_loudness_true_peak=False, follow_track_boundary=follow)
        engine.process(loud, loud.copy())
        actions = []
        for _ in range(gap_hops):
            engine.process(silence_hop, silence_hop.copy())
            actions.append(engine.consume_track_restart())
        engine.process(quiet, quiet_right)
        actions.append(engine.consume_track_restart())
        engine.actions = actions
        return engine

    live = run(True, 22)
    assert live.actions.count("flush") == 1
    assert live.actions.count("discard") >= 1
    fresh = StreamingAnalyzer(config, rate, measure_loudness_true_peak=False)
    fresh.process(quiet, quiet_right)
    assert live.energy.peak_l == pytest.approx(fresh.energy.peak_l, rel=0, abs=1e-9)
    assert live.energy.peak_l < 0.2
    assert live.energy.clip_count == 0
    assert stereo_metrics(live.energy)["side_percent"] == pytest.approx(
        stereo_metrics(fresh.energy)["side_percent"], abs=0.05
    )
    assert len(live._short_correlation.records) == len(fresh._short_correlation.records)
    assert len(live._rms_short.records) == len(fresh._rms_short.records)
    assert len(live._timeline.records) == len(fresh._timeline.records)
    assert live.true_peak.dbtp() == pytest.approx(fresh.true_peak.dbtp(), abs=0.05)
    assert live.analyzed_samples == loud.size + 22 * hop + quiet.size
    assert live.elapsed_seconds == pytest.approx(live.analyzed_samples / rate, abs=1e-9)

    history = _History(int(ROLLING_SECONDS * rate))
    rolling = RollingLevelWindow(history.capacity)
    shown = StreamingAnalyzer(config, rate, measure_loudness_true_peak=False, follow_track_boundary=True)
    shown.process(loud, loud.copy())
    history.append(loud, loud.copy())
    rolling.add(shown.last_level_hop)
    for _ in range(22):
        shown.process(silence_hop, silence_hop.copy())
        action = shown.consume_track_restart()
        if action == "flush":
            history.clear()
            rolling.clear()
        history.append(silence_hop, silence_hop.copy())
        rolling.add(shown.last_level_hop)
    shown.process(quiet, quiet_right)
    assert shown.consume_track_restart() == "discard"
    history.append(quiet, quiet_right.copy())
    rolling.add(shown.last_level_hop)
    capture = SimpleNamespace(sample_rate=rate, channels=2, kind="test", description="fixture")
    ring = SimpleNamespace(stats=lambda: {"overruns": 0})
    playing = _snapshot(history, capture, shown, display, int(0.4 * rate), ring, None, rolling)
    assert playing["sample_peak_dbfs"] == pytest.approx(-20.0, abs=1.0)
    assert playing["clip_count"] == 0
    assert float(playing["side_percent"]) > 40.0
    text = render_text(playing, width=120)
    assert "PEAK -20" in text or "PEAK -19" in text
    assert "PEAK 0.0" not in text

    paused = run(True, 10)
    assert paused.actions.count("flush") == 0
    assert paused.energy.peak_l > 0.9
    filed = run(False, 22)
    assert filed.actions.count("flush") == 0
    assert filed.energy.peak_l > 0.9


def test_step_buffers_stay_bounded_and_the_numbers_still_match():
    meter = LoudnessMeter(RATE, measure_true_peak=False)
    tone = _sine(4.0, -23.0)
    meter.push(tone, tone.copy())
    full = meter.measurement()
    shorts = [value for value in meter._short if value is not None]
    assert len(meter._step_z) <= 30
    assert len(meter._step_tp) <= 30
    assert shorts
    assert full["integrated_lufs"] is not None
    assert full["short_term_lufs"] == shorts[-1]
    assert full["short_term_max_lufs"] == max(shorts)
    assert full["short_term_min_lufs"] == min(shorts)


def test_display_measurement_keeps_fast_fields_fresh_inside_the_cache():
    meter = LoudnessMeter(RATE, measure_true_peak=False)
    tone = _sine(2.0, -23.0)
    meter.push(tone, tone.copy())
    first = meter.display_measurement()
    assert first["integrated_lufs"] is not None
    louder = _sine(0.4, -20.0)
    meter.push(louder, louder.copy())
    cached = meter.display_measurement()
    assert cached["integrated_lufs"] == first["integrated_lufs"]
    assert cached["elapsed_seconds"] == pytest.approx(2.4, abs=0.01)
    assert cached["momentary_lufs"] != first["momentary_lufs"]
    rest = _sine(1.0, -20.0)
    meter.push(rest, rest.copy())
    refreshed = meter.display_measurement()
    assert refreshed["integrated_lufs"] == meter.measurement()["integrated_lufs"]
    assert refreshed["elapsed_seconds"] == pytest.approx(3.4, abs=0.01)


def test_live_elapsed_can_follow_the_session_clock():
    from types import SimpleNamespace

    from mscope.analysis.engine import StreamingAnalyzer
    from mscope.analysis.realtime import LATENCY_SECONDS, _note_backlog, _refresh_display, _snapshot

    assert _refresh_display(100.0, 0.0)
    assert not _refresh_display(100.1, 100.0)
    assert _refresh_display(100.25, 100.0)
    drop, since = _note_backlog(queued=1000, keep=100, now=10.0, since=None)
    assert not drop
    assert since == 10.0
    drop, since = _note_backlog(queued=1000, keep=100, now=10.0 + LATENCY_SECONDS - 0.01, since=since)
    assert not drop
    drop, since = _note_backlog(queued=1000, keep=100, now=10.0 + LATENCY_SECONDS, since=10.0)
    assert drop
    assert since is None
    drop, since = _note_backlog(queued=50, keep=100, now=12.0, since=10.0)
    assert not drop
    assert since is None

    rate = RATE
    config = AnalysisConfig(fft_size=2048, lufs=False, true_peak=False, include_timeline=False, experimental_index=False)
    analyzer = StreamingAnalyzer(config, rate, 2)
    count = int(round(0.5 * rate))
    tone = 0.1 * np.sin(2.0 * np.pi * 440.0 * np.arange(count) / rate)
    analyzer.process(tone, tone.copy())
    from mscope.analysis.realtime import _History

    history = _History(count)
    history.append(tone, tone.copy())
    capture = SimpleNamespace(sample_rate=rate, channels=2, kind="test", description="fixture")
    ring = SimpleNamespace(stats=lambda: {"overruns": 0})
    shown = _snapshot(history, capture, analyzer, config, count, ring, None, None, elapsed=12.5)
    assert shown["elapsed"] == pytest.approx(12.5)
    analyzed = _snapshot(history, capture, analyzer, config, count, ring, None, None)
    assert analyzed["elapsed"] == pytest.approx(analyzer.elapsed_seconds)
