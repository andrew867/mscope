"""SCBI 0.3.2 keeps rhythmic bass, and SCBI 0.3.0 stays reproducible."""

from __future__ import annotations

import time

import numpy as np
import pytest

from mscope.analysis.engine import StreamingAnalyzer
from mscope.dsp.low_frequency import LF_DIAGNOSTIC_BANDS
from mscope.models.config import AnalysisConfig
from mscope.ui.live import render_text
from tests.signals import sine


def test_rhythmic_patterns_stay_high_and_sparse_patterns_fall():
    continuous = _analyze(_broad(30.0))
    dense = _analyze(_bursts(30.0, 0.10, 0.15))
    quarter = _analyze(_bursts(30.0, 0.10, 0.40))
    sparse = _analyze(_bursts(30.0, 0.10, 0.90))
    isolated = _analyze(_bursts(30.0, 0.10, 1.90))
    clusters = _analyze(_clusters(30.0))
    assert continuous["scbi"]["score"] > 80.0
    assert dense["scbi"]["score"] > 80.0
    assert quarter["scbi"]["score"] > 70.0
    assert quarter["scbi"]["score"] > quarter["scbi_legacy"]["score"] + 40.0
    assert quarter["scbi_legacy"]["version"] == "0.3.0"
    assert quarter["scbi_legacy"]["score"] < 30.0
    assert sparse["scbi"]["score"] < quarter["scbi"]["score"] - 20.0
    assert isolated["scbi"]["score"] < sparse["scbi"]["score"] - 15.0
    assert clusters["scbi"]["score"] < quarter["scbi"]["score"] - 30.0
    assert clusters["scbi"]["score"] > isolated["scbi"]["score"]


def test_equal_energy_quarter_notes_do_not_collapse():
    sustained = _analyze(_tone(16.0, 50.0, 0.22))
    pulsed = _analyze(_bursts(16.0, 0.10, 0.40, amplitude=0.22 * np.sqrt(5.0)))
    assert sustained["scbi_legacy"]["score"] > 45.0
    assert pulsed["scbi_legacy"]["score"] < sustained["scbi_legacy"]["score"] - 20.0
    assert pulsed["scbi"]["score"] > 70.0
    assert pulsed["scbi_temporal"]["lf_pulse_contrast_db"] > sustained["scbi_temporal"]["lf_pulse_contrast_db"] + 3.0
    assert pulsed["scbi_temporal"]["bass_event_rate_hz"] > 1.0


def test_a_short_breakdown_does_not_clear_the_programme():
    analyzer = _analyzer()
    _feed(analyzer, _bursts(30.0, 0.10, 0.40))
    established = analyzer.temporal.current()["score"]
    _feed(analyzer, _speech(5.0))
    during = analyzer.temporal.current()["score"]
    _feed(analyzer, _bursts(30.0, 0.10, 0.40))
    recovered = analyzer.temporal.current()["score"]
    assert established > 70.0
    assert during > established - 12.0
    assert recovered > 70.0
    assert min(established, during, recovered) > 60.0


def test_a_long_ordinary_section_migrates_the_programme_down():
    analyzer = _analyzer()
    _feed(analyzer, _bursts(20.0, 0.10, 0.40))
    high = analyzer.temporal.current()["score"]
    _feed(analyzer, _ordinary(30.0))
    middle = analyzer.temporal.current()["score"]
    _feed(analyzer, _ordinary(60.0))
    low = analyzer.temporal.current()["score"]
    assert high > 70.0
    assert middle < high - 15.0
    assert low < middle
    assert low < 20.0


def test_reset_drops_the_previous_programme():
    ordinary = _ordinary(12.0)
    fresh = _analyze(ordinary)["scbi"]["score"]
    held = _analyzer()
    _feed(held, _bursts(12.0, 0.10, 0.40))
    _feed(held, ordinary)
    contaminated = held.temporal.current()["score"]
    held.reset_scbi_history()
    assert held.temporal.current()["score"] is None
    _feed(held, ordinary)
    assert held.temporal.current()["score"] == pytest.approx(fresh, abs=1.0)
    assert contaminated > held.temporal.current()["score"] + 20.0


def test_pause_freezes_and_speech_is_active_but_slow():
    bass = _bursts(10.0, 0.10, 0.40)
    analyzer = _analyzer()
    _feed(analyzer, bass)
    before = analyzer.temporal.current()["score"]
    analyzer.process(np.zeros(int(1.5 * 48000)), np.zeros(int(1.5 * 48000)))
    paused = analyzer.temporal.current()
    assert paused["score"] == pytest.approx(before, abs=0.5)
    assert paused["track_boundary_armed"] is False
    _feed(analyzer, _speech(4.0))
    after_speech = analyzer.temporal.current()["score"]
    assert after_speech > before - 12.0
    assert after_speech > 60.0


def test_strong_evidence_establishes_quickly_from_a_cold_start():
    early = _analyzer()
    _feed(early, _bursts(8.0, 0.10, 0.40))
    later = _analyzer()
    _feed(later, _bursts(20.0, 0.10, 0.40))
    established = later.temporal.current()
    assert early.temporal.current()["score"] > 60.0
    assert established["score"] > 85.0
    assert established["score"] > early.temporal.current()["score"]
    assert established["attack_tau_seconds"] == pytest.approx(4.0)
    assert established["rise_confidence"] > 0.7
    assert established["negative_evidence_seconds"] == pytest.approx(0.0)


def test_a_short_active_gap_declines_less_than_a_long_ordinary_section():
    held = _analyzer()
    _feed(held, _bursts(30.0, 0.10, 0.40))
    high = held.temporal.current()["score"]
    _feed(held, _speech(5.0))
    after_gap = held.temporal.current()
    assert after_gap["score"] > high - 8.0
    assert after_gap["negative_evidence_seconds"] < 8.0
    assert after_gap["release_tau_seconds"] > 100.0

    migrated = _analyzer()
    _feed(migrated, _bursts(30.0, 0.10, 0.40))
    _feed(migrated, _ordinary(10.0))
    at_10 = migrated.temporal.current()["score"]
    _feed(migrated, _ordinary(10.0))
    at_20 = migrated.temporal.current()["score"]
    _feed(migrated, _ordinary(10.0))
    at_30 = migrated.temporal.current()["score"]
    _feed(migrated, _ordinary(60.0))
    at_90 = migrated.temporal.current()["score"]
    fresh = _analyze(_ordinary(20.0))["scbi"]["score"]
    assert high > at_10 > at_20 > at_30 > at_90
    assert at_30 < high - 15.0
    assert at_30 > fresh + 30.0
    assert at_90 < 15.0


def test_digital_silence_arms_a_boundary_without_decaying_the_score():
    analyzer = _analyzer()
    _feed(analyzer, _bursts(12.0, 0.10, 0.40))
    before = analyzer.temporal.current()["score"]
    analyzer.process(np.zeros(int(2.5 * 48000)), np.zeros(int(2.5 * 48000)))
    held = analyzer.temporal.current()
    assert held["score"] == pytest.approx(before, abs=0.5)
    assert held["track_boundary_armed"] is True
    ordinary = _ordinary(12.0)
    fresh = _analyze(ordinary)["scbi"]["score"]
    _feed(analyzer, ordinary)
    assert analyzer.temporal.current()["score"] == pytest.approx(fresh, abs=1.0)
    assert analyzer.temporal.current()["track_boundary_armed"] is False

    longer = StreamingAnalyzer(
        AnalysisConfig(fft_size=2048, lufs=False, true_peak=False, include_timeline=False),
        48000,
        2,
        boundary_silence_seconds=4.0,
    )
    _feed(longer, _bursts(8.0, 0.10, 0.40))
    longer.process(np.zeros(int(2.5 * 48000)), np.zeros(int(2.5 * 48000)))
    assert longer.temporal.current()["track_boundary_armed"] is False


def test_gain_spatial_and_leakage_still_hold():
    tone = _tone(8.0, 48.0, 0.28) + _tone(8.0, 1000.0, 0.08)
    full = _analyze(tone)
    quiet = _analyze(tone * 10 ** (-6.0 / 20.0))
    quieter = _analyze(tone * 10 ** (-20.0 / 20.0))
    assert quiet["scbi"]["score"] == pytest.approx(full["scbi"]["score"], abs=0.05)
    assert quieter["scbi"]["score"] == pytest.approx(full["scbi"]["score"], abs=0.5)
    assert quiet["analysis"]["stereo_rms_dbfs"] == pytest.approx(full["analysis"]["stereo_rms_dbfs"] - 6.0, abs=0.2)
    panned = _analyze(tone, np.zeros_like(tone))
    anti = _analyze(tone, -tone)
    assert panned["scbi"]["score"] < full["scbi"]["score"] - 15.0
    assert anti["scbi"]["score"] < 5.0
    wide = _analyze(tone + _tone(8.0, 8000.0, 0.12), tone - _tone(8.0, 8000.0, 0.12))
    assert wide["scbi"]["score"] == pytest.approx(full["scbi"]["score"], abs=8.0)
    leaked = _analyze(sine(1000.0, 8.0, 0.4))
    assert leaked["scbi"]["score"] < 5.0


def test_hop_slices_do_not_add_a_filter_pass():
    import mscope.dsp.levels as levels

    analyzer = _analyzer()
    tone = sine(50.0, 1.0, 0.4)
    calls = {"n": 0}
    real = levels.sosfilt

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    levels.sosfilt = wrapped
    try:
        analyzer.process(tone, tone.copy())
    finally:
        levels.sosfilt = real
    assert calls["n"] == 2 * len(analyzer.levels._groups)
    assert len(LF_DIAGNOSTIC_BANDS) == 5
    assert analyzer.temporal.active_seconds == pytest.approx(1.0, abs=0.02)


def test_live_programme_line_clears_when_the_meter_window_is_silent():
    from types import SimpleNamespace

    from mscope.analysis.realtime import ROLLING_SECONDS, _History, _snapshot

    analyzer = _analyzer()
    rate = 48000
    audio = _bursts(8.0, 0.10, 0.40)
    _feed(analyzer, audio)
    held = analyzer.temporal.current()["score"]
    assert held is not None and held > 40.0
    history = _History(int(ROLLING_SECONDS * rate))
    tail = audio[-history.capacity :]
    history.append(tail, tail.copy())
    capture = SimpleNamespace(sample_rate=rate, channels=2, kind="test", description="fixture")
    ring = SimpleNamespace(stats=lambda: {"overruns": 0})
    instant = int(0.4 * rate)

    def snap():
        return _snapshot(history, capture, analyzer, analyzer.config, instant, ring, None, None)

    playing = snap()
    assert playing["scbi"] == pytest.approx(held, abs=0.5)
    assert playing["scbi_now"] is not None
    assert playing["scbi_temporal"]["bass_occupancy"] is not None
    assert playing["scbi_temporal"]["lf_pulse_contrast_db"] is not None

    pause = np.zeros(rate)
    _feed(analyzer, pause)
    history.append(pause, pause.copy())
    assert analyzer.temporal.current()["score"] == pytest.approx(held, abs=0.5)
    during = snap()
    assert during["scbi"] == pytest.approx(held, abs=0.5)
    assert during["stereo_rms_dbfs"] is not None

    silence = np.zeros(history.capacity)
    _feed(analyzer, silence)
    history.append(silence, silence.copy())
    assert analyzer.temporal.current()["score"] == pytest.approx(held, abs=0.5)
    quiet = snap()
    assert quiet["stereo_rms_dbfs"] is None
    assert quiet["scbi"] is None
    assert quiet["scbi_now"] is None
    assert quiet["scbi_temporal"] is None
    assert quiet["scbi_attack"] is None
    text = render_text({**quiet, "scbi_debug": True}, width=120)
    assert "SCBI —" in text
    assert "OCC —" in text
    assert "PULSE —" in text
    assert "NOW —" in text
    assert "GAP —" in text
    assert "EV —" in text
    assert "ATK —" in text
    assert "L -inf" in text


def test_reset_notice_stays_on_the_existing_line():
    base = {
        "header": "fixture",
        "elapsed": 1.0,
        "status": "LIVE",
        "mid_percent": 90.0,
        "side_percent": 10.0,
        "side_mid_db": -9.0,
        "correlation_instant": 0.8,
        "correlation_rolling": 0.8,
        "bands": [],
        "experimental": {"value": 80.0},
        "scbi": 91.7,
        "scbi_warming": False,
        "flags": [],
        "overruns": 0,
        "logging": False,
    }
    quiet = render_text(base, width=120)
    noticed = render_text({**base, "scbi_reset_until": time.monotonic() + 5.0}, width=120)
    assert len(quiet.splitlines()) == len(noticed.splitlines())
    assert "SCBI history reset" in noticed
    assert "SCBI 91.7 EXP" in noticed
    assert "NOW" in noticed
    assert "GAP" in noticed


def _analyzer() -> StreamingAnalyzer:
    return StreamingAnalyzer(AnalysisConfig(fft_size=2048, lufs=False, true_peak=False, include_timeline=False), 48000, 2)


def _analyze(left: np.ndarray, right: np.ndarray | None = None) -> dict:
    analyzer = _analyzer()
    _feed(analyzer, left, right)
    return analyzer.build_report({"kind": "synthetic", "decoder": "buffer", "path": None, "sha256": None})


def _feed(analyzer: StreamingAnalyzer, left: np.ndarray, right: np.ndarray | None = None) -> None:
    if right is None:
        right = np.array(left, copy=True)
    analyzer.process(left, right)


def _time(seconds: float) -> np.ndarray:
    return np.arange(int(round(48000 * seconds))) / 48000.0


def _tone(seconds: float, frequency: float, amplitude: float) -> np.ndarray:
    return amplitude * np.sin(2.0 * np.pi * frequency * _time(seconds))


def _bed(seconds: float) -> np.ndarray:
    return _tone(seconds, 1000.0, 0.08)


def _broad(seconds: float) -> np.ndarray:
    return _bed(seconds) + _tone(seconds, 35.0, 0.16) + _tone(seconds, 50.0, 0.16) + _tone(seconds, 70.0, 0.12)


def _bursts(seconds: float, on: float, off: float, amplitude: float = 0.22) -> np.ndarray:
    time = _time(seconds)
    period = on + off
    phase = np.mod(time, period)
    fade = np.clip(phase / 0.008, 0.0, 1.0) * np.clip((on - phase) / 0.008, 0.0, 1.0)
    fade = np.where(phase < on, fade, 0.0)
    return _bed(seconds) + amplitude * fade * np.sin(2.0 * np.pi * 50.0 * time)


def _clusters(seconds: float) -> np.ndarray:
    time = _time(seconds)
    local = np.mod(time, 5.5)
    gate = np.zeros(time.shape[0])
    for hit in (0.0, 0.5, 1.0, 1.5):
        phase = local - hit
        on = (phase >= 0.0) & (phase < 0.1)
        fade = np.clip(phase / 0.008, 0.0, 1.0) * np.clip((0.1 - phase) / 0.008, 0.0, 1.0)
        gate = np.where(on, fade, gate)
    return _bed(seconds) + 0.22 * gate * np.sin(2.0 * np.pi * 50.0 * time)


def _speech(seconds: float) -> np.ndarray:
    return _tone(seconds, 180.0, 0.08) + _tone(seconds, 700.0, 0.08) + _tone(seconds, 1400.0, 0.05)


def _ordinary(seconds: float) -> np.ndarray:
    return _tone(seconds, 180.0, 0.12) + _tone(seconds, 700.0, 0.10) + _tone(seconds, 1000.0, 0.08)
