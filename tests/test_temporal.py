"""SCBI 0.3 persistence: sustained bass, pulses, speech, and pause."""

from __future__ import annotations

import numpy as np
import pytest

from mscope.analysis.engine import StreamingAnalyzer
from mscope.dsp.low_frequency import LF_DIAGNOSTIC_BANDS
from mscope.models.config import AnalysisConfig
from tests.signals import sine


def test_sustained_bass_scores_above_an_equal_energy_pulse():
    sustained = _tone(continuous=True)
    pulsed = _tone(continuous=False)
    assert _energy(sustained, 20, 60) == pytest.approx(_energy(pulsed, 20, 60), rel=0.2)
    gap_old = sustained["scbi_legacy"]["score"] - pulsed["scbi_legacy"]["score"]
    gap_new = sustained["scbi"]["score"] - pulsed["scbi"]["score"]
    assert gap_new > gap_old + 20.0
    assert sustained["scbi"]["score"] > pulsed["scbi"]["score"] + 20.0
    assert pulsed["scbi"]["score"] > 0.0
    assert pulsed["scbi_temporal"]["lf_pulse_contrast_db"] > sustained["scbi_temporal"]["lf_pulse_contrast_db"] + 3.0
    assert pulsed["scbi_temporal"]["bass_occupancy"] < sustained["scbi_temporal"]["bass_occupancy"] - 0.25


def test_a_bass_bed_outruns_kick_bursts_with_the_same_bed():
    bed = _bed(8.0)
    kick = _decaying_bursts(bed)
    sustain = bed + _sustained_match(kick, bed)
    kicked = _analyze(kick)
    held = _analyze(sustain)
    assert held["scbi"]["score"] > kicked["scbi"]["score"] + 15.0
    assert kicked["scbi_temporal"]["lf_pulse_contrast_db"] > held["scbi_temporal"]["lf_pulse_contrast_db"]
    assert kicked["scbi"]["score"] > 0.0


def test_speech_lowers_the_score_gradually_and_pause_does_not():
    bass = _analyze(_programme(10.0))
    before = bass["scbi"]["score"]
    assert before > 40.0
    speech = _analyze(np.concatenate([_programme(10.0), _speech(5.0), _programme(10.0)]))
    paused = _analyze(np.concatenate([_programme(10.0), np.zeros(5 * 48000), _programme(2.0)]))
    assert speech["scbi"]["score"] < before - 5.0
    assert speech["scbi"]["score"] > 15.0
    assert paused["scbi"]["score"] == pytest.approx(before, abs=5.0)
    live = _live_scores(_programme(10.0), _speech(5.0))
    assert live[0] > 50.0
    assert live[-1] < live[0] - 8.0
    assert live[-1] > 15.0
    assert live[1] > live[0] - 20.0
    drops = [right - left for left, right in zip(live, live[1:])]
    assert min(drops) > -40.0


def test_gain_spatial_and_leakage_still_hold():
    tone = _programme(4.0)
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
    wide = _analyze(tone + _high(4.0), tone - _high(4.0))
    assert wide["scbi"]["score"] == pytest.approx(full["scbi"]["score"], abs=8.0)
    leaked = _analyze(sine(1000.0, 4.0, 0.4))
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
    edges = set(analyzer.levels._groups)
    assert calls["n"] == 2 * len(edges)
    assert len(LF_DIAGNOSTIC_BANDS) == 5
    assert analyzer.temporal.active_seconds == pytest.approx(1.0, abs=0.02)
    long = _analyzer()
    programme = _programme(20.0)
    long.process(programme, programme.copy())
    compact = long.temporal.compact()
    assert compact["active_history_seconds"] == pytest.approx(15.0, abs=0.05)
    assert compact["history_fill_fraction"] == pytest.approx(1.0)
    assert compact["warming"] is False
    assert long.temporal.file_temporal()["active_history_seconds"] == pytest.approx(20.0, abs=0.05)
    assert long.temporal.current()["warming"] is False


def _analyzer() -> StreamingAnalyzer:
    return StreamingAnalyzer(AnalysisConfig(fft_size=2048, lufs=False, true_peak=False, include_timeline=False), 48000, 2)


def _analyze(left: np.ndarray, right: np.ndarray | None = None) -> dict:
    if right is None:
        right = left.copy()
    analyzer = _analyzer()
    analyzer.process(left, right)
    return analyzer.build_report({"kind": "synthetic", "decoder": "buffer", "path": None, "sha256": None})


def _energy(report: dict, low: float, high: float) -> float:
    total = 0.0
    for band in report["low_frequency"]["bands"].values():
        if band["low_hz"] >= low - 1e-6 and band["high_hz"] <= high + 1e-6:
            total += band["stereo_energy"]
    return total


def _programme(seconds: float) -> np.ndarray:
    count = int(48000 * seconds)
    time = np.arange(count) / 48000.0
    return 0.28 * np.sin(2.0 * np.pi * 48.0 * time) + 0.08 * np.sin(2.0 * np.pi * 1000.0 * time)


def _speech(seconds: float) -> np.ndarray:
    count = int(48000 * seconds)
    time = np.arange(count) / 48000.0
    return (
        0.08 * np.sin(2.0 * np.pi * 180.0 * time)
        + 0.08 * np.sin(2.0 * np.pi * 700.0 * time)
        + 0.05 * np.sin(2.0 * np.pi * 1400.0 * time)
    )


def _high(seconds: float) -> np.ndarray:
    count = int(48000 * seconds)
    time = np.arange(count) / 48000.0
    return 0.12 * np.sin(2.0 * np.pi * 8000.0 * time)


def _bed(seconds: float) -> np.ndarray:
    count = int(48000 * seconds)
    time = np.arange(count) / 48000.0
    return 0.08 * np.sin(2.0 * np.pi * 1000.0 * time) + 0.04 * np.sin(2.0 * np.pi * 3000.0 * time)


def _tone(*, continuous: bool) -> dict:
    seconds = 8.0
    count = int(48000 * seconds)
    time = np.arange(count) / 48000.0
    bed = 0.08 * np.sin(2.0 * np.pi * 1000.0 * time)
    if continuous:
        bass = 0.22 * np.sin(2.0 * np.pi * 50.0 * time)
    else:
        # 100 ms on, 400 ms off, with a short fade so the gate itself is not a click.
        phase = time % 0.5
        fade = np.clip(phase / 0.01, 0.0, 1.0) * np.clip((0.1 - phase) / 0.01, 0.0, 1.0)
        fade = np.where(phase < 0.1, fade, 0.0)
        bass = 0.22 * np.sqrt(5.0) * fade * np.sin(2.0 * np.pi * 50.0 * time)
    return _analyze(bed + bass)


def _decaying_bursts(bed: np.ndarray) -> np.ndarray:
    count = bed.shape[0]
    time = np.arange(count) / 48000.0
    tone = np.sin(2.0 * np.pi * 50.0 * time)
    envelope = np.zeros(count)
    period = 24000
    for start in range(0, count, period):
        length = min(4800, count - start)
        envelope[start : start + length] = np.exp(-np.arange(length) / 1600.0)
    return bed + 0.55 * envelope * tone


def _sustained_match(kick: np.ndarray, bed: np.ndarray) -> np.ndarray:
    count = bed.shape[0]
    time = np.arange(count) / 48000.0
    probe = np.sin(2.0 * np.pi * 50.0 * time)
    kick_energy = float(np.dot(kick - bed, kick - bed))
    probe_energy = float(np.dot(probe, probe))
    scale = np.sqrt(kick_energy / probe_energy)
    return scale * probe


def _live_scores(bass: np.ndarray, speech: np.ndarray) -> list[float]:
    analyzer = _analyzer()
    analyzer.process(bass, bass.copy())
    scores = [analyzer.temporal.current()["score"]]
    hop = 4800
    for start in range(0, speech.shape[0], hop):
        piece = speech[start : start + hop]
        analyzer.process(piece, piece.copy())
        if (start // hop + 1) % 10 == 0:
            scores.append(analyzer.temporal.current()["score"])
    return scores
