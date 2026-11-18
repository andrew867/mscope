"""SCBI 0.3.2 event strength. SCBI 0.3.1 stays on the frozen integrator."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mscope.analysis.engine import StreamingAnalyzer
from mscope.analysis.events import (
    EVENT_FIELDS,
    attack_tau_effective,
    event_strength_boost,
    gap_attack_slowdown,
    recurrence_confidence,
)
from mscope.analysis.scbi import ATTACK_TAU_STRONG, GAP_ATTACK_CAP, GAP_ATTACK_K, GAP_ATTACK_REFERENCE
from mscope.models.config import AnalysisConfig
from mscope.ui.live import render_text
from tests.signals import sine


def test_gap_slowdown_is_logarithmic_and_capped():
    assert gap_attack_slowdown(None) == 1.0
    assert gap_attack_slowdown(0.0) == 1.0
    at_two = 1.0 + GAP_ATTACK_K * math.log1p(2.0 / GAP_ATTACK_REFERENCE)
    assert gap_attack_slowdown(2.0) == pytest.approx(at_two)
    assert gap_attack_slowdown(GAP_ATTACK_CAP) == gap_attack_slowdown(GAP_ATTACK_CAP + 10.0)
    assert gap_attack_slowdown(2.0) < 1.25


def test_recurrence_and_boost_need_repeated_strong_events():
    assert recurrence_confidence(1, 0.95) == 0.0
    two = recurrence_confidence(2, 0.95)
    three = recurrence_confidence(3, 0.95)
    assert 0.0 < two < 0.5
    assert three > 0.7
    assert recurrence_confidence(3, 0.2) < two
    assert event_strength_boost(0.0) == 1.0
    assert event_strength_boost(1.0) == pytest.approx(3.0)
    assert attack_tau_effective(12.5, 1.2, 3.0) >= ATTACK_TAU_STRONG
    assert attack_tau_effective(4.0, 1.05, 3.0) == pytest.approx(ATTACK_TAU_STRONG)


def test_event_matrix_orders_strength_spacing_and_duration():
    strong = {period: _run(30.0, 0.05, period, 0.28) for period in (0.5, 1.0, 2.0, 3.0, 5.0)}
    weak = {period: _run(30.0, 0.05, period, 0.05) for period in (0.5, 1.0, 2.0, 3.0, 5.0)}
    longer = {period: _run(30.0, 0.10, period, 0.28) for period in (0.5, 1.0, 2.0, 3.0, 5.0)}
    longest = {period: _run(30.0, 0.25, period, 0.28) for period in (0.5, 1.0, 2.0, 3.0, 5.0)}
    continuous = _run_signal(_continuous(30.0))
    isolated = _run(12.0, 0.05, 12.0, 0.28)
    cluster = _run_signal(_cluster(16.0))

    assert _at(strong[0.5], 10) > _at(strong[1.0], 10) > _at(strong[2.0], 10)
    assert _at(strong[2.0], 10) > _at(strong[3.0], 10) >= _at(strong[5.0], 10) - 1.0
    for period in (0.5, 1.0, 2.0):
        assert _at(strong[period], 10) > _at(weak[period], 10) + 3.0
    assert _at(longest[2.0], 10) > _at(longer[2.0], 10) >= _at(strong[2.0], 10) - 1.0
    assert _at(strong[1.0], 10) > _frozen(strong[1.0], 10) + 3.0
    assert _at(strong[0.5], 30) == pytest.approx(_frozen(strong[0.5], 30), abs=0.5)
    assert _at(continuous, 30) == pytest.approx(_frozen(continuous, 30), abs=0.5)
    assert _at(isolated, 10) == pytest.approx(_frozen(isolated, 10), abs=0.2)
    assert isolated["current"]["event_strength_boost"] == pytest.approx(1.0)
    assert _at(isolated, 10) < 40.0
    assert strong[0.5]["current"]["attack_tau_effective"] == pytest.approx(4.0)
    for row in (*strong.values(), *weak.values(), *longer.values(), *longest.values(), continuous, isolated):
        assert row["current"]["attack_tau_effective"] >= ATTACK_TAU_STRONG - 1e-9
    assert _at(cluster, 16) < _at(strong[0.5], 16)
    assert _at(cluster, 16) < _at(cluster, 8) + 2.0


def test_gain_does_not_move_event_strength_or_either_score():
    full = _run(10.0, 0.05, 1.0, 0.28)
    quiet = _run_signal(_bursts(10.0, 0.05, 1.0, 0.28) * 10 ** (-6.0 / 20.0))
    assert _at(quiet, 8) == pytest.approx(_at(full, 8), abs=0.05)
    assert _frozen(quiet, 8) == pytest.approx(_frozen(full, 8), abs=0.05)
    assert quiet["events"][0]["event_lf_energy_ratio"] == pytest.approx(full["events"][0]["event_lf_energy_ratio"], abs=1e-3)
    assert quiet["events"][0]["event_strength"] == pytest.approx(full["events"][0]["event_strength"], abs=1e-3)
    assert "peak" not in "".join(quiet["events"][0])


def test_frozen_replay_matches_the_parallel_0_3_1_state():
    row = _run(12.0, 0.10, 0.50, 0.22)
    replay = row["temporal"].programme_window(90.0)
    assert row["v031"]["version"] == "0.3.1"
    assert row["v031"]["role"] == "frozen"
    assert replay["version"] == "0.3.1"
    assert row["v031"]["score"] == pytest.approx(replay["score"], abs=0.05)
    assert row["current"]["version"] == "0.3.2"
    report = row["report"]
    assert report["scbi"]["version"] == "0.3.2"
    assert report["scbi_v031"]["version"] == "0.3.1"
    assert report["scbi_legacy"]["version"] == "0.3.0"
    event = report["scbi"]["events"][0]
    assert set(EVENT_FIELDS) <= set(event)
    assert event["event_lf_energy_ratio"] > 0.2
    assert "stereo_peak_dbfs" not in event
    encoded = __import__("json").dumps(report["scbi"]["events"][0])
    assert "NaN" not in encoded and "Infinity" not in encoded
    assert len(report["scbi"]["events"]) == report["scbi_temporal"]["bass_event_count"]


def test_pause_after_one_hit_does_not_decay_and_debug_row_is_optional():
    analyzer = _analyzer()
    hit = _bursts(2.0, 0.05, 2.0, 0.28)
    _feed(analyzer, hit)
    _feed(analyzer, _bed(6.0))
    before = analyzer.temporal.current()["score"]
    analyzer.process(np.zeros(int(1.5 * 48000)), np.zeros(int(1.5 * 48000)))
    paused = analyzer.temporal.current()
    assert paused["score"] == pytest.approx(before, abs=0.5)
    assert paused["event_strength_boost"] == pytest.approx(1.0)
    state = {
        "header": "fixture",
        "elapsed": 1.0,
        "status": "LIVE",
        "mid_percent": 80.0,
        "side_percent": 20.0,
        "side_mid_db": -6.0,
        "correlation_instant": 0.8,
        "correlation_rolling": 0.8,
        "bands": [],
        "flags": [],
        "overruns": 0,
        "logging": False,
        "scbi": 70.0,
        "scbi_debug": True,
        "scbi_attack": {"recent_event_strength": 0.91, "gap_attack_slowdown": 1.12, "attack_tau_effective": 4.5},
        "low_frequency": {"bands": {}, "deep_sub_share": 0.5},
        "scbi_temporal": {},
    }
    debug = render_text(state, width=120)
    plain = render_text({**state, "scbi_debug": False}, width=120)
    assert "EV 0.91" in debug
    assert "GAPx1.12" in debug
    assert "ATK 4.5s" in debug
    assert "EV 0.91" not in plain
    assert len(debug.splitlines()) == len(plain.splitlines()) + 1


def _analyzer() -> StreamingAnalyzer:
    return StreamingAnalyzer(AnalysisConfig(fft_size=2048, lufs=False, true_peak=False, include_timeline=False), 48000, 2)


def _feed(analyzer: StreamingAnalyzer, left: np.ndarray) -> None:
    analyzer.process(left, np.array(left, copy=True))


def _run(seconds: float, on: float, period: float, amplitude: float) -> dict:
    return _run_signal(_bursts(seconds, on, period, amplitude))


def _run_signal(signal: np.ndarray) -> dict:
    analyzer = _analyzer()
    _feed(analyzer, signal)
    report = analyzer.build_report({"kind": "synthetic", "decoder": "buffer", "path": None, "sha256": None})
    return {
        "temporal": analyzer.temporal,
        "current": analyzer.temporal.current(),
        "v031": analyzer.temporal.file_v031(),
        "events": analyzer.temporal.event_records(),
        "report": report,
    }


def _at(row: dict, seconds: float) -> float:
    score = row["temporal"].score_at(seconds)
    assert score is not None
    return float(score)


def _frozen(row: dict, seconds: float) -> float:
    score = row["temporal"].score_at(seconds, frozen=True)
    assert score is not None
    return float(score)


def _time(seconds: float) -> np.ndarray:
    return np.arange(int(round(48000 * seconds))) / 48000.0


def _tone(seconds: float, frequency: float, amplitude: float) -> np.ndarray:
    return amplitude * np.sin(2.0 * np.pi * frequency * _time(seconds))


def _bed(seconds: float) -> np.ndarray:
    return _tone(seconds, 1000.0, 0.08)


def _bursts(seconds: float, on: float, period: float, amplitude: float) -> np.ndarray:
    sample = _time(seconds)
    phase = np.mod(sample, period)
    fade = np.clip(phase / 0.008, 0.0, 1.0) * np.clip((on - phase) / 0.008, 0.0, 1.0)
    fade = np.where(phase < on, fade, 0.0)
    bass = np.sin(2.0 * np.pi * 35.0 * sample) + 0.7 * np.sin(2.0 * np.pi * 50.0 * sample)
    return _bed(seconds) + amplitude * fade * bass


def _continuous(seconds: float) -> np.ndarray:
    return _bed(seconds) + _tone(seconds, 35.0, 0.16) + _tone(seconds, 50.0, 0.16) + _tone(seconds, 70.0, 0.12)


def _cluster(seconds: float) -> np.ndarray:
    sample = _time(seconds)
    gate = np.zeros(sample.shape[0])
    for hit in (0.0, 0.5, 1.0, 1.5):
        phase = sample - hit
        on = (phase >= 0.0) & (phase < 0.10)
        fade = np.clip(phase / 0.008, 0.0, 1.0) * np.clip((0.10 - phase) / 0.008, 0.0, 1.0)
        gate = np.where(on, fade, gate)
    bass = np.sin(2.0 * np.pi * 35.0 * sample)
    return _bed(seconds) + 0.28 * gate * bass


def test_filter_bank_is_unchanged_when_events_are_measured():
    import mscope.dsp.levels as levels

    analyzer = _analyzer()
    calls = {"n": 0}
    real = levels.sosfilt

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    levels.sosfilt = wrapped
    try:
        _feed(analyzer, sine(35.0, 1.0, 0.3) + sine(1000.0, 1.0, 0.08))
    finally:
        levels.sosfilt = real
    assert calls["n"] == 2 * len(analyzer.levels._groups)
