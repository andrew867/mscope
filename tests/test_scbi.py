"""Experimental SCBI. Scores come from band metrics that already exist."""

import json
import math

import numpy as np
import pytest

from mscope.analysis.aggregate import scbi_summary, slim_report
from mscope.analysis.batch import _report_is_current
from mscope.analysis.engine import StreamingAnalyzer
from mscope.analysis.file import _file_summary
from mscope.analysis.interval import IntervalMeter
from mscope.analysis.realtime import _offer_interval
from mscope.analysis.scbi import SCBI_VERSION, compute_scbi, compute_scbi_v02, scbi_compact, scbi_metadata
from mscope.capture.ring_buffer import RingBuffer
from mscope.models.config import AnalysisConfig
from mscope.reports.live_log import LiveLog
from mscope.reports.summary import build_summary
from mscope.ui.formatting import plain_live, plain_report
from mscope.ui.live import render_text
from tests.signals import sine


def _config(**changes) -> AnalysisConfig:
    base = dict(fft_size=2048, lufs=False, true_peak=False, include_timeline=False, experimental_index=False)
    base.update(changes)
    return AnalysisConfig(**base)


def _report(left: np.ndarray, right: np.ndarray, **changes) -> dict:
    config = _config(**changes)
    analyzer = StreamingAnalyzer(config, 48000, 2)
    for start in range(0, left.shape[0], 4096):
        analyzer.process(left[start : start + 4096], right[start : start + 4096])
    return analyzer.build_report({"decoder": "test", "kind": "test", "path": "fixture.wav", "filename": "fixture.wav"})


def _mono(signal: np.ndarray) -> dict:
    return _report(signal, signal.copy())


def _program(seconds: float = 2.0, gain: float = 1.0, *, wide: bool = False, antiphase: bool = False, hard_left: bool = False) -> tuple[np.ndarray, np.ndarray]:
    bass = gain * (sine(40.0, seconds, 0.22) + sine(110.0, seconds, 0.16))
    voice = gain * sine(1000.0, seconds, 0.05)
    if wide:
        color = gain * (sine(6000.0, seconds, 0.18) + sine(10000.0, seconds, 0.12))
        left = bass + voice + color
        right = bass + voice - color
        return left, right
    if antiphase:
        return bass + voice, -bass + voice
    if hard_left:
        return bass + voice, voice.copy()
    return bass + voice, bass + voice


def _band(low: float, high: float, **values) -> dict:
    payload = {
        "low_hz": low,
        "high_hz": high,
        "relative_band_level_db": -12.0,
        "stereo_rms_dbfs": -20.0,
        "mid_percent": 100.0,
        "left_energy": 1.0,
        "right_energy": 1.0,
        "correlation": 1.0,
    }
    payload.update(values)
    return payload


def test_formula_reaches_the_ceiling_for_strong_centered_bass():
    result = compute_scbi(
        [
            _band(20, 80, relative_band_level_db=-10.0),
            _band(80, 250, relative_band_level_db=-8.0),
        ],
        fullband_silent=False,
    )
    assert result["version"] == "0.1.0"
    assert result["experimental"] is True
    assert result["presence"] == pytest.approx(1.0)
    assert result["center"] == pytest.approx(1.0)
    assert result["balance"] == pytest.approx(1.0)
    assert result["phase"] == pytest.approx(1.0)
    assert result["spatial_stability"] == pytest.approx(1.0)
    assert result["score"] == pytest.approx(100.0)
    assert result["calibration"]["weights"] == {"sub": 0.65, "upper_bass": 0.35}
    assert result["calibration"]["presence_anchors_db"]["sub"] == [-30.0, -10.0]


def test_presence_is_linear_between_the_anchors():
    result = compute_scbi(
        [
            _band(20, 80, relative_band_level_db=-20.0),
            _band(80, 250, relative_band_level_db=-16.0),
        ],
        fullband_silent=False,
    )
    assert result["presence"] == pytest.approx(0.5)
    assert result["score"] == pytest.approx(50.0)


def test_hard_left_and_antiphase_reduce_the_spatial_term():
    centered = compute_scbi(
        [_band(20, 80, relative_band_level_db=-11.0, mid_percent=99.0, correlation=0.98), _band(80, 250, relative_band_level_db=-8.0, mid_percent=97.0, correlation=0.95)],
        fullband_silent=False,
    )
    panned = compute_scbi(
        [
            _band(20, 80, relative_band_level_db=-11.0, mid_percent=50.0, left_energy=1.0, right_energy=0.0, correlation=None),
            _band(80, 250, relative_band_level_db=-8.0, mid_percent=50.0, left_energy=1.0, right_energy=0.0, correlation=None),
        ],
        fullband_silent=False,
    )
    anti = compute_scbi(
        [
            _band(20, 80, relative_band_level_db=-11.0, mid_percent=0.0, correlation=-1.0),
            _band(80, 250, relative_band_level_db=-8.0, mid_percent=0.0, correlation=-1.0),
        ],
        fullband_silent=False,
    )
    assert panned["phase"] == pytest.approx(0.5)
    assert panned["balance"] == pytest.approx(0.0)
    assert panned["score"] < centered["score"] - 40.0
    assert anti["score"] == pytest.approx(0.0)
    assert anti["center"] == pytest.approx(0.0)


def test_missing_band_or_silence_is_null_and_empty_bass_is_zero():
    assert compute_scbi([_band(20, 80)], fullband_silent=False) is None
    assert compute_scbi([_band(20, 80), _band(80, 250)], fullband_silent=True) is None
    quiet = compute_scbi(
        [
            _band(20, 80, relative_band_level_db=-45.0, mid_percent=100.0),
            _band(80, 250, relative_band_level_db=-40.0, mid_percent=100.0),
        ],
        fullband_silent=False,
    )
    assert quiet["score"] == 0.0
    assert quiet["presence"] == 0.0
    leaked = compute_scbi(
        [
            _band(20, 80, relative_band_level_db=-80.0, left_energy=1e-18, right_energy=1e-18, mid_percent=None),
            _band(80, 250, relative_band_level_db=-70.0, left_energy=1e-16, right_energy=1e-16, mid_percent=None),
        ],
        fullband_silent=False,
    )
    assert leaked["score"] == 0.0
    assert leaked["bands"]["20-80"]["balance"] is None


def test_audio_fixtures_separate_centered_bass_from_the_other_cases():
    left, right = _program()
    centered = _mono(left)
    historical = compute_scbi(centered["bands"]["items"], fullband_silent=False)
    preserved = _v02(centered)
    legacy = centered["scbi_legacy"]
    assert historical["version"] == "0.1.0"
    assert historical["score"] > 70.0
    assert historical["bands"]["20-80"]["presence"] > 0.5
    assert preserved["version"] == "0.2.0"
    assert preserved["bass_character"] > 0.4
    assert legacy["version"] == "0.3.0"
    assert legacy["role"] == "legacy"
    assert legacy["score"] is None
    assert centered["scbi"]["version"] == "0.3.2"
    assert centered["scbi_v031"]["version"] == "0.3.1"
    assert centered["scbi_v031"]["role"] == "frozen"
    assert centered["scbi"]["score"] is None
    assert centered["scbi"]["warming"] is True

    quieter = _mono(left * 10 ** (-20.0 / 20.0))
    assert _v02(quieter)["score"] == pytest.approx(preserved["score"], abs=0.05)
    assert quieter["analysis"]["stereo_rms_dbfs"] == pytest.approx(centered["analysis"]["stereo_rms_dbfs"] - 20.0, abs=0.2)

    speech = _mono(sine(1000.0, 2.0, 0.3))
    assert speech["analysis"]["mid_percent"] == pytest.approx(100.0, abs=0.5)
    assert speech["analysis"]["correlation"] == pytest.approx(1.0, abs=1e-6)
    assert _v02(speech)["score"] < 5.0

    hard_l, hard_r = _program(hard_left=True)
    panned = _report(hard_l, hard_r)
    historical_pan = compute_scbi(panned["bands"]["items"], fullband_silent=False)
    assert historical_pan["bands"]["20-80"]["mid_fraction"] == pytest.approx(0.5, abs=0.08)
    assert historical_pan["score"] < historical["score"] - 30.0
    assert _v02(panned)["score"] < preserved["score"] - 15.0

    anti_l, anti_r = _program(antiphase=True)
    anti = _report(anti_l, anti_r)
    historical_anti = compute_scbi(anti["bands"]["items"], fullband_silent=False)
    assert historical_anti["bands"]["20-80"]["phase"] < 0.1
    assert historical_anti["score"] < 5.0
    assert _v02(anti)["score"] < 5.0

    wide_l, wide_r = _program(wide=True)
    wide = _report(wide_l, wide_r)
    assert compute_scbi(wide["bands"]["items"], fullband_silent=False)["score"] > 70.0
    assert _v02(wide)["score"] == pytest.approx(preserved["score"], abs=8.0)

    silence = _mono(np.zeros(48000))
    assert silence["scbi"]["score"] is None
    assert silence["scbi_legacy"]["score"] is None
    encoded = json.dumps(silence)
    assert "NaN" not in encoded and "Infinity" not in encoded

    leaked = _mono(sine(1000.0, 2.0, 0.5))
    assert _v02(leaked)["score"] < 1.0


def test_uniform_gain_of_minus_six_db_keeps_the_score():
    left, _right = _program()
    full = _mono(left)
    down = _mono(left * 0.5)
    assert _v02(down)["score"] == pytest.approx(_v02(full)["score"], abs=0.05)
    assert down["analysis"]["stereo_rms_dbfs"] == pytest.approx(full["analysis"]["stereo_rms_dbfs"] - 6.0, abs=0.15)


def test_reports_live_records_and_summaries_carry_scbi(tmp_path):
    left, right = _program(seconds=8.0)
    report = _report(left, right, include_timeline=True, timeline_seconds=0.5)
    assert report["scbi"]["version"] == "0.3.2"
    assert report["scbi_v031"]["version"] == "0.3.1"
    assert report["scbi"]["score"] is not None
    assert report["scbi"]["warming"] is True
    assert report["scbi_legacy"]["version"] == "0.3.0"
    assert report["scbi_legacy"]["role"] == "legacy"
    assert report["scbi_programme"]["qualifying_bass_fraction"] is not None
    assert report["scbi_now"]["spectral_character"] is not None
    assert "20-40" in report["low_frequency"]["bands"]
    assert report["low_frequency"]["deepest_sub_share"] is not None
    assert report["scbi_temporal"]["bass_occupancy"] is not None
    assert _file_summary(report)["scbi"] == pytest.approx(report["scbi"]["score"])
    assert report["timeline"]
    assert "scbi" not in report["timeline"][0]
    text = plain_report(report)
    assert f"scbi: {report['scbi']['score']:.1f}" in text or "scbi:" in text
    assert "scbi:" in text

    meter = IntervalMeter(_config(), 48000, 0.5)
    records = []
    for start in range(0, left.shape[0], 4800):
        records.extend(meter.push(left[start : start + 4800], right[start : start + 4800]))
    assert records
    compact = scbi_compact(records[0]["scbi"])
    assert set(compact) == {"version", "score", "bass_character", "spatial_stability"}
    assert "calibration" not in compact
    assert set(records[0]["low_frequency"]) >= {
        "deep_sub_relative_db",
        "deep_sub_share",
        "deep_sub_density_vs_upper_bass_db",
    }

    log = LiveLog(
        tmp_path,
        label="scbi",
        source={"kind": "test", "device": "buffer", "sample_rate": 48000, "sample_format": "float32", "channels": 2},
        config={},
        bands=[],
        interval_seconds=0.5,
    )
    log.open()

    fed = StreamingAnalyzer(_config(), 48000, 2)
    fed.process(left, right)
    ring = RingBuffer(4096, 2)
    _offer_interval(log, records[0], fed, ring)
    log.close("complete", audio_overruns=0)
    session = json.loads((log.directory / "session.json").read_text(encoding="utf-8"))
    assert session["scbi"]["version"] == "0.3.2"
    assert session["scbi"]["spectral_weights"]["deepest_sub_presence"] == 0.20
    assert session["scbi"]["programme_seconds"] == 90.0
    assert session["scbi"]["phrase_seconds"] == 15.0
    line = json.loads((log.metrics_path).read_text(encoding="utf-8").splitlines()[0])
    assert line["scbi"]["version"] == "0.3.2"
    assert "attack_tau_effective" in line["scbi"]
    assert "recent_event_strength" in line["scbi"]
    assert "calibration" not in line["scbi"]
    assert "spectral_weights" not in line["scbi"]
    assert "bands" not in line["low_frequency"]
    assert "bass_occupancy" in line["scbi_temporal"]
    assert "envelope_median" in line["scbi_temporal"]
    assert line["scbi_now"]["spectral_character"] is not None
    assert "phrase_factor" in line["scbi"]
    assert math.isfinite(line["scbi"]["score"])

    panel = render_text(
        {
            "header": "fixture",
            "elapsed": 1.0,
            "status": "LIVE",
            "mid_percent": 90.0,
            "side_percent": 10.0,
            "side_mid_db": -9.0,
            "correlation_instant": 0.8,
            "correlation_rolling": 0.8,
            "bands": [],
            "experimental": {"value": 88.99},
            "scbi": 92.4,
            "flags": [],
            "overruns": 0,
            "logging": False,
        },
        width=100,
    )
    blank = render_text(
        {
            "header": "fixture",
            "elapsed": 1.0,
            "status": "LIVE",
            "mid_percent": 90.0,
            "side_percent": 10.0,
            "side_mid_db": -9.0,
            "correlation_instant": 0.8,
            "correlation_rolling": 0.8,
            "bands": [],
            "experimental": {"value": 88.99},
            "scbi": None,
            "flags": [{"severity": "warning", "message": "one"}, {"severity": "info", "message": "two"}],
            "overruns": 4,
            "logging": True,
            "telemetry_dropped": 1,
            "telemetry_errors": 0,
        },
        width=100,
    )
    scored_line = next(line for line in panel.splitlines() if "MTI" in line)
    blank_line = next(line for line in blank.splitlines() if "MTI" in line)
    assert "SCBI 92.4 EXP" in scored_line
    assert "SCBI —" in blank_line
    assert "SCBI — EXP" not in blank
    assert "    " in scored_line
    assert len(panel.splitlines()) == len(blank.splitlines())
    assert "scbi=92.4" in plain_live({"elapsed": 1, "mid_percent": 1, "side_percent": 1, "stereo_rms_dbfs": -12, "scbi": 92.4, "status": "LIVE"})
    assert "scbi=" not in plain_live({"elapsed": 1, "mid_percent": 1, "side_percent": 1, "stereo_rms_dbfs": -12, "scbi": None, "status": "LIVE"})

    fresh = slim_report(report)
    old = slim_report({"analysis": {"mid_percent": 50.0}, "source": {"path": "old.wav", "filename": "old.wav"}})
    legacy_row = {"scbi": {"version": "0.1.0", "score": 98.2}}
    assert old["scbi"] is None
    middle = {"scbi": {"version": "0.2.0", "score": 42.0}}
    previous = {"scbi": {"version": "0.3.0", "score": 18.9}}
    frozen_row = {"scbi": {"version": "0.3.1", "score": 86.0}}
    assert fresh["scbi_version"] == "0.3.2"
    summary = scbi_summary([fresh, old, legacy_row, middle, previous, frozen_row, {"scbi": 0.0}])
    assert summary["reports_without_scbi"] == 1
    assert summary["reports_unversioned"] == 1
    assert set(summary["versions"]) == {"0.1.0", "0.2.0", "0.3.0", "0.3.1", "0.3.2"}
    assert summary["versions"]["0.1.0"]["mean"] == pytest.approx(98.2)
    assert summary["versions"]["0.2.0"]["mean"] == pytest.approx(42.0)
    assert summary["versions"]["0.3.0"]["mean"] == pytest.approx(18.9)
    assert summary["versions"]["0.3.1"]["mean"] == pytest.approx(86.0)
    assert summary["versions"]["0.3.2"]["mean"] == pytest.approx(fresh["scbi"])
    batch = build_summary(
        {
            "results": [
                {**fresh, "ok": True},
                {**old, "ok": True},
                {**legacy_row, "ok": True},
                {**middle, "ok": True},
                {**previous, "ok": True},
                {**frozen_row, "ok": True},
            ],
            "root": str(tmp_path),
            "report_dir": str(tmp_path),
            "status_path": None,
        },
        _config(),
    )
    assert batch["scbi_summary"]["reports_without_scbi"] == 1
    assert set(batch["scbi_summary"]["versions"]) == {"0.1.0", "0.2.0", "0.3.0", "0.3.1", "0.3.2"}
    assert "mean" not in batch["scbi_summary"]
    decision = _report_is_current(report, report["configuration_hash"])
    stripped = dict(report)
    stripped.pop("scbi")
    assert _report_is_current(stripped, report["configuration_hash"]) is decision
    assert _config().hash() == _config().hash()
    assert "scbi" not in _config().to_dict()
    meta = scbi_metadata()
    assert meta["version"] == "0.1.0"
    assert meta["experimental"] is True


def _v02(report: dict) -> dict:
    return compute_scbi_v02(
        report["bands"]["items"],
        report.get("low_frequency"),
        fullband_silent=bool(report["analysis"].get("silent")),
    )
