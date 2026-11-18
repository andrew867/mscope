"""SCBI 0.2, the extra LF slices, and the calibration tool."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mscope.analysis.engine import StreamingAnalyzer
from mscope.analysis.scbi import (
    CHARACTER_WEIGHTS,
    SCBI_V02_VERSION,
    SCBI_V03_VERSION,
    SCBI_V031_VERSION,
    SCBI_V032_VERSION,
    compute_scbi,
    compute_scbi_v02,
)
from mscope.dsp.low_frequency import DENSITY_NOTE, LF_DIAGNOSTIC_BANDS, low_frequency_report
from mscope.dsp.numbers import ratio_db
from mscope.models.config import AnalysisConfig
from mscope.ui.live import render_text
from tests.signals import sine, write_stereo

HASH = "fbbe0e5ee038203a0d477ad8d8099ec35609dcc2171aaeead2fe22f0702ee841"
EXPANSION = "Strip " + "Club " + "Bass " + "Index"


def test_diagnostic_energy_is_a_sum_and_density_is_separate():
    bands = [
        _slice(20, 40, 1.0e-2),
        _slice(40, 60, 1.0e-2),
        _slice(60, 80, 1.0e-3),
        _slice(80, 120, 1.0e-3),
        _slice(120, 250, 1.0e-2),
    ]
    report = low_frequency_report(bands, fullband_stereo_rms_dbfs=-10.0, fullband_stereo_energy=1.0)
    assert report["density_note"] == DENSITY_NOTE
    assert "bandwidth" in report["density_note"]
    deep = 2.0e-2
    assert report["energies"]["20-60"] == pytest.approx(deep)
    assert report["deep_sub_share"] == pytest.approx(deep / 3.2e-2)
    assert report["sub_120_share"] == pytest.approx(2.2e-2 / 3.2e-2)
    # 10 log10(0.02) is about -17, not the average of the two -20 dB slices.
    assert report["deep_sub_relative_db"] == pytest.approx(10 * np.log10(deep) - (-10.0))
    assert report["deep_sub_density_vs_upper_bass_db"] == pytest.approx(ratio_db(deep / 40.0, 1.0e-2 / 130.0))
    assert report["deepest_sub_share"] == pytest.approx(1.0e-2 / 2.2e-2)
    assert report["deepest_sub_vs_sub_db"] == pytest.approx(0.0)
    assert report["lf_centroid_hz"] is not None
    assert report["bands"]["20-40"]["energy_density"] == pytest.approx(1.0e-2 / 20.0)
    assert report["bands"]["20-40"]["stereo_rms_dbfs"] == pytest.approx(-20.0)


def test_leakage_does_not_invent_a_share():
    bands = [_slice(low, high, 1.0e-18) for low, high in ((20, 40), (40, 60), (60, 80), (80, 120), (120, 250))]
    report = low_frequency_report(bands, fullband_stereo_rms_dbfs=-20.0, fullband_stereo_energy=0.01)
    assert report["deep_sub_share"] == 0.0
    assert report["sub_120_share"] == 0.0
    assert report["deep_sub_relative_db"] is None
    score = compute_scbi_v02([_spatial_band(20, 80), _spatial_band(80, 250)], report, fullband_silent=False)
    assert score["score"] == 0.0


def test_versions_stay_on_their_own_formulas():
    bands = [_spatial_band(20, 80, relative=-8.0), _spatial_band(80, 250, relative=-8.0)]
    legacy = compute_scbi(bands, fullband_silent=False)
    assert legacy["version"] == "0.1.0"
    assert "bass_character" not in legacy
    current = compute_scbi_v02(bands, None, fullband_silent=False)
    assert current is None


def test_hash_and_public_bands_ignore_the_diagnostic_slices():
    config = AnalysisConfig()
    assert config.hash() == HASH
    names = [band.name for band in config.bands]
    assert names == ["sub", "bass", "low_mid", "mid", "presence", "brilliance", "air"]
    assert "20-40" not in {band["name"] for band in config.to_dict()["bands"]}
    assert [band.label for band in LF_DIAGNOSTIC_BANDS] == ["20-40", "40-60", "60-80", "80-120", "120-250"]
    assert sum(CHARACTER_WEIGHTS.values()) == pytest.approx(1.0)


def test_the_expansion_appears_once(tmp_path):
    root = Path(__file__).resolve().parents[1]
    hits = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix not in {".py", ".md", ".json", ".toml"}:
            continue
        if any(part in {".venv", ".git", "__pycache__"} for part in path.parts):
            continue
        count = path.read_text(encoding="utf-8", errors="ignore").count(EXPANSION)
        if count:
            hits.append((path.relative_to(root).as_posix(), count))
    assert hits == [("mscope/analysis/scbi.py", 1)]
    assert EXPANSION not in Path(__file__).read_text(encoding="utf-8")


def test_synthetic_bass_character_separates_deep_sub_from_ordinary_bass():
    deep = _analyze(*_mono(_mix((30, 0.35), (45, 0.35), (1000, 0.08))))
    punch = _analyze(*_mono(_mix((70, 0.45), (1000, 0.08))))
    body = _analyze(*_mono(_mix((100, 0.45), (1000, 0.08))))
    broad = _analyze(*_mono(_mix((25, 0.12), (40, 0.12), (55, 0.12), (75, 0.12), (100, 0.12), (1000, 0.05))))
    assert deep["scbi"]["version"] == SCBI_V032_VERSION
    assert deep["scbi_v031"]["version"] == SCBI_V031_VERSION
    assert deep["scbi_legacy"]["version"] == SCBI_V03_VERSION
    assert deep["scbi"]["score"] > 55.0
    assert punch["scbi"]["score"] < deep["scbi"]["score"] - 15.0
    assert body["scbi"]["score"] < deep["scbi"]["score"] - 15.0
    assert deep["scbi"]["spectral_character"] > punch["scbi"]["spectral_character"]
    assert deep["low_frequency"]["deep_sub_share"] > punch["low_frequency"]["deep_sub_share"] + 0.15
    rolloff = _analyze(*_mono(_mix((45, 0.45), (1000, 0.08))))
    assert rolloff["low_frequency"]["bands"]["20-40"]["relative_band_level_db"] < -8.0
    assert rolloff["scbi"]["score"] > 55.0
    assert broad["scbi"]["score"] > punch["scbi"]["score"]
    historical = compute_scbi(punch["bands"]["items"], fullband_silent=False)
    preserved = compute_scbi_v02(punch["bands"]["items"], punch["low_frequency"], fullband_silent=False)
    assert historical["version"] == "0.1.0"
    assert historical["score"] > 70.0
    assert preserved["version"] == SCBI_V02_VERSION
    assert preserved["score"] < historical["score"] - 20.0
    assert punch["scbi_legacy"]["score"] < historical["score"] - 20.0

    wide_l, wide_r = _wide_highs(_mix((30, 0.35), (45, 0.35), (1000, 0.08)))
    wide = _analyze(wide_l, wide_r)
    assert wide["scbi_legacy"]["score"] == pytest.approx(deep["scbi_legacy"]["score"], abs=8.0)
    assert wide["scbi"]["score"] == pytest.approx(deep["scbi"]["score"], abs=8.0)

    left = _mix((40, 0.5))
    panned = _analyze(left, np.zeros_like(left))
    assert compute_scbi_v02(panned["bands"]["items"], panned["low_frequency"], fullband_silent=False)["bass_character"] > 0.35
    assert panned["scbi"]["spatial_stability"] < 0.5
    assert panned["scbi"]["score"] < deep["scbi"]["score"] - 20.0

    anti = _analyze(left, -left)
    assert anti["scbi"]["score"] < 5.0
    speech = _analyze(*_mono(_mix((180, 0.08), (300, 0.1), (700, 0.08), (1400, 0.06), (2400, 0.04))))
    assert speech["scbi"]["score"] < 5.0
    silence = _analyze(*_mono(np.zeros(48000)))
    assert silence["scbi"]["score"] is None
    assert silence["low_frequency"]["deep_sub_share"] == 0.0

    quiet = _analyze(*_mono(_mix((30, 0.35), (45, 0.35), (1000, 0.08)) * 10 ** (-6.0 / 20.0)))
    very_quiet = _analyze(*_mono(_mix((30, 0.35), (45, 0.35), (1000, 0.08)) * 10 ** (-20.0 / 20.0)))
    assert quiet["scbi"]["score"] == pytest.approx(deep["scbi"]["score"], abs=0.05)
    assert very_quiet["scbi"]["score"] == pytest.approx(deep["scbi"]["score"], abs=0.5)
    assert quiet["analysis"]["stereo_rms_dbfs"] == pytest.approx(deep["analysis"]["stereo_rms_dbfs"] - 6.0, abs=0.15)
    assert "20-40" not in [item["name"] for item in deep["bands"]["items"]]


def test_live_hop_keeps_the_new_slices_and_the_window_does_not_refilter():
    import mscope.dsp.levels as levels
    from mscope.dsp.levels import RollingLevelWindow, edge_key

    config = AnalysisConfig(fft_size=2048, lufs=False, true_peak=False, include_timeline=False)
    analyzer = StreamingAnalyzer(config, 48000, 2)
    tone = sine(40.0, 0.2, 0.4)
    calls = {"n": 0}
    real = levels.sosfilt

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    levels.sosfilt = wrapped
    try:
        analyzer.process(tone, tone.copy())
        during = calls["n"]
        window = RollingLevelWindow(48000)
        window.add(analyzer.last_level_hop)
        overlay = window.report(-12.0, silence_amplitude=1e-8, clip_threshold=0.999)
        assert calls["n"] == during
    finally:
        levels.sosfilt = real
    for band in LF_DIAGNOSTIC_BANDS:
        assert edge_key(band.low_hz, band.high_hz) in overlay
    # 14 unique edges existed before these slices. None of the new edges is shared.
    assert during == 2 * (14 + len(LF_DIAGNOSTIC_BANDS))


def test_wide_terminal_keeps_one_lf_line_and_a_narrow_one_omits_it():
    state = _panel(low_frequency={
        "deep_sub_share": 0.27,
        "bands": {
            "20-40": {"relative_band_level_db": -31.2},
            "40-60": {"relative_band_level_db": -18.4},
            "60-80": {"relative_band_level_db": -14.7},
        },
    })
    wide = render_text(state, width=120)
    narrow = render_text(state, width=80)
    flagged = render_text({**state, "flags": [{"severity": "warning", "message": "one"}] * 6}, width=120)
    missing = render_text(_panel(low_frequency=None), width=120)
    assert "SUB 20-40 -31.2" in wide
    assert "SHARE 27%" in wide
    assert "SUB" not in narrow
    assert len(wide.splitlines()) == len(flagged.splitlines())
    assert len(wide.splitlines()) == len(missing.splitlines())
    assert "SHARE —" in missing
    assert len(narrow.splitlines()) < len(wide.splitlines())


def test_calibration_tool_uses_local_audio_and_refuses_a_missing_file(tmp_path):
    tone = _mix((30, 0.3), (45, 0.3), (1000, 0.05))
    path = tmp_path / "deep.wav"
    write_stereo(path, tone, tone)
    missing = tmp_path / "missing.wav"
    manifest = tmp_path / "calibration.json"
    manifest.write_text(
        json.dumps(
            {
                "tracks": [
                    {"path": str(path), "label": "synthetic deep", "class": "positive"},
                    {"path": str(missing), "label": "Housewife", "class": "positive"},
                ]
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "out" / "scbi-calibration"
    script = Path(__file__).resolve().parents[1] / "tools" / "scbi_calibrate.py"
    result = subprocess.run(
        [sys.executable, str(script), str(manifest), "--output", str(output)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    payload = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    csv_text = output.with_suffix(".csv").read_text(encoding="utf-8")
    assert payload["tracks"][0]["scbi_0_2"] > 50.0
    assert payload["tracks"][0]["rms_20_40"] is not None
    assert payload["tracks"][1]["error"] == "file not found"
    assert payload["tracks"][1].get("scbi_0_2") is None
    assert "Housewife" in csv_text
    assert "scbi_0_1" in csv_text and "scbi_0_2" in csv_text
    assert "not a ranking" in payload["note"].lower() or "Not a ranking" in payload["note"]


def _mix(*parts: tuple[float, float], seconds: float = 8.0) -> np.ndarray:
    total = np.zeros(int(48000 * seconds))
    for frequency, amplitude in parts:
        total += sine(frequency, seconds, amplitude)
    return total


def _mono(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return signal, signal.copy()


def _wide_highs(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    noise = np.sin(2.0 * np.pi * 8000.0 * np.arange(signal.shape[0]) / 48000.0)
    return signal + 0.15 * noise, signal - 0.15 * noise


def _analyze(left: np.ndarray, right: np.ndarray) -> dict:
    analyzer = StreamingAnalyzer(
        AnalysisConfig(fft_size=2048, lufs=False, true_peak=False, include_timeline=False),
        48000,
        2,
    )
    analyzer.process(left, right)
    return analyzer.build_report({"kind": "synthetic", "decoder": "buffer", "path": None, "sha256": None})


def _slice(low: float, high: float, energy: float) -> dict:
    return {
        "low_hz": low,
        "high_hz": high,
        "stereo_energy": energy,
        "stereo_rms_dbfs": 10.0 * np.log10(energy),
        "stereo_peak_dbfs": -6.0,
        "relative_band_level_db": -12.0,
        "left_energy": energy,
        "right_energy": energy,
        "mid_energy": energy,
        "side_energy": 0.0,
        "mid_percent": 100.0,
        "side_percent": 0.0,
        "correlation": 1.0,
        "mono_energy_delta_db": 0.0,
        "crest_factor_db": 3.0,
    }


def _spatial_band(low: float, high: float, relative: float = -12.0) -> dict:
    return {
        "low_hz": low,
        "high_hz": high,
        "relative_band_level_db": relative,
        "mid_percent": 100.0,
        "left_energy": 1.0,
        "right_energy": 1.0,
        "correlation": 1.0,
    }


def _panel(*, low_frequency) -> dict:
    return {
        "header": "fixture",
        "elapsed": 1.0,
        "status": "LIVE",
        "mid_percent": 90.0,
        "side_percent": 10.0,
        "side_mid_db": -9.0,
        "correlation_instant": 0.9,
        "correlation_rolling": 0.9,
        "stereo_rms_dbfs": -14.0,
        "left_rms_dbfs": -14.8,
        "right_rms_dbfs": -15.1,
        "mid_rms_dbfs": -16.4,
        "side_rms_dbfs": -28.7,
        "stereo_peak_dbfs": -3.2,
        "crest_factor_db": 12.4,
        "clip_count": 0,
        "bands": [],
        "experimental": {"value": 88.99},
        "scbi": 72.4,
        "low_frequency": low_frequency,
        "flags": [],
        "overruns": 0,
        "logging": False,
    }
