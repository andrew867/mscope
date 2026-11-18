import json
import math
import shutil
import subprocess
import threading

import numpy as np
import pytest

from mscope.analysis.aggregate import rankings, statistics
from mscope.analysis.compare import compare_reports
from mscope.analysis.engine import StreamingAnalyzer
from mscope.analysis.file import analyze_file
from mscope.models.config import AnalysisConfig
from mscope.models.metrics import experimental_index
from mscope.reports.json_writer import dumps, write_json
from tests.signals import antiphase_bass, mono_bass, wide_highs


def _config(**changes) -> AnalysisConfig:
    base = dict(fft_size=2048, lufs=True, true_peak=False, include_timeline=True, timeline_seconds=0.5)
    base.update(changes)
    return AnalysisConfig(**base)


def test_file_modes_match_the_signal_model(tmp_path):
    mono_path = tmp_path / "mono.wav"
    anti_path = tmp_path / "anti.wav"
    wide_path = tmp_path / "wide.wav"
    mono_bass(mono_path)
    antiphase_bass(anti_path)
    wide_highs(wide_path)
    config = _config()

    mono = analyze_file(mono_path, config)
    anti = analyze_file(anti_path, config)
    wide = analyze_file(wide_path, config)

    assert mono["analysis"]["mid_percent"] == pytest.approx(100.0, abs=0.05)
    assert mono["analysis"]["correlation"] == pytest.approx(1.0, abs=1e-6)
    assert mono["analysis"]["mono_retention_percent"] == pytest.approx(mono["analysis"]["mid_percent"])
    assert mono["analysis"]["energy"]["identity_ok"] is True
    assert mono["source"]["decoder"] == "soundfile"
    assert mono["source"]["sha256"]
    assert mono["source"]["analyzed_sample_count"] == 96000
    assert _flag(mono, "BASS STRONGLY CENTERED")
    bass = _bass(mono, 120)
    assert bass["mid_percent"] == pytest.approx(100.0, abs=0.5)
    from mscope.ui.live import display_from_report, render_text

    panel = render_text(display_from_report(mono, header="mono.wav"))
    assert "MID" in panel
    assert "MTI" in panel
    assert "Mono retention is the Mid energy fraction" not in panel
    assert "musical core survives mono" not in panel
    assert "−∞" in panel
    wide_panel = render_text(display_from_report(wide, header="wide.wav"))
    assert "MTI" in wide_panel
    assert "NOT A STANDARDIZED" not in wide_panel

    assert anti["analysis"]["side_percent"] == pytest.approx(100.0, abs=0.05)
    assert anti["analysis"]["correlation"] == pytest.approx(-1.0, abs=1e-6)
    assert anti["analysis"]["side_mid_db"] is None
    assert _flag(anti, "STRONG ANTI-PHASE CONTENT")
    assert _flag(anti, "LOW-FREQUENCY SIDE ENERGY")
    assert _flag(anti, "FREQUENT NEGATIVE CORRELATION")
    side_share = {item["name"]: item["percent_of_side"] or 0.0 for item in anti["side_distribution"]["items"]}
    low_side = side_share["sub"] + side_share["bass"] + side_share["low_mid"]
    assert side_share["bass"] == max(side_share.values())
    assert low_side > 95.0

    assert wide["analysis"]["mid_percent"] > 85.0
    assert _flag(wide, "BASS STRONGLY CENTERED")
    assert _flag(wide, "MUSICAL CORE SURVIVES MONO")
    assert _flag(wide, "HIGH HF MONO LOSS")
    assert _flag(wide, "SUBSTANTIAL STEREO INFORMATION ABOVE 6 KHZ")
    core = next(item for item in wide["core_stability"] if item["name"] == "core")
    assert core["label"] == "Core-band retention"
    assert "vocal" not in core["label"].lower()
    assert wide["experimental_mono_translation_index"]["notice"] == "EXPERIMENTAL — NOT A STANDARDIZED AUDIO METRIC"
    assert wide["experimental_mono_translation_index"]["weights_frozen"] is False
    assert wide["dynamics"]["lufs"]["integrated_lufs"] is not None
    assert wide["dynamics"]["note"].lower().find("not") >= 0
    assert wide["timeline"]
    assert {"timestamp", "mid_percent", "side_percent", "sm_db", "correlation", "rms_dbfs", "peak_dbfs", "bands"} <= set(
        wide["timeline"][0]
    )
    encoded = dumps(anti)
    assert "NaN" not in encoded and "Infinity" not in encoded
    json.loads(encoded)


def test_repeat_analysis_is_numerically_equivalent(tmp_path):
    path = tmp_path / "tone.wav"
    wide_highs(path, seconds=1.0)
    config = _config(include_timeline=False, lufs=False)
    first = analyze_file(path, config)
    second = analyze_file(path, config)
    assert first["configuration_hash"] == second["configuration_hash"]
    assert first["source"]["sha256"] == second["source"]["sha256"]
    assert first["source"]["audio_fingerprint"]["value"] == second["source"]["audio_fingerprint"]["value"]
    assert first["source"]["sample_accounting"]["dropped_frames"] == 0
    assert first["source"]["sample_accounting"]["decoded_frames"] == first["source"]["analyzed_sample_count"]
    assert first["analysis"] == second["analysis"]
    assert first["bands"] == second["bands"]
    assert first["phase"]["correlation"] == second["phase"]["correlation"]


def test_silence_clip_dc_and_level_are_not_normalized(tmp_path):
    sample_rate = 48000
    count = sample_rate
    left = np.zeros(count)
    right = np.zeros(count)
    left[:10] = 1.0
    right[:10] = 1.0
    left[10:] = 0.01
    right[10:] = 0.01
    # A quiet constant is not normalized up to full scale, and it has DC.
    from tests.signals import write_stereo

    path = tmp_path / "offset.wav"
    write_stereo(path, left, right, sample_rate)
    report = analyze_file(path, _config(lufs=False, include_timeline=False))
    assert report["analysis"]["left_rms_dbfs"] < -20.0
    assert report["analysis"]["clip_count"] == 10
    assert _flag(report, "CLIPPING")
    assert _flag(report, "DC OFFSET")
    assert report["analysis"]["dc_offset"]["left"] == pytest.approx(0.01, abs=1e-3)


def test_summary_rankings_and_compare(tmp_path):
    mono_path = tmp_path / "mono.wav"
    anti_path = tmp_path / "anti.wav"
    mono_bass(mono_path, seconds=1.0)
    antiphase_bass(anti_path, seconds=1.0)
    config = _config(lufs=False, include_timeline=False)
    mono = analyze_file(mono_path, config)
    anti = analyze_file(anti_path, config)
    from mscope.analysis.aggregate import slim_report

    rows = [slim_report(mono), slim_report(anti)]
    stats = statistics(rows)
    assert stats["mid_percent"]["minimum"] == pytest.approx(0.0, abs=0.05)
    assert stats["mid_percent"]["maximum"] == pytest.approx(100.0, abs=0.05)
    assert stats["mid_percent"]["count"] == 2
    ranked = rankings(rows)
    assert ranked["highest_mid_percent"][0]["filename"] == "mono.wav"
    assert ranked["highest_side_percent"][0]["filename"] == "anti.wav"
    assert ranked["lowest_correlation"][0]["filename"] == "anti.wav"
    assert ranked["highest_negative_correlation_duration"][0]["filename"] == "anti.wav"
    assert ranked["highest_negative_correlation_duration"][0]["value"] > 0
    diff = compare_reports(mono, anti)
    mid = next(row for row in diff["rows"] if row["metric"] == "mid_percent")
    assert mid["delta"] == pytest.approx(-100.0, abs=0.1)
    write_json(tmp_path / "mono.json", mono)
    loaded = json.loads((tmp_path / "mono.json").read_text())
    assert loaded["schema_version"] == "1.0"
    assert loaded["analysis"]["mid_percent"] == pytest.approx(100.0, abs=0.05)


def test_realtime_pipeline_reads_the_ring_not_the_callback():
    from mscope.analysis.realtime import run_realtime

    sample_rate = 48000
    tone = np.sin(2.0 * np.pi * 100.0 * np.arange(sample_rate) / sample_rate).astype(np.float32)
    audio = np.column_stack((tone, tone))

    class BufferSource:
        def __init__(self):
            self.sample_rate = sample_rate
            self.channels = 2
            self.description = "buffer · 48000 Hz"
            self.host_api = "test"
            self.kind = "live"
            self.device_index = None
            self._stop = threading.Event()
            self._thread = None

        def probe(self):
            return None

        def start(self, ring):
            def run():
                cursor = 0
                while cursor < len(audio) and not self._stop.is_set():
                    ring.write(audio[cursor : cursor + 1024])
                    cursor += 1024

            self._thread = threading.Thread(target=run)
            self._thread.start()

        def stop(self):
            self._stop.set()
            if self._thread is not None:
                self._thread.join()

    report = run_realtime(
        BufferSource(),
        _config(include_timeline=False, lufs=False, experimental_index=False),
        duration=1.0,
        plain=True,
        refresh_hz=8,
    )
    assert report["source"]["decoder"] == "capture"
    assert report["source"]["analyzed_sample_count"] == sample_rate
    assert report["analysis"]["mid_percent"] == pytest.approx(100.0, abs=0.2)
    assert report["analysis"]["correlation"] == pytest.approx(1.0, abs=1e-5)


def test_aac_uses_the_ffmpeg_fallback(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    wav = tmp_path / "tone.wav"
    mono_bass(wav, seconds=1.0)
    m4a = tmp_path / "tone.m4a"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(wav), "-c:a", "aac", str(m4a)],
        check=True,
    )
    report = analyze_file(m4a, _config(lufs=False, include_timeline=False))
    assert report["source"]["decoder"] == "ffmpeg"
    assert report["source"]["sample_rate"] == 48000
    assert report["analysis"]["mid_percent"] > 95
    assert "NaN" not in dumps(report)


def test_direct_engine_matches_blocks():
    sample_rate = 48000
    tone = np.sin(2.0 * np.pi * 440.0 * np.arange(sample_rate) / sample_rate)
    config = _config(include_timeline=False, lufs=False)
    whole = StreamingAnalyzer(config, sample_rate, 2)
    whole.process(tone, tone * 0.5)
    report = whole.build_report({"kind": "file", "path": "memory", "sha256": None, "decoder": "memory"})
    assert report["analysis"]["energy"]["identity_ok"] is True
    assert report["analysis"]["balance_db"] > 0


def test_experimental_index_is_labeled_and_bounded():
    index = experimental_index(99.0, 90.0, 80.0, 0.0, 1.0)
    assert index["experimental"] is True
    assert "NOT A STANDARDIZED" in index["notice"]
    assert 0.0 <= index["value"] <= 100.0
    empty = experimental_index(None, None, None, None, None)
    assert empty["value"] is None


def _flag(report: dict, code: str) -> bool:
    return any(item["code"] == code for item in report["flags"])


def _bass(report: dict, cutoff: float) -> dict:
    for item in report["bass_coherence"]:
        if abs(item["high_hz"] - cutoff) < 1e-6:
            return item
    raise AssertionError(cutoff)
