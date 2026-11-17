"""Chromaprint links recordings. It does not decide the population count."""

import numpy as np

from mscope.analysis.file import analyze_file
from mscope.analysis.recordings import MINIMUM_ITEMS, acoustid_similarity, recording_links
from mscope.dsp.chromaprint_stream import chromaprint_status
from mscope.models.config import AnalysisConfig
from mscope.reports.summary import build_summary
from tests.signals import timebase, write_stereo


def _raw(value: int, count: int = 48) -> list[int]:
    return [value] * count


def _row(path: str, exact: str, raw: list[int], mid: float, rms: float, duration: float, text: str) -> dict:
    return {
        "ok": True,
        "relative_path": path,
        "path": path,
        "filename": path.split("/")[-1],
        "audio_fingerprint": exact,
        "duration_seconds": duration,
        "mid_percent": mid,
        "correlation": 0.98,
        "bass_250_mid_percent": mid,
        "core_retention_percent": mid,
        "stereo_rms_dbfs": rms,
        "recording_fingerprint": text,
        "recording_fingerprint_raw": raw,
    }


def test_acoustid_similarity_is_one_for_the_same_fingerprint_and_low_for_noise():
    raw = np.arange(80, dtype=np.uint32)
    assert acoustid_similarity(raw, raw) == 1.0
    assert acoustid_similarity(raw, np.bitwise_xor(raw, np.uint32(0xFFFFFFFF))) < 0.2
    assert len(raw) >= MINIMUM_ITEMS


def test_high_bit_errors_still_count_as_the_same_recording():
    base = (np.arange(48, dtype=np.uint32) * np.uint32(104729) + np.uint32(17)).tolist()
    flipped = [value ^ 0x80000000 for value in base]
    rows = [
        _row("album/song.wav", "exact-a", base, mid=90.0, rms=-14.0, duration=200.0, text="fp-a"),
        _row("encode/song.wav", "exact-b", flipped, mid=90.2, rms=-14.1, duration=200.2, text="fp-b"),
    ]
    linked = recording_links(rows)
    assert linked["counts"]["alternate_encodes"] == 1
    assert linked["roles"]["exact-b"]["role"] == "probable_same_recording"
    assert linked["alternate_encodes"][0]["reference"] == "album/song.wav"


def test_chromaprint_match_keeps_a_wider_master_in_the_population():
    shared = _raw(0x12345678)
    rows = [
        _row("album/song.wav", "exact-a", shared, mid=96.0, rms=-14.0, duration=200.0, text="fp-a"),
        _row("encode/song.wav", "exact-b", shared, mid=96.2, rms=-14.2, duration=200.4, text="fp-b"),
        _row("remaster/song.wav", "exact-c", shared, mid=71.0, rms=-9.0, duration=201.0, text="fp-c"),
        _row("edit/song.wav", "exact-d", shared, mid=96.0, rms=-14.0, duration=160.0, text="fp-d"),
        _row("other/song.wav", "exact-e", _raw(0xFFFFFFFF), mid=40.0, rms=-18.0, duration=200.0, text="fp-e"),
    ]
    linked = recording_links(rows)
    counts = linked["counts"]
    assert counts["exact_unique_audio"] == 5
    assert counts["alternate_encodes"] == 1
    assert counts["master_variants"] == 2
    assert counts["recording_groups"] == 4
    assert linked["alternate_encodes"][0]["relative_path"] == "encode/song.wav"
    assert linked["alternate_encodes"][0]["reference"] == "album/song.wav"
    reasons = {item["relative_path"]: item["reasons"] for item in linked["master_variants"]}
    assert any(reason.startswith("mid_percent") for reason in reasons["remaster/song.wav"])
    assert any(reason.startswith("duration") for reason in reasons["edit/song.wav"])
    assert "other/song.wav" not in reasons


def test_real_chromaprint_does_not_collapse_a_wider_mix_or_a_louder_master(tmp_path):
    status = chromaprint_status()
    assert status["available"], status["error"]
    sample_rate = 48000
    seconds = 6.5
    time = timebase(seconds, sample_rate)
    tone = (
        0.22 * np.sin(2.0 * np.pi * 110.0 * time)
        + 0.16 * np.sin(2.0 * np.pi * 220.0 * time)
        + 0.12 * np.sin(2.0 * np.pi * 330.0 * time)
        + 0.08 * np.sin(2.0 * np.pi * 440.0 * time)
    )
    root = tmp_path / "Audio"
    (root / "album").mkdir(parents=True)
    (root / "encode").mkdir()
    (root / "remaster").mkdir()
    write_stereo(root / "album" / "song.wav", tone, tone, sample_rate)
    rng = np.random.default_rng(1)
    dust = tone + 1.0e-4 * rng.standard_normal(tone.shape)
    write_stereo(root / "encode" / "song.wav", dust, dust, sample_rate)
    side = 0.45 * tone
    write_stereo(root / "remaster" / "song.wav", tone + side, tone - side, sample_rate)
    config = AnalysisConfig(fft_size=2048, lufs=False, include_timeline=False)
    reports = [
        analyze_file(path, config, relative_path=path.relative_to(root).as_posix())
        for path in (
            root / "album" / "song.wav",
            root / "encode" / "song.wav",
            root / "remaster" / "song.wav",
        )
    ]
    fingerprints = [report["source"]["audio_fingerprint"]["value"] for report in reports]
    assert len(set(fingerprints)) == 3
    assert reports[0]["source"]["recording_fingerprint"]["items"] >= MINIMUM_ITEMS
    rows = []
    for report, relative in zip(reports, ("album/song.wav", "encode/song.wav", "remaster/song.wav"), strict=True):
        from mscope.analysis.aggregate import slim_report

        row = slim_report(report)
        row["relative_path"] = relative
        row["ok"] = True
        rows.append(row)
    summary = build_summary({"results": rows, "root": str(root), "report_dir": str(root), "status_path": None}, config)
    counts = summary["counts"]
    assert counts["exact_unique_audio"] == 3
    assert counts["unique_audio"] == 3
    assert counts["alternate_encodes"] == 1
    assert counts["master_variants"] == 1
    assert summary["statistics"]["mid_percent"]["count"] == 3
    variant = summary["recordings"]["master_variants"][0]
    assert variant["relative_path"] == "remaster/song.wav"
    assert any(reason.startswith("mid_percent") for reason in variant["reasons"])
