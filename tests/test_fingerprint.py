"""Decoded-audio fingerprints and the offline sample-accounting invariant."""

import numpy as np
import pytest
import soundfile as sf
from mutagen.flac import FLAC

from mscope.analysis.batch import run_batch
from mscope.analysis.file import analyze_file
from mscope.decode.base import DecodeError
from mscope.decode.ffmpeg_backend import iter_f32le_blocks
from mscope.dsp.fingerprint import PcmFingerprint
from mscope.dsp.matrix import as_stereo
from mscope.models.config import AnalysisConfig
from mscope.reports.summary import build_summary
from tests.signals import mono_bass, sine, write_stereo


def _config() -> AnalysisConfig:
    return AnalysisConfig(fft_size=2048, lufs=False, include_timeline=False)


def test_fingerprint_is_streaming_and_keeps_remasters_apart():
    samples = np.linspace(-0.5, 0.5, 100, dtype=np.float64)
    whole = PcmFingerprint(48000)
    whole.update(samples, samples)
    parts = PcmFingerprint(48000)
    parts.update(samples[:40], samples[:40])
    parts.update(samples[40:], samples[40:])
    assert parts.value() == whole.value()

    quieter = samples * 0.5
    changed = PcmFingerprint(48000)
    changed.update(quieter, quieter)
    assert changed.value() != whole.value()

    other_rate = PcmFingerprint(44100)
    other_rate.update(samples, samples)
    assert other_rate.value() != whole.value()

    mono = as_stereo(samples[:, None])
    stereo = as_stereo(np.column_stack((samples, samples)))
    folded = PcmFingerprint(48000)
    folded.update(mono[0], mono[1])
    explicit = PcmFingerprint(48000)
    explicit.update(stereo[0], stereo[1])
    assert folded.value() == explicit.value()


def test_split_ffmpeg_reads_do_not_drop_samples():
    frames = np.arange(6, dtype=np.float32).reshape(3, 2)
    raw = frames.astype("<f4").tobytes()
    parts = [raw[:5], raw[5:7], raw[7:]]

    def read(_count):
        if not parts:
            return b""
        return parts.pop(0)

    decoded = np.vstack(list(iter_f32le_blocks(read, 2, frames_per_read=1)))
    assert decoded.shape == (3, 2)
    assert np.allclose(decoded, frames.astype(np.float64))

    leftover = {"pending": True}

    def short(_count):
        # One short read, then end of stream. A reader that never returns
        # empty bytes is still producing audio, not a trailing partial frame.
        if leftover["pending"]:
            leftover["pending"] = False
            return b"\x00\x01\x02"
        return b""

    with pytest.raises(DecodeError, match="inside a frame"):
        list(iter_f32le_blocks(short, 2))


def test_same_master_with_different_tags_is_one_fingerprint(tmp_path):
    album = tmp_path / "album.flac"
    compilation = tmp_path / "compilation.flac"
    tone = sine(440.0, 0.4, 0.25)
    sf.write(album, np.column_stack((tone, tone)), 48000, format="FLAC", subtype="PCM_16")
    compilation.write_bytes(album.read_bytes())
    tagged = FLAC(compilation)
    tagged["album"] = "Now That's What I Call Music!"
    tagged["title"] = "Same Master"
    tagged.save()
    config = _config()
    first = analyze_file(album, config)
    second = analyze_file(compilation, config)
    assert first["source"]["sha256"] != second["source"]["sha256"]
    assert first["source"]["audio_fingerprint"]["value"] == second["source"]["audio_fingerprint"]["value"]
    assert first["source"]["sample_accounting"]["mode"] == "synchronous"
    assert first["source"]["sample_accounting"]["dropped_frames"] == 0
    assert first["source"]["analyzed_sample_count"] == int(round(0.4 * 48000))

    remaster = tmp_path / "remaster.flac"
    sf.write(remaster, np.column_stack((tone * 0.5, tone * 0.5)), 48000, format="FLAC", subtype="PCM_16")
    third = analyze_file(remaster, config)
    assert third["source"]["audio_fingerprint"]["value"] != first["source"]["audio_fingerprint"]["value"]


def test_population_counts_a_compilation_copy_once(tmp_path):
    root = tmp_path / "Audio"
    album = root / "album"
    compilation = root / "compilation"
    album.mkdir(parents=True)
    compilation.mkdir()
    mono_bass(album / "song.wav", seconds=0.25)
    (compilation / "song.wav").write_bytes((album / "song.wav").read_bytes())
    tone = sine(440.0, 0.25, 0.3)
    write_stereo(album / "other.wav", tone, tone * 0.25)
    config = _config()
    batch = run_batch(root, config, workers=1)
    summary = build_summary(batch, config)
    counts = summary["counts"]
    assert counts["physical_files"] == 3
    assert counts["successfully_read"] == 3
    assert counts["unique_audio"] == 2
    assert counts["exact_duplicates"] == 1
    assert summary["statistics"]["mid_percent"]["count"] == 2
    assert len(summary["files"]) == 3
    group = summary["duplicates"]["groups"][0]
    assert group["count"] == 2
    assert {copy["relative_path"] for copy in group["copies"]} == {"album/song.wav", "compilation/song.wav"}
    ranked = [item["relative_path"] for item in summary["rankings"]["highest_mid_percent"]]
    assert ranked.count("album/song.wav") + ranked.count("compilation/song.wav") == 1
    duplicate = next(row for row in summary["files"] if row["relative_path"] == "compilation/song.wav")
    assert duplicate["duplicate"] is True
    assert duplicate["duplicate_of"] == "album/song.wav"


def test_formula_version_is_part_of_the_resume_hash(monkeypatch):
    original = _config().hash()
    monkeypatch.setattr("mscope.models.config.EXPERIMENTAL_FORMULA_VERSION", "9.9.9")
    assert _config().hash() != original
