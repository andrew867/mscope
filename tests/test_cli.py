import json
import subprocess
import sys
from pathlib import Path

import pytest

from mscope.decode.ffmpeg_backend import _ffmpeg_failed, _subprocess_kwargs
from tests.signals import antiphase_bass, mono_bass, wide_highs


ROOT = Path(__file__).resolve().parents[1]


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "mscope", *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def test_help_and_version_and_schema():
    help_text = run("--help")
    assert help_text.returncode == 0
    assert "Examples:" in help_text.stdout
    file_help = run("file", "--help")
    assert 'mscope file "song.flac"' in file_help.stdout
    missing = run("file")
    assert missing.returncode == 2
    assert 'mscope file "song.flac"' in missing.stderr

    version = run("version", "--json")
    payload = json.loads(version.stdout)
    assert payload["version"] == "0.1.0"
    assert payload["schema_version"] == "1.0"
    assert payload["build"]["version"] == "0.1.0"
    assert set(payload["build"]) == {"version", "git_commit", "dirty"}
    plain = run("version")
    assert "mscope 0.1.0" in plain.stdout
    assert "schema 1.0" in plain.stdout
    if payload["build"]["git_commit"] and payload["build"]["dirty"] is True:
        assert f"build {payload['build']['git_commit']} dirty" in plain.stdout
    elif payload["build"]["git_commit"]:
        assert f"build {payload['build']['git_commit']}" in plain.stdout
    else:
        assert "build unknown" in plain.stdout
    from mscope.dsp.chromaprint_stream import chromaprint_status

    chromaprint = chromaprint_status()
    library_version = chromaprint.get("library_version")
    if chromaprint["available"] and library_version:
        assert payload["chromaprint"] == library_version
        assert f"chromaprint {library_version}" in plain.stdout
    else:
        assert "chromaprint" not in payload
        assert "chromaprint " not in plain.stdout
    schema = json.loads(run("schema", "--kind", "report").stdout)
    assert schema["title"] == "MScope analysis report"


def test_file_batch_compare_and_resume(tmp_path):
    music = tmp_path / "music"
    music.mkdir()
    mono_bass(music / "mono.wav", seconds=1.0)
    antiphase_bass(music / "anti.wav", seconds=1.0)
    wide_highs(music / "wide.wav", seconds=1.0)
    (music / "notes.txt").write_text("not audio", encoding="utf-8")
    (music / "broken.wav").write_bytes(b"not a wav")

    single = run(
        "file",
        str(music / "wide.wav"),
        "--json",
        str(tmp_path / "wide.json"),
        "--plain",
        "--fft-size",
        "2048",
        "--no-lufs",
    )
    assert single.returncode == 0, single.stderr
    assert "mid_percent:" in single.stdout
    assert "NOT A STANDARDIZED AUDIO METRIC" in single.stdout
    report = json.loads((tmp_path / "wide.json").read_text())
    assert report["schema_version"] == "1.0"
    assert report["metadata"]["title"] is None
    assert report["summary"]["mid_percent"] == report["analysis"]["mid_percent"]
    assert report["timeline"]
    assert report["summary"]["timeline_windows"] == len(report["timeline"])
    assert "NaN" not in (tmp_path / "wide.json").read_text()

    missing = run("file", str(tmp_path / "missing.flac"))
    assert missing.returncode == 2

    dry = run("file", str(music / "mono.wav"), "--dry-run")
    assert dry.returncode == 0
    assert "decoder: soundfile" in dry.stdout
    assert "dry_run: true" in dry.stdout

    report_dir = tmp_path / "reports"
    batch = run(
        "batch",
        str(music),
        "--workers",
        "2",
        "--report-dir",
        str(report_dir),
        "--summary",
        str(tmp_path / "mscope-summary.json"),
        "--fft-size",
        "2048",
        "--no-lufs",
        "--quiet",
    )
    assert batch.returncode == 1, batch.stderr
    assert "failed_files: 1" in batch.stdout
    assert "successful_files: 3" in batch.stdout
    summary = json.loads((tmp_path / "mscope-summary.json").read_text())
    assert summary["counts"]["total_files"] == 4
    assert summary["rankings"]["highest_mid_percent"][0]["filename"]
    assert "title" in summary["rankings"]["highest_mid_percent"][0]
    assert "artist" in summary["files"][0]
    assert summary["rankings"]["largest_hf_mono_loss"][0]["filename"]
    assert summary["failures"][0]["filename"] == "broken.wav"

    mono_report = next(report_dir.glob("mono.wav.mscope.json"))
    first_stamp = json.loads(mono_report.read_text())["analyzed_at"]
    resumed = run(
        "batch",
        str(music),
        "--workers",
        "2",
        "--report-dir",
        str(report_dir),
        "--summary",
        str(tmp_path / "mscope-summary.json"),
        "--fft-size",
        "2048",
        "--no-lufs",
        "--resume",
        "--quiet",
    )
    assert resumed.returncode == 1
    assert json.loads(mono_report.read_text())["analyzed_at"] == first_stamp

    anti_report = next(report_dir.glob("anti.wav.mscope.json"))
    compared = run("compare", str(mono_report), str(anti_report), "--plain")
    assert compared.returncode == 0, compared.stderr
    assert "mid_percent" in compared.stdout

    empty = run("batch", str(tmp_path), "--include", "*.flac")
    assert empty.returncode == 3


def test_loopback_is_refused_off_windows_and_devices_do_not_crash():
    if sys.platform == "win32":
        pytest.skip("loopback is expected to run on Windows")
    refused = run("loopback", "--duration", "1", "--plain")
    assert refused.returncode != 0
    assert "WASAPI" in refused.stderr
    devices = run("devices", "--json")
    assert devices.returncode in (0, 1)
    assert "Traceback" not in devices.stderr
    payload = json.loads(devices.stdout)
    assert "devices" in payload
    assert "default_input" in payload


def test_ffmpeg_shutdown_ignores_the_windows_kill_code():
    assert _ffmpeg_failed(0, killed=False) is False
    assert _ffmpeg_failed(-9, killed=False) is False
    assert _ffmpeg_failed(1, killed=False) is True
    assert _ffmpeg_failed(1, killed=True) is False
    if sys.platform == "win32":
        assert "creationflags" in _subprocess_kwargs()
    else:
        assert _subprocess_kwargs() == {}
