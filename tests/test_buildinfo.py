"""Git provenance is recorded and stays out of resume."""

import json
import subprocess

from mscope.analysis.batch import run_batch, status_path_for
from mscope.analysis.engine import StreamingAnalyzer
from mscope.buildinfo import build_info
from mscope.models.config import AnalysisConfig
from mscope.reports.live_log import LiveLog
from mscope.reports.schema import REPORT_SCHEMA, SUMMARY_SCHEMA
from mscope.reports.summary import build_summary
from mscope.ui.formatting import plain_report
from tests.signals import mono_bass, sine


def test_build_info_matches_git_and_survives_a_missing_repo(monkeypatch):
    info = build_info()
    assert info["version"] == "0.1.0"
    assert set(info) == {"version", "git_commit", "dirty"}
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=normal"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert info["git_commit"] == commit
    assert info["dirty"] is bool(status.strip())

    import mscope.buildinfo as buildinfo

    buildinfo._git_state.cache_clear()
    monkeypatch.setattr(buildinfo, "_repo_root", lambda: None)
    try:
        assert build_info() == {"version": "0.1.0", "git_commit": None, "dirty": None}
    finally:
        buildinfo._git_state.cache_clear()


def test_configuration_hash_ignores_the_build_id(monkeypatch):
    config = AnalysisConfig()
    expected = config.hash()
    assert set(config.identity_dict()) == {
        "analyzer_version",
        "schema_version",
        "formula_version",
        "fingerprint_algorithm",
    }
    assert "build" not in REPORT_SCHEMA["required"]
    assert "build" not in SUMMARY_SCHEMA["required"]
    monkeypatch.setattr(
        "mscope.analysis.engine.build_info",
        lambda: {"version": "0.1.0", "git_commit": "abc1234", "dirty": True},
    )
    assert config.hash() == expected
    assert "git_commit" not in json.dumps(config.to_dict())
    tone = sine(1000.0, 0.2, 0.2)
    analyzer = StreamingAnalyzer(
        AnalysisConfig(fft_size=2048, lufs=False, true_peak=False, include_timeline=False),
        48000,
        2,
    )
    analyzer.process(tone, tone.copy())
    report = analyzer.build_report({"decoder": "test", "kind": "test", "path": "tone.wav", "filename": "tone.wav"})
    assert report["analyzer"] == {"name": "mscope", "version": "0.1.0"}
    assert report["build"] == {"version": "0.1.0", "git_commit": "abc1234", "dirty": True}
    assert report["configuration_hash"] == analyzer.config.hash()
    assert "build: abc1234 dirty" in plain_report(report)


def test_a_different_commit_still_resumes(tmp_path):
    root = tmp_path / "Audio"
    root.mkdir()
    mono_bass(root / "song.wav", seconds=0.2)
    config = AnalysisConfig(fft_size=2048, lufs=False, include_timeline=False)
    first = run_batch(root, config, workers=1, recursive=False)
    assert first["results"][0]["skipped"] is False
    report_path = root / "mscope" / "song.wav.mscope.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["build"]["version"] == "0.1.0"
    assert report["build"]["git_commit"] == build_info()["git_commit"]
    assert report["configuration_hash"] == config.hash()
    stamp = report["analyzed_at"]
    report["build"] = {"version": "0.1.0", "git_commit": "deadbeef", "dirty": True}
    report_path.write_text(json.dumps(report), encoding="utf-8")

    journal = status_path_for(root).with_name("mscope.status.jsonl")
    rewritten = []
    for line in journal.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        item["build"] = {"version": "9.9.9", "git_commit": "cafebabe", "dirty": True}
        rewritten.append(json.dumps(item))
    journal.write_text("\n".join(rewritten) + "\n", encoding="utf-8")

    second = run_batch(root, config, workers=1, recursive=False)
    assert second["results"][0]["skipped"] is True
    kept = json.loads(report_path.read_text(encoding="utf-8"))
    assert kept["analyzed_at"] == stamp
    assert kept["build"]["git_commit"] == "deadbeef"
    summary = build_summary(second, config)
    assert summary["configuration_hash"] == config.hash()
    assert summary["build"]["git_commit"] == build_info()["git_commit"]
    assert summary["files"][0]["build"]["git_commit"] == "deadbeef"


def test_session_records_build_once(tmp_path):
    log = LiveLog(
        tmp_path,
        label="provenance",
        source={"kind": "test", "device": "buffer", "sample_rate": 48000, "sample_format": "float32", "channels": 2},
        config={"fft_size": 2048},
        bands=[],
        interval_seconds=1.0,
    )
    log.open()
    log.offer({"type": "metrics", "scbi": {"version": "0.1.0", "score": 1.0}})
    log.close("complete", audio_overruns=0)
    session = json.loads((log.directory / "session.json").read_text(encoding="utf-8"))
    assert session["build"]["version"] == "0.1.0"
    assert session["build"]["git_commit"] == build_info()["git_commit"]
    assert "git_commit" not in session["config"]
    line = json.loads(log.metrics_path.read_text(encoding="utf-8"))
    assert "build" not in line
