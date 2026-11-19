"""Resume and backfill use the stored record, not the mere existence of a file."""

from __future__ import annotations

import json

import pytest

from mscope.analysis.batch import run_batch
from mscope.analysis.completeness import DEPENDENCIES, decide
from mscope.analysis.file import analyze_file
from mscope.models.config import AnalysisConfig
from tests.signals import mono_bass, wide_highs
from tests.test_cli import run


def _config() -> AnalysisConfig:
    return AnalysisConfig(fft_size=2048, lufs=False, include_timeline=False, experimental_index=False)


def test_dependency_graph_keeps_pahf_behind_the_fold():
    assert DEPENDENCIES["pahf"] == ("mono_fold",)
    assert DEPENDENCIES["mono_fold"] == ("spectral",)
    assert "pahf" not in DEPENDENCIES["loudness"]


def test_stored_fold_inputs_derive_pahf_without_decoding(tmp_path, monkeypatch):
    root = tmp_path / "Audio"
    root.mkdir()
    wide_highs(root / "song.wav", seconds=0.4)
    config = _config()
    first = run_batch(root, config, workers=1, recursive=False)
    assert first["results"][0]["action"] == "NEW"
    report_path = root / "mscope" / "song.wav.mscope.json"
    original = json.loads(report_path.read_text(encoding="utf-8"))
    slope = original["mono_fold"]["mono_fold_slope_db_per_oct"]
    expected = original["mono_fold"]["pahf"]
    for key in ("pahf", "pahf_version", "pahf_definition", "pahf_origin"):
        original["mono_fold"].pop(key, None)
    original.pop("analysis_components", None)
    original.pop("metric_versions", None)
    report_path.write_text(json.dumps(original), encoding="utf-8")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("source audio was decoded")

    monkeypatch.setattr("mscope.analysis.batch.analyze_file", forbidden)
    second = run_batch(root, config, workers=1, recursive=False)
    assert second["results"][0]["action"] == "BACKFILL"
    assert second["results"][0]["pahf"] == pytest.approx(expected, rel=1e-9, abs=1e-9)
    restored = json.loads(report_path.read_text(encoding="utf-8"))
    assert restored["mono_fold"]["pahf"] == pytest.approx(expected, rel=1e-9, abs=1e-9)
    assert restored["mono_fold"]["pahf_origin"] == "derived"
    assert restored["mono_fold"]["pahf_version"] == "1"
    assert restored["mono_fold"]["mono_fold_slope_db_per_oct"] == slope
    assert restored["analyzed_at"] == original["analyzed_at"]
    assert restored["analysis_components"]["pahf"] == "complete"
    assert restored["metric_versions"]["pahf"] == "1"
    assert not report_path.with_name(report_path.name + ".tmp").exists()


def test_missing_fold_inputs_rerun_the_spectral_pass(tmp_path, monkeypatch):
    root = tmp_path / "Audio"
    root.mkdir()
    mono_bass(root / "song.wav", seconds=0.4)
    config = _config()
    run_batch(root, config, workers=1, recursive=False)
    report_path = root / "mscope" / "song.wav.mscope.json"
    original = json.loads(report_path.read_text(encoding="utf-8"))
    original["bands"]["items"] = [
        {"name": "mid", "low_hz": 500.0, "high_hz": 2000.0, "mono_energy_delta_db": -1.0},
        {"name": "presence", "low_hz": 2000.0, "high_hz": 6000.0, "mono_energy_delta_db": -2.0},
        {"name": "brilliance", "low_hz": 6000.0, "high_hz": 12000.0, "mono_energy_delta_db": -12.0},
    ]
    original["mono_fold"] = {}
    report_path.write_text(json.dumps(original), encoding="utf-8")
    calls = {"n": 0}
    real = analyze_file

    def counted(path, config, relative_path=None):
        calls["n"] += 1
        return real(path, config, relative_path=relative_path)

    monkeypatch.setattr("mscope.analysis.batch.analyze_file", counted)
    second = run_batch(root, config, workers=1, recursive=False)
    assert calls["n"] == 1
    assert second["results"][0]["action"] == "BACKFILL"
    restored = json.loads(report_path.read_text(encoding="utf-8"))
    assert restored["mono_fold"]["pahf_origin"] == "recomputed"
    assert "pahf" in restored["mono_fold"]
    assert len(restored["bands"]["items"]) > 3


def test_a_current_record_is_skipped(tmp_path, monkeypatch):
    root = tmp_path / "Audio"
    root.mkdir()
    mono_bass(root / "song.wav", seconds=0.3)
    config = _config()
    run_batch(root, config, workers=1, recursive=False)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("complete record was processed again")

    monkeypatch.setattr("mscope.analysis.batch.analyze_file", forbidden)
    monkeypatch.setattr("mscope.analysis.batch.loudness_for_file", forbidden)
    second = run_batch(root, config, workers=1, recursive=False)
    assert second["results"][0]["action"] == "SKIP"
    assert second["results"][0]["skipped"] is True


def test_a_corrupt_record_is_repaired_and_a_failed_decode_keeps_the_old_bytes(tmp_path):
    root = tmp_path / "Audio"
    root.mkdir()
    audio = root / "song.wav"
    mono_bass(audio, seconds=0.3)
    config = _config()
    run_batch(root, config, workers=1, recursive=False)
    report_path = root / "mscope" / "song.wav.mscope.json"
    report_path.write_text("{", encoding="utf-8")
    repaired = run_batch(root, config, workers=1, recursive=False)
    assert repaired["results"][0]["action"] == "REPAIR"
    restored = json.loads(report_path.read_text(encoding="utf-8"))
    assert restored["mono_fold"]["pahf_version"] == "1"
    kept = report_path.read_bytes()
    audio.write_bytes(b"not audio")
    failed = run_batch(root, config, workers=1, recursive=False)
    assert failed["results"][0]["action"] == "FAIL"
    assert failed["results"][0]["ok"] is False
    assert report_path.read_bytes() == kept


def test_a_missing_source_is_reported_without_a_replacement(tmp_path):
    root = tmp_path / "Audio"
    root.mkdir()
    audio = root / "song.wav"
    mono_bass(audio, seconds=0.3)
    config = _config()
    run_batch(root, config, workers=1, recursive=False)
    report_path = root / "mscope" / "song.wav.mscope.json"
    kept = report_path.read_bytes()
    audio.unlink()
    decision = decide(audio, report_path, config, None)
    assert decision.action == "FAIL"
    assert "kept" in decision.reason
    assert report_path.read_bytes() == kept


def test_dry_run_prints_the_plan_and_writes_nothing(tmp_path):
    root = tmp_path / "Audio"
    root.mkdir()
    mono_bass(root / "song.wav", seconds=0.3)
    flags = ["--workers", "1", "--fft-size", "2048", "--no-lufs", "--no-timeline", "--no-experimental"]
    assert run("batch", str(root), *flags).returncode == 0
    report_path = root / "mscope" / "song.wav.mscope.json"
    status_path = root / "mscope.status.json"
    original = json.loads(report_path.read_text(encoding="utf-8"))
    original["mono_fold"].pop("pahf")
    report_path.write_text(json.dumps(original), encoding="utf-8")
    before_report = report_path.read_bytes()
    before_status = status_path.read_bytes()
    proc = run("batch", str(root), *flags, "--backfill-missing", "--dry-run")
    assert proc.returncode == 0, proc.stderr
    assert "Corpus: 1 files" in proc.stdout
    assert "backfill required" in proc.stdout
    assert "BACKFILL song.wav" in proc.stdout
    assert report_path.read_bytes() == before_report
    assert status_path.read_bytes() == before_status


def test_summary_counts_a_backfilled_file_once(tmp_path):
    from mscope.reports.summary import build_summary

    root = tmp_path / "Audio"
    root.mkdir()
    wide_highs(root / "a.wav", seconds=0.4)
    wide_highs(root / "b.wav", seconds=0.7)
    config = _config()
    run_batch(root, config, workers=1, recursive=False)
    report_path = root / "mscope" / "a.wav.mscope.json"
    original = json.loads(report_path.read_text(encoding="utf-8"))
    original["mono_fold"].pop("pahf")
    report_path.write_text(json.dumps(original), encoding="utf-8")
    batch = run_batch(root, config, workers=1, recursive=False)
    actions = {item["relative_path"]: item["action"] for item in batch["results"]}
    assert actions == {"a.wav": "BACKFILL", "b.wav": "SKIP"}
    summary = build_summary(batch, config)
    assert summary["counts"]["physical_files"] == 2
    assert summary["statistics"]["pahf"]["valid_count"] == 2
    assert [row["relative_path"] for row in summary["files"]].count("a.wav") == 1


def test_old_complete_records_gain_broad_descriptors_without_decoding(tmp_path, monkeypatch):
    from mscope.dsp.fold import adjusted_r2

    root = tmp_path / "Audio"
    root.mkdir()
    wide_highs(root / "song.wav", seconds=0.4)
    config = _config()
    run_batch(root, config, workers=1, recursive=False)
    report_path = root / "mscope" / "song.wav.mscope.json"
    original = json.loads(report_path.read_text(encoding="utf-8"))
    fold = original["mono_fold"]
    pahf = fold["pahf"]
    slope = fold["mono_fold_slope_db_per_oct"]
    r2 = fold["mono_fold_slope_r2"]
    count = fold["mono_fold_slope_band_count"]
    for key in (
        "mono_fold_fit_band_count",
        "mono_fold_adjusted_r2",
        "mono_fold_spearman_rho",
        "mono_fold_downward_steps",
        "mono_fold_possible_steps",
        "mono_hf_step_db",
        "mono_fold_hr_slope_db_per_oct",
        "mono_fold_hr_r2",
        "mono_fold_hr_spearman_rho",
        "mono_fold_hr_fit_band_count",
        "high_resolution_bands",
        "pahf_window_median",
    ):
        fold.pop(key, None)
    report_path.write_text(json.dumps(original), encoding="utf-8")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("enrichment decoded the source")

    monkeypatch.setattr("mscope.analysis.batch.analyze_file", forbidden)
    monkeypatch.setattr("mscope.analysis.batch.loudness_for_file", forbidden)
    second = run_batch(root, config, workers=1, recursive=False)
    assert second["results"][0]["action"] == "BACKFILL"
    restored = json.loads(report_path.read_text(encoding="utf-8"))
    restored_fold = restored["mono_fold"]
    assert restored_fold["pahf"] == pahf
    assert restored_fold["mono_fold_slope_db_per_oct"] == slope
    assert restored_fold["pahf_origin"] == "original"
    assert restored_fold["mono_fold_adjusted_r2"] == pytest.approx(adjusted_r2(r2, count))
    assert restored_fold["mono_fold_fit_band_count"] == count
    assert "mono_fold_hr_r2" not in restored_fold
    assert "high_resolution_bands" not in restored_fold
    assert "pahf_window_median" not in restored_fold
    assert list(report_path.parent.glob("*.tmp")) == []
    third = run_batch(root, config, workers=1, recursive=False)
    assert third["results"][0]["action"] == "SKIP"
