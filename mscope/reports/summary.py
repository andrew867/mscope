"""Folder summary document."""

from __future__ import annotations

from datetime import datetime, timezone

from mscope import ANALYZER_NAME, SCHEMA_VERSION, __version__
from mscope.buildinfo import build_info
from mscope.analysis.aggregate import population, rankings, scbi_summary, statistics
from mscope.analysis.recordings import recording_links
from mscope.dsp.fingerprint import FINGERPRINT_ALGORITHM, FINGERPRINT_NORMALIZATION
from mscope.models.config import AnalysisConfig


def build_summary(batch: dict, config: AnalysisConfig) -> dict:
    results = batch["results"]
    successful = [row for row in results if row.get("ok")]
    failed = [row for row in results if not row.get("ok")]
    unique, duplicate_groups = population(successful)
    recordings = recording_links(successful)
    durations = [float(row["duration_seconds"]) for row in successful if row.get("duration_seconds") is not None]
    unique_durations = [float(row["duration_seconds"]) for row in unique if row.get("duration_seconds") is not None]
    canonical = {
        group["audio_fingerprint"]: group.get("canonical_relative_path")
        for group in duplicate_groups
    }
    file_rows = [_file_row(row, canonical, recordings["roles"]) for row in successful]
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "batch_summary",
        "analyzer": {"name": ANALYZER_NAME, "version": __version__},
        "build": build_info(),
        "identity": config.identity_dict(),
        "analyzed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "root": batch["root"],
        "report_dir": batch["report_dir"],
        "status": batch.get("status_path"),
        "configuration": config.to_dict(),
        "configuration_hash": config.hash(),
        "counts": {
            "physical_files": len(results),
            "total_files": len(results),
            "successfully_read": len(successful),
            "successful_files": len(successful),
            "unique_audio": len(unique),
            "exact_unique_audio": recordings["counts"]["exact_unique_audio"],
            "exact_duplicates": len(successful) - len(unique),
            "recording_groups": recordings["counts"]["recording_groups"],
            "alternate_encodes": recordings["counts"]["alternate_encodes"],
            "master_variants": recordings["counts"]["master_variants"],
            "failed_files": len(failed),
            "skipped_existing": sum(1 for row in successful if row.get("skipped")),
            "total_duration_seconds": float(sum(durations)),
            "unique_duration_seconds": float(sum(unique_durations)),
        },
        "failures": [
            {"path": row.get("path"), "filename": row.get("filename"), "error": row.get("error")}
            for row in failed
        ],
        "files": file_rows,
        "statistics": statistics(unique),
        "scbi_summary": scbi_summary(successful),
        "statistics_note": (
            "Statistics count one row per decoded-audio fingerprint. "
            "Standard deviation is the sample standard deviation (ddof=1). It is 0 when count is 1."
        ),
        "rankings": rankings(unique),
        "ranking_note": "Rankings count one row per decoded-audio fingerprint and include filename, title, artist, album, and the metric value.",
        "population_note": (
            "files lists every physical copy. statistics and rankings count each exact PCM hash once. "
            "Chromaprint groups alternate encodes and master variants for review, and those streams stay in the statistics."
        ),
        "recordings": {key: value for key, value in recordings.items() if key != "roles"},
        "duplicates": {
            "algorithm": FINGERPRINT_ALGORITHM,
            "normalization": FINGERPRINT_NORMALIZATION,
            "groups": duplicate_groups,
        },
    }


def _file_row(row: dict, canonical: dict, roles: dict) -> dict:
    fingerprint = row.get("audio_fingerprint")
    original = canonical.get(fingerprint)
    duplicate = bool(original and row.get("relative_path") != original)
    role = roles.get(fingerprint) or {}
    recording_role = "exact_duplicate" if duplicate else role.get("role") or "unique"
    if duplicate:
        recording_of = original
    elif role.get("role") in {"probable_same_recording", "master_variant"}:
        recording_of = role.get("reference")
    else:
        recording_of = None
    return {
        "path": row.get("path"),
        "filename": row.get("filename"),
        "relative_path": row.get("relative_path"),
        "display": row.get("display"),
        "title": row.get("title"),
        "artist": row.get("artist"),
        "album": row.get("album"),
        "track": row.get("track"),
        "date": row.get("date"),
        "sha256": row.get("sha256"),
        "audio_fingerprint": fingerprint,
        "duplicate": duplicate,
        "duplicate_of": original if duplicate else None,
        "recording_role": recording_role,
        "recording_of": recording_of,
        "report": row.get("report"),
        "build": row.get("build"),
        "duration_seconds": row.get("duration_seconds"),
        "mid_percent": row.get("mid_percent"),
        "side_percent": row.get("side_percent"),
        "correlation": row.get("correlation"),
        "mono_retention_percent": row.get("mono_retention_percent"),
        "pahf": row.get("pahf"),
        "pahf_v2": row.get("pahf_v2"),
        "pahf_v2_static": row.get("pahf_v2_static"),
        "pahf_v2_absolute_loss_db": row.get("pahf_v2_absolute_loss_db"),
        "pahf_v2_relative_penalty": row.get("pahf_v2_relative_penalty"),
        "pahf_v2_dynamic_excess_db": row.get("pahf_v2_dynamic_excess_db"),
        "pahf_v2_tail_loss_db": row.get("pahf_v2_tail_loss_db"),
        "mono_hf_delta_db": row.get("mono_hf_delta_db"),
        "mono_hf_delta_window_p10_db": row.get("mono_hf_delta_window_p10_db"),
        "mono_hf_delta_window_median_db": row.get("mono_hf_delta_window_median_db"),
        "mono_hf_delta_window_valid_count": row.get("mono_hf_delta_window_valid_count"),
        "mono_hf_minus_core_db": row.get("mono_hf_minus_core_db"),
        "mono_fold_slope_db_per_oct": row.get("mono_fold_slope_db_per_oct"),
        "mono_fold_slope_r2": row.get("mono_fold_slope_r2"),
        "mono_fold_hr_slope_db_per_oct": row.get("mono_fold_hr_slope_db_per_oct"),
        "mono_fold_hr_r2": row.get("mono_fold_hr_r2"),
        "mono_fold_hr_adjusted_r2": row.get("mono_fold_hr_adjusted_r2"),
        "mono_fold_hr_spearman_rho": row.get("mono_fold_hr_spearman_rho"),
        "mono_fold_hr_fit_band_count": row.get("mono_fold_hr_fit_band_count"),
        "mono_fold_slope_full_db_per_oct": row.get("mono_fold_slope_full_db_per_oct"),
        "mono_fold_slope_full_r2": row.get("mono_fold_slope_full_r2"),
        "hf_retention_percent": row.get("hf_retention_percent"),
        "mono_retention_above_6k_pct": row.get("mono_retention_above_6k_pct"),
        "side_gradient_pct_per_oct": row.get("side_gradient_pct_per_oct"),
        "side_gradient_r2": row.get("side_gradient_r2"),
        "scbi": row.get("scbi"),
        "experimental_index": row.get("experimental_index"),
        "integrated_lufs": row.get("integrated_lufs"),
        "lra_lu": row.get("lra_lu"),
        "loudness_true_peak_dbtp": row.get("loudness_true_peak_dbtp"),
        "crest_factor_db": row.get("crest_factor_db"),
        "sample_peak_dbfs": row.get("sample_peak_dbfs"),
    }
