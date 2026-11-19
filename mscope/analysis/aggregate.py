"""Statistics and rankings across a folder of reports."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from mscope.decode.metadata import display_name
from mscope.dsp.numbers import finite


STAT_KEYS = (
    "mid_percent",
    "side_percent",
    "side_mid_db",
    "correlation",
    "mono_retention_percent",
    "bass_120_mid_percent",
    "bass_250_mid_percent",
    "bass_500_mid_percent",
    "core_retention_percent",
    "presence_retention_percent",
    "hf_retention_percent",
    "negative_correlation_window_percent",
    "anti_phase_duration_percent",
    "crest_factor_db",
    "integrated_lufs",
)


def distribution(values: list[float | None]) -> dict:
    clean = []
    for value in values:
        if value is None:
            continue
        number = float(value)
        if math.isfinite(number):
            clean.append(number)
    if not clean:
        return {
            "count": 0,
            "minimum": None,
            "maximum": None,
            "mean": None,
            "median": None,
            "std": None,
            "p5": None,
            "p25": None,
            "p75": None,
            "p95": None,
        }
    array = np.asarray(clean, dtype=np.float64)
    std = float(np.std(array, ddof=1)) if array.size > 1 else 0.0
    return {
        "count": int(array.size),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "std": std,
        "p5": float(np.percentile(array, 5)),
        "p25": float(np.percentile(array, 25)),
        "p75": float(np.percentile(array, 75)),
        "p95": float(np.percentile(array, 95)),
    }


def statistics(rows: list[dict]) -> dict:
    result = {key: distribution([row.get(key) for row in rows]) for key in STAT_KEYS}
    result["pahf"] = pahf_distribution([row.get("pahf") for row in rows])
    return result


def pahf_distribution(values: list[float | None]) -> dict:
    """Folder distribution for PAHF. No categories and no quality threshold."""
    clean = []
    for value in values:
        number = finite(value)
        if number is None:
            continue
        clean.append(number)
    if not clean:
        empty = None
        return {
            "count": len(values),
            "valid_count": 0,
            "mean": empty,
            "median": empty,
            "stddev": empty,
            "p10": empty,
            "p25": empty,
            "p50": empty,
            "p75": empty,
            "p90": empty,
            "min": empty,
            "max": empty,
        }
    array = np.asarray(clean, dtype=np.float64)
    stddev = float(np.std(array, ddof=1)) if array.size > 1 else 0.0
    return {
        "count": len(values),
        "valid_count": int(array.size),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "stddev": stddev,
        "p10": float(np.percentile(array, 10)),
        "p25": float(np.percentile(array, 25)),
        "p50": float(np.percentile(array, 50)),
        "p75": float(np.percentile(array, 75)),
        "p90": float(np.percentile(array, 90)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def population(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """One canonical row per decoded-audio fingerprint, plus duplicate groups.

    Rows without a fingerprint stay in the population on their own. Copies are
    ordered by relative path so the representative is stable across runs.
    """
    groups: dict[str, list[dict]] = {}
    unkeyed: list[dict] = []
    for row in rows:
        fingerprint = row.get("audio_fingerprint")
        if not fingerprint:
            unkeyed.append(row)
            continue
        groups.setdefault(str(fingerprint), []).append(row)
    unique: list[dict] = []
    duplicate_groups: list[dict] = []
    for fingerprint, copies in groups.items():
        ordered = sorted(copies, key=_copy_key)
        canonical = ordered[0]
        unique.append(canonical)
        if len(ordered) == 1:
            continue
        duplicate_groups.append(
            {
                "audio_fingerprint": fingerprint,
                "count": len(ordered),
                "canonical_relative_path": canonical.get("relative_path"),
                "copies": [_copy_record(copy) for copy in ordered],
            }
        )
    unique.extend(unkeyed)
    unique.sort(key=_copy_key)
    duplicate_groups.sort(key=lambda group: group.get("canonical_relative_path") or "")
    return unique, duplicate_groups


def _copy_key(row: dict) -> tuple[str, str]:
    return (row.get("relative_path") or "", row.get("path") or "")


def _copy_record(row: dict) -> dict:
    return {
        "path": row.get("path"),
        "relative_path": row.get("relative_path"),
        "filename": row.get("filename"),
        "display": row.get("display"),
        "title": row.get("title"),
        "artist": row.get("artist"),
        "album": row.get("album"),
        "sha256": row.get("sha256"),
        "report": row.get("report"),
    }


def rankings(rows: list[dict], limit: int = 10) -> dict:
    return {
        "highest_mid_percent": _rank(rows, "mid_percent", reverse=True, limit=limit),
        "highest_side_percent": _rank(rows, "side_percent", reverse=True, limit=limit),
        "strongest_bass_mono_coherence": _rank(rows, "bass_120_mid_percent", reverse=True, limit=limit),
        "largest_hf_mono_loss": _rank_loss(rows, limit),
        "lowest_correlation": _rank(rows, "correlation", reverse=False, limit=limit),
        "highest_negative_correlation_duration": _rank(
            rows, "anti_phase_duration_seconds", reverse=True, limit=limit
        ),
        "best_core_band_retention": _rank(rows, "core_retention_percent", reverse=True, limit=limit),
    }


def slim_report(report: dict, root: Path | None = None) -> dict:
    analysis = report["analysis"]
    source = report["source"]
    path = source.get("path") or ""
    filename = source.get("filename") or Path(path).name
    relative = source.get("relative_path") or filename
    bass = {int(item["high_hz"]): item for item in report.get("bass_coherence") or [] if item.get("high_hz") is not None}
    core = {item["name"]: item for item in report.get("core_stability") or []}
    high = next((item for item in report.get("hypothesis_bands") or [] if item.get("name") == "high"), None)
    phase = report.get("phase") or {}
    dynamics = report.get("dynamics") or {}
    lufs = dynamics.get("lufs") or {}
    index = report.get("experimental_mono_translation_index") or {}
    metadata = report.get("metadata") or {}
    return {
        "path": path,
        "relative_path": relative,
        "filename": filename,
        "display": display_name(metadata, filename),
        "title": metadata.get("title"),
        "artist": metadata.get("artist"),
        "album": metadata.get("album"),
        "album_artist": metadata.get("album_artist"),
        "track": metadata.get("track"),
        "disc": metadata.get("disc"),
        "date": metadata.get("date"),
        "isrc": metadata.get("isrc"),
        "report": None,
        "duration_seconds": source.get("duration_seconds"),
        "sha256": source.get("sha256"),
        "audio_fingerprint": (source.get("audio_fingerprint") or {}).get("value"),
        "fingerprint_algorithm": (source.get("audio_fingerprint") or {}).get("algorithm"),
        "recording_fingerprint": (source.get("recording_fingerprint") or {}).get("fingerprint"),
        "recording_fingerprint_raw": (source.get("recording_fingerprint") or {}).get("raw") or [],
        "recording_fingerprint_error": (source.get("recording_fingerprint") or {}).get("error"),
        "dropped_frames": (source.get("sample_accounting") or {}).get("dropped_frames"),
        "stereo_rms_dbfs": analysis.get("stereo_rms_dbfs"),
        "mid_percent": analysis.get("mid_percent"),
        "side_percent": analysis.get("side_percent"),
        "side_mid_db": analysis.get("side_mid_db"),
        "correlation": analysis.get("correlation"),
        "mono_retention_percent": analysis.get("mono_retention_percent"),
        "bass_120_mid_percent": _band_value(bass, 120, "mid_percent"),
        "bass_250_mid_percent": _band_value(bass, 250, "mid_percent"),
        "bass_500_mid_percent": _band_value(bass, 500, "mid_percent"),
        "core_retention_percent": (core.get("core") or {}).get("mono_retention_percent"),
        "presence_retention_percent": (core.get("presence") or {}).get("mono_retention_percent"),
        "hf_retention_percent": None if high is None else high.get("mono_retention_percent"),
        "hf_mono_loss_percent": None
        if high is None or high.get("mono_retention_percent") is None
        else 100.0 - float(high["mono_retention_percent"]),
        "negative_correlation_window_percent": phase.get("negative_correlation_window_percent"),
        "anti_phase_duration_seconds": phase.get("anti_phase_duration_seconds"),
        "anti_phase_duration_percent": phase.get("anti_phase_duration_percent"),
        "crest_factor_db": analysis.get("crest_factor_db"),
        "sample_peak_dbfs": analysis.get("sample_peak_dbfs"),
        "integrated_lufs": lufs.get("integrated_lufs"),
        "loudness_integrated_lufs": (report.get("loudness") or {}).get("integrated_lufs"),
        "loudness_true_peak_dbtp": (report.get("loudness") or {}).get("true_peak_dbtp"),
        "lra_lu": (report.get("loudness") or {}).get("lra_lu"),
        "plr_db": (report.get("loudness") or {}).get("plr_db"),
        "psr_db": (report.get("loudness") or {}).get("psr_db"),
        "target_lufs": (report.get("loudness") or {}).get("target_lufs"),
        "target_delta_lu": (report.get("loudness") or {}).get("target_delta_lu"),
        "compliance_status": (report.get("loudness") or {}).get("compliance_status"),
        "loudness_profile": ((report.get("loudness") or {}).get("profile") or {}).get("profile_id"),
        "mono_fold_slope_db_per_oct": (report.get("mono_fold") or {}).get("mono_fold_slope_db_per_oct"),
        "mono_fold_slope_r2": (report.get("mono_fold") or {}).get("mono_fold_slope_r2"),
        "mono_fold_slope_full_db_per_oct": (report.get("mono_fold") or {}).get("mono_fold_slope_full_db_per_oct"),
        "mono_fold_slope_full_r2": (report.get("mono_fold") or {}).get("mono_fold_slope_full_r2"),
        "mono_fold_slope_core_hf_db_per_oct": (report.get("mono_fold") or {}).get("mono_fold_slope_core_hf_db_per_oct"),
        "pahf": (report.get("mono_fold") or {}).get("pahf"),
        "pahf_v2": (report.get("mono_fold") or {}).get("pahf_v2"),
        "pahf_v2_static": (report.get("mono_fold") or {}).get("pahf_v2_static"),
        "pahf_v2_absolute_loss_db": (report.get("mono_fold") or {}).get("pahf_v2_absolute_loss_db"),
        "pahf_v2_relative_penalty": (report.get("mono_fold") or {}).get("pahf_v2_relative_penalty"),
        "pahf_v2_dynamic_excess_db": (report.get("mono_fold") or {}).get("pahf_v2_dynamic_excess_db"),
        "pahf_v2_tail_loss_db": (report.get("mono_fold") or {}).get("pahf_v2_tail_loss_db"),
        "mono_core_delta_db": (report.get("mono_fold") or {}).get("mono_core_delta_db"),
        "mono_presence_delta_db": (report.get("mono_fold") or {}).get("mono_presence_delta_db"),
        "mono_hf_delta_db": (report.get("mono_fold") or {}).get("mono_hf_delta_db"),
        "mono_retention_above_6k_pct": (report.get("mono_fold") or {}).get("mono_retention_above_6k_pct"),
        "mono_hf_delta_window_p10_db": (report.get("mono_fold") or {}).get("mono_hf_delta_window_p10_db"),
        "mono_hf_delta_window_median_db": (report.get("mono_fold") or {}).get("mono_hf_delta_window_median_db"),
        "mono_hf_delta_window_valid_count": (report.get("mono_fold") or {}).get("mono_hf_delta_window_valid_count"),
        "mono_hf_minus_core_db": (report.get("mono_fold") or {}).get("mono_hf_minus_core_db"),
        "side_gradient_pct_per_oct": (report.get("mono_fold") or {}).get("side_gradient_pct_per_oct"),
        "side_gradient_r2": (report.get("mono_fold") or {}).get("side_gradient_r2"),
        "mono_fold_hr_slope_db_per_oct": (report.get("mono_fold") or {}).get("mono_fold_hr_slope_db_per_oct"),
        "mono_fold_hr_r2": (report.get("mono_fold") or {}).get("mono_fold_hr_r2"),
        "mono_fold_hr_adjusted_r2": (report.get("mono_fold") or {}).get("mono_fold_hr_adjusted_r2"),
        "mono_fold_hr_spearman_rho": (report.get("mono_fold") or {}).get("mono_fold_hr_spearman_rho"),
        "mono_fold_hr_fit_band_count": (report.get("mono_fold") or {}).get("mono_fold_hr_fit_band_count"),
        "mono_retention_core_pct": (report.get("mono_fold") or {}).get("mono_retention_core_pct"),
        "fold_bands": (report.get("mono_fold") or {}).get("bands") or [],
        "experimental_index": index.get("value") if isinstance(index, dict) else None,
        "scbi": _scbi_score(report.get("scbi")),
        "scbi_version": _scbi_version(report.get("scbi")),
        "build": report.get("build"),
        "warnings": [item.get("code") for item in report.get("warnings") or []],
        "root": None if root is None else str(root),
    }


def scbi_summary(rows: list[dict]) -> dict:
    """Aggregate experimental SCBI separately for each score version.

    A 0.1.0 score and a 0.2.0 score never enter the same distribution. A score
    with no version is counted and left out of every distribution.
    """
    grouped: dict[str, list[float]] = {}
    missing = 0
    unversioned = 0
    for row in rows:
        score, version = _scbi_entry(row)
        if score is None:
            missing += 1
            continue
        if version is None:
            unversioned += 1
            continue
        grouped.setdefault(version, []).append(score)
    return {
        "versions": {version: _version_stats(grouped[version]) for version in sorted(grouped)},
        "reports_without_scbi": missing,
        "reports_unversioned": unversioned,
    }


def _version_stats(scores: list[float]) -> dict:
    array = np.asarray(scores, dtype=np.float64)
    return {
        "reports": len(scores),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "p10": float(np.percentile(array, 10)),
        "p25": float(np.percentile(array, 25)),
        "p75": float(np.percentile(array, 75)),
        "p90": float(np.percentile(array, 90)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def _scbi_entry(row: dict) -> tuple[float | None, str | None]:
    raw = row.get("scbi")
    version = row.get("scbi_version")
    if isinstance(raw, dict):
        version = version or raw.get("version")
        raw = raw.get("score")
    if version is not None:
        version = str(version).strip() or None
    return finite(raw), version


def _scbi_score(value) -> float | None:
    score, _version = _scbi_entry({"scbi": value})
    return score


def _scbi_version(value) -> str | None:
    _score, version = _scbi_entry({"scbi": value})
    return version


def _identity(row: dict) -> dict:
    filename = row.get("filename") or Path(row.get("path") or "").name
    return {
        "path": row.get("path"),
        "filename": filename,
        "relative_path": row.get("relative_path"),
        "display": row.get("display") or filename,
        "title": row.get("title"),
        "artist": row.get("artist"),
        "album": row.get("album"),
    }


def _band_value(bass: dict, cutoff: int, key: str):
    for hz, item in bass.items():
        if abs(float(hz) - cutoff) < 1e-6:
            return item.get(key)
    return None


def _rank(rows: list[dict], key: str, reverse: bool, limit: int) -> list[dict]:
    ranked = []
    for row in rows:
        value = row.get(key)
        if value is None or not math.isfinite(float(value)):
            continue
        ranked.append({**_identity(row), "value": float(value), "metric": key})
    ranked.sort(key=lambda item: (-item["value"], item["filename"] or "") if reverse else (item["value"], item["filename"] or ""))
    return ranked[:limit]


def _rank_loss(rows: list[dict], limit: int) -> list[dict]:
    ranked = []
    for row in rows:
        value = row.get("hf_mono_loss_percent")
        if value is None or not math.isfinite(float(value)):
            continue
        ranked.append(
            {
                **_identity(row),
                "value": float(value),
                "mono_retention_percent": row.get("hf_retention_percent"),
                "metric": "hf_mono_loss_percent",
            }
        )
    ranked.sort(key=lambda item: (-item["value"], item["filename"] or ""))
    return ranked[:limit]
