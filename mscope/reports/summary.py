"""Folder summary document."""

from __future__ import annotations

from datetime import datetime, timezone

from mscope import ANALYZER_NAME, SCHEMA_VERSION, __version__
from mscope.analysis.aggregate import rankings, statistics
from mscope.models.config import AnalysisConfig


def build_summary(batch: dict, config: AnalysisConfig) -> dict:
    results = batch["results"]
    successful = [row for row in results if row.get("ok")]
    failed = [row for row in results if not row.get("ok")]
    durations = [float(row["duration_seconds"]) for row in successful if row.get("duration_seconds") is not None]
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "batch_summary",
        "analyzer": {"name": ANALYZER_NAME, "version": __version__},
        "analyzed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "root": batch["root"],
        "report_dir": batch["report_dir"],
        "status": batch.get("status_path"),
        "configuration": config.to_dict(),
        "configuration_hash": config.hash(),
        "counts": {
            "total_files": len(results),
            "successful_files": len(successful),
            "failed_files": len(failed),
            "skipped_existing": sum(1 for row in successful if row.get("skipped")),
            "total_duration_seconds": float(sum(durations)),
        },
        "failures": [
            {"path": row.get("path"), "filename": row.get("filename"), "error": row.get("error")}
            for row in failed
        ],
        "files": [
            {
                "path": row.get("path"),
                "filename": row.get("filename"),
                "relative_path": row.get("relative_path"),
                "display": row.get("display"),
                "title": row.get("title"),
                "artist": row.get("artist"),
                "album": row.get("album"),
                "track": row.get("track"),
                "date": row.get("date"),
                "report": row.get("report"),
                "duration_seconds": row.get("duration_seconds"),
                "mid_percent": row.get("mid_percent"),
                "side_percent": row.get("side_percent"),
                "correlation": row.get("correlation"),
                "mono_retention_percent": row.get("mono_retention_percent"),
            }
            for row in successful
        ],
        "statistics": statistics(successful),
        "statistics_note": "Standard deviation is the sample standard deviation (ddof=1). It is 0 when count is 1.",
        "rankings": rankings(successful),
        "ranking_note": "Each ranking entry contains the source filename, title, artist, album, and the metric value.",
    }
