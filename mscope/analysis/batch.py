"""Folder batch analysis. One file failing does not stop the rest."""

from __future__ import annotations

import fnmatch
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

from mscope.analysis.aggregate import slim_report
from mscope.analysis.file import analyze_file
from mscope.models.config import AnalysisConfig
from mscope.reports.json_writer import read_json, write_json

DEFAULT_INCLUDE = "*.wav,*.flac,*.aiff,*.aif,*.ogg,*.mp3,*.m4a,*.aac"


def _matches(name: str, relative: str, patterns: list[str]) -> bool:
    lowered_name = name.lower()
    lowered_relative = relative.lower()
    for pattern in patterns:
        needle = pattern.lower()
        if fnmatch.fnmatch(lowered_name, needle) or fnmatch.fnmatch(lowered_relative, needle):
            return True
    return False


def discover_files(root: Path, recursive: bool, include: str, exclude: str | None) -> list[Path]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Folder not found: {root}")
    patterns = [piece.strip() for piece in include.split(",") if piece.strip()]
    excluded = [piece.strip() for piece in (exclude or "").split(",") if piece.strip()]
    iterator = root.rglob("*") if recursive else root.glob("*")
    found = []
    for path in iterator:
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if not _matches(path.name, relative, patterns):
            continue
        if excluded and _matches(path.name, relative, excluded):
            continue
        found.append(path)
    found.sort()
    return found


def report_path_for(root: Path, audio: Path, report_dir: Path) -> Path:
    relative = audio.relative_to(root).as_posix()
    return report_dir / f"{relative}.mscope.json"


def run_batch(
    root: Path,
    config: AnalysisConfig,
    *,
    recursive: bool = False,
    include: str = DEFAULT_INCLUDE,
    exclude: str | None = None,
    workers: int = 1,
    report_dir: Path | None = None,
    resume: bool = False,
    overwrite: bool = False,
) -> dict:
    root = Path(root).resolve()
    files = discover_files(root, recursive, include, exclude)
    destination = Path(report_dir) if report_dir else root / "mscope-reports"
    destination.mkdir(parents=True, exist_ok=True)
    jobs = []
    for audio in files:
        target = report_path_for(root, audio, destination)
        jobs.append(
            {
                "audio": str(audio),
                "relative_path": audio.relative_to(root).as_posix(),
                "report_path": str(target),
                "resume": resume and not overwrite,
                "expected_hash": config.hash(),
            }
        )
    results = []
    if workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            results.append(_analyze_job(job, config))
    else:
        # Windows starts child interpreters with spawn. Threads stay inside the
        # PowerShell process that already imported mscope, so batch does not
        # re-launch the console script once per file.
        pool_type = ThreadPoolExecutor if sys.platform == "win32" else ProcessPoolExecutor
        with pool_type(max_workers=workers) as pool:
            futures = [pool.submit(_analyze_job, job, config) for job in jobs]
            for future in as_completed(futures):
                results.append(future.result())
    results.sort(key=lambda item: item.get("relative_path") or item.get("path") or "")
    return {
        "root": str(root),
        "report_dir": str(destination),
        "results": results,
    }


def _analyze_job(job: dict, config: AnalysisConfig) -> dict:
    report_path = Path(job["report_path"])
    relative = job["relative_path"]
    if job["resume"] and report_path.is_file():
        try:
            existing = read_json(report_path)
        except Exception:
            existing = None
        if existing and existing.get("configuration_hash") == job["expected_hash"]:
            slim = slim_report(existing)
            slim["report"] = str(report_path)
            slim["relative_path"] = relative
            slim["skipped"] = True
            slim["ok"] = True
            return slim
    try:
        report = analyze_file(job["audio"], config, relative_path=relative)
        write_json(report_path, report)
    except Exception as exc:
        return {
            "ok": False,
            "skipped": False,
            "path": job["audio"],
            "relative_path": relative,
            "filename": Path(job["audio"]).name,
            "report": str(report_path),
            "error": str(exc),
        }
    slim = slim_report(report)
    slim["report"] = str(report_path)
    slim["relative_path"] = relative
    slim["skipped"] = False
    slim["ok"] = True
    slim["error"] = None
    return slim
