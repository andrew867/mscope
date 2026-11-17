"""Folder batch analysis. One file failing does not stop the rest.

Reports can live on another disk. The progress file stays in the source
folder and is replaced after every track, so an interrupted run can continue.
"""

from __future__ import annotations

import fnmatch
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from mscope import SCHEMA_VERSION
from mscope.analysis.aggregate import slim_report
from mscope.analysis.file import analyze_file
from mscope.models.config import AnalysisConfig
from mscope.reports.json_writer import read_json, write_json

DEFAULT_INCLUDE = "*.wav,*.flac,*.aiff,*.aif,*.ogg,*.mp3,*.m4a,*.aac"
DEFAULT_REPORT_DIRNAME = "mscope"
STATUS_FILENAME = "mscope.status.json"


def _matches(name: str, relative: str, patterns: list[str]) -> bool:
    lowered_name = name.lower()
    lowered_relative = relative.lower()
    for pattern in patterns:
        needle = pattern.lower()
        if fnmatch.fnmatch(lowered_name, needle) or fnmatch.fnmatch(lowered_relative, needle):
            return True
    return False


def default_report_dir(root: Path) -> Path:
    return Path(root) / DEFAULT_REPORT_DIRNAME


def status_path_for(root: Path) -> Path:
    return Path(root) / STATUS_FILENAME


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
        if path.name in {STATUS_FILENAME, "mscope-summary.json"} or path.name.endswith(".mscope.json"):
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
    recursive: bool = True,
    include: str = DEFAULT_INCLUDE,
    exclude: str | None = None,
    workers: int = 1,
    report_dir: Path | None = None,
    summary_path: Path | None = None,
    resume: bool = True,
    overwrite: bool = False,
    on_result=None,
) -> dict:
    root = Path(root).resolve()
    destination = Path(report_dir).resolve() if report_dir else default_report_dir(root).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    status_path = status_path_for(root)
    files = discover_files(root, recursive, include, exclude)
    config_hash = config.hash()
    previous = _load_status_files(status_path) if resume and not overwrite else {}
    jobs = []
    for audio in files:
        relative = audio.relative_to(root).as_posix()
        target = report_path_for(root, audio, destination)
        jobs.append(
            {
                "audio": str(audio),
                "relative_path": relative,
                "report_path": str(target),
                "resume": _can_skip(previous.get(relative), audio, config_hash, target),
                "expected_hash": config_hash,
                "finished_at": (previous.get(relative) or {}).get("finished_at"),
            }
        )
    status = _new_status(root, destination, summary_path, config_hash, jobs, previous)
    _write_status(status_path, status)
    results: list[dict] = []
    interrupted = False
    try:
        if workers <= 1 or len(jobs) <= 1:
            for index, job in enumerate(jobs, start=1):
                result = _analyze_job(job, config)
                results.append(result)
                _note(status, result)
                _write_status(status_path, status)
                if on_result is not None:
                    on_result(result, index, len(jobs))
        else:
            # Windows starts child interpreters with spawn. Threads stay inside
            # the PowerShell process that already imported mscope.
            pool_type = ThreadPoolExecutor if sys.platform == "win32" else ProcessPoolExecutor
            pool = pool_type(max_workers=workers)
            futures = []
            try:
                futures = [pool.submit(_analyze_job, job, config) for job in jobs]
                done = 0
                for future in as_completed(futures):
                    result = future.result()
                    done += 1
                    results.append(result)
                    _note(status, result)
                    _write_status(status_path, status)
                    if on_result is not None:
                        on_result(result, done, len(jobs))
            except KeyboardInterrupt:
                interrupted = True
                for future in futures:
                    future.cancel()
                raise
            finally:
                pool.shutdown(wait=not interrupted, cancel_futures=interrupted)
    except KeyboardInterrupt:
        interrupted = True
        status["state"] = "interrupted"
        _write_status(status_path, status)
    if not interrupted:
        status["state"] = "complete"
        _write_status(status_path, status)
    results.sort(key=lambda item: item.get("relative_path") or item.get("path") or "")
    return {
        "root": str(root),
        "report_dir": str(destination),
        "status_path": str(status_path),
        "interrupted": interrupted,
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
            slim["finished_at"] = job.get("finished_at")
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


def _load_status_files(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        payload = read_json(path)
    except Exception:
        return {}
    files = payload.get("files")
    return files if isinstance(files, dict) else {}


def _can_skip(entry: dict | None, audio: Path, config_hash: str, report_path: Path) -> bool:
    if not entry or entry.get("state") != "ok":
        return False
    if entry.get("configuration_hash") != config_hash:
        return False
    if not report_path.is_file() or not audio.is_file():
        return False
    stat = audio.stat()
    if entry.get("size") != stat.st_size:
        return False
    return str(entry.get("mtime_ns")) == str(stat.st_mtime_ns)


def _new_status(root, destination, summary_path, config_hash: str, jobs: list[dict], previous: dict) -> dict:
    now = _now()
    files = {}
    for job in jobs:
        relative = job["relative_path"]
        if job["resume"]:
            # Keep the finished entry from the first moment of this run. A crash
            # while the next new track is still being read must not forget it.
            entry = dict(previous.get(relative) or {})
            entry["state"] = "ok"
            entry["skipped"] = True
            entry["path"] = job["audio"]
            entry["report"] = job["report_path"]
            entry["configuration_hash"] = config_hash
            files[relative] = entry
        else:
            files[relative] = {
                "state": "pending",
                "path": job["audio"],
                "report": job["report_path"],
            }
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "batch_status",
        "state": "running",
        "root": str(root),
        "report_dir": str(destination),
        "summary": None if summary_path is None else str(summary_path),
        "configuration_hash": config_hash,
        "started_at": now,
        "updated_at": now,
        "counts": _counts(files),
        "files": files,
    }


def _note(status: dict, result: dict) -> None:
    relative = result.get("relative_path") or ""
    audio = Path(result.get("path") or "")
    finished = result.get("finished_at") or _now()
    entry = {
        "state": "ok" if result.get("ok") else "failed",
        "path": result.get("path"),
        "report": result.get("report"),
        "configuration_hash": status.get("configuration_hash"),
        "sha256": result.get("sha256"),
        "display": result.get("display"),
        "title": result.get("title"),
        "artist": result.get("artist"),
        "album": result.get("album"),
        "mid_percent": result.get("mid_percent"),
        "side_percent": result.get("side_percent"),
        "error": result.get("error"),
        "skipped": bool(result.get("skipped")),
        "finished_at": finished,
    }
    if audio.is_file():
        stat = audio.stat()
        entry["size"] = stat.st_size
        entry["mtime_ns"] = str(stat.st_mtime_ns)
    status["files"][relative] = entry
    status["updated_at"] = _now()
    status["counts"] = _counts(status["files"])


def _counts(files: dict) -> dict:
    values = list(files.values())
    ok = [item for item in values if item.get("state") == "ok"]
    return {
        "total": len(values),
        "ok": len(ok),
        "failed": sum(1 for item in values if item.get("state") == "failed"),
        "pending": sum(1 for item in values if item.get("state") == "pending"),
        "skipped": sum(1 for item in ok if item.get("skipped")),
    }


def _write_status(path: Path, status: dict) -> None:
    write_json(path, status)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
