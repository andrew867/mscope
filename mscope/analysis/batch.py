"""Folder batch analysis. One file failing does not stop the rest.

Reports can live on another disk. Completed tracks are appended to
mscope.status.jsonl in the source folder. The human-readable
mscope.status.json snapshot is rewritten every 100 tracks and at shutdown.
"""

from __future__ import annotations

import fnmatch
import json
import os
import signal
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from mscope import EXPERIMENTAL_FORMULA_VERSION, SCHEMA_VERSION, __version__
from mscope.analysis.aggregate import slim_report
from mscope.analysis.completeness import (
    count_actions,
    decide,
    derive_report,
    enrich_research,
    mark_recomputed,
    report_is_current,
    stamp_components,
    validate_report,
)
from mscope.analysis.file import analyze_file, loudness_for_file
from mscope.analysis.interrupt import InterruptGuard
from mscope.dsp.fingerprint import FINGERPRINT_ALGORITHM
from mscope.models.config import AnalysisConfig
from mscope.reports.json_writer import read_json, write_json

DEFAULT_INCLUDE = "*.wav,*.flac,*.aiff,*.aif,*.ogg,*.mp3,*.m4a,*.aac"
DEFAULT_REPORT_DIRNAME = "mscope"
STATUS_FILENAME = "mscope.status.json"
JOURNAL_FILENAME = "mscope.status.jsonl"
SNAPSHOT_INTERVAL = 100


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


def journal_path_for(root: Path) -> Path:
    return Path(root) / JOURNAL_FILENAME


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
        if path.name in {STATUS_FILENAME, JOURNAL_FILENAME, "mscope-summary.json"} or path.name.endswith(".mscope.json"):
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


def inspect_batch(root: Path, config: AnalysisConfig, files: list[Path], report_dir: Path, *, resume: bool = True, overwrite: bool = False) -> list[tuple[str, object]]:
    """Classify each file. This reads result JSON and does not decode audio or write."""
    previous = _load_status_files(status_path_for(root)) if resume and not overwrite else {}
    found = []
    for audio in files:
        relative = Path(audio).relative_to(root).as_posix()
        target = report_path_for(root, Path(audio), report_dir)
        entry = None if overwrite or not resume else previous.get(relative)
        found.append(
            (
                relative,
                decide(Path(audio), target, config, entry, force_new=bool(overwrite or not resume)),
            )
        )
    return found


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
    loudness_setup=None,
    measure_loudness_true_peak: bool = True,
    backfill_missing: bool = True,
) -> dict:
    root = Path(root).resolve()
    destination = Path(report_dir).resolve() if report_dir else default_report_dir(root).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    status_path = status_path_for(root)
    journal_path = journal_path_for(root)
    files = discover_files(root, recursive, include, exclude)
    config_hash = config.hash()
    previous = _load_status_files(status_path) if resume and not overwrite else {}
    jobs = []
    for audio in files:
        relative = audio.relative_to(root).as_posix()
        target = report_path_for(root, audio, destination)
        entry = None if overwrite or not resume else previous.get(relative)
        jobs.append(
            {
                "audio": str(audio),
                "relative_path": relative,
                "report_path": str(target),
                "force_new": bool(overwrite or not resume),
                "status_entry": entry,
                "expected_hash": config_hash,
                "finished_at": (entry or {}).get("finished_at"),
            }
        )
    plan = [decide(Path(job["audio"]), Path(job["report_path"]), config, job["status_entry"], force_new=job["force_new"]) for job in jobs]
    plan_counts = count_actions([item.action for item in plan])
    status = _new_status(root, destination, summary_path, config, config_hash, jobs, previous, plan)
    status["backfill_missing"] = bool(backfill_missing)
    status["plan"] = plan_counts
    status["journal"] = str(journal_path)
    if overwrite:
        _reset_journal(journal_path)
    _write_status(status_path, status)
    results: list[dict] = []
    interrupted = False
    leave = False
    pool = None
    since_snapshot = [0]
    guard = InterruptGuard()
    guard.install()

    def record(result: dict) -> None:
        _note(status, result)
        relative = result.get("relative_path") or ""
        _append_journal(journal_path, status["files"][relative])
        since_snapshot[0] += 1
        if since_snapshot[0] >= SNAPSHOT_INTERVAL:
            _write_status(status_path, status)
            since_snapshot[0] = 0

    try:
        try:
            if workers <= 1 or len(jobs) <= 1:
                for index, job in enumerate(jobs, start=1):
                    result = _analyze_job(job, config, loudness_setup, measure_loudness_true_peak)
                    results.append(result)
                    record(result)
                    if on_result is not None:
                        on_result(result, index, len(jobs))
            else:
                # Windows uses threads. A spawned child would re-import mscope,
                # and Ctrl-C cannot kill a thread that is blocked in a decode.
                pool = _executor(workers)
                futures = []
                try:
                    futures = [
                        pool.submit(_analyze_job, job, config, loudness_setup, measure_loudness_true_peak)
                        for job in jobs
                    ]
                    done = 0
                    for future in as_completed(futures):
                        result = future.result()
                        done += 1
                        results.append(result)
                        record(result)
                        if on_result is not None:
                            on_result(result, done, len(jobs))
                except KeyboardInterrupt:
                    interrupted = True
                    for future in futures:
                        future.cancel()
                    raise
                finally:
                    # Workers ignore Ctrl-C. Waiting for them, or for the
                    # pool's own manager thread, is what makes the prompt
                    # never come back when a read is stuck.
                    leave = _shutdown_pool(pool, terminate=interrupted)
        except KeyboardInterrupt:
            interrupted = True
            if pool is not None:
                leave = True
                _terminate_worker_processes(pool)
                try:
                    pool.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
            status["state"] = "interrupted"
            _write_status(status_path, status)
        if not interrupted:
            status["state"] = "complete"
            _write_status(status_path, status)
        results.sort(key=lambda item: item.get("relative_path") or item.get("path") or "")
        result = {
            "root": str(root),
            "report_dir": str(destination),
            "status_path": str(status_path),
            "interrupted": interrupted,
            "plan": plan_counts,
            "actions": count_actions([item.get("action") or "" for item in results]),
            "results": results,
        }
    finally:
        guard.close()
    if interrupted and leave:
        _exit_interrupted()
    return result


def _executor(workers: int):
    if sys.platform == "win32":
        return _DaemonThreadPoolExecutor(max_workers=workers, thread_name_prefix="mscope-batch")
    return ProcessPoolExecutor(max_workers=workers)


class _DaemonThreadPoolExecutor(ThreadPoolExecutor):
    """Worker threads must not keep the process alive after Ctrl-C.

    ThreadPoolExecutor joins non-daemon threads in shutdown(wait=True), and
    the interpreter joins them again at exit. A decode blocked on a network
    read would hold the prompt until that read returned.
    """

    def submit(self, fn, /, *args, **kwargs):
        real = threading.Thread

        class DaemonThread(real):
            def __init__(self, *thread_args, **thread_kwargs):
                thread_kwargs["daemon"] = True
                super().__init__(*thread_args, **thread_kwargs)

        threading.Thread = DaemonThread
        try:
            return super().submit(fn, *args, **kwargs)
        finally:
            threading.Thread = real


def _exit_interrupted() -> None:
    print("state: interrupted", file=sys.stderr)
    print("resume: run the same command again. Finished tracks are skipped.", file=sys.stderr)
    try:
        sys.stderr.flush()
        sys.stdout.flush()
    except Exception:
        pass
    os._exit(130)


def _shutdown_pool(pool, *, terminate: bool) -> bool:
    """Return True when only os._exit will stop the process.

    shutdown(wait=False) drops the executor's thread reference, so the
    manager is snapshotted first. Joining it can block inside the queue
    feeder after a worker has been killed.
    """
    if not terminate:
        pool.shutdown(wait=True, cancel_futures=False)
        return False
    manager = getattr(pool, "_executor_manager_thread", None)
    threads = [thread for thread in list(getattr(pool, "_threads", ()) or ()) if not thread.daemon]
    _terminate_worker_processes(pool)
    try:
        pool.shutdown(wait=False, cancel_futures=True)
    except Exception:
        pass
    if manager is not None and manager.is_alive() and not getattr(manager, "daemon", False):
        return True
    return any(thread.is_alive() for thread in threads)


def _terminate_worker_processes(pool) -> None:
    processes = list((getattr(pool, "_processes", None) or {}).values())
    if not processes:
        return
    victims: list[int] = []
    for process in processes:
        pid = getattr(process, "pid", None)
        if not pid:
            continue
        victims.extend(_descendant_pids(pid))
        victims.append(pid)
    _signal_pids(victims, signal.SIGTERM)
    deadline = time.monotonic() + 0.3
    for process in processes:
        remaining = deadline - time.monotonic()
        try:
            process.join(timeout=max(0.0, remaining))
        except Exception:
            pass
    stubborn = [pid for pid in victims if _pid_alive(pid)]
    _signal_pids(stubborn, getattr(signal, "SIGKILL", signal.SIGTERM))
    for process in processes:
        try:
            if process.is_alive():
                process.kill()
            process.join(timeout=0.3)
        except Exception:
            pass


def _descendant_pids(pid: int) -> list[int]:
    found: list[int] = []
    for child in _child_pids(pid):
        found.extend(_descendant_pids(child))
        found.append(child)
    return found


def _child_pids(pid: int) -> list[int]:
    path = Path(f"/proc/{pid}/task/{pid}/children")
    try:
        text = path.read_text(encoding="ascii")
    except OSError:
        return []
    return [int(piece) for piece in text.split() if piece.isdigit()]


def _signal_pids(pids: list[int], sig: int) -> None:
    for pid in pids:
        try:
            os.kill(pid, sig)
        except OSError:
            pass


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _analyze_job(job: dict, config: AnalysisConfig, loudness_setup=None, measure_loudness_true_peak: bool = True) -> dict:
    report_path = Path(job["report_path"])
    relative = job["relative_path"]
    decision = decide(
        Path(job["audio"]),
        report_path,
        config,
        job.get("status_entry"),
        force_new=bool(job.get("force_new")),
    )
    if decision.action == "FAIL":
        return _failed(job, decision.reason, decision.action)
    if decision.action == "SKIP":
        try:
            existing = read_json(report_path)
        except Exception as exc:
            return _failed(job, str(exc), "FAIL")
        return _from_report(existing, report_path, relative, job.get("finished_at"), action="SKIP", skipped=True)
    try:
        if decision.mode == "derive":
            report = derive_report(read_json(report_path))
        elif decision.mode == "loudness":
            report = read_json(report_path)
            report["loudness"] = loudness_for_file(
                job["audio"],
                loudness_setup,
                measure_true_peak=measure_loudness_true_peak,
            )
            stamp_components(report)
        elif decision.mode == "enrich":
            report = enrich_research(read_json(report_path))
        elif decision.mode == "derive+loudness":
            report = derive_report(read_json(report_path))
            report["loudness"] = loudness_for_file(
                job["audio"],
                loudness_setup,
                measure_true_peak=measure_loudness_true_peak,
            )
            stamp_components(report)
        else:
            report = _run_analysis(job, config, loudness_setup, measure_loudness_true_peak)
            if decision.mode == "spectral":
                mark_recomputed(report)
        validate_report(report)
        write_json(report_path, report)
    except Exception as exc:
        return _failed(job, str(exc), "FAIL")
    return _from_report(report, report_path, relative, None, action=decision.action, skipped=False)


def _run_analysis(job: dict, config: AnalysisConfig, loudness_setup, measure_loudness_true_peak: bool) -> dict:
    options = {}
    if loudness_setup is not None:
        options["loudness_setup"] = loudness_setup
    if not measure_loudness_true_peak:
        options["measure_loudness_true_peak"] = False
    return analyze_file(job["audio"], config, relative_path=job["relative_path"], **options)


def _from_report(report: dict, report_path: Path, relative: str, finished_at, *, action: str, skipped: bool) -> dict:
    slim = slim_report(report)
    slim["report"] = str(report_path)
    slim["relative_path"] = relative
    slim["skipped"] = skipped
    slim["ok"] = True
    slim["error"] = None
    slim["action"] = action
    slim["finished_at"] = finished_at
    return slim


def _failed(job: dict, error: str, action: str) -> dict:
    return {
        "ok": False,
        "skipped": False,
        "action": action,
        "path": job["audio"],
        "relative_path": job["relative_path"],
        "filename": Path(job["audio"]).name,
        "report": job["report_path"],
        "error": error,
    }


def _load_status_files(path: Path) -> dict:
    files = _snapshot_files(path)
    for entry in _read_journal(path.with_name(JOURNAL_FILENAME)):
        relative = entry.get("relative_path")
        if relative:
            files[str(relative)] = entry
    return files


def _snapshot_files(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        payload = read_json(path)
    except Exception:
        return {}
    files = payload.get("files")
    return dict(files) if isinstance(files, dict) else {}


def _read_journal(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    entries = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            # A crash can leave a partial last line. Skip it and analyze that track again.
            continue
        if isinstance(payload, dict):
            entries.append(payload)
    return entries


def _append_journal(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _reset_journal(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.flush()
        os.fsync(handle.fileno())


def _report_is_current(report: dict, expected_hash: str) -> bool:
    return report_is_current(report, expected_hash)


def _new_status(root, destination, summary_path, config: AnalysisConfig, config_hash: str, jobs: list[dict], previous: dict, plan: list) -> dict:
    now = _now()
    files = {}
    for job, decision in zip(jobs, plan):
        relative = job["relative_path"]
        if decision.action == "SKIP":
            # Keep the finished entry from the first moment of this run. A crash
            # while the next new track is still being read must not forget it.
            entry = dict(previous.get(relative) or {})
            audio = Path(job["audio"])
            canonical = str(audio.resolve()) if audio.is_file() else job["audio"]
            entry["state"] = "ok"
            entry["skipped"] = True
            entry["action"] = "SKIP"
            entry["path"] = canonical
            entry["canonical_path"] = canonical
            entry["report"] = job["report_path"]
            entry["configuration_hash"] = config_hash
            files[relative] = entry
        else:
            files[relative] = {
                "state": "pending",
                "action": decision.action,
                "path": job["audio"],
                "report": job["report_path"],
            }
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "batch_status",
        "state": "running",
        "analyzer_version": __version__,
        "formula_version": EXPERIMENTAL_FORMULA_VERSION,
        "fingerprint_algorithm": FINGERPRINT_ALGORITHM,
        "root": str(root),
        "report_dir": str(destination),
        "summary": None if summary_path is None else str(summary_path),
        "configuration": config.to_dict(),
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
    canonical = str(audio.resolve()) if audio.is_file() else result.get("path")
    entry = {
        "relative_path": relative,
        "state": "ok" if result.get("ok") else "failed",
        "path": canonical,
        "canonical_path": canonical,
        "report": result.get("report"),
        "analyzer_version": __version__,
        "formula_version": EXPERIMENTAL_FORMULA_VERSION,
        "schema_version": SCHEMA_VERSION,
        "fingerprint_algorithm": result.get("fingerprint_algorithm") or FINGERPRINT_ALGORITHM,
        "configuration_hash": status.get("configuration_hash"),
        "build": result.get("build"),
        "sha256": result.get("sha256"),
        "audio_fingerprint": result.get("audio_fingerprint"),
        "recording_fingerprint": result.get("recording_fingerprint"),
        "recording_fingerprint_error": result.get("recording_fingerprint_error"),
        "display": result.get("display"),
        "title": result.get("title"),
        "artist": result.get("artist"),
        "album": result.get("album"),
        "mid_percent": result.get("mid_percent"),
        "side_percent": result.get("side_percent"),
        "error": result.get("error"),
        "skipped": bool(result.get("skipped")),
        "action": result.get("action"),
        "finished_at": finished,
    }
    if audio.is_file():
        stat = audio.resolve().stat()
        entry["size"] = stat.st_size
        entry["mtime_ns"] = str(stat.st_mtime_ns)
    status["files"][relative] = entry
    status["updated_at"] = _now()
    status["counts"] = _counts(status["files"])


def _counts(files: dict) -> dict:
    values = list(files.values())
    ok = [item for item in values if item.get("state") == "ok"]
    fingerprinted = [item.get("audio_fingerprint") for item in ok if item.get("audio_fingerprint")]
    unique = len(set(fingerprinted))
    return {
        "total": len(values),
        "physical_files": len(values),
        "ok": len(ok),
        "successfully_read": len(ok),
        "unique_audio": unique + (len(ok) - len(fingerprinted)),
        "exact_duplicates": len(fingerprinted) - unique,
        "failed": sum(1 for item in values if item.get("state") == "failed"),
        "pending": sum(1 for item in values if item.get("state") == "pending"),
        "skipped": sum(1 for item in ok if item.get("skipped")),
    }


def _write_status(path: Path, status: dict) -> None:
    # write_json replaces path via path.tmp, so a crash keeps the previous file.
    write_json(path, status)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
