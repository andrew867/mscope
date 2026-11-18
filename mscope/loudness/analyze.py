"""File and batch loudness. Same meter as live, no spectral analysis and no audio rewrite."""

from __future__ import annotations

import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from mscope import __version__
from mscope.analysis.batch import discover_files
from mscope.analysis.interrupt import InterruptGuard
from mscope.decode import open_audio
from mscope.loudness.bs1770 import IMPLEMENTATION_ID, LoudnessMeter
from mscope.loudness.profiles import LOUDNESS_SCHEMA_VERSION, LoudnessSetup, interpret
from mscope.dsp.numbers import sanitize

JOURNAL_NAME = "loudness.status.jsonl"


def measure_array(
    audio: np.ndarray,
    sample_rate: int,
    *,
    measure_true_peak: bool = True,
    chunk: int | None = None,
) -> dict:
    """Measure a (frames, channels) array. Chunking must not change the result."""
    block = np.asarray(audio, dtype=np.float64)
    if block.ndim == 1:
        block = block[:, None]
    meter = LoudnessMeter(sample_rate, measure_true_peak=measure_true_peak, channels=int(block.shape[1]))
    if chunk is None or chunk <= 0 or chunk >= block.shape[0]:
        meter.push_channels(tuple(block[:, index] for index in range(block.shape[1])))
    else:
        for start in range(0, block.shape[0], chunk):
            piece = block[start : start + chunk]
            meter.push_channels(tuple(piece[:, index] for index in range(piece.shape[1])))
    meter.finish()
    return meter.measurement()


def measure_file(path: str | Path, *, measure_true_peak: bool = True) -> tuple[dict, dict]:
    path = Path(path)
    reader = open_audio(path)
    try:
        info = reader.info
        meter = LoudnessMeter(info.sample_rate, measure_true_peak=measure_true_peak, channels=info.channels)
        for block in reader:
            audio = np.asarray(block, dtype=np.float64)
            if audio.ndim == 1:
                audio = audio[:, None]
            meter.push_channels(tuple(np.ascontiguousarray(audio[:, index]) for index in range(audio.shape[1])))
        meter.finish()
        stat = path.stat()
        source = {
            "source_path": str(path.resolve()),
            "source_size": stat.st_size,
            "source_mtime_ns": stat.st_mtime_ns,
            "source_hash": info.sha256,
            "duration_seconds": meter.measurement()["elapsed_seconds"],
            "sample_rate_hz": info.sample_rate,
            "channels": info.channels,
            "channel_layout": meter.layout_name,
            "codec": info.subtype,
            "container": info.format,
            "decoder": info.decoder,
            "bit_depth": info.bit_depth,
        }
        return meter.measurement(), source
    finally:
        reader.close()


def loudness_record(
    measurement: dict,
    source: dict,
    setup: LoudnessSetup,
    *,
    context: str = "file",
    error: str | None = None,
) -> dict:
    interpreted = interpret(measurement, setup, context=context) if measurement else {}
    record = {
        "schema_version": LOUDNESS_SCHEMA_VERSION,
        "analyzer": "mscope",
        "analyzer_version": __version__,
        "implementation": IMPLEMENTATION_ID,
        "analyzed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ok": error is None,
        "error": error,
        **{key: source.get(key) for key in (
            "source_path",
            "source_size",
            "source_mtime_ns",
            "source_hash",
            "duration_seconds",
            "sample_rate_hz",
            "channels",
            "channel_layout",
            "codec",
            "container",
            "decoder",
            "bit_depth",
        )},
        "integrated_lufs": interpreted.get("integrated_lufs"),
        "ungated_lufs": interpreted.get("ungated_lufs"),
        "momentary_max_lufs": interpreted.get("momentary_max_lufs"),
        "shortterm_max_lufs": interpreted.get("short_term_max_lufs"),
        "lra_lu": interpreted.get("lra_lu"),
        "sample_peak_dbfs": interpreted.get("sample_peak_dbfs"),
        "true_peak_dbtp": interpreted.get("true_peak_dbtp"),
        "plr_db": interpreted.get("plr_db"),
        "psr_db": interpreted.get("psr_db"),
        "true_peak_over_0_count": interpreted.get("true_peak_over_0_count"),
        "true_peak_over_minus1_count": interpreted.get("true_peak_over_minus1_count"),
        "true_peak_over_minus2_count": interpreted.get("true_peak_over_minus2_count"),
        "target_lufs": interpreted.get("target_lufs"),
        "target_delta_lu": interpreted.get("target_delta_lu"),
        "compliance_status": interpreted.get("compliance_status"),
        "alignment_status": interpreted.get("alignment_status"),
        "profile": setup.profile_id,
        "true_peak_measured": bool(measurement.get("true_peak_measured")) if measurement else False,
        "measurement": measurement,
        "interpretation": interpreted,
    }
    return record


def analyze_loudness_path(path: str | Path, setup: LoudnessSetup, *, measure_true_peak: bool = True) -> dict:
    try:
        measurement, source = measure_file(path, measure_true_peak=measure_true_peak)
    except Exception as exc:
        stat = Path(path).stat() if Path(path).is_file() else None
        source = {
            "source_path": str(path),
            "source_size": None if stat is None else stat.st_size,
            "source_mtime_ns": None if stat is None else stat.st_mtime_ns,
            "source_hash": None,
        }
        return loudness_record({}, source, setup, error=str(exc))
    return loudness_record(measurement, source, setup)


def format_loudness(record: dict) -> str:
    interpretation = record.get("interpretation") or {}
    profile = interpretation.get("profile") or {}
    criterion = interpretation.get("standard_criterion") or {}
    unit = profile.get("terminology") or "LUFS"
    lines = [
        f"source: {record.get('source_path')}",
        f"duration_seconds: {_num(record.get('duration_seconds'))}",
        f"sample_rate_hz: {record.get('sample_rate_hz')}",
        f"channels: {record.get('channels')}",
        f"channel_layout: {record.get('channel_layout')}",
        f"profile: {profile.get('profile_id')}",
        f"terminology: {unit}",
        f"alignment_{unit.lower()}: {_num(profile.get('alignment_lufs'))}",
        f"alignment_source: {profile.get('alignment_source')}",
        f"meter_reference_lufs: {_num(profile.get('meter_reference_lufs'))}",
        f"display_range: {(profile.get('display_range') or {}).get('name')}",
        f"integrated_{unit.lower()}: {_num(interpretation.get('integrated_lufs'))}",
        f"integrated_lu: {_num(interpretation.get('integrated_relative_lu'))}",
        f"momentary_max_{unit.lower()}: {_num(interpretation.get('momentary_max_lufs'))}",
        f"short_term_max_{unit.lower()}: {_num(interpretation.get('short_term_max_lufs'))}",
        f"lra_lu: {_num(interpretation.get('lra_lu'))}",
        f"sample_peak_dbfs: {_num(interpretation.get('sample_peak_dbfs'))}",
        f"true_peak_dbtp: {_num(interpretation.get('true_peak_dbtp'))}",
        f"plr_db: {_num(interpretation.get('plr_db'))}",
        f"psr_db: {_num(interpretation.get('psr_db'))}",
        f"true_peak_over_0_count: {interpretation.get('true_peak_over_0_count')}",
        f"true_peak_over_minus1_count: {interpretation.get('true_peak_over_minus1_count')}",
        f"true_peak_over_minus2_count: {interpretation.get('true_peak_over_minus2_count')}",
        f"target_delta_lu: {_num(interpretation.get('target_delta_lu'))}",
        f"alignment_status: {interpretation.get('alignment_status')}",
        f"criterion_status: {criterion.get('status')}",
        f"criterion: {criterion.get('reason')}",
        f"implementation: {record.get('implementation')}",
        f"note: {interpretation.get('certification')}",
    ]
    if record.get("error"):
        lines.append(f"error: {record['error']}")
    return "\n".join(lines) + "\n"


def run_loudness_batch(
    root: Path,
    setup: LoudnessSetup,
    *,
    recursive: bool = True,
    include: str = "*.wav,*.flac,*.aiff,*.aif,*.ogg,*.mp3,*.m4a,*.aac",
    exclude: str | None = None,
    workers: int = 1,
    measure_true_peak: bool = True,
    jsonl_path: Path | None = None,
    csv_path: Path | None = None,
    on_result=None,
) -> dict:
    from mscope.analysis.batch import _executor, _shutdown_pool, _terminate_worker_processes

    root = Path(root).resolve()
    files = discover_files(root, recursive, include, exclude)
    journal_path = Path(jsonl_path) if jsonl_path else root / JOURNAL_NAME
    previous = _load_journal(journal_path)
    jobs = []
    records: list[dict] = []
    for audio in files:
        relative = audio.relative_to(root).as_posix()
        cached = previous.get(relative)
        if _reusable(cached, audio, measure_true_peak):
            measurement = cached.get("measurement") or {}
            source = {key: cached.get(key) for key in (
                "source_path", "source_size", "source_mtime_ns", "source_hash",
                "duration_seconds", "sample_rate_hz", "channels", "channel_layout",
                "codec", "container", "decoder", "bit_depth",
            )}
            source["source_path"] = str(audio)
            record = loudness_record(measurement, source, setup)
            record["relative_path"] = relative
            record["skipped"] = True
            records.append(record)
            continue
        jobs.append({"audio": str(audio), "relative_path": relative, "setup": setup.to_dict(), "measure_true_peak": measure_true_peak})
    interrupted = False
    leave = False
    pool = None
    guard = InterruptGuard()
    guard.install()
    done = len(records)
    total = len(files)
    try:
        try:
            if workers <= 1 or len(jobs) <= 1:
                for job in jobs:
                    record = _loudness_job(job)
                    records.append(record)
                    done += 1
                    _append_journal(journal_path, record)
                    if on_result is not None:
                        on_result(record, done, total)
            else:
                pool = _executor(workers)
                futures = [pool.submit(_loudness_job, job) for job in jobs]
                try:
                    from concurrent.futures import as_completed

                    for future in as_completed(futures):
                        record = future.result()
                        records.append(record)
                        done += 1
                        _append_journal(journal_path, record)
                        if on_result is not None:
                            on_result(record, done, total)
                except KeyboardInterrupt:
                    interrupted = True
                    for future in futures:
                        future.cancel()
                    raise
                finally:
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
    finally:
        guard.close()
    records.sort(key=lambda item: item.get("relative_path") or item.get("source_path") or "")
    _write_outputs(journal_path, csv_path, records)
    if interrupted and leave:
        print("state: interrupted", file=sys.stderr)
        print("resume: run the same command again. Finished files stay in the journal.", file=sys.stderr)
        os._exit(130)
    return {
        "root": str(root),
        "journal": str(journal_path),
        "csv": None if csv_path is None else str(csv_path),
        "interrupted": interrupted,
        "summary": summarize(records),
        "records": records,
    }


def _loudness_job(job: dict) -> dict:
    setup = LoudnessSetup.from_dict(job["setup"])
    record = analyze_loudness_path(job["audio"], setup, measure_true_peak=bool(job["measure_true_peak"]))
    record["relative_path"] = job["relative_path"]
    record["skipped"] = False
    return record


def summarize(records: list[dict]) -> dict:
    ok = [row for row in records if row.get("ok")]
    values = [row["integrated_lufs"] for row in ok if isinstance(row.get("integrated_lufs"), (int, float))]
    return {
        "files": len(records),
        "ok": len(ok),
        "failed": sum(1 for row in records if not row.get("ok")),
        "skipped": sum(1 for row in records if row.get("skipped")),
        "integrated_lufs_mean": None if not values else float(sum(values) / len(values)),
        "implementation": IMPLEMENTATION_ID,
    }


def _reusable(cached: dict | None, audio: Path, measure_true_peak: bool) -> bool:
    if not cached or not cached.get("ok") or not cached.get("measurement"):
        return False
    if cached.get("implementation") != IMPLEMENTATION_ID:
        return False
    if bool(cached.get("true_peak_measured")) != bool(measure_true_peak):
        return False
    try:
        stat = audio.stat()
    except OSError:
        return False
    return cached.get("source_size") == stat.st_size and str(cached.get("source_mtime_ns")) == str(stat.st_mtime_ns)


def _load_journal(path: Path) -> dict[str, dict]:
    found: dict[str, dict] = {}
    if not path.is_file():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            import json

            row = json.loads(line)
        except ValueError:
            continue
        relative = row.get("relative_path") or Path(row.get("source_path") or "").name
        found[str(relative)] = row
    return found


def _append_journal(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(_json_line(record) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_outputs(jsonl_path: Path, csv_path: Path | None, records: list[dict]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = jsonl_path.with_name(jsonl_path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(_json_line(record) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, jsonl_path)
    if csv_path is not None:
        _write_csv(csv_path, records)


_CSV_FIELDS = [
    "schema_version",
    "analyzer",
    "analyzer_version",
    "implementation",
    "profile",
    "source_path",
    "source_size",
    "source_mtime_ns",
    "source_hash",
    "duration_seconds",
    "sample_rate_hz",
    "channels",
    "channel_layout",
    "integrated_lufs",
    "ungated_lufs",
    "momentary_max_lufs",
    "shortterm_max_lufs",
    "lra_lu",
    "sample_peak_dbfs",
    "true_peak_dbtp",
    "plr_db",
    "psr_db",
    "true_peak_over_0_count",
    "true_peak_over_minus1_count",
    "true_peak_over_minus2_count",
    "target_lufs",
    "target_delta_lu",
    "compliance_status",
    "alignment_status",
    "ok",
    "error",
]


def _write_csv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            row = {key: record.get(key) for key in _CSV_FIELDS}
            writer.writerow({key: "" if value is None else value for key, value in row.items()})
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _json_line(payload: dict) -> str:
    return json.dumps(sanitize(payload), separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _num(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return str(value)
