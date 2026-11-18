"""Append-only live telemetry.

The DSP thread builds a plain dict and calls ``offer``. That call only tries
a non-blocking queue put. A dedicated writer thread owns the JSONL file.
A full queue drops the record and increments ``telemetry_records_dropped``.
It does not wait, and it does not touch the capture callback.
"""

from __future__ import annotations

import json
import queue
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from mscope import ANALYZER_NAME, SCHEMA_VERSION, __version__
from mscope.buildinfo import build_info
from mscope.analysis.scbi import scbi_v031_metadata
from mscope.dsp.levels import BAND_FILTER_ORDER
from mscope.dsp.numbers import sanitize
from mscope.reports.json_writer import write_json

_END = object()
_SLUG = re.compile(r"[^a-z0-9]+")


def timestamp(moment: datetime | None = None) -> str:
    moment = moment or datetime.now(timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def session_slug(label: str | None) -> str:
    text = _SLUG.sub("-", (label or "").strip().lower()).strip("-")
    return (text[:48] or "session").strip("-") or "session"


class LiveLog:
    def __init__(
        self,
        log_dir: str | Path,
        *,
        label: str | None,
        source: dict,
        config: dict,
        bands: list[dict],
        interval_seconds: float,
        queue_size: int = 8,
        stall_seconds: float = 0.0,
    ) -> None:
        self.label = label
        self.interval_seconds = float(interval_seconds)
        self.source = dict(source)
        self.config = config
        self.bands = bands
        self.scbi = scbi_v031_metadata()
        self.session_id = uuid.uuid4().hex
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        root = Path(log_dir)
        directory = root / f"{stamp}-{session_slug(label)}"
        suffix = 2
        while directory.exists():
            directory = root / f"{stamp}-{session_slug(label)}-{suffix}"
            suffix += 1
        self.directory = directory
        self.session_path = directory / "session.json"
        self.metrics_path = directory / "metrics.jsonl"
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(queue_size)))
        self._stall = float(stall_seconds)
        self._lock = threading.Lock()
        self.dropped = 0
        self.write_errors = 0
        self.written = 0
        self._handle = None
        self._closed = False
        self._started = timestamp()
        self._thread = threading.Thread(target=self._run, name="mscope-telemetry", daemon=True)

    def open(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._handle = self.metrics_path.open("ab", buffering=0)
        self._write_session(status="running", ended_at=None, audio_overruns=0, flush_completed=False)
        self._thread.start()

    def offer(self, record: dict) -> bool:
        """Queue one record. Never blocks. Returns False when the record is dropped."""
        if self._closed:
            with self._lock:
                self.dropped += 1
            return False
        try:
            self._queue.put_nowait(record)
            return True
        except queue.Full:
            with self._lock:
                self.dropped += 1
            return False

    def counters(self) -> tuple[int, int]:
        with self._lock:
            return self.dropped, self.write_errors

    def close(self, status: str, *, audio_overruns: int = 0) -> None:
        if self._closed:
            return
        self._closed = True
        if self._thread.is_alive():
            try:
                self._queue.put(_END, timeout=1.0)
            except queue.Full:
                with self._lock:
                    self.dropped += 1
            self._thread.join(timeout=2.0)
        if not self._thread.is_alive():
            handle = self._handle
            self._handle = None
            if handle is not None:
                try:
                    handle.flush()
                    handle.close()
                except OSError:
                    with self._lock:
                        self.write_errors += 1
        self._write_session(
            status=status,
            ended_at=timestamp(),
            audio_overruns=audio_overruns,
            flush_completed=not self._thread.is_alive(),
        )

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is _END:
                    return
                self._write_line(item)
            finally:
                self._queue.task_done()

    def _write_line(self, record: dict) -> None:
        if self._stall > 0:
            time.sleep(self._stall)
        handle = self._handle
        if handle is None:
            with self._lock:
                self.write_errors += 1
            return
        try:
            line = json.dumps(sanitize(record), ensure_ascii=False, separators=(",", ":")) + "\n"
            handle.write(line.encode("utf-8"))
            handle.flush()
        except Exception:
            with self._lock:
                self.write_errors += 1
            return
        with self._lock:
            self.written += 1

    def _write_session(self, *, status: str, ended_at: str | None, audio_overruns: int, flush_completed: bool) -> None:
        with self._lock:
            dropped = self.dropped
            errors = self.write_errors
            written = self.written
        payload = {
            "schema_version": SCHEMA_VERSION,
            "session_id": self.session_id,
            "started_at": self._started,
            "ended_at": ended_at,
            "status": status,
            "label": self.label,
            "log_interval_seconds": self.interval_seconds,
            "source": self.source,
            "analyzer": {"name": ANALYZER_NAME, "version": __version__},
            "build": build_info(),
            "config": self.config,
            "bands": self.bands,
            "scbi": self.scbi,
            "levels": {
                "filter": "butterworth",
                "order": BAND_FILTER_ORDER,
                "form": "sos",
                "crest_factor_db": "stereo_peak_dbfs - stereo_rms_dbfs",
                "relative_band_level_db": "band_stereo_rms_dbfs - fullband_stereo_rms_dbfs",
                "mono_energy_delta_db": "10 * log10(E_M / stereo_energy)",
                "mid_side_percent": "Welch one-sided power spectrum, same definition as a file report",
                "absolute_levels": "time-domain bandpass of every sample in that logging interval",
                "tui": "The live display stays a 3 second rolling window. It is not these interval records.",
            },
            "counters": {
                "metrics_records": written,
                "audio_buffer_overruns": int(audio_overruns),
                "telemetry_records_dropped": dropped,
                "telemetry_write_errors": errors,
            },
            "flush_completed": flush_completed,
        }
        try:
            write_json(self.session_path, payload)
        except OSError:
            with self._lock:
                self.write_errors += 1
