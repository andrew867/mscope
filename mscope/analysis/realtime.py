"""Realtime capture loop.

The audio callback only writes the ring buffer. FFT, JSON, and terminal
rendering run on the worker and the UI loop.
"""

from __future__ import annotations

import sys
import threading
import time

import numpy as np

from mscope.analysis.engine import StreamingAnalyzer
from mscope.capture.base import AudioSource
from mscope.capture.ring_buffer import RingBuffer
from mscope.dsp.correlation import correlation
from mscope.dsp.matrix import as_stereo
from mscope.models.config import AnalysisConfig
from mscope.reports.json_writer import dumps, write_json
from mscope.ui.formatting import plain_live, plain_report
from mscope.ui.live import display_from_report, render_dashboard

DSP_HOP_SECONDS = 0.1
ROLLING_SECONDS = 3.0
INSTANT_SECONDS = 0.4


def run_realtime(
    capture: AudioSource,
    config: AnalysisConfig,
    *,
    duration: float | None = None,
    jsonl_path: str | None = None,
    report_path: str | None = None,
    plain: bool = False,
    pretty: bool = False,
    refresh_hz: float = 8.0,
) -> dict:
    capture.probe()
    ring = RingBuffer(max(int(capture.sample_rate * 4), 8192), capture.channels)
    analyzer = StreamingAnalyzer(config, capture.sample_rate, capture.channels)
    display_config = config.with_updates(lufs=False, true_peak=False, include_timeline=False)
    stop = threading.Event()
    state: dict = {"snapshot": _waiting(capture)}
    lock = threading.Lock()
    jsonl = open(jsonl_path, "w", encoding="utf-8") if jsonl_path else None
    worker = threading.Thread(
        target=_worker,
        args=(capture, analyzer, ring, display_config, stop, state, lock, jsonl, duration),
        name="mscope-dsp",
        daemon=True,
    )
    refresh = min(10.0, max(4.0, refresh_hz))
    use_rich = pretty or (not plain and sys.stdout.isatty())
    try:
        capture.start(ring)
        worker.start()
        if use_rich:
            _rich_loop(state, lock, stop, refresh, worker)
        else:
            _plain_loop(state, lock, stop, refresh, worker)
    except KeyboardInterrupt:
        stop.set()
    finally:
        stop.set()
        capture.stop()
        if worker.is_alive():
            worker.join(timeout=5)
        if jsonl is not None:
            jsonl.close()
    if state.get("error") is not None:
        raise state["error"]
    stats = ring.stats()
    source = {
        "kind": capture.kind,
        "path": None,
        "filename": None,
        "sha256": None,
        "sample_rate": capture.sample_rate,
        "channels": capture.channels,
        "decoder": "capture",
        "subtype": None,
        "format": capture.host_api,
        "bit_depth": None,
        "device": capture.description,
        "device_index": getattr(capture, "device_index", None),
        "overruns": stats["overruns"],
        "status_count": stats["status_count"],
    }
    report = analyzer.build_report(source)
    if report_path:
        write_json(report_path, report)
        report["report_path"] = str(report_path)
    _print_final(report, plain or not use_rich)
    return report


def _worker(capture, analyzer, ring, display_config, stop, state, lock, jsonl, duration) -> None:
    try:
        _worker_loop(capture, analyzer, ring, display_config, stop, state, lock, jsonl, duration)
    except Exception as exc:
        with lock:
            state["error"] = exc
        stop.set()


def _worker_loop(capture, analyzer, ring, display_config, stop, state, lock, jsonl, duration) -> None:
    hop = max(1, int(round(DSP_HOP_SECONDS * capture.sample_rate)))
    history = _History(max(hop, int(round(ROLLING_SECONDS * capture.sample_rate))))
    instant = max(1, int(round(INSTANT_SECONDS * capture.sample_rate)))
    limit = None if duration is None else int(round(duration * capture.sample_rate))
    while not stop.is_set():
        if limit is not None and analyzer.analyzed_samples >= limit:
            stop.set()
            break
        block = ring.read(hop, timeout=0.2)
        if block is None:
            continue
        left, right, mode = as_stereo(np.asarray(block, dtype=np.float64))
        if limit is not None:
            remaining = limit - analyzer.analyzed_samples
            if remaining <= 0:
                stop.set()
                break
            if left.shape[0] > remaining:
                left = left[:remaining]
                right = right[:remaining]
        analyzer.channel_mode = mode
        analyzer.process(left, right)
        history.append(left, right)
        snapshot = _snapshot(history, capture, analyzer, display_config, instant, ring)
        with lock:
            state["snapshot"] = snapshot
        if jsonl is not None:
            for row in analyzer.drain_timeline():
                jsonl.write(dumps(row))
            jsonl.flush()
        if limit is not None and analyzer.analyzed_samples >= limit:
            stop.set()
            break


def _snapshot(history, capture, analyzer, display_config, instant: int, ring: RingBuffer) -> dict:
    left, right = history.last(history.count)
    header = capture.description
    if left.size == 0:
        return _waiting(capture)
    view = StreamingAnalyzer(display_config, capture.sample_rate, capture.channels)
    view.channel_mode = analyzer.channel_mode
    view.process(left, right)
    report = view.build_report({"kind": capture.kind, "decoder": "capture", "path": None, "sha256": None})
    model = display_from_report(report, header=header, elapsed=analyzer.elapsed_seconds, status="LIVE")
    recent_l, recent_r = history.last(min(instant, history.count))
    model["correlation_instant"] = correlation(recent_l, recent_r)
    model["correlation_rolling"] = report["analysis"].get("correlation")
    model["overruns"] = ring.stats()["overruns"]
    return model


def _waiting(capture) -> dict:
    return {
        "header": getattr(capture, "description", None) or "waiting for audio",
        "elapsed": 0.0,
        "status": "LIVE",
        "mid_percent": None,
        "side_percent": None,
        "side_mid_db": None,
        "correlation": None,
        "correlation_instant": None,
        "correlation_rolling": None,
        "bands": [],
        "left_rms_dbfs": None,
        "right_rms_dbfs": None,
        "mid_rms_dbfs": None,
        "side_rms_dbfs": None,
        "sample_peak_dbfs": None,
        "crest_factor_db": None,
        "clip_count": 0,
        "flags": [],
        "experimental": None,
        "overruns": 0,
    }


def _rich_loop(state, lock, stop, refresh: float, worker: threading.Thread) -> None:
    from rich.live import Live
    from rich.panel import Panel

    with Live(Panel("waiting for audio"), refresh_per_second=refresh, screen=False) as live:
        while not stop.is_set():
            if not worker.is_alive():
                stop.set()
                break
            with lock:
                snapshot = dict(state["snapshot"])
            live.update(render_dashboard(snapshot))
            time.sleep(1.0 / refresh)


def _plain_loop(state, lock, stop, refresh: float, worker: threading.Thread) -> None:
    while not stop.is_set():
        if not worker.is_alive():
            stop.set()
            break
        with lock:
            snapshot = dict(state["snapshot"])
        print(plain_live(snapshot), flush=True)
        time.sleep(1.0 / refresh)


def _print_final(report: dict, plain: bool) -> None:
    text = plain_report(report)
    if report.get("report_path"):
        text += f"report: {report['report_path']}\n"
    if plain or not sys.stdout.isatty():
        sys.stdout.write(text)
    else:
        from rich.console import Console

        Console().print(render_dashboard(display_from_report(
            report,
            header=report["source"].get("device") or "session",
            status="DONE",
        )))
        sys.stdout.write(text)


class _History:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.left = np.zeros(capacity, dtype=np.float64)
        self.right = np.zeros(capacity, dtype=np.float64)
        self.count = 0
        self.pos = 0

    def append(self, left: np.ndarray, right: np.ndarray) -> None:
        count = int(left.shape[0])
        if count <= 0:
            return
        if count >= self.capacity:
            self.left[:] = left[-self.capacity :]
            self.right[:] = right[-self.capacity :]
            self.count = self.capacity
            self.pos = 0
            return
        first = min(count, self.capacity - self.pos)
        self.left[self.pos : self.pos + first] = left[:first]
        self.right[self.pos : self.pos + first] = right[:first]
        remain = count - first
        if remain:
            self.left[:remain] = left[first:]
            self.right[:remain] = right[first:]
        self.pos = (self.pos + count) % self.capacity
        self.count = min(self.capacity, self.count + count)

    def last(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        count = min(int(count), self.count)
        if count <= 0:
            return np.zeros(0), np.zeros(0)
        start = (self.pos - count) % self.capacity
        if start + count <= self.capacity:
            return self.left[start : start + count].copy(), self.right[start : start + count].copy()
        head = self.capacity - start
        return (
            np.concatenate((self.left[start:], self.left[: count - head])),
            np.concatenate((self.right[start:], self.right[: count - head])),
        )
