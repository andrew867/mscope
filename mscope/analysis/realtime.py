"""Realtime capture loop.

The audio callback only writes the ring buffer. FFT, JSON, and terminal
rendering run on the worker and the UI loop.
"""

from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np

from mscope import SCHEMA_VERSION
from mscope.analysis.engine import StreamingAnalyzer
from mscope.analysis.interrupt import InterruptGuard
from mscope.analysis.interval import IntervalMeter
from mscope.analysis.scbi import compute_scbi_v02, fullband_silent, scbi_compact
from mscope.dsp.low_frequency import LF_DIAGNOSTIC_BANDS, low_frequency_compact, low_frequency_display, low_frequency_report
from mscope.capture.base import AudioSource
from mscope.capture.ring_buffer import RingBuffer
from mscope.dsp.correlation import correlation
from mscope.dsp.fold import HR_FIELDS, mono_fold_report
from mscope.dsp.levels import RollingLevelWindow, attach_band_levels, edge_key
from mscope.dsp.matrix import as_stereo
from mscope.dsp.numbers import db_to_amplitude
from mscope.models.config import AnalysisConfig
from mscope.reports.json_writer import dumps, write_json
from mscope.reports.live_log import LiveLog, timestamp
from mscope.loudness.profiles import cycle_profile, interpret, toggle_display_range
from mscope.ui.formatting import plain_live, plain_report
from mscope.ui.live import display_from_report, render_dashboard

DSP_HOP_SECONDS = 0.1
ROLLING_SECONDS = 3.0
INSTANT_SECONDS = 0.4
# The rolling spectrum is the expensive part of a live frame. Refreshing it
# on every 0.1 s hop re-analyzes about 3 s of audio ten times a second and
# the capture ring falls behind. A few frames a second is enough for the meters.
SNAPSHOT_SECONDS = 0.25
# Audio older than this is discarded instead of being played back late.
LATENCY_SECONDS = 0.5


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
    log_dir: str | None = None,
    log_interval: float = 1.0,
    label: str | None = None,
    log_queue_size: int = 8,
    log_stall_seconds: float = 0.0,
    debug: bool = False,
    loudness_setup=None,
    measure_loudness_true_peak: bool = True,
) -> dict:
    capture.probe()
    ring = RingBuffer(max(int(capture.sample_rate * 4), 8192), capture.channels)
    analyzer = StreamingAnalyzer(
        config,
        capture.sample_rate,
        capture.channels,
        loudness_setup=loudness_setup,
        measure_loudness_true_peak=measure_loudness_true_peak,
        follow_track_boundary=True,
    )
    analyzer.loudness_context = "live"
    display_config = config.with_updates(lufs=False, true_peak=False, include_timeline=False)
    stop = threading.Event()
    state: dict = {"snapshot": _waiting(capture), "scbi_debug": bool(debug)}
    lock = threading.Lock()
    jsonl = open(jsonl_path, "w", encoding="utf-8") if jsonl_path else None
    live_log = None
    if log_dir:
        live_log = LiveLog(
            log_dir,
            label=label,
            source=_source_meta(capture),
            config=config.to_dict(),
            bands=[band.to_dict() for band in config.bands],
            interval_seconds=log_interval,
            queue_size=log_queue_size,
            stall_seconds=log_stall_seconds,
        )
    worker = threading.Thread(
        target=_worker,
        args=(capture, analyzer, ring, display_config, stop, state, lock, jsonl, duration, live_log, log_interval),
        name="mscope-dsp",
        daemon=True,
    )
    refresh = min(10.0, max(4.0, refresh_hz))
    use_rich = pretty or (not plain and sys.stdout.isatty())
    interrupted = False
    terminal = _TerminalInput()
    guard = InterruptGuard()
    guard.install()
    keys = threading.Thread(
        target=_watch_reset,
        args=(stop, state, lock, terminal),
        name="mscope-keys",
        daemon=True,
    )
    try:
        try:
            if live_log is not None:
                live_log.open()
            capture.start(ring)
            keys.start()
            worker.start()
            if use_rich:
                _rich_loop(state, lock, stop, refresh, worker)
            else:
                _plain_loop(state, lock, stop, refresh, worker)
        except KeyboardInterrupt:
            interrupted = True
            stop.set()
        finally:
            stop.set()
            if state.get("interrupted"):
                interrupted = True
            if interrupted:
                guard.arm()
            # Restore the tty before anything that can block. The key thread
            # is a daemon and may be sitting in a read; its own finally is
            # not guaranteed to run.
            terminal.restore()
            _stop_capture(capture)
            if keys.is_alive():
                keys.join(timeout=0.3)
            if worker.is_alive():
                worker.join(timeout=1.0)
            if jsonl is not None:
                jsonl.close()
            if live_log is not None:
                status = "error" if state.get("error") is not None else "interrupted" if interrupted else "complete"
                live_log.close(status, audio_overruns=ring.stats()["overruns"])
        if interrupted:
            print("state: interrupted", file=sys.stderr)
            # The DSP thread owns the analyzer. A report raced against a stuck
            # process() call is how Ctrl-C turns into a hang, so skip it.
            if worker.is_alive():
                return {"interrupted": True}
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
    finally:
        guard.close()


def _worker(capture, analyzer, ring, display_config, stop, state, lock, jsonl, duration, live_log, log_interval) -> None:
    try:
        _worker_loop(capture, analyzer, ring, display_config, stop, state, lock, jsonl, duration, live_log, log_interval)
    except Exception as exc:
        with lock:
            state["error"] = exc
        stop.set()


def _worker_loop(capture, analyzer, ring, display_config, stop, state, lock, jsonl, duration, live_log, log_interval) -> None:
    hop = max(1, int(round(DSP_HOP_SECONDS * capture.sample_rate)))
    history = _History(max(hop, int(round(ROLLING_SECONDS * capture.sample_rate))))
    rolling_levels = RollingLevelWindow(history.capacity)
    instant = max(1, int(round(INSTANT_SECONDS * capture.sample_rate)))
    limit = None if duration is None else int(round(duration * capture.sample_rate))
    meter = None if live_log is None else IntervalMeter(analyzer.config, capture.sample_rate, log_interval)
    started = time.monotonic()
    last_snapshot = 0.0
    backlog_since: float | None = None
    keep = max(hop * 2, int(round(LATENCY_SECONDS * capture.sample_rate)))
    try:
        while not stop.is_set():
            if limit is not None and analyzer.analyzed_samples >= limit:
                stop.set()
                break
            drop, backlog_since = _note_backlog(ring.stats()["size"], keep, time.monotonic(), backlog_since)
            if drop:
                ring.drop_excess(keep)
            block = ring.read(hop, timeout=0.2)
            if block is None:
                _touch_clock(state, lock, ring, time.monotonic() - started)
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
            with lock:
                if state.pop("reset_scbi", False):
                    analyzer.reset_programme()
                    state["scbi_reset_until"] = time.monotonic() + 3.0
                if state.pop("reset_loudness", False) and analyzer.loudness is not None:
                    analyzer.loudness.reset()
                if state.pop("cycle_loudness_profile", False):
                    analyzer.loudness_setup = cycle_profile(analyzer.loudness_setup)
                if state.pop("toggle_loudness_range", False):
                    analyzer.loudness_setup = toggle_display_range(analyzer.loudness_setup)
                loudness_page = bool(state.get("loudness_page"))
            analyzer.process(left, right)
            restart = analyzer.consume_track_restart()
            if restart == "flush":
                history.clear()
                rolling_levels.clear()
                if meter is not None and live_log is not None:
                    last = meter.flush()
                    if last is not None:
                        _offer_interval(live_log, last, analyzer, ring)
            elif restart == "discard" and meter is not None:
                meter.discard()
            rolling_levels.add(analyzer.last_level_hop)
            history.append(left, right)
            now = time.monotonic()
            elapsed = now - started
            if _refresh_display(now, last_snapshot):
                snapshot = _snapshot(
                    history,
                    capture,
                    analyzer,
                    display_config,
                    instant,
                    ring,
                    live_log,
                    rolling_levels,
                    loudness_page,
                    elapsed=elapsed,
                )
                last_snapshot = time.monotonic()
                with lock:
                    snapshot["scbi_reset_until"] = state.get("scbi_reset_until")
                    snapshot["scbi_debug"] = bool(state.get("scbi_debug"))
                    snapshot["fold_detail"] = bool(state.get("fold_detail"))
                    state["snapshot"] = snapshot
            else:
                _touch_clock(state, lock, ring, elapsed)
            if meter is not None and live_log is not None:
                for interval in meter.push(left, right):
                    _offer_interval(live_log, interval, analyzer, ring)
            # The legacy --jsonl timeline stays on this thread. It is not the telemetry log.
            if jsonl is not None:
                for row in analyzer.drain_timeline():
                    jsonl.write(dumps(row))
                jsonl.flush()
            if limit is not None and analyzer.analyzed_samples >= limit:
                stop.set()
                break
    finally:
        if meter is not None and live_log is not None:
            last = meter.flush()
            if last is not None:
                _offer_interval(live_log, last, analyzer, ring)


def _note_backlog(queued: int, keep: int, now: float, since: float | None) -> tuple[bool, float | None]:
    """Drop only after extra audio has already been waiting.

    A capture thread can fill the ring in one burst before the worker starts.
    Discarding that burst on sight would throw away audio that is not late,
    and a finite capture would never reach its duration.
    """
    if queued <= keep:
        return False, None
    if since is None:
        return False, now
    if now - since >= LATENCY_SECONDS:
        return True, None
    return False, since


def _refresh_display(now: float, last_snapshot: float) -> bool:
    """True when the rolling spectrum should be rebuilt. The clock does not wait for this."""
    return last_snapshot <= 0.0 or now - last_snapshot >= SNAPSHOT_SECONDS


def _touch_clock(state: dict, lock: threading.Lock, ring: RingBuffer, elapsed: float) -> None:
    """Keep the session clock and the overrun count moving without rebuilding the meters."""
    with lock:
        snapshot = state.get("snapshot")
        if not isinstance(snapshot, dict):
            return
        snapshot["elapsed"] = elapsed
        snapshot["overruns"] = ring.stats()["overruns"]


def _live_scbi(analyzer, interval: dict):
    """Persistence-aware score when the session has a history, otherwise the interval score."""
    temporal = getattr(analyzer, "temporal", None)
    if temporal is None:
        return interval.get("scbi")
    return temporal.current()


def _offer_interval(live_log: LiveLog, interval: dict, analyzer: StreamingAnalyzer, ring: RingBuffer) -> None:
    """Hand a finished interval to the writer. This does not touch the disk."""
    dropped, errors = live_log.counters()
    record = {
        "schema_version": SCHEMA_VERSION,
        "type": "metrics",
        "timestamp": timestamp(),
        "elapsed_seconds": analyzer.elapsed_seconds,
        "interval_seconds": interval["interval_seconds"],
        "log_interval_seconds": live_log.interval_seconds,
        "sample_accounting": {
            "frames_analyzed_total": analyzer.analyzed_samples,
            "interval_frames": interval["interval_frames"],
            "audio_buffer_overruns_total": ring.stats()["overruns"],
            "telemetry_records_dropped_total": dropped,
            "telemetry_write_errors_total": errors,
        },
        "overall": interval["overall"],
        "bands": interval["bands"],
        "low_frequency": low_frequency_compact(interval.get("low_frequency")),
        "scbi": scbi_compact(_live_scbi(analyzer, interval)),
        "scbi_temporal": None if getattr(analyzer, "temporal", None) is None else analyzer.temporal.compact(),
        "scbi_programme": None if getattr(analyzer, "temporal", None) is None else analyzer.temporal.programme_view(),
        "scbi_now": None if getattr(analyzer, "temporal", None) is None else analyzer.temporal.instant(),
    }
    live_log.offer(record)


def _source_meta(capture: AudioSource) -> dict:
    return {
        "kind": capture.kind,
        "device": capture.description,
        "sample_rate": capture.sample_rate,
        "sample_format": "float32",
        "channels": capture.channels,
    }


def _snapshot(
    history,
    capture,
    analyzer,
    display_config,
    instant: int,
    ring: RingBuffer,
    live_log: LiveLog | None = None,
    rolling_levels: RollingLevelWindow | None = None,
    loudness_page: bool = False,
    *,
    elapsed: float | None = None,
) -> dict:
    left, right = history.last(history.count)
    header = capture.description
    if left.size == 0:
        return _waiting(capture)
    # Levels stay on the session analyzer. Rebuilding them here would filter
    # the whole rolling window on every hop and crowd the capture ring.
    view = StreamingAnalyzer(display_config, capture.sample_rate, capture.channels, track_levels=False)
    view.integration_scope = "window"
    view.channel_mode = analyzer.channel_mode
    view.process(left, right)
    report = view.build_report({"kind": capture.kind, "decoder": "capture", "path": None, "sha256": None})
    shown = analyzer.elapsed_seconds if elapsed is None else float(elapsed)
    model = display_from_report(report, header=header, elapsed=shown, status="LIVE")
    if rolling_levels is not None:
        silence = db_to_amplitude(display_config.silence_dbfs)
        overlay = rolling_levels.report(
            report["analysis"].get("stereo_rms_dbfs"),
            silence_amplitude=silence,
            clip_threshold=display_config.clip_threshold,
        )
        # The view above is spectral only. NOW has to use the same rolling
        # band sums as the table, or the slope and PAHF stay blank while
        # MONO Δ is already on screen. INT stays on the session accumulator.
        window_fold = _window_fold(report, overlay)
        spectral_fold = report.get("mono_fold") or {}
        for key in HR_FIELDS:
            if key in spectral_fold:
                window_fold[key] = spectral_fold[key]
        model["mono_fold"] = window_fold
        for band in model["bands"]:
            extra = overlay.get(edge_key(float(band["low_hz"]), float(band["high_hz"])))
            if extra:
                band.update(extra)
        analysis = report.get("analysis") or {}
        lf_items = []
        for spec in LF_DIAGNOSTIC_BANDS:
            item = {"name": spec.name, "low_hz": spec.low_hz, "high_hz": spec.high_hz}
            extra = overlay.get(edge_key(spec.low_hz, spec.high_hz))
            if extra:
                item.update(extra)
            lf_items.append(item)
        low_frequency = low_frequency_report(
            lf_items,
            analysis.get("stereo_rms_dbfs"),
            analysis.get("stereo_energy"),
        )
        model["low_frequency"] = low_frequency_display(low_frequency)
        fast = compute_scbi_v02(model["bands"], low_frequency, fullband_silent=fullband_silent(analysis))
        model["scbi_fast"] = None if fast is None else fast.get("score")
    else:
        model["low_frequency"] = None
        model["scbi_fast"] = None
    current = None if getattr(analyzer, "temporal", None) is None else analyzer.temporal.current()
    model["scbi"] = None if current is None else current.get("score")
    model["scbi_warming"] = bool(current.get("warming")) if current is not None else False
    model["scbi_temporal"] = None if getattr(analyzer, "temporal", None) is None else analyzer.temporal.compact()
    model["scbi_now"] = None if getattr(analyzer, "temporal", None) is None else analyzer.temporal.instant().get("spectral_character")
    model["scbi_programme"] = None if getattr(analyzer, "temporal", None) is None else analyzer.temporal.programme_view()
    model["scbi_attack"] = None if current is None else {
        "recent_event_strength": current.get("recent_event_strength"),
        "gap_attack_slowdown": current.get("gap_attack_slowdown"),
        "attack_tau_effective": current.get("attack_tau_effective"),
    }
    # A short pause keeps the programme. Once the rolling window is below
    # the silence floor, the live line clears. Two seconds of digital silence
    # restarts the live measurements, so the previous programme does not return.
    window_silent = (report.get("analysis") or {}).get("stereo_rms_dbfs") is None
    if window_silent:
        _clear_programme_readout(model)
    model["scbi_reset_until"] = None
    recent_l, recent_r = history.last(min(instant, history.count))
    model["correlation_instant"] = correlation(recent_l, recent_r)
    model["correlation_rolling"] = report["analysis"].get("correlation")
    model["overruns"] = ring.stats()["overruns"]
    model["logging"] = live_log is not None
    if live_log is None:
        model["telemetry_dropped"] = 0
        model["telemetry_errors"] = 0
    else:
        dropped, errors = live_log.counters()
        model["telemetry_dropped"] = dropped
        model["telemetry_errors"] = errors
    model["mono_fold_programme"] = analyzer.programme_mono_fold()
    if window_silent:
        _blank_fold_readout(model)
    if analyzer.loudness is not None:
        model["loudness"] = interpret(analyzer.loudness.display_measurement(), analyzer.loudness_setup, context="live")
        if window_silent:
            _blank_loudness_readout(model["loudness"])
    model["loudness_page"] = bool(loudness_page)
    return model


def _window_fold(report: dict, levels: dict) -> dict:
    """Window PAHF from the rolling band sums, using the same fold as a file."""
    detail = [dict(item) for item in (report.get("bands") or {}).get("items") or []]
    hypothesis = [dict(item) for item in report.get("hypothesis_bands") or []]
    bass = [dict(item) for item in report.get("bass_coherence") or []]
    for collection in (detail, hypothesis, bass):
        attach_band_levels(collection, levels)
    fold = mono_fold_report(detail, bass, hypothesis)
    fold["pahf_scope"] = "window"
    fold["pahf_origin"] = "original"
    return fold


def _blank_fold_readout(model: dict) -> None:
    """Blank both fold lines. The stored programme waits for the track boundary."""
    model["mono_fold"] = {"pahf": None}
    model["mono_fold_programme"] = {"pahf": None}


def _clear_programme_readout(model: dict) -> None:
    """Blank the live programme line. This does not reset the stored score."""
    model["scbi"] = None
    model["scbi_warming"] = False
    model["scbi_temporal"] = None
    model["scbi_now"] = None
    model["scbi_programme"] = None
    model["scbi_attack"] = None
    model["scbi_fast"] = None


def _blank_loudness_readout(block: dict) -> None:
    """Blank the live loudness numbers. This does not reset the session meter."""
    for key in (
        "momentary_lufs",
        "short_term_lufs",
        "integrated_lufs",
        "integrated_lkfs",
        "integrated_relative_lu",
        "momentary_relative_lu",
        "short_term_relative_lu",
        "momentary_max_lufs",
        "momentary_min_lufs",
        "momentary_min_above_gate_lufs",
        "short_term_max_lufs",
        "short_term_min_lufs",
        "short_term_min_above_gate_lufs",
        "ungated_lufs",
        "relative_gate_lufs",
        "lra_lu",
        "rolling_10s_lufs",
        "rolling_30s_lufs",
        "sample_peak_dbfs",
        "true_peak_dbtp",
        "true_peak_headroom_db",
        "sample_peak_headroom_db",
        "inter_sample_overshoot_db",
        "plr_db",
        "psr_db",
        "loudness_crest_db",
        "target_delta_lu",
        "true_peak_over_0_count",
        "true_peak_over_minus1_count",
        "true_peak_over_minus2_count",
    ):
        block[key] = None
    block["history_momentary_lufs"] = []
    block["momentary_histogram"] = []
    block["short_term_histogram"] = []
    block["alignment_status"] = None
    criterion = block.get("standard_criterion")
    if isinstance(criterion, dict):
        block["standard_criterion"] = {**criterion, "applies": False, "status": None}
    for key, unit in (("sample_peak_per_channel_dbfs", "dbfs"), ("true_peak_per_channel_dbtp", "dbtp")):
        rows = block.get(key)
        if isinstance(rows, list):
            block[key] = [{**row, unit: None} for row in rows]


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
        "stereo_rms_dbfs": None,
        "stereo_peak_dbfs": None,
        "mono_energy_delta_db": None,
        "sample_peak_dbfs": None,
        "crest_factor_db": None,
        "clip_count": 0,
        "flags": [],
        "experimental": None,
        "scbi": None,
        "scbi_warming": False,
        "scbi_temporal": None,
        "scbi_now": None,
        "scbi_reset_until": None,
        "low_frequency": None,
        "overruns": 0,
        "logging": False,
        "telemetry_dropped": 0,
        "telemetry_errors": 0,
    }


class _TerminalInput:
    """Cbreak reader for R, restored with TCSANOW so Ctrl-C cannot block on drain."""

    def __init__(self) -> None:
        self._fd: int | None = None
        self._previous = None
        self._lock = threading.Lock()

    def activate(self) -> bool:
        if not sys.stdin.isatty():
            return False
        try:
            import termios
            import tty
        except ImportError:
            return False
        fd = sys.stdin.fileno()
        try:
            previous = termios.tcgetattr(fd)
        except termios.error:
            return False
        with self._lock:
            self._fd = fd
            self._previous = previous
        try:
            tty.setcbreak(fd, termios.TCSANOW)
        except termios.error:
            self._previous = None
            return False
        return True

    def restore(self) -> None:
        with self._lock:
            previous = self._previous
            fd = self._fd
            self._previous = None
        if previous is None or fd is None:
            return
        try:
            import termios

            termios.tcsetattr(fd, termios.TCSANOW, previous)
        except Exception:
            return

    def read_key(self, timeout: float) -> str | None:
        import select

        fd = self._fd
        if fd is None:
            return None
        try:
            ready, _, _ = select.select([fd], [], [], timeout)
        except (OSError, ValueError):
            return None
        if not ready:
            return None
        try:
            data = os.read(fd, 8)
        except OSError:
            return None
        if not data:
            return None
        text = data.decode("utf-8", errors="ignore")
        return text[:1] if text else None


def _stop_capture(capture, timeout: float = 0.75) -> None:
    """capture.stop() can block inside PortAudio or WASAPI. Do not wait it out."""
    finished = threading.Event()

    def run() -> None:
        try:
            capture.stop()
        except Exception:
            return
        finally:
            finished.set()

    threading.Thread(target=run, name="mscope-capture-stop", daemon=True).start()
    finished.wait(timeout)


def _watch_reset(stop: threading.Event, state: dict, lock: threading.Lock, terminal: _TerminalInput) -> None:
    """Queue a programme reset when the operator presses R. L resets loudness only."""
    if not terminal.activate():
        return
    try:
        while not stop.is_set():
            key = terminal.read_key(0.2)
            if key in {"r", "R"}:
                with lock:
                    state["reset_scbi"] = True
            elif key in {"l", "L"}:
                with lock:
                    state["reset_loudness"] = True
            elif key in {"p", "P"}:
                with lock:
                    state["cycle_loudness_profile"] = True
            elif key == "9":
                with lock:
                    state["toggle_loudness_range"] = True
            elif key in {"o", "O"}:
                with lock:
                    state["loudness_page"] = not bool(state.get("loudness_page"))
            elif key in {"f", "F"}:
                with lock:
                    state["fold_detail"] = not bool(state.get("fold_detail"))
            elif key == "\x03":
                # The byte shows up when ISIG is off. Treat it as Ctrl-C.
                with lock:
                    state["interrupted"] = True
                stop.set()
    finally:
        terminal.restore()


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

    def clear(self) -> None:
        """Drop the rolling window so the next track is not mixed with the previous one."""
        self.left.fill(0.0)
        self.right.fill(0.0)
        self.count = 0
        self.pos = 0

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
