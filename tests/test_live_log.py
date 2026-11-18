"""Live telemetry stays off the capture path and survives Ctrl-C."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from mscope.capture.ring_buffer import RingBuffer
from mscope.reports.live_log import LiveLog, session_slug


def _record(index: int) -> dict:
    return {
        "schema_version": "1.0",
        "type": "metrics",
        "timestamp": "2026-11-17T22:13:27.000Z",
        "elapsed_seconds": float(index),
        "interval_seconds": 1.0,
        "sample_accounting": {
            "frames_analyzed_total": index,
            "audio_buffer_overruns_total": 0,
            "telemetry_records_dropped_total": 0,
            "telemetry_write_errors_total": 0,
        },
        "overall": {"mid_percent": 100.0, "stereo_rms_dbfs": -20.0},
        "bands": [],
    }


def _lines(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    assert text == "" or text.endswith("\n")
    rows = []
    for line in text.splitlines():
        assert line.strip()
        rows.append(json.loads(line))
    return rows


def test_log_dir_is_required_for_a_label():
    from mscope.cli.main import main
    from tests.test_cli import run

    assert "--log-dir" in run("loopback", "--help").stdout
    assert main(["loopback", "--label", "SXM Classic Vinyl"]) == 2
    assert main(["live", "--log-dir", "logs", "--log-interval", "0"]) == 2


def test_label_slug_is_a_filename():
    assert session_slug("SXM Classic Vinyl") == "sxm-classic-vinyl"
    assert session_slug("  ") == "session"


def test_slow_writer_drops_telemetry_without_audio_overruns(tmp_path):
    log = LiveLog(
        tmp_path,
        label="stress",
        source={"kind": "test", "device": "buffer", "sample_rate": 48000, "sample_format": "float32", "channels": 2},
        config={},
        bands=[],
        interval_seconds=1.0,
        queue_size=1,
        stall_seconds=0.2,
    )
    log.open()
    ring = RingBuffer(2048, 2)
    stop = threading.Event()
    block = np.zeros((256, 2), dtype=np.float32)

    def callback() -> None:
        next_tick = time.perf_counter()
        while not stop.is_set():
            ring.write(block)
            next_tick += 0.002
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)

    producer = threading.Thread(target=callback)
    producer.start()
    offers = 0
    started = time.perf_counter()
    try:
        while time.perf_counter() - started < 0.45:
            audio = ring.read(256, timeout=0.05)
            if audio is None:
                continue
            log.offer(_record(offers))
            offers += 1
        elapsed = time.perf_counter() - started
    finally:
        stop.set()
        producer.join(timeout=2)
    dropped, errors = log.counters()
    log.close("complete", audio_overruns=ring.stats()["overruns"])
    assert offers > 30
    assert elapsed < 1.0
    assert dropped > 0
    assert ring.stats()["overruns"] == 0
    assert errors == 0
    session = json.loads((log.directory / "session.json").read_text(encoding="utf-8"))
    assert session["status"] == "complete"
    assert session["counters"]["telemetry_records_dropped"] == dropped
    assert session["counters"]["audio_buffer_overruns"] == 0
    for row in _lines(log.metrics_path):
        assert row["type"] == "metrics"


def test_ctrl_c_flushes_complete_jsonl_and_marks_the_session_interrupted(tmp_path):
    script = tmp_path / "live_ctrlc.py"
    script.write_text(
        "\n".join(
            [
                "import sys",
                "import time",
                "import numpy as np",
                "from mscope.analysis.realtime import run_realtime",
                "from mscope.models.config import AnalysisConfig",
                "class Source:",
                "    def __init__(self):",
                "        self.sample_rate = 48000",
                "        self.channels = 2",
                "        self.description = 'buffer'",
                "        self.host_api = 'test'",
                "        self.kind = 'live'",
                "        self._stop = __import__('threading').Event()",
                "        self._thread = None",
                "    def probe(self):",
                "        return None",
                "    def start(self, ring):",
                "        def run():",
                "            block = np.zeros((1024, 2), dtype=np.float32)",
                "            while not self._stop.is_set():",
                "                ring.write(block)",
                "                time.sleep(0.01)",
                "        self._thread = __import__('threading').Thread(target=run)",
                "        self._thread.start()",
                "    def stop(self):",
                "        self._stop.set()",
                "        if self._thread is not None:",
                "            self._thread.join()",
                "config = AnalysisConfig(fft_size=2048, lufs=False, true_peak=False, include_timeline=False, experimental_index=False)",
                "run_realtime(Source(), config, plain=True, refresh_hz=8, log_dir=sys.argv[1], log_interval=0.25, label='ctrl-c fixture')",
                "",
            ]
        ),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    env["OMP_NUM_THREADS"] = "1"
    log_dir = tmp_path / "logs"
    proc = subprocess.Popen(
        [sys.executable, str(script), str(log_dir)],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 8
        metrics = None
        while time.monotonic() < deadline:
            found = list(log_dir.glob("*/metrics.jsonl"))
            if found and found[0].stat().st_size > 0:
                metrics = found[0]
                if len(metrics.read_text(encoding="utf-8").splitlines()) >= 2:
                    break
            time.sleep(0.05)
        assert metrics is not None and metrics.stat().st_size > 0
        os.kill(proc.pid, signal.SIGINT)
        stdout, stderr = proc.communicate(timeout=8)
    finally:
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
    assert proc.returncode == 0, stderr
    assert "state: interrupted" in stderr
    assert "Traceback" not in stderr
    assert "Traceback" not in stdout
    session_path = metrics.parent / "session.json"
    session = json.loads(session_path.read_text(encoding="utf-8"))
    assert session["status"] == "interrupted"
    assert session["ended_at"]
    assert session["label"] == "ctrl-c fixture"
    assert session["flush_completed"] is True
    rows = _lines(metrics)
    assert len(rows) >= 2
    assert all(row["type"] == "metrics" and row["interval_seconds"] > 0 for row in rows)


def test_ctrl_c_returns_when_capture_stop_blocks(tmp_path):
    script = tmp_path / "live_stop_blocks.py"
    script.write_text(
        "\n".join(
            [
                "import sys",
                "import time",
                "import numpy as np",
                "from mscope.analysis.realtime import run_realtime",
                "from mscope.models.config import AnalysisConfig",
                "class Source:",
                "    def __init__(self):",
                "        self.sample_rate = 48000",
                "        self.channels = 2",
                "        self.description = 'buffer'",
                "        self.host_api = 'test'",
                "        self.kind = 'live'",
                "        self._stop = __import__('threading').Event()",
                "        self._thread = None",
                "    def probe(self):",
                "        return None",
                "    def start(self, ring):",
                "        def run():",
                "            block = np.zeros((1024, 2), dtype=np.float32)",
                "            while not self._stop.is_set():",
                "                ring.write(block)",
                "                time.sleep(0.01)",
                "        self._thread = __import__('threading').Thread(target=run, daemon=True)",
                "        self._thread.start()",
                "    def stop(self):",
                "        time.sleep(30)",
                "config = AnalysisConfig(fft_size=2048, lufs=False, true_peak=False, include_timeline=False, experimental_index=False)",
                "run_realtime(Source(), config, plain=True, refresh_hz=8, log_dir=sys.argv[1], log_interval=0.25, label='blocked stop')",
                "",
            ]
        ),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    env["OMP_NUM_THREADS"] = "1"
    log_dir = tmp_path / "logs"
    proc = subprocess.Popen(
        [sys.executable, str(script), str(log_dir)],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 8
        metrics = None
        while time.monotonic() < deadline:
            found = list(log_dir.glob("*/metrics.jsonl"))
            if found and found[0].stat().st_size > 0:
                metrics = found[0]
                break
            time.sleep(0.05)
        assert metrics is not None
        os.kill(proc.pid, signal.SIGINT)
        stdout, stderr = proc.communicate(timeout=4)
    finally:
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
    assert proc.returncode == 0, stderr
    assert "state: interrupted" in stderr
    assert "Traceback" not in stderr
    session = json.loads((metrics.parent / "session.json").read_text(encoding="utf-8"))
    assert session["status"] == "interrupted"
