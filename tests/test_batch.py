import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from mscope.analysis import batch as batch_module
from mscope.analysis.batch import run_batch, status_path_for
from mscope.analysis.file import analyze_file
from mscope.models.config import AnalysisConfig
from tests.signals import mono_bass
from tests.test_cli import run


def _config() -> AnalysisConfig:
    return AnalysisConfig(fft_size=2048, lufs=False, include_timeline=False)


def test_default_reports_sit_beside_the_status_file(tmp_path):
    root = tmp_path / "Audio"
    album = root / "Artist" / "Album"
    album.mkdir(parents=True)
    mono_bass(album / "song.wav", seconds=0.3)
    proc = run(
        "batch",
        str(root),
        "--workers",
        "1",
        "--fft-size",
        "2048",
        "--no-lufs",
        "--no-timeline",
        "--quiet",
    )
    assert proc.returncode == 0, proc.stderr
    status_path = root / "mscope.status.json"
    report = root / "mscope" / "Artist" / "Album" / "song.wav.mscope.json"
    assert status_path.is_file()
    assert report.is_file()
    assert (root / "mscope" / "mscope-summary.json").is_file()
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["kind"] == "batch_status"
    assert status["state"] == "complete"
    assert Path(status["report_dir"]) == (root / "mscope").resolve()
    assert status["files"]["Artist/Album/song.wav"]["state"] == "ok"
    assert f"status: {status_path.resolve()}" in proc.stdout


def test_local_report_dir_keeps_status_on_the_source_and_skips(tmp_path):
    root = tmp_path / "share" / "Audio"
    root.mkdir(parents=True)
    audio = root / "song.wav"
    mono_bass(audio, seconds=0.3)
    local = tmp_path / "local-reports"
    flags = [
        "--report-dir",
        str(local),
        "--workers",
        "1",
        "--fft-size",
        "2048",
        "--no-lufs",
        "--no-timeline",
    ]
    first = run("batch", str(root), *flags)
    assert first.returncode == 0, first.stderr
    assert (root / "mscope.status.json").is_file()
    assert not (root / "mscope").exists()
    report = local / "song.wav.mscope.json"
    stamp = json.loads(report.read_text(encoding="utf-8"))["analyzed_at"]
    assert "SKIP" not in first.stderr
    assert "NEW" in first.stderr

    second = run("batch", str(root), *flags)
    assert second.returncode == 0, second.stderr
    assert "SKIP" in second.stderr
    assert json.loads(report.read_text(encoding="utf-8"))["analyzed_at"] == stamp
    status = json.loads((root / "mscope.status.json").read_text(encoding="utf-8"))
    assert status["counts"]["skipped"] == 1
    assert status["counts"]["pending"] == 0
    assert Path(status["files"]["song.wav"]["report"]) == report.resolve()

    stat = audio.stat()
    os.utime(audio, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    changed = run("batch", str(root), *flags)
    assert "SKIP" not in changed.stderr
    assert json.loads(report.read_text(encoding="utf-8"))["analyzed_at"]

    overwritten = run("batch", str(root), *flags, "--overwrite")
    assert overwritten.returncode == 0, overwritten.stderr
    assert "SKIP" not in overwritten.stderr
    final = json.loads((root / "mscope.status.json").read_text(encoding="utf-8"))
    assert final["files"]["song.wav"]["skipped"] is False


def test_dry_run_does_not_write_the_status_file(tmp_path):
    root = tmp_path / "Audio"
    root.mkdir()
    mono_bass(root / "song.wav", seconds=0.2)
    proc = run("batch", str(root), "--dry-run")
    assert proc.returncode == 0, proc.stderr
    assert f"status: {root.resolve() / 'mscope.status.json'}" in proc.stdout
    assert f"report_dir: {root.resolve() / 'mscope'}" in proc.stdout
    assert not (root / "mscope.status.json").exists()
    assert not (root / "mscope").exists()


def test_an_older_formula_is_analyzed_again(tmp_path):
    root = tmp_path / "Audio"
    root.mkdir()
    mono_bass(root / "song.wav", seconds=0.2)
    config = _config()
    first = run_batch(root, config, workers=1, recursive=False)
    assert first["results"][0]["skipped"] is False
    status_path = status_path_for(root)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    entry = status["files"]["song.wav"]
    assert entry["formula_version"] == "0.1.0"
    assert entry["analyzer_version"] == "0.1.0"
    assert entry["audio_fingerprint"]
    assert entry["canonical_path"]
    assert entry["size"]
    assert entry["mtime_ns"]
    assert entry["configuration_hash"] == config.hash()
    assert entry["report"]
    assert entry["error"] is None
    assert status["configuration"]["fft_size"] == 2048
    entry["formula_version"] = "0.0.0"
    status_path.write_text(json.dumps(status), encoding="utf-8")
    journal_path = status_path.with_name("mscope.status.jsonl")
    journal_lines = []
    for line in journal_path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        item["formula_version"] = "0.0.0"
        journal_lines.append(json.dumps(item))
    journal_path.write_text("\n".join(journal_lines) + "\n", encoding="utf-8")
    second = run_batch(root, config, workers=1, recursive=False)
    assert second["results"][0]["skipped"] is False
    rewritten = json.loads(status_path.read_text(encoding="utf-8"))
    assert rewritten["files"]["song.wav"]["formula_version"] == "0.1.0"


def test_stopping_on_a_new_track_does_not_forget_finished_ones(tmp_path, monkeypatch):
    root = tmp_path / "Audio"
    root.mkdir()
    mono_bass(root / "b.wav", seconds=0.2)
    assert run_batch(root, _config(), workers=1, recursive=False)["interrupted"] is False
    mono_bass(root / "a.wav", seconds=0.2)

    def stop_immediately(path, config, relative_path=None):
        raise KeyboardInterrupt

    monkeypatch.setattr("mscope.analysis.batch.analyze_file", stop_immediately)
    stopped = run_batch(root, _config(), workers=1, recursive=False)
    assert stopped["interrupted"] is True
    status = json.loads(status_path_for(root).read_text(encoding="utf-8"))
    assert status["files"]["b.wav"]["state"] == "ok"
    assert status["files"]["a.wav"]["state"] == "pending"


def test_interruption_keeps_finished_tracks_and_the_next_run_skips_them(tmp_path, monkeypatch):
    root = tmp_path / "Audio"
    root.mkdir()
    mono_bass(root / "a.wav", seconds=0.25)
    mono_bass(root / "b.wav", seconds=0.25)
    seen = {"n": 0}

    def stop_on_second(path, config, relative_path=None):
        seen["n"] += 1
        if seen["n"] >= 2:
            raise KeyboardInterrupt
        return analyze_file(path, config, relative_path=relative_path)

    monkeypatch.setattr("mscope.analysis.batch.analyze_file", stop_on_second)
    stopped = run_batch(root, _config(), workers=1, recursive=False)
    assert stopped["interrupted"] is True
    status = json.loads(status_path_for(root).read_text(encoding="utf-8"))
    assert status["state"] == "interrupted"
    assert status["files"]["a.wav"]["state"] == "ok"
    assert status["files"]["b.wav"]["state"] == "pending"
    assert (root / "mscope" / "a.wav.mscope.json").is_file()
    assert not (root / "mscope" / "b.wav.mscope.json").exists()

    monkeypatch.undo()
    continued = run_batch(root, _config(), workers=1, recursive=False)
    assert continued["interrupted"] is False
    by_name = {item["relative_path"]: item for item in continued["results"]}
    assert by_name["a.wav"]["skipped"] is True
    assert by_name["b.wav"]["ok"] is True
    assert by_name["b.wav"]["skipped"] is False
    finished = json.loads(status_path_for(root).read_text(encoding="utf-8"))
    assert finished["state"] == "complete"
    assert finished["files"]["a.wav"]["state"] == "ok"
    assert finished["files"]["b.wav"]["state"] == "ok"
    assert finished["counts"]["pending"] == 0


def test_a_stale_snapshot_still_skips_a_journaled_track(tmp_path):
    root = tmp_path / "Audio"
    root.mkdir()
    mono_bass(root / "song.wav", seconds=0.2)
    config = _config()
    first = run_batch(root, config, workers=1, recursive=False)
    assert first["results"][0]["skipped"] is False
    status_path = status_path_for(root)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    finished = status["files"]["song.wav"]
    status["files"]["song.wav"] = {
        "state": "pending",
        "path": finished["path"],
        "report": finished["report"],
    }
    status_path.write_text(json.dumps(status), encoding="utf-8")
    second = run_batch(root, config, workers=1, recursive=False)
    assert second["results"][0]["skipped"] is True


def test_the_status_snapshot_is_rewritten_at_the_boundaries(tmp_path, monkeypatch):
    root = tmp_path / "Audio"
    root.mkdir()
    mono_bass(root / "a.wav", seconds=0.2)
    mono_bass(root / "b.wav", seconds=0.2)
    writes = {"n": 0}
    original = batch_module._write_status

    def counting(path, status):
        writes["n"] += 1
        return original(path, status)

    monkeypatch.setattr(batch_module, "_write_status", counting)
    batch = run_batch(root, _config(), workers=1, recursive=False)
    assert batch["interrupted"] is False
    assert writes["n"] == 2
    journal = status_path_for(root).with_name("mscope.status.jsonl")
    lines = [line for line in journal.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert {json.loads(line)["relative_path"] for line in lines} == {"a.wav", "b.wav"}


def test_ctrl_c_stops_worker_processes(tmp_path):
    root = tmp_path / "Audio"
    root.mkdir()
    for name in ("a.wav", "b.wav", "c.wav", "d.wav"):
        mono_bass(root / name, seconds=0.2)
    script = tmp_path / "hang_batch.py"
    script.write_text(
        "\n".join(
            [
                "import multiprocessing as mp",
                "import sys",
                "import time",
                "from pathlib import Path",
                "mp.set_start_method('fork', force=True)",
                "from mscope.analysis import batch as batch_module",
                "from mscope.analysis.batch import run_batch",
                "from mscope.models.config import AnalysisConfig",
                "def hang(path, config, relative_path=None):",
                "    time.sleep(60)",
                "    raise RuntimeError('worker kept running after interrupt')",
                "batch_module.analyze_file = hang",
                "result = run_batch(Path(sys.argv[1]), AnalysisConfig(fft_size=2048, lufs=False, include_timeline=False), workers=2, recursive=False)",
                "raise SystemExit(130 if result['interrupted'] else 0)",
                "",
            ]
        ),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.Popen(
        [sys.executable, str(script), str(root)],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10
        workers = []
        while time.monotonic() < deadline:
            workers = [pid for pid in _descendant_pids(proc.pid) if _cmdline_contains(pid, "hang_batch.py")]
            if len(workers) >= 2:
                break
            time.sleep(0.05)
        assert len(workers) >= 2, "worker processes did not start"
        os.killpg(proc.pid, signal.SIGINT)
        try:
            stdout, stderr = proc.communicate(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate(timeout=5)
            raise AssertionError("batch kept running after Ctrl-C")
        assert proc.returncode == 130, stderr or stdout
        assert "state: interrupted" in stderr
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and any(_pid_alive(pid) for pid in workers):
            time.sleep(0.05)
        alive = [pid for pid in workers if _pid_alive(pid)]
        assert alive == []
        status = json.loads((root / "mscope.status.json").read_text(encoding="utf-8"))
        assert status["state"] == "interrupted"
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)


def test_ctrl_c_does_not_wait_for_thread_pool_workers(tmp_path):
    """Windows batch uses threads. shutdown(wait=True) would sit until time.sleep returns."""
    root = tmp_path / "Audio"
    root.mkdir()
    for name in ("a.wav", "b.wav", "c.wav", "d.wav"):
        mono_bass(root / name, seconds=0.2)
    script = tmp_path / "hang_threads.py"
    script.write_text(
        "\n".join(
            [
                "import sys",
                "import time",
                "from pathlib import Path",
                "import mscope.analysis.batch as batch_module",
                "from mscope.analysis.batch import run_batch",
                "from mscope.models.config import AnalysisConfig",
                "def hang(path, config, relative_path=None):",
                "    time.sleep(60)",
                "    raise RuntimeError('worker kept running after interrupt')",
                "batch_module.analyze_file = hang",
                "batch_module._executor = lambda workers: batch_module._DaemonThreadPoolExecutor(max_workers=workers, thread_name_prefix='mscope-batch')",
                "result = run_batch(Path(sys.argv[1]), AnalysisConfig(fft_size=2048, lufs=False, include_timeline=False), workers=2, recursive=False)",
                "raise SystemExit(130 if result['interrupted'] else 0)",
                "",
            ]
        ),
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.Popen(
        [sys.executable, str(script), str(root)],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            if (root / "mscope.status.json").is_file():
                break
            time.sleep(0.05)
        assert proc.poll() is None, "thread pool exited before Ctrl-C"
        time.sleep(0.4)
        assert proc.poll() is None, "thread pool exited before Ctrl-C"
        os.killpg(proc.pid, signal.SIGINT)
        try:
            stdout, stderr = proc.communicate(timeout=4)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate(timeout=5)
            raise AssertionError("thread-pool batch kept running after Ctrl-C")
        assert proc.returncode == 130, stderr or stdout
        status = json.loads((root / "mscope.status.json").read_text(encoding="utf-8"))
        assert status["state"] == "interrupted"
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)


def _descendant_pids(pid: int) -> list[int]:
    found = []
    for child in _child_pids(pid):
        found.append(child)
        found.extend(_descendant_pids(child))
    return found


def _child_pids(pid: int) -> list[int]:
    path = Path(f"/proc/{pid}/task/{pid}/children")
    try:
        text = path.read_text(encoding="ascii")
    except OSError:
        return []
    return [int(piece) for piece in text.split() if piece.isdigit()]


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _cmdline_contains(pid: int, text: str) -> bool:
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
    except OSError:
        return False
    return text in command
