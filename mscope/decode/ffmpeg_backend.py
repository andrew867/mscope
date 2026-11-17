"""FFmpeg fallback for formats libsndfile cannot open.

The decoder asks FFmpeg for the original channel count and sample rate. It
does not resample or normalize.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from mscope.decode.base import AudioInfo, DecodeError


class FFmpegReader:
    def __init__(self, path: Path, digest: str) -> None:
        self.path = Path(path)
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            raise DecodeError("ffmpeg/ffprobe not found on PATH")
        probed = _probe(self.path)
        self.info = AudioInfo(
            path=str(self.path),
            sha256=digest,
            sample_rate=probed["sample_rate"],
            channels=probed["channels"],
            frames=probed["frames"],
            duration_seconds=probed["duration_seconds"],
            decoder="ffmpeg",
            subtype=probed["codec"],
            format=probed["format"],
            bit_depth=probed["bit_depth"],
        )
        self._process = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(self.path),
                "-map",
                "0:a:0",
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **_subprocess_kwargs(),
        )
        self._channels = self.info.channels
        self._closed = False

    def __iter__(self):
        if self._process.stdout is None:
            raise DecodeError("ffmpeg produced no output")
        try:
            yield from iter_f32le_blocks(self._process.stdout.read, self._channels)
        finally:
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._process.stdout is not None:
            self._process.stdout.close()
        killed = False
        if self._process.poll() is None:
            killed = True
            try:
                self._process.kill()
            except OSError:
                killed = False
        stderr = b""
        if self._process.stderr is not None:
            stderr = self._process.stderr.read()
            self._process.stderr.close()
        code = self._process.wait()
        if _ffmpeg_failed(code, killed):
            detail = stderr.decode("utf-8", errors="replace").strip() or f"exit {code}"
            raise DecodeError(detail)


def iter_f32le_blocks(read, channels: int, frames_per_read: int = 65536):
    """Yield every interleaved little-endian float32 frame.

    A short read is kept and joined to the next one. A trailing partial frame
    is a decode error, not a sample to drop.
    """
    if channels < 1:
        raise DecodeError("channel count must be positive")
    frame_bytes = channels * 4
    pending = bytearray()
    while True:
        blob = read(frames_per_read * frame_bytes)
        if not blob:
            break
        pending.extend(blob)
        usable = len(pending) - (len(pending) % frame_bytes)
        if usable <= 0:
            continue
        chunk = bytes(pending[:usable])
        del pending[:usable]
        samples = np.frombuffer(chunk, dtype="<f4").astype(np.float64, copy=False)
        yield np.ascontiguousarray(samples.reshape(-1, channels))
    if pending:
        raise DecodeError(
            f"decoded stream ended inside a frame ({len(pending)} leftover bytes, {frame_bytes} bytes per frame)"
        )


def _probe(path: Path) -> dict:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate,channels,duration,codec_name,bits_per_raw_sample:format=format_name,duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        **_subprocess_kwargs(),
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or "ffprobe failed"
        raise DecodeError(detail)
    try:
        payload = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise DecodeError("ffprobe returned invalid JSON") from exc
    streams = payload.get("streams") or []
    if not streams:
        raise DecodeError("no audio stream")
    stream = streams[0]
    rate = int(stream.get("sample_rate") or 0)
    channels = int(stream.get("channels") or 0)
    if rate <= 0 or channels <= 0:
        raise DecodeError("audio stream is missing a sample rate or channel count")
    duration = stream.get("duration") or (payload.get("format") or {}).get("duration")
    duration_value = float(duration) if duration not in (None, "N/A") else None
    frames = int(round(duration_value * rate)) if duration_value is not None else None
    bits = stream.get("bits_per_raw_sample")
    bit_depth = int(bits) if bits not in (None, "N/A", 0, "0") else None
    return {
        "sample_rate": rate,
        "channels": channels,
        "duration_seconds": duration_value,
        "frames": frames,
        "codec": stream.get("codec_name"),
        "format": (payload.get("format") or {}).get("format_name"),
        "bit_depth": bit_depth,
    }


def _subprocess_kwargs() -> dict:
    if sys.platform != "win32":
        return {}
    return {"creationflags": subprocess.CREATE_NO_WINDOW}


def _ffmpeg_failed(code: int, killed: bool) -> bool:
    # Windows TerminateProcess reports exit code 1. That is the normal end of
    # a pipe we already finished reading, not a decode failure.
    if killed:
        return False
    return code not in (0, -9)


def open_audio(path: Path):
    """Open with libsndfile, then FFmpeg if the primary decoder refuses the file."""
    from mscope.decode.base import sha256_file
    from mscope.decode.soundfile_backend import SoundFileReader

    path = Path(path)
    if not path.is_file():
        raise DecodeError(f"File not found: {path}")
    digest = sha256_file(path)
    try:
        return SoundFileReader(path, digest)
    except Exception as soundfile_error:
        primary = soundfile_error
    try:
        return FFmpegReader(path, digest)
    except Exception as ffmpeg_error:
        raise DecodeError(
            f'Could not decode "{path.name}". soundfile: {primary}. ffmpeg: {ffmpeg_error}'
        ) from ffmpeg_error
