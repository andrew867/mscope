"""Single-file analysis.

Offline analysis is synchronous. The decoder blocks in this function, every
decoded sample is measured, and the realtime ring buffer is not involved.
"""

from __future__ import annotations

from pathlib import Path

from mscope.analysis.aggregate import slim_report
from mscope.analysis.engine import StreamingAnalyzer
from mscope.decode import open_audio
from mscope.decode.metadata import read_metadata
from mscope.dsp.chromaprint_stream import RecordingFingerprint
from mscope.dsp.fingerprint import PcmFingerprint
from mscope.dsp.matrix import as_stereo
from mscope.models.config import AnalysisConfig

SAMPLE_ACCOUNTING_INVARIANT = (
    "offline file analysis blocks until every decoded sample is measured. "
    "It does not use the realtime ring buffer and does not drop samples when processing is slow."
)


class SampleAccountingError(RuntimeError):
    """Raised when offline analysis cannot account for every decoded sample."""


def analyze_file(path: str | Path, config: AnalysisConfig, relative_path: str | None = None) -> dict:
    path = Path(path).resolve()
    reader = open_audio(path)
    try:
        engine = StreamingAnalyzer(config, reader.info.sample_rate, reader.info.channels)
        fingerprint = PcmFingerprint(reader.info.sample_rate)
        recording = RecordingFingerprint(reader.info.sample_rate, reader.info.channels)
        decoded = 0
        mode = "stereo"
        try:
            for block in reader:
                recording.feed(block)
                left, right, mode = as_stereo(block)
                if int(left.shape[0]) != _frame_count(block):
                    raise SampleAccountingError("channel fold changed the number of frames")
                decoded += int(left.shape[0])
                fingerprint.update(left, right)
                engine.channel_mode = mode
                engine.process(left, right)
            recording_fingerprint = recording.finish()
        finally:
            recording._close()
        if engine.analyzed_samples != decoded or engine.welch.samples_seen != decoded or fingerprint.frames != decoded:
            raise SampleAccountingError(
                f"sample accounting failed for {path.name}: decoded {decoded}, "
                f"measured {engine.analyzed_samples}, spectrum saw {engine.welch.samples_seen}, "
                f"fingerprint saw {fingerprint.frames}"
            )
        declared = reader.info.frames
        if reader.info.decoder == "soundfile" and declared is not None and int(declared) != decoded:
            raise SampleAccountingError(
                f"{path.name} declared {declared} frames and decoded {decoded}. Offline analysis will not continue with a short read."
            )
        source = reader.info.to_dict()
        source["path"] = str(path)
        source["relative_path"] = relative_path or path.name
        source["audio_fingerprint"] = fingerprint.to_dict()
        source["recording_fingerprint"] = recording_fingerprint
        source["sample_accounting"] = {
            "mode": "synchronous",
            "decoded_frames": decoded,
            "analyzed_frames": engine.analyzed_samples,
            "dropped_frames": 0,
            "decoder_frames": declared,
            "invariant": SAMPLE_ACCOUNTING_INVARIANT,
        }
        report = engine.build_report(source)
    finally:
        reader.close()
    report["metadata"] = read_metadata(path)
    report["summary"] = _file_summary(report)
    return report


def _frame_count(block) -> int:
    shape = getattr(block, "shape", None)
    if not shape:
        return len(block)
    return int(shape[0])


def _file_summary(report: dict) -> dict:
    slim = slim_report(report)
    timeline = report.get("timeline")
    return {
        "display": slim.get("display"),
        "title": slim.get("title"),
        "artist": slim.get("artist"),
        "album": slim.get("album"),
        "album_artist": slim.get("album_artist"),
        "track": slim.get("track"),
        "disc": slim.get("disc"),
        "date": slim.get("date"),
        "isrc": slim.get("isrc"),
        "filename": slim.get("filename"),
        "audio_fingerprint": slim.get("audio_fingerprint"),
        "recording_fingerprint": slim.get("recording_fingerprint"),
        "recording_fingerprint_error": slim.get("recording_fingerprint_error"),
        "dropped_frames": slim.get("dropped_frames"),
        "relative_path": slim.get("relative_path"),
        "mid_percent": slim.get("mid_percent"),
        "side_percent": slim.get("side_percent"),
        "side_mid_db": slim.get("side_mid_db"),
        "correlation": slim.get("correlation"),
        "mono_retention_percent": slim.get("mono_retention_percent"),
        "timeline_windows": 0 if not timeline else len(timeline),
    }
