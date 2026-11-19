"""Single-file analysis.

Offline analysis is synchronous. The decoder blocks in this function, every
decoded sample is measured, and the realtime ring buffer is not involved.
"""

from __future__ import annotations

from pathlib import Path

from mscope.analysis.aggregate import slim_report
from mscope.analysis.engine import StreamingAnalyzer
from mscope.dsp.loudness import LoudnessMeter
from mscope.loudness.profiles import interpret, setup_from_names
from mscope.decode import open_audio
from mscope.decode.base import AudioInfo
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


def analyze_file(
    path: str | Path,
    config: AnalysisConfig,
    relative_path: str | None = None,
    *,
    loudness_setup=None,
    measure_loudness_true_peak: bool = True,
) -> dict:
    _engine, report = _analyze(
        path,
        config,
        relative_path,
        loudness_setup=loudness_setup,
        measure_loudness_true_peak=measure_loudness_true_peak,
    )
    return report


def loudness_for_file(path: str | Path, setup=None, *, measure_true_peak: bool = True) -> dict:
    """Programme loudness using the same channel fold as a spectral file analysis."""
    path = Path(path).resolve()
    chosen = setup or setup_from_names("itu")
    reader = open_audio(path)
    try:
        meter = LoudnessMeter(
            reader.info.sample_rate,
            measure_true_peak=measure_true_peak,
            channels=2,
        )
        mode = "stereo"
        for block in reader:
            left, right, mode = as_stereo(block)
            meter.push(left, right, mono=(mode == "mono"))
        meter.finish()
        return interpret(meter.measurement(), chosen, context="file")
    finally:
        reader.close()


def analyze_with_temporal(
    path: str | Path,
    config: AnalysisConfig,
    relative_path: str | None = None,
    *,
    loudness_setup=None,
    measure_loudness_true_peak: bool = True,
):
    """Return the report and the hop history so a tool can rescore other windows."""
    return _analyze(
        path,
        config,
        relative_path,
        loudness_setup=loudness_setup,
        measure_loudness_true_peak=measure_loudness_true_peak,
    )


def _analyze(
    path: str | Path,
    config: AnalysisConfig,
    relative_path: str | None,
    *,
    loudness_setup=None,
    measure_loudness_true_peak: bool = True,
):
    path = Path(path).resolve()
    reader = open_audio(path)
    try:
        engine = StreamingAnalyzer(
            config,
            reader.info.sample_rate,
            reader.info.channels,
            loudness_setup=loudness_setup,
            measure_loudness_true_peak=measure_loudness_true_peak,
        )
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
        header = header_frame_account(reader.info, decoded, path.name)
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
            "decoder_frames": reader.info.frames,
            "invariant": SAMPLE_ACCOUNTING_INVARIANT,
            **header,
        }
        report = engine.build_report(source)
    finally:
        reader.close()
    report["metadata"] = read_metadata(path)
    report["summary"] = _file_summary(report)
    return engine, report


def header_frame_count_is_estimate(info: AudioInfo) -> bool:
    """True when the container's frame count is not the decoded sample count.

    libsndfile reports MP3 length from mpg123_length. That is a header estimate:
    a Xing frame count, a bitrate guess, or a size that can include ID3 data.
    FFmpeg's probe value is duration times sample rate, which has the same limit.
    WAV, FLAC, and AIFF counts from libsndfile are exact.
    """
    if info.decoder == "ffmpeg":
        return True
    fmt = (info.format or "").upper()
    subtype = (info.subtype or "").upper()
    return fmt in {"MP3", "MPEG"} or subtype.startswith("MPEG_") or "MPEG" in subtype


def header_frame_account(info: AudioInfo, decoded: int, filename: str) -> dict:
    declared = info.frames
    estimate = header_frame_count_is_estimate(info)
    delta = None if declared is None else int(declared) - int(decoded)
    if estimate and info.decoder == "ffmpeg":
        note = (
            "FFmpeg's declared frame count is duration times sample rate from ffprobe. "
            "For MP3 that duration is a container estimate. The measurement uses every decoded sample."
        )
    elif estimate:
        note = (
            "libsndfile's MP3 frame count comes from mpg123_length, a header estimate. "
            "It can count ID3 data, padding, or a bitrate guess, so it can run several seconds "
            "past the samples the decoder returns. The measurement uses every decoded sample."
        )
    else:
        note = "The container frame count is exact for this format. A mismatch means the decoder stopped short."
    if declared is not None and int(decoded) == 0 and int(declared) > 0:
        raise SampleAccountingError(f"{filename} declared {declared} frames and the decoder returned none.")
    if not estimate and declared is not None and int(declared) != int(decoded):
        raise SampleAccountingError(
            f"{filename} declared {declared} frames and decoded {decoded}. Offline analysis will not continue with a short read."
        )
    return {
        "header_frames": declared,
        "header_frame_delta": delta,
        "header_frame_count": "estimate" if estimate else "exact",
        "header_frame_note": note,
    }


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
        "pahf": slim.get("pahf"),
        "pahf_v2": slim.get("pahf_v2"),
        "pahf_v2_static": slim.get("pahf_v2_static"),
        "pahf_v2_absolute_loss_db": slim.get("pahf_v2_absolute_loss_db"),
        "pahf_v2_relative_penalty": slim.get("pahf_v2_relative_penalty"),
        "pahf_v2_dynamic_excess_db": slim.get("pahf_v2_dynamic_excess_db"),
        "pahf_v2_tail_loss_db": slim.get("pahf_v2_tail_loss_db"),
        "mono_hf_delta_window_p10_db": slim.get("mono_hf_delta_window_p10_db"),
        "mono_fold_slope_db_per_oct": slim.get("mono_fold_slope_db_per_oct"),
        "mono_fold_slope_r2": slim.get("mono_fold_slope_r2"),
        "mono_fold_slope_full_db_per_oct": slim.get("mono_fold_slope_full_db_per_oct"),
        "mono_fold_slope_full_r2": slim.get("mono_fold_slope_full_r2"),
        "mono_core_delta_db": slim.get("mono_core_delta_db"),
        "mono_presence_delta_db": slim.get("mono_presence_delta_db"),
        "mono_hf_delta_db": slim.get("mono_hf_delta_db"),
        "mono_hf_minus_core_db": slim.get("mono_hf_minus_core_db"),
        "side_gradient_pct_per_oct": slim.get("side_gradient_pct_per_oct"),
        "side_gradient_r2": slim.get("side_gradient_r2"),
        "mono_retention_above_6k_pct": slim.get("mono_retention_above_6k_pct"),
        "sample_peak_dbfs": slim.get("sample_peak_dbfs"),
        "scbi": slim.get("scbi"),
        "timeline_windows": 0 if not timeline else len(timeline),
    }
