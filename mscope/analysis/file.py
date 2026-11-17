"""Single-file analysis."""

from __future__ import annotations

from pathlib import Path

from mscope.analysis.aggregate import slim_report
from mscope.analysis.engine import StreamingAnalyzer
from mscope.decode import open_audio
from mscope.decode.metadata import read_metadata
from mscope.dsp.matrix import as_stereo
from mscope.models.config import AnalysisConfig


def analyze_file(path: str | Path, config: AnalysisConfig, relative_path: str | None = None) -> dict:
    reader = open_audio(Path(path))
    try:
        engine = StreamingAnalyzer(config, reader.info.sample_rate, reader.info.channels)
        mode = "stereo"
        for block in reader:
            left, right, mode = as_stereo(block)
            engine.channel_mode = mode
            engine.process(left, right)
        source = reader.info.to_dict()
        source["relative_path"] = relative_path or Path(path).name
        report = engine.build_report(source)
    finally:
        reader.close()
    report["metadata"] = read_metadata(path)
    report["summary"] = _file_summary(report)
    return report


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
        "relative_path": slim.get("relative_path"),
        "mid_percent": slim.get("mid_percent"),
        "side_percent": slim.get("side_percent"),
        "side_mid_db": slim.get("side_mid_db"),
        "correlation": slim.get("correlation"),
        "mono_retention_percent": slim.get("mono_retention_percent"),
        "timeline_windows": 0 if not timeline else len(timeline),
    }
