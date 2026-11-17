"""Single-file analysis."""

from __future__ import annotations

from pathlib import Path

from mscope.analysis.engine import StreamingAnalyzer
from mscope.decode import open_audio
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
        return engine.build_report(source)
    finally:
        reader.close()
