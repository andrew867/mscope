"""libsndfile decoder. Sample values are not loudness-normalized."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from mscope.decode.base import AudioInfo, bit_depth_from_subtype


class SoundFileReader:
    def __init__(self, path: Path, digest: str) -> None:
        self.path = Path(path)
        self._file = sf.SoundFile(self.path)
        frames = int(self._file.frames)
        rate = int(self._file.samplerate)
        self.info = AudioInfo(
            path=str(self.path),
            sha256=digest,
            sample_rate=rate,
            channels=int(self._file.channels),
            frames=frames,
            duration_seconds=(frames / rate) if rate else None,
            decoder="soundfile",
            subtype=self._file.subtype or None,
            format=self._file.format or None,
            bit_depth=bit_depth_from_subtype(self._file.subtype),
        )

    def __iter__(self):
        block = 65536
        while True:
            data = self._file.read(block, dtype="float64", always_2d=True)
            if len(data) == 0:
                break
            yield np.asarray(data, dtype=np.float64)

    def close(self) -> None:
        self._file.close()
