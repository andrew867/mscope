"""Decoder interface."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


class DecodeError(Exception):
    """The file could not be opened as audio."""


@dataclass
class AudioInfo:
    path: str
    sha256: str
    sample_rate: int
    channels: int
    frames: int | None
    duration_seconds: float | None
    decoder: str
    subtype: str | None
    format: str | None
    bit_depth: int | None

    def to_dict(self) -> dict:
        return {
            "kind": "file",
            "path": self.path,
            "filename": Path(self.path).name,
            "sha256": self.sha256,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "frames": self.frames,
            "duration_seconds": self.duration_seconds,
            "decoder": self.decoder,
            "subtype": self.subtype,
            "format": self.format,
            "bit_depth": self.bit_depth,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bit_depth_from_subtype(subtype: str | None) -> int | None:
    if not subtype:
        return None
    known = {
        "PCM_U8": 8,
        "PCM_S8": 8,
        "PCM_16": 16,
        "PCM_24": 24,
        "PCM_32": 32,
        "FLOAT": 32,
        "DOUBLE": 64,
        "ALAC_16": 16,
        "ALAC_20": 20,
        "ALAC_24": 24,
        "ALAC_32": 32,
        "MPEG_LAYER_III": None,
    }
    if subtype in known:
        return known[subtype]
    digits = "".join(character for character in subtype if character.isdigit())
    if digits:
        value = int(digits)
        if 8 <= value <= 64:
            return value
    return None
