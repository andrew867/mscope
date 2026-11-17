"""Exact fingerprint of the PCM the analyzer measured.

The hash is the decoded sample values, not a perceptual fingerprint and not the
container bytes. Two compilation copies of the same master match. A remaster,
a gain change, a resample, or a different encode does not. Chromaprint is
computed separately and is not allowed to collapse those cases.
"""

from __future__ import annotations

import hashlib
import struct

import numpy as np

FINGERPRINT_ALGORITHM = "pcm-f64le-sha256-v1"
FINGERPRINT_NORMALIZATION = (
    "SHA-256 of interleaved little-endian float64 left and right samples after "
    "the analyzer channel fold: mono is duplicated and channels after the second "
    "are not hashed. The native sample rate is part of the hash. There is no gain "
    "change, resample, trim, dither, or loudness normalization, so different "
    "masters and remasters stay distinct."
)


class PcmFingerprint:
    def __init__(self, sample_rate: int) -> None:
        if int(sample_rate) <= 0:
            raise ValueError("Sample rate must be positive")
        self.sample_rate = int(sample_rate)
        self.frames = 0
        self._hash = hashlib.sha256()
        self._hash.update(b"mscope-pcm-f64le-v1\n")
        self._hash.update(struct.pack("<I", self.sample_rate))

    def update(self, left: np.ndarray, right: np.ndarray) -> None:
        left = np.asarray(left)
        right = np.asarray(right)
        if left.ndim != 1 or right.ndim != 1 or left.shape != right.shape:
            raise ValueError("Fingerprint expects equal 1-D left and right arrays")
        count = int(left.shape[0])
        if count == 0:
            return
        interleaved = np.empty(count * 2, dtype="<f8")
        interleaved[0::2] = left
        interleaved[1::2] = right
        self._hash.update(np.ascontiguousarray(interleaved).tobytes())
        self.frames += count

    def value(self) -> str:
        return self._hash.copy().hexdigest()

    def to_dict(self) -> dict:
        return {
            "algorithm": FINGERPRINT_ALGORITHM,
            "value": self.value(),
            "sample_rate": self.sample_rate,
            "frames": self.frames,
            "normalization": FINGERPRINT_NORMALIZATION,
        }
