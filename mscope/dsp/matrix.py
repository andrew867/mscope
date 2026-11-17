"""Stereo matrixing.

Normalized Mid/Side is distinct from the raw sum and difference:

    M = (L + R) / 2
    S = (L - R) / 2
    SUM = L + R
    DIFF = L - R

So SUM = 2M and DIFF = 2S. Energy follows E_SUM = 4 E_M and E_DIFF = 4 E_S.
"""

from __future__ import annotations

import numpy as np


def as_stereo(block: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """Return left, right, and a channel mode.

    Mono input is duplicated so M equals the source and S is zero.
    More than two channels uses the first two and reports ``truncated``.
    """
    audio = np.asarray(block)
    if audio.ndim == 1:
        left = np.ascontiguousarray(audio, dtype=np.float64)
        return left, left.copy(), "mono"
    if audio.ndim != 2:
        raise ValueError("Audio block must be 1-D or shaped (frames, channels)")
    if audio.shape[0] == 0:
        empty = np.zeros(0, dtype=np.float64)
        channels = int(audio.shape[1])
        mode = "mono" if channels <= 1 else "stereo" if channels == 2 else "truncated"
        return empty, empty.copy(), mode
    channels = int(audio.shape[1])
    if channels <= 0:
        raise ValueError("Audio block has no channels")
    left = np.ascontiguousarray(audio[:, 0], dtype=np.float64)
    if channels == 1:
        return left, left.copy(), "mono"
    right = np.ascontiguousarray(audio[:, 1], dtype=np.float64)
    mode = "stereo" if channels == 2 else "truncated"
    return left, right, mode


def mid_side(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    return mid, side


def sum_diff(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return left + right, left - right
