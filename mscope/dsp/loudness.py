"""Compatibility imports for the BS.1770 meter and the older true-peak estimate.

New measurements live in :mod:`mscope.loudness`. ``TruePeakTracker`` remains the
optional ``--true-peak`` resample estimate on the dynamics object. It is not the
BS.1770 true-peak value published under ``loudness``.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly

from mscope.dsp.numbers import amplitude_dbfs
from mscope.loudness.bs1770 import LoudnessMeter

__all__ = ["LoudnessMeter", "TruePeakTracker"]


class TruePeakTracker:
    """4x resampled peak estimate. This is not an ITU-R BS.1770 true-peak meter."""

    def __init__(self, oversample: int = 4, pad: int = 64) -> None:
        if oversample < 2:
            raise ValueError("True-peak oversampling must be at least 2")
        self.oversample = int(oversample)
        self.pad = int(pad)
        self.peak = 0.0
        self._tail_l = np.zeros(0, dtype=np.float64)
        self._tail_r = np.zeros(0, dtype=np.float64)
        self._started = False

    def reset(self) -> None:
        """Drop the running peak. The next push starts a new programme."""
        self.peak = 0.0
        self._tail_l = np.zeros(0, dtype=np.float64)
        self._tail_r = np.zeros(0, dtype=np.float64)
        self._started = False

    def push(self, left: np.ndarray, right: np.ndarray) -> None:
        if left.size == 0:
            return
        joined_l = np.concatenate((self._tail_l, left)) if self._tail_l.size else left
        joined_r = np.concatenate((self._tail_r, right)) if self._tail_r.size else right
        if joined_l.size <= self.pad:
            self._tail_l = np.array(joined_l, copy=True)
            self._tail_r = np.array(joined_r, copy=True)
            return
        self._observe(joined_l, joined_r, discard_pad=self._started and self._tail_l.size > 0)
        self._started = True
        self._tail_l = np.array(joined_l[-self.pad :], copy=True)
        self._tail_r = np.array(joined_r[-self.pad :], copy=True)

    def finish(self) -> None:
        if self._tail_l.size == 0:
            return
        self._observe(self._tail_l, self._tail_r, discard_pad=False)
        self._tail_l = np.zeros(0, dtype=np.float64)
        self._tail_r = np.zeros(0, dtype=np.float64)

    def dbtp(self) -> float | None:
        if self.peak <= 0.0:
            return None
        return amplitude_dbfs(self.peak)

    def _observe(self, left: np.ndarray, right: np.ndarray, discard_pad: bool) -> None:
        up_l = resample_poly(left, self.oversample, 1)
        up_r = resample_poly(right, self.oversample, 1)
        if discard_pad:
            discard = min(self.pad * self.oversample, up_l.shape[0])
            up_l = up_l[discard:]
            up_r = up_r[discard:]
        if up_l.size:
            self.peak = max(self.peak, float(np.max(np.abs(up_l))), float(np.max(np.abs(up_r))))
