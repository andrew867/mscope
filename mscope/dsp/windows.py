"""Analysis windows and fixed-duration block collection."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.signal import get_window


WINDOW_ALIASES = {
    "hann": "hann",
    "hanning": "hann",
    "hamming": "hamming",
    "blackman": "blackman",
    "boxcar": "boxcar",
    "rectangular": "boxcar",
}


def resolve_window_name(name: str) -> str:
    key = name.strip().lower()
    if key not in WINDOW_ALIASES:
        known = ", ".join(sorted(WINDOW_ALIASES))
        raise ValueError(f"Unknown window '{name}'. Known windows: {known}")
    return WINDOW_ALIASES[key]


def analysis_window(name: str, length: int) -> np.ndarray:
    """Periodic (DFT-even) window. Periodic Hann is the Welch default."""
    if length < 2:
        raise ValueError("Window length must be at least 2")
    resolved = resolve_window_name(name)
    window = get_window(resolved, length, fftbins=True)
    return np.ascontiguousarray(window, dtype=np.float64)


class BlockSeries:
    """Split a stereo stream into successive windows and measure each one."""

    def __init__(self, sample_rate: int, seconds: float) -> None:
        if sample_rate <= 0:
            raise ValueError("Sample rate must be positive")
        if seconds <= 0:
            raise ValueError("Window length must be positive")
        self.sample_rate = int(sample_rate)
        self.seconds = float(seconds)
        self.size = max(1, int(round(self.seconds * self.sample_rate)))
        self._parts_l: list[np.ndarray] = []
        self._parts_r: list[np.ndarray] = []
        self._pending = 0
        self.records: list[dict] = []
        self.samples_consumed = 0

    def reset(self) -> None:
        """Drop queued audio and finished windows. The next push starts clean."""
        self._parts_l.clear()
        self._parts_r.clear()
        self._pending = 0
        self.records.clear()
        self.samples_consumed = 0

    def push(self, left: np.ndarray, right: np.ndarray, measure: Callable[[np.ndarray, np.ndarray, float], dict]) -> None:
        if left.size == 0:
            return
        self._parts_l.append(left)
        self._parts_r.append(right)
        self._pending += int(left.shape[0])
        while self._pending >= self.size:
            chunk_l, chunk_r = self._take(self.size)
            self.records.append(measure(chunk_l, chunk_r, self.size / self.sample_rate))
            self.samples_consumed += self.size

    def finish(
        self,
        measure: Callable[[np.ndarray, np.ndarray, float], dict],
        partial_min_fraction: float = 0.1,
    ) -> None:
        if self._pending <= 0:
            return
        if self._pending < self.size * partial_min_fraction:
            return
        chunk_l, chunk_r = self._take(self._pending)
        duration = chunk_l.shape[0] / self.sample_rate
        self.records.append(measure(chunk_l, chunk_r, duration))
        self.samples_consumed += int(chunk_l.shape[0])

    def _take(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        left = np.empty(count, dtype=np.float64)
        right = np.empty(count, dtype=np.float64)
        filled = 0
        while filled < count:
            part_l = self._parts_l[0]
            part_r = self._parts_r[0]
            need = count - filled
            take = min(need, part_l.shape[0])
            left[filled : filled + take] = part_l[:take]
            right[filled : filled + take] = part_r[:take]
            filled += take
            if take == part_l.shape[0]:
                self._parts_l.pop(0)
                self._parts_r.pop(0)
            else:
                self._parts_l[0] = part_l[take:]
                self._parts_r[0] = part_r[take:]
        self._pending -= count
        return left, right
