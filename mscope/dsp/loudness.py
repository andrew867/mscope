"""K-weighted loudness and an optional true-peak estimate.

Loudness follows ITU-R BS.1770-4: a high shelf near 1.7 kHz, a high-pass near
38 Hz, and stereo channel weights of 1.0 and 1.0. Integrated loudness uses
400 ms blocks on a 100 ms hop, an absolute gate of -70 LUFS, and a relative
gate 10 LU below the absolute-gated loudness.

These figures are not Mid/Side energy and they are not mono-fold retention.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import lfilter, resample_poly

from mscope.dsp.numbers import amplitude_dbfs, floor_db


def _shelf(sample_rate: float) -> tuple[np.ndarray, np.ndarray]:
    decibels = 3.999843853973347
    frequency = 1681.974450955533
    quality = 0.7071752369554196
    k = math.tan(math.pi * frequency / sample_rate)
    vh = 10.0 ** (decibels / 20.0)
    vb = vh**0.4996667741545416
    a0 = 1.0 + k / quality + k * k
    numerator = np.array(
        [
            (vh + vb * k / quality + k * k) / a0,
            2.0 * (k * k - vh) / a0,
            (vh - vb * k / quality + k * k) / a0,
        ],
        dtype=np.float64,
    )
    denominator = np.array(
        [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / quality + k * k) / a0],
        dtype=np.float64,
    )
    return numerator, denominator


def _highpass(sample_rate: float) -> tuple[np.ndarray, np.ndarray]:
    frequency = 38.13547087602444
    quality = 0.5003270373238773
    k = math.tan(math.pi * frequency / sample_rate)
    a0 = 1.0 + k / quality + k * k
    numerator = np.array([1.0 / a0, -2.0 / a0, 1.0 / a0], dtype=np.float64)
    denominator = np.array(
        [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / quality + k * k) / a0],
        dtype=np.float64,
    )
    return numerator, denominator


def lufs_from_mean_square(mean_square: float) -> float | None:
    if mean_square <= 0.0 or not math.isfinite(mean_square):
        return None
    return floor_db(-0.691 + 10.0 * math.log10(mean_square))


class LoudnessMeter:
    def __init__(self, sample_rate: int, hop_seconds: float = 0.1) -> None:
        if sample_rate <= 0:
            raise ValueError("Sample rate must be positive")
        self.sample_rate = int(sample_rate)
        self.hop = max(1, int(round(hop_seconds * self.sample_rate)))
        self._b1, self._a1 = _shelf(self.sample_rate)
        self._b2, self._a2 = _highpass(self.sample_rate)
        self._state = {
            "left": (np.zeros(2), np.zeros(2)),
            "right": (np.zeros(2), np.zeros(2)),
        }
        self._tail_l = np.zeros(0, dtype=np.float64)
        self._tail_r = np.zeros(0, dtype=np.float64)
        self._hops: list[tuple[float, float, int]] = []
        self.filtered_sum_sq_l = 0.0
        self.filtered_sum_sq_r = 0.0
        self.filtered_samples = 0

    def push(self, left: np.ndarray, right: np.ndarray) -> None:
        if left.size == 0:
            return
        filtered_l = self._filter(left, "left")
        filtered_r = self._filter(right, "right")
        self.filtered_sum_sq_l += float(np.dot(filtered_l, filtered_l))
        self.filtered_sum_sq_r += float(np.dot(filtered_r, filtered_r))
        self.filtered_samples += int(filtered_l.shape[0])
        joined_l = np.concatenate((self._tail_l, filtered_l)) if self._tail_l.size else filtered_l
        joined_r = np.concatenate((self._tail_r, filtered_r)) if self._tail_r.size else filtered_r
        pos = 0
        while pos + self.hop <= joined_l.shape[0]:
            hop_l = joined_l[pos : pos + self.hop]
            hop_r = joined_r[pos : pos + self.hop]
            self._hops.append((float(np.dot(hop_l, hop_l)), float(np.dot(hop_r, hop_r)), self.hop))
            pos += self.hop
        self._tail_l = np.array(joined_l[pos:], dtype=np.float64, copy=True)
        self._tail_r = np.array(joined_r[pos:], dtype=np.float64, copy=True)

    def summary(self) -> dict:
        momentary = _loudness_values(self._hops, hops=4)
        short_term = _loudness_values(self._hops, hops=30)
        power_blocks = _power_blocks(self._hops, hops=4)
        gated = bool(power_blocks)
        integrated = _gated_loudness(power_blocks)
        if integrated is None and self.filtered_samples > 0 and not power_blocks:
            integrated = lufs_from_mean_square(
                (self.filtered_sum_sq_l + self.filtered_sum_sq_r) / self.filtered_samples
            )
            gated = False
        ungated = None
        if self.filtered_samples > 0:
            ungated = lufs_from_mean_square(
                (self.filtered_sum_sq_l + self.filtered_sum_sq_r) / self.filtered_samples
            )
        return {
            "enabled": True,
            "method": "ITU-R BS.1770-4 K-weighting, stereo weights 1.0/1.0, 400 ms gates",
            "integrated_lufs": integrated,
            "gated": gated and integrated is not None,
            "momentary_lufs_max": _max_or_none(momentary),
            "momentary_lufs_mean": _mean_or_none(momentary),
            "short_term_lufs_max": _max_or_none(short_term),
            "short_term_lufs_mean": _mean_or_none(short_term),
            "ungated_lufs": ungated,
            "hop_seconds": self.hop / self.sample_rate,
            "momentary_window_seconds": 4 * self.hop / self.sample_rate,
            "short_term_window_seconds": 30 * self.hop / self.sample_rate,
            "note": "Loudness is not Mid/Side energy and it is not mono-fold retention.",
        }

    def _filter(self, samples: np.ndarray, channel: str) -> np.ndarray:
        first, second = self._state[channel]
        stage1, first = lfilter(self._b1, self._a1, samples, zi=first)
        stage2, second = lfilter(self._b2, self._a2, stage1, zi=second)
        self._state[channel] = (first, second)
        return stage2


def _power_blocks(hops_data: list[tuple[float, float, int]], hops: int) -> list[tuple[float, int]]:
    count = len(hops_data)
    if count < hops:
        return []
    power = sum(item[0] + item[1] for item in hops_data[:hops])
    samples = sum(item[2] for item in hops_data[:hops])
    blocks = [(power, samples)]
    for index in range(hops, count):
        added = hops_data[index]
        removed = hops_data[index - hops]
        power += (added[0] + added[1]) - (removed[0] + removed[1])
        samples += added[2] - removed[2]
        blocks.append((power, samples))
    return blocks


def _loudness_values(hops_data: list[tuple[float, float, int]], hops: int) -> list[float]:
    values = []
    for power, samples in _power_blocks(hops_data, hops):
        if samples <= 0:
            continue
        loudness = lufs_from_mean_square(power / samples)
        if loudness is not None:
            values.append(loudness)
    return values


def _gated_loudness(blocks: list[tuple[float, int]]) -> float | None:
    measured: list[tuple[float, int, float]] = []
    for power, samples in blocks:
        if samples <= 0:
            continue
        loudness = lufs_from_mean_square(power / samples)
        if loudness is None:
            continue
        measured.append((power, samples, loudness))
    absolute = [item for item in measured if item[2] > -70.0]
    if not absolute:
        return None
    absolute_loudness = _loudness_of(absolute)
    if absolute_loudness is None:
        return None
    relative = [item for item in absolute if item[2] > absolute_loudness - 10.0]
    if not relative:
        return None
    return _loudness_of(relative)


def _loudness_of(blocks: list[tuple[float, int, float]]) -> float | None:
    samples = sum(item[1] for item in blocks)
    power = sum(item[0] for item in blocks)
    if samples <= 0:
        return None
    return lufs_from_mean_square(power / samples)


def _max_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return float(max(values))


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


class TruePeakTracker:
    """4x resampled peak estimate. This is not a certified ITU-R BS.1770 true-peak meter."""

    def __init__(self, oversample: int = 4, pad: int = 64) -> None:
        if oversample < 2:
            raise ValueError("True-peak oversampling must be at least 2")
        self.oversample = int(oversample)
        self.pad = int(pad)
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
