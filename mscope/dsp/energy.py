"""Mean-square energy and the Mid/Side identity.

E_X = (1/N) sum X_n^2

For normalized Mid/Side the identity is exact in real arithmetic:

    E_L + E_R = 2 (E_M + E_S)
"""

from __future__ import annotations

import numpy as np

from mscope.dsp.matrix import mid_side, sum_diff
from mscope.dsp.numbers import amplitude_dbfs, finite, floor_db, mean_square_dbfs, percent, ratio_db

# Energies below this are treated as digital silence for percentages.
SILENCE_ENERGY = 1e-24
IDENTITY_RTOL = 1e-9


class EnergyAccumulator:
    def __init__(self, silence_amplitude: float, clip_threshold: float) -> None:
        self.silence_amplitude = float(silence_amplitude)
        self.clip_threshold = float(clip_threshold)
        self.n = 0
        self.sum_l = 0.0
        self.sum_r = 0.0
        self.sum_sq_l = 0.0
        self.sum_sq_r = 0.0
        self.sum_sq_m = 0.0
        self.sum_sq_s = 0.0
        self.sum_sq_sum = 0.0
        self.sum_sq_diff = 0.0
        self.sum_lr = 0.0
        self.peak_l = 0.0
        self.peak_r = 0.0
        self.peak_m = 0.0
        self.peak_s = 0.0
        self.clip_count = 0
        self.silence_count = 0

    def reset(self) -> None:
        """Drop the running measurement. The next push starts a new programme."""
        self.n = 0
        self.sum_l = 0.0
        self.sum_r = 0.0
        self.sum_sq_l = 0.0
        self.sum_sq_r = 0.0
        self.sum_sq_m = 0.0
        self.sum_sq_s = 0.0
        self.sum_sq_sum = 0.0
        self.sum_sq_diff = 0.0
        self.sum_lr = 0.0
        self.peak_l = 0.0
        self.peak_r = 0.0
        self.peak_m = 0.0
        self.peak_s = 0.0
        self.clip_count = 0
        self.silence_count = 0

    def push(self, left: np.ndarray, right: np.ndarray) -> None:
        if left.shape != right.shape:
            raise ValueError("Left and right blocks must have the same length")
        if left.size == 0:
            return
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError("Audio contains NaN or Infinity")
        mid, side = mid_side(left, right)
        raw_sum, raw_diff = sum_diff(left, right)
        self.n += int(left.shape[0])
        self.sum_l += float(left.sum())
        self.sum_r += float(right.sum())
        self.sum_sq_l += float(np.dot(left, left))
        self.sum_sq_r += float(np.dot(right, right))
        self.sum_sq_m += float(np.dot(mid, mid))
        self.sum_sq_s += float(np.dot(side, side))
        self.sum_sq_sum += float(np.dot(raw_sum, raw_sum))
        self.sum_sq_diff += float(np.dot(raw_diff, raw_diff))
        self.sum_lr += float(np.dot(left, right))
        self.peak_l = max(self.peak_l, float(np.max(np.abs(left))))
        self.peak_r = max(self.peak_r, float(np.max(np.abs(right))))
        self.peak_m = max(self.peak_m, float(np.max(np.abs(mid))))
        self.peak_s = max(self.peak_s, float(np.max(np.abs(side))))
        clipped = (np.abs(left) >= self.clip_threshold) | (np.abs(right) >= self.clip_threshold)
        silent = (np.abs(left) < self.silence_amplitude) & (np.abs(right) < self.silence_amplitude)
        self.clip_count += int(np.count_nonzero(clipped))
        self.silence_count += int(np.count_nonzero(silent))

    def mean_squares(self) -> dict[str, float]:
        if self.n <= 0:
            return {
                "left": 0.0,
                "right": 0.0,
                "mid": 0.0,
                "side": 0.0,
                "sum": 0.0,
                "diff": 0.0,
            }
        n = float(self.n)
        return {
            "left": self.sum_sq_l / n,
            "right": self.sum_sq_r / n,
            "mid": self.sum_sq_m / n,
            "side": self.sum_sq_s / n,
            "sum": self.sum_sq_sum / n,
            "diff": self.sum_sq_diff / n,
        }

    def identity_error(self) -> float:
        """Absolute error of E_L + E_R - 2(E_M + E_S), using unnormalized sums."""
        return abs((self.sum_sq_l + self.sum_sq_r) - 2.0 * (self.sum_sq_m + self.sum_sq_s))

    def identity_ok(self) -> bool:
        scale = max(1.0, abs(self.sum_sq_l + self.sum_sq_r))
        return self.identity_error() <= IDENTITY_RTOL * scale

    def advance_silence(self, count: int) -> None:
        """Count samples that a band filter cannot pass. Energy and peaks stay zero."""
        if count > 0:
            self.n += int(count)

    def dc(self) -> tuple[float | None, float | None]:
        if self.n <= 0:
            return None, None
        return self.sum_l / self.n, self.sum_r / self.n


def stereo_metrics(accumulator: EnergyAccumulator) -> dict[str, float | int | bool | None]:
    energy = accumulator.mean_squares()
    total = energy["mid"] + energy["side"]
    silent = accumulator.n <= 0 or total <= SILENCE_ENERGY
    mid_percent = None if silent else percent(energy["mid"], total)
    side_percent = None if silent else percent(energy["side"], total)
    peak = max(accumulator.peak_l, accumulator.peak_r)
    # (E_L + E_R) / 2 equals E_M + E_S for the normalized matrix.
    stereo_energy = 0.5 * (energy["left"] + energy["right"])
    dc_l, dc_r = accumulator.dc()
    silence_percent = None if accumulator.n <= 0 else 100.0 * accumulator.silence_count / accumulator.n
    return {
        "samples": accumulator.n,
        "energy_left": energy["left"],
        "energy_right": energy["right"],
        "energy_mid": energy["mid"],
        "energy_side": energy["side"],
        "energy_sum": energy["sum"],
        "energy_diff": energy["diff"],
        "stereo_energy": stereo_energy,
        "identity_error": accumulator.identity_error() / accumulator.n if accumulator.n else 0.0,
        "identity_ok": accumulator.identity_ok(),
        "mid_percent": mid_percent,
        "side_percent": side_percent,
        "side_mid_db": None if silent else ratio_db(energy["side"], energy["mid"]),
        "mono_energy_delta_db": None if silent else ratio_db(energy["mid"], stereo_energy),
        "mono_retention_percent": mid_percent,
        "left_rms_dbfs": mean_square_dbfs(energy["left"]),
        "right_rms_dbfs": mean_square_dbfs(energy["right"]),
        "mid_rms_dbfs": mean_square_dbfs(energy["mid"]),
        "side_rms_dbfs": mean_square_dbfs(energy["side"]),
        "sum_rms_dbfs": mean_square_dbfs(energy["sum"]),
        "diff_rms_dbfs": mean_square_dbfs(energy["diff"]),
        "stereo_rms_dbfs": mean_square_dbfs(stereo_energy),
        "left_peak": accumulator.peak_l if accumulator.n else None,
        "right_peak": accumulator.peak_r if accumulator.n else None,
        "mid_peak": accumulator.peak_m if accumulator.n else None,
        "side_peak": accumulator.peak_s if accumulator.n else None,
        "left_peak_dbfs": amplitude_dbfs_or_none(accumulator.peak_l, accumulator.n),
        "right_peak_dbfs": amplitude_dbfs_or_none(accumulator.peak_r, accumulator.n),
        "mid_peak_dbfs": amplitude_dbfs_or_none(accumulator.peak_m, accumulator.n),
        "side_peak_dbfs": amplitude_dbfs_or_none(accumulator.peak_s, accumulator.n),
        "sample_peak_dbfs": amplitude_dbfs_or_none(peak, accumulator.n),
        "stereo_peak_dbfs": amplitude_dbfs_or_none(peak, accumulator.n),
        "balance_db": None if silent else balance_db(energy["left"], energy["right"]),
        "crest_factor_db": crest_db(peak, stereo_energy),
        "dc_left": dc_l,
        "dc_right": dc_r,
        "clip_count": accumulator.clip_count,
        "silence_percent": silence_percent,
        "silent": silent,
    }


def amplitude_dbfs_or_none(amplitude: float, samples: int) -> float | None:
    if samples <= 0:
        return None
    return amplitude_dbfs(amplitude)


def crest_db(peak: float, mean_square: float) -> float | None:
    if peak <= 0.0 or mean_square <= 0.0:
        return None
    rms = mean_square**0.5
    peak_db = amplitude_dbfs(peak)
    rms_db = amplitude_dbfs(rms)
    if peak_db is None or rms_db is None:
        return None
    return floor_db(peak_db - rms_db)


def balance_db(energy_left: float, energy_right: float) -> float | None:
    """Positive when the left channel carries more energy. 20 log10(rms_L / rms_R)."""
    left = finite(energy_left)
    right = finite(energy_right)
    if left is None or right is None or left <= 0.0 or right <= 0.0:
        return None
    ratio = ratio_db(left, right)
    if ratio is None:
        return None
    return floor_db(2.0 * ratio)
