"""Windowed FFT / Welch spectra for L, R, M, and S.

Segments start at sample 0 and advance by the hop. Incomplete tails are not
padded into the average. Scaling is a one-sided power spectrum:

    scale = 1 / sum(window)^2
    bins other than DC and Nyquist are doubled

Mid and Side spectra are the FFTs of the normalized matrix, formed as

    FFT(M) = (FFT(L) + FFT(R)) / 2
    FFT(S) = (FFT(L) - FFT(R)) / 2

Cross-spectrum phase is angle(FFT(L) conj(FFT(R))). A positive angle means
the left channel leads the right channel.
"""

from __future__ import annotations

import math

import numpy as np

from mscope.dsp.numbers import percent, ratio_db
from mscope.dsp.windows import analysis_window

# Bands quieter than this fraction of the full spectrum (-60 dB) are reported
# as empty so FFT leakage is not treated as a real stereo condition.
SPECTRAL_ENERGY_FLOOR = 1e-6


class Spectra:
    def __init__(
        self,
        freqs: np.ndarray,
        left: np.ndarray,
        right: np.ndarray,
        mid: np.ndarray,
        side: np.ndarray,
        cross: np.ndarray,
        segments: int,
        padded: bool,
    ) -> None:
        self.freqs = freqs
        self.left = left
        self.right = right
        self.mid = mid
        self.side = side
        self.cross = cross
        self.segments = segments
        self.padded = padded

    @property
    def resolution_hz(self) -> float | None:
        if self.freqs.size < 2:
            return None
        return float(self.freqs[1] - self.freqs[0])


class WelchAccumulator:
    def __init__(self, sample_rate: int, nperseg: int, noverlap: int, window: str) -> None:
        if sample_rate <= 0:
            raise ValueError("Sample rate must be positive")
        if nperseg < 8:
            raise ValueError("FFT size must be at least 8")
        if noverlap < 0 or noverlap >= nperseg:
            raise ValueError("Hop overlap must be smaller than the FFT size")
        self.sample_rate = int(sample_rate)
        self.nperseg = int(nperseg)
        self.noverlap = int(noverlap)
        self.hop = self.nperseg - self.noverlap
        self.window_name = window
        self.window = analysis_window(window, self.nperseg)
        coherent = float(np.sum(self.window))
        if coherent == 0.0:
            raise ValueError("Analysis window sums to zero")
        self.scale = 1.0 / (coherent * coherent)
        self.freqs = np.fft.rfftfreq(self.nperseg, d=1.0 / self.sample_rate)
        self._onesided = np.ones(self.freqs.size, dtype=np.float64)
        if self.nperseg % 2 == 0:
            self._onesided[1:-1] = 2.0
        else:
            self._onesided[1:] = 2.0
        bins = self.freqs.size
        self._sum_l = np.zeros(bins, dtype=np.float64)
        self._sum_r = np.zeros(bins, dtype=np.float64)
        self._sum_m = np.zeros(bins, dtype=np.float64)
        self._sum_s = np.zeros(bins, dtype=np.float64)
        self._sum_cross = np.zeros(bins, dtype=np.complex128)
        self.segments = 0
        self._tail_l = np.zeros(0, dtype=np.float64)
        self._tail_r = np.zeros(0, dtype=np.float64)
        self._stash_l: list[np.ndarray] = []
        self._stash_r: list[np.ndarray] = []
        self._stash_n = 0
        self._stashing = True
        self.padded = False
        self.samples_seen = 0

    def reset(self) -> None:
        """Drop accumulated spectra. The next push starts a new programme."""
        bins = self.freqs.size
        self._sum_l = np.zeros(bins, dtype=np.float64)
        self._sum_r = np.zeros(bins, dtype=np.float64)
        self._sum_m = np.zeros(bins, dtype=np.float64)
        self._sum_s = np.zeros(bins, dtype=np.float64)
        self._sum_cross = np.zeros(bins, dtype=np.complex128)
        self.segments = 0
        self._tail_l = np.zeros(0, dtype=np.float64)
        self._tail_r = np.zeros(0, dtype=np.float64)
        self._stash_l = []
        self._stash_r = []
        self._stash_n = 0
        self._stashing = True
        self.padded = False
        self.samples_seen = 0

    def push(self, left: np.ndarray, right: np.ndarray) -> None:
        if left.size == 0:
            return
        self.samples_seen += int(left.shape[0])
        if self._stashing:
            self._stash_l.append(np.array(left, dtype=np.float64, copy=True))
            self._stash_r.append(np.array(right, dtype=np.float64, copy=True))
            self._stash_n += int(left.shape[0])
            if self._stash_n >= self.nperseg:
                self._stashing = False
                self._stash_l.clear()
                self._stash_r.clear()
                self._stash_n = 0
        joined_l = np.concatenate([self._tail_l, left]) if self._tail_l.size else left
        joined_r = np.concatenate([self._tail_r, right]) if self._tail_r.size else right
        pos = 0
        limit = joined_l.shape[0]
        window = self.window
        while pos + self.nperseg <= limit:
            self._accumulate(joined_l[pos : pos + self.nperseg] * window, joined_r[pos : pos + self.nperseg] * window)
            pos += self.hop
        self._tail_l = np.array(joined_l[pos:], dtype=np.float64, copy=True)
        self._tail_r = np.array(joined_r[pos:], dtype=np.float64, copy=True)

    def finish(self) -> None:
        """If the signal never filled one FFT, analyze one zero-padded frame."""
        if self.segments > 0 or self._stash_n <= 0:
            return
        left = np.concatenate(self._stash_l)
        right = np.concatenate(self._stash_r)
        length = left.shape[0]
        if length < 8:
            return
        window = analysis_window(self.window_name, length)
        coherent = float(np.sum(window))
        saved = self.scale
        self.scale = 1.0 / (coherent * coherent)
        padded_l = np.zeros(self.nperseg, dtype=np.float64)
        padded_r = np.zeros(self.nperseg, dtype=np.float64)
        padded_l[:length] = left * window
        padded_r[:length] = right * window
        self._accumulate(padded_l, padded_r)
        self.scale = saved
        self.padded = True

    def spectra(self) -> Spectra | None:
        if self.segments <= 0:
            return None
        inv = 1.0 / self.segments
        return Spectra(
            freqs=self.freqs,
            left=self._sum_l * inv,
            right=self._sum_r * inv,
            mid=self._sum_m * inv,
            side=self._sum_s * inv,
            cross=self._sum_cross * inv,
            segments=self.segments,
            padded=self.padded,
        )

    def _accumulate(self, windowed_l: np.ndarray, windowed_r: np.ndarray) -> None:
        left = np.fft.rfft(windowed_l, n=self.nperseg)
        right = np.fft.rfft(windowed_r, n=self.nperseg)
        mid = 0.5 * (left + right)
        side = 0.5 * (left - right)
        weight = self.scale * self._onesided
        self._sum_l += (left.real * left.real + left.imag * left.imag) * weight
        self._sum_r += (right.real * right.real + right.imag * right.imag) * weight
        self._sum_m += (mid.real * mid.real + mid.imag * mid.imag) * weight
        self._sum_s += (side.real * side.real + side.imag * side.imag) * weight
        self._sum_cross += (left * np.conj(right)) * weight
        self.segments += 1


def band_mask(freqs: np.ndarray, low_hz: float, high_hz: float) -> np.ndarray:
    if freqs.size == 0:
        return np.zeros(0, dtype=bool)
    nyquist = float(freqs[-1])
    if low_hz >= nyquist:
        return np.zeros(freqs.size, dtype=bool)
    high = min(float(high_hz), nyquist)
    if high >= nyquist - 1e-9:
        return (freqs >= low_hz) & (freqs <= nyquist + 1e-6)
    return (freqs >= low_hz) & (freqs < high)


def _integrated(power: np.ndarray, mask: np.ndarray) -> float:
    if power.size == 0 or not np.any(mask):
        return 0.0
    return float(np.sum(power[mask]))


def band_correlation(cross: np.ndarray, left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float | None:
    if not np.any(mask):
        return None
    energy_l = float(np.sum(left[mask]))
    energy_r = float(np.sum(right[mask]))
    if energy_l <= 0.0 or energy_r <= 0.0:
        return None
    real_cross = float(np.real(np.sum(cross[mask])))
    value = real_cross / math.sqrt(energy_l * energy_r)
    if not math.isfinite(value):
        return None
    if abs(value) > 1.0 and abs(value) - 1.0 < 1e-6:
        return math.copysign(1.0, value)
    return float(value)


def band_coherence(cross: np.ndarray, left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float | None:
    if not np.any(mask):
        return None
    pxx = left[mask]
    pyy = right[mask]
    pxy = cross[mask]
    valid = (pxx > 0.0) & (pyy > 0.0)
    if not np.any(valid):
        return None
    coherence = np.abs(pxy[valid]) ** 2 / (pxx[valid] * pyy[valid])
    coherence = np.clip(coherence, 0.0, 1.0)
    weight = pxx[valid] + pyy[valid]
    total = float(np.sum(weight))
    if total <= 0.0:
        return None
    return float(np.sum(coherence * weight) / total)


def band_phase_deg(cross: np.ndarray, left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float | None:
    """Power-weighted circular mean of the cross-spectrum phase, in degrees."""
    if not np.any(mask):
        return None
    selected = cross[mask]
    if selected.size == 0 or np.all(np.abs(selected) <= 0.0):
        return None
    weight = left[mask] + right[mask]
    if float(np.sum(weight)) <= 0.0:
        weight = np.abs(selected)
    angles = np.angle(selected)
    sine = float(np.sum(np.sin(angles) * weight))
    cosine = float(np.sum(np.cos(angles) * weight))
    if sine == 0.0 and cosine == 0.0:
        return None
    return float(np.degrees(math.atan2(sine, cosine)))


def measure_band(spectra: Spectra, name: str, low_hz: float, high_hz: float, label: str = "") -> dict:
    nyquist = float(spectra.freqs[-1]) if spectra.freqs.size else 0.0
    above = low_hz >= nyquist
    mask = band_mask(spectra.freqs, low_hz, high_hz)
    energy_m = 0.0 if above else _integrated(spectra.mid, mask)
    energy_s = 0.0 if above else _integrated(spectra.side, mask)
    energy_l = 0.0 if above else _integrated(spectra.left, mask)
    energy_r = 0.0 if above else _integrated(spectra.right, mask)
    total = energy_m + energy_s
    whole = float(np.sum(spectra.mid) + np.sum(spectra.side)) if spectra.mid.size else 0.0
    negligible = whole > 0.0 and total < whole * SPECTRAL_ENERGY_FLOOR
    empty = above or total <= 0.0 or negligible
    item = {
        "name": name,
        "label": label or name,
        "low_hz": low_hz,
        "high_hz": high_hz,
        "mid_percent": None if empty else percent(energy_m, total),
        "side_percent": None if empty else percent(energy_s, total),
        "side_mid_db": None if empty else ratio_db(energy_s, energy_m),
        "correlation": None if empty else band_correlation(spectra.cross, spectra.left, spectra.right, mask),
        "mono_retention_percent": None if empty else percent(energy_m, total),
        "coherence": None if empty else band_coherence(spectra.cross, spectra.left, spectra.right, mask),
        "phase_deg": None if empty else band_phase_deg(spectra.cross, spectra.left, spectra.right, mask),
        "mid_energy": None if above else energy_m,
        "side_energy": None if above else energy_s,
        "left_energy": None if above else energy_l,
        "right_energy": None if above else energy_r,
        "above_nyquist": above,
        "nyquist_limited": (not above) and high_hz > nyquist,
    }
    return item


def side_distribution(spectra: Spectra, bands: list[dict]) -> dict:
    total = float(np.sum(spectra.side))
    items = []
    accounted = 0.0
    for band in bands:
        energy = band.get("side_energy")
        energy_value = 0.0 if energy is None else float(energy)
        accounted += energy_value
        items.append(
            {
                "name": band["name"],
                "low_hz": band["low_hz"],
                "high_hz": band["high_hz"],
                "side_energy": band.get("side_energy"),
                "percent_of_side": None if total <= 0.0 or band.get("side_energy") is None else percent(energy_value, total),
            }
        )
    out_of_band = None if total <= 0.0 else percent(max(0.0, total - accounted), total)
    return {
        "denominator": "sum of one-sided Side power-spectrum bins",
        "total_side_energy": total if total > 0.0 else 0.0,
        "items": items,
        "out_of_band_percent": out_of_band,
        "note": (
            "Percentages use spectral Side energy, not the time-domain Side energy. "
            "Named bands cover 20 Hz to 20 kHz, so subsonic and ultrasonic bins remain out of band."
        ),
    }
