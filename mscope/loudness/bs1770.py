"""Streaming ITU-R BS.1770-5 loudness and true-peak meter.

Annex 1, for programmes of up to five main channels: K-weighting, mean square,
channel weights, and gating of 400 ms blocks that overlap by 75 percent.
The absolute gate is -70 LKFS. The relative gate is -10 LU below the
absolute-gated loudness. LKFS and LUFS are the same number.

Annex 2 true peak uses the published 48-tap 4-phase FIR at 44.1 kHz and
48 kHz. Higher rates use less oversampling so the internal rate reaches
about 192 kHz. Floating point skips the 12.04 dB headroom shift, which
cancels out of a floating-point meter.

This module measures. It does not change the audio and it does not decide
whether a profile's target was met.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import lfilter

from mscope.dsp.numbers import DB_FLOOR, amplitude_dbfs, floor_db

IMPLEMENTATION_ID = "mscope-bs1770-1"
STANDARD_ANNEX1 = "ITU-R BS.1770-5 (11/2023) Annex 1"
STANDARD_ANNEX2 = "ITU-R BS.1770-5 (11/2023) Annex 2"

ABSOLUTE_GATE_LUFS = -70.0
RELATIVE_GATE_LU = 10.0
LRA_RELATIVE_GATE_LU = 20.0
LRA_LOW_PERCENTILE = 0.10
LRA_HIGH_PERCENTILE = 0.95
LRA_STABLE_SECONDS = 60.0
MOMENTARY_STEPS = 4
SHORT_TERM_STEPS = 30
STEP_SECONDS = 0.1
# Just under the -150 dB display floor. A denormal filter state makes the
# next silent block slow and is not a real level.
_FLUSH_AMPLITUDE = 10.0 ** ((DB_FLOOR - 10.0) / 20.0)
_EXCURSION_DBTP = (0.0, -1.0, -2.0)

# Table 1 and Table 2 of BS.1770-5, exactly as published for 48 kHz.
_STAGE1_48 = (
    np.array([1.53512485958697, -2.69169618940638, 1.19839281085285], dtype=np.float64),
    np.array([1.0, -1.69065929318241, 0.73248077421585], dtype=np.float64),
)
_STAGE2_48 = (
    np.array([1.0, -2.0, 1.0], dtype=np.float64),
    np.array([1.0, -1.99004745483398, 0.99007225036621], dtype=np.float64),
)

# Annex 2, the 4-phase 12-tap interpolator. Row 0 is the oldest tap.
_FIR_4X = np.array(
    [
        [
            0.0017089843750,
            0.0109863281250,
            -0.0196533203125,
            0.0332031250000,
            -0.0594482421875,
            0.1373291015625,
            0.9721679687500,
            -0.1022949218750,
            0.0476074218750,
            -0.0266113281250,
            0.0148925781250,
            -0.0083007812500,
        ],
        [
            -0.0291748046875,
            0.0292968750000,
            -0.0517578125000,
            0.0891113281250,
            -0.1665039062500,
            0.4650878906250,
            0.7797851562500,
            -0.2003173828125,
            0.1015625000000,
            -0.0582275390625,
            0.0330810546875,
            -0.0189208984375,
        ],
        [
            -0.0189208984375,
            0.0330810546875,
            -0.0582275390625,
            0.1015625000000,
            -0.2003173828125,
            0.7797851562500,
            0.4650878906250,
            -0.1665039062500,
            0.0891113281250,
            -0.0517578125000,
            0.0292968750000,
            -0.0291748046875,
        ],
        [
            -0.0083007812500,
            0.0148925781250,
            -0.0266113281250,
            0.0476074218750,
            -0.1022949218750,
            0.9721679687500,
            0.1373291015625,
            -0.0594482421875,
            0.0332031250000,
            -0.0196533203125,
            0.0109863281250,
            0.0017089843750,
        ],
    ],
    dtype=np.float64,
)


def oversample_factor(sample_rate: int) -> int:
    """Enough oversampling that the internal rate is at least about 192 kHz.

    44.1 kHz uses the Annex 2 4x filter and lands at 176.4 kHz. 48 kHz at 4x
    is the rate the published coefficients were written for. 96 kHz needs 2x.
    192 kHz needs none.
    """
    rate = int(sample_rate)
    if rate >= 192000:
        return 1
    if rate >= 96000:
        return 2
    return 4


def _biquad(sample_rate: int) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    if int(sample_rate) == 48000:
        return _STAGE1_48, _STAGE2_48
    return _shelf(sample_rate), _highpass(sample_rate)


def _shelf(sample_rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear shelf with the same analog constants the 48 kHz table realizes."""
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
    denominator = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / quality + k * k) / a0], dtype=np.float64)
    return numerator, denominator


def _highpass(sample_rate: float) -> tuple[np.ndarray, np.ndarray]:
    frequency = 38.13547087602444
    quality = 0.5003270373238773
    k = math.tan(math.pi * frequency / sample_rate)
    a0 = 1.0 + k / quality + k * k
    numerator = np.array([1.0 / a0, -2.0 / a0, 1.0 / a0], dtype=np.float64)
    denominator = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / quality + k * k) / a0], dtype=np.float64)
    return numerator, denominator


def _interpolator(factor: int) -> np.ndarray:
    if factor == 4:
        return _FIR_4X
    if factor == 1:
        return np.ones((1, 1), dtype=np.float64)
    taps = 24
    phase_count = 2
    n = np.arange(taps, dtype=np.float64)
    center = (taps - 1) / 2.0
    x = (n - center) / phase_count
    kernel = np.ones(taps, dtype=np.float64)
    nonzero = np.abs(x) > 1e-12
    kernel[nonzero] = np.sin(np.pi * x[nonzero]) / (np.pi * x[nonzero])
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / (taps - 1))
    kernel *= window
    phases = np.empty((phase_count, taps // phase_count), dtype=np.float64)
    for phase in range(phase_count):
        phases[phase] = kernel[phase::phase_count]
        total = float(np.sum(phases[phase]))
        if total != 0.0:
            phases[phase] /= total
    return phases


def lkfs_from_mean_square(mean_square: float) -> float | None:
    if mean_square <= 0.0 or not math.isfinite(mean_square):
        return None
    return floor_db(-0.691 + 10.0 * math.log10(mean_square))


def _gate_mean_square(lufs: float) -> float:
    return 10.0 ** ((lufs + 0.691) / 10.0)


class _KWeight:
    def __init__(self, sample_rate: int) -> None:
        (self._b1, self._a1), (self._b2, self._a2) = _biquad(sample_rate)
        self._z1 = np.zeros(2, dtype=np.float64)
        self._z2 = np.zeros(2, dtype=np.float64)

    def reset(self) -> None:
        self._z1.fill(0.0)
        self._z2.fill(0.0)

    def apply(self, samples: np.ndarray) -> np.ndarray:
        if samples.size == 0:
            return samples
        quiet_in = float(np.max(np.abs(samples))) <= _FLUSH_AMPLITUDE
        quiet_state = float(np.max(np.abs(self._z1))) <= _FLUSH_AMPLITUDE and float(np.max(np.abs(self._z2))) <= _FLUSH_AMPLITUDE
        if quiet_in and quiet_state:
            return np.zeros(samples.shape[0], dtype=np.float64)
        stage1, self._z1 = lfilter(self._b1, self._a1, samples, zi=self._z1)
        stage2, self._z2 = lfilter(self._b2, self._a2, stage1, zi=self._z2)
        if float(np.max(np.abs(stage2))) <= _FLUSH_AMPLITUDE:
            self.reset()
            return np.zeros(samples.shape[0], dtype=np.float64)
        return stage2


class _TruePeak:
    """One channel of Annex 2 true peak. State survives block boundaries."""

    def __init__(self, factor: int) -> None:
        self.factor = int(factor)
        self.coeffs = _interpolator(self.factor)
        self.taps = int(self.coeffs.shape[1])
        self.delay = np.zeros(max(0, self.taps - 1), dtype=np.float64)
        self.peak = 0.0

    def reset(self) -> None:
        self.delay.fill(0.0)
        self.peak = 0.0

    def push(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the per-input peak and the time-ordered interpolated sequence."""
        if samples.size == 0:
            empty = np.zeros(0, dtype=np.float64)
            return empty, empty
        per_sample, sequence = self._filter(samples, consume_delay=True)
        self.peak = max(self.peak, float(np.max(np.abs(sequence))) if sequence.size else 0.0)
        return per_sample, sequence

    def finish(self) -> np.ndarray:
        if self.delay.size == 0 or float(np.max(np.abs(self.delay))) == 0.0:
            self.delay.fill(0.0)
            return np.zeros(0, dtype=np.float64)
        _per_sample, sequence = self._filter(np.zeros(self.delay.shape[0], dtype=np.float64), consume_delay=True)
        if sequence.size:
            self.peak = max(self.peak, float(np.max(np.abs(sequence))))
        self.delay.fill(0.0)
        return sequence

    def _filter(self, samples: np.ndarray, *, consume_delay: bool) -> tuple[np.ndarray, np.ndarray]:
        if self.factor == 1:
            sequence = np.ascontiguousarray(samples, dtype=np.float64)
            return np.abs(sequence), sequence
        history = np.concatenate((self.delay, np.ascontiguousarray(samples, dtype=np.float64)))
        windows = sliding_window_view(history, self.taps)
        values = windows @ self.coeffs.T
        if consume_delay:
            self.delay = history[-(self.taps - 1) :].copy() if self.taps > 1 else self.delay
        per_sample = np.max(np.abs(values), axis=1)
        return per_sample, values.reshape(-1)


def channel_map(count: int) -> tuple[tuple[str, ...], tuple[float, ...], str, bool]:
    """BS.1770-5 Table 3. LFE is not an ordinary full-weight channel.

    Six channels are read as SMPTE order: L R C LFE Ls Rs. Any other count
    keeps weight 1 on every channel and is labeled unspecified.
    """
    channels = int(count)
    if channels <= 1:
        return ("M",), (1.0,), "mono", False
    if channels == 2:
        return ("L", "R"), (1.0, 1.0), "stereo", False
    if channels == 6:
        return ("L", "R", "C", "LFE", "Ls", "Rs"), (1.0, 1.0, 1.0, 0.0, 1.41, 1.41), "5.1-smpte", True
    names = tuple(f"ch{index + 1}" for index in range(channels))
    return names, tuple(1.0 for _ in names), "unspecified", True


class LoudnessMeter:
    """Incremental BS.1770-5 meter. File and live modes call the same object."""

    def __init__(self, sample_rate: int, hop_seconds: float = STEP_SECONDS, *, measure_true_peak: bool = True, channels: int = 2) -> None:
        if sample_rate <= 0:
            raise ValueError("Sample rate must be positive")
        if hop_seconds <= 0:
            raise ValueError("Loudness step must be positive")
        self.sample_rate = int(sample_rate)
        self.measure_true_peak = bool(measure_true_peak)
        self._configure_channels(channels)
        self.step = max(1, int(round(float(hop_seconds) * self.sample_rate)))
        self._reset_measurements()

    def _configure_channels(self, channels: int) -> None:
        names, weights, layout, assumed = channel_map(channels)
        self.channel_names = names
        self.channel_weights = weights
        self.layout_name = layout
        self.layout_assumed = assumed
        self._filters = [_KWeight(self.sample_rate) for _ in names]
        factor = oversample_factor(self.sample_rate) if self.measure_true_peak else 1
        self._peaks = [_TruePeak(factor if self.measure_true_peak else 1) for _ in names]
        self._factor = factor if self.measure_true_peak else 0

    def reset(self) -> None:
        """Clear integrated loudness, maxima, LRA, peaks, and excursion counts."""
        for filt in self._filters:
            filt.reset()
        for peak in self._peaks:
            peak.reset()
        self._reset_measurements()

    def _reset_measurements(self) -> None:
        self._samples = 0
        self._pending = 0
        self._pending_sq = 0.0
        self._pending_tp = 0.0
        self._sub_index = 0
        self._sub_count = 0
        self._sub_sq = 0.0
        self._fine_z: list[tuple[float, int]] = []
        self._fine_momentary_max: float | None = None
        self._fine_momentary_min: float | None = None
        self._fine_momentary_min_gated: float | None = None
        self._step_z: list[float] = []
        self._step_tp: list[float] = []
        self._block_z: list[float] = []
        self._short_z: list[float] = []
        self._momentary: list[float | None] = []
        self._short: list[float | None] = []
        self._short_max: float | None = None
        self._short_min: float | None = None
        self._short_min_gated: float | None = None
        self._psr: list[float] = []
        self._psr_min: float | None = None
        self._display_cache: dict | None = None
        self._display_at = 0
        self._momentary_bins: dict[int, int] = {}
        self._short_bins: dict[int, int] = {}
        self._history: deque[float | None] = deque(maxlen=32)
        self._sample_peak = [0.0 for _ in self.channel_names]
        self._above = [False, False, False]
        self._excursions = [0, 0, 0]
        self._finished = False
        self.momentary_updates = 0
        self.integrated_updates = 0

    def push(self, left: np.ndarray, right: np.ndarray | None = None, *, mono: bool = False) -> None:
        """Stereo entry used by the existing analyzer. Mono ignores the duplicated right channel."""
        if mono or right is None:
            self.push_channels((np.ascontiguousarray(left, dtype=np.float64),))
            return
        self.push_channels(
            (
                np.ascontiguousarray(left, dtype=np.float64),
                np.ascontiguousarray(right, dtype=np.float64),
            )
        )

    def push_channels(self, channels: tuple[np.ndarray, ...] | list[np.ndarray]) -> None:
        count = len(channels)
        if count != len(self.channel_names):
            if self._samples or self._step_z or self._pending:
                raise ValueError("Loudness channel count cannot change after audio has started")
            self._configure_channels(count)
            self._reset_measurements()
        arrays = [np.ascontiguousarray(channel, dtype=np.float64) for channel in channels]
        if not arrays or arrays[0].size == 0:
            return
        length = arrays[0].shape[0]
        if any(channel.shape[0] != length for channel in arrays):
            raise ValueError("Loudness channels must have the same number of samples")
        filtered = [self._filters[index].apply(arrays[index]) if self.channel_weights[index] != 0.0 else None for index in range(count)]
        per_sample_peak = np.zeros(length, dtype=np.float64)
        sequences: list[np.ndarray] = []
        for index, channel in enumerate(arrays):
            self._sample_peak[index] = max(self._sample_peak[index], float(np.max(np.abs(channel))) if channel.size else 0.0)
            if self.measure_true_peak:
                per_sample, sequence = self._peaks[index].push(channel)
                per_sample_peak = np.maximum(per_sample_peak, per_sample)
                sequences.append(np.abs(sequence))
        if sequences:
            self._count_excursions(np.max(np.stack(sequences, axis=0), axis=0))
        self._samples += length
        offset = 0
        while offset < length:
            room = self._substep_length() - self._sub_count
            take = min(room, length - offset)
            weighted = 0.0
            for index, weight in enumerate(self.channel_weights):
                if weight == 0.0 or filtered[index] is None:
                    continue
                segment = filtered[index][offset : offset + take]
                weighted += float(weight) * float(np.dot(segment, segment))
            self._sub_sq += weighted
            self._pending_sq += weighted
            if self.measure_true_peak and take:
                peak = float(np.max(per_sample_peak[offset : offset + take]))
                self._pending_tp = max(self._pending_tp, peak)
            self._sub_count += take
            self._pending += take
            offset += take
            if self._sub_count == self._substep_length():
                self._close_substep()
            if self._pending == self.step:
                self._emit_step()

    def finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        # An incomplete 100 ms step is not a gating block. The true-peak tail is.
        if self.measure_true_peak:
            tails = [np.abs(peak.finish()) for peak in self._peaks]
            longest = max((tail.size for tail in tails), default=0)
            if longest:
                stacked = np.zeros((len(tails), longest), dtype=np.float64)
                for index, tail in enumerate(tails):
                    stacked[index, : tail.size] = tail
                self._count_excursions(np.max(stacked, axis=0))

    def summary(self) -> dict:
        """Keys the existing dynamics.lufs object already publishes."""
        current = self.measurement()
        momentary = [value for value in self._momentary if value is not None]
        short = [value for value in self._short if value is not None]
        return {
            "enabled": True,
            "method": f"{STANDARD_ANNEX1}, 400 ms blocks, 75% overlap",
            "integrated_lufs": current["integrated_lufs"],
            "gated": current["integrated_lufs"] is not None and current["relative_gate_lufs"] is not None,
            "momentary_lufs_max": current["momentary_max_lufs"],
            "momentary_lufs_mean": None if not momentary else float(sum(momentary) / len(momentary)),
            "short_term_lufs_max": current["short_term_max_lufs"],
            "short_term_lufs_mean": None if not short else float(sum(short) / len(short)),
            "ungated_lufs": current["ungated_lufs"],
            "hop_seconds": self.step / self.sample_rate,
            "momentary_window_seconds": MOMENTARY_STEPS * self.step / self.sample_rate,
            "short_term_window_seconds": SHORT_TERM_STEPS * self.step / self.sample_rate,
            "note": "Loudness is not Mid/Side energy and it is not mono-fold retention.",
        }

    def display_measurement(self) -> dict:
        """Live numbers. The full-history fields refresh about once a second.

        Momentary, short-term, peaks, and elapsed time refresh on every call.
        ``measurement()`` still rescans the whole session for a finished report.
        """
        samples = self._samples
        if self._display_cache is None or samples - self._display_at >= self.sample_rate:
            self._display_cache = self.measurement()
            self._display_at = samples
            return dict(self._display_cache)
        current = dict(self._display_cache)
        current["elapsed_seconds"] = 0.0 if self.sample_rate <= 0 else samples / self.sample_rate
        current["momentary_lufs"] = _last(self._momentary)
        current["short_term_lufs"] = _last(self._short)
        current["short_term_max_lufs"] = self._short_max
        current["short_term_min_lufs"] = self._short_min
        current["short_term_min_above_gate_lufs"] = self._short_min_gated
        current["rolling_10s_lufs"] = _rolling(self._block_z, 100)
        current["rolling_30s_lufs"] = _rolling(self._block_z, 300)
        current["psr_db"] = self._psr_min
        current["history_momentary_lufs"] = [value for value in self._history]
        sample_peak = max(self._sample_peak) if self._sample_peak else 0.0
        true_peak = max((peak.peak for peak in self._peaks), default=0.0) if self.measure_true_peak else 0.0
        sample_db = amplitude_dbfs(sample_peak)
        true_db = amplitude_dbfs(true_peak) if self.measure_true_peak else None
        integrated = current.get("integrated_lufs")
        current["sample_peak_dbfs"] = sample_db
        current["true_peak_dbtp"] = true_db
        current["sample_peak_headroom_db"] = None if sample_db is None else -sample_db
        current["true_peak_headroom_db"] = None if true_db is None else -true_db
        current["inter_sample_overshoot_db"] = None if true_db is None or sample_db is None else true_db - sample_db
        current["plr_db"] = None if true_db is None or integrated is None else true_db - integrated
        current["loudness_crest_db"] = _subtract(
            self._fine_momentary_max if self._fine_momentary_max is not None else _extreme(self._momentary, max),
            integrated,
        )
        if self.measure_true_peak:
            current["true_peak_over_0_count"] = self._excursions[0]
            current["true_peak_over_minus1_count"] = self._excursions[1]
            current["true_peak_over_minus2_count"] = self._excursions[2]
            current["sample_peak_per_channel_dbfs"] = [
                {"channel": name, "dbfs": amplitude_dbfs(peak)} for name, peak in zip(self.channel_names, self._sample_peak)
            ]
            current["true_peak_per_channel_dbtp"] = [
                {"channel": name, "dbtp": amplitude_dbfs(peak.peak)} for name, peak in zip(self.channel_names, self._peaks)
            ]
        return current

    def measurement(self) -> dict:
        integrated, ungated, absolute_gate, relative_gate = _integrated(self._block_z)
        momentary = _last(self._momentary)
        short = _last(self._short)
        sample_peak = max(self._sample_peak) if self._sample_peak else 0.0
        true_peak = max((peak.peak for peak in self._peaks), default=0.0) if self.measure_true_peak else 0.0
        sample_db = amplitude_dbfs(sample_peak)
        true_db = amplitude_dbfs(true_peak) if self.measure_true_peak else None
        excursions = list(self._excursions) if self.measure_true_peak else [None, None, None]
        return {
            "enabled": True,
            "implementation": IMPLEMENTATION_ID,
            "standard": STANDARD_ANNEX1,
            "true_peak_standard": STANDARD_ANNEX2 if self.measure_true_peak else None,
            "true_peak_measured": self.measure_true_peak,
            "true_peak_note": None
            if self.measure_true_peak
            else "True peak was not measured. sample_peak_dbfs is not a true-peak value.",
            "sample_rate_hz": self.sample_rate,
            "channels": len(self.channel_names),
            "channel_layout": self.layout_name,
            "channel_layout_assumed": self.layout_assumed,
            "channel_layout_note": _layout_note(self.layout_name, self.layout_assumed),
            "channel_weights": [
                {"channel": name, "weight": weight} for name, weight in zip(self.channel_names, self.channel_weights)
            ],
            "elapsed_seconds": self._samples / self.sample_rate,
            "momentary_lufs": momentary,
            "short_term_lufs": short,
            "integrated_lufs": integrated,
            "ungated_lufs": ungated,
            "absolute_gate_lufs": absolute_gate,
            "relative_gate_lufs": relative_gate,
            "momentary_max_lufs": self._fine_momentary_max if self._fine_momentary_max is not None else _extreme(self._momentary, max),
            "momentary_min_lufs": self._fine_momentary_min if self._fine_momentary_min is not None else _extreme(self._momentary, min),
            "momentary_min_above_gate_lufs": self._fine_momentary_min_gated
            if self._fine_momentary_min_gated is not None
            else _extreme(self._momentary, min, floor=ABSOLUTE_GATE_LUFS),
            "short_term_max_lufs": self._short_max,
            "short_term_min_lufs": self._short_min,
            "short_term_min_above_gate_lufs": self._short_min_gated,
            "lra_lu": _lra(self._short_z),
            "lra_stable": self._samples / self.sample_rate + 1e-9 >= LRA_STABLE_SECONDS,
            "rolling_10s_lufs": _rolling(self._block_z, 100),
            "rolling_30s_lufs": _rolling(self._block_z, 300),
            "rolling_note": "rolling_10s_lufs and rolling_30s_lufs are gated windows. They are not Integrated Loudness.",
            "sample_peak_dbfs": sample_db,
            "sample_peak_per_channel_dbfs": [
                {"channel": name, "dbfs": amplitude_dbfs(peak)} for name, peak in zip(self.channel_names, self._sample_peak)
            ],
            "true_peak_dbtp": true_db,
            "true_peak_per_channel_dbtp": [
                {"channel": name, "dbtp": amplitude_dbfs(peak.peak) if self.measure_true_peak else None}
                for name, peak in zip(self.channel_names, self._peaks)
            ],
            "true_peak_headroom_db": None if true_db is None else -true_db,
            "sample_peak_headroom_db": None if sample_db is None else -sample_db,
            "inter_sample_overshoot_db": None if true_db is None or sample_db is None else true_db - sample_db,
            "true_peak_over_0_count": excursions[0],
            "true_peak_over_minus1_count": excursions[1],
            "true_peak_over_minus2_count": excursions[2],
            "plr_db": None if true_db is None or integrated is None else true_db - integrated,
            "psr_db": self._psr_min,
            "psr_definition": (
                "Minimum, over each 3 s short-term window, of that window's true peak in dBTP "
                "minus that window's short-term loudness in LUFS. A smaller number is less headroom. "
                "This is a derived MScope metric, not a BS.1770 requirement."
            ),
            "plr_definition": (
                "Global true peak in dBTP minus integrated loudness in LUFS. "
                "Derived MScope metric, not a BS.1770 requirement."
            ),
            "loudness_crest_db": _subtract(_extreme(self._momentary, max), integrated),
            "momentary_histogram": _histogram(self._momentary_bins),
            "short_term_histogram": _histogram(self._short_bins),
            "histogram_bin_lufs": 1.0,
            "short_term_fraction_at_or_above": _fractions(self._short, (-20.0, -16.0)),
            "fraction_definition": (
                "Fraction of 3 s short-term windows, hopped every 100 ms, whose loudness is at or above "
                "the threshold. Overlapping windows are counted separately. This is not a unique-sample duty cycle."
            ),
            "momentary_updates": self.momentary_updates,
            "integrated_updates": self.integrated_updates,
            "history_momentary_lufs": [value for value in self._history],
            "gating_block_seconds": MOMENTARY_STEPS * self.step / self.sample_rate,
            "gating_hop_seconds": self.step / self.sample_rate,
            "momentary_window_seconds": MOMENTARY_STEPS * self.step / self.sample_rate,
            "short_term_window_seconds": SHORT_TERM_STEPS * self.step / self.sample_rate,
            "dialogue_gating": "not_applied",
            "measurement_scope": "full_programme",
            "derived_metrics": ["plr_db", "psr_db", "loudness_crest_db", "momentary_histogram", "short_term_histogram"],
        }

    def _substep_length(self) -> int:
        """10 ms slice inside the 100 ms gating step. The last slice absorbs the remainder."""
        base = max(1, self.step // 10)
        if self._sub_index >= 9:
            return max(1, self.step - base * 9)
        return base

    def _close_substep(self) -> None:
        """Track the loudest 400 ms window on a 10 ms grid.

        Integrated gating stays on the 100 ms BS.1770 grid. A file maximum
        that used only that grid would miss a 400 ms tone which starts between
        grid points, which is the Tech 3341 momentary-maximum case.
        """
        count = self._sub_count
        mean_square = 0.0 if count <= 0 else self._sub_sq / count
        self._fine_z.append((mean_square, count))
        self._sub_count = 0
        self._sub_sq = 0.0
        self._sub_index += 1
        if len(self._fine_z) >= MOMENTARY_STEPS * 10:
            window = self._fine_z[-(MOMENTARY_STEPS * 10) :]
            total = sum(samples for _mean, samples in window)
            mean = 0.0 if total <= 0 else sum(mean * samples for mean, samples in window) / total
            value = lkfs_from_mean_square(float(mean))
            if value is not None:
                if self._fine_momentary_max is None or value > self._fine_momentary_max:
                    self._fine_momentary_max = value
                if self._fine_momentary_min is None or value < self._fine_momentary_min:
                    self._fine_momentary_min = value
                if value > ABSOLUTE_GATE_LUFS and (
                    self._fine_momentary_min_gated is None or value < self._fine_momentary_min_gated
                ):
                    self._fine_momentary_min_gated = value
        if len(self._fine_z) > MOMENTARY_STEPS * 10 + 2:
            del self._fine_z[: -(MOMENTARY_STEPS * 10)]

    def _count_excursions(self, absolute: np.ndarray) -> None:
        """Count each rising crossing once. Channels at the same sample count as one event."""
        if absolute.size == 0:
            return
        for index, level in enumerate(_EXCURSION_DBTP):
            threshold = 10.0 ** (level / 20.0)
            above = absolute > threshold
            rises = 0
            if bool(above[0]) and not self._above[index]:
                rises += 1
            if above.size > 1:
                rises += int(np.count_nonzero(above[1:] & ~above[:-1]))
            self._above[index] = bool(above[-1])
            self._excursions[index] += rises

    def _emit_step(self) -> None:
        count = self._pending
        mean_square = 0.0 if count <= 0 else self._pending_sq / count
        self._step_z.append(mean_square)
        self._step_tp.append(self._pending_tp)
        self._pending = 0
        self._pending_sq = 0.0
        self._pending_tp = 0.0
        self._sub_index = 0
        if len(self._step_z) >= MOMENTARY_STEPS:
            block = float(sum(self._step_z[-MOMENTARY_STEPS:]) / MOMENTARY_STEPS)
            self._block_z.append(block)
            value = lkfs_from_mean_square(block)
            self._momentary.append(value)
            self._history.append(value)
            _bin(self._momentary_bins, value)
            self.momentary_updates += 1
            self.integrated_updates += 1
        if len(self._step_z) >= SHORT_TERM_STEPS:
            short_z = float(sum(self._step_z[-SHORT_TERM_STEPS:]) / SHORT_TERM_STEPS)
            self._short_z.append(short_z)
            value = lkfs_from_mean_square(short_z)
            self._short.append(value)
            _remember_short(self, value)
            _bin(self._short_bins, value)
            if value is not None and self.measure_true_peak:
                window_peak = max(self._step_tp[-SHORT_TERM_STEPS:])
                window_db = amplitude_dbfs(window_peak)
                if window_db is not None:
                    psr = window_db - value
                    self._psr.append(psr)
                    if self._psr_min is None or psr < self._psr_min:
                        self._psr_min = psr
        if len(self._step_z) > SHORT_TERM_STEPS:
            del self._step_z[:-SHORT_TERM_STEPS]
            del self._step_tp[:-SHORT_TERM_STEPS]


def _layout_note(layout: str, assumed: bool) -> str | None:
    if layout == "5.1-smpte":
        return "Six channels are read as SMPTE L R C LFE Ls Rs. LFE weight is 0. Surround weight is 1.41."
    if assumed:
        return "This channel count is not 1, 2, or 6. Every channel is weighted 1.0, so an LFE in the file is included."
    return None


def _remember_short(meter: LoudnessMeter, value: float | None) -> None:
    if value is None:
        return
    if meter._short_max is None or value > meter._short_max:
        meter._short_max = value
    if meter._short_min is None or value < meter._short_min:
        meter._short_min = value
    if value > ABSOLUTE_GATE_LUFS and (meter._short_min_gated is None or value < meter._short_min_gated):
        meter._short_min_gated = value


def _last(values: list[float | None]) -> float | None:
    if not values:
        return None
    return values[-1]


def _extreme(values: list[float | None], reducer, floor: float | None = None) -> float | None:
    chosen = [value for value in values if value is not None and (floor is None or value > floor)]
    if not chosen:
        return None
    return float(reducer(chosen))


def _subtract(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return left - right


def _integrated(block_z: list[float]) -> tuple[float | None, float | None, float, float | None]:
    if not block_z:
        return None, None, ABSOLUTE_GATE_LUFS, None
    values = np.asarray(block_z, dtype=np.float64)
    positive = values[values > 0.0]
    ungated = None if positive.size == 0 else lkfs_from_mean_square(float(np.mean(positive)))
    absolute_z = _gate_mean_square(ABSOLUTE_GATE_LUFS)
    above = values[values > absolute_z]
    if above.size == 0:
        return None, ungated, ABSOLUTE_GATE_LUFS, None
    absolute_loudness = lkfs_from_mean_square(float(np.mean(above)))
    if absolute_loudness is None:
        return None, ungated, ABSOLUTE_GATE_LUFS, None
    relative = absolute_loudness - RELATIVE_GATE_LU
    kept = above[above > _gate_mean_square(relative)]
    if kept.size == 0:
        return None, ungated, ABSOLUTE_GATE_LUFS, relative
    return lkfs_from_mean_square(float(np.mean(kept))), ungated, ABSOLUTE_GATE_LUFS, relative


def _rolling(block_z: list[float], hops: int) -> float | None:
    if len(block_z) < hops:
        return None
    integrated, _ungated, _absolute, _relative = _integrated(block_z[-hops:])
    return integrated


def _lra(short_z: list[float]) -> float | None:
    if len(short_z) < 2:
        return None
    values = np.asarray(short_z, dtype=np.float64)
    absolute_z = _gate_mean_square(ABSOLUTE_GATE_LUFS)
    above = values[values > absolute_z]
    if above.size < 2:
        return None
    absolute_loudness = lkfs_from_mean_square(float(np.mean(above)))
    if absolute_loudness is None:
        return None
    kept = above[above > _gate_mean_square(absolute_loudness - LRA_RELATIVE_GATE_LU)]
    if kept.size < 2:
        return None
    loudness = np.sort(np.array([-0.691 + 10.0 * math.log10(float(value)) for value in kept], dtype=np.float64))
    low = _indexed_percentile(loudness, LRA_LOW_PERCENTILE)
    high = _indexed_percentile(loudness, LRA_HIGH_PERCENTILE)
    if low is None or high is None:
        return None
    return float(high - low)


def _indexed_percentile(sorted_values: np.ndarray, fraction: float) -> float | None:
    """Same index as the non-histogram path in libebur128's Tech 3342 implementation."""
    if sorted_values.size == 0:
        return None
    index = int((sorted_values.size - 1) * fraction + 0.5)
    index = min(max(index, 0), int(sorted_values.size) - 1)
    return float(sorted_values[index])


def _bin(bins: dict[int, int], value: float | None) -> None:
    if value is None:
        return
    bins[int(math.floor(value))] = bins.get(int(math.floor(value)), 0) + 1


def _histogram(bins: dict[int, int]) -> list[dict]:
    return [{"bin_lufs": float(key), "count": bins[key]} for key in sorted(bins)]


def _fractions(values: list[float | None], thresholds: tuple[float, ...]) -> list[dict]:
    finite = [value for value in values if value is not None]
    total = len(finite)
    rows = []
    for threshold in thresholds:
        count = sum(1 for value in finite if value >= threshold)
        rows.append(
            {
                "threshold_lufs": threshold,
                "count": count,
                "windows": total,
                "fraction": None if total == 0 else count / total,
            }
        )
    return rows
