"""Absolute levels for the full signal and for each analysis band.

Mid and Side percentages stay on the Welch spectrum. These levels are the
mean square and peak of a time-domain Butterworth bandpass, so a quiet band
and a loud band with the same Mid percentage do not look alike.

The filter is 4th-order Butterworth, second-order sections, one filter per
distinct frequency edge. Bands that share edges share one filtered signal.
A band that sits above Nyquist is silence. Passband gain is unity at the
geometric center of a bandpass. This is not a perfect partition of the spectrum.

Crest factor is the stereo peak minus the stereo RMS, both in dBFS:

    stereo_peak_dbfs = 20 log10(max(max(|L|), max(|R|)))
    stereo_rms_dbfs  = 10 log10((E_L + E_R) / 2)
    crest_factor_db  = stereo_peak_dbfs - stereo_rms_dbfs

``mono_energy_delta_db`` is ``10 log10(E_M / stereo_energy)``. It is the
normalized gap between stereo energy and the Mid component, not the electrical
gain of a raw L+R sum. Silence and a zero numerator stay null; the display
renders that null as ``-inf`` when Mid is absent and the band is not silent.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.signal import butter, sosfilt

from mscope.dsp.energy import EnergyAccumulator, stereo_metrics
from mscope.dsp.matrix import mid_side
from mscope.dsp.numbers import DB_FLOOR, finite, floor_db

BAND_FILTER_ORDER = 4
# Edges closer than this are the same filter. Band declarations are in Hz.
_EDGE_DIGITS = 6
# Just below the displayed silence floor. A rung-out Butterworth falls into
# denormals, and those states make the next silent block tens of times slower
# while printing peaks around -6000 dB. Flush them to exact zero instead.
FLUSH_AMPLITUDE = 10.0 ** ((DB_FLOOR - 10.0) / 20.0)


def edge_key(low_hz: float, high_hz: float) -> tuple[float, float]:
    return (round(float(low_hz), _EDGE_DIGITS), round(float(high_hz), _EDGE_DIGITS))


def _peak(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.max(np.abs(samples)))


def _zi_quiet(zi: np.ndarray | None) -> bool:
    if zi is None or zi.size == 0:
        return True
    return float(np.max(np.abs(zi))) <= FLUSH_AMPLITUDE


def design_band_sos(sample_rate: int, low_hz: float, high_hz: float) -> np.ndarray | None:
    """Return SOS coefficients, or None when the band cannot pass this rate."""
    if sample_rate <= 0:
        return None
    nyquist = float(sample_rate) * 0.5
    low = float(low_hz)
    high = float(high_hz)
    if low >= nyquist * 0.999 or high <= 0.0:
        return None
    high = min(high, nyquist * 0.999)
    if low <= 0.0:
        return butter(BAND_FILTER_ORDER, high, btype="lowpass", output="sos", fs=sample_rate)
    if high <= low:
        return None
    if high >= nyquist * 0.99:
        return butter(BAND_FILTER_ORDER, low, btype="highpass", output="sos", fs=sample_rate)
    return butter(BAND_FILTER_ORDER, [low, high], btype="bandpass", output="sos", fs=sample_rate)


def absolute_fields(metrics: dict, *, fullband_stereo_rms_dbfs: float | None = None) -> dict:
    """Level block derived from ``stereo_metrics``. Does not include Mid percent."""
    stereo_rms = finite(metrics.get("stereo_rms_dbfs"))
    fullband = finite(fullband_stereo_rms_dbfs)
    relative = None if stereo_rms is None or fullband is None else floor_db(stereo_rms - fullband)
    return {
        "left_energy": metrics.get("energy_left"),
        "right_energy": metrics.get("energy_right"),
        "mid_energy": metrics.get("energy_mid"),
        "side_energy": metrics.get("energy_side"),
        "stereo_energy": metrics.get("stereo_energy"),
        "left_rms_dbfs": metrics.get("left_rms_dbfs"),
        "right_rms_dbfs": metrics.get("right_rms_dbfs"),
        "mid_rms_dbfs": metrics.get("mid_rms_dbfs"),
        "side_rms_dbfs": metrics.get("side_rms_dbfs"),
        "stereo_rms_dbfs": metrics.get("stereo_rms_dbfs"),
        "left_peak_dbfs": metrics.get("left_peak_dbfs"),
        "right_peak_dbfs": metrics.get("right_peak_dbfs"),
        "mid_peak_dbfs": metrics.get("mid_peak_dbfs"),
        "side_peak_dbfs": metrics.get("side_peak_dbfs"),
        "stereo_peak_dbfs": metrics.get("stereo_peak_dbfs"),
        "crest_factor_db": metrics.get("crest_factor_db"),
        "relative_band_level_db": relative,
        "mono_energy_delta_db": metrics.get("mono_energy_delta_db"),
    }


def block_stats(left: np.ndarray, right: np.ndarray) -> dict:
    """Sum of squares and peaks for one already-filtered block."""
    frames = int(left.shape[0])
    if frames <= 0:
        return _empty_block(0)
    mid, side = mid_side(left, right)
    return {
        "frames": frames,
        "sum_sq_l": float(np.dot(left, left)),
        "sum_sq_r": float(np.dot(right, right)),
        "sum_sq_m": float(np.dot(mid, mid)),
        "sum_sq_s": float(np.dot(side, side)),
        "peak_l": float(np.max(np.abs(left))),
        "peak_r": float(np.max(np.abs(right))),
        "peak_m": float(np.max(np.abs(mid))),
        "peak_s": float(np.max(np.abs(side))),
    }


def _empty_block(frames: int) -> dict:
    return {
        "frames": int(frames),
        "sum_sq_l": 0.0,
        "sum_sq_r": 0.0,
        "sum_sq_m": 0.0,
        "sum_sq_s": 0.0,
        "peak_l": 0.0,
        "peak_r": 0.0,
        "peak_m": 0.0,
        "peak_s": 0.0,
    }


def metrics_from_sums(sums: dict, *, silence_amplitude: float, clip_threshold: float) -> dict:
    """Run the normal stereo formulas on summed block statistics."""
    accumulator = EnergyAccumulator(silence_amplitude, clip_threshold)
    accumulator.n = int(sums["frames"])
    accumulator.sum_sq_l = float(sums["sum_sq_l"])
    accumulator.sum_sq_r = float(sums["sum_sq_r"])
    accumulator.sum_sq_m = float(sums["sum_sq_m"])
    accumulator.sum_sq_s = float(sums["sum_sq_s"])
    accumulator.peak_l = float(sums["peak_l"])
    accumulator.peak_r = float(sums["peak_r"])
    accumulator.peak_m = float(sums["peak_m"])
    accumulator.peak_s = float(sums["peak_s"])
    return stereo_metrics(accumulator)


class BandLevelTracker:
    """Streaming Butterworth levels for every distinct band edge."""

    def __init__(
        self,
        sample_rate: int,
        bands,
        silence_amplitude: float,
        clip_threshold: float,
        *,
        hop_frames: int = 0,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.silence_amplitude = float(silence_amplitude)
        self.clip_threshold = float(clip_threshold)
        self.hop_frames = max(0, int(hop_frames))
        self.completed_hops: list[tuple[np.ndarray, np.ndarray, dict]] = []
        self._rem_l = np.zeros(0, dtype=np.float64)
        self._rem_r = np.zeros(0, dtype=np.float64)
        self._rem_f: dict[tuple[float, float], tuple[np.ndarray, np.ndarray] | None] = {}
        self._groups: dict[tuple[float, float], dict] = {}
        for band in bands:
            key = edge_key(band.low_hz, band.high_hz)
            if key not in self._groups:
                self._groups[key] = self._new_group(key[0], key[1])

    def _new_group(self, low_hz: float, high_hz: float) -> dict:
        sos = design_band_sos(self.sample_rate, low_hz, high_hz)
        zeros = None if sos is None else np.zeros((sos.shape[0], 2), dtype=np.float64)
        return {
            "sos": sos,
            "zi_l": None if zeros is None else zeros.copy(),
            "zi_r": None if zeros is None else zeros.copy(),
            "energy": EnergyAccumulator(self.silence_amplitude, self.clip_threshold),
        }

    def push(self, left: np.ndarray, right: np.ndarray) -> dict[tuple[float, float], dict]:
        """Filter one block and return that block's sums. The lifetime accumulator stays."""
        count = int(left.shape[0])
        if count <= 0:
            return {}
        left = np.ascontiguousarray(left, dtype=np.float64)
        right = np.ascontiguousarray(right, dtype=np.float64)
        input_quiet = _peak(left) <= FLUSH_AMPLITUDE and _peak(right) <= FLUSH_AMPLITUDE
        stats: dict[tuple[float, float], dict] = {}
        filtered: dict[tuple[float, float], tuple[np.ndarray, np.ndarray] | None] = {}
        for key, group in self._groups.items():
            sos = group["sos"]
            if sos is None:
                group["energy"].advance_silence(count)
                stats[key] = _empty_block(count)
                filtered[key] = None
                continue
            if input_quiet and _zi_quiet(group["zi_l"]) and _zi_quiet(group["zi_r"]):
                group["energy"].advance_silence(count)
                stats[key] = _empty_block(count)
                filtered[key] = None
                continue
            filtered_l, zi_l = sosfilt(sos, left, zi=group["zi_l"])
            filtered_r, zi_r = sosfilt(sos, right, zi=group["zi_r"])
            if _peak(filtered_l) <= FLUSH_AMPLITUDE and _peak(filtered_r) <= FLUSH_AMPLITUDE:
                group["zi_l"] = np.zeros_like(zi_l)
                group["zi_r"] = np.zeros_like(zi_r)
                group["energy"].advance_silence(count)
                stats[key] = _empty_block(count)
                filtered[key] = None
                continue
            group["zi_l"] = zi_l
            group["zi_r"] = zi_r
            group["energy"].push(filtered_l, filtered_r)
            stats[key] = block_stats(filtered_l, filtered_r)
            filtered[key] = (filtered_l, filtered_r)
        self._emit_hops(left, right, filtered)
        return stats

    def reset(self) -> None:
        for key, group in self._groups.items():
            self._groups[key] = self._new_group(key[0], key[1])
            del group
        self._rem_l = np.zeros(0, dtype=np.float64)
        self._rem_r = np.zeros(0, dtype=np.float64)
        self._rem_f = {}
        self.completed_hops = []

    def _emit_hops(
        self,
        raw_l: np.ndarray,
        raw_r: np.ndarray,
        filtered: dict[tuple[float, float], tuple[np.ndarray, np.ndarray] | None],
    ) -> None:
        """Slice the block that was just filtered. This does not filter again."""
        hop = self.hop_frames
        if hop <= 0:
            self.completed_hops = []
            return
        raw_l = raw_l if self._rem_l.size == 0 else np.concatenate([self._rem_l, raw_l])
        raw_r = raw_r if self._rem_r.size == 0 else np.concatenate([self._rem_r, raw_r])
        streams: dict[tuple[float, float], tuple[np.ndarray, np.ndarray] | None] = {}
        for key, pair in filtered.items():
            previous = self._rem_f.get(key)
            if pair is None:
                streams[key] = None
                continue
            if previous is None or previous[0].size == 0:
                streams[key] = pair
            else:
                streams[key] = (np.concatenate([previous[0], pair[0]]), np.concatenate([previous[1], pair[1]]))
        total = int(raw_l.shape[0])
        count = total // hop
        hops = []
        for index in range(count):
            start = index * hop
            stop = start + hop
            edges = {}
            for key, pair in streams.items():
                edges[key] = _empty_block(hop) if pair is None else block_stats(pair[0][start:stop], pair[1][start:stop])
            hops.append((raw_l[start:stop].copy(), raw_r[start:stop].copy(), edges))
        rest = count * hop
        self._rem_l = np.array(raw_l[rest:], dtype=np.float64, copy=True)
        self._rem_r = np.array(raw_r[rest:], dtype=np.float64, copy=True)
        self._rem_f = {}
        for key, pair in streams.items():
            if pair is None:
                self._rem_f[key] = None
            else:
                self._rem_f[key] = (
                    np.array(pair[0][rest:], dtype=np.float64, copy=True),
                    np.array(pair[1][rest:], dtype=np.float64, copy=True),
                )
        self.completed_hops = hops

    def report(self, fullband_stereo_rms_dbfs: float | None) -> dict[tuple[float, float], dict]:
        return {
            key: absolute_fields(stereo_metrics(group["energy"]), fullband_stereo_rms_dbfs=fullband_stereo_rms_dbfs)
            for key, group in self._groups.items()
        }


class RollingLevelWindow:
    """Recent hop sums from a continuous band filter.

    The live display asks for the last few seconds. Re-filtering that whole
    window on every hop would redo the same work and can stall the DSP thread.
    This keeps each hop's sums and drops hops that have fallen out of the window.
    """

    def __init__(self, capacity_frames: int) -> None:
        self.capacity = max(1, int(capacity_frames))
        self.frames = 0
        self._hops: deque[tuple[int, dict]] = deque()

    def clear(self) -> None:
        """Drop every hop. The next track must not inherit the previous window."""
        self._hops.clear()
        self.frames = 0

    def add(self, hop: dict[tuple[float, float], dict]) -> None:
        if not hop:
            return
        frames = int(next(iter(hop.values()))["frames"])
        if frames <= 0:
            return
        self._hops.append((frames, hop))
        self.frames += frames
        while len(self._hops) > 1 and self.frames > self.capacity:
            old_frames, _old = self._hops.popleft()
            self.frames -= old_frames

    def report(
        self,
        fullband_stereo_rms_dbfs: float | None,
        *,
        silence_amplitude: float,
        clip_threshold: float,
    ) -> dict[tuple[float, float], dict]:
        totals: dict[tuple[float, float], dict] = {}
        for _frames, hop in self._hops:
            for key, stats in hop.items():
                bucket = totals.get(key)
                if bucket is None:
                    bucket = _empty_block(0)
                    totals[key] = bucket
                bucket["frames"] += int(stats["frames"])
                for name in ("sum_sq_l", "sum_sq_r", "sum_sq_m", "sum_sq_s"):
                    bucket[name] += float(stats[name])
                for name in ("peak_l", "peak_r", "peak_m", "peak_s"):
                    bucket[name] = max(float(bucket[name]), float(stats[name]))
        return {
            key: absolute_fields(
                metrics_from_sums(bucket, silence_amplitude=silence_amplitude, clip_threshold=clip_threshold),
                fullband_stereo_rms_dbfs=fullband_stereo_rms_dbfs,
            )
            for key, bucket in totals.items()
        }


def attach_band_levels(items: list[dict], levels: dict[tuple[float, float], dict]) -> None:
    """Add time-domain levels. Spectral integrals move aside for side distribution."""
    for item in items:
        key = edge_key(item["low_hz"], item["high_hz"])
        extra = levels.get(key)
        if extra is None:
            continue
        item["spectral_left_energy"] = item.get("left_energy")
        item["spectral_right_energy"] = item.get("right_energy")
        item["spectral_mid_energy"] = item.get("mid_energy")
        item["spectral_side_energy"] = item.get("side_energy")
        item.update(extra)
