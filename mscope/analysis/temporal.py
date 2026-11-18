"""Persistence of low-frequency character from hop energies that already exist.

The filter bank runs once per block. This module only slices those sums into
the active-programme history and reduces it. Pause does not append a bass-free
observation and does not discard the history. A vocal passage does, because
the programme is still active.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mscope.analysis.scbi import (
    ACTIVITY_ENTER_DBFS,
    ACTIVITY_EXIT_DBFS,
    BASS_PRESENT_CHARACTER,
    BASS_STRONG_CHARACTER,
    HOP_SECONDS,
    INTEGRATION_SECONDS,
    OCCUPANCY_ANCHORS,
    SCBI_V03_VERSION,
    STRONG_OCCUPANCY_ANCHORS,
    TEMPORAL_WEIGHTS,
    WARMUP_MIN_SECONDS,
    frame_bass_character,
    scbi_v03_metadata,
    spatial_stability_from_bands,
    spectral_character,
)
from mscope.dsp.correlation import correlation_from_sums
from mscope.dsp.levels import absolute_fields, edge_key, metrics_from_sums
from mscope.dsp.low_frequency import LF_DIAGNOSTIC_BANDS, low_frequency_report
from mscope.dsp.numbers import clamp, finite, power_db
from mscope.dsp.energy import SILENCE_ENERGY


@dataclass(frozen=True)
class _Hop:
    frame: float
    spectral: float
    spatial: float | None
    energy: float
    segment: int


class BassTemporal:
    """Active-programme hop history for SCBI 0.3."""

    def __init__(self, sample_rate: int, hop_frames: int, silence_amplitude: float, clip_threshold: float) -> None:
        self.sample_rate = int(sample_rate)
        self.hop_frames = max(1, int(hop_frames))
        self.hop_seconds = self.hop_frames / self.sample_rate
        self.silence_amplitude = float(silence_amplitude)
        self.clip_threshold = float(clip_threshold)
        self._hops: list[_Hop] = []
        self._active = False
        self._segment = 0

    def observe(self, raw_left: np.ndarray, raw_right: np.ndarray, edges: dict) -> None:
        full_energy, full_rms = _fullband(raw_left, raw_right)
        if not self._gate(full_rms):
            return
        low_frequency = _low_frequency(edges, full_rms, full_energy, self.silence_amplitude, self.clip_threshold)
        frame = frame_bass_character(low_frequency)
        spectral, _components = spectral_character(low_frequency)
        if frame is None or spectral is None or low_frequency is None:
            return
        spatial = spatial_stability_from_bands(
            _spatial_bands(edges, full_rms, self.silence_amplitude, self.clip_threshold)
        )
        energy = finite((low_frequency.get("energies") or {}).get("20-120"))
        self._hops.append(
            _Hop(
                frame=float(frame),
                spectral=float(spectral),
                spatial=None if spatial is None else spatial["spatial_stability"],
                energy=0.0 if energy is None else float(energy),
                segment=self._segment,
            )
        )

    def current(self) -> dict:
        """Score of the current integration window. Pause leaves this unchanged."""
        window = self._window(self._hops, INTEGRATION_SECONDS)
        return _score_window(window, self.hop_seconds, total_active=self.active_seconds)

    def compact(self) -> dict:
        """Live record for the integration window. Calibration stays in the session file."""
        window = self._window(self._hops, INTEGRATION_SECONDS)
        return _temporal_dict(window, self.hop_seconds, len(window) * self.hop_seconds)

    def file_score(self) -> dict:
        """Median of the valid rolling windows, plus that distribution."""
        scores, chosen = self._rolling(INTEGRATION_SECONDS)
        if not scores:
            empty = _empty_score(self.active_seconds)
            empty["rolling"] = _empty_distribution()
            empty["calibration"] = scbi_v03_metadata()
            return empty
        median = float(np.median(np.asarray(scores, dtype=np.float64)))
        return {
            "version": SCBI_V03_VERSION,
            "experimental": True,
            "score": median,
            "warming": self.active_seconds + 1e-9 < INTEGRATION_SECONDS,
            "spectral_character": None if chosen is None else chosen["spectral_character"],
            "temporal_persistence": None if chosen is None else chosen["temporal_persistence"],
            "spatial_stability": None if chosen is None else chosen["spatial_stability"],
            "rolling": _distribution(scores),
            "calibration": scbi_v03_metadata(),
        }

    def file_temporal(self) -> dict:
        """Whole-programme diagnostics. The rolling score still uses the integration window."""
        return _temporal_dict(self._hops, self.hop_seconds, self.active_seconds)

    def distribution(self, window_seconds: float) -> dict:
        """Rolling-score summary for one integration length. Does not filter audio."""
        scores, chosen = self._rolling(float(window_seconds))
        window = self._window(self._hops, float(window_seconds))
        return {
            "integration_seconds": float(window_seconds),
            "score": None if not scores else float(np.median(np.asarray(scores, dtype=np.float64))),
            "warming": self.active_seconds + 1e-9 < float(window_seconds),
            "spectral_character": None if chosen is None else chosen["spectral_character"],
            "temporal_persistence": None if chosen is None else chosen["temporal_persistence"],
            "spatial_stability": None if chosen is None else chosen["spatial_stability"],
            "rolling": _distribution(scores),
            "window": _temporal_dict(window, self.hop_seconds, len(window) * self.hop_seconds),
        }

    @property
    def active_seconds(self) -> float:
        return len(self._hops) * self.hop_seconds

    def _gate(self, rms: float | None) -> bool:
        level = finite(rms)
        if level is None:
            engaged = False
        elif self._active:
            engaged = level >= ACTIVITY_EXIT_DBFS
        else:
            engaged = level >= ACTIVITY_ENTER_DBFS
        if self._active and not engaged:
            self._segment += 1
        self._active = engaged
        return engaged

    def _window(self, hops: list[_Hop], seconds: float) -> list[_Hop]:
        count = max(1, int(round(float(seconds) / self.hop_seconds)))
        if len(hops) <= count:
            return list(hops)
        return hops[-count:]

    def _rolling(self, window_seconds: float) -> tuple[list[float], dict | None]:
        width = max(1, int(round(window_seconds / self.hop_seconds)))
        minimum = max(1, int(round(WARMUP_MIN_SECONDS / self.hop_seconds)))
        scores: list[float] = []
        chosen: dict | None = None
        closest = None
        for end in range(len(self._hops)):
            start = max(0, end + 1 - width)
            window = self._hops[start : end + 1]
            if len(window) < minimum:
                continue
            scored = _score_window(window, self.hop_seconds, total_active=len(window) * self.hop_seconds)
            score = scored.get("score")
            if score is None:
                continue
            scores.append(float(score))
            if closest is None or abs(float(score) - closest) < 1e-12:
                # Keep the latest window that matches the running median's neighborhood.
                chosen = scored
                closest = float(score)
        if not scores:
            return [], None
        median = float(np.median(np.asarray(scores, dtype=np.float64)))
        best = min(
            (_score_window(self._hops[max(0, end + 1 - width) : end + 1], self.hop_seconds, total_active=0)
             for end in range(minimum - 1, len(self._hops))),
            key=lambda item: abs(float(item["score"]) - median) if item.get("score") is not None else 1e9,
        )
        if best.get("score") is None:
            best = chosen
        return scores, best


def _score_window(hops: list[_Hop], hop_seconds: float, *, total_active: float) -> dict:
    seconds = len(hops) * hop_seconds
    base = {
        "version": SCBI_V03_VERSION,
        "experimental": True,
        "score": None,
        "warming": True,
        "spectral_character": None,
        "temporal_persistence": None,
        "spatial_stability": None,
        "active_history_seconds": seconds,
        "history_target_seconds": INTEGRATION_SECONDS,
        "history_fill_fraction": _fill(seconds),
    }
    if seconds + 1e-9 < WARMUP_MIN_SECONDS or not hops:
        base["active_history_seconds"] = total_active or seconds
        return base
    spectral = float(np.mean([hop.spectral for hop in hops]))
    temporal = _persistence([hop.frame for hop in hops])
    spatial = _spatial_mean(hops)
    if spectral <= 0.0 or temporal <= 0.0:
        score = 0.0
    elif spatial is None:
        score = None
    else:
        score = clamp(100.0 * spectral * temporal * spatial, 0.0, 100.0)
    base.update(
        {
            "score": score,
            "warming": seconds + 1e-9 < INTEGRATION_SECONDS,
            "spectral_character": spectral,
            "temporal_persistence": temporal,
            "spatial_stability": spatial,
        }
    )
    return base


def _persistence(frames: list[float]) -> float:
    if not frames:
        return 0.0
    array = np.asarray(frames, dtype=np.float64)
    occupancy = float(np.mean(array >= BASS_PRESENT_CHARACTER))
    strong = float(np.mean(array >= BASS_STRONG_CHARACTER))
    parts = {
        "frame_character_median": float(np.median(array)),
        "frame_character_p25": float(np.percentile(array, 25)),
        "occupancy_score": _smooth_range(occupancy, OCCUPANCY_ANCHORS),
        "strong_occupancy_score": _smooth_range(strong, STRONG_OCCUPANCY_ANCHORS),
    }
    value = sum(TEMPORAL_WEIGHTS[name] * parts[name] for name in TEMPORAL_WEIGHTS)
    return 0.0 if value < 0.0 else 1.0 if value > 1.0 else float(value)


def _smooth_range(value: float, anchors: tuple[float, float]) -> float:
    floor, ceiling = anchors
    span = ceiling - floor
    if span <= 0.0:
        return 0.0
    normalized = (value - floor) / span
    if normalized < 0.0:
        normalized = 0.0
    elif normalized > 1.0:
        normalized = 1.0
    return normalized * normalized * (3.0 - 2.0 * normalized)


def _spatial_mean(hops: list[_Hop]) -> float | None:
    weighted = [(hop.energy, hop.spatial) for hop in hops if hop.spatial is not None and hop.energy > 0.0]
    if not weighted:
        plain = [hop.spatial for hop in hops if hop.spatial is not None]
        if not plain:
            return None
        return float(np.mean(plain))
    weight = sum(item[0] for item in weighted)
    if weight <= 0.0:
        return None
    return float(sum(energy * spatial for energy, spatial in weighted) / weight)


def _temporal_dict(hops: list[_Hop], hop_seconds: float, total_active: float) -> dict:
    seconds = len(hops) * hop_seconds
    frames = [hop.frame for hop in hops]
    energies = [hop.energy for hop in hops]
    array = np.asarray(frames, dtype=np.float64) if frames else np.zeros(0)
    energy = np.asarray(energies, dtype=np.float64) if energies else np.zeros(0)
    runs = _run_seconds(hops, hop_seconds)
    p50 = _energy_db(energy, 50) if energy.size else None
    p90 = _energy_db(energy, 90) if energy.size else None
    p95 = _energy_db(energy, 95) if energy.size else None
    contrast = None if p50 is None or p90 is None else p90 - p50
    return {
        "integration_seconds": INTEGRATION_SECONDS,
        "hop_seconds": hop_seconds or HOP_SECONDS,
        "active_history_seconds": total_active,
        "history_target_seconds": INTEGRATION_SECONDS,
        "history_fill_fraction": _fill(total_active),
        "warming": total_active + 1e-9 < INTEGRATION_SECONDS,
        "bass_occupancy": None if array.size == 0 else float(np.mean(array >= BASS_PRESENT_CHARACTER)),
        "strong_bass_occupancy": None if array.size == 0 else float(np.mean(array >= BASS_STRONG_CHARACTER)),
        "frame_character_mean": None if array.size == 0 else float(np.mean(array)),
        "frame_character_p25": None if array.size == 0 else float(np.percentile(array, 25)),
        "frame_character_median": None if array.size == 0 else float(np.median(array)),
        "frame_character_p75": None if array.size == 0 else float(np.percentile(array, 75)),
        "frame_character_p90": None if array.size == 0 else float(np.percentile(array, 90)),
        "median_bass_run_seconds": runs[0],
        "p75_bass_run_seconds": runs[1],
        "longest_bass_run_seconds": runs[2],
        "lf_temporal_p50_db": p50,
        "lf_temporal_p90_db": p90,
        "lf_temporal_p95_db": p95,
        "lf_pulse_contrast_db": contrast,
        "observed_seconds": seconds,
    }


def _run_seconds(hops: list[_Hop], hop_seconds: float) -> tuple[float, float, float]:
    lengths: list[int] = []
    run = 0
    segment = None
    for hop in hops:
        if run > 0 and hop.frame >= BASS_PRESENT_CHARACTER and hop.segment == segment:
            run += 1
            continue
        if run:
            lengths.append(run)
            run = 0
        segment = hop.segment
        if hop.frame >= BASS_PRESENT_CHARACTER:
            run = 1
    if run:
        lengths.append(run)
    if not lengths:
        return 0.0, 0.0, 0.0
    seconds = np.asarray(lengths, dtype=np.float64) * hop_seconds
    return float(np.median(seconds)), float(np.percentile(seconds, 75)), float(np.max(seconds))


def _energy_db(energy: np.ndarray, percentile: float) -> float | None:
    if energy.size == 0:
        return None
    value = float(np.percentile(energy, percentile))
    if value <= SILENCE_ENERGY:
        return None
    return power_db(value)


def _distribution(scores: list[float]) -> dict:
    if not scores:
        return _empty_distribution()
    array = np.asarray(scores, dtype=np.float64)
    count = float(array.size)

    def above(threshold: float) -> float:
        return 100.0 * float(np.sum(array >= threshold)) / count

    return {
        "windows": int(array.size),
        "mean": float(np.mean(array)),
        "p25": float(np.percentile(array, 25)),
        "median": float(np.median(array)),
        "p75": float(np.percentile(array, 75)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "percent_above_50": above(50.0),
        "percent_above_70": above(70.0),
        "percent_above_80": above(80.0),
        "percent_above_90": above(90.0),
    }


def _empty_distribution() -> dict:
    return {
        "windows": 0,
        "mean": None,
        "p25": None,
        "median": None,
        "p75": None,
        "p90": None,
        "p95": None,
        "min": None,
        "max": None,
        "percent_above_50": None,
        "percent_above_70": None,
        "percent_above_80": None,
        "percent_above_90": None,
    }


def _empty_score(active_seconds: float) -> dict:
    return {
        "version": SCBI_V03_VERSION,
        "experimental": True,
        "score": None,
        "warming": True,
        "spectral_character": None,
        "temporal_persistence": None,
        "spatial_stability": None,
        "active_history_seconds": active_seconds,
        "history_target_seconds": INTEGRATION_SECONDS,
        "history_fill_fraction": _fill(active_seconds),
    }


def _fill(seconds: float) -> float:
    if INTEGRATION_SECONDS <= 0.0:
        return 0.0
    ratio = seconds / INTEGRATION_SECONDS
    if ratio < 0.0:
        return 0.0
    if ratio > 1.0:
        return 1.0
    return float(ratio)


def _fullband(left: np.ndarray, right: np.ndarray) -> tuple[float | None, float | None]:
    count = int(left.shape[0])
    if count <= 0:
        return None, None
    left_energy = float(np.dot(left, left) / count)
    right_energy = float(np.dot(right, right) / count)
    stereo = 0.5 * (left_energy + right_energy)
    if stereo <= SILENCE_ENERGY:
        return stereo, None
    return stereo, power_db(stereo)


def _low_frequency(edges: dict, full_rms, full_energy, silence: float, clip: float) -> dict | None:
    items = []
    for spec in LF_DIAGNOSTIC_BANDS:
        stats = edges.get(edge_key(spec.low_hz, spec.high_hz))
        item = {"name": spec.name, "low_hz": spec.low_hz, "high_hz": spec.high_hz}
        if stats is not None:
            item.update(_fields(stats, full_rms, silence, clip))
        items.append(item)
    return low_frequency_report(items, full_rms, full_energy)


def _spatial_bands(edges: dict, full_rms, silence: float, clip: float) -> list[dict]:
    rows = []
    for low, high in ((20.0, 80.0), (80.0, 250.0)):
        stats = edges.get(edge_key(low, high))
        if stats is None:
            continue
        row = {"low_hz": low, "high_hz": high}
        row.update(_fields(stats, full_rms, silence, clip))
        rows.append(row)
    return rows


def _fields(stats: dict, full_rms, silence: float, clip: float) -> dict:
    metrics = metrics_from_sums(stats, silence_amplitude=silence, clip_threshold=clip)
    payload = absolute_fields(metrics, fullband_stereo_rms_dbfs=full_rms)
    payload["mid_percent"] = metrics.get("mid_percent")
    payload["side_percent"] = metrics.get("side_percent")
    payload["correlation"] = correlation_from_sums(
        float(stats["sum_sq_m"]) - float(stats["sum_sq_s"]),
        float(stats["sum_sq_l"]),
        float(stats["sum_sq_r"]),
    )
    return payload
