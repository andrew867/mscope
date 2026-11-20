"""Streaming analyzer shared by file and realtime modes.

The audio callback never calls this object. A worker pushes blocks that have
already left the capture thread.
"""

from __future__ import annotations

import math
from collections import deque
from datetime import datetime, timezone

import numpy as np

from mscope import ANALYZER_NAME, SCHEMA_VERSION, __version__
from mscope.buildinfo import build_info
from mscope.analysis.flags import evaluate_flags
from mscope.analysis.scbi import HOP_SECONDS, INCLUDE_SCBI_LEGACY
from mscope.analysis.temporal import BassTemporal
from mscope.dsp.correlation import correlation, series_stats
from mscope.dsp.energy import EnergyAccumulator, crest_db, stereo_metrics
from mscope.dsp.levels import BandLevelTracker, absolute_fields, attach_band_levels, edge_key, metrics_from_sums
from mscope.dsp.low_frequency import LF_DIAGNOSTIC_BANDS, apply_low_frequency_levels
from mscope.analysis.completeness import stamp_components
from mscope.dsp.fold import (
    THIRD_OCTAVE_BANDS,
    WINDOW_HOP_COUNT,
    WINDOW_STRIDE_HOPS,
    hf_delta_window_distribution,
    mono_fold_report,
    refresh_pahf_v2,
    window_distribution,
)
from mscope.dsp.loudness import LoudnessMeter, TruePeakTracker
from mscope.loudness.profiles import interpret, setup_from_names
from mscope.dsp.numbers import amplitude_dbfs, db_to_amplitude, mean_square_dbfs
from mscope.dsp.phase import anti_phase_duration, minimum_correlation
from mscope.dsp.spectrum import WelchAccumulator, measure_band, side_distribution
from mscope.dsp.windows import BlockSeries
from mscope.models.config import AnalysisConfig, Band
from mscope.models.metrics import DEFINITIONS, experimental_index


class StreamingAnalyzer:
    def __init__(
        self,
        config: AnalysisConfig,
        sample_rate: int,
        channels_in: int = 2,
        *,
        track_levels: bool = True,
        boundary_silence_seconds: float | None = None,
        loudness_setup=None,
        measure_loudness_true_peak: bool = True,
        follow_track_boundary: bool = False,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("Sample rate must be positive")
        self.config = config
        self.sample_rate = int(sample_rate)
        self.channels_in = int(channels_in)
        self.channel_mode = "stereo"
        # Live playback restarts the running measurements when a silence
        # boundary opens the next track. A file stays one programme across
        # its own gaps. The session sample clock is separate and keeps running.
        self.follow_track_boundary = bool(follow_track_boundary)
        self._session_samples = 0
        self._track_restart: str | None = None
        self._restart_announced = False
        self.energy = EnergyAccumulator(db_to_amplitude(config.silence_dbfs), config.clip_threshold)
        self.last_level_hop: dict = {}
        # The rolling live view passes track_levels=False. It reuses hop sums from
        # the session analyzer instead of filtering the whole window again.
        hop_frames = max(1, int(round(HOP_SECONDS * self.sample_rate)))
        silence = db_to_amplitude(config.silence_dbfs)
        self.levels = (
            BandLevelTracker(
                self.sample_rate,
                _level_bands(config),
                silence,
                config.clip_threshold,
                hop_frames=hop_frames,
            )
            if track_levels
            else None
        )
        self.temporal = (
            BassTemporal(
                self.sample_rate,
                hop_frames,
                silence,
                config.clip_threshold,
                boundary_silence_seconds=boundary_silence_seconds,
            )
            if track_levels
            else None
        )
        self.welch = WelchAccumulator(
            self.sample_rate,
            config.fft_size,
            config.fft_size - config.resolved_hop,
            config.window,
        )
        self._correlation = BlockSeries(self.sample_rate, config.timeline_seconds)
        self._short_correlation = BlockSeries(self.sample_rate, config.short_correlation_seconds)
        self._rms_short = BlockSeries(self.sample_rate, config.rms_short_seconds)
        self._rms_long = BlockSeries(self.sample_rate, config.rms_long_seconds)
        self._timeline = BlockSeries(self.sample_rate, config.timeline_seconds) if config.include_timeline else None
        self._timeline_cursor = 0
        self.loudness_setup = loudness_setup or setup_from_names("itu")
        self.loudness_context = "file"
        self.integration_scope = "programme"
        self.loudness = (
            LoudnessMeter(self.sample_rate, measure_true_peak=bool(measure_loudness_true_peak))
            if config.lufs
            else None
        )
        self.true_peak = TruePeakTracker(config.true_peak_oversample) if config.true_peak else None
        self._closed = False
        self._reset_window_stats()

    def reset_scbi_history(self) -> None:
        """Clear the programme score. File boundaries do this by using a new analyzer."""
        if self.temporal is not None:
            self.temporal.reset()

    def reset_programme(self) -> None:
        """Clear programme score, spectral accumulators, and integrated PAHF.

        Loudness is a separate session. This does not call the loudness reset.
        """
        self.reset_scbi_history()
        self.welch.reset()
        if self.levels is not None:
            self.levels.reset()
        self._reset_window_stats()

    def _reset_window_stats(self) -> None:
        self._window_ring: deque = deque(maxlen=WINDOW_HOP_COUNT)
        self._window_index = 0
        self._window_observed = 0
        self._window_pahf: list[float] = []
        self._window_hf: list[float] = []
        self._window_hf_delta: list[float] = []

    def _reset_track_measurements(self) -> None:
        """Drop the running programme at a live track boundary.

        The session sample clock stays. SCBI clears itself on the next active
        hop so this does not disarm the boundary.
        """
        self.welch.reset()
        if self.levels is not None:
            self.levels.reset()
        self._reset_window_stats()
        if self.loudness is not None:
            self.loudness.reset()
        self.energy.reset()
        if self.true_peak is not None:
            self.true_peak.reset()
        self._correlation.reset()
        self._short_correlation.reset()
        self._rms_short.reset()
        self._rms_long.reset()
        if self._timeline is not None:
            self._timeline.reset()
        self._timeline_cursor = 0

    def consume_track_restart(self) -> str | None:
        """Return how the live display should treat the block that just restarted a track.

        ``flush`` is the first block after the boundary: close the previous
        interval and drop the rolling window. ``discard`` is a later block
        while the boundary stays armed: drop the partial interval so silence
        does not become a stream of short records, and keep the window that
        was already cleared. None means this block continues the same programme.
        """
        action = self._track_restart
        self._track_restart = None
        return action

    def _observe_window_hop(self, raw_left: np.ndarray, raw_right: np.ndarray, edges: dict) -> None:
        """Keep one level hop. Every 1 s after the first 3 s, score that window."""
        frames = int(raw_left.shape[0])
        if frames <= 0:
            return
        bands = {}
        for key, stats in edges.items():
            bands[key] = (
                float(stats.get("sum_sq_l") or 0.0),
                float(stats.get("sum_sq_r") or 0.0),
                float(stats.get("sum_sq_m") or 0.0),
                float(stats.get("sum_sq_s") or 0.0),
                int(stats.get("frames") or 0),
            )
        self._window_ring.append((frames, float(np.dot(raw_left, raw_left) + np.dot(raw_right, raw_right)), bands))
        self._window_index += 1
        if self._window_index < WINDOW_HOP_COUNT:
            return
        if (self._window_index - WINDOW_HOP_COUNT) % WINDOW_STRIDE_HOPS != 0:
            return
        self._emit_window()

    def _emit_window(self) -> None:
        frames = 0
        sum_sq = 0.0
        totals: dict[tuple[float, float], list] = {}
        for hop_frames, hop_sum, bands in self._window_ring:
            frames += int(hop_frames)
            sum_sq += float(hop_sum)
            for key, parts in bands.items():
                bucket = totals.get(key)
                if bucket is None:
                    bucket = [0.0, 0.0, 0.0, 0.0, 0]
                    totals[key] = bucket
                for index in range(4):
                    bucket[index] += parts[index]
                bucket[4] += parts[4]
        self._window_observed += 1
        stereo_energy = 0.0 if frames <= 0 else 0.5 * sum_sq / float(frames)
        if mean_square_dbfs(stereo_energy) is None:
            return
        silence = db_to_amplitude(self.config.silence_dbfs)
        items = []
        for band in self.config.bands:
            key = edge_key(band.low_hz, band.high_hz)
            bucket = totals.get(key)
            if bucket is None or bucket[4] <= 0:
                items.append({"name": band.name, "low_hz": band.low_hz, "high_hz": band.high_hz})
                continue
            metrics = metrics_from_sums(
                {
                    "frames": bucket[4],
                    "sum_sq_l": bucket[0],
                    "sum_sq_r": bucket[1],
                    "sum_sq_m": bucket[2],
                    "sum_sq_s": bucket[3],
                    "peak_l": 0.0,
                    "peak_r": 0.0,
                    "peak_m": 0.0,
                    "peak_s": 0.0,
                },
                silence_amplitude=silence,
                clip_threshold=self.config.clip_threshold,
            )
            items.append(
                {
                    "name": band.name,
                    "low_hz": band.low_hz,
                    "high_hz": band.high_hz,
                    **absolute_fields(metrics),
                }
            )
        fold = mono_fold_report(items)
        delta = fold.get("mono_hf_delta_db")
        if isinstance(delta, (int, float)) and math.isfinite(float(delta)):
            self._window_hf_delta.append(float(delta))
        if fold.get("pahf") is None or fold.get("mono_hf_minus_core_db") is None:
            return
        self._window_pahf.append(float(fold["pahf"]))
        self._window_hf.append(float(fold["mono_hf_minus_core_db"]))

    def programme_mono_fold(self) -> dict:
        """Fold and PAHF from energy accumulated so far. This does not finalize the analyzer."""
        return self._fold_snapshot()

    def _fold_snapshot(self) -> dict:
        spectra = self.welch.spectra()
        if spectra is None:
            fold = mono_fold_report([], [], [])
        else:
            detail = _measure_bands(spectra, self.config.bands)
            hypothesis = _measure_bands(spectra, self.config.hypothesis_bands)
            bass = _bass(spectra, self.config.bass_cutoffs_hz)
            regions = _measure_bands(spectra, self.config.core_bands)
            high_resolution = _measure_bands(spectra, THIRD_OCTAVE_BANDS)
            metrics = stereo_metrics(self.energy)
            level_report = {} if self.levels is None else self.levels.report(metrics["stereo_rms_dbfs"])
            for collection in (detail, hypothesis, bass):
                attach_band_levels(collection, level_report)
            fold = mono_fold_report(detail, bass, hypothesis, high_resolution, regions)
        fold["pahf_scope"] = self.integration_scope
        fold.update(
            window_distribution(
                self._window_pahf,
                self._window_hf,
                observed=self._window_observed,
                valid=len(self._window_pahf),
            )
        )
        fold.update(
            hf_delta_window_distribution(
                self._window_hf_delta,
                observed=self._window_observed,
                valid=len(self._window_hf_delta),
            )
        )
        refresh_pahf_v2(fold)
        return fold

    def process(self, left: np.ndarray, right: np.ndarray) -> None:
        if self._closed:
            raise RuntimeError("Analyzer is already finalized")
        if left.shape != right.shape:
            raise ValueError("Left and right must have the same number of samples")
        armed = (
            self.follow_track_boundary
            and self.temporal is not None
            and self.temporal._boundary_armed
        )
        if armed:
            self._reset_track_measurements()
            if not self._restart_announced:
                self._track_restart = "flush"
                self._restart_announced = True
            else:
                self._track_restart = "discard"
        else:
            self._restart_announced = False
        count = int(left.shape[0])
        if count:
            self._session_samples += count
        self.energy.push(left, right)
        self.last_level_hop = {} if self.levels is None else self.levels.push(left, right)
        if self.levels is not None:
            for raw_left, raw_right, edges in self.levels.completed_hops:
                if self.temporal is not None:
                    self.temporal.observe(raw_left, raw_right, edges)
                self._observe_window_hop(raw_left, raw_right, edges)
            self.levels.completed_hops = []
        self.welch.push(left, right)
        self._correlation.push(left, right, _correlation_record)
        self._short_correlation.push(left, right, _correlation_record)
        self._rms_short.push(left, right, _rms_record)
        self._rms_long.push(left, right, _rms_record)
        if self._timeline is not None:
            self._timeline.push(left, right, lambda l, r, duration: _timeline_record(l, r, duration, self.config))
        if self.loudness is not None:
            self.loudness.push(left, right, mono=self.channel_mode == "mono")
        if self.true_peak is not None:
            self.true_peak.push(left, right)

    def drain_timeline(self) -> list[dict]:
        if self._timeline is None:
            return []
        _stamp(self._timeline.records)
        fresh = [dict(record) for record in self._timeline.records[self._timeline_cursor :]]
        self._timeline_cursor = len(self._timeline.records)
        return fresh

    @property
    def analyzed_samples(self) -> int:
        return self._session_samples

    @property
    def elapsed_seconds(self) -> float:
        return self._session_samples / self.sample_rate

    def build_report(self, source: dict) -> dict:
        self._close()
        metrics = stereo_metrics(self.energy)
        spectra = self.welch.spectra()
        detail = _measure_bands(spectra, self.config.bands) if spectra is not None else []
        hypothesis = _measure_bands(spectra, self.config.hypothesis_bands) if spectra is not None else []
        bass = _bass(spectra, self.config.bass_cutoffs_hz) if spectra is not None else []
        core = _measure_bands(spectra, self.config.core_bands) if spectra is not None else []
        distribution = side_distribution(spectra, detail) if spectra is not None else {
            "denominator": "sum of one-sided Side power-spectrum bins",
            "total_side_energy": None,
            "items": [],
            "out_of_band_percent": None,
        }
        level_report = {} if self.levels is None else self.levels.report(metrics["stereo_rms_dbfs"])
        for collection in (detail, hypothesis, bass, core):
            attach_band_levels(collection, level_report)
        low_frequency = _low_frequency(spectra, level_report, metrics)
        metrics["correlation"] = None if metrics["silent"] else _global_correlation(self.energy)
        correlation_stats = series_stats([record["correlation"] for record in self._correlation.records])
        anti_seconds, anti_percent = anti_phase_duration(
            self._short_correlation.records,
            self.config.thresholds.anti_phase_window_correlation,
        )
        phase = {
            "window_seconds": self.config.timeline_seconds,
            "correlation": {
                "mean": correlation_stats["mean"],
                "median": correlation_stats["median"],
                "minimum": correlation_stats["minimum"],
                "maximum": correlation_stats["maximum"],
                "p5": correlation_stats["p5"],
                "p95": correlation_stats["p95"],
                "percent_windows_below_zero": correlation_stats["percent_below_zero"],
                "window_count": len(self._correlation.records),
                "defined_window_count": correlation_stats["defined"],
            },
            "short_window_seconds": self.config.short_correlation_seconds,
            "minimum_short_window_correlation": minimum_correlation(self._short_correlation.records),
            "anti_phase_threshold": self.config.thresholds.anti_phase_window_correlation,
            "anti_phase_duration_seconds": anti_seconds,
            "anti_phase_duration_percent": anti_percent,
            "negative_correlation_window_percent": correlation_stats["percent_below_zero"],
            "frequency_coherence": [
                {
                    "name": band["name"],
                    "low_hz": band["low_hz"],
                    "high_hz": band["high_hz"],
                    "coherence": band["coherence"],
                }
                for band in detail
            ],
            "cross_spectrum_phase_deg": [
                {
                    "name": band["name"],
                    "low_hz": band["low_hz"],
                    "high_hz": band["high_hz"],
                    "phase_deg": band["phase_deg"],
                    "definition": "angle(FFT(L) * conj(FFT(R))); positive means left leads right",
                }
                for band in detail
            ],
        }
        flags = evaluate_flags(
            silent=bool(metrics["silent"]),
            channel_mode=self.channel_mode,
            global_correlation=metrics["correlation"],
            dc_left=metrics["dc_left"],
            dc_right=metrics["dc_right"],
            clip_count=int(metrics["clip_count"]),
            identity_ok=bool(metrics["identity_ok"]),
            bass=bass,
            core=core,
            hypothesis=hypothesis,
            phase=phase,
            thresholds=self.config.thresholds,
            spectrum_padded=bool(spectra and spectra.padded),
            spectrum_missing=spectra is None,
        )
        timeline = None
        if self._timeline is not None:
            _stamp(self._timeline.records)
            timeline = [_public_timeline(record) for record in self._timeline.records]
        source_out = dict(source)
        source_out["sample_rate"] = self.sample_rate
        source_out["channels"] = self.channels_in
        source_out["analyzed_sample_count"] = self.energy.n
        source_out["duration_seconds"] = self.energy.n / self.sample_rate
        source_out["channel_mode"] = self.channel_mode
        index = None
        if self.config.experimental_index:
            index = experimental_index(
                _metric(bass, 250.0, "mid_percent"),
                _named_metric(core, "core", "mono_retention_percent"),
                _named_metric(core, "presence", "mono_retention_percent"),
                phase["negative_correlation_window_percent"],
                _metric(bass, 120.0, "side_percent"),
            )
        configuration = self.config.to_dict()
        report = {
            "schema_version": SCHEMA_VERSION,
            "analyzer": {"name": ANALYZER_NAME, "version": __version__},
            "build": build_info(),
            "analyzed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "definitions": DEFINITIONS,
            "source": source_out,
            "analysis": _analysis_section(metrics),
            "bands": {
                "fft_size": self.config.fft_size,
                "hop_size": self.config.resolved_hop,
                "window": self.config.window,
                "detrend": False,
                "scaling": "spectrum",
                "segments": 0 if spectra is None else spectra.segments,
                "resolution_hz": None if spectra is None else spectra.resolution_hz,
                "padded": bool(spectra and spectra.padded),
                "items": detail,
            },
            "hypothesis_bands": hypothesis,
            "bass_coherence": bass,
            "core_stability": core,
            "side_distribution": distribution,
            "dynamics": _dynamics(self, metrics),
            "phase": phase,
            "experimental_mono_translation_index": index,
            "low_frequency": low_frequency,
            "loudness": None
            if self.loudness is None
            else interpret(self.loudness.measurement(), self.loudness_setup, context=self.loudness_context),
            "mono_fold": self._fold_snapshot(),
            "scbi": None if self.temporal is None else self.temporal.file_score(),
            "scbi_v031": None if self.temporal is None else self.temporal.file_v031(),
            "scbi_legacy": None
            if self.temporal is None or not INCLUDE_SCBI_LEGACY
            else self.temporal.legacy_score(),
            "scbi_temporal": None if self.temporal is None else self.temporal.file_temporal(),
            "scbi_programme": None if self.temporal is None else self.temporal.file_programme(),
            "scbi_now": None if self.temporal is None else self.temporal.instant(),
            "timeline": timeline,
            "flags": flags,
            "warnings": [flag for flag in flags if flag["severity"] == "warning"],
            "configuration": configuration,
            "configuration_hash": self.config.hash(),
        }
        stamp_components(report)
        return report

    def _close(self) -> None:
        if self._closed:
            return
        fraction = self.config.partial_window_fraction
        self.welch.finish()
        self._correlation.finish(_correlation_record, fraction)
        self._short_correlation.finish(_correlation_record, fraction)
        self._rms_short.finish(_rms_record, fraction)
        self._rms_long.finish(_rms_record, fraction)
        if self._timeline is not None:
            self._timeline.finish(lambda l, r, duration: _timeline_record(l, r, duration, self.config), fraction)
        if self.true_peak is not None:
            self.true_peak.finish()
        if self.loudness is not None:
            self.loudness.finish()
        self._closed = True


def _correlation_record(left: np.ndarray, right: np.ndarray, duration: float) -> dict:
    return {"correlation": correlation(left, right), "duration": duration}


def _rms_record(left: np.ndarray, right: np.ndarray, duration: float) -> dict:
    count = int(left.shape[0])
    mean_square = 0.5 * (float(np.dot(left, left)) + float(np.dot(right, right))) / count
    peak = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))))
    return {
        "duration": duration,
        "rms_dbfs": mean_square_dbfs(mean_square),
        "peak_dbfs": amplitude_dbfs(peak),
    }


def _timeline_record(left: np.ndarray, right: np.ndarray, duration: float, config: AnalysisConfig) -> dict:
    accumulator = EnergyAccumulator(db_to_amplitude(config.silence_dbfs), config.clip_threshold)
    accumulator.push(left, right)
    metrics = stereo_metrics(accumulator)
    global_correlation = None if metrics["silent"] else _global_correlation(accumulator)
    sample_rate = int(round(left.shape[0] / duration)) if duration else config.fft_size
    welch = WelchAccumulator(max(sample_rate, 1), config.fft_size, config.fft_size - config.resolved_hop, config.window)
    welch.push(left, right)
    welch.finish()
    spectra = welch.spectra()
    bands = []
    if spectra is not None:
        for band in config.bands:
            item = measure_band(spectra, band.name, band.low_hz, band.high_hz, band.label)
            bands.append(
                {
                    "name": item["name"],
                    "low_hz": item["low_hz"],
                    "high_hz": item["high_hz"],
                    "mid_percent": item["mid_percent"],
                    "side_percent": item["side_percent"],
                    "mono_retention_percent": item["mono_retention_percent"],
                    "correlation": item["correlation"],
                    "side_mid_db": item["side_mid_db"],
                }
            )
    peak = max(float(np.max(np.abs(left))), float(np.max(np.abs(right)))) if left.size else 0.0
    return {
        "duration": duration,
        "mid_percent": metrics["mid_percent"],
        "side_percent": metrics["side_percent"],
        "side_mid_db": metrics["side_mid_db"],
        "sm_db": metrics["side_mid_db"],
        "correlation": global_correlation,
        "rms_dbfs": metrics["stereo_rms_dbfs"],
        "peak_dbfs": amplitude_dbfs(peak) if left.size else None,
        "bands": bands,
    }


def _stamp(records: list[dict]) -> None:
    cursor = 0.0
    for record in records:
        duration = float(record["duration"])
        record["start"] = cursor
        cursor += duration
        record["timestamp"] = cursor


def _public_timeline(record: dict) -> dict:
    return {
        "timestamp": record["timestamp"],
        "start": record["start"],
        "duration": record["duration"],
        "mid_percent": record["mid_percent"],
        "side_percent": record["side_percent"],
        "side_mid_db": record["side_mid_db"],
        "sm_db": record["sm_db"],
        "correlation": record["correlation"],
        "rms_dbfs": record["rms_dbfs"],
        "peak_dbfs": record["peak_dbfs"],
        "bands": record["bands"],
    }


def _level_bands(config: AnalysisConfig) -> list[Band]:
    bands = list(config.bands) + list(config.hypothesis_bands) + list(config.core_bands)
    for cutoff in config.bass_cutoffs_hz:
        bands.append(Band(f"below_{cutoff:g}", 0.0, float(cutoff), f"<{cutoff:g} Hz"))
    bands.extend(LF_DIAGNOSTIC_BANDS)
    return bands


def _low_frequency(spectra, level_report: dict, metrics: dict) -> dict | None:
    if spectra is None:
        items = [
            {"name": band.name, "label": band.label, "low_hz": band.low_hz, "high_hz": band.high_hz}
            for band in LF_DIAGNOSTIC_BANDS
        ]
    else:
        items = _measure_bands(spectra, LF_DIAGNOSTIC_BANDS)
    return apply_low_frequency_levels(
        items,
        level_report,
        metrics.get("stereo_rms_dbfs"),
        metrics.get("stereo_energy"),
    )


def _measure_bands(spectra, bands) -> list[dict]:
    return [measure_band(spectra, band.name, band.low_hz, band.high_hz, band.label) for band in bands]


def _bass(spectra, cutoffs: tuple[float, ...]) -> list[dict]:
    rows = []
    for cutoff in cutoffs:
        item = measure_band(spectra, f"below_{cutoff:g}", 0.0, float(cutoff), f"<{cutoff:g} Hz")
        rows.append(item)
    return rows


def _global_correlation(accumulator: EnergyAccumulator) -> float | None:
    from mscope.dsp.correlation import correlation_from_sums

    return correlation_from_sums(accumulator.sum_lr, accumulator.sum_sq_l, accumulator.sum_sq_r)


def _analysis_section(metrics: dict) -> dict:
    return {
        "mid_percent": metrics["mid_percent"],
        "side_percent": metrics["side_percent"],
        "side_mid_db": metrics["side_mid_db"],
        "correlation": metrics["correlation"],
        "mono_retention_percent": metrics["mono_retention_percent"],
        "balance_db": metrics["balance_db"],
        "left_rms_dbfs": metrics["left_rms_dbfs"],
        "right_rms_dbfs": metrics["right_rms_dbfs"],
        "mid_rms_dbfs": metrics["mid_rms_dbfs"],
        "side_rms_dbfs": metrics["side_rms_dbfs"],
        "sum_rms_dbfs": metrics["sum_rms_dbfs"],
        "diff_rms_dbfs": metrics["diff_rms_dbfs"],
        "stereo_rms_dbfs": metrics["stereo_rms_dbfs"],
        "stereo_energy": metrics["stereo_energy"],
        "stereo_peak_dbfs": metrics["stereo_peak_dbfs"],
        "mono_energy_delta_db": metrics["mono_energy_delta_db"],
        "left_peak_dbfs": metrics["left_peak_dbfs"],
        "right_peak_dbfs": metrics["right_peak_dbfs"],
        "mid_peak_dbfs": metrics["mid_peak_dbfs"],
        "side_peak_dbfs": metrics["side_peak_dbfs"],
        "sample_peak_dbfs": metrics["sample_peak_dbfs"],
        "left_crest_factor_db": crest_db(metrics["left_peak"] or 0.0, metrics["energy_left"]),
        "right_crest_factor_db": crest_db(metrics["right_peak"] or 0.0, metrics["energy_right"]),
        "crest_factor_db": metrics["crest_factor_db"],
        "dc_offset": {"left": metrics["dc_left"], "right": metrics["dc_right"]},
        "clip_count": metrics["clip_count"],
        "silence_percent": metrics["silence_percent"],
        "energy": {
            "left": metrics["energy_left"],
            "right": metrics["energy_right"],
            "mid": metrics["energy_mid"],
            "side": metrics["energy_side"],
            "stereo": metrics["stereo_energy"],
            "sum": metrics["energy_sum"],
            "diff": metrics["energy_diff"],
            "identity_error": metrics["identity_error"],
            "identity_ok": metrics["identity_ok"],
            "note": "sum and diff are raw L+R and L-R. mid and side are normalized by 1/2.",
        },
    }


def _dynamics(analyzer: StreamingAnalyzer, metrics: dict) -> dict:
    loudness = analyzer.loudness.summary() if analyzer.loudness is not None else {
        "enabled": False,
        "integrated_lufs": None,
        "momentary_lufs_max": None,
        "short_term_lufs_max": None,
        "note": "Loudness module disabled.",
    }
    true_peak = None
    method = None
    if analyzer.true_peak is not None:
        true_peak = analyzer.true_peak.dbtp()
        method = f"resample_poly_{analyzer.config.true_peak_oversample}x_estimate"
    return {
        "sample_rms_dbfs": metrics["stereo_rms_dbfs"],
        "sample_peak_dbfs": metrics["sample_peak_dbfs"],
        "crest_factor_db": metrics["crest_factor_db"],
        "short_window_seconds": analyzer.config.rms_short_seconds,
        "short_window_rms_dbfs": _window_stats(analyzer._rms_short.records),
        "long_window_seconds": analyzer.config.rms_long_seconds,
        "long_window_rms_dbfs": _window_stats(analyzer._rms_long.records),
        "lufs": loudness,
        "true_peak_dbtp": true_peak,
        "true_peak_method": method,
        "note": "Dynamics and loudness are separate from Mid/Side energy. Mid percent is not loudness retention.",
    }


def _window_stats(records: list[dict]) -> dict:
    values = [float(record["rms_dbfs"]) for record in records if record.get("rms_dbfs") is not None]
    if not values:
        return {"count": 0, "mean": None, "minimum": None, "maximum": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": float(np.mean(array)),
        "minimum": float(np.min(array)),
        "maximum": float(np.max(array)),
    }


def _metric(rows: list[dict], cutoff: float, key: str) -> float | None:
    for row in rows:
        if row.get("high_hz") == cutoff and row.get("low_hz") == 0:
            value = row.get(key)
            return None if value is None else float(value)
    return None


def _named_metric(rows: list[dict], name: str, key: str) -> float | None:
    for row in rows:
        if row.get("name") == name:
            value = row.get(key)
            return None if value is None else float(value)
    return None
