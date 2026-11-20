"""One logging interval of absolute levels and Welch band metrics.

The TUI keeps its rolling window. A telemetry record uses only the samples
that arrived during its own interval. Cumulative counters are added by the
caller and are not mixed into these levels.
"""

from __future__ import annotations

import numpy as np

from mscope.analysis.scbi import compute_scbi_v02, scbi_legacy
from mscope.dsp.correlation import correlation_from_sums
from mscope.dsp.energy import EnergyAccumulator, stereo_metrics
from mscope.dsp.levels import BandLevelTracker, attach_band_levels
from mscope.dsp.low_frequency import LF_DIAGNOSTIC_BANDS, apply_low_frequency_levels
from mscope.dsp.numbers import db_to_amplitude
from mscope.dsp.spectrum import WelchAccumulator, measure_band
from mscope.models.config import AnalysisConfig


class IntervalMeter:
    def __init__(self, config: AnalysisConfig, sample_rate: int, interval_seconds: float) -> None:
        if interval_seconds <= 0:
            raise ValueError("Log interval must be positive")
        self.config = config
        self.sample_rate = int(sample_rate)
        self.interval_seconds = float(interval_seconds)
        self.target = max(1, int(round(self.interval_seconds * self.sample_rate)))
        self._pending = 0
        self._energy: EnergyAccumulator
        self._levels: BandLevelTracker
        self._welch: WelchAccumulator
        self._reset()

    def push(self, left: np.ndarray, right: np.ndarray) -> list[dict]:
        """Feed one hop. Return each interval that filled up."""
        records = []
        offset = 0
        total = int(left.shape[0])
        while offset < total:
            space = self.target - self._pending
            take = min(space, total - offset)
            if take <= 0:
                break
            piece_l = left[offset : offset + take]
            piece_r = right[offset : offset + take]
            self._energy.push(piece_l, piece_r)
            self._levels.push(piece_l, piece_r)
            self._welch.push(piece_l, piece_r)
            self._pending += take
            offset += take
            if self._pending >= self.target:
                records.append(self._emit())
        return records

    def flush(self) -> dict | None:
        """Return a short final interval, or None when nothing is buffered."""
        if self._pending <= 0:
            return None
        return self._emit()

    def discard(self) -> None:
        """Drop a partial interval without logging it. Used when a new track starts."""
        self._pending = 0
        self._reset()

    def _emit(self) -> dict:
        frames = self._pending
        metrics = stereo_metrics(self._energy)
        metrics["correlation"] = (
            None
            if metrics["silent"]
            else correlation_from_sums(self._energy.sum_lr, self._energy.sum_sq_l, self._energy.sum_sq_r)
        )
        self._welch.finish()
        spectra = self._welch.spectra()
        if spectra is None:
            bands = [
                {
                    "name": band.name,
                    "label": band.label or band.name,
                    "low_hz": band.low_hz,
                    "high_hz": band.high_hz,
                    "mid_percent": None,
                    "side_percent": None,
                    "side_mid_db": None,
                    "correlation": None,
                    "mono_retention_percent": None,
                    "coherence": None,
                    "phase_deg": None,
                    "left_energy": None,
                    "right_energy": None,
                    "mid_energy": None,
                    "side_energy": None,
                }
                for band in self.config.bands
            ]
        else:
            bands = [measure_band(spectra, band.name, band.low_hz, band.high_hz, band.label) for band in self.config.bands]
        level_report = self._levels.report(metrics["stereo_rms_dbfs"])
        attach_band_levels(bands, level_report)
        if spectra is None:
            lf_items = [
                {"name": band.name, "label": band.label, "low_hz": band.low_hz, "high_hz": band.high_hz}
                for band in LF_DIAGNOSTIC_BANDS
            ]
        else:
            lf_items = [
                measure_band(spectra, band.name, band.low_hz, band.high_hz, band.label)
                for band in LF_DIAGNOSTIC_BANDS
            ]
        low_frequency = apply_low_frequency_levels(
            lf_items,
            level_report,
            metrics.get("stereo_rms_dbfs"),
            metrics.get("stereo_energy"),
        )
        silent = bool(metrics["silent"])
        payload = {
            "interval_seconds": frames / self.sample_rate,
            "interval_frames": frames,
            "overall": _overall(metrics),
            "bands": bands,
            "low_frequency": low_frequency,
            "scbi": compute_scbi_v02(bands, low_frequency, fullband_silent=silent),
            "scbi_legacy": scbi_legacy(bands, low_frequency, fullband_silent=silent),
        }
        self._pending = 0
        self._reset()
        return payload

    def _reset(self) -> None:
        silence = db_to_amplitude(self.config.silence_dbfs)
        self._energy = EnergyAccumulator(silence, self.config.clip_threshold)
        self._levels = BandLevelTracker(
            self.sample_rate,
            list(self.config.bands) + list(LF_DIAGNOSTIC_BANDS),
            silence,
            self.config.clip_threshold,
        )
        self._welch = WelchAccumulator(
            self.sample_rate,
            self.config.fft_size,
            self.config.fft_size - self.config.resolved_hop,
            self.config.window,
        )


def _overall(metrics: dict) -> dict:
    return {
        "mid_percent": metrics["mid_percent"],
        "side_percent": metrics["side_percent"],
        "side_mid_db": metrics["side_mid_db"],
        "correlation": metrics["correlation"],
        "mono_retention_percent": metrics["mono_retention_percent"],
        "mono_energy_delta_db": metrics["mono_energy_delta_db"],
        "balance_db": metrics["balance_db"],
        "left_energy": metrics["energy_left"],
        "right_energy": metrics["energy_right"],
        "mid_energy": metrics["energy_mid"],
        "side_energy": metrics["energy_side"],
        "stereo_energy": metrics["stereo_energy"],
        "left_rms_dbfs": metrics["left_rms_dbfs"],
        "right_rms_dbfs": metrics["right_rms_dbfs"],
        "mid_rms_dbfs": metrics["mid_rms_dbfs"],
        "side_rms_dbfs": metrics["side_rms_dbfs"],
        "stereo_rms_dbfs": metrics["stereo_rms_dbfs"],
        "left_peak_dbfs": metrics["left_peak_dbfs"],
        "right_peak_dbfs": metrics["right_peak_dbfs"],
        "mid_peak_dbfs": metrics["mid_peak_dbfs"],
        "side_peak_dbfs": metrics["side_peak_dbfs"],
        "stereo_peak_dbfs": metrics["stereo_peak_dbfs"],
        "crest_factor_db": metrics["crest_factor_db"],
    }
