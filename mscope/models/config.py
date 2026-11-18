"""Analysis configuration. The canonical dictionary is what gets hashed."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace

from mscope import EXPERIMENTAL_FORMULA_VERSION, SCHEMA_VERSION, __version__
from mscope.dsp.fingerprint import FINGERPRINT_ALGORITHM

# Provisional v0 weights. They are versioned and expected to move after
# listening tests. Raw component measurements stay authoritative.
EXPERIMENTAL_WEIGHTS = {
    "bass_mono_retention": 0.30,
    "core_band_retention": 0.30,
    "presence_band_retention": 0.20,
    "negative_correlation_complement": 0.10,
    "lf_side_complement": 0.10,
}

CORE_LABELS = {
    "core": "Core-band retention",
    "core_wide": "Core-band retention",
    "presence": "Presence-band retention",
}


@dataclass(frozen=True)
class Band:
    name: str
    low_hz: float
    high_hz: float
    label: str = ""

    def __post_init__(self) -> None:
        if self.low_hz < 0 or self.high_hz <= self.low_hz:
            raise ValueError(f"Band '{self.name}' needs 0 <= low < high (got {self.low_hz}..{self.high_hz})")

    def to_dict(self) -> dict:
        payload = {"name": self.name, "low_hz": self.low_hz, "high_hz": self.high_hz}
        if self.label:
            payload["label"] = self.label
        return payload


def _bands(*rows: tuple[str, float, float, str]) -> tuple[Band, ...]:
    return tuple(Band(name, low, high, label) for name, low, high, label in rows)


DEFAULT_BANDS = _bands(
    ("sub", 20.0, 80.0, "sub"),
    ("bass", 80.0, 250.0, "bass"),
    ("low_mid", 250.0, 500.0, "low-mid"),
    ("mid", 500.0, 2000.0, "mid"),
    ("presence", 2000.0, 6000.0, "presence"),
    ("brilliance", 6000.0, 12000.0, "brilliance"),
    ("air", 12000.0, 20000.0, "air"),
)

HYPOTHESIS_BANDS = _bands(
    ("low", 20.0, 250.0, "20-250 Hz"),
    ("low_mid", 250.0, 500.0, "250-500 Hz"),
    ("mid", 500.0, 2000.0, "500-2000 Hz"),
    ("presence", 2000.0, 6000.0, "2000-6000 Hz"),
    ("high", 6000.0, 20000.0, "6000-20000 Hz"),
)

CORE_BANDS = _bands(
    ("core", 250.0, 2000.0, "Core-band retention"),
    ("core_wide", 500.0, 4000.0, "Core-band retention"),
    ("presence", 2000.0, 6000.0, "Presence-band retention"),
)


@dataclass(frozen=True)
class Thresholds:
    strong_anti_phase_correlation: float = -0.5
    anti_phase_window_correlation: float = -0.5
    anti_phase_duration_percent: float = 1.0
    lf_side_percent: float = 5.0
    lf_side_percent_250: float = 8.0
    hf_mono_retention_min: float = 70.0
    negative_correlation_window_percent: float = 5.0
    bass_centered_mid_percent: float = 95.0
    core_retention_min: float = 85.0
    hf_side_notable_percent: float = 25.0
    dc_offset_dbfs: float = -40.0

    def to_dict(self) -> dict[str, float]:
        return {
            "strong_anti_phase_correlation": self.strong_anti_phase_correlation,
            "anti_phase_window_correlation": self.anti_phase_window_correlation,
            "anti_phase_duration_percent": self.anti_phase_duration_percent,
            "lf_side_percent": self.lf_side_percent,
            "lf_side_percent_250": self.lf_side_percent_250,
            "hf_mono_retention_min": self.hf_mono_retention_min,
            "negative_correlation_window_percent": self.negative_correlation_window_percent,
            "bass_centered_mid_percent": self.bass_centered_mid_percent,
            "core_retention_min": self.core_retention_min,
            "hf_side_notable_percent": self.hf_side_notable_percent,
            "dc_offset_dbfs": self.dc_offset_dbfs,
        }

    def replace_named(self, name: str, value: float) -> "Thresholds":
        key = name.strip().lower().replace("-", "_")
        if key not in self.to_dict():
            known = ", ".join(self.to_dict())
            raise ValueError(f"Unknown threshold '{name}'. Known thresholds: {known}")
        return replace(self, **{key: float(value)})


@dataclass(frozen=True)
class AnalysisConfig:
    bands: tuple[Band, ...] = DEFAULT_BANDS
    hypothesis_bands: tuple[Band, ...] = HYPOTHESIS_BANDS
    bass_cutoffs_hz: tuple[float, ...] = (120.0, 250.0, 500.0)
    core_bands: tuple[Band, ...] = CORE_BANDS
    fft_size: int = 8192
    hop_size: int | None = None
    window: str = "hann"
    timeline_seconds: float = 1.0
    include_timeline: bool = False
    short_correlation_seconds: float = 0.1
    rms_short_seconds: float = 0.4
    rms_long_seconds: float = 3.0
    silence_dbfs: float = -80.0
    clip_threshold: float = 0.999
    true_peak: bool = False
    true_peak_oversample: int = 4
    lufs: bool = True
    experimental_index: bool = True
    partial_window_fraction: float = 0.1
    thresholds: Thresholds = Thresholds()

    def __post_init__(self) -> None:
        if self.fft_size < 256 or self.fft_size & (self.fft_size - 1):
            raise ValueError("FFT size must be a power of two and at least 256")
        hop = self.resolved_hop
        if hop <= 0 or hop > self.fft_size:
            raise ValueError("Hop size must be between 1 and the FFT size")
        if self.timeline_seconds <= 0 or self.short_correlation_seconds <= 0:
            raise ValueError("Window lengths must be positive")
        if not self.bass_cutoffs_hz:
            raise ValueError("At least one bass cutoff is required")

    @property
    def resolved_hop(self) -> int:
        if self.hop_size is None:
            return self.fft_size // 2
        return int(self.hop_size)

    def to_dict(self) -> dict:
        weights = dict(EXPERIMENTAL_WEIGHTS) if self.experimental_index else None
        return {
            "bands": [band.to_dict() for band in self.bands],
            "hypothesis_bands": [band.to_dict() for band in self.hypothesis_bands],
            "bass_cutoffs_hz": list(self.bass_cutoffs_hz),
            "core_bands": [band.to_dict() for band in self.core_bands],
            "fft_size": self.fft_size,
            "hop_size": self.resolved_hop,
            "window": self.window,
            "detrend": False,
            "spectrum_scaling": "spectrum",
            "timeline_seconds": self.timeline_seconds,
            "include_timeline": self.include_timeline,
            "short_correlation_seconds": self.short_correlation_seconds,
            "rms_short_seconds": self.rms_short_seconds,
            "rms_long_seconds": self.rms_long_seconds,
            "silence_dbfs": self.silence_dbfs,
            "clip_threshold": self.clip_threshold,
            "true_peak": self.true_peak,
            "true_peak_oversample": self.true_peak_oversample,
            "lufs": self.lufs,
            "lufs_hop_seconds": 0.1,
            "experimental_index": self.experimental_index,
            "experimental_formula_version": EXPERIMENTAL_FORMULA_VERSION if self.experimental_index else None,
            "experimental_weights": weights,
            "partial_window_fraction": self.partial_window_fraction,
            "spectral_energy_floor_ratio": 1e-6,
            "thresholds": self.thresholds.to_dict(),
        }

    def identity_dict(self) -> dict:
        """Versions that must match before a saved report can be reused.

        The git build id is provenance. It stays out of this dictionary so a
        new commit does not change the configuration hash.
        """
        return {
            "analyzer_version": __version__,
            "schema_version": SCHEMA_VERSION,
            "formula_version": EXPERIMENTAL_FORMULA_VERSION,
            "fingerprint_algorithm": FINGERPRINT_ALGORITHM,
        }

    def hash(self) -> str:
        body = {"identity": self.identity_dict(), "parameters": self.to_dict()}
        payload = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def with_updates(self, **changes: object) -> "AnalysisConfig":
        return replace(self, **changes)


def parse_band_list(spec: str, default_label: str | None = None) -> tuple[Band, ...]:
    """Parse ``low-high:name`` items separated by commas."""
    bands: list[Band] = []
    for raw in spec.split(","):
        piece = raw.strip()
        if not piece:
            continue
        if ":" not in piece or "-" not in piece.split(":", 1)[0]:
            raise ValueError(f"Band '{piece}' must look like 20-80:sub")
        span, name = piece.split(":", 1)
        low_text, high_text = span.split("-", 1)
        name = name.strip()
        label = CORE_LABELS.get(name, default_label or name)
        bands.append(Band(name, float(low_text), float(high_text), label))
    if not bands:
        raise ValueError("Band list is empty")
    return tuple(bands)


def parse_cutoffs(spec: str) -> tuple[float, ...]:
    values = tuple(float(piece) for piece in spec.split(",") if piece.strip())
    if not values or any(value <= 0 for value in values):
        raise ValueError("Bass cutoffs must be positive Hz values, for example 120,250,500")
    return values
