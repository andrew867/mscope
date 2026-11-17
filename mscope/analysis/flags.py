"""Configurable observation flags.

Positive observations and problem flags are descriptive. They are not mastering
instructions, and they do not claim that a mix contains a vocal.
"""

from __future__ import annotations

from mscope.dsp.numbers import amplitude_dbfs
from mscope.models.config import Thresholds


def _named(items: list[dict], name: str) -> dict | None:
    for item in items:
        if item.get("name") == name:
            return item
    return None


def _cutoff(items: list[dict], hz: float) -> dict | None:
    for item in items:
        high = item.get("high_hz")
        low = item.get("low_hz")
        if low == 0 and high is not None and abs(float(high) - hz) < 1e-6:
            return item
    return None


def evaluate_flags(
    *,
    silent: bool,
    channel_mode: str,
    global_correlation: float | None,
    dc_left: float | None,
    dc_right: float | None,
    clip_count: int,
    identity_ok: bool,
    bass: list[dict],
    core: list[dict],
    hypothesis: list[dict],
    phase: dict,
    thresholds: Thresholds,
    spectrum_padded: bool,
    spectrum_missing: bool,
) -> list[dict]:
    flags: list[dict] = []

    def add(code: str, severity: str, message: str) -> None:
        flags.append({"code": code, "severity": severity, "message": message})

    if channel_mode == "mono":
        add("MONO SOURCE", "info", "source is mono; Side energy is zero because there is no second channel")
    elif channel_mode == "truncated":
        add("MULTICHANNEL INPUT TRUNCATED", "notice", "analyzed the first two channels")
    if spectrum_missing:
        add("SPECTRUM UNAVAILABLE", "warning", "the signal was too short to build a spectrum")
    elif spectrum_padded:
        add("SPECTRUM PADDED", "notice", "spectrum used one zero-padded frame because the signal is shorter than the FFT")
    if not identity_ok:
        add("NUMERICAL IDENTITY", "warning", "Mid/Side energy identity exceeded the numerical tolerance")

    if silent:
        add("DIGITAL SILENCE", "warning", "digital silence")
        return flags

    if clip_count > 0:
        add("CLIPPING", "warning", f"clip count {clip_count}")
    for label, value in (("left", dc_left), ("right", dc_right)):
        if value is None:
            continue
        level = amplitude_dbfs(abs(value))
        if level is not None and level >= thresholds.dc_offset_dbfs:
            add("DC OFFSET", "warning", f"{label} DC offset {level:.1f} dBFS")
            break

    minimum = phase.get("minimum_short_window_correlation")
    anti_percent = phase.get("anti_phase_duration_percent")
    anti_reasons = []
    if minimum is not None and minimum <= thresholds.strong_anti_phase_correlation:
        anti_reasons.append(f"minimum short-window correlation {minimum:+.2f}")
    if anti_percent is not None and anti_percent >= thresholds.anti_phase_duration_percent:
        anti_reasons.append(f"anti-phase duration {anti_percent:.2f}%")
    if global_correlation is not None and global_correlation <= thresholds.strong_anti_phase_correlation:
        anti_reasons.append(f"global correlation {global_correlation:+.2f}")
    if anti_reasons:
        add("STRONG ANTI-PHASE CONTENT", "warning", "strong anti-phase content (" + "; ".join(anti_reasons) + ")")

    below_120 = _cutoff(bass, 120.0)
    below_250 = _cutoff(bass, 250.0)
    if below_120 and below_120.get("side_percent") is not None and below_120["side_percent"] >= thresholds.lf_side_percent:
        add(
            "LOW-FREQUENCY SIDE ENERGY",
            "warning",
            f"low-frequency side energy ({below_120['side_percent']:.1f}% Side below 120 Hz)",
        )
    elif (
        below_250
        and below_250.get("side_percent") is not None
        and below_250["side_percent"] >= thresholds.lf_side_percent_250
    ):
        add(
            "LOW-FREQUENCY SIDE ENERGY",
            "warning",
            f"low-frequency side energy ({below_250['side_percent']:.1f}% Side below 250 Hz)",
        )

    high = _named(hypothesis, "high")
    if high and high.get("mono_retention_percent") is not None and high["mono_retention_percent"] < thresholds.hf_mono_retention_min:
        add(
            "HIGH HF MONO LOSS",
            "warning",
            f"high-frequency mono loss ({high['mono_retention_percent']:.1f}% retained above 6 kHz)",
        )
    if (
        phase.get("negative_correlation_window_percent") is not None
        and phase["negative_correlation_window_percent"] >= thresholds.negative_correlation_window_percent
    ):
        add(
            "FREQUENT NEGATIVE CORRELATION",
            "warning",
            f"frequent negative correlation ({phase['negative_correlation_window_percent']:.1f}% of windows)",
        )

    if (
        below_250
        and below_250.get("mid_percent") is not None
        and below_250["mid_percent"] >= thresholds.bass_centered_mid_percent
    ):
        add("BASS STRONGLY CENTERED", "info", "bass strongly centered")
    primary_core = _named(core, "core") or (core[0] if core else None)
    if (
        primary_core
        and primary_core.get("mono_retention_percent") is not None
        and primary_core["mono_retention_percent"] >= thresholds.core_retention_min
    ):
        add("MUSICAL CORE SURVIVES MONO", "info", "musical core survives mono")
    if (
        high
        and high.get("side_percent") is not None
        and high["side_percent"] >= thresholds.hf_side_notable_percent
    ):
        add("SUBSTANTIAL STEREO INFORMATION ABOVE 6 KHZ", "notice", "substantial stereo information above 6 kHz")
    return flags
