"""Experimental SCBI from band metrics the analyzer has already measured.

The score reads relative level, Mid percent, channel energy, and correlation.
It does not filter audio.
"""

# SCBI = Strip Club Bass Index. If you found this, no you didn't.

from __future__ import annotations

from dataclasses import dataclass

from mscope.dsp.energy import SILENCE_ENERGY
from mscope.dsp.low_frequency import LF_DIAGNOSTIC_BANDS
from mscope.dsp.numbers import clamp, finite

SCBI_VERSION = "0.1.0"
SCBI_V02_VERSION = "0.2.0"
SCBI_V03_VERSION = "0.3.0"
SCBI_V031_VERSION = "0.3.1"
SCBI_V032_VERSION = "0.3.2"
# Changing a value below changes scores. Bump the SCBI version that uses it.
BALANCE_MODIFIER = 0.25
PHASE_MODIFIER = 0.25
ENERGY_EPSILON = 1e-12
# File reports keep the previous SCBI beside the current one during calibration.
# Set this false to stop the extra calculation after the anchors settle.
INCLUDE_SCBI_LEGACY = True

# Provisional SCBI 0.2 anchors. A change here requires SCBI_V02_VERSION to move.
# These are synthetic controls, not measurements of any released recording.
# A centered 30-50 Hz tone puts 20-60 Hz within about 1 dB of the full-band RMS.
# A centered 70 Hz tone leaves 20-60 Hz about 20 dB down, which is the filter
# skirt rather than deep sub. The deep-sub floor sits just below that skirt.
# Re-tune with tools/scbi_calibrate.py once the labeled files are available.
CHARACTER_WEIGHTS = {
    "deep_sub_presence": 0.40,
    "low_bass_presence": 0.30,
    "deep_sub_share_score": 0.20,
    "broad_lf_presence": 0.10,
}
CHARACTER_ANCHORS = {
    "deep_sub_relative_db": (-22.0, -6.0),
    "low_bass_relative_db": (-30.0, -8.0),
    "deep_sub_share": (0.05, 0.45),
    "broad_lf_relative_db": (-28.0, -6.0),
}

# Provisional SCBI 0.3 constants. They do not change SCBI 0.2.
# A later change requires SCBI_V03_VERSION to move. Re-tune from the calibration
# tool. These are not measurements of any released recording.
SPECTRAL_WEIGHTS = {
    "deep_sub_presence": 0.30,
    "deepest_sub_presence": 0.20,
    "low_bass_presence": 0.25,
    "deep_sub_share_score": 0.15,
    "broad_lf_presence": 0.10,
}
SPECTRAL_ANCHORS = {
    "deep_sub_relative_db": (-22.0, -6.0),
    "deepest_sub_relative_db": (-30.0, -10.0),
    "low_bass_relative_db": (-30.0, -8.0),
    "deep_sub_share": (0.05, 0.45),
    "broad_lf_relative_db": (-28.0, -6.0),
}
TEMPORAL_WEIGHTS = {
    "frame_character_median": 0.35,
    "frame_character_p25": 0.25,
    "occupancy_score": 0.25,
    "strong_occupancy_score": 0.15,
}
# A pure sub tone's frame character saturates near 0.70, so 0.75 never treated it as strong.
# The low floors also let a short pulse, after filter ringing, nearly fill the occupancy term.
OCCUPANCY_ANCHORS = (0.40, 0.85)
STRONG_OCCUPANCY_ANCHORS = (0.40, 0.85)
BASS_PRESENT_CHARACTER = 0.50
BASS_STRONG_CHARACTER = 0.65
# Full-band RMS at or above the enter level is programme. Falling through the
# exit level is pause or noise. The gap is hysteresis against gate chatter.
ACTIVITY_ENTER_DBFS = -60.0
ACTIVITY_EXIT_DBFS = -63.0
INTEGRATION_SECONDS = 15.0
WARMUP_MIN_SECONDS = 3.0
HOP_SECONDS = 0.1
CALIBRATION_WINDOWS_SECONDS = (5.0, 10.0, 15.0, 20.0, 30.0)

# SCBI 0.3.1. The block above is the frozen 0.3.0 temporal formula.
# The phrase envelope is unchanged. The displayed index follows a short-window
# target with a fast attack and a slow, duration-dependent release.
RELEASE_SECONDS = 0.60
RELEASE_CANDIDATES = (0.25, 0.40, 0.60, 0.80, 1.00)
PHRASE_SECONDS = 15.0
PROGRAMME_SECONDS = 90.0
PROGRAMME_WINDOWS_SECONDS = (45.0, 60.0, 90.0, 120.0)
PROGRAMME_WARMUP_SECONDS = 5.0
ENVELOPE_PRESENT = 0.45
ENVELOPE_STRONG = 0.65
EVENT_START = 0.50
EVENT_HOLD = 0.30
# Each factor stays at least this high. 0.60 * 0.65 = 0.39, so the pair cannot
# turn a full spectral reading into a single-digit score.
PHRASE_FLOOR = 0.60
PROGRAMME_FLOOR = 0.65
FLOOR_CANDIDATES = (0.20, 0.25, 0.30, 0.35, 0.40, 0.60, 0.65)
ENVELOPE_WEIGHTS = {
    "envelope_median": 0.35,
    "envelope_p25": 0.20,
    "occupancy_score": 0.25,
    "strong_occupancy_score": 0.20,
}
ENVELOPE_OCCUPANCY_ANCHORS = (0.25, 0.75)
QUALIFYING_ANCHORS = (0.20, 0.70)
# Short window that has to agree before strong evidence can raise the index.
# One hop is not enough to fill these percentiles.
EVIDENCE_WINDOW_SECONDS = 4.0
EVIDENCE_WINDOW_CANDIDATES = (3.0, 4.0, 5.0)
# Attack time constants. High rise confidence selects the short one.
ATTACK_TAU_STRONG = 4.0
ATTACK_TAU_MODERATE = 12.5
ATTACK_TAU_WEAK = 25.0
ATTACK_TAU_CANDIDATES = (ATTACK_TAU_STRONG, ATTACK_TAU_MODERATE, ATTACK_TAU_WEAK)
RISE_MODERATE = 0.40
RISE_STRONG = 0.72
# Release depends on how long contrary active programme has lasted.
RELEASE_HOLD_SECONDS = 8.0
RELEASE_SLOW_SECONDS = 30.0
RELEASE_SUSTAINED_SECONDS = 75.0
RELEASE_TAU_HOLD = 140.0
RELEASE_TAU_SLOW = 36.0
RELEASE_TAU_SUSTAINED = 14.0
# A target this close to the state is agreement, not a new breakdown.
CONTRARY_MARGIN = 0.06
# Continuous digital silence arms a boundary. The next active hop resets.
TRACK_BOUNDARY_SILENCE_SECONDS = 2.0
# Target mix over the evidence window. Weights sum to 1.
TARGET_P25_WEIGHT = 0.15
TARGET_P75_WEIGHT = 0.30
TARGET_P90_WEIGHT = 0.35
TARGET_SPECTRAL_P90_WEIGHT = 0.20
# Rise confidence. NOW is a small term so one loud hop cannot select the fast attack.
RISE_P90_WEIGHT = 0.45
RISE_P75_WEIGHT = 0.30
RISE_P25_WEIGHT = 0.15
RISE_NOW_WEIGHT = 0.10
RISE_OCCUPANCY_ANCHORS = (0.40, 0.85)
RISE_PHRASE_ANCHORS = (0.35, 0.80)
EVIDENCE_OCCUPANCY_ANCHORS = (0.40, 0.85)
EVIDENCE_OCCUPANCY_FLOOR = 0.45

# SCBI 0.3.2. Nothing above this line changes. 0.3.1 stays the frozen integrator.
# Event strength can shorten the attack. Spacing can lengthen it a little.
# Neither one may go faster than the 0.3.1 strong attack, and release is untouched.
EVENT_RATIO_ANCHORS = (0.12, 0.55)
EVENT_DOSE_ANCHORS = (0.02, 0.25)
EVENT_STRENGTH_P90_WEIGHT = 0.40
EVENT_STRENGTH_P75_WEIGHT = 0.25
EVENT_STRENGTH_RATIO_WEIGHT = 0.20
EVENT_STRENGTH_DOSE_WEIGHT = 0.15
LF_20_80_BANDWIDTH_HZ = 60.0
# Same -40 dB gate the low-frequency report uses before it trusts a share.
EVENT_LEAKAGE_RATIO = 1e-4
RECURRENCE_SECONDS = 6.0
RECURRENCE_COUNT_ANCHORS = (1.0, 3.5)
# On a 50 ms event every 1 s, reference 0.40/0.50/0.75 and K 0.05/0.10/0.15
# moved the 10 s score by less than one point. A 3 s cap and a 5 s cap agree
# until the gap itself reaches the cap.
GAP_ATTACK_REFERENCE = 0.50
GAP_ATTACK_K = 0.10
GAP_ATTACK_CAP = 5.0
# Spans of 1.0, 1.5, 2.0, and 3.0 were compared on that pattern.
# 2.0 moves it ahead of frozen 0.3.1. Dense bass stays on the 4 s attack.
EVENT_BOOST_MAX = 2.0


@dataclass(frozen=True)
class ScbiBand:
    key: str
    low_hz: float
    high_hz: float
    weight: float
    presence_floor_db: float
    presence_ceiling_db: float

    @property
    def label(self) -> str:
        return f"{self.low_hz:g}-{self.high_hz:g}"


SCBI_BANDS: tuple[ScbiBand, ...] = (
    ScbiBand("sub", 20.0, 80.0, 0.65, -30.0, -10.0),
    ScbiBand("upper_bass", 80.0, 250.0, 0.35, -24.0, -8.0),
)


def scbi_metadata() -> dict:
    """Calibration stored once per report or live session."""
    return {
        "version": SCBI_VERSION,
        "experimental": True,
        "bands": {band.key: [band.low_hz, band.high_hz] for band in SCBI_BANDS},
        "weights": {band.key: band.weight for band in SCBI_BANDS},
        "presence_anchors_db": {
            band.key: [band.presence_floor_db, band.presence_ceiling_db] for band in SCBI_BANDS
        },
        "balance_modifier": BALANCE_MODIFIER,
        "phase_modifier": PHASE_MODIFIER,
        "energy_epsilon": ENERGY_EPSILON,
    }


def scbi_compact(result: dict | None) -> dict | None:
    """Live record. Calibration stays in the session file."""
    if not result:
        return None
    if result.get("version") == SCBI_V032_VERSION:
        compact = {
            "version": result["version"],
            "score": result.get("score"),
            "spectral_character": result.get("spectral_character"),
            "phrase_factor": result.get("phrase_factor"),
            "programme_factor": result.get("programme_factor"),
            "temporal_factor": result.get("temporal_factor"),
            "warming": bool(result.get("warming")),
            "rise_confidence": result.get("rise_confidence"),
            "fall_confidence": result.get("fall_confidence"),
            "positive_evidence_seconds": result.get("positive_evidence_seconds"),
            "negative_evidence_seconds": result.get("negative_evidence_seconds"),
            "attack_tau_seconds": result.get("attack_tau_seconds"),
            "release_tau_seconds": result.get("release_tau_seconds"),
            "track_boundary_armed": bool(result.get("track_boundary_armed")),
            "recent_event_strength": result.get("recent_event_strength"),
            "recent_event_strength_p75": result.get("recent_event_strength_p75"),
            "recent_event_rate_hz": result.get("recent_event_rate_hz"),
            "recent_gap_median_seconds": result.get("recent_gap_median_seconds"),
            "gap_attack_slowdown": result.get("gap_attack_slowdown"),
            "event_strength_boost": result.get("event_strength_boost"),
            "attack_tau_base": result.get("attack_tau_base"),
            "attack_tau_effective": result.get("attack_tau_effective"),
        }
        return compact
    if result.get("version") == SCBI_V031_VERSION:
        return {
            "version": result["version"],
            "score": result.get("score"),
            "spectral_character": result.get("spectral_character"),
            "phrase_factor": result.get("phrase_factor"),
            "programme_factor": result.get("programme_factor"),
            "temporal_factor": result.get("temporal_factor"),
            "warming": bool(result.get("warming")),
            "rise_confidence": result.get("rise_confidence"),
            "fall_confidence": result.get("fall_confidence"),
            "positive_evidence_seconds": result.get("positive_evidence_seconds"),
            "negative_evidence_seconds": result.get("negative_evidence_seconds"),
            "attack_tau_seconds": result.get("attack_tau_seconds"),
            "release_tau_seconds": result.get("release_tau_seconds"),
            "track_boundary_armed": bool(result.get("track_boundary_armed")),
        }
    if result.get("version") == SCBI_V03_VERSION:
        return {
            "version": result["version"],
            "score": result.get("score"),
            "spectral_character": result.get("spectral_character"),
            "temporal_persistence": result.get("temporal_persistence"),
            "spatial_stability": result.get("spatial_stability"),
            "warming": bool(result.get("warming")),
        }
    if result.get("version") == SCBI_V02_VERSION:
        return {
            "version": result["version"],
            "score": result["score"],
            "bass_character": result.get("bass_character"),
            "spatial_stability": result.get("spatial_stability"),
        }
    return {
        "version": result["version"],
        "score": result["score"],
        "presence": result["presence"],
        "spatial_stability": result["spatial_stability"],
    }


def scbi_v02_metadata() -> dict:
    """SCBI 0.2 calibration stored once per report or live session."""
    return {
        "version": SCBI_V02_VERSION,
        "experimental": True,
        "provisional": True,
        "legacy_version": SCBI_VERSION,
        "diagnostic_bands_hz": {band.name: [band.low_hz, band.high_hz] for band in LF_DIAGNOSTIC_BANDS},
        "aggregates_hz": {
            "deep_sub": [20.0, 60.0],
            "low_bass": [60.0, 120.0],
            "upper_bass": [120.0, 250.0],
            "broad_lf": [20.0, 120.0],
            "low_frequency": [20.0, 250.0],
        },
        "character_weights": dict(CHARACTER_WEIGHTS),
        "anchors": {name: [anchor[0], anchor[1]] for name, anchor in CHARACTER_ANCHORS.items()},
        "spatial_bands_hz": {band.key: [band.low_hz, band.high_hz] for band in SCBI_BANDS},
        "spatial_weights": {band.key: band.weight for band in SCBI_BANDS},
        "balance_modifier": BALANCE_MODIFIER,
        "phase_modifier": PHASE_MODIFIER,
        "presence": "smoothstep",
    }


def scbi_v03_metadata() -> dict:
    """SCBI 0.3 calibration stored once per report or live session."""
    return {
        "version": SCBI_V03_VERSION,
        "experimental": True,
        "provisional": True,
        "legacy_version": SCBI_V02_VERSION,
        "spectral_weights": dict(SPECTRAL_WEIGHTS),
        "spectral_anchors": {name: [anchor[0], anchor[1]] for name, anchor in SPECTRAL_ANCHORS.items()},
        "temporal_weights": dict(TEMPORAL_WEIGHTS),
        "occupancy_anchors": list(OCCUPANCY_ANCHORS),
        "strong_occupancy_anchors": list(STRONG_OCCUPANCY_ANCHORS),
        "bass_present_character": BASS_PRESENT_CHARACTER,
        "bass_strong_character": BASS_STRONG_CHARACTER,
        "activity_enter_dbfs": ACTIVITY_ENTER_DBFS,
        "activity_exit_dbfs": ACTIVITY_EXIT_DBFS,
        "integration_seconds": INTEGRATION_SECONDS,
        "warmup_min_seconds": WARMUP_MIN_SECONDS,
        "hop_seconds": HOP_SECONDS,
        "presence": "smoothstep",
        "score": "100 * spectral_character * temporal_persistence * spatial_stability",
        "file_score": "median of valid rolling scores",
        "pause": "inactive hops are not stored and do not age the active-programme history",
    }


def scbi_v031_metadata() -> dict:
    """SCBI 0.3.1 calibration stored once per report or live session."""
    return {
        "version": SCBI_V031_VERSION,
        "experimental": True,
        "provisional": True,
        "legacy_version": SCBI_V03_VERSION,
        "spectral_weights": dict(SPECTRAL_WEIGHTS),
        "spectral_anchors": {name: [anchor[0], anchor[1]] for name, anchor in SPECTRAL_ANCHORS.items()},
        "release_seconds": RELEASE_SECONDS,
        "release_candidates": list(RELEASE_CANDIDATES),
        "phrase_seconds": PHRASE_SECONDS,
        "programme_seconds": PROGRAMME_SECONDS,
        "programme_windows_seconds": list(PROGRAMME_WINDOWS_SECONDS),
        "programme_warmup_seconds": PROGRAMME_WARMUP_SECONDS,
        "envelope_weights": dict(ENVELOPE_WEIGHTS),
        "envelope_present": ENVELOPE_PRESENT,
        "envelope_strong": ENVELOPE_STRONG,
        "envelope_occupancy_anchors": list(ENVELOPE_OCCUPANCY_ANCHORS),
        "qualifying_anchors": list(QUALIFYING_ANCHORS),
        "event_start": EVENT_START,
        "event_hold": EVENT_HOLD,
        "phrase_floor": PHRASE_FLOOR,
        "programme_floor": PROGRAMME_FLOOR,
        "floor_candidates": list(FLOOR_CANDIDATES),
        "activity_enter_dbfs": ACTIVITY_ENTER_DBFS,
        "activity_exit_dbfs": ACTIVITY_EXIT_DBFS,
        "hop_seconds": HOP_SECONDS,
        "evidence_window_seconds": EVIDENCE_WINDOW_SECONDS,
        "evidence_window_candidates": list(EVIDENCE_WINDOW_CANDIDATES),
        "attack_tau_strong": ATTACK_TAU_STRONG,
        "attack_tau_moderate": ATTACK_TAU_MODERATE,
        "attack_tau_weak": ATTACK_TAU_WEAK,
        "attack_tau_candidates": list(ATTACK_TAU_CANDIDATES),
        "rise_moderate": RISE_MODERATE,
        "rise_strong": RISE_STRONG,
        "release_hold_seconds": RELEASE_HOLD_SECONDS,
        "release_slow_seconds": RELEASE_SLOW_SECONDS,
        "release_sustained_seconds": RELEASE_SUSTAINED_SECONDS,
        "release_tau_hold": RELEASE_TAU_HOLD,
        "release_tau_slow": RELEASE_TAU_SLOW,
        "release_tau_sustained": RELEASE_TAU_SUSTAINED,
        "contrary_margin": CONTRARY_MARGIN,
        "boundary_silence_seconds": TRACK_BOUNDARY_SILENCE_SECONDS,
        "target_weights": {
            "envelope_p25": TARGET_P25_WEIGHT,
            "envelope_p75": TARGET_P75_WEIGHT,
            "envelope_p90": TARGET_P90_WEIGHT,
            "spectral_p90": TARGET_SPECTRAL_P90_WEIGHT,
        },
        "evidence_occupancy_floor": EVIDENCE_OCCUPANCY_FLOOR,
        "evidence_occupancy_anchors": list(EVIDENCE_OCCUPANCY_ANCHORS),
        "presence": "smoothstep",
        "score": "100 * asymmetric evidence state",
        "attack": "tau 25 s, 12.5 s, or 4 s from rise confidence",
        "release": "tau 140 s for 8 s, then 36 s by 30 s, then 14 s by 75 s",
        "file_score": "evidence state after the whole song, plus the path of that state",
        "pause": "inactive hops are not stored and do not age or decay the history",
        "reset": "reset_scbi_history clears the programme memory at a track boundary",
        "boundary": "digital silence beyond boundary_silence_seconds arms a reset on the next active hop",
    }


def scbi_v032_metadata() -> dict:
    """SCBI 0.3.2 calibration. The 0.3.1 block is included and not reinterpreted."""
    frozen = scbi_v031_metadata()
    return {
        **frozen,
        "version": SCBI_V032_VERSION,
        "legacy_version": SCBI_V031_VERSION,
        "frozen_version": SCBI_V031_VERSION,
        "event_ratio_anchors": list(EVENT_RATIO_ANCHORS),
        "event_dose_anchors": list(EVENT_DOSE_ANCHORS),
        "event_strength_weights": {
            "spectral_p90": EVENT_STRENGTH_P90_WEIGHT,
            "spectral_p75": EVENT_STRENGTH_P75_WEIGHT,
            "lf_energy_ratio": EVENT_STRENGTH_RATIO_WEIGHT,
            "lf_dose": EVENT_STRENGTH_DOSE_WEIGHT,
        },
        "lf_20_80_bandwidth_hz": LF_20_80_BANDWIDTH_HZ,
        "event_leakage_ratio": EVENT_LEAKAGE_RATIO,
        "recurrence_seconds": RECURRENCE_SECONDS,
        "recurrence_count_anchors": list(RECURRENCE_COUNT_ANCHORS),
        "gap_attack_reference_seconds": GAP_ATTACK_REFERENCE,
        "gap_attack_k": GAP_ATTACK_K,
        "gap_attack_cap_seconds": GAP_ATTACK_CAP,
        "event_boost_max": EVENT_BOOST_MAX,
        "score": "100 * asymmetric evidence state",
        "attack": (
            "0.3.1 tau, times a log gap slowdown, divided by an event-strength boost. "
            "The result is never faster than the 4 s strong attack. Release taus are unchanged."
        ),
        "event_strength": (
            "0.40*spectral_p90 + 0.25*spectral_p75 + 0.20*normalized 20-80 energy ratio "
            "+ 0.15*normalized 20-80 dose. Peak is not an input."
        ),
        "file_score": "evidence state after the whole song, plus the path of that state",
    }


def scbi_legacy(bands: list[dict] | None, low_frequency: dict | None, *, fullband_silent: bool) -> dict | None:
    """SCBI 0.2 for one self-contained interval. A file report's legacy field is SCBI 0.3.0."""
    if not INCLUDE_SCBI_LEGACY:
        return None
    result = compute_scbi_v02(bands, low_frequency, fullband_silent=fullband_silent)
    if result is None:
        return None
    return {**result, "role": "legacy"}


def frame_bass_character(low_frequency: dict | None) -> float | None:
    """Hop spectral character from the SCBI 0.2 features. Spatial stability stays out."""
    if not low_frequency:
        return None
    character, _components = _bass_character(low_frequency)
    return character


def spectral_character(low_frequency: dict | None) -> tuple[float | None, dict]:
    """SCBI 0.3 spectral term. 20-40 Hz has its own weight and is not mandatory."""
    if not low_frequency:
        return None, {}
    values = {
        "deep_sub_presence": "deep_sub_relative_db",
        "deepest_sub_presence": "deepest_sub_relative_db",
        "low_bass_presence": "low_bass_relative_db",
        "deep_sub_share_score": "deep_sub_share",
        "broad_lf_presence": "broad_lf_relative_db",
    }
    components: dict[str, float] = {}
    for name, key in values.items():
        if key not in low_frequency:
            return None, {}
        floor, ceiling = SPECTRAL_ANCHORS[key]
        components[name] = _smooth_presence(low_frequency.get(key), floor, ceiling)
    character = sum(SPECTRAL_WEIGHTS[name] * components[name] for name in SPECTRAL_WEIGHTS)
    return character, components


def compute_scbi_v02(detail_bands: list[dict] | None, low_frequency: dict | None, *, fullband_silent: bool) -> dict | None:
    """SCBI 0.2. ``None`` when the file is silent or the LF slices were not measured."""
    if fullband_silent or not low_frequency:
        return None
    character, components = _bass_character(low_frequency)
    if character is None:
        return None
    spatial = spatial_stability_from_bands(detail_bands)
    stability = None if spatial is None else spatial["spatial_stability"]
    if character <= 0.0:
        score = 0.0
    elif stability is None:
        return None
    else:
        score = clamp(100.0 * character * stability, 0.0, 100.0)
        if score is None:
            return None
    return {
        "version": SCBI_V02_VERSION,
        "experimental": True,
        "score": score,
        "bass_character": character,
        "spatial_stability": stability,
        "center": None if spatial is None else spatial["center"],
        "balance": None if spatial is None else spatial["balance"],
        "phase": None if spatial is None else spatial["phase"],
        **components,
        "calibration": scbi_v02_metadata(),
    }


def spatial_stability_from_bands(bands: list[dict] | None) -> dict | None:
    """The SCBI 0.1 spatial term, read from the 20-80 Hz and 80-250 Hz bands."""
    if not bands:
        return None
    measured: list[tuple[ScbiBand, dict]] = []
    for spec in SCBI_BANDS:
        band = _find_band(bands, spec.low_hz, spec.high_hz)
        if band is None:
            return None
        measured.append((spec, _components(band, spec)))
    center = _weighted([(spec.weight, parts["mid_fraction"]) for spec, parts in measured])
    balance = _weighted([(spec.weight, parts["balance"]) for spec, parts in measured])
    phase = _weighted([(spec.weight, parts["phase"]) for spec, parts in measured])
    spatial = _spatial(center, balance, phase)
    if spatial is None:
        return None
    return {
        "center": center,
        "balance": balance,
        "phase": phase,
        "spatial_stability": spatial,
    }


def compute_scbi(bands: list[dict] | None, *, fullband_silent: bool) -> dict | None:
    """Score one measurement interval. ``None`` when the inputs are absent or silent."""
    if fullband_silent or not bands:
        return None
    measured: list[tuple[ScbiBand, dict]] = []
    for spec in SCBI_BANDS:
        band = _find_band(bands, spec.low_hz, spec.high_hz)
        if band is None or "relative_band_level_db" not in band:
            return None
        measured.append((spec, _components(band, spec)))
    presence = _weighted([(spec.weight, parts["presence"]) for spec, parts in measured])
    center = _weighted([(spec.weight, parts["mid_fraction"]) for spec, parts in measured])
    balance = _weighted([(spec.weight, parts["balance"]) for spec, parts in measured])
    phase = _weighted([(spec.weight, parts["phase"]) for spec, parts in measured])
    if presence is None:
        return None
    spatial = _spatial(center, balance, phase)
    if presence <= 0.0:
        score = 0.0
    elif spatial is None:
        return None
    else:
        score = clamp(100.0 * presence * spatial, 0.0, 100.0)
        if score is None:
            return None
    return {
        "version": SCBI_VERSION,
        "experimental": True,
        "score": score,
        "presence": presence,
        "spatial_stability": spatial,
        "center": center,
        "balance": balance,
        "phase": phase,
        "bands": {spec.label: parts for spec, parts in measured},
        "calibration": scbi_metadata(),
    }


def fullband_silent(analysis: dict | None) -> bool:
    """True when the existing full-band energy is at the silence floor."""
    if not analysis:
        return True
    if analysis.get("silent") is True:
        return True
    energy = finite(analysis.get("stereo_energy"))
    if energy is None:
        return analysis.get("stereo_rms_dbfs") is None
    return energy <= SILENCE_ENERGY


def _find_band(bands: list[dict], low_hz: float, high_hz: float) -> dict | None:
    for band in bands:
        low = finite(band.get("low_hz"))
        high = finite(band.get("high_hz"))
        if low is None or high is None:
            continue
        if abs(low - low_hz) <= 1e-3 and abs(high - high_hz) <= 1e-3:
            return band
    return None


def _components(band: dict, spec: ScbiBand) -> dict:
    relative = finite(band.get("relative_band_level_db"))
    span = spec.presence_ceiling_db - spec.presence_floor_db
    if relative is None or span <= 0.0:
        presence = 0.0
    else:
        presence = clamp((relative - spec.presence_floor_db) / span, 0.0, 1.0)
        presence = 0.0 if presence is None else presence
    mid_percent = finite(band.get("mid_percent"))
    mid_fraction = None if mid_percent is None else clamp(mid_percent / 100.0, 0.0, 1.0)
    return {
        "stereo_rms_dbfs": finite(band.get("stereo_rms_dbfs")),
        "relative_band_level_db": relative,
        "presence": presence,
        "mid_fraction": mid_fraction,
        "balance": _balance(band.get("left_energy"), band.get("right_energy")),
        "phase": _phase(band.get("correlation")),
    }


def _balance(left_energy, right_energy) -> float | None:
    left = finite(left_energy)
    right = finite(right_energy)
    if left is None or right is None or left < 0.0 or right < 0.0:
        return None
    total = left + right
    if total <= ENERGY_EPSILON:
        return None
    value = 1.0 - abs(left - right) / total
    return clamp(value, 0.0, 1.0)


def _phase(correlation) -> float:
    value = finite(correlation)
    if value is None:
        return 0.5
    mapped = clamp((value + 1.0) / 2.0, 0.0, 1.0)
    return 0.5 if mapped is None else mapped


def _weighted(parts: list[tuple[float, float | None]]) -> float | None:
    usable = [(weight, value) for weight, value in parts if value is not None and weight > 0.0]
    if not usable:
        return None
    total = sum(weight for weight, _value in usable)
    if total <= 0.0:
        return None
    return sum(weight * value for weight, value in usable) / total


def _bass_character(low_frequency: dict) -> tuple[float | None, dict]:
    """Four provisional terms. None means a required diagnostic was not calculated."""
    values = {
        "deep_sub_presence": ("deep_sub_relative_db", "deep_sub_relative_db"),
        "low_bass_presence": ("low_bass_relative_db", "low_bass_relative_db"),
        "deep_sub_share_score": ("deep_sub_share", "deep_sub_share"),
        "broad_lf_presence": ("broad_lf_relative_db", "broad_lf_relative_db"),
    }
    components: dict[str, float] = {}
    for name, (value_key, anchor_key) in values.items():
        if value_key not in low_frequency:
            return None, {}
        floor, ceiling = CHARACTER_ANCHORS[anchor_key]
        components[name] = _smooth_presence(low_frequency.get(value_key), floor, ceiling)
    character = sum(CHARACTER_WEIGHTS[name] * components[name] for name in CHARACTER_WEIGHTS)
    return character, components


def _smooth_presence(value, floor: float, ceiling: float) -> float:
    """Missing energy scores 0. A value above the ceiling approaches 1 slowly."""
    number = finite(value)
    span = ceiling - floor
    if number is None or span <= 0.0:
        return 0.0
    normalized = clamp((number - floor) / span, 0.0, 1.0)
    if normalized is None:
        return 0.0
    return normalized * normalized * (3.0 - 2.0 * normalized)


def _spatial(center: float | None, balance: float | None, phase: float | None) -> float | None:
    if center is None or balance is None or phase is None:
        return None
    return center * (1.0 - BALANCE_MODIFIER + BALANCE_MODIFIER * balance) * (
        1.0 - PHASE_MODIFIER + PHASE_MODIFIER * phase
    )
