"""Persistence of low-frequency character from hop energies that already exist.

The filter bank runs once per block. This module only slices those sums into
the active-programme history and reduces it. Pause does not append a bass-free
observation and does not discard the history. A vocal passage does, because
the programme is still active.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from mscope.analysis.events import (
    attack_context,
    attack_tau_effective,
    measure_event,
    public_event,
)
from mscope.analysis.scbi import (
    ACTIVITY_ENTER_DBFS,
    ACTIVITY_EXIT_DBFS,
    ATTACK_TAU_CANDIDATES,
    ATTACK_TAU_MODERATE,
    ATTACK_TAU_STRONG,
    ATTACK_TAU_WEAK,
    BASS_PRESENT_CHARACTER,
    BASS_STRONG_CHARACTER,
    CONTRARY_MARGIN,
    ENVELOPE_OCCUPANCY_ANCHORS,
    ENVELOPE_PRESENT,
    ENVELOPE_STRONG,
    ENVELOPE_WEIGHTS,
    EVENT_HOLD,
    EVENT_START,
    EVIDENCE_OCCUPANCY_ANCHORS,
    EVIDENCE_OCCUPANCY_FLOOR,
    EVIDENCE_WINDOW_CANDIDATES,
    EVIDENCE_WINDOW_SECONDS,
    HOP_SECONDS,
    INTEGRATION_SECONDS,
    OCCUPANCY_ANCHORS,
    PHRASE_FLOOR,
    PHRASE_SECONDS,
    PROGRAMME_FLOOR,
    PROGRAMME_SECONDS,
    PROGRAMME_WARMUP_SECONDS,
    QUALIFYING_ANCHORS,
    RELEASE_CANDIDATES,
    RELEASE_HOLD_SECONDS,
    RELEASE_SECONDS,
    RELEASE_SLOW_SECONDS,
    RELEASE_SUSTAINED_SECONDS,
    RELEASE_TAU_HOLD,
    RELEASE_TAU_SLOW,
    RELEASE_TAU_SUSTAINED,
    RECURRENCE_SECONDS,
    RISE_MODERATE,
    RISE_NOW_WEIGHT,
    RISE_OCCUPANCY_ANCHORS,
    RISE_P25_WEIGHT,
    RISE_P75_WEIGHT,
    RISE_P90_WEIGHT,
    RISE_PHRASE_ANCHORS,
    RISE_STRONG,
    SCBI_V031_VERSION,
    SCBI_V032_VERSION,
    SCBI_V03_VERSION,
    STRONG_OCCUPANCY_ANCHORS,
    TARGET_P25_WEIGHT,
    TARGET_P75_WEIGHT,
    TARGET_P90_WEIGHT,
    TARGET_SPECTRAL_P90_WEIGHT,
    TEMPORAL_WEIGHTS,
    TRACK_BOUNDARY_SILENCE_SECONDS,
    WARMUP_MIN_SECONDS,
    frame_bass_character,
    scbi_v031_metadata,
    scbi_v032_metadata,
    scbi_v03_metadata,
    spatial_stability_from_bands,
    spectral_character,
)
from mscope.dsp.correlation import correlation_from_sums
from mscope.dsp.levels import absolute_fields, edge_key, metrics_from_sums
from mscope.dsp.low_frequency import LF_DIAGNOSTIC_BANDS, low_frequency_report
from mscope.dsp.numbers import clamp, finite, floor_db, power_db
from mscope.dsp.energy import SILENCE_ENERGY


@dataclass(frozen=True)
class _Hop:
    frame: float
    spectral: float
    spatial: float | None
    energy: float
    segment: int
    share: float
    deep_presence: float
    deepest_presence: float
    envelope: float
    phrase: float
    evidence: float
    evidence_v031: float = 0.0
    full_energy: float = 0.0
    e_20_40: float = 0.0
    e_40_60: float = 0.0
    e_60_80: float = 0.0
    e_80_120: float = 0.0
    e_120_250: float = 0.0


class BassTemporal:
    """Hop history for the programme index and the phrase diagnostics.

    Pause does not append a hop, so the envelope does not decay and the
    programme memory does not age. A bass-free verse does append low values.
    """

    def __init__(
        self,
        sample_rate: int,
        hop_frames: int,
        silence_amplitude: float,
        clip_threshold: float,
        *,
        boundary_silence_seconds: float | None = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.hop_frames = max(1, int(hop_frames))
        self.hop_seconds = self.hop_frames / self.sample_rate
        self.silence_amplitude = float(silence_amplitude)
        self.clip_threshold = float(clip_threshold)
        self.boundary_silence_seconds = (
            TRACK_BOUNDARY_SILENCE_SECONDS if boundary_silence_seconds is None else float(boundary_silence_seconds)
        )
        self._hops: list[_Hop] = []
        self._active = False
        self._segment = 0
        self._silence_seconds = 0.0
        self._boundary_armed = False
        self._clear_evidence()

    def observe(self, raw_left: np.ndarray, raw_right: np.ndarray, edges: dict) -> bool:
        """Record one hop. True when this hop starts a new programme after the silence boundary."""
        full_energy, full_rms = _fullband(raw_left, raw_right)
        if not self._gate(full_rms):
            self._silence_seconds += self.hop_seconds
            if self.boundary_silence_seconds > 0.0 and self._silence_seconds + 1e-9 >= self.boundary_silence_seconds:
                self._boundary_armed = True
            return False
        restarted = False
        if self._boundary_armed:
            self._hops.clear()
            self._clear_evidence()
            self._segment += 1
            self._boundary_armed = False
            restarted = True
        self._silence_seconds = 0.0
        low_frequency = _low_frequency(edges, full_rms, full_energy, self.silence_amplitude, self.clip_threshold)
        frame = frame_bass_character(low_frequency)
        spectral, _components = spectral_character(low_frequency)
        if frame is None or spectral is None or low_frequency is None:
            return restarted
        spatial = spatial_stability_from_bands(
            _spatial_bands(edges, full_rms, self.silence_amplitude, self.clip_threshold)
        )
        energy = finite((low_frequency.get("energies") or {}).get("20-120"))
        share = finite(low_frequency.get("deep_sub_share"))
        envelope = _next_envelope(
            0.0 if not self._hops else self._hops[-1].envelope,
            float(spectral),
            self.hop_seconds,
            RELEASE_SECONDS,
        )
        width = max(1, int(round(PHRASE_SECONDS / self.hop_seconds)))
        recent = [hop.envelope for hop in self._hops[-width + 1 :]]
        recent.append(envelope)
        stability = None if spatial is None else spatial["spatial_stability"]
        hop_energy = 0.0 if energy is None else float(energy)
        measured = _window_evidence(
            [hop.envelope for hop in self._hops[-_evidence_count(self.hop_seconds) + 1 :]] + [envelope],
            [hop.spectral for hop in self._hops[-_evidence_count(self.hop_seconds) + 1 :]] + [float(spectral)],
            [hop.spatial for hop in self._hops[-_evidence_count(self.hop_seconds) + 1 :]] + [stability],
            [hop.energy for hop in self._hops[-_evidence_count(self.hop_seconds) + 1 :]] + [hop_energy],
            [hop.envelope for hop in self._hops[-width + 1 :]] + [envelope],
        )
        pending = _Hop(
            frame=float(frame),
            spectral=float(spectral),
            spatial=stability,
            energy=hop_energy,
            segment=self._segment,
            share=0.0 if share is None else float(share),
            deep_presence=float(_components.get("deep_sub_presence") or 0.0),
            deepest_presence=float(_components.get("deepest_sub_presence") or 0.0),
            envelope=envelope,
            phrase=_envelope_persistence(recent),
            evidence=self._evidence,
            evidence_v031=self._evidence_v031,
            full_energy=0.0 if full_energy is None else float(full_energy),
            e_20_40=_slice_energy(low_frequency, "20-40"),
            e_40_60=_slice_energy(low_frequency, "40-60"),
            e_60_80=_slice_energy(low_frequency, "60-80"),
            e_80_120=_slice_energy(low_frequency, "80-120"),
            e_120_250=_slice_energy(low_frequency, "120-250"),
        )
        self._advance_events(pending)
        self._apply_measurement(measured, pending)
        self._hops.append(replace(pending, evidence=self._evidence, evidence_v031=self._evidence_v031))
        return restarted

    def _clear_evidence(self) -> None:
        self._evidence = 0.0
        self._positive_seconds = 0.0
        self._negative_seconds = 0.0
        self._rise = 0.0
        self._fall = 0.0
        self._attack_tau = ATTACK_TAU_WEAK
        self._release_tau = RELEASE_TAU_HOLD
        self._evidence_v031 = 0.0
        self._positive_v031 = 0.0
        self._negative_v031 = 0.0
        self._attack_base = ATTACK_TAU_WEAK
        self._attack_effective = ATTACK_TAU_WEAK
        self._release_tau_v031 = RELEASE_TAU_HOLD
        self._gap_slowdown = 1.0
        self._boost = 1.0
        self._event_diag = _empty_event_diag()
        self._target: float | None = None
        self._character: float | None = None
        self._spatial_window: float | None = None
        self._occupancy_factor: float | None = None
        self._reset_event_tracker()

    def _apply_measurement(self, measured: dict, pending: _Hop) -> None:
        self._character = measured["character"]
        self._spatial_window = measured["spatial"]
        self._occupancy_factor = measured["occupancy_factor"]
        self._rise = measured["rise"]
        target = measured["target"]
        self._target = target
        self._event_diag = self._attack_context(pending)
        if target is None:
            return
        frozen = _evidence_step(
            self._evidence_v031,
            self._positive_v031,
            self._negative_v031,
            target,
            measured["rise"],
            self.hop_seconds,
        )
        self._evidence_v031 = frozen["evidence"]
        self._positive_v031 = frozen["positive_seconds"]
        self._negative_v031 = frozen["negative_seconds"]
        self._attack_base = frozen["attack_tau"]
        self._release_tau_v031 = frozen["release_tau"]
        effective = attack_tau_effective(
            self._attack_base,
            self._event_diag["gap_attack_slowdown"],
            self._event_diag["event_strength_boost"],
        )
        self._attack_effective = effective
        stepped = _evidence_step(
            self._evidence,
            self._positive_seconds,
            self._negative_seconds,
            target,
            measured["rise"],
            self.hop_seconds,
            attack_override=effective,
        )
        self._evidence = stepped["evidence"]
        self._positive_seconds = stepped["positive_seconds"]
        self._negative_seconds = stepped["negative_seconds"]
        self._rise = stepped["rise_confidence"]
        self._fall = stepped["fall_confidence"]
        self._attack_tau = stepped["attack_tau"]
        self._release_tau = stepped["release_tau"]

    def reset(self) -> None:
        """Drop programme memory. The next active hop starts a new track."""
        self._hops.clear()
        self._clear_evidence()
        self._silence_seconds = 0.0
        self._boundary_armed = False
        self._active = False
        self._segment += 1

    def current(self) -> dict:
        """Programme estimate. Pause leaves the evidence state unchanged."""
        return self._headline()

    def compact(self) -> dict:
        """Phrase diagnostics for the live line. Calibration stays in the session file."""
        window = self._window(self._hops, PHRASE_SECONDS)
        return _phrase_dict(window, self.hop_seconds, len(window) * self.hop_seconds)

    def programme_view(self) -> dict:
        """Slow statistics for the memory currently on screen."""
        stats = _programme_stats(self._window(self._hops, PROGRAMME_SECONDS), self.hop_seconds, self.active_seconds)
        stats.update(self._evidence_diagnostics())
        return stats

    def instant(self) -> dict:
        """Fast spectral character of the latest active hop. This is not the index."""
        if not self._hops:
            return {"spectral_character": None, "frame_bass_character": None}
        hop = self._hops[-1]
        return {"spectral_character": hop.spectral, "frame_bass_character": hop.frame}

    def file_score(self) -> dict:
        """Programme estimate after the whole song, plus the path of that estimate."""
        scored = self._headline()
        scored["rolling"] = _distribution(self._trajectory())
        scored["calibration"] = scbi_v032_metadata()
        scored["events"] = self.event_records()
        return scored

    def file_v031(self) -> dict:
        """Frozen SCBI 0.3.1. Same targets and the same release, without event attack."""
        seconds = self.active_seconds
        score = None
        if self._hops and seconds + 1e-9 >= PROGRAMME_WARMUP_SECONDS:
            score = clamp(100.0 * self._evidence_v031, 0.0, 100.0)
        return {
            "version": SCBI_V031_VERSION,
            "role": "frozen",
            "experimental": True,
            "score": score,
            "warming": seconds + 1e-9 < PROGRAMME_SECONDS,
            "rise_confidence": None if not self._hops else self._rise,
            "positive_evidence_seconds": None if not self._hops else self._positive_v031,
            "negative_evidence_seconds": None if not self._hops else self._negative_v031,
            "attack_tau_seconds": None if not self._hops else self._attack_base,
            "release_tau_seconds": None if not self._hops else self._release_tau_v031,
            "rolling": _distribution(self._trajectory("evidence_v031")),
            "calibration": scbi_v031_metadata(),
        }

    def event_records(self) -> list[dict]:
        """Qualifying events, including one that is still open at the end of the file."""
        records = [public_event(event) for event in self._closed_events]
        if self._ev_active:
            hops = self._hops[self._ev_start : self._ev_end]
            if hops:
                records.append(
                    public_event(
                        measure_event(
                            hops,
                            self.hop_seconds,
                            gap_before_hops=self._ev_gap_before,
                            start=self._ev_start,
                            end=self._ev_end,
                        )
                    )
                )
        return records

    def score_at(self, seconds: float, *, frozen: bool = False) -> float | None:
        """Evidence score at an active-programme time. Null before the warmup."""
        if not self._hops:
            return None
        index = min(len(self._hops) - 1, max(0, int(round(seconds / self.hop_seconds)) - 1))
        if (index + 1) * self.hop_seconds + 1e-9 < PROGRAMME_WARMUP_SECONDS:
            return None
        field = "evidence_v031" if frozen else "evidence"
        return clamp(100.0 * getattr(self._hops[index], field), 0.0, 100.0)

    def file_programme(self) -> dict:
        """Slow statistics for the whole song."""
        stats = _programme_stats(self._hops, self.hop_seconds, self.active_seconds)
        stats.update(self._evidence_diagnostics())
        return stats

    def file_temporal(self) -> dict:
        """Phrase-scale diagnostics over the whole song, including raw frames."""
        return _phrase_dict(self._hops, self.hop_seconds, self.active_seconds)

    def legacy_score(self) -> dict:
        """SCBI 0.3.0, median of raw-frame windows. The formula is unchanged."""
        scores, chosen = self._rolling(INTEGRATION_SECONDS)
        if not scores:
            empty = _empty_legacy(self.active_seconds)
            empty["rolling"] = _empty_distribution()
            empty["calibration"] = scbi_v03_metadata()
            empty["role"] = "legacy"
            return empty
        median = float(np.median(np.asarray(scores, dtype=np.float64)))
        return {
            "version": SCBI_V03_VERSION,
            "role": "legacy",
            "experimental": True,
            "score": median,
            "warming": self.active_seconds + 1e-9 < INTEGRATION_SECONDS,
            "spectral_character": None if chosen is None else chosen["spectral_character"],
            "temporal_persistence": None if chosen is None else chosen["temporal_persistence"],
            "spatial_stability": None if chosen is None else chosen["spatial_stability"],
            "rolling": _distribution(scores),
            "calibration": scbi_v03_metadata(),
        }

    def distribution(self, window_seconds: float) -> dict:
        """SCBI 0.3.0 rolling summary. Does not filter audio."""
        scores, chosen = self._rolling(float(window_seconds))
        window = self._window(self._hops, float(window_seconds))
        return {
            "integration_seconds": float(window_seconds),
            "version": SCBI_V03_VERSION,
            "score": None if not scores else float(np.median(np.asarray(scores, dtype=np.float64))),
            "warming": self.active_seconds + 1e-9 < float(window_seconds),
            "spectral_character": None if chosen is None else chosen["spectral_character"],
            "temporal_persistence": None if chosen is None else chosen["temporal_persistence"],
            "spatial_stability": None if chosen is None else chosen["spatial_stability"],
            "rolling": _distribution(scores),
            "window": _phrase_dict(window, self.hop_seconds, len(window) * self.hop_seconds),
        }

    def programme_window(
        self,
        window_seconds: float,
        *,
        release: float = RELEASE_SECONDS,
        phrase_floor: float = PHRASE_FLOOR,
        programme_floor: float = PROGRAMME_FLOOR,
        attack_tau_strong: float = ATTACK_TAU_STRONG,
        evidence_window: float = EVIDENCE_WINDOW_SECONDS,
    ) -> dict:
        """Replay the evidence state over one slice. Does not filter audio."""
        del phrase_floor, programme_floor
        count = max(1, int(round(float(window_seconds) / self.hop_seconds)))
        chosen = self._hops if len(self._hops) <= count else self._hops[-count:]
        return _replay_evidence(
            chosen,
            self.hop_seconds,
            release=release,
            attack_tau_strong=attack_tau_strong,
            evidence_window=evidence_window,
            total_active=len(chosen) * self.hop_seconds,
        )

    def grid(self) -> list[dict]:
        """Envelope release, attack constant, and evidence window from stored hops."""
        rows = []
        for release in RELEASE_CANDIDATES:
            for attack in ATTACK_TAU_CANDIDATES:
                for window in EVIDENCE_WINDOW_CANDIDATES:
                    scored = self.programme_window(
                        PROGRAMME_SECONDS,
                        release=release,
                        attack_tau_strong=attack,
                        evidence_window=window,
                    )
                    rows.append(
                        {
                            "release": release,
                            "attack_tau": attack,
                            "window": window,
                            "score": scored.get("score"),
                        }
                    )
        return rows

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

    def _headline(self) -> dict:
        seconds = self.active_seconds
        base = _empty_programme(seconds, seconds)
        base["version"] = SCBI_V032_VERSION
        base.update(self._evidence_diagnostics())
        if not self._hops or seconds + 1e-9 < PROGRAMME_WARMUP_SECONDS:
            return base
        base["score"] = clamp(100.0 * self._evidence, 0.0, 100.0)
        base["warming"] = seconds + 1e-9 < PROGRAMME_SECONDS
        return base

    def _evidence_diagnostics(self) -> dict:
        phrase = _phrase_factor_value(self._hops, self.hop_seconds)
        occupancy = self._occupancy_factor
        return {
            "rise_confidence": None if not self._hops else self._rise,
            "fall_confidence": None if not self._hops else self._fall,
            "positive_evidence_seconds": None if not self._hops else self._positive_seconds,
            "negative_evidence_seconds": None if not self._hops else self._negative_seconds,
            "attack_tau_seconds": None if not self._hops else self._attack_tau,
            "release_tau_seconds": None if not self._hops else self._release_tau,
            "attack_tau_base": None if not self._hops else self._attack_base,
            "attack_tau_effective": None if not self._hops else self._attack_effective,
            "gap_attack_slowdown": None if not self._hops else self._event_diag["gap_attack_slowdown"],
            "event_strength_boost": None if not self._hops else self._event_diag["event_strength_boost"],
            "recent_event_strength": None if not self._hops else self._event_diag["recent_event_strength"],
            "recent_event_strength_p75": None if not self._hops else self._event_diag["recent_event_strength_p75"],
            "recent_event_rate_hz": None if not self._hops else self._event_diag["recent_event_rate_hz"],
            "recent_gap_median_seconds": None if not self._hops else self._event_diag["recent_gap_median_seconds"],
            "track_boundary_armed": self._boundary_armed,
            "spectral_character": self._character,
            "spatial_stability": self._spatial_window,
            "phrase_factor": phrase,
            "programme_factor": occupancy,
            "temporal_factor": None if phrase is None or occupancy is None else phrase * occupancy,
            "target": self._target,
        }

    def _trajectory(self, field: str = "evidence") -> list[float]:
        """Evidence-state scores along the song. The final state is the file score."""
        if not self._hops:
            return []
        stride = max(1, int(round(2.0 / self.hop_seconds)))
        minimum = max(1, int(round(PROGRAMME_WARMUP_SECONDS / self.hop_seconds)))
        scores = []
        for end in range(minimum, len(self._hops) + 1, stride):
            scores.append(float(clamp(100.0 * getattr(self._hops[end - 1], field), 0.0, 100.0)))
        return scores

    def _reset_event_tracker(self) -> None:
        self._closed_events: list[dict] = []
        self._ev_active = False
        self._ev_start = 0
        self._ev_end = 0
        self._ev_segment = None
        self._ev_armed = False
        self._ev_gap = 0
        self._ev_just_closed = False
        self._ev_gap_before = None

    def _advance_events(self, hop: _Hop) -> None:
        """One step of the bass-event detector. The hop is not stored yet."""
        index = len(self._hops)
        value = float(hop.spectral)
        current = hop.segment
        if self._ev_active and current == self._ev_segment and value >= EVENT_HOLD:
            self._ev_end = index + 1
            return
        if self._ev_active:
            self._closed_events.append(
                measure_event(
                    self._hops[self._ev_start : self._ev_end],
                    self.hop_seconds,
                    gap_before_hops=self._ev_gap_before,
                    start=self._ev_start,
                    end=self._ev_end,
                )
            )
            self._ev_active = False
            self._ev_armed = True
            self._ev_gap = 0
            self._ev_just_closed = True
        if self._ev_segment is None or current != self._ev_segment:
            self._ev_armed = False
            self._ev_gap = 0
            self._ev_just_closed = False
            self._ev_segment = current
        if self._ev_armed:
            if self._ev_just_closed:
                self._ev_just_closed = False
            else:
                self._ev_gap += 1
        if value >= EVENT_START:
            self._ev_gap_before = self._ev_gap if self._ev_armed and self._ev_gap > 0 else None
            self._ev_active = True
            self._ev_start = index
            self._ev_end = index + 1
            self._ev_segment = current
            self._ev_armed = False
            self._ev_gap = 0
        else:
            self._ev_segment = current

    def _attack_context(self, pending: _Hop) -> dict:
        index = len(self._hops)
        window = max(1, int(round(RECURRENCE_SECONDS / self.hop_seconds)))
        earliest = index - window
        recent = [event for event in self._closed_events if event["end_hop"] - 1 >= earliest]
        if self._ev_active:
            hops = self._hops[self._ev_start :] + [pending]
            recent.append(
                measure_event(
                    hops,
                    self.hop_seconds,
                    gap_before_hops=self._ev_gap_before,
                    start=self._ev_start,
                    end=index + 1,
                )
            )
        return attack_context(recent, active_seconds=self.active_seconds + self.hop_seconds, window_seconds=RECURRENCE_SECONDS)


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


def _evidence_count(hop_seconds: float, window: float = EVIDENCE_WINDOW_SECONDS) -> int:
    return max(1, int(round(window / hop_seconds)))


def _window_evidence(envelopes, spectrals, spatials, energies, phrase_envelopes) -> dict:
    """Short-window target and rise confidence. Percentiles, not one hop."""
    env = np.asarray(envelopes, dtype=np.float64)
    spec = np.asarray(spectrals, dtype=np.float64)
    empty = {
        "target": None,
        "rise": 0.0,
        "character": None,
        "spatial": None,
        "occupancy_factor": None,
    }
    if env.size == 0 or spec.size == 0:
        return empty
    p25 = float(np.percentile(env, 25))
    p75 = float(np.percentile(env, 75))
    p90 = float(np.percentile(env, 90))
    spectral_p90 = float(np.percentile(spec, 90))
    now = float(spec[-1])
    character = _unit(
        TARGET_P25_WEIGHT * p25
        + TARGET_P75_WEIGHT * p75
        + TARGET_P90_WEIGHT * p90
        + TARGET_SPECTRAL_P90_WEIGHT * spectral_p90
    )
    occupancy = float(np.mean(env >= ENVELOPE_PRESENT))
    phrase = np.asarray(phrase_envelopes, dtype=np.float64)
    phrase_occupancy = float(np.mean(phrase >= ENVELOPE_PRESENT)) if phrase.size else occupancy
    spatial = _spatial_of(spatials, spec, energies)
    spectral_agree = _unit(
        RISE_P90_WEIGHT * p90
        + RISE_P75_WEIGHT * p75
        + RISE_P25_WEIGHT * p25
        + RISE_NOW_WEIGHT * max(now, 0.0)
    )
    occupancy_score = _smooth(_normalize(occupancy, RISE_OCCUPANCY_ANCHORS))
    phrase_score = _smooth(_normalize(phrase_occupancy, RISE_PHRASE_ANCHORS))
    spatial_score = 0.0 if spatial is None else spatial
    rise = _unit(
        spectral_agree
        * (0.50 + 0.50 * occupancy_score)
        * (0.70 + 0.30 * phrase_score)
        * (0.75 + 0.25 * spatial_score)
    )
    if spatial is None:
        return {
            "target": None,
            "rise": rise,
            "character": character,
            "spatial": None,
            "occupancy_factor": None,
        }
    factor = _bounded_factor(_normalize(occupancy, EVIDENCE_OCCUPANCY_ANCHORS), EVIDENCE_OCCUPANCY_FLOOR)
    return {
        "target": _unit(character * spatial * factor),
        "rise": rise,
        "character": character,
        "spatial": spatial,
        "occupancy_factor": factor,
    }


def _spatial_of(spatials, spectrals, energies) -> float | None:
    weighted: list[tuple[float, float]] = []
    plain: list[float] = []
    for spatial, spectral, energy in zip(spatials, spectrals, energies):
        if spatial is None:
            continue
        plain.append(float(spatial))
        if float(spectral) >= ENVELOPE_PRESENT and float(energy) > 0.0:
            weighted.append((float(energy), float(spatial)))
    if weighted:
        weight = sum(item[0] for item in weighted)
        if weight > 0.0:
            return float(sum(energy * spatial for energy, spatial in weighted) / weight)
    if not plain:
        return None
    return float(np.mean(plain))


def _evidence_step(
    evidence: float,
    positive: float,
    negative: float,
    target: float,
    rise: float,
    dt: float,
    *,
    strong: float = ATTACK_TAU_STRONG,
    moderate: float = ATTACK_TAU_MODERATE,
    weak: float = ATTACK_TAU_WEAK,
    attack_override: float | None = None,
) -> dict:
    """Move the evidence state toward the measured target. Not a mean of scores.

    ``attack_override`` is the 0.3.2 effective tau. Leaving it unset is the
    frozen 0.3.1 attack. Release never reads the override.
    """
    attack = _attack_tau(rise, strong, moderate, weak) if attack_override is None else float(attack_override)
    if target + CONTRARY_MARGIN >= evidence:
        negative = 0.0
        positive += dt
        tau = attack
    else:
        positive = 0.0
        negative += dt
        tau = _release_tau(negative)
    alpha = 1.0 - math.exp(-dt / tau) if tau > 0.0 else 1.0
    updated = _unit(evidence + (target - evidence) * alpha)
    return {
        "evidence": updated,
        "positive_seconds": positive,
        "negative_seconds": negative,
        "rise_confidence": rise,
        "fall_confidence": _fall_confidence(negative),
        "attack_tau": attack,
        "release_tau": _release_tau(negative),
    }


def _attack_tau(rise: float, strong: float, moderate: float, weak: float) -> float:
    rise = _unit(rise)
    if rise <= RISE_MODERATE:
        blend = 0.0 if RISE_MODERATE <= 0.0 else rise / RISE_MODERATE
        return weak + (moderate - weak) * blend
    if rise >= RISE_STRONG:
        return strong
    blend = (rise - RISE_MODERATE) / (RISE_STRONG - RISE_MODERATE)
    return moderate + (strong - moderate) * blend


def _release_tau(seconds: float) -> float:
    if seconds <= RELEASE_HOLD_SECONDS:
        return RELEASE_TAU_HOLD
    if seconds <= RELEASE_SLOW_SECONDS:
        span = RELEASE_SLOW_SECONDS - RELEASE_HOLD_SECONDS
        blend = 0.0 if span <= 0.0 else (seconds - RELEASE_HOLD_SECONDS) / span
        return RELEASE_TAU_HOLD + (RELEASE_TAU_SLOW - RELEASE_TAU_HOLD) * blend
    if seconds >= RELEASE_SUSTAINED_SECONDS:
        return RELEASE_TAU_SUSTAINED
    span = RELEASE_SUSTAINED_SECONDS - RELEASE_SLOW_SECONDS
    blend = 0.0 if span <= 0.0 else (seconds - RELEASE_SLOW_SECONDS) / span
    return RELEASE_TAU_SLOW + (RELEASE_TAU_SUSTAINED - RELEASE_TAU_SLOW) * blend


def _fall_confidence(seconds: float) -> float:
    if seconds <= 0.0 or RELEASE_SUSTAINED_SECONDS <= 0.0:
        return 0.0
    ratio = seconds / RELEASE_SUSTAINED_SECONDS
    if ratio >= 1.0:
        return 1.0
    return ratio * ratio * (3.0 - 2.0 * ratio)


def _replay_evidence(
    hops: list[_Hop],
    hop_seconds: float,
    *,
    release: float,
    attack_tau_strong: float,
    evidence_window: float,
    total_active: float,
) -> dict:
    seconds = len(hops) * hop_seconds
    base = _empty_programme(seconds, total_active)
    if not hops:
        return base
    spectral = np.asarray([hop.spectral for hop in hops], dtype=np.float64)
    envelopes = (
        np.asarray([hop.envelope for hop in hops], dtype=np.float64)
        if abs(release - RELEASE_SECONDS) < 1e-9
        else _envelopes(spectral, hop_seconds, release)
    )
    spatials = [hop.spatial for hop in hops]
    energies = [hop.energy for hop in hops]
    scale = attack_tau_strong / ATTACK_TAU_STRONG if ATTACK_TAU_STRONG else 1.0
    strong = ATTACK_TAU_STRONG * scale
    moderate = ATTACK_TAU_MODERATE * scale
    weak = ATTACK_TAU_WEAK * scale
    width = _evidence_count(hop_seconds, evidence_window)
    phrase_width = max(1, int(round(PHRASE_SECONDS / hop_seconds)))
    evidence = 0.0
    positive = 0.0
    negative = 0.0
    last = None
    measured = None
    for index in range(len(hops)):
        begin = max(0, index + 1 - width)
        phrase_begin = max(0, index + 1 - phrase_width)
        measured = _window_evidence(
            envelopes[begin : index + 1],
            spectral[begin : index + 1],
            spatials[begin : index + 1],
            energies[begin : index + 1],
            envelopes[phrase_begin : index + 1],
        )
        if measured["target"] is None:
            continue
        last = _evidence_step(
            evidence,
            positive,
            negative,
            measured["target"],
            measured["rise"],
            hop_seconds,
            strong=strong,
            moderate=moderate,
            weak=weak,
        )
        evidence = last["evidence"]
        positive = last["positive_seconds"]
        negative = last["negative_seconds"]
    if measured is not None:
        base["spectral_character"] = measured["character"]
        base["spatial_stability"] = measured["spatial"]
        base["programme_factor"] = measured["occupancy_factor"]
    if last is not None:
        base["rise_confidence"] = last["rise_confidence"]
        base["fall_confidence"] = last["fall_confidence"]
        base["positive_evidence_seconds"] = last["positive_seconds"]
        base["negative_evidence_seconds"] = last["negative_seconds"]
        base["attack_tau_seconds"] = last["attack_tau"]
        base["release_tau_seconds"] = last["release_tau"]
        base["target"] = None if measured is None else measured["target"]
    if last is not None and seconds + 1e-9 >= PROGRAMME_WARMUP_SECONDS:
        base["score"] = clamp(100.0 * evidence, 0.0, 100.0)
        base["warming"] = seconds + 1e-9 < PROGRAMME_SECONDS
    return base


def _phrase_factor_value(hops: list[_Hop], hop_seconds: float) -> float | None:
    if not hops:
        return None
    count = max(1, int(round(PHRASE_SECONDS / hop_seconds)))
    phrase = np.asarray([hop.phrase for hop in hops[-count:]], dtype=np.float64)
    evidence = (
        0.45 * float(np.median(phrase))
        + 0.35 * float(np.mean(phrase))
        + 0.20 * float(np.percentile(phrase, 25))
    )
    return _bounded_factor(_unit(evidence), PHRASE_FLOOR)


def _unit(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


def _smooth(value: float) -> float:
    value = _unit(value)
    return value * value * (3.0 - 2.0 * value)


def _next_envelope(previous: float, value: float, hop_seconds: float, release: float) -> float:
    if value >= previous:
        return float(value)
    decay = math.exp(-hop_seconds / release) if release > 0.0 else 0.0
    held = previous * decay
    return float(value if value > held else held)


def _envelopes(values: np.ndarray, hop_seconds: float, release: float) -> np.ndarray:
    out = np.empty(len(values), dtype=np.float64)
    previous = 0.0
    for index, value in enumerate(values):
        previous = _next_envelope(previous, float(value), hop_seconds, release)
        out[index] = previous
    return out


def _envelope_persistence(values) -> float:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return 0.0
    occupancy = float(np.mean(array >= ENVELOPE_PRESENT))
    strong = float(np.mean(array >= ENVELOPE_STRONG))
    parts = {
        "envelope_median": float(np.median(array)),
        "envelope_p25": float(np.percentile(array, 25)),
        "occupancy_score": _smooth_range(occupancy, ENVELOPE_OCCUPANCY_ANCHORS),
        "strong_occupancy_score": _smooth_range(strong, ENVELOPE_OCCUPANCY_ANCHORS),
    }
    value = sum(ENVELOPE_WEIGHTS[name] * parts[name] for name in ENVELOPE_WEIGHTS)
    return 0.0 if value < 0.0 else 1.0 if value > 1.0 else float(value)


def _phrase_track(envelope: np.ndarray, hop_seconds: float) -> np.ndarray:
    width = max(1, int(round(PHRASE_SECONDS / hop_seconds)))
    out = np.empty(len(envelope), dtype=np.float64)
    for index in range(len(envelope)):
        begin = 0 if index + 1 <= width else index + 1 - width
        out[index] = _envelope_persistence(envelope[begin : index + 1])
    return out


def _programme(hops: list[_Hop], hop_seconds: float, *, total_active: float) -> dict:
    if not hops:
        return _empty_programme(0.0, total_active)
    spectral = np.asarray([hop.spectral for hop in hops], dtype=np.float64)
    envelope = np.asarray([hop.envelope for hop in hops], dtype=np.float64)
    phrase = np.asarray([hop.phrase for hop in hops], dtype=np.float64)
    return _programme_arrays(
        hops,
        spectral,
        envelope,
        phrase,
        hop_seconds,
        phrase_floor=PHRASE_FLOOR,
        programme_floor=PROGRAMME_FLOOR,
        total_active=total_active,
        release=RELEASE_SECONDS,
    )


def _programme_recompute(
    hops: list[_Hop],
    hop_seconds: float,
    *,
    release: float,
    phrase_floor: float,
    programme_floor: float,
    drop: int,
    total_active: float,
) -> dict:
    if not hops:
        return _empty_programme(0.0, total_active)
    spectral = np.asarray([hop.spectral for hop in hops], dtype=np.float64)
    envelope = _envelopes(spectral, hop_seconds, release)
    phrase = _phrase_track(envelope, hop_seconds)
    start = min(max(0, drop), len(hops))
    return _programme_arrays(
        hops[start:],
        spectral[start:],
        envelope[start:],
        phrase[start:],
        hop_seconds,
        phrase_floor=phrase_floor,
        programme_floor=programme_floor,
        total_active=total_active,
        release=release,
    )


def _programme_arrays(
    hops: list[_Hop],
    spectral: np.ndarray,
    envelope: np.ndarray,
    phrase: np.ndarray,
    hop_seconds: float,
    *,
    phrase_floor: float,
    programme_floor: float,
    total_active: float,
    release: float,
) -> dict:
    seconds = len(hops) * hop_seconds
    base = _empty_programme(seconds, total_active)
    base["release_seconds"] = release
    if seconds + 1e-9 < PROGRAMME_WARMUP_SECONDS or len(hops) == 0:
        return base
    demonstrated = (
        0.40 * float(np.percentile(spectral, 75))
        + 0.35 * float(np.percentile(spectral, 90))
        + 0.25 * float(np.median(envelope))
    )
    if demonstrated < 0.0:
        demonstrated = 0.0
    elif demonstrated > 1.0:
        demonstrated = 1.0
    phrase_evidence = (
        0.45 * float(np.median(phrase))
        + 0.35 * float(np.mean(phrase))
        + 0.20 * float(np.percentile(phrase, 25))
    )
    qualifying = float(np.mean(envelope >= ENVELOPE_PRESENT))
    phrase_factor = _bounded_factor(phrase_evidence, phrase_floor)
    programme_factor = _bounded_factor(_normalize(qualifying, QUALIFYING_ANCHORS), programme_floor)
    temporal_factor = phrase_factor * programme_factor
    spatial = _spatial_qualified(hops, spectral)
    if demonstrated <= 0.0:
        score = 0.0
    elif spatial is None:
        score = None
    else:
        score = clamp(100.0 * demonstrated * spatial * temporal_factor, 0.0, 100.0)
    events = _events(spectral, [hop.segment for hop in hops], hop_seconds)
    base.update(
        {
            "score": score,
            "warming": seconds + 1e-9 < PROGRAMME_SECONDS,
            "spectral_character": demonstrated,
            "spatial_stability": spatial,
            "temporal_persistence": phrase_evidence,
            "phrase_factor": phrase_factor,
            "programme_factor": programme_factor,
            "temporal_factor": temporal_factor,
            "bass_occupancy": qualifying,
            "strong_bass_occupancy": float(np.mean(envelope >= ENVELOPE_STRONG)),
            "bass_event_rate_hz": events["bass_event_rate_hz"],
            "median_bass_gap_seconds": events["median_bass_gap_seconds"],
            "lf_pulse_contrast_db": _pulse_contrast([hop.energy for hop in hops]),
        }
    )
    return base


def _empty_programme(seconds: float, total_active: float) -> dict:
    return {
        "version": SCBI_V031_VERSION,
        "experimental": True,
        "score": None,
        "warming": True,
        "spectral_character": None,
        "spatial_stability": None,
        "temporal_persistence": None,
        "phrase_factor": None,
        "programme_factor": None,
        "temporal_factor": None,
        "active_history_seconds": seconds,
        "history_target_seconds": PROGRAMME_SECONDS,
        "history_fill_fraction": _fill_of(seconds, PROGRAMME_SECONDS),
        "release_seconds": RELEASE_SECONDS,
        "bass_occupancy": None,
        "strong_bass_occupancy": None,
        "bass_event_rate_hz": None,
        "median_bass_gap_seconds": None,
        "lf_pulse_contrast_db": None,
        "total_active_seconds": total_active,
        "rise_confidence": None,
        "fall_confidence": None,
        "positive_evidence_seconds": None,
        "negative_evidence_seconds": None,
        "attack_tau_seconds": None,
        "release_tau_seconds": None,
        "track_boundary_armed": False,
        "target": None,
    }


def _programme_stats(hops: list[_Hop], hop_seconds: float, total_active: float) -> dict:
    seconds = len(hops) * hop_seconds
    stats = {
        "history_seconds": seconds,
        "target_seconds": PROGRAMME_SECONDS,
        "active_seconds": total_active,
        "history_fill_fraction": _fill_of(seconds, PROGRAMME_SECONDS),
        "warming": seconds + 1e-9 < PROGRAMME_SECONDS,
        "release_seconds": RELEASE_SECONDS,
        "spectral_median": None,
        "spectral_p25": None,
        "spectral_p75": None,
        "spectral_p90": None,
        "envelope_median": None,
        "envelope_p25": None,
        "deep_sub_share_median": None,
        "deep_sub_share_p75": None,
        "deep_sub_presence_occupancy": None,
        "deepest_sub_presence_occupancy": None,
        "spatial_median": None,
        "spatial_p25": None,
        "medium_persistence_median": None,
        "medium_persistence_p25": None,
        "qualifying_bass_fraction": None,
        "strong_bass_fraction": None,
        "bass_event_rate_hz": None,
        "median_bass_gap_seconds": None,
        "p90_bass_gap_seconds": None,
        "lf_pulse_contrast_db": None,
    }
    if not hops:
        return stats
    spectral = np.asarray([hop.spectral for hop in hops], dtype=np.float64)
    envelope = np.asarray([hop.envelope for hop in hops], dtype=np.float64)
    phrase = np.asarray([hop.phrase for hop in hops], dtype=np.float64)
    share = np.asarray([hop.share for hop in hops], dtype=np.float64)
    deep = np.asarray([hop.deep_presence for hop in hops], dtype=np.float64)
    deepest = np.asarray([hop.deepest_presence for hop in hops], dtype=np.float64)
    spatial = _spatial_samples(hops, spectral)
    events = _events(spectral, [hop.segment for hop in hops], hop_seconds)
    stats.update(
        {
            "spectral_median": float(np.median(spectral)),
            "spectral_p25": float(np.percentile(spectral, 25)),
            "spectral_p75": float(np.percentile(spectral, 75)),
            "spectral_p90": float(np.percentile(spectral, 90)),
            "envelope_median": float(np.median(envelope)),
            "envelope_p25": float(np.percentile(envelope, 25)),
            "deep_sub_share_median": float(np.median(share)),
            "deep_sub_share_p75": float(np.percentile(share, 75)),
            "deep_sub_presence_occupancy": float(np.mean(deep >= 0.5)),
            "deepest_sub_presence_occupancy": float(np.mean(deepest >= 0.5)),
            "spatial_median": None if spatial.size == 0 else float(np.median(spatial)),
            "spatial_p25": None if spatial.size == 0 else float(np.percentile(spatial, 25)),
            "medium_persistence_median": float(np.median(phrase)),
            "medium_persistence_p25": float(np.percentile(phrase, 25)),
            "qualifying_bass_fraction": float(np.mean(envelope >= ENVELOPE_PRESENT)),
            "strong_bass_fraction": float(np.mean(envelope >= ENVELOPE_STRONG)),
            "bass_event_rate_hz": events["bass_event_rate_hz"],
            "median_bass_gap_seconds": events["median_bass_gap_seconds"],
            "p90_bass_gap_seconds": events["p90_bass_gap_seconds"],
            "lf_pulse_contrast_db": _pulse_contrast([hop.energy for hop in hops]),
        }
    )
    return stats


def _phrase_dict(hops: list[_Hop], hop_seconds: float, total_active: float) -> dict:
    seconds = len(hops) * hop_seconds
    frames = np.asarray([hop.frame for hop in hops], dtype=np.float64) if hops else np.zeros(0)
    spectral = np.asarray([hop.spectral for hop in hops], dtype=np.float64) if hops else np.zeros(0)
    envelope = np.asarray([hop.envelope for hop in hops], dtype=np.float64) if hops else np.zeros(0)
    runs = _run_seconds(hops, hop_seconds)
    events = _events(spectral, [hop.segment for hop in hops], hop_seconds) if hops else _events([], [], hop_seconds)
    pulse = _pulse_contrast([hop.energy for hop in hops]) if hops else None

    def raw(percentile: float | None, reducer) -> float | None:
        if frames.size == 0:
            return None
        return float(reducer(frames) if percentile is None else np.percentile(frames, percentile))

    def env(percentile: float) -> float | None:
        if envelope.size == 0:
            return None
        return float(np.percentile(envelope, percentile))

    return {
        "integration_seconds": PHRASE_SECONDS,
        "release_seconds": RELEASE_SECONDS,
        "hop_seconds": hop_seconds or HOP_SECONDS,
        "active_history_seconds": total_active,
        "history_target_seconds": PHRASE_SECONDS,
        "history_fill_fraction": _fill_of(seconds, PHRASE_SECONDS),
        "warming": seconds + 1e-9 < PHRASE_SECONDS,
        "raw_frame_mean": raw(None, np.mean),
        "raw_frame_p25": raw(25, None),
        "raw_frame_median": raw(50, None),
        "raw_frame_p75": raw(75, None),
        "raw_frame_p90": raw(90, None),
        "frame_character_mean": raw(None, np.mean),
        "frame_character_p25": raw(25, None),
        "frame_character_median": raw(50, None),
        "frame_character_p75": raw(75, None),
        "frame_character_p90": raw(90, None),
        "envelope_mean": None if envelope.size == 0 else float(np.mean(envelope)),
        "envelope_p25": env(25),
        "envelope_median": env(50),
        "envelope_p75": env(75),
        "envelope_p90": env(90),
        "raw_bass_occupancy": None if frames.size == 0 else float(np.mean(frames >= BASS_PRESENT_CHARACTER)),
        "bass_occupancy": None if envelope.size == 0 else float(np.mean(envelope >= ENVELOPE_PRESENT)),
        "strong_bass_occupancy": None if envelope.size == 0 else float(np.mean(envelope >= ENVELOPE_STRONG)),
        "temporal_persistence": None if not hops else float(hops[-1].phrase),
        "median_bass_run_seconds": runs[0],
        "p75_bass_run_seconds": runs[1],
        "longest_bass_run_seconds": runs[2],
        "lf_pulse_contrast_db": pulse,
        "observed_seconds": seconds,
        **events,
    }


def _events(spectral, segments, hop_seconds: float) -> dict:
    durations: list[int] = []
    gaps: list[int] = []
    active = False
    length = 0
    gap = 0
    segment = None
    armed = False
    just_closed = False
    for value, current in zip(spectral, segments):
        if active and current == segment and float(value) >= EVENT_HOLD:
            length += 1
            continue
        if active:
            durations.append(length)
            active = False
            armed = True
            gap = 0
            just_closed = True
        if current != segment:
            armed = False
            gap = 0
            just_closed = False
            segment = current
        if armed:
            if just_closed:
                just_closed = False
            else:
                gap += 1
        if float(value) >= EVENT_START:
            if armed and gap > 0:
                gaps.append(gap)
            active = True
            length = 1
            segment = current
            armed = False
            gap = 0
        else:
            segment = current
    if active:
        durations.append(length)
    span = len(spectral) * hop_seconds
    return {
        "bass_event_count": len(durations),
        "bass_event_rate_hz": None if span <= 0.0 else len(durations) / span,
        "median_bass_gap_seconds": _sample_stat(gaps, hop_seconds, 50),
        "p75_bass_gap_seconds": _sample_stat(gaps, hop_seconds, 75),
        "p90_bass_gap_seconds": _sample_stat(gaps, hop_seconds, 90),
        "median_bass_event_seconds": _sample_stat(durations, hop_seconds, 50),
        "p75_bass_event_seconds": _sample_stat(durations, hop_seconds, 75),
    }


def _sample_stat(samples: list[int], hop_seconds: float, percentile: float) -> float | None:
    if not samples:
        return None
    return float(np.percentile(np.asarray(samples, dtype=np.float64) * hop_seconds, percentile))


def _pulse_contrast(energies) -> float | None:
    energy = np.asarray(energies, dtype=np.float64) if len(energies) else np.zeros(0)
    if energy.size == 0:
        return None
    median = _energy_db(energy, 50)
    upper = _energy_db(energy, 90)
    if median is None or upper is None:
        return None
    return floor_db(upper - median)


def _spatial_qualified(hops: list[_Hop], spectral: np.ndarray) -> float | None:
    chosen = [hop for hop, value in zip(hops, spectral) if hop.spatial is not None and value >= ENVELOPE_PRESENT]
    if chosen:
        return _spatial_mean(chosen)
    return _spatial_mean(hops)


def _spatial_samples(hops: list[_Hop], spectral: np.ndarray) -> np.ndarray:
    values = [
        hop.spatial
        for hop, value in zip(hops, spectral)
        if hop.spatial is not None and value >= ENVELOPE_PRESENT
    ]
    if not values:
        values = [hop.spatial for hop in hops if hop.spatial is not None]
    return np.asarray(values, dtype=np.float64)


def _bounded_factor(evidence: float, floor: float) -> float:
    if evidence < 0.0:
        evidence = 0.0
    elif evidence > 1.0:
        evidence = 1.0
    shaped = evidence * evidence * (3.0 - 2.0 * evidence)
    return float(floor + (1.0 - floor) * shaped)


def _normalize(value: float, anchors: tuple[float, float]) -> float:
    low, high = anchors
    span = high - low
    if span <= 0.0:
        return 0.0
    scaled = (value - low) / span
    if scaled < 0.0:
        return 0.0
    if scaled > 1.0:
        return 1.0
    return float(scaled)


def _fill_of(seconds: float, target: float) -> float:
    if target <= 0.0:
        return 0.0
    ratio = seconds / target
    if ratio < 0.0:
        return 0.0
    if ratio > 1.0:
        return 1.0
    return float(ratio)


def _empty_legacy(active_seconds: float) -> dict:
    empty = _empty_score(active_seconds)
    empty["role"] = "legacy"
    return empty


def _fill(seconds: float) -> float:
    if INTEGRATION_SECONDS <= 0.0:
        return 0.0
    ratio = seconds / INTEGRATION_SECONDS
    if ratio < 0.0:
        return 0.0
    if ratio > 1.0:
        return 1.0
    return float(ratio)


def _empty_event_diag() -> dict:
    return {
        "recent_event_strength": None,
        "recent_event_strength_p75": None,
        "recent_event_rate_hz": None,
        "recent_gap_median_seconds": None,
        "gap_attack_slowdown": 1.0,
        "event_strength_boost": 1.0,
        "recurrence_confidence": 0.0,
        "qualifying_event_count": 0,
    }


def _slice_energy(low_frequency: dict | None, label: str) -> float:
    band = ((low_frequency or {}).get("bands") or {}).get(label) or {}
    value = finite(band.get("stereo_energy"))
    return 0.0 if value is None else float(value)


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
