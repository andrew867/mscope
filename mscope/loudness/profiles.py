"""Profile, alignment, meter reference, and display range are separate choices.

A profile selects terminology, a published target, and whether a standards
criterion may be assessed. An alignment level is the number a programme is
compared with. The meter reference is the level that reads 0 LU. The display
range is only how wide the bar is.

A custom alignment is never reported as EBU R 128 or ATSC A/85 compliance.
NAB and CALM are aliases of the ATSC broadcast profile. They are not a
separate loudness algorithm, and a number near -24 LKFS is not a regulatory
finding.
"""

from __future__ import annotations

from dataclasses import dataclass

from mscope import __version__
from mscope.loudness.bs1770 import IMPLEMENTATION_ID

LOUDNESS_SCHEMA_VERSION = "1.0"
EBU_R128 = "EBU R 128 v5.0 (2023)"
EBU_TECH_3341 = "EBU Tech 3341 (2023)"
EBU_TECH_3342 = "EBU Tech 3342"
ATSC_A85 = "ATSC A/85:2026-07"
BS1770 = "ITU-R BS.1770-5 (11/2023)"

# EBU Tech 3341 display scales, relative to the meter reference.
_RANGES = {
    "ebu+9": (18.0, 9.0),
    "ebu+18": (36.0, 18.0),
}

NOT_CERTIFIED = (
    "This build implements and targets the named documents. "
    "It does not claim BS.1770, EBU Mode, R 128, or ATSC certification."
)


@dataclass(frozen=True)
class DisplayRange:
    name: str
    below_lu: float
    above_lu: float

    def to_dict(self) -> dict:
        return {"name": self.name, "below_lu": self.below_lu, "above_lu": self.above_lu}


@dataclass(frozen=True)
class LoudnessSetup:
    """One presentation of a BS.1770 measurement. It does not change the DSP."""

    profile_id: str
    profile_name: str
    terminology: str
    alignment_lufs: float | None
    alignment_source: str
    meter_reference_lufs: float
    meter_reference_source: str
    display_range: DisplayRange
    true_peak_limit_dbtp: float | None
    true_peak_limit_source: str
    alignment_tolerance_lu: float
    live_tolerance_lu: float | None
    house_name: str | None = None
    maps_to: str | None = None
    provenance: str = ""

    def to_dict(self) -> dict:
        return {
            "profile_id": self.profile_id,
            "profile_name": self.profile_name,
            "terminology": self.terminology,
            "alignment_lufs": self.alignment_lufs,
            "alignment_source": self.alignment_source,
            "meter_reference_lufs": self.meter_reference_lufs,
            "meter_reference_source": self.meter_reference_source,
            "display_range": self.display_range.to_dict(),
            "true_peak_limit_dbtp": self.true_peak_limit_dbtp,
            "true_peak_limit_source": self.true_peak_limit_source,
            "alignment_tolerance_lu": self.alignment_tolerance_lu,
            "live_tolerance_lu": self.live_tolerance_lu,
            "house_name": self.house_name,
            "maps_to": self.maps_to,
            "provenance": self.provenance,
        }

    @staticmethod
    def from_dict(payload: dict) -> "LoudnessSetup":
        display = payload.get("display_range") or {}
        return LoudnessSetup(
            profile_id=str(payload["profile_id"]),
            profile_name=str(payload["profile_name"]),
            terminology=str(payload["terminology"]),
            alignment_lufs=payload.get("alignment_lufs"),
            alignment_source=str(payload.get("alignment_source") or "none"),
            meter_reference_lufs=float(payload["meter_reference_lufs"]),
            meter_reference_source=str(payload.get("meter_reference_source") or "explicit"),
            display_range=DisplayRange(
                str(display.get("name") or "custom"),
                float(display.get("below_lu") or 18.0),
                float(display.get("above_lu") or 9.0),
            ),
            true_peak_limit_dbtp=payload.get("true_peak_limit_dbtp"),
            true_peak_limit_source=str(payload.get("true_peak_limit_source") or "none"),
            alignment_tolerance_lu=float(payload.get("alignment_tolerance_lu") or 0.5),
            live_tolerance_lu=payload.get("live_tolerance_lu"),
            house_name=payload.get("house_name"),
            maps_to=payload.get("maps_to"),
            provenance=str(payload.get("provenance") or ""),
        )


def display_range(name: str, below: float | None = None, above: float | None = None) -> DisplayRange:
    key = (name or "ebu+9").strip().lower().replace(" ", "")
    if key in {"+9", "9", "ebu+9", "ebu9"}:
        key = "ebu+9"
    elif key in {"+18", "18", "ebu+18", "ebu18"}:
        key = "ebu+18"
    elif key == "custom":
        if below is None or above is None or below <= 0 or above <= 0:
            raise ValueError("A custom display range needs positive --display-below and --display-above")
        return DisplayRange("custom", float(below), float(above))
    else:
        raise ValueError("Display range must be ebu+9, ebu+18, or custom")
    if below is not None or above is not None:
        span = _RANGES[key]
        return DisplayRange("custom", float(below if below is not None else span[0]), float(above if above is not None else span[1]))
    low, high = _RANGES[key]
    return DisplayRange(key, low, high)


def setup_from_names(
    profile: str,
    *,
    alignment_lufs: float | None = None,
    meter_reference_lufs: float | None = None,
    display: str | None = None,
    display_below: float | None = None,
    display_above: float | None = None,
    true_peak_limit_dbtp: float | None = None,
    alignment_tolerance_lu: float | None = None,
    house_name: str | None = None,
) -> LoudnessSetup:
    """Build a setup. Passing an alignment does not turn it into a standards target."""
    key = (profile or "itu").strip().lower().replace("_", "-")
    aliases = {
        "raw": "itu",
        "bs1770": "itu",
        "r128": "ebu",
        "ebu-r128": "ebu",
        "a85": "atsc",
        "atsc-a85": "atsc",
    }
    key = aliases.get(key, key)
    if key not in {"itu", "ebu", "atsc", "atsc-streaming", "nab", "calm", "house"}:
        raise ValueError("Loudness profile must be itu, ebu, atsc, atsc-streaming, nab, calm, or house")
    explicit_alignment = alignment_lufs is not None
    explicit_reference = meter_reference_lufs is not None
    explicit_limit = true_peak_limit_dbtp is not None
    explicit_range = display not in {None, "", "ebu+9"} or display_below is not None or display_above is not None

    if key == "house":
        if alignment_lufs is None:
            raise ValueError("A house profile needs --alignment-lufs. It is not an EBU or ATSC target.")
        reference = float(meter_reference_lufs) if explicit_reference else float(alignment_lufs)
        span = display_range(display or "ebu+9", display_below, display_above)
        return LoudnessSetup(
            profile_id="house",
            profile_name=house_name or "house",
            terminology="LUFS",
            alignment_lufs=float(alignment_lufs),
            alignment_source="explicit",
            meter_reference_lufs=reference,
            meter_reference_source="explicit" if explicit_reference else "alignment",
            display_range=span,
            true_peak_limit_dbtp=None if true_peak_limit_dbtp is None else float(true_peak_limit_dbtp),
            true_peak_limit_source="explicit" if explicit_limit else "none",
            alignment_tolerance_lu=0.5 if alignment_tolerance_lu is None else float(alignment_tolerance_lu),
            live_tolerance_lu=None,
            house_name=house_name,
            provenance=(
                "House alignment. The measurement is BS.1770-5 full-programme loudness. "
                "The target was chosen here and is not EBU R 128 or ATSC A/85 compliance."
            ),
        )

    if key == "atsc-streaming":
        target = -24.0 if alignment_lufs is None else float(alignment_lufs)
        if target < -27.0 or target > -23.0:
            raise ValueError("ATSC streaming alignment must stay between -27 and -23 LKFS")
        reference = float(meter_reference_lufs) if explicit_reference else target
        return _finish(
            profile_id="atsc-streaming",
            profile_name="ATSC streaming preset",
            terminology="LKFS",
            default_alignment=target,
            alignment_is_standard=False,
            explicit_alignment=explicit_alignment,
            alignment_lufs=target,
            default_reference=target,
            explicit_reference=explicit_reference,
            meter_reference_lufs=reference,
            default_limit=-2.0,
            explicit_limit=explicit_limit,
            true_peak_limit_dbtp=true_peak_limit_dbtp,
            default_range="ebu+9",
            explicit_range=explicit_range,
            display=display,
            display_below=display_below,
            display_above=display_above,
            tolerance=0.5 if alignment_tolerance_lu is None else float(alignment_tolerance_lu),
            live_tolerance=None,
            maps_to="atsc",
            provenance=(
                "Streaming delivery preset on top of a BS.1770-5 full-programme measurement. "
                "The default -24 LKFS matches the A/85 broadcast number numerically. "
                "Selecting another level from -27 to -23 does not make that level an A/85 broadcast target, "
                "and this preset does not apply dialogue gating."
            ),
        )

    standards = {
        "itu": {
            "name": "ITU-R BS.1770-5",
            "terms": "LUFS",
            "alignment": None,
            "reference": -23.0,
            "limit": None,
            "tolerance": 0.5,
            "live": None,
            "maps": None,
            "provenance": (
                "BS.1770-5 measurement with no compliance target. "
                "The meter reference of -23 LUFS is only where 0 LU is drawn. It is not an EBU target."
            ),
        },
        "ebu": {
            "name": "EBU R 128",
            "terms": "LUFS",
            "alignment": -23.0,
            "reference": -23.0,
            "limit": -1.0,
            "tolerance": 0.2,
            "live": 1.0,
            "maps": None,
            "provenance": (
                f"Terminology and published limits follow {EBU_R128}, {EBU_TECH_3341}, and {EBU_TECH_3342}. "
                "Programme loudness target -23.0 LUFS. Ordinary linear PCM true-peak limit -1 dBTP. "
                "File criterion tolerance is ±0.2 LU. Live programmes use ±1.0 LU. "
                "An overridden alignment is a house number, not an R 128 target."
            ),
        },
        "atsc": {
            "name": "ATSC A/85",
            "terms": "LKFS",
            "alignment": -24.0,
            "reference": -24.0,
            "limit": -2.0,
            "tolerance": 2.0,
            "live": 2.0,
            "maps": None,
            "provenance": (
                f"Full-programme BS.1770-5 measurement using the {ATSC_A85} broadcast defaults of "
                "-24 LKFS and -2 dBTP where no other arrangement is specified. "
                "Dialogue gating is not implemented, so this is not a long-form dialogue measurement. "
                "LKFS and LUFS are the same number; this profile keeps the ATSC name."
            ),
        },
    }
    if key in {"nab", "calm"}:
        base = dict(standards["atsc"])
        base["maps"] = "atsc"
        base["name"] = "NAB/CALM" if key == "nab" else "CALM"
        base["provenance"] = (
            "NAB CALM guidance points at BS.1770 and ATSC A/85. "
            f"The '{key}' profile is that ATSC broadcast preset, not a separate DSP algorithm. "
            "A measurement near -24 LKFS is not presented as regulatory compliance."
        )
        chosen = base
    else:
        chosen = standards[key]
    alignment = chosen["alignment"] if alignment_lufs is None else float(alignment_lufs)
    reference = float(chosen["reference"] if meter_reference_lufs is None else meter_reference_lufs)
    return _finish(
        profile_id=key,
        profile_name=str(chosen["name"]),
        terminology=str(chosen["terms"]),
        default_alignment=chosen["alignment"],
        alignment_is_standard=alignment_lufs is None and chosen["alignment"] is not None,
        explicit_alignment=explicit_alignment,
        alignment_lufs=alignment,
        default_reference=float(chosen["reference"]),
        explicit_reference=explicit_reference,
        meter_reference_lufs=reference,
        default_limit=chosen["limit"],
        explicit_limit=explicit_limit,
        true_peak_limit_dbtp=true_peak_limit_dbtp,
        default_range="ebu+9",
        explicit_range=explicit_range,
        display=display,
        display_below=display_below,
        display_above=display_above,
        tolerance=float(chosen["tolerance"] if alignment_tolerance_lu is None else alignment_tolerance_lu),
        live_tolerance=None if chosen["live"] is None else float(chosen["live"]),
        maps_to=chosen["maps"],
        provenance=str(chosen["provenance"]),
    )


def _finish(
    *,
    profile_id: str,
    profile_name: str,
    terminology: str,
    default_alignment: float | None,
    alignment_is_standard: bool,
    explicit_alignment: bool,
    alignment_lufs: float | None,
    default_reference: float,
    explicit_reference: bool,
    meter_reference_lufs: float,
    default_limit: float | None,
    explicit_limit: bool,
    true_peak_limit_dbtp: float | None,
    default_range: str,
    explicit_range: bool,
    display: str | None,
    display_below: float | None,
    display_above: float | None,
    tolerance: float,
    live_tolerance: float | None,
    maps_to: str | None,
    provenance: str,
) -> LoudnessSetup:
    limit = default_limit if true_peak_limit_dbtp is None else float(true_peak_limit_dbtp)
    if explicit_limit and default_limit is not None and limit != default_limit:
        alignment_is_standard = False
    if explicit_alignment and default_alignment is not None and float(alignment_lufs) != float(default_alignment):
        alignment_is_standard = False
    if profile_id in {"itu", "atsc-streaming", "house"}:
        alignment_is_standard = False
    source = "standard" if alignment_is_standard else "explicit" if alignment_lufs is not None else "none"
    reference_source = "explicit" if explicit_reference else "profile"
    limit_source = "none" if limit is None else "explicit" if explicit_limit else "profile"
    span = display_range(default_range if not explicit_range else (display or "custom"), display_below, display_above)
    return LoudnessSetup(
        profile_id=profile_id,
        profile_name=profile_name,
        terminology=terminology,
        alignment_lufs=None if alignment_lufs is None else float(alignment_lufs),
        alignment_source=source,
        meter_reference_lufs=float(meter_reference_lufs),
        meter_reference_source=reference_source,
        display_range=span,
        true_peak_limit_dbtp=limit,
        true_peak_limit_source=limit_source,
        alignment_tolerance_lu=float(tolerance),
        live_tolerance_lu=live_tolerance,
        maps_to=maps_to,
        provenance=provenance,
    )


def interpret(measurement: dict, setup: LoudnessSetup, *, context: str = "file") -> dict:
    """Attach one setup to a profile-free measurement. The DSP numbers are copied through."""
    integrated = measurement.get("integrated_lufs")
    true_peak = measurement.get("true_peak_dbtp")
    reference = setup.meter_reference_lufs
    alignment = setup.alignment_lufs
    delta = None if integrated is None or alignment is None else float(integrated) - float(alignment)
    tolerance = setup.alignment_tolerance_lu
    if context == "live" and setup.live_tolerance_lu is not None and setup.alignment_source == "standard":
        tolerance = setup.live_tolerance_lu
    alignment_status = _alignment_status(delta, tolerance, alignment is not None, integrated is not None)
    criterion = _criterion(measurement, setup, delta, true_peak, context)
    unit = setup.terminology
    return {
        "schema_version": LOUDNESS_SCHEMA_VERSION,
        "analyzer": "mscope",
        "analyzer_version": __version__,
        "implementation": measurement.get("implementation") or IMPLEMENTATION_ID,
        "standards": _standards(setup),
        "certification": NOT_CERTIFIED,
        "profile": setup.to_dict(),
        "context": context,
        "measurement_scope": "full_programme",
        "dialogue_gating": "unavailable" if setup.profile_id in {"atsc", "atsc-streaming", "nab", "calm"} else "not_applicable",
        "integrated_lufs": integrated,
        "integrated_lkfs": integrated,
        "integrated_relative_lu": None if integrated is None else float(integrated) - reference,
        "ungated_lufs": measurement.get("ungated_lufs"),
        "momentary_lufs": measurement.get("momentary_lufs"),
        "momentary_relative_lu": _relative(measurement.get("momentary_lufs"), reference),
        "short_term_lufs": measurement.get("short_term_lufs"),
        "short_term_relative_lu": _relative(measurement.get("short_term_lufs"), reference),
        "momentary_max_lufs": measurement.get("momentary_max_lufs"),
        "momentary_min_lufs": measurement.get("momentary_min_lufs"),
        "momentary_min_above_gate_lufs": measurement.get("momentary_min_above_gate_lufs"),
        "short_term_max_lufs": measurement.get("short_term_max_lufs"),
        "short_term_min_lufs": measurement.get("short_term_min_lufs"),
        "short_term_min_above_gate_lufs": measurement.get("short_term_min_above_gate_lufs"),
        "absolute_gate_lufs": measurement.get("absolute_gate_lufs"),
        "relative_gate_lufs": measurement.get("relative_gate_lufs"),
        "lra_lu": measurement.get("lra_lu"),
        "lra_stable": measurement.get("lra_stable"),
        "rolling_10s_lufs": measurement.get("rolling_10s_lufs"),
        "rolling_30s_lufs": measurement.get("rolling_30s_lufs"),
        "sample_peak_dbfs": measurement.get("sample_peak_dbfs"),
        "sample_peak_per_channel_dbfs": measurement.get("sample_peak_per_channel_dbfs"),
        "true_peak_dbtp": true_peak,
        "true_peak_per_channel_dbtp": measurement.get("true_peak_per_channel_dbtp"),
        "true_peak_measured": measurement.get("true_peak_measured"),
        "true_peak_headroom_db": measurement.get("true_peak_headroom_db"),
        "sample_peak_headroom_db": measurement.get("sample_peak_headroom_db"),
        "inter_sample_overshoot_db": measurement.get("inter_sample_overshoot_db"),
        "true_peak_over_0_count": measurement.get("true_peak_over_0_count"),
        "true_peak_over_minus1_count": measurement.get("true_peak_over_minus1_count"),
        "true_peak_over_minus2_count": measurement.get("true_peak_over_minus2_count"),
        "plr_db": measurement.get("plr_db"),
        "psr_db": measurement.get("psr_db"),
        "loudness_crest_db": measurement.get("loudness_crest_db"),
        "momentary_histogram": measurement.get("momentary_histogram"),
        "short_term_histogram": measurement.get("short_term_histogram"),
        "short_term_fraction_at_or_above": measurement.get("short_term_fraction_at_or_above"),
        "history_momentary_lufs": measurement.get("history_momentary_lufs"),
        "target_lufs": alignment,
        "target_delta_lu": delta,
        "alignment_status": alignment_status,
        "standard_criterion": criterion,
        "compliance_status": criterion["status"],
        "terminology": unit,
        "elapsed_seconds": measurement.get("elapsed_seconds"),
        "channel_layout": measurement.get("channel_layout"),
        "channel_weights": measurement.get("channel_weights"),
        "definitions": {
            "lufs": "Loudness units relative to full scale. Numerically identical to LKFS.",
            "lkfs": "Loudness, K-weighted, relative to full scale. Numerically identical to LUFS.",
            "lu": "A difference of loudness. 0 LU on this meter is the meter reference, not automatically the alignment level.",
            "dbfs": "Sample-peak level. 20 log10 of the largest absolute sample. Not a true-peak unit.",
            "dbtp": "True-peak level of the oversampled waveform. Not a sample-peak unit.",
            "momentary": "Ungated 400 ms rectangular loudness.",
            "short_term": "Ungated 3 s rectangular loudness.",
            "integrated": "Gated start-to-stop BS.1770 loudness. Not a 10 s or 30 s rolling window.",
            "lra": "EBU Tech 3342 loudness range, 10th to 95th percentile of gated short-term loudness, in LU.",
            "plr": measurement.get("plr_definition"),
            "psr": measurement.get("psr_definition"),
        },
    }


def _standards(setup: LoudnessSetup) -> list[dict]:
    rows = [{"name": "ITU-R BS.1770-5", "revision": "2023-11", "role": "measurement"}]
    if setup.profile_id == "ebu":
        rows.append({"name": "EBU R 128", "revision": "5.0 / 2023", "role": "profile"})
        rows.append({"name": "EBU Tech 3341", "revision": "2023", "role": "meter"})
        rows.append({"name": "EBU Tech 3342", "revision": "loudness range", "role": "lra"})
    elif setup.profile_id in {"atsc", "nab", "calm"}:
        rows.append({"name": "ATSC A/85", "revision": "2026-07", "role": "profile"})
    elif setup.profile_id == "atsc-streaming":
        rows.append({"name": "ATSC A/85", "revision": "2026-07", "role": "numeric reference only"})
    return rows


def _alignment_status(delta: float | None, tolerance: float, has_target: bool, has_integrated: bool) -> str:
    if not has_target:
        return "no_target"
    if not has_integrated or delta is None:
        return "incomplete"
    if abs(delta) <= tolerance:
        return "within"
    return "above" if delta > 0 else "below"


def _criterion(measurement: dict, setup: LoudnessSetup, delta: float | None, true_peak: float | None, context: str) -> dict:
    """A standards criterion applies only to that standard's own published target."""
    applies = setup.alignment_source == "standard" and setup.profile_id in {"ebu", "atsc", "nab", "calm"}
    reason = None
    if setup.profile_id == "house":
        reason = "House alignment. This is not an EBU R 128 or ATSC A/85 compliance result."
    elif setup.profile_id == "itu":
        reason = "ITU profile has no compliance target."
    elif setup.profile_id == "atsc-streaming":
        reason = (
            "ATSC streaming preset. The alignment is a delivery choice between -27 and -23 LKFS, "
            "not an A/85 broadcast compliance result."
        )
    elif setup.alignment_source != "standard":
        reason = (
            f"Alignment {setup.alignment_lufs} {setup.terminology} is not the published "
            f"{setup.profile_name} target. This is not an {setup.profile_name} compliance result."
        )
    elif setup.true_peak_limit_source == "explicit" and setup.profile_id == "ebu" and setup.true_peak_limit_dbtp != -1.0:
        applies = False
        reason = "The true-peak limit is not the EBU R 128 limit of -1 dBTP."
    elif setup.true_peak_limit_source == "explicit" and setup.profile_id in {"atsc", "nab", "calm"} and setup.true_peak_limit_dbtp != -2.0:
        applies = False
        reason = "The true-peak limit is not the ATSC A/85 limit of -2 dBTP."
    if not applies:
        return {"applies": False, "status": "not_assessed", "reason": reason, "name": None}
    if measurement.get("integrated_lufs") is None:
        return {
            "applies": True,
            "status": "incomplete",
            "reason": "Integrated loudness is not available yet.",
            "name": setup.profile_name,
        }
    tolerance = setup.live_tolerance_lu if context == "live" and setup.live_tolerance_lu is not None else setup.alignment_tolerance_lu
    loudness_ok = delta is not None and abs(delta) <= tolerance
    loudness_live_ok = (
        setup.live_tolerance_lu is not None and delta is not None and abs(delta) <= setup.live_tolerance_lu
    )
    peak_ok = True if setup.true_peak_limit_dbtp is None or true_peak is None else true_peak <= setup.true_peak_limit_dbtp + 1e-9
    if not measurement.get("true_peak_measured"):
        peak_ok = False
        status = "incomplete"
        detail = "True peak was not measured, so the peak limit was not checked."
    elif loudness_ok and peak_ok:
        status = "within_criterion"
        detail = "Within the published numeric limits. This does not certify the meter."
    elif context == "file" and loudness_live_ok and peak_ok and not loudness_ok:
        status = "within_live_tolerance"
        detail = "Outside the file tolerance and inside the wider live tolerance. Not a pass."
    else:
        status = "outside_criterion"
        detail = "Outside the published numeric limits."
    name = "ATSC A/85 full-programme criterion" if setup.maps_to == "atsc" else setup.profile_name
    if setup.maps_to == "atsc":
        detail = f"{detail} Profile '{setup.profile_id}' is an alias of that ATSC preset, not a separate algorithm."
    return {
        "applies": True,
        "status": status,
        "reason": detail,
        "name": name,
        "target_lufs": setup.alignment_lufs,
        "tolerance_lu": tolerance,
        "true_peak_limit_dbtp": setup.true_peak_limit_dbtp,
        "maps_to": setup.maps_to,
    }


def _relative(value: float | None, reference: float) -> float | None:
    if value is None:
        return None
    return float(value) - reference


def cycle_profile(setup: LoudnessSetup) -> LoudnessSetup:
    """Next standards profile. An explicit alignment stays put and is not relabeled."""
    order = ["itu", "ebu", "atsc", "nab"]
    if setup.alignment_source == "explicit" or setup.profile_id in {"house", "atsc-streaming"}:
        current = setup.profile_id if setup.profile_id in order else "itu"
        nxt = order[(order.index(current) + 1) % len(order)] if current in order else "ebu"
        return setup_from_names(
            nxt,
            alignment_lufs=setup.alignment_lufs,
            meter_reference_lufs=setup.meter_reference_lufs,
            display=setup.display_range.name,
            true_peak_limit_dbtp=setup.true_peak_limit_dbtp if setup.true_peak_limit_source == "explicit" else None,
            house_name=setup.house_name,
        )
    current = setup.profile_id if setup.profile_id in order else "itu"
    nxt = order[(order.index(current) + 1) % len(order)]
    return setup_from_names(nxt, display=setup.display_range.name)


def toggle_display_range(setup: LoudnessSetup) -> LoudnessSetup:
    nxt = "ebu+18" if setup.display_range.name == "ebu+9" else "ebu+9"
    return setup_from_names(
        setup.profile_id,
        alignment_lufs=None if setup.alignment_source == "standard" else setup.alignment_lufs,
        meter_reference_lufs=None if setup.meter_reference_source == "profile" else setup.meter_reference_lufs,
        display=nxt,
        true_peak_limit_dbtp=None if setup.true_peak_limit_source != "explicit" else setup.true_peak_limit_dbtp,
        alignment_tolerance_lu=setup.alignment_tolerance_lu if setup.alignment_source == "explicit" else None,
        house_name=setup.house_name,
    )
