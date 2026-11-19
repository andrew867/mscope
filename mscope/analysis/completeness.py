"""Which measurements a saved report already contains, and how to fill the rest.

A report file is not complete just because it exists. Old records stay valid
when they lack metadata that did not exist yet. A missing PAHF value is filled
from stored fold inputs when those inputs are the current fold version.
Decoding the source is reserved for measurements the record cannot support.

Dependency graph:

    decoded audio
        |
        +-- spectral band accumulators
        |       |
        |       +-- mono fold metrics
        |               |
        |               +-- PAHF
        |
        +-- loudness
        |
        +-- dynamics

PAHF version 1 reads mono_hf_minus_core_db, mono_fold_slope_r2, and the
eligible fold-band count. It does not read the slope magnitude.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

from mscope import EXPERIMENTAL_FORMULA_VERSION, SCHEMA_VERSION, __version__
from mscope.dsp.chromaprint_stream import chromaprint_status
from mscope.dsp.fingerprint import FINGERPRINT_ALGORITHM
from mscope.dsp.fold import (
    MONO_FOLD_METHOD_VERSION,
    MONO_FOLD_VERSION,
    PAHF_V2_VERSION,
    PAHF_VERSION,
    _ADJUSTED,
    _HF_STEP,
    _SPEARMAN,
    _STEPS,
    adjusted_r2,
    mono_fold_report,
    pahf_v2_fields,
    pahf_value,
    refresh_pahf_v2,
)
from mscope.loudness.bs1770 import IMPLEMENTATION_ID
from mscope.reports.json_writer import read_json

DEPENDENCIES = {
    "decoded_audio": (),
    "spectral": ("decoded_audio",),
    "dynamics": ("decoded_audio",),
    "mono_fold": ("spectral",),
    "pahf": ("mono_fold",),
    "loudness": ("decoded_audio",),
}

_FOLD_KEYS = (
    "mono_hf_minus_core_db",
    "mono_fold_slope_db_per_oct",
    "mono_fold_slope_r2",
    "mono_fold_slope_band_count",
    "mono_fold_slope_full_db_per_oct",
    "mono_fold_slope_full_r2",
    "side_gradient_pct_per_oct",
    "side_gradient_r2",
    "mono_retention_above_6k_pct",
)
_PAHF_INPUTS = ("mono_hf_minus_core_db", "mono_fold_slope_r2", "mono_fold_slope_band_count")
_RESEARCH_KEYS = (
    "mono_fold_fit_band_count",
    "mono_fold_adjusted_r2",
    "mono_fold_spearman_rho",
    "mono_fold_downward_steps",
    "mono_fold_possible_steps",
    "mono_hf_step_db",
)
_ACTIONS = ("SKIP", "NEW", "BACKFILL", "REPAIR", "FAIL")


@dataclass(frozen=True)
class Decision:
    action: str
    mode: str
    reason: str
    components: dict
    metric_versions: dict


def report_is_current(report: dict, expected_hash: str) -> bool:
    """Identity check shared with resume. It does not require newer metrics."""
    if report.get("configuration_hash") != expected_hash:
        return False
    analyzer = report.get("analyzer") or {}
    if analyzer.get("version") != __version__:
        return False
    source = report.get("source") or {}
    fingerprint = source.get("audio_fingerprint") or {}
    if fingerprint.get("algorithm") != FINGERPRINT_ALGORITHM or not fingerprint.get("value"):
        return False
    accounting = source.get("sample_accounting") or {}
    if accounting.get("dropped_frames") != 0 or accounting.get("mode") != "synchronous":
        return False
    return _recording_fingerprint_ok(source.get("recording_fingerprint") or {})


def decide(audio, report_path, config, status_entry: dict | None, *, force_new: bool = False) -> Decision:
    """Choose SKIP, NEW, BACKFILL, REPAIR, or FAIL without decoding audio."""
    empty = {}
    source_exists = audio.is_file()
    if force_new:
        if not source_exists:
            return Decision("FAIL", "none", "source file is missing", empty, empty)
        return Decision("NEW", "full", "no compatible record", empty, empty)
    if not source_exists:
        reason = "source file is missing; existing record kept" if report_path.is_file() else "source file is missing"
        return Decision("FAIL", "none", reason, empty, empty)
    if not report_path.is_file():
        return Decision("NEW", "full", "no report", empty, empty)
    try:
        report = read_json(report_path)
    except Exception:
        return Decision("REPAIR", "full", "report is unreadable", empty, empty)
    if not isinstance(report, dict):
        return Decision("REPAIR", "full", "report is unreadable", empty, empty)
    conflict = _status_conflict(status_entry, audio, config.hash())
    if conflict:
        return Decision("REPAIR", "full", conflict, empty, empty)
    if not report_is_current(report, config.hash()):
        return Decision("REPAIR", "full", "report identity does not match this analyzer", empty, empty)
    components = infer_components(report, lufs=bool(config.lufs))
    versions = _versions(report)
    return _from_components(report, components, versions, lufs=bool(config.lufs))


def infer_components(report: dict, *, lufs: bool) -> dict:
    """Read completeness off an old or new record. Missing metadata is inferred."""
    fold = report.get("mono_fold") if isinstance(report.get("mono_fold"), dict) else None
    spectral = _spectral_state(report)
    mono_fold = _fold_state(fold, report)
    pahf = _pahf_state(fold)
    dynamics = _dynamics_state(report)
    if not lufs:
        loudness = "not_requested"
    else:
        loudness = _loudness_state(report.get("loudness"))
    return {
        "spectral": spectral,
        "mono_fold": mono_fold,
        "pahf": pahf,
        "loudness": loudness,
        "dynamics": dynamics,
    }


def stamp_components(report: dict, *, lufs: bool | None = None) -> dict:
    """Record component state on a report that was just measured or updated."""
    if lufs is None:
        lufs = bool((report.get("configuration") or {}).get("lufs"))
    report["metric_versions"] = _versions(report)
    report["analysis_components"] = infer_components(report, lufs=lufs)
    return report


def derive_report(report: dict) -> dict:
    """Fill mono fold and PAHF from stored measurements. Does not read audio."""
    updated = copy.deepcopy(report)
    fold = updated.get("mono_fold") if isinstance(updated.get("mono_fold"), dict) else None
    if fold is not None and _fold_version_ok(fold) and _inputs_present(fold):
        _apply_pahf(fold, origin="derived")
        updated["mono_fold"] = fold
    elif _bands_support_fold(updated):
        rebuilt = mono_fold_report(
            (updated.get("bands") or {}).get("items") or [],
            updated.get("bass_coherence") or [],
            updated.get("hypothesis_bands") or [],
        )
        rebuilt["pahf_origin"] = "derived"
        rebuilt["pahf_scope"] = "programme"
        updated["mono_fold"] = rebuilt
    else:
        raise ValueError("stored measurements cannot produce PAHF")
    if _research_pending(updated):
        _apply_research(updated)
    stamp_components(updated)
    validate_report(updated)
    return updated


def mark_recomputed(report: dict) -> dict:
    """A new spectral pass produced this PAHF. The formula is still version 1."""
    fold = report.get("mono_fold")
    if isinstance(fold, dict):
        fold["pahf_origin"] = "recomputed"
        fold["pahf_scope"] = "programme"
    stamp_components(report)
    validate_report(report)
    return report


def validate_report(report: dict) -> None:
    """Refuse to replace a corpus record that does not carry a coherent PAHF."""
    for key in ("schema_version", "analyzer", "source", "analysis", "bands", "configuration_hash"):
        if key not in report:
            raise ValueError(f"report is missing {key}")
    fold = report.get("mono_fold")
    if not isinstance(fold, dict):
        raise ValueError("report is missing mono fold")
    version = fold.get("pahf_version")
    if version not in (None, PAHF_VERSION):
        raise ValueError("PAHF version is not compatible")
    expected = pahf_value(
        fold.get("mono_hf_minus_core_db"),
        fold.get("mono_fold_slope_r2"),
        fold.get("mono_fold_slope_band_count"),
    )
    if not _same_number(fold.get("pahf"), expected):
        raise ValueError("PAHF does not match its stored inputs")
    _validate_pahf_v2(fold)


def format_plan(total: int, counts: dict) -> str:
    return (
        f"Corpus: {total} files\n"
        "\n"
        f"complete / skipped {counts.get('SKIP', 0):7d}\n"
        f"new analysis       {counts.get('NEW', 0):7d}\n"
        f"backfill required  {counts.get('BACKFILL', 0):7d}\n"
        f"repair             {counts.get('REPAIR', 0):7d}\n"
        f"failed             {counts.get('FAIL', 0):7d}\n"
    )


def format_result(counts: dict) -> str:
    failed = counts.get("FAIL", 0)
    return (
        f"already complete: {counts.get('SKIP', 0)}\n"
        f"newly processed: {counts.get('NEW', 0)}\n"
        f"backfilled: {counts.get('BACKFILL', 0)}\n"
        f"repaired: {counts.get('REPAIR', 0)}\n"
        f"failed: {failed}\n"
        f"still incomplete: {failed}\n"
    )


def count_actions(actions: list[str]) -> dict:
    counts = {name: 0 for name in _ACTIONS}
    for action in actions:
        if action in counts:
            counts[action] += 1
    return counts


def _from_components(report: dict, components: dict, versions: dict, *, lufs: bool) -> Decision:
    spectral_missing = components["spectral"] != "complete" or components["dynamics"] != "complete"
    fold_bad = components["mono_fold"] in {"missing", "incompatible"}
    pahf_bad = components["pahf"] in {"missing", "incompatible"}
    loudness_bad = lufs and components["loudness"] in {"missing", "incompatible"}
    if components["mono_fold"] == "incompatible" or components["pahf"] == "incompatible":
        return Decision(
            "BACKFILL",
            "spectral",
            "stored metric version cannot be combined with the current formula",
            components,
            versions,
        )
    if spectral_missing or (fold_bad and not _bands_support_fold(report)) or (
        pahf_bad and not _inputs_present(report.get("mono_fold")) and not _bands_support_fold(report)
    ):
        return Decision(
            "BACKFILL",
            "spectral",
            "stored measurements cannot produce the missing fields",
            components,
            versions,
        )
    if fold_bad or pahf_bad:
        mode = "derive+loudness" if loudness_bad else "derive"
        return Decision(
            "BACKFILL",
            mode,
            "PAHF can be derived from stored measurements",
            components,
            versions,
        )
    if loudness_bad:
        return Decision("BACKFILL", "loudness", "loudness is absent", components, versions)
    if _research_pending(report):
        return Decision(
            "BACKFILL",
            "enrich",
            "broad fold descriptors can be derived from the stored record",
            components,
            versions,
        )
    return Decision("SKIP", "none", "record is complete", components, versions)


def classify_pahf_v2(fold: dict | None) -> str:
    """How much of version 2 a stored record can support without new audio.

    ``DERIVE`` means the static score can be filled from ``mono_hf_delta_db`` and
    version-1 PAHF. ``SOURCE_REQUIRED`` means the temporal HF-delta distribution
    is absent, so D, T, and the full score are not invented. ``COMPLETE`` means
    that distribution, or an explicit static fallback from a finished analysis,
    is already stored and matches the formula. An older version-1 record stays
    valid either way. This classification does not by itself reopen the corpus.
    """
    if not isinstance(fold, dict):
        return "SOURCE_REQUIRED"
    if _pahf_v2_complete(fold):
        return "COMPLETE"
    if "mono_hf_delta_db" in fold and "pahf" in fold and "pahf_v2_static" not in fold:
        return "DERIVE"
    return "SOURCE_REQUIRED"


def derive_pahf_v2(report: dict) -> dict:
    """Fill version 2 from stored HF delta and version-1 PAHF. Does not read audio.

    A stored HF-delta p10 is used when the record already has one. LRA, crest,
    and the version-1 window statistics are not substitutes for that p10.
    """
    updated = copy.deepcopy(report)
    fold = updated.get("mono_fold")
    if not isinstance(fold, dict) or "mono_hf_delta_db" not in fold or "pahf" not in fold:
        raise ValueError("stored measurements cannot produce PAHF v2")
    preserved = fold.get("pahf")
    refresh_pahf_v2(fold)
    if not _same_number(fold.get("pahf"), preserved):
        raise ValueError("PAHF v2 derivation changed version 1")
    stamp_components(updated)
    return updated


def enrich_research(report: dict) -> dict:
    """Add broad research descriptors from stored bands. Does not read audio or rewrite PAHF."""
    updated = copy.deepcopy(report)
    _apply_research(updated)
    stamp_components(updated)
    return updated


def _apply_research(updated: dict) -> None:
    fold = updated.get("mono_fold")
    if not isinstance(fold, dict):
        return
    rebuilt = mono_fold_report(
        fold.get("bands") or [],
        updated.get("bass_coherence") or [],
        updated.get("hypothesis_bands") or [],
        None,
        updated.get("core_stability") if isinstance(updated.get("core_stability"), list) else None,
    )
    count = fold.get("mono_fold_slope_band_count")
    if count is None:
        count = rebuilt.get("mono_fold_fit_band_count")
    if "mono_fold_fit_band_count" not in fold:
        fold["mono_fold_fit_band_count"] = count
    if "mono_fold_adjusted_r2" not in fold:
        fold["mono_fold_adjusted_r2"] = adjusted_r2(fold.get("mono_fold_slope_r2"), count)
    if "mono_hf_step_db" not in fold:
        if "mono_hf_delta_db" in fold and "mono_presence_delta_db" in fold:
            hf = fold.get("mono_hf_delta_db")
            presence = fold.get("mono_presence_delta_db")
            fold["mono_hf_step_db"] = None if hf is None or presence is None else float(hf) - float(presence)
        else:
            fold["mono_hf_step_db"] = rebuilt.get("mono_hf_step_db")
    for key in (
        "mono_fold_spearman_rho",
        "mono_fold_downward_steps",
        "mono_fold_upward_steps",
        "mono_fold_flat_steps",
        "mono_fold_possible_steps",
        "mono_core_corr",
        "mono_presence_corr",
        "mono_hf_corr",
    ):
        if key not in fold:
            fold[key] = rebuilt.get(key)
    fold.setdefault("flat_step_tolerance_db", rebuilt.get("flat_step_tolerance_db"))
    fold.setdefault("mono_fold_method_version", MONO_FOLD_METHOD_VERSION)
    fold.setdefault("adjusted_r2_definition", _ADJUSTED)
    fold.setdefault("spearman_definition", _SPEARMAN)
    fold.setdefault("downward_step_definition", _STEPS)
    fold.setdefault("hf_step_definition", _HF_STEP)
    refresh_pahf_v2(fold)


def _research_pending(report: dict) -> bool:
    fold = report.get("mono_fold")
    if not isinstance(fold, dict):
        return False
    if "mono_fold_slope_r2" not in fold and "mono_fold_slope_band_count" not in fold and not fold.get("bands"):
        return False
    return any(key not in fold for key in _RESEARCH_KEYS)


def _status_conflict(entry: dict | None, audio, config_hash: str) -> str | None:
    if not entry or entry.get("state") != "ok":
        return None
    if entry.get("configuration_hash") not in (None, config_hash):
        return "configuration hash differs"
    if entry.get("analyzer_version") not in (None, __version__):
        return "analyzer version differs"
    if entry.get("formula_version") not in (None, EXPERIMENTAL_FORMULA_VERSION):
        return "formula version differs"
    if entry.get("schema_version") not in (None, SCHEMA_VERSION):
        return "schema version differs"
    if entry.get("fingerprint_algorithm") not in (None, FINGERPRINT_ALGORITHM) or not entry.get("audio_fingerprint"):
        return "decoded-audio fingerprint is missing"
    try:
        stat = audio.stat()
    except OSError:
        return "source file is missing"
    if entry.get("size") is not None and entry.get("size") != stat.st_size:
        return "source file changed"
    if entry.get("mtime_ns") is not None and str(entry.get("mtime_ns")) != str(stat.st_mtime_ns):
        return "source file changed"
    return None


def _spectral_state(report: dict) -> str:
    bands = report.get("bands")
    if not isinstance(bands, dict) or not isinstance(bands.get("items"), list) or not bands["items"]:
        return "missing"
    if not any(isinstance(item, dict) and item.get("low_hz") is not None for item in bands["items"]):
        return "missing"
    return "complete"


def _dynamics_state(report: dict) -> str:
    analysis = report.get("analysis")
    if not isinstance(analysis, dict):
        return "missing"
    if "crest_factor_db" not in analysis or "sample_peak_dbfs" not in analysis:
        return "missing"
    return "complete"


def _fold_state(fold: dict | None, report: dict) -> str:
    if fold is None:
        return "missing"
    if not _fold_version_ok(fold):
        return "incompatible"
    if all(key in fold for key in _FOLD_KEYS):
        return "complete"
    if _bands_support_fold(report):
        return "missing"
    return "missing"


def _pahf_state(fold: dict | None) -> str:
    if not isinstance(fold, dict) or "pahf" not in fold:
        return "missing"
    version = fold.get("pahf_version")
    if version not in (None, PAHF_VERSION):
        return "incompatible"
    if not _inputs_present(fold):
        return "complete" if fold.get("pahf") is None else "incompatible"
    expected = pahf_value(
        fold.get("mono_hf_minus_core_db"),
        fold.get("mono_fold_slope_r2"),
        fold.get("mono_fold_slope_band_count"),
    )
    if not _same_number(fold.get("pahf"), expected):
        return "missing"
    return "complete"


def _loudness_state(block) -> str:
    if not isinstance(block, dict) or "integrated_lufs" not in block:
        return "missing"
    implementation = block.get("implementation")
    if implementation not in (None, IMPLEMENTATION_ID):
        return "incompatible"
    return "complete"


def _fold_version_ok(fold: dict) -> bool:
    version = fold.get("mono_fold_version")
    return version in (None, MONO_FOLD_VERSION)


def _inputs_present(fold) -> bool:
    if not isinstance(fold, dict):
        return False
    return all(key in fold for key in _PAHF_INPUTS)


def _bands_support_fold(report: dict) -> bool:
    """True when stored bands still carry the linear energies the fold is built from.

    A decibel delta, a percentage, or a band edge is not enough. Those summaries
    cannot be turned back into the energies the regression uses.
    """
    items = (report.get("bands") or {}).get("items") if isinstance(report.get("bands"), dict) else None
    if not isinstance(items, list):
        return False
    usable = 0
    for item in items:
        if isinstance(item, dict) and _band_energy_present(item):
            usable += 1
    return usable >= 3


def _band_energy_present(item: dict) -> bool:
    if item.get("low_hz") is None or item.get("high_hz") is None:
        return False
    if item.get("stereo_energy") is not None and item.get("mono_energy_delta_db") is not None:
        return True
    mid = item.get("spectral_mid_energy")
    side = item.get("spectral_side_energy")
    if mid is None and "spectral_mid_energy" not in item:
        mid = item.get("mid_energy")
        side = item.get("side_energy")
    return mid is not None and side is not None


def _apply_pahf(fold: dict, *, origin: str) -> None:
    fold["pahf"] = pahf_value(
        fold.get("mono_hf_minus_core_db"),
        fold.get("mono_fold_slope_r2"),
        fold.get("mono_fold_slope_band_count"),
    )
    fold["pahf_version"] = PAHF_VERSION
    fold["pahf_definition"] = "max(0, -mono_hf_minus_core_db) * mono_fold_slope_r2"
    fold["pahf_origin"] = origin
    fold["pahf_scope"] = fold.get("pahf_scope") or "programme"
    fold["pahf_integration"] = fold.get("pahf_integration") or "linear_energy"
    fold["mono_fold_version"] = fold.get("mono_fold_version") or MONO_FOLD_VERSION
    refresh_pahf_v2(fold)


def _versions(report: dict) -> dict:
    fold = report.get("mono_fold") if isinstance(report.get("mono_fold"), dict) else {}
    scbi = report.get("scbi") if isinstance(report.get("scbi"), dict) else {}
    loudness = report.get("loudness") if isinstance(report.get("loudness"), dict) else {}
    return {
        "pahf": fold.get("pahf_version") or PAHF_VERSION,
        "pahf_v2": fold.get("pahf_v2_version"),
        "mono_fold": fold.get("mono_fold_version") or MONO_FOLD_VERSION,
        "scbi": scbi.get("version"),
        "loudness": loudness.get("implementation"),
    }


def _validate_pahf_v2(fold: dict) -> None:
    """Check version 2 when the record carries it. An older record may omit it."""
    if "pahf_v2_static" not in fold and "pahf_v2" not in fold and "pahf_v2_version" not in fold:
        return
    if fold.get("pahf_v2_version") not in (None, PAHF_V2_VERSION):
        raise ValueError("PAHF v2 version is not compatible")
    temporal_known = "mono_hf_delta_window_count" in fold or "mono_hf_delta_window_p10_db" in fold
    if fold.get("pahf_v2_origin") == "derived_static" and "mono_hf_delta_window_count" not in fold:
        temporal_known = False
    tail = fold.get("mono_hf_delta_window_p10_db") if temporal_known else None
    expected = pahf_v2_fields(fold.get("mono_hf_delta_db"), fold.get("pahf"), tail, temporal_known=temporal_known)
    for key in (
        "pahf_v2",
        "pahf_v2_static",
        "pahf_v2_absolute_loss_db",
        "pahf_v2_relative_penalty",
        "pahf_v2_dynamic_excess_db",
        "pahf_v2_tail_loss_db",
    ):
        if key in fold and not _same_number(fold.get(key), expected[key]):
            raise ValueError("PAHF v2 does not match its stored inputs")
    if "pahf_v2_origin" in fold and fold.get("pahf_v2_origin") != expected["pahf_v2_origin"]:
        raise ValueError("PAHF v2 origin does not match its stored inputs")


def _pahf_v2_complete(fold: dict) -> bool:
    origin = fold.get("pahf_v2_origin")
    if origin == "temporal":
        if fold.get("mono_hf_delta_window_p10_db") is None:
            return False
    elif origin == "static_fallback":
        if "mono_hf_delta_window_count" not in fold or fold.get("mono_hf_delta_window_p10_db") is not None:
            return False
        if fold.get("pahf_v2_dynamic_excess_db") is not None or fold.get("pahf_v2_tail_loss_db") is not None:
            return False
    else:
        return False
    temporal_known = True
    expected = pahf_v2_fields(
        fold.get("mono_hf_delta_db"),
        fold.get("pahf"),
        fold.get("mono_hf_delta_window_p10_db"),
        temporal_known=temporal_known,
    )
    return all(_same_number(fold.get(key), expected[key]) for key in (
        "pahf_v2",
        "pahf_v2_static",
        "pahf_v2_absolute_loss_db",
        "pahf_v2_relative_penalty",
        "pahf_v2_dynamic_excess_db",
        "pahf_v2_tail_loss_db",
    ))


def _same_number(left, right) -> bool:
    if left is None or right is None:
        return left is None and right is None
    try:
        first = float(left)
        second = float(right)
    except (TypeError, ValueError):
        return False
    scale = max(1.0, abs(second))
    return abs(first - second) <= 1e-9 * scale


def _recording_fingerprint_ok(block: dict) -> bool:
    if not chromaprint_status()["available"]:
        return True
    if block.get("algorithm") != "chromaprint":
        return False
    return bool(block.get("fingerprint")) or bool(block.get("error"))
