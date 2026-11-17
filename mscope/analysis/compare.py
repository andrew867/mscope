"""Difference table for two analysis reports."""

from __future__ import annotations


def compare_reports(left: dict, right: dict) -> dict:
    rows: list[dict] = []

    def add(metric: str, first, second) -> None:
        delta = None
        if _numeric(first) and _numeric(second):
            delta = float(second) - float(first)
        rows.append({"metric": metric, "a": first, "b": second, "delta": delta})

    for key in (
        "mid_percent",
        "side_percent",
        "side_mid_db",
        "correlation",
        "mono_retention_percent",
        "balance_db",
        "crest_factor_db",
        "stereo_rms_dbfs",
        "sample_peak_dbfs",
        "silence_percent",
    ):
        add(key, left.get("analysis", {}).get(key), right.get("analysis", {}).get(key))
    add("clip_count", left.get("analysis", {}).get("clip_count"), right.get("analysis", {}).get("clip_count"))
    for label, collection in (
        ("band", "bands"),
        ("core", "core_stability"),
    ):
        _paired_bands(rows, left, right, collection, label, add)
    for side, collection in (("a", left), ("b", right)):
        del side
    _paired_named(rows, left.get("bass_coherence") or [], right.get("bass_coherence") or [], "bass", add)
    _paired_named(rows, left.get("hypothesis_bands") or [], right.get("hypothesis_bands") or [], "hypothesis", add)
    add(
        "negative_correlation_window_percent",
        (left.get("phase") or {}).get("negative_correlation_window_percent"),
        (right.get("phase") or {}).get("negative_correlation_window_percent"),
    )
    add(
        "minimum_short_window_correlation",
        (left.get("phase") or {}).get("minimum_short_window_correlation"),
        (right.get("phase") or {}).get("minimum_short_window_correlation"),
    )
    add(
        "integrated_lufs",
        ((left.get("dynamics") or {}).get("lufs") or {}).get("integrated_lufs"),
        ((right.get("dynamics") or {}).get("lufs") or {}).get("integrated_lufs"),
    )
    add(
        "experimental_mono_translation_index",
        (left.get("experimental_mono_translation_index") or {}).get("value"),
        (right.get("experimental_mono_translation_index") or {}).get("value"),
    )
    return {
        "schema_version": "1.0",
        "kind": "compare",
        "notice": "EXPERIMENTAL index deltas are not a standardized audio metric.",
        "a": {
            "path": (left.get("source") or {}).get("path"),
            "sha256": (left.get("source") or {}).get("sha256"),
            "configuration_hash": left.get("configuration_hash"),
        },
        "b": {
            "path": (right.get("source") or {}).get("path"),
            "sha256": (right.get("source") or {}).get("sha256"),
            "configuration_hash": right.get("configuration_hash"),
        },
        "rows": rows,
    }


def _paired_bands(rows, left, right, key, label, add) -> None:
    if key == "bands":
        left_items = ((left.get("bands") or {}).get("items")) or []
        right_items = ((right.get("bands") or {}).get("items")) or []
    else:
        left_items = left.get(key) or []
        right_items = right.get(key) or []
    _paired_named(rows, left_items, right_items, label, add)


def _paired_named(rows, left_items, right_items, label, add) -> None:
    right_by_name = {item.get("name"): item for item in right_items}
    seen = set()
    for item in left_items:
        name = item.get("name")
        seen.add(name)
        other = right_by_name.get(name) or {}
        add(f"{label}.{name}.mid_percent", item.get("mid_percent"), other.get("mid_percent"))
        add(f"{label}.{name}.mono_retention_percent", item.get("mono_retention_percent"), other.get("mono_retention_percent"))
        add(f"{label}.{name}.correlation", item.get("correlation"), other.get("correlation"))
    for item in right_items:
        name = item.get("name")
        if name in seen:
            continue
        add(f"{label}.{name}.mid_percent", None, item.get("mid_percent"))
        add(f"{label}.{name}.mono_retention_percent", None, item.get("mono_retention_percent"))
        add(f"{label}.{name}.correlation", None, item.get("correlation"))


def _numeric(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
