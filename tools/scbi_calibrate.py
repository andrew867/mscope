#!/usr/bin/env python3
"""Compare low-frequency diagnostics and SCBI 0.1, 0.2, and 0.3 on local files.

This is a calibration aid. It is not a ranking and it does not judge a mix.
It does not ship audio. Pass a manifest of paths that exist on this machine.

    python tools/scbi_calibrate.py calibration.json
    python tools/scbi_calibrate.py calibration.json --output scbi-calibration

The manifest looks like this:

    {
      "tracks": [
        {"path": "/audio/Housewife.flac", "label": "Housewife", "class": "positive"},
        {"path": "/audio/Adela.flac", "label": "Adela", "class": "positive"},
        {"path": "/audio/Jealous Type.flac", "label": "Jealous Type", "class": "positive"},
        {"path": "/audio/Flower in a Hurricane.flac", "label": "Flower in a Hurricane", "class": "pulse_bass"},
        {"path": "/audio/Sweet Talkin Woman.flac", "label": "Sweet Talkin' Woman", "class": "ordinary_bass"},
        {"path": "/audio/Nice to Meet Ya.flac", "label": "Nice to Meet Ya", "class": "ordinary_bass"},
        {"path": "/audio/I Knew You Were Trouble.flac", "label": "I Knew You Were Trouble", "class": "moderate_modern"}
      ]
    }

A missing file is an error. The tool does not invent a measurement for it.
Loudness, true peak, and the timeline stay off so the run uses the same band
engine as a file report without a second analysis pass.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mscope.analysis.file import analyze_with_temporal  # noqa: E402
from mscope.analysis.scbi import (  # noqa: E402
    CALIBRATION_WINDOWS_SECONDS,
    PROGRAMME_WINDOWS_SECONDS,
    compute_scbi,
    compute_scbi_v02,
)
from mscope.models.config import AnalysisConfig  # noqa: E402

SLICES = ("20-40", "40-60", "60-80", "80-120", "120-250")
WINDOWS = CALIBRATION_WINDOWS_SECONDS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print LF diagnostics for labeled local audio.")
    parser.add_argument("manifest", type=Path, help="JSON file with a tracks list")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("scbi-calibration"),
        help="Path prefix for the CSV and JSON results",
    )
    args = parser.parse_args(argv)
    try:
        document = json.loads(args.manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"manifest: {exc}", file=sys.stderr)
        return 2
    tracks = document.get("tracks") if isinstance(document, dict) else None
    if not isinstance(tracks, list) or not tracks:
        print("manifest: expected a non-empty tracks list", file=sys.stderr)
        return 2

    config = AnalysisConfig(lufs=False, true_peak=False, include_timeline=False)
    rows = [_measure(item, config) for item in tracks]
    payload = {
        "note": "Calibration diagnostic. Not a ranking and not a judgement of mix quality.",
        "scbi_current": "0.3.2",
        "scbi_frozen": "0.3.1",
        "scbi_legacy": "0.3.0",
        "scbi_historical": ["0.1.0", "0.2.0"],
        "programme_window_replay": "0.3.1",
        "phrase_windows_seconds": list(WINDOWS),
        "programme_windows_seconds": list(PROGRAMME_WINDOWS_SECONDS),
        "separation": _separation(rows),
        "tracks": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.output.with_suffix(".json")
    csv_path = args.output.with_suffix(".csv")
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _write_csv(csv_path, rows)
    print(f"wrote {json_path}")
    print(f"wrote {csv_path}")
    failed = [row for row in rows if row.get("error")]
    for row in failed:
        print(f"{row.get('label')}: {row['error']}", file=sys.stderr)
    return 1 if failed else 0


def _measure(item, config: AnalysisConfig) -> dict:
    if not isinstance(item, dict):
        return {"error": "track entry must be an object"}
    label = item.get("label")
    path = item.get("path")
    row = {"label": label, "class": item.get("class"), "path": path, "error": None}
    if not path:
        row["error"] = "missing path"
        return row
    audio = Path(path)
    if not audio.is_file():
        row["error"] = "file not found"
        return row
    try:
        engine, report = analyze_with_temporal(audio, config)
    except Exception as exc:  # a bad file is a calibration error, not a crash
        row["error"] = str(exc)
        return row
    return {**row, **_fields(report, None if engine.temporal is None else engine.temporal)}


def _fields(report: dict, temporal) -> dict:
    analysis = report.get("analysis") or {}
    low = report.get("low_frequency") or {}
    bands = low.get("bands") or {}
    public = {item.get("name"): item for item in (report.get("bands") or {}).get("items") or []}
    fields = {"fullband_rms": analysis.get("stereo_rms_dbfs")}
    for label in SLICES:
        band = bands.get(label) or {}
        key = label.replace("-", "_")
        fields[f"rms_{key}"] = band.get("stereo_rms_dbfs")
        fields[f"rel_{key}"] = band.get("relative_band_level_db")
    for key in (
        "deep_sub_relative_db",
        "low_bass_relative_db",
        "upper_bass_relative_db",
        "deep_sub_vs_upper_bass_db",
        "deep_sub_share",
        "sub_120_share",
        "deep_sub_density_vs_upper_bass_db",
        "deepest_sub_relative_db",
        "deepest_sub_share",
        "deepest_sub_vs_sub_db",
        "lf_centroid_hz",
    ):
        fields[key] = low.get(key)
    fields["mid_20_80"] = (public.get("sub") or {}).get("mid_percent")
    fields["mid_80_250"] = (public.get("bass") or {}).get("mid_percent")
    fields["mid_fraction_20_60"] = low.get("mid_fraction_20_60")
    fields["mid_fraction_20_120"] = low.get("mid_fraction_20_120")
    fields["lf_correlation"] = low.get("correlation")
    fields["lf_balance"] = low.get("balance")
    detail = (report.get("bands") or {}).get("items") or []
    silent = bool((report.get("analysis") or {}).get("silent"))
    fields["scbi_0_1"] = _score(compute_scbi(detail, fullband_silent=silent))
    fields["scbi_0_2"] = _score(compute_scbi_v02(detail, low, fullband_silent=silent))
    fields["scbi_0_3"] = _score(report.get("scbi_legacy"))
    fields["scbi_0_3_1"] = _score(report.get("scbi_v031"))
    fields["scbi_0_3_2"] = _score(report.get("scbi"))
    current = report.get("scbi") or {}
    for key in (
        "rise_confidence",
        "fall_confidence",
        "positive_evidence_seconds",
        "negative_evidence_seconds",
        "attack_tau_seconds",
        "release_tau_seconds",
        "track_boundary_armed",
        "recent_event_strength",
        "recent_event_strength_p75",
        "recent_event_rate_hz",
        "recent_gap_median_seconds",
        "gap_attack_slowdown",
        "event_strength_boost",
        "attack_tau_base",
        "attack_tau_effective",
    ):
        fields[key] = current.get(key)
    slow = report.get("scbi_programme") or {}
    for key in (
        "qualifying_bass_fraction",
        "strong_bass_fraction",
        "spectral_median",
        "spectral_p90",
        "envelope_median",
        "medium_persistence_median",
    ):
        fields[key] = slow.get(key)
    programme = report.get("scbi_temporal") or {}
    for key in (
        "frame_character_mean",
        "frame_character_p25",
        "frame_character_median",
        "frame_character_p75",
        "frame_character_p90",
        "bass_occupancy",
        "strong_bass_occupancy",
        "median_bass_run_seconds",
        "p75_bass_run_seconds",
        "longest_bass_run_seconds",
        "lf_pulse_contrast_db",
    ):
        fields[key] = programme.get(key)
    windows = {}
    if temporal is not None:
        for seconds in WINDOWS:
            summary = temporal.distribution(seconds)
            rolling = summary.get("rolling") or {}
            windows[str(int(seconds))] = {
                "score": summary.get("score"),
                "mean": rolling.get("mean"),
                "p25": rolling.get("p25"),
                "median": rolling.get("median"),
                "p75": rolling.get("p75"),
                "p90": rolling.get("p90"),
                "p95": rolling.get("p95"),
                "max": rolling.get("max"),
                "percent_above_50": rolling.get("percent_above_50"),
                "percent_above_70": rolling.get("percent_above_70"),
                "percent_above_80": rolling.get("percent_above_80"),
                "percent_above_90": rolling.get("percent_above_90"),
            }
            prefix = f"w{int(seconds)}"
            fields[f"{prefix}_median"] = rolling.get("median")
            fields[f"{prefix}_p90"] = rolling.get("p90")
            fields[f"{prefix}_max"] = rolling.get("max")
            fields[f"{prefix}_above_80"] = rolling.get("percent_above_80")
        for seconds in PROGRAMME_WINDOWS_SECONDS:
            scored = temporal.programme_window(seconds)
            fields[f"s{int(seconds)}"] = scored.get("score")
        fields["grid"] = temporal.grid()
    fields["windows"] = windows
    return fields


def _separation(rows: list[dict]) -> list[dict]:
    """How each release/attack/window orders the labeled classes. Not a mix ranking."""
    buckets: dict[str, list[dict]] = {}
    for row in rows:
        if row.get("error") or not row.get("grid"):
            continue
        bucket = _bucket(row.get("class"))
        if bucket is not None:
            buckets.setdefault(bucket, []).append(row)
    if "positive" not in buckets or "ordinary" not in buckets:
        return []
    combos: dict[tuple, dict[str, list]] = {}
    for bucket, members in buckets.items():
        for member in members:
            for item in member["grid"]:
                key = (item["release"], item.get("attack_tau", item.get("floor")), item["window"])
                combos.setdefault(key, {}).setdefault(bucket, []).append(item.get("score"))
    ranked = []
    for key, groups in combos.items():
        positive = [score for score in groups.get("positive", []) if score is not None]
        ordinary = [score for score in groups.get("ordinary", []) if score is not None]
        if not positive or not ordinary:
            continue
        ranked.append(
            {
                "release": key[0],
                "attack_tau": key[1],
                "window": key[2],
                "positive_mean": sum(positive) / len(positive),
                "ordinary_mean": sum(ordinary) / len(ordinary),
                "gap": sum(positive) / len(positive) - sum(ordinary) / len(ordinary),
                "positive_min": min(positive),
                "ordinary_max": max(ordinary),
            }
        )
    ranked.sort(key=lambda item: item["gap"], reverse=True)
    return ranked[:12]


def _bucket(label) -> str | None:
    text = str(label or "").lower()
    if "border" in text or "pulse" in text or "diagnostic" in text:
        return "borderline"
    if "ordinary" in text or "negative" in text:
        return "ordinary"
    if text == "positive" or text.startswith("positive"):
        return "positive"
    return None


def _score(value) -> float | None:
    if isinstance(value, dict):
        value = value.get("score")
    return value


def _write_csv(path: Path, rows: list[dict]) -> None:
    keys = [
        "label",
        "class",
        "path",
        "error",
        "fullband_rms",
        *(f"rms_{label.replace('-', '_')}" for label in SLICES),
        *(f"rel_{label.replace('-', '_')}" for label in SLICES),
        "deep_sub_relative_db",
        "low_bass_relative_db",
        "upper_bass_relative_db",
        "deep_sub_vs_upper_bass_db",
        "deep_sub_share",
        "sub_120_share",
        "deep_sub_density_vs_upper_bass_db",
        "mid_20_80",
        "mid_80_250",
        "mid_fraction_20_60",
        "mid_fraction_20_120",
        "lf_correlation",
        "lf_balance",
        "deepest_sub_relative_db",
        "deepest_sub_share",
        "deepest_sub_vs_sub_db",
        "lf_centroid_hz",
        "frame_character_mean",
        "frame_character_p25",
        "frame_character_median",
        "frame_character_p75",
        "frame_character_p90",
        "bass_occupancy",
        "strong_bass_occupancy",
        "median_bass_run_seconds",
        "p75_bass_run_seconds",
        "longest_bass_run_seconds",
        "lf_pulse_contrast_db",
        "scbi_0_1",
        "scbi_0_2",
        "scbi_0_3",
        "scbi_0_3_1",
        "scbi_0_3_2",
        "recent_event_strength",
        "recent_event_rate_hz",
        "recent_gap_median_seconds",
        "gap_attack_slowdown",
        "event_strength_boost",
        "attack_tau_base",
        "attack_tau_effective",
        "qualifying_bass_fraction",
        "strong_bass_fraction",
        "envelope_median",
        "bass_event_rate_hz",
        "median_bass_gap_seconds",
        *(f"s{int(seconds)}" for seconds in PROGRAMME_WINDOWS_SECONDS),
        *(
            item
            for seconds in WINDOWS
            for item in (f"w{int(seconds)}_median", f"w{int(seconds)}_p90", f"w{int(seconds)}_max", f"w{int(seconds)}_above_80")
        ),
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
