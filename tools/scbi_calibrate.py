#!/usr/bin/env python3
"""Compare low-frequency diagnostics and both SCBI scores on local files.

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
        {"path": "/audio/Nice to Meet Ya.flac", "label": "Nice to Meet Ya", "class": "ordinary_bass"}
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

from mscope.analysis.file import analyze_file  # noqa: E402
from mscope.models.config import AnalysisConfig  # noqa: E402

SLICES = ("20-40", "40-60", "60-80", "80-120", "120-250")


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
        "scbi_current": "0.2.0",
        "scbi_legacy": "0.1.0",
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
        report = analyze_file(audio, config)
    except Exception as exc:  # a bad file is a calibration error, not a crash
        row["error"] = str(exc)
        return row
    return {**row, **_fields(report)}


def _fields(report: dict) -> dict:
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
    ):
        fields[key] = low.get(key)
    fields["mid_20_80"] = (public.get("sub") or {}).get("mid_percent")
    fields["mid_80_250"] = (public.get("bass") or {}).get("mid_percent")
    fields["mid_fraction_20_60"] = low.get("mid_fraction_20_60")
    fields["mid_fraction_20_120"] = low.get("mid_fraction_20_120")
    fields["lf_correlation"] = low.get("correlation")
    fields["lf_balance"] = low.get("balance")
    fields["scbi_0_1"] = _score(report.get("scbi_legacy"))
    fields["scbi_0_2"] = _score(report.get("scbi"))
    return fields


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
        "scbi_0_1",
        "scbi_0_2",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
