"""Run a local copy of the EBU loudness test set.

The official WAV files are not shipped with MScope. Obtain the EBU loudness
test set from the European Broadcasting Union, unpack it, and pass that
directory:

    .venv/bin/python tools/loudness_reference.py /path/to/ebu-loudness-test-set

The script prints integrated loudness and true peak for each file it can open.
It does not compare those numbers with a hidden answer key, and it does not
certify the meter. The synthetic Tech 3341 cases live in tests/test_loudness.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mscope.loudness.analyze import measure_file
from mscope.loudness.profiles import setup_from_names, interpret


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure a local EBU loudness test-set directory.")
    parser.add_argument("directory", type=Path, help="Folder that already contains the official files")
    parser.add_argument("--profile", default="ebu")
    args = parser.parse_args(argv)
    root = args.directory
    if not root.is_dir():
        print("The official test set is not in this repository.", file=sys.stderr)
        print("Download it from the EBU and pass that directory.", file=sys.stderr)
        print(f"  .venv/bin/python tools/loudness_reference.py {root}", file=sys.stderr)
        return 2
    files = sorted(path for path in root.rglob("*") if path.suffix.lower() in {".wav", ".flac"})
    if not files:
        print(f"No WAV or FLAC files under {root}", file=sys.stderr)
        return 3
    setup = setup_from_names(args.profile)
    print("source\tintegrated_lufs\ttrue_peak_dbtp\tstatus")
    for path in files:
        try:
            measurement, _source = measure_file(path)
        except Exception as exc:
            print(f"{path.name}\tERROR\t\t{exc}")
            continue
        viewed = interpret(measurement, setup, context="file")
        integrated = viewed.get("integrated_lufs")
        true_peak = viewed.get("true_peak_dbtp")
        status = (viewed.get("standard_criterion") or {}).get("status")
        print(f"{path.name}\t{integrated}\t{true_peak}\t{status}")
    print("These readings are not a certification. Cases 7 and 8 need the official programme files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
