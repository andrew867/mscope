"""MScope commands.

Each subcommand owns its help text, including copy-pasteable examples.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
from pathlib import Path

from mscope import SCHEMA_VERSION, __version__
from mscope.buildinfo import build_info
from mscope.analysis.batch import (
    DEFAULT_INCLUDE,
    default_report_dir,
    discover_files,
    inspect_batch,
    report_path_for,
    run_batch,
    status_path_for,
)
from mscope.analysis.completeness import count_actions, format_plan, format_result
from mscope.analysis.compare import compare_reports
from mscope.analysis.file import analyze_file
from mscope.analysis.realtime import run_realtime
from mscope.capture.base import CaptureError
from mscope.capture.sounddevice_backend import SoundDeviceCapture, enumerate_devices
from mscope.capture.wasapi_loopback import WasapiLoopbackCapture
from mscope.decode.base import DecodeError
from mscope.decode.ffmpeg_backend import open_audio
from mscope.dsp.chromaprint_stream import chromaprint_status
from mscope.models.config import DEFAULT_BANDS, AnalysisConfig, Thresholds, parse_band_list, parse_cutoffs
from mscope.reports.json_writer import dumps, read_json, write_json
from mscope.reports.schema import REPORT_SCHEMA, SUMMARY_SCHEMA
from mscope.reports.summary import build_summary
from mscope.ui.formatting import plain_report
from mscope.ui.live import file_panel
from mscope.ui.tables import compare_table, device_table


class CommandParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        examples = {
            "mscope file": 'mscope file "song.flac"',
            "mscope batch": 'mscope batch "D:\\Music\\Test Set" --recursive',
            "mscope compare": "mscope compare track-a.json track-b.json",
            "mscope live": "mscope live --device 3",
            "mscope loopback": 'mscope loopback --device "Speakers"',
            "mscope loudness": 'mscope loudness file "song.flac" --profile ebu',
            "mscope loudness file": 'mscope loudness file "song.flac" --profile ebu --json result.json',
            "mscope loudness batch": 'mscope loudness batch "D:\\Music\\Test Set" --profile itu --workers auto',
        }
        print(f"Error: {message}", file=sys.stderr)
        print(f"  {examples.get(self.prog, 'mscope --help')}", file=sys.stderr)
        raise SystemExit(2)


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    _prepare_windows_console()
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        return int(args.func(args))
    except BrokenPipeError:
        try:
            sys.stdout.close()
        except Exception:
            pass
        return 0
    except DecodeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except CaptureError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


def build_parser() -> argparse.ArgumentParser:
    parser = CommandParser(
        prog="mscope",
        description="Stereo translation and Mid/Side analyzer. Analysis never modifies source audio.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  mscope version\n"
            "  mscope devices\n"
            "  mscope file \"song.flac\"\n"
            "  mscope batch \"D:\\Music\\Test Set\" --recursive\n"
            "  mscope compare track-a.json track-b.json\n"
        ),
    )
    parser.add_argument("--version", action="version", version=f"mscope {__version__} (schema {SCHEMA_VERSION})")
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--fft-size", type=int, default=8192, help="FFT length, power of two (default: 8192)")
    shared.add_argument("--hop-size", type=int, default=None, help="FFT hop in samples (default: half the FFT)")
    shared.add_argument("--window", default="hann", help="Analysis window: hann, hamming, blackman, boxcar")
    shared.add_argument(
        "--window-seconds",
        type=float,
        default=1.0,
        dest="timeline_seconds",
        help="Correlation and timeline window. Common values: 0.1, 0.25, 0.5, 1, 3, 10",
    )
    shared.add_argument("--bands", default=None, help="Override detail bands, for example 20-80:sub,80-250:bass")
    shared.add_argument("--bass-cutoffs", default=None, help="LF coherence cutoffs in Hz (default: 120,250,500)")
    shared.add_argument(
        "--threshold",
        action="append",
        default=[],
        help="Override one flag threshold, for example lf-side-percent=5. Repeatable.",
    )
    shared.add_argument("--silence-dbfs", type=float, default=-80.0, help="Silence threshold in dBFS (default: -80)")
    shared.add_argument("--clip-threshold", type=float, default=0.999, help="Absolute sample level counted as a clip")
    shared.add_argument("--true-peak", action="store_true", help="Estimate true peak with 4x resampling")
    shared.add_argument("--no-lufs", action="store_true", help="Skip K-weighted loudness")
    _loudness_arguments(shared, disable_flag="--no-loudness-true-peak")
    shared.add_argument("--no-experimental", action="store_true", help="Skip the experimental mono translation index")
    shared.add_argument(
        "--timeline",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Store the time series in the JSON report. File and batch default to on. Use --no-timeline to skip it.",
    )
    sub = parser.add_subparsers(dest="command", required=True, parser_class=CommandParser)

    version = sub.add_parser("version", help="Print the analyzer and schema versions", formatter_class=argparse.RawDescriptionHelpFormatter, epilog="Examples:\n  mscope version\n  mscope version --json\n")
    version.add_argument("--json", action="store_true", help="Print a JSON object")
    version.set_defaults(func=cmd_version)

    schema = sub.add_parser("schema", help="Print the JSON schema", formatter_class=argparse.RawDescriptionHelpFormatter, epilog="Examples:\n  mscope schema\n  mscope schema --kind summary\n")
    schema.add_argument("--kind", choices=("report", "summary", "all"), default="all")
    schema.set_defaults(func=cmd_schema)

    devices = sub.add_parser("devices", help="List capture and playback devices", formatter_class=argparse.RawDescriptionHelpFormatter, epilog="Examples:\n  mscope devices\n  mscope devices --json\n  mscope devices --plain\n")
    devices.add_argument("--json", action="store_true")
    devices.add_argument("--plain", action="store_true")
    devices.set_defaults(func=cmd_devices)

    live = sub.add_parser("live", parents=[shared], help="Analyze a realtime input", formatter_class=argparse.RawDescriptionHelpFormatter, epilog="Examples:\n  mscope live --device 3\n  mscope live --device 3 --samplerate 48000 --blocksize 1024 --duration 30 --report live.json\n  mscope live --jsonl live.jsonl --plain\n  mscope live --device 3 --log-dir C:\\src\\mscope-live --label \"desk input\"\n")
    _capture_args(live)
    live.set_defaults(func=cmd_live)

    loopback = sub.add_parser("loopback", parents=[shared], help="Analyze Windows WASAPI loopback", formatter_class=argparse.RawDescriptionHelpFormatter, epilog='Examples:\n  mscope loopback\n  mscope loopback --device "Speakers"\n  mscope loopback --default --duration 15 --report loop.json\n  mscope loopback --log-dir C:\\src\\mscope-live --log-interval 1 --label "SXM Classic Vinyl"\n')
    loopback.add_argument("--device", default=None, help="Loopback device name or index")
    loopback.add_argument("--default", action="store_true", help="Use the default output's loopback device")
    _capture_runtime_args(loopback)
    loopback.set_defaults(func=cmd_loopback)

    file_cmd = sub.add_parser("file", parents=[shared], help="Analyze one audio file", formatter_class=argparse.RawDescriptionHelpFormatter, epilog='Examples:\n  mscope file "song.flac"\n  mscope file "song.flac" --timeline --json song.analysis.json\n  mscope file "song.flac" --json - --plain\n  mscope file "song.flac" --dry-run\n')
    file_cmd.add_argument("path", help="Audio file to analyze")
    file_cmd.add_argument("--json", default=None, help="Write the JSON report to this path, or - for stdout")
    file_cmd.add_argument("--plain", action="store_true", help="Key-value summary without the Rich panel")
    file_cmd.add_argument("--pretty", action="store_true", help="Force the Rich panel")
    file_cmd.add_argument("--dry-run", action="store_true", help="Probe the file and print its format without analyzing")
    file_cmd.set_defaults(func=cmd_file)

    batch = sub.add_parser(
        "batch",
        parents=[shared],
        help="Analyze a folder of audio files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            '  mscope batch "T:\\downloads\\complete\\Music\\Audio"\n'
            '  mscope batch "T:\\downloads\\complete\\Music\\Audio" --report-dir "C:\\src\\mscope-data"\n'
            '  mscope batch "D:\\Music\\Test Set" --workers 4 --no-recursive\n'
            "  mscope batch ./music --overwrite\n"
            "  mscope batch ./music --dry-run\n"
            "  mscope batch ./music --backfill-missing --dry-run\n"
        ),
    )
    batch.add_argument("path", help="Folder to scan. mscope.status.json is written here.")
    batch.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True, help="Scan subfolders (default: on)")
    batch.add_argument("--include", default=DEFAULT_INCLUDE, help="Comma-separated globs")
    batch.add_argument("--exclude", default=None, help="Comma-separated globs to skip")
    batch.add_argument("--workers", type=int, default=None, help="Concurrent files (default: up to 4)")
    batch.add_argument(
        "--report-dir",
        default=None,
        help="Where to write reports and mscope-summary.json. Default: <source>\\mscope. Use a local folder when the source is a network drive.",
    )
    batch.add_argument(
        "--resume",
        action="store_true",
        help="Skip complete compatible records, analyze new files, and repair incomplete outputs. This is the default unless --overwrite is set.",
    )
    batch.add_argument(
        "--backfill-missing",
        action="store_true",
        help="Fill measurements the current analyzer can add. Valid measurements stay when their algorithm has not changed. Resume already does this.",
    )
    batch.add_argument("--overwrite", action="store_true", help="Analyze every file again and replace its report")
    batch.add_argument("--summary", default=None, help="Summary JSON path (default: <report-dir>/mscope-summary.json)")
    batch.add_argument("--dry-run", action="store_true", help="Classify each file and write nothing")
    batch.add_argument("--quiet", "-q", action="store_true", help="Hide per-file progress")
    batch.set_defaults(func=cmd_batch)

    loudness = sub.add_parser(
        "loudness",
        help="Measure programme loudness without a spectral analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            '  mscope loudness file "song.flac" --profile ebu\n'
            '  mscope loudness file "song.flac" --profile atsc --json result.json\n'
            '  mscope loudness batch "D:\\Music\\Test Set" --profile itu --workers auto --jsonl loudness.jsonl\n'
        ),
    )
    loudness_sub = loudness.add_subparsers(dest="loudness_command", required=True, parser_class=CommandParser)
    loudness_file = loudness_sub.add_parser(
        "file",
        help="Measure one file",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Examples:\n  mscope loudness file "song.flac" --profile ebu\n  mscope loudness file "song.flac" --json - --profile house --alignment-lufs -16\n',
    )
    loudness_file.add_argument("path")
    _loudness_arguments(loudness_file, disable_flag="--no-true-peak")
    loudness_file.add_argument("--json", default=None, help="Write the JSON record to this path, or - for stdout")
    loudness_file.add_argument("--plain", action="store_true")
    loudness_file.set_defaults(func=cmd_loudness_file)
    loudness_batch = loudness_sub.add_parser(
        "batch",
        help="Measure a folder. Raw measurements are reused when only the profile changes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            '  mscope loudness batch "D:\\Music\\Test Set" --profile itu\n'
            '  mscope loudness batch ./music --profile ebu --workers auto --csv loudness.csv\n'
            "  mscope loudness batch ./music --no-recursive --no-true-peak\n"
        ),
    )
    loudness_batch.add_argument("path")
    _loudness_arguments(loudness_batch, disable_flag="--no-true-peak")
    loudness_batch.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True)
    loudness_batch.add_argument("--include", default=DEFAULT_INCLUDE)
    loudness_batch.add_argument("--exclude", default=None)
    loudness_batch.add_argument("--workers", default="auto", help="auto, or a worker count. auto uses up to 4.")
    loudness_batch.add_argument("--jsonl", default=None, help="Journal path. Default: loudness.status.jsonl in the source folder.")
    loudness_batch.add_argument("--csv", default=None)
    loudness_batch.add_argument("--quiet", "-q", action="store_true")
    loudness_batch.set_defaults(func=cmd_loudness_batch)

    compare = sub.add_parser("compare", help="Compare two JSON reports", formatter_class=argparse.RawDescriptionHelpFormatter, epilog="Examples:\n  mscope compare track-a.json track-b.json\n  mscope compare track-a.json track-b.json --json diff.json\n  mscope compare track-a.json track-b.json --plain\n")
    compare.add_argument("left")
    compare.add_argument("right")
    compare.add_argument("--json", default=None, help="Write the diff JSON to this path, or - for stdout")
    compare.add_argument("--plain", action="store_true")
    compare.set_defaults(func=cmd_compare)
    return parser


def _capture_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", default=None, help="Input index or name. Omit to use the default input.")
    _capture_runtime_args(parser)


def _capture_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--samplerate", type=int, default=None)
    parser.add_argument("--channels", type=int, default=None)
    parser.add_argument("--blocksize", type=int, default=1024)
    parser.add_argument("--latency", default=None, help="Seconds, or low/high where the backend supports it")
    parser.add_argument("--duration", type=float, default=None, help="Stop after this many seconds of audio")
    parser.add_argument("--report", default=None, help="Write the session JSON report")
    parser.add_argument("--jsonl", default=None, help="Append one timeline JSON object per window")
    parser.add_argument("--log-dir", default=None, help="Write a live session folder with metrics.jsonl. Off unless set.")
    parser.add_argument("--log-interval", type=float, default=None, help="Seconds per telemetry record when --log-dir is set (default: 1)")
    parser.add_argument("--label", default=None, help="Free-form name stored in the live session, for example \"SXM Classic Vinyl\"")
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--pretty", action="store_true")
    parser.add_argument("--refresh", type=float, default=8.0, help="Visual updates per second, clamped to 4-10")
    parser.add_argument("--debug", action="store_true", help="Add one live row for event strength, gap slowdown, and attack time")


def cmd_version(args: argparse.Namespace) -> int:
    chromaprint = chromaprint_status()
    payload = {"name": "mscope", "version": __version__, "schema_version": SCHEMA_VERSION, "build": build_info()}
    library_version = chromaprint.get("library_version") if chromaprint.get("available") else None
    if library_version:
        payload["chromaprint"] = library_version
    if args.json:
        sys.stdout.write(dumps(payload))
    else:
        print(f"mscope {__version__}")
        print(f"schema {SCHEMA_VERSION}")
        print(_build_line(payload["build"]))
        if library_version:
            print(f"chromaprint {library_version}")
    return 0


def _build_line(build: dict) -> str:
    commit = build.get("git_commit") or "unknown"
    if build.get("dirty") is True:
        return f"build {commit} dirty"
    return f"build {commit}"


def cmd_schema(args: argparse.Namespace) -> int:
    if args.kind == "report":
        payload = REPORT_SCHEMA
    elif args.kind == "summary":
        payload = SUMMARY_SCHEMA
    else:
        payload = {"schema_version": SCHEMA_VERSION, "report": REPORT_SCHEMA, "summary": SUMMARY_SCHEMA}
    sys.stdout.write(dumps(payload))
    return 0


def cmd_devices(args: argparse.Namespace) -> int:
    payload = enumerate_devices()
    if args.json:
        sys.stdout.write(dumps(payload))
        return 0 if payload.get("error") is None else 1
    if payload.get("error"):
        print(f"Error: {payload['error']}", file=sys.stderr)
        print("  mscope devices", file=sys.stderr)
        return 1
    print(f"default_input: {payload['default_input']}")
    print(f"default_output: {payload['default_output']}")
    print(f"default_wasapi_loopback: {payload['default_wasapi_loopback']}")
    if args.plain or not sys.stdout.isatty():
        for device in payload["devices"]:
            rates = ",".join(str(rate) for rate in device["sample_rates"]) or str(device["default_sample_rate"])
            loop = device["loopback"]
            loop_text = "yes" if loop is True else "no" if loop is False else "unknown"
            print(
                f"{device['index']}\t{device['host_api']}\t{device['name']}\t"
                f"in={device['input_channels']}\tout={device['output_channels']}\t"
                f"rates={rates}\tloopback={loop_text}"
            )
        return 0
    from rich.console import Console

    console = Console()
    console.print(device_table(payload))
    if not payload["devices"]:
        console.print("No audio devices found.")
    return 0


def cmd_live(args: argparse.Namespace) -> int:
    _require_positive("--blocksize", args.blocksize)
    latency = _latency(args.latency)
    capture = SoundDeviceCapture(
        device=args.device,
        sample_rate=args.samplerate,
        channels=args.channels,
        blocksize=args.blocksize,
        latency=latency,
    )
    log_options, error = _logging_options(args)
    if error:
        return error
    run_realtime(
        capture,
        _config(args, timeline=_timeline_enabled(args, default=bool(args.jsonl))),
        duration=args.duration,
        jsonl_path=args.jsonl,
        report_path=args.report,
        plain=args.plain,
        pretty=args.pretty,
        refresh_hz=args.refresh,
        debug=bool(args.debug),
        loudness_setup=_loudness_setup(args),
        measure_loudness_true_peak=_measure_loudness_true_peak(args),
        **log_options,
    )
    return 0


def cmd_loopback(args: argparse.Namespace) -> int:
    if args.default and args.device:
        print("Error: use either --device or --default.", file=sys.stderr)
        print('  mscope loopback --device "Speakers"', file=sys.stderr)
        return 2
    _require_positive("--blocksize", args.blocksize)
    capture = WasapiLoopbackCapture(
        device=args.device,
        use_default=args.default or args.device is None,
        sample_rate=args.samplerate,
        blocksize=args.blocksize,
        channels=args.channels,
    )
    log_options, error = _logging_options(args)
    if error:
        return error
    run_realtime(
        capture,
        _config(args, timeline=_timeline_enabled(args, default=bool(args.jsonl))),
        duration=args.duration,
        jsonl_path=args.jsonl,
        report_path=args.report,
        plain=args.plain,
        pretty=args.pretty,
        refresh_hz=args.refresh,
        debug=bool(args.debug),
        loudness_setup=_loudness_setup(args),
        measure_loudness_true_peak=_measure_loudness_true_peak(args),
        **log_options,
    )
    return 0


def cmd_file(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if not path.is_file():
        print(f"Error: File not found: {path}", file=sys.stderr)
        print('  mscope file "song.flac"', file=sys.stderr)
        return 2
    if args.dry_run:
        reader = open_audio(path)
        try:
            info = reader.info.to_dict()
        finally:
            reader.close()
        print("dry_run: true")
        for key in ("path", "decoder", "sample_rate", "channels", "frames", "duration_seconds", "subtype", "bit_depth", "sha256"):
            print(f"{key}: {info.get(key)}")
        return 0
    report = analyze_file(
        path,
        _config(args, timeline=_timeline_enabled(args, default=True)),
        loudness_setup=_loudness_setup(args),
        measure_loudness_true_peak=_measure_loudness_true_peak(args),
    )
    if args.json == "-":
        sys.stdout.write(dumps(report))
        sys.stderr.write(plain_report(report))
        return 0
    if args.json:
        write_json(args.json, report)
        report["report_path"] = str(args.json)
    _emit_report(report, args.plain, args.pretty)
    if report.get("report_path"):
        print(f"report: {report['report_path']}")
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    root = Path(args.path)
    if not root.is_dir():
        print(f"Error: Folder not found: {root}", file=sys.stderr)
        print('  mscope batch "D:\\Music\\Test Set"', file=sys.stderr)
        return 2
    root = root.resolve()
    if args.workers is not None and args.workers < 1:
        print("Error: --workers must be at least 1.", file=sys.stderr)
        print('  mscope batch "D:\\Music\\Test Set" --workers 4', file=sys.stderr)
        return 2
    workers = args.workers or min(4, os.cpu_count() or 1)
    config = _config(args, timeline=_timeline_enabled(args, default=True))
    report_dir = Path(args.report_dir) if args.report_dir else default_report_dir(root)
    status_path = status_path_for(root)
    files = discover_files(root, bool(args.recursive), args.include, args.exclude)
    if not files:
        print("Error: no audio files matched.", file=sys.stderr)
        print(f'  mscope batch "{root}" --include "{args.include}"', file=sys.stderr)
        return 3
    summary_path = Path(args.summary) if args.summary else report_dir / "mscope-summary.json"
    if args.dry_run:
        print("dry_run: true")
        print(f"files: {len(files)}")
        print(f"report_dir: {report_dir}")
        print(f"status: {status_path}")
        print(f"summary: {summary_path}")
        inspection = inspect_batch(
            root,
            config,
            files,
            report_dir,
            resume=not args.overwrite,
            overwrite=bool(args.overwrite),
        )
        print(format_plan(len(files), count_actions([item.action for _relative, item in inspection])))
        for relative, decision in inspection:
            print(f"{decision.action} {relative}")
            print(f"file: {root / relative}")
            print(f"report: {report_path_for(root, root / relative, report_dir)}")
        return 0
    if not args.quiet:
        print(f"files: {len(files)}", file=sys.stderr)
        print(f"report_dir: {report_dir}", file=sys.stderr)
        print(f"status: {status_path}", file=sys.stderr)

    def on_result(result: dict, done: int, total: int) -> None:
        if args.quiet:
            return
        action = result.get("action") or ("SKIP" if result.get("skipped") else "NEW")
        if result.get("ok"):
            print(
                f"[{done}/{total}] {action} {result.get('relative_path')} mid={result.get('mid_percent')}",
                file=sys.stderr,
            )
        else:
            print(
                f"[{done}/{total}] FAIL {result.get('relative_path')}: {result.get('error')}",
                file=sys.stderr,
            )

    batch = run_batch(
        root,
        config,
        recursive=bool(args.recursive),
        include=args.include,
        exclude=args.exclude,
        workers=workers,
        report_dir=report_dir,
        summary_path=summary_path,
        resume=not args.overwrite,
        overwrite=args.overwrite,
        backfill_missing=True,
        on_result=on_result,
        loudness_setup=_loudness_setup(args),
        measure_loudness_true_peak=_measure_loudness_true_peak(args),
    )
    summary = build_summary(batch, config)
    write_json(summary_path, summary)
    counts = summary["counts"]
    print(f"physical_files: {counts['physical_files']}")
    print(f"total_files: {counts['total_files']}")
    print(f"successfully_read: {counts['successfully_read']}")
    print(f"successful_files: {counts['successful_files']}")
    print(f"unique_audio: {counts['unique_audio']}")
    print(f"exact_unique_audio: {counts['exact_unique_audio']}")
    print(f"exact_duplicates: {counts['exact_duplicates']}")
    print(f"recording_groups: {counts['recording_groups']}")
    print(f"alternate_encodes: {counts['alternate_encodes']}")
    print(f"master_variants: {counts['master_variants']}")
    print(f"failed_files: {counts['failed_files']}")
    print(f"total_duration_seconds: {counts['total_duration_seconds']:.3f}")
    print(f"unique_duration_seconds: {counts['unique_duration_seconds']:.3f}")
    print(f"status: {batch['status_path']}")
    print(f"report_dir: {batch['report_dir']}")
    print(f"summary: {summary_path}")
    print(format_result(batch.get("actions") or {}))
    if batch.get("interrupted"):
        print("state: interrupted")
        print("resume: run the same command again. Finished tracks are skipped.")
        return 130
    return 1 if counts["failed_files"] else 0


def cmd_compare(args: argparse.Namespace) -> int:
    left_path = Path(args.left)
    right_path = Path(args.right)
    for path in (left_path, right_path):
        if not path.is_file():
            print(f"Error: Report not found: {path}", file=sys.stderr)
            print("  mscope compare track-a.json track-b.json", file=sys.stderr)
            return 2
    diff = compare_reports(read_json(left_path), read_json(right_path))
    if args.json == "-":
        sys.stdout.write(dumps(diff))
        return 0
    if args.json:
        write_json(args.json, diff)
    if args.plain or not sys.stdout.isatty():
        print(f"a: {diff['a']['path']}")
        print(f"b: {diff['b']['path']}")
        for row in diff["rows"]:
            if row["a"] is None and row["b"] is None:
                continue
            delta = "null" if row["delta"] is None else f"{row['delta']:+.6f}"
            print(f"{row['metric']}\t{row['a']}\t{row['b']}\t{delta}")
    else:
        from rich.console import Console

        Console().print(compare_table(diff))
        print("EXPERIMENTAL index deltas are not a standardized audio metric.")
    if args.json and args.json != "-":
        print(f"report: {args.json}")
    return 0


def _loudness_arguments(parser: argparse.ArgumentParser, *, disable_flag: str) -> None:
    parser.add_argument(
        "--loudness-profile",
        "--profile",
        dest="loudness_profile",
        default="itu",
        help="itu, ebu, atsc, atsc-streaming, nab, calm, or house. Default itu has no compliance target.",
    )
    parser.add_argument("--alignment-lufs", type=float, default=None, help="Alignment level. This does not rename the profile.")
    parser.add_argument("--meter-reference-lufs", type=float, default=None, help="Level that reads 0 LU. Independent of the alignment.")
    parser.add_argument("--display-range", default=None, help="ebu+9, ebu+18, or custom")
    parser.add_argument("--display-below", type=float, default=None, help="LU below the meter reference when the range is custom")
    parser.add_argument("--display-above", type=float, default=None, help="LU above the meter reference when the range is custom")
    parser.add_argument("--house-name", default=None)
    parser.add_argument("--true-peak-limit", dest="true_peak_limit_dbtp", type=float, default=None)
    parser.add_argument("--alignment-tolerance", dest="alignment_tolerance_lu", type=float, default=None)
    parser.add_argument(disable_flag, action="store_true", help="Skip the BS.1770 true-peak measurement")


def _loudness_setup(args: argparse.Namespace):
    from mscope.loudness.profiles import setup_from_names

    return setup_from_names(
        getattr(args, "loudness_profile", None) or "itu",
        alignment_lufs=getattr(args, "alignment_lufs", None),
        meter_reference_lufs=getattr(args, "meter_reference_lufs", None),
        display=getattr(args, "display_range", None),
        display_below=getattr(args, "display_below", None),
        display_above=getattr(args, "display_above", None),
        true_peak_limit_dbtp=getattr(args, "true_peak_limit_dbtp", None),
        alignment_tolerance_lu=getattr(args, "alignment_tolerance_lu", None),
        house_name=getattr(args, "house_name", None),
    )


def _measure_loudness_true_peak(args: argparse.Namespace) -> bool:
    if getattr(args, "no_loudness_true_peak", False) or getattr(args, "no_true_peak", False):
        return False
    return True


def _worker_count(value: str) -> int:
    if str(value).strip().lower() == "auto":
        return max(1, min(4, os.cpu_count() or 1))
    count = int(value)
    if count < 1:
        raise ValueError("--workers must be at least 1. mscope loudness batch ./music --workers auto")
    return count


def cmd_loudness_file(args: argparse.Namespace) -> int:
    from mscope.loudness.analyze import analyze_loudness_path, format_loudness

    path = Path(args.path)
    if not path.is_file():
        print(f"Error: File not found: {path}", file=sys.stderr)
        print('  mscope loudness file "song.flac" --profile ebu', file=sys.stderr)
        return 2
    record = analyze_loudness_path(path, _loudness_setup(args), measure_true_peak=_measure_loudness_true_peak(args))
    text = format_loudness(record)
    if args.json == "-":
        sys.stdout.write(dumps(record))
        sys.stderr.write(text)
    else:
        if args.json:
            write_json(args.json, record)
        sys.stdout.write(text)
        if args.json:
            print(f"report: {args.json}")
    return 0 if record.get("ok") else 1


def cmd_loudness_batch(args: argparse.Namespace) -> int:
    from mscope.loudness.analyze import run_loudness_batch

    root = Path(args.path)
    if not root.is_dir():
        print(f"Error: Folder not found: {root}", file=sys.stderr)
        print('  mscope loudness batch "D:\\Music\\Test Set" --profile itu', file=sys.stderr)
        return 2
    try:
        workers = _worker_count(args.workers)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    def on_result(record: dict, done: int, total: int) -> None:
        if args.quiet:
            return
        name = record.get("relative_path") or record.get("source_path")
        if record.get("ok"):
            skipped = " reused" if record.get("skipped") else ""
            print(f"[{done}/{total}] ok {name} I={record.get('integrated_lufs')}{skipped}", file=sys.stderr)
        else:
            print(f"[{done}/{total}] FAIL {name}: {record.get('error')}", file=sys.stderr)

    result = run_loudness_batch(
        root,
        _loudness_setup(args),
        recursive=bool(args.recursive),
        include=args.include,
        exclude=args.exclude,
        workers=workers,
        measure_true_peak=_measure_loudness_true_peak(args),
        jsonl_path=Path(args.jsonl) if args.jsonl else None,
        csv_path=Path(args.csv) if args.csv else None,
        on_result=on_result,
    )
    summary = result["summary"]
    print(f"files: {summary['files']}")
    print(f"ok: {summary['ok']}")
    print(f"failed: {summary['failed']}")
    print(f"reused: {summary['skipped']}")
    print(f"journal: {result['journal']}")
    if result.get("csv"):
        print(f"csv: {result['csv']}")
    print(f"implementation: {summary['implementation']}")
    return 1 if summary["failed"] else 0


def _timeline_enabled(args: argparse.Namespace, default: bool) -> bool:
    if args.timeline is None:
        return default
    return bool(args.timeline)


def _config(args: argparse.Namespace, timeline: bool) -> AnalysisConfig:
    thresholds = Thresholds()
    for item in args.threshold:
        if "=" not in item:
            raise ValueError(f"Threshold '{item}' must look like lf-side-percent=5")
        name, raw = item.split("=", 1)
        thresholds = thresholds.replace_named(name, float(raw))
    return AnalysisConfig(
        bands=parse_band_list(args.bands) if args.bands else DEFAULT_BANDS,
        bass_cutoffs_hz=parse_cutoffs(args.bass_cutoffs) if args.bass_cutoffs else (120.0, 250.0, 500.0),
        fft_size=args.fft_size,
        hop_size=args.hop_size,
        window=args.window,
        timeline_seconds=args.timeline_seconds,
        include_timeline=timeline,
        silence_dbfs=args.silence_dbfs,
        clip_threshold=args.clip_threshold,
        true_peak=bool(args.true_peak),
        lufs=not args.no_lufs,
        experimental_index=not args.no_experimental,
        thresholds=thresholds,
    )


def _latency(value: str | None):
    if value is None:
        return None
    if value.lower() in {"low", "high"}:
        return value.lower()
    return float(value)


def _logging_options(args: argparse.Namespace) -> tuple[dict, int]:
    log_dir = getattr(args, "log_dir", None)
    interval = getattr(args, "log_interval", None)
    label = getattr(args, "label", None)
    if not log_dir:
        if interval is not None or label:
            print("Error: --log-dir is required with --log-interval or --label.", file=sys.stderr)
            print('  mscope loopback --log-dir C:\\src\\mscope-live --label "SXM Classic Vinyl"', file=sys.stderr)
            return {}, 2
        return {}, 0
    if interval is None:
        interval = 1.0
    if interval <= 0:
        print("Error: --log-interval must be positive.", file=sys.stderr)
        print("  mscope loopback --log-dir C:\\src\\mscope-live --log-interval 1", file=sys.stderr)
        return {}, 2
    return {"log_dir": log_dir, "log_interval": interval, "label": label}, 0


def _require_positive(flag: str, value: int) -> None:
    if value < 1:
        raise ValueError(f"{flag} must be a positive integer. mscope live --device 3 --blocksize 1024")


def _prepare_windows_console() -> None:
    """PowerShell and conhost default to a legacy code page and no ANSI.

    The dashboard prints UTF-8 and Rich color. Enable virtual-terminal
    processing and decode the console as UTF-8 before the first write.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        enable_vt = 0x0004
        for std_handle in (-11, -12):
            handle = kernel32.GetStdHandle(std_handle)
            mode = ctypes.c_uint()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | enable_vt)
    except Exception:
        pass
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


def _emit_report(report: dict, plain: bool, pretty: bool) -> None:
    use_rich = pretty or (not plain and sys.stdout.isatty())
    if use_rich:
        from rich.console import Console

        Console().print(file_panel(report))
    text = plain_report(report)
    sys.stdout.write(text)


if __name__ == "__main__":
    raise SystemExit(main())
