"""Full-screen-style Rich dashboard. Rendering never touches the audio callback."""

from __future__ import annotations

import shutil

from rich.console import Console, Group, RenderableType
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from mscope.ui.formatting import bar, clock, plain_number
from mscope.ui.tables import band_table


def display_from_report(report: dict, *, header: str, elapsed: float | None = None, status: str = "FILE") -> dict:
    analysis = report["analysis"]
    source = report["source"]
    return {
        "header": header,
        "elapsed": source.get("duration_seconds") if elapsed is None else elapsed,
        "status": status,
        "mid_percent": analysis.get("mid_percent"),
        "side_percent": analysis.get("side_percent"),
        "side_mid_db": analysis.get("side_mid_db"),
        "correlation": analysis.get("correlation"),
        "correlation_instant": analysis.get("correlation"),
        "correlation_rolling": analysis.get("correlation"),
        "bands": (report.get("bands") or {}).get("items") or [],
        "left_rms_dbfs": analysis.get("left_rms_dbfs"),
        "right_rms_dbfs": analysis.get("right_rms_dbfs"),
        "mid_rms_dbfs": analysis.get("mid_rms_dbfs"),
        "side_rms_dbfs": analysis.get("side_rms_dbfs"),
        "stereo_rms_dbfs": analysis.get("stereo_rms_dbfs"),
        "stereo_peak_dbfs": analysis.get("stereo_peak_dbfs"),
        "mono_energy_delta_db": analysis.get("mono_energy_delta_db"),
        "sample_peak_dbfs": analysis.get("sample_peak_dbfs"),
        "crest_factor_db": analysis.get("crest_factor_db"),
        "clip_count": analysis.get("clip_count"),
        "flags": report.get("flags") or [],
        "experimental": report.get("experimental_mono_translation_index"),
        "overruns": source.get("overruns") or 0,
    }


def render_dashboard(state: dict, *, width: int | None = None) -> RenderableType:
    header = Text.assemble(
        (state.get("header") or "MSCOPE", "bold"),
        "\n",
        f"elapsed  {clock(state.get('elapsed'))}",
        "                         ",
        (f"status  {state.get('status') or 'LIVE'}", "bold"),
    )
    body = Table.grid(expand=True, padding=(0, 1))
    body.add_column(ratio=1)
    body.add_row(_meter("MID", state.get("mid_percent"), "green"))
    body.add_row(_meter("SIDE", state.get("side_percent"), "cyan"))
    sm = state.get("side_mid_db")
    if sm is None and state.get("side_percent") == 0 and state.get("mid_percent") is not None:
        sm_text = "−∞"
    elif sm is None and state.get("mid_percent") == 0 and state.get("side_percent") is not None:
        sm_text = "+∞"
    elif sm is None:
        sm_text = "—"
    else:
        sm_text = f"{sm:+.1f} dB"
    body.add_row(Text.assemble(("S/M", "bold"), "  ", sm_text))
    instant = state.get("correlation_instant")
    rolling = state.get("correlation_rolling", state.get("correlation"))
    corr_line = Text.assemble(
        ("CORR", "bold"),
        "  ",
        "—" if instant is None else f"{instant:+.2f}",
        "   roll ",
        "—" if rolling is None else f"{rolling:+.2f}",
        "  ",
        bar(None if rolling is None else (rolling + 1.0) * 50.0, 28),
    )
    body.add_row(corr_line)
    columns = width if width is not None else shutil.get_terminal_size(fallback=(120, 24)).columns
    bands = band_table(state.get("bands") or [], width=columns)
    levels = Text(
        "L {l} dBFS   R {r}   M {m}   S {s}\nPEAK {p}   CREST {c}   CLIPS {clips}".format(
            l=plain_number(state.get("left_rms_dbfs"), 1),
            r=plain_number(state.get("right_rms_dbfs"), 1),
            m=plain_number(state.get("mid_rms_dbfs"), 1),
            s=plain_number(state.get("side_rms_dbfs"), 1),
            p=plain_number(state.get("sample_peak_dbfs"), 1),
            c="—" if state.get("crest_factor_db") is None else f"{state['crest_factor_db']:.1f} dB",
            clips=state.get("clip_count") if state.get("clip_count") is not None else "—",
        )
    )
    notes = _notes(state.get("flags") or [])
    experimental = _experimental(state.get("experimental"))
    notes_lines = [
        "Mono retention is the Mid energy fraction of a conventional mono fold, not perceived loudness.",
        "Band RMS and peak are absolute stereo level. Mid % alone does not say how much energy is there.",
    ]
    if state.get("overruns"):
        notes_lines.append(f"buffer overruns {state['overruns']}")
    if state.get("logging"):
        notes_lines.append(f"telemetry records dropped {int(state.get('telemetry_dropped') or 0)}")
        notes_lines.append(f"telemetry write errors {int(state.get('telemetry_errors') or 0)}")
    footer = Text("\n".join(notes_lines))
    parts = [header, body, bands, levels, notes, footer]
    if experimental is not None:
        parts.append(experimental)
    return Panel(Group(*parts), title="MSCOPE", border_style="white")


def render_text(state: dict, width: int = 100) -> str:
    console = Console(width=width, force_terminal=True, color_system=None, record=True)
    console.print(render_dashboard(state, width=width))
    return console.export_text()


def _meter(label: str, percent: float | None, style: str) -> Text:
    shown = "—" if percent is None else f"{percent:5.1f}%"
    return Text.assemble((f"{label:<4}", "bold"), " ", (bar(percent), style), "  ", shown)


def _notes(flags: list[dict]) -> Text:
    if not flags:
        return Text("no flags")
    text = Text()
    for flag in flags:
        severity = flag.get("severity")
        mark = "!" if severity in {"warning", "notice"} else "✓"
        style = "yellow" if severity == "warning" else "white"
        text.append(f"{mark} {flag.get('message')}\n", style=style)
    return text


def _experimental(index: dict | None) -> Text | None:
    if not index:
        return None
    value = index.get("value")
    shown = "—" if value is None else f"{value:.1f}"
    return Text(
        f"EXPERIMENTAL mono translation index {shown}  ·  NOT A STANDARDIZED AUDIO METRIC  ·  formula {index.get('formula_version')}",
        style="yellow",
    )


def file_panel(report: dict) -> RenderableType:
    from mscope.decode.metadata import display_name

    source = report["source"]
    rate = source.get("sample_rate")
    name = display_name(report.get("metadata"), source.get("filename") or source.get("path"))
    header = f"{name} · {rate} Hz · {source.get('decoder')}"
    return render_dashboard(display_from_report(report, header=header, status="FILE"))
