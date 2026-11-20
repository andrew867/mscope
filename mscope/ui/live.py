"""Full-screen-style Rich dashboard. Rendering never touches the audio callback."""

from __future__ import annotations

import math
import shutil
import time

from rich.cells import cell_len
from rich.console import Console, Group, RenderableType
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from mscope.dsp.low_frequency import low_frequency_display
from mscope.ui.formatting import bar, clock, dbfs
from mscope.ui.tables import band_table

# Flag rows stay reserved so a new warning cannot resize the panel.
FLAG_ROWS = 4
# The low-frequency line is reserved on wide terminals and absent on narrow ones.
LF_LINE_MIN_WIDTH = 100
# A p10 from fewer windows is a real score, but it is mostly the worst few
# windows. The live line says so until this many valid 3 s hops exist.
PAHF2_PROVISIONAL_WINDOWS = 30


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
        "scbi": _scbi_score(report.get("scbi")),
        "scbi_warming": bool((report.get("scbi") or {}).get("warming")) if isinstance(report.get("scbi"), dict) else False,
        "scbi_temporal": report.get("scbi_temporal"),
        "scbi_now": (report.get("scbi_now") or {}).get("spectral_character")
        if isinstance(report.get("scbi_now"), dict)
        else None,
        "scbi_reset_until": None,
        "low_frequency": low_frequency_display(report.get("low_frequency")),
        "overruns": source.get("overruns") or 0,
        "loudness": report.get("loudness"),
        "mono_fold": report.get("mono_fold"),
    }


def render_dashboard(state: dict, *, width: int | None = None) -> RenderableType:
    header = Text(no_wrap=True, overflow="ellipsis")
    header.append(state.get("header") or "MSCOPE", style="bold")
    header.append(
        f"\nelapsed  {clock(state.get('elapsed'))}                         status  "
    )
    header.append(state.get("status") or "LIVE", style="bold")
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
    notes = _notes(state.get("flags") or [])
    counters = _counters(state)
    rows: list[RenderableType] = [header, body, bands, _LevelsLine(state)]
    if columns >= LF_LINE_MIN_WIDTH:
        rows.append(_LowFrequencyLine(state))
        if state.get("scbi_debug"):
            rows.append(_AttackDebugLine(state))
    if state.get("mono_fold"):
        rows.append(_FoldLine(state, wide=columns >= LF_LINE_MIN_WIDTH))
    if state.get("loudness"):
        rows.append(_LoudnessLine(state))
        if state.get("loudness_page"):
            rows.append(_LoudnessDetail(state))
    rows.extend((notes, counters))
    return Panel(Group(*rows), title="MSCOPE", border_style="white")


def render_text(state: dict, width: int = 100) -> str:
    # Height has to be set as well, or a non-interactive console ignores width and stays 80 columns.
    console = Console(width=width, height=48, force_terminal=True, color_system=None, record=True)
    console.print(render_dashboard(state, width=width))
    return console.export_text()


def _meter(label: str, percent: float | None, style: str) -> Text:
    shown = "—" if percent is None else f"{percent:5.1f}%"
    return Text.assemble((f"{label:<4}", "bold"), " ", (bar(percent), style), "  ", shown)


class _LevelsLine:
    """L R M S peak crest clips MTI SCBI, spaced to the panel width."""

    def __init__(self, state: dict) -> None:
        self.state = state

    def __rich_console__(self, console, options):
        full = _level_parts(self.state, compact=False, mark_experimental=True)
        plain = _level_parts(self.state, compact=False, mark_experimental=False)
        tight = _level_parts(self.state, compact=True, mark_experimental=False)
        inner = options.max_width
        for parts in (full, plain, tight):
            gap = _fit_gap(parts, inner)
            if gap is not None:
                yield Text((" " * gap).join(parts), no_wrap=True, overflow="ellipsis")
                return
        yield Text(" ".join(tight), no_wrap=True, overflow="ellipsis")


def _level_parts(state: dict, *, compact: bool, mark_experimental: bool) -> list[str]:
    crest = state.get("crest_factor_db")
    crest_text = "—" if crest is None else f"{float(crest):.1f}"
    clips = state.get("clip_count")
    clips_text = "—" if clips is None else str(clips)
    index = state.get("experimental") or {}
    value = index.get("value") if isinstance(index, dict) else None
    mti = "—" if value is None else f"{float(value):.2f}"
    score = _scbi_score(state.get("scbi"))
    warming = " ~" if state.get("scbi_warming") and score is not None else ""
    if score is None:
        scbi = "—"
    elif mark_experimental:
        scbi = f"{score:.1f} EXP{warming}"
    else:
        scbi = f"{score:.1f}{warming}"
    rows = [
        ("L", dbfs(state.get("left_rms_dbfs"), 1)),
        ("R", dbfs(state.get("right_rms_dbfs"), 1)),
        ("M", dbfs(state.get("mid_rms_dbfs"), 1)),
        ("S", dbfs(state.get("side_rms_dbfs"), 1)),
        ("PEAK", dbfs(state.get("sample_peak_dbfs"), 1)),
        ("CREST", crest_text),
        ("CLIPS", clips_text),
        ("MTI", mti),
        ("SCBI", scbi),
    ]
    return [label + value if compact and len(label) == 1 else f"{label} {value}" for label, value in rows]


def _fit_gap(parts: list[str], inner: int) -> int | None:
    base = sum(cell_len(part) for part in parts)
    slots = max(1, len(parts) - 1)
    for gap in (4, 3, 2, 1):
        if base + slots * gap <= inner:
            return gap
    return None


class _LowFrequencyLine:
    """One reserved diagnostic row. Narrow terminals omit the row entirely."""

    def __init__(self, state: dict) -> None:
        self.state = state

    def __rich_console__(self, console, options):
        block = self.state.get("low_frequency") or {}
        bands = block.get("bands") or {}
        temporal = self.state.get("scbi_temporal") or {}
        share = block.get("deep_sub_share")
        share_text = "—" if share is None else f"{100.0 * float(share):.0f}%"
        occupancy = temporal.get("bass_occupancy")
        occupancy_text = "—" if occupancy is None else f"{100.0 * float(occupancy):.0f}%"
        pulse = temporal.get("lf_pulse_contrast_db")
        pulse_text = "—" if pulse is None else f"{float(pulse):.1f}dB"
        now = self.state.get("scbi_now")
        now_text = "—" if now is None else f"{100.0 * float(now):.0f}"
        gap = temporal.get("median_bass_gap_seconds")
        gap_text = "—" if gap is None else f"{float(gap):.2f}s"
        text = "  ".join(
            (
                f"SUB 20-40 {_db(bands.get('20-40'))}",
                f"40-60 {_db(bands.get('40-60'))}",
                f"60-80 {_db(bands.get('60-80'))}",
                f"SHARE {share_text}",
                f"OCC {occupancy_text}",
                f"PULSE {pulse_text}",
                f"NOW {now_text}",
                f"GAP {gap_text}",
            )
        )
        yield Text(text, no_wrap=True, overflow="ellipsis")


class _LoudnessLine:
    """One compact programme-loudness row. Absent unless a measurement is attached."""

    def __init__(self, state: dict) -> None:
        self.state = state

    def __rich_console__(self, console, options):
        block = self.state.get("loudness") or {}
        profile = block.get("profile") or {}
        unit = profile.get("terminology") or "LUFS"
        criterion = block.get("standard_criterion") or {}
        status = criterion.get("status") if criterion.get("applies") else block.get("alignment_status")
        text = "  ".join(
            (
                f"M {_level(block.get('momentary_lufs'))}",
                f"S {_level(block.get('short_term_lufs'))}",
                f"I {_level(block.get('integrated_lufs'))} {unit}",
                f"LU {_level(block.get('integrated_relative_lu'), signed=True)}",
                f"LRA {_level(block.get('lra_lu'))}",
                f"PK {_level(block.get('sample_peak_dbfs'))} dBFS",
                f"TP {_level(block.get('true_peak_dbtp'))} dBTP",
                f"PLR {_level(block.get('plr_db'))}",
                f"Δ {_level(block.get('target_delta_lu'), signed=True)}",
                _status_label(status),
            )
        )
        yield Text(text, no_wrap=True, overflow="ellipsis")


class _LoudnessDetail:
    """Expanded loudness page. Key O toggles it. The band table stays on screen."""

    def __init__(self, state: dict) -> None:
        self.state = state

    def __rich_console__(self, console, options):
        block = self.state.get("loudness") or {}
        profile = block.get("profile") or {}
        span = profile.get("display_range") or {}
        criterion = block.get("standard_criterion") or {}
        reference = profile.get("meter_reference_lufs")
        lines = [
            (
                f"profile {profile.get('profile_id')}  "
                f"align {_level(profile.get('alignment_lufs'))} ({profile.get('alignment_source')})  "
                f"ref {_level(reference)} ({profile.get('meter_reference_source')})  "
                f"range {span.get('name')} -{span.get('below_lu')}..+{span.get('above_lu')} LU"
            ),
            (
                f"maxM {_level(block.get('momentary_max_lufs'))}  "
                f"maxS {_level(block.get('short_term_max_lufs'))}  "
                f"PSR {_level(block.get('psr_db'))}  "
                f"over 0/{_count(block.get('true_peak_over_0_count'))}  "
                f"-1/{_count(block.get('true_peak_over_minus1_count'))}  "
                f"-2/{_count(block.get('true_peak_over_minus2_count'))}  "
                f"gate {_level(block.get('relative_gate_lufs'))}"
            ),
            _loudness_bar(block),
            f"history {_spark(block.get('history_momentary_lufs') or [])}",
            str(criterion.get("reason") or block.get("certification") or ""),
        ]
        for line in lines:
            yield Text(line, no_wrap=True, overflow="ellipsis")


class _FoldLine:
    """One compact mono fold-down row. The band table remains the measurement."""

    def __init__(self, state: dict, *, wide: bool) -> None:
        self.state = state
        self.wide = wide

    def __rich_console__(self, console, options):
        block = self.state.get("mono_fold") or {}
        programme = self.state.get("mono_fold_programme") or {}
        pahf = _pahf_text(block.get("pahf"))
        hf = _signed(block.get("mono_hf_minus_core_db"))
        slope = _signed(block.get("mono_fold_slope_db_per_oct"))
        fit = _r2(block.get("mono_fold_slope_r2"))
        if self.wide and programme:
            text = (
                f"PAHF NOW {pahf}  INT {_pahf_text(programme.get('pahf'))}  "
                f"HF-Core {hf} dB  SLOPE {slope} dB/oct  R² {fit}"
            )
        elif self.wide:
            text = f"PAHF {pahf}  HF-Core {hf} dB  SLOPE {slope} dB/oct  R² {fit}"
        else:
            text = f"PAHF {pahf}  HF {hf}  {_narrow_slope(block.get('mono_fold_slope_db_per_oct'))}  R² {fit}"
        yield Text(text, no_wrap=True, overflow="ellipsis")
        if self.wide:
            yield Text(_pahf2_line(block, programme), no_wrap=True, overflow="ellipsis")
        if self.wide and self.state.get("fold_detail"):
            yield Text(_fold_detail(block), no_wrap=True, overflow="ellipsis")
            yield Text(_pahf2_detail(programme or block), no_wrap=True, overflow="ellipsis")


def _level(value, signed: bool = False) -> str:
    if value is None:
        return "-inf" if not signed else "—"
    if signed:
        return f"{float(value):+.1f}"
    return f"{float(value):.1f}"


def _signed(value) -> str:
    if value is None:
        return "—"
    number = float(value)
    if not math.isfinite(number):
        return "—"
    rounded = round(number, 2)
    if rounded == 0:
        rounded = 0.0
    return f"{rounded:+.2f}"


def _pahf_text(value) -> str:
    if value is None:
        return "—"
    number = float(value)
    if not math.isfinite(number):
        return "—"
    rounded = round(number, 2)
    if rounded == 0:
        rounded = 0.0
    return f"{abs(rounded):.2f}"


def _narrow_slope(value) -> str:
    text = _signed(value)
    if text == "—":
        return "—"
    if len(text) > 2 and text[1] == "0" and text[2] == ".":
        text = text[0] + text[2:]
    return f"{text}/oct"


def _pahf2_evidence(programme: dict) -> str:
    """Valid-window count, and PROVISIONAL while that count cannot support a settled p10."""
    count = programme.get("mono_hf_delta_window_valid_count")
    if count is None:
        return ""
    count = int(count)
    score = programme.get("pahf_v2")
    provisional = ""
    if isinstance(score, (int, float)) and math.isfinite(float(score)) and count < PAHF2_PROVISIONAL_WINDOWS:
        provisional = " PROVISIONAL"
    return f"{provisional}  n={count}"


def _pahf2_line(window: dict, programme: dict) -> str:
    """Session v2 beside the HF delta. The full score includes the p10 tail, so it is not labeled INT."""
    retain = window.get("mono_retention_above_6k_pct")
    retain_text = "—" if retain is None else f"{float(retain):.0f}%"
    return (
        f"PAHF2 {_pahf_text(programme.get('pahf_v2'))}{_pahf2_evidence(programme)}  "
        f"STATIC {_pahf_text(programme.get('pahf_v2_static'))}  "
        f"DYN {_pahf_text(programme.get('pahf_v2_dynamic_excess_db'))}  "
        f"HFΔ NOW {_signed(window.get('mono_hf_delta_db'))} dB  "
        f"INT {_signed(programme.get('mono_hf_delta_db'))} dB  "
        f"HF RET {retain_text}"
    )


def _pahf2_detail(programme: dict) -> str:
    """Version 2 components. They stay off the main screen until F is pressed."""
    retain = programme.get("mono_retention_above_6k_pct")
    retain_text = "—" if retain is None else f"{float(retain):.1f}%"
    return (
        f"PAHF2 static {_pahf_text(programme.get('pahf_v2_static'))}  "
        f"full {_pahf_text(programme.get('pahf_v2'))}  "
        f"A {_pahf_text(programme.get('pahf_v2_absolute_loss_db'))}  "
        f"R {_pahf_text(programme.get('pahf_v2_relative_penalty'))}  "
        f"D {_pahf_text(programme.get('pahf_v2_dynamic_excess_db'))}  "
        f"T {_pahf_text(programme.get('pahf_v2_tail_loss_db'))}  "
        f"HFΔ INT {_signed(programme.get('mono_hf_delta_db'))} dB  "
        f"p10 {_signed(programme.get('mono_hf_delta_window_p10_db'))} dB  "
        f"RET {retain_text}"
        f"{_pahf2_evidence(programme)}"
    )


def _fold_detail(block: dict) -> str:
    """One research line. It stays off the main screen until F is pressed."""
    down = block.get("mono_fold_downward_steps")
    possible = block.get("mono_fold_possible_steps")
    steps = "—" if down is None or possible is None else f"{int(down)}/{int(possible)}"
    return (
        f"ADJ {_r2(block.get('mono_fold_adjusted_r2'))}  "
        f"ρ {_r2(block.get('mono_fold_spearman_rho'))}  "
        f"BANDS {_count(block.get('mono_fold_fit_band_count'))}  "
        f"DOWN {steps}"
    )


def _r2(value) -> str:
    if value is None:
        return "—"
    text = f"{abs(float(value)):.2f}"
    if 0 <= float(value) < 1:
        text = text.lstrip("0") or "0"
    elif float(value) < 0:
        text = "-" + text.lstrip("0")
    return text


def _count(value) -> str:
    if value is None:
        return "—"
    return str(int(value))


def _status_label(status) -> str:
    labels = {
        "within_criterion": "WITHIN",
        "within_live_tolerance": "LIVE TOL",
        "outside_criterion": "OUTSIDE",
        "not_assessed": "NO CRITERION",
        "incomplete": "INCOMPLETE",
        "no_target": "NO TARGET",
        "within": "WITHIN",
        "above": "ABOVE",
        "below": "BELOW",
    }
    return labels.get(status, "—")


def _loudness_bar(block: dict) -> str:
    profile = block.get("profile") or {}
    span = profile.get("display_range") or {}
    below = float(span.get("below_lu") or 18.0)
    above = float(span.get("above_lu") or 9.0)
    width = 21
    cells = ["-"] * width

    def place(value, mark: str) -> None:
        if value is None:
            return
        lu = float(value) - float(profile.get("meter_reference_lufs") or 0.0)
        fraction = (lu + below) / (below + above)
        index = min(width - 1, max(0, int(round(fraction * (width - 1)))))
        cells[index] = mark

    place(profile.get("meter_reference_lufs"), "|")
    place(block.get("momentary_lufs"), "M")
    place(block.get("short_term_lufs"), "S")
    place(block.get("integrated_lufs"), "I")
    return "bar [" + "".join(cells) + "]  0 LU at the meter reference"


def _spark(values: list) -> str:
    finite = [float(value) for value in values if isinstance(value, (int, float))]
    if not finite:
        return "—"
    low = min(finite)
    high = max(finite)
    span = high - low or 1.0
    marks = "▁▂▃▄▅▆▇█"
    drawn = []
    for value in values:
        if not isinstance(value, (int, float)):
            drawn.append(" ")
            continue
        drawn.append(marks[min(7, int((float(value) - low) / span * 7))])
    return "".join(drawn)


class _AttackDebugLine:
    """Compact attack diagnostics. Normal live mode does not render this row."""

    def __init__(self, state: dict) -> None:
        self.state = state

    def __rich_console__(self, console, options):
        block = self.state.get("scbi_attack") or {}
        strength = block.get("recent_event_strength")
        slowdown = block.get("gap_attack_slowdown")
        tau = block.get("attack_tau_effective")
        ev = "—" if strength is None else f"{float(strength):.2f}"
        gap = "—" if slowdown is None else f"GAPx{float(slowdown):.2f}"
        atk = "—" if tau is None else f"{float(tau):.1f}s"
        yield Text(f"EV {ev}  {gap}  ATK {atk}", no_wrap=True, overflow="ellipsis")


def _db(band) -> str:
    if not isinstance(band, dict):
        return "—"
    return dbfs(band.get("relative_band_level_db"), 1)


def _scbi_score(value) -> float | None:
    if isinstance(value, dict):
        value = value.get("score")
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _notes(flags: list[dict]) -> Text:
    """Always ``FLAG_ROWS`` lines. Extra flags collapse onto the last row."""
    flags = list(flags or [])
    lines: list[tuple[str, str]] = []
    if not flags:
        lines.append(("no flags", ""))
    else:
        overflow = max(0, len(flags) - FLAG_ROWS)
        shown = flags if overflow == 0 else flags[: FLAG_ROWS - 1]
        for flag in shown:
            severity = flag.get("severity")
            mark = "!" if severity in {"warning", "notice"} else "✓"
            style = "yellow" if severity == "warning" else ""
            lines.append((f"{mark} {flag.get('message') or ''}", style))
        if overflow:
            lines.append((f"+{overflow} more", "yellow"))
    while len(lines) < FLAG_ROWS:
        lines.append((" ", ""))
    text = Text(no_wrap=True, overflow="ellipsis")
    for index, (line, style) in enumerate(lines):
        if index:
            text.append("\n")
        text.append(line, style=style)
    return text


def _counters(state: dict) -> Text:
    parts = [f"overruns {int(state.get('overruns') or 0)}"]
    if state.get("logging"):
        parts.append(f"dropped {int(state.get('telemetry_dropped') or 0)}")
        parts.append(f"errors {int(state.get('telemetry_errors') or 0)}")
    notice = state.get("scbi_reset_until")
    if isinstance(notice, (int, float)) and time.monotonic() < float(notice):
        parts.append("SCBI history reset")
    return Text("   ".join(parts), no_wrap=True, overflow="ellipsis")


def file_panel(report: dict) -> RenderableType:
    from mscope.decode.metadata import display_name

    source = report["source"]
    rate = source.get("sample_rate")
    name = display_name(report.get("metadata"), source.get("filename") or source.get("path"))
    header = f"{name} · {rate} Hz · {source.get('decoder')}"
    return render_dashboard(display_from_report(report, header=header, status="FILE"))
