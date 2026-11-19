"""Number and band formatting shared by the live view and plain output."""

from __future__ import annotations

import math

from mscope.dsp.numbers import DB_FLOOR


def num(value, digits: int = 2) -> str:
    if value is None:
        return "null"
    return f"{float(value):.{digits}f}"


def signed(value, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return "—"
    return f"{float(value):+.{digits}f}{suffix}"


def plain_number(value, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def dbfs(value, digits: int = 1) -> str:
    """Human level. JSON keeps null; the screen shows -inf for silence or a denormal."""
    if value is None:
        return "-inf"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-inf"
    if not math.isfinite(number) or number < DB_FLOOR:
        return "-inf"
    return f"{number:.{digits}f}"


def mono_delta_text(band: dict) -> str:
    """``-inf`` when Mid energy is zero and the band is not silent. ``—`` when undefined."""
    value = band.get("mono_energy_delta_db")
    if value is not None:
        return f"{float(value):+.2f}"
    try:
        stereo = float(band.get("stereo_energy"))
        mid = 0.0 if band.get("mid_energy") is None else float(band.get("mid_energy"))
    except (TypeError, ValueError):
        return "—"
    if stereo > 0.0 and mid <= 0.0:
        return "-inf"
    return "—"


def hz(value: float) -> str:
    if value >= 1000:
        scaled = value / 1000.0
        text = f"{scaled:.3f}".rstrip("0").rstrip(".")
        return f"{text}k"
    return f"{value:.0f}" if float(value).is_integer() else f"{value:g}"


def band_span(low_hz: float, high_hz: float) -> str:
    if low_hz <= 0:
        return f"<{hz(high_hz)}"
    return f"{hz(low_hz)}-{hz(high_hz)}"


def bar(percent: float | None, width: int = 32) -> str:
    if percent is None:
        filled = 0
    else:
        filled = int(round(width * max(0.0, min(100.0, float(percent))) / 100.0))
    return "█" * filled + "░" * (width - filled)


def clock(seconds: float | None) -> str:
    if seconds is None:
        return "00:00:00"
    total = max(0, int(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _text(value) -> str:
    return "null" if value is None else str(value)


def _build_text(build) -> str:
    if not isinstance(build, dict):
        return "null"
    commit = build.get("git_commit") or "unknown"
    if build.get("dirty") is True:
        return f"{commit} dirty"
    return str(commit)


def plain_report(report: dict) -> str:
    analysis = report["analysis"]
    source = report["source"]
    phase = report.get("phase") or {}
    core = {item["name"]: item for item in report.get("core_stability") or []}
    bass = report.get("bass_coherence") or []
    index = report.get("experimental_mono_translation_index") or {}
    metadata = report.get("metadata") or {}
    summary = report.get("summary") or {}
    timeline = report.get("timeline")
    lines = [
        f"source: {source.get('path')}",
        f"display: {summary.get('display') or source.get('filename')}",
        f"title: {_text(metadata.get('title'))}",
        f"artist: {_text(metadata.get('artist'))}",
        f"album: {_text(metadata.get('album'))}",
        f"decoder: {source.get('decoder')}",
        f"sha256: {source.get('sha256')}",
        f"audio_fingerprint: {(source.get('audio_fingerprint') or {}).get('value')}",
        f"recording_fingerprint: {_recording_line(source.get('recording_fingerprint') or {})}",
        f"dropped_frames: {(source.get('sample_accounting') or {}).get('dropped_frames')}",
        f"sample_rate: {source.get('sample_rate')}",
        f"channels: {source.get('channels')}",
        f"analyzed_sample_count: {source.get('analyzed_sample_count')}",
        f"duration_seconds: {num(source.get('duration_seconds'), 3)}",
        f"timeline_windows: {0 if not timeline else len(timeline)}",
        f"mid_percent: {num(analysis.get('mid_percent'))}",
        f"side_percent: {num(analysis.get('side_percent'))}",
        f"side_mid_db: {num(analysis.get('side_mid_db'))}",
        f"correlation: {num(analysis.get('correlation'), 4)}",
        f"mono_retention_percent: {num(analysis.get('mono_retention_percent'))}",
        f"balance_db: {num(analysis.get('balance_db'))}",
        f"crest_factor_db: {num(analysis.get('crest_factor_db'))}",
        f"stereo_rms_dbfs: {num(analysis.get('stereo_rms_dbfs'))}",
        f"stereo_peak_dbfs: {num(analysis.get('stereo_peak_dbfs'))}",
        f"mono_energy_delta_db: {num(analysis.get('mono_energy_delta_db'))}",
        f"scbi: {_scbi_plain(report.get('scbi'))}",
        f"scbi_v031: {_scbi_plain(report.get('scbi_v031'))}",
        f"scbi_legacy: {_scbi_plain(report.get('scbi_legacy'))}",
        f"deep_sub_share: {_share_plain(report.get('low_frequency'))}",
        f"sample_peak_dbfs: {num(analysis.get('sample_peak_dbfs'))}",
        f"clip_count: {analysis.get('clip_count')}",
        f"silence_percent: {num(analysis.get('silence_percent'))}",
        f"build: {_build_text(report.get('build'))}",
        f"configuration_hash: {report.get('configuration_hash')}",
        "mono_retention_note: energy fraction retained by an L+R fold, not perceptual loudness",
    ]
    for item in bass:
        lines.append(f"bass_{hz(item['high_hz'])}_mid_percent: {num(item.get('mid_percent'))}")
    if "core" in core:
        lines.append(f"core_retention_percent: {num(core['core'].get('mono_retention_percent'))}")
    if "presence" in core:
        lines.append(f"presence_retention_percent: {num(core['presence'].get('mono_retention_percent'))}")
    lines.append(
        f"negative_correlation_window_percent: {num(phase.get('negative_correlation_window_percent'))}"
    )
    if index:
        lines.append(f"experimental_index: {num(index.get('value'))}")
        lines.append(f"experimental_notice: {index.get('notice')}")
    warning_codes = [item.get("code") for item in report.get("warnings") or []]
    lines.append("warnings: " + (", ".join(warning_codes) if warning_codes else "0"))
    loudness = report.get("loudness") or {}
    if loudness:
        lines.append(f"integrated_lufs: {num(loudness.get('integrated_lufs'))}")
        lines.append(f"loudness_true_peak_dbtp: {num(loudness.get('true_peak_dbtp'))}")
        lines.append(f"lra_lu: {num(loudness.get('lra_lu'))}")
        lines.append(f"target_delta_lu: {num(loudness.get('target_delta_lu'))}")
        lines.append(f"loudness_status: {(loudness.get('standard_criterion') or {}).get('status')}")
    fold = report.get("mono_fold") or {}
    if fold:
        lines.append(f"pahf: {num(fold.get('pahf'), 6)}")
        lines.append(f"pahf_v2: {num(fold.get('pahf_v2'), 6)}")
        lines.append(f"pahf_v2_static: {num(fold.get('pahf_v2_static'), 6)}")
        lines.append(f"mono_hf_delta_db: {num(fold.get('mono_hf_delta_db'), 4)}")
        lines.append(f"mono_fold_slope_db_per_oct: {num(fold.get('mono_fold_slope_db_per_oct'), 4)}")
        lines.append(f"mono_fold_slope_r2: {num(fold.get('mono_fold_slope_r2'), 4)}")
        lines.append(f"mono_hf_minus_core_db: {num(fold.get('mono_hf_minus_core_db'), 4)}")
        lines.append(f"side_gradient_pct_per_oct: {num(fold.get('side_gradient_pct_per_oct'), 4)}")
        lines.append(f"mono_retention_above_6k_pct: {num(fold.get('mono_retention_above_6k_pct'))}")
        lines.extend(_fold_shape_lines(fold))
    return "\n".join(lines) + "\n"


def _fold_shape_lines(fold: dict) -> list[str]:
    """Research grouping for a finished report. The compact live line stays separate."""
    down = fold.get("mono_fold_downward_steps")
    possible = fold.get("mono_fold_possible_steps")
    steps = "null" if down is None or possible is None else f"{int(down)}/{int(possible)}"
    return [
        "Mono fold-down spectral shape",
        f"  PAHF                  {_pahf_plain(fold.get('pahf'))}",
        f"  HF-Core              {_db_plain(fold.get('mono_hf_minus_core_db'))} dB",
        f"  HF-Step              {_db_plain(fold.get('mono_hf_step_db'))} dB",
        "  Broad fit",
        f"    slope               {_db_plain(fold.get('mono_fold_slope_db_per_oct'))} dB/oct",
        f"    R²                   {_fit_plain(fold.get('mono_fold_slope_r2'))}",
        f"    adjusted R²          {_fit_plain(fold.get('mono_fold_adjusted_r2'))}",
        f"    Spearman rho        {_fit_plain(fold.get('mono_fold_spearman_rho'))}",
        f"    fit bands             {_count_plain(fold.get('mono_fold_fit_band_count'))}",
        f"    downward steps        {steps}",
        "  High-resolution fit",
        f"    slope               {_db_plain(fold.get('mono_fold_hr_slope_db_per_oct'))} dB/oct",
        f"    R²                   {_fit_plain(fold.get('mono_fold_hr_r2'))}",
        f"    adjusted R²          {_fit_plain(fold.get('mono_fold_hr_adjusted_r2'))}",
        f"    Spearman rho        {_fit_plain(fold.get('mono_fold_hr_spearman_rho'))}",
        f"    fit bands             {_count_plain(fold.get('mono_fold_hr_fit_band_count'))}",
        *_hr_evidence_lines(fold),
        "  Temporal",
        f"    PAHF integrated       {_pahf_plain(fold.get('pahf'))}",
        f"    PAHF median           {_pahf_plain(fold.get('pahf_window_median'))}",
        f"    PAHF p90              {_pahf_plain(fold.get('pahf_window_p90'))}",
        f"    PAHF IQR              {_pahf_plain(fold.get('pahf_window_iqr'))}",
        f"  Fold slope           {_db_plain(fold.get('mono_fold_slope_db_per_oct'))} dB/oct",
        f"  Fold slope R²         {_fit_plain(fold.get('mono_fold_slope_r2'))}",
        f"  HF retention          {_percent_plain(fold.get('mono_retention_above_6k_pct'))}",
        *_pahf_v2_lines(fold),
        f"  Side gradient         {_db_plain(fold.get('side_gradient_pct_per_oct'))} %/oct",
        f"  Side gradient R²       {_fit_plain(fold.get('side_gradient_r2'))}",
    ]


def _pahf_v2_lines(fold: dict) -> list[str]:
    """Human section for the version 2 score. The number is not labeled as dB."""
    origin = fold.get("pahf_v2_origin") or "null"
    return [
        "PAHF v2",
        f"  full score          {_pahf_plain(fold.get('pahf_v2'))}",
        f"  static score        {_pahf_plain(fold.get('pahf_v2_static'))}",
        f"  absolute HF loss A  {_pahf_plain(fold.get('pahf_v2_absolute_loss_db'))}",
        f"  relative penalty R  {_pahf_plain(fold.get('pahf_v2_relative_penalty'))}",
        f"  dynamic excess D    {_pahf_plain(fold.get('pahf_v2_dynamic_excess_db'))}",
        f"  p10 tail loss T     {_pahf_plain(fold.get('pahf_v2_tail_loss_db'))}",
        f"  HF delta           {_db_plain(fold.get('mono_hf_delta_db'))} dB",
        f"  HF delta p10       {_db_plain(fold.get('mono_hf_delta_window_p10_db'))} dB",
        f"  HF retention        {_percent_plain(fold.get('mono_retention_above_6k_pct'))}",
        f"  origin              {origin}",
    ]


def _hr_evidence_lines(fold: dict) -> list[str]:
    """Rounded research table. Absent when the raw rows were not measured."""
    bands = fold.get("high_resolution_bands")
    if not bands:
        return []
    lines = [
        "  High-resolution mono fold",
        "    Hz       MONO Δ     MID %    SIDE %    CORR    FIT",
    ]
    for band in bands:
        center = band.get("center_hz")
        hz = "null" if center is None else f"{float(center):.0f}"
        fit = "yes" if band.get("eligible") else "no"
        lines.append(
            f"    {hz:<8} {_db_plain(band.get('mono_delta_db')):>7}   "
            f"{_percent_plain(band.get('mid_percent')):>8} {_percent_plain(band.get('side_percent')):>8} "
            f"{_fit_plain(band.get('correlation')):>7}   {fit}"
        )
    return lines


def _count_plain(value) -> str:
    if value is None:
        return "null"
    return str(int(value))


def _pahf_plain(value) -> str:
    if value is None:
        return "null"
    rounded = round(float(value), 2)
    if rounded == 0:
        rounded = 0.0
    return f"{abs(rounded):.2f}"


def _db_plain(value) -> str:
    if value is None:
        return "null"
    rounded = round(float(value), 2)
    if rounded == 0:
        rounded = 0.0
    return f"{rounded:+.2f}"


def _fit_plain(value) -> str:
    if value is None:
        return "null"
    return f"{float(value):.2f}"


def _percent_plain(value) -> str:
    if value is None:
        return "null"
    return f"{float(value):.1f} %"


def _scbi_plain(value) -> str:
    if not isinstance(value, dict):
        return num(value, 1)
    score = num(value.get("score"), 1)
    version = value.get("version")
    role = value.get("role")
    if version and role:
        return f"{score} ({version}, {role})"
    if version:
        return f"{score} ({version})"
    return score


def _share_plain(value) -> str:
    share = None if not isinstance(value, dict) else value.get("deep_sub_share")
    return "null" if share is None else f"{float(share):.3f}"


def _recording_line(block: dict) -> str:
    if block.get("fingerprint"):
        items = block.get("items")
        return f"chromaprint items={items}"
    return block.get("error") or "unavailable"


def plain_live(state: dict) -> str:
    loudness = ""
    block = state.get("loudness") or {}
    if block:
        loudness = (
            f"M={dbfs(block.get('momentary_lufs'), 1)} "
            f"S={dbfs(block.get('short_term_lufs'), 1)} "
            f"I={dbfs(block.get('integrated_lufs'), 1)} "
        )
    return (
        f"t={num(state.get('elapsed'), 1)} "
        f"mid={num(state.get('mid_percent'))} "
        f"side={num(state.get('side_percent'))} "
        f"sm_db={num(state.get('side_mid_db'))} "
        f"corr_i={num(state.get('correlation_instant'), 3)} "
        f"corr_r={num(state.get('correlation_rolling'), 3)} "
        f"rms={dbfs(state.get('stereo_rms_dbfs'), 2)} "
        f"{loudness}"
        f"{_scbi_live(state)}"
        f"status={state.get('status')}"
    )


def _scbi_live(state: dict) -> str:
    value = state.get("scbi")
    if isinstance(value, dict):
        value = value.get("score")
    if value is None:
        return ""
    return f"scbi={float(value):.1f} "
