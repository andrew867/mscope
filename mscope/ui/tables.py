"""Rich tables for devices, bands, and report comparisons."""

from __future__ import annotations

from rich.table import Table

from mscope.ui.formatting import band_span, dbfs, mono_delta_text, num, plain_number, signed


def band_table(bands: list[dict], *, width: int = 120) -> Table:
    """Wide terminals show absolute level beside Mid/Side. Narrow ones keep the compact table."""
    table = Table(show_header=True, header_style="bold", expand=True, pad_edge=False)
    wide = width >= 88
    table.add_column("BAND", no_wrap=True)
    if wide:
        table.add_column("RMS", justify="right", no_wrap=True)
        table.add_column("PEAK", justify="right", no_wrap=True)
    table.add_column("MID %", justify="right", no_wrap=True)
    table.add_column("SIDE %", justify="right", no_wrap=True)
    if wide:
        table.add_column("MONO Δ", justify="right", no_wrap=True)
    else:
        table.add_column("MONO RETAIN", justify="right", no_wrap=True)
    table.add_column("CORR", justify="right", no_wrap=True)
    for band in bands:
        span = band_span(float(band["low_hz"]), float(band["high_hz"]))
        mid = plain_number(band.get("mid_percent"), 1)
        side = plain_number(band.get("side_percent"), 1)
        corr = signed(band.get("correlation"), 2)
        if wide:
            table.add_row(
                span,
                dbfs(band.get("stereo_rms_dbfs"), 1),
                dbfs(band.get("stereo_peak_dbfs"), 1),
                mid,
                side,
                mono_delta_text(band),
                corr,
            )
        else:
            retained = "—" if band.get("mono_retention_percent") is None else f"{band['mono_retention_percent']:.1f}%"
            table.add_row(span, mid, side, retained, corr)
    return table


def compare_table(diff: dict) -> Table:
    table = Table(title="MScope compare", expand=True)
    left = (diff.get("a") or {}).get("path") or "A"
    right = (diff.get("b") or {}).get("path") or "B"
    table.add_column("METRIC")
    table.add_column(str(left), justify="right", overflow="fold")
    table.add_column(str(right), justify="right", overflow="fold")
    table.add_column("DELTA (B-A)", justify="right")
    for row in diff["rows"]:
        if row["a"] is None and row["b"] is None:
            continue
        table.add_row(row["metric"], num(row["a"], 4) if _is_number(row["a"]) else _cell(row["a"]), _cell(row["b"]) if not _is_number(row["b"]) else num(row["b"], 4), "—" if row["delta"] is None else f"{row['delta']:+.4f}")
    return table


def device_table(payload: dict) -> Table:
    table = Table(title="Audio devices", expand=True)
    table.add_column("API")
    table.add_column("#", justify="right")
    table.add_column("NAME")
    table.add_column("IN", justify="right")
    table.add_column("OUT", justify="right")
    table.add_column("RATES")
    table.add_column("LOOP")
    table.add_column("DEFAULT")
    for device in payload.get("devices") or []:
        marks = []
        if device.get("default_input"):
            marks.append("input")
        if device.get("default_output"):
            marks.append("output")
        loop = device.get("loopback")
        loop_text = "yes" if loop is True else "no" if loop is False else "unknown"
        rates = ",".join(str(rate) for rate in device.get("sample_rates") or []) or str(device.get("default_sample_rate"))
        table.add_row(
            str(device.get("host_api")),
            str(device.get("index")),
            str(device.get("name")),
            str(device.get("input_channels")),
            str(device.get("output_channels")),
            rates,
            loop_text,
            ",".join(marks),
        )
    return table


def _cell(value) -> str:
    if value is None:
        return "null"
    return str(value)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
