"""PAHF v2. Version 1 stays on its frozen product."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mscope.analysis.batch import run_batch
from mscope.analysis.completeness import classify_pahf_v2, decide, derive_pahf_v2
from mscope.analysis.engine import StreamingAnalyzer
from mscope.analysis.file import analyze_file
from mscope.dsp.fold import (
    PAHF_V2_VERSION,
    PAHF_VERSION,
    hf_delta_window_distribution,
    pahf_v2_fields,
    pahf_value,
    refresh_pahf_v2,
)
from mscope.ui.live import render_text
from tests.signals import write_stereo
from tests.test_fold import _pcm_config, _report, _stream

RATE = 48000


def test_version_1_formula_is_unchanged_beside_version_2():
    assert pahf_value(-2.88, 0.85, 5) == pytest.approx(2.448)
    assert pahf_value(0.03, 0.01, 5) == 0.0
    flat = _report([0.0] * 7, [10.0] * 7)
    assert flat["pahf_version"] == PAHF_VERSION
    assert flat["pahf_definition"] == "max(0, -mono_hf_minus_core_db) * mono_fold_slope_r2"
    assert flat["pahf"] == pytest.approx(0.0, abs=1e-12)
    assert flat["pahf_v2_version"] == PAHF_V2_VERSION
    assert "A + R + D" in flat["pahf_v2_definition"]


def test_components_follow_the_stated_formula_and_are_not_capped():
    fields = pahf_v2_fields(-2.5, 0.4, -4.0, temporal_known=True)
    assert fields["pahf_v2_absolute_loss_db"] == pytest.approx(2.5)
    assert fields["pahf_v2_relative_penalty"] == pytest.approx(0.4)
    assert fields["pahf_v2_tail_loss_db"] == pytest.approx(4.0)
    assert fields["pahf_v2_dynamic_excess_db"] == pytest.approx(1.5)
    assert fields["pahf_v2_static"] == pytest.approx(2.9)
    assert fields["pahf_v2"] == pytest.approx(4.4)
    assert fields["pahf_v2"] == pytest.approx(max(2.5, 4.0) + 0.4)
    assert fields["pahf_v2_origin"] == "temporal"
    huge = pahf_v2_fields(-40.0, 15.0, -55.0, temporal_known=True)
    assert huge["pahf_v2_absolute_loss_db"] == pytest.approx(40.0)
    assert huge["pahf_v2_dynamic_excess_db"] == pytest.approx(15.0)
    assert huge["pahf_v2"] == pytest.approx(70.0)
    positive = pahf_v2_fields(0.2, 0.0, 0.4, temporal_known=True)
    assert positive["pahf_v2_absolute_loss_db"] == 0.0
    assert positive["pahf_v2_tail_loss_db"] == 0.0
    assert positive["pahf_v2_dynamic_excess_db"] == 0.0
    assert positive["pahf_v2"] == 0.0
    missing = pahf_v2_fields(-2.0, 0.5, None, temporal_known=False)
    assert missing["pahf_v2_static"] == pytest.approx(2.5)
    assert missing["pahf_v2"] is None
    assert missing["pahf_v2_dynamic_excess_db"] is None
    assert missing["pahf_v2_tail_loss_db"] is None
    assert missing["pahf_v2_origin"] == "derived_static"
    fallback = pahf_v2_fields(-2.0, 0.5, None, temporal_known=True)
    assert fallback["pahf_v2"] == pytest.approx(2.5)
    assert fallback["pahf_v2_dynamic_excess_db"] is None
    assert fallback["pahf_v2_origin"] == "static_fallback"


def test_hf_delta_percentiles_keep_the_worse_tail_at_p10_and_drop_invalid_windows():
    stats = hf_delta_window_distribution([-4.0, -4.0, -1.0, 0.0, 0.0], observed=8, valid=5)
    assert stats["mono_hf_delta_window_count"] == 8
    assert stats["mono_hf_delta_window_valid_count"] == 5
    assert stats["mono_hf_delta_window_p10_db"] == pytest.approx(-4.0)
    assert stats["mono_hf_delta_window_median_db"] == pytest.approx(-1.0)
    assert stats["mono_hf_delta_window_p10_db"] < stats["mono_hf_delta_window_median_db"]
    assert stats["mono_hf_delta_window_iqr_db"] == pytest.approx(
        stats["mono_hf_delta_window_p75_db"] - stats["mono_hf_delta_window_p25_db"]
    )
    assert stats["mono_hf_delta_window_method_version"] == "1"
    empty = hf_delta_window_distribution([], observed=3, valid=0)
    assert empty["mono_hf_delta_window_valid_count"] == 0
    assert empty["mono_hf_delta_window_p10_db"] is None
    assert empty["mono_hf_delta_window_min_db"] is None
    assert empty["mono_hf_delta_window_median_db"] is None


def test_uniform_broadband_loss_no_longer_collapses_when_hf_core_is_flat():
    fold = _report([-2.0] * 7, [12.0] * 7)
    assert fold["mono_hf_minus_core_db"] == pytest.approx(0.0, abs=1e-9)
    assert fold["pahf"] == pytest.approx(0.0, abs=1e-12)
    assert fold["mono_hf_delta_db"] == pytest.approx(-2.0, abs=1e-9)
    assert fold["pahf_v2_absolute_loss_db"] == pytest.approx(2.0, abs=1e-9)
    assert fold["pahf_v2_relative_penalty"] == pytest.approx(0.0, abs=1e-12)
    assert fold["pahf_v2_static"] == pytest.approx(2.0, abs=1e-9)
    assert fold["pahf_v2_dynamic_excess_db"] is None
    assert fold["pahf_v2"] == pytest.approx(fold["pahf_v2_static"])
    assert fold["pahf_v2_origin"] == "static_fallback"
    assert fold["pahf_version"] == "1"


def test_preferential_hf_loss_keeps_the_version_1_penalty_inside_version_2():
    fold = _report([-0.2, -0.2, -0.3, -0.3, -1.2, -3.0, -3.0], [10.0] * 7)
    assert fold["pahf"] > 0.5
    assert fold["pahf_v2_absolute_loss_db"] > 2.0
    assert fold["pahf_v2_relative_penalty"] == pytest.approx(fold["pahf"])
    assert fold["pahf_v2_static"] == pytest.approx(fold["pahf_v2_absolute_loss_db"] + fold["pahf"])
    assert fold["pahf_v2_static"] > fold["pahf_v2_absolute_loss_db"]


def test_burning_in_love_shape_stays_above_zero_when_version_1_does_not():
    fold = _report(
        [-2.30, -2.30, -2.30, -2.30, -2.20, -2.10, -2.45],
        [8.0] * 7,
        hypothesis=[{"name": "high", "low_hz": 6000.0, "high_hz": 20000.0, "mono_retention_percent": 60.8}],
    )
    expected = 10.0 * math.log10((10 ** (-2.10 / 10.0) + 10 ** (-2.45 / 10.0)) / 2.0)
    assert fold["mono_hf_delta_db"] == pytest.approx(expected, abs=1e-9)
    assert fold["mono_retention_above_6k_pct"] == 60.8
    assert fold["pahf"] == pytest.approx(0.0, abs=1e-6)
    assert fold["pahf_v2_absolute_loss_db"] > 2.0
    assert fold["pahf_v2_static"] > 2.0
    assert fold["pahf_v2"] >= fold["pahf_v2_static"]
    assert fold["pahf_version"] == "1"
    from mscope.ui.formatting import _pahf_v2_lines

    text = "\n".join(_pahf_v2_lines(fold))
    assert "PAHF v2" in text
    assert "full score" in text
    assert "absolute HF loss A" in text
    assert "PAHF v2 dB" not in text


def test_choosin_texas_shapes_stay_small_and_do_not_follow_stereo_width():
    intro = _report(
        [-0.45, -0.45, -0.43, -0.43, -0.40, -0.53, -0.23],
        [4, 5, 6, 8, 10, 8, 6],
    )
    chorus = _report(
        [-0.90, -0.85, -0.80, -0.74, -0.50, -0.68, -0.45],
        [8, 12, 18, 24, 40, 14, 12],
    )
    burning = _report([-2.30, -2.30, -2.30, -2.30, -2.20, -2.10, -2.45], [8.0] * 7)
    for fold in (intro, chorus):
        assert fold["pahf"] == pytest.approx(0.0, abs=0.05)
        assert fold["pahf_v2_absolute_loss_db"] > 0.2
        assert fold["pahf_v2_static"] < 1.2
        assert fold["pahf_v2_static"] < burning["pahf_v2_static"] / 2.0
    assert chorus["bands"][4]["side_percent"] > intro["bands"][4]["side_percent"]
    assert chorus["pahf_v2_static"] < 1.2


def test_flat_mono_audio_stays_near_zero_including_the_dynamic_term():
    left = _broadband(4.0)
    right = left.copy()
    fold = _stream(left, right, _pcm_config(), None)
    assert fold["pahf"] == pytest.approx(0.0, abs=0.05)
    assert fold["mono_hf_delta_db"] == pytest.approx(0.0, abs=0.15)
    assert fold["pahf_v2_absolute_loss_db"] == pytest.approx(0.0, abs=0.15)
    assert fold["pahf_v2_dynamic_excess_db"] == pytest.approx(0.0, abs=0.15)
    assert fold["pahf_v2"] == pytest.approx(0.0, abs=0.2)
    assert fold["pahf_v2_origin"] == "temporal"


def test_uniform_audio_loss_is_carried_by_absolute_loss_not_version_1():
    left = _broadband(6.0)
    right = left * _channel_ratio(-2.0)
    fold = _stream(left, right, _pcm_config(), 4096)
    assert abs(fold["mono_hf_minus_core_db"]) < 0.35
    assert fold["pahf"] < 0.2
    assert fold["pahf_v2_absolute_loss_db"] == pytest.approx(2.0, abs=0.45)
    assert fold["pahf_v2_static"] > 1.5
    assert fold["pahf_v2"] >= fold["pahf_v2_static"] - 1e-9
    assert fold["pahf_v2_origin"] == "temporal"
    assert fold["pahf_version"] == "1"


def test_dynamic_regimes_raise_the_full_score_above_the_static_score():
    loss_l, loss_r = _hf_pair(6.0, loss_db=-4.0)
    safe_l, safe_r = _hf_pair(6.0, loss_db=0.0)
    fold = _stream(np.concatenate([loss_l, safe_l]), np.concatenate([loss_r, safe_r]), _pcm_config(), 777)
    assert fold["pahf_v2_absolute_loss_db"] < 3.6
    assert fold["mono_hf_delta_window_p10_db"] < fold["mono_hf_delta_db"] - 0.4
    assert fold["pahf_v2_tail_loss_db"] > fold["pahf_v2_absolute_loss_db"]
    assert fold["pahf_v2_dynamic_excess_db"] > 0.2
    assert fold["pahf_v2"] == pytest.approx(
        fold["pahf_v2_absolute_loss_db"] + fold["pahf_v2_relative_penalty"] + fold["pahf_v2_dynamic_excess_db"]
    )
    assert fold["pahf_v2"] > fold["pahf_v2_static"]
    assert fold["pahf_v2_origin"] == "temporal"


def test_amplitude_dynamics_and_stereo_width_do_not_raise_the_score(tmp_path):
    quiet = _broadband(6.0, 0.004)
    loud = _broadband(6.0, 0.35)
    dynamic = np.concatenate([quiet, loud])
    engine = StreamingAnalyzer(_loud_config(), RATE, measure_loudness_true_peak=False)
    engine.process(dynamic, dynamic.copy())
    report = engine.build_report({"kind": "test", "decoder": "test", "path": None, "sha256": None})
    fold = report["mono_fold"]
    assert report["analysis"]["crest_factor_db"] > 10.0
    assert report["loudness"]["lra_lu"] > 5.0
    assert fold["pahf_v2"] == pytest.approx(0.0, abs=0.2)
    assert fold["pahf_v2_dynamic_excess_db"] == pytest.approx(0.0, abs=0.2)

    left, right = _wide_mono_safe(5.0)
    path = tmp_path / "wide.wav"
    write_stereo(path, left, right)
    wide = _stream(left, right, _pcm_config(), None)
    filed = analyze_file(path, _pcm_config())
    assert filed["analysis"]["side_percent"] > 25.0
    assert wide["mono_hf_delta_db"] == pytest.approx(0.0, abs=0.4)
    assert wide["pahf_v2"] < 0.4
    assert filed["mono_fold"]["pahf_v2"] == pytest.approx(wide["pahf_v2"], abs=1e-6)


def test_silence_stays_out_of_the_hf_delta_distribution_and_a_short_file_says_so(tmp_path):
    loss_l, loss_r = _hf_pair(4.0, loss_db=-4.0)
    silence = np.zeros(loss_l.shape[0])
    mixed = _stream(np.concatenate([loss_l, silence]), np.concatenate([loss_r, silence]), _pcm_config(), 4096)
    assert mixed["mono_hf_delta_window_count"] > mixed["mono_hf_delta_window_valid_count"]
    assert mixed["mono_hf_delta_window_valid_count"] > 0
    assert mixed["mono_hf_delta_window_p10_db"] < -1.0
    assert mixed["mono_hf_delta_window_median_db"] != pytest.approx(0.0, abs=0.2)

    path = tmp_path / "short.wav"
    write_stereo(path, *_split(_broadband(1.0)))
    # The short file is mono, so absolute loss is about zero, but the origin is still explicit.
    mono_short = analyze_file(path, _pcm_config())["mono_fold"]
    assert mono_short["mono_hf_delta_window_count"] == 0
    assert mono_short["mono_hf_delta_window_p10_db"] is None
    assert mono_short["pahf_v2_dynamic_excess_db"] is None
    assert mono_short["pahf_v2_tail_loss_db"] is None
    assert mono_short["pahf_v2_origin"] == "static_fallback"
    assert mono_short["pahf_v2"] == mono_short["pahf_v2_static"]

    loss_path = tmp_path / "short-loss.wav"
    write_stereo(loss_path, *_hf_pair(1.0, loss_db=-4.0))
    short = analyze_file(loss_path, _pcm_config())["mono_fold"]
    assert short["pahf_v2_static"] > 1.0
    assert short["pahf_v2"] == short["pahf_v2_static"]
    assert short["pahf_v2_origin"] == "static_fallback"
    assert short["mono_hf_delta_window_valid_count"] == 0


def test_file_batch_and_stream_agree(tmp_path):
    left, right = _hf_pair(6.0, loss_db=-4.0)
    path = tmp_path / "same.wav"
    write_stereo(path, left, right)
    config = _pcm_config()
    streamed = _stream(left, right, config, None)
    pieces = _stream(left, right, config, 1000)
    irregular = _stream(left, right, config, 777)
    filed = analyze_file(path, config)["mono_fold"]
    root = tmp_path / "Audio"
    root.mkdir()
    write_stereo(root / "same.wav", left, right)
    batch = run_batch(root, config, workers=1, recursive=False)
    saved = analyze_file(root / "same.wav", config)["mono_fold"]
    assert batch["results"][0]["action"] == "NEW"
    for other in (pieces, irregular, filed, saved):
        for key in (
            "mono_hf_delta_db",
            "pahf",
            "pahf_v2",
            "pahf_v2_static",
            "pahf_v2_absolute_loss_db",
            "pahf_v2_relative_penalty",
            "pahf_v2_dynamic_excess_db",
            "pahf_v2_tail_loss_db",
            "mono_hf_delta_window_count",
            "mono_hf_delta_window_valid_count",
            "mono_hf_delta_window_p10_db",
            "mono_hf_delta_window_median_db",
            "mono_retention_above_6k_pct",
        ):
            if streamed[key] is None or other[key] is None:
                assert streamed[key] is None and other[key] is None
            else:
                assert other[key] == pytest.approx(streamed[key], abs=1e-6, rel=1e-6)
        assert other["pahf_v2_origin"] == streamed["pahf_v2_origin"]
        assert other["pahf_version"] == "1"
    from mscope.analysis.aggregate import slim_report
    from mscope.reports.summary import _file_row

    report = analyze_file(path, config)
    slim = slim_report(report)
    row = _file_row(slim, {}, {})
    for key in (
        "pahf_v2",
        "pahf_v2_static",
        "pahf_v2_absolute_loss_db",
        "pahf_v2_relative_penalty",
        "pahf_v2_dynamic_excess_db",
        "pahf_v2_tail_loss_db",
        "mono_hf_delta_db",
        "mono_retention_above_6k_pct",
        "mono_hf_delta_window_p10_db",
        "mono_hf_delta_window_median_db",
        "mono_hf_delta_window_valid_count",
    ):
        assert slim[key] == report["mono_fold"][key]
        assert row[key] == slim[key]


def test_old_records_derive_static_fields_without_inventing_the_tail(tmp_path):
    root = tmp_path / "Audio"
    root.mkdir()
    write_stereo(root / "song.wav", *_split(_broadband(1.2)))
    config = _pcm_config()
    run_batch(root, config, workers=1, recursive=False)
    report_path = root / "mscope" / "song.wav.mscope.json"
    import json

    report = json.loads(report_path.read_text(encoding="utf-8"))
    fold = report["mono_fold"]
    preserved = fold["pahf"]
    for key in list(fold):
        if key.startswith("pahf_v2") or key.startswith("mono_hf_delta_window"):
            fold.pop(key)
    report_path.write_text(json.dumps(report), encoding="utf-8")
    decision = decide(root / "song.wav", report_path, config, None)
    assert decision.action == "SKIP"
    assert classify_pahf_v2(fold) == "DERIVE"
    derived = derive_pahf_v2(report)
    derived_fold = derived["mono_fold"]
    assert derived_fold["pahf"] == preserved
    assert derived_fold["pahf_version"] == "1"
    assert derived_fold["pahf_v2_static"] == pytest.approx(
        derived_fold["pahf_v2_absolute_loss_db"] + derived_fold["pahf_v2_relative_penalty"]
    )
    assert derived_fold["pahf_v2"] is None
    assert derived_fold["pahf_v2_dynamic_excess_db"] is None
    assert derived_fold["pahf_v2_tail_loss_db"] is None
    assert derived_fold["pahf_v2_origin"] == "derived_static"
    assert "mono_hf_delta_window_p10_db" not in derived_fold
    assert classify_pahf_v2(derived_fold) == "SOURCE_REQUIRED"
    long_left, long_right = _hf_pair(4.0, loss_db=-3.0)
    complete = _stream(long_left, long_right, config, None)
    assert classify_pahf_v2(complete) == "COMPLETE"
    refreshed = dict(complete)
    refresh_pahf_v2(refreshed)
    assert refreshed["pahf"] == complete["pahf"]
    assert refreshed["pahf_v2"] == pytest.approx(complete["pahf_v2"])


def test_silence_blanks_pahf2_and_the_next_track_starts_clean():
    from tests.test_fold import _live_snapshot

    loss_l, loss_r = _hf_pair(4.0, loss_db=-4.0)
    silence = np.zeros(int(3.5 * RATE))
    snap = _live_snapshot(np.concatenate([loss_l, silence]), np.concatenate([loss_r, silence]))
    text = render_text(snap, width=120)
    assert "PAHF2 —" in text
    assert "STATIC —" in text
    assert "DYN —" in text
    assert snap["mono_fold_programme"].get("pahf") is None
    assert snap["mono_fold"].get("pahf") is None

    config = _pcm_config()
    live = StreamingAnalyzer(config, RATE, measure_loudness_true_peak=False, follow_track_boundary=True)
    live.process(loss_l, loss_r)
    first = live.programme_mono_fold()
    assert first["pahf_v2"] > 0.5
    live.process(np.zeros(int(2.4 * RATE)), np.zeros(int(2.4 * RATE)))
    held = live.programme_mono_fold()
    assert held["pahf_v2"] == pytest.approx(first["pahf_v2"], abs=0.05)
    flat = _broadband(4.0)
    live.process(flat, flat.copy())
    restarted = live.programme_mono_fold()
    assert restarted["pahf_v2"] == pytest.approx(0.0, abs=0.3)
    assert restarted["pahf"] == pytest.approx(0.0, abs=0.15)

    paused = StreamingAnalyzer(config, RATE, measure_loudness_true_peak=False, follow_track_boundary=True)
    paused.process(loss_l, loss_r)
    paused.process(np.zeros(int(RATE)), np.zeros(int(RATE)))
    paused.process(loss_l, loss_r)
    assert paused.programme_mono_fold()["mono_hf_delta_window_valid_count"] > 4

    filed = StreamingAnalyzer(config, RATE, measure_loudness_true_peak=False)
    filed.process(loss_l, loss_r)
    filed.process(np.zeros(int(2.4 * RATE)), np.zeros(int(2.4 * RATE)))
    filed.process(flat, flat.copy())
    assert filed.programme_mono_fold()["pahf_v2"] > restarted["pahf_v2"] + 0.4


def test_live_line_keeps_version_1_and_adds_the_session_score():
    state = {
        "header": "fold",
        "elapsed": 4.0,
        "status": "LIVE",
        "bands": [],
        "flags": [],
        "mono_fold": {
            "pahf": 0.00,
            "mono_hf_minus_core_db": 0.03,
            "mono_fold_slope_db_per_oct": -0.01,
            "mono_fold_slope_r2": 0.01,
            "mono_hf_delta_db": -0.56,
            "mono_retention_above_6k_pct": 88.2,
        },
        "mono_fold_programme": {
            "pahf": 0.00,
            "pahf_v2": 0.62,
            "pahf_v2_static": 0.54,
            "pahf_v2_dynamic_excess_db": 0.08,
            "pahf_v2_absolute_loss_db": 0.54,
            "pahf_v2_relative_penalty": 0.00,
            "pahf_v2_tail_loss_db": 0.62,
            "mono_hf_delta_db": -0.48,
            "mono_hf_delta_window_p10_db": -0.71,
            "mono_hf_delta_window_valid_count": 4,
            "mono_retention_above_6k_pct": 87.9,
        },
        "fold_detail": True,
    }
    wide = render_text(state, width=120)
    assert "PAHF NOW 0.00" in wide
    assert "HF-Core +0.03 dB" in wide
    assert "PAHF2 0.62 PROVISIONAL  n=4" in wide
    assert "PAHF2 INT" not in wide
    assert "STATIC 0.54" in wide
    assert "DYN 0.08" in wide
    assert "HFΔ NOW -0.56 dB" in wide
    assert "INT -0.48 dB" in wide
    assert "HF RET 88%" in wide
    assert "A 0.54" in wide
    assert "D 0.08" in wide
    assert "p10 -0.71 dB" in wide
    assert "n=4" in wide
    settled = {
        **state,
        "mono_fold_programme": {**state["mono_fold_programme"], "mono_hf_delta_window_valid_count": 30},
    }
    settled_text = render_text(settled, width=120)
    assert "PAHF2 0.62  n=30" in settled_text
    assert "PROVISIONAL" not in settled_text
    hidden = dict(state)
    hidden["fold_detail"] = False
    quiet = render_text(hidden, width=120)
    assert "PAHF2 0.62" in quiet
    assert "PAHF2 INT" not in quiet
    assert "A 0.54" not in quiet
    narrow = render_text(state, width=80)
    assert "PAHF2" not in narrow
    assert "PAHF 0.00" in narrow


def _broadband(seconds: float, amp: float = 0.12) -> np.ndarray:
    count = int(round(seconds * RATE))
    time_axis = np.arange(count) / RATE
    signal = np.zeros(count)
    for hz, scale in (
        (50.0, 0.35),
        (120.0, 0.5),
        (350.0, 0.7),
        (1000.0, 1.0),
        (2500.0, 0.75),
        (4500.0, 0.55),
        (9000.0, 0.4),
        (15000.0, 0.28),
    ):
        signal += amp * scale * np.sin(2.0 * math.pi * hz * time_axis)
    return signal


def _split(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return signal, signal.copy()


def _channel_ratio(delta_db: float) -> float:
    """Right/left gain whose constant fold-down is ``delta_db``."""
    ratio = 10.0 ** (delta_db / 10.0)
    # (1 + k)^2 / (2 (1 + k^2)) = ratio, and the smaller root keeps both channels positive.
    # k^2 * (1 - 2 ratio) + 2 k + (1 - 2 ratio) = 0
    a = 1.0 - 2.0 * ratio
    discriminant = 4.0 - 4.0 * a * a
    return float((-2.0 + math.sqrt(discriminant)) / (2.0 * a))


def _hf_pair(seconds: float, *, loss_db: float) -> tuple[np.ndarray, np.ndarray]:
    count = int(round(seconds * RATE))
    time_axis = np.arange(count) / RATE
    core = 0.18 * np.sin(2.0 * math.pi * 1000.0 * time_axis) + 0.1 * np.sin(2.0 * math.pi * 400.0 * time_axis)
    presence = 0.06 * np.sin(2.0 * math.pi * 3500.0 * time_axis)
    hf = 0.07 * np.sin(2.0 * math.pi * 9000.0 * time_axis) + 0.045 * np.sin(2.0 * math.pi * 14000.0 * time_axis)
    if loss_db >= -1e-9:
        side_scale = 0.0
    else:
        ratio = 10.0 ** (loss_db / 10.0)
        side_scale = math.sqrt(max(0.0, 1.0 / ratio - 1.0))
    side = side_scale * hf
    mid = core + presence + hf
    return mid + side, mid - side


def _wide_mono_safe(seconds: float) -> tuple[np.ndarray, np.ndarray]:
    count = int(round(seconds * RATE))
    time_axis = np.arange(count) / RATE
    core = 0.12 * np.sin(2.0 * math.pi * 1000.0 * time_axis) + 0.08 * np.sin(2.0 * math.pi * 400.0 * time_axis)
    hf = 0.06 * np.sin(2.0 * math.pi * 9000.0 * time_axis) + 0.04 * np.sin(2.0 * math.pi * 14000.0 * time_axis)
    wide = 0.26 * np.sin(2.0 * math.pi * 3000.0 * time_axis)
    return core + hf + wide, core + hf - wide


def _loud_config():
    from mscope.models.config import AnalysisConfig

    return AnalysisConfig(fft_size=2048, lufs=True, true_peak=False, include_timeline=False, experimental_index=False)
