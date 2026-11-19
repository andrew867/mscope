import math

import numpy as np
import pytest

from mscope.capture.ring_buffer import RingBuffer
from mscope.dsp.correlation import correlation, series_stats
from mscope.dsp.energy import EnergyAccumulator, stereo_metrics
from mscope.dsp.loudness import LoudnessMeter
from mscope.dsp.matrix import as_stereo, mid_side
from mscope.dsp.numbers import sanitize
from mscope.dsp.spectrum import WelchAccumulator, measure_band
from mscope.models.config import AnalysisConfig


def test_mid_side_identity_on_random_audio():
    rng = np.random.default_rng(7)
    audio = rng.normal(scale=0.2, size=(5000, 2))
    left, right, mode = as_stereo(audio)
    assert mode == "stereo"
    accumulator = EnergyAccumulator(1e-4, 0.999)
    accumulator.push(left, right)
    assert accumulator.identity_ok()
    energy = accumulator.mean_squares()
    assert energy["sum"] == pytest.approx(4.0 * energy["mid"], rel=1e-12, abs=1e-15)
    assert energy["diff"] == pytest.approx(4.0 * energy["side"], rel=1e-12, abs=1e-15)
    metrics = stereo_metrics(accumulator)
    assert metrics["mid_percent"] + metrics["side_percent"] == pytest.approx(100.0)


def test_mono_and_antiphase_and_silence():
    tone = np.sin(np.linspace(0, 40.0, 4000))
    mono = EnergyAccumulator(1e-6, 0.999)
    mono.push(tone, tone)
    mono_metrics = stereo_metrics(mono)
    assert mono_metrics["mid_percent"] == pytest.approx(100.0)
    assert mono_metrics["side_percent"] == pytest.approx(0.0, abs=1e-12)
    assert correlation(tone, tone) == pytest.approx(1.0)

    anti = EnergyAccumulator(1e-6, 0.999)
    anti.push(tone, -tone)
    anti_metrics = stereo_metrics(anti)
    assert anti_metrics["mid_percent"] == pytest.approx(0.0, abs=1e-12)
    assert anti_metrics["side_percent"] == pytest.approx(100.0)
    assert correlation(tone, -tone) == pytest.approx(-1.0)
    assert anti_metrics["side_mid_db"] is None

    silent = EnergyAccumulator(1e-6, 0.999)
    silent.push(np.zeros(100), np.zeros(100))
    silent_metrics = stereo_metrics(silent)
    assert silent_metrics["silent"] is True
    assert silent_metrics["mid_percent"] is None
    assert silent_metrics["side_mid_db"] is None
    assert correlation(np.zeros(10), np.ones(10)) is None


def test_normalized_matrix_is_half_the_raw_sum():
    left = np.array([1.0, -0.5, 0.25])
    right = np.array([0.5, 0.5, -0.25])
    mid, side = mid_side(left, right)
    np.testing.assert_allclose(mid, (left + right) / 2.0)
    np.testing.assert_allclose(side, (left - right) / 2.0)


def test_streaming_welch_matches_one_shot_and_places_a_sine():
    sample_rate = 48000
    seconds = np.arange(sample_rate) / sample_rate
    left = np.sin(2.0 * np.pi * 1000.0 * seconds)
    right = left.copy()
    whole = WelchAccumulator(sample_rate, 2048, 1024, "hann")
    whole.push(left, right)
    chunked = WelchAccumulator(sample_rate, 2048, 1024, "hann")
    for start in range(0, left.size, 300):
        chunked.push(left[start : start + 300], right[start : start + 300])
    whole.finish()
    chunked.finish()
    assert whole.spectra() is not None
    np.testing.assert_allclose(whole.spectra().mid, chunked.spectra().mid, rtol=1e-10, atol=1e-12)
    band = measure_band(whole.spectra(), "mid", 500.0, 2000.0, "mid")
    air = measure_band(whole.spectra(), "air", 12000.0, 20000.0, "air")
    assert band["mid_percent"] == pytest.approx(100.0, abs=0.1)
    assert band["mono_retention_percent"] == pytest.approx(band["mid_percent"])
    assert air["mid_percent"] is None


def test_correlation_stats_and_json_sanitize():
    stats = series_stats([1.0, 0.2, -0.4, None, 0.0])
    assert stats["minimum"] == -0.4
    assert stats["percent_below_zero"] == pytest.approx(25.0)
    assert stats["defined"] == 4
    payload = sanitize({"value": math.nan, "big": math.inf, "nested": [np.float64(1.5)]})
    assert payload == {"value": None, "big": None, "nested": [1.5]}


def test_lufs_tracks_amplitude_and_rejects_subsonic():
    sample_rate = 48000
    seconds = np.arange(sample_rate * 2) / sample_rate
    quiet = 0.1 * np.sin(2.0 * np.pi * 997.0 * seconds)
    loud = quiet * 2.0
    low = 0.1 * np.sin(2.0 * np.pi * 30.0 * seconds)

    def measure(signal: np.ndarray) -> float:
        meter = LoudnessMeter(sample_rate)
        meter.push(signal, signal)
        value = meter.summary()["integrated_lufs"]
        assert value is not None
        return value

    quiet_lufs = measure(quiet)
    loud_lufs = measure(loud)
    low_lufs = measure(low)
    assert loud_lufs - quiet_lufs == pytest.approx(20.0 * math.log10(2.0), abs=0.05)
    assert low_lufs < quiet_lufs - 3.0


def test_ring_buffer_order_and_overrun():
    ring = RingBuffer(8, 1)
    ring.write(np.arange(5, dtype=np.float32))
    first = ring.read(3, timeout=0)
    assert first[:, 0].tolist() == [0.0, 1.0, 2.0]
    ring.write(np.arange(10, 16, dtype=np.float32))
    assert ring.overruns == 0
    remaining = ring.read(8, timeout=0)
    assert remaining[:, 0].tolist() == [3.0, 4.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0]

    filled = RingBuffer(8, 1)
    filled.write(np.arange(8, dtype=np.float32))
    filled.write(np.array([8, 9, 10], dtype=np.float32))
    assert filled.overruns == 1
    kept = filled.read(8, timeout=0)
    assert kept[:, 0].tolist() == [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]

    late = RingBuffer(32, 1)
    late.write(np.arange(20, dtype=np.float32))
    assert late.drop_excess(5) == 15
    assert late.overruns == 1
    assert late.drop_excess(5) == 0
    assert late.overruns == 1
    newest = late.read(5, timeout=0)
    assert newest[:, 0].tolist() == [15.0, 16.0, 17.0, 18.0, 19.0]


def test_config_hash_is_stable_and_sensitive():
    first = AnalysisConfig()
    second = AnalysisConfig()
    assert first.hash() == second.hash()
    changed = AnalysisConfig(fft_size=4096)
    assert changed.hash() != first.hash()
    assert len(first.hash()) == 64
