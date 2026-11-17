"""Synthetic stereo signals for tests."""

from __future__ import annotations

import numpy as np
import soundfile as sf


def timebase(seconds: float, sample_rate: int = 48000) -> np.ndarray:
    return np.arange(int(round(seconds * sample_rate))) / sample_rate


def sine(frequency: float, seconds: float, amplitude: float = 0.5, sample_rate: int = 48000) -> np.ndarray:
    return amplitude * np.sin(2.0 * np.pi * frequency * timebase(seconds, sample_rate))


def write_stereo(path, left: np.ndarray, right: np.ndarray, sample_rate: int = 48000) -> None:
    audio = np.column_stack((left, right)).astype(np.float64)
    sf.write(path, audio, sample_rate, subtype="FLOAT")


def mono_bass(path, seconds: float = 2.0, sample_rate: int = 48000) -> None:
    tone = sine(100.0, seconds, 0.4, sample_rate)
    write_stereo(path, tone, tone, sample_rate)


def antiphase_bass(path, seconds: float = 2.0, sample_rate: int = 48000) -> None:
    tone = sine(100.0, seconds, 0.4, sample_rate)
    write_stereo(path, tone, -tone, sample_rate)


def wide_highs(path, seconds: float = 2.0, sample_rate: int = 48000) -> None:
    t = timebase(seconds, sample_rate)
    mid = (
        0.2 * np.sin(2.0 * np.pi * 100.0 * t)
        + 0.2 * np.sin(2.0 * np.pi * 1000.0 * t)
        + 0.2 * np.sin(2.0 * np.pi * 3000.0 * t)
    )
    side = 0.08 * np.sin(2.0 * np.pi * 10000.0 * t)
    write_stereo(path, mid + side, mid - side, sample_rate)
