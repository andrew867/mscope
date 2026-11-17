"""Capture errors and the source interface used by the realtime worker."""

from __future__ import annotations

from typing import Protocol

from mscope.capture.ring_buffer import RingBuffer


class CaptureError(Exception):
    """A capture device could not be opened."""


class AudioSource(Protocol):
    sample_rate: int
    channels: int
    description: str
    host_api: str
    kind: str

    def probe(self) -> None:
        """Resolve rate, channels, and a human description without starting the callback."""

    def start(self, ring: RingBuffer) -> None:
        """Begin capture. The callback may only write into the ring."""

    def stop(self) -> None:
        """Stop capture and release the device."""
