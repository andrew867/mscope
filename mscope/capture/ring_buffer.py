"""Bounded ring buffer between the audio callback and the DSP worker.

Live capture can drop the oldest audio when analysis falls behind, and it
counts that as an overrun. Offline file and batch analysis do not use this
buffer: they block on the decoder and measure every sample.
"""

from __future__ import annotations

import threading
import time

import numpy as np


class RingBuffer:
    def __init__(self, capacity: int, channels: int) -> None:
        if capacity < 1:
            raise ValueError("Ring capacity must be positive")
        if channels < 1:
            raise ValueError("Ring channels must be positive")
        self.capacity = int(capacity)
        self.channels = int(channels)
        self.data = np.zeros((self.capacity, self.channels), dtype=np.float32)
        self._write = 0
        self._read = 0
        self._size = 0
        self.overruns = 0
        self.status_count = 0
        self._lock = threading.Lock()
        self._event = threading.Event()

    def __len__(self) -> int:
        with self._lock:
            return self._size

    def write(self, block: np.ndarray) -> None:
        """Copy samples into the ring. Drops the oldest audio if the ring is full."""
        audio = np.asarray(block, dtype=np.float32)
        if audio.ndim == 1:
            audio = audio[:, None]
        if audio.shape[1] != self.channels:
            if audio.shape[1] > self.channels:
                audio = audio[:, : self.channels]
            else:
                padded = np.zeros((audio.shape[0], self.channels), dtype=np.float32)
                padded[:, : audio.shape[1]] = audio
                audio = padded
        count = int(audio.shape[0])
        if count <= 0:
            return
        with self._lock:
            if count >= self.capacity:
                if count > self.capacity or self._size:
                    self.overruns += 1
                audio = np.ascontiguousarray(audio[-self.capacity :])
                count = int(audio.shape[0])
                self._write = 0
                self._read = 0
                self._size = 0
            free = self.capacity - self._size
            if count > free:
                drop = count - free
                self._read = (self._read + drop) % self.capacity
                self._size -= drop
                self.overruns += 1
            first = min(count, self.capacity - self._write)
            self.data[self._write : self._write + first] = audio[:first]
            remain = count - first
            if remain:
                self.data[:remain] = audio[first:]
            self._write = (self._write + count) % self.capacity
            self._size += count
            self._event.set()

    def drop_excess(self, keep: int) -> int:
        """Drop the oldest samples until at most ``keep`` remain.

        One overrun is counted for the discard, not one per sample. A live
        meter uses this so a slow screen cannot sit on several seconds of
        audio that already happened.
        """
        keep = max(0, int(keep))
        with self._lock:
            extra = self._size - keep
            if extra <= 0:
                return 0
            self._read = (self._read + extra) % self.capacity
            self._size = keep
            self.overruns += 1
            if self._size == 0:
                self._event.clear()
            else:
                self._event.set()
            return extra

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"overruns": self.overruns, "status_count": self.status_count, "size": self._size}

    def note_status(self) -> None:
        with self._lock:
            self.status_count += 1

    def read(self, count: int, timeout: float | None = None) -> np.ndarray | None:
        if count < 1 or count > self.capacity:
            raise ValueError("Read size must fit in the ring")
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                if self._size >= count:
                    out = np.empty((count, self.channels), dtype=np.float32)
                    first = min(count, self.capacity - self._read)
                    out[:first] = self.data[self._read : self._read + first]
                    remain = count - first
                    if remain:
                        out[first:] = self.data[:remain]
                    self._read = (self._read + count) % self.capacity
                    self._size -= count
                    if self._size == 0:
                        self._event.clear()
                    return out.copy()
            if timeout == 0:
                return None
            remaining = 0.05 if deadline is None else deadline - time.monotonic()
            if remaining <= 0:
                return None
            self._event.wait(min(0.05, remaining))
