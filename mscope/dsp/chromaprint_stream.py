"""Chromaprint fingerprints from the PCM already being analyzed.

This wraps libchromaprint. It does not implement a perceptual hash. If the
shared library is missing, analysis continues and the recording fingerprint
is left empty.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import sys
import threading
from ctypes import POINTER, c_char_p, c_int, c_int16, c_uint32, c_void_p
from ctypes.util import find_library
from pathlib import Path

import numpy as np

# CHROMAPRINT_ALGORITHM_TEST2, which is CHROMAPRINT_ALGORITHM_DEFAULT.
CHROMAPRINT_ALGORITHM = 1
_LIBRARY_NAMES = {
    "win32": ("chromaprint.dll", "libchromaprint.dll"),
    "darwin": ("libchromaprint.dylib", "libchromaprint.1.dylib"),
    "linux": ("libchromaprint.so.1", "libchromaprint.so"),
}
_library = None
_load_error: str | None = None
_loaded = False
# chromaprint_new/free are not reentrant on FFTW builds. This package's
# Linux library is not one of those, but a Windows build may be.
_api_lock = threading.Lock()


def library_names(platform: str) -> tuple[str, ...]:
    if platform == "win32":
        return _LIBRARY_NAMES["win32"]
    if platform == "darwin":
        return _LIBRARY_NAMES["darwin"]
    return _LIBRARY_NAMES["linux"]


def library_candidates(
    platform: str,
    environ_path: str,
    fpcalc: str | None,
    found: str | None,
    executable: str,
) -> list[str]:
    """Paths to try, in order. Windows looks for chromaprint.dll, not a macOS dylib."""
    names = library_names(platform)
    ordered: list[str] = []

    def add(value: str | None) -> None:
        if value and value not in ordered and _name_matches_platform(value, platform):
            ordered.append(value)

    add(found)
    if platform == "linux":
        for directory in ("/usr/lib", "/usr/lib64", "/lib", "/lib64", "/usr/local/lib"):
            for name in names:
                add(str(Path(directory) / name))
    if platform == "win32":
        directories = []
        if fpcalc:
            directories.append(str(Path(fpcalc).resolve().parent))
        directories.extend(piece for piece in environ_path.split(os.pathsep) if piece)
        if executable:
            directories.append(str(Path(executable).resolve().parent))
        for directory in directories:
            for name in names:
                add(str(Path(directory) / name))
    for name in names:
        add(name)
    return ordered


def _name_matches_platform(name: str, platform: str) -> bool:
    lower = name.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if platform == "win32":
        return lower.endswith(".dll")
    if platform == "darwin":
        return lower.endswith(".dylib")
    return ".so" in lower


def _load():
    global _library, _load_error, _loaded
    if _loaded:
        return _library
    _loaded = True
    candidates = library_candidates(
        sys.platform,
        os.environ.get("PATH", ""),
        shutil.which("fpcalc"),
        find_library("chromaprint"),
        sys.executable,
    )
    for name in candidates:
        if _is_path(name) and not os.path.isfile(name):
            continue
        try:
            library = _open_library(name)
        except OSError:
            continue
        _bind(library)
        _library = library
        _load_error = None
        return library
    _load_error = _missing_library_message(sys.platform, candidates)
    return None


def _is_path(name: str) -> bool:
    return os.path.isabs(name) or os.path.sep in name or (os.path.altsep is not None and os.path.altsep in name)


def _open_library(name: str):
    cookie = None
    if sys.platform == "win32" and _is_path(name) and hasattr(os, "add_dll_directory"):
        directory = str(Path(name).resolve().parent)
        if Path(directory).is_dir():
            try:
                cookie = os.add_dll_directory(directory)
            except OSError:
                cookie = None
    try:
        return ctypes.CDLL(name)
    finally:
        if cookie is not None:
            cookie.close()


def _missing_library_message(platform: str, candidates: list[str]) -> str:
    if platform == "win32":
        tried = ", ".join(candidates[:8]) or "chromaprint.dll"
        return (
            "chromaprint.dll was not found. Put chromaprint.dll in the same folder as "
            f"fpcalc.exe or on PATH. Tried: {tried}"
        )
    names = ", ".join(library_names(platform))
    return f"libchromaprint was not found. Tried: {names}"


def _bind(library) -> None:
    library.chromaprint_get_version.restype = c_char_p
    library.chromaprint_new.argtypes = [c_int]
    library.chromaprint_new.restype = c_void_p
    library.chromaprint_free.argtypes = [c_void_p]
    library.chromaprint_start.argtypes = [c_void_p, c_int, c_int]
    library.chromaprint_start.restype = c_int
    library.chromaprint_feed.argtypes = [c_void_p, POINTER(c_int16), c_int]
    library.chromaprint_feed.restype = c_int
    library.chromaprint_finish.argtypes = [c_void_p]
    library.chromaprint_finish.restype = c_int
    library.chromaprint_get_fingerprint.argtypes = [c_void_p, POINTER(c_char_p)]
    library.chromaprint_get_fingerprint.restype = c_int
    library.chromaprint_get_raw_fingerprint.argtypes = [c_void_p, POINTER(POINTER(c_uint32)), POINTER(c_int)]
    library.chromaprint_get_raw_fingerprint.restype = c_int
    library.chromaprint_dealloc.argtypes = [c_void_p]


def chromaprint_status() -> dict:
    library = _load()
    version = None
    if library is not None:
        raw = library.chromaprint_get_version()
        version = raw.decode("ascii", errors="replace") if raw else None
    return {
        "available": library is not None,
        "library_version": version,
        "error": _load_error,
    }


class RecordingFingerprint:
    """Feed decoded blocks, then finish with a Chromaprint result dict."""

    def __init__(self, sample_rate: int, channels: int) -> None:
        self.sample_rate = int(sample_rate)
        self.channels = 1 if int(channels) <= 1 else 2
        self._ctx = None
        self._error: str | None = None
        self._fed = False
        library = _load()
        if library is None:
            self._error = _load_error or "libchromaprint was not found"
            return
        try:
            with _api_lock:
                ctx = library.chromaprint_new(CHROMAPRINT_ALGORITHM)
                if not ctx or not library.chromaprint_start(ctx, self.sample_rate, self.channels):
                    if ctx:
                        library.chromaprint_free(ctx)
                    raise RuntimeError("chromaprint_start failed")
            self._ctx = ctx
        except Exception as exc:
            self._error = str(exc)

    def feed(self, block: np.ndarray) -> None:
        if self._ctx is None or self._error is not None:
            return
        library = _load()
        if library is None:
            return
        try:
            pcm = _s16_block(block, self.channels)
            if pcm.size == 0:
                return
            pointer = pcm.ctypes.data_as(POINTER(c_int16))
            with _api_lock:
                ok = library.chromaprint_feed(self._ctx, pointer, int(pcm.size))
            if not ok:
                raise RuntimeError("chromaprint_feed failed")
            self._fed = True
        except Exception as exc:
            self._error = str(exc)
            self._close()

    def finish(self) -> dict:
        status = chromaprint_status()
        result = {
            "algorithm": "chromaprint",
            "chromaprint_algorithm": CHROMAPRINT_ALGORITHM,
            "library_version": status.get("library_version"),
            "channels": self.channels,
            "fingerprint": None,
            "raw": [],
            "items": 0,
            "error": self._error,
        }
        if self._ctx is None or self._error is not None or not self._fed:
            if result["error"] is None:
                result["error"] = "no PCM was available for Chromaprint"
            self._close()
            return result
        library = _load()
        ctx = self._ctx
        self._ctx = None
        try:
            with _api_lock:
                if not library.chromaprint_finish(ctx):
                    raise RuntimeError("chromaprint_finish failed")
                encoded = c_char_p()
                if not library.chromaprint_get_fingerprint(ctx, ctypes.byref(encoded)):
                    raise RuntimeError("chromaprint_get_fingerprint failed")
                text = encoded.value.decode("ascii") if encoded.value else ""
                library.chromaprint_dealloc(encoded)
                raw_ptr = POINTER(c_uint32)()
                size = c_int()
                if not library.chromaprint_get_raw_fingerprint(ctx, ctypes.byref(raw_ptr), ctypes.byref(size)):
                    raise RuntimeError("chromaprint_get_raw_fingerprint failed")
                count = int(size.value)
                raw = []
                if count > 0:
                    copied = ctypes.cast(raw_ptr, POINTER(c_uint32 * count)).contents
                    raw = [int(value) for value in copied]
                library.chromaprint_dealloc(raw_ptr)
                library.chromaprint_free(ctx)
                ctx = None
        except Exception as exc:
            result["error"] = str(exc)
            return result
        finally:
            if ctx is not None and library is not None:
                with _api_lock:
                    library.chromaprint_free(ctx)
        result["fingerprint"] = text or None
        result["raw"] = raw
        result["items"] = len(raw)
        if not raw:
            result["error"] = "Chromaprint returned no fingerprint items"
        return result

    def _close(self) -> None:
        ctx = self._ctx
        self._ctx = None
        library = _library
        if ctx is not None and library is not None:
            with _api_lock:
                library.chromaprint_free(ctx)


def _s16_block(block: np.ndarray, channels: int) -> np.ndarray:
    audio = np.asarray(block, dtype=np.float64)
    if audio.ndim == 1:
        audio = audio.reshape(-1, 1)
    if audio.ndim != 2:
        raise ValueError("PCM block must be 1-D or (frames, channels)")
    used = audio[:, :channels]
    if used.shape[1] < channels:
        padded = np.zeros((used.shape[0], channels), dtype=np.float64)
        padded[:, : used.shape[1]] = used
        used = padded
    scaled = np.rint(np.clip(used, -1.0, 1.0) * 32767.0)
    return np.ascontiguousarray(scaled, dtype=np.int16).reshape(-1)
