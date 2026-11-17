"""Atomic JSON writer. Non-finite numbers become null."""

from __future__ import annotations

import json
import os
from pathlib import Path

from mscope.dsp.numbers import sanitize


def dumps(payload: dict) -> str:
    return json.dumps(sanitize(payload), indent=2, allow_nan=False, ensure_ascii=False) + "\n"


def write_json(path: str | Path, payload: dict) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(dumps(payload).encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)
    _fsync_directory(destination.parent)


def _fsync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        return
    finally:
        os.close(descriptor)


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
