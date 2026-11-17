"""Atomic JSON writer. Non-finite numbers become null."""

from __future__ import annotations

import json
from pathlib import Path

from mscope.dsp.numbers import sanitize


def dumps(payload: dict) -> str:
    return json.dumps(sanitize(payload), indent=2, allow_nan=False, ensure_ascii=False) + "\n"


def write_json(path: str | Path, payload: dict) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(dumps(payload), encoding="utf-8")
    temporary.replace(destination)


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
