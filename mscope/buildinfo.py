"""Which code wrote a report.

This is provenance. It is not part of the configuration hash, and batch resume
does not read it. A new commit must not make a finished track run again.
"""

from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

from mscope import __version__


def build_info() -> dict:
    """Version, git commit, and whether the worktree was dirty."""
    commit, dirty = _git_state()
    return {"version": __version__, "git_commit": commit, "dirty": dirty}


@lru_cache(maxsize=1)
def _git_state() -> tuple[str | None, bool | None]:
    root = _repo_root()
    if root is None:
        return None, None
    commit = _git(root, ["rev-parse", "HEAD"])
    if commit is None or not _commit_id(commit):
        return None, None
    status = _git(root, ["status", "--porcelain", "--untracked-files=normal"])
    if status is None:
        return commit, None
    return commit, bool(status.strip())


def _repo_root() -> Path | None:
    start = Path(__file__).resolve().parent
    for directory in (start, *start.parents):
        if (directory / ".git").exists():
            return directory
    return None


def _git(root: Path, args: list[str]) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _commit_id(value: str) -> bool:
    return 7 <= len(value) <= 64 and all(character in "0123456789abcdef" for character in value)
