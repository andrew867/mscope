#!/usr/bin/env bash
# Create .venv in this checkout and install MScope into it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON=""
for candidate in python3 python; do
  if command -v "$candidate" >/dev/null 2>&1; then
    PYTHON="$candidate"
    break
  fi
done
if [[ -z "$PYTHON" ]]; then
  echo "Python 3.11 or newer was not found."
  echo "  Arch:    sudo pacman -S python"
  echo "  Debian:  sudo apt install python3 python3-venv"
  exit 1
fi

if ! "$PYTHON" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
  echo "MScope needs Python 3.11 or newer. $PYTHON is:"
  "$PYTHON" --version
  exit 1
fi

"$PYTHON" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev]"

echo
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "ffmpeg and ffprobe were not found. WAV, FLAC, AIFF, and OGG still decode."
  echo "AAC and M4A need them on PATH:"
  echo "  Arch:    sudo pacman -S ffmpeg"
  echo "  Debian:  sudo apt install ffmpeg"
  echo
fi
if ! ldconfig -p 2>/dev/null | grep -q 'libchromaprint\.so'; then
  echo "libchromaprint was not found. Exact PCM hashes still work."
  echo "Install it before a library run so Chromaprint links are recorded:"
  echo "  Arch:    sudo pacman -S chromaprint"
  echo "  Debian:  sudo apt install libchromaprint1"
  echo
fi

echo "Installed. From this folder:"
echo "  ./mscope.sh version"
echo "  ./mscope.sh batch \"/path/to/audio\" --report-dir ."
