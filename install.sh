#!/usr/bin/env bash
# Create .venv in this checkout and install MScope into it.
# A mscope command is placed on PATH so it runs from any directory.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

SYSTEM=0
if [[ "${1:-}" == "--system" ]]; then
  SYSTEM=1
elif [[ -n "${1:-}" ]]; then
  echo "Unknown option: $1"
  echo "  ./install.sh"
  echo "  ./install.sh --system"
  exit 2
fi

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

write_launcher() {
  local dest_dir="$1"
  local dest="$dest_dir/mscope"
  local python_q
  python_q="$(printf '%q' "$ROOT/.venv/bin/python")"
  mkdir -p "$dest_dir"
  cat > "$dest" << EOF
#!/usr/bin/env bash
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
exec $python_q -X utf8 -m mscope "\$@"
EOF
  chmod 755 "$dest"
}

ensure_user_path() {
  local line='export PATH="$HOME/.local/bin:$PATH"'
  local rc
  local found=0
  for rc in "$HOME/.profile" "$HOME/.bashrc" "$HOME/.zshrc"; do
    if [[ -f "$rc" ]]; then
      found=1
      if ! grep -Fq '.local/bin' "$rc"; then
        printf '\n%s\n' "$line" >> "$rc"
      fi
    fi
  done
  if [[ "$found" -eq 0 ]]; then
    printf '%s\n' "$line" >> "$HOME/.bashrc"
  fi
}

echo
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "ffmpeg and ffprobe were not found. WAV, FLAC, AIFF, and OGG still decode."
  echo "AAC and M4A need them on PATH:"
  echo "  Arch:    sudo pacman -S ffmpeg"
  echo "  Debian:  sudo apt install ffmpeg"
  echo
fi
# Ask the loader MScope uses. "ldconfig -p | grep -q" is unreliable under pipefail:
# grep exits at the first match, ldconfig gets SIGPIPE, and the check says missing.
chromaprint_line="$(
  .venv/bin/python -c 'from mscope.dsp.chromaprint_stream import chromaprint_status; status=chromaprint_status(); print("yes" if status.get("available") else "no"); print(status.get("library_version") or "")'
)" || chromaprint_line=$'no\n'
chromaprint_ok="${chromaprint_line%%$'\n'*}"
chromaprint_version="${chromaprint_line#*$'\n'}"
if [[ "$chromaprint_ok" == yes ]]; then
  echo "Chromaprint ${chromaprint_version} is available."
  echo
else
  echo "libchromaprint was not found. Exact PCM hashes still work."
  echo "Install it before a library run so Chromaprint links are recorded:"
  echo "  Arch:    sudo pacman -S chromaprint"
  echo "  Debian:  sudo apt install libchromaprint1"
  echo
fi

write_launcher "$HOME/.local/bin"
ensure_user_path

if [[ "$SYSTEM" -eq 1 ]]; then
  if [[ "$(id -u)" -eq 0 ]]; then
    write_launcher /usr/local/bin
  else
    sudo install -m 0755 "$HOME/.local/bin/mscope" /usr/local/bin/mscope
  fi
  echo "System command: /usr/local/bin/mscope"
fi

echo "Installed. From any directory:"
echo "  mscope version"
echo "  mscope batch \"/path/to/audio\" --report-dir ."
if [[ "$SYSTEM" -eq 0 ]]; then
  echo
  echo "That command is $HOME/.local/bin/mscope."
  echo "Open a new terminal if this shell does not find it yet."
  echo "For every account on this machine: ./install.sh --system"
fi
