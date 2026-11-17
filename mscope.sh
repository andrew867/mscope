#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "MScope is not installed in this folder yet."
  echo "  cd \"$ROOT\""
  echo "  ./install.sh"
  exit 1
fi
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
exec "$PYTHON" -X utf8 -m mscope "$@"
