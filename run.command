#!/bin/bash
# FaceCloak launcher: double-click in Finder. First run creates .venv and installs dependencies.
cd "$(dirname "$0")" || exit 1

ARCH="$(uname -m)"
# pyvirtualcam has no Apple Silicon build for Python 3.9, MediaPipe has no Intel build past 3.12
if [ "$ARCH" = "x86_64" ]; then REQ="requirements-intel.txt"; MINMINOR=9; MAXMINOR=12; else REQ="requirements.txt"; MINMINOR=10; MAXMINOR=13; fi
VENV=".venv"
STAMP="$VENV/.deps-$(shasum "$REQ" | cut -c1-12)"

fail() { echo; echo "ERROR: $1"; echo; read -r -p "Press Enter to close..." _; exit 1; }

py_ok() {  # usable Python: 3.$MINMINOR .. 3.$MAXMINOR, same architecture as the machine
  "$1" -c "import sys,platform; sys.exit(0 if (3,$MINMINOR)<=sys.version_info[:2]<=(3,$MAXMINOR) and platform.machine()=='$ARCH' else 1)" 2>/dev/null
}

if [ ! -x "$VENV/bin/python" ] || ! py_ok "$VENV/bin/python"; then
  echo "== First run: creating the virtual environment =="
  rm -rf "$VENV"
  PY=""
  for c in python3.12 python3.11 python3.10 python3.13 python3.9 python3 /usr/bin/python3; do
    p="$(command -v "$c" 2>/dev/null)" || continue
    if py_ok "$p"; then PY="$p"; break; fi
  done
  if [ -n "$PY" ]; then
    echo "Using $PY"
    "$PY" -m venv "$VENV" || fail "could not create the virtual environment"
  elif command -v uv >/dev/null 2>&1; then
    echo "No suitable Python found, asking uv for Python 3.12"
    uv venv --python 3.12 --seed "$VENV" || fail "uv could not create the environment"
  else
    echo "Python 3.$MINMINOR-3.$MAXMINOR not found on this Mac."
    echo "Option A: install Python 3.12 from https://www.python.org/downloads/macos/ and run this file again."
    read -r -p "Option B: download the 'uv' tool (astral.sh) now and let it fetch Python 3.12? [y/N] " ANS
    case "$ANS" in
      y|Y) curl -LsSf https://astral.sh/uv/install.sh | sh || fail "uv installation failed"
           export PATH="$HOME/.local/bin:$PATH"
           uv venv --python 3.12 --seed "$VENV" || fail "uv could not create the environment" ;;
      *)   fail "No suitable Python. Install Python 3.12 and run again." ;;
    esac
  fi
fi

if [ ! -f "$STAMP" ]; then
  echo "== Installing dependencies (a few minutes, first run only) =="
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV/bin/python" -r "$REQ" || fail "dependency installation failed"
  else
    "$VENV/bin/python" -m pip install --upgrade pip >/dev/null 2>&1
    "$VENV/bin/python" -m pip install -r "$REQ" || fail "dependency installation failed"
  fi
  rm -f "$VENV"/.deps-*
  touch "$STAMP"
fi

"$VENV/bin/python" facecloak.py "$@"
CODE=$?
if [ $CODE -ne 0 ]; then echo; read -r -p "Exit code $CODE. Press Enter to close..." _; fi
exit $CODE
