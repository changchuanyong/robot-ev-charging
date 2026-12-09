#!/usr/bin/env bash
# Shared environment for the hole-segmentation workflow scripts.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WSL=0
if grep -qi microsoft /proc/version 2>/dev/null; then
  WSL=1
  ROOT_WIN="$(wslpath -w "$ROOT")"
  if [[ -z "${PYTHON:-}" ]]; then
    for candidate in /mnt/c/Users/*/anaconda3/envs/ev-charging/python.exe; do
      if [[ -x "$candidate" ]]; then
        PYTHON="$candidate"
        break
      fi
    done
  fi
  PYTHON="${PYTHON:-python}"
else
  ROOT_WIN="$(cygpath -w "$ROOT" 2>/dev/null || printf '%s' "$ROOT")"
  PYTHON="${PYTHON:-python}"
fi
winpath() {
  local path
  path="$(realpath -m "$1" 2>/dev/null || printf '%s' "$1")"
  if [[ "$WSL" == "1" ]]; then
    wslpath -w "$path" 2>/dev/null || printf '%s' "$path"
  else
    cygpath -w "$path" 2>/dev/null || printf '%s' "$path"
  fi
}
SDK="$(winpath "$ROOT/artifacts/hole_segmentation/orbbec_sdk")"
if ! "$PYTHON" -c "import sys; sys.path[:0] = [r'$ROOT_WIN/src', r'$SDK']; import ev_charging.scripts" >/dev/null 2>&1; then
  echo "ev_charging 不可导入；先 conda activate ev-charging，或设置 PYTHON=/path/to/python" >&2
  exit 2
fi
run() {
  local module="$1"
  shift
  if [[ "$WSL" == "1" ]]; then
    "$PYTHON" -c "import runpy, sys; sys.path[:0] = [r'$ROOT_WIN/src', r'$SDK']; sys.argv = [sys.argv[1], *sys.argv[2:]]; runpy.run_module(sys.argv[0], run_name='__main__', alter_sys=True)" "$module" "$@"
  else
    PYTHONPATH="$ROOT_WIN/src;$SDK" exec "$PYTHON" -m "$module" "$@"
  fi
}
