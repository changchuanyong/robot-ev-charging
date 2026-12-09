#!/usr/bin/env bash
# Capture one Gemini 2 RGB batch; the output directory must be new.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/seg-common.sh"
if [[ $# -lt 1 || "$1" == -* ]]; then
  echo "用法: $0 <输出目录> --group <组名> --split <train|val|test> --condition <条件>" >&2
  exit 2
fi
OUT="$(winpath "$1")"
shift
run ev_charging.capture.gemini2_group --output "$OUT" "$@"
