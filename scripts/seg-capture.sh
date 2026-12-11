#!/usr/bin/env bash
# Capture one Gemini 2 RGB batch; runs with defaults, all arguments optional.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/seg-common.sh"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$ROOT_WIN/artifacts/hole_segmentation/gemini2_batch_$STAMP"
if [[ $# -gt 0 && "$1" != -* ]]; then
  OUT="$(winpath "$1")"
  shift
fi
run ev_charging.capture.gemini2_group \
  --output "$OUT" \
  --group "gemini2_$STAMP" \
  --split train \
  --condition "未填写" \
  "$@"
