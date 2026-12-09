#!/usr/bin/env bash
# Live Gemini 2 diagnostic; Esc / Ctrl+C stops.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/seg-common.sh"
OUT="$ROOT_WIN/artifacts/hole_segmentation/gemini2_live_$(date +%Y%m%d_%H%M%S)"
if [[ $# -gt 0 && "$1" != -* ]]; then
  OUT="$(winpath "$1")"
  shift
fi
run ev_charging.vision.locate.gemini2_probe --output "$OUT" --live "$@"
