#!/usr/bin/env bash
# Evaluate reviewed val ellipses; optional first argument is the output JSON.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/seg-common.sh"
OUT="$ROOT_WIN/artifacts/hole_segmentation/ellipse_eval_$(date +%Y%m%d_%H%M%S).json"
if [[ $# -gt 0 && "$1" != -* ]]; then
  OUT="$(winpath "$1")"
  shift
fi
run ev_charging.vision.evaluation.evaluate_hole_ellipses --model-registry "$ROOT_WIN/config/vision_hole_segmentation_model.json" --output "$OUT" "$@"
