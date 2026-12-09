#!/usr/bin/env bash
# Train hole segmentation; optional first argument is the dataset YAML.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/seg-common.sh"
DATA="$ROOT_WIN/dataset/vision/hole_segmentation/dataset.yaml"
if [[ $# -gt 0 && "$1" != -* ]]; then
  DATA="$(winpath "$1")"
  shift
fi
run ev_charging.training.train_holes --data "$DATA" "$@"
