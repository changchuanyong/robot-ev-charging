#!/usr/bin/env bash
# List training runs and recommend keep/archive; never deletes.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/seg-common.sh"
run ev_charging.scripts.seg_runs "$@"
