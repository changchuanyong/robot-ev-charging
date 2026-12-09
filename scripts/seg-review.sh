#!/usr/bin/env bash
# Open the human ellipse review page.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/seg-common.sh"
run ev_charging.review.review_hole_ellipses "$@"
