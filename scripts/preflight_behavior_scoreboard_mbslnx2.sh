#!/bin/sh
# Foreground preflight for the E131-J1a behavior scoreboard: unit tests, input resolution, a 3 s and 6 s
# closed-loop rollout per model on pinned cores, polarity compliance and a projected cost. Starts nothing in the background.
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
cd "$worm_repo"
worm_out="/home/carsonc/r-elegans-results/behavior-scoreboard-preflight-$(date -u +%Y%m%dT%H%M%SZ)"
"$worm_python" -m pytest tests/test_behavior_scoreboard.py -q -p no:cacheprovider || echo "NOTE: unit tests failed or pytest is missing; continuing to the rollout check"
"$worm_python" -u -m scripts.behavior_scoreboard preflight --output-dir "$worm_out"
echo "Preflight folder: $worm_out"
