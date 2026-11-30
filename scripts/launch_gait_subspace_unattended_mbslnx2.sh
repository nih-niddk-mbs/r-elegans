#!/bin/sh
# E132b, fully unattended and detached: unit tests (non-gating) -> preflight -> full run only if the preflight passes.
# Round 1: sloppy-subspace noise plus polarity-flip groups; round 2: accumulation of the individually safe flip groups.
# Three-hour ADMISSION allowance (running tasks and the report finish afterwards); expected to finish well before it.
# Resume later with: sh scripts/launch_gait_subspace_unattended_mbslnx2.sh <existing folder>
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
cd "$worm_repo"
if pgrep -f "python.*scripts.(behavior_scoreboard|gait_sensitivity|gait_subspace)" > /dev/null; then
    echo "A scoreboard, sensitivity or subspace process is already active; nothing started." >&2
    exit 3
fi
worm_out=${1:-"/home/carsonc/r-elegans-results/gait-subspace-$(date -u +%Y%m%dT%H%M%SZ)-$$"}
mkdir -p "$worm_out"
echo "starting" > "$worm_out/stage.txt"
nohup sh -c '
    cd "$1"; py="$2"; out="$3"
    echo "unit tests" > "$out/stage.txt"
    "$py" -m pytest tests/test_gait_subspace.py tests/test_gait_sensitivity.py -q -p no:cacheprovider > "$out/unit_tests.log" 2>&1 || true
    echo "preflight" > "$out/stage.txt"
    if "$py" -u -m scripts.gait_subspace preflight --output-dir "$out/preflight" > "$out/preflight.log" 2>&1; then
        echo "run (preflight ok)" > "$out/stage.txt"
        if "$py" -u -m scripts.gait_subspace run --output-dir "$out/run" --allowance-minutes 180 > "$out/coordinator.log" 2>&1; then
            echo "FINISHED: see run/subspace.md" > "$out/stage.txt"
        else
            echo "RUN EXITED WITH AN ERROR: see coordinator.log and run/" > "$out/stage.txt"
        fi
    else
        echo "PREFLIGHT FAILED, full run not started: see preflight.log" > "$out/stage.txt"
    fi
' sh "$worm_repo" "$worm_python" "$worm_out" > /dev/null 2>&1 < /dev/null &
echo "UNATTENDED E132b: unit tests -> preflight -> round 1 -> round 2. Safe to log out."
echo "PID: $!"
echo "Folder: $worm_out"
echo "Stage: cat $worm_out/stage.txt"
echo "Progress: cat $worm_out/run/progress.json"
echo "Results when finished: cat $worm_out/run/subspace.md"
