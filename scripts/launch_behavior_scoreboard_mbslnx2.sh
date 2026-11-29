#!/bin/sh
# E131-J1a behavior scoreboard, detached (safe to log out). Three-hour ADMISSION allowance: no new task starts after
# 180 minutes; running tasks and the final report still finish. Optional argument: an existing run folder to continue
# (finished tasks are skipped; this is batch-boundary continuation, not in-kernel resume).
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
cd "$worm_repo"
if pgrep -f "scripts.behavior_scoreboard run" > /dev/null; then
    echo "A scoreboard run is already active; nothing started." >&2
    exit 3
fi
worm_out=${1:-"/home/carsonc/r-elegans-results/behavior-scoreboard-$(date -u +%Y%m%dT%H%M%SZ)-$$"}
mkdir -p "$worm_out"
nohup "$worm_python" -u -m scripts.behavior_scoreboard run --output-dir "$worm_out" --allowance-minutes 180 > "$worm_out/coordinator.log" 2>&1 < /dev/null &
echo "THREE HOUR ADMISSION ALLOWANCE; running tasks and the report finish after it"
echo "PID: $!"
echo "Folder: $worm_out"
echo "Progress: cat $worm_out/progress.json"
echo "Log: tail -n 5 $worm_out/coordinator.log"
echo "Report (when finished, or read-only any time): $worm_python -m scripts.behavior_scoreboard report --run-dir $worm_out"
