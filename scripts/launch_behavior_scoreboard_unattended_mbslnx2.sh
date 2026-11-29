#!/bin/sh
# Fully unattended E131-J1a: unit tests (non-gating), then the short rollout preflight, then -- only if the preflight
# passes -- the full scoreboard with a three-hour ADMISSION allowance (running tasks and the report finish afterwards).
# Everything runs detached; safe to log out. Stage and results are written under one folder.
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
cd "$worm_repo"
if pgrep -f "python.*scripts.behavior_scoreboard" > /dev/null; then
    echo "A scoreboard process is already active; nothing started." >&2
    exit 3
fi
worm_out="/home/carsonc/r-elegans-results/behavior-scoreboard-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$worm_out"
echo "starting" > "$worm_out/stage.txt"
nohup sh -c '
    cd "$1"; py="$2"; out="$3"
    echo "unit tests" > "$out/stage.txt"
    "$py" -m pytest tests/test_behavior_scoreboard.py -q -p no:cacheprovider > "$out/unit_tests.log" 2>&1 || true
    echo "preflight" > "$out/stage.txt"
    if "$py" -u -m scripts.behavior_scoreboard preflight --output-dir "$out/preflight" > "$out/preflight.log" 2>&1; then
        echo "run (preflight ok)" > "$out/stage.txt"
        if "$py" -u -m scripts.behavior_scoreboard run --output-dir "$out/run" --allowance-minutes 180 > "$out/coordinator.log" 2>&1; then
            echo "FINISHED: see run/scoreboard.md" > "$out/stage.txt"
        else
            echo "RUN EXITED WITH AN ERROR: see coordinator.log and run/" > "$out/stage.txt"
        fi
    else
        echo "PREFLIGHT FAILED, full run not started: see preflight.log" > "$out/stage.txt"
    fi
' sh "$worm_repo" "$worm_python" "$worm_out" > /dev/null 2>&1 < /dev/null &
echo "UNATTENDED: unit tests -> preflight -> full run (three-hour admission allowance). Safe to log out."
echo "PID: $!"
echo "Folder: $worm_out"
echo "Stage: cat $worm_out/stage.txt"
echo "Preflight output: cat $worm_out/preflight.log"
echo "Results when finished: cat $worm_out/run/scoreboard.md"
