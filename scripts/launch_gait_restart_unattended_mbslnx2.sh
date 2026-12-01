#!/bin/sh
# E141: TWENTY-HOUR unattended stop-depth descent, restart map, sign-consistent start routes and a hill-climbing campaign (ends early on a strict H1.2 pass plus battery and ensemble), detached (safe to log out). Unit tests (non-gating) -> preflight -> run.
# 1170-minute admission allowance (the last 75 minutes are reserved for the battery and ensemble) (admission closes, running tasks finish); resumes at task boundaries: sh scripts/launch_gait_restart_unattended_mbslnx2.sh <existing folder>
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
cd "$worm_repo"
if pgrep -f "python.*scripts.(behavior_scoreboard|gait_sensitivity|gait_subspace|gait_ensemble|gait_control|gait_access|gait_route|gait_h12|gait_hops|gait_restart|build_gait_candidates)" > /dev/null; then
    echo "A scoreboard, sensitivity, subspace, candidate, ensemble or control process is already active; nothing started." >&2
    exit 3
fi
worm_out=${1:-"/home/carsonc/r-elegans-results/gait-restart-$(date -u +%Y%m%dT%H%M%SZ)-$$"}
mkdir -p "$worm_out"
echo "starting" > "$worm_out/stage.txt"
nohup sh -c '
    cd "$1"; py="$2"; out="$3"
    echo "unit tests" > "$out/stage.txt"
    "$py" -m pytest tests/test_gait_access.py tests/test_gait_route.py tests/test_gait_h12.py tests/test_gait_hops.py tests/test_gait_restart.py -q -p no:cacheprovider > "$out/unit_tests.log" 2>&1 || true
    echo "preflight" > "$out/stage.txt"
    if "$py" -u -m scripts.gait_restart preflight --output-dir "$out/preflight" > "$out/preflight.log" 2>&1; then
        echo "run (preflight ok; stages V and T)" > "$out/stage.txt"
        if "$py" -u -m scripts.gait_restart run --output-dir "$out/run" --allowance-minutes 1170 > "$out/coordinator.log" 2>&1; then
            echo "FINISHED: see run/restart.md" > "$out/stage.txt"
        else
            echo "RUN EXITED WITH AN ERROR: see coordinator.log and run/" > "$out/stage.txt"
        fi
    else
        echo "PREFLIGHT FAILED, full run not started: see preflight.log" > "$out/stage.txt"
    fi
' sh "$worm_repo" "$worm_python" "$worm_out" > /dev/null 2>&1 < /dev/null &
echo "UNATTENDED E141 (budget 20 hours; ends early on success): preflight -> stop depth -> restart map -> sign-consistent diacetyl start routes (real H1.2 protocol) -> hill-climbing campaign -> battery -> ensemble. Safe to log out. Peek at any time: cat <folder>/run/restart.md"
echo "PID: $!"
echo "Folder: $worm_out"
echo "Stage: cat $worm_out/stage.txt"
echo "Progress: cat $worm_out/run/progress.json   (decisions so far: cat $worm_out/run/decisions.json)"
echo "Results when finished: cat $worm_out/run/restart.md"
