#!/bin/sh
# E135: TWO-HOUR unattended start/stop control-authority map, detached (safe to log out). Unit tests (non-gating) -> preflight -> run.
# Stages A-C have a 105-minute admission allowance (about 90 minutes expected); stage D (the real H1.2 90 s protocol on the best
# configuration, the unshifted E134 base and E071) is not cut off and takes a few more minutes.
# Resume after an interruption with: sh scripts/launch_gait_control_unattended_mbslnx2.sh <existing folder>
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
cd "$worm_repo"
if pgrep -f "python.*scripts.(behavior_scoreboard|gait_sensitivity|gait_subspace|gait_ensemble|gait_control|build_gait_candidates)" > /dev/null; then
    echo "A scoreboard, sensitivity, subspace, candidate, ensemble or control process is already active; nothing started." >&2
    exit 3
fi
worm_out=${1:-"/home/carsonc/r-elegans-results/gait-control-$(date -u +%Y%m%dT%H%M%SZ)-$$"}
mkdir -p "$worm_out"
echo "starting" > "$worm_out/stage.txt"
nohup sh -c '
    cd "$1"; py="$2"; out="$3"
    echo "unit tests" > "$out/stage.txt"
    "$py" -m pytest tests/test_gait_control.py -q -p no:cacheprovider > "$out/unit_tests.log" 2>&1 || true
    echo "preflight" > "$out/stage.txt"
    if "$py" -u -m scripts.gait_control preflight --output-dir "$out/preflight" > "$out/preflight.log" 2>&1; then
        echo "run (preflight ok; stages A-D)" > "$out/stage.txt"
        if "$py" -u -m scripts.gait_control run --output-dir "$out/run" --allowance-minutes 105 > "$out/coordinator.log" 2>&1; then
            echo "FINISHED: see run/control.md" > "$out/stage.txt"
        else
            echo "RUN EXITED WITH AN ERROR: see coordinator.log and run/" > "$out/stage.txt"
        fi
    else
        echo "PREFLIGHT FAILED, full run not started: see preflight.log" > "$out/stage.txt"
    fi
' sh "$worm_repo" "$worm_python" "$worm_out" > /dev/null 2>&1 < /dev/null &
echo "UNATTENDED E135 (about two hours): preflight -> cue/gain probes -> pathway scan -> accumulation -> real H1.2 protocol. Safe to log out."
echo "PID: $!"
echo "Folder: $worm_out"
echo "Stage: cat $worm_out/stage.txt"
echo "Progress: cat $worm_out/run/progress.json   (decisions so far: cat $worm_out/run/decisions.json)"
echo "Results when finished: cat $worm_out/run/control.md"
