#!/bin/sh
# E134: EIGHT-HOUR unattended ensemble search, detached (safe to log out). Unit tests (non-gating) -> preflight -> run.
# Admission allowance 420 minutes for stages 1-4 (full-protocol validation, polarity completion, ensemble sampling); the
# final full-protocol validation of the top members is NOT cut off and takes about 50 more minutes, so the total is about
# eight hours. Resume after an interruption with: sh scripts/launch_gait_ensemble_unattended_mbslnx2.sh <E132b run> <existing folder>
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
cd "$worm_repo"
if pgrep -f "python.*scripts.(behavior_scoreboard|gait_sensitivity|gait_subspace|gait_ensemble|build_gait_candidates)" > /dev/null; then
    echo "A scoreboard, sensitivity, subspace, candidate or ensemble process is already active; nothing started." >&2
    exit 3
fi
worm_sub=${1:-"$(ls -dt /home/carsonc/r-elegans-results/gait-subspace-2*-* | head -1)/run"}
if [ ! -d "$worm_sub/results" ]; then
    echo "No E132b results folder at $worm_sub/results; nothing started." >&2
    exit 4
fi
worm_out=${2:-"/home/carsonc/r-elegans-results/gait-ensemble-$(date -u +%Y%m%dT%H%M%SZ)-$$"}
mkdir -p "$worm_out"
echo "starting" > "$worm_out/stage.txt"
nohup sh -c '
    cd "$1"; py="$2"; out="$3"; sub="$4"
    echo "unit tests" > "$out/stage.txt"
    "$py" -m pytest tests/test_gait_ensemble.py -q -p no:cacheprovider > "$out/unit_tests.log" 2>&1 || true
    echo "preflight" > "$out/stage.txt"
    if "$py" -u -m scripts.gait_ensemble preflight --output-dir "$out/preflight" --subspace-run "$sub" > "$out/preflight.log" 2>&1; then
        echo "run (preflight ok; stages 1-5)" > "$out/stage.txt"
        if "$py" -u -m scripts.gait_ensemble run --output-dir "$out/run" --subspace-run "$sub" --allowance-minutes 420 > "$out/coordinator.log" 2>&1; then
            echo "FINISHED: see run/ensemble.md" > "$out/stage.txt"
        else
            echo "RUN EXITED WITH AN ERROR: see coordinator.log and run/" > "$out/stage.txt"
        fi
    else
        echo "PREFLIGHT FAILED, full run not started: see preflight.log" > "$out/stage.txt"
    fi
' sh "$worm_repo" "$worm_python" "$worm_out" "$worm_sub" > /dev/null 2>&1 < /dev/null &
echo "UNATTENDED E134 (about eight hours): preflight -> validation -> polarity completion -> ensemble sampling -> final validation. Safe to log out."
echo "PID: $!"
echo "Folder: $worm_out"
echo "E132b source: $worm_sub"
echo "Stage: cat $worm_out/stage.txt"
echo "Progress: cat $worm_out/run/progress.json   (decisions so far: cat $worm_out/run/decisions.json)"
echo "Results when finished: cat $worm_out/run/ensemble.md"
