#!/bin/sh
# E133, fully unattended and detached: unit tests (non-gating) -> build the polarity-compliant candidate networks from the
# newest E132b run (or the run folder given as the first argument) -> scoreboard preflight -> scoreboard run on E071 (control)
# plus the candidates. Three-hour ADMISSION allowance; expected to finish in well under an hour. Nothing heavy starts unless
# the candidates build and the preflight passes.
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
cd "$worm_repo"
if pgrep -f "python.*scripts.(behavior_scoreboard|gait_sensitivity|gait_subspace|build_gait_candidates)" > /dev/null; then
    echo "A scoreboard, sensitivity, subspace or candidate-build process is already active; nothing started." >&2
    exit 3
fi
worm_sub=${1:-"$(ls -dt /home/carsonc/r-elegans-results/gait-subspace-2*-* | head -1)/run"}
if [ ! -d "$worm_sub/results" ]; then
    echo "No E132b results folder at $worm_sub/results; nothing started." >&2
    exit 4
fi
worm_out="/home/carsonc/r-elegans-results/gait-candidates-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$worm_out"
echo "starting" > "$worm_out/stage.txt"
nohup sh -c '
    cd "$1"; py="$2"; out="$3"; sub="$4"
    echo "unit tests" > "$out/stage.txt"
    "$py" -m pytest tests/test_build_gait_candidates.py tests/test_behavior_scoreboard.py -q -p no:cacheprovider > "$out/unit_tests.log" 2>&1 || true
    echo "building candidates" > "$out/stage.txt"
    if ! "$py" -u -m scripts.build_gait_candidates --subspace-run "$sub" --out-dir "$out/candidates" > "$out/build.log" 2>&1; then
        echo "CANDIDATE BUILD FAILED: see build.log" > "$out/stage.txt"; exit 1
    fi
    extra=$(cat "$out/candidates/extra_model_args.txt")
    echo "preflight" > "$out/stage.txt"
    if "$py" -u -m scripts.behavior_scoreboard preflight --output-dir "$out/preflight" $extra > "$out/preflight.log" 2>&1; then
        echo "run (preflight ok)" > "$out/stage.txt"
        if "$py" -u -m scripts.behavior_scoreboard run --output-dir "$out/run" --allowance-minutes 180 $extra > "$out/coordinator.log" 2>&1; then
            echo "FINISHED: see run/scoreboard.md" > "$out/stage.txt"
        else
            echo "RUN EXITED WITH AN ERROR: see coordinator.log and run/" > "$out/stage.txt"
        fi
    else
        echo "PREFLIGHT FAILED, full run not started: see preflight.log" > "$out/stage.txt"
    fi
' sh "$worm_repo" "$worm_python" "$worm_out" "$worm_sub" > /dev/null 2>&1 < /dev/null &
echo "UNATTENDED E133: build candidates -> preflight -> scoreboard on E071 + four candidates. Safe to log out."
echo "PID: $!"
echo "Folder: $worm_out"
echo "E132b source: $worm_sub"
echo "Stage: cat $worm_out/stage.txt"
echo "Candidates: cat $worm_out/build.log"
echo "Results when finished: cat $worm_out/run/scoreboard.md"
