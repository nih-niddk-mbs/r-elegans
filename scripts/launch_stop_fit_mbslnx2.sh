#!/bin/sh
# E149: three-hour trained (separable CMA-ES) stop fit on the E146 best configuration. Trains a sparse set of coordinates; no source-run writes. Re-running continues from cached results.
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$worm_repo"
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
worm_out=${1:-/home/carsonc/r-elegans-results/stop-fit-E150}
if [ -f "$worm_out/receipt.json" ] && "$worm_python" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("all_steps_finished") else 1)' "$worm_out/receipt.json"; then
    echo "Already completed; no job started. READ-ONLY report:"
    echo "$worm_python -m scripts.stop_fit report --output-dir $worm_out"
    exit 0
fi
if pgrep -u "$(id -u)" -f 'python.*-m scripts[.](behavior_scoreboard|gait_sensitivity|gait_subspace|gait_ensemble|gait_control|gait_access|gait_route|gait_h12|gait_hops|gait_restart|replay_gait_restart|evoked_drive|stop_diagnostic|stop_search|stop_fit|sensory_restart_search|build_gait_candidates)' >/dev/null; then
    echo "Active gait/replay job detected; nothing started." >&2
    exit 3
fi
JAX_PLATFORMS=cpu "$worm_python" -m pytest -q -p no:cacheprovider tests/test_stop_fit.py tests/test_stop_search.py tests/test_gait_hops_duration.py
nohup "$worm_python" -u -m scripts.stop_fit run --output-dir "$worm_out" --workers 32 --allowance-minutes 180 --seed 1 --sigma 0.005 >> "$worm_out.log" 2>&1 < /dev/null &
echo "E150 (E149 rerun with a 10x smaller initial step and the base measured): separable CMA-ES, population 16, generations until 180 minutes after the first launch (the generation in flight, the noise ensemble and the audit finish; no hard ceiling)"
echo "Early check: after about 10 minutes 'ls $worm_out/results | wc -l' should be 16 or more and 'grep -l error $worm_out/results/*.json' should print nothing"
echo "PID: $!"
echo "Log: $worm_out.log"
echo "READ-ONLY report: $worm_python -m scripts.stop_fit report --output-dir $worm_out"
