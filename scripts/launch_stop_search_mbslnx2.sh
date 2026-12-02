#!/bin/sh
# E146: three-hour stop-specificity search on the E134 base. No training, no source-run writes. Re-running continues from cached results.
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$worm_repo"
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
worm_out=${1:-/home/carsonc/r-elegans-results/stop-search-E146}
if [ -f "$worm_out/receipt.json" ] && "$worm_python" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("all_steps_finished") else 1)' "$worm_out/receipt.json"; then
    echo "Already completed; no job started. READ-ONLY report:"
    echo "$worm_python -m scripts.stop_search report --output-dir $worm_out"
    exit 0
fi
if pgrep -u "$(id -u)" -f 'python.*-m scripts[.](behavior_scoreboard|gait_sensitivity|gait_subspace|gait_ensemble|gait_control|gait_access|gait_route|gait_h12|gait_hops|gait_restart|replay_gait_restart|evoked_drive|stop_diagnostic|stop_search|sensory_restart_search|build_gait_candidates)' >/dev/null; then
    echo "Active gait/replay job detected; nothing started." >&2
    exit 3
fi
JAX_PLATFORMS=cpu "$worm_python" -m pytest -q -p no:cacheprovider tests/test_stop_search.py tests/test_stop_diagnostic.py tests/test_evoked_drive.py tests/test_gait_hops_duration.py
nohup "$worm_python" -u -m scripts.stop_search run --output-dir "$worm_out" --workers 32 --allowance-minutes 180 >> "$worm_out.log" 2>&1 < /dev/null &
echo "E146: stage 0 (E145 grid plus three b~3 seeds, 72 runs), then hill-climbing rounds until 180 minutes after the first launch (the round in flight and the noise-ensemble/audit stages finish, no hard ceiling)"
echo "Existing E141-E145 untouched; no training; results are cached, so relaunching the same command continues"
echo "PID: $!"
echo "Log: $worm_out.log"
echo "Progress: ls $worm_out/results | wc -l ; tail -3 $worm_out/search.json (written at the end)"
echo "READ-ONLY report: $worm_python -m scripts.stop_search report --output-dir $worm_out"
