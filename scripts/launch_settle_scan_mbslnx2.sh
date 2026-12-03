#!/bin/sh
# E153: one-factor sensitivity scan of the settle-limiting neuron classes (about 190 nominal 90 s runs on the E146 best configuration). No training, no source-run writes.
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$worm_repo"
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
worm_out=${1:-/home/carsonc/r-elegans-results/settle-scan-E153}
if [ -f "$worm_out/receipt.json" ] && "$worm_python" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("all_steps_finished") else 1)' "$worm_out/receipt.json"; then
    echo "Already completed; no job started. READ-ONLY report:"
    echo "$worm_python -m scripts.settle_scan report --output-dir $worm_out"
    exit 0
fi
if pgrep -u "$(id -u)" -f 'python.*-m scripts[.](behavior_scoreboard|gait_sensitivity|gait_subspace|gait_ensemble|gait_control|gait_access|gait_route|gait_h12|gait_hops|gait_restart|replay_gait_restart|evoked_drive|stop_diagnostic|stop_search|stop_fit|settle_map|settle_scan|sensory_restart_search|build_gait_candidates)' >/dev/null; then
    echo "Active gait/replay job detected; nothing started." >&2
    exit 3
fi
JAX_PLATFORMS=cpu "$worm_python" -m pytest -q -p no:cacheprovider tests/test_settle_scan.py tests/test_gait_hops_duration.py
nohup "$worm_python" -u -m scripts.settle_scan run --output-dir "$worm_out" --workers 32 >> "$worm_out.log" 2>&1 < /dev/null &
echo "E153: about 190 deterministic 90 s runs, expected roughly an hour (about 3-4 runs per minute), not a hard ceiling; nothing trained"
echo "Early check after 10 minutes: 'ls $worm_out/results | wc -l' grows; 'grep -l error $worm_out/results/*.json' prints nothing"
echo "PID: $!"
echo "Log: $worm_out.log"
echo "READ-ONLY report: $worm_python -m scripts.settle_scan report --output-dir $worm_out"
