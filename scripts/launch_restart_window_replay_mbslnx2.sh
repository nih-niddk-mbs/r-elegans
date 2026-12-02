#!/bin/sh
# E142 fixed diagnostic replay. No fitting and no source-run writes.
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$worm_repo"
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
worm_out=${1:-/home/carsonc/r-elegans-results/restart-window-replay-E141-20261201T032738Z-2120892}
if [ -f "$worm_out/receipt.json" ] && "$worm_python" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("all_steps_finished") else 1)' "$worm_out/receipt.json"; then
    echo "Already completed; no job started. READ-ONLY report:"
    echo "$worm_python -m scripts.replay_gait_restart report --output-dir $worm_out"
    exit 0
fi
if pgrep -u "$(id -u)" -f 'python.*-m scripts[.](behavior_scoreboard|gait_sensitivity|gait_subspace|gait_ensemble|gait_control|gait_access|gait_route|gait_h12|gait_hops|gait_restart|replay_gait_restart|build_gait_candidates)' >/dev/null; then
    echo "Active gait/replay job detected; nothing started." >&2
    exit 3
fi
JAX_PLATFORMS=cpu "$worm_python" -m pytest -q -p no:cacheprovider tests/test_gait_hops_duration.py tests/test_restart_window_replay.py
nohup "$worm_python" -u -m scripts.replay_gait_restart run --output-dir "$worm_out" --workers 6 >> "$worm_out.log" 2>&1 < /dev/null &
echo "E142: nine80s diagnostic cases, six CPU workers; expected roughly10-20minutes, not a hard ceiling"
echo "Existing E141 untouched; no fitting, no raw trajectories saved; automatic post-run audit"
echo "PID: $!"
echo "Log: $worm_out.log"
echo "READ-ONLY report: $worm_python -m scripts.replay_gait_restart report --output-dir $worm_out"
