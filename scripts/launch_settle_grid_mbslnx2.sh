#!/bin/sh
# E147: short settling-speed grid (10 configurations x 4 protocols = 40 runs) on the E146 best configuration. No training, no source-run writes.
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$worm_repo"
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
worm_out=${1:-/home/carsonc/r-elegans-results/stop-settle-grid-E147}
if [ -f "$worm_out/receipt.json" ] && "$worm_python" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("all_steps_finished") else 1)' "$worm_out/receipt.json"; then
    echo "Already completed; no job started. READ-ONLY report:"
    echo "$worm_python -m scripts.stop_search report --output-dir $worm_out"
    exit 0
fi
if pgrep -u "$(id -u)" -f 'python.*-m scripts[.](behavior_scoreboard|gait_sensitivity|gait_subspace|gait_ensemble|gait_control|gait_access|gait_route|gait_h12|gait_hops|gait_restart|replay_gait_restart|evoked_drive|stop_diagnostic|stop_search|sensory_restart_search|build_gait_candidates)' >/dev/null; then
    echo "Active gait/replay job detected; nothing started." >&2
    exit 3
fi
JAX_PLATFORMS=cpu "$worm_python" -m pytest -q -p no:cacheprovider tests/test_stop_search.py
nohup "$worm_python" -u -m scripts.stop_search run --grid settle --allowance-minutes 0 --output-dir "$worm_out" --workers 32 >> "$worm_out.log" 2>&1 < /dev/null &
echo "E147: 40 deterministic 90 s runs (grid only, no search rounds); expected roughly 10-20 minutes, not a hard ceiling"
echo "The first configuration reproduces the E146 best (rest 2.763e-4 rad), a check of the setup. No training; no raw trajectories saved"
echo "PID: $!"
echo "Log: $worm_out.log"
echo "READ-ONLY report: $worm_python -m scripts.stop_search report --output-dir $worm_out"
