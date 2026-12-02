#!/bin/sh
# E143: paired-control sensory restart search; optimization admission480min.
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$worm_repo"
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
worm_out=${1:-/home/carsonc/r-elegans-results/sensory-restart-search-E143}
if [ -f "$worm_out/receipt.json" ] && "$worm_python" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("all_steps_finished") else 1)' "$worm_out/receipt.json"; then
    echo "Already completed; no job started. READ-ONLY report:"
    echo "$worm_python -m scripts.sensory_restart_search report --output-dir $worm_out"
    exit 0
fi
if pgrep -u "$(id -u)" -f 'python.*-m scripts[.](behavior_scoreboard|gait_sensitivity|gait_subspace|gait_ensemble|gait_control|gait_access|gait_route|gait_h12|gait_hops|gait_restart|replay_gait_restart|sensory_restart_search|build_gait_candidates)' >/dev/null; then
    echo "Active gait/replay/search job detected; nothing started." >&2
    exit 3
fi
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true "$worm_python" -m pytest -q -p no:cacheprovider tests/test_sensory_restart_search.py tests/test_gait_hops_duration.py
mkdir -p "$worm_out"
nohup "$worm_python" -u -m scripts.sensory_restart_search run --output-dir "$worm_out" --minutes 480 --workers 12 >> "$worm_out.log" 2>&1 < /dev/null &
echo "E143: up to8hours optimization; signed sensory routes to E142-verified restart sites"
echo "12 CPU workers x4physical cores; paired start-blocked controls; original2s cues and gait/rest gates"
echo "Admitted pairs finish; final cue/control/controller/refinement panel and audit have no cutoff"
echo "May end search early on a strict nominal winner or an explicit failure/exhausted bounds"
echo "Parameters, optimizer/RNG histories, exact recipes and detailed logs retained; no full trajectories"
echo "PID: $!"
echo "Log: $worm_out.log"
echo "READ-ONLY report: $worm_python -m scripts.sensory_restart_search report --output-dir $worm_out"
