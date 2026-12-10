#!/bin/sh
# H3.0 replicate electrophysiology fits on mbslnx2: AVL seeds 2 and 3, DVB seed 2, RMD seed 3 (kinetics free).
# Same layout as the other mbslnx2 launchers: detached; unit tests (non-gating) -> preflight -> run only if the preflight
# passes; stage.txt in the run folder; four jobs pinned (taskset) to disjoint physical cores, one worker per core.
# R_ELEGANS_DATA_DIR is deliberately unset: with it unset the bundled r_elegans/assets/single_compartment_v1.json (AWCON, RMD)
# is used, which is what the Mac runs used. AVL/DVB targets are in experiments/jiang_targets_v1.json (no raw data needed).
# Dry run (starts nothing, prints the core slices and commands): sh scripts/launch_h3_fits_mbslnx2.sh --dry-run
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
cd "$worm_repo"
worm_dry=0
if [ "${1:-}" = "--dry-run" ]; then worm_dry=1; shift; fi
worm_res=${1:-/home/carsonc/r-elegans-results}
if pgrep -u "$(id -u)" -f 'python.*(scripts/(fit_avl2|fit_neuron_class)[.]py|-m scripts[.](behavior_scoreboard|gait_|stop_|sensory_restart|evoked_drive|run_))' > /dev/null; then
    echo "A fit, gait, stop, sensory or run_ process is already active; nothing started." >&2
    exit 3
fi
unset R_ELEGANS_DATA_DIR
worm_info=$("$worm_python" -c '
import os
from scripts.benchmark_cpu import physical_core_cpus
cpus, known = physical_core_cpus(sorted(os.sched_getaffinity(0)))
assert known, "physical CPU topology unknown"
jobs = 4
per = min(30, len(cpus) // jobs)
assert per >= 4, "fewer than 16 physical cores available"
print(per)
for j in range(jobs):
    print(",".join(map(str, cpus[j * per:(j + 1) * per])))
')
worm_w=$(printf '%s\n' "$worm_info" | sed -n 1p)
worm_c1=$(printf '%s\n' "$worm_info" | sed -n 2p)
worm_c2=$(printf '%s\n' "$worm_info" | sed -n 3p)
worm_c3=$(printf '%s\n' "$worm_info" | sed -n 4p)
worm_c4=$(printf '%s\n' "$worm_info" | sed -n 5p)
worm_out="$worm_res/h3-fits-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "Workers per job: $worm_w (one per physical core); output: $worm_out"
echo "AVL seed 2 cores: $worm_c1"
echo "AVL seed 3 cores: $worm_c2"
echo "DVB seed 2 cores: $worm_c3"
echo "RMD seed 3 cores: $worm_c4"
if [ "$worm_dry" = 1 ]; then
    echo "Dry run: nothing started."
    exit 0
fi
mkdir -p "$worm_out"
echo "starting" > "$worm_out/stage.txt"
nohup sh -c '
    cd "$1"; py="$2"; out="$3"; w="$4"; c1="$5"; c2="$6"; c3="$7"; c4="$8"
    export PYTHONPATH=. JAX_PLATFORMS=cpu JAX_DEFAULT_MATMUL_PRECISION=highest OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    unset R_ELEGANS_DATA_DIR
    echo "unit tests" > "$out/stage.txt"
    "$py" -m pytest tests/test_exp2_channel.py tests/test_ephys_priors.py tests/test_kinetic_tweaks.py -q -p no:cacheprovider > "$out/unit_tests.log" 2>&1 || true
    echo "preflight" > "$out/stage.txt"
    if "$py" -c "
import sys
sys.path.insert(0, \"scripts\")
import fit_avl2 as f
from r_elegans.brain import ephys_priors as p
f.class_targets(\"AVL\"); f.class_targets(\"DVB\")
free, base = f.build_priors_exp2()
c, e = p.center_from_preset(\"RMD\")
print(\"preflight ok\", len(free), \"AVL/DVB free parameters\")
" > "$out/preflight.log" 2>&1; then
        echo "run (preflight ok): 4 jobs" > "$out/stage.txt"
        taskset -c "$c1" "$py" -u scripts/fit_avl2.py --cls AVL --popsize 30 --gens 30 --workers "$w" --seed 2 --out "$out/AVL-seed2" > "$out/AVL-seed2.log" 2>&1 &
        p1=$!
        taskset -c "$c2" "$py" -u scripts/fit_avl2.py --cls AVL --popsize 30 --gens 30 --workers "$w" --seed 3 --out "$out/AVL-seed3" > "$out/AVL-seed3.log" 2>&1 &
        p2=$!
        taskset -c "$c3" "$py" -u scripts/fit_avl2.py --cls DVB --popsize 30 --gens 30 --workers "$w" --seed 2 --out "$out/DVB-seed2" > "$out/DVB-seed2.log" 2>&1 &
        p3=$!
        taskset -c "$c4" "$py" -u scripts/fit_neuron_class.py --cls RMD --kinetics --popsize 30 --gens 30 --workers "$w" --seed 3 --out "$out/RMD-seed3" > "$out/RMD-seed3.log" 2>&1 &
        p4=$!
        bad=0
        wait "$p1" || bad=1
        wait "$p2" || bad=1
        wait "$p3" || bad=1
        wait "$p4" || bad=1
        if [ "$bad" = 0 ]; then
            echo "FINISHED: see the *.log files and report_h3_fit.py" > "$out/stage.txt"
        else
            echo "AT LEAST ONE JOB EXITED WITH AN ERROR: see the *.log files" > "$out/stage.txt"
        fi
    else
        echo "PREFLIGHT FAILED, jobs not started: see preflight.log" > "$out/stage.txt"
    fi
' sh "$worm_repo" "$worm_python" "$worm_out" "$worm_w" "$worm_c1" "$worm_c2" "$worm_c3" "$worm_c4" > /dev/null 2>&1 < /dev/null &
echo "H3 replicate fits: AVL seeds 2 and 3, DVB seed 2, RMD seed 3 (popsize 30, 30 generations; about 35 s per generation per worker after JIT on the Mac, not measured here)"
echo "PID: $!"
echo "Stage: cat $worm_out/stage.txt"
echo "Logs: $worm_out/*.log"
echo "READ-ONLY report: $worm_python scripts/report_h3_fit.py $worm_out/AVL-seed2/fit_AVL_exp2_seed2.json $worm_out/AVL-seed3/fit_AVL_exp2_seed3.json $worm_out/DVB-seed2/fit_DVB_exp2_seed2.json $worm_out/RMD-seed3/fit_RMD_kin.json"
