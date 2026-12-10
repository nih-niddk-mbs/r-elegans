#!/bin/sh
# H3.0 DVB EXP-2 test on mbslnx2: DVB and AVL fits with EXP-2 held at the prior center (3.1 nS, no shift, no tau scale), seed 2,
# 20 generations, popsize 30, one worker per physical core (30 each, one pass per generation).
# Question: can DVB reach its targets with AVL's EXP-2, and does the AVL control (same procedure, Jiang's EXP-2) pass?
# Expected wall time about 1 hour (about 750 s for the first generation with JIT, about 160 s per later generation, from the
# 16-worker H3 run's logs), plus a few minutes for unit tests and the run-record snapshot; not a hard ceiling.
# Same layout as the other mbslnx2 launchers: detached; unit tests (non-gating) -> preflight -> run only if the preflight
# passes; stage.txt in the run folder; jobs pinned (taskset) to disjoint physical cores.
# Dry run (starts nothing, prints the core slices and commands): sh scripts/launch_h3_dvb_exp2_test_mbslnx2.sh --dry-run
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
jobs = 2
per = min(30, len(cpus) // jobs)
assert per >= 4, "fewer than 8 physical cores available"
print(per)
for j in range(jobs):
    print(",".join(map(str, cpus[j * per:(j + 1) * per])))
')
worm_w=$(printf '%s\n' "$worm_info" | sed -n 1p)
worm_c1=$(printf '%s\n' "$worm_info" | sed -n 2p)
worm_c2=$(printf '%s\n' "$worm_info" | sed -n 3p)
worm_out="$worm_res/h3-dvb-exp2-test-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "Workers per job: $worm_w (one per physical core); output: $worm_out"
echo "DVB fixed-EXP-2 cores: $worm_c1"
echo "AVL fixed-EXP-2 control cores: $worm_c2"
if [ "$worm_dry" = 1 ]; then
    echo "Dry run: nothing started."
    exit 0
fi
mkdir -p "$worm_out"
echo "starting" > "$worm_out/stage.txt"
nohup sh -c '
    cd "$1"; py="$2"; out="$3"; w="$4"; c1="$5"; c2="$6"
    export PYTHONPATH=. JAX_PLATFORMS=cpu JAX_DEFAULT_MATMUL_PRECISION=highest OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    unset R_ELEGANS_DATA_DIR
    echo "unit tests" > "$out/stage.txt"
    "$py" -m pytest tests/test_exp2_channel.py tests/test_ephys_priors.py -q -p no:cacheprovider > "$out/unit_tests.log" 2>&1 || true
    echo "preflight" > "$out/stage.txt"
    if "$py" -c "
import sys
sys.path.insert(0, \"scripts\")
import fit_avl2 as f
f.class_targets(\"AVL\"); f.class_targets(\"DVB\")
free, base = f.build_priors_exp2()
print(\"preflight ok\", len(free), \"free parameters before fixing EXP-2\")
" > "$out/preflight.log" 2>&1; then
        echo "run (preflight ok): 2 jobs" > "$out/stage.txt"
        taskset -c "$c1" "$py" -u scripts/fit_avl2.py --cls DVB --fix-exp2 --popsize 30 --gens 20 --workers "$w" --seed 2 --out "$out/DVB-fixexp2-seed2" > "$out/DVB-fixexp2-seed2.log" 2>&1 &
        p1=$!
        taskset -c "$c2" "$py" -u scripts/fit_avl2.py --cls AVL --fix-exp2 --popsize 30 --gens 20 --workers "$w" --seed 2 --out "$out/AVL-fixexp2-seed2" > "$out/AVL-fixexp2-seed2.log" 2>&1 &
        p2=$!
        bad=0
        wait "$p1" || bad=1
        wait "$p2" || bad=1
        if [ "$bad" = 0 ]; then
            echo "FINISHED: see the *.log files and report_h3_fit.py" > "$out/stage.txt"
        else
            echo "AT LEAST ONE JOB EXITED WITH AN ERROR: see the *.log files" > "$out/stage.txt"
        fi
    else
        echo "PREFLIGHT FAILED, jobs not started: see preflight.log" > "$out/stage.txt"
    fi
' sh "$worm_repo" "$worm_python" "$worm_out" "$worm_w" "$worm_c1" "$worm_c2" > /dev/null 2>&1 < /dev/null &
echo "H3 DVB EXP-2 test: DVB and AVL with EXP-2 fixed at the prior center (popsize 30, 20 generations; about 1 hour expected, not measured for this configuration)"
echo "PID: $!"
echo "Stage: cat $worm_out/stage.txt"
echo "Logs: $worm_out/*.log"
echo "READ-ONLY report: $worm_python $worm_repo/scripts/report_h3_fit.py $worm_out/DVB-fixexp2-seed2/fit_DVB_exp2_fixexp2_seed2.json $worm_out/AVL-fixexp2-seed2/fit_AVL_exp2_fixexp2_seed2.json"
