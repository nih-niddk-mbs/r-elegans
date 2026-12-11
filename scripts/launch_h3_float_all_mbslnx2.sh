#!/bin/sh
# H3.1 float-all electrophysiology fits on mbslnx2: AVL seed 1, DVB seeds 1 and 2, RMD seed 1.
# Zero-preset channels float (half-normal), kinetic tweaks for all 13 families, EXP-2 slope scale (AVL/DVB).
# Same layout as launch_h3_fits_mbslnx2.sh: detached; unit tests (non-gating) -> preflight -> run only if the
# preflight passes; stage.txt in the run folder; four jobs pinned (taskset) to disjoint physical cores.
# R_ELEGANS_DATA_DIR is deliberately unset (bundled presets).
# Dry run (starts nothing): sh scripts/launch_h3_float_all_mbslnx2.sh --dry-run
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
worm_out="$worm_res/h3-floatall-$(date -u +%Y%m%dT%H%M%SZ)-$$"
export SEED_AVL=${SEED_AVL:-1} SEED_DVB_A=${SEED_DVB_A:-1} SEED_DVB_B=${SEED_DVB_B:-2} SEED_RMD=${SEED_RMD:-1}
echo "Workers per job: $worm_w (one per physical core); output: $worm_out"
echo "AVL seed $SEED_AVL cores: $worm_c1"
echo "DVB seed $SEED_DVB_A cores: $worm_c2"
echo "DVB seed $SEED_DVB_B cores: $worm_c3"
echo "RMD seed $SEED_RMD cores: $worm_c4"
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
free, base = f.build_priors_exp2(True)
assert len(free) == 69, len(free)
c, e = p.center_from_preset(\"RMD\")
pr = p.build_priors(c, e, float_absent=True)
assert not any(q.kind == \"fixed\" for q in pr)
print(\"preflight ok\", len(free), \"AVL/DVB free parameters;\", len(pr), \"RMD parameters, none fixed\")
" > "$out/preflight.log" 2>&1; then
        echo "run (preflight ok): 4 jobs" > "$out/stage.txt"
        taskset -c "$c1" "$py" -u scripts/fit_avl2.py --cls AVL --float-all --popsize 30 --gens 40 --workers "$w" --seed "$SEED_AVL" --out "$out/AVL-seed$SEED_AVL" > "$out/AVL-seed$SEED_AVL.log" 2>&1 &
        p1=$!
        taskset -c "$c2" "$py" -u scripts/fit_avl2.py --cls DVB --float-all --popsize 30 --gens 40 --workers "$w" --seed "$SEED_DVB_A" --out "$out/DVB-seed$SEED_DVB_A" > "$out/DVB-seed$SEED_DVB_A.log" 2>&1 &
        p2=$!
        taskset -c "$c3" "$py" -u scripts/fit_avl2.py --cls DVB --float-all --popsize 30 --gens 40 --workers "$w" --seed "$SEED_DVB_B" --out "$out/DVB-seed$SEED_DVB_B" > "$out/DVB-seed$SEED_DVB_B.log" 2>&1 &
        p3=$!
        taskset -c "$c4" "$py" -u scripts/fit_neuron_class.py --cls RMD --kinetics --float-absent --popsize 30 --gens 40 --workers "$w" --seed "$SEED_RMD" --out "$out/RMD-seed$SEED_RMD" > "$out/RMD-seed$SEED_RMD.log" 2>&1 &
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
echo "H3.1 float-all fits: AVL seed $SEED_AVL, DVB seeds $SEED_DVB_A and $SEED_DVB_B, RMD seed $SEED_RMD (popsize 30, 40 generations)"
echo "PID: $!"
echo "Stage: cat $worm_out/stage.txt"
echo "Logs: $worm_out/*.log"
echo "READ-ONLY report: $worm_python scripts/report_h3_fit.py $worm_out/AVL-seed$SEED_AVL/fit_AVL_exp2_floatall_seed$SEED_AVL.json $worm_out/DVB-seed$SEED_DVB_A/fit_DVB_exp2_floatall_seed$SEED_DVB_A.json $worm_out/DVB-seed$SEED_DVB_B/fit_DVB_exp2_floatall_seed$SEED_DVB_B.json $worm_out/RMD-seed$SEED_RMD/fit_RMD_kin_floatabs.json"
