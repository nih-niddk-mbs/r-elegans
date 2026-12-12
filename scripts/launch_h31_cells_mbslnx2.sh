#!/bin/sh
# H3.1 fits for the remaining neuron classes on mbslnx2: VA5, VB6, VD5, AVA, ASER (scripts/fit_cells_h31.py), every parameter floating.
# Same layout as launch_h3_float_all_mbslnx2.sh: detached; unit tests (non-gating) -> preflight -> run only if the preflight passes;
# stage.txt in the run folder; five jobs pinned (taskset) to disjoint physical cores. R_ELEGANS_DATA_DIR is deliberately unset.
# Seed from the environment (SEED, default 1). Dry run (starts nothing): sh scripts/launch_h31_cells_mbslnx2.sh --dry-run
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
cd "$worm_repo"
worm_dry=0
if [ "${1:-}" = "--dry-run" ]; then worm_dry=1; shift; fi
worm_res=${1:-/home/carsonc/r-elegans-results}
if pgrep -u "$(id -u)" -f 'python.*(scripts/(fit_avl2|fit_neuron_class|fit_cells_h31)[.]py|-m scripts[.](behavior_scoreboard|gait_|stop_|sensory_restart|evoked_drive|run_))' > /dev/null; then
    echo "A fit, gait, stop, sensory or run_ process is already active; nothing started." >&2
    exit 3
fi
unset R_ELEGANS_DATA_DIR
export SEED=${SEED:-1}
worm_info=$("$worm_python" -c '
import os
from scripts.benchmark_cpu import physical_core_cpus
cpus, known = physical_core_cpus(sorted(os.sched_getaffinity(0)))
assert known, "physical CPU topology unknown"
jobs = 5
per = min(30, len(cpus) // jobs)
assert per >= 4, "fewer than 20 physical cores available"
print(per)
for j in range(jobs):
    print(",".join(map(str, cpus[j * per:(j + 1) * per])))
')
worm_w=$(printf '%s\n' "$worm_info" | sed -n 1p)
worm_out="$worm_res/h31-cells-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "Workers per job: $worm_w (one per physical core); output: $worm_out; seed $SEED"
j=2
for c in VA5 VB6 VD5 AVA ASER; do
    echo "$c cores: $(printf '%s\n' "$worm_info" | sed -n ${j}p)"
    j=$((j + 1))
done
if [ "$worm_dry" = 1 ]; then
    echo "Dry run: nothing started."
    exit 0
fi
mkdir -p "$worm_out"
echo "starting" > "$worm_out/stage.txt"
printf '%s\n' "$worm_info" > "$worm_out/cores.txt"
nohup sh -c '
    cd "$1"; py="$2"; out="$3"; w="$4"
    export PYTHONPATH=. JAX_PLATFORMS=cpu JAX_DEFAULT_MATMUL_PRECISION=highest OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    unset R_ELEGANS_DATA_DIR
    echo "unit tests" > "$out/stage.txt"
    "$py" -m pytest tests/test_voltage_clamp.py tests/test_ephys_priors.py tests/test_exp2_channel.py -q -p no:cacheprovider > "$out/unit_tests.log" 2>&1 || true
    echo "preflight" > "$out/stage.txt"
    if "$py" -c "
import sys
sys.path.insert(0, \"scripts\")
import fit_cells_h31 as f
f._init()
for c in (\"VA5\", \"VB6\", \"VD5\", \"AVA\", \"ASER\"):
    pri, t = f.build(c)
    assert len(pri) == 65 and not any(q.kind == \"fixed\" for q in pri), (c, len(pri))
print(\"preflight ok: 5 classes, 65 parameters each, none fixed\")
" > "$out/preflight.log" 2>&1; then
        echo "run (preflight ok): 5 jobs" > "$out/stage.txt"
        bad_list=""
        pids=""
        j=2
        for c in VA5 VB6 VD5 AVA ASER; do
            cores=$(sed -n ${j}p "$out/cores.txt")
            taskset -c "$cores" "$py" -u scripts/fit_cells_h31.py --cls "$c" --popsize 30 --gens 40 --workers "$w" --seed "$SEED" --out "$out/$c-seed$SEED" > "$out/$c-seed$SEED.log" 2>&1 &
            pids="$pids $!"
            j=$((j + 1))
        done
        bad=0
        for p in $pids; do wait "$p" || bad=1; done
        if [ "$bad" = 0 ]; then
            echo "FINISHED: see the *.log files and report_h3_fit.py" > "$out/stage.txt"
        else
            echo "AT LEAST ONE JOB EXITED WITH AN ERROR: see the *.log files" > "$out/stage.txt"
        fi
    else
        echo "PREFLIGHT FAILED, jobs not started: see preflight.log" > "$out/stage.txt"
    fi
' sh "$worm_repo" "$worm_python" "$worm_out" "$worm_w" > /dev/null 2>&1 < /dev/null &
echo "H3.1 remaining-class fits: VA5, VB6, VD5, AVA, ASER (popsize 30, 40 generations, seed $SEED)"
echo "PID: $!"
echo "Stage: cat $worm_out/stage.txt"
echo "Logs: $worm_out/*.log"
echo "READ-ONLY report: $worm_python scripts/report_h3_fit.py $worm_out/VA5-seed$SEED/fit_VA5_h31_seed$SEED.json $worm_out/VB6-seed$SEED/fit_VB6_h31_seed$SEED.json $worm_out/VD5-seed$SEED/fit_VD5_h31_seed$SEED.json $worm_out/AVA-seed$SEED/fit_AVA_h31_seed$SEED.json $worm_out/ASER-seed$SEED/fit_ASER_h31_seed$SEED.json"
