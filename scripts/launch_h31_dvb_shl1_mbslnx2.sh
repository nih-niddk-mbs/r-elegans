#!/bin/sh
# H3.1 DVB fits with SHL-1 floating from a prior that can reach zero (scripts/fit_avl2.py --cls DVB --float-all --shl1-absent) on mbslnx2, three seeds in parallel.
# Reason: CeNGEN L4 does not detect shl-1 in DVB (level 0), while the earlier DVB fits used the AVL SHL-1 prior (lognormal around 4 nS).
# Same layout as launch_h31_rmd_exp2_mbslnx2.sh: detached; unit tests (non-gating) -> preflight -> run only if the preflight passes; stage.txt in the run folder;
# three jobs pinned (taskset) to disjoint physical cores. R_ELEGANS_DATA_DIR is deliberately unset.
# Seeds and generations from the environment (SEED_A/B/C default 1 2 3, GENS default 40, POP default 30). Dry run: sh scripts/launch_h31_dvb_shl1_mbslnx2.sh --dry-run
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
export SEED_A=${SEED_A:-1} SEED_B=${SEED_B:-2} SEED_C=${SEED_C:-3} GENS=${GENS:-40} POP=${POP:-30}
worm_info=$("$worm_python" -c '
import os
from scripts.benchmark_cpu import physical_core_cpus
cpus, known = physical_core_cpus(sorted(os.sched_getaffinity(0)))
assert known, "physical CPU topology unknown"
jobs = 3
per = min(30, len(cpus) // jobs)
assert per >= 4, "fewer than 12 physical cores available"
print(per)
for j in range(jobs):
    print(",".join(map(str, cpus[j * per:(j + 1) * per])))
')
worm_w=$(printf '%s\n' "$worm_info" | sed -n 1p)
worm_out="$worm_res/h31-dvb-shl1-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "Workers per job: $worm_w (one per physical core); output: $worm_out; seeds $SEED_A $SEED_B $SEED_C"
echo "seed $SEED_A cores: $(printf '%s\n' "$worm_info" | sed -n 2p)"
echo "seed $SEED_B cores: $(printf '%s\n' "$worm_info" | sed -n 3p)"
echo "seed $SEED_C cores: $(printf '%s\n' "$worm_info" | sed -n 4p)"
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
    "$py" -m pytest tests/test_exp2_channel.py tests/test_ephys_priors.py tests/test_kinetic_tweaks.py -q -p no:cacheprovider > "$out/unit_tests.log" 2>&1 || true
    echo "preflight" > "$out/stage.txt"
    if "$py" -c "
import sys
sys.path.insert(0, \"scripts\")
import fit_avl2 as f
f._init()
f.class_targets(\"DVB\")
free, base = f.build_priors_exp2(True, True)
pri = {q.name: q for q in free}
assert len(free) == 69 and pri[\"g_SHL1\"].kind == \"halfnormal\" and pri[\"g_SHL1\"].sd == 4.0 and base[\"g_SHL1\"] == 0.0
print(\"preflight ok: DVB 69 parameters, g_SHL1 half-normal scale 4.0 nS\")
" > "$out/preflight.log" 2>&1; then
        echo "run (preflight ok): 3 jobs" > "$out/stage.txt"
        pids=""
        j=2
        for s in "$SEED_A" "$SEED_B" "$SEED_C"; do
            cores=$(sed -n ${j}p "$out/cores.txt")
            taskset -c "$cores" "$py" -u scripts/fit_avl2.py --cls DVB --float-all --shl1-absent --popsize "$POP" --gens "$GENS" --workers "$w" --seed "$s" --out "$out/DVB-shl1-seed$s" > "$out/DVB-shl1-seed$s.log" 2>&1 &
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
echo "H3.1 DVB + SHL-1 half-normal fits: popsize $POP, $GENS generations, seeds $SEED_A $SEED_B $SEED_C"
echo "PID: $!"
echo "Stage: cat $worm_out/stage.txt"
echo "Logs: $worm_out/*.log"
echo "READ-ONLY report: $worm_python scripts/report_h3_fit.py $worm_out/DVB-shl1-seed$SEED_A/fit_DVB_exp2_floatall_shl1abs_seed$SEED_A.json $worm_out/DVB-shl1-seed$SEED_B/fit_DVB_exp2_floatall_shl1abs_seed$SEED_B.json $worm_out/DVB-shl1-seed$SEED_C/fit_DVB_exp2_floatall_shl1abs_seed$SEED_C.json"
