#!/bin/sh
# H3.1 AWA fits on mbslnx2 (scripts/fit_cells_h31.py --cls AWA, protocol in scripts/awa_protocol.py), three seeds in parallel.
# Same layout as launch_h31_cells_mbslnx2.sh: detached; unit tests (non-gating) -> preflight -> run only if the preflight passes;
# stage.txt in the run folder; three jobs pinned (taskset) to disjoint physical cores. R_ELEGANS_DATA_DIR is deliberately unset.
# Seeds from the environment (SEED_A, SEED_B, SEED_C; defaults 1, 2, 3). Dry run: sh scripts/launch_h31_awa_mbslnx2.sh --dry-run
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
export SEED_A=${SEED_A:-1} SEED_B=${SEED_B:-2} SEED_C=${SEED_C:-3} GENS=${GENS:-60} POP=${POP:-30}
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
worm_out="$worm_res/h31-awa-$(date -u +%Y%m%dT%H%M%SZ)-$$"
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
    "$py" -m pytest tests/test_awa_protocol.py tests/test_voltage_clamp.py tests/test_ephys_priors.py -q -p no:cacheprovider > "$out/unit_tests.log" 2>&1 || true
    echo "preflight" > "$out/stage.txt"
    if "$py" -c "
import sys
sys.path.insert(0, \"scripts\")
import fit_cells_h31 as f
f._init()
pri, t = f.build(\"AWA\")
assert len(pri) == 65 and not any(q.kind == \"fixed\" for q in pri), len(pri)
print(\"preflight ok: AWA, 65 parameters, none fixed\")
" > "$out/preflight.log" 2>&1; then
        echo "run (preflight ok): 3 jobs" > "$out/stage.txt"
        pids=""
        j=2
        for s in "$SEED_A" "$SEED_B" "$SEED_C"; do
            cores=$(sed -n ${j}p "$out/cores.txt")
            taskset -c "$cores" "$py" -u scripts/fit_cells_h31.py --cls AWA --popsize "$POP" --gens "$GENS" ${INIT_FROM:+--init-from "$INIT_FROM" --init-sigma "${INIT_SIGMA:-0.3}"} --workers "$w" --seed "$s" --out "$out/AWA-seed$s" > "$out/AWA-seed$s.log" 2>&1 &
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
echo "H3.1 AWA fits: popsize $POP, $GENS generations, seeds $SEED_A $SEED_B $SEED_C"
echo "PID: $!"
echo "Stage: cat $worm_out/stage.txt"
echo "Logs: $worm_out/*.log"
echo "READ-ONLY report: $worm_python scripts/report_h3_fit.py $worm_out/AWA-seed$SEED_A/fit_AWA_h31_seed$SEED_A.json $worm_out/AWA-seed$SEED_B/fit_AWA_h31_seed$SEED_B.json $worm_out/AWA-seed$SEED_C/fit_AWA_h31_seed$SEED_C.json"
