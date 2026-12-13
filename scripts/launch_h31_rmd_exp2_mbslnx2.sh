#!/bin/sh
# H3.1 RMD fits with EXP-2 floating on mbslnx2 (scripts/fit_neuron_class.py --cls RMD --kinetics --float-absent --exp2), three seeds in parallel.
# Same layout as launch_h31_awa_mbslnx2.sh: detached; unit tests (non-gating) -> preflight -> run only if the preflight passes; stage.txt in the run folder;
# three jobs pinned (taskset) to disjoint physical cores. R_ELEGANS_DATA_DIR is deliberately unset (bundled RMD preset).
# Seeds and generations from the environment (SEED_A/B/C default 1 2 3, GENS default 40, POP default 30). Dry run: sh scripts/launch_h31_rmd_exp2_mbslnx2.sh --dry-run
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
worm_out="$worm_res/h31-rmd-exp2-$(date -u +%Y%m%dT%H%M%SZ)-$$"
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
import json, sys
sys.path.insert(0, \"scripts\")
import fit_neuron_class as f
f._init()
c, e = f.pri_mod.center_from_preset(\"RMD\")
pr = f.pri_mod.build_priors(c, e, float_absent=True)
assert len(pr) == 65 and not any(q.kind == \"fixed\" for q in pr), len(pr)
r = json.load(open(\"experiments/ephys_priors_v1.json\"))[\"exp2_rules\"]
assert all(k in r for k in (\"conductance_center_nS\", \"sd_ln_conductance\", \"midpoint_shift_sd_mV\", \"tau_scale_sd_ln\", \"slope_scale_sd_ln\"))
print(\"preflight ok: RMD 65 parameters plus 4 EXP-2 = 69, none fixed\")
" > "$out/preflight.log" 2>&1; then
        echo "run (preflight ok): 3 jobs" > "$out/stage.txt"
        pids=""
        j=2
        for s in "$SEED_A" "$SEED_B" "$SEED_C"; do
            cores=$(sed -n ${j}p "$out/cores.txt")
            taskset -c "$cores" "$py" -u scripts/fit_neuron_class.py --cls RMD --kinetics --float-absent --exp2 --popsize "$POP" --gens "$GENS" --workers "$w" --seed "$s" --out "$out/RMD-exp2-seed$s" > "$out/RMD-exp2-seed$s.log" 2>&1 &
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
echo "H3.1 RMD + EXP-2 fits: popsize $POP, $GENS generations, seeds $SEED_A $SEED_B $SEED_C"
echo "PID: $!"
echo "Stage: cat $worm_out/stage.txt"
echo "Logs: $worm_out/*.log"
echo "READ-ONLY report: $worm_python scripts/report_h3_fit.py $worm_out/RMD-exp2-seed$SEED_A/fit_RMD_kin_floatabs_exp2.json $worm_out/RMD-exp2-seed$SEED_B/fit_RMD_kin_floatabs_exp2.json $worm_out/RMD-exp2-seed$SEED_C/fit_RMD_kin_floatabs_exp2.json"
