#!/bin/sh
# H3.1 CORE 8-hour run on mbslnx2: multi-class shared-kinetics SLO2_FREE + GHK fits + 302-neuron CeNGEN bridge audit.
# Runs 6 jobs in parallel on disjoint physical cores:
#   Arm A (joint shared-kinetics CORE = VA5+VB6+VD5+AVA+RMD+ASER, 194 params, 46 train + 8 held-out targets): 3 seeds
#   Arm B (independent per-class controls: VD5_IV, AVA_IV, RMD_GHK, 68 params each): 1 seed each
# Optimization runs for TRAIN_SECONDS (default 28800 = 8 hours, clean stop at generation boundary after atomic checkpoint),
# followed by untruncated post-fit report (report.txt), ablations (ablations.json), and 302-neuron CeNGEN-mapped
# circuit bridge audit (network_bridge_audit.json).
# R_ELEGANS_DATA_DIR is deliberately unset (all target/CeNGEN assets live in Git). Dry run: sh scripts/launch_h31_core_8h_mbslnx2.sh --dry-run
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
cd "$worm_repo"
worm_dry=0
if [ "${1:-}" = "--dry-run" ]; then worm_dry=1; shift; fi
worm_res=${1:-/home/carsonc/r-elegans-results}
if pgrep -u "$(id -u)" -f 'python.*(scripts/(fit_avl2|fit_neuron_class|fit_cells_h31|fit_cord_slo2_ghk|fit_core_h31)[.]py|-m scripts[.](behavior_scoreboard|gait_|stop_|sensory_restart|evoked_drive|run_))' > /dev/null; then
    echo "A fit, gait, stop, sensory or run_ process is already active; nothing started." >&2
    exit 3
fi
unset R_ELEGANS_DATA_DIR
export SEED_A=${SEED_A:-1} SEED_B=${SEED_B:-2} SEED_C=${SEED_C:-3} SEED_CTRL=${SEED_CTRL:-1}
export POP=${POP:-40} GENS=${GENS:-20000} TRAIN_SECONDS=${TRAIN_SECONDS:-28800}
worm_info=$("$worm_python" -c '
import os
from scripts.benchmark_cpu import physical_core_cpus
cpus, known = physical_core_cpus(sorted(os.sched_getaffinity(0)))
assert known, "physical CPU topology unknown"
jobs = 6
per = min(30, len(cpus) // jobs)
assert per >= 4, "fewer than 24 physical cores available"
print(per)
for j in range(jobs):
    print(",".join(map(str, cpus[j * per:(j + 1) * per])))
')
worm_w=$(printf '%s\n' "$worm_info" | sed -n 1p)
worm_out="$worm_res/h31-core-8h-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "Workers per job: $worm_w (6 jobs, disjoint physical cores); output: $worm_out"
echo "Budget: TRAIN_SECONDS=$TRAIN_SECONDS (8h optimization, then untruncated report + ablations + 302-neuron bridge audit), POP=$POP, GENS_CAP=$GENS"
echo "CORE seed $SEED_A cores: $(printf '%s\n' "$worm_info" | sed -n 2p)"
echo "CORE seed $SEED_B cores: $(printf '%s\n' "$worm_info" | sed -n 3p)"
echo "CORE seed $SEED_C cores: $(printf '%s\n' "$worm_info" | sed -n 4p)"
echo "VD5_IV  seed $SEED_CTRL cores: $(printf '%s\n' "$worm_info" | sed -n 5p)"
echo "AVA_IV  seed $SEED_CTRL cores: $(printf '%s\n' "$worm_info" | sed -n 6p)"
echo "RMD_GHK seed $SEED_CTRL cores: $(printf '%s\n' "$worm_info" | sed -n 7p)"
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
    "$py" -m pytest tests/test_slo2_ghk.py tests/test_core_h31_bridge.py tests/test_voltage_clamp.py tests/test_ephys_priors.py -q -p no:cacheprovider > "$out/unit_tests.log" 2>&1 || true
    echo "preflight" > "$out/stage.txt"
    if "$py" -c "
import sys
sys.path.insert(0, \"scripts\")
import fit_core_h31 as fc
from r_elegans.assets import load_asset_document
fc._init()
for c, n in ((\"CORE\", 194), (\"VD5_IV\", 68), (\"AVA_IV\", 68), (\"RMD_GHK\", 68)):
    pri, _ = fc.build(c)
    assert len(pri) == n and not any(q.kind == \"fixed\" for q in pri), (c, len(pri))
    assert not any(q.name.endswith(\"calcium_reversal_mV\") for q in pri), c
cg = load_asset_document(\"cengen_channels_v1.json\")
assert cg[\"neuron_count\"] == 302 and cg[\"neurons_unmapped\"] == []
print(\"preflight ok: CORE(194) + VD5_IV/AVA_IV/RMD_GHK(68 each), none fixed, CeNGEN 302-neuron asset ok\")
" > "$out/preflight.log" 2>&1; then
        echo "run (preflight ok): 6 jobs (TRAIN_SECONDS=$TRAIN_SECONDS)" > "$out/stage.txt"
        pids=""
        c2=$(sed -n 2p "$out/cores.txt")
        c3=$(sed -n 3p "$out/cores.txt")
        c4=$(sed -n 4p "$out/cores.txt")
        c5=$(sed -n 5p "$out/cores.txt")
        c6=$(sed -n 6p "$out/cores.txt")
        c7=$(sed -n 7p "$out/cores.txt")
        taskset -c "$c2" "$py" -u scripts/fit_core_h31.py --cls CORE    --popsize "$POP" --gens "$GENS" --train-seconds "$TRAIN_SECONDS" --workers "$w" --seed "$SEED_A"    --out "$out/CORE-seed$SEED_A"      > "$out/CORE-seed$SEED_A.log" 2>&1 & pids="$pids $!"
        taskset -c "$c3" "$py" -u scripts/fit_core_h31.py --cls CORE    --popsize "$POP" --gens "$GENS" --train-seconds "$TRAIN_SECONDS" --workers "$w" --seed "$SEED_B"    --out "$out/CORE-seed$SEED_B"      > "$out/CORE-seed$SEED_B.log" 2>&1 & pids="$pids $!"
        taskset -c "$c4" "$py" -u scripts/fit_core_h31.py --cls CORE    --popsize "$POP" --gens "$GENS" --train-seconds "$TRAIN_SECONDS" --workers "$w" --seed "$SEED_C"    --out "$out/CORE-seed$SEED_C"      > "$out/CORE-seed$SEED_C.log" 2>&1 & pids="$pids $!"
        taskset -c "$c5" "$py" -u scripts/fit_core_h31.py --cls VD5_IV  --popsize "$POP" --gens "$GENS" --train-seconds "$TRAIN_SECONDS" --workers "$w" --seed "$SEED_CTRL" --out "$out/VD5_IV-seed$SEED_CTRL"  > "$out/VD5_IV-seed$SEED_CTRL.log" 2>&1 & pids="$pids $!"
        taskset -c "$c6" "$py" -u scripts/fit_core_h31.py --cls AVA_IV  --popsize "$POP" --gens "$GENS" --train-seconds "$TRAIN_SECONDS" --workers "$w" --seed "$SEED_CTRL" --out "$out/AVA_IV-seed$SEED_CTRL"  > "$out/AVA_IV-seed$SEED_CTRL.log" 2>&1 & pids="$pids $!"
        taskset -c "$c7" "$py" -u scripts/fit_core_h31.py --cls RMD_GHK --popsize "$POP" --gens "$GENS" --train-seconds "$TRAIN_SECONDS" --workers "$w" --seed "$SEED_CTRL" --out "$out/RMD_GHK-seed$SEED_CTRL" > "$out/RMD_GHK-seed$SEED_CTRL.log" 2>&1 & pids="$pids $!"
        bad=0
        for p in $pids; do wait "$p" || bad=1; done
        if [ "$bad" = 0 ]; then
            echo "post-fit report, ablations, and 302-neuron bridge audit" > "$out/stage.txt"
            core_files="$out/CORE-seed$SEED_A/fit_CORE_h31_seed$SEED_A.json $out/CORE-seed$SEED_B/fit_CORE_h31_seed$SEED_B.json $out/CORE-seed$SEED_C/fit_CORE_h31_seed$SEED_C.json"
            all_files="$core_files $out/VD5_IV-seed$SEED_CTRL/fit_VD5_IV_h31_seed$SEED_CTRL.json $out/AVA_IV-seed$SEED_CTRL/fit_AVA_IV_h31_seed$SEED_CTRL.json $out/RMD_GHK-seed$SEED_CTRL/fit_RMD_GHK_h31_seed$SEED_CTRL.json"
            "$py" scripts/report_h3_fit.py $all_files > "$out/report.txt" 2>&1 || bad=1
            "$py" scripts/ablate_core_h31.py $all_files > "$out/ablations.json" 2>&1 || bad=1
            "$py" scripts/bridge_h31_network.py $core_files > "$out/network_bridge_audit.json" 2>&1 || bad=1
            if [ "$bad" = 0 ]; then
                echo "FINISHED: see report.txt, ablations.json, network_bridge_audit.json and *.log" > "$out/stage.txt"
            else
                echo "FIT FINISHED BUT POST-FIT AUDIT FAILED: see report.txt, ablations.json, network_bridge_audit.json" > "$out/stage.txt"
            fi
        else
            echo "AT LEAST ONE FIT JOB EXITED WITH AN ERROR: see the *.log files" > "$out/stage.txt"
        fi
    else
        echo "PREFLIGHT FAILED, jobs not started: see preflight.log" > "$out/stage.txt"
    fi
' sh "$worm_repo" "$worm_python" "$worm_out" "$worm_w" > /dev/null 2>&1 < /dev/null &
echo "H3.1 CORE 8h fits + 302-neuron bridge: 3x CORE (seeds $SEED_A $SEED_B $SEED_C) + VD5_IV/AVA_IV/RMD_GHK controls (seed $SEED_CTRL), TRAIN_SECONDS=$TRAIN_SECONDS"
echo "PID: $!"
echo "Stage: cat $worm_out/stage.txt"
echo "Logs: $worm_out/*.log"
echo "Post-fit outputs (written automatically): $worm_out/report.txt, $worm_out/ablations.json, $worm_out/network_bridge_audit.json"
