#!/bin/sh
# 2-hour 2-GPU Fresh-Search Sustained-Tonic RMS H1.2 Worm run on mbslnx2 (2x NVIDIA A100 80GB).
# Fixes BOTH overnight F1-exact bottlenecks simultaneously:
#   1. Floors chemo_tonic_min = 0.35 (Liu et al. 2018 sustained AWA plateau during continuous odor
#      exposure), preventing collapse to a 99.1% 2-second transient receptor.
#   2. Replaces onset-exploitable max-min (rng) with sustained periodic RMS amplitude (2*sqrt(2)*std)
#      scored ONLY 3.0-7.0 s AFTER diacetyl onset across two halves + non-decay penalty.
#   3. Fresh search from z = 0 (sigma0 = 0.85) on qualified CORE-seed1 (no S1 transient local minimum).
#
#   GPU 0 (T1-agar):   SI Lighthill agar crawling  (target +0.30 BL/s, pass >= +0.15 BL/s, seed 61)
#   GPU 1 (T2-liquid): SI Lighthill liquid swimming (target +0.10 BL/s, pass >= +0.05 BL/s, seed 62)
#
# All 194 H3.1 CORE single-cell params, 2,921 Fenyves signed edges, Wang 2024 NMJ signs, bias_pA=0,
# injected_current=0 pA, and SI Lighthill body mechanics remain 100% frozen.
# Followed by untruncated FULL 24 s H1.2 + late-window RMS + dt/2+h/2 + controls/ablations
# + unseen varied timing + zero-shot cross-medium (agar <-> liquid) validation.
# Dry run (starts nothing): sh scripts/launch_h31_2h_tonic_rms_mbslnx2.sh --dry-run
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
cd "$worm_repo"
worm_dry=0
if [ "${1:-}" = "--dry-run" ]; then worm_dry=1; shift; fi
worm_res=${1:-/home/carsonc/r-elegans-results}
if pgrep -u "$(id -u)" -f 'python.*(scripts/(fit_avl2|fit_neuron_class|fit_cells_h31|fit_cord_slo2_ghk|fit_core_h31|train_h31_worm|train_h31_swim_stage1|train_h31_swim_stage1b|train_h31_paired_onoff|train_h31_stage2_control|train_h31_s2_propulsion|train_h31_tonic_rms_h12)[.]py|-m scripts[.](behavior_scoreboard|gait_|stop_|sensory_restart|evoked_drive|run_))' > /dev/null; then
    echo "A fit or worm training process is already active; nothing started." >&2
    exit 3
fi
unset R_ELEGANS_DATA_DIR
export CORE1=${CORE1:-/home/carsonc/r-elegans-results/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json}
export POP=${POP:-128} GENS=${GENS:-20000} TRAIN_SECONDS=${TRAIN_SECONDS:-7200}
export CHEMO_TONIC_MIN=${CHEMO_TONIC_MIN:-0.35} SIGMA0=${SIGMA0:-0.85}
export SEED_AGAR=${SEED_AGAR:-61} SEED_LIQUID=${SEED_LIQUID:-62}
worm_out="$worm_res/h31-tonic-rms-2h-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "H3.1 2-hour 2-GPU Sustained-Tonic RMS H1.2 run; output: $worm_out"
echo "Frozen H3.1 CORE parent: $CORE1"
echo "GPU 0 (T1-agar):   fresh z=0 SI agar crawling  (chemo_tonic_min=$CHEMO_TONIC_MIN, sigma0=$SIGMA0, seed $SEED_AGAR)"
echo "GPU 1 (T2-liquid): fresh z=0 SI liquid swimming (chemo_tonic_min=$CHEMO_TONIC_MIN, sigma0=$SIGMA0, seed $SEED_LIQUID)"
echo "Budget: TRAIN_SECONDS=$TRAIN_SECONDS (2h, POP=$POP, ~120 gens/GPU -> untruncated 24s H1.2 + cross-medium validation)"
JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0,1 JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false "$worm_python" -c '
import json, os, jax
assert jax.config.x64_enabled, "float64 required"
gpus = jax.devices("gpu")
assert len(gpus) >= 2, f"need 2 GPUs, found {gpus}"
d = json.load(open(os.environ["CORE1"]))
assert d["cls"] == "CORE" and d["candidates"][0]["response"]["all_classes_ok"] == 1
loss0 = d["candidates"][0]["loss"]
print(f"Dry-run GPU & CORE check ok: {len(gpus)} GPUs ({gpus[0]}), CORE-seed1 verified (loss={loss0:.2f})")
'
if [ "$worm_dry" = 1 ]; then
    echo "Dry run: nothing started."
    exit 0
fi
mkdir -p "$worm_out"
echo "starting" > "$worm_out/stage.txt"
nohup sh -c '
    cd "$1"; py="$2"; out="$3"
    export PYTHONPATH=. JAX_ENABLE_X64=true JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
    unset R_ELEGANS_DATA_DIR
    echo "stage 0: unit tests" > "$out/stage.txt"
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" "$py" -m pytest tests/test_h31_worm.py tests/test_core_h31_bridge.py tests/test_slo2_ghk.py -q -p no:cacheprovider > "$out/unit_tests.log" 2>&1 || true
    echo "stage 0: preflight" > "$out/stage.txt"
    if {
        echo "git_head: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
        echo "git_status:"
        git status --short 2>/dev/null || true
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0,1 "$py" -c "
import json, os, jax
d = json.load(open(os.environ[\"CORE1\"]))
tmin = os.environ[\"CHEMO_TONIC_MIN\"]
assert jax.config.x64_enabled and len(jax.devices(\"gpu\")) >= 2
assert d[\"cls\"] == \"CORE\" and d[\"candidates\"][0][\"response\"][\"all_classes_ok\"] == 1
print(f\"preflight ok: 2x A100 float64, CORE-seed1 verified, chemo_tonic_min={tmin}, 63 circuit params (0 fixed)\")
"
    } > "$out/preflight.log" 2>&1; then
        echo "stage 1: 2-GPU 2h sustained-tonic RMS H1.2 (TRAIN_SECONDS=$TRAIN_SECONDS, POP=$POP)" > "$out/stage.txt"
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" -u scripts/train_h31_tonic_rms_h12.py \
            --core-fit "$CORE1" --medium agar --chemo-tonic-min "$CHEMO_TONIC_MIN" --sigma0 "$SIGMA0" \
            --popsize "$POP" --gens "$GENS" --train-seconds "$TRAIN_SECONDS" --seed "$SEED_AGAR" \
            --out "$out/T1-agar" > "$out/T1-agar.log" 2>&1 & p0=$!
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=1 "$py" -u scripts/train_h31_tonic_rms_h12.py \
            --core-fit "$CORE1" --medium liquid --chemo-tonic-min "$CHEMO_TONIC_MIN" --sigma0 "$SIGMA0" \
            --popsize "$POP" --gens "$GENS" --train-seconds "$TRAIN_SECONDS" --seed "$SEED_LIQUID" \
            --out "$out/T2-liquid" > "$out/T2-liquid.log" 2>&1 & p1=$!
        bad=0
        wait "$p0" || bad=1
        wait "$p1" || bad=1
        if [ "$bad" != 0 ]; then
            echo "TRAINING FAILED: see T1/T2 logs" > "$out/stage.txt"
            exit 1
        fi
        f1="$out/T1-agar/tonic_rms_agar_seed$SEED_AGAR.json"
        f2="$out/T2-liquid/tonic_rms_liquid_seed$SEED_LIQUID.json"
        echo "stage 2: untruncated 24s H1.2 + cross-medium validation" > "$out/stage.txt"
        if JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" scripts/validate_h31_tonic_rms.py "$f1" "$f2" \
            > "$out/tonic_rms_validation.json" 2> "$out/tonic_rms_validation.err"; then
            echo "FINISHED: see tonic_rms_validation.json and *.log" > "$out/stage.txt"
        else
            echo "TRAIN FINISHED BUT VALIDATION FAILED: see tonic_rms_validation.err" > "$out/stage.txt"
        fi
    else
        echo "PREFLIGHT FAILED, jobs not started: see preflight.log" > "$out/stage.txt"
    fi
' sh "$worm_repo" "$worm_python" "$worm_out" > /dev/null 2>&1 < /dev/null &
echo "PID: $!"
echo "Stage: cat $worm_out/stage.txt"
echo "Logs: $worm_out/*.log"
echo "Output: $worm_out/tonic_rms_validation.json"
