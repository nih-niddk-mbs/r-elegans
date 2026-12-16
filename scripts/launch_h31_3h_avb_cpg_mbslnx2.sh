#!/bin/sh
# 3-hour 2-GPU Phase 1 AVB/RIB Command-Gated ON/OFF Motor-CPG run on mbslnx2 (2x NVIDIA A100 80GB).
# Decouples locomotion gait discovery from upstream chemosensory routing:
#   - Trial A (11.0 s): 0-7.5 s AVB=12 pA + RIB=6 pA ON (scored late 3.5-5.5 s & 5.5-7.5 s) -> 7.5-11.0 s 0 pA OFF
#     (scored 9.0-11.0 s to enforce true stopping from full-speed locomotion with zero hysteresis)
#   - Trial B (3.5 s): 0 pA No-Cue (scored 1.5-3.5 s to enforce dead-still rest)
#   - Non-aliasing cross-spectral quadrature forward wave (wave_quad in [-1, +1] inside [0.8, 2.5] Hz)
#   - Exact Parseval in-band [0.8, 2.5] Hz periodic RMS + strong uncapped OFF quiet penalty + quiet-gated speed bonus
#
#   GPU 0 (M1-agar):   SI agar crawling  (target +0.30 BL/s, pass >= +0.15 BL/s, seed 81)
#   GPU 1 (M2-liquid): SI liquid swimming (target +0.10 BL/s, pass >= +0.05 BL/s, seed 82)
#
# All 194 H3.1 CORE single-cell params, Bridge v3, 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
# bias_pA = 0.0, and SI Lighthill body mechanics remain 100% frozen.
# Followed by untruncated FULL 24 s command-gated H1.2 + varied timing + dt/2+h/2 + controls/dose + cross-medium validation.
# Dry run (starts nothing): sh scripts/launch_h31_3h_avb_cpg_mbslnx2.sh --dry-run
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
cd "$worm_repo"
worm_dry=0
if [ "${1:-}" = "--dry-run" ]; then worm_dry=1; shift; fi
worm_res=${1:-/home/carsonc/r-elegans-results}
if pgrep -u "$(id -u)" -f 'python.*(scripts/(fit_avl2|fit_neuron_class|fit_cells_h31|fit_cord_slo2_ghk|fit_core_h31|train_h31_worm|train_h31_swim_stage1|train_h31_swim_stage1b|train_h31_paired_onoff|train_h31_stage2_control|train_h31_s2_propulsion|train_h31_tonic_rms_h12|train_h31_avb_cpg)[.]py|-m scripts[.](behavior_scoreboard|gait_|stop_|sensory_restart|evoked_drive|run_))' > /dev/null; then
    echo "A fit or worm training process is already active; nothing started." >&2
    exit 3
fi
unset R_ELEGANS_DATA_DIR
export CORE1=${CORE1:-/home/carsonc/r-elegans-results/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json}
export POP=${POP:-128} GENS=${GENS:-20000} TRAIN_SECONDS=${TRAIN_SECONDS:-10800}
export DRIVE_MODE=${DRIVE_MODE:-avb_rib} AVB_PA=${AVB_PA:-12.0} RIB_PA=${RIB_PA:-6.0} SIGMA0=${SIGMA0:-0.85}
export SEED_AGAR=${SEED_AGAR:-81} SEED_LIQUID=${SEED_LIQUID:-82}
worm_out="$worm_res/h31-avb-cpg-3h-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "H3.1 3-hour 2-GPU Phase 1 AVB/RIB ON/OFF Motor-CPG run; output: $worm_out"
echo "Frozen H3.1 CORE parent: $CORE1"
echo "Drive: $DRIVE_MODE (AVB=$AVB_PA pA, RIB=$RIB_PA pA ON -> 0 pA OFF)"
echo "GPU 0 (M1-agar):   SI agar crawling  (seed $SEED_AGAR, target +0.30 BL/s, pass >= +0.15 BL/s)"
echo "GPU 1 (M2-liquid): SI liquid swimming (seed $SEED_LIQUID, target +0.10 BL/s, pass >= +0.05 BL/s)"
echo "Budget: TRAIN_SECONDS=$TRAIN_SECONDS (3h, POP=$POP, ~255 gens/GPU -> untruncated 24s H1.2 + cross-medium validation)"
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
assert jax.config.x64_enabled and len(jax.devices(\"gpu\")) >= 2
assert d[\"cls\"] == \"CORE\" and d[\"candidates\"][0][\"response\"][\"all_classes_ok\"] == 1
print(\"preflight ok: 2x A100 float64, CORE-seed1 verified, Phase 1 AVB/RIB ON/OFF Motor-CPG (non-aliasing wave_quad)\")
"
    } > "$out/preflight.log" 2>&1; then
        echo "stage 1: 2-GPU 3h Phase 1 AVB/RIB ON/OFF Motor-CPG (TRAIN_SECONDS=$TRAIN_SECONDS, POP=$POP)" > "$out/stage.txt"
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" -u scripts/train_h31_avb_cpg.py \
            --core-fit "$CORE1" --medium agar --drive-mode "$DRIVE_MODE" --avb-pA "$AVB_PA" --rib-pA "$RIB_PA" \
            --sigma0 "$SIGMA0" --popsize "$POP" --gens "$GENS" --train-seconds "$TRAIN_SECONDS" --seed "$SEED_AGAR" \
            --out "$out/M1-agar" > "$out/M1-agar.log" 2>&1 & p0=$!
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=1 "$py" -u scripts/train_h31_avb_cpg.py \
            --core-fit "$CORE1" --medium liquid --drive-mode "$DRIVE_MODE" --avb-pA "$AVB_PA" --rib-pA "$RIB_PA" \
            --sigma0 "$SIGMA0" --popsize "$POP" --gens "$GENS" --train-seconds "$TRAIN_SECONDS" --seed "$SEED_LIQUID" \
            --out "$out/M2-liquid" > "$out/M2-liquid.log" 2>&1 & p1=$!
        bad=0
        wait "$p0" || bad=1
        wait "$p1" || bad=1
        if [ "$bad" != 0 ]; then
            echo "TRAINING FAILED: see M1/M2 logs" > "$out/stage.txt"
            exit 1
        fi
        f1="$out/M1-agar/avb_cpg_agar_seed$SEED_AGAR.json"
        f2="$out/M2-liquid/avb_cpg_liquid_seed$SEED_LIQUID.json"
        echo "stage 2: untruncated 24s command-gated H1.2 + cross-medium validation" > "$out/stage.txt"
        if JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" scripts/validate_h31_avb_cpg.py "$f1" "$f2" \
            > "$out/avb_cpg_validation.json" 2> "$out/avb_cpg_validation.err"; then
            echo "FINISHED: see avb_cpg_validation.json and *.log" > "$out/stage.txt"
        else
            echo "TRAIN FINISHED BUT VALIDATION FAILED: see avb_cpg_validation.err" > "$out/stage.txt"
        fi
    else
        echo "PREFLIGHT FAILED, jobs not started: see preflight.log" > "$out/stage.txt"
    fi
' sh "$worm_repo" "$worm_python" "$worm_out" > /dev/null 2>&1 < /dev/null &
echo "PID: $!"
echo "Stage: cat $worm_out/stage.txt"
echo "Logs: $worm_out/*.log"
echo "Output: $worm_out/avb_cpg_validation.json"
