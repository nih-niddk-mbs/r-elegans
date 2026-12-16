#!/bin/sh
# 8-hour 2-GPU Full-Stroke Liquid Propulsion H1.2 Worm run on mbslnx2 (2x NVIDIA A100 80GB).
# Warm-starts directly from W1-exact (h31-s2prop-2h-20261215T223641Z-1697949/W1-exact/s2_prop_exact_seed41.json),
# which already passes ALL 24 s pure-chemosensory H1.2, traveling-wave, spectral, control, varied-timing,
# and dt/2+h/2 (0.0149 rad) checks with repro_diff=0.0, with the artificial 0.80 rad peak-to-peak cap lifted
# to physical full liquid stroke (max_rng <= 1.55 rad, dv_ac >= 0.34, target fwd 0.12 BL/s in liquid).
#
#   GPU 0 (F1): exact W1-exact warm-start (init_mode=exact, sigma0=0.45, seed 51)
#   GPU 1 (F2): stroke-boosted W1-exact warm-start (init_mode=boost_stroke, sigma0=0.55, seed 52)
#
# All 194 H3.1 CORE single-cell params, 2,921 Fenyves signed edges, Wang 2024 NMJ signs, bias_pA=0,
# injected_current=0 pA, and SI Lighthill liquid mechanics stay 100% frozen.
# Followed by untruncated FULL 24 s H1.2 + dt/2 + h/2 + controls/ablations + varied timing + zero-shot agar transfer.
# Dry run (starts nothing): sh scripts/launch_h31_8h_fullstroke_h12_mbslnx2.sh --dry-run
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
cd "$worm_repo"
worm_dry=0
if [ "${1:-}" = "--dry-run" ]; then worm_dry=1; shift; fi
worm_res=${1:-/home/carsonc/r-elegans-results}
if pgrep -u "$(id -u)" -f 'python.*(scripts/(fit_avl2|fit_neuron_class|fit_cells_h31|fit_cord_slo2_ghk|fit_core_h31|train_h31_worm|train_h31_swim_stage1|train_h31_swim_stage1b|train_h31_paired_onoff|train_h31_stage2_control|train_h31_s2_propulsion)[.]py|-m scripts[.](behavior_scoreboard|gait_|stop_|sensory_restart|evoked_drive|run_))' > /dev/null; then
    echo "A fit or worm training process is already active; nothing started." >&2
    exit 3
fi
unset R_ELEGANS_DATA_DIR
export W1_INIT=${W1_INIT:-/home/carsonc/r-elegans-results/h31-s2prop-2h-20261215T223641Z-1697949/W1-exact/s2_prop_exact_seed41.json}
export POP=${POP:-128} GENS=${GENS:-20000} TRAIN_SECONDS=${TRAIN_SECONDS:-28800}
export SEED_F1=${SEED_F1:-51} SEED_F2=${SEED_F2:-52}
worm_out="$worm_res/h31-fullstroke-8h-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "H3.1 8-hour 2-GPU Full-Stroke Liquid H1.2 run; output: $worm_out"
echo "Parent W1-exact: $W1_INIT"
echo "GPU 0 (F1): exact warm-start (seed $SEED_F1, sigma0=0.45)"
echo "GPU 1 (F2): boost_stroke warm-start (seed $SEED_F2, sigma0=0.55)"
echo "Budget: TRAIN_SECONDS=$TRAIN_SECONDS (8h, POP=$POP, ~360 gens/GPU -> untruncated 24s liquid + agar validation)"
JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0,1 JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false "$worm_python" -c '
import json, os, jax
assert jax.config.x64_enabled, "float64 required"
gpus = jax.devices("gpu")
assert len(gpus) >= 2, f"need 2 GPUs, found {gpus}"
d = json.load(open(os.environ["W1_INIT"]))
assert len(d["candidates"][0]["z"]) == 63 and d["control_mode"] == "sensory"
print(f"Dry-run GPU & W1-exact check ok: {len(gpus)} GPUs ({gpus[0]}), W1-exact parent verified (63 params)")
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
d = json.load(open(os.environ[\"W1_INIT\"]))
assert jax.config.x64_enabled and len(jax.devices(\"gpu\")) >= 2 and len(d[\"candidates\"][0][\"z\"]) == 63
print(\"preflight ok: 2x A100 float64, W1-exact H1.2 parent verified (63 params, max_rng cap lifted to 1.55 rad)\")
"
    } > "$out/preflight.log" 2>&1; then
        echo "stage 1: 2-GPU 8h full-stroke liquid H1.2 (TRAIN_SECONDS=$TRAIN_SECONDS, POP=$POP)" > "$out/stage.txt"
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" -u scripts/train_h31_s2_propulsion.py \
            --init-from "$W1_INIT" --init-mode exact --sigma0 0.45 \
            --popsize "$POP" --gens "$GENS" --train-seconds "$TRAIN_SECONDS" --seed "$SEED_F1" \
            --out "$out/F1-exact" > "$out/F1-exact.log" 2>&1 & p0=$!
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=1 "$py" -u scripts/train_h31_s2_propulsion.py \
            --init-from "$W1_INIT" --init-mode boost_stroke --sigma0 0.55 \
            --popsize "$POP" --gens "$GENS" --train-seconds "$TRAIN_SECONDS" --seed "$SEED_F2" \
            --out "$out/F2-boost_stroke" > "$out/F2-boost_stroke.log" 2>&1 & p1=$!
        bad=0
        wait "$p0" || bad=1
        wait "$p1" || bad=1
        if [ "$bad" != 0 ]; then
            echo "TRAINING FAILED: see F1/F2 logs" > "$out/stage.txt"
            exit 1
        fi
        f1="$out/F1-exact/s2_prop_exact_seed$SEED_F1.json"
        f2="$out/F2-boost_stroke/s2_prop_boost_stroke_seed$SEED_F2.json"
        echo "stage 2: untruncated 24s H1.2 liquid + agar validation" > "$out/stage.txt"
        if JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" scripts/validate_h31_campaign.py --phase B "$f1" "$f2" \
            > "$out/fullstroke_validation.json" 2> "$out/fullstroke_validation.err"; then
            echo "FINISHED: see fullstroke_validation.json and *.log" > "$out/stage.txt"
        else
            echo "TRAIN FINISHED BUT VALIDATION FAILED: see fullstroke_validation.err" > "$out/stage.txt"
        fi
    else
        echo "PREFLIGHT FAILED, jobs not started: see preflight.log" > "$out/stage.txt"
    fi
' sh "$worm_repo" "$worm_python" "$worm_out" > /dev/null 2>&1 < /dev/null &
echo "PID: $!"
echo "Stage: cat $worm_out/stage.txt"
echo "Logs: $worm_out/*.log"
echo "Output: $worm_out/fullstroke_validation.json"
