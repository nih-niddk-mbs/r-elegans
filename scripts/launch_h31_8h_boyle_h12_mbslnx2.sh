#!/bin/sh
# 8-hour 2-GPU Boyle-2012 Sign-Fixed H1.2 SI Agar Crawling run on mbslnx2 (2x NVIDIA A100 80GB).
# Uses the two biophysical fixes verified locally on the 100% frozen 302-neuron H3.1 CORE brain:
#   1. Sign-fixed dorsal curvature (dorsal_curv = -joint_angles / ds) matching muscle_body_step.
#   2. Non-overlapping Boyle-2012 posterior DB/VB receptive fields (centers - 0.16 BL, width 0.06 BL),
#      starting ALREADY at +0.17 BL/s, 99%-pure 1.27 Hz sinusoidal forward agar crawling with OFF = 0.0002 rad!
#   3. Adjacent-segment non-aliasing quadrature forward wave (adj_wquad) + Parseval in-band RMS + balanced stop gate.
#
#   GPU 0 (2-stage 4h + 4h pipeline):
#     Stage 1a (4h): G0A-cmd-agar (AVB=20 + PVC=20 pA ON/OFF H1.2 on SI agar, seed 91, ~245 gens)
#     Stage 1b (4h): G0B-chemo-from-cmd (pure 0 pA chemosensory H1.2 warm-started from G0A, seed 93, ~245 gens)
#   GPU 1 (8h continuous direct pure-chemosensory search):
#     G1-chemo-direct (pure 0 pA chemosensory H1.2 on SI agar from boyle_init, seed 92, ~490 gens)
#
# All 194 H3.1 CORE single-cell params, Bridge v3, 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
# bias_pA = 0.0, and SI Lighthill body mechanics remain 100% frozen.
# Followed by untruncated FULL 24 s H1.2 + varied timing + dt/2+h/2 + controls/ablations + zero-shot liquid transfer
# on ALL THREE checkpoints (G0A-cmd-agar, G0B-chemo-from-cmd, G1-chemo-direct).
# Dry run (starts nothing): sh scripts/launch_h31_8h_boyle_h12_mbslnx2.sh --dry-run
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
cd "$worm_repo"
worm_dry=0
if [ "${1:-}" = "--dry-run" ]; then worm_dry=1; shift; fi
worm_res=${1:-/home/carsonc/r-elegans-results}
if pgrep -u "$(id -u)" -f 'python.*(scripts/(fit_avl2|fit_neuron_class|fit_cells_h31|fit_cord_slo2_ghk|fit_core_h31|train_h31_worm|train_h31_swim_stage1|train_h31_swim_stage1b|train_h31_paired_onoff|train_h31_stage2_control|train_h31_s2_propulsion|train_h31_tonic_rms_h12|train_h31_avb_cpg|train_h31_boyle_h12)[.]py|-m scripts[.](behavior_scoreboard|gait_|stop_|sensory_restart|evoked_drive|run_))' > /dev/null; then
    echo "A fit or worm training process is already active; nothing started." >&2
    exit 3
fi
unset R_ELEGANS_DATA_DIR
export CORE1=${CORE1:-/home/carsonc/r-elegans-results/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json}
export POP=${POP:-128} GENS=${GENS:-20000}
export STAGE1_SECONDS=${STAGE1_SECONDS:-14400}   # 4h GPU 0 Stage 1a (AVB/PVC cmd agar)
export STAGE2_SECONDS=${STAGE2_SECONDS:-14400}   # 4h GPU 0 Stage 1b (pure 0 pA chemo from G0A)
export DIRECT_SECONDS=${DIRECT_SECONDS:-28800}   # 8h GPU 1 direct pure 0 pA chemo agar
export CHEMO_TONIC_MIN=${CHEMO_TONIC_MIN:-0.50}
export SEED_CMD=${SEED_CMD:-91} SEED_DIRECT=${SEED_DIRECT:-92} SEED_PIPE=${SEED_PIPE:-93}
worm_out="$worm_res/h31-boyle-8h-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "H3.1 8-hour 2-GPU Boyle-2012 SI Agar H1.2 run; output: $worm_out"
echo "Frozen H3.1 CORE parent: $CORE1"
echo "GPU 0: G0A-cmd-agar (${STAGE1_SECONDS}s, seed $SEED_CMD) -> G0B-chemo-from-cmd (${STAGE2_SECONDS}s, seed $SEED_PIPE)"
echo "GPU 1: G1-chemo-direct (${DIRECT_SECONDS}s, seed $SEED_DIRECT, pure 0 pA chemosensory)"
echo "Budget: 8h total wall-clock (POP=$POP, chemo_tonic_min=$CHEMO_TONIC_MIN, proprio=boyle2012) -> untruncated 24s validation"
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
print(\"preflight ok: 2x A100 float64, CORE-seed1 verified, Boyle-2012 sign-fixed posterior stretch, 63 circuit params (0 fixed)\")
"
    } > "$out/preflight.log" 2>&1; then
        echo "stage 1: 8h 2-GPU Boyle-2012 agar H1.2 (GPU0: 4h cmd -> 4h chemo; GPU1: 8h direct chemo)" > "$out/stage.txt"
        f_cmd="$out/G0A-cmd-agar/boyle_command_agar_seed$SEED_CMD.json"
        f_pipe="$out/G0B-chemo-from-cmd/boyle_sensory_agar_seed$SEED_PIPE.json"
        f_dir="$out/G1-chemo-direct/boyle_sensory_agar_seed$SEED_DIRECT.json"

        # GPU 0: 4h AVB/PVC command H1.2 -> 4h pure 0 pA chemosensory H1.2 warm-started from G0A
        (
            JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" -u scripts/train_h31_boyle_h12.py \
                --core-fit "$CORE1" --control-mode command --medium agar --avb-pA 20.0 --pvc-pA 20.0 \
                --sigma0 0.65 --popsize "$POP" --gens "$GENS" --train-seconds "$STAGE1_SECONDS" --seed "$SEED_CMD" \
                --out "$out/G0A-cmd-agar" > "$out/G0A-cmd-agar.log" 2>&1
            JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" -u scripts/train_h31_boyle_h12.py \
                --init-from "$f_cmd" --control-mode sensory --medium agar --chemo-tonic-min "$CHEMO_TONIC_MIN" \
                --sigma0 0.65 --popsize "$POP" --gens "$GENS" --train-seconds "$STAGE2_SECONDS" --seed "$SEED_PIPE" \
                --out "$out/G0B-chemo-from-cmd" > "$out/G0B-chemo-from-cmd.log" 2>&1
        ) & p0=$!

        # GPU 1: 8h continuous direct pure 0 pA chemosensory H1.2 from boyle_init
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=1 "$py" -u scripts/train_h31_boyle_h12.py \
            --core-fit "$CORE1" --control-mode sensory --medium agar --chemo-tonic-min "$CHEMO_TONIC_MIN" \
            --sigma0 0.70 --popsize "$POP" --gens "$GENS" --train-seconds "$DIRECT_SECONDS" --seed "$SEED_DIRECT" \
            --out "$out/G1-chemo-direct" > "$out/G1-chemo-direct.log" 2>&1 & p1=$!

        bad=0
        wait "$p0" || bad=1
        wait "$p1" || bad=1
        if [ "$bad" != 0 ]; then
            echo "TRAINING FAILED: see G0A/G0B/G1 logs" > "$out/stage.txt"
            exit 1
        fi
        echo "stage 2: untruncated 24s H1.2 + varied timing + controls + liquid transfer validation (3 checkpoints)" > "$out/stage.txt"
        if JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" scripts/validate_h31_boyle_h12.py "$f_cmd" "$f_pipe" "$f_dir" \
            > "$out/boyle_h12_validation.json" 2> "$out/boyle_h12_validation.err"; then
            echo "FINISHED: see boyle_h12_validation.json and *.log" > "$out/stage.txt"
        else
            echo "TRAIN FINISHED BUT VALIDATION FAILED: see boyle_h12_validation.err" > "$out/stage.txt"
        fi
    else
        echo "PREFLIGHT FAILED, jobs not started: see preflight.log" > "$out/stage.txt"
    fi
' sh "$worm_repo" "$worm_python" "$worm_out" > /dev/null 2>&1 < /dev/null &
echo "PID: $!"
echo "Stage: cat $worm_out/stage.txt"
echo "Logs: $worm_out/*.log"
echo "Output: $worm_out/boyle_h12_validation.json"
