#!/bin/sh
# 3-hour 2-GPU Pure-Tonic (100% tonic, ZERO transient) Band-Gated RMS H1.2 Worm run on mbslnx2 (2x A100 80GB).
# Warm-starts directly from F1-exact (h31-fullstroke-8h/F1-exact/s2_prop_exact_seed51.json), which already has a
# 14-17 cycle pure-chemosensory H1.2 traveling-wave oscillator (wave_fwd +0.57/+0.89, stop 0.014, nocue 0.00025,
# sensory_blocked 0.0001, zero-shot agar +0.0225 BL/s), and permanently eliminates BOTH transient exploits:
#   1. chemo_tonic_min = 1.0 (100% pure tonic receptor occupancy sens.receptor - occ0; zero 2 s high-pass spike
#      — stated & evidenced H3.1 fix because h31-fullstroke-8h and h31-tonic-rms-2h showed any transient fraction
#      > 0 is exploited as a 0.5-cycle decaying ramp instead of a sustained periodic oscillator).
#   2. Parseval in-band [0.8, 2.5] Hz periodic RMS (scoring_mode=band_rms) + 2x cycle floor, which simultaneously
#      kills 0.5-cycle ramps, C-curls, and 6 Hz buzz while rewarding sustained periodic waves in late windows.
#
#   GPU 0 (P1-agar):   F1-exact -> 100% tonic SI agar crawling  (target +0.30 BL/s, pass >= +0.15 BL/s, seed 71)
#   GPU 1 (P2-liquid): F1-exact -> 100% tonic SI liquid swimming (target +0.10 BL/s, pass >= +0.05 BL/s, seed 72)
#
# All 194 H3.1 CORE single-cell params, 2,921 Fenyves signed edges, Wang 2024 NMJ signs, bias_pA=0,
# injected_current=0 pA, and SI Lighthill body mechanics remain 100% frozen.
# Followed by untruncated FULL 24 s H1.2 + late-window band-RMS + dt/2+h/2 + controls/ablations
# + unseen varied timing + zero-shot cross-medium (agar <-> liquid) validation.
# Dry run (starts nothing): sh scripts/launch_h31_3h_pure_tonic_mbslnx2.sh --dry-run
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
export F1_INIT=${F1_INIT:-/home/carsonc/r-elegans-results/h31-fullstroke-8h-20261216T040356Z-1713204/F1-exact/s2_prop_exact_seed51.json}
export POP=${POP:-128} GENS=${GENS:-20000} TRAIN_SECONDS=${TRAIN_SECONDS:-10800}
export CHEMO_TONIC_MIN=${CHEMO_TONIC_MIN:-1.0} SCORING_MODE=${SCORING_MODE:-band_rms} SIGMA0=${SIGMA0:-0.65}
export SEED_AGAR=${SEED_AGAR:-71} SEED_LIQUID=${SEED_LIQUID:-72}
worm_out="$worm_res/h31-pure-tonic-3h-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "H3.1 3-hour 2-GPU Pure-Tonic Band-RMS H1.2 run; output: $worm_out"
echo "Warm-start parent F1-exact: $F1_INIT"
echo "GPU 0 (P1-agar):   F1-exact -> SI agar crawling  (chemo_tonic_min=$CHEMO_TONIC_MIN, scoring=$SCORING_MODE, sigma0=$SIGMA0, seed $SEED_AGAR)"
echo "GPU 1 (P2-liquid): F1-exact -> SI liquid swimming (chemo_tonic_min=$CHEMO_TONIC_MIN, scoring=$SCORING_MODE, sigma0=$SIGMA0, seed $SEED_LIQUID)"
echo "Budget: TRAIN_SECONDS=$TRAIN_SECONDS (3h, POP=$POP, ~180 gens/GPU -> untruncated 24s H1.2 + cross-medium validation)"
JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0,1 JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false "$worm_python" -c '
import json, os, jax
assert jax.config.x64_enabled, "float64 required"
gpus = jax.devices("gpu")
assert len(gpus) >= 2, f"need 2 GPUs, found {gpus}"
d = json.load(open(os.environ["F1_INIT"]))
assert len(d["candidates"][0]["z"]) == 63 and d["control_mode"] == "sensory"
c_path = d["core_fit"]
dc = json.load(open(c_path))
assert dc["cls"] == "CORE" and dc["candidates"][0]["response"]["all_classes_ok"] == 1
print(f"Dry-run GPU & F1-exact check ok: {len(gpus)} GPUs ({gpus[0]}), F1-exact + CORE-seed1 verified")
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
d = json.load(open(os.environ[\"F1_INIT\"]))
dc = json.load(open(d[\"core_fit\"]))
tmin = os.environ[\"CHEMO_TONIC_MIN\"]
smode = os.environ[\"SCORING_MODE\"]
assert jax.config.x64_enabled and len(jax.devices(\"gpu\")) >= 2
assert len(d[\"candidates\"][0][\"z\"]) == 63 and d[\"control_mode\"] == \"sensory\"
assert dc[\"cls\"] == \"CORE\" and dc[\"candidates\"][0][\"response\"][\"all_classes_ok\"] == 1
print(f\"preflight ok: 2x A100 float64, F1-exact + CORE-seed1 verified, chemo_tonic_min={tmin} (100% pure tonic), scoring={smode}\")
"
    } > "$out/preflight.log" 2>&1; then
        echo "stage 1: 2-GPU 3h pure-tonic band-RMS H1.2 (TRAIN_SECONDS=$TRAIN_SECONDS, POP=$POP)" > "$out/stage.txt"
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" -u scripts/train_h31_tonic_rms_h12.py \
            --init-from "$F1_INIT" --medium agar --chemo-tonic-min "$CHEMO_TONIC_MIN" --scoring-mode "$SCORING_MODE" \
            --sigma0 "$SIGMA0" --popsize "$POP" --gens "$GENS" --train-seconds "$TRAIN_SECONDS" --seed "$SEED_AGAR" \
            --out "$out/P1-agar" > "$out/P1-agar.log" 2>&1 & p0=$!
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=1 "$py" -u scripts/train_h31_tonic_rms_h12.py \
            --init-from "$F1_INIT" --medium liquid --chemo-tonic-min "$CHEMO_TONIC_MIN" --scoring-mode "$SCORING_MODE" \
            --sigma0 "$SIGMA0" --popsize "$POP" --gens "$GENS" --train-seconds "$TRAIN_SECONDS" --seed "$SEED_LIQUID" \
            --out "$out/P2-liquid" > "$out/P2-liquid.log" 2>&1 & p1=$!
        bad=0
        wait "$p0" || bad=1
        wait "$p1" || bad=1
        if [ "$bad" != 0 ]; then
            echo "TRAINING FAILED: see P1/P2 logs" > "$out/stage.txt"
            exit 1
        fi
        f1="$out/P1-agar/tonic_rms_agar_seed$SEED_AGAR.json"
        f2="$out/P2-liquid/tonic_rms_liquid_seed$SEED_LIQUID.json"
        echo "stage 2: untruncated 24s H1.2 + cross-medium validation" > "$out/stage.txt"
        if JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" scripts/validate_h31_tonic_rms.py "$f1" "$f2" \
            > "$out/pure_tonic_validation.json" 2> "$out/pure_tonic_validation.err"; then
            echo "FINISHED: see pure_tonic_validation.json and *.log" > "$out/stage.txt"
        else
            echo "TRAIN FINISHED BUT VALIDATION FAILED: see pure_tonic_validation.err" > "$out/stage.txt"
        fi
    else
        echo "PREFLIGHT FAILED, jobs not started: see preflight.log" > "$out/stage.txt"
    fi
' sh "$worm_repo" "$worm_python" "$worm_out" > /dev/null 2>&1 < /dev/null &
echo "PID: $!"
echo "Stage: cat $worm_out/stage.txt"
echo "Logs: $worm_out/*.log"
echo "Output: $worm_out/pure_tonic_validation.json"
