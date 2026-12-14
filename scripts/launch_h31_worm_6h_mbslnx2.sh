#!/bin/sh
# H3.1 6-hour 2-GPU controllable closed-loop worm campaign on mbslnx2.
# Stage 0: unit tests (non-gating) + GPU/asset preflight (asserts 2 CUDA GPUs in float64, qualified CORE fits, 42 circuit params).
# Stage 1: runs updated 302-neuron bridge audit (bridge_v2_audit.json) on CORE seeds 1 & 2 (~1 min).
# Stage 2: 2 parallel A100 GPU jobs (GPU 0 = CORE-seed1, GPU 1 = CORE-seed2), popsize 32 vmap'd on GPU,
#          TRAIN_SECONDS=21600 (6 hours clean stop on generation boundary after atomic JSON checkpoint).
# Stage 3: untruncated post-run validation (worm_validation.json: reproduction, half-step convergence,
#          held-voltage control, sensory-blocked control, proprioception ablation, varied cue-timing generalization).
# R_ELEGANS_DATA_DIR is deliberately unset. Dry run (starts nothing): sh scripts/launch_h31_worm_6h_mbslnx2.sh --dry-run
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
cd "$worm_repo"
worm_dry=0
if [ "${1:-}" = "--dry-run" ]; then worm_dry=1; shift; fi
worm_res=${1:-/home/carsonc/r-elegans-results}
if pgrep -u "$(id -u)" -f 'python.*(scripts/(fit_avl2|fit_neuron_class|fit_cells_h31|fit_cord_slo2_ghk|fit_core_h31|train_h31_worm)[.]py|-m scripts[.](behavior_scoreboard|gait_|stop_|sensory_restart|evoked_drive|run_))' > /dev/null; then
    echo "A fit, train_h31_worm, gait, stop, sensory or run_ process is already active; nothing started." >&2
    exit 3
fi
unset R_ELEGANS_DATA_DIR
export CORE_DIR=${CORE_DIR:-/home/carsonc/r-elegans-results/h31-core-8h-20261214T035824Z-1495083}
export CORE1=${CORE1:-$CORE_DIR/CORE-seed1/fit_CORE_h31_seed1.json}
export CORE2=${CORE2:-$CORE_DIR/CORE-seed2/fit_CORE_h31_seed2.json}
export POP=${POP:-32} GENS=${GENS:-20000} TRAIN_SECONDS=${TRAIN_SECONDS:-21600}
export SEED_GPU0=${SEED_GPU0:-1} SEED_GPU1=${SEED_GPU1:-2}
export DT_S=${DT_S:-0.004} SUBSTEPS=${SUBSTEPS:-20}
worm_out="$worm_res/h31-worm-6h-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "H3.1 6-hour 2-GPU controllable worm run; output: $worm_out"
echo "GPU 0: CORE1=$CORE1 (seed $SEED_GPU0)"
echo "GPU 1: CORE2=$CORE2 (seed $SEED_GPU1)"
echo "Budget: TRAIN_SECONDS=$TRAIN_SECONDS (6h optimization, then untruncated bridge + validation), POP=$POP, DT_S=$DT_S, SUBSTEPS=$SUBSTEPS"
JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0,1 JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false "$worm_python" -c '
import json, os, jax
assert jax.config.x64_enabled, "float64 required"
gpus = jax.devices("gpu")
assert len(gpus) >= 2, f"need 2 GPUs, found {gpus}"
for k in ("CORE1", "CORE2"):
    p = os.environ[k]
    d = json.load(open(p))
    assert d["cls"] == "CORE" and d["candidates"][0]["response"]["all_classes_ok"] == 1, (p, d["cls"])
print(f"Dry-run GPU & CORE check ok: {len(gpus)} GPUs ({gpus[0]}), both CORE checkpoints qualified")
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
    echo "unit tests" > "$out/stage.txt"
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" "$py" -m pytest tests/test_h31_worm.py tests/test_core_h31_bridge.py tests/test_slo2_ghk.py -q -p no:cacheprovider > "$out/unit_tests.log" 2>&1 || true
    echo "preflight" > "$out/stage.txt"
    if JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0,1 "$py" -c "
import json, os, sys, jax
sys.path.insert(0, \"scripts\")
from r_elegans.body.h31_worm import circuit_priors
assert jax.config.x64_enabled and len(jax.devices(\"gpu\")) >= 2
pri = circuit_priors()
assert len(pri) == 42 and not any(p.kind == \"fixed\" for p in pri)
for k in (\"CORE1\", \"CORE2\"):
    d = json.load(open(os.environ[k]))
    assert d[\"cls\"] == \"CORE\" and d[\"candidates\"][0][\"response\"][\"all_classes_ok\"] == 1
print(\"preflight ok: 2 GPUs float64, 42 circuit params (0 fixed), both CORE checkpoints qualified\")
" > "$out/preflight.log" 2>&1; then
        echo "stage 1: bridge_v2_audit" > "$out/stage.txt"
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" scripts/bridge_h31_network.py "$CORE1" "$CORE2" > "$out/bridge_v2_audit.json" 2> "$out/bridge_v2_audit.err" || true
        echo "stage 2: 2-GPU optimization (TRAIN_SECONDS=$TRAIN_SECONDS)" > "$out/stage.txt"
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" -u scripts/train_h31_worm.py --core-fit "$CORE1" --popsize "$POP" --gens "$GENS" --train-seconds "$TRAIN_SECONDS" --dt-s "$DT_S" --brain-substeps "$SUBSTEPS" --seed "$SEED_GPU0" --out "$out/gpu0-core1-seed$SEED_GPU0" > "$out/gpu0-core1-seed$SEED_GPU0.log" 2>&1 & p0=$!
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=1 "$py" -u scripts/train_h31_worm.py --core-fit "$CORE2" --popsize "$POP" --gens "$GENS" --train-seconds "$TRAIN_SECONDS" --dt-s "$DT_S" --brain-substeps "$SUBSTEPS" --seed "$SEED_GPU1" --out "$out/gpu1-core2-seed$SEED_GPU1" > "$out/gpu1-core2-seed$SEED_GPU1.log" 2>&1 & p1=$!
        bad=0
        wait "$p0" || bad=1
        wait "$p1" || bad=1
        if [ "$bad" = 0 ]; then
            echo "stage 3: untruncated post-run validation" > "$out/stage.txt"
            f0="$out/gpu0-core1-seed$SEED_GPU0/h31_worm_seed$SEED_GPU0.json"
            f1="$out/gpu1-core2-seed$SEED_GPU1/h31_worm_seed$SEED_GPU1.json"
            JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" scripts/validate_h31_worm.py "$f0" "$f1" > "$out/worm_validation.json" 2> "$out/worm_validation.err" || bad=1
            if [ "$bad" = 0 ]; then
                echo "FINISHED: see bridge_v2_audit.json, worm_validation.json and *.log" > "$out/stage.txt"
            else
                echo "TRAIN FINISHED BUT VALIDATION FAILED: see worm_validation.err" > "$out/stage.txt"
            fi
        else
            echo "AT LEAST ONE GPU JOB EXITED WITH AN ERROR: see *.log" > "$out/stage.txt"
        fi
    else
        echo "PREFLIGHT FAILED, jobs not started: see preflight.log" > "$out/stage.txt"
    fi
' sh "$worm_repo" "$worm_python" "$worm_out" > /dev/null 2>&1 < /dev/null &
echo "PID: $!"
echo "Stage: cat $worm_out/stage.txt"
echo "Logs: $worm_out/*.log"
echo "Outputs: $worm_out/bridge_v2_audit.json, $worm_out/worm_validation.json"
