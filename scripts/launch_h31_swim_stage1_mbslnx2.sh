#!/bin/sh
# Gated Bridge v3 + Stage 1 H3.1 evoked forward liquid-swimming campaign (2 hours, 2 GPUs) on mbslnx2.
# Stage 0: unit tests (non-gating) + GPU/asset/git-SHA preflight.
# Stage 1 (HARD GATE, ~2 min): Bridge v3 audit with --assert-gate on CORE seeds 1 & 2 (bridge_v3_audit.json).
#          Stops cleanly without burning GPU time if coupled rest or multi-mV propagation fails the gate.
# Stage 2 (2 hours, 2 A100 GPUs): GPU 0 = CORE-seed1, GPU 1 = CORE-seed2, popsize 32 vmap'd on GPU,
#          constant DC AVB=10 pA forward command, 10 s rollout, TRAIN_SECONDS=7200 (~800 gens/GPU).
# Stage 3: untruncated post-run Stage 1 validation (swim_stage1_validation.json: exact reproduction,
#          20 s persistence, 0/5/15/20 pA AVB dose-response, dt/2+h/2 convergence, held-voltage,
#          proprioception ablation, and diacetyl 5 uM sensory baseline diagnostic).
# Flags: --dry-run (starts nothing), --bridge-only (stops after Stage 1 bridge_v3_audit.json).
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
cd "$worm_repo"
worm_dry=0
worm_bridge_only=0
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) worm_dry=1; shift ;;
        --bridge-only) worm_bridge_only=1; shift ;;
        *) break ;;
    esac
done
worm_res=${1:-/home/carsonc/r-elegans-results}
if pgrep -u "$(id -u)" -f 'python.*(scripts/(fit_avl2|fit_neuron_class|fit_cells_h31|fit_cord_slo2_ghk|fit_core_h31|train_h31_worm|train_h31_swim_stage1)[.]py|-m scripts[.](behavior_scoreboard|gait_|stop_|sensory_restart|evoked_drive|run_))' > /dev/null; then
    echo "A fit or worm training process is already active; nothing started." >&2
    exit 3
fi
unset R_ELEGANS_DATA_DIR
export CORE_DIR=${CORE_DIR:-/home/carsonc/r-elegans-results/h31-core-8h-20261214T035824Z-1495083}
export CORE1=${CORE1:-$CORE_DIR/CORE-seed1/fit_CORE_h31_seed1.json}
export CORE2=${CORE2:-$CORE_DIR/CORE-seed2/fit_CORE_h31_seed2.json}
export POP=${POP:-32} GENS=${GENS:-20000} TRAIN_SECONDS=${TRAIN_SECONDS:-7200}
export SEED_GPU0=${SEED_GPU0:-1} SEED_GPU1=${SEED_GPU1:-2}
export AVB_PA=${AVB_PA:-10.0} DT_S=${DT_S:-0.004} N_STEPS=${N_STEPS:-2500} SUBSTEPS=${SUBSTEPS:-20}
export BRIDGE_ONLY="$worm_bridge_only"
worm_out="$worm_res/h31-swim-s1-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "H3.1 Bridge v3 + Stage 1 evoked-swim run; output: $worm_out"
echo "GPU 0: CORE1=$CORE1 (seed $SEED_GPU0)"
echo "GPU 1: CORE2=$CORE2 (seed $SEED_GPU1)"
echo "Budget: TRAIN_SECONDS=$TRAIN_SECONDS (2h Stage 1 after hard Bridge v3 gate), POP=$POP, AVB=${AVB_PA}pA, N_STEPS=$N_STEPS, BRIDGE_ONLY=$BRIDGE_ONLY"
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
    echo "stage 0: unit tests" > "$out/stage.txt"
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" "$py" -m pytest tests/test_h31_worm.py tests/test_core_h31_bridge.py tests/test_slo2_ghk.py -q -p no:cacheprovider > "$out/unit_tests.log" 2>&1 || true
    echo "stage 0: preflight" > "$out/stage.txt"
    if {
        echo "git_head: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
        echo "git_dirty: $(git status --porcelain 2>/dev/null | wc -l | tr -d " ")"
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0,1 "$py" -c "
import json, os, sys, jax
sys.path.insert(0, \"scripts\")
from r_elegans.body.h31_worm import circuit_priors
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig
assert jax.config.x64_enabled and len(jax.devices(\"gpu\")) >= 2
pri = circuit_priors()
cfg = H31NetworkConfig()
assert len(pri) == 42 and not any(p.kind == \"fixed\" for p in pri)
assert cfg.chemical_unit_nS == 0.035 and cfg.gap_unit_nS == 0.012 and cfg.release_offset_mV == 20.0
for k in (\"CORE1\", \"CORE2\"):
    d = json.load(open(os.environ[k]))
    assert d[\"cls\"] == \"CORE\" and d[\"candidates\"][0][\"response\"][\"all_classes_ok\"] == 1
print(\"preflight ok: 2 GPUs float64, Bridge v3 (0.035/0.012 nS, +20/4 mV), 42 circuit params (0 fixed), both CORE qualified\")
"
    } > "$out/preflight.log" 2>&1; then
        echo "stage 1: bridge_v3_audit (HARD GATE)" > "$out/stage.txt"
        if JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" scripts/bridge_h31_network.py --assert-gate "$CORE1" "$CORE2" > "$out/bridge_v3_audit.json" 2> "$out/bridge_v3_audit.err"; then
            if [ "$BRIDGE_ONLY" = 1 ]; then
                echo "FINISHED (BRIDGE_ONLY): Bridge v3 gate PASSED, see bridge_v3_audit.json" > "$out/stage.txt"
            else
                echo "stage 2: 2-GPU Stage 1 evoked-swim (TRAIN_SECONDS=$TRAIN_SECONDS)" > "$out/stage.txt"
                JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" -u scripts/train_h31_swim_stage1.py --core-fit "$CORE1" --avb-pA "$AVB_PA" --popsize "$POP" --gens "$GENS" --train-seconds "$TRAIN_SECONDS" --dt-s "$DT_S" --n-steps "$N_STEPS" --brain-substeps "$SUBSTEPS" --seed "$SEED_GPU0" --out "$out/gpu0-core1-seed$SEED_GPU0" > "$out/gpu0-core1-seed$SEED_GPU0.log" 2>&1 & p0=$!
                JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=1 "$py" -u scripts/train_h31_swim_stage1.py --core-fit "$CORE2" --avb-pA "$AVB_PA" --popsize "$POP" --gens "$GENS" --train-seconds "$TRAIN_SECONDS" --dt-s "$DT_S" --n-steps "$N_STEPS" --brain-substeps "$SUBSTEPS" --seed "$SEED_GPU1" --out "$out/gpu1-core2-seed$SEED_GPU1" > "$out/gpu1-core2-seed$SEED_GPU1.log" 2>&1 & p1=$!
                bad=0
                wait "$p0" || bad=1
                wait "$p1" || bad=1
                if [ "$bad" = 0 ]; then
                    echo "stage 3: untruncated Stage 1 validation" > "$out/stage.txt"
                    f0="$out/gpu0-core1-seed$SEED_GPU0/h31_swim_stage1_seed$SEED_GPU0.json"
                    f1="$out/gpu1-core2-seed$SEED_GPU1/h31_swim_stage1_seed$SEED_GPU1.json"
                    JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" scripts/validate_h31_swim_stage1.py "$f0" "$f1" > "$out/swim_stage1_validation.json" 2> "$out/swim_stage1_validation.err" || bad=1
                    if [ "$bad" = 0 ]; then
                        echo "FINISHED: see bridge_v3_audit.json, swim_stage1_validation.json and *.log" > "$out/stage.txt"
                    else
                        echo "TRAIN FINISHED BUT VALIDATION FAILED: see swim_stage1_validation.err" > "$out/stage.txt"
                    fi
                else
                    echo "AT LEAST ONE GPU JOB EXITED WITH AN ERROR: see *.log" > "$out/stage.txt"
                fi
            fi
        else
            echo "BRIDGE V3 GATE FAILED (Stage 2 not started): see bridge_v3_audit.json and bridge_v3_audit.err" > "$out/stage.txt"
        fi
    else
        echo "PREFLIGHT FAILED, jobs not started: see preflight.log" > "$out/stage.txt"
    fi
' sh "$worm_repo" "$worm_python" "$worm_out" > /dev/null 2>&1 < /dev/null &
echo "PID: $!"
echo "Stage: cat $worm_out/stage.txt"
echo "Logs: $worm_out/*.log"
echo "Outputs: $worm_out/bridge_v3_audit.json, $worm_out/swim_stage1_validation.json"
