#!/bin/sh
# 8-hour 2-GPU H3.1 multi-experiment behavioral campaign on mbslnx2 (2x NVIDIA A100 80GB).
# Keeps ALL 194 H3.1 CORE single-cell params, 2,921 Fenyves signed edges, anatomical NMJ signs,
# bias_pA = 0, and SI Lighthill liquid mechanics 100% frozen; floats 63 circuit/proprio/NMJ params
# (including Yeon 2018 opposing SMDD/SMDV head stretch, Wen 2012 DB/VB stretch, D/V NMJ balance,
# Fenyves-undetermined SMD<->SMD reversal, and Liu 2018 tonic chemosensory plateau).
#
# Stage 0 (~2 min): CPU unit tests + 2-GPU float64 + git HEAD/status + Bridge v3 & CORE preflight.
# Stage 1 / Phase A (3.5 h x 2 A100s, POP=128):
#   GPU 0 (A1): CORE-seed1, AVB 10 pA + RIB 5 pA multi-cycle forward traveling-wave swimming (14 s).
#   GPU 1 (A2): CORE-seed2, AVB 10 pA only multi-cycle forward traveling-wave swimming (14 s).
#   Then untruncated Phase A validation -> phaseA_validation.json (24 s persistence, dose, dt/2, ablations).
# Stage 2 / Phase B (4.0 h x 2 A100s, POP=128, automatic warm-start from Phase A):
#   GPU 0 (B1): Warm-started from best Phase A -> pure chemosensory H1.2 Start/Sustain/Stop/Restart (24 s paired).
#   GPU 1 (B2): Warm-started from other Phase A -> command-gated H1.2 Start/Sustain/Stop/Restart (24 s paired).
# Stage 3 / Phase C (untruncated ~5 min): Phase B validation -> phaseB_validation.json.
#
# Dry run (starts nothing): sh scripts/launch_h31_8h_campaign_mbslnx2.sh --dry-run
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
cd "$worm_repo"
worm_dry=0
if [ "${1:-}" = "--dry-run" ]; then worm_dry=1; shift; fi
worm_res=${1:-/home/carsonc/r-elegans-results}
if pgrep -u "$(id -u)" -f 'python.*(scripts/(fit_avl2|fit_neuron_class|fit_cells_h31|fit_cord_slo2_ghk|fit_core_h31|train_h31_worm|train_h31_swim_stage1|train_h31_swim_stage1b|train_h31_stage2_control)[.]py|-m scripts[.](behavior_scoreboard|gait_|stop_|sensory_restart|evoked_drive|run_))' > /dev/null; then
    echo "A fit or worm training process is already active; nothing started." >&2
    exit 3
fi
unset R_ELEGANS_DATA_DIR
export CORE_DIR=${CORE_DIR:-/home/carsonc/r-elegans-results/h31-core-8h-20261214T035824Z-1495083}
export CORE1=${CORE1:-$CORE_DIR/CORE-seed1/fit_CORE_h31_seed1.json}
export CORE2=${CORE2:-$CORE_DIR/CORE-seed2/fit_CORE_h31_seed2.json}
export POP=${POP:-128} GENS=${GENS:-20000}
export PHASE_A_SECONDS=${PHASE_A_SECONDS:-12600}  # 3.5 hours
export PHASE_B_SECONDS=${PHASE_B_SECONDS:-14400}  # 4.0 hours
export SEED_A1=${SEED_A1:-1} SEED_A2=${SEED_A2:-2}
export SEED_B1=${SEED_B1:-11} SEED_B2=${SEED_B2:-12}
worm_out="$worm_res/h31-camp8h-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "H3.1 8-hour 2-GPU multi-experiment campaign; output: $worm_out"
echo "Phase A (${PHASE_A_SECONDS}s, POP=$POP): GPU 0 = A1 (CORE1, avb_rib), GPU 1 = A2 (CORE2, avb_only)"
echo "Phase B (${PHASE_B_SECONDS}s, POP=$POP): GPU 0 = B1 (pure chemosensory H1.2), GPU 1 = B2 (command H1.2)"
JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0,1 JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false "$worm_python" -c '
import json, os, jax
assert jax.config.x64_enabled, "float64 required"
gpus = jax.devices("gpu")
assert len(gpus) >= 2, f"need 2 GPUs, found {gpus}"
for k in ("CORE1", "CORE2"):
    d = json.load(open(os.environ[k]))
    assert d["cls"] == "CORE" and d["candidates"][0]["response"]["all_classes_ok"] == 1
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
        echo "git_status:"
        git status --short 2>/dev/null || true
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0,1 "$py" -c "
import json, os, sys, jax
sys.path.insert(0, \"scripts\")
from r_elegans.body.h31_worm import circuit_priors
from r_elegans.brain.conductance_network_h31 import H31NetworkConfig
assert jax.config.x64_enabled and len(jax.devices(\"gpu\")) >= 2
pri = circuit_priors()
cfg = H31NetworkConfig()
assert len(pri) == 63 and not any(p.kind == \"fixed\" for p in pri)
assert cfg.chemical_unit_nS == 0.035 and cfg.gap_unit_nS == 0.012 and cfg.release_offset_mV == 20.0
for k in (\"CORE1\", \"CORE2\"):
    d = json.load(open(os.environ[k]))
    assert d[\"cls\"] == \"CORE\" and d[\"candidates\"][0][\"response\"][\"all_classes_ok\"] == 1
print(\"preflight ok: 2x A100 float64, Bridge v3, 63 circuit params (0 fixed), both CORE qualified\")
"
    } > "$out/preflight.log" 2>&1; then
        echo "stage 1 (Phase A): 2-GPU multi-cycle swim (PHASE_A_SECONDS=$PHASE_A_SECONDS, POP=$POP)" > "$out/stage.txt"
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" -u scripts/train_h31_swim_stage1b.py \
            --core-fit "$CORE1" --drive-mode avb_rib --avb-pA 10.0 --rib-pA 5.0 \
            --popsize "$POP" --gens "$GENS" --train-seconds "$PHASE_A_SECONDS" --seed "$SEED_A1" \
            --out "$out/A1-core1-avb_rib" > "$out/A1-core1-avb_rib.log" 2>&1 & p0=$!
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=1 "$py" -u scripts/train_h31_swim_stage1b.py \
            --core-fit "$CORE2" --drive-mode avb_only --avb-pA 10.0 \
            --popsize "$POP" --gens "$GENS" --train-seconds "$PHASE_A_SECONDS" --seed "$SEED_A2" \
            --out "$out/A2-core2-avb_only" > "$out/A2-core2-avb_only.log" 2>&1 & p1=$!
        bad=0
        wait "$p0" || bad=1
        wait "$p1" || bad=1
        if [ "$bad" != 0 ]; then
            echo "PHASE A FAILED: see A1/A2 logs" > "$out/stage.txt"
            exit 1
        fi
        fA1="$out/A1-core1-avb_rib/phaseA_avb_rib_seed$SEED_A1.json"
        fA2="$out/A2-core2-avb_only/phaseA_avb_only_seed$SEED_A2.json"
        echo "stage 1b: untruncated Phase A validation" > "$out/stage.txt"
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" scripts/validate_h31_campaign.py --phase A "$fA1" "$fA2" \
            > "$out/phaseA_validation.json" 2> "$out/phaseA_validation.err" || true

        # Select better Phase A checkpoint for B1 (pure chemosensory H1.2) and other for B2 (command H1.2)
        sel=$("$py" -c "
import json, sys
d1, d2 = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
l1, l2 = d1[\"candidates\"][0][\"loss\"], d2[\"candidates\"][0][\"loss\"]
if l1 <= l2:
    print(sys.argv[1] + \"|\" + sys.argv[2] + f\"|A1({l1:.2f})<=A2({l2:.2f})\")
else:
    print(sys.argv[2] + \"|\" + sys.argv[1] + f\"|A2({l2:.2f})<A1({l1:.2f})\")
" "$fA1" "$fA2")
        BEST_A=$(echo "$sel" | cut -d"|" -f1)
        OTHER_A=$(echo "$sel" | cut -d"|" -f2)
        echo "B1_sensory_init=$BEST_A" > "$out/phaseB_selection.txt"
        echo "B2_command_init=$OTHER_A" >> "$out/phaseB_selection.txt"
        echo "rule=$(echo "$sel" | cut -d"|" -f3)" >> "$out/phaseB_selection.txt"

        echo "stage 2 (Phase B): 2-GPU warm-started H1.2 control (PHASE_B_SECONDS=$PHASE_B_SECONDS, POP=$POP)" > "$out/stage.txt"
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" -u scripts/train_h31_stage2_control.py \
            --init-from "$BEST_A" --control-mode sensory \
            --popsize "$POP" --gens "$GENS" --train-seconds "$PHASE_B_SECONDS" --seed "$SEED_B1" \
            --out "$out/B1-sensory-h12" > "$out/B1-sensory-h12.log" 2>&1 & q0=$!
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=1 "$py" -u scripts/train_h31_stage2_control.py \
            --init-from "$OTHER_A" --control-mode command \
            --popsize "$POP" --gens "$GENS" --train-seconds "$PHASE_B_SECONDS" --seed "$SEED_B2" \
            --out "$out/B2-command-h12" > "$out/B2-command-h12.log" 2>&1 & q1=$!
        bad2=0
        wait "$q0" || bad2=1
        wait "$q1" || bad2=1
        if [ "$bad2" != 0 ]; then
            echo "PHASE B FAILED (Phase A completed): see B1/B2 logs" > "$out/stage.txt"
            exit 1
        fi
        fB1="$out/B1-sensory-h12/phaseB_sensory_seed$SEED_B1.json"
        fB2="$out/B2-command-h12/phaseB_command_seed$SEED_B2.json"
        echo "stage 3 (Phase C): untruncated Phase B validation" > "$out/stage.txt"
        if JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" scripts/validate_h31_campaign.py --phase B "$fB1" "$fB2" \
            > "$out/phaseB_validation.json" 2> "$out/phaseB_validation.err"; then
            echo "FINISHED: see phaseA_validation.json, phaseB_validation.json, phaseB_selection.txt and *.log" > "$out/stage.txt"
        else
            echo "PHASE B FINISHED BUT VALIDATION FAILED: see phaseB_validation.err" > "$out/stage.txt"
        fi
    else
        echo "PREFLIGHT FAILED, jobs not started: see preflight.log" > "$out/stage.txt"
    fi
' sh "$worm_repo" "$worm_python" "$worm_out" > /dev/null 2>&1 < /dev/null &
echo "PID: $!"
echo "Stage: cat $worm_out/stage.txt"
echo "Logs: $worm_out/*.log"
echo "Outputs: $worm_out/phaseA_validation.json, $worm_out/phaseB_validation.json"
