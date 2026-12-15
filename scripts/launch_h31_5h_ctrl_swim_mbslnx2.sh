#!/bin/sh
# 5-hour 2-GPU H3.1 controllable 1:1-locked forward-swimming campaign on mbslnx2 (2x NVIDIA A100 80GB).
# All 194 H3.1 CORE single-cell params, 2,921 Fenyves signed edges, Wang 2024 NMJ signs, bias_pA = 0,
# and SI Lighthill liquid body mechanics remain 100% frozen; 63 circuit/proprio/NMJ params float.
#
# Stage 0 (~2 min): CPU unit tests + 2-GPU float64 + git HEAD/status + Bridge v3 & CORE preflight.
# Phase 1 (3.0 h = 10800 s x 2 A100s, POP=128, paired 10 s ON + 6 s OFF with 1:1 freq lock & <=2.4 Hz cap):
#   GPU 0 (S1): CORE-seed1, pure chemosensory paired Diacetyl 5 uM ON vs No-Cue OFF (0 pA injected).
#   GPU 1 (C1): CORE-seed2, command-gated paired AVB 10 pA + RIB 5 pA ON vs 0 pA OFF.
#   Then untruncated Phase 1 validation -> phase1_validation.json (20 s persistence, dt/2+h/2, ablations).
# Phase 2 (1.75 h = 6300 s x 2 A100s, POP=128, warm-started from S1 & C1 onto 24 s paired H1.2):
#   GPU 0 (S2): warm-started from S1 -> pure chemosensory H1.2 Start/Sustain/Stop/Restart + No-Cue.
#   GPU 1 (C2): warm-started from C1 -> command-gated H1.2 Start/Sustain/Stop/Restart + No-Cue.
# Stage 3 (untruncated ~5 min): Phase 2 validation -> phase2_validation.json.
#
# Dry run (starts nothing): sh scripts/launch_h31_5h_ctrl_swim_mbslnx2.sh --dry-run
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
cd "$worm_repo"
worm_dry=0
if [ "${1:-}" = "--dry-run" ]; then worm_dry=1; shift; fi
worm_res=${1:-/home/carsonc/r-elegans-results}
if pgrep -u "$(id -u)" -f 'python.*(scripts/(fit_avl2|fit_neuron_class|fit_cells_h31|fit_cord_slo2_ghk|fit_core_h31|train_h31_worm|train_h31_swim_stage1|train_h31_swim_stage1b|train_h31_paired_onoff|train_h31_stage2_control)[.]py|-m scripts[.](behavior_scoreboard|gait_|stop_|sensory_restart|evoked_drive|run_))' > /dev/null; then
    echo "A fit or worm training process is already active; nothing started." >&2
    exit 3
fi
unset R_ELEGANS_DATA_DIR
export CORE_DIR=${CORE_DIR:-/home/carsonc/r-elegans-results/h31-core-8h-20261214T035824Z-1495083}
export CORE1=${CORE1:-$CORE_DIR/CORE-seed1/fit_CORE_h31_seed1.json}
export CORE2=${CORE2:-$CORE_DIR/CORE-seed2/fit_CORE_h31_seed2.json}
export POP=${POP:-128} GENS=${GENS:-20000}
export PHASE1_SECONDS=${PHASE1_SECONDS:-10800}  # 3.00 hours
export PHASE2_SECONDS=${PHASE2_SECONDS:-6300}   # 1.75 hours
export SEED_S1=${SEED_S1:-21} SEED_C1=${SEED_C1:-22}
export SEED_S2=${SEED_S2:-31} SEED_C2=${SEED_C2:-32}
worm_out="$worm_res/h31-ctrl5h-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "H3.1 5-hour 2-GPU controllable 1:1-locked swim campaign; output: $worm_out"
echo "Phase 1 (${PHASE1_SECONDS}s, POP=$POP): GPU 0 = S1 (CORE1, sensory ON/OFF), GPU 1 = C1 (CORE2, command ON/OFF)"
echo "Phase 2 (${PHASE2_SECONDS}s, POP=$POP): GPU 0 = S2 (sensory H1.2 from S1), GPU 1 = C2 (command H1.2 from C1)"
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
        echo "stage 1 (Phase 1): 2-GPU paired ON/OFF 1:1 swim (PHASE1_SECONDS=$PHASE1_SECONDS, POP=$POP)" > "$out/stage.txt"
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" -u scripts/train_h31_paired_onoff.py \
            --core-fit "$CORE1" --control-mode sensory \
            --popsize "$POP" --gens "$GENS" --train-seconds "$PHASE1_SECONDS" --seed "$SEED_S1" \
            --out "$out/S1-core1-sensory" > "$out/S1-core1-sensory.log" 2>&1 & p0=$!
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=1 "$py" -u scripts/train_h31_paired_onoff.py \
            --core-fit "$CORE2" --control-mode command --drive-mode avb_rib --avb-pA 10.0 --rib-pA 5.0 \
            --popsize "$POP" --gens "$GENS" --train-seconds "$PHASE1_SECONDS" --seed "$SEED_C1" \
            --out "$out/C1-core2-command" > "$out/C1-core2-command.log" 2>&1 & p1=$!
        bad=0
        wait "$p0" || bad=1
        wait "$p1" || bad=1
        if [ "$bad" != 0 ]; then
            echo "PHASE 1 FAILED: see S1/C1 logs" > "$out/stage.txt"
            exit 1
        fi
        fS1="$out/S1-core1-sensory/phase1_sensory_seed$SEED_S1.json"
        fC1="$out/C1-core2-command/phase1_command_seed$SEED_C1.json"
        echo "stage 1b: untruncated Phase 1 validation" > "$out/stage.txt"
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" scripts/validate_h31_campaign.py --phase P1 "$fS1" "$fC1" \
            > "$out/phase1_validation.json" 2> "$out/phase1_validation.err" || true

        echo "stage 2 (Phase 2): 2-GPU warm-started 24s H1.2 (PHASE2_SECONDS=$PHASE2_SECONDS, POP=$POP)" > "$out/stage.txt"
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" -u scripts/train_h31_stage2_control.py \
            --init-from "$fS1" --control-mode sensory \
            --popsize "$POP" --gens "$GENS" --train-seconds "$PHASE2_SECONDS" --seed "$SEED_S2" \
            --out "$out/S2-sensory-h12" > "$out/S2-sensory-h12.log" 2>&1 & q0=$!
        JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=1 "$py" -u scripts/train_h31_stage2_control.py \
            --init-from "$fC1" --control-mode command \
            --popsize "$POP" --gens "$GENS" --train-seconds "$PHASE2_SECONDS" --seed "$SEED_C2" \
            --out "$out/C2-command-h12" > "$out/C2-command-h12.log" 2>&1 & q1=$!
        bad2=0
        wait "$q0" || bad2=1
        wait "$q1" || bad2=1
        if [ "$bad2" != 0 ]; then
            echo "PHASE 2 FAILED (Phase 1 completed): see S2/C2 logs" > "$out/stage.txt"
            exit 1
        fi
        fS2="$out/S2-sensory-h12/phaseB_sensory_seed$SEED_S2.json"
        fC2="$out/C2-command-h12/phaseB_command_seed$SEED_C2.json"
        echo "stage 3: untruncated Phase 2 validation" > "$out/stage.txt"
        if JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 "$py" scripts/validate_h31_campaign.py --phase B "$fS2" "$fC2" \
            > "$out/phase2_validation.json" 2> "$out/phase2_validation.err"; then
            echo "FINISHED: see phase1_validation.json, phase2_validation.json and *.log" > "$out/stage.txt"
        else
            echo "PHASE 2 FINISHED BUT VALIDATION FAILED: see phase2_validation.err" > "$out/stage.txt"
        fi
    else
        echo "PREFLIGHT FAILED, jobs not started: see preflight.log" > "$out/stage.txt"
    fi
' sh "$worm_repo" "$worm_python" "$worm_out" > /dev/null 2>&1 < /dev/null &
echo "PID: $!"
echo "Stage: cat $worm_out/stage.txt"
echo "Logs: $worm_out/*.log"
echo "Outputs: $worm_out/phase1_validation.json, $worm_out/phase2_validation.json"
