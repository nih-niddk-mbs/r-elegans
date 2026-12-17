#!/bin/sh
# 4-hour 2-GPU Pure 0 pA Chemosensory H1.2 Routing onto Frozen/Bridged G0A-cmd-agar (11/11 PASS)
#
# Local mechanistic diagnostics on the frozen H3.1 CORE network identified the exact zero-latch
# feedforward sensory-to-command regime inside the unmodified 63-param model:
#   low gap_sens_inter (-1.5) + high rel_off_sensory (+1.5 = +24 mV) + low chem_global (-1.0) +
#   high rel_off_AVA_RIM (+3.3) + high chem_sens_to_inter/chem_inter_to_cmd (+3.3)
#   => 5 uM diacetyl drives AVBL/AVBR (+39/+43 mV) and DB01/VB01 (+25/+20 mV), while 100 mM NaCl
#      and neutral rest return 99.7% cleanly to -71.5 mV with ZERO interneuron/sensory latch!
#
# Also fixes G0B's 5 s nocue loophole by doubling Trial B No-Cue from 5 s to 10 s (n_steps_b=2500).
#
# 2x NVIDIA A100 80GB (4-hour wall-clock training budget -> untruncated 24 s 12/12 H1.2 validation):
#   GPU 0 (2h + 2h surgical pipeline):
#     - S1-upstream-2h (2h, seed 101): 17-D CMA-ES on upstream chemo-routing params ONLY, with all 46
#       motor-CPG/proprioception/NMJ/muscle params FROZEN at G0A-cmd-agar's proven 11/11 H1.2 values.
#     - S2-polish-2h   (2h, seed 103): Full 63-D gentle polish (0 fixed, sigma0=0.22) warm-started from S1.
#   GPU 1 (4h continuous full-63-D):
#     - C1-full63-4h   (4h, seed 102): Full 63-D (0 fixed, sigma0=0.35) directly from chemo_bridge(G0A).
#
# Usage:
#   sh scripts/launch_h31_4h_chemo_routing_mbslnx2.sh --dry-run
#   sh scripts/launch_h31_4h_chemo_routing_mbslnx2.sh

set -eu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export MKL_NUM_THREADS=16
unset R_ELEGANS_DATA_DIR || true

PY=${PY:-/home/carsonc/miniconda3/envs/r-elegans/bin/python}
REPO=${REPO:-$(pwd)}
G0A_FIT=${G0A_FIT:-/home/carsonc/r-elegans-results/h31-boyle-8h-20261217T023333Z-1818177/G0A-cmd-agar/boyle_command_agar_seed91.json}
CORE_FIT=${CORE_FIT:-/home/carsonc/r-elegans-results/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json}
OUT=${OUT:-/home/carsonc/r-elegans-results/h31-chemo12-4h-$(date -u +%Y%m%dT%H%M%SZ)-$$}
POP=${POP:-128}
TRAIN_HALF_SECONDS=${TRAIN_HALF_SECONDS:-7200}
TRAIN_FULL_SECONDS=${TRAIN_FULL_SECONDS:-14400}
SEED_S1=${SEED_S1:-101}
SEED_C1=${SEED_C1:-102}
SEED_S2=${SEED_S2:-103}
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1

echo "H3.1 4-hour 2-GPU Pure 0 pA Chemosensory H1.2 Routing run; output: $OUT"
echo "Qualified 11/11 G0A parent: $G0A_FIT"
echo "Frozen H3.1 CORE parent:    $CORE_FIT"
echo "GPU 0: S1-upstream-2h (17 free / 46 motor frozen, ${TRAIN_HALF_SECONDS}s, seed ${SEED_S1}) -> S2-polish-2h (63 free, ${TRAIN_HALF_SECONDS}s, seed ${SEED_S2})"
echo "GPU 1: C1-full63-4h   (63 free from chemo_bridge(G0A), ${TRAIN_FULL_SECONDS}s, seed ${SEED_C1})"
echo "Protocol: 16 s Trial A + 10 s No-Cue Trial B (n_steps_b=2500), chemo_tonic_min=0.50, POP=$POP"

# Preflight
"$PY" -c "
import json, sys, jax
sys.path.insert(0, 'scripts')
from r_elegans.body.h31_worm import circuit_priors
from train_h31_boyle_h12 import UPSTREAM_CHEMO_ROUTING_PARAMS, apply_chemo_bridge_init
jax.config.update('jax_enable_x64', True)
devs = [d for d in jax.devices() if d.platform == 'gpu']
assert len(devs) >= 2, f'need 2 GPUs, found {devs}'
dg = json.load(open('$G0A_FIT'))
assert dg['control_mode'] == 'command' and dg['proprio_mode'] == 'boyle2012'
assert len(dg['candidates'][0]['z']) == 63
dc = json.load(open('$CORE_FIT'))
assert dc['cls'] == 'CORE'
zb = apply_chemo_bridge_init(dg['candidates'][0]['z'], circuit_priors())
assert len(zb) == 63 and len(UPSTREAM_CHEMO_ROUTING_PARAMS) == 17
print('preflight ok: 2x A100 float64, G0A-cmd-agar (11/11) + CORE-seed1 verified, chemo_bridge(17 upstream / 46 motor), 10s No-Cue')
"

[ "$DRY" = 1 ] && { echo "dry-run ok (nothing launched)"; exit 0; }

mkdir -p "$OUT"
{
  echo "git_head: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_status:"
  git status --short 2>/dev/null || true
  echo "preflight ok: 2x A100 float64, G0A-cmd-agar (11/11) + CORE-seed1 verified, chemo_bridge(17 upstream / 46 motor), 10s No-Cue"
} > "$OUT/preflight.log"

cat > "$OUT/driver.sh" <<EOF
#!/bin/sh
set -eu
cd "$REPO"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export MKL_NUM_THREADS=16
unset R_ELEGANS_DATA_DIR || true

echo "stage 0: unit tests (non-gating)" > "$OUT/stage.txt"
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" "$PY" -m pytest tests/test_h31_worm.py tests/test_core_h31_bridge.py tests/test_slo2_ghk.py -q -p no:cacheprovider > "$OUT/unit_tests.log" 2>&1 || true

echo "stage 1: 2-GPU 4h pure-chemosensory H1.2 routing (S1+S2 on GPU 0 || C1 on GPU 1)" > "$OUT/stage.txt"

(
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_boyle_h12.py \
    --core-fit "$CORE_FIT" \
    --init-from "$G0A_FIT" \
    --init-mode chemo_bridge \
    --freeze-motor \
    --control-mode sensory \
    --medium agar \
    --chemo-tonic-min 0.50 \
    --popsize $POP \
    --n-steps-a 4000 \
    --n-steps-b 2500 \
    --train-seconds $TRAIN_HALF_SECONDS \
    --sigma0 0.50 \
    --seed $SEED_S1 \
    --out "$OUT/S1-upstream-2h" > "$OUT/S1-upstream-2h.log" 2>&1

  S1_JSON="$OUT/S1-upstream-2h/boyle_sensory_agar_seed${SEED_S1}.json"
  echo "stage 1b: GPU 0 S2-polish-2h (63 free from S1-upstream-2h) || GPU 1 C1-full63-4h" > "$OUT/stage.txt"

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_boyle_h12.py \
    --core-fit "$CORE_FIT" \
    --init-from "\$S1_JSON" \
    --init-mode default \
    --control-mode sensory \
    --medium agar \
    --chemo-tonic-min 0.50 \
    --popsize $POP \
    --n-steps-a 4000 \
    --n-steps-b 2500 \
    --train-seconds $TRAIN_HALF_SECONDS \
    --sigma0 0.22 \
    --seed $SEED_S2 \
    --out "$OUT/S2-polish-2h" > "$OUT/S2-polish-2h.log" 2>&1
) &
P0=\$!

CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_boyle_h12.py \
  --core-fit "$CORE_FIT" \
  --init-from "$G0A_FIT" \
  --init-mode chemo_bridge \
  --control-mode sensory \
  --medium agar \
  --chemo-tonic-min 0.50 \
  --popsize $POP \
  --n-steps-a 4000 \
  --n-steps-b 2500 \
  --train-seconds $TRAIN_FULL_SECONDS \
  --sigma0 0.35 \
  --seed $SEED_C1 \
  --out "$OUT/C1-full63-4h" > "$OUT/C1-full63-4h.log" 2>&1 &
P1=\$!

wait \$P0 \$P1

echo "stage 2: untruncated 24 s 12/12 pure-chemosensory H1.2 validation (all 3 checkpoints)" > "$OUT/stage.txt"
CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/validate_h31_boyle_h12.py \
  "$OUT/S1-upstream-2h/boyle_sensory_agar_seed${SEED_S1}.json" \
  "$OUT/S2-polish-2h/boyle_sensory_agar_seed${SEED_S2}.json" \
  "$OUT/C1-full63-4h/boyle_sensory_agar_seed${SEED_C1}.json" \
  > "$OUT/chemo_routing_validation.json" 2> "$OUT/chemo_routing_validation.err"

echo "FINISHED: see chemo_routing_validation.json and *.log" > "$OUT/stage.txt"
EOF

chmod +x "$OUT/driver.sh"
nohup setsid sh "$OUT/driver.sh" </dev/null >/dev/null 2>&1 &
echo "launched pid $! -> $OUT"
echo "monitor: tail -f $OUT/S1-upstream-2h.log $OUT/C1-full63-4h.log"
