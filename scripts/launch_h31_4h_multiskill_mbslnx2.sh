#!/bin/sh
# 4-hour 2-GPU Multi-Skill H3.1 Run: TWO Major New Behaviors in Parallel (NO automatic movies)
#
#   GPU 0 (M2-bidir-agar-4h,   seed 121): MOV-01 + MOV-02 Unified Bi-Directional Forward + Stop + Backward Escape
#     Reversal + Forward Restart on SI agar (67 free params, 0 fixed, White 1986 anterior DA/VA + posterior DB/VB
#     mirror stretch reception on 100% frozen H3.1 CORE-seed1 302-neuron brain, warm-started from G0A-cmd-agar).
#
#   GPU 1 (M8-liquid-swim-4h,  seed 122): MOV-08 SI Liquid Swimming (1.5-2.2 Hz C-wave + H1.2 Start/Stop/Restart
#     in Newtonian water, 63 free params, 0 fixed, 16 s Trial A + 10 s No-Cue, starting from locally-verified
#     2.2 Hz / +0.043 BL/s liquid operating point).
#
# Usage:
#   sh scripts/launch_h31_4h_multiskill_mbslnx2.sh --dry-run
#   sh scripts/launch_h31_4h_multiskill_mbslnx2.sh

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
OUT=${OUT:-/home/carsonc/r-elegans-results/h31-multiskill-4h-$(date -u +%Y%m%dT%H%M%SZ)-$$}
POP=${POP:-128}
TRAIN_SECONDS=${TRAIN_SECONDS:-14400}
SEED_BIDIR=${SEED_BIDIR:-121}
SEED_LIQ=${SEED_LIQ:-122}
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1

echo "H3.1 4-hour 2-GPU Multi-Skill run (MOV-02 Bi-Directional Agar || MOV-08 SI Liquid Swimming); output: $OUT"
echo "Frozen H3.1 CORE parent: $CORE_FIT"
echo "G0A forward parent:      $G0A_FIT"
echo "GPU 0 (M2-bidir-agar-4h):  Rest -> Fwd (AVB/PVC) -> Stop -> Backward Reversal (AVA/DA/VA) -> Stop -> Fwd2 (67 free, seed ${SEED_BIDIR})"
echo "GPU 1 (M8-liquid-swim-4h): SI Liquid Swimming 1.5-2.2 Hz H1.2 Start/Stop/Restart + 10s No-Cue (63 free, seed ${SEED_LIQ})"
echo "Budget: TRAIN_SECONDS=${TRAIN_SECONDS} (4h, POP=$POP) -> untruncated validation (no movies)"

"$PY" -c "
import json, sys, jax
sys.path.insert(0, 'scripts')
from r_elegans.body.h31_worm import circuit_priors, circuit_priors_bidir
from train_h31_bidir_agar import make_bidir_init_z
from train_h31_boyle_h12 import make_boyle_init_z
jax.config.update('jax_enable_x64', True)
devs = [d for d in jax.devices() if d.platform == 'gpu']
assert len(devs) >= 2, f'need 2 GPUs, found {devs}'
dg = json.load(open('$G0A_FIT'))
assert len(dg['candidates'][0]['z']) == 63
dc = json.load(open('$CORE_FIT'))
assert dc['cls'] == 'CORE'
zb = make_bidir_init_z(circuit_priors_bidir(), dg['candidates'][0]['z'])
zl = make_boyle_init_z(circuit_priors(), control_mode='command', medium='liquid')
assert len(zb) == 67 and len(zl) == 63
print('preflight ok: 2x A100 float64, MOV-02 bidir(67 free) + MOV-08 liquid(63 free), G0A + CORE-seed1 verified')
"

[ "$DRY" = 1 ] && { echo "dry-run ok (nothing launched)"; exit 0; }

mkdir -p "$OUT"
{
  echo "git_head: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_status:"
  git status --short 2>/dev/null || true
  echo "preflight ok: 2x A100 float64, MOV-02 bidir(67 free) + MOV-08 liquid(63 free), G0A + CORE-seed1 verified"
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

echo "stage 1: 2-GPU 4h multi-skill training (M2-bidir-agar on GPU 0 || M8-liquid-swim on GPU 1)" > "$OUT/stage.txt"

CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_bidir_agar.py \
  --core-fit "$CORE_FIT" \
  --init-from "$G0A_FIT" \
  --popsize $POP \
  --n-steps-a 5500 \
  --n-steps-b 2000 \
  --train-seconds $TRAIN_SECONDS \
  --sigma0 0.55 \
  --seed $SEED_BIDIR \
  --out "$OUT/M2-bidir-agar-4h" > "$OUT/M2-bidir-agar-4h.log" 2>&1 &
P0=\$!

CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_boyle_h12.py \
  --core-fit "$CORE_FIT" \
  --control-mode command \
  --medium liquid \
  --popsize $POP \
  --n-steps-a 4000 \
  --n-steps-b 2500 \
  --train-seconds $TRAIN_SECONDS \
  --sigma0 0.65 \
  --seed $SEED_LIQ \
  --out "$OUT/M8-liquid-swim-4h" > "$OUT/M8-liquid-swim-4h.log" 2>&1 &
P1=\$!

wait \$P0 \$P1

echo "stage 2: untruncated validation (30s bi-directional agar + 24s liquid swimming)" > "$OUT/stage.txt"
CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/validate_h31_bidir_agar.py \
  "$OUT/M2-bidir-agar-4h/bidir_agar_seed${SEED_BIDIR}.json" \
  > "$OUT/bidir_validation.json" 2> "$OUT/bidir_validation.err" &
V0=\$!

CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/validate_h31_boyle_h12.py \
  "$OUT/M8-liquid-swim-4h/boyle_command_liquid_seed${SEED_LIQ}.json" \
  > "$OUT/liquid_validation.json" 2> "$OUT/liquid_validation.err" &
V1=\$!

wait \$V0 \$V1

echo "FINISHED: see bidir_validation.json, liquid_validation.json and *.log" > "$OUT/stage.txt"
EOF

chmod +x "$OUT/driver.sh"
nohup setsid sh "$OUT/driver.sh" </dev/null >/dev/null 2>&1 &
echo "launched pid $! -> $OUT"
echo "monitor: tail -f $OUT/M2-bidir-agar-4h.log $OUT/M8-liquid-swim-4h.log"
