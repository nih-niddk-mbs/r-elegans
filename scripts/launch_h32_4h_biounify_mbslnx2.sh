#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE="$R/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json"
TRAIN_SECONDS="${TRAIN_SECONDS:-14400}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-4h-biounify-$TS-$$"

echo "H3.2 4-hour 2-GPU Single-Vector Biological Ensemble Run; output: $OUT"
echo "CORE parent: $CORE"
echo "GPU 0 (B1-tyramine-on):  70 free bio params (67 circuit + 3 RIM->LGC-55), seed 401"
echo "GPU 1 (B2-tyramine-off): 67 free bio params (matched negative control), seed 402"
echo "Budget: TRAIN_SECONDS=$TRAIN_SECONDS (4h/GPU, POP=$POP) -> untruncated H1.2 + held-out validation"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/B1-tyramine-on" "$OUT/B2-tyramine-off"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE" ] || { echo "MISSING CORE: $CORE"; exit 1; }
  echo "preflight ok: CORE-seed1 verified, H3.2 biology-only single-vector trainer"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 0: unit tests (non-gating)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -m pytest tests/test_molecular_modulators.py tests/test_h32_biounify.py -q > '$OUT/unit_tests.log' 2>&1 || true

  echo 'stage 1: 4h 2-GPU H3.2 biological ensemble (TRAIN_SECONDS=$TRAIN_SECONDS, POP=$POP)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' \
      --out-json '$OUT/B1-tyramine-on/biounify_ta_on_seed401.json' \
      --enable-tyramine 1 --seed 401 --popsize '$POP' --train-seconds '$TRAIN_SECONDS' \
      > '$OUT/B1-tyramine-on.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' \
      --out-json '$OUT/B2-tyramine-off/biounify_ta_off_seed402.json' \
      --enable-tyramine 0 --seed 402 --popsize '$POP' --train-seconds '$TRAIN_SECONDS' \
      > '$OUT/B2-tyramine-off.log' 2>&1 &
  P1=\$!

  wait \$P0 \$P1

  echo 'stage 2: untruncated H1.2 + held-out validation' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_biounify.py \
      '$OUT/B1-tyramine-on/biounify_ta_on_seed401.json' \
      '$OUT/B2-tyramine-off/biounify_ta_off_seed402.json' \
      > '$OUT/h32_biounify_validation.json' 2> '$OUT/h32_biounify_validation.err'

  echo 'FINISHED: see h32_biounify_validation.json and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: tail -n 3 $OUT/B*.log; cat $OUT/stage.txt"
