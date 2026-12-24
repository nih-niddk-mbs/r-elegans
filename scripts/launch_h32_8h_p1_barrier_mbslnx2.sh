#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE="$R/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json"
INIT_P1="$R/h32-8h-u2-polish-20261223T122716Z-2709932/P1-u2-da-7of7/u2_da_7of7_seed801.json"
TRAIN_SECONDS="${TRAIN_SECONDS:-28800}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-8h-p1-barrier-$TS-$$"

echo "H3.2 8-hour 2-GPU Hard-Barrier P1 H1.2 Polish Run; output: $OUT"
echo "CORE parent: $CORE | Warm-start: P1-u2-da-7of7 (7/7 strict PASS)"
echo "GPU 0 (B1-p1-barrier-w5):  74 free (barrier=1, seq_w=5,  sigma0=0.15), seed 1001"
echo "GPU 1 (B2-p1-barrier-w12): 74 free (barrier=1, seq_w=12, sigma0=0.20), seed 1002"
echo "Budget: TRAIN_SECONDS=$TRAIN_SECONDS (8h/GPU = 16 GPU-hours, POP=$POP)"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/B1-p1-barrier-w5" "$OUT/B2-p1-barrier-w12"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE" ] || { echo "MISSING CORE: $CORE"; exit 1; }
  [ -f "$INIT_P1" ] || { echo "MISSING INIT_P1: $INIT_P1"; exit 1; }
  echo "preflight ok: CORE-seed1 + P1-u2-da-7of7 verified, preserve_7of7_barrier=1"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 8h 2-GPU hard-barrier P1 H1.2 polish (preserve_7of7_barrier=1)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$INIT_P1' \
      --out-json '$OUT/B1-p1-barrier-w5/p1_barrier_w5_seed1001.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --seq-weight 5.0 \
      --stop-weight 30.0 --amp-weight 60.0 --ta-min-weight 5.0 \
      --seed 1001 --popsize '$POP' --train-seconds '$TRAIN_SECONDS' --sigma0 0.15 \
      > '$OUT/B1-p1-barrier-w5.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$INIT_P1' \
      --out-json '$OUT/B2-p1-barrier-w12/p1_barrier_w12_seed1002.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --seq-weight 12.0 \
      --stop-weight 30.0 --amp-weight 60.0 --ta-min-weight 5.0 \
      --seed 1002 --popsize '$POP' --train-seconds '$TRAIN_SECONDS' --sigma0 0.20 \
      > '$OUT/B2-p1-barrier-w12.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: untruncated H1.2 + held-out validation + voltage diagnostics' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_biounify.py \
      '$OUT/B1-p1-barrier-w5/p1_barrier_w5_seed1001.json' \
      '$OUT/B2-p1-barrier-w12/p1_barrier_w12_seed1002.json' \
      > '$OUT/h32_p1_barrier_validation.json' 2> '$OUT/h32_p1_barrier_validation.err'

  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/diagnose_h32_voltages.py \
      --ckpt '$OUT/B1-p1-barrier-w5/p1_barrier_w5_seed1001.json' \
      > '$OUT/B1_voltages.txt' 2>&1 || true
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/diagnose_h32_voltages.py \
      --ckpt '$OUT/B2-p1-barrier-w12/p1_barrier_w12_seed1002.json' \
      > '$OUT/B2_voltages.txt' 2>&1 || true

  echo 'FINISHED: see h32_p1_barrier_validation.json, B*_voltages.txt and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: tail -n 3 $OUT/B*.log; cat $OUT/stage.txt"
