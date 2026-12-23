#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE="$R/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json"
INIT_C1="$R/h32-4h-armc-push-20261222T220742Z-2629187/C1-armc-ignite/armc_ignite_seed601.json"
TRAIN_SECONDS="${TRAIN_SECONDS:-28800}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-8h-unmuted-$TS-$$"

echo "H3.2 8-hour 2-GPU Unmuted-Escape Single-Vector Biological Run; output: $OUT"
echo "CORE parent: $CORE | Warm-start: C1-armc-ignite + --unmute-escape-init 1"
echo "GPU 0 (U1-unmuted-bal):   74 free (amp=80, stop=25, sigma0=0.45), seed 701"
echo "GPU 1 (U2-unmuted-drive): 74 free (amp=120, stop=10, sigma0=0.55), seed 702"
echo "Budget: TRAIN_SECONDS=$TRAIN_SECONDS (8h/GPU = 16 GPU-hours, POP=$POP)"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/U1-unmuted-bal" "$OUT/U2-unmuted-drive"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE" ] || { echo "MISSING CORE: $CORE"; exit 1; }
  [ -f "$INIT_C1" ] || { echo "MISSING INIT_C1: $INIT_C1"; exit 1; }
  echo "preflight ok: CORE-seed1 + C1-armc-ignite verified, unmuted release thresholds"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 8h 2-GPU unmuted-escape H3.2 run (TRAIN_SECONDS=$TRAIN_SECONDS, POP=$POP)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$INIT_C1' --unmute-escape-init 1 \
      --out-json '$OUT/U1-unmuted-bal/unmuted_bal_seed701.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --stop-weight 25.0 --amp-weight 80.0 --ta-min-weight 10.0 \
      --seed 701 --popsize '$POP' --train-seconds '$TRAIN_SECONDS' --sigma0 0.45 \
      > '$OUT/U1-unmuted-bal.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$INIT_C1' --unmute-escape-init 1 \
      --out-json '$OUT/U2-unmuted-drive/unmuted_drive_seed702.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --stop-weight 10.0 --amp-weight 120.0 --ta-min-weight 10.0 \
      --seed 702 --popsize '$POP' --train-seconds '$TRAIN_SECONDS' --sigma0 0.55 \
      > '$OUT/U2-unmuted-drive.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: untruncated H1.2 + held-out validation + voltage diagnostics' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_biounify.py \
      '$OUT/U1-unmuted-bal/unmuted_bal_seed701.json' \
      '$OUT/U2-unmuted-drive/unmuted_drive_seed702.json' \
      > '$OUT/h32_unmuted_validation.json' 2> '$OUT/h32_unmuted_validation.err'

  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/diagnose_h32_voltages.py \
      --ckpt '$OUT/U1-unmuted-bal/unmuted_bal_seed701.json' \
      > '$OUT/U1_voltages.txt' 2>&1 || true
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/diagnose_h32_voltages.py \
      --ckpt '$OUT/U2-unmuted-drive/unmuted_drive_seed702.json' \
      > '$OUT/U2_voltages.txt' 2>&1 || true

  echo 'FINISHED: see h32_unmuted_validation.json, U*_voltages.txt and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: tail -n 3 $OUT/U*.log; cat $OUT/stage.txt"
