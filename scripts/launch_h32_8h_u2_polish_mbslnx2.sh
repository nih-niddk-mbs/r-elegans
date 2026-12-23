#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE="$R/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json"
INIT_U2="$R/h32-8h-unmuted-20261223T035120Z-2647448/U2-unmuted-drive/unmuted_drive_seed702.json"
TRAIN_SECONDS="${TRAIN_SECONDS:-28800}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-8h-u2-polish-$TS-$$"

echo "H3.2 8-hour 2-GPU U2 Polish Run (Target: 7/7 strict + hysteresis-free 24s H1.2); output: $OUT"
echo "CORE parent: $CORE | Warm-start: U2-unmuted-drive + --lift-da-init 1"
echo "GPU 0 (P1-u2-da-7of7): 74 free (fast sprint to fwd_e <= -0.20, no seq loss), seed 801"
echo "GPU 1 (P2-u2-h12-seq): 74 free (+ live 24s H1.2 switching-sequence loss), seed 802"
echo "Budget: TRAIN_SECONDS=$TRAIN_SECONDS (8h/GPU = 16 GPU-hours, POP=$POP)"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/P1-u2-da-7of7" "$OUT/P2-u2-h12-seq"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE" ] || { echo "MISSING CORE: $CORE"; exit 1; }
  [ -f "$INIT_U2" ] || { echo "MISSING INIT_U2: $INIT_U2"; exit 1; }
  echo "preflight ok: CORE-seed1 + U2-unmuted-drive verified"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 8h 2-GPU U2 polish (P1 7/7 sprint vs P2 live 24s H1.2 sequence)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$INIT_U2' --lift-da-init 1 \
      --out-json '$OUT/P1-u2-da-7of7/u2_da_7of7_seed801.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --stop-weight 30.0 --amp-weight 60.0 --ta-min-weight 10.0 \
      --seed 801 --popsize '$POP' --train-seconds '$TRAIN_SECONDS' --sigma0 0.25 \
      > '$OUT/P1-u2-da-7of7.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$INIT_U2' --lift-da-init 1 \
      --out-json '$OUT/P2-u2-h12-seq/u2_h12_seq_seed802.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 --include-seq-loss 1 \
      --stop-weight 30.0 --amp-weight 60.0 --ta-min-weight 10.0 \
      --seed 802 --popsize '$POP' --train-seconds '$TRAIN_SECONDS' --sigma0 0.25 \
      > '$OUT/P2-u2-h12-seq.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: untruncated H1.2 + held-out validation + voltage diagnostics' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_biounify.py \
      '$OUT/P1-u2-da-7of7/u2_da_7of7_seed801.json' \
      '$OUT/P2-u2-h12-seq/u2_h12_seq_seed802.json' \
      > '$OUT/h32_u2_polish_validation.json' 2> '$OUT/h32_u2_polish_validation.err'

  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/diagnose_h32_voltages.py \
      --ckpt '$OUT/P1-u2-da-7of7/u2_da_7of7_seed801.json' \
      > '$OUT/P1_voltages.txt' 2>&1 || true
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/diagnose_h32_voltages.py \
      --ckpt '$OUT/P2-u2-h12-seq/u2_h12_seq_seed802.json' \
      > '$OUT/P2_voltages.txt' 2>&1 || true

  echo 'FINISHED: see h32_u2_polish_validation.json, P*_voltages.txt and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: tail -n 3 $OUT/P*.log; cat $OUT/stage.txt"
