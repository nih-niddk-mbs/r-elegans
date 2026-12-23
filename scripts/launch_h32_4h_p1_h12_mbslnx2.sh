#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE="$R/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json"
INIT_P1="$R/h32-8h-u2-polish-20261223T122716Z-2709932/P1-u2-da-7of7/u2_da_7of7_seed801.json"
TRAIN_SECONDS="${TRAIN_SECONDS:-14400}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-4h-p1-h12-$TS-$$"

echo "H3.2 4-hour 2-GPU P1 H1.2 Sequence Polish Run; output: $OUT"
echo "CORE parent: $CORE | Warm-start: P1-u2-da-7of7 (7/7 strict PASS, loss=-3.01)"
echo "GPU 0 (H1-p1-seq-bal):    74 free (include_seq_loss=1, stop=40, amp=60, sigma0=0.20), seed 901"
echo "GPU 1 (H2-p1-seq-strong): 74 free (include_seq_loss=1, stop=60, amp=80, sigma0=0.30), seed 902"
echo "Budget: TRAIN_SECONDS=$TRAIN_SECONDS (4h/GPU = 8 GPU-hours, POP=$POP)"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/H1-p1-seq-bal" "$OUT/H2-p1-seq-strong"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE" ] || { echo "MISSING CORE: $CORE"; exit 1; }
  [ -f "$INIT_P1" ] || { echo "MISSING INIT_P1: $INIT_P1"; exit 1; }
  echo "preflight ok: CORE-seed1 + P1-u2-da-7of7 verified"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 4h 2-GPU P1 H1.2 hysteresis-clearing polish (include_seq_loss=1)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$INIT_P1' \
      --out-json '$OUT/H1-p1-seq-bal/p1_seq_bal_seed901.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 --include-seq-loss 1 \
      --stop-weight 40.0 --amp-weight 60.0 --ta-min-weight 5.0 \
      --seed 901 --popsize '$POP' --train-seconds '$TRAIN_SECONDS' --sigma0 0.20 \
      > '$OUT/H1-p1-seq-bal.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$INIT_P1' \
      --out-json '$OUT/H2-p1-seq-strong/p1_seq_strong_seed902.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 --include-seq-loss 1 \
      --stop-weight 60.0 --amp-weight 80.0 --ta-min-weight 5.0 \
      --seed 902 --popsize '$POP' --train-seconds '$TRAIN_SECONDS' --sigma0 0.30 \
      > '$OUT/H2-p1-seq-strong.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: untruncated H1.2 + held-out validation + voltage diagnostics' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_biounify.py \
      '$OUT/H1-p1-seq-bal/p1_seq_bal_seed901.json' \
      '$OUT/H2-p1-seq-strong/p1_seq_strong_seed902.json' \
      > '$OUT/h32_p1_h12_validation.json' 2> '$OUT/h32_p1_h12_validation.err'

  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/diagnose_h32_voltages.py \
      --ckpt '$OUT/H1-p1-seq-bal/p1_seq_bal_seed901.json' \
      > '$OUT/H1_voltages.txt' 2>&1 || true
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/diagnose_h32_voltages.py \
      --ckpt '$OUT/H2-p1-seq-strong/p1_seq_strong_seed902.json' \
      > '$OUT/H2_voltages.txt' 2>&1 || true

  echo 'FINISHED: see h32_p1_h12_validation.json, H*_voltages.txt and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: tail -n 3 $OUT/H*.log; cat $OUT/stage.txt"
