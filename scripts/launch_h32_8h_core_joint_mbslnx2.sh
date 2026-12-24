#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE="$R/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json"
INIT_B1="$R/h32-8h-p1-barrier-20261224T021719Z-2742702/B1-p1-barrier-w5/p1_barrier_w5_seed1001.json"
TRAIN_SECONDS="${TRAIN_SECONDS:-28800}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-8h-core-joint-$TS-$$"

echo "H3.2 8-hour 2-GPU Joint Core Worm Run (Forage + Escape + Stop + 24s H1.2 + Liquid Swim); output: $OUT"
echo "CORE parent: $CORE | Warm-start: B1-p1-barrier-w5 (7/7 strict PASS, stop=0.0035, liq wq=+0.567)"
echo "GPU 0 (J1-core-gentle): 74 free (barrier=1, seq_w=6,  liq_w=30, sigma0=0.15), seed 1101"
echo "GPU 1 (J2-core-strong): 74 free (barrier=1, seq_w=12, liq_w=80, sigma0=0.22), seed 1102"
echo "Budget: TRAIN_SECONDS=$TRAIN_SECONDS (8h/GPU = 16 GPU-hours, POP=$POP)"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/J1-core-gentle" "$OUT/J2-core-strong"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE" ] || { echo "MISSING CORE: $CORE"; exit 1; }
  [ -f "$INIT_B1" ] || { echo "MISSING INIT_B1: $INIT_B1"; exit 1; }
  echo "preflight ok: CORE-seed1 + B1-p1-barrier-w5 verified, joint agar+H1.2+liquid"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 8h 2-GPU joint core worm (agar forage + escape + stop + 24s H1.2 + liquid swim)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$INIT_B1' \
      --out-json '$OUT/J1-core-gentle/core_gentle_seed1101.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 1 \
      --seq-weight 6.0 --liquid-weight 30.0 \
      --stop-weight 30.0 --amp-weight 60.0 --ta-min-weight 5.0 \
      --seed 1101 --popsize '$POP' --train-seconds '$TRAIN_SECONDS' --sigma0 0.15 \
      > '$OUT/J1-core-gentle.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$INIT_B1' \
      --out-json '$OUT/J2-core-strong/core_strong_seed1102.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 1 \
      --seq-weight 12.0 --liquid-weight 80.0 \
      --stop-weight 30.0 --amp-weight 60.0 --ta-min-weight 5.0 \
      --seed 1102 --popsize '$POP' --train-seconds '$TRAIN_SECONDS' --sigma0 0.22 \
      > '$OUT/J2-core-strong.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: untruncated H1.2 + liquid swim validation + voltage diagnostics' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_biounify.py \
      '$OUT/J1-core-gentle/core_gentle_seed1101.json' \
      '$OUT/J2-core-strong/core_strong_seed1102.json' \
      > '$OUT/h32_core_joint_validation.json' 2> '$OUT/h32_core_joint_validation.err'

  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/diagnose_h32_voltages.py \
      --ckpt '$OUT/J1-core-gentle/core_gentle_seed1101.json' \
      > '$OUT/J1_voltages.txt' 2>&1 || true
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/diagnose_h32_voltages.py \
      --ckpt '$OUT/J2-core-strong/core_strong_seed1102.json' \
      > '$OUT/J2_voltages.txt' 2>&1 || true

  echo 'FINISHED: see h32_core_joint_validation.json, J*_voltages.txt and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: tail -n 3 $OUT/J*.log; cat $OUT/stage.txt"
