#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE_V2="$R/h31-core-v2-fast-10h-20261226T233019Z-3041428/CV2_G0b_s3/fit_CORE_V2_h31_seed3.json"
UNI_G2="$R/h32-8h-uni-14of14-20261231T035816Z-250004/UNI_g2_from_f2/unified_93d_seed2502.json"
TRAIN_SECONDS="${TRAIN_SECONDS:-12600}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-4h-uni-14of14-$TS-$$"

echo "H3.2 4-hour Unified 93-D Finisher from UNI_g2_from_f2 (12/14, dt=0.0206, esc=-0.1082) -> target 14/14; output: $OUT"
echo "Stage 1 (3h30m/GPU): UNI_h1_tight (w_esc=6, s0=0.018) & UNI_h2_esc (w_esc=8, s0=0.028)"
echo "Stage 2 (~25m): untruncated validate_h32_unified_93d.py on both checkpoints"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/UNI_h1_tight" "$OUT/UNI_h2_esc"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE_V2" ] || { echo "MISSING CORE_V2: $CORE_V2"; exit 1; }
  [ -f "$UNI_G2" ] || { echo "MISSING UNI_G2: $UNI_G2"; exit 1; }
  echo "preflight ok: CORE_V2 + UNI_g2_from_f2 verified, 4h finisher to 14/14"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 3h30m 2-GPU UNI_g2_from_f2 finisher to 14/14 (UNI_h1_tight, UNI_h2_esc)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_unified_93d.py \
      --core-fit '$CORE_V2' --init-unified '$UNI_G2' \
      --out-json '$OUT/UNI_h1_tight/unified_93d_seed2601.json' \
      --chemo-weight 0.4 --liquid-weight 40.0 --escape-weight 6.0 \
      --ta-min-weight 10.0 --ta-target 0.50 \
      --popsize '$POP' --sigma0 0.018 --train-seconds '$TRAIN_SECONDS' --seed 2601 \
      > '$OUT/UNI_h1_tight.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_unified_93d.py \
      --core-fit '$CORE_V2' --init-unified '$UNI_G2' \
      --out-json '$OUT/UNI_h2_esc/unified_93d_seed2602.json' \
      --chemo-weight 0.4 --liquid-weight 40.0 --escape-weight 8.0 \
      --ta-min-weight 10.0 --ta-target 0.50 \
      --popsize '$POP' --sigma0 0.028 --train-seconds '$TRAIN_SECONDS' --seed 2602 \
      > '$OUT/UNI_h2_esc.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: untruncated unified 93-D validation + ablations' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_unified_93d.py \
      '$OUT/UNI_h1_tight/unified_93d_seed2601.json' \
      '$OUT/UNI_h2_esc/unified_93d_seed2602.json' \
      > '$OUT/uni_4h_14of14_validation.json' 2> '$OUT/uni_4h_14of14_validation.err'

  echo 'FINISHED: see uni_4h_14of14_validation.json and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: cat $OUT/stage.txt; tail -n 2 $OUT/UNI_h*.log 2>/dev/null"
