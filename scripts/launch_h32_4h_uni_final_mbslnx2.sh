#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE_V2="$R/h31-core-v2-fast-10h-20261226T233019Z-3041428/CV2_G0b_s3/fit_CORE_V2_h31_seed3.json"
UNI_BEST="$R/h32-8h-uni-polish-20261230T132154Z-216927/UNI_p1_from_P1/unified_93d_seed2301.json"
TRAIN_SECONDS="${TRAIN_SECONDS:-12600}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-4h-uni-final-$TS-$$"

echo "H3.2 4-hour Unified 93-D Final Polish from UNI_p1_from_P1 (7/7 chemo, 2.953 mm) -> target 14/14; output: $OUT"
echo "Stage 1 (3h30m/GPU): UNI_f1_tight (w_esc=3, w_liq=40, w_ch=0.5, s0=0.03) & UNI_f2_esc (w_esc=4, w_liq=45, w_ch=0.4, s0=0.045)"
echo "Stage 2 (~25m): untruncated validate_h32_unified_93d.py on both checkpoints"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/UNI_f1_tight" "$OUT/UNI_f2_esc"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE_V2" ] || { echo "MISSING CORE_V2: $CORE_V2"; exit 1; }
  [ -f "$UNI_BEST" ] || { echo "MISSING UNI_BEST: $UNI_BEST"; exit 1; }
  echo "preflight ok: CORE_V2 + UNI_p1_from_P1 verified, 4h final polish"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 3h30m 2-GPU UNI_p1_from_P1 final polish (UNI_f1_tight, UNI_f2_esc)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_unified_93d.py \
      --core-fit '$CORE_V2' --init-unified '$UNI_BEST' \
      --out-json '$OUT/UNI_f1_tight/unified_93d_seed2401.json' \
      --chemo-weight 0.5 --liquid-weight 40.0 --escape-weight 3.0 \
      --ta-min-weight 10.0 --ta-target 0.50 \
      --popsize '$POP' --sigma0 0.03 --train-seconds '$TRAIN_SECONDS' --seed 2401 \
      > '$OUT/UNI_f1_tight.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_unified_93d.py \
      --core-fit '$CORE_V2' --init-unified '$UNI_BEST' \
      --out-json '$OUT/UNI_f2_esc/unified_93d_seed2402.json' \
      --chemo-weight 0.4 --liquid-weight 45.0 --escape-weight 4.0 \
      --ta-min-weight 12.0 --ta-target 0.50 \
      --popsize '$POP' --sigma0 0.045 --train-seconds '$TRAIN_SECONDS' --seed 2402 \
      > '$OUT/UNI_f2_esc.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: untruncated unified 93-D validation + ablations' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_unified_93d.py \
      '$OUT/UNI_f1_tight/unified_93d_seed2401.json' \
      '$OUT/UNI_f2_esc/unified_93d_seed2402.json' \
      > '$OUT/uni_final_validation.json' 2> '$OUT/uni_final_validation.err'

  echo 'FINISHED: see uni_final_validation.json and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: cat $OUT/stage.txt; tail -n 2 $OUT/UNI_f*.log 2>/dev/null"
