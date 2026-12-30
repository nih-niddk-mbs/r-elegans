#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE_V2="$R/h31-core-v2-fast-10h-20261226T233019Z-3041428/CV2_G0b_s3/fit_CORE_V2_h31_seed3.json"
UNI_P1="$R/h32-10h-unified-93d-20261230T031142Z-152078/UNI_P1_s1/unified_93d_seed2201.json"
UNI_Q1B="$R/h32-10h-unified-93d-20261230T031142Z-152078/UNI_Q1b_s2/unified_93d_seed2202.json"
TRAIN_SECONDS="${TRAIN_SECONDS:-26400}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-8h-uni-polish-$TS-$$"

echo "H3.2 8-hour Unified 93-D Polish (escape + liquid + 2D chemo); output: $OUT"
echo "Stage 1 (7h20m/GPU): UNI_p1_from_P1 (w_ch=0.5, w_liq=35, w_esc=2.0, s0=0.05) & UNI_p2_from_Q1b (w_ch=1.5, w_liq=25, w_esc=2.0, s0=0.07)"
echo "Stage 2 (~30m): untruncated validate_h32_unified_93d.py (fixed t>=1s resting window)"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/UNI_p1_from_P1" "$OUT/UNI_p2_from_Q1b"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE_V2" ] || { echo "MISSING CORE_V2: $CORE_V2"; exit 1; }
  [ -f "$UNI_P1" ] || { echo "MISSING UNI_P1: $UNI_P1"; exit 1; }
  [ -f "$UNI_Q1B" ] || { echo "MISSING UNI_Q1B: $UNI_Q1B"; exit 1; }
  echo "preflight ok: CORE_V2 + UNI_P1_s1 + UNI_Q1b_s2 verified, 8h unified polish"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 7h20m 2-GPU unified 93-D polish (UNI_p1_from_P1, UNI_p2_from_Q1b)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_unified_93d.py \
      --core-fit '$CORE_V2' --init-unified '$UNI_P1' \
      --out-json '$OUT/UNI_p1_from_P1/unified_93d_seed2301.json' \
      --chemo-weight 0.5 --liquid-weight 35.0 --escape-weight 2.0 \
      --ta-min-weight 10.0 --ta-target 0.50 \
      --popsize '$POP' --sigma0 0.05 --train-seconds '$TRAIN_SECONDS' --seed 2301 \
      > '$OUT/UNI_p1_from_P1.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_unified_93d.py \
      --core-fit '$CORE_V2' --init-unified '$UNI_Q1B' \
      --out-json '$OUT/UNI_p2_from_Q1b/unified_93d_seed2302.json' \
      --chemo-weight 1.5 --liquid-weight 25.0 --escape-weight 2.0 \
      --ta-min-weight 10.0 --ta-target 0.50 \
      --popsize '$POP' --sigma0 0.07 --train-seconds '$TRAIN_SECONDS' --seed 2302 \
      > '$OUT/UNI_p2_from_Q1b.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: untruncated unified 93-D validation + ablations' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_unified_93d.py \
      '$OUT/UNI_p1_from_P1/unified_93d_seed2301.json' \
      '$OUT/UNI_p2_from_Q1b/unified_93d_seed2302.json' \
      > '$OUT/uni_polish_validation.json' 2> '$OUT/uni_polish_validation.err'

  echo 'FINISHED: see uni_polish_validation.json and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: cat $OUT/stage.txt; tail -n 2 $OUT/UNI_p*.log 2>/dev/null"
