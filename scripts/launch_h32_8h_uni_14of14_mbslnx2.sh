#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE_V2="$R/h31-core-v2-fast-10h-20261226T233019Z-3041428/CV2_G0b_s3/fit_CORE_V2_h31_seed3.json"
UNI_F1="$R/h32-4h-uni-final-20261230T232221Z-236057/UNI_f1_tight/unified_93d_seed2401.json"
UNI_F2="$R/h32-4h-uni-final-20261230T232221Z-236057/UNI_f2_esc/unified_93d_seed2402.json"
TRAIN_SECONDS="${TRAIN_SECONDS:-26400}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-8h-uni-14of14-$TS-$$"

echo "H3.2 8-hour Unified 93-D Push to 14/14 (from UNI_f1_tight 11/14 & UNI_f2_esc 10/14); output: $OUT"
echo "Stage 1 (7h20m/GPU): UNI_g1_from_f1 (w_esc=5, w_liq=40, w_ch=0.4, s0=0.03) & UNI_g2_from_f2 (w_esc=5, w_liq=50, w_ch=0.4, s0=0.035)"
echo "Stage 2 (~25m): untruncated validate_h32_unified_93d.py on both checkpoints"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/UNI_g1_from_f1" "$OUT/UNI_g2_from_f2"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE_V2" ] || { echo "MISSING CORE_V2: $CORE_V2"; exit 1; }
  [ -f "$UNI_F1" ] || { echo "MISSING UNI_F1: $UNI_F1"; exit 1; }
  [ -f "$UNI_F2" ] || { echo "MISSING UNI_F2: $UNI_F2"; exit 1; }
  echo "preflight ok: CORE_V2 + UNI_f1_tight + UNI_f2_esc verified, 8h push to 14/14"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 7h20m 2-GPU unified 93-D push to 14/14 (UNI_g1_from_f1, UNI_g2_from_f2)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_unified_93d.py \
      --core-fit '$CORE_V2' --init-unified '$UNI_F1' \
      --out-json '$OUT/UNI_g1_from_f1/unified_93d_seed2501.json' \
      --chemo-weight 0.4 --liquid-weight 40.0 --escape-weight 5.0 \
      --ta-min-weight 10.0 --ta-target 0.50 \
      --popsize '$POP' --sigma0 0.03 --train-seconds '$TRAIN_SECONDS' --seed 2501 \
      > '$OUT/UNI_g1_from_f1.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_unified_93d.py \
      --core-fit '$CORE_V2' --init-unified '$UNI_F2' \
      --out-json '$OUT/UNI_g2_from_f2/unified_93d_seed2502.json' \
      --chemo-weight 0.4 --liquid-weight 50.0 --escape-weight 5.0 \
      --ta-min-weight 12.0 --ta-target 0.50 \
      --popsize '$POP' --sigma0 0.035 --train-seconds '$TRAIN_SECONDS' --seed 2502 \
      > '$OUT/UNI_g2_from_f2.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: untruncated unified 93-D validation + ablations' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_unified_93d.py \
      '$OUT/UNI_g1_from_f1/unified_93d_seed2501.json' \
      '$OUT/UNI_g2_from_f2/unified_93d_seed2502.json' \
      > '$OUT/uni_14of14_validation.json' 2> '$OUT/uni_14of14_validation.err'

  echo 'FINISHED: see uni_14of14_validation.json and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: cat $OUT/stage.txt; tail -n 2 $OUT/UNI_g*.log 2>/dev/null"
