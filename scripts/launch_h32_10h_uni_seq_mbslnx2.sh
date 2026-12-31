#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE_V2="$R/h31-core-v2-fast-10h-20261226T233019Z-3041428/CV2_G0b_s3/fit_CORE_V2_h31_seed3.json"
UNI_H2="$R/h32-4h-uni-14of14-20261231T125626Z-312710/UNI_h2_esc/unified_93d_seed2602.json"
UNI_H1="$R/h32-4h-uni-14of14-20261231T125626Z-312710/UNI_h1_tight/unified_93d_seed2601.json"
TRAIN_SECONDS="${TRAIN_SECONDS:-33600}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-10h-uni-seq-$TS-$$"

echo "H3.2 10-hour Unified 93-D Live-Switching Run (breaks RIM washout latch); output: $OUT"
echo "Stage 1 (9h20m/GPU): UNI_seq_h2 (seq_w=25, s0=0.06) & UNI_seq_h1 (seq_w=35, s0=0.07)"
echo "Stage 2 (~35m): untruncated validate_h32_unified_93d.py + audit_h32_unified_seq24s.py"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/UNI_seq_h2" "$OUT/UNI_seq_h1"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE_V2" ] || { echo "MISSING CORE_V2: $CORE_V2"; exit 1; }
  [ -f "$UNI_H2" ] || { echo "MISSING UNI_H2: $UNI_H2"; exit 1; }
  [ -f "$UNI_H1" ] || { echo "MISSING UNI_H1: $UNI_H1"; exit 1; }
  echo "preflight ok: CORE_V2 + UNI_h2_esc + UNI_h1_tight verified, 10h live-switching run"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 9h20m 2-GPU unified 93-D live-switching (UNI_seq_h2, UNI_seq_h1)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_unified_93d.py \
      --core-fit '$CORE_V2' --init-unified '$UNI_H2' \
      --out-json '$OUT/UNI_seq_h2/unified_93d_seed2701.json' \
      --include-seq-loss 1 --seq-weight 25.0 \
      --chemo-weight 0.4 --liquid-weight 35.0 --escape-weight 5.0 \
      --ta-min-weight 10.0 --ta-target 0.50 \
      --popsize '$POP' --sigma0 0.06 --train-seconds '$TRAIN_SECONDS' --seed 2701 \
      > '$OUT/UNI_seq_h2.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_unified_93d.py \
      --core-fit '$CORE_V2' --init-unified '$UNI_H1' \
      --out-json '$OUT/UNI_seq_h1/unified_93d_seed2702.json' \
      --include-seq-loss 1 --seq-weight 35.0 \
      --chemo-weight 0.4 --liquid-weight 35.0 --escape-weight 5.0 \
      --ta-min-weight 10.0 --ta-target 0.50 \
      --popsize '$POP' --sigma0 0.07 --train-seconds '$TRAIN_SECONDS' --seed 2702 \
      > '$OUT/UNI_seq_h1.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: untruncated unified 93-D validation + live 24 s switching audit' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_unified_93d.py \
      '$OUT/UNI_seq_h2/unified_93d_seed2701.json' \
      '$OUT/UNI_seq_h1/unified_93d_seed2702.json' \
      > '$OUT/uni_seq_validation.json' 2> '$OUT/uni_seq_validation.err'

  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/audit_h32_unified_seq24s.py \
      '$OUT/UNI_seq_h2/unified_93d_seed2701.json' \
      '$OUT/UNI_seq_h1/unified_93d_seed2702.json' \
      > '$OUT/uni_seq_24s_audit.json' 2> '$OUT/uni_seq_24s_audit.err'

  echo 'FINISHED: see uni_seq_validation.json, uni_seq_24s_audit.json and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: cat $OUT/stage.txt; tail -n 2 $OUT/UNI_seq_*.log 2>/dev/null"
