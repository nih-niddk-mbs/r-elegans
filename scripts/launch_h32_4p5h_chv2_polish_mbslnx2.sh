#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE_V2="$R/h31-core-v2-fast-10h-20261226T233019Z-3041428/CV2_G0b_s3/fit_CORE_V2_h31_seed3.json"
INIT_CHV2="$R/h32-8h-chemo-v2-20261229T122401Z-114999/CHV2_s1/chemotaxis_2d_seed2001.json"
TRAIN_SECONDS="${TRAIN_SECONDS:-15000}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-4p5h-chv2-polish-$TS-$$"

echo "Option A Run 1 (~4.5h): Polish CHV2_s1 (5/9, 1.010 mm) toward 9/9 2D Chemotaxis on CORE_V2; output: $OUT"
echo "Stage 1 (4h10m/GPU): CHV2_p1_tight (sigma0=0.035, 3x15s+6s) & CHV2_p2_far (sigma0=0.055, --include-far-plumes)"
echo "Stage 2 (~15m): untruncated validate_h31_chemotaxis_2d.py on both checkpoints"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/CHV2_p1_tight" "$OUT/CHV2_p2_far"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE_V2" ] || { echo "MISSING CORE_V2: $CORE_V2"; exit 1; }
  [ -f "$INIT_CHV2" ] || { echo "MISSING INIT_CHV2: $INIT_CHV2"; exit 1; }
  echo "preflight ok: CORE_V2 + CHV2_s1 verified, 4.5h polish toward 9/9"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 4h10m 2-GPU CHV2_s1 polish (CHV2_p1_tight, CHV2_p2_far)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h31_chemotaxis_2d.py \
      --core-fit '$CORE_V2' --init-from '$INIT_CHV2' --init-mode exact \
      --ria-compartments --awc-steering --plume-mode awc_benzaldehyde \
      --steer-priority --sym-balance \
      --src-x-mm 2.6 --src-y-mm 1.6 --width-mm 1.8 --chemo-tonic-min 0.5 \
      --popsize '$POP' --sigma0 0.035 --train-seconds '$TRAIN_SECONDS' --seed 2101 \
      --out '$OUT/CHV2_p1_tight' \
      > '$OUT/CHV2_p1_tight.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h31_chemotaxis_2d.py \
      --core-fit '$CORE_V2' --init-from '$INIT_CHV2' --init-mode exact \
      --ria-compartments --awc-steering --plume-mode awc_benzaldehyde \
      --steer-priority --sym-balance --include-far-plumes \
      --src-x-mm 2.6 --src-y-mm 1.6 --width-mm 1.8 --chemo-tonic-min 0.5 \
      --popsize '$POP' --sigma0 0.055 --train-seconds '$TRAIN_SECONDS' --seed 2102 \
      --out '$OUT/CHV2_p2_far' \
      > '$OUT/CHV2_p2_far.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: untruncated 2D chemotaxis validation' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h31_chemotaxis_2d.py \
      '$OUT/CHV2_p1_tight/chemotaxis_2d_seed2101.json' \
      '$OUT/CHV2_p2_far/chemotaxis_2d_seed2102.json' \
      > '$OUT/chv2_polish_validation.json' 2> '$OUT/chv2_polish_validation.err'

  echo 'FINISHED: see chv2_polish_validation.json and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: cat $OUT/stage.txt; tail -n 2 $OUT/CHV2_p*.log 2>/dev/null"
