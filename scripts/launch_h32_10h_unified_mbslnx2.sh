#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE_V2="$R/h31-core-v2-fast-10h-20261226T233019Z-3041428/CV2_G0b_s3/fit_CORE_V2_h31_seed3.json"
P1_PEP="$R/h32-7h-peptides-20261228T134919Z-3270558/P1_pep_s1/p1_pep_seed1701.json"
Q1B_PEP="$R/h32-8h-pep-full-20261229T022932Z-42874/Q1b_from_P1/q1b_seed1903.json"
CHV2_BEST="$R/h32-4p5h-chv2-polish-20261229T214851Z-137250/CHV2_p1_tight/chemotaxis_2d_seed2101.json"
TRAIN_SECONDS="${TRAIN_SECONDS:-34200}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-10h-unified-93d-$TS-$$"

echo "Option A Run 2 (~10h overnight): Unified 93-D CORE_V2 Biological Worm (0 pA, 0 state machines); output: $OUT"
echo "Stage 1 (9h30m/GPU): UNI_P1_s1 (P1_pep+CHV2_p1_tight, w_ch=1.0, s0=0.08) & UNI_Q1b_s2 (Q1b+CHV2_p1_tight, w_ch=1.5, s0=0.10)"
echo "Stage 2 (~30m): untruncated validate_h32_unified_93d.py (7/7 + 2D chemo + liquid + peptide/tyramine ablations)"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/UNI_P1_s1" "$OUT/UNI_Q1b_s2"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE_V2" ] || { echo "MISSING CORE_V2: $CORE_V2"; exit 1; }
  [ -f "$P1_PEP" ] || { echo "MISSING P1_PEP: $P1_PEP"; exit 1; }
  [ -f "$Q1B_PEP" ] || { echo "MISSING Q1B_PEP: $Q1B_PEP"; exit 1; }
  [ -f "$CHV2_BEST" ] || { echo "MISSING CHV2_BEST: $CHV2_BEST"; exit 1; }
  echo "preflight ok: CORE_V2 + P1_pep_s1 + Q1b_from_P1 + CHV2_p1_tight verified"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 9h30m 2-GPU unified 93-D worm (UNI_P1_s1, UNI_Q1b_s2)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_unified_93d.py \
      --core-fit '$CORE_V2' --init-biounify '$P1_PEP' --init-chemo '$CHV2_BEST' \
      --out-json '$OUT/UNI_P1_s1/unified_93d_seed2201.json' \
      --chemo-weight 1.0 --liquid-weight 20.0 --ta-min-weight 10.0 --ta-target 0.50 \
      --popsize '$POP' --sigma0 0.08 --train-seconds '$TRAIN_SECONDS' --seed 2201 \
      > '$OUT/UNI_P1_s1.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_unified_93d.py \
      --core-fit '$CORE_V2' --init-biounify '$Q1B_PEP' --init-chemo '$CHV2_BEST' \
      --out-json '$OUT/UNI_Q1b_s2/unified_93d_seed2202.json' \
      --chemo-weight 1.5 --liquid-weight 20.0 --ta-min-weight 10.0 --ta-target 0.50 \
      --popsize '$POP' --sigma0 0.10 --train-seconds '$TRAIN_SECONDS' --seed 2202 \
      > '$OUT/UNI_Q1b_s2.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: untruncated unified 93-D validation + ablations' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_unified_93d.py \
      '$OUT/UNI_P1_s1/unified_93d_seed2201.json' \
      '$OUT/UNI_Q1b_s2/unified_93d_seed2202.json' \
      > '$OUT/unified_93d_validation.json' 2> '$OUT/unified_93d_validation.err'

  echo 'FINISHED: see unified_93d_validation.json and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: cat $OUT/stage.txt; tail -n 2 $OUT/UNI_*.log 2>/dev/null"
