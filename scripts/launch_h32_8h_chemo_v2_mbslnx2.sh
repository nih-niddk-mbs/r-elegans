#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE_V2="$R/h31-core-v2-fast-10h-20261226T233019Z-3041428/CV2_G0b_s3/fit_CORE_V2_h31_seed3.json"
INIT_C12="$R/h31-6h-strict-polish-20261220T155150Z-2357803/C12-chemo-polish/chemotaxis_2d_seed212.json"
P1_PEP="$R/h32-7h-peptides-20261228T134919Z-3270558/P1_pep_s1/p1_pep_seed1701.json"
Q1B_PEP="$R/h32-8h-pep-full-20261229T022932Z-42874/Q1b_from_P1/q1b_seed1903.json"
Q2B_PEP="$R/h32-8h-pep-full-20261229T022932Z-42874/Q2b_from_P2/q2b_seed1904.json"
TRAIN_SECONDS="${TRAIN_SECONDS:-27000}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-8h-chemo-v2-$TS-$$"

echo "H3.2 8-hour Run: (1) Causal Neuropeptide Ablation + (2) Pure 0 pA 2D Chemotaxis on CORE_V2; output: $OUT"
echo "Stage 0 (~3m): exact peptide ablation on P1_pep_s1, Q1b_from_P1, Q2b_from_P2"
echo "Stage 1 (7h30m/GPU): CHV2_s1 (sigma0=0.05) & CHV2_s2 (sigma0=0.09) on unified 9-class CORE_V2 (ria=True, awc=True, 68 free)"
echo "Stage 2 (~15m): untruncated validate_h31_chemotaxis_2d.py on both checkpoints"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/CHV2_s1" "$OUT/CHV2_s2"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE_V2" ] || { echo "MISSING CORE_V2: $CORE_V2"; exit 1; }
  [ -f "$INIT_C12" ] || { echo "MISSING INIT_C12: $INIT_C12"; exit 1; }
  echo "preflight ok: CORE_V2 + C12 verified, peptide ablation + 2D chemotaxis"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 0: causal neuropeptide ablation (P1_pep_s1, Q1b_from_P1, Q2b_from_P2)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/ablate_h32_peptides.py \
      '$P1_PEP' '$Q1B_PEP' '$Q2B_PEP' \
      > '$OUT/peptide_ablation.json' 2> '$OUT/peptide_ablation.err' || true

  echo 'stage 1: 7h30m 2-GPU pure 0 pA 2D chemotaxis on CORE_V2 (CHV2_s1, CHV2_s2)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h31_chemotaxis_2d.py \
      --core-fit '$CORE_V2' --init-from '$INIT_C12' --init-mode exact \
      --ria-compartments --awc-steering --plume-mode awc_benzaldehyde \
      --steer-priority --sym-balance \
      --src-x-mm 2.6 --src-y-mm 1.6 --width-mm 1.8 --chemo-tonic-min 0.5 \
      --popsize '$POP' --sigma0 0.05 --train-seconds '$TRAIN_SECONDS' --seed 2001 \
      --out '$OUT/CHV2_s1' \
      > '$OUT/CHV2_s1.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h31_chemotaxis_2d.py \
      --core-fit '$CORE_V2' --init-from '$INIT_C12' --init-mode exact \
      --ria-compartments --awc-steering --plume-mode awc_benzaldehyde \
      --steer-priority --sym-balance \
      --src-x-mm 2.6 --src-y-mm 1.6 --width-mm 1.8 --chemo-tonic-min 0.5 \
      --popsize '$POP' --sigma0 0.09 --train-seconds '$TRAIN_SECONDS' --seed 2002 \
      --out '$OUT/CHV2_s2' \
      > '$OUT/CHV2_s2.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: untruncated 2D chemotaxis validation' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h31_chemotaxis_2d.py \
      '$OUT/CHV2_s1/chemotaxis_2d_seed2001.json' \
      '$OUT/CHV2_s2/chemotaxis_2d_seed2002.json' \
      > '$OUT/chemo_v2_validation.json' 2> '$OUT/chemo_v2_validation.err'

  echo 'FINISHED: see peptide_ablation.json, chemo_v2_validation.json and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: cat $OUT/stage.txt; tail -n 2 $OUT/CHV2_*.log 2>/dev/null"
