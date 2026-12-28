#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE_V2="$R/h31-core-v2-fast-10h-20261226T233019Z-3041428/CV2_G0b_s3/fit_CORE_V2_h31_seed3.json"
INIT_W1B="$R/h32-8h-v2-gentle-20261228T024654Z-3198745/W1b_s3/w1b_seed1603.json"
STAGE1_SECONDS="${STAGE1_SECONDS:-12000}"
STAGE2_SECONDS="${STAGE2_SECONDS:-12000}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-7h-peptides-$TS-$$"

echo "H3.2 7-hour 2-GPU Neuropeptide-GPCR A/B Test on CORE_V2 from W1b_s3; output: $OUT"
echo "Parent: W1b_s3 (7/7 strict PASS, CORE_V2, +6.4% causal RIM->LGC-55 tyramine, f2=+0.0124)"
echo "GPU 0 (P1 -> P1b): enable_peptides=1 (88 free bio params = 74 + 14 Beets/Ripoll-Sanchez 2023 GPCRs)"
echo "GPU 1 (C1 -> C1b): enable_peptides=0 (74 free bio params matched control)"
echo "Budget: STAGE1_SECONDS=$STAGE1_SECONDS + STAGE2_SECONDS=$STAGE2_SECONDS (~6h40m train + ~20m val = ~7h total)"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/P1_pep_s1" "$OUT/C1_nopep_s2" "$OUT/P1b_pep_s3" "$OUT/C1b_nopep_s4"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE_V2" ] || { echo "MISSING CORE_V2: $CORE_V2"; exit 1; }
  [ -f "$INIT_W1B" ] || { echo "MISSING INIT_W1B: $INIT_W1B"; exit 1; }
  echo "preflight ok: CORE_V2 + W1b_s3 verified, 7h neuropeptide A/B test"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 3h20m 2-GPU neuropeptide A/B (P1_pep_s1 88-D vs C1_nopep_s2 74-D)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE_V2' --init-json '$INIT_W1B' \
      --out-json '$OUT/P1_pep_s1/p1_pep_seed1701.json' \
      --enable-tyramine 1 --enable-peptides 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 0 \
      --seq-weight 25.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 12.0 --ta-target 0.50 \
      --seed 1701 --popsize '$POP' --train-seconds '$STAGE1_SECONDS' --sigma0 0.14 \
      > '$OUT/P1_pep_s1.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE_V2' --init-json '$INIT_W1B' \
      --out-json '$OUT/C1_nopep_s2/c1_nopep_seed1702.json' \
      --enable-tyramine 1 --enable-peptides 0 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 0 \
      --seq-weight 25.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 12.0 --ta-target 0.50 \
      --seed 1702 --popsize '$POP' --train-seconds '$STAGE1_SECONDS' --sigma0 0.14 \
      > '$OUT/C1_nopep_s2.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: 3h20m 2-GPU polish (P1b_pep_s3 88-D vs C1b_nopep_s4 74-D)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE_V2' \
      --init-json '$OUT/P1_pep_s1/p1_pep_seed1701.json' \
      --out-json '$OUT/P1b_pep_s3/p1b_pep_seed1703.json' \
      --enable-tyramine 1 --enable-peptides 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 0 \
      --seq-weight 30.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 12.0 --ta-target 0.50 \
      --seed 1703 --popsize '$POP' --train-seconds '$STAGE2_SECONDS' --sigma0 0.09 \
      > '$OUT/P1b_pep_s3.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE_V2' \
      --init-json '$OUT/C1_nopep_s2/c1_nopep_seed1702.json' \
      --out-json '$OUT/C1b_nopep_s4/c1b_nopep_seed1704.json' \
      --enable-tyramine 1 --enable-peptides 0 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 0 \
      --seq-weight 30.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 12.0 --ta-target 0.50 \
      --seed 1704 --popsize '$POP' --train-seconds '$STAGE2_SECONDS' --sigma0 0.09 \
      > '$OUT/C1b_nopep_s4.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 3: untruncated H1.2 + zero-shot liquid validation + voltage diagnostics' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_biounify.py \
      '$OUT/P1_pep_s1/p1_pep_seed1701.json' \
      '$OUT/C1_nopep_s2/c1_nopep_seed1702.json' \
      '$OUT/P1b_pep_s3/p1b_pep_seed1703.json' \
      '$OUT/C1b_nopep_s4/c1b_nopep_seed1704.json' \
      > '$OUT/h32_peptides_validation.json' 2> '$OUT/h32_peptides_validation.err'

  for PAIR in 'P1:$OUT/P1_pep_s1/p1_pep_seed1701.json' \
              'C1:$OUT/C1_nopep_s2/c1_nopep_seed1702.json' \
              'P1b:$OUT/P1b_pep_s3/p1b_pep_seed1703.json' \
              'C1b:$OUT/C1b_nopep_s4/c1b_nopep_seed1704.json'; do
    TAG=\$(echo \$PAIR | cut -d: -f1)
    CKPT=\$(echo \$PAIR | cut -d: -f2)
    CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
      '$PY' -u scripts/diagnose_h32_voltages.py --ckpt \"\$CKPT\" \
      > '$OUT/'\${TAG}'_voltages.txt' 2>&1 || true
  done

  echo 'FINISHED: see h32_peptides_validation.json, *_voltages.txt and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: cat $OUT/stage.txt; tail -qn 2 $OUT/P1*.log $OUT/C1*.log 2>/dev/null"
