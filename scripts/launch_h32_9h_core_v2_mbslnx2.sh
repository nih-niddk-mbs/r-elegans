#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE_V2="$R/h31-core-v2-fast-10h-20261226T233019Z-3041428/CV2_G0b_s3/fit_CORE_V2_h31_seed3.json"
INIT_G1B="$R/h32-9h-hub-grounded-20261225T033323Z-2843118/G1b-hub-polish/hub_gentle_polish_seed1203.json"
STAGE1_SECONDS="${STAGE1_SECONDS:-14400}"
STAGE2_SECONDS="${STAGE2_SECONDS:-14400}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-9h-core-v2-$TS-$$"

echo "H3.2 9-hour 2-GPU Biology-Only Worm on Unified 9-Class CORE_V2 (CV2_G0b_s3); output: $OUT"
echo "CORE_V2 parent: $CORE_V2 (200/200 PASS, chi2=9.29, 14/272>1sd, ASER R_in=4.68 GOhm, ASEL/AVB/RIM embedded)"
echo "Warm-start: G1b-hub-polish (7/7 strict PASS, 0 pA, 74 free bio params)"
echo "Stage 1 (4h/GPU): V2_G0_gentle (seq=20, ta_w=12@0.45, s=0.16) & V2_G1_seq (seq=30, ta_w=18@0.50, s=0.22)"
echo "Stage 2 (4h/GPU): V2_G0b_polish (s=0.10) & V2_G1b_polish (s=0.12) + untruncated validation & voltage diagnostics"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/V2_G0_gentle" "$OUT/V2_G1_seq" "$OUT/V2_G0b_polish" "$OUT/V2_G1b_polish"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE_V2" ] || { echo "MISSING CORE_V2: $CORE_V2"; exit 1; }
  [ -f "$INIT_G1B" ] || { echo "MISSING INIT_G1B: $INIT_G1B"; exit 1; }
  echo "preflight ok: CORE_V2 (CV2_G0b_s3) + G1b-hub-polish verified"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 4h 2-GPU H3.2 on unified 9-class CORE_V2 (V2_G0_gentle, V2_G1_seq)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE_V2' --init-json '$INIT_G1B' \
      --out-json '$OUT/V2_G0_gentle/v2_gentle_seed1501.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 0 \
      --seq-weight 20.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 12.0 --ta-target 0.45 \
      --seed 1501 --popsize '$POP' --train-seconds '$STAGE1_SECONDS' --sigma0 0.16 \
      > '$OUT/V2_G0_gentle.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE_V2' --init-json '$INIT_G1B' \
      --out-json '$OUT/V2_G1_seq/v2_seq_seed1502.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 0 \
      --seq-weight 30.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 18.0 --ta-target 0.50 \
      --seed 1502 --popsize '$POP' --train-seconds '$STAGE1_SECONDS' --sigma0 0.22 \
      > '$OUT/V2_G1_seq.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: 4h 2-GPU polish (V2_G0b_polish, V2_G1b_polish)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE_V2' \
      --init-json '$OUT/V2_G0_gentle/v2_gentle_seed1501.json' \
      --out-json '$OUT/V2_G0b_polish/v2_gentle_polish_seed1503.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 0 \
      --seq-weight 25.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 15.0 --ta-target 0.45 \
      --seed 1503 --popsize '$POP' --train-seconds '$STAGE2_SECONDS' --sigma0 0.10 \
      > '$OUT/V2_G0b_polish.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE_V2' \
      --init-json '$OUT/V2_G1_seq/v2_seq_seed1502.json' \
      --out-json '$OUT/V2_G1b_polish/v2_seq_polish_seed1504.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 0 \
      --seq-weight 35.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 20.0 --ta-target 0.50 \
      --seed 1504 --popsize '$POP' --train-seconds '$STAGE2_SECONDS' --sigma0 0.12 \
      > '$OUT/V2_G1b_polish.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 3: untruncated H1.2 + zero-shot liquid swim validation + voltage diagnostics' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_biounify.py \
      '$OUT/V2_G0_gentle/v2_gentle_seed1501.json' \
      '$OUT/V2_G1_seq/v2_seq_seed1502.json' \
      '$OUT/V2_G0b_polish/v2_gentle_polish_seed1503.json' \
      '$OUT/V2_G1b_polish/v2_seq_polish_seed1504.json' \
      > '$OUT/h32_core_v2_validation.json' 2> '$OUT/h32_core_v2_validation.err'

  for PAIR in 'V2_G0:$OUT/V2_G0_gentle/v2_gentle_seed1501.json' \
              'V2_G1:$OUT/V2_G1_seq/v2_seq_seed1502.json' \
              'V2_G0b:$OUT/V2_G0b_polish/v2_gentle_polish_seed1503.json' \
              'V2_G1b:$OUT/V2_G1b_polish/v2_seq_polish_seed1504.json'; do
    TAG=\$(echo \$PAIR | cut -d: -f1)
    CKPT=\$(echo \$PAIR | cut -d: -f2)
    CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
      '$PY' -u scripts/diagnose_h32_voltages.py --ckpt \"\$CKPT\" \
      > '$OUT/'\${TAG}'_voltages.txt' 2>&1 || true
  done

  echo 'FINISHED: see h32_core_v2_validation.json, V2_*_voltages.txt and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: cat $OUT/stage.txt; tail -qn 2 $OUT/V2_*.log 2>/dev/null"
