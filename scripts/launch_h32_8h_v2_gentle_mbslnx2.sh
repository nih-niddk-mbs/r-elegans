#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE_V2="$R/h31-core-v2-fast-10h-20261226T233019Z-3041428/CV2_G0b_s3/fit_CORE_V2_h31_seed3.json"
INIT_V2G0="$R/h32-9h-core-v2-20261227T131129Z-3109920/V2_G0_gentle/v2_gentle_seed1501.json"
STAGE1_SECONDS="${STAGE1_SECONDS:-13800}"
STAGE2_SECONDS="${STAGE2_SECONDS:-13800}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-8h-v2-gentle-$TS-$$"

echo "H3.2 8-hour 2-GPU Full-Sequence Polish from V2_G0_gentle (CORE_V2); output: $OUT"
echo "Parent: V2_G0_gentle (7/7 strict PASS, live esc=-0.093, ta_e=0.545, zero-shot liq wq=+0.617, f2=-0.086)"
echo "Goal: pull forage2>0 & quiet stop1/stop2 while preserving 7/7 + live 24s escape + ta_e>=0.50 + liquid wave"
echo "Stage 1 (~3h50m/GPU): W1_s1 (seq=25, ta_w=12@0.50, s=0.14) & W2_s2 (seq=40, ta_w=15@0.50, s=0.18)"
echo "Stage 2 (~3h50m/GPU): W1b_s3 (s=0.09) & W2b_s4 (s=0.11) + untruncated validation & voltage diagnostics"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/W1_s1" "$OUT/W2_s2" "$OUT/W1b_s3" "$OUT/W2b_s4"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE_V2" ] || { echo "MISSING CORE_V2: $CORE_V2"; exit 1; }
  [ -f "$INIT_V2G0" ] || { echo "MISSING INIT_V2G0: $INIT_V2G0"; exit 1; }
  echo "preflight ok: CORE_V2 + V2_G0_gentle verified"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 3h50m 2-GPU polish from V2_G0_gentle (W1_s1, W2_s2)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE_V2' --init-json '$INIT_V2G0' \
      --out-json '$OUT/W1_s1/w1_seed1601.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 0 \
      --seq-weight 25.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 12.0 --ta-target 0.50 \
      --seed 1601 --popsize '$POP' --train-seconds '$STAGE1_SECONDS' --sigma0 0.14 \
      > '$OUT/W1_s1.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE_V2' --init-json '$INIT_V2G0' \
      --out-json '$OUT/W2_s2/w2_seed1602.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 0 \
      --seq-weight 40.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 15.0 --ta-target 0.50 \
      --seed 1602 --popsize '$POP' --train-seconds '$STAGE1_SECONDS' --sigma0 0.18 \
      > '$OUT/W2_s2.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: 3h50m 2-GPU polish (W1b_s3, W2b_s4)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE_V2' \
      --init-json '$OUT/W1_s1/w1_seed1601.json' \
      --out-json '$OUT/W1b_s3/w1b_seed1603.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 0 \
      --seq-weight 30.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 12.0 --ta-target 0.50 \
      --seed 1603 --popsize '$POP' --train-seconds '$STAGE2_SECONDS' --sigma0 0.09 \
      > '$OUT/W1b_s3.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE_V2' \
      --init-json '$OUT/W2_s2/w2_seed1602.json' \
      --out-json '$OUT/W2b_s4/w2b_seed1604.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 0 \
      --seq-weight 45.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 15.0 --ta-target 0.50 \
      --seed 1604 --popsize '$POP' --train-seconds '$STAGE2_SECONDS' --sigma0 0.11 \
      > '$OUT/W2b_s4.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 3: untruncated H1.2 + zero-shot liquid swim validation + voltage diagnostics' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_biounify.py \
      '$OUT/W1_s1/w1_seed1601.json' \
      '$OUT/W2_s2/w2_seed1602.json' \
      '$OUT/W1b_s3/w1b_seed1603.json' \
      '$OUT/W2b_s4/w2b_seed1604.json' \
      > '$OUT/h32_v2_gentle_validation.json' 2> '$OUT/h32_v2_gentle_validation.err'

  for PAIR in 'W1:$OUT/W1_s1/w1_seed1601.json' \
              'W2:$OUT/W2_s2/w2_seed1602.json' \
              'W1b:$OUT/W1b_s3/w1b_seed1603.json' \
              'W2b:$OUT/W2b_s4/w2b_seed1604.json'; do
    TAG=\$(echo \$PAIR | cut -d: -f1)
    CKPT=\$(echo \$PAIR | cut -d: -f2)
    CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
      '$PY' -u scripts/diagnose_h32_voltages.py --ckpt \"\$CKPT\" \
      > '$OUT/'\${TAG}'_voltages.txt' 2>&1 || true
  done

  echo 'FINISHED: see h32_v2_gentle_validation.json, W*_voltages.txt and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: cat $OUT/stage.txt; tail -qn 2 $OUT/W*.log 2>/dev/null"
