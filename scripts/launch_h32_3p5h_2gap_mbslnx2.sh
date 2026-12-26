#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE="$R/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json"
HUBS="$R/h32-9h-hub-grounded-20261225T033323Z-2843118/hubs/hub_fits_selected.json"
INIT_G1B="$R/h32-9h-hub-grounded-20261225T033323Z-2843118/G1b-hub-polish/hub_gentle_polish_seed1203.json"
INIT_K2B="$R/h32-8h-close3-20261225T153133Z-2921582/K2b-polish/close_strong_polish_seed1304.json"
TRAIN_SECONDS="${TRAIN_SECONDS:-11400}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-3p5h-2gap-$TS-$$"

echo "H3.2 3.5-hour 2-GPU Focused 2-Gap Bracketing Polish (no liquid loss); output: $OUT"
echo "GPU 0 (M1-from-G1b): G1b (7/7, esc=-0.122) -> lift ta_e>=0.45 & forage2>0 (seq=25, ta_w=15@0.45, s=0.14)"
echo "GPU 1 (M2-from-K2b): K2b (ta_e=0.520, f2=+0.017) -> lift esc<=-0.12 to 7/7 (seq=25, ta_w=10@0.45, s=0.16)"
echo "Budget: TRAIN_SECONDS=$TRAIN_SECONDS (~3h10m training + ~15m validation = ~3h25m total, POP=$POP)"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/M1-from-G1b" "$OUT/M2-from-K2b"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE" ] || { echo "MISSING CORE: $CORE"; exit 1; }
  [ -f "$HUBS" ] || { echo "MISSING HUBS: $HUBS"; exit 1; }
  [ -f "$INIT_G1B" ] || { echo "MISSING INIT_G1B: $INIT_G1B"; exit 1; }
  [ -f "$INIT_K2B" ] || { echo "MISSING INIT_K2B: $INIT_K2B"; exit 1; }
  echo "preflight ok: CORE-seed1 + hubs + G1b + K2b verified, 3.5h 2-gap polish"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 3h10m 2-GPU bracketing 2-gap polish (M1-from-G1b, M2-from-K2b)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --hub-fits-json '$HUBS' --init-json '$INIT_G1B' \
      --out-json '$OUT/M1-from-G1b/m1_2gap_g1b_seed1401.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 0 \
      --seq-weight 25.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 15.0 --ta-target 0.45 \
      --seed 1401 --popsize '$POP' --train-seconds '$TRAIN_SECONDS' --sigma0 0.14 \
      > '$OUT/M1-from-G1b.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --hub-fits-json '$HUBS' --init-json '$INIT_K2B' \
      --out-json '$OUT/M2-from-K2b/m2_2gap_k2b_seed1402.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 0 \
      --seq-weight 25.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 10.0 --ta-target 0.45 \
      --seed 1402 --popsize '$POP' --train-seconds '$TRAIN_SECONDS' --sigma0 0.16 \
      > '$OUT/M2-from-K2b.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: untruncated H1.2 + liquid swim validation + voltage diagnostics' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_biounify.py \
      '$OUT/M1-from-G1b/m1_2gap_g1b_seed1401.json' \
      '$OUT/M2-from-K2b/m2_2gap_k2b_seed1402.json' \
      > '$OUT/h32_2gap_validation.json' 2> '$OUT/h32_2gap_validation.err'

  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/diagnose_h32_voltages.py \
      --ckpt '$OUT/M1-from-G1b/m1_2gap_g1b_seed1401.json' \
      > '$OUT/M1_voltages.txt' 2>&1 || true
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/diagnose_h32_voltages.py \
      --ckpt '$OUT/M2-from-K2b/m2_2gap_k2b_seed1402.json' \
      > '$OUT/M2_voltages.txt' 2>&1 || true

  echo 'FINISHED: see h32_2gap_validation.json, M*_voltages.txt and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: cat $OUT/stage.txt; tail -qn 2 $OUT/M*.log 2>/dev/null"
