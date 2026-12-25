#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE="$R/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json"
HUBS="$R/h32-9h-hub-grounded-20261225T033323Z-2843118/hubs/hub_fits_selected.json"
INIT_G1B="$R/h32-9h-hub-grounded-20261225T033323Z-2843118/G1b-hub-polish/hub_gentle_polish_seed1203.json"
STAGE1_SECONDS="${STAGE1_SECONDS:-13800}"
STAGE2_SECONDS="${STAGE2_SECONDS:-13800}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-8h-close3-$TS-$$"

echo "H3.2 8-hour 2-GPU 3-Gap Closure from G1b-hub-polish; output: $OUT"
echo "Parents: CORE-seed1 + grounded hubs ($HUBS) + G1b (7/7 strict PASS, stop=0.0032, live esc=-0.104)"
echo "Stage 1 (~3h50m/GPU): K1-close-bal (seq=35, ta_w=20@0.50, liq_bonus=250, s=0.18) & K2-close-strong (seq=50, ta_w=35@0.55, liq_bonus=400, s=0.24)"
echo "Stage 2 (~3h50m/GPU): K1b-polish (s=0.10) & K2b-polish (s=0.12) + untruncated validation & voltage diagnostics"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/K1-close-bal" "$OUT/K2-close-strong" "$OUT/K1b-polish" "$OUT/K2b-polish"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE" ] || { echo "MISSING CORE: $CORE"; exit 1; }
  [ -f "$HUBS" ] || { echo "MISSING HUBS: $HUBS"; exit 1; }
  [ -f "$INIT_G1B" ] || { echo "MISSING INIT_G1B: $INIT_G1B"; exit 1; }
  echo "preflight ok: CORE-seed1 + hub_fits_selected + G1b-hub-polish verified"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 3h50m 2-GPU 3-gap closure (K1-close-bal, K2-close-strong)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --hub-fits-json '$HUBS' --init-json '$INIT_G1B' \
      --out-json '$OUT/K1-close-bal/close_bal_seed1301.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 1 \
      --seq-weight 35.0 --liquid-weight 40.0 --liquid-speed-bonus 250.0 \
      --stop-weight 30.0 --amp-weight 60.0 --ta-min-weight 20.0 --ta-target 0.50 \
      --seed 1301 --popsize '$POP' --train-seconds '$STAGE1_SECONDS' --sigma0 0.18 \
      > '$OUT/K1-close-bal.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --hub-fits-json '$HUBS' --init-json '$INIT_G1B' \
      --out-json '$OUT/K2-close-strong/close_strong_seed1302.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 1 \
      --seq-weight 50.0 --liquid-weight 50.0 --liquid-speed-bonus 400.0 \
      --stop-weight 30.0 --amp-weight 60.0 --ta-min-weight 35.0 --ta-target 0.55 \
      --seed 1302 --popsize '$POP' --train-seconds '$STAGE1_SECONDS' --sigma0 0.24 \
      > '$OUT/K2-close-strong.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: 3h50m 2-GPU polish (K1b-polish, K2b-polish)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --hub-fits-json '$HUBS' \
      --init-json '$OUT/K1-close-bal/close_bal_seed1301.json' \
      --out-json '$OUT/K1b-polish/close_bal_polish_seed1303.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 1 \
      --seq-weight 40.0 --liquid-weight 45.0 --liquid-speed-bonus 300.0 \
      --stop-weight 30.0 --amp-weight 60.0 --ta-min-weight 25.0 --ta-target 0.50 \
      --seed 1303 --popsize '$POP' --train-seconds '$STAGE2_SECONDS' --sigma0 0.10 \
      > '$OUT/K1b-polish.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --hub-fits-json '$HUBS' \
      --init-json '$OUT/K2-close-strong/close_strong_seed1302.json' \
      --out-json '$OUT/K2b-polish/close_strong_polish_seed1304.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 1 \
      --seq-weight 50.0 --liquid-weight 50.0 --liquid-speed-bonus 400.0 \
      --stop-weight 30.0 --amp-weight 60.0 --ta-min-weight 35.0 --ta-target 0.55 \
      --seed 1304 --popsize '$POP' --train-seconds '$STAGE2_SECONDS' --sigma0 0.12 \
      > '$OUT/K2b-polish.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 3: untruncated H1.2 + liquid swim validation + voltage diagnostics' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_biounify.py \
      '$OUT/K1-close-bal/close_bal_seed1301.json' \
      '$OUT/K2-close-strong/close_strong_seed1302.json' \
      '$OUT/K1b-polish/close_bal_polish_seed1303.json' \
      '$OUT/K2b-polish/close_strong_polish_seed1304.json' \
      > '$OUT/h32_close3_validation.json' 2> '$OUT/h32_close3_validation.err'

  for PAIR in 'K1:$OUT/K1-close-bal/close_bal_seed1301.json' \
              'K2:$OUT/K2-close-strong/close_strong_seed1302.json' \
              'K1b:$OUT/K1b-polish/close_bal_polish_seed1303.json' \
              'K2b:$OUT/K2b-polish/close_strong_polish_seed1304.json'; do
    TAG=\$(echo \$PAIR | cut -d: -f1)
    CKPT=\$(echo \$PAIR | cut -d: -f2)
    CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
      '$PY' -u scripts/diagnose_h32_voltages.py --ckpt \"\$CKPT\" \
      > '$OUT/'\${TAG}'_voltages.txt' 2>&1 || true
  done

  echo 'FINISHED: see h32_close3_validation.json, K*_voltages.txt and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: cat $OUT/stage.txt; tail -qn 2 $OUT/K*.log 2>/dev/null"
