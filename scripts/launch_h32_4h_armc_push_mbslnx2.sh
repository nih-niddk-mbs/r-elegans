#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE="$R/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json"
INIT_ARMC="$R/h32-4h-screen-20261222T151822Z-2612158/ArmC-pathway-rel/armC_prel_seed503.json"
TRAIN_SECONDS="${TRAIN_SECONDS:-14400}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-4h-armc-push-$TS-$$"

echo "H3.2 4-hour 2-GPU ArmC Follow-Up Run; output: $OUT"
echo "CORE parent: $CORE | Warm-start: ArmC-pathway-rel (wq_f=+0.643, wq_e=-0.649, loss=4.61)"
echo "GPU 0 (C1-armc-ignite):     74 free (amp_weight=100, stop_weight=25, sigma0=0.35), seed 601"
echo "GPU 1 (C2-armac-from-armc): 88 free (ArmC + 6 neuropeptides, exact 74->88 slot map), seed 602"
echo "Budget: TRAIN_SECONDS=$TRAIN_SECONDS (4h/GPU = 8 GPU-hours, POP=$POP)"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/C1-armc-ignite" "$OUT/C2-armac-from-armc"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE" ] || { echo "MISSING CORE: $CORE"; exit 1; }
  [ -f "$INIT_ARMC" ] || { echo "MISSING INIT_ARMC: $INIT_ARMC"; exit 1; }
  echo "preflight ok: CORE-seed1 + ArmC-pathway-rel verified"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 4h 2-GPU ArmC push (C1 amp_weight=100 vs C2 ArmAC 88-D)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$INIT_ARMC' \
      --out-json '$OUT/C1-armc-ignite/armc_ignite_seed601.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --stop-weight 25.0 --amp-weight 100.0 --ta-min-weight 10.0 \
      --seed 601 --popsize '$POP' --train-seconds '$TRAIN_SECONDS' --sigma0 0.35 \
      > '$OUT/C1-armc-ignite.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$INIT_ARMC' \
      --out-json '$OUT/C2-armac-from-armc/armac_from_armc_seed602.json' \
      --enable-tyramine 1 --enable-peptides 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --stop-weight 25.0 --amp-weight 100.0 --ta-min-weight 10.0 \
      --seed 602 --popsize '$POP' --train-seconds '$TRAIN_SECONDS' --sigma0 0.35 \
      > '$OUT/C2-armac-from-armc.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: untruncated H1.2 + held-out validation' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_biounify.py \
      '$OUT/C1-armc-ignite/armc_ignite_seed601.json' \
      '$OUT/C2-armac-from-armc/armac_from_armc_seed602.json' \
      > '$OUT/h32_armc_push_validation.json' 2> '$OUT/h32_armc_push_validation.err'

  echo 'FINISHED: see h32_armc_push_validation.json and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: tail -n 3 $OUT/C*.log; cat $OUT/stage.txt"
