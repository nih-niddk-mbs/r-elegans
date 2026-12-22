#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE="$R/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json"
INIT_R2="$R/h31-bio-agar-2h-20261217T184627Z-1906317/R2-head_active/bio_agar_head_active_seed112.json"
W_SECONDS="${W_SECONDS:-7200}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-4h-screen-$TS-$$"

echo "H3.2 4-hour 2-GPU 4-Arm Controlled Biological Screen; output: $OUT"
echo "CORE parent: $CORE | Warm-start: R2-head_active | Bottleneck loss ON on all 4 arms"
echo "Wave 1 (2h): GPU0 ArmA-peptides (84 free) | GPU1 ArmB-avb-ava-probe (70 free, hypothesis probe)"
echo "Wave 2 (2h): GPU0 ArmC-pathway-rel (74 free) | GPU1 ArmAC-combo (88 free)"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/ArmA-peptides" "$OUT/ArmB-avb-ava-probe" "$OUT/ArmC-pathway-rel" "$OUT/ArmAC-combo"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE" ] || { echo "MISSING CORE: $CORE"; exit 1; }
  [ -f "$INIT_R2" ] || { echo "MISSING INIT_R2: $INIT_R2"; exit 1; }
  echo "preflight ok: CORE-seed1 + R2-head_active verified, 4-arm H3.2 screen"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 0: wave 1 (2h) — ArmA-peptides vs ArmB-avb-ava-probe' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$INIT_R2' \
      --out-json '$OUT/ArmA-peptides/armA_pep_seed501.json' \
      --enable-tyramine 1 --enable-peptides 1 --bottleneck-loss 1 \
      --stop-weight 15.0 --amp-weight 40.0 --ta-min-weight 10.0 \
      --seed 501 --popsize '$POP' --train-seconds '$W_SECONDS' --sigma0 0.45 \
      > '$OUT/ArmA-peptides.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$INIT_R2' \
      --out-json '$OUT/ArmB-avb-ava-probe/armB_probe_seed502.json' \
      --enable-tyramine 1 --probe-avb-ava-inh 1 --bottleneck-loss 1 \
      --stop-weight 15.0 --amp-weight 40.0 --ta-min-weight 10.0 \
      --seed 502 --popsize '$POP' --train-seconds '$W_SECONDS' --sigma0 0.45 \
      > '$OUT/ArmB-avb-ava-probe.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 1: wave 2 (2h) — ArmC-pathway-rel vs ArmAC-combo' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$INIT_R2' \
      --out-json '$OUT/ArmC-pathway-rel/armC_prel_seed503.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --stop-weight 15.0 --amp-weight 40.0 --ta-min-weight 10.0 \
      --seed 503 --popsize '$POP' --train-seconds '$W_SECONDS' --sigma0 0.45 \
      > '$OUT/ArmC-pathway-rel.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$INIT_R2' \
      --out-json '$OUT/ArmAC-combo/armAC_combo_seed504.json' \
      --enable-tyramine 1 --enable-peptides 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --stop-weight 15.0 --amp-weight 40.0 --ta-min-weight 10.0 \
      --seed 504 --popsize '$POP' --train-seconds '$W_SECONDS' --sigma0 0.45 \
      > '$OUT/ArmAC-combo.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: untruncated H1.2 + held-out validation (all 4 arms)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_biounify.py \
      '$OUT/ArmA-peptides/armA_pep_seed501.json' \
      '$OUT/ArmB-avb-ava-probe/armB_probe_seed502.json' \
      '$OUT/ArmC-pathway-rel/armC_prel_seed503.json' \
      '$OUT/ArmAC-combo/armAC_combo_seed504.json' \
      > '$OUT/h32_screen_validation.json' 2> '$OUT/h32_screen_validation.err'

  echo 'FINISHED: see h32_screen_validation.json and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: tail -n 3 $OUT/Arm*.log; cat $OUT/stage.txt"
