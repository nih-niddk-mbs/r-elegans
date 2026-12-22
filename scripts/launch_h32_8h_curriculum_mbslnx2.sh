#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE="$R/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json"
INIT_R2="$R/h31-bio-agar-2h-20261217T184627Z-1906317/R2-head_active/bio_agar_head_active_seed112.json"
INIT_E2="$R/h31-4h-chemo-escape-20261219T215519Z-2255545/E2-escape-polish/rev_sensory_agar_seed194.json"
S1_SECONDS="${S1_SECONDS:-14400}"
S2_SECONDS="${S2_SECONDS:-14400}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-8h-curriculum-$TS-$$"

echo "H3.2 8-hour 2-GPU 2-Stage Single-Vector Biological Curriculum Run; output: $OUT"
echo "CORE parent: $CORE"
echo "GPU 0: warm-start R2-head_active -> S1 (4h ignite + RIM TA) -> S2 (4h tighten H1.2 stop/blk), seed 411/421"
echo "GPU 1: warm-start E2-escape-polish -> S1 (4h ignite + RIM TA) -> S2 (4h tighten H1.2 stop/blk), seed 412/422"
echo "Budget: S1=${S1_SECONDS}s + S2=${S2_SECONDS}s (8h wall-clock = 16 GPU-hours, POP=$POP)"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/S1-from-R2" "$OUT/S1-from-E2" "$OUT/S2-from-R2" "$OUT/S2-from-E2"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE" ] || { echo "MISSING CORE: $CORE"; exit 1; }
  [ -f "$INIT_R2" ] || { echo "MISSING INIT_R2: $INIT_R2"; exit 1; }
  [ -f "$INIT_E2" ] || { echo "MISSING INIT_E2: $INIT_E2"; exit 1; }
  echo "preflight ok: CORE-seed1 + R2-head_active + E2-escape-polish verified"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 0: unit tests (non-gating)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -m pytest tests/test_molecular_modulators.py tests/test_h32_biounify.py -q > '$OUT/unit_tests.log' 2>&1 || true

  echo 'stage 1: 4h ignite bidirectional locomotion + RIM tyramine (stop_weight=10, amp_weight=45, ta_min_weight=15)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$INIT_R2' \
      --out-json '$OUT/S1-from-R2/biounify_s1_r2_seed411.json' \
      --enable-tyramine 1 --seed 411 --popsize '$POP' --train-seconds '$S1_SECONDS' \
      --sigma0 0.45 --stop-weight 10.0 --amp-weight 45.0 --ta-min-weight 15.0 \
      > '$OUT/S1-from-R2.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$INIT_E2' \
      --out-json '$OUT/S1-from-E2/biounify_s1_e2_seed412.json' \
      --enable-tyramine 1 --seed 412 --popsize '$POP' --train-seconds '$S1_SECONDS' \
      --sigma0 0.45 --stop-weight 10.0 --amp-weight 45.0 --ta-min-weight 15.0 \
      > '$OUT/S1-from-E2.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: 4h tighten H1.2 stop & sensory-blocked (stop_weight=120, amp_weight=25, ta_min_weight=10)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$OUT/S1-from-R2/biounify_s1_r2_seed411.json' \
      --out-json '$OUT/S2-from-R2/biounify_s2_r2_seed421.json' \
      --enable-tyramine 1 --seed 421 --popsize '$POP' --train-seconds '$S2_SECONDS' \
      --sigma0 0.25 --stop-weight 120.0 --amp-weight 25.0 --ta-min-weight 10.0 \
      > '$OUT/S2-from-R2.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --init-json '$OUT/S1-from-E2/biounify_s1_e2_seed412.json' \
      --out-json '$OUT/S2-from-E2/biounify_s2_e2_seed422.json' \
      --enable-tyramine 1 --seed 422 --popsize '$POP' --train-seconds '$S2_SECONDS' \
      --sigma0 0.25 --stop-weight 120.0 --amp-weight 25.0 --ta-min-weight 10.0 \
      > '$OUT/S2-from-E2.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 3: untruncated H1.2 + held-out validation' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_biounify.py \
      '$OUT/S1-from-R2/biounify_s1_r2_seed411.json' \
      '$OUT/S1-from-E2/biounify_s1_e2_seed412.json' \
      '$OUT/S2-from-R2/biounify_s2_r2_seed421.json' \
      '$OUT/S2-from-E2/biounify_s2_e2_seed422.json' \
      > '$OUT/h32_curriculum_validation.json' 2> '$OUT/h32_curriculum_validation.err'

  echo 'FINISHED: see h32_curriculum_validation.json and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: tail -n 3 $OUT/S*.log; cat $OUT/stage.txt"
