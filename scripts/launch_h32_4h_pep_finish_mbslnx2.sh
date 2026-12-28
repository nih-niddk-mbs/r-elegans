#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE_V2="$R/h31-core-v2-fast-10h-20261226T233019Z-3041428/CV2_G0b_s3/fit_CORE_V2_h31_seed3.json"
INIT_P1="$R/h32-7h-peptides-20261228T134919Z-3270558/P1_pep_s1/p1_pep_seed1701.json"
TRAIN_SECONDS="${TRAIN_SECONDS:-12600}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-4h-pep-finish-$TS-$$"

echo "H3.2 4-hour 2-GPU Neuropeptide-GPCR Continuation from P1_pep_s1 (88-D); output: $OUT"
echo "Parent: P1_pep_s1 (7/7 strict PASS, CORE_V2, loss=0.7610, stop=0.0035, liq wq=+0.609)"
echo "GPU 0 (P2_tight):   seq=30, ta_w=12@0.50, sigma0=0.09, seed 1801"
echo "GPU 1 (P2_explore): seq=35, ta_w=15@0.50, sigma0=0.14, seed 1802"
echo "Budget: TRAIN_SECONDS=$TRAIN_SECONDS (~3h30m train + ~25m validation = ~4h total)"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/P2_tight" "$OUT/P2_explore"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE_V2" ] || { echo "MISSING CORE_V2: $CORE_V2"; exit 1; }
  [ -f "$INIT_P1" ] || { echo "MISSING INIT_P1: $INIT_P1"; exit 1; }
  echo "preflight ok: CORE_V2 + P1_pep_s1 verified, 4h neuropeptide continuation"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 3h30m 2-GPU neuropeptide continuation (P2_tight, P2_explore)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE_V2' --init-json '$INIT_P1' \
      --out-json '$OUT/P2_tight/p2_tight_seed1801.json' \
      --enable-tyramine 1 --enable-peptides 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 0 \
      --seq-weight 30.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 12.0 --ta-target 0.50 \
      --seed 1801 --popsize '$POP' --train-seconds '$TRAIN_SECONDS' --sigma0 0.09 \
      > '$OUT/P2_tight.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE_V2' --init-json '$INIT_P1' \
      --out-json '$OUT/P2_explore/p2_explore_seed1802.json' \
      --enable-tyramine 1 --enable-peptides 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 0 \
      --seq-weight 35.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 15.0 --ta-target 0.50 \
      --seed 1802 --popsize '$POP' --train-seconds '$TRAIN_SECONDS' --sigma0 0.14 \
      > '$OUT/P2_explore.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: untruncated H1.2 + zero-shot liquid validation + voltage diagnostics + peptide shifts' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_biounify.py \
      '$OUT/P2_tight/p2_tight_seed1801.json' \
      '$OUT/P2_explore/p2_explore_seed1802.json' \
      > '$OUT/h32_pep_finish_validation.json' 2> '$OUT/h32_pep_finish_validation.err'

  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/diagnose_h32_voltages.py --ckpt '$OUT/P2_tight/p2_tight_seed1801.json' \
    > '$OUT/P2_tight_voltages.txt' 2>&1 || true
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/diagnose_h32_voltages.py --ckpt '$OUT/P2_explore/p2_explore_seed1802.json' \
    > '$OUT/P2_explore_voltages.txt' 2>&1 || true

  '$PY' -c \"
import glob, json
for f in sorted(glob.glob('$OUT/P2_*/p2_*.json')):
    d = json.load(open(f))
    peps = [(n, round(z, 3)) for n, z in zip(d['param_names'], d['z']) if n.startswith('pep_')]
    peps.sort(key=lambda x: abs(x[1]), reverse=True)
    print(f, 'gen=', d['generations_done'], 'peptides=', peps)
\" > '$OUT/peptide_shifts.txt' 2>&1 || true

  echo 'FINISHED: see h32_pep_finish_validation.json, P2_*_voltages.txt, peptide_shifts.txt and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: cat $OUT/stage.txt; tail -n 2 $OUT/P2_*.log 2>/dev/null"
