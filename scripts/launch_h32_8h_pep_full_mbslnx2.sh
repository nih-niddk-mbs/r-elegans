#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE_V2="$R/h31-core-v2-fast-10h-20261226T233019Z-3041428/CV2_G0b_s3/fit_CORE_V2_h31_seed3.json"
INIT_P1="$R/h32-7h-peptides-20261228T134919Z-3270558/P1_pep_s1/p1_pep_seed1701.json"
INIT_P2="$R/h32-4h-pep-finish-20261228T220500Z-28794/P2_tight/p2_tight_seed1801.json"
STAGE1_SECONDS="${STAGE1_SECONDS:-13800}"
STAGE2_SECONDS="${STAGE2_SECONDS:-13800}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-8h-pep-full-$TS-$$"

echo "H3.2 8-hour 2-GPU Neuropeptide-GPCR Full-Sequence Bracketing (88-D CORE_V2); output: $OUT"
echo "GPU 0 (Q1 -> Q1b): from P1_pep_s1 (loss=0.761, wq_liq=+0.609, f2=+0.012) w/ gentle liq_w=25 + seq=35->45"
echo "GPU 1 (Q2 -> Q2b): from P2_tight (esc=-0.130, LGC-55 +3.4%, stop2=0.201) pure agar+H1.2 + seq=35->45"
echo "Budget: STAGE1=$STAGE1_SECONDS + STAGE2=$STAGE2_SECONDS (~7h40m train + ~20m val = ~8h total)"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/Q1_from_P1" "$OUT/Q2_from_P2" "$OUT/Q1b_from_P1" "$OUT/Q2b_from_P2"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE_V2" ] || { echo "MISSING CORE_V2: $CORE_V2"; exit 1; }
  [ -f "$INIT_P1" ] || { echo "MISSING INIT_P1: $INIT_P1"; exit 1; }
  [ -f "$INIT_P2" ] || { echo "MISSING INIT_P2: $INIT_P2"; exit 1; }
  echo "preflight ok: CORE_V2 + P1_pep_s1 + P2_tight verified"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 3h50m 2-GPU neuropeptide full-sequence (Q1_from_P1, Q2_from_P2)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE_V2' --init-json '$INIT_P1' \
      --out-json '$OUT/Q1_from_P1/q1_seed1901.json' \
      --enable-tyramine 1 --enable-peptides 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 1 \
      --seq-weight 35.0 --liquid-weight 25.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 12.0 --ta-target 0.50 \
      --seed 1901 --popsize '$POP' --train-seconds '$STAGE1_SECONDS' --sigma0 0.12 \
      > '$OUT/Q1_from_P1.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE_V2' --init-json '$INIT_P2' \
      --out-json '$OUT/Q2_from_P2/q2_seed1902.json' \
      --enable-tyramine 1 --enable-peptides 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 0 \
      --seq-weight 35.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 15.0 --ta-target 0.50 \
      --seed 1902 --popsize '$POP' --train-seconds '$STAGE1_SECONDS' --sigma0 0.14 \
      > '$OUT/Q2_from_P2.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: 3h50m 2-GPU polish (Q1b_from_P1, Q2b_from_P2)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE_V2' \
      --init-json '$OUT/Q1_from_P1/q1_seed1901.json' \
      --out-json '$OUT/Q1b_from_P1/q1b_seed1903.json' \
      --enable-tyramine 1 --enable-peptides 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 1 \
      --seq-weight 45.0 --liquid-weight 25.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 12.0 --ta-target 0.50 \
      --seed 1903 --popsize '$POP' --train-seconds '$STAGE2_SECONDS' --sigma0 0.08 \
      > '$OUT/Q1b_from_P1.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE_V2' \
      --init-json '$OUT/Q2_from_P2/q2_seed1902.json' \
      --out-json '$OUT/Q2b_from_P2/q2b_seed1904.json' \
      --enable-tyramine 1 --enable-peptides 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 0 \
      --seq-weight 45.0 --stop-weight 30.0 --amp-weight 60.0 \
      --ta-min-weight 15.0 --ta-target 0.50 \
      --seed 1904 --popsize '$POP' --train-seconds '$STAGE2_SECONDS' --sigma0 0.09 \
      > '$OUT/Q2b_from_P2.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 3: untruncated H1.2 + liquid validation + voltage diagnostics + peptide shifts' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_biounify.py \
      '$OUT/Q1_from_P1/q1_seed1901.json' \
      '$OUT/Q2_from_P2/q2_seed1902.json' \
      '$OUT/Q1b_from_P1/q1b_seed1903.json' \
      '$OUT/Q2b_from_P2/q2b_seed1904.json' \
      > '$OUT/h32_pep_full_validation.json' 2> '$OUT/h32_pep_full_validation.err'

  for PAIR in 'Q1:$OUT/Q1_from_P1/q1_seed1901.json' \
              'Q2:$OUT/Q2_from_P2/q2_seed1902.json' \
              'Q1b:$OUT/Q1b_from_P1/q1b_seed1903.json' \
              'Q2b:$OUT/Q2b_from_P2/q2b_seed1904.json'; do
    TAG=\$(echo \$PAIR | cut -d: -f1)
    CKPT=\$(echo \$PAIR | cut -d: -f2)
    CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
      '$PY' -u scripts/diagnose_h32_voltages.py --ckpt \"\$CKPT\" \
      > '$OUT/'\${TAG}'_voltages.txt' 2>&1 || true
  done

  '$PY' -c \"
import glob, json
for f in sorted(glob.glob('$OUT/Q*/q*.json')):
    d = json.load(open(f))
    peps = [(n, round(z, 3)) for n, z in zip(d['param_names'], d['z']) if n.startswith('pep_')]
    peps.sort(key=lambda x: abs(x[1]), reverse=True)
    print(f, 'gen=', d['generations_done'], 'peptides=', peps)
\" > '$OUT/peptide_shifts.txt' 2>&1 || true

  echo 'FINISHED: see h32_pep_full_validation.json, Q*_voltages.txt, peptide_shifts.txt and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: cat $OUT/stage.txt; tail -qn 2 $OUT/Q*.log 2>/dev/null"
