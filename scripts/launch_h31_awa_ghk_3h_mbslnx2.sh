#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE_V2="$R/h31-core-v2-fast-10h-20261226T233019Z-3041428/CV2_G0b_s3/fit_CORE_V2_h31_seed3.json"
TRAIN_SECONDS="${TRAIN_SECONDS:-10800}"
POP="${POP:-64}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h31-awa-ghk-3h-$TS-$$"

echo "H3.0/H3.1 3-hour 2-GPU AWA Delayed-Spiking Test (SLO2_FREE + GHK Ca2+, Protocol v5); output: $OUT"
echo "GPU 0 (AWA_free_s1): 68 free params (0 fixed), seed 1, sigma0=0.55"
echo "GPU 1 (AWA_cv2_s2):  26 free params (42 shared kinetics fixed to CORE_V2 CV2_G0b_s3), seed 2, sigma0=0.55"
echo "Budget: TRAIN_SECONDS=$TRAIN_SECONDS (3h/GPU = 6 GPU-hours, POP=$POP)"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/AWA_free_s1" "$OUT/AWA_cv2_s2"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE_V2" ] || { echo "MISSING CORE_V2: $CORE_V2"; exit 1; }
  echo "preflight ok: CORE_V2 verified, AWA SLO2_FREE+GHK protocol v5"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 3h 2-GPU AWA SLO2_FREE+GHK (AWA_free_s1, AWA_cv2_s2)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/fit_awa_ghk_gpu.py \
      --popsize '$POP' --sigma0 0.55 --train-seconds '$TRAIN_SECONDS' \
      --seed 1 --out '$OUT/AWA_free_s1' \
      > '$OUT/AWA_free_s1.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/fit_awa_ghk_gpu.py \
      --core-fit '$CORE_V2' --popsize '$POP' --sigma0 0.55 --train-seconds '$TRAIN_SECONDS' \
      --seed 2 --out '$OUT/AWA_cv2_s2' \
      > '$OUT/AWA_cv2_s2.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: AWA audit' > '$OUT/stage.txt'
  '$PY' -c \"
import glob, json
rows = []
for f in sorted(glob.glob('$OUT/AWA_*/fit_AWA_GHK_seed*.json')):
    d = json.load(open(f))
    if not d['candidates']:
        continue
    c0 = d['candidates'][0]
    r = c0['response']
    z, names = c0['z'], d['names']
    moved = [(n, round(zi, 3)) for zi, n in zip(z, names) if abs(zi) > 1.0]
    moved.sort(key=lambda x: abs(x[1]), reverse=True)
    rows.append({
        'file': f, 'n_fixed': d['n_fixed'], 'dim': len(names),
        'generations_done': d['generations_done'], 'restarts_done': d['restarts_done'],
        'elapsed_s': d['elapsed_s'],
        'n_spike6_of_200': sum(1 for c in d['candidates'] if c['response']['spike6'] == 1),
        'n_window_ok_of_200': sum(1 for c in d['candidates'] if c['response']['window_ok'] == 1),
        'n_passed_of_200': sum(1 for c in d['candidates'] if c['response']['passed'] == 1),
        'best_loss': round(c0['loss'], 3), 'best': {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()},
        'n_gt_1sd': len(moved), 'shifted_gt_1sd': moved,
    })
print(json.dumps(rows, indent=2))
\" > '$OUT/awa_ghk_audit.json' 2> '$OUT/awa_ghk_audit.err'

  echo 'FINISHED: see awa_ghk_audit.json and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: cat $OUT/stage.txt; tail -n 3 $OUT/AWA_*.log 2>/dev/null"
