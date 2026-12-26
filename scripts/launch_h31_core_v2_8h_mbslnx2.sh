#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
TRAIN_SECONDS="${TRAIN_SECONDS:-28800}"
POP="${POP:-48}"
WORKERS="${WORKERS:-6}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h31-core-v2-8h-$TS-$$"

echo "H3.0/H3.1 8-hour 2-GPU 9-Class Joint Shared-Kinetics CORE_V2 Fit; output: $OUT"
echo "Classes (9): VA5, VB6, VD5 (+VD05 I-V), AVA (+AVAL I-V), RMD, ASER (R_in=5.0 GOhm + Shindou 2019 rest), ASEL, AVB, RIM"
echo "Params: 272 free (0 fixed), 50 train + 8 held-out targets, chi2_limit=67.50"
echo "GPU 0: CORE_V2 seed 1 | GPU 1: CORE_V2 seed 2 | TRAIN_SECONDS=$TRAIN_SECONDS POP=$POP WORKERS=$WORKERS"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/CORE_V2-seed1" "$OUT/CORE_V2-seed2"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$REPO/experiments/h31_core_v2_targets.json" ] || { echo "MISSING targets v2"; exit 1; }
  echo "preflight ok: h31_core_v2_targets.json verified"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 8h 2-GPU CORE_V2 9-class shared-kinetics fit (seed 1, seed 2)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/fit_core_h31.py \
      --cls CORE_V2 --popsize '$POP' --workers '$WORKERS' \
      --train-seconds '$TRAIN_SECONDS' --seed 1 \
      --out '$OUT/CORE_V2-seed1' \
      > '$OUT/CORE_V2-seed1.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/fit_core_h31.py \
      --cls CORE_V2 --popsize '$POP' --workers '$WORKERS' \
      --train-seconds '$TRAIN_SECONDS' --seed 2 \
      --out '$OUT/CORE_V2-seed2' \
      > '$OUT/CORE_V2-seed2.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: H3.1 post-run audit' > '$OUT/stage.txt'
  '$PY' -c \"
import glob, json
rows = []
for f in sorted(glob.glob('$OUT/CORE_V2-seed*/fit_CORE_V2_h31_seed*.json')):
    d = json.load(open(f))
    c0 = d['candidates'][0]
    r = c0['response']
    z, names = c0['z'], d['names']
    moved = [(n, round(zi, 3)) for zi, n in zip(z, names) if abs(zi) > 1.0]
    moved.sort(key=lambda x: abs(x[1]), reverse=True)
    n_pass = sum(1 for c in d['candidates'] if c['response'] and c['response'].get('all_classes_ok') == 1)
    rows.append({
        'file': f,
        'generations_done': d['generations_done'],
        'restarts_done': d['restarts_done'],
        'elapsed_s': d['elapsed_s'],
        'n_passed_of_200': n_pass,
        'dim': len(names),
        'n_gt_1sd': len(moved),
        'best_loss': round(c0['loss'], 3),
        'chi2': round(r['chi2'], 3),
        'chi2_limit': r['chi2_limit'],
        'all_classes_ok': r['all_classes_ok'],
        'per_class_chi2': {k: round(r[k], 3) for k in ('VA5__chi2','VB6__chi2','VD5__chi2','AVA__chi2','RMD__chi2','ASER__chi2','ASEL__chi2','AVB__chi2','RIM__chi2')},
        'heldout': {'VD05_rmse_pA': round(r['VD5__vd05_heldout_rmse_pA'], 2), 'AVAL_rmse_mV': round(r['AVA__heldout_rmse_mV'], 2)},
        'hub_rests_mV': {k: round(r[k], 2) for k in ('ASER__rest','ASEL__rest','AVB__rest','RIM__rest')},
        'ASER_rin_GOhm': round(r['ASER__rin_GOhm'], 2),
        'RMD_up_mV': round(r['RMD__up'], 2),
        'shifted_gt_1sd': moved,
    })
print(json.dumps(rows, indent=2))
\" > '$OUT/core_v2_audit.json' 2> '$OUT/core_v2_audit.err'

  echo 'FINISHED: see core_v2_audit.json and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: cat $OUT/stage.txt; tail -n 2 $OUT/CORE_V2-seed*.log"
