#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
INIT_V2="$R/h31-core-v2-fast-10h-20261226T233019Z-3041428/CV2_G0b_s3/fit_CORE_V2_h31_seed3.json"
STAGE1_SECONDS="${STAGE1_SECONDS:-7200}"
STAGE2_SECONDS="${STAGE2_SECONDS:-7200}"
POP="${POP:-48}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h30-core-v3-$TS-$$"

echo "H3.0/H3.1 2-GPU Vectorized (jax.vmap) Warm-Started CORE_V3 Run; output: $OUT"
echo "Warm-start: CV2_G0b_s3 ($INIT_V2; 272/298 params copied, 26 new AIY params at prior center)"
echo "Stage 1 (${STAGE1_SECONDS}s/GPU): CV3_G0_s1 (sigma0=0.30, seed 1) & CV3_G1_s2 (sigma0=0.45, seed 2)"
echo "Stage 2 (${STAGE2_SECONDS}s/GPU): CV3_G0b_s3 (sigma0=0.15, seed 3) & CV3_G1b_s4 (sigma0=0.18, seed 4)"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/CV3_G0_s1" "$OUT/CV3_G1_s2" "$OUT/CV3_G0b_s3" "$OUT/CV3_G1b_s4"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$INIT_V2" ] || { echo "MISSING INIT_V2: $INIT_V2"; exit 1; }
  [ -f "$REPO/experiments/h31_core_v3_targets.json" ] || { echo "MISSING targets v3"; exit 1; }
  echo "preflight ok: CV2_G0b_s3 + h31_core_v3_targets.json verified"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: 2-GPU jax.vmap CORE_V3 warm-started from CV2_G0b_s3' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/fit_core_v3_gpu.py \
      --init-v2 '$INIT_V2' --popsize '$POP' --sigma0 0.30 \
      --train-seconds '$STAGE1_SECONDS' --seed 1 --out '$OUT/CV3_G0_s1' \
      > '$OUT/CV3_G0_s1.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/fit_core_v3_gpu.py \
      --init-v2 '$INIT_V2' --popsize '$POP' --sigma0 0.45 \
      --train-seconds '$STAGE1_SECONDS' --seed 2 --out '$OUT/CV3_G1_s2' \
      > '$OUT/CV3_G1_s2.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 2: 2-GPU polish (CV3_G0b_s3, CV3_G1b_s4)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/fit_core_v3_gpu.py \
      --init-v3 '$OUT/CV3_G0_s1/fit_CORE_V3_h31_seed1.json' --popsize '$POP' --sigma0 0.15 \
      --train-seconds '$STAGE2_SECONDS' --seed 3 --out '$OUT/CV3_G0b_s3' \
      > '$OUT/CV3_G0b_s3.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/fit_core_v3_gpu.py \
      --init-v3 '$OUT/CV3_G1_s2/fit_CORE_V3_h31_seed2.json' --popsize '$POP' --sigma0 0.18 \
      --train-seconds '$STAGE2_SECONDS' --seed 4 --out '$OUT/CV3_G1b_s4' \
      > '$OUT/CV3_G1b_s4.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 3: H3.1 post-run audit' > '$OUT/stage.txt'
  '$PY' -c \"
import glob, json
rows = []
for f in sorted(glob.glob('$OUT/CV3_*/fit_CORE_V3_h31_seed*.json')):
    d = json.load(open(f))
    if not d['candidates']:
        continue
    c0 = d['candidates'][0]
    r = c0['response']
    z, names = c0['z'], d['names']
    moved = [(n, round(zi, 3)) for zi, n in zip(z, names) if abs(zi) > 1.0]
    moved.sort(key=lambda x: abs(x[1]), reverse=True)
    n_pass = sum(1 for c in d['candidates'] if c['response'] and c['response'].get('all_classes_ok') == 1)
    rows.append({
        'file': f, 'generations_done': d['generations_done'], 'restarts_done': d['restarts_done'],
        'elapsed_s': d['elapsed_s'], 'n_passed_of_200': n_pass, 'dim': len(names), 'n_gt_1sd': len(moved),
        'best_loss': round(c0['loss'], 3), 'chi2': round(r['chi2'], 3), 'chi2_limit': r['chi2_limit'],
        'all_classes_ok': r['all_classes_ok'],
        'per_class_chi2': {k: round(r[k], 3) for k in ('VA5__chi2','VB6__chi2','VD5__chi2','AVA__chi2','RMD__chi2','ASER__chi2','ASEL__chi2','AVB__chi2','RIM__chi2','AIY__chi2')},
        'heldout': {
            'VD05_rmse_pA': round(r['VD5__vd05_heldout_rmse_pA'], 2),
            'AVAL_rmse_mV': round(r['AVA__heldout_rmse_mV'], 2),
            'RIML_rmse_mV': round(r['RIM__heldout_rmse_mV'], 2),
            'AIYL_rmse_mV': round(r['AIY__heldout_rmse_mV'], 2),
        },
        'hub_rests_mV': {k: round(r[k], 2) for k in ('ASER__rest','ASEL__rest','AVB__rest','RIM__rest','AIY__rest')},
        'top_moved_gt_1sd': moved[:15],
    })
print(json.dumps(rows, indent=2))
\" > '$OUT/core_v3_audit.json' 2> '$OUT/core_v3_audit.err'
  echo 'FINISHED: see core_v3_audit.json and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 < /dev/null &
echo "Launched PID $! -> $OUT"
