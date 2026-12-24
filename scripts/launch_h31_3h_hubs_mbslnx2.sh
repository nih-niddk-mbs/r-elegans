#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
GENS="${GENS:-80}"
POP="${POP:-64}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h31-hubs-3h-$TS-$$"

echo "H3.0/H3.1 3-hour 2-GPU Switching-Hub Electrophysiology Grounding Run; output: $OUT"
echo "Classes: ASEL (Shindou 2019), ASER (Shindou 2019 + Goodman 1998), AVB (Meng 2024), RIM (-20 mV)"
echo "Schedule: 4 classes x 2 seeds = 8 fits (68 free params/class, 0 fixed), GENS=$GENS POP=$POP"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$REPO/experiments/h31_hub_targets_v1.json" ] || { echo "MISSING targets"; exit 1; }
  echo "preflight ok: h31_hub_targets_v1.json verified"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: ASEL + ASER (2 seeds each)' > '$OUT/stage.txt'
  for CLS_S in 'ASEL:1:0' 'ASEL:2:1' 'ASER:1:0' 'ASER:2:1'; do
    CLS=\$(echo \$CLS_S | cut -d: -f1)
    SEED=\$(echo \$CLS_S | cut -d: -f2)
    GPU=\$(echo \$CLS_S | cut -d: -f3)
    CUDA_VISIBLE_DEVICES=\$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
      '$PY' -u scripts/fit_h31_hubs.py \
        --cls \$CLS --seed \$SEED --popsize '$POP' --generations '$GENS' \
        --out-json '$OUT/fit_'\${CLS}'_seed'\${SEED}'.json' \
        > '$OUT/'\${CLS}'_seed'\${SEED}'.log' 2>&1 &
    if [ \$GPU -eq 1 ]; then wait; fi
  done

  echo 'stage 2: AVB + RIM (2 seeds each)' > '$OUT/stage.txt'
  for CLS_S in 'AVB:1:0' 'AVB:2:1' 'RIM:1:0' 'RIM:2:1'; do
    CLS=\$(echo \$CLS_S | cut -d: -f1)
    SEED=\$(echo \$CLS_S | cut -d: -f2)
    GPU=\$(echo \$CLS_S | cut -d: -f3)
    CUDA_VISIBLE_DEVICES=\$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
      '$PY' -u scripts/fit_h31_hubs.py \
        --cls \$CLS --seed \$SEED --popsize '$POP' --generations '$GENS' \
        --out-json '$OUT/fit_'\${CLS}'_seed'\${SEED}'.json' \
        > '$OUT/'\${CLS}'_seed'\${SEED}'.log' 2>&1 &
    if [ \$GPU -eq 1 ]; then wait; fi
  done

  echo 'stage 3: summary' > '$OUT/stage.txt'
  '$PY' -c \"
import glob, json
rows = []
for f in sorted(glob.glob('$OUT/fit_*.json')):
    d = json.load(open(f))
    rows.append({
        'cls': d['cls'], 'seed': d['seed'], 'chi2': round(d['best_chi2'], 4),
        'rest_mV': round(d['best_rest_mV'], 2), 'rin_GOhm': round(d['best_rin_GOhm'], 2),
        'n_gt_1sd': d['n_shifted_gt_1sd'], 'dim': d['dim'],
    })
print(json.dumps(rows, indent=2))
\" > '$OUT/hubs_summary.json' 2> '$OUT/hubs_summary.err'

  echo 'FINISHED: see hubs_summary.json and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: cat $OUT/stage.txt; tail -qn 2 $OUT/*_seed*.log"
