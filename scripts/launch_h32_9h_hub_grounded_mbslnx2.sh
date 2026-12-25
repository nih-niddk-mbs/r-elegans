#!/bin/sh
set -eu

REPO="/home/carsonc/github/r-elegans"
PY="/home/carsonc/miniconda3/envs/r-elegans/bin/python"
R="/home/carsonc/r-elegans-results"
CORE="$R/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json"
INIT_J1="$R/h32-8h-core-joint-20261224T150715Z-2811803/J1-core-gentle/core_gentle_seed1101.json"
HUB_GENS="${HUB_GENS:-80}"
HUB_POP="${HUB_POP:-64}"
STAGE2_SECONDS="${STAGE2_SECONDS:-14400}"
STAGE3_SECONDS="${STAGE3_SECONDS:-14400}"
POP="${POP:-128}"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$R/h32-9h-hub-grounded-$TS-$$"

echo "H3.0->H3.2 9-hour 2-GPU Hub-Grounded Joint Core Worm Pipeline; output: $OUT"
echo "CORE parent: $CORE | Warm-start: J1-core-gentle (7/7 strict PASS, liq wq=+0.787)"
echo "Stage 1 (~15m): Re-fit ASEL, ASER, AVB, RIM (2 seeds each) with CORE shared kinetics fixed (26 free/class)"
echo "Stage 2 (4h/GPU): G1-hub-gentle (sigma0=0.18, seq_w=8, liq_w=40, ta_w=5) & G2-hub-push (sigma0=0.25, seq_w=12, liq_w=60, ta_w=10)"
echo "Stage 3 (4h/GPU): G1b-hub-polish (sigma0=0.10) & G2b-hub-polish (sigma0=0.12) + full validation & voltage diagnostics"

if [ "${1:-}" = "--dry-run" ]; then
  echo "DRY RUN OK — no directories created, no jobs launched."
  exit 0
fi

mkdir -p "$OUT/hubs" "$OUT/G1-hub-gentle" "$OUT/G2-hub-push" "$OUT/G1b-hub-polish" "$OUT/G2b-hub-polish"
cd "$REPO"
{
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_status:"
  git status --short
  [ -f "$CORE" ] || { echo "MISSING CORE: $CORE"; exit 1; }
  [ -f "$INIT_J1" ] || { echo "MISSING INIT_J1: $INIT_J1"; exit 1; }
  echo "preflight ok: CORE-seed1 + J1-core-gentle verified, 9h hub-grounded pipeline"
} > "$OUT/preflight.log" 2>&1

nohup sh -c "
  set -eu
  echo 'stage 1: shared-kinetics hub grounding (ASEL, ASER, AVB, RIM x 2 seeds)' > '$OUT/stage.txt'
  for CLS_S in 'ASEL:1:0' 'ASEL:2:1' 'ASER:1:0' 'ASER:2:1' 'AVB:1:0' 'AVB:2:1' 'RIM:1:0' 'RIM:2:1'; do
    CLS=\$(echo \$CLS_S | cut -d: -f1)
    SEED=\$(echo \$CLS_S | cut -d: -f2)
    GPU=\$(echo \$CLS_S | cut -d: -f3)
    CUDA_VISIBLE_DEVICES=\$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
      '$PY' -u scripts/fit_h31_hubs.py \
        --cls \$CLS --core-fit '$CORE' --seed \$SEED --popsize '$HUB_POP' --generations '$HUB_GENS' \
        --out-json '$OUT/hubs/fit_'\${CLS}'_seed'\${SEED}'.json' \
        > '$OUT/hubs/'\${CLS}'_seed'\${SEED}'.log' 2>&1 &
    if [ \$GPU -eq 1 ]; then wait; fi
  done

  '$PY' -c \"
import glob, json
selected = {}
summary = []
for cls in ('ASEL', 'ASER', 'AVB', 'RIM'):
    cands = [json.load(open(f)) for f in sorted(glob.glob('$OUT/hubs/fit_' + cls + '_seed*.json'))]
    best = min(cands, key=lambda d: d['best_chi2'])
    selected[cls] = best['sample']
    summary.append({
        'cls': cls, 'seed': best['seed'], 'chi2': round(best['best_chi2'], 4),
        'rest_mV': round(best['best_rest_mV'], 2), 'rin_GOhm': round(best['best_rin_GOhm'], 2),
        'n_gt_1sd': best['n_shifted_gt_1sd'], 'dim': best['dim'],
        'n_fixed_core_kinetics': best['n_fixed_core_kinetics'],
        'shifted_gt_1sd': best['shifted_gt_1sd'],
    })
json.dump(selected, open('$OUT/hubs/hub_fits_selected.json', 'w'), indent=2)
json.dump(summary, open('$OUT/hubs_summary.json', 'w'), indent=2)
\" > '$OUT/hubs_select.log' 2>&1

  echo 'stage 2: 4h 2-GPU hub-grounded joint core worm (G1-hub-gentle, G2-hub-push)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --hub-fits-json '$OUT/hubs/hub_fits_selected.json' \
      --init-json '$INIT_J1' \
      --out-json '$OUT/G1-hub-gentle/hub_gentle_seed1201.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 1 \
      --seq-weight 8.0 --liquid-weight 40.0 \
      --stop-weight 30.0 --amp-weight 60.0 --ta-min-weight 5.0 \
      --seed 1201 --popsize '$POP' --train-seconds '$STAGE2_SECONDS' --sigma0 0.18 \
      > '$OUT/G1-hub-gentle.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --hub-fits-json '$OUT/hubs/hub_fits_selected.json' \
      --init-json '$INIT_J1' \
      --out-json '$OUT/G2-hub-push/hub_push_seed1202.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 1 \
      --seq-weight 12.0 --liquid-weight 60.0 \
      --stop-weight 30.0 --amp-weight 60.0 --ta-min-weight 10.0 \
      --seed 1202 --popsize '$POP' --train-seconds '$STAGE2_SECONDS' --sigma0 0.25 \
      > '$OUT/G2-hub-push.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 3: 4h 2-GPU polish (G1b-hub-polish, G2b-hub-polish)' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --hub-fits-json '$OUT/hubs/hub_fits_selected.json' \
      --init-json '$OUT/G1-hub-gentle/hub_gentle_seed1201.json' \
      --out-json '$OUT/G1b-hub-polish/hub_gentle_polish_seed1203.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 1 \
      --seq-weight 10.0 --liquid-weight 50.0 \
      --stop-weight 30.0 --amp-weight 60.0 --ta-min-weight 6.0 \
      --seed 1203 --popsize '$POP' --train-seconds '$STAGE3_SECONDS' --sigma0 0.10 \
      > '$OUT/G1b-hub-polish.log' 2>&1 &
  P0=\$!

  CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/train_h32_biounify.py \
      --core-fit '$CORE' --hub-fits-json '$OUT/hubs/hub_fits_selected.json' \
      --init-json '$OUT/G2-hub-push/hub_push_seed1202.json' \
      --out-json '$OUT/G2b-hub-polish/hub_push_polish_seed1204.json' \
      --enable-tyramine 1 --enable-pathway-rel 1 --bottleneck-loss 1 \
      --include-seq-loss 1 --preserve-7of7-barrier 1 --include-liquid-loss 1 \
      --seq-weight 14.0 --liquid-weight 60.0 \
      --stop-weight 30.0 --amp-weight 60.0 --ta-min-weight 10.0 \
      --seed 1204 --popsize '$POP' --train-seconds '$STAGE3_SECONDS' --sigma0 0.12 \
      > '$OUT/G2b-hub-polish.log' 2>&1 &
  P1=\$!
  wait \$P0 \$P1

  echo 'stage 4: untruncated H1.2 + liquid swim validation + voltage diagnostics' > '$OUT/stage.txt'
  CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
    '$PY' -u scripts/validate_h32_biounify.py \
      '$OUT/G1-hub-gentle/hub_gentle_seed1201.json' \
      '$OUT/G2-hub-push/hub_push_seed1202.json' \
      '$OUT/G1b-hub-polish/hub_gentle_polish_seed1203.json' \
      '$OUT/G2b-hub-polish/hub_push_polish_seed1204.json' \
      > '$OUT/h32_hub_grounded_validation.json' 2> '$OUT/h32_hub_grounded_validation.err'

  for PAIR in 'G1:$OUT/G1-hub-gentle/hub_gentle_seed1201.json' \
              'G2:$OUT/G2-hub-push/hub_push_seed1202.json' \
              'G1b:$OUT/G1b-hub-polish/hub_gentle_polish_seed1203.json' \
              'G2b:$OUT/G2b-hub-polish/hub_push_polish_seed1204.json'; do
    TAG=\$(echo \$PAIR | cut -d: -f1)
    CKPT=\$(echo \$PAIR | cut -d: -f2)
    CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=1 \
      '$PY' -u scripts/diagnose_h32_voltages.py --ckpt \"\$CKPT\" \
      > '$OUT/'\${TAG}'_voltages.txt' 2>&1 || true
  done

  echo 'FINISHED: see hubs_summary.json, h32_hub_grounded_validation.json, G*_voltages.txt and *.log' > '$OUT/stage.txt'
" > "$OUT/master.log" 2>&1 &

echo "Launched master PID $! in background."
echo "Monitor: cat $OUT/stage.txt; tail -qn 2 $OUT/hubs/*.log $OUT/G*.log 2>/dev/null"
