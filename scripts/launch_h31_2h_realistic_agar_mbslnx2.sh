#!/bin/sh
# 2-hour 2-GPU Biologically Realistic 0.65 Hz Full-Body S-Wave SI Agar Crawling Polish (Pure 0 pA Chemosensory H1.2)
#
# Warm-starts from promoted S2-polish-2h (+0.384 BL/s, 1.41 Hz, 0.0092 rad NaCl stop, 0.0033 rad sensory-blocked)
# and dials the gait into true biological C. elegans agar crawling (Berri 2009 / Fang-Yen 2010 / Boyle 2012):
#   - Frequency: 0.45-0.95 Hz (target 0.65 Hz, Parseval band [0.35, 1.15] Hz)
#   - Uniform full-body S-wave: head/mid/tail >= 0.35 rad (targets 0.50 / 0.68 / 0.48 rad)
#   - Speed: target +0.26 BL/s (pass >= +0.15 BL/s)
#   - Strict 12/12 pure 0 pA chemosensory H1.2 (including rest0_0p5_to_2s < 0.02 rad)
#
# 2x NVIDIA A100 80GB (TRAIN_SECONDS=7200 = 2h -> untruncated 24 s 12/12 validation -> automatic GIF/PNG movies):
#   GPU 0 (R1-smooth,      seed 111): gentle b_bend_tau_s=0.18 s polish from S2-polish-2h (sigma0=0.28)
#   GPU 1 (R2-head_active, seed 112): b_bend_tau_s=0.22 s + re-awakened SMD/RMD head NMJs (sigma0=0.32)
#
# Usage:
#   sh scripts/launch_h31_2h_realistic_agar_mbslnx2.sh --dry-run
#   sh scripts/launch_h31_2h_realistic_agar_mbslnx2.sh

set -eu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export MKL_NUM_THREADS=16
unset R_ELEGANS_DATA_DIR || true

PY=${PY:-/home/carsonc/miniconda3/envs/r-elegans/bin/python}
REPO=${REPO:-$(pwd)}
S2_FIT=${S2_FIT:-/home/carsonc/r-elegans-results/h31-chemo12-4h-20261217T132812Z-1888393/S2-polish-2h/boyle_sensory_agar_seed103.json}
CORE_FIT=${CORE_FIT:-/home/carsonc/r-elegans-results/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json}
OUT=${OUT:-/home/carsonc/r-elegans-results/h31-bio-agar-2h-$(date -u +%Y%m%dT%H%M%SZ)-$$}
POP=${POP:-128}
TRAIN_SECONDS=${TRAIN_SECONDS:-7200}
SEED_R1=${SEED_R1:-111}
SEED_R2=${SEED_R2:-112}
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1

echo "H3.1 2-hour 2-GPU Biologically Realistic 0.65 Hz Agar Crawling run; output: $OUT"
echo "Promoted S2-polish-2h parent: $S2_FIT"
echo "Frozen H3.1 CORE parent:      $CORE_FIT"
echo "GPU 0 (R1-smooth):      b_bend_tau_s=0.18s polish from S2, 63 free (0 fixed), sigma0=0.28, seed ${SEED_R1}"
echo "GPU 1 (R2-head_active): b_bend_tau_s=0.22s + active SMD/RMD head, 63 free (0 fixed), sigma0=0.32, seed ${SEED_R2}"
echo "Targets: 0.45-0.95 Hz (0.65 Hz), head/mid/tail >= 0.35 rad, fwd >= +0.15 BL/s, strict 12/12 pure 0 pA H1.2"
echo "Budget: TRAIN_SECONDS=${TRAIN_SECONDS} (2h, POP=$POP, 18s+10s) -> 24s validation -> automatic movies"

"$PY" -c "
import json, sys, jax
sys.path.insert(0, 'scripts')
from r_elegans.body.h31_worm import circuit_priors
from train_h31_realistic_agar import apply_realistic_agar_init
jax.config.update('jax_enable_x64', True)
devs = [d for d in jax.devices() if d.platform == 'gpu']
assert len(devs) >= 2, f'need 2 GPUs, found {devs}'
ds = json.load(open('$S2_FIT'))
assert ds['control_mode'] == 'sensory' and ds['proprio_mode'] == 'boyle2012'
assert len(ds['candidates'][0]['z']) == 63
dc = json.load(open('$CORE_FIT'))
assert dc['cls'] == 'CORE'
pri = circuit_priors()
for md in ('smooth', 'head_active'):
    z = apply_realistic_agar_init(ds['candidates'][0]['z'], pri, mode=md)
    assert len(z) == 63
print('preflight ok: 2x A100 float64, S2-polish-2h + CORE-seed1 verified, bio_agar 0.65 Hz [0.35, 1.15] Hz, 63 free (0 fixed)')
"

[ "$DRY" = 1 ] && { echo "dry-run ok (nothing launched)"; exit 0; }

mkdir -p "$OUT"
{
  echo "git_head: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_status:"
  git status --short 2>/dev/null || true
  echo "preflight ok: 2x A100 float64, S2-polish-2h + CORE-seed1 verified, bio_agar 0.65 Hz [0.35, 1.15] Hz, 63 free (0 fixed)"
} > "$OUT/preflight.log"

cat > "$OUT/driver.sh" <<EOF
#!/bin/sh
set -eu
cd "$REPO"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export MKL_NUM_THREADS=16
unset R_ELEGANS_DATA_DIR || true

echo "stage 0: unit tests (non-gating)" > "$OUT/stage.txt"
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" "$PY" -m pytest tests/test_h31_worm.py tests/test_core_h31_bridge.py tests/test_slo2_ghk.py -q -p no:cacheprovider > "$OUT/unit_tests.log" 2>&1 || true

echo "stage 1: 2-GPU 2h realistic 0.65 Hz agar crawling (R1-smooth on GPU 0 || R2-head_active on GPU 1)" > "$OUT/stage.txt"

CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_realistic_agar.py \
  --init-from "$S2_FIT" \
  --core-fit "$CORE_FIT" \
  --init-mode smooth \
  --chemo-tonic-min 0.50 \
  --popsize $POP \
  --n-steps-a 4500 \
  --n-steps-b 2500 \
  --train-seconds $TRAIN_SECONDS \
  --sigma0 0.28 \
  --seed $SEED_R1 \
  --out "$OUT/R1-smooth" > "$OUT/R1-smooth.log" 2>&1 &
P0=\$!

CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_realistic_agar.py \
  --init-from "$S2_FIT" \
  --core-fit "$CORE_FIT" \
  --init-mode head_active \
  --chemo-tonic-min 0.50 \
  --popsize $POP \
  --n-steps-a 4500 \
  --n-steps-b 2500 \
  --train-seconds $TRAIN_SECONDS \
  --sigma0 0.32 \
  --seed $SEED_R2 \
  --out "$OUT/R2-head_active" > "$OUT/R2-head_active.log" 2>&1 &
P1=\$!

wait \$P0 \$P1

echo "stage 2: untruncated 24 s 12/12 biological-agar H1.2 validation" > "$OUT/stage.txt"
R1_JSON="$OUT/R1-smooth/bio_agar_smooth_seed${SEED_R1}.json"
R2_JSON="$OUT/R2-head_active/bio_agar_head_active_seed${SEED_R2}.json"
CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/validate_h31_realistic_agar.py \
  "\$R1_JSON" "\$R2_JSON" \
  > "$OUT/bio_agar_validation.json" 2> "$OUT/bio_agar_validation.err"

echo "stage 3: rendering 1:1 movies & overview PNGs for best realistic-agar checkpoint" > "$OUT/stage.txt"
BEST_JSON=\$("$PY" -c "
import json
rows = json.load(open('$OUT/bio_agar_validation.json'))
rows.sort(key=lambda r: (not r['bio_agar_h12_gate']['passed_all'], -sum(r['bio_agar_h12_gate']['checks'].values()), r['stored_loss']))
print(rows[0]['file'])
")
CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/render_h31_movies.py \
  --chemo-fit "\$BEST_JSON" \
  --out-dir "$OUT/movies" \
  --duration-s 24.0 --fps 20 --speed 1.0 --dpi 100 \
  > "$OUT/movies.log" 2>&1 || true

echo "FINISHED: see bio_agar_validation.json, movies/ and *.log" > "$OUT/stage.txt"
EOF

chmod +x "$OUT/driver.sh"
nohup setsid sh "$OUT/driver.sh" </dev/null >/dev/null 2>&1 &
echo "launched pid $! -> $OUT"
echo "monitor: tail -f $OUT/R1-smooth.log $OUT/R2-head_active.log"
