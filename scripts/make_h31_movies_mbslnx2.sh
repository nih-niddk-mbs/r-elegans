#!/bin/sh
# Generate H3.1 movies (MP4 + GIF) and high-res summary figures for S2-polish-2h (pure 0 pA
# chemosensory +0.384 BL/s) and G0A-cmd-agar (command-gated +0.440 BL/s) on mbslnx2.
#
# Usage:
#   sh scripts/make_h31_movies_mbslnx2.sh

set -eu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_X64=1
unset R_ELEGANS_DATA_DIR || true

PY=${PY:-/home/carsonc/miniconda3/envs/r-elegans/bin/python}
CHEMO_FIT=${CHEMO_FIT:-/home/carsonc/r-elegans-results/h31-chemo12-4h-20261217T132812Z-1888393/S2-polish-2h/boyle_sensory_agar_seed103.json}
CMD_FIT=${CMD_FIT:-/home/carsonc/r-elegans-results/h31-boyle-8h-20261217T023333Z-1818177/G0A-cmd-agar/boyle_command_agar_seed91.json}
OUT=${OUT:-/home/carsonc/r-elegans-results/h31-movies-$(date -u +%Y%m%dT%H%M%SZ)}

echo "Rendering H3.1 movies & figures -> $OUT"
CUDA_VISIBLE_DEVICES=0 "$PY" -u scripts/render_h31_movies.py \
  --chemo-fit "$CHEMO_FIT" \
  --cmd-fit "$CMD_FIT" \
  --out-dir "$OUT" \
  --duration-s 24.0 \
  --fps 20 \
  --speed 1.0 \
  --dpi 100

echo ""
echo "=== Generated files in $OUT ==="
ls -lh "$OUT"
echo ""
echo "Copy to your Mac with:"
echo "  scp -r carsonc@mbslnx2.niddk.nih.gov:$OUT ~/Downloads/"
