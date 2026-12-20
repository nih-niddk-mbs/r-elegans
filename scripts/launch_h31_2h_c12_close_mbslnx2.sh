#!/bin/sh
# 2-hour 2-GPU Closing Sprint: C12-chemo-polish (7/9) -> strict 9/9 CHE-02 + MOV-03 2D Chemotaxis (NO auto-movies):
#
#   Both GPUs warm-start directly from promoted C12-chemo-polish (chemotaxis_2d_seed212.json):
#     repro_diff = 3.2e-5 (PASS), dt_pos = 0.1257 mm (PASS), LEFT = +0.5001 mm (PASS),
#     RIGHT = -0.3610 mm (0.089 mm shy of -0.450), lat_sep = +0.8611 mm (0.039 mm shy of 0.900).
#
#   GPU 0 (2h, seed 221): C13-chemo-s003 — ALL 68/68 free (0 fixed), ultra-fine sigma0=0.03, --steer-priority.
#   GPU 1 (2h, seed 222): C14-chemo-s006 — ALL 68/68 free (0 fixed), wider sigma0=0.06, --steer-priority.
#   Validates BOTH C13 & C14 to chemotaxis_validation.json.
#
# All 194 H3.1 CORE single-cell params, Bridge v3, 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
# bias_pA = 0.0, 0 pA injected everywhere, and SI Lighthill agar mechanics remain 100% frozen.
#
# Usage:
#   sh scripts/launch_h31_2h_c12_close_mbslnx2.sh --dry-run
#   sh scripts/launch_h31_2h_c12_close_mbslnx2.sh

set -eu
DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then DRY_RUN=1; fi

REPO="${REPO:-$(pwd)}"
PY="${PY:-/home/carsonc/miniconda3/envs/r-elegans/bin/python}"
RESULTS="${RESULTS:-/home/carsonc/r-elegans-results}"
CORE1="${CORE1:-$RESULTS/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json}"
C12_CHEMO="${C12_CHEMO:-$RESULTS/h31-6h-strict-polish-20261220T155150Z-2357803/C12-chemo-polish/chemotaxis_2d_seed212.json}"

OUT="${OUT:-$RESULTS/h31-2h-c12-close-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
T_RUN="${T_RUN:-7200}"
POP="${POP:-128}"
SEED_C13="${SEED_C13:-221}"
SEED_C14="${SEED_C14:-222}"

cd "$REPO"
echo "H3.1 2-hour 2-GPU C12->9/9 Chemotaxis Closing Sprint (no auto-movies); output: $OUT"
echo "GPU 0 (2h, sigma0=0.03): C13-chemo-s003 (68/68 free, seed $SEED_C13)"
echo "GPU 1 (2h, sigma0=0.06): C14-chemo-s006 (68/68 free, seed $SEED_C14)"

mkdir -p "$OUT"
{
  echo "git_head: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_status:"
  git status --short 2>/dev/null || true
} > "$OUT/preflight.log"

"$PY" - "$CORE1" "$C12_CHEMO" <<'EOF' >> "$OUT/preflight.log" 2>&1
import json, sys, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
devs = [d for d in jax.devices() if d.platform == "gpu"]
assert len(devs) >= 2, f"need 2 GPUs, saw {jax.devices()}"
assert jnp.zeros(1, dtype=jnp.float64).dtype == jnp.float64
c1, c12 = sys.argv[1:3]
assert len(json.load(open(c1))["candidates"]) >= 1
assert len(json.load(open(c12))["candidates"][0]["z"]) == 68
print("preflight ok: 2x A100 float64, both parents (CORE1, C12_CHEMO) verified")
EOF
cat "$OUT/preflight.log"

if [ "$DRY_RUN" = "1" ]; then
  echo "dry-run ok (nothing launched)"
  exit 0
fi

cat > "$OUT/run_all.sh" <<EOF
#!/bin/sh
set -eu
cd "$REPO"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_X64=1

# Non-gating unit test suite on CPU in parallel
(JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q tests/test_h31_worm.py tests/test_core_h31_bridge.py tests/test_slo2_ghk.py > "$OUT/unit_tests.log" 2>&1 || true) &
PID_TEST=\$!

echo "stage 1: 2h 2-GPU C12->9/9 sprint (C13 sigma0=0.03, C14 sigma0=0.06)" > "$OUT/stage.txt"

(
  set -eu
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_chemotaxis_2d.py \
    --init-from "$C12_CHEMO" --init-mode exact \
    --ria-compartments --awc-steering --steer-priority \
    --plume-mode awc_benzaldehyde --src-x-mm 2.6 --src-y-mm 1.6 --peak-um 4.0 --width-mm 1.8 --chemo-tonic-min 0.50 \
    --popsize "$POP" --sigma0 0.03 --train-seconds "$T_RUN" --seed "$SEED_C13" \
    --out "$OUT/C13-chemo-s003" > "$OUT/C13-chemo-s003.log" 2>&1
) &
PID_G0=\$!

(
  set -eu
  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_chemotaxis_2d.py \
    --init-from "$C12_CHEMO" --init-mode exact \
    --ria-compartments --awc-steering --steer-priority \
    --plume-mode awc_benzaldehyde --src-x-mm 2.6 --src-y-mm 1.6 --peak-um 4.0 --width-mm 1.8 --chemo-tonic-min 0.50 \
    --popsize "$POP" --sigma0 0.06 --train-seconds "$T_RUN" --seed "$SEED_C14" \
    --out "$OUT/C14-chemo-s006" > "$OUT/C14-chemo-s006.log" 2>&1
) &
PID_G1=\$!

wait \$PID_G0 \$PID_G1

echo "stage 2: validating C13 and C14" > "$OUT/stage.txt"
CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/validate_h31_chemotaxis_2d.py \
  "$OUT/C13-chemo-s003/chemotaxis_2d_seed${SEED_C13}.json" \
  "$OUT/C14-chemo-s006/chemotaxis_2d_seed${SEED_C14}.json" \
  > "$OUT/chemotaxis_validation.json" 2> "$OUT/chemotaxis_validation.err"

wait \$PID_TEST
echo "FINISHED: see chemotaxis_validation.json and *.log" > "$OUT/stage.txt"
EOF
chmod +x "$OUT/run_all.sh"

nohup sh "$OUT/run_all.sh" > "$OUT/run_all.log" 2>&1 < /dev/null &
echo "Launched PID $! -> $OUT"
echo "Monitor: tail -f $OUT/C13-chemo-s003.log $OUT/C14-chemo-s006.log"
