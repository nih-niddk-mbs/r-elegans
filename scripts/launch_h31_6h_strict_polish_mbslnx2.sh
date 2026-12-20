#!/bin/sh
# 6-hour 2-GPU Option-1 Strict-Gate Polish Campaign on mbslnx2.niddk.nih.gov (NO automatic movies):
#
#   GPU 0 (3h + 3h = 6h) — C10-chemo-tight -> strict 9/9 CHE-02 + MOV-03 2D Spatial Chemotaxis:
#     C11-chemo-smooth (3h, seed 211): Exact warm-start from C10-chemo-tight (repro_diff=0.157, dt_pos=0.312 mm),
#                                      ALL 68/68 free (0 fixed), sigma0=0.08, --steer-priority, updated smooth_penalty
#                                      (now penalizes release_slope_mV < 2.2 mV & nmj_gain_VD < 0.20 in addition to
#                                      muscle_slope < 0.14 & ria_gate_slope > 7.0!).
#     C12-chemo-polish (3h, seed 212): Exact warm-start from C11, ALL 68/68 free (0 fixed), sigma0=0.05.
#                                      Validates C11 & C12 to chemotaxis_validation.json.
#
#   GPU 1 (3h + 3h = 6h) — O2-omega-polish -> strict 10/10 MOV-04 Omega Turn (RIVL/R -> SMDVL/R):
#     O3-omega-strict  (3h, seed 213): Exact warm-start from O2-omega-polish (+131.6 deg vs 7.5 deg no-RIV,
#                                      repro_diff=0.0, 5/10 strict), ALL 63/63 free (0 fixed), sigma0=0.12,
#                                      --strict-polish (tighter zero_odor<0.02, straight_fwd>=0.12, peak_head>=1.0,
#                                      DB<=12 / VB<=8 NMJ ceiling to drop held_voltage 0.0445->0.02).
#     O4-omega-tight   (3h, seed 214): Exact warm-start from O3, ALL 63/63 free (0 fixed), sigma0=0.07.
#                                      Validates O3 & O4 to omega_validation.json.
#
# All 194 H3.1 CORE single-cell params, Bridge v3, 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
# bias_pA = 0.0, and SI Lighthill agar body mechanics remain 100% frozen.
#
# Usage:
#   sh scripts/launch_h31_6h_strict_polish_mbslnx2.sh --dry-run
#   sh scripts/launch_h31_6h_strict_polish_mbslnx2.sh

set -eu
DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then DRY_RUN=1; fi

REPO="${REPO:-$(pwd)}"
PY="${PY:-/home/carsonc/miniconda3/envs/r-elegans/bin/python}"
RESULTS="${RESULTS:-/home/carsonc/r-elegans-results}"
CORE1="${CORE1:-$RESULTS/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json}"
C10_CHEMO="${C10_CHEMO:-$RESULTS/h31-10h-polish-omega-20261220T023825Z-2276941/C10-chemo-tight/chemotaxis_2d_seed203.json}"
O2_OMEGA="${O2_OMEGA:-$RESULTS/h31-10h-polish-omega-20261220T023825Z-2276941/O2-omega-polish/omega_turn_seed206.json}"

OUT="${OUT:-$RESULTS/h31-6h-strict-polish-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
T_C11="${T_C11:-10800}"
T_C12="${T_C12:-10800}"
T_O3="${T_O3:-10800}"
T_O4="${T_O4:-10800}"
POP="${POP:-128}"
SEED_C11="${SEED_C11:-211}"
SEED_C12="${SEED_C12:-212}"
SEED_O3="${SEED_O3:-213}"
SEED_O4="${SEED_O4:-214}"

cd "$REPO"
echo "H3.1 6-hour 2-GPU Strict-Gate Polish Campaign (no auto-movies); output: $OUT"
echo "GPU 0 (3h+3h): C11-chemo-smooth ($SEED_C11) -> C12-chemo-polish ($SEED_C12)"
echo "GPU 1 (3h+3h): O3-omega-strict ($SEED_O3) -> O4-omega-tight ($SEED_O4)"

mkdir -p "$OUT"
{
  echo "git_head: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_status:"
  git status --short 2>/dev/null || true
} > "$OUT/preflight.log"

"$PY" - "$CORE1" "$C10_CHEMO" "$O2_OMEGA" <<'EOF' >> "$OUT/preflight.log" 2>&1
import json, sys, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
devs = [d for d in jax.devices() if d.platform == "gpu"]
assert len(devs) >= 2, f"need 2 GPUs, saw {jax.devices()}"
assert jnp.zeros(1, dtype=jnp.float64).dtype == jnp.float64
c1, c10, o2 = sys.argv[1:4]
assert len(json.load(open(c1))["candidates"]) >= 1
assert len(json.load(open(c10))["candidates"][0]["z"]) == 68
assert len(json.load(open(o2))["candidates"][0]["z"]) == 63
print("preflight ok: 2x A100 float64, all 3 parents (CORE1, C10_CHEMO, O2_OMEGA) verified")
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

echo "stage 1: 6h 2-GPU (GPU0: C11->C12 smooth chemotaxis polish; GPU1: O3->O4 strict omega polish)" > "$OUT/stage.txt"

# GPU 0 pipeline: C11 (68-D smooth, 3h) -> C12 (68-D tight, 3h) -> validate BOTH
(
  set -eu
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_chemotaxis_2d.py \
    --init-from "$C10_CHEMO" --init-mode exact \
    --ria-compartments --awc-steering --steer-priority \
    --plume-mode awc_benzaldehyde --src-x-mm 2.6 --src-y-mm 1.6 --peak-um 4.0 --width-mm 1.8 --chemo-tonic-min 0.50 \
    --popsize "$POP" --sigma0 0.08 --train-seconds "$T_C11" --seed "$SEED_C11" \
    --out "$OUT/C11-chemo-smooth" > "$OUT/C11-chemo-smooth.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_chemotaxis_2d.py \
    --init-from "$OUT/C11-chemo-smooth/chemotaxis_2d_seed${SEED_C11}.json" --init-mode exact \
    --ria-compartments --awc-steering --steer-priority \
    --plume-mode awc_benzaldehyde --src-x-mm 2.6 --src-y-mm 1.6 --peak-um 4.0 --width-mm 1.8 --chemo-tonic-min 0.50 \
    --popsize "$POP" --sigma0 0.05 --train-seconds "$T_C12" --seed "$SEED_C12" \
    --out "$OUT/C12-chemo-polish" > "$OUT/C12-chemo-polish.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/validate_h31_chemotaxis_2d.py \
    "$OUT/C11-chemo-smooth/chemotaxis_2d_seed${SEED_C11}.json" \
    "$OUT/C12-chemo-polish/chemotaxis_2d_seed${SEED_C12}.json" \
    > "$OUT/chemotaxis_validation.json" 2> "$OUT/chemotaxis_validation.err"
) &
PID_G0=\$!

# GPU 1 pipeline: O3 (63-D strict, 3h) -> O4 (63-D tight, 3h) -> validate BOTH
(
  set -eu
  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_omega_turn.py \
    --init-from "$O2_OMEGA" --strict-polish \
    --riv-pA 20.0 --t-on-s 4.0 --t-off-s 6.0 --peak-um 5.0 --chemo-tonic-min 0.50 \
    --popsize "$POP" --sigma0 0.12 --train-seconds "$T_O3" --seed "$SEED_O3" \
    --out "$OUT/O3-omega-strict" > "$OUT/O3-omega-strict.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_omega_turn.py \
    --init-from "$OUT/O3-omega-strict/omega_turn_seed${SEED_O3}.json" --strict-polish \
    --riv-pA 20.0 --t-on-s 4.0 --t-off-s 6.0 --peak-um 5.0 --chemo-tonic-min 0.50 \
    --popsize "$POP" --sigma0 0.07 --train-seconds "$T_O4" --seed "$SEED_O4" \
    --out "$OUT/O4-omega-tight" > "$OUT/O4-omega-tight.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/validate_h31_omega_turn.py \
    "$OUT/O3-omega-strict/omega_turn_seed${SEED_O3}.json" \
    "$OUT/O4-omega-tight/omega_turn_seed${SEED_O4}.json" \
    > "$OUT/omega_validation.json" 2> "$OUT/omega_validation.err"
) &
PID_G1=\$!

wait \$PID_G0 \$PID_G1 \$PID_TEST
echo "FINISHED: see chemotaxis_validation.json, omega_validation.json and *.log" > "$OUT/stage.txt"
EOF
chmod +x "$OUT/run_all.sh"

nohup sh "$OUT/run_all.sh" > "$OUT/run_all.log" 2>&1 < /dev/null &
echo "Launched PID $! -> $OUT"
echo "Monitor: tail -f $OUT/C11-chemo-smooth.log $OUT/O3-omega-strict.log"
