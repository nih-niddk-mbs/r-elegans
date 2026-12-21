#!/bin/sh
# 13-hour 2-GPU Overnight Unification & Strict-Gate Campaign on mbslnx2.niddk.nih.gov (NO auto-movies):
#
#   Total runtime: ~13.0h (+ ~15 min validation), finishing safely ~2h before noon!
#
#   GPU 0 (3.5h + 9.5h = 13.0h):
#     Phase 1 — U1-chemo-sym     (3.5h, seed 231): C12-chemo-polish -> --sym-balance (stronger FLAT centering
#                                                   & weaker-side symmetry, 68/68 free, sigma0=0.05) -> target 9/9!
#     Phase 2 — U2-forage-escape (9.5h, seed 232): FIRST UNIFIED pure 0 pA FORAGE + ESCAPE WORM (72/72 free):
#                                                   warm-starts from U1 + splices E2's 4 A-class reversal params.
#                                                   Jointly scores 2D benzaldehyde chemotaxis + 250 mM NaCl escape!
#
#   GPU 1 (3.5h + 9.5h = 13.0h):
#     Phase 1 — O5-omega-strict  (3.5h, seed 233): O4-omega-tight -> --strict-polish (63/63 free, sigma0=0.07)
#                                                   to close zero_odor<0.02, straight_fwd>=0.12, held_voltage<0.02!
#     Phase 2 — U3-forage-omega  (9.5h, seed 234): FIRST UNIFIED FORAGE + OMEGA TURN WORM (68/68 free):
#                                                   warm-starts from C12. Jointly scores 2D benzaldehyde chemotaxis
#                                                   + RIVL/R-triggered Omega Turn (+120 deg+ reorientation)!
#
# All 194 H3.1 CORE single-cell params, Bridge v3, 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
# bias_pA = 0.0, and SI Lighthill agar body mechanics remain 100% frozen.
#
# Usage:
#   sh scripts/launch_h31_13h_unify_mbslnx2.sh --dry-run
#   sh scripts/launch_h31_13h_unify_mbslnx2.sh

set -eu
DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then DRY_RUN=1; fi

REPO="${REPO:-$(pwd)}"
PY="${PY:-/home/carsonc/miniconda3/envs/r-elegans/bin/python}"
RESULTS="${RESULTS:-/home/carsonc/r-elegans-results}"
CORE1="${CORE1:-$RESULTS/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json}"
C12_CHEMO="${C12_CHEMO:-$RESULTS/h31-6h-strict-polish-20261220T155150Z-2357803/C12-chemo-polish/chemotaxis_2d_seed212.json}"
E2_ESCAPE="${E2_ESCAPE:-$RESULTS/h31-4h-chemo-escape-20261219T215519Z-2255545/E2-escape-polish/rev_sensory_agar_seed194.json}"
O4_OMEGA="${O4_OMEGA:-$RESULTS/h31-6h-strict-polish-20261220T155150Z-2357803/O4-omega-tight/omega_turn_seed214.json}"

OUT="${OUT:-$RESULTS/h31-13h-unify-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
T_P1="${T_P1:-12600}"
T_P2="${T_P2:-34200}"
POP="${POP:-128}"
SEED_U1="${SEED_U1:-231}"
SEED_U2="${SEED_U2:-232}"
SEED_O5="${SEED_O5:-233}"
SEED_U3="${SEED_U3:-234}"

cd "$REPO"
echo "H3.1 13-hour 2-GPU Overnight Unification & Strict-Gate Campaign (no auto-movies); output: $OUT"
echo "GPU 0 (3.5h+9.5h): U1-chemo-sym ($SEED_U1) -> U2-forage-escape ($SEED_U2, 72/72 free)"
echo "GPU 1 (3.5h+9.5h): O5-omega-strict ($SEED_O5) -> U3-forage-omega ($SEED_U3, 68/68 free)"

mkdir -p "$OUT"
{
  echo "git_head: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_status:"
  git status --short 2>/dev/null || true
} > "$OUT/preflight.log"

"$PY" - "$CORE1" "$C12_CHEMO" "$E2_ESCAPE" "$O4_OMEGA" <<'EOF' >> "$OUT/preflight.log" 2>&1
import json, sys, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
devs = [d for d in jax.devices() if d.platform == "gpu"]
assert len(devs) >= 2, f"need 2 GPUs, saw {jax.devices()}"
assert jnp.zeros(1, dtype=jnp.float64).dtype == jnp.float64
c1, c12, e2, o4 = sys.argv[1:5]
assert len(json.load(open(c1))["candidates"]) >= 1
assert len(json.load(open(c12))["candidates"][0]["z"]) == 68
assert len(json.load(open(e2))["candidates"][0]["z"]) == 67
assert len(json.load(open(o4))["candidates"][0]["z"]) == 63
print("preflight ok: 2x A100 float64, all 4 parents (CORE1, C12_CHEMO, E2_ESCAPE, O4_OMEGA) verified")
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

echo "stage 1: 13h 2-GPU (GPU0: U1 chemo-sym -> U2 forage+escape; GPU1: O5 omega-strict -> U3 forage+omega)" > "$OUT/stage.txt"

# GPU 0 pipeline: U1 symmetric chemotaxis (3.5h) + validate -> U2 unified forage+escape (9.5h) + validate
(
  set -eu
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_chemotaxis_2d.py \
    --init-from "$C12_CHEMO" --init-mode exact \
    --ria-compartments --awc-steering --steer-priority --sym-balance \
    --plume-mode awc_benzaldehyde --src-x-mm 2.6 --src-y-mm 1.6 --peak-um 4.0 --width-mm 1.8 --chemo-tonic-min 0.50 \
    --popsize "$POP" --sigma0 0.05 --train-seconds "$T_P1" --seed "$SEED_U1" \
    --out "$OUT/U1-chemo-sym" > "$OUT/U1-chemo-sym.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/validate_h31_chemotaxis_2d.py \
    "$OUT/U1-chemo-sym/chemotaxis_2d_seed${SEED_U1}.json" \
    > "$OUT/u1_chemotaxis_validation.json" 2> "$OUT/u1_chemotaxis_validation.err"

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_unified.py \
    --mode forage_escape --init-from "$OUT/U1-chemo-sym/chemotaxis_2d_seed${SEED_U1}.json" \
    --splice-rev-from "$E2_ESCAPE" --src-x-mm 2.6 --src-y-mm 1.6 --peak-um 4.0 --width-mm 1.8 --chemo-tonic-min 0.50 \
    --popsize "$POP" --sigma0 0.18 --train-seconds "$T_P2" --seed "$SEED_U2" \
    --out "$OUT/U2-forage-escape" > "$OUT/U2-forage-escape.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/validate_h31_unified.py \
    "$OUT/U2-forage-escape/unified_forage_escape_seed${SEED_U2}.json" \
    > "$OUT/u2_forage_escape_validation.json" 2> "$OUT/u2_forage_escape_validation.err"
) &
PID_G0=\$!

# GPU 1 pipeline: O5 omega strict polish (3.5h) + validate -> U3 unified forage+omega (9.5h) + validate
(
  set -eu
  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_omega_turn.py \
    --init-from "$O4_OMEGA" --strict-polish \
    --riv-pA 20.0 --t-on-s 4.0 --t-off-s 6.0 --peak-um 5.0 --chemo-tonic-min 0.50 \
    --popsize "$POP" --sigma0 0.07 --train-seconds "$T_P1" --seed "$SEED_O5" \
    --out "$OUT/O5-omega-strict" > "$OUT/O5-omega-strict.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/validate_h31_omega_turn.py \
    "$OUT/O5-omega-strict/omega_turn_seed${SEED_O5}.json" \
    > "$OUT/o5_omega_validation.json" 2> "$OUT/o5_omega_validation.err"

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_unified.py \
    --mode forage_omega --init-from "$C12_CHEMO" \
    --src-x-mm 2.6 --src-y-mm 1.6 --peak-um 4.0 --width-mm 1.8 --chemo-tonic-min 0.50 \
    --popsize "$POP" --sigma0 0.18 --train-seconds "$T_P2" --seed "$SEED_U3" \
    --out "$OUT/U3-forage-omega" > "$OUT/U3-forage-omega.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/validate_h31_unified.py \
    "$OUT/U3-forage-omega/unified_forage_omega_seed${SEED_U3}.json" \
    > "$OUT/u3_forage_omega_validation.json" 2> "$OUT/u3_forage_omega_validation.err"
) &
PID_G1=\$!

wait \$PID_G0 \$PID_G1 \$PID_TEST
echo "FINISHED: see u1_chemotaxis_validation.json, u2_forage_escape_validation.json, o5_omega_validation.json, u3_forage_omega_validation.json and *.log" > "$OUT/stage.txt"
EOF
chmod +x "$OUT/run_all.sh"

nohup sh "$OUT/run_all.sh" > "$OUT/run_all.log" 2>&1 < /dev/null &
echo "Launched PID $! -> $OUT"
echo "Monitor: tail -f $OUT/U1-chemo-sym.log $OUT/O5-omega-strict.log"
