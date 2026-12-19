#!/bin/sh
# 8-hour 2-GPU Decoupled-Bidir + AWC OFF-Cell Chemotaxis + 12/12 Liquid Head Polish Campaign on mbslnx2.niddk.nih.gov
# (NO automatic movies per user instruction):
#
#   GPU 0 (3.0h + 5.0h = 8.0h) — MOV-01 + MOV-02 Unified Forward + Stop + Backward Reversal on ONE Brain:
#     B1-decoupled-s1     (3.0h, seed 171): Warm-starts from -0.247 BL/s U1-bidir-splice with --decouple-avb-gap
#                                           (AVB<->DB/VB gap independent of gap_global so U1's gap_global=0.055 and
#                                           -0.247 BL/s reversal stay 100% untouched at gen 0 while AVB<->B reaches 14-23x).
#                                           Freezes 53 rev/shared params; optimizes ONLY 14 orthogonal B-class fwd params.
#     B2-decoupled-polish (5.0h, seed 172): Exact warm-start from B1 with ALL 67/67 params FREE (0 fixed, sigma0=0.35)
#                                           to jointly polish forward, stop1, backward reversal, stop2, fwd2 & no-cue.
#
#   GPU 1 (5.5h + 2.5h = 8.0h):
#     C3-awc-offcell      (5.5h, seed 173): Pure 0 pA CHE-02 + MOV-03 2D Spatial Chemotaxis (68/68 free, 0 fixed)
#                                           with Chalasani 2007 AWC OFF-cell steering (independent awc_phasic_gain_nS
#                                           & rel_off_AWC_mV, plate-adapted t=0, NO tonic hyperpolarizing clamp ->
#                                           locally verified +19.66 mV LEFT-vs-RIGHT RIA voltage contrast!) + Hendricks
#                                           2012 RIA nrD/nrV compartments + smooth muscle_slope/ria conditioning.
#     L3-liq-head-polish  (2.5h, seed 174): Pure 0 pA MOV-08 Liquid Swimmer polish (63/63 free, 0 fixed) warm-started
#                                           from promoted 9/12 L2-liq-transplant-s2 (0.0010 rad NaCl stop, 0.0000
#                                           no-cue, 1.87 Hz) with --head-boost to lift head_brms from 0.144 to >= 0.25
#                                           for a strict 12/12 PASS.
#
# All 194 H3.1 CORE single-cell params, Bridge v3, 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
# bias_pA = 0.0, and SI Lighthill body mechanics remain 100% frozen.
#
# Usage:
#   sh scripts/launch_h31_8h_bidir_awc_mbslnx2.sh --dry-run
#   sh scripts/launch_h31_8h_bidir_awc_mbslnx2.sh

set -eu
DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then DRY_RUN=1; fi

REPO="${REPO:-$(pwd)}"
PY="${PY:-/home/carsonc/miniconda3/envs/r-elegans/bin/python}"
RESULTS="${RESULTS:-/home/carsonc/r-elegans-results}"
CORE1="${CORE1:-$RESULTS/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json}"
U1_REV="${U1_REV:-$RESULTS/h31-4h-polish2-20261218T200109Z-2121301/U1-bidir-splice/bidir_agar_seed151.json}"
R2_AGAR="${R2_AGAR:-$RESULTS/h31-bio-agar-2h-20261217T184627Z-1906317/R2-head_active/bio_agar_head_active_seed112.json}"
L2_LIQ="${L2_LIQ:-$RESULTS/h31-4h-polish2-20261218T200109Z-2121301/L2-liq-transplant-s2/boyle_sensory_liquid_seed153.json}"

OUT="${OUT:-$RESULTS/h31-8h-bidir-awc-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
T_B1="${T_B1:-10800}"
T_B2="${T_B2:-18000}"
T_AWC="${T_AWC:-19800}"
T_LIQ="${T_LIQ:-9000}"
POP="${POP:-128}"
SEED_B1="${SEED_B1:-171}"
SEED_B2="${SEED_B2:-172}"
SEED_AWC="${SEED_AWC:-173}"
SEED_LIQ="${SEED_LIQ:-174}"

cd "$REPO"
echo "H3.1 8-hour 2-GPU Decoupled-Bidir + AWC OFF-Cell + Liquid 12/12 Campaign (no auto-movies); output: $OUT"
echo "GPU 0 (3.0h + 5.0h): B1-decoupled-s1 (14 B-class free, seed $SEED_B1) -> B2-decoupled-polish (67/67 free, seed $SEED_B2)"
echo "GPU 1 (5.5h + 2.5h): C3-awc-offcell (68/68 free, seed $SEED_AWC) -> L3-liq-head-polish (63/63 free, seed $SEED_LIQ)"

mkdir -p "$OUT"
{
  echo "git_head: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_status:"
  git status --short 2>/dev/null || true
} > "$OUT/preflight.log"

"$PY" - "$CORE1" "$U1_REV" "$R2_AGAR" "$L2_LIQ" <<'EOF' >> "$OUT/preflight.log" 2>&1
import json, sys, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
devs = [d for d in jax.devices() if d.platform == "gpu"]
assert len(devs) >= 2, f"need 2 GPUs, saw {jax.devices()}"
assert jnp.zeros(1, dtype=jnp.float64).dtype == jnp.float64
c1, u1, r2, l2 = sys.argv[1:5]
assert len(json.load(open(c1))["candidates"]) >= 1
assert len(json.load(open(u1))["candidates"][0]["z"]) == 67
assert len(json.load(open(r2))["candidates"][0]["z"]) == 63
assert len(json.load(open(l2))["candidates"][0]["z"]) == 63
print("preflight ok: 2x A100 float64, all 4 parents (CORE1, U1_REV, R2_AGAR, L2_LIQ) verified")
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

echo "stage 1: 8h 2-GPU (GPU0: B1-decoupled-s1 -> B2-decoupled-polish; GPU1: C3-awc-offcell -> L3-liq-head-polish)" > "$OUT/stage.txt"

# GPU 0 pipeline: Decoupled AVB<->B gap Stage 0A (14 free) -> Stage 0B (67/67 free) -> untruncated 30s validation
(
  set -eu
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_bidir_agar.py \
    --mode bidir --init-from "$U1_REV" --init-mode wake_fwd_b --freeze-rev --decouple-avb-gap \
    --avb-pA 30.0 --pvc-pA 0.0 --ava-pA 20.0 \
    --popsize "$POP" --sigma0 0.55 --train-seconds "$T_B1" --seed "$SEED_B1" \
    --out "$OUT/B1-decoupled-s1" > "$OUT/B1-decoupled-s1.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_bidir_agar.py \
    --mode bidir --init-from "$OUT/B1-decoupled-s1/bidir_agar_seed${SEED_B1}.json" --init-mode exact --decouple-avb-gap \
    --avb-pA 30.0 --pvc-pA 0.0 --ava-pA 20.0 \
    --popsize "$POP" --sigma0 0.35 --train-seconds "$T_B2" --seed "$SEED_B2" \
    --out "$OUT/B2-decoupled-polish" > "$OUT/B2-decoupled-polish.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/validate_h31_bidir_agar.py \
    "$OUT/B1-decoupled-s1/bidir_agar_seed${SEED_B1}.json" \
    "$OUT/B2-decoupled-polish/bidir_agar_seed${SEED_B2}.json" \
    > "$OUT/bidir_validation.json" 2> "$OUT/bidir_validation.err"
) &
PID_G0=\$!

# GPU 1 pipeline: AWC OFF-cell chemotaxis (68/68 free, 5.5h) -> Liquid 12/12 head polish (63/63 free, 2.5h) -> validate BOTH
(
  set -eu
  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_chemotaxis_2d.py \
    --init-from "$R2_AGAR" --init-mode chemo_steer --ria-compartments --awc-steering --plume-mode awc_benzaldehyde \
    --src-x-mm 1.6 --src-y-mm 1.1 --peak-um 4.0 --width-mm 1.2 --chemo-tonic-min 0.15 \
    --popsize "$POP" --sigma0 0.40 --train-seconds "$T_AWC" --seed "$SEED_AWC" \
    --out "$OUT/C3-awc-offcell" > "$OUT/C3-awc-offcell.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_boyle_h12.py \
    --control-mode sensory --medium liquid \
    --init-from "$L2_LIQ" --init-mode default --head-boost \
    --chemo-tonic-min 0.50 --n-steps-a 4000 --n-steps-b 2500 \
    --popsize "$POP" --sigma0 0.28 --train-seconds "$T_LIQ" --seed "$SEED_LIQ" \
    --out "$OUT/L3-liq-head-polish" > "$OUT/L3-liq-head-polish.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/validate_h31_chemotaxis_2d.py \
    "$OUT/C3-awc-offcell/chemotaxis_2d_seed${SEED_AWC}.json" \
    > "$OUT/chemotaxis_validation.json" 2> "$OUT/chemotaxis_validation.err"

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/validate_h31_boyle_h12.py \
    "$OUT/L3-liq-head-polish/boyle_sensory_liquid_seed${SEED_LIQ}.json" \
    > "$OUT/liquid_chemo_validation.json" 2> "$OUT/liquid_chemo_validation.err"
) &
PID_G1=\$!

wait "\$PID_G0"
wait "\$PID_G1"
wait "\$PID_TEST" || true
echo "FINISHED: see bidir_validation.json, chemotaxis_validation.json, liquid_chemo_validation.json and *.log" > "$OUT/stage.txt"
EOF
chmod +x "$OUT/run_all.sh"
nohup sh "$OUT/run_all.sh" > "$OUT/launcher.log" 2>&1 < /dev/null &
echo "launched pid $! -> $OUT"
