#!/bin/sh
# 4-hour 2-GPU Splice & Transplant H3.1 Campaign on mbslnx2.niddk.nih.gov (NO automatic movies):
#   GPU 0 (4.0h) — MOV-01 + MOV-02 Unified Bi-Directional Forward + Stop + Backward Reversal Worm:
#     U1-bidir-splice (4.0h, seed 151): Splices G0A-cmd-agar (+0.44 BL/s B-class forward) onto
#                                       M2B-bidir-chem (-0.167 BL/s A-class backward) with exact
#                                       gap_global/chem_global compensation -> 67/67 free (0 fixed),
#                                       orthogonal AVB=30/PVC=0 vs AVA=20 + anti-collapse bottleneck.
#   GPU 1 (0.75h + 1.25h + 2.0h = 4.0h):
#     L1-liq-transplant-s1 (0.75h, seed 152): Direct transplant of R2-head_active's proven 0.0034 rad-stop
#                                             17 upstream sensory params onto M8-liquid-swim-4h's 46 motor
#                                             params (--freeze-motor, global-gain compensated).
#     L2-liq-transplant-s2 (1.25h, seed 153): Unfreeze all 63 params (0 fixed, sigma0=0.35) to polish
#                                             active head sweep (>= 0.25 rad) + 12/12 pure 0 pA liquid H1.2.
#     C1-chemo-sweep       (2.0h,  seed 154): Pure 0 pA 2D Spatial Chemotaxis with Hendricks 2012 RIA nrD/nrV
#                                             (66/66 free) + ENFORCED head_brms >= 0.35 rad lateral nose sweep
#                                             + steeper width=1.1 mm plume + quiet NO-ODOR control.
#
# All 194 H3.1 CORE single-cell params, Bridge v3, 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
# bias_pA = 0.0, and SI Lighthill body mechanics remain 100% frozen.
#
# Usage:
#   sh scripts/launch_h31_4h_polish2_mbslnx2.sh --dry-run
#   sh scripts/launch_h31_4h_polish2_mbslnx2.sh

set -eu
DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then DRY_RUN=1; fi

REPO="${REPO:-$(pwd)}"
PY="${PY:-/home/carsonc/miniconda3/envs/r-elegans/bin/python}"
RESULTS="${RESULTS:-/home/carsonc/r-elegans-results}"
CORE1="${CORE1:-$RESULTS/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json}"
G0A_FWD="${G0A_FWD:-$RESULTS/h31-boyle-8h-20261217T023333Z-1818177/G0A-cmd-agar/boyle_command_agar_seed91.json}"
M2B_REV="${M2B_REV:-$RESULTS/h31-6h-fixes-20261218T123111Z-2095431/M2B-bidir-chem/bidir_agar_seed143.json}"
R2_AGAR="${R2_AGAR:-$RESULTS/h31-bio-agar-2h-20261217T184627Z-1906317/R2-head_active/bio_agar_head_active_seed112.json}"
M8_LIQ="${M8_LIQ:-$RESULTS/h31-multiskill-4h-20261217T213654Z-1918208/M8-liquid-swim-4h/boyle_command_liquid_seed122.json}"

OUT="${OUT:-$RESULTS/h31-4h-polish2-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
T_BIDIR="${T_BIDIR:-14400}"
T_LIQ1="${T_LIQ1:-2700}"
T_LIQ2="${T_LIQ2:-4500}"
T_CHEMO="${T_CHEMO:-7200}"
POP="${POP:-128}"
SEED_BIDIR="${SEED_BIDIR:-151}"
SEED_LIQ1="${SEED_LIQ1:-152}"
SEED_LIQ2="${SEED_LIQ2:-153}"
SEED_CHEMO="${SEED_CHEMO:-154}"

cd "$REPO"
echo "H3.1 4-hour 2-GPU Splice & Transplant Campaign (no auto-movies); output: $OUT"
echo "GPU 0 (4.0h): U1-bidir-splice (M2B_REV + G0A_FWD splice, 67 free, seed $SEED_BIDIR)"
echo "GPU 1 (0.75h + 1.25h + 2.0h): L1/L2-liq-transplant (M8_LIQ <- R2_AGAR upstream, seeds $SEED_LIQ1/$SEED_LIQ2) -> C1-chemo-sweep (RIA + head_brms>=0.35, seed $SEED_CHEMO)"

mkdir -p "$OUT"
{
  echo "git_head: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_status:"
  git status --short 2>/dev/null || true
} > "$OUT/preflight.log"

"$PY" - "$CORE1" "$G0A_FWD" "$M2B_REV" "$R2_AGAR" "$M8_LIQ" <<'EOF' >> "$OUT/preflight.log" 2>&1
import json, sys, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
devs = [d for d in jax.devices() if d.platform == "gpu"]
assert len(devs) >= 2, f"need 2 GPUs, saw {jax.devices()}"
assert jnp.zeros(1, dtype=jnp.float64).dtype == jnp.float64
c1, g0a, m2b, r2, m8 = sys.argv[1:6]
assert len(json.load(open(c1))["candidates"]) >= 1
assert len(json.load(open(g0a))["candidates"][0]["z"]) == 63
assert len(json.load(open(m2b))["candidates"][0]["z"]) == 67
assert len(json.load(open(r2))["candidates"][0]["z"]) == 63
assert len(json.load(open(m8))["candidates"][0]["z"]) == 63
print("preflight ok: 2x A100 float64, all 5 parents (CORE1, G0A, M2B, R2, M8) verified")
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

echo "stage 1: 4h 2-GPU splice & transplant (GPU0: U1-bidir-splice; GPU1: L1/L2-liq-transplant -> C1-chemo-sweep)" > "$OUT/stage.txt"

# GPU 0 pipeline: Spliced M2B+G0A Unified Bi-Directional Worm -> untruncated 30s 14-check validation
(
  set -eu
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_bidir_agar.py \
    --mode bidir --init-from "$M2B_REV" --splice-fwd-from "$G0A_FWD" \
    --avb-pA 30.0 --pvc-pA 0.0 --ava-pA 20.0 \
    --popsize "$POP" --sigma0 0.45 --train-seconds "$T_BIDIR" --seed "$SEED_BIDIR" \
    --out "$OUT/U1-bidir-splice" > "$OUT/U1-bidir-splice.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/validate_h31_bidir_agar.py \
    "$OUT/U1-bidir-splice/bidir_agar_seed${SEED_BIDIR}.json" \
    > "$OUT/bidir_validation.json" 2> "$OUT/bidir_validation.err"
) &
PID_G0=\$!

# GPU 1 pipeline: R2->M8 upstream transplant (S1 freeze-motor -> S2 polish) -> C1-chemo-sweep -> validate all
(
  set -eu
  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_boyle_h12.py \
    --control-mode sensory --medium liquid \
    --init-from "$M8_LIQ" --init-mode upstream_transplant --upstream-from "$R2_AGAR" \
    --freeze-motor --chemo-tonic-min 0.50 --n-steps-a 4000 --n-steps-b 2500 \
    --popsize "$POP" --sigma0 0.40 --train-seconds "$T_LIQ1" --seed "$SEED_LIQ1" \
    --out "$OUT/L1-liq-transplant-s1" > "$OUT/L1-liq-transplant-s1.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_boyle_h12.py \
    --control-mode sensory --medium liquid \
    --init-from "$OUT/L1-liq-transplant-s1/boyle_sensory_liquid_seed${SEED_LIQ1}.json" \
    --init-mode default --chemo-tonic-min 0.50 --n-steps-a 4000 --n-steps-b 2500 \
    --popsize "$POP" --sigma0 0.35 --train-seconds "$T_LIQ2" --seed "$SEED_LIQ2" \
    --out "$OUT/L2-liq-transplant-s2" > "$OUT/L2-liq-transplant-s2.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_chemotaxis_2d.py \
    --init-from "$R2_AGAR" --init-mode chemo_steer --ria-compartments \
    --src-x-mm 1.6 --src-y-mm 1.1 --peak-um 4.0 --width-mm 1.1 --chemo-tonic-min 0.15 \
    --popsize "$POP" --sigma0 0.40 --train-seconds "$T_CHEMO" --seed "$SEED_CHEMO" \
    --out "$OUT/C1-chemo-sweep" > "$OUT/C1-chemo-sweep.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/validate_h31_boyle_h12.py \
    "$OUT/L1-liq-transplant-s1/boyle_sensory_liquid_seed${SEED_LIQ1}.json" \
    "$OUT/L2-liq-transplant-s2/boyle_sensory_liquid_seed${SEED_LIQ2}.json" \
    > "$OUT/liquid_chemo_validation.json" 2> "$OUT/liquid_chemo_validation.err"

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/validate_h31_chemotaxis_2d.py \
    "$OUT/C1-chemo-sweep/chemotaxis_2d_seed${SEED_CHEMO}.json" \
    > "$OUT/chemotaxis_validation.json" 2> "$OUT/chemotaxis_validation.err"
) &
PID_G1=\$!

wait "\$PID_G0"
wait "\$PID_G1"
wait "\$PID_TEST" || true
echo "FINISHED: see bidir_validation.json, liquid_chemo_validation.json, chemotaxis_validation.json and *.log" > "$OUT/stage.txt"
EOF
chmod +x "$OUT/run_all.sh"
nohup sh "$OUT/run_all.sh" > "$OUT/launcher.log" 2>&1 < /dev/null &
echo "launched pid $! -> $OUT"
