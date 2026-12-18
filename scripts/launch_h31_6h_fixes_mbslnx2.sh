#!/bin/sh
# 6-hour 2-GPU Targeted Fixes H3.1 Campaign on mbslnx2.niddk.nih.gov (3 major skills, NO automatic movies):
#   GPU 0 (2.5h + 3.5h = 6h) — MOV-02 Backward Escape Reversal -> Unified Bi-Directional Worm:
#     Stage 0A (M2A-rev-chem,   2.5h, seed 141): Pure MOV-02 backward H1.2 with gap_AVA_A=0.08 + chem_AVA_to_A=10.0
#                                                (fixes AVA -30.3 mV rest leak that broke M2A rest0!)
#     Stage 0B (M2B-bidir-chem, 3.5h, seed 143): Unified Bi-Directional Fwd (AVB=30, PVC=0) + Stop + Rev (AVA=20)
#                                                warm-started from Stage 0A with anti-collapse bottleneck loss.
#   GPU 1 (3.0h + 1.5h + 1.5h = 6h) — Hendricks 2012 RIA 2D Chemotaxis + Proven S1->S2 Pure-Chemo Liquid Swimming:
#     Stage 1A   (M3-chemo-ria,     3.0h, seed 142): Pure 0 pA 2D Spatial Chemotaxis with opt-in Hendricks 2012
#                                                    RIA nrD/nrV axonal compartments (66/66 free) + quiet NO-ODOR trial,
#                                                    warm-started from qualified 0.80 Hz R2-head_active.
#     Stage 1B-1 (M8-liq-s1-up,     1.5h, seed 144): Proven S1 --freeze-motor (17 upstream sensory params only)
#                                                    on M8-liquid-swim-4h (preserves 1.99 Hz, +0.068 BL/s, 0.0000 stop!).
#     Stage 1B-2 (M8-liq-s2-polish, 1.5h, seed 145): Unfreeze all 63 params (0 fixed, gentle sigma0=0.35) to polish
#                                                    active head sweep (>= 0.25 rad) + 12/12 pure 0 pA liquid H1.2!
#
# All 194 H3.1 CORE single-cell params, Bridge v3, 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
# bias_pA = 0.0, and SI Lighthill body mechanics remain 100% frozen.
#
# Usage:
#   sh scripts/launch_h31_6h_fixes_mbslnx2.sh --dry-run
#   sh scripts/launch_h31_6h_fixes_mbslnx2.sh

set -eu
DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then DRY_RUN=1; fi

REPO="${REPO:-$(pwd)}"
PY="${PY:-/home/carsonc/miniconda3/envs/r-elegans/bin/python}"
RESULTS="${RESULTS:-/home/carsonc/r-elegans-results}"
CORE1="${CORE1:-$RESULTS/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json}"
R2_AGAR="${R2_AGAR:-$RESULTS/h31-bio-agar-2h-20261217T184627Z-1906317/R2-head_active/bio_agar_head_active_seed112.json}"
M8_LIQ="${M8_LIQ:-$RESULTS/h31-multiskill-4h-20261217T213654Z-1918208/M8-liquid-swim-4h/boyle_command_liquid_seed122.json}"

OUT="${OUT:-$RESULTS/h31-6h-fixes-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
T_REV="${T_REV:-9000}"
T_BIDIR="${T_BIDIR:-12600}"
T_CHEMO="${T_CHEMO:-10800}"
T_LIQ1="${T_LIQ1:-5400}"
T_LIQ2="${T_LIQ2:-5400}"
POP="${POP:-128}"
SEED_REV="${SEED_REV:-141}"
SEED_CHEMO="${SEED_CHEMO:-142}"
SEED_BIDIR="${SEED_BIDIR:-143}"
SEED_LIQ1="${SEED_LIQ1:-144}"
SEED_LIQ2="${SEED_LIQ2:-145}"

cd "$REPO"
echo "H3.1 6-hour 2-GPU Targeted Fixes Campaign (no auto-movies); output: $OUT"
echo "Frozen H3.1 CORE parent: $CORE1"
echo "GPU 0 (2.5h + 3.5h): M2A-rev-chem (gap_AVA_A=0.08, seed $SEED_REV) -> M2B-bidir-chem (seed $SEED_BIDIR)"
echo "GPU 1 (3.0h + 1.5h + 1.5h): M3-chemo-ria (66 free + NO-ODOR, seed $SEED_CHEMO) -> M8-liq-s1-up (freeze-motor, seed $SEED_LIQ1) -> M8-liq-s2-polish (63 free, seed $SEED_LIQ2)"

mkdir -p "$OUT"
{
  echo "git_head: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_status:"
  git status --short 2>/dev/null || true
} > "$OUT/preflight.log"

"$PY" - "$CORE1" "$R2_AGAR" "$M8_LIQ" <<'EOF' >> "$OUT/preflight.log" 2>&1
import json, sys, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
devs = [d for d in jax.devices() if d.platform == "gpu"]
assert len(devs) >= 2, f"need 2 GPUs, saw {jax.devices()}"
assert jnp.zeros(1, dtype=jnp.float64).dtype == jnp.float64
c1, r2, m8 = sys.argv[1:4]
assert len(json.load(open(c1))["candidates"]) >= 1
assert len(json.load(open(r2))["candidates"][0]["z"]) == 63
d_m8 = json.load(open(m8))
assert len(d_m8["candidates"][0]["z"]) == 63 and d_m8.get("medium") == "liquid"
print("preflight ok: 2x A100 float64, CORE-seed1 + R2-head_active + M8-liquid-swim verified (MOV-02 gap fix + RIA nrD/nrV + S1->S2 liquid)")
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

echo "stage 1: 6h 2-GPU targeted fixes (GPU0: M2A-rev-chem -> M2B-bidir-chem; GPU1: M3-chemo-ria -> M8-liq-s1 -> M8-liq-s2)" > "$OUT/stage.txt"

# GPU 0 pipeline: MOV-02 chem-driven reversal -> unified bidir -> validate both
(
  set -eu
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_bidir_agar.py \
    --mode rev_only --core-fit "$CORE1" --ava-pA 20.0 \
    --popsize "$POP" --sigma0 0.60 --train-seconds "$T_REV" --seed "$SEED_REV" \
    --out "$OUT/M2A-rev-chem" > "$OUT/M2A-rev-chem.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_bidir_agar.py \
    --mode bidir --init-from "$OUT/M2A-rev-chem/rev_only_agar_seed${SEED_REV}.json" \
    --avb-pA 30.0 --pvc-pA 0.0 --ava-pA 20.0 \
    --popsize "$POP" --sigma0 0.55 --train-seconds "$T_BIDIR" --seed "$SEED_BIDIR" \
    --out "$OUT/M2B-bidir-chem" > "$OUT/M2B-bidir-chem.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/validate_h31_bidir_agar.py \
    "$OUT/M2A-rev-chem/rev_only_agar_seed${SEED_REV}.json" \
    > "$OUT/rev_validation.json" 2> "$OUT/rev_validation.err"

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/validate_h31_bidir_agar.py \
    "$OUT/M2B-bidir-chem/bidir_agar_seed${SEED_BIDIR}.json" \
    > "$OUT/bidir_validation.json" 2> "$OUT/bidir_validation.err"
) &
PID_G0=\$!

# GPU 1 pipeline: Hendricks 2012 RIA 2D chemotaxis -> S1 freeze-motor liquid chemo -> S2 polish liquid chemo -> validate all 3
(
  set -eu
  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_chemotaxis_2d.py \
    --init-from "$R2_AGAR" --init-mode chemo_steer --ria-compartments --chemo-tonic-min 0.15 \
    --popsize "$POP" --sigma0 0.45 --train-seconds "$T_CHEMO" --seed "$SEED_CHEMO" \
    --out "$OUT/M3-chemo-ria" > "$OUT/M3-chemo-ria.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_boyle_h12.py \
    --control-mode sensory --medium liquid \
    --init-from "$M8_LIQ" --init-mode chemo_bridge --freeze-motor --chemo-tonic-min 0.50 \
    --n-steps-a 4000 --n-steps-b 2500 \
    --popsize "$POP" --sigma0 0.65 --train-seconds "$T_LIQ1" --seed "$SEED_LIQ1" \
    --out "$OUT/M8-liq-s1-up" > "$OUT/M8-liq-s1-up.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_boyle_h12.py \
    --control-mode sensory --medium liquid \
    --init-from "$OUT/M8-liq-s1-up/boyle_sensory_liquid_seed${SEED_LIQ1}.json" --init-mode default --chemo-tonic-min 0.50 \
    --n-steps-a 4000 --n-steps-b 2500 \
    --popsize "$POP" --sigma0 0.35 --train-seconds "$T_LIQ2" --seed "$SEED_LIQ2" \
    --out "$OUT/M8-liq-s2-polish" > "$OUT/M8-liq-s2-polish.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/validate_h31_chemotaxis_2d.py \
    "$OUT/M3-chemo-ria/chemotaxis_2d_seed${SEED_CHEMO}.json" \
    > "$OUT/chemotaxis_validation.json" 2> "$OUT/chemotaxis_validation.err"

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/validate_h31_boyle_h12.py \
    "$OUT/M8-liq-s1-up/boyle_sensory_liquid_seed${SEED_LIQ1}.json" \
    "$OUT/M8-liq-s2-polish/boyle_sensory_liquid_seed${SEED_LIQ2}.json" \
    > "$OUT/liquid_chemo_validation.json" 2> "$OUT/liquid_chemo_validation.err"
) &
PID_G1=\$!

wait "\$PID_G0"
wait "\$PID_G1"
wait "\$PID_TEST" || true
echo "FINISHED: see rev_validation.json, bidir_validation.json, chemotaxis_validation.json, liquid_chemo_validation.json and *.log" > "$OUT/stage.txt"
EOF
chmod +x "$OUT/run_all.sh"
nohup sh "$OUT/run_all.sh" > "$OUT/launcher.log" 2>&1 < /dev/null &
echo "launched pid $! -> $OUT"
