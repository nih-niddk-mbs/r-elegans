#!/bin/sh
# 8-hour 2-GPU Multi-Behavior H3.1 Campaign on mbslnx2.niddk.nih.gov (4 skills, NO automatic movies):
#   GPU 0 (3.5h + 4.5h = 8h):
#     Stage 0A (M2A-rev-agar,    3.5h, seed 131): Pure MOV-02 Backward Escape Reversal H1.2 (67/67 free, AVA 20 pA)
#     Stage 0B (M2B-bidir-agar,  4.5h, seed 133): Unified Bi-Directional Fwd+Stop+Rev+Restart (warm-start from 0A,
#                                                 orthogonal AVB=30/PVC=0 vs AVA=20 + anti-collapse bottleneck)
#   GPU 1 (4.0h + 4.0h = 8h):
#     Stage 1A (M3-chemotaxis-2d, 4.0h, seed 132): Pure 0 pA 2D Spatial Chemotaxis & Bilateral Weathervane Steering
#                                                  (warm-start from R2-head_active, paired LEFT/RIGHT/FLAT plumes)
#     Stage 1B (M8-liquid-chemo,  4.0h, seed 134): Pure 0 pA Chemosensory + Active-Head SI Liquid Swimming (12/12 H1.2,
#                                                  warm-start from M8-liquid-swim-4h via chemo_bridge_head)
#   Post-training: untruncated validation of ALL 4 skills in parallel on GPUs 0 & 1 (no automatic movie rendering).
#
# All 194 H3.1 CORE single-cell params, Bridge v3, 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
# bias_pA = 0.0, and SI Lighthill body mechanics remain 100% frozen.
#
# Usage:
#   sh scripts/launch_h31_8h_skills2_mbslnx2.sh --dry-run
#   sh scripts/launch_h31_8h_skills2_mbslnx2.sh

set -eu
DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then DRY_RUN=1; fi

REPO="${REPO:-$(pwd)}"
PY="${PY:-/home/carsonc/miniconda3/envs/r-elegans/bin/python}"
RESULTS="${RESULTS:-/home/carsonc/r-elegans-results}"
CORE1="${CORE1:-$RESULTS/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json}"
R2_AGAR="${R2_AGAR:-$RESULTS/h31-bio-agar-2h-20261217T184627Z-1906317/R2-head_active/bio_agar_head_active_seed112.json}"
M8_LIQ="${M8_LIQ:-$RESULTS/h31-multiskill-4h-20261217T213654Z-1918208/M8-liquid-swim-4h/boyle_command_liquid_seed122.json}"

OUT="${OUT:-$RESULTS/h31-8h-skills2-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
T_REV="${T_REV:-12600}"
T_BIDIR="${T_BIDIR:-16200}"
T_CHEMO="${T_CHEMO:-14400}"
T_LIQ="${T_LIQ:-14400}"
POP="${POP:-128}"
SEED_REV="${SEED_REV:-131}"
SEED_CHEMO="${SEED_CHEMO:-132}"
SEED_BIDIR="${SEED_BIDIR:-133}"
SEED_LIQ="${SEED_LIQ:-134}"

cd "$REPO"
echo "H3.1 8-hour 2-GPU 4-Skill Campaign (no auto-movies); output: $OUT"
echo "Frozen H3.1 CORE parent: $CORE1"
echo "GPU 0 (3.5h + 4.5h): M2A-rev-agar (seed $SEED_REV, ${T_REV}s) -> M2B-bidir-agar (seed $SEED_BIDIR, ${T_BIDIR}s)"
echo "GPU 1 (4.0h + 4.0h): M3-chemotaxis-2d from R2-head_active (seed $SEED_CHEMO, ${T_CHEMO}s) -> M8-liquid-chemo from M8-liq (seed $SEED_LIQ, ${T_LIQ}s)"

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
d_c1 = json.load(open(c1))
assert len(d_c1["candidates"]) >= 1
d_r2 = json.load(open(r2))
assert len(d_r2["candidates"][0]["z"]) == 63
d_m8 = json.load(open(m8))
assert len(d_m8["candidates"][0]["z"]) == 63 and d_m8.get("medium") == "liquid"
print("preflight ok: 2x A100 float64, CORE-seed1 + R2-head_active + M8-liquid-swim verified (4 skills, 0 fixed)")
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

echo "stage 1: 8h 2-GPU 4-skill campaign (GPU0: M2A-rev -> M2B-bidir; GPU1: M3-chemo2d -> M8-liq-chemo)" > "$OUT/stage.txt"

# GPU 0 pipeline: Stage 0A (MOV-02 rev_only) -> Stage 0B (MOV-01+02 unified bidir) -> validate both
(
  set -eu
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_bidir_agar.py \
    --mode rev_only --core-fit "$CORE1" --ava-pA 20.0 \
    --popsize "$POP" --sigma0 0.65 --train-seconds "$T_REV" --seed "$SEED_REV" \
    --out "$OUT/M2A-rev-agar" > "$OUT/M2A-rev-agar.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_bidir_agar.py \
    --mode bidir --init-from "$OUT/M2A-rev-agar/rev_only_agar_seed${SEED_REV}.json" \
    --avb-pA 30.0 --pvc-pA 0.0 --ava-pA 20.0 \
    --popsize "$POP" --sigma0 0.55 --train-seconds "$T_BIDIR" --seed "$SEED_BIDIR" \
    --out "$OUT/M2B-bidir-agar" > "$OUT/M2B-bidir-agar.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/validate_h31_bidir_agar.py \
    "$OUT/M2A-rev-agar/rev_only_agar_seed${SEED_REV}.json" \
    > "$OUT/rev_validation.json" 2> "$OUT/rev_validation.err"

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/validate_h31_bidir_agar.py \
    "$OUT/M2B-bidir-agar/bidir_agar_seed${SEED_BIDIR}.json" \
    > "$OUT/bidir_validation.json" 2> "$OUT/bidir_validation.err"
) &
PID_G0=\$!

# GPU 1 pipeline: Stage 1A (CHE-02 2D spatial chemotaxis) -> Stage 1B (MOV-08 pure chemo liquid) -> validate both
(
  set -eu
  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_chemotaxis_2d.py \
    --init-from "$R2_AGAR" --init-mode chemo_steer --chemo-tonic-min 0.15 \
    --popsize "$POP" --sigma0 0.45 --train-seconds "$T_CHEMO" --seed "$SEED_CHEMO" \
    --out "$OUT/M3-chemotaxis-2d" > "$OUT/M3-chemotaxis-2d.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_boyle_h12.py \
    --control-mode sensory --medium liquid \
    --init-from "$M8_LIQ" --init-mode chemo_bridge_head --chemo-tonic-min 0.50 \
    --n-steps-a 4000 --n-steps-b 2500 \
    --popsize "$POP" --sigma0 0.55 --train-seconds "$T_LIQ" --seed "$SEED_LIQ" \
    --out "$OUT/M8-liquid-chemo" > "$OUT/M8-liquid-chemo.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/validate_h31_chemotaxis_2d.py \
    "$OUT/M3-chemotaxis-2d/chemotaxis_2d_seed${SEED_CHEMO}.json" \
    > "$OUT/chemotaxis_validation.json" 2> "$OUT/chemotaxis_validation.err"

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/validate_h31_boyle_h12.py \
    "$OUT/M8-liquid-chemo/boyle_sensory_liquid_seed${SEED_LIQ}.json" \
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
