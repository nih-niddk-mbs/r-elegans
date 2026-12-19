#!/bin/sh
# 3-hour 2-GPU Unified Bi-Directional + AWC Benzaldehyde Chemotaxis Campaign on mbslnx2.niddk.nih.gov (NO automatic movies):
#   GPU 0 (1.5h + 1.5h = 3.0h) — MOV-01 + MOV-02 Unified Forward + Stop + Backward Reversal on ONE Brain:
#     B1-freeze-rev-fwd (1.5h, seed 161): Warm-starts from promoted -0.247 BL/s U1-bidir-splice with connectome-
#                                         grounded gap_global compensation (lifting gap_global to -0.60 while
#                                         compensating all 6 non-B gap blocks so AVA<->A stays <= 0.026 and
#                                         AVB<->B reaches up to 13.6x). Freezes the 53 rev/shared params and
#                                         optimizes ONLY the 14 orthogonal AVB/DB/VB forward params (--freeze-rev).
#     B2-bidir-polish   (1.5h, seed 162): Exact warm-start from B1 with ALL 67/67 params FREE (0 fixed, sigma0=0.30)
#                                         to jointly polish forward, stop1, backward reversal, stop2, and no-cue.
#   GPU 1 (3.0h) — CHE-02 + MOV-03 Pure 0 pA AWC -> RIA (Benzaldehyde) 2D Spatial Chemotaxis:
#     C2-awc-chemotaxis (3.0h, seed 163): Warm-starts from 0.80 Hz R2-head_active (66/66 free, 0 fixed) with
#                                         Hendricks 2012 RIA nrD/nrV compartments and channel-1 AWC benzaldehyde
#                                         2D plumes (direct AWC->RIA + AWC -| AIY -| RIA + bidirectional signed
#                                         dC/dt) over uniform 2.5 uM diacetyl carrier + smooth muscle_slope/ria
#                                         conditioning + quiet NO-ODOR control.
#
# All 194 H3.1 CORE single-cell params, Bridge v3, 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
# bias_pA = 0.0, and SI Lighthill body mechanics remain 100% frozen.
#
# Usage:
#   sh scripts/launch_h31_3h_bidir_awc_mbslnx2.sh --dry-run
#   sh scripts/launch_h31_3h_bidir_awc_mbslnx2.sh

set -eu
DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then DRY_RUN=1; fi

REPO="${REPO:-$(pwd)}"
PY="${PY:-/home/carsonc/miniconda3/envs/r-elegans/bin/python}"
RESULTS="${RESULTS:-/home/carsonc/r-elegans-results}"
CORE1="${CORE1:-$RESULTS/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json}"
U1_REV="${U1_REV:-$RESULTS/h31-4h-polish2-20261218T200109Z-2121301/U1-bidir-splice/bidir_agar_seed151.json}"
R2_AGAR="${R2_AGAR:-$RESULTS/h31-bio-agar-2h-20261217T184627Z-1906317/R2-head_active/bio_agar_head_active_seed112.json}"

OUT="${OUT:-$RESULTS/h31-3h-bidir-awc-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
T_B1="${T_B1:-5400}"
T_B2="${T_B2:-5400}"
T_AWC="${T_AWC:-10800}"
POP="${POP:-128}"
SEED_B1="${SEED_B1:-161}"
SEED_B2="${SEED_B2:-162}"
SEED_AWC="${SEED_AWC:-163}"

cd "$REPO"
echo "H3.1 3-hour 2-GPU Unified Bidir + AWC Chemotaxis Campaign (no auto-movies); output: $OUT"
echo "GPU 0 (1.5h + 1.5h): B1-freeze-rev-fwd (14 B-class free, seed $SEED_B1) -> B2-bidir-polish (67/67 free, seed $SEED_B2)"
echo "GPU 1 (3.0h):        C2-awc-chemotaxis (AWC benzaldehyde + RIA nrD/nrV, 66/66 free, seed $SEED_AWC)"

mkdir -p "$OUT"
{
  echo "git_head: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_status:"
  git status --short 2>/dev/null || true
} > "$OUT/preflight.log"

"$PY" - "$CORE1" "$U1_REV" "$R2_AGAR" <<'EOF' >> "$OUT/preflight.log" 2>&1
import json, sys, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
devs = [d for d in jax.devices() if d.platform == "gpu"]
assert len(devs) >= 2, f"need 2 GPUs, saw {jax.devices()}"
assert jnp.zeros(1, dtype=jnp.float64).dtype == jnp.float64
c1, u1, r2 = sys.argv[1:4]
assert len(json.load(open(c1))["candidates"]) >= 1
assert len(json.load(open(u1))["candidates"][0]["z"]) == 67
assert len(json.load(open(r2))["candidates"][0]["z"]) == 63
print("preflight ok: 2x A100 float64, all 3 parents (CORE1, U1_REV, R2_AGAR) verified")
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

echo "stage 1: 3h 2-GPU (GPU0: B1-freeze-rev-fwd -> B2-bidir-polish; GPU1: C2-awc-chemotaxis)" > "$OUT/stage.txt"

# GPU 0 pipeline: Stage 0A freeze-rev (14 orthogonal B-class free) -> Stage 0B full 67/67 polish -> validate BOTH
(
  set -eu
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_bidir_agar.py \
    --mode bidir --init-from "$U1_REV" --init-mode wake_fwd_b --freeze-rev \
    --avb-pA 30.0 --pvc-pA 0.0 --ava-pA 20.0 \
    --popsize "$POP" --sigma0 0.60 --train-seconds "$T_B1" --seed "$SEED_B1" \
    --out "$OUT/B1-freeze-rev-fwd" > "$OUT/B1-freeze-rev-fwd.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_bidir_agar.py \
    --mode bidir --init-from "$OUT/B1-freeze-rev-fwd/bidir_agar_seed${SEED_B1}.json" --init-mode exact \
    --avb-pA 30.0 --pvc-pA 0.0 --ava-pA 20.0 \
    --popsize "$POP" --sigma0 0.30 --train-seconds "$T_B2" --seed "$SEED_B2" \
    --out "$OUT/B2-bidir-polish" > "$OUT/B2-bidir-polish.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/validate_h31_bidir_agar.py \
    "$OUT/B1-freeze-rev-fwd/bidir_agar_seed${SEED_B1}.json" \
    "$OUT/B2-bidir-polish/bidir_agar_seed${SEED_B2}.json" \
    > "$OUT/bidir_validation.json" 2> "$OUT/bidir_validation.err"
) &
PID_G0=\$!

# GPU 1 pipeline: Pure 0 pA AWC benzaldehyde 2D spatial chemotaxis (66/66 free) -> untruncated validation
(
  set -eu
  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_chemotaxis_2d.py \
    --init-from "$R2_AGAR" --init-mode chemo_steer --ria-compartments --plume-mode awc_benzaldehyde \
    --src-x-mm 1.6 --src-y-mm 1.1 --peak-um 4.0 --width-mm 1.2 --chemo-tonic-min 0.15 \
    --popsize "$POP" --sigma0 0.40 --train-seconds "$T_AWC" --seed "$SEED_AWC" \
    --out "$OUT/C2-awc-chemotaxis" > "$OUT/C2-awc-chemotaxis.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/validate_h31_chemotaxis_2d.py \
    "$OUT/C2-awc-chemotaxis/chemotaxis_2d_seed${SEED_AWC}.json" \
    > "$OUT/chemotaxis_validation.json" 2> "$OUT/chemotaxis_validation.err"
) &
PID_G1=\$!

wait "\$PID_G0"
wait "\$PID_G1"
wait "\$PID_TEST" || true
echo "FINISHED: see bidir_validation.json, chemotaxis_validation.json and *.log" > "$OUT/stage.txt"
EOF
chmod +x "$OUT/run_all.sh"
nohup sh "$OUT/run_all.sh" > "$OUT/launcher.log" 2>&1 < /dev/null &
echo "launched pid $! -> $OUT"
