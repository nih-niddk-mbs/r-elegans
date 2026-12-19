#!/bin/sh
# 4-hour 2-GPU Two-Stage Orthogonal-Freeze Campaign on mbslnx2.niddk.nih.gov (NO automatic movies):
#
#   GPU 0 (1.5h + 2.5h = 4.0h) — MOV-01 + MOV-02 Unified Forward + Stop + Backward Reversal on ONE Brain:
#     F1-freeze-fwd-rev (1.5h, seed 181): Warm-starts from qualified 11/11 G0A-cmd-agar (+0.44 BL/s forward,
#                                         0.011 stop, 0.0002 nocue, sub-threshold DB/VB at AVB=0). Freezes all 55
#                                         forward/shared params (--freeze-fwd) so forward crawling CANNOT collapse,
#                                         and optimizes ONLY the 12 orthogonal AVA/DA/VA backward params (driven
#                                         by 282 chemical AVA->A synapses with low gap_AVA_A=0.05).
#     F2-bidir-polish   (2.5h, seed 182): Exact warm-start from F1 with ALL 67/67 params FREE (0 fixed, sigma0=0.28)
#                                         to jointly polish forward, stop1, backward reversal, stop2, fwd2 & no-cue.
#
#   GPU 1 (1.0h + 3.0h = 4.0h) — CHE-02 + MOV-03 Pure 0 pA AWC -> RIA 2D Spatial Chemotaxis:
#     C4-freeze-crawl   (1.0h, seed 183): Warm-starts from qualified 12/12 0.80 Hz R2-head_active keeping ALL 63
#                                         crawling params + chemo_tonic_min=0.50 100% verbatim (fixes C3's broken
#                                         gen-0 crawl!). Freezes 59 crawling/AWA/cord params (--freeze-crawl) so
#                                         R2's 0.80 Hz / +0.227 BL/s / 0.404 rad head sweep & 0.004 NO-ODOR stay
#                                         locked and AWC cannot cheat by braking; optimizes ONLY 9 AWC/RIA/head
#                                         steering params at src=(+2.6, +/-1.6)mm w=1.8mm (locally verified
#                                         +0.50 mm gen-0 lat_sep at ria_steer_gain=-5.0 nS).
#     C5-awc-polish     (3.0h, seed 184): Exact warm-start from C4 with ALL 68/68 params FREE (0 fixed, sigma0=0.28)
#                                         to polish full 9/9 bilateral chemotaxis & unseen plume generalization.
#
# All 194 H3.1 CORE single-cell params, Bridge v3, 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
# bias_pA = 0.0, and SI Lighthill agar body mechanics remain 100% frozen.
#
# Usage:
#   sh scripts/launch_h31_4h_twostage_mbslnx2.sh --dry-run
#   sh scripts/launch_h31_4h_twostage_mbslnx2.sh

set -eu
DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then DRY_RUN=1; fi

REPO="${REPO:-$(pwd)}"
PY="${PY:-/home/carsonc/miniconda3/envs/r-elegans/bin/python}"
RESULTS="${RESULTS:-/home/carsonc/r-elegans-results}"
CORE1="${CORE1:-$RESULTS/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json}"
G0A_FWD="${G0A_FWD:-$RESULTS/h31-boyle-8h-20261217T023333Z-1818177/G0A-cmd-agar/boyle_command_agar_seed91.json}"
R2_AGAR="${R2_AGAR:-$RESULTS/h31-bio-agar-2h-20261217T184627Z-1906317/R2-head_active/bio_agar_head_active_seed112.json}"

OUT="${OUT:-$RESULTS/h31-4h-twostage-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
T_F1="${T_F1:-5400}"
T_F2="${T_F2:-9000}"
T_C4="${T_C4:-3600}"
T_C5="${T_C5:-10800}"
POP="${POP:-128}"
SEED_F1="${SEED_F1:-181}"
SEED_F2="${SEED_F2:-182}"
SEED_C4="${SEED_C4:-183}"
SEED_C5="${SEED_C5:-184}"

cd "$REPO"
echo "H3.1 4-hour 2-GPU Two-Stage Orthogonal-Freeze Campaign (no auto-movies); output: $OUT"
echo "GPU 0 (1.5h + 2.5h): F1-freeze-fwd-rev (12 A-class free from G0A, seed $SEED_F1) -> F2-bidir-polish (67/67 free, seed $SEED_F2)"
echo "GPU 1 (1.0h + 3.0h): C4-freeze-crawl (9 AWC/RIA/head free from R2, seed $SEED_C4) -> C5-awc-polish (68/68 free, seed $SEED_C5)"

mkdir -p "$OUT"
{
  echo "git_head: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_status:"
  git status --short 2>/dev/null || true
} > "$OUT/preflight.log"

"$PY" - "$CORE1" "$G0A_FWD" "$R2_AGAR" <<'EOF' >> "$OUT/preflight.log" 2>&1
import json, sys, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
devs = [d for d in jax.devices() if d.platform == "gpu"]
assert len(devs) >= 2, f"need 2 GPUs, saw {jax.devices()}"
assert jnp.zeros(1, dtype=jnp.float64).dtype == jnp.float64
c1, g0a, r2 = sys.argv[1:4]
assert len(json.load(open(c1))["candidates"]) >= 1
assert len(json.load(open(g0a))["candidates"][0]["z"]) == 63
assert len(json.load(open(r2))["candidates"][0]["z"]) == 63
print("preflight ok: 2x A100 float64, all 3 parents (CORE1, G0A_FWD, R2_AGAR) verified")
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

echo "stage 1: 4h 2-GPU (GPU0: F1-freeze-fwd-rev -> F2-bidir-polish; GPU1: C4-freeze-crawl -> C5-awc-polish)" > "$OUT/stage.txt"

# GPU 0 pipeline: Stage 0A freeze-fwd from G0A (12 A-class free) -> Stage 0B full 67/67 polish -> validate BOTH
(
  set -eu
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_bidir_agar.py \
    --mode bidir --init-from "$G0A_FWD" --init-mode default --freeze-fwd \
    --avb-pA 30.0 --pvc-pA 0.0 --ava-pA 20.0 \
    --popsize "$POP" --sigma0 0.60 --train-seconds "$T_F1" --seed "$SEED_F1" \
    --out "$OUT/F1-freeze-fwd-rev" > "$OUT/F1-freeze-fwd-rev.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_bidir_agar.py \
    --mode bidir --init-from "$OUT/F1-freeze-fwd-rev/bidir_agar_seed${SEED_F1}.json" --init-mode exact \
    --avb-pA 30.0 --pvc-pA 0.0 --ava-pA 20.0 \
    --popsize "$POP" --sigma0 0.28 --train-seconds "$T_F2" --seed "$SEED_F2" \
    --out "$OUT/F2-bidir-polish" > "$OUT/F2-bidir-polish.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/validate_h31_bidir_agar.py \
    "$OUT/F1-freeze-fwd-rev/bidir_agar_seed${SEED_F1}.json" \
    "$OUT/F2-bidir-polish/bidir_agar_seed${SEED_F2}.json" \
    > "$OUT/bidir_validation.json" 2> "$OUT/bidir_validation.err"
) &
PID_G0=\$!

# GPU 1 pipeline: Stage 1 freeze-crawl from R2 (9 steering free, tonic_min=0.50) -> Stage 2 full 68/68 polish -> validate BOTH
(
  set -eu
  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_chemotaxis_2d.py \
    --init-from "$R2_AGAR" --init-mode chemo_steer --ria-compartments --awc-steering --freeze-crawl \
    --plume-mode awc_benzaldehyde --src-x-mm 2.6 --src-y-mm 1.6 --peak-um 4.0 --width-mm 1.8 --chemo-tonic-min 0.50 \
    --popsize "$POP" --sigma0 0.55 --train-seconds "$T_C4" --seed "$SEED_C4" \
    --out "$OUT/C4-freeze-crawl" > "$OUT/C4-freeze-crawl.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_chemotaxis_2d.py \
    --init-from "$OUT/C4-freeze-crawl/chemotaxis_2d_seed${SEED_C4}.json" --init-mode exact \
    --ria-compartments --awc-steering \
    --plume-mode awc_benzaldehyde --src-x-mm 2.6 --src-y-mm 1.6 --peak-um 4.0 --width-mm 1.8 --chemo-tonic-min 0.50 \
    --popsize "$POP" --sigma0 0.28 --train-seconds "$T_C5" --seed "$SEED_C5" \
    --out "$OUT/C5-awc-polish" > "$OUT/C5-awc-polish.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/validate_h31_chemotaxis_2d.py \
    "$OUT/C4-freeze-crawl/chemotaxis_2d_seed${SEED_C4}.json" \
    "$OUT/C5-awc-polish/chemotaxis_2d_seed${SEED_C5}.json" \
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
