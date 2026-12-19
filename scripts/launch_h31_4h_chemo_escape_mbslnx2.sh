#!/bin/sh
# 4-hour 2-GPU Option-1 Skill-Expansion Campaign on mbslnx2.niddk.nih.gov (NO automatic movies):
#
#   GPU 0 (1.5h + 2.5h = 4.0h) — CHE-02 + MOV-03 Pure 0 pA AWC -> RIA 2D Spatial Chemotaxis (from C4 prototype):
#     C6-steer-11d       (1.5h, seed 191): Exact warm-start from C4-freeze-crawl (+0.224 mm / +56.6 deg prototype)
#                                          with --steer-priority (2.5x steering reward, head_brms floor 0.25 rad so
#                                          gait_loss=0 and CMA-ES cannot shut off AWC!) + --freeze-crawl (11 pure
#                                          AWC/RIA/head steering params free; 57 R2 crawling/AWA/cord params locked).
#     C7-awc-polish      (2.5h, seed 192): Exact warm-start from C6 with ALL 68/68 params FREE (0 fixed, sigma0=0.25,
#                                          --steer-priority) to polish full 9/9 bilateral chemotaxis & unseen plumes.
#
#   GPU 1 (1.5h + 2.5h = 4.0h) — NEW SKILL: Pure 0 pA MOV-02 + CHE-04 High-NaCl Aversive Escape Reversal:
#     E1-escape-upstream (1.5h, seed 193): Pure 0 pA (no injected current!) high-NaCl osmotic avoidance (50 mM neutral
#                                          rest/stop/no-cue vs 250 mM NaCl -> real Cook 2019 all-excitatory
#                                          ASEL -> AIBL/R -> AVAL/R -> DA/VA circuit!). Warm-starts from promoted
#                                          -0.270 BL/s B2-decoupled-polish (--init-mode rev_chemo_bridge --freeze-motor,
#                                          11 upstream sensory->AVA params free; 56 motor/A-class params locked).
#     E2-escape-polish   (2.5h, seed 194): Exact warm-start from E1 with ALL 67/67 params FREE (0 fixed, sigma0=0.30)
#                                          for full 13/13 pure 0 pA aversive escape H1.2 (incl. sensory_blocked < 0.02).
#
# All 194 H3.1 CORE single-cell params, Bridge v3, 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
# bias_pA = 0.0, 0 pA injected everywhere, and SI Lighthill agar body mechanics remain 100% frozen.
#
# Usage:
#   sh scripts/launch_h31_4h_chemo_escape_mbslnx2.sh --dry-run
#   sh scripts/launch_h31_4h_chemo_escape_mbslnx2.sh

set -eu
DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then DRY_RUN=1; fi

REPO="${REPO:-$(pwd)}"
PY="${PY:-/home/carsonc/miniconda3/envs/r-elegans/bin/python}"
RESULTS="${RESULTS:-/home/carsonc/r-elegans-results}"
CORE1="${CORE1:-$RESULTS/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json}"
C4_PROTO="${C4_PROTO:-$RESULTS/h31-4h-twostage-20261219T135040Z-2231283/C4-freeze-crawl/chemotaxis_2d_seed183.json}"
B2_REV="${B2_REV:-$RESULTS/h31-8h-bidir-awc-20261219T051336Z-2160818/B2-decoupled-polish/bidir_agar_seed172.json}"

OUT="${OUT:-$RESULTS/h31-4h-chemo-escape-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
T_C6="${T_C6:-5400}"
T_C7="${T_C7:-9000}"
T_E1="${T_E1:-5400}"
T_E2="${T_E2:-9000}"
POP="${POP:-128}"
SEED_C6="${SEED_C6:-191}"
SEED_C7="${SEED_C7:-192}"
SEED_E1="${SEED_E1:-193}"
SEED_E2="${SEED_E2:-194}"

cd "$REPO"
echo "H3.1 4-hour 2-GPU Pure 0 pA Chemotaxis + High-NaCl Aversive Escape Campaign (no auto-movies); output: $OUT"
echo "GPU 0 (1.5h + 2.5h): C6-steer-11d (from C4, 11 free, seed $SEED_C6) -> C7-awc-polish (68/68 free, seed $SEED_C7)"
echo "GPU 1 (1.5h + 2.5h): E1-escape-upstream (from B2, 11 free, seed $SEED_E1) -> E2-escape-polish (67/67 free, seed $SEED_E2)"

mkdir -p "$OUT"
{
  echo "git_head: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_status:"
  git status --short 2>/dev/null || true
} > "$OUT/preflight.log"

"$PY" - "$CORE1" "$C4_PROTO" "$B2_REV" <<'EOF' >> "$OUT/preflight.log" 2>&1
import json, sys, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
devs = [d for d in jax.devices() if d.platform == "gpu"]
assert len(devs) >= 2, f"need 2 GPUs, saw {jax.devices()}"
assert jnp.zeros(1, dtype=jnp.float64).dtype == jnp.float64
c1, c4, b2 = sys.argv[1:4]
assert len(json.load(open(c1))["candidates"]) >= 1
assert len(json.load(open(c4))["candidates"][0]["z"]) == 68
assert len(json.load(open(b2))["candidates"][0]["z"]) == 67
print("preflight ok: 2x A100 float64, all 3 parents (CORE1, C4_PROTO, B2_REV) verified")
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

echo "stage 1: 4h 2-GPU (GPU0: C6-steer-11d -> C7-awc-polish; GPU1: E1-escape-upstream -> E2-escape-polish)" > "$OUT/stage.txt"

# GPU 0 pipeline: Continue C4 with --steer-priority (11-D steering -> 68/68 polish) -> validate BOTH
(
  set -eu
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_chemotaxis_2d.py \
    --init-from "$C4_PROTO" --init-mode exact --ria-compartments --awc-steering --freeze-crawl --steer-priority \
    --plume-mode awc_benzaldehyde --src-x-mm 2.6 --src-y-mm 1.6 --peak-um 4.0 --width-mm 1.8 --chemo-tonic-min 0.50 \
    --popsize "$POP" --sigma0 0.45 --train-seconds "$T_C6" --seed "$SEED_C6" \
    --out "$OUT/C6-steer-11d" > "$OUT/C6-steer-11d.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_chemotaxis_2d.py \
    --init-from "$OUT/C6-steer-11d/chemotaxis_2d_seed${SEED_C6}.json" --init-mode exact \
    --ria-compartments --awc-steering --steer-priority \
    --plume-mode awc_benzaldehyde --src-x-mm 2.6 --src-y-mm 1.6 --peak-um 4.0 --width-mm 1.8 --chemo-tonic-min 0.50 \
    --popsize "$POP" --sigma0 0.25 --train-seconds "$T_C7" --seed "$SEED_C7" \
    --out "$OUT/C7-awc-polish" > "$OUT/C7-awc-polish.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/validate_h31_chemotaxis_2d.py \
    "$OUT/C6-steer-11d/chemotaxis_2d_seed${SEED_C6}.json" \
    "$OUT/C7-awc-polish/chemotaxis_2d_seed${SEED_C7}.json" \
    > "$OUT/chemotaxis_validation.json" 2> "$OUT/chemotaxis_validation.err"
) &
PID_G0=\$!

# GPU 1 pipeline: Pure 0 pA High-NaCl Aversive Escape Reversal (Stage 1 11-D upstream -> Stage 2 67/67 polish) -> validate BOTH
(
  set -eu
  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_bidir_agar.py \
    --mode rev_sensory --init-from "$B2_REV" --init-mode rev_chemo_bridge --freeze-motor --decouple-avb-gap \
    --chemo-tonic-min 0.50 --popsize "$POP" --sigma0 0.55 --train-seconds "$T_E1" --seed "$SEED_E1" \
    --out "$OUT/E1-escape-upstream" > "$OUT/E1-escape-upstream.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_bidir_agar.py \
    --mode rev_sensory --init-from "$OUT/E1-escape-upstream/rev_sensory_agar_seed${SEED_E1}.json" --init-mode exact \
    --decouple-avb-gap --chemo-tonic-min 0.50 --popsize "$POP" --sigma0 0.30 --train-seconds "$T_E2" --seed "$SEED_E2" \
    --out "$OUT/E2-escape-polish" > "$OUT/E2-escape-polish.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/validate_h31_bidir_agar.py \
    "$OUT/E1-escape-upstream/rev_sensory_agar_seed${SEED_E1}.json" \
    "$OUT/E2-escape-polish/rev_sensory_agar_seed${SEED_E2}.json" \
    > "$OUT/escape_validation.json" 2> "$OUT/escape_validation.err"
) &
PID_G1=\$!

wait "\$PID_G0"
wait "\$PID_G1"
wait "\$PID_TEST" || true
echo "FINISHED: see chemotaxis_validation.json, escape_validation.json and *.log" > "$OUT/stage.txt"
EOF
chmod +x "$OUT/run_all.sh"
nohup sh "$OUT/run_all.sh" > "$OUT/launcher.log" 2>&1 < /dev/null &
echo "launched pid $! -> $OUT"
