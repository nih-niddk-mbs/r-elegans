#!/bin/sh
# 10-hour 2-GPU Polish + MOV-04 Omega Turn Campaign on mbslnx2.niddk.nih.gov (NO automatic movies):
#
#   Stage 1 (0-2h, short polish on both GPUs in parallel):
#     GPU 0 — C8-chemo-13d     (2.0h, seed 201): Exact warm-start from promoted C6-steer-11d (seed191) with
#                                                --freeze-crawl-smooth (13/68 free: 11 AWC/RIA/head + muscle_slope
#                                                + release_slope_mV; 55 crawl frozen), gentle sigma0=0.12, --steer-priority.
#                                                Eliminates muscle_slope=0.0615 stiffness (repro_diff->0, dt/2<0.15 mm).
#     GPU 1 — E3-escape-polish (2.0h, seed 204): Exact warm-start from promoted E2-escape-polish (seed194, 9/13,
#                                                -0.332 BL/s, -0.987 wave) with 67/67 free (0 fixed), sigma0=0.15
#                                                to shave rest0 (0.0222->0.02) & lift head_brms (0.235->0.25) -> 13/13!
#                                                Validates E3 immediately to escape_validation.json.
#
#   Stage 2 (2-10h, longer run on both GPUs in parallel):
#     GPU 0 — C9-chemo-68d     (4.0h, seed 202): Exact warm-start from C8, ALL 68/68 free (0 fixed), sigma0=0.10.
#             C10-chemo-tight  (4.0h, seed 203): Exact warm-start from C9, ALL 68/68 free (0 fixed), sigma0=0.06.
#                                                Validates C8, C9 & C10 to chemotaxis_validation.json (target 9/9!).
#     GPU 1 — O1-omega-riv     (3.0h, seed 205): NEW SKILL MOV-04 Omega Turn / Deep Reorientation (Gray 2005; Cook 2019:
#                                                RIVL/R -> SMDVL/R, c=5 [s=+1], g=10; 0 pA motor/command). Warm-starts
#                                                from promoted R2-head_active (12/12 forward crawler), 63/63 free (0 fixed).
#             O2-omega-polish  (5.0h, seed 206): Exact warm-start from O1, 63/63 free (0 fixed), sigma0=0.18.
#                                                Validates O1 & O2 to omega_validation.json.
#
# All 194 H3.1 CORE single-cell params, Bridge v3, 2,921 Fenyves signed edges, Wang 2024 NMJ signs,
# bias_pA = 0.0, and SI Lighthill agar body mechanics remain 100% frozen.
#
# Usage:
#   sh scripts/launch_h31_10h_polish_omega_mbslnx2.sh --dry-run
#   sh scripts/launch_h31_10h_polish_omega_mbslnx2.sh

set -eu
DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then DRY_RUN=1; fi

REPO="${REPO:-$(pwd)}"
PY="${PY:-/home/carsonc/miniconda3/envs/r-elegans/bin/python}"
RESULTS="${RESULTS:-/home/carsonc/r-elegans-results}"
CORE1="${CORE1:-$RESULTS/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json}"
C6_CHEMO="${C6_CHEMO:-$RESULTS/h31-4h-chemo-escape-20261219T215519Z-2255545/C6-steer-11d/chemotaxis_2d_seed191.json}"
E2_ESCAPE="${E2_ESCAPE:-$RESULTS/h31-4h-chemo-escape-20261219T215519Z-2255545/E2-escape-polish/rev_sensory_agar_seed194.json}"
R2_AGAR="${R2_AGAR:-$RESULTS/h31-bio-agar-2h-20261217T184627Z-1906317/R2-head_active/bio_agar_head_active_seed112.json}"

OUT="${OUT:-$RESULTS/h31-10h-polish-omega-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
T_C8="${T_C8:-7200}"
T_C9="${T_C9:-14400}"
T_C10="${T_C10:-14400}"
T_E3="${T_E3:-7200}"
T_O1="${T_O1:-10800}"
T_O2="${T_O2:-18000}"
POP="${POP:-128}"
SEED_C8="${SEED_C8:-201}"
SEED_C9="${SEED_C9:-202}"
SEED_C10="${SEED_C10:-203}"
SEED_E3="${SEED_E3:-204}"
SEED_O1="${SEED_O1:-205}"
SEED_O2="${SEED_O2:-206}"

cd "$REPO"
echo "H3.1 10-hour 2-GPU Polish + MOV-04 Omega Turn Campaign (no auto-movies); output: $OUT"
echo "GPU 0 (2h+4h+4h): C8-chemo-13d ($SEED_C8) -> C9-chemo-68d ($SEED_C9) -> C10-chemo-tight ($SEED_C10)"
echo "GPU 1 (2h+3h+5h): E3-escape-polish ($SEED_E3) -> O1-omega-riv ($SEED_O1) -> O2-omega-polish ($SEED_O2)"

mkdir -p "$OUT"
{
  echo "git_head: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_status:"
  git status --short 2>/dev/null || true
} > "$OUT/preflight.log"

"$PY" - "$CORE1" "$C6_CHEMO" "$E2_ESCAPE" "$R2_AGAR" <<'EOF' >> "$OUT/preflight.log" 2>&1
import json, sys, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
devs = [d for d in jax.devices() if d.platform == "gpu"]
assert len(devs) >= 2, f"need 2 GPUs, saw {jax.devices()}"
assert jnp.zeros(1, dtype=jnp.float64).dtype == jnp.float64
c1, c6, e2, r2 = sys.argv[1:5]
assert len(json.load(open(c1))["candidates"]) >= 1
assert len(json.load(open(c6))["candidates"][0]["z"]) == 68
assert len(json.load(open(e2))["candidates"][0]["z"]) == 67
assert len(json.load(open(r2))["candidates"][0]["z"]) == 63
print("preflight ok: 2x A100 float64, all 4 parents (CORE1, C6_CHEMO, E2_ESCAPE, R2_AGAR) verified")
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

echo "stage 1: 10h 2-GPU (GPU0: C8->C9->C10 chemotaxis polish; GPU1: E3 escape polish -> O1->O2 omega turn)" > "$OUT/stage.txt"

# GPU 0 pipeline: C8 (13-D stiffness removal, 2h) -> C9 (68-D, 4h) -> C10 (68-D tight, 4h) -> validate ALL 3
(
  set -eu
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_chemotaxis_2d.py \
    --init-from "$C6_CHEMO" --init-mode exact --ria-compartments --awc-steering --freeze-crawl-smooth --steer-priority \
    --plume-mode awc_benzaldehyde --src-x-mm 2.6 --src-y-mm 1.6 --peak-um 4.0 --width-mm 1.8 --chemo-tonic-min 0.50 \
    --popsize "$POP" --sigma0 0.12 --train-seconds "$T_C8" --seed "$SEED_C8" \
    --out "$OUT/C8-chemo-13d" > "$OUT/C8-chemo-13d.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_chemotaxis_2d.py \
    --init-from "$OUT/C8-chemo-13d/chemotaxis_2d_seed${SEED_C8}.json" --init-mode exact \
    --ria-compartments --awc-steering --steer-priority \
    --plume-mode awc_benzaldehyde --src-x-mm 2.6 --src-y-mm 1.6 --peak-um 4.0 --width-mm 1.8 --chemo-tonic-min 0.50 \
    --popsize "$POP" --sigma0 0.10 --train-seconds "$T_C9" --seed "$SEED_C9" \
    --out "$OUT/C9-chemo-68d" > "$OUT/C9-chemo-68d.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_h31_chemotaxis_2d.py \
    --init-from "$OUT/C9-chemo-68d/chemotaxis_2d_seed${SEED_C9}.json" --init-mode exact \
    --ria-compartments --awc-steering --steer-priority \
    --plume-mode awc_benzaldehyde --src-x-mm 2.6 --src-y-mm 1.6 --peak-um 4.0 --width-mm 1.8 --chemo-tonic-min 0.50 \
    --popsize "$POP" --sigma0 0.06 --train-seconds "$T_C10" --seed "$SEED_C10" \
    --out "$OUT/C10-chemo-tight" > "$OUT/C10-chemo-tight.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/validate_h31_chemotaxis_2d.py \
    "$OUT/C8-chemo-13d/chemotaxis_2d_seed${SEED_C8}.json" \
    "$OUT/C9-chemo-68d/chemotaxis_2d_seed${SEED_C9}.json" \
    "$OUT/C10-chemo-tight/chemotaxis_2d_seed${SEED_C10}.json" \
    > "$OUT/chemotaxis_validation.json" 2> "$OUT/chemotaxis_validation.err"
) &
PID_G0=\$!

# GPU 1 pipeline: E3 escape polish (2h) + validate -> O1 omega turn (3h) -> O2 omega polish (5h) + validate
(
  set -eu
  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_bidir_agar.py \
    --mode rev_sensory --init-from "$E2_ESCAPE" --init-mode exact --decouple-avb-gap \
    --chemo-tonic-min 0.50 --popsize "$POP" --sigma0 0.15 --train-seconds "$T_E3" --seed "$SEED_E3" \
    --out "$OUT/E3-escape-polish" > "$OUT/E3-escape-polish.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/validate_h31_bidir_agar.py \
    "$OUT/E3-escape-polish/rev_sensory_agar_seed${SEED_E3}.json" \
    > "$OUT/escape_validation.json" 2> "$OUT/escape_validation.err"

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_omega_turn.py \
    --init-from "$R2_AGAR" --riv-pA 20.0 --t-on-s 4.0 --t-off-s 6.0 --peak-um 5.0 --chemo-tonic-min 0.50 \
    --popsize "$POP" --sigma0 0.35 --train-seconds "$T_O1" --seed "$SEED_O1" \
    --out "$OUT/O1-omega-riv" > "$OUT/O1-omega-riv.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_h31_omega_turn.py \
    --init-from "$OUT/O1-omega-riv/omega_turn_seed${SEED_O1}.json" \
    --riv-pA 20.0 --t-on-s 4.0 --t-off-s 6.0 --peak-um 5.0 --chemo-tonic-min 0.50 \
    --popsize "$POP" --sigma0 0.18 --train-seconds "$T_O2" --seed "$SEED_O2" \
    --out "$OUT/O2-omega-polish" > "$OUT/O2-omega-polish.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/validate_h31_omega_turn.py \
    "$OUT/O1-omega-riv/omega_turn_seed${SEED_O1}.json" \
    "$OUT/O2-omega-polish/omega_turn_seed${SEED_O2}.json" \
    > "$OUT/omega_validation.json" 2> "$OUT/omega_validation.err"
) &
PID_G1=\$!

wait \$PID_G0 \$PID_G1 \$PID_TEST
echo "FINISHED: see chemotaxis_validation.json, escape_validation.json, omega_validation.json and *.log" > "$OUT/stage.txt"
EOF
chmod +x "$OUT/run_all.sh"

nohup sh "$OUT/run_all.sh" > "$OUT/run_all.log" 2>&1 < /dev/null &
echo "Launched PID $! -> $OUT"
echo "Monitor: tail -f $OUT/C8-chemo-13d.log $OUT/E3-escape-polish.log"
