#!/bin/sh
# 2-hour 2-GPU Live Transition Training inside ONE Single UnifiedNeuromodWorm (NO auto-movies):
#
#   Starts from unified_worm_v1.json (where C12 forage/chemotaxis, L3 swim, and pinned E2 escape all already work!).
#   Keeps z_forage (C12) and z_swim (L3) 100% locked verbatim so chemotaxis & swimming cannot regress.
#
#   GPU 0 (1h + 1h = 2h, sigma0=0.14): stage=escape (seed 301) -> stage=omega (seed 303) -> validate_unified_worm.py
#   GPU 1 (1h + 1h = 2h, sigma0=0.26): stage=escape (seed 302) -> stage=omega (seed 304) -> validate_unified_worm.py
#
# Usage:
#   sh scripts/launch_h31_2h_unified_v2_mbslnx2.sh --dry-run
#   sh scripts/launch_h31_2h_unified_v2_mbslnx2.sh

set -eu
DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then DRY_RUN=1; fi

REPO="${REPO:-$(pwd)}"
PY="${PY:-/home/carsonc/miniconda3/envs/r-elegans/bin/python}"
RESULTS="${RESULTS:-/home/carsonc/r-elegans-results}"
U_INIT="${U_INIT:-$RESULTS/h31-unified-v1-20261221T170921Z/unified_worm_v1.json}"
CORE1="${CORE1:-$RESULTS/h31-core-8h-20261214T035824Z-1495083/CORE-seed1/fit_CORE_h31_seed1.json}"
C12="${C12:-$RESULTS/h31-6h-strict-polish-20261220T155150Z-2357803/C12-chemo-polish/chemotaxis_2d_seed212.json}"
E2="${E2:-$RESULTS/h31-4h-chemo-escape-20261219T215519Z-2255545/E2-escape-polish/rev_sensory_agar_seed194.json}"
O4="${O4:-$RESULTS/h31-6h-strict-polish-20261220T155150Z-2357803/O4-omega-tight/omega_turn_seed214.json}"
L3="${L3:-$RESULTS/h31-8h-bidir-awc-20261219T051336Z-2160818/L3-liq-head-polish/boyle_sensory_liquid_seed174.json}"

OUT="${OUT:-$RESULTS/h31-2h-unified-v2-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
T_ESC="${T_ESC:-3600}"
T_OM="${T_OM:-3600}"
POP="${POP:-128}"

cd "$REPO"
echo "H3.1 2-hour 2-GPU UnifiedNeuromodWorm Live-Transition Run (no auto-movies); output: $OUT"
echo "GPU 0 (1h+1h, sigma0=0.14): esc(301) -> omega(303)"
echo "GPU 1 (1h+1h, sigma0=0.26): esc(302) -> omega(304)"

mkdir -p "$OUT"
{
  echo "git_head: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "git_status:"
  git status --short 2>/dev/null || true
} > "$OUT/preflight.log"

"$PY" - "$U_INIT" "$CORE1" <<'EOF' >> "$OUT/preflight.log" 2>&1
import json, sys, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
devs = [d for d in jax.devices() if d.platform == "gpu"]
assert len(devs) >= 2, f"need 2 GPUs, saw {jax.devices()}"
assert jnp.zeros(1, dtype=jnp.float64).dtype == jnp.float64
d = json.load(open(sys.argv[1]))
assert d["schema"] == "h31_unified_neuromod_worm_v1"
assert len(d["params"]["z_forage"]) == 72
assert len(json.load(open(sys.argv[2]))["candidates"]) >= 1
print("preflight ok: 2x A100 float64, unified_worm_v1.json + CORE1 verified")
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

echo "stage 1: 2h 2-GPU UnifiedNeuromodWorm live transitions (escape -> omega)" > "$OUT/stage.txt"

(
  set -eu
  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_unified_worm.py \
    --unified-init "$U_INIT" --stage escape --popsize "$POP" --sigma0 0.14 --train-seconds "$T_ESC" --seed 301 \
    --out "$OUT/G0-esc" > "$OUT/G0-esc.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/train_unified_worm.py \
    --unified-init "$OUT/G0-esc/unified_v2_escape_seed301.json" --stage omega --popsize "$POP" --sigma0 0.14 --train-seconds "$T_OM" --seed 303 \
    --out "$OUT/G0-om" > "$OUT/G0-om.log" 2>&1

  CUDA_VISIBLE_DEVICES=0 taskset -c 0-31 "$PY" -u scripts/validate_unified_worm.py \
    --core-fit "$CORE1" \
    --forage-json "$C12" --escape-json "$E2" --omega-json "$O4" --swim-json "$L3" \
    --unified-json "$OUT/G0-om/unified_v2_omega_seed303.json" \
    > "$OUT/g0_unified_validation.json" 2> "$OUT/g0_unified_validation.err"
) &
PID_G0=\$!

(
  set -eu
  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_unified_worm.py \
    --unified-init "$U_INIT" --stage escape --popsize "$POP" --sigma0 0.26 --train-seconds "$T_ESC" --seed 302 \
    --out "$OUT/G1-esc" > "$OUT/G1-esc.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/train_unified_worm.py \
    --unified-init "$OUT/G1-esc/unified_v2_escape_seed302.json" --stage omega --popsize "$POP" --sigma0 0.26 --train-seconds "$T_OM" --seed 304 \
    --out "$OUT/G1-om" > "$OUT/G1-om.log" 2>&1

  CUDA_VISIBLE_DEVICES=1 taskset -c 32-63 "$PY" -u scripts/validate_unified_worm.py \
    --core-fit "$CORE1" \
    --forage-json "$C12" --escape-json "$E2" --omega-json "$O4" --swim-json "$L3" \
    --unified-json "$OUT/G1-om/unified_v2_omega_seed304.json" \
    > "$OUT/g1_unified_validation.json" 2> "$OUT/g1_unified_validation.err"
) &
PID_G1=\$!

wait \$PID_G0 \$PID_G1
echo "FINISHED: see g0_unified_validation.json, g1_unified_validation.json and *.log" > "$OUT/stage.txt"
EOF
chmod +x "$OUT/run_all.sh"

nohup sh "$OUT/run_all.sh" > "$OUT/run_all.log" 2>&1 < /dev/null &
echo "Launched PID $! -> $OUT"
echo "Monitor: tail -f $OUT/G0-esc.log $OUT/G1-esc.log"
