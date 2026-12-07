#!/bin/bash
# Fetch the exported traces of one experiment from the server and render figures and movies on this Mac. Usage: bash scripts/viz_mac.sh [EXPERIMENT]   (default E198)
# Environment overrides: SERVER, REMOTE, ROOT (data root), PYM (python with numpy, scipy, matplotlib), FETCH=no (skip the copy), FORMAT=gif|mp4, SCALE=common|cell (calcium brightness), ONLY="calcium voltage" (steps: figures carpet calcium voltage network worm; default all), T0, T1, CANDS (candidate ids to compare, besides control)
EXP=${1:-E198}
SERVER=${SERVER:-carsonc@mbslnx2.niddk.nih.gov}
REMOTE=${REMOTE:-/home/carsonc/r-elegans-results/viz-$EXP}
ROOT=${ROOT:-${R_ELEGANS_DATA_DIR:-$HOME/OneDrive/r-elegans}}
PYM=${PYM:-/Users/carsonc/miniconda3/envs/scrna_env/bin/python}
FORMAT=${FORMAT:-mp4}
SCALE=${SCALE:-common}
T0=${T0:-28}
T1=${T1:-46}
CANDS=${CANDS:-e1I0g62i2 e1I0g65i31}
REPO=$(cd "$(dirname "$0")/.." && pwd)
D=$ROOT/viz/$EXP
A=$ROOT/processed/neuron_atlas_v1/neuron_atlas_head.npz

fail() { echo; echo "FAILED at: $*"; exit 1; }
step() { echo; echo "== $*"; }

step "paths"
echo "repo $REPO"; echo "output $D"; echo "python $PYM"
cd "$REPO" || fail "cd to the repository"
[ -x "$PYM" ] || fail "python not found at $PYM (set PYM=...)"
"$PYM" -c "import numpy, scipy, matplotlib" 2>/dev/null || fail "$PYM lacks numpy, scipy or matplotlib"
[ -f "$A" ] || fail "atlas $A is missing; build it with: .venv/bin/python -m scripts.build_neuron_atlas --nwb-dir $ROOT/raw/functional/randi2023_dandi001075_segmentation --out-dir $ROOT/processed/neuron_atlas_v1"
mkdir -p "$D/data" "$D/figs" || fail "creating $D"

if [ "${FETCH:-yes}" != no ]; then
  step "copy traces from $SERVER:$REMOTE (a password prompt may appear)"
  rsync -av -e ssh --include='trace-*.npz' --exclude='*' "$SERVER:$REMOTE/" "$D/data/" || fail "rsync from the server (VPN on? traces exported there with trace_export?)"
fi
N=$(ls "$D"/data/trace-*.npz 2>/dev/null | wc -l | tr -d ' ')
echo "$N trace files in $D/data"
[ "$N" -gt 0 ] || fail "no trace files in $D/data"
"$PYM" -c "import numpy as np, sys; z = np.load(sys.argv[1]); sys.exit(0 if 'indicator' in z.files else 1)" "$D/data/trace-redundant-control.npz" || fail "the traces lack the neuron arrays (indicator): export them again on the server with the current code"

if [ "$FORMAT" = mp4 ]; then
  "$PYM" -c "import imageio_ffmpeg" 2>/dev/null || { step "installing imageio-ffmpeg for mp4"; "$PYM" -m pip install -q imageio-ffmpeg || fail "pip install imageio-ffmpeg (or run with FORMAT=gif)"; }
fi

TRACES="$D/data/trace-redundant-control.npz"
for c in $CANDS; do TRACES="$TRACES $D/data/trace-redundant-$c.npz"; done
FIRST=${CANDS%% *}

want() { [ -z "${ONLY:-}" ] || case " $ONLY " in *" $1 "*) return 0 ;; esac; return 1; }
OPENNAME=calcium-redundant
want calcium || { want voltage && OPENNAME=calcium-redundant-voltage; }

if want figures; then
  step "overview figures, comparison and phase plane"
  "$PYM" -m scripts.render_traces overview "$D"/data/trace-nominal-*.npz "$D"/data/trace-redundant-*.npz --out-dir "$D/figs" || fail "overview"
  "$PYM" -m scripts.render_traces compare "$D"/data/trace-redundant-*.npz --name redundant --out-dir "$D/figs" || fail "compare"
  "$PYM" -m scripts.render_traces phase "$D"/data/trace-redundant-*.npz --name redundant --out-dir "$D/figs" || fail "phase"
fi

if want carpet; then
  step "carpet of all neurons"
  "$PYM" -m scripts.render_neurons carpet "$D/data/trace-redundant-control.npz" "$D/data/trace-redundant-$FIRST.npz" --out-dir "$D/figs" || fail "carpet"
fi

if want calcium; then
  step "calcium-image movie ($FORMAT, scale $SCALE)"
  "$PYM" -m scripts.render_neurons calcium $TRACES --atlas "$A" --name redundant --scale "$SCALE" --t0 "$T0" --t1 "$T1" --format "$FORMAT" --out-dir "$D/figs" || fail "calcium movie"
fi

if want voltage; then
  step "voltage movie ($FORMAT): each cell on its own voltage range"
  "$PYM" -m scripts.render_neurons calcium $TRACES --atlas "$A" --name redundant-voltage --signal voltage --t0 "$T0" --t1 "$T1" --format "$FORMAT" --out-dir "$D/figs" || fail "voltage movie"
fi

if want network; then
  step "network movie ($FORMAT)"
  "$PYM" -m scripts.render_neurons network "$D/data/trace-redundant-$FIRST.npz" --t0 "$T0" --t1 "$T1" --format "$FORMAT" --out-dir "$D/figs" || fail "network movie"
fi

if want worm; then
  step "worm animation ($FORMAT)"
  "$PYM" -m scripts.render_traces animate $TRACES --name redundant-early --t0 "$T0" --t1 "$T1" --format "$FORMAT" --out-dir "$D/figs" || fail "worm animation"
fi

step "done"
ls -la "$D/figs"
if [ "${OPEN:-yes}" != no ]; then
  if [ "$FORMAT" = mp4 ]; then open -a "QuickTime Player" "$D/figs/$OPENNAME.mp4"; else open -a Safari "$D/figs/$OPENNAME.gif"; fi
  open "$D/figs"
fi
