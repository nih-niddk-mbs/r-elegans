#!/bin/sh
# H3.0 electrophysiology fits on mbslnx2: AVL seeds 2 and 3, DVB seed 2, RMD seed 3 (kinetics free), 30 workers each
# (one pass per CMA generation of 30 candidates), 120 of the 128 CPUs. Nothing here reads raw data outside Git:
# AVL/DVB targets are in experiments/jiang_targets_v1.json; RMD needs the bundled preset under R_ELEGANS_DATA_DIR.
# Seed 1 of AVL (finished) and DVB (running) came from the Mac and are not repeated.
set -eu
worm_repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$worm_repo"
worm_python=/home/carsonc/miniconda3/envs/r-elegans/bin/python
export R_ELEGANS_DATA_DIR="${R_ELEGANS_DATA_DIR:-/home/carsonc/r-elegans-data}"
worm_res=${1:-/home/carsonc/r-elegans-results}
worm_preset="$R_ELEGANS_DATA_DIR/processed/parameters/single_compartment_v1.json"
if [ -f "$worm_preset" ]; then
    worm_rmd=1
else
    worm_rmd=0
    echo "Missing $worm_preset (RMD preset): RMD seed 3 will be skipped; AVL and DVB do not need it." >&2
fi
if pgrep -u "$(id -u)" -f 'python.*scripts/(fit_avl2|fit_neuron_class)[.]py' >/dev/null; then
    echo "An H3 fit is already running; nothing started." >&2
    exit 3
fi
JAX_PLATFORMS=cpu "$worm_python" -m pytest -q -p no:cacheprovider tests/test_exp2_channel.py tests/test_ephys_priors.py
export PYTHONPATH=. JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$worm_res/h3-AVL-seed2" "$worm_res/h3-AVL-seed3" "$worm_res/h3-DVB-seed2" "$worm_res/h3-RMD-seed3"
nohup "$worm_python" -u scripts/fit_avl2.py --cls AVL --popsize 30 --gens 30 --workers 30 --seed 2 --out "$worm_res/h3-AVL-seed2" > "$worm_res/h3-AVL-seed2/log.txt" 2>&1 < /dev/null &
echo "AVL seed 2 PID $!"
nohup "$worm_python" -u scripts/fit_avl2.py --cls AVL --popsize 30 --gens 30 --workers 30 --seed 3 --out "$worm_res/h3-AVL-seed3" > "$worm_res/h3-AVL-seed3/log.txt" 2>&1 < /dev/null &
echo "AVL seed 3 PID $!"
nohup "$worm_python" -u scripts/fit_avl2.py --cls DVB --popsize 30 --gens 30 --workers 30 --seed 2 --out "$worm_res/h3-DVB-seed2" > "$worm_res/h3-DVB-seed2/log.txt" 2>&1 < /dev/null &
echo "DVB seed 2 PID $!"
if [ "$worm_rmd" = 1 ]; then
    nohup "$worm_python" -u scripts/fit_neuron_class.py --cls RMD --kinetics --popsize 30 --gens 30 --workers 30 --seed 3 --out "$worm_res/h3-RMD-seed3" > "$worm_res/h3-RMD-seed3/log.txt" 2>&1 < /dev/null &
    echo "RMD seed 3 PID $!"
fi
echo "Expected: about 20 to 30 minutes per fit including JIT (about 35 s per generation after compile); not a hard ceiling"
echo "Logs: $worm_res/h3-*/log.txt"
echo "READ-ONLY report: $worm_python scripts/report_h3_fit.py $worm_res/h3-AVL-seed2/fit_AVL_exp2_seed2.json $worm_res/h3-AVL-seed3/fit_AVL_exp2_seed3.json $worm_res/h3-DVB-seed2/fit_DVB_exp2_seed2.json $worm_res/h3-RMD-seed3/fit_RMD_kin.json"
