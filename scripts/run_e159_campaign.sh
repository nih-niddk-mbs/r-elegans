#!/usr/bin/env bash
# E159 campaign on both GPUs: state difference, then every dissection stage sharded 0/2 and 1/2, then the summary.
# usage: bash scripts/run_e159_campaign.sh [SECONDS_PER_RUN=90]
PY=/home/carsonc/miniconda3/envs/r-elegans/bin/python
R=/home/carsonc/r-elegans-results
RUN=$R/settle-map-E152
AD=$R/attractors-E155
SEC=${1:-90}
LOG=$R/e159-campaign
cd /home/carsonc/github/r-elegans || exit 1
mkdir -p "$LOG"
echo "code $(git rev-parse --short HEAD) seconds $SEC start $(date -Is)" > "$LOG/campaign.log"
worker() {
  export CUDA_VISIBLE_DEVICES=$1
  if [ "$1" = 0 ]; then
    "$PY" -u -m scripts.state_difference --run-dir "$RUN" --attractor-dir "$AD" > "$LOG/state_difference.log" 2>&1
    echo "state_difference exit $? $(date -Is)" >> "$LOG/campaign.log"
  fi
  for s in decomposition transplant gatetype topk classes neurons; do
    "$PY" -u -m scripts.boundary_campaign --run-dir "$RUN" --attractor-dir "$AD" --stage "$s" --seconds "$SEC" --shard "$1/2" >> "$LOG/gpu$1.log" 2>&1
    echo "stage $s gpu $1 exit $? $(date -Is)" >> "$LOG/campaign.log"
  done
}
worker 0 &
worker 1 &
wait
"$PY" -u -m scripts.boundary_campaign --attractor-dir "$AD" --stage summarize > "$LOG/summary.txt" 2>&1
echo "done $(date -Is)" >> "$LOG/campaign.log"
