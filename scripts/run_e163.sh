#!/usr/bin/env bash
# E163 unattended: gradient fit of the RMDR latch with retry (resumable), validation checkpoints inside the fit.
# usage: bash scripts/run_e163.sh TAG GPU LR MAX_STEP [MINUTES=180] [START_WEIGHT=1] [RUN_WEIGHT=1]
set -u
TAG=$1; GPU=$2; LR=$3; MS=$4; MINUTES=${5:-180}; SW=${6:-1}; RW=${7:-1}
PY=/home/carsonc/miniconda3/envs/r-elegans/bin/python
R=/home/carsonc/r-elegans-results
OUT=$R/latch-E163$TAG
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=$GPU
cd /home/carsonc/github/r-elegans || exit 1
echo "code $(git rev-parse --short HEAD) tag $TAG gpu $GPU lr $LR max_step $MS minutes $MINUTES start_weight $SW run_weight $RW start $(date -Is)" >> "$OUT.log"
START=$SECONDS
for attempt in 1 2 3; do
  LEFT=$(( MINUTES - (SECONDS - START)/60 ))
  [ "$LEFT" -le 0 ] && break
  "$PY" -u -m scripts.latch_fit --run-dir "$R/settle-map-E152" --out-dir "$OUT" --snapshots "$R/gradfit-E154m/snapshots.npz" --minutes "$LEFT" --lr "$LR" --max-step "$MS" --start-weight "$SW" --run-weight "$RW" >> "$OUT.log" 2>&1
  CODE=$?
  echo "fit attempt $attempt exit $CODE $(date -Is)" >> "$OUT.log"
  [ "$CODE" -eq 0 ] && break
done
