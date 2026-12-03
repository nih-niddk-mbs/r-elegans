#!/usr/bin/env bash
# E154 unattended: gradient fit (resumable, up to 3 attempts inside the allowance), then full-protocol validation of the final vector.
# usage: bash scripts/run_e154_unattended.sh TAG GPU INITIAL_SCALE [MINUTES]
set -u
TAG=$1; GPU=$2; LR=$3; MINUTES=${4:-170}
PY=/home/carsonc/miniconda3/envs/r-elegans/bin/python
R=/home/carsonc/r-elegans-results
RUN=$R/settle-map-E152
OUT=$R/gradfit-E154$TAG
mkdir -p "$OUT"
[ -f "$OUT/snapshots.npz" ] || cp "$R/gradfit-E154/snapshots.npz" "$OUT/"
export CUDA_VISIBLE_DEVICES=$GPU
cd /home/carsonc/github/r-elegans || exit 1
echo "code $(git rev-parse --short HEAD) tag $TAG gpu $GPU scale $LR minutes $MINUTES start $(date -Is)" >> "$OUT.log"
START=$SECONDS
for attempt in 1 2 3; do
  LEFT=$(( MINUTES - (SECONDS - START)/60 ))
  [ "$LEFT" -le 0 ] && break
  "$PY" -u -m scripts.gradient_fit fit --run-dir "$RUN" --out-dir "$OUT" --minutes "$LEFT" --lr "$LR" >> "$OUT.log" 2>&1
  CODE=$?
  echo "fit attempt $attempt exit $CODE $(date -Is)" >> "$OUT.log"
  [ "$CODE" -eq 0 ] && break
done
if [ -f "$OUT/best.npz" ]; then
  "$PY" -u -m scripts.gradient_fit validate --run-dir "$RUN" --out-dir "$OUT" --z "$OUT/best.npz" >> "$OUT.validate.log" 2>&1
  echo "validate exit $? $(date -Is)" >> "$OUT.validate.log"
fi
