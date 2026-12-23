#!/bin/bash
#SBATCH --partition=pscomp --exclude=n17,n36 --nodes=1 --exclusive --mem=0 --time=03:00:00
# Draw one block a redshift slice at a time, run ShapePipe on it and keep the catalogues.
#   sbatch slices_job.sh BLOCK.json OUT ["z0p z0m" "z1p z1m" ...]
# Works on the node's own disks: images and ShapePipe's work area in memory (/dev/shm), software on /scratch.
# A finished pair of arms leaves OUT/<block>/<tile>/<arm>.parquet, and a rerun skips it. $K holds the inputs.
set -eo pipefail
BLOCK=$1; OUT=$2; shift 2
[ $# -gt 0 ] || set -- "z0p z0m" "z1p z1m" "z2p z2m" "z3p z3m" "z4p z4m"
KIT=${K:?}; NAME=$(basename "$BLOCK" .json); mkdir -p "$OUT/$NAME"
export K=/scratch/$USER/$SLURM_JOB_ID/kit MEM=/dev/shm/$USER-$SLURM_JOB_ID
trap 'rm -rf "$MEM" "$K"' EXIT
mkdir -p "$K/sif" "$K/kit/exp" "$MEM"
echo "$(date -u +%T) $NAME on $(hostname), $(nproc) cores"
for d in lib site narcissus shapepipe results kit/trial kit/stack1-site kit/dark sif; do mkdir -p "$K/$d"; rsync -a --exclude .git "$KIT/$d/" "$K/$d/"; done
grep -o '"rms": {.*' "$BLOCK" | grep -o '"[0-9]\{7\}": \[' | tr -d '": [' | while read -r e; do cp "$KIT/kit/exp/$e.npz" "$K/kit/exp/"; done
export SP=$K/shapepipe LOCAL=$MEM/sp SHARE=2 MEM_MB=${MEM_MB:-260000} BINDS=$K,$MEM,$KIT,$OUT
cp "$BLOCK" "$K/$NAME.json"; BLOCK=$K/$NAME.json
cd "$K/narcissus/validation/leakage_sims"
[ -f "$OUT/$NAME/truth.npz" ] || { ./candide.sh python truth.py "$BLOCK" "$MEM/truth.npz" --slices; mv "$MEM/truth.npz" "$OUT/$NAME/truth.npz"; }
cp "$OUT/$NAME/truth.npz" "$K/truth.npz"
for arms in "$@"; do
    read -ra arm <<< "$arms"
    if ls "$OUT/$NAME"/*/"${arm[-1]}.parquet" > /dev/null 2>&1; then echo "$arms: done before"; continue; fi
    rm -rf "$MEM/draw" "$MEM/sp"
    ./candide.sh python -W ignore draw.py "$BLOCK" "$K/truth.npz" "$K/results/residual_prior.npz" "$MEM/draw" -j "$(nproc)" --arms $arms | tail -n 1
    echo "$(date -u +%T) $arms drawn"
    ./candide.sh python shapepipe_runs.py "$BLOCK" "$MEM/draw" --per-image --pixel-psf
    ./run_shapepipe.sh "$MEM/draw"
    ./candide.sh python slice_catalogues.py "$BLOCK" "$K/truth.npz" "$MEM/draw" "$OUT/$NAME" --arms $arms
    for a in $arms; do mkdir -p "$OUT/$NAME/logs"; cp "$MEM/draw/$a.log" "$MEM/draw/runs/$a/STATUS.json" "$OUT/$NAME/logs/" 2> /dev/null && mv "$OUT/$NAME/logs/STATUS.json" "$OUT/$NAME/logs/$a.json"; done
    echo "$(date -u +%T) $arms measured"
done
echo "$(date -u +%T) finished"
