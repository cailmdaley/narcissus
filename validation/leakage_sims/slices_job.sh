#!/bin/bash
#SBATCH --partition=pscomp --exclude=n17,n36 --nodes=1 --exclusive --mem=0 --time=03:00:00
# Draw one block a redshift slice at a time, run ShapePipe on it and keep the catalogues.
#   sbatch slices_job.sh BLOCK.json OUT [z0p z0m z1p ...]
# Works on the node's own disks: ShapePipe's work area in memory (/dev/shm), images and software on /scratch.
# As many arms at a time as fit in memory: each takes 7.8 GB per exposure and about 10 GB for its tiles.
# A block that names a table of $K/kit as "counts" has its galaxies corrected to a deep field's counts (`truth.py --counts`).
# A finished arm leaves OUT/<block>/<tile>/<arm>.parquet, and a rerun skips it. $K holds the inputs.
set -eo pipefail
BLOCK=$1; OUT=$2; shift 2
[ $# -gt 0 ] || set -- z0p z0m z1p z1m z2p z2m z3p z3m z4p z4m z5p z5m
KIT=${K:?}; NAME=$(basename "$BLOCK" .json); mkdir -p "$OUT/$NAME"
export K=/scratch/$USER/$SLURM_JOB_ID/kit DRAW=/scratch/$USER/$SLURM_JOB_ID/draw MEM=/dev/shm/$USER-$SLURM_JOB_ID
trap 'rm -rf "$MEM" "$K" "$DRAW"' EXIT
mkdir -p "$K/kit/exp" "$MEM"
echo "$(date -u +%T) $NAME on $(hostname), $(nproc) cores"
for d in lib site narcissus shapepipe results kit/trial kit/stack1-site kit/dark sif; do mkdir -p "$K/$d"; rsync -a --exclude .git "$KIT/$d/" "$K/$d/"; done
grep -o '"rms": {.*' "$BLOCK" | grep -o '"[0-9]\{7\}": \[' | tr -d '": [' > "$MEM/exposures"
while read -r e; do cp "$KIT/kit/exp/$e.npz" "$K/kit/exp/"; done < "$MEM/exposures"
export SP=$K/shapepipe LOCAL=$MEM/sp MEM_MB=${MEM_MB:-260000} BINDS=$(dirname "$K"),$MEM,$KIT,$OUT
cp "$BLOCK" "$K/$NAME.json"; BLOCK=$K/$NAME.json
cd "$K/narcissus/validation/leakage_sims"
COUNTS=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1])).get('counts', ''))" "$BLOCK")
[ -f "$OUT/$NAME/truth.npz" ] || { ./candide.sh python truth.py "$BLOCK" "$MEM/truth.npz" --slices ${COUNTS:+--counts "$KIT/kit/$COUNTS"}; mv "$MEM/truth.npz" "$OUT/$NAME/truth.npz"; }
cp "$OUT/$NAME/truth.npz" "$K/truth.npz"
git -C "$KIT/narcissus" log -1 --format="narcissus %H" > "$OUT/$NAME/commits.txt"; git -C "$KIT/shapepipe" log -1 --format="shapepipe %H" >> "$OUT/$NAME/commits.txt"
echo "galaxies SKiLLS ${COUNTS:+corrected with $COUNTS}" >> "$OUT/$NAME/commits.txt"
tiles=$(grep -o '^{"tiles": \[[^]]*' "$BLOCK" | grep -o '[0-9]\{3\}\.[0-9]\{3\}')
todo=()
for arm in "$@"; do for t in $tiles; do [ -f "$OUT/$NAME/$t/$arm.parquet" ] || { todo+=("$arm"); break; }; done; done
export SHARE=$(python3 -c "print(max(1, int(240 / (7.8 * $(wc -l < "$MEM/exposures") + 10))))")
for ((i = 0; i < ${#todo[@]}; i += SHARE)); do
    arms=("${todo[@]:i:SHARE}")
    rm -rf "$DRAW" "$MEM/sp"
    ./candide.sh python -W ignore draw.py "$BLOCK" "$K/truth.npz" "$K/results/residual_prior.npz" "$DRAW" -j "$(nproc)" --arms "${arms[@]}" | tail -n 1
    echo "$(date -u +%T) ${arms[*]} drawn"
    export SLURM_TMPDIR="$MEM/sp" SLURM_MEM_PER_NODE="$((${MEM_MB:-260000} / SHARE))" SLURM_CPUS_PER_TASK="$(($(nproc) / SHARE))"
    mkdir -p "$SLURM_TMPDIR"
    ulimit -u "$(ulimit -Hu)"
    [ -d "$K/sif/sandbox" ] || APPTAINER_TMPDIR="$SLURM_TMPDIR" apptainer build --sandbox "$K/sif/sandbox" "$K/sif/shapepipe-develop.sif"
    ./candide.sh python -c "import block; block.prepare_shapepipe('$DRAW')"
    HOST_PY=$(ls "$HOME"/.cache/shapepipe/snakemake-*/bin/python 2>/dev/null | head -n 1); HOST_PY=${HOST_PY:-python3}
    printf '%s\n' "${arms[@]}" | xargs -P "$SHARE" -I{} bash -c "PYTHONPATH='$K/narcissus/src' '$HOST_PY' measure.py '$BLOCK' '$DRAW' '{}' > '$DRAW/{}.log' 2>&1; rc=\$?; echo \"\$(date -u +%T) {} exit \$rc: \$(tail -n 1 '$DRAW/{}.log')\"" || true
    df -h /dev/shm | tail -n 1
    mkdir -p "$OUT/$NAME/logs"
    for a in "${arms[@]}"; do cp "$DRAW/runs/$a/logs/sp.log" "$OUT/$NAME/logs/$a.log"; cp "$DRAW/runs/$a/STATUS.json" "$OUT/$NAME/logs/$a.json"; done
    ./candide.sh python slice_catalogues.py "$BLOCK" "$K/truth.npz" "$DRAW" "$OUT/$NAME" --arms "${arms[@]}"
    echo "$(date -u +%T) ${arms[*]} measured"
done
echo "$(date -u +%T) finished"
