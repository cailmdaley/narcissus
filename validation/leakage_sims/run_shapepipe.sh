#!/bin/bash
# Run ShapePipe on the four arms of a drawn block inside a Slurm allocation, SHARE at a time (each needs
# about 9 GB of local disk per exposure).
#   run_shapepipe.sh OUT        (OUT as given to draw.py and shapepipe_runs.py)
OUT=$1; K=${K:-/n17data/cdaley/scratch/psf-leakage-sims}; SP=${SP:-$K/shapepipe}
export SLURM_TMPDIR=${LOCAL:-/dev/shm/$USER-sp} SP_PROFILE=candide SP_ALLOC_SHARE=${SHARE:-2} SP_SNAKEMAKE_ENV=/n17data/cdaley/.local/share/uv/tools/snakemake
export SLURM_MEM_PER_NODE=${MEM_MB:-250000}  # what ShapePipe may plan with; the rest holds the memory-backed disk
mkdir -p "$SLURM_TMPDIR"
[ -d $K/sif/sandbox ] || APPTAINER_TMPDIR=$SLURM_TMPDIR apptainer build --sandbox $K/sif/sandbox $K/sif/shapepipe-develop.sif
one() { "$SP/workflow/bin/sp" run --in-allocation -c "$OUT/$1.yaml" > "$OUT/$1.log" 2>&1; rc=$?; echo "$(date -u +%T) $1 exit $rc: $(tail -n 1 "$OUT/$1.log")"; }
export -f one; export SP OUT
printf '%s\n' r0p r0m r9p r9m | xargs -P "$SP_ALLOC_SHARE" -I{} bash -c 'one {}'
