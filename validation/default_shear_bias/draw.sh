#!/bin/bash
#SBATCH --partition=comp,pscomp --exclude=n08,n17 --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=30G --time=1:30:00 --array=0-9 --chdir=/scratch
# Draw the fixed set, one pair of tiles per job, each in four shears, without and with cosmic rays.  sbatch draw.sh SET CHECKOUT
# (after `blocks.py SET`). CHECKOUT is the Narcissus that draws; its commit goes to SET/commits.txt.
ulimit -Su hard  # before the first fork: a node allows our user 1,280 processes and threads until then
set -eo pipefail
S=$1; N=$2; B=$(printf %02d "$SLURM_ARRAY_TASK_ID"); K=/n17data/cdaley/scratch/psf-leakage-sims; L=$N/validation/leakage_sims
export APPTAINERENV_PYTHONPATH=$N/src:$L:${SP_SRC:-$K/shapepipe/src}:$K/site APPTAINERENV_K=$K APPTAINERENV_JAX_PLATFORMS=cpu APPTAINERENV_MPLCONFIGDIR=/dev/shm/mpl-$USER
for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS; do export APPTAINERENV_$v=1; done
run() { apptainer exec --cleanenv --bind /n23data1,/n17data,/n08data,/softs,/dev/shm $K/sif/shapepipe-develop.sif python -W ignore "$@"; }
mkdir -p "$S/truth" "$S/bright_stars" "$S/images"
run "$L/truth.py" "$S/blocks/$B.json" "$S/truth/$B.npz" --shears
[[ -f $S/bright_stars/$B.npz ]] || run "$L/bright_stars.py" "$S/blocks/$B.json" "$S/bright_stars/$B.npz"
run "$L/draw.py" "$S/blocks/$B.json" "$S/truth/$B.npz" $K/results/residual_prior.npz "$S/images/$B" --smooth-wings --bright-stars "$S/bright_stars/$B.npz" --delivered $K/../sim-masking/rays/library/cosmic_rays.npz -j "$SLURM_CPUS_PER_TASK"
echo "$B $(git -C "$N" rev-parse HEAD)" >> "$S/commits.txt"
