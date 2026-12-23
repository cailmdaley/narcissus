#!/bin/bash
# Run a command inside the ShapePipe container on Candide with this checkout of Narcissus and JAX beside it.
#   srun --jobid=<job> candide.sh python <script> ...
K=${K:-/n17data/cdaley/scratch/psf-leakage-sims}
export APPTAINERENV_PYTHONPATH=$K/narcissus/src:$K/narcissus/validation/leakage_sims:$K/kit/code/wt-sp-dark/src:$K/site
for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS; do export APPTAINERENV_$v=${T:-1}; done
export APPTAINERENV_K=$K APPTAINERENV_JAX_PLATFORMS=cpu APPTAINERENV_MPLCONFIGDIR=/tmp/mpl-$USER
exec apptainer exec --cleanenv --bind /n17data,/softs,/dev/shm $K/sif/shapepipe-develop.sif "$@"
