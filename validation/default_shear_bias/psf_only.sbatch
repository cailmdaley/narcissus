#!/bin/bash
#SBATCH -J psf-only -p comp,pscomp --exclude=n08,n17,n36 -n1 -c1 --mem=6G -t 1:00:00 --propagate=NONE --chdir=/scratch --nice=100
# SET=... NEW=... OLD=... OUT=... CODE=(the Narcissus checkout that drew SET) sbatch --array=0-99 psf_only.sbatch
# psf_only.py on exposure number SLURM_ARRAY_TASK_ID of the set, 12 minutes each
ulimit -Su hard
mkdir -p $OUT/cache
E=($(ls $SET/images/*/truepsf/*.npz)); F=${E[$SLURM_ARRAY_TASK_ID]}; EXP=$(basename $F .npz); BLOCK=$(basename $(dirname $(dirname $F)))
K=/n17data/cdaley/scratch/psf-leakage-sims
export APPTAINERENV_PYTHONPATH=$CODE/src:$CODE/validation/leakage_sims:$SET/runs/$NEW/shapepipe/src:$K/site
export APPTAINERENV_K=$K APPTAINERENV_JAX_PLATFORMS=cpu APPTAINERENV_MPLCONFIGDIR=$OUT/cache/mpl APPTAINERENV_NUMBA_CACHE_DIR=$OUT/cache/numba APPTAINERENV_MODEL_TMP=$OUT/cache
for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMBA_NUM_THREADS; do export APPTAINERENV_$v=1; done
apptainer exec --cleanenv --bind /n17data,/n08data,/softs $K/sif/shapepipe-develop.sif python -W ignore ${SCRIPT:-$CODE/validation/default_shear_bias/psf_only.py} $SET $NEW $OLD $BLOCK $EXP $OUT/$BLOCK-$EXP.npz $ARGS
