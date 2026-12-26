#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=192 --time=0:30:00
# A twin against its original pair on the galaxies both keep (default_shear_bias/matched.py), in both fits.
#   CLUSTER=trillium sbatch --output=TWIN/logs/matched-%j.out twin_matched.sh TWIN PAIR
T=${1:?twin}; P=${2:?pair}; K=/scratch/cdaley/unions/narcissus N=/scratch/cdaley/unions/narcissus/narcissus
cd $N/validation/default_shear_bias
for R in r-alone r-and-z; do
  echo "=== twin $R against pair $P $R, matched"
  SLURM_CPUS_PER_TASK=32 PYTHONPATH=$N/src:$N/validation/default_shear_bias $K/spv-venv/bin/python -W ignore matched.py "$T" $R $P-$R
done
