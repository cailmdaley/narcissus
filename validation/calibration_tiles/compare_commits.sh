#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=192 --time=1:00:00
# Measure pairs in both fits at a new ShapePipe commit and score them against an older one, on the same images.
# The runs NEW-r-and-z and NEW-r-alone must exist (measure.py SET NEW-<run> --config ... --shapepipe CHECKOUT, once).
#   CLUSTER=trillium sbatch --output=SET/logs/compare-%j.out compare_commits.sh SET NEW OLD PAIR [PAIR ...]
S=${1:?set}; NEW=${2:?new}; OLD=${3:?old}; shift 3
H=/scratch/cdaley/unions/narcissus/narcissus/validation/calibration_tiles K=/scratch/cdaley/unions/narcissus
cores=$((192 / (4 * $#))); [ $cores -lt 16 ] && cores=16
for R in r-and-z r-alone; do $H/run_measure.sh "$S" $NEW-$R $cores "$@"; done
tiles=$(for p in "$@"; do awk -F, -v p=$p 'NR==1{for(i=1;i<=NF;i++)c[$i]=i} $c["pair"]==p{print $c["tiles"]}' "$S/pairs.csv"; done)
for R in r-and-z r-alone; do
  echo "=== $NEW-$R against $OLD-$R, pairs $*"
  SLURM_CPUS_PER_TASK=16 $K/score.sh "$S" $NEW-$R --against $OLD-$R --tiles $tiles 2>&1 | grep -v -i warn
done
SIF=${SIF:-$($K/shapepipe/workflow/bin/sp container path)}
for R in r-and-z r-alone; do
  echo "=== PSF of $NEW-$R against $OLD-$R"
  apptainer exec --bind /scratch/cdaley "$SIF" python $H/psf_between.py "$S" $NEW-$R $OLD-$R "$@"
done
