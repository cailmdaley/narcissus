#!/bin/bash
# Draw a block (or half of one) in all four arms, run ShapePipe on them with both choices of the galaxies'
# PSF, and keep the catalogs with every object's true and fitted PSF in $K/results/blocks/NAME.
#   sbatch -p pscomp -n1 -c64 --mem=0 -t 12:00:00 run_block.sh NAME [NAME ...]
# NAME is a file of $K/blocks (plan_blocks.py); the truth is that of its block ($K/truth/NN.npz).
# Code, container and inputs are first copied to the node's disk, which also takes the images. ShapePipe
# works in memory-backed /dev/shm (252 GB, 8.2 GB per exposure), or on the disk above 28 exposures and
# where ON_DISK is set. Its postage stamps, which grow with the number of stars, always go to the disk.
# Half a block takes about 2.5 hours on 64 cores. Run again on the same node, it resumes after the last
# complete ShapePipe run.
FROM=${K:-/n17data/cdaley/scratch/psf-leakage-sims}; J=$(nproc); NODE=/scratch/$USER/$SLURM_JOB_ID
export K=$NODE/K BINDS=$NODE
export SLURM_MEM_PER_NODE=${MEM_MB:-250000}  # what ShapePipe may plan with; the rest holds /dev/shm
MEM=/dev/shm/$USER-$SLURM_JOB_ID
ulimit -Su hard  # ShapePipe's workers can exceed the default 1280 threads per user, after which nothing forks
complete() { [ -e "$1/COMPLETE.json" ]; }
say() { echo "$(date -u +%T) $*"; }
trap 'rm -rf "$MEM" "$NODE/sp"' EXIT
mkdir -p $K/kit/exp $K/kit/dark $K/sif $K/results
if [ ! -d $K/sif/sandbox ]; then
  rsync -a --exclude=.git $FROM/{narcissus,shapepipe,site,lib,blocks} $K/; rsync -a $FROM/kit/{trial,stack1-site} $K/kit/; rsync -a $FROM/kit/dark/inputs $K/kit/dark/
  cp $FROM/sif/shapepipe-develop.sif $K/sif/; cp $FROM/results/residual_prior.npz $K/results/
  APPTAINER_TMPDIR=$NODE apptainer build --sandbox $K/sif/sandbox $K/sif/shapepipe-develop.sif > $NODE/sandbox.log 2>&1
  say "$(hostname): code and container on the node, $(du -sh $K | cut -f1)"
fi
HERE=$K/narcissus/validation/leakage_sims; PY="$HERE/candide.sh python -W ignore"
HOST_PY=$(ls "$HOME"/.cache/shapepipe/snakemake-*/bin/python 2>/dev/null | head -n 1); HOST_PY=${HOST_PY:-python3}
for NAME in "$@"; do
  OUT=$NODE/$NAME; KEEP=$FROM/results/blocks/$NAME; BLOCK=$K/blocks/$NAME.json; TRUTH=$NODE/truth-${NAME:0:2}.npz
  cp $FROM/blocks/$NAME.json $BLOCK; cp -u $FROM/truth/${NAME:0:2}.npz $TRUTH
  EXPS=($(python3 -c "import json; print(*json.load(open('$BLOCK'))['rms'])"))
  [ -z "$ON_DISK" ] && [ ${#EXPS[@]} -le 28 ] && export SLURM_TMPDIR=$MEM || export SLURM_TMPDIR=$NODE/sp
  rm -rf "$SLURM_TMPDIR"; mkdir -p "$OUT" "$SLURM_TMPDIR" "$KEEP"
  for E in ${EXPS[@]}; do cp -n $FROM/kit/exp/$E.npz $K/kit/exp/; done
  if [ ! -e "$OUT/drawn" ]; then
    $PY $HERE/draw.py $BLOCK $TRUTH $K/results/residual_prior.npz $OUT -j $J > $KEEP/draw.log 2>&1 || { say "$NAME drawing failed"; continue; }
    touch "$OUT/drawn"
  fi
  $PY -c "import sys; sys.path.insert(0, '$HERE'); import block; block.prepare_shapepipe('$OUT')"
  say "$NAME drawn, $(du -sh $OUT | cut -f1)"
  for ARM in r0p r0m r9p r9m; do
    for PSF in every_star training_stars; do
      complete $OUT/$PSF/runs/$ARM && continue
      mkdir -p "$OUT/$PSF"
      flag=(); [ "$PSF" = "training_stars" ] && flag=(--galaxies-held-out)
      PYTHONPATH=$K/narcissus/src "$HOST_PY" "$HERE/measure.py" "$BLOCK" "$OUT" "$ARM" --into "$PSF" "${flag[@]}" > "$OUT/$PSF/$ARM.log" 2>&1
      say "$NAME $PSF $ARM exit $?: $(tail -n 1 "$OUT/$PSF/$ARM.log")"
    done
    complete $OUT/every_star/runs/$ARM && complete $OUT/training_stars/runs/$ARM && rm -rf "$OUT/$ARM"  # the arm's images
  done
  for PSF in every_star training_stars; do
    $PY $HERE/collect.py $BLOCK $OUT/$PSF -j $J && mkdir -p $KEEP/$PSF && cp $OUT/$PSF/catalog.h5 $OUT/$PSF/*.log $OUT/$PSF/runs/r0p/run.yaml $KEEP/$PSF/
  done
  [ -e $KEEP/every_star/catalog.h5 ] && [ -e $KEEP/training_stars/catalog.h5 ] || { say "$NAME failed"; continue; }
  cp -r $OUT/truepsf $KEEP/ && say "$NAME kept, $(du -sh $KEEP | cut -f1)" && rm -rf "$OUT"
done
