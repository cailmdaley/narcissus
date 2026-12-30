#!/bin/bash
# Draw one pair of calibration tiles in four shears and five bands with every effect (draw_pair.py), on a node's memory disk,
# then keep what ShapePipe reads.
#   draw_pair.sh SET PAIR CORES          (inside a Slurm job; K, SIF and SWARP from the environment, see run_draw.sh; SP_SRC names
#   the src directory of the ShapePipe checkout whose Subaru PSF model and colour terms the images take, $K/shapepipe/src by default:
#   take the checkout that will measure them)
# SET/blocks/PAIR.json comes from pairs.py, and names the ShapePipe commit that SP_SRC must be at. Writes SET/truth/PAIR.npz (unless there),
# SET/bright_stars/PAIR.npz, SET/gaia/PAIR/*.npz, SET/dust/PAIR.fits and SET/images/PAIR/<shear>-rays/images/{SP_tiles,SP_exp}
# (exposures with cosmic rays, which ShapePipe's weightmask masks), SET/images/PAIR/<shear>/bands (those of the
# donor tile, with its PSF model in Subaru g and z) and SET/images/PAIR/truepsf. The exposures without cosmic rays are not kept.
set -eo pipefail
S=${1:?set}; P=${2:?pair}; J=${3:?cores}
N=${N:-$(cd "$(dirname "$0")/../.." && pwd)}
W=/dev/shm/$USER-draw-$P
SP_SRC=${SP_SRC:-$K/shapepipe/src}
export APPTAINERENV_PYTHONPATH=$N/src:$SP_SRC APPTAINERENV_K=$K APPTAINERENV_SWARP=$SWARP APPTAINERENV_JAX_PLATFORMS=cpu
export APPTAINERENV_SHAPEPIPE_COMMIT=$(git -C "$SP_SRC" rev-parse HEAD)
export APPTAINERENV_MPLCONFIGDIR=/dev/shm/mpl-$USER APPTAINERENV_XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMBA_NUM_THREADS; do export APPTAINERENV_$v=1; done
mkdir -p "$W"
/usr/bin/time -f "%e s, %M kB peak of one process" apptainer exec --cleanenv --bind /scratch/cdaley/unions/narcissus,/dev/shm "$SIF" \
  python -W ignore "$N/validation/calibration_tiles/draw_pair.py" "$S" "$P" "$W" "$J"

mkdir -p "$S/images/$P"
rsync -aH "$W"/*-rays "$S/images/$P/"  # one call, so the weights and flags all arms share stay one file
for arm in 1p2z 1m2z 1z2p 1z2m; do
  if [ -d "$W/$arm/bands" ]; then
    rsync -a "$W/$arm/bands" "$S/images/$P/$arm/"
  else
    mkdir -p "$S/images/$P/$arm/bands"
  fi
done
rsync -a "$W/truepsf" "$W/arms.txt" "$S/images/$P/"
rm -rf "/dev/shm/$USER-draw-${P:?}"
echo "$P $(git -C "$N" rev-parse HEAD) $(python3 -c 'import json, sys; b = json.load(open(sys.argv[1])); print(*b["bands"], "donor", b["donor"])' "$S/blocks/$P.json") shapepipe ${APPTAINERENV_SHAPEPIPE_COMMIT:0:9}" >> "$S/commits.txt"
