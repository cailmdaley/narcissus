#!/bin/bash
# Draw one pair of calibration tiles in four shears and five bands, on a node's memory disk, then keep what ShapePipe reads.
#   draw_pair.sh SET PAIR CORES          (inside a Slurm job; K, SIF and SWARP from the environment, see run_draw.sh; SP_SRC names
#   the src directory of the ShapePipe checkout whose Subaru PSF model and colour terms the images take, $K/shapepipe/src by default:
#   take the checkout that will measure them)
# SET/blocks/PAIR.json and SET/pairs.csv come from pairs.py. Writes SET/truth/PAIR.npz (unless there), SET/gaia/PAIR/*.npz and
# SET/images/PAIR/<shear>-rays/images/{SP_tiles,SP_exp} (exposures with cosmic rays, which ShapePipe's weightmask masks),
# SET/images/PAIR/<shear>/bands (u, g, i and, if the pair has Subaru z, z with the donor's PSF model) and
# SET/images/PAIR/truepsf. The exposures without cosmic rays are not kept. The u, g, i and z noise and PSF come from a real
# tile, the donor: the pair's row in SET/donors.csv (pair,donor, coadds and final_cat in $K/donors/<donor>), else 254.289 in $K/donor.
set -eo pipefail
S=${1:?set}; P=${2:?pair}; J=${3:?cores}
N=${N:-$(cd "$(dirname "$0")/../.." && pwd)}; L=$N/validation/leakage_sims; D=$N/validation/default_shear_bias
W=/dev/shm/$USER-draw-$P
SP_SRC=${SP_SRC:-$K/shapepipe/src}
export APPTAINERENV_PYTHONPATH=$N/src:$L:$D:$SP_SRC APPTAINERENV_K=$K APPTAINERENV_JAX_PLATFORMS=cpu APPTAINERENV_MPLCONFIGDIR=/dev/shm/mpl-$USER
export APPTAINERENV_SWARP=$SWARP APPTAINERENV_SKILLS="$K/kit/skills/skills_v07Ds_input_part*.feather"
for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS; do export APPTAINERENV_$v=1; done
run() { /usr/bin/time -f "%e s, %M kB peak of one process: $*" apptainer exec --cleanenv --bind /scratch/cdaley/unions/narcissus,/dev/shm "$SIF" python -W ignore "$@"; }
DONOR=$(awk -F, -v p="$P" '$1 == p {print $2}' "$S/donors.csv" 2>/dev/null); DONOR=${DONOR:-254.289}
R=$K/donors/$DONOR; [[ $DONOR == 254.289 ]] && R=$K/donor
bands=(u g i); grep -q "^$P,[0-9],[^,]*,[0-9]*,1," "$S/pairs.csv" && bands+=(z)

mkdir -p "$S/truth" "$S/bright_stars" "$S/gaia/$P" "$W"
[[ -f $S/truth/$P.npz ]] || run "$L/truth.py" "$S/blocks/$P.json" "$S/truth/$P.npz" --shears --bulge-disk  # a pair keeps its first truth
[[ -f $S/bright_stars/$P.npz ]] || run "$L/bright_stars.py" "$S/blocks/$P.json" "$S/bright_stars/$P.npz"
run "$L/draw.py" "$S/blocks/$P.json" "$S/truth/$P.npz" "$K/results/residual_prior.npz" "$W" --delivered "$K/kit/cosmic_rays.npz" --bright-stars "$S/bright_stars/$P.npz" -j "$J"
run "$L/draw_coadd.py" "$S/blocks/$P.json" "$S/truth/$P.npz" "$W" --bands "${bands[@]}" --donor "$DONOR" --real "$R" \
    --catalogue "$R/final_cat-$DONOR.hdf5" --bright-stars "$S/bright_stars/$P.npz" -j "$J"
if [[ " ${bands[*]} " == *" g "* ]]; then
  donor_g=("$R"/calexp-CFIS_*.fits)
  drawn_g=("$W"/*/bands/calexp-CFIS_*.fits)
  if [[ -f ${donor_g[0]} && -f ${drawn_g[0]} ]]; then
    run "$D/hsc_psf.py" --in-place "${donor_g[0]}" "${drawn_g[@]}"
  fi
fi
if [[ " ${bands[*]} " == *" z "* ]]; then
  run "$D/hsc_psf.py" --in-place "$R/WISHES.$DONOR.z.fits" "$W"/*/bands/WISHES.*.z.fits
fi
run "$N/validation/calibration_tiles/gaia_pair.py" "$S/truth/$P.npz" "$S/gaia/$P" --bright-stars "$S/bright_stars/$P.npz"

mkdir -p "$S/images/$P"
rsync -aH "$W"/*-rays "$S/images/$P/"  # one call, so the weights and flags all arms share stay one file
for arm in 1p2z 1m2z 1z2p 1z2m; do rsync -a "$W/$arm/bands" "$S/images/$P/$arm/"; done
rsync -a "$W/truepsf" "$W/arms.txt" "$S/images/$P/"
rm -rf "/dev/shm/$USER-draw-${P:?}"
echo "$P $(git -C "$N" rev-parse HEAD) ${bands[*]} donor $DONOR shapepipe $(git -C "$SP_SRC" rev-parse --short=9 HEAD)" >> "$S/commits.txt"
