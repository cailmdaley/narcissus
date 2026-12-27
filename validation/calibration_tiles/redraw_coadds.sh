#!/bin/bash
# Redraw the coadds of a drawn pair in some bands into a folder of their own, from the pair's truth and seeds.
#   redraw_coadds.sh SET PAIR CORES STYLE BAND [BAND ...]   (inside a Slurm job; N, K, SIF and SP_SRC from the environment, see run_redraw.sh)
# STYLE is how the pair was drawn: every-effect (g and z PSF by color, coadds off their WCS by POSITION_ERRORS, as draw_pair.py
# draws) or achromatic (one PSF for every color, no position errors, as half 1 was drawn). With the same truth, seeds and style,
# only what the checkout changed moves.
# The redrawn bands go to SET/images/PAIR/<shear>/bands-<commit>, the commit being this checkout's, beside links to the other
# bands of <shear>/bands, so the folder is a complete set for ShapePipe's band_dirs. z is redrawn only if the pair has Subaru z.
# SET/redraws.txt records the redraw. Bright stars go in only if the pair was drawn with them (SET/bright_stars/PAIR.npz).
set -eo pipefail
S=${1:?set}; P=${2:?pair}; J=${3:?cores}; STYLE=${4:?style}; shift 4
L=$N/validation/leakage_sims; D=$N/validation/default_shear_bias
W=/dev/shm/$USER-redraw-$P
export APPTAINERENV_PYTHONPATH=$N/src:$L:$D:$SP_SRC APPTAINERENV_K=$K APPTAINERENV_JAX_PLATFORMS=cpu APPTAINERENV_MPLCONFIGDIR=/dev/shm/mpl-$USER
export APPTAINERENV_SKILLS="$K/kit/skills/skills_v07Ds_input_part*.feather"
for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS; do export APPTAINERENV_$v=1; done
run() { /usr/bin/time -f "%e s, %M kB peak of one process: $*" apptainer exec --cleanenv --bind /scratch/cdaley/unions/narcissus,/dev/shm "$SIF" python -W ignore "$@"; }
DONOR=$(awk -F, -v p="$P" '$1 == p {print $2}' "$S/donors.csv" 2>/dev/null); DONOR=${DONOR:-254.289}
R=$K/donors/$DONOR; [[ $DONOR == 254.289 ]] && R=$K/donor
has_z=0; grep -q "^$P,[0-9],[^,]*,[0-9]*,1," "$S/pairs.csv" && has_z=1
bands=(); for b in "$@"; do [[ $b == z && $has_z == 0 ]] || bands+=("$b"); done
bright=(); [[ -f $S/bright_stars/$P.npz ]] && bright=(--bright-stars "$S/bright_stars/$P.npz")
case $STYLE in
  every-effect) style=(--position-errors "$(apptainer exec --cleanenv --bind /scratch/cdaley/unions/narcissus "$SIF" python -c \
                  'import json; from narcissus.images.five_band.pipeline import POSITION_ERRORS; print(json.dumps(POSITION_ERRORS))')") ;;
  achromatic) style=(--achromatic) ;;
  *) echo "style is every-effect or achromatic, not $STYLE" >&2; exit 1 ;;
esac
commit=$(git -C "$N" rev-parse --short=7 HEAD)

mkdir -p "$W"
run "$L/draw_coadd.py" "$S/blocks/$P.json" "$S/truth/$P.npz" "$W" --bands "${bands[@]}" --donor "$DONOR" --real "$R" \
    --catalogue "$R/final_cat-$DONOR.hdf5" "${bright[@]}" "${style[@]}" -j "$J"
if [[ " ${bands[*]} " == *" g "* ]]; then
  donor_g=("$R"/calexp-CFIS_*.fits)
  run "$D/hsc_psf.py" --in-place "${donor_g[0]}" "$W"/*/bands/calexp-CFIS_*.fits
fi
if [[ " ${bands[*]} " == *" z "* ]]; then
  run "$D/hsc_psf.py" --in-place "$R/WISHES.$DONOR.z.fits" "$W"/*/bands/WISHES.*.z.fits
fi

for arm in 1p2z 1m2z 1z2p 1z2m; do
  B=$S/images/$P/$arm/bands; new=$B-$commit
  mkdir -p "$new"
  rsync -a "$W/$arm/bands/" "$new/"
  for f in "$B"/*; do [[ -e $new/${f##*/} ]] || ln -s "../bands/${f##*/}" "$new/${f##*/}"; done
done
rm -rf "/dev/shm/$USER-redraw-${P:?}"
echo "$P $(git -C "$N" rev-parse HEAD) ${bands[*]} $STYLE into bands-$commit, ShapePipe $(git -C "$SP_SRC" rev-parse --short=9 HEAD)" >> "$S/redraws.txt"
