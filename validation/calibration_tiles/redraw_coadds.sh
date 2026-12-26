#!/bin/bash
# Redraw the coadds of a drawn pair in some bands, keeping its truth, r exposures, Gaia files and other bands.
#   redraw_coadds.sh SET PAIR CORES BAND [BAND ...]   (inside a Slurm job; N, K, SIF and SP_SRC from the environment, see run_redraw.sh)
# z is redrawn only if the pair has Subaru z. The files replaced move to SET/images/PAIR/<shear>/bands-<commit>, the commit being
# the pair's in SET/commits.txt, and SET/redraws.txt records the redraw. Bright stars go in only if the pair was drawn with them
# (SET/bright_stars/PAIR.npz), so the coadds keep matching the r exposures.
set -eo pipefail
S=${1:?set}; P=${2:?pair}; J=${3:?cores}; shift 3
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
old=$(awk -v p="$P" '$1 == p {print substr($2, 1, 7); exit}' "$S/commits.txt")
bright=(); [[ -f $S/bright_stars/$P.npz ]] && bright=(--bright-stars "$S/bright_stars/$P.npz")

mkdir -p "$W"
run "$L/draw_coadd.py" "$S/blocks/$P.json" "$S/truth/$P.npz" "$W" --bands "${bands[@]}" --donor "$DONOR" --real "$R" \
    --catalogue "$R/final_cat-$DONOR.hdf5" "${bright[@]}" -j "$J"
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

for arm in 1p2z 1m2z 1z2p 1z2m; do
  B=$S/images/$P/$arm/bands; mkdir -p "$B" "$B-${old:?}"
  for f in "$W/$arm/bands"/*; do if [[ -e $B/${f##*/} ]]; then mv "$B/${f##*/}" "$B-$old/"; fi; done
  rsync -a "$W/$arm/bands/" "$B/"
done
rm -rf "/dev/shm/$USER-redraw-${P:?}"
echo "$P $(git -C "$N" rev-parse HEAD) ${bands[*]} redrawn, old in bands-$old, ShapePipe $(git -C "$SP_SRC" rev-parse --short=9 HEAD)" >> "$S/redraws.txt"
