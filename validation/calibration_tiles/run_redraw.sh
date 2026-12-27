#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=192 --time=3:00:00 --account=def-waerbeke
# Redraw the coadds of drawn pairs in some bands (redraw_coadds.sh) on one whole Trillium node, AT_ONCE pairs at a time.
#   CLUSTER=trillium sbatch [--export=SP_SRC=CHECKOUT/src] --output=SET/logs/redraw-%j.out run_redraw.sh SET AT_ONCE STYLE "g z" PAIR [PAIR ...]
# STYLE is every-effect or achromatic (see redraw_coadds.sh). Narcissus is the checkout this script is in; SP_SRC is the ShapePipe
# whose Subaru PSF model the coadds take and whose image runs the drawing ($K/shapepipe/src by default): take the one the pair
# was drawn with. A pair already redrawn by this commit (SET/redraws.txt) is skipped.
set -o pipefail
S=${1:?set}; AT=${2:?pairs at once}; STYLE=${3:?style}; BANDS=${4:?bands}; shift 4
HERE=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/ Command=/{print $2}')")  # sbatch runs a copy of this script
export N=$(dirname "$(dirname "$HERE")") K=/scratch/cdaley/unions/narcissus
export SP_SRC=${SP_SRC:-$K/shapepipe/src}
export SIF=${SIF:-$("$(dirname "$SP_SRC")/workflow/bin/sp" container path)}
commit=$(git -C "$N" rev-parse --short=7 HEAD)
mkdir -p "$S/logs"
(while :; do echo "$(date +%T) $(free -g | awk '/Mem/{print "used", $3, "shared", $5, "available", $7}') GB, /dev/shm $(du -sh /dev/shm 2>/dev/null | cut -f1)"; sleep 30; done) > "$S/logs/memory-$SLURM_JOB_ID.txt" &
todo=(); for p in "$@"; do grep -q "^$p .* into bands-$commit," "$S/redraws.txt" 2>/dev/null || todo+=("$p"); done
cp "$HERE/redraw_coadds.sh" "/dev/shm/redraw_coadds-$SLURM_JOB_ID.sh"  # bash reads a script as it runs it
printf '%s\n' "${todo[@]}" | xargs -P "$AT" -I{} bash -c "/dev/shm/redraw_coadds-$SLURM_JOB_ID.sh $S {} $((192 / AT)) $STYLE $BANDS > $S/logs/redraw-{}.out 2>&1 && echo {} redrawn || echo {} FAILED"
kill %1
