#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=192 --time=3:00:00 --account=def-waerbeke
# Redraw the coadds of drawn pairs in some bands (redraw_coadds.sh) on one whole Trillium node, AT_ONCE pairs at a time.
#   CLUSTER=trillium sbatch --output=SET/logs/redraw-%j.out run_redraw.sh SET AT_ONCE "g z" PAIR [PAIR ...]
# A pair already in SET/redraws.txt is skipped. Narcissus is the checkout this script is in, ShapePipe (for its HSC PSF weights and
# its container) the one in $K/shapepipe.
set -o pipefail
S=${1:?set}; AT=${2:?pairs at once}; BANDS=${3:?bands}; shift 3
HERE=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/ Command=/{print $2}')")  # sbatch runs a copy of this script
export N=$(dirname "$(dirname "$HERE")") K=/scratch/cdaley/unions/narcissus
export SIF=$($K/shapepipe/workflow/bin/sp container path) SP_SRC=$K/shapepipe/src
mkdir -p "$S/logs"
(while :; do echo "$(date +%T) $(free -g | awk '/Mem/{print "used", $3, "shared", $5, "available", $7}') GB, /dev/shm $(du -sh /dev/shm 2>/dev/null | cut -f1)"; sleep 30; done) > "$S/logs/memory-$SLURM_JOB_ID.txt" &
todo=(); for p in "$@"; do grep -q "^$p " "$S/redraws.txt" 2>/dev/null || todo+=("$p"); done
cp "$HERE/redraw_coadds.sh" "/dev/shm/redraw_coadds-$SLURM_JOB_ID.sh"  # bash reads a script as it runs it
printf '%s\n' "${todo[@]}" | xargs -P "$AT" -I{} bash -c "/dev/shm/redraw_coadds-$SLURM_JOB_ID.sh $S {} $((192 / AT)) $BANDS > $S/logs/redraw-{}.out 2>&1 && echo {} redrawn || echo {} FAILED"
kill %1
