#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=192 --time=6:00:00 --account=def-waerbeke
# Draw pairs of calibration tiles on one whole Trillium node, AT_ONCE pairs at a time, each on 192/AT_ONCE cores.
#   CLUSTER=trillium sbatch [--export=SP_SRC=CHECKOUT/src] --output=SET/logs/draw-%j.out run_draw.sh SET AT_ONCE PAIR [PAIR ...]
# SP_SRC (draw_pair.sh) is the ShapePipe whose Subaru PSF model and colour terms the images take, and whose image runs the drawing;
# Trillium's sbatch passes no other variable. The pairs are drawn by the Narcissus checkout this script is in.
# A pair already in SET/commits.txt is skipped. SET/logs/memory-JOB.txt samples the node's memory every 30 s.
set -o pipefail
S=${1:?set}; AT=${2:?pairs at once}; shift 2
HERE=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/ Command=/{print $2}')")  # sbatch runs a copy of this script
export N=$(dirname "$(dirname "$HERE")") K=/scratch/cdaley/unions/narcissus SWARP=/scratch/cdaley/unions/narcissus/bin/swarp
export SP_SRC=${SP_SRC:-$K/shapepipe/src}
export SIF=${SIF:-$("$(dirname "$SP_SRC")/workflow/bin/sp" container path)}
mkdir -p "$S/logs"
(while :; do echo "$(date +%T) $(free -g | awk '/Mem/{print "used", $3, "shared", $5, "available", $7}') GB, /dev/shm $(du -sh /dev/shm 2>/dev/null | cut -f1)"; sleep 30; done) > "$S/logs/memory-$SLURM_JOB_ID.txt" &
todo=(); for p in "$@"; do grep -q "^$p " "$S/commits.txt" 2>/dev/null || todo+=("$p"); done
# bash reads a script as it runs it, and an edit (even a replacement) of draw_pair.sh on /scratch ends a running copy early, with status 0
cp "$HERE/draw_pair.sh" "/dev/shm/draw_pair-$SLURM_JOB_ID.sh"
printf '%s\n' "${todo[@]}" | xargs -P "$AT" -I{} bash -c "/dev/shm/draw_pair-$SLURM_JOB_ID.sh $S {} $((192 / AT)) > $S/logs/draw-{}.out 2>&1 && echo {} drawn || echo {} FAILED"
kill %1
