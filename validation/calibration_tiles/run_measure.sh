#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=192 --time=12:00:00 --account=def-waerbeke
# Measure pairs of calibration tiles on one whole Trillium node (measure.py says how), with the Python of
# $K/venv (uv venv; uv pip install pyyaml numpy pyarrow), since jobs cannot write to /home.
#   CLUSTER=trillium sbatch --output=SET/logs/measure-%j.out run_measure.sh SET RUN CORES PAIR [PAIR ...]
# Start a RUN once on the login node, with no pairs: measure.py SET RUN --config CONFIG.yaml --shapepipe CHECKOUT.
# SET/logs/memory-JOB.txt samples the node's memory every 30 s.
S=${1:?set}; R=${2:?run}; C=${3:?cores}; shift 3
N=/scratch/cdaley/unions/narcissus/narcissus
mkdir -p "$S/logs"
(while :; do echo "$(date +%T) $(free -g | awk '/Mem/{print "used", $3, "shared", $5, "available", $7}') GB, /dev/shm $(du -sh /dev/shm 2>/dev/null | cut -f1)"; sleep 30; done) > "$S/logs/memory-$SLURM_JOB_ID.txt" &
PYTHONPATH=$N/src /scratch/cdaley/unions/narcissus/venv/bin/python "$N/validation/calibration_tiles/measure.py" "$S" "$R" --cores "$C" --pairs "$@"
kill %1
