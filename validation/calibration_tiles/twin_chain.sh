#!/bin/bash
# Draw, measure in both fits, score and match (twin_matched.sh) a twin made by twin.py, one debug job at a time (debug takes one job per user and
# starts within minutes). Run on a login node, in the background; it waits for each job.
#   twin_chain.sh TWIN PAIR TILE1 TILE2 > TWIN/logs/chain.out 2>&1
T=${1:?twin}; P=${2:?pair}; A=${3:?tile}; B=${4:?tile}
H=/scratch/cdaley/unions/narcissus/narcissus/validation/calibration_tiles K=/scratch/cdaley/unions/narcissus
wait_job() { while squeue -h -j "$1" 2>/dev/null | grep -q .; do sleep 30; done; sacct -j "$1" -n -o JobID,State,Elapsed | head -1; }
submit() { local j; until j=$(cd "$T" && CLUSTER=trillium sbatch --parsable --partition=debug --time=1:00:00 --account=def-sfabbro "$@" 2>/dev/null); do sleep 60; done; echo "$j"; }
cd "$T" && for R in r-and-z r-alone; do PYTHONPATH=$K/narcissus/src $K/venv/bin/python $H/measure.py "$T" $R --config "$T/configs/$R.yaml" --shapepipe $K/shapepipe | tail -1; done
j=$(submit --job-name=twin-draw --output="$T/logs/draw-%j.out" $H/run_draw.sh "$T" 1 "$P"); echo "draw $j"; wait_job "$j"
ls "$T/images/$P/1p2z-rays/images/SP_exp" > /dev/null || exit 1
for R in r-and-z r-alone; do j=$(submit --job-name=twin-$R --output="$T/logs/measure-%j.out" $H/run_measure.sh "$T" $R 48 "$P"); echo "$R $j"; wait_job "$j"; done
cat > "$T/score.sh" <<S
#!/bin/bash
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=192 --time=1:00:00
export SLURM_CPUS_PER_TASK=16 APPTAINERENV_PYTHONPATH=$K/narcissus/src APPTAINERENV_K=$K; cd $K/narcissus
apptainer exec --bind /scratch/cdaley ~/.cache/shapepipe/shapepipe-env-92de3d17f7a8.sif python validation/calibration_tiles/pair_facts.py $T $P | grep -v "^$P-"
apptainer exec --bind /scratch/cdaley ~/.cache/shapepipe/shapepipe-env-92de3d17f7a8.sif python -W ignore validation/calibration_tiles/psf_fidelity.py $T $P $T/runs/r-alone --per-chip 25
for R in r-and-z r-alone; do echo "=== twin \$R against pair $P \$R"; $K/score.sh $T \$R --against $P-\$R --tiles $A $B --by snr 2>&1 | grep -v -i warn; done
$H/twin_matched.sh $T $P
S
chmod +x "$T/score.sh"; j=$(submit --job-name=twin-score --output="$T/logs/score-%j.out" "$T/score.sh"); wait_job "$j"; cat "$T/logs/score-$j.out"
