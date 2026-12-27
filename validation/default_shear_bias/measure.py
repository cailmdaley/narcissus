"""Measure the fixed simulated tiles with a ShapePipe checkout and a run config, and score the shear bias.

    measure.py SET RUN --shapepipe CHECKOUT --config CONFIG.yaml [--against RUN2] [--tiles 8] [--sbatch OPTIONS] [--allocation JOBID]

Submits one Slurm job per pair of tiles and shear, then one that writes SET/runs/RUN/score.txt (`score.py`).
The same command again resubmits what is missing, or only scores when nothing is. CONFIG holds ShapePipe
settings alone; the paths of the r images are filled in here, and in CONFIG's own paths {pair} and {shear}
stand for the job's, as in hsc_z_dir: /path/{pair}/{shear}. The checkout is copied when a run starts, so
editing it afterwards changes nothing. `--tiles` takes the first so many tiles of the set; a later call
without it adds the rest. `--sbatch "--cpus-per-task=8 --mem=60G"` changes what each job asks for.
`--allocation` does it all in one step on every core of a Slurm allocation that exists, instead of new jobs,
and returns when it ends.

SET holds blocks/NAME.json, truth/NAME.npz and images/NAME/<shear>/images/{SP_tiles,SP_exp}, one per block
(README.md says how they are drawn). `exposure_masking: weightmask` in CONFIG takes the images with cosmic
rays, <shear>-rays."""
import argparse
import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
SHEARS = ("1p2z", "1m2z", "1z2p", "1z2m")
CORES = 4  # small jobs fill the queue's gaps; one takes 3 to 4 hours on a full node
# Slurm counts cores only, and masking an exposure in several jobs at once fills a node of 125 GB: n03, n08, n09, n17.
SLURM = ["--partition=comp,pscomp", "--exclude=n03,n08,n09,n17", "--nodes=1", "--ntasks=1", "--chdir=/scratch"]
DISK = "--tmp=1000000"  # a job fills up to 110 GB, which Slurm does not count: ten of them overflow a node of 894 GB, n29 to n35


def tasks(run):
    """(block, pair of tiles, shear) of every job, in a fixed order."""
    out = []
    for block in sorted((run.parents[1] / "blocks").glob("*.json")):
        tiles = json.loads(block.read_text())["tiles"]
        out += [(block.stem, tiles[i : i + 2]) for i in range(0, len(tiles), 2)]
    limit = json.loads((run / "run.json").read_text())["tiles"]
    return [(b, t, s) for b, t in (out[: limit // 2] if limit else out) for s in SHEARS]


def outdir(run, task):
    block, tiles, shear = task
    return run / "out" / f"{block}_{tiles[0]}_{shear}"


def measure(run, number):
    """One job: ShapePipe on two tiles under one shear."""
    from narcissus.measure.shapepipe import run_shapepipe

    block, tiles, shear = task = tasks(run)[number]
    config = yaml.safe_load((run / "config.yaml").read_text().replace("{pair}", block).replace("{shear}", shear)) or {}
    rays = "-rays" if config.get("exposure_masking") == "weightmask" else ""  # only weightmask finds cosmic rays
    images = run.parents[1] / "images" / block / f"{shear}{rays}" / "images"
    os.environ["SLURM_TMPDIR"] = f"/scratch/{os.environ['USER']}/{os.environ['SLURM_JOB_ID']}/{run.name}"
    os.environ["SLURM_MEM_PER_NODE"] = str(int(os.environ["SLURM_CPUS_PER_TASK"]) * 16000)  # a shape fit reserves up to 14 GB and uses 0.7: let the cores be the limit
    run_shapepipe(images / "SP_tiles", images / "SP_exp", tiles, {"machine": "candide"} | config, outdir(run, task), shapepipe=run / "shapepipe")


def missing(run):
    return [i for i, t in enumerate(tasks(run)) if not (outdir(run, t) / "COMPLETE.json").exists()]


def fill(run, against):
    """On a node: every missing job, as many at a time as fit in this step's cores, then the scores."""
    cores = sorted(os.sched_getaffinity(0))
    free = [cores[i : i + CORES] for i in range(0, len(cores) - CORES + 1, CORES)]

    def one(number):
        mine = free.pop()
        with open(run / f"logs/{number}-{os.environ['SLURM_JOB_ID']}.out", "w") as log:
            subprocess.run([sys.executable, __file__, run.parents[1], run.name, "--job", str(number)], stdout=log, stderr=log,
                           env=os.environ | {"SLURM_CPUS_PER_TASK": str(CORES)}, preexec_fn=lambda: os.sched_setaffinity(0, mine))
        free.append(mine)

    with ThreadPoolExecutor(len(free)) as pool:
        list(pool.map(one, missing(run)))
    with open(run / "score.txt", "w") as out:
        subprocess.run([sys.executable, HERE / "score.py", run.parents[1], run.name, *against], stdout=out, stderr=out, env=os.environ | {"SLURM_CPUS_PER_TASK": "8"})


def environment(run):
    """A job's first line. Every job shares matplotlib's font cache, which takes minutes to build."""
    return f"ulimit -Su hard; export PYTHONPATH={os.environ.get('PYTHONPATH', '')} MPLCONFIGDIR={run.parents[1]}/matplotlib"


def sbatch(run, name, options, *command):
    script = f"#!/bin/bash\n{environment(run)}\nexec {sys.executable} {' '.join(map(str, command))}\n"
    done = subprocess.run(["sbatch", "--parsable", f"--job-name={name}", *SLURM, *options], input=script, text=True, capture_output=True, check=True)
    return done.stdout.strip().split(";")[0]


def submit(run, a):
    if not (run / "run.json").exists():
        (run / "logs").mkdir(parents=True)
        (run / "config.yaml").write_text(a.config.read_text())
        subprocess.run(["rsync", "-a", "--exclude=.git", f"{a.shapepipe.resolve()}/", f"{run}/shapepipe/"], check=True)
        git = lambda *c: subprocess.run(["git", "-C", a.shapepipe, *c], text=True, capture_output=True, check=True).stdout.strip()
        facts = dict(shapepipe=str(a.shapepipe.resolve()), commit=git("rev-parse", "HEAD"), edited=bool(git("status", "--porcelain", "-uno")))
    else:
        facts = json.loads((run / "run.json").read_text())
    (run / "run.json").write_text(json.dumps(facts | dict(tiles=a.tiles), indent=1))
    names = subprocess.run(["squeue", "--me", "-h", "-r", "-t", "PD,CF,R,S", "-o", "%j"], text=True, capture_output=True, check=True).stdout.split()
    name = f"{run.parents[1].name}-{run.name}"
    if f"tiles-{name}" in names:
        sys.exit(f"{run.name} is still running; its jobs are called tiles-{name}")
    against = ["--against", a.against] if a.against else []
    if a.allocation:
        command = [sys.executable, HERE / "measure.py", a.set, run.name, *against, "--fill"]
        step = ["srun", f"--jobid={a.allocation}", "--overlap", "--cpu-bind=none", "--nodes=1", "--ntasks=1", "--mem=0", f"--job-name=tiles-{name}", "--chdir=/scratch"]
        with open(run / "logs/fill.out", "w") as log:
            subprocess.run([*step, "bash", "-c", f"{environment(run)}; exec {' '.join(map(str, command))}"], stdout=log, stderr=log, stdin=subprocess.DEVNULL)
        return print(f"{len(tasks(run)) - len(missing(run))} of {len(tasks(run))} pairs of tiles are measured; scores in {run}/score.txt")
    todo, after = missing(run), []
    if todo:
        job = sbatch(run, f"tiles-{name}", [f"--array={','.join(map(str, todo))}", f"--cpus-per-task={CORES}", "--mem=30G", "--time=7:00:00", DISK,
                                                f"--output={run}/logs/%a-%A.out", *shlex.split(a.sbatch)], HERE / "measure.py", a.set, run.name, "--job", "$SLURM_ARRAY_TASK_ID")
        after = [f"--dependency=afterany:{job}"]
        print(f"job {job}: {len(todo)} pairs of tiles")
    job = sbatch(run, f"score-{name}", [*after, "--cpus-per-task=8", "--mem=40G", "--time=2:00:00", f"--output={run}/score.txt"],
                 HERE / "score.py", a.set, run.name, *against)
    print(f"job {job} writes {run}/score.txt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set", type=lambda s: Path(s).resolve(), help="its folder; jobs start in /scratch, so the path is made absolute"), p.add_argument("run")
    p.add_argument("--shapepipe", type=Path), p.add_argument("--config", type=Path)
    p.add_argument("--against", help="the run to compare with, usually the accepted default's")
    p.add_argument("--tiles", type=int)
    p.add_argument("--sbatch", default="", help="more sbatch options for the jobs that run ShapePipe")
    p.add_argument("--allocation", help="Slurm job to run in")
    p.add_argument("--job", type=int, help=argparse.SUPPRESS), p.add_argument("--fill", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    run = a.set / "runs" / a.run
    if a.job is not None:
        measure(run, a.job)
    elif a.fill:
        fill(run, ["--against", a.against] if a.against else [])
    else:
        submit(run, a)
