"""Run ShapePipe on pairs of calibration tiles, every pair and shear at once on the cores of one whole node.

    measure.py SET RUN --config CONFIG.yaml --shapepipe CHECKOUT --cores 16 --pairs 000 001 ... [--shears 1p2z ...]     (inside a Slurm job)

Each pair and shear is one `sp run` of two tiles on CORES cores, in the layout `default_shear_bias/score.py` reads:
SET/runs/RUN/out/<pair>_<first tile>_<shear>. A pair already finished is skipped; another call with other
pairs adds them. The first call copies CHECKOUT to SET/runs/RUN/shapepipe and CONFIG to SET/runs/RUN/config.yaml,
and later calls use those. In CONFIG, {pair} and {shear} stand for the job's. A pair without Subaru z
(SET/pairs.csv) is measured in u, g, r and i, without hsc_z_dir (so r + g + z becomes r + g), and not at all where CONFIG
fits r and z alone."""
import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

SHEARS = ("1p2z", "1m2z", "1z2p", "1z2m")
MB_PER_CORE = 3500  # what Snakemake may plan for; the node has 755 GB, with the memory disk in it

LOCAL = Path("/dev/shm") / os.environ["USER"] / "sp"  # the node's memory disk: every sp run's work, and the image unpacked once


def image(run):
    """The sandbox of the run's ShapePipe image on the memory disk, and the image in the cache,
    from ShapePipe's ``workflow/scripts/container.py``."""
    repo = run / "shapepipe"
    scripts = str(repo / "workflow/scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    spec = importlib.util.spec_from_file_location("_sp_container", repo / "workflow/scripts/container.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tag = mod.tag(repo)
    return LOCAL / f"image-{tag}", mod.CACHE / f"shapepipe-{tag}.sif"


def config_for(run, pair, shear, with_z):
    text = (run / "config.yaml").read_text().replace("{pair}", pair).replace("{shear}", shear)
    config = yaml.safe_load(text)
    if not with_z:
        for key in ("photometry", "tractor"):
            if key in config and "bands" in config[key]:
                config[key]["bands"] = ",".join(b for b in config[key]["bands"].split(",") if b != "z")
        config.pop("hsc_z_dir", None)
    return {"machine": "trillium", "shards": {"tmp_reserve_gb": 0}, "container": str(image(run)[0])} | config


def one(run, pair, tiles, shear, with_z, cores):
    from narcissus.measure.shapepipe import run_shapepipe

    images = run.parents[1] / "images" / pair / f"{shear}-rays" / "images"
    out = run / "out" / f"{pair}_{tiles[0]}_{shear}"
    os.environ["SLURM_TMPDIR"] = str(LOCAL / run.name)  # ShapePipe works in SLURM_TMPDIR/sp-<pair>_<tile>_<shear>: one per run
    os.environ["SLURM_MEM_PER_NODE"] = str(cores * MB_PER_CORE)
    run_shapepipe(images / "SP_tiles", images / "SP_exp", tiles, config_for(run, pair, shear, with_z), out, shapepipe=run / "shapepipe")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set", type=Path), p.add_argument("run")
    p.add_argument("--config", type=Path), p.add_argument("--shapepipe", type=Path)
    p.add_argument("--cores", type=int, default=16)
    p.add_argument("--pairs", nargs="+", default=[])
    p.add_argument("--shears", nargs="+", default=SHEARS, choices=SHEARS)
    p.add_argument("--one", nargs=4, help=argparse.SUPPRESS)  # pair, shear, with_z, cores: a single job, in its own process
    a = p.parse_args()
    run = a.set.resolve() / "runs" / a.run
    pairs = {r["pair"]: r for r in csv.DictReader(open(a.set / "pairs.csv"))}
    if a.one:
        pair, shear, with_z, cores = a.one
        one(run, pair, pairs[pair]["tiles"].split(), shear, with_z == "1", int(cores))
        sys.exit()
    if not (run / "run.json").exists():
        (run / "logs").mkdir(parents=True)
        (run / "config.yaml").write_text(a.config.read_text())
        subprocess.run(["rsync", "-a", "--exclude=.git", f"{a.shapepipe.resolve()}/", f"{run}/shapepipe/"], check=True)
        git = lambda *c: subprocess.run(["git", "-C", a.shapepipe, *c], text=True, capture_output=True, check=True).stdout.strip()
        facts = dict(shapepipe=str(a.shapepipe.resolve()), commit=git("rev-parse", "HEAD"), edited=bool(git("status", "--porcelain", "-uno")), tiles=None)
        # Each tile's final_cat keeps the per-exposure PSF columns (HSM_*_PSF_n), as for data: they give the spread of seeing among
        # a galaxy's exposures (pair_facts.py). This adds catalogue columns only.
        mc = run / "shapepipe/workflow/config/cfis_image_sims/config_tile_Mc.ini"
        mc.write_text(mc.read_text().replace("SHAPE_MEASUREMENT_TYPE = ngmix\n", "SHAPE_MEASUREMENT_TYPE = ngmix\n\nSAVE_PSF_DATA = True\n\nN_EPOCH_SLOTS = 12\n", 1))
        facts["per_exposure_psf"] = "SAVE_PSF_DATA" in mc.read_text()
        (run / "run.json").write_text(json.dumps(facts, indent=1))
    cfg = yaml.safe_load((run / "config.yaml").read_text()) or {}
    only_z = bool(cfg.get("hsc_z_dir")) and bool(cfg.get("hsc_z_fit", True)) and not cfg.get("hsc_g_dir")  # r + z: nothing to add without z
    todo = [(pair, shear) for pair in a.pairs for shear in a.shears
            if (pairs[pair]["subaru_z"] == "1" or not only_z)
            and not (run / "out" / f"{pair}_{pairs[pair]['tiles'].split()[0]}_{shear}" / "COMPLETE.json").exists()]
    sandbox, sif = image(run)
    if todo and not sandbox.is_dir():  # several sp runs that unpack the image at once fail
        LOCAL.mkdir(parents=True, exist_ok=True)
        subprocess.run(["apptainer", "build", "--sandbox", sandbox, sif], check=True, capture_output=True,
                       env=os.environ | {"APPTAINER_TMPDIR": str(LOCAL), "APPTAINER_CACHEDIR": str(LOCAL)})
    cores = sorted(os.sched_getaffinity(0))
    free = [cores[i : i + a.cores] for i in range(0, len(cores) - a.cores + 1, a.cores)]

    def claim(pair, shear):
        """Whether this job takes pair and shear: not finished, and not held by another job still in Slurm's queue
        (debug and compute may be given the same pairs). The claim is a file naming the job."""
        if (run / "out" / f"{pair}_{pairs[pair]['tiles'].split()[0]}_{shear}" / "COMPLETE.json").exists():
            return False
        path, me = run / "logs" / f"{pair}_{shear}.claim", os.environ["SLURM_JOB_ID"]
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            other = path.read_text().strip()
            alive = subprocess.run(["/opt/slurm/bin/squeue", "-h", "-j", other], capture_output=True, text=True).stdout.strip()
            if other != me and alive:
                print(f"{pair} {shear}: held by job {other}", flush=True)
                return False
            path.write_text(me)
            return True
        os.write(fd, me.encode()), os.close(fd)
        return True

    def job(task):
        pair, shear = task
        if not claim(pair, shear):
            return
        mine = free.pop()
        with open(run / "logs" / f"{pair}_{shear}-{os.environ['SLURM_JOB_ID']}.out", "w") as log:
            done = subprocess.run([sys.executable, __file__, a.set, a.run, "--one", pair, shear, pairs[pair]["subaru_z"], str(a.cores)],
                                  stdout=log, stderr=log, env=os.environ | {"SLURM_CPUS_PER_TASK": str(a.cores)},
                                  preexec_fn=lambda: os.sched_setaffinity(0, mine))
        free.append(mine)
        print(f"{pair} {shear}: {'done' if done.returncode == 0 else 'FAILED'}", flush=True)

    print(f"{len(todo)} jobs, {len(free)} at a time on {a.cores} cores each", flush=True)
    with ThreadPoolExecutor(len(free)) as pool:
        list(pool.map(job, todo))
