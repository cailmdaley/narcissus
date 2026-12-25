"""Run ShapePipe on one drawn arm of a leakage-sim block, on the host inside a Slurm allocation.

    measure.py BLOCK.json OUT ARM [--into NAME] [--galaxies-held-out]

Requires only stdlib and PyYAML on the host (delegates to `narcissus.measure.shapepipe.run_shapepipe`).
Run `block.prepare_shapepipe(OUT)` beforehand to write the empty Gaia star and binary catalogs.
"""
import argparse
import json
import os
from pathlib import Path

from narcissus.measure.shapepipe import run_shapepipe


def run_arm(block_path, out, arm, *, into="", held_out=False, shapepipe=None):
    """Run ShapePipe on one drawn arm via `narcissus.measure.shapepipe.run_shapepipe`."""
    k_dir = os.environ.get("K", "/n17data/cdaley/scratch/psf-leakage-sims")
    cfg = json.loads(Path(block_path).read_text())
    out = Path(out).resolve()
    images = out / arm / "images"
    config = dict(
        machine="candide",
        container=f"{k_dir}/sif/sandbox",
        outputs=dict(run_dir=str(out / into / "work" / arm)),
        shards=dict(publish_exp=True),
        clean=True,
        persist_exp=["psf_model"],
        psf_model="psfex",
        psfex_reg_prior="rung2_nonaffine",
        gaia_star_cat=str(out / "no_stars.npz"),
        gaia_binary_cat=str(out / "no_binaries.npz"),
        ngmix_backend="numba",
        pythonpath=f"{k_dir}/kit/stack1-site:{k_dir}/site",
        apptainer_args=f"--bind {out},{k_dir} --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1",
    )
    if held_out:
        config["psf_galaxies_held_out"] = True
    return run_shapepipe(
        images / "SP_tiles",
        images / "SP_exp",
        cfg["tiles"],
        config,
        out / into / "runs" / arm,
        shapepipe=shapepipe or f"{k_dir}/shapepipe",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("block", type=Path), p.add_argument("out", type=Path), p.add_argument("arm")
    p.add_argument("--into", default="", metavar="NAME")
    p.add_argument("--galaxies-held-out", action="store_true")
    p.add_argument("--shapepipe", type=Path)
    a = p.parse_args()
    run_arm(a.block, a.out, a.arm, into=a.into, held_out=a.galaxies_held_out, shapepipe=a.shapepipe)
