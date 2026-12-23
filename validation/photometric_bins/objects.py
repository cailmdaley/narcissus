"""One row per tile object of a simulated tile under one shear: its photometry, the sums of its galaxies' weighted shapes, and the truth.

    objects.py SET RUN PHOTOMETRY OUT -j 16

SET and RUN are those of `default_shear_bias/measure.py`, PHOTOMETRY/<tile>_<shear>.parquet the tables of `photometry.py`.
A galaxy that per-image detection finds in an object takes that object's bin, so a bin's mean shape needs only the sums over
each object: P1, P2 (weight times shape) and W (weight), with the cuts, shapes and weights of sp_validation's image-simulation
config, away from simulated stars. Rows of the metacalibrated images don't enter here; `bin_bias.py` takes the response from
them. OUT/<tile>_<shear>.parquet also has the true galaxy (`main`, the brightest within 1") with its shape before shear, and
the distance to its nearest neighbor brighter than r = 25; `next_object` is the distance to the next detected object, which a
real tile has too."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from measure import outdir, tasks
from score import CELLS, SELECTION, plane, read
from sp_validation import response
from sp_validation.image_sims.truth import apply_star_mask
from sp_validation.sample import pipeline

BANDS = "ugriz"


def selected(rows, truth, cfg, tile, tiles):
    """Rows that pass every cut made on the tile and lie away from simulated stars, and the 5' jackknife cell of each."""
    derived, kept = pipeline.preselect(rows, SELECTION, tiles)
    sky = plane(*truth["centre"])
    star = sky.all_pix2world(np.stack([truth["star_X"], truth["star_Y"]], 1).astype(float) / 3600, 0).T
    keep = kept[-1] & apply_star_mask(derived["RA"], derived["Dec"], *star, truth["star_MAG"])
    xy = plane(*cfg["tile_centres"][cfg["tiles"].index(tile)]).all_world2pix(np.stack([derived["RA"], derived["Dec"]], 1), 0)
    i, j = np.clip((xy + 0.25) * 2 * CELLS, 0, CELLS - 1).astype(int).T
    return keep, tiles.index(tile) * CELLS**2 + i * CELLS + j


def catalogue(run, task, tile):
    return outdir(run, task) / f"products/tiles/{tile[:2]}/{tile}/final_cat-{tile}.hdf5"


def one(job):
    root, run, task, tile, tiles, photometry, out = job
    block, _, shear = task
    rows, truth = read(catalogue(run, task, tile)), dict(np.load(root / f"truth/{block}.npz"))
    cfg = json.loads((root / f"blocks/{block}.json").read_text())
    keep, cell = selected(rows, truth, cfg, tile, tiles)
    weighting = response.Weighting.from_config(SELECTION["metacal"])
    c = weighting.branch(rows, "ns")
    on = keep & response.select(c, weighting.cuts)
    w = np.where(on, weighting.fixed.evaluate(c["snr"], c["size"]), 0)

    number, first, back = np.unique(rows["NUMBER"], return_index=True, return_inverse=True)
    total = lambda v: np.bincount(back, np.where(on, v, 0), len(number))
    d = pd.DataFrame(dict(OBJECT_ID=rows["OBJECT_ID"][first], cell=cell[first], n=total(1.0), W=total(w), P1=total(w * c["g1"]), P2=total(w * c["g2"]),
                          snr=c["snr"][first], size=c["size"][first]))
    phot = pd.read_parquet(photometry / f"{tile}_{shear}.parquet")
    names = [f"{q}_{b}" for q in ("FLUX_SW", "FLUXERR_SW", "FLUX_GAAP", "FLUXERR_GAAP", "OK") for b in BANDS] + ["TRACTOR_RE", "Z_PHOT"]
    d = d.merge(phot[["OBJECT_ID", *names]], on="OBJECT_ID", how="left", validate="1:1")

    sky = plane(*truth["centre"])
    at = sky.all_world2pix(np.stack([rows["XWIN_WORLD"][first], rows["YWIN_WORLD"][first]], 1), 0) * 3600
    galaxies = np.stack([truth[f"gal_X_{shear}"], truth[f"gal_Y_{shear}"]], 1)
    near = np.flatnonzero((np.abs(galaxies - np.median(at, 0)) < 1100).all(1))
    r = truth["gal_MAG"][near]
    d["main"] = [near[min(i, key=r.__getitem__)] if i else -1 for i in cKDTree(galaxies[near]).query_ball_point(at, 1.0)]
    stars = np.stack([truth["star_X"], truth["star_Y"]], 1)
    bright = np.concatenate([galaxies[near][r < 25], stars[truth["star_MAG"] < 25]])
    d["neighbor"] = cKDTree(bright).query(galaxies[d["main"]] if len(at) else at, k=2)[0][:, 1]
    faint = truth["gal_MAG"][d["main"]] >= 25  # the galaxy itself is not among the bright ones: its nearest is a neighbor
    d.loc[faint, "neighbor"] = cKDTree(bright).query(galaxies[d["main"][faint]])[0]
    for k in ("G1", "G2", "Z", "MAG"):
        d[f"true_{k}"] = np.where(d["main"] >= 0, truth[f"gal_{k}"][d["main"]], np.nan)
    d["star"] = cKDTree(stars).query(at)[0] < 1
    d["next_object"] = cKDTree(at).query(at, k=2)[0][:, 1]
    d.to_parquet(out / f"{tile}_{shear}.parquet")
    return tile, shear, int(on.sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set", type=Path), p.add_argument("run"), p.add_argument("photometry", type=Path), p.add_argument("out", type=Path)
    p.add_argument("-j", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = p.parse_args()
    run = a.set / "runs" / a.run
    done = [(task, t) for task in tasks(run) for t in task[1] if (a.photometry / f"{t}_{task[2]}.parquet").exists()]
    tiles = sorted({t for _, t in done})
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.j) as pool:
        for tile, shear, n in pool.map(one, [(a.set, run, task, t, tiles, a.photometry, a.out) for task, t in done]):
            print(tile, shear, n, "galaxies", flush=True)
