"""One row per tile object of a simulated tile under one shear: its photometry, the sums of its galaxies' weighted shapes, and the truth.

    objects.py SET RUN PHOTOMETRY COLORS OUT BUNDLE.npz -j 16

SET and RUN are those of `default_shear_bias/measure.py`, PHOTOMETRY/<tile>_<shear>.parquet the tables of `photometry.py`, COLORS/<pair>.npz those of `colors.py`,
and BUNDLE.npz ShapePipe's trained `frostz` bundle, which also gives `Z_GAAP`, the photo-z from ShapePipe's Gaussian-aperture fluxes.
A galaxy that per-image detection finds in an object takes that object's bin, so a bin's mean shape needs only the sums over
each object: P1, P2 (weight times shape) and W (weight), with the cuts, shapes and weights of sp_validation's image-simulation
config, away from simulated stars. M1 and M2 are the same sums on the metacalibrated images, their difference per unit shear. OUT/<tile>_<shear>.parquet also has the true galaxy (`main`, the brightest within 1") with its shape before shear, and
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
from shapepipe.modules.frostz_package.frostz import load_bundle

from measure import outdir, tasks
from score import CELLS, SELECTION, plane, read
from sp_validation import response
from sp_validation.image_sims.truth import apply_star_mask
from sp_validation.sample import pipeline

BANDS, STEP = "ugriz", 0.01  # STEP: shear of the metacalibrated images


def selected(rows, truth, cfg, tile, tiles):
    """Rows that pass every cut made on the tile and lie away from simulated stars, and the 5' jackknife cell of each."""
    derived, kept = pipeline.preselect(rows, SELECTION, tiles)
    sky = plane(*truth["centre"])
    star = sky.all_pix2world(np.stack([truth["star_X"], truth["star_Y"]], 1).astype(float) / 3600, 0).T
    keep = kept[-1] & apply_star_mask(derived["RA"], derived["Dec"], *star, truth["star_MAG"]) & (rows["MASK_NATIVE"] & 2 == 0)  # and bodies of stars brighter than G = 17.5
    xy = plane(*cfg["tile_centres"][cfg["tiles"].index(tile)]).all_world2pix(np.stack([derived["RA"], derived["Dec"]], 1), 0)
    i, j = np.clip((xy + 0.25) * 2 * CELLS, 0, CELLS - 1).astype(int).T
    return keep, tiles.index(tile) * CELLS**2 + i * CELLS + j


def photoz(bundle, d, prefix="FLUX_GAAP", workers=1):
    """Photo-z of the rows of ``d`` from the fluxes called ``prefix``, via ShapePipe's ``FrostzBundle.fit_catalogue``."""
    err_prefix = prefix.replace("FLUX", "FLUXERR")
    n = len(d[f"{prefix}_r"])
    zeros = np.zeros(n, float)
    cat = {"OBJECT_ID": d["OBJECT_ID"].to_numpy() if "OBJECT_ID" in d else np.arange(n, dtype=np.int64)}
    for b in (*BANDS, "z2"):
        cat[f"{prefix}_{b}"] = d[f"{prefix}_{b}"].to_numpy(float) if f"{prefix}_{b}" in d else zeros
        cat[f"{err_prefix}_{b}"] = d[f"{err_prefix}_{b}"].to_numpy(float) if f"{err_prefix}_{b}" in d else zeros
        cat[f"OK_{b}"] = (d[f"OK_{b}"].to_numpy() == 1) if f"OK_{b}" in d else np.zeros(n, bool)
    if "FLUX_GAAP_r" in d and f"{prefix}_r" != "FLUX_GAAP_r":
        cat["FLUX_GAAP_r"] = d["FLUX_GAAP_r"].to_numpy(float)
    mode = "gaap" if prefix == "FLUX_GAAP" else "shape_weighted"
    return bundle.fit_catalogue(cat, n_workers=workers, backend="numba", flux_mode=mode)["Z_PHOT"]


def catalogue(run, task, tile):
    return outdir(run, task) / f"products/tiles/{tile[:2]}/{tile}/final_cat-{tile}.hdf5"


def summed(rows, keep, cell, weighting):
    """One row per tile object: the sums over its galaxies of weight, weight times shape, and the response of that to the metacalibrated images."""
    number, first, back = np.unique(rows["NUMBER"], return_index=True, return_inverse=True)

    def total(branch, component=None):
        c = weighting.branch(rows, branch)
        w = np.where(keep & response.select(c, weighting.cuts), weighting.fixed.evaluate(c["snr"], c["size"]), 0)
        return np.bincount(back, np.where(w > 0, w * (1 if component is None else c[component]), 0), len(number))

    c, metacal = weighting.branch(rows, "ns"), lambda k: (total(f"p{k}", f"g{k}") - total(f"m{k}", f"g{k}")) / (2 * STEP)
    return pd.DataFrame(dict(OBJECT_ID=rows["OBJECT_ID"][first], cell=cell[first], W=total("ns"), P1=total("ns", "g1"), P2=total("ns", "g2"), M1=metacal(1), M2=metacal(2), snr=c["snr"][first], size=c["size"][first]))


def one(job):
    root, run, task, tile, tiles, photometry, colors, out, bundle = job
    block, _, shear = task
    rows, truth = read(catalogue(run, task, tile)), dict(np.load(root / f"truth/{block}.npz"))
    cfg = json.loads((root / f"blocks/{block}.json").read_text())
    keep, cell = selected(rows, truth, cfg, tile, tiles)
    d, first = summed(rows, keep, cell, response.Weighting.from_config(SELECTION["metacal"])), np.unique(rows["NUMBER"], return_index=True)[1]
    phot = pd.read_parquet(photometry / f"{tile}_{shear}.parquet")
    names = [f"{q}_{b}" for q in ("FLUX_SW", "FLUXERR_SW", "FLUX_GAAP", "FLUXERR_GAAP", "OK") for b in BANDS] + ["TRACTOR_RE", "TRACTOR_N", "Z_PHOT"]
    d = d.merge(phot[["OBJECT_ID", *names]], on="OBJECT_ID", how="left", validate="1:1")
    d["Z_GAAP"] = photoz(load_bundle(bundle), d)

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
    for b, mag in np.load(colors / f"{block}.npz").items():
        d[f"true_{b}"] = np.where(d["main"] >= 0, mag[d["main"]], np.nan)
    d["star"] = cKDTree(stars).query(at)[0] < 1
    d["next_object"] = cKDTree(at).query(at, k=2)[0][:, 1]
    d.to_parquet(out / f"{tile}_{shear}.parquet")
    return tile, shear, int((d["W"] > 0).sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set", type=Path), p.add_argument("run"), p.add_argument("photometry", type=Path), p.add_argument("colors", type=Path), p.add_argument("out", type=Path)
    p.add_argument("bundle")
    p.add_argument("-j", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = p.parse_args()
    run = a.set / "runs" / a.run
    done = [(task, t) for task in tasks(run) for t in task[1] if (a.photometry / f"{t}_{task[2]}.parquet").exists()]
    tiles = sorted({t for _, t in done})
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.j) as pool:
        for tile, shear, n in pool.map(one, [(a.set, run, task, t, tiles, a.photometry, a.colors, a.out, a.bundle) for task, t in done]):
            print(tile, shear, n, "objects with a galaxy", flush=True)
