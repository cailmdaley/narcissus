"""Error of the PSF model in the simulations beside the real one, at the same number of stars.

    residual_check.py CONFIG OUT.npz [NN<a|b> ...]     half-blocks (default: all in $K/results/blocks)

Two held-out stars of one exposure share the error of the PSF model but not their own noise, so their
covariance is the model's error. The noise of the fit falls with the number of stars, so each half-block is
compared with the exposures of v2.1.0-rc.2 that have as many held-out stars per chip within a factor of 1.25;
both hold out one star in ten and fit the PSF the same way. The chip pattern common to all exposures is
subtracted: the one that was drawn from the simulations, their own from the real stars."""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pyarrow.parquet as pq

from block import K
from fit_residual_prior import OVERSCAN, exposures
from narcissus.images.psf.residual_draw import residual_pairs
from narcissus.images.psf.star_residuals import static_residual_grids
from star_estimators import held_out_stars, star_and_model

BINS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)  # arcmin
RELEASE = "/n17data/cdaley/scratch/psf-leakage-break/patches/stack-4"  # held-out stars of v2.1.0-rc.2, by patch
COLUMNS = ["RA", "DEC", "X", "Y", "EXPOSURE", "CCD_NB", "SNR"] + [f"HSM_{q}_{w}" for q in ("G1", "G2", "T", "FLAG") for w in ("STAR", "PSF")]
NEAR = 1.25
CHIPS = 5  # fewest chips with four held-out stars for an exposure to count
PER_PATCH = 60  # exposures drawn at random from each patch


def released(patch):
    """The same columns for a random set of exposures of one patch of the release."""
    s = {k: v.to_numpy(zero_copy_only=False) for k, v in zip(COLUMNS, pq.read_table(f"{patch}/stars.parquet", columns=COLUMNS).columns)}
    ids = np.unique(s["EXPOSURE"])
    keep = np.isin(s["EXPOSURE"], np.random.default_rng(1).choice(ids, min(PER_PATCH, len(ids)), replace=False))
    return columns({k: v[keep] for k, v in s.items()}, "EXPOSURE", "CCD_NB", s["X"][keep].astype(float) - OVERSCAN, s["Y"][keep].astype(float))


def columns(s, exposure, ccd, x, y):
    """Usable stars in the columns of `fit_residual_prior.load`."""
    star, model = star_and_model(s)
    d = np.stack([*(star - model)[:, :2].T, star[:, 2] / model[:, 2] - 1], 1).astype(float)
    ok = (np.abs(d[:, :2]) < 0.05).all(1) & (np.abs(d[:, 2]) < 0.15) & (s["HSM_FLAG_STAR"] == 0) & (s["HSM_FLAG_PSF"] == 0)
    return {k: v[ok] for k, v in dict(exposure=s[exposure], ccd=s[ccd].astype(int), x1=x, y1=y, ra=s["RA"], dec=s["DEC"], snr=s["SNR"].astype(float), d=d).items()}


def simulated(folder):
    s = held_out_stars([folder])
    return columns(s, "exposure", "ccd", s["x"].astype(float), s["y"].astype(float))


def sums(e):
    """Pairs and summed products per separation bin, for ellipticity and size, and stars per chip."""
    one = [residual_pairs(dict(e, d=e["d"][:, c]), lengths=(2.0,), bins=BINS) for c in (slice(0, 2), slice(2, 3))]
    return np.stack([[p["count"], p["data"]] for p in one]), len(e["ccd"]) / len(e["chip_uv"])


def covariance(parts):
    """Mean product per bin and its error from the scatter between exposures, (e or t, bin)."""
    n, s = np.moveaxis(np.asarray(parts), 2, 0)
    mean = s.sum(0) / n.sum(0)
    return mean, np.sqrt(((s - n * mean) ** 2).sum(0)) / n.sum(0)


if __name__ == "__main__":
    config, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    names = names or sorted(p.split("/")[-3] for p in glob.glob(f"{K}/results/blocks/*/{config}/catalog.h5"))
    keep = {k: [] for k in ("stars", "real_exposures", "simulated", "simulated_err", "real", "real_err")}
    with ProcessPoolExecutor(len(os.sched_getaffinity(0)), mp_context=get_context("spawn")) as pool:
        run = lambda s, static: [np.array(v) for v in zip(*pool.map(sums, [e for e in exposures(s, static, np.unique(s["exposure"])) if len(e["chip_uv"]) >= CHIPS], chunksize=4))]
        patches = list(pool.map(released, sorted(glob.glob(f"{RELEASE}/*"))))
        for i, p in enumerate(patches):  # an exposure on two patches counts once in each
            p["exposure"] = np.char.add(f"{i}_", p["exposure"].astype(str))
        real = {k: np.concatenate([p[k] for p in patches]) for k in patches[0]}
        ids, which = np.unique(real["exposure"], return_inverse=True)
        mean = np.stack([np.bincount(which, real["d"][:, k]) / np.bincount(which) for k in range(3)], 1)
        real_sums, real_stars = run(real, static_residual_grids(real["x1"], real["y1"], real["ccd"], real["d"] - mean[which]))
        print(f"{len(real_stars)} real exposures, x {real['x1'].min():.0f} to {real['x1'].max():.0f}, chips {real['ccd'].min()} to {real['ccd'].max()}, held-out stars per chip {np.percentile(real_stars, (5, 50, 95)).round(1)}")
        drawn = np.load(f"{K}/results/residual_prior.npz")["static"]
        for n in names:
            sim_sums, stars = run(simulated(f"{K}/results/blocks/{n}/{config}" if "/" not in n else f"{K}/results/{n}/{config}"), drawn)
            stars = stars.mean()
            near = np.abs(np.log(real_stars / stars)) < np.log(NEAR)
            row = (stars, near.sum(), *covariance(sim_sums), *covariance(real_sums[near]))
            for k, v in zip(keep, row):
                keep[k].append(v)
            print(f"{n}: {stars:.1f} held-out stars per chip, {near.sum()} real exposures like it; covariance x 1e6 at {BINS} arcmin")
            for i, q in enumerate(("ellipticity", "size dT/T")):
                for kind, v, e in (("simulated", *row[2:4]), ("real", *row[4:6])):
                    print(f"  {q:12s}{kind:10s}" + "  ".join(f"{a:7.1f} +- {b:5.1f}" for a, b in zip(1e6 * v[i], 1e6 * e[i])), flush=True)
    edges = np.geomspace(3, 40, 9)
    trend = [covariance(real_sums[(real_stars >= a) & (real_stars < b)]) for a, b in zip(edges, edges[1:])]
    np.savez(out, names=names, bins=BINS, edges=edges, trend=trend, **keep)
