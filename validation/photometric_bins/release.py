"""The tables of `objects.py` with the fluxes and photo-z that the apertures of the UNIONS photometry release (PhotoPipe) would give.

    release.py SET RUN OBJECTS AXES OUT BUNDLE.npz [--cuts release] -j 16

ShapePipe measures `FLUX_GAAP` in a round Gaussian aperture of sigma^2 = 0.7"^2 + (FLUX_RADIUS / 1.1774)^2, at most a sixth of its stamp. The release's
is an ellipse along the detected galaxy, with axes sqrt(A_WORLD^2 + 0.7"^2) and sqrt(B_WORLD^2 + 0.7"^2), at most 2". Here each measured `FLUX_GAAP` is given the light that lies between the two, from the
galaxy's true Sersic profile under that shear, and its noise is scaled to the larger aperture. So the noise stays the drawn one, with its r part
shared with the shapes, and the aperture follows the shear and the noise as detection does. AXES/<tile>_<shear>.cat are SExtractor's detections with the
release's settings; objects without one take ShapePipe's own axes. A neighbor's light in the larger aperture is left out.
`--cuts release` also sums the shapes with the cuts and weights of the v2.0.1 catalog, the weights' table fitted on these tiles."""
import argparse
import dataclasses
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.spatial import cKDTree
from scipy.special import gammaincinv, gammaln, i0e

from measure import tasks
from objects import BANDS, catalogue, photoz, selected, summed
from score import plane, read
from shapepipe.modules.frostz_package.frostz import load_bundle
from sp_validation import response

PIXEL, SMALLEST, LARGEST = 0.1857, 0.7, 2.0  # arcsec
PSF = 0.3  # arcsec, the sigma of a typical PSF, for the noise of an aperture defined before the PSF
RELEASE = dict(gal_snr_min=10, gal_snr_max=500, gal_rel_size_min=0.707, gal_rel_size_max=9, gal_size_corr_ell=False, weight_scheme="des", des_num_bins=20, response_estimator="joint", gal_snr="NGMIX_SNR")
NODES, SHARES = np.polynomial.legendre.leggauss(120)
NODES, SHARES = (NODES + 1) / 2, SHARES / 2


def inside(g1, g2, radius, n, aperture):
    """Share of the light of Sersic profiles, sheared by (g1, g2) from the half-light ``radius``, under exp(-x' aperture^-1 x / 2)."""
    M = np.moveaxis(np.array([[1 + g1, g2], [g2, 1 - g1]]) / np.sqrt(1 - g1**2 - g2**2), -1, 0)
    P = np.swapaxes(M, 1, 2) @ np.linalg.inv(aperture) @ M
    trace, gap = P[:, 0, 0] + P[:, 1, 1], np.hypot(P[:, 0, 0] - P[:, 1, 1], 2 * P[:, 0, 1])
    u, n = 40 * NODES[None] ** 3, n[:, None]  # u = b (r / radius)^(1/n), dense near the center
    r2 = (radius[:, None] * (u / gammaincinv(2 * n, 0.5)) ** n) ** 2
    light = np.exp(-u + (2 * n - 1) * np.log(u) - gammaln(2 * n)) * SHARES * NODES**2
    return (light * i0e(gap[:, None] * r2 / 4) * np.exp((gap - trace)[:, None] * r2 / 4)).sum(1) / light.sum(1)


def noise(aperture):
    """Noise of the flux in a Gaussian aperture that is defined before the PSF, up to a constant."""
    return np.sqrt(np.linalg.det(aperture) / np.sqrt(np.linalg.det(aperture - PSF**2 * np.eye(2))))


def moments(job):
    """The sums that the release's weights are fitted on, of one tile under one shear."""
    cat, truth, cfg, tile, tiles = job
    rows = read(cat)
    return response.Weighting.from_config(RELEASE).accumulate(rows, preselection=selected(rows, dict(np.load(truth)), json.loads(cfg.read_text()), tile, tiles)[0])


def one(job):
    path, axes, shear, out, bundle, weighting, (cat, truth, cfg, tile, tiles) = job
    d, rows, truth, t = pd.read_parquet(path), read(cat), dict(np.load(truth)), fits.getdata(axes, 1)
    if weighting:
        keep, cell = selected(rows, truth, json.loads(cfg.read_text()), tile, tiles)
        new = summed(rows, keep, cell, weighting).set_index("OBJECT_ID").loc[d["OBJECT_ID"]]
        d[list(new)] = new.to_numpy()
        d["cell"] = d["cell"].astype(int)
    number, first = np.unique(rows["OBJECT_ID"], return_index=True)
    at = first[np.searchsorted(number, d["OBJECT_ID"])]
    sky = plane(float(np.median(t["XWIN_WORLD"])), float(np.median(t["YWIN_WORLD"])))
    xy = lambda c: 3600 * sky.all_world2pix(np.stack([np.asarray(c["XWIN_WORLD"], float), np.asarray(c["YWIN_WORLD"], float)], 1), 0)
    far, k = cKDTree(xy(t)).query(xy(rows)[at])
    moments = lambda c, i: PIXEL**2 * np.array([[c["X2_IMAGE"][i], c["XY_IMAGE"][i]], [c["XY_IMAGE"][i], c["Y2_IMAGE"][i]]], float).transpose(2, 0, 1)
    size, along = np.linalg.eigh(np.where(far[:, None, None] < 1, moments(t, k), moments(rows, at)))
    ellipse = (along * np.fmin(size.clip(0) + SMALLEST**2, LARGEST**2)[:, None, :]) @ np.swapaxes(along, 1, 2)
    radius = rows["FLUX_RADIUS"][at].astype(float).clip(0.5, 40)
    r = rows["MAG_AUTO"][at]
    stamp = np.select([(r < 19) | (radius > 11), (r < 20.5) | (radius > 7), (r < 22.5) | (radius > 4)], [96, 64, 48], 32)
    circle = np.fmin(SMALLEST**2 + (PIXEL * radius / 1.1774) ** 2, (PIXEL * stamp / 6) ** 2)[:, None, None] * np.eye(2)
    main = d["main"].to_numpy()
    of = lambda name: truth[f"gal_{name}"][main].astype(float)
    shares = [np.where(main >= 0, inside(of(f"G1_{shear}"), of(f"G2_{shear}"), of("HLR"), of("N"), a), 0) for a in (circle, ellipse)]
    louder = noise(ellipse) / noise(circle)
    record = []
    for b in BANDS:
        light = np.nan_to_num(10 ** (0.4 * (23.9 - d["true_MAG" if b == "r" else f"true_{b}"].to_numpy())))
        record.append(np.median((d[f"FLUX_GAAP_{b}"] / (light * shares[0]))[(main >= 0) & (d[f"FLUX_GAAP_{b}"] > 20 * d[f"FLUXERR_GAAP_{b}"]) & (d["neighbor"] > 4) & (d[f"OK_{b}"] == 1)]))
        d[f"FLUX_GAAP_{b}"] = light * shares[1] + louder * (d[f"FLUX_GAAP_{b}"] - light * shares[0])
        d[f"FLUXERR_GAAP_{b}"] *= louder
    d["Z_GAAP"] = photoz(load_bundle(bundle), d, "FLUX_GAAP")
    d.to_parquet(out / path.name)
    return f"{path.stem}: {np.mean(far < 1):.3f} of the objects have the release's axes; light {np.median(shares[1] / shares[0].clip(1e-9)):.3f} and noise {np.median(louder):.3f} of the round aperture's; measured over true flux in it " + " ".join(f"{b} {v:.3f}" for b, v in zip(BANDS, record))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set", type=Path), p.add_argument("run"), p.add_argument("objects", type=Path), p.add_argument("axes", type=Path), p.add_argument("out", type=Path)
    p.add_argument("bundle")
    p.add_argument("--cuts", choices=["survey", "release"], default="survey")
    p.add_argument("-j", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    run = a.set / "runs" / a.run
    work = {(t, task[2]): task for task in tasks(run) for t in task[1]}
    tiles, weighting = sorted({t for t, _ in work}), None
    files = {(t, s): (catalogue(run, task, t), a.set / f"truth/{task[0]}.npz", a.set / f"blocks/{task[0]}.json", t, tiles) for (t, s), task in work.items()}
    with ProcessPoolExecutor(a.j) as pool:
        if a.cuts == "release":
            weighting = response.Weighting.from_config(RELEASE)
            weighting = dataclasses.replace(weighting, fixed=weighting.table(sum(pool.map(moments, files.values()))))
        jobs = [(a.objects / f"{t}_{s}.parquet", a.axes / f"{t}_{s}.cat", s, a.out, a.bundle, weighting, f) for (t, s), f in files.items()]
        for line in pool.map(one, jobs):
            print(line, flush=True)
