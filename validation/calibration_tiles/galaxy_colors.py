"""Colors of simulated galaxies against real UNIONS ones: medians of band minus r, by r magnitude, and the mean photo-z.

    galaxy_colors.py --sim 'SET/runs/survey-4/out/*1p2z/products/tiles/*/*/final_cat-*.hdf5' --real 'REAL/shard_*/products/tiles/*/*/final_cat-*.hdf5' [--own] [--real-photoz DIR]

Takes resolved galaxies (Tractor effective radius above 0.1 arcsec, no STAR_FLAG, outside the masks), because the real stars
beyond Gaia's limit are redder than the simulated ones, and removes the Milky Way's dust with the catalog's EXTINCTION.
An object counts once, however many galaxies the shape fit separates in it, since they all carry the object's fluxes.
A color is the median of a flux ratio, so that galaxies undetected in a band count. Both sets must be measured with the
same zero points. Prints the real mean and its scatter between tiles, the simulated mean, and the difference with its error.
With --own, each simulated tile is held against the real tile of its name. --real-photoz names a folder of TILE.npz files
(OBJECT_ID, Z_PHOT) that replace the real catalogs' photo-z, for simulations fitted with other weights."""
import argparse
import glob
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import h5py
import numpy as np

BANDS = ("u", "g", "i", "z", "z2")
EDGES = np.arange(19, 25)


def name(path):
    return re.search(r"final_cat-(\S+)\.hdf5", path)[1]


def tile(path, photoz_dir=None):
    """Median band minus r [mag] of each band, and in the last row the mean photo-z, in each bin of r."""
    with h5py.File(path) as f:
        first = np.zeros(len(f["OBJECT_ID"]), bool)
        ids, rows = np.unique(f["OBJECT_ID"][:], return_index=True)
        first[rows] = True
        keep = first & (f["MASK_NATIVE"][:] == 0) & (f["STAR_FLAG"][:] == 0) & (f["TRACTOR_RE"][:] > 0.1)
        flux = {b: (f[f"FLUX_{b}"][:] * 10 ** (0.4 * f[f"EXTINCTION_{b}"][:]))[keep] for b in ("r", *BANDS)}
        photoz, ids = f["Z_PHOT"][:][keep], f["OBJECT_ID"][:][keep]
    if photoz_dir:
        z = np.load(f"{photoz_dir}/{name(path)}.npz")
        order = np.argsort(z["OBJECT_ID"])
        photoz = z["Z_PHOT"][order][np.searchsorted(z["OBJECT_ID"], ids, sorter=order)]
    out = np.full((len(BANDS) + 1, len(EDGES) - 1), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        bin_of = np.digitize(23.9 - 2.5 * np.log10(flux["r"]), EDGES) - 1
        for j in range(len(EDGES) - 1):
            here = bin_of == j
            for i, b in enumerate(BANDS):
                ratio = (flux[b] / flux["r"])[here]
                ratio = ratio[np.isfinite(ratio) & (ratio != 0)]
                if len(ratio) > 0.8 * here.sum():
                    out[i, j] = -2.5 * np.log10(np.median(ratio))
            out[-1, j] = np.nanmean(photoz[here])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sim", required=True), p.add_argument("--real", required=True), p.add_argument("--cores", type=int, default=8)
    p.add_argument("--own", action="store_true", help="hold each simulated tile against the real tile of its name")
    p.add_argument("--real-photoz", help="folder of TILE.npz with the real tiles' OBJECT_ID and Z_PHOT")
    a = p.parse_args()
    paths = {k: sorted(glob.glob(v)) for k, v in (("sim", a.sim), ("real", a.real))}
    with ProcessPoolExecutor(a.cores) as pool:
        sim = np.array(list(pool.map(tile, paths["sim"])))
        real = np.array(list(pool.map(partial(tile, photoz_dir=a.real_photoz), paths["real"])))
    if a.own:
        place = {name(q): i for i, q in enumerate(paths["real"])}
        real = real[[place[name(q)] for q in paths["sim"]]]
    row = lambda x, form: " ".join(form % v for v in x)
    print(f"{len(sim)} simulated and {len(real)} real tiles; r = {EDGES[0]} to {EDGES[-1]} in bins of 1 mag")
    for i, label in enumerate((*(f"{b} - r" for b in BANDS), "photo-z")):
        s, r = sim[:, i], real[:, i]
        if a.own:  # a band that only one of the two tiles has says nothing
            s, r = np.where(np.isfinite(r), s, np.nan), np.where(np.isfinite(s), r, np.nan)
        count = lambda x: np.maximum(np.isfinite(x).sum(0), 1)
        if np.isfinite(s).any() and np.isfinite(r).any():
            d = np.nanmean(s, 0) - np.nanmean(r, 0)
            error = np.nanstd(s - r, 0) / count(s - r) ** 0.5 if a.own else np.hypot(np.nanstd(s, 0) / count(s) ** 0.5, np.nanstd(r, 0) / count(r) ** 0.5)
            print(f"{label:8s} {np.isfinite(s[:, 2]).sum():3d} tiles  real {row(np.nanmean(r, 0), '%6.3f')}  scatter {row(np.nanstd(r, 0), '%5.3f')}  "
                  f"simulated {row(np.nanmean(s, 0), '%6.3f')}  difference {row(d, '%+6.3f')}  +- {row(error, '%5.3f')}")
