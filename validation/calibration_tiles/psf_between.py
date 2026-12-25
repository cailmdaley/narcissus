"""The PSF that ngmix fits for each galaxy, in two runs of the same images: its mean size and shape, and the change on
galaxies matched within 0.4 arcsec, per tile, on the unsheared image of the 1p2z simulation.

    psf_between.py SET NEW OLD PAIR [PAIR ...]"""
import csv
import glob
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

S, NEW, OLD, pairs = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
tiles = {r["pair"]: r["tiles"].split() for r in csv.DictReader(open(S / "pairs.csv"))}


def read(run, pair, tile):
    path = glob.glob(f"{S}/runs/{run}/out/{pair}_*_1p2z/products/tiles/*/{tile}/final_cat-{tile}.hdf5")[0]
    with h5py.File(path) as f:
        on = (f["NGMIX_DETECTED_NOSHEAR"][:] == 1) & (f["STAR_FLAG"][:] == 0) & np.isfinite(f["NGMIX_T_PSF_ORIG_NOSHEAR"][:])
        on &= f["NGMIX_T_PSF_ORIG_NOSHEAR"][:] > 0
        get = lambda k: f[k][:][on]
        dec = get("YWIN_WORLD")
        return np.stack([get("XWIN_WORLD") * np.cos(np.radians(dec)) * 3600, dec * 3600], 1), \
            np.stack([get(f"NGMIX_{q}_PSF_ORIG_NOSHEAR") for q in ("T", "G1", "G2")], 1)


print(f"{NEW} against {OLD}: galaxies, mean T_PSF (arcsec^2) and g1, g2 of the PSF in {NEW}; on matched galaxies, T_new/T_old - 1 and the change of g1, g2")
for pair in pairs:
    for tile in tiles[pair]:
        (xa, a), (xb, b) = read(NEW, pair, tile), read(OLD, pair, tile)
        d, j = cKDTree(xb).query(xa)
        m = d < 0.4
        dt = a[m, 0] / b[j[m], 0] - 1
        dg = a[m, 1:] - b[j[m], 1:]
        err = lambda v: v.std() / np.sqrt(len(v))
        print(f"  {pair} {tile}: {len(a)} and {len(b)} galaxies, T {a[:, 0].mean():.4f} against {b[:, 0].mean():.4f}, g {a[:, 1].mean():+.4f} {a[:, 2].mean():+.4f};"
              f" {m.sum()} matched: T {dt.mean():+.5f} +- {err(dt):.5f} (median {np.median(dt):+.5f}), g1 {dg[:, 0].mean():+.5f} +- {err(dg[:, 0]):.5f}, g2 {dg[:, 1].mean():+.5f} +- {err(dg[:, 1]):.5f}")
