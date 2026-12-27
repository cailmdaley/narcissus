"""The leftover of every object of a tile in the UNIONS r mosaic, with one Euclid PSF per tile or with one for each object.

usage: compare.py TILE OUT.fits {one,each} [MOST]
``each`` reads TILE/cores.npz: images of the VIS PSF at every object, 29 pixels wide, and the profile of its wings.
"""
import sys
import time

from astropy.table import Table
import numpy as np
from scipy.spatial import cKDTree

from euclid import DATA, ground_stars, magnitude, open_tile, vis_psf
from leftover import GroundPSF, leftovers

KEEP = ("OBJECT_ID", "RIGHT_ASCENSION", "DECLINATION", "POINT_LIKE_PROB", "FLUX_DETECTION_TOTAL", "FLUX_VIS_PSF", "SERSIC_SERSIC_VIS_RADIUS", "SERSIC_SERSIC_VIS_AXIS_RATIO", "FLUX_H_TEMPLFIT", "FLUX_Y_TEMPLFIT")


class Each:
    """The PSF images of single objects, with wings: the model to 1", the profile of bright stars beyond 1.3"."""

    def __init__(self, path, side=81):
        z = np.load(path)
        self.at = {r: i for i, r in enumerate(z["row"])}
        self.core, h, k = z["core"], side // 2, z["core"].shape[-1] // 2
        r = np.hypot(*np.mgrid[-h : h + 1, -h : h + 1])
        self.wing = np.exp(np.interp(np.log(np.maximum(r, 3)), np.log(z["wr"]), np.log(z["ww"])))
        self.mix, self.disc, self.h, self.k = np.clip((r - 10) / 3, 0, 1), r <= h, h, k
        self.small = np.hypot(*np.mgrid[-k : k + 1, -k : k + 1])
        self.ring = np.interp(self.small, np.arange(len(z["ring"])), z["ring"])

    def __call__(self, rows):
        c = self.core[[self.at[r] for r in rows]] + self.ring
        c = c / c[:, self.small < 10].sum(1)[:, None, None]
        out = np.zeros((len(c), 2 * self.h + 1, 2 * self.h + 1))
        s = slice(self.h - self.k, self.h + self.k + 1)
        out[:, s, s] = c
        out = (out * (1 - self.mix) + self.wing * self.mix) * self.disc
        return out / out.sum((1, 2), keepdims=True)


def used(c, mag, xy):
    """Rows that the tests use: galaxies and stars without a neighbor within 2.5". The rest, five in six, need no fit."""
    real = np.isfinite(mag) & (mag < 27)
    alone = np.zeros(len(mag), bool)
    alone[real] = cKDTree(xy[real]).query(xy[real], k=2)[0][:, 1] * 0.1 > 2.5
    p, axis = np.array(c["POINT_LIKE_PROB"], float), np.array(c["SERSIC_SERSIC_VIS_AXIS_RATIO"], float)
    size = np.array(c["SERSIC_SERSIC_VIS_RADIUS"], float) * np.sqrt(np.clip(axis, 0.05, 1))
    return alone & (((p > 0.9) & (mag < 22)) | ((p < 0.5) & (size > 0.12)))  # as in `pilot_tests.pick` and `tomography.source`


def run(tile, kind, most=None, limit=24.5):
    V, U, c = open_tile(tile)
    mag = np.where(np.array(c["SPURIOUS_FLAG"]) == 0, magnitude(c["FLUX_DETECTION_TOTAL"]), np.nan)
    sharp, model = vis_psf(V, c) if kind == "one" else Each(DATA / str(tile) / "cores.npz"), ground_stars(U, c)
    print(tile, len(model.row), "UNIONS PSF stars", flush=True)
    out, noise = leftovers(V.cut, U.cut, len(V.image), U.pixel(c), mag, sharp, GroundPSF(model), limit, most, only=used(c, mag, U.pixel(c)))
    t = Table(out)
    for k in KEEP:
        t[k] = np.asarray(c[k])[t["row"]]
    t["psf_star"] = np.isin(t["row"], model.row)
    t.meta.update(TILE=str(tile), SKYU=noise["ground"], SKYV=noise["sharp"])
    return t


if __name__ == "__main__":
    t0 = time.time()
    t = run(sys.argv[1], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else None)
    t.write(sys.argv[2], overwrite=True)
    print(sys.argv[1], sys.argv[3], len(t), "objects", f"{time.time() - t0:.0f} s", flush=True)
