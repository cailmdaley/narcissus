"""Fit a retired tile again with the present code, from the cutouts that retire.py kept. usage: refit.py TILE OLD.fits OUT.fits [--wrong G1 G2 DT]

The cutouts hold the stars of VIS 18 to 22, which make both PSFs, and the galaxies of VIS 20 to 23 without a neighbor within 2.5 arcsec.
Errors, and the correction for noise in VIS, need empty sky, which is gone: they come from OLD.fits, the tile's table of leftover.py.
The correction for the ground's own noise, below 0.001 at these brightnesses, is left out.
"""
import sys

from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.wcs.utils import fit_wcs_from_points
import numpy as np
from scipy.spatial import cKDTree

from euclid import DATA, catalog, magnitude, stars
from narcissus.measure.leftover import CUT, DISC, FIT, GroundPSF, fit, image, moments, transform
from narcissus.measure.star_psf import StarPSF, isolated, stack_stars


class Retired:
    """Images, places, both PSFs, and the catalog of a tile whose mosaics are gone."""

    def __init__(self, tile):
        z = np.load(DATA / f"{tile}/cutouts_{tile}.npz")
        self.c = c = catalog(tile)
        self.where = {r: i for i, r in enumerate(z["row"])}
        self.vis, self.ground = z["vis"], z["cfis_r"]
        sky = SkyCoord(np.array(c["RIGHT_ASCENSION"]), np.array(c["DECLINATION"]), unit="deg")
        for seed in range(1, 10):  # the fit of the projection falls into a wrong minimum for some subsets
            some = np.random.default_rng(seed).permutation(len(z["row"]))[:300]
            self.xy = np.column_stack(fit_wcs_from_points(z["xy"][some].T, sky[z["row"][some]], projection="TAN").world_to_pixel(sky))
            if np.abs(self.xy[z["row"]] - z["xy"]).max() < 0.05:
                break
        else:
            raise ValueError(f"no projection fits the places of tile {tile}")
        self.xy[z["row"]] = z["xy"]
        self.at = {tuple(np.rint(p)): i for i, p in enumerate(z["xy"])}
        light = [np.array(c[k]) for k in ("FLUX_VIS_PSF", "FLUX_DETECTION_TOTAL")]
        self.model = StarPSF(self.cutter(self.ground), self.xy, isolated(self.xy, stars(c, 18.0, 21.0), *light, 45), 2)
        self.vis_psf, _ = stack_stars(self.cutter(self.vis), self.xy, isolated(self.xy, stars(c, 18.7, 21.0), *light, 60))
        mag = np.where(np.array(c["SPURIOUS_FLAG"]) == 0, magnitude(c["FLUX_DETECTION_TOTAL"]), np.nan)
        self.index = np.flatnonzero(mag < 27)
        self.tree = cKDTree(self.xy[self.index])

    def cutter(self, images):
        def cut(x, y, side):
            i = self.at.get((np.rint(x), np.rint(y)))
            if i is None:
                return None, None
            h = (images.shape[1] - side) // 2
            return images[i, h : h + side, h : h + side].astype(float), None

        return cut

    def stamps(self, rows):
        """The object's and its neighbors' light in VIS, and the ground's image."""
        h = CUT // 2
        grid = np.stack(np.meshgrid(np.arange(-h, h + 1), np.arange(-h, h + 1)), -1).reshape(-1, 2)
        own = []
        for r in rows:
            j = np.array(self.tree.query_ball_point(self.xy[r], 1.5 * h))
            own.append((self.index[j][cKDTree(self.xy[self.index][j] - np.rint(self.xy[r])).query(grid)[1]] == r).reshape(CUT, CUT))
        i = [self.where[r] for r in rows]
        return np.where(own, self.vis[i], 0), np.where(own, 0, self.vis[i]), self.ground[i].astype(float)


def main(tile, old, out, wrong=None):
    R, t = Retired(tile), Table.read(old)
    t = t[[r in R.where for r in np.asarray(t["row"])]]
    rows = np.asarray(t["row"])
    made = set(R.model.row)
    print(tile, len(rows), "objects;", len(made), "PSF stars; same as before:", all((r in made) == bool(s) for r, s in zip(rows, t["psf_star"])), flush=True)
    psfs, V, none = GroundPSF(R.model, wrong), transform(R.vis_psf), np.zeros((DISC.sum(), 2))
    answers, shapes = [], []
    for q in np.array_split(rows, len(rows) // 32 + 1):
        a, b, d = R.stamps(q)
        answers += fit(a, b, V, psfs.of(q, R.xy[q]), d, none, none)[0]
        shapes.append(np.column_stack(moments(image(psfs.of(np.full(len(q), -1), R.xy[q])[:, 0]))))
    for name, columns in (("psf", ("g1", "g2", "dT")), ("shape", ("s1", "s2", "sT"))):
        for k, column in enumerate(columns):
            t[column] = np.array([f[name][0][k] for f in answers]) - np.asarray(t[column + "_bias"])
    t["R"], t["rms"] = np.array([f["R"] for f in answers]), np.array([f["rms"] for f in answers])
    t["psf_e1"], t["psf_e2"], t["psf_T"] = np.concatenate(shapes).T
    t.write(out, overwrite=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(*a[:3], [float(v) for v in a[4:7]] if len(a) > 3 else None)
