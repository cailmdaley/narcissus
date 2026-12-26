"""Simulated tiles in which the PSF reaches stars and galaxies alike, or differently on purpose. usage: put_in.py TILE ARM OUT.fits [LIMIT]

Every object is Euclid's Sersic fit (a star is a point) on real empty sky of both telescopes, at its real place. The UNIONS image is drawn through a
PSF that differs from the model by a known amount, object by object. Arms:
  same      one patchy error of the PSF model, in stars and galaxies alike
  more      galaxies hold 1.3 times the stars' error, and a leakage of 0.1 of the PSF's own ellipticity and relative area
  ordinary  what physics does without any fault: a PSF smaller in red light, and bright stars that broaden (brighter-fatter)
"""
import sys

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from euclid import ground_stars, magnitude, open_tile
from leftover import run
from narcissus.images.psf.physical import ChromaticConfig, StarContaminationConfig, brighter_fatter_moments, chromatic_size_factor
from narcissus.measure.leftover import moments

SHAPE, SIZE, LENGTH = 0.02, 0.06, 4.0  # rms of the patchy error per component and in dT/T, and its correlation length in arcmin
MORE, LEAK = 1.3, 0.1
KEYS = ("put_g1", "put_g2", "put_dT")


def patchy(xy, rng):
    """Three smooth random fields (g1, g2, dT/T) at ``xy``, with correlations exp(-r / LENGTH)."""
    n, side = 33, np.linspace(0, 19200, 33)
    gx, gy = (v.ravel() / 600 for v in np.meshgrid(side, side))
    L = np.linalg.cholesky(np.exp(-np.hypot(gx[:, None] - gx, gy[:, None] - gy) / LENGTH) + 1e-6 * np.eye(n * n))
    maps = (L @ rng.normal(size=(n * n, 3))).reshape(n, n, 3) * [SHAPE, SHAPE, SIZE]
    return RegularGridInterpolator((side, side), maps, bounds_error=False, fill_value=None)(xy[:, ::-1])


def errors(tile, arm):
    """What the ground's PSF is changed by, for every row of the catalog: (g1, g2, dT/T)."""
    _, U, c = open_tile(tile)
    xy, model = U.pixel(c), ground_stars(U, c)
    star = np.array(c["POINT_LIKE_PROB"]) > 0.9
    if arm == "ordinary":
        g, i = (np.ma.filled(np.ma.asarray(c[k], float), np.nan) for k in ("FLUX_G_EXT_HSC_TEMPLFIT", "FLUX_I_EXT_PANSTARRS_TEMPLFIT"))
        gi = np.where((g > 0) & (i > 0), np.clip(magnitude(g) - magnitude(i), -0.5, 4), np.nan)
        for kind in (star, ~star):  # one object without a color would leave the mean below undefined
            gi[kind & np.isnan(gi)] = np.nanmedian(gi[kind])
        size = chromatic_size_factor(gi, np.zeros(len(gi)), np.zeros(len(gi)), config=ChromaticConfig())
        # Signal-to-noise of a star in the UNIONS r coadd, whose depth is 24.9 (10 sigma, point source).
        snr = 10 * 10 ** (0.4 * (24.9 - magnitude(c["FLUX_VIS_PSF"])))
        broader = brighter_fatter_moments(snr, config=StarContaminationConfig())[:, 0] / (np.median(moments(model.stamps)[2]) * 0.01)
        dT = size * (1 + np.where(star, broader, 0))
        dT = dT / dT[model.row].mean() - 1  # the model is the PSF of its own stars
        return np.column_stack([0 * dT, 0 * dT, dT])
    e = patchy(xy, np.random.default_rng(int(tile)))
    if arm == "more":
        inside = np.abs(xy - 9600).max(1) < 9600
        p = np.zeros((len(xy), 3))
        parts = np.array_split(np.flatnonzero(inside), inside.sum() // 500 + 1)
        p[inside] = np.concatenate([np.column_stack(moments(model.at(xy[q]))) for q in parts])
        p[:, 2] = p[:, 2] / p[inside, 2].mean() - 1
        e = np.where(star[:, None], e, MORE * e + LEAK * p)
    return e


if __name__ == "__main__":
    tile, arm, out = sys.argv[1:4]
    put = errors(tile, arm)
    t = run(tile, float(sys.argv[4]) if len(sys.argv) > 4 else 24.0, known=lambda row: put[row])
    for k, v in zip(KEYS, put[np.asarray(t["row"])].T):
        t[k] = v
    t.write(out, overwrite=True)
