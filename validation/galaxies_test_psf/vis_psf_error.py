"""How much of the leftover could be the VIS PSF's own error? usage: vis_psf_error.py THEORY.npz OUT.json TILE=REAL.fits[,HALF0.fits,HALF1.fits] ...

An error of the VIS PSF reaches the leftover shear through the response ``RV`` of the fit, about -0.15. Two parts:
  noise    the PSF is a stack of some 80 stars. HALF0 and HALF1 are the tile measured with two stacks that share no star; their difference holds four
           times the variance of the full stack's error.
  pattern  the stack is one PSF for the whole tile, while the true one varies. Its stars show how: their ellipticity about the tile's mean, correlated
           in pairs, times RV squared.
`correct` takes the pattern off a table. Each part is given as xi+ and as a shift of S8. A tile doesn't reach the separations that S8 uses, so the value of its last bin is held out to 83 arcmin,
and also to each shorter separation: the weights of S8 change sign, so 83 arcmin need not be the worst.
"""
import json
import sys

from astropy.table import Table
import numpy as np

from euclid import catalog, one, stars, DATA
from forecast import shear_shear
from narcissus.measure.leftover import distort, moments
from narcissus.measure.shared_error import correlate
from narcissus.measure.star_psf import centroid, isolated, stack_stars
from narcissus.survey.surveys.unions_conditions import psfex_terms
from scipy.ndimage import shift
from tests import sources
from tomography import weight
from unions_numbers import AREA


def star_shapes(tile):
    """Places (pixels) of the VIS stars kept in the tile's cutouts, and how each one's PSF differs from their stack: (g1, g2, dT/T)."""
    k = np.load(one(DATA / str(tile), "cutouts_*.npz"))
    c = catalog(tile)
    where = {r: i for i, r in enumerate(k["row"])}
    s = stars(c, 18.7, 21.0)
    ra, dec = np.array(c["RIGHT_ASCENSION"]), np.array(c["DECLINATION"])
    flat = np.column_stack([-(ra - ra.mean()) * np.cos(np.radians(dec.mean())), dec - dec.mean()]) * 36000
    s = isolated(flat, s[np.isin(s, k["row"])], np.array(c["FLUX_VIS_PSF"]), np.array(c["FLUX_DETECTION_TOTAL"]), 60)
    i = [where[r] for r in s]
    xy, images = k["xy"][i], k["vis"][i].astype(float)
    psf, _ = stack_stars(lambda x, y, side: (images[int(x)], None), np.column_stack([np.arange(len(s))] * 2), np.arange(len(s)))
    e = lambda p: np.array(moments(p, 2.0))
    e0 = e(psf[None])[:, 0]
    unit = [(e(distort(psf[None], *d))[i, 0] - e0[i]) / 0.01 for i, d in enumerate(np.eye(3) * 0.01)]
    r = np.hypot(*np.mgrid[-50:51, -50:51])
    centered = []
    for a in images:
        a = a - np.median(a[r > 45])
        cx, cy = centroid(a)
        centered.append(shift(a, (-cy, -cx), order=5)[30:71, 30:71])
    d = (e(np.array(centered)).T - e0) / unit
    ok = np.abs(d - np.median(d, 0)) < [0.05, 0.05, 0.15]
    return xy[ok.all(1)], (d - d[ok.all(1)].mean(0))[ok.all(1)]


def correct(t):
    """Takes the VIS PSF's variation across the tile, a quadratic through its stars, off what the objects of a table ask for, to first order."""
    xy, d = star_shapes(t.meta["TILE"])
    frame = (9600, 9600, 9600, 9600)
    d = psfex_terms(frame, np.asarray(t["x"]), np.asarray(t["y"]), 6) @ np.linalg.lstsq(psfex_terms(frame, *xy.T, 6), d, rcond=None)[0]
    t = t.copy()
    for response, keys in (("RV", ("s1", "s2", "sT")), ("GV", ("g1", "g2", "dT"))):
        for k, off in zip(keys, np.einsum("nij,nj->ni", np.asarray(t[response], float), d).T):
            t[k] = np.asarray(t[k], float) - off
    return t


def main():
    T = np.load(sys.argv[1], allow_pickle=True)
    left = np.full(4, 0.05)
    _, _, w, use = shear_shear(T, left, AREA)
    reach = w.reshape(-1, use.sum()).sum(0).cumsum()  # S8 shift of an xi+ that is the same in every pair of bins, up to each separation
    per_xi, worst = reach[-1], reach[np.abs(reach).argmax()]
    out, noise, pattern, weights, sizes = {}, [], [], [], []
    for arg in sys.argv[3:]:
        tile, files = arg.split("=")
        real, *halves = [Table.read(f) for f in files.split(",")]
        s, _ = sources(real)
        RV = np.asarray(real["RV"], float)[s]
        r = np.average((RV[:, 0, 0] + RV[:, 1, 1]) / 2, weights=weight(real)[s])
        xy, d = star_shapes(tile)
        z = d[:, 0] + 1j * d[:, 1]
        c = correlate(*xy.T / 600, z)
        pattern.append(r**2 * c.xip), weights.append(1 / (r**4 * c.varxip))
        row = dict(RV=r, stars=len(z), rms=float(np.sqrt(np.mean(np.abs(z) ** 2) / 2)), xi_stars=c.xip.tolist())
        if halves:
            a, b = halves
            where = {q: i for i, q in enumerate(np.asarray(b["row"]))}
            sa, _ = sources(a)
            i = np.array([q for q in np.flatnonzero(sa) if a["row"][q] in where])
            j = np.array([where[a["row"][q]] for q in i])
            d = np.column_stack([np.asarray(a[k], float)[i] - np.asarray(b[k], float)[j] for k in ("s1", "s2")])
            good = np.abs(d - np.median(d, 0)).max(1) < 0.1
            d, u = d[good], weight(a)[i][good]
            c2 = correlate(np.asarray(a["x"])[i][good] / 600, np.asarray(a["y"])[i][good] / 600, d[:, 0] + 1j * d[:, 1], u)
            noise.append(c2.xip / 4)
            row.update(mean_difference=np.average(d, axis=0, weights=u).tolist(), xi_noise=noise[-1].tolist())
        out[tile] = row
        print(tile, {k: np.round(v, 7).tolist() if not isinstance(v, int) else v for k, v in row.items()}, flush=True)
    W = np.array(weights) / np.sum(weights, 0)
    xi = (W * pattern).sum(0)
    e = np.sum(weights, 0) ** -0.5
    print("xi+ from the VIS PSF's pattern, 1e-7", (1e7 * xi).round(2), "+-", (1e7 * e).round(2), " S8 if the last bin held to 83'", per_xi * xi[-1], "+-", per_xi * e[-1], " at worst", worst * xi[-1])
    out["pattern"] = dict(xi=xi.tolist(), error=e.tolist(), S8=per_xi * xi[-1], S8_error=per_xi * e[-1], S8_worst=worst * xi[-1])
    if noise:
        m = np.mean(noise, 0)
        print("xi+ from the stack's noise, 1e-7", (1e7 * m).round(2), " S8", per_xi * m[-1], " at worst", worst * m[-1])
        out["noise"] = dict(xi=m.tolist(), S8=per_xi * m[-1], S8_worst=worst * m[-1])
    json.dump(out, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
