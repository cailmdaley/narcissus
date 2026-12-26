"""Do stars and galaxies hold the same PSF error? Statistics for the leftovers of `leftover`.

A wrong PSF model makes every star and every galaxy near it ask for the same correction. `clipped_mean` and `slope` compare what they ask for on
average and along the PSF's own ellipticity. `Field` compares them in pairs: galaxies with galaxies, galaxies with stars, stars with stars. It draws
mocks in which both see one patchy error at their real places, because a few hundred stars and the galaxies sample such an error differently.

Shears are complex, g1 + i g2, on flat axes in arcminutes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from narcissus.survey.surveys.unions_conditions import psfex_terms

__all__ = ["SEPARATIONS", "Field", "clipped_mean", "compare_slopes", "correlate", "delete_one", "neighborhood", "patches", "slope"]

SEPARATIONS = dict(min_sep=1.0, max_sep=20.0, nbins=5, sep_units="arcmin", bin_slop=0.1, num_threads=1)


def patches(x, y, n=6, lo=100, width=19000):
    """Which of ``n`` x ``n`` squares each object is in."""
    f = lambda v: np.clip(((np.asarray(v) - lo) / width * n).astype(int), 0, n - 1)
    return f(x) * n + f(y)


def delete_one(num, den):
    """A ratio of sums over patches, and its error from leaving out one patch at a time."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    d = (num.sum() - num) / (den.sum() - den)
    return num.sum() / den.sum(), np.sqrt((len(d) - 1) / len(d) * ((d - d.mean()) ** 2).sum())


def clipped_mean(x, e, floor, part):
    """Weighted mean of ``x`` with errors ``e`` and an extra scatter ``floor``, 5 sigma about the median: value, error over patches, number used."""
    ok = np.isfinite(x) & np.isfinite(e) & (e > 0)
    x, e, part = x[ok], e[ok], part[ok]
    s = np.sqrt(e**2 + floor**2)
    k = np.abs(x - np.median(x)) < 5 * s
    x, w, part = x[k], 1 / s[k] ** 2, part[k]
    a, b = np.bincount(part, w * x), np.bincount(part, w)
    return *delete_one(a[b > 0], b[b > 0]), k.sum()


def slope(x, p, w, part, n=36):
    """Sums over patches whose ratio is the slope of ``x`` on ``p`` (two components, one slope), each about its weighted mean, for `delete_one`."""
    p = p - np.average(p, axis=0, weights=w)
    x = x - np.average(x, axis=0, weights=w)
    return np.bincount(part, w * (x * p).sum(1), minlength=n), np.bincount(part, w * (p**2).sum(1), minlength=n)


def correlate(x, y, g, w=None, other=None):
    """treecorr's shear correlation of one set of objects, or with ``other = (x, y, g)``."""
    import treecorr

    cat = lambda x, y, g, w=None: treecorr.Catalog(x=x, y=y, x_units="arcmin", y_units="arcmin", g1=g.real, g2=g.imag, w=w)
    c = treecorr.GGCorrelation(**SEPARATIONS)
    c.process(cat(x, y, g, w), *([] if other is None else [cat(*other)]))
    return c


@dataclass
class Field:
    """Leftovers of galaxies and stars in one tile, and mocks in which both hold the same patchy PSF error.

    Galaxies: places ``gx, gy``, shears ``g``, weights ``w``, and ``R``, their mean response to a PSF error. Stars: ``sx, sy`` and ``z``, the PSF
    shear each asks for. ``used`` marks the stars that made the PSF model: the mock error is a random field with correlations exp(-r/``length``)
    minus the quadratic that these stars would fit to it. `calibrate` matches its strength to the stars' own xi+ below 6'."""

    gx: np.ndarray
    gy: np.ndarray
    g: np.ndarray
    w: np.ndarray
    R: float
    sx: np.ndarray
    sy: np.ndarray
    z: np.ndarray
    used: np.ndarray
    length: float = 4.0
    each: np.ndarray | float | None = None  # a response for every galaxy of the mocks, in place of R
    power: float = field(default=1.0, init=False)

    def __post_init__(self):
        px, py = np.r_[self.sx, self.gx], np.r_[self.sy, self.gy]
        C = np.exp(-np.hypot(px[:, None] - px, py[:, None] - py) / self.length)
        self.L = np.linalg.cholesky(C + 1e-6 * np.eye(len(px)))
        self.A = psfex_terms((px.mean(), np.ptp(px) / 2, py.mean(), np.ptp(py) / 2), px, py, 6)
        self.stars_xi = correlate(self.sx, self.sy, self.z).xip[:3]
        self.z = self.z - self.z.mean()
        rng = np.random.default_rng(4)
        self.noise = np.var([correlate(self.gx, self.gy, self.turned(rng), self.w).xip for _ in range(40)], 0)  # shape noise in xi+ of the galaxies

    def turned(self, rng):
        return self.g * np.exp(2j * np.pi * rng.random(len(self.g)))

    def error(self, rng):
        """One draw of the shared error, at the stars and at the galaxies."""
        n = len(self.sx)
        e = self.L @ (rng.normal(size=(len(self.L), 2)) @ [1, 1j])
        k = np.flatnonzero(self.used)
        e = e - self.A @ np.linalg.lstsq(self.A[k], e[k], rcond=None)[0]
        return e[:n], e[n:]

    def calibrate(self, rng, n=30):
        m = np.mean([correlate(self.sx, self.sy, self.error(rng)[0]).xip[:3] for _ in range(n)], 0)
        self.power = max((self.stars_xi * m).sum() / (m**2).sum(), 0)
        left = np.mean(np.abs(self.z) ** 2) - self.power * np.mean([np.mean(np.abs(self.error(rng)[0]) ** 2) for _ in range(5)])
        self.sd = np.sqrt(max(left, 1e-8) / 2)

    def mock(self, rng):
        """Shears of the galaxies and of the stars: their own noise plus one shared error."""
        s, g = self.error(rng)
        s = np.sqrt(self.power) * s + self.sd * (rng.normal(size=(len(s), 2)) @ [1, 1j])
        return self.turned(rng) + (self.R if self.each is None else self.each) * np.sqrt(self.power) * g, s

    def against_stars(self, g, z):
        """xi+ of the galaxies, its pair weight, what the stars predict for it, and that prediction's shape-noise variance."""
        c, p = correlate(self.gx, self.gy, g, self.w), correlate(self.sx, self.sy, z)
        return c.xip, c.weight, self.R**2 * p.xip, self.R**4 * p.varxip

    def pairs(self, g, z):
        """xi+ of galaxies x galaxies, galaxies x stars and stars x stars, each set about its own mean."""
        g, z = g - np.average(g, weights=self.w), z - z.mean()
        return np.array([correlate(self.gx, self.gy, g, self.w).xip, correlate(self.gx, self.gy, g, self.w, (self.sx, self.sy, z)).xip, correlate(self.sx, self.sy, z).xip])

    def galaxies_only(self, g, z):
        """The part of the galaxies' xi+ that the stars' error doesn't explain: zero if both hold one error."""
        gg, gs, ss = self.pairs(g, z)
        return gg - 2 * self.R * gs + self.R**2 * ss


def neighborhood(x, y, z, sx, sy, width=2.0, itself=None):
    """What the stars around each place ask for: the mean of ``z`` at ``sx, sy`` under a Gaussian of ``width`` arcmin.

    ``itself`` gives, for a place that is itself a star, that star's index, which is left out (-1 elsewhere)."""
    k = np.exp(-0.5 * ((x[:, None] - sx) ** 2 + (y[:, None] - sy) ** 2) / width**2)
    if itself is not None:
        i = np.flatnonzero(itself >= 0)
        k[i, itself[i]] = 0
    return k @ z / k.sum(1).reshape(-1, *[1] * (z.ndim - 1))


def compare_slopes(x, p, w, part, groups, n):
    """Slopes of ``x`` on ``p`` in several ``groups`` of objects, and the covariance of all of them from leaving out one of ``n`` patches at a time.

    ``x`` and ``p`` are ``(objects, components)``. Subtract their means over whatever they should be blind to, such as each tile, beforehand."""
    num = np.array([np.bincount(part[g], w[g] * (x[g] * p[g]).sum(1), minlength=n) for g in groups])
    den = np.array([np.bincount(part[g], w[g] * (p[g] ** 2).sum(1), minlength=n) for g in groups])
    use = den.sum(0) > 0
    num, den = num[:, use], den[:, use]
    d = (num.sum(1, keepdims=True) - num) / (den.sum(1, keepdims=True) - den)
    m = d.shape[1]
    return num.sum(1) / den.sum(1), (m - 1) / m * (d - d.mean(1, keepdims=True)) @ (d - d.mean(1, keepdims=True)).T, m
