"""A PSF for one image from its own stars, and a deep PSF for a sharper image from a stack.

`StarPSF` makes every pixel of the PSF a polynomial of the place, as PSFEx does, and judges each star with a model that never saw it.
`stack_stars` averages stars far into their wings, for a PSF that is almost the same across the image.

An image is any function ``cut(x, y, side)`` that returns the ``side`` x ``side`` pixels centered on the pixel nearest to 0-based
``x, y``, or None as its first value where they leave the image. Its second value isn't used here.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import shift
from scipy.spatial import cKDTree

from narcissus.survey.surveys.unions_conditions import psfex_terms

__all__ = ["StarPSF", "centroid", "isolated", "stack_stars"]


def centroid(s, sigma=2.0, steps=10):
    """Center of a star about the middle pixel, with a Gaussian weight that follows it."""
    half = s.shape[0] // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    cx = cy = 0.0
    for _ in range(steps):
        w = s * np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / sigma**2)
        cx, cy = cx + 2 * ((w * xx).sum() / w.sum() - cx), cy + 2 * ((w * yy).sum() / w.sum() - cy)
    return cx, cy


def isolated(xy, stars, flux, light, radius, share=0.01):
    """Those of the rows ``stars`` with no other object above ``share`` of their ``flux`` within ``radius`` pixels, by its ``light``."""
    tree = cKDTree(xy)
    return np.array([i for i in stars if not any(light[j] > share * flux[i] for j in tree.query_ball_point(xy[i], radius) if j != i)], int)


class StarPSF:
    """Polynomial PSF of ``order`` from the objects ``stars`` (rows of ``xy``) of an image, on its own pixels.

    ``full`` holds the model's images. ``folds[k]`` is the model without the stars of ``part == k``, and is used for those.
    ``row`` lists the stars that survive the cuts on their centers and on their distance from the smooth trend."""

    def __init__(self, cut, xy, stars, order=2, side=49, folds=5):
        half = side // 2
        r = np.hypot(*np.mgrid[-half : half + 1, -half : half + 1])
        big = np.hypot(*np.mgrid[-32:33, -32:33])
        stamps, row = [], []
        for i in stars:
            s = cut(*xy[i], 65)[0]
            if s is None or not np.isfinite(s).all():
                continue
            s = s - np.median(s[big > 29])
            cx, cy = centroid(s, 3.5, 20)
            if np.hypot(cx, cy) > 2:
                continue
            s = shift(s, (-cy, -cx), order=5)[32 - half : 33 + half, 32 - half : 33 + half]
            total = s[r <= 15].sum()
            if not np.isfinite(total) or total == 0:  # a coadd is empty in places, and one NaN would reject every star below
                continue
            stamps.append(s / total)
            row.append(i)
        stamps, row = np.array(stamps), np.array(row)
        self.frame = tuple(float(v) for v in (xy[row, 0].mean(), np.ptp(xy[row, 0]) / 2, xy[row, 1].mean(), np.ptp(xy[row, 1]) / 2))
        self.n, self.side = (order + 1) * (order + 2) // 2, side
        good = np.ones(len(row), bool)
        for _ in range(4):  # galaxies, binaries and saturated stars leave the smooth trend
            basis = self.fit(stamps[good], xy[row[good]])
            miss = np.sqrt((((stamps - self.at(xy[row], basis)) ** 2) * (r <= 10)).sum((1, 2)))
            good = miss < np.median(miss) + 4 * 1.4826 * np.median(np.abs(miss - np.median(miss)))
        self.row, self.xy, self.stamps = row[good], xy[row[good]], stamps[good]
        self.part = np.random.default_rng(3).permutation(len(self.row)) % folds
        self.full = self.fit(self.stamps, self.xy)
        self.folds = [self.fit(self.stamps[self.part != k], self.xy[self.part != k]) for k in range(folds)]

    def terms(self, xy):
        return psfex_terms(self.frame, *np.asarray(xy, float).T, self.n)

    def fit(self, stamps, xy):
        return np.linalg.lstsq(self.terms(xy), stamps.reshape(len(stamps), -1), rcond=None)[0].reshape(self.n, self.side, self.side)

    def at(self, xy, basis=None):
        p = np.tensordot(self.terms(np.atleast_2d(xy)), self.full if basis is None else basis, axes=1)
        return p / p.sum((1, 2), keepdims=True)

    def of(self, row, xy):
        """The PSF of object ``row``, from the model that never saw it."""
        k = np.flatnonzero(self.row == row)
        return self.at(xy, self.folds[self.part[k[0]]] if len(k) else None)[0]


def stack_stars(cut, xy, stars, side=81):
    """Clipped mean of recentered stars, averaged around rings beyond 15 pixels, with unit sum. Also returns the number of stars."""
    r = np.hypot(*np.mgrid[-50:51, -50:51])
    stamps = []
    for i in stars:
        s = cut(*xy[i], 101)[0]
        if s is None or not np.isfinite(s).all():
            continue
        cx, cy = centroid(s)
        s = shift(s, (-cy, -cx), order=5)
        s -= np.median(s[r > 45])
        stamps.append(s / s[r <= 10].sum())
    stamps = np.array(stamps)
    middle = np.median(stamps, 0)
    spread = 1.4826 * np.median(np.abs(stamps - middle), 0)
    keep = np.abs(stamps - middle) < 4 * spread + 1e-9
    m = (stamps * keep).sum(0) / keep.sum(0)
    ring = np.rint(r).astype(int)
    rings = np.bincount(ring.ravel(), m.ravel()) / np.bincount(ring.ravel())
    m = np.where(r > 15, rings[ring], m)
    h = side // 2
    m = m[50 - h : 51 + h, 50 - h : 51 + h] * (r[50 - h : 51 + h, 50 - h : 51 + h] <= h)
    return m / m.sum(), len(stamps)
