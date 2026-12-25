"""A PSF for the CFIS mosaic from its own stars: every pixel a polynomial of the place, as PSFEx does.

The PSF stamps that Euclid ships for this mosaic are 7% larger in area than its stars and don't follow their shapes.
Stars are in five parts. ``folds[k]`` is the model without part ``k``, and judges it; ``full`` has all of them.
"""
import numpy as np
from scipy.ndimage import shift
from scipy.spatial import cKDTree

from narcissus.survey.surveys.unions_conditions import psfex_terms
from star_stack import centroid

TERMS = {0: 1, 1: 3, 2: 6, 3: 10}


class StarPSF:
    def __init__(self, C, c, order=2, side=49, lo=18.0, hi=21.0, folds=5):
        xy = np.column_stack(C.pixel(c["RIGHT_ASCENSION"], c["DECLINATION"]))
        f, total = np.array(c["FLUX_VIS_PSF"]), np.array(c["FLUX_DETECTION_TOTAL"])
        mag, tree = 23.9 - 2.5 * np.log10(np.maximum(f, 1e-9)), cKDTree(xy)
        pick = np.flatnonzero((np.array(c["POINT_LIKE_PROB"]) > 0.9) & (mag > lo) & (mag < hi) & (np.array(c["SPURIOUS_FLAG"]) == 0))
        half = side // 2
        r = np.hypot(*np.mgrid[-half : half + 1, -half : half + 1])
        big = np.hypot(*np.mgrid[-32:33, -32:33])
        stamps, row = [], []
        for i in pick:
            if any(total[j] > 0.01 * f[i] for j in tree.query_ball_point(xy[i], 45) if j != i):
                continue
            s, _ = C.cut(*xy[i], 65)
            if s is None or not np.isfinite(s).all():
                continue
            s = s - np.median(s[big > 29])
            cx, cy = centroid(s, 3.5, 20)
            if np.hypot(cx, cy) > 2:
                continue
            s = shift(s, (-cy, -cx), order=5)[32 - half : 33 + half, 32 - half : 33 + half]
            total_flux = s[r <= 15].sum()
            if not np.isfinite(total_flux) or total_flux == 0:  # the mosaic is empty here, and one NaN would reject every star below
                continue
            stamps.append(s / total_flux)
            row.append(i)
        stamps, row = np.array(stamps), np.array(row)
        self.frame = tuple(float(v) for v in (xy[row, 0].mean(), np.ptp(xy[row, 0]) / 2, xy[row, 1].mean(), np.ptp(xy[row, 1]) / 2))
        self.n, self.side = TERMS[order], side
        # Outliers from the field's smooth trend: galaxies, binaries, saturated stars.
        good = np.ones(len(row), bool)
        for _ in range(4):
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
        """PSF of object ``row``, without the part of the stars it belongs to."""
        k = np.flatnonzero(self.row == row)
        return self.at(xy, self.folds[self.part[k[0]]] if len(k) else None)[0]


if __name__ == "__main__":
    import galsim

    from sky import catalog, cfis

    C, c = cfis(), catalog()
    moments = lambda s: galsim.hsm.FindAdaptiveMom(galsim.Image(s, scale=0.1))
    measure = lambda s: (lambda m: (m.moments_sigma**2, m.observed_shape.g1, m.observed_shape.g2))(moments(s))
    for order in TERMS:
        P = StarPSF(C, c, order)
        star = np.array([measure(s) for s in P.stamps])
        own = np.array([measure(P.of(i, x)) for i, x in zip(P.row, P.xy)])
        ship = np.array([measure(C.psf(*x)) for x in P.xy])
        line = lambda m: "dT/T %+.4f sd %.3f   dg1 %+.4f sd %.4f r %.2f   dg2 %+.4f sd %.4f r %.2f" % (
            np.mean(star[:, 0] / m[:, 0] - 1), np.std(star[:, 0] / m[:, 0] - 1), np.mean(star[:, 1] - m[:, 1]), np.std(star[:, 1] - m[:, 1]), np.corrcoef(star[:, 1], m[:, 1])[0, 1],
            np.mean(star[:, 2] - m[:, 2]), np.std(star[:, 2] - m[:, 2]), np.corrcoef(star[:, 2], m[:, 2])[0, 1])
        print("order", order, len(P.row), "stars, held out:", line(own))
    print("shipped stamps:             ", line(ship))
