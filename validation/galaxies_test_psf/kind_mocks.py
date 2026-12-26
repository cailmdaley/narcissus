"""Mocks for by_kind.py in which every star and galaxy holds one patchy PSF error. usage: kind_mocks.py N OUT.json TABLE ... [--wide] [--length ARCMIN]

by_kind.py takes its errors from leaving out patches. That misses that a few hundred stars and the galaxies sample a patchy error at different places.
Here the objects keep their places, weights, and kinds. Each tile's error is a random field with correlations exp(-r / 4') less the quadratic that the
stars' PSF model would absorb, as strong as the correlation between neighboring stars demands. The mocks' mean and covariance then judge the real tiles.
"""
import json
import sys

from astropy.table import Table
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import f as fisher

from by_kind import NUMBERS, SPLITS, against_stars, measure, prepare
from narcissus.survey.surveys.unions_conditions import psfex_terms

SIDE = np.linspace(0, 19200, 33)
robust = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))


def shared(t, number, wide):
    """Covariance of what each star asks for with what the stars around it ask for."""
    d = prepare(t, number, wide)
    s, w = d["star"], d["w"][d["star"]]
    about = lambda v: v[s] - np.average(v[s], axis=0, weights=w)
    return np.average((about(d["x"]) * about(d["p"])).sum(1), weights=w)


class Tile:
    def __init__(self, t, root, rng, wide=False):
        self.t, self.root = t.copy(), root
        self.xy = np.column_stack([np.asarray(t["x"], float), np.asarray(t["y"], float)])
        p, m = np.asarray(t["POINT_LIKE_PROB"]), np.asarray(t["mag"])
        self.star = (p > 0.9) & (m > 18.5) & (m < 22) & (np.asarray(t["neighbour"]) > 2.5)
        self.made = self.star & (m < 21)  # the stars of the PSF model
        x, y = self.xy.T
        self.A = psfex_terms((x.mean(), np.ptp(x) / 2, y.mean(), np.ptp(y) / 2), x, y, 6)
        self.strength, self.noise = {}, {}
        for number, keys in (("error shape", ("g1", "g2")), ("error size", ("dT",))):
            unit, made = [], self.t.copy()
            for _ in range(30):
                f = 0.01 * self.field(rng)  # small, so that nothing is clipped
                for i, k in enumerate(keys):
                    made[k] = f[:, i]
                unit.append(shared(made, number, wide) / 0.01**2)
            power = max(shared(t, number, wide) / np.mean(unit), 0)
            for i, k in enumerate(keys):
                self.strength[k] = np.sqrt(power)
                e = np.hypot(np.asarray(t[k + "_err"], float), np.asarray(t[k + "_vis"], float))
                v, ok = np.asarray(t[k], float), np.isfinite(e) & np.isfinite(np.asarray(t[k], float))
                galaxy = ok & (p < 0.1) & (m > 20) & (m < 24)
                spread = np.var(self.field(rng)[self.star, i]) * power
                extra = max(robust(v[self.star & ok]) ** 2 - spread - np.median(e[self.star & ok]) ** 2, 0)
                self.noise[k] = np.where(self.star, np.sqrt(e**2 + extra), e * robust(v[galaxy] / e[galaxy]))

    def field(self, rng):
        """Three smooth maps (g1, g2, dT) of unit variance, less the quadratic fitted to the model's stars, at every object."""
        maps = (self.root @ rng.normal(size=(len(self.root), 3))).reshape(len(SIDE), len(SIDE), 3)
        f = RegularGridInterpolator((SIDE, SIDE), maps, bounds_error=False, fill_value=None)(self.xy[:, ::-1])
        return f - self.A @ np.linalg.lstsq(self.A[self.made], f[self.made], rcond=None)[0]

    def mock(self, rng):
        f = self.field(rng)
        for i, k in enumerate(("g1", "g2", "dT")):
            self.t[k] = self.strength[k] * f[:, i] + self.noise[k] * rng.normal(size=len(f))
        return self.t


def differences(tables, number, wide):
    names, v, C, m, _ = measure(tables, number, wide)
    use = np.arange(1, len(v))
    d, e, _, _ = against_stars(v, C, m, use, number.startswith("error"))
    tests = {"all galaxies": [1], **{s: [2 + 3 * i + q for q in range(3)] for i, s in enumerate(SPLITS)}}
    return names[1:], d, e, {k: against_stars(v, C, m, u, False)[3] for k, u in tests.items()}, tests


def main(n, out, *files):
    length = 4.0
    wide, files = "--wide" in files, [f for f in files if f != "--wide"]
    if "--length" in files:
        k = files.index("--length")
        length, files = float(files[k + 1]), files[:k]
    rng = np.random.default_rng(11)
    gx, gy = (v.ravel() / 600 for v in np.meshgrid(SIDE, SIDE))
    root = np.linalg.cholesky(np.exp(-np.hypot(gx[:, None] - gx, gy[:, None] - gy) / length) + 1e-6 * np.eye(gx.size))
    tables = [Table.read(f) for f in files]
    tiles = [Tile(t, root, rng, wide) for t in tables]
    print("strength of the shared error per tile:", [{k: round(float(v), 4) for k, v in t.strength.items()} for t in tiles], flush=True)
    draws = {q: [] for q in NUMBERS}
    for i in range(int(n)):
        made = [t.mock(rng) for t in tiles]
        for q in NUMBERS:
            draws[q].append(differences(made, q, wide))
        if i % 50 == 49:
            print(i + 1, flush=True)
    result = dict(length=length, strength=[t.strength for t in tiles])
    for q in NUMBERS:
        names, d, e, p, tests = differences(tables, q, wide)
        D, E = (np.array([r[k] for r in draws[q]]) for k in (1, 2))
        mean, C = D.mean(0), np.cov(D.T)
        print(f"== {q}: galaxies minus stars; the mocks' scatter is {np.median(D.std(0) / np.median(E, 0)):.2f} times the errors from patches")
        r = dict(kinds={k: dict(value=d[i], mocks=mean[i], error=C[i, i] ** 0.5, patches=e[i]) for i, k in enumerate(names)}, tests={})
        for s, use in tests.items():
            u, k, N = np.array(use) - 1, len(use), len(D)
            chi2 = (d[u] - mean[u]) @ np.linalg.solve(C[np.ix_(u, u)], d[u] - mean[u])
            pm = float(fisher.sf(chi2 * (N - k) / (k * (N - 1)), k, N - k))
            false = float(np.mean([x[3][s] < 0.01 for x in draws[q]]))
            r["tests"][s] = dict(p_patches=p[s], p_mocks=pm, false_hints=false)
            print(f"   {s:26s} p {p[s]:.4f} from patches, {pm:.4f} from mocks; {100 * false:4.1f}% of mocks give a hint   ", "  ".join(f"{d[i]:+.3f}±{C[i, i] ** 0.5:.3f} (mocks {mean[i]:+.3f})" for i in u))
        result[q] = r
    json.dump(result, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(*sys.argv[1:])
