"""How far apart may the leftovers of galaxies and stars be in test 3 when both see the same PSF error?

usage: sampling.py N OUT.json REAL.fits ... --control CONTROL.fits ...
``R`` is the response of the fit before its correction for VIS noise, which raises the response by 10 to 30%. So the frozen test 3, corrected shears
with ``R``, predicts too little from the stars. Here both sides are alike: "raw" takes shears before that correction with ``R``; "corrected" scales ``R``
to the response that the spoiled PSF (0.01 in g1) measures in each tile; "frozen" is the test as it was.
The PSF error is a random field minus the quadratic that the tile's PSF stars would fit to it; its amplitude in each tile matches the stars' own xi+.
Stars and galaxies sit where they are, galaxies keep their measured shears turned at random, and the test's own statistic is taken.
"""
import json
import sys

from astropy.table import Table
import numpy as np
import treecorr

from tests import SEP, WRONG, pick, sources
from tomography import weight


def terms(x, y):
    x, y = (x - 9600) / 9600, (y - 9600) / 9600
    return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])


def run(x, y, g, w=None):
    c = treecorr.GGCorrelation(**{k: v for k, v in SEP.items()})
    c.process(treecorr.Catalog(x=x / 600, y=y / 600, x_units="arcmin", y_units="arcmin", g1=g.real, g2=g.imag, w=w))
    return c


def gain(t, u):
    """Measured over linear response of the corrected shear to a PSF error."""
    s, _ = sources(t)
    where = {r: i for i, r in enumerate(np.asarray(u["row"]))}
    k = np.array([i for i in np.flatnonzero(s) if t["row"][i] in where])
    j = np.array([where[t["row"][i]] for i in k])
    d = np.asarray(t["s1"], float)[k] - np.asarray(u["s1"], float)[j]
    ok, w = np.abs(d) < 0.3, weight(t)[k]
    return np.average(d[ok], weights=w[ok]) / WRONG[0] / np.average(np.asarray(t["R"])[k][ok, 0, 0], weights=w[ok])


class Tile:
    def __init__(self, t, u, length, mode):
        a = lambda k: np.asarray(t[k], float)
        s, x = sources(t)
        if mode == "raw":
            x = x + np.column_stack([a("s1_bias"), a("s2_bias")])
        z = a("g1") + 1j * a("g2")
        q = pick(t, "stars")
        q &= np.abs(z - np.median(z[q].real) - 1j * np.median(z[q].imag)) < 0.05
        self.w, R = weight(t)[s], np.asarray(t["R"])[s]
        self.R = np.average(R[:, 0, 0] + R[:, 1, 1], weights=self.w) / 2 * (gain(t, u) if mode == "corrected" else 1)
        self.gx, self.gy, self.sx, self.sy = a("x")[s], a("y")[s], a("x")[q], a("y")[q]
        self.g, self.z = (x[:, 0] + 1j * x[:, 1])[s], z[q] - z[q].mean()
        self.fit = np.asarray(t["psf_star"])[q]
        px, py = np.r_[self.sx, self.gx] / 600, np.r_[self.sy, self.gy] / 600
        C = np.exp(-np.hypot(px[:, None] - px, py[:, None] - py) / length)
        self.L = np.linalg.cholesky(C + 1e-6 * np.eye(len(px)))
        p, c = run(self.sx, self.sy, z[q]), run(self.gx, self.gy, self.g, self.w)
        self.xi, self.data = p.xip[:3], (c.xip, c.weight, self.R**2 * p.xip, self.R**4 * p.varxip)
        rng = np.random.default_rng(4)
        self.noise = np.var([run(self.gx, self.gy, self.g * np.exp(2j * np.pi * rng.random(len(self.g))), self.w).xip for _ in range(40)], 0)
        self.power = 1.0

    def field(self, rng):
        n = len(self.sx)
        e = self.L @ (rng.normal(size=(len(self.L), 2)) @ [1, 1j])
        A = terms(np.r_[self.sx, self.gx], np.r_[self.sy, self.gy])
        k = np.flatnonzero(self.fit)
        e = e - A @ np.linalg.lstsq(A[k], e[k], rcond=None)[0]
        return e[:n], e[n:]

    def calibrate(self, rng, n=30):
        m = np.mean([run(self.sx, self.sy, self.field(rng)[0]).xip[:3] for _ in range(n)], 0)
        self.power = max((self.xi * m).sum() / (m**2).sum(), 0)
        self.sd = np.sqrt(max(np.mean(np.abs(self.z) ** 2) - self.power * np.mean([np.mean(np.abs(self.field(rng)[0]) ** 2) for _ in range(5)]), 1e-8) / 2)

    def draw(self, rng):
        s, g = self.field(rng)
        s = np.sqrt(self.power) * s + self.sd * (rng.normal(size=(len(s), 2)) @ [1, 1j])
        c = run(self.gx, self.gy, self.g * np.exp(2j * np.pi * rng.random(len(g))) + self.R * np.sqrt(self.power) * g, self.w)
        p = run(self.sx, self.sy, s)
        return c.xip, c.weight, self.R**2 * p.xip, self.R**4 * p.varxip


def combine(tiles, draws):
    x, w, s, v = map(np.array, zip(*draws))
    w = w / w.sum(0)
    noise = (w**2 * [t.noise for t in tiles]).sum(0)
    return (w * x).sum(0), (w * s).sum(0), noise, (w**2 * v).sum(0)


def main():
    k = sys.argv.index("--control")
    n, out, files, control = int(sys.argv[1]), sys.argv[2], sys.argv[3:k], sys.argv[k + 1 :]
    result = {}
    for mode, length in (("frozen", 4.0), ("raw", 4.0), ("corrected", 4.0), ("raw", 2.0), ("raw", 8.0)):
        rng = np.random.default_rng(7)
        tiles = [Tile(Table.read(f), Table.read(u), length, mode) for f, u in zip(files, control)]
        for t in tiles:
            t.calibrate(rng)
        chi = lambda x, s, a, b: ((x - s) ** 2 / (a + b)).sum()
        X, S, A, B = combine(tiles, [t.data for t in tiles])
        data = chi(X, S, A, B)
        mocks = [combine(tiles, [t.draw(rng) for t in tiles]) for _ in range(n)]
        C = np.array([chi(*m) for m in mocks])
        x, s = np.array([m[0] for m in mocks]), np.array([m[1] for m in mocks])
        result[f"{mode} {length}"] = dict(chi2=data, mocks=np.percentile(C, [16, 50, 84, 95, 99]).tolist(), p=float((C >= data).mean()), galaxies=X.tolist(), stars=S.tolist(), noise=np.sqrt(A).tolist(),
                                          scatter=(x - s).std(0).tolist(), mock_galaxies=x.mean(0).tolist(), mock_stars=s.mean(0).tolist(), R=[t.R for t in tiles])
        print(f"{mode}, length {length}': chi2 {data:.1f}; mocks 16/50/84/95/99% {np.percentile(C, [16, 50, 84, 95, 99]).round(1)}; p {(C >= data).mean():.3f}; R", np.round([t.R for t in tiles], 2))
        for name, v in (("galaxies", X), ("stars", S), ("shape noise", np.sqrt(A)), ("scatter in mocks", (x - s).std(0)), ("mock galaxies", x.mean(0)), ("mock stars", s.mean(0))):
            print(f"   {name:17s}", (1e5 * v).round(2), flush=True)
    json.dump(result, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
