"""The PSF change that stars and galaxies ask for, by size and brightness, from tables of leftover.py. Errors: delete-one over 36 patches of the tile."""
import sys

from astropy.table import Table
import numpy as np

FLOOR = dict(g1=0.006, g2=0.006, dT=0.045)  # scatter of the PSF model from place to place, held-out bright stars of the development tile


def clipped(x, e, floor, part):
    ok = np.isfinite(x) & np.isfinite(e) & (e > 0)
    x, e, part = x[ok], e[ok], part[ok]
    s = np.sqrt(e**2 + floor**2)
    k = np.abs(x - np.median(x)) < 5 * s
    x, w, part = x[k], 1 / s[k] ** 2, part[k]
    a, b = np.bincount(part, w * x, minlength=part.max() + 1), np.bincount(part, w, minlength=part.max() + 1)
    a, b = a[b > 0], b[b > 0]
    d = (a.sum() - a) / (b.sum() - b)
    return a.sum() / b.sum(), np.sqrt((len(d) - 1) / len(d) * ((d - d.mean()) ** 2).sum()), k.sum()


def patches(t, n=6):
    f = lambda v: np.clip(((np.asarray(v) - 100) / 19000 * n).astype(int), 0, n - 1)
    return f(t["x"]) * n + f(t["y"])


def samples(t):
    a = lambda k: np.asarray(t[k], float)
    p, m, size = a("POINT_LIKE_PROB"), a("mag"), a("SERSIC_SERSIC_VIS_RADIUS")
    base = a("neighbour") > 2.5
    star, g = base & (p > 0.9), base & (p < 0.1)
    yield "stars 18.5-20", star & (m < 20)
    yield "stars 20-21", star & (m > 20) & (m < 21)
    yield "stars 21-22.5", star & (m > 21) & (m < 22.5)
    small = g & (size > 0.05) & (size < 0.6)
    for lo, hi in ((20, 22), (22, 23), (23, 24)):
        yield f"galaxies {lo}-{hi}, < 0.6", small & (m > lo) & (m < hi)
    for lo, hi in ((0.05, 0.35), (0.35, 0.6), (0.6, 1.0), (1.0, 3.0)):
        yield f'galaxies {lo:.2f}-{hi:.2f}"', g & (m > 20) & (m < 23.5) & (size > lo) & (size < hi)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        t = Table.read(path)
        part = patches(t)
        print(path)
        for name, s in samples(t):
            if s.sum() < 20:
                continue
            out = [clipped(np.asarray(t[k], float)[s], np.asarray(t[k + "_err"], float)[s], f, part[s]) for k, f in FLOOR.items()]
            print(f"   {name:24s}", "  ".join(f"{k} {1e3*m:+6.1f}±{1e3*e:4.1f}" for k, (m, e, _) in zip(FLOOR, out)), " n", out[2][2])
