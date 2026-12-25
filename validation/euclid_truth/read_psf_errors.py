"""The PSF error that stars and galaxies ask for, from the tables of `predict_cfis.py`: g1, g2 and dT/T in 1e-3, clipped at 4 sigma, by size."""
import sys

from astropy.table import Table
import numpy as np

FLOOR = dict(g1=0.01, g2=0.01, dT=0.05)  # the PSF's own scatter from place to place


def mean(x, e, floor):
    ok = np.isfinite(x) & np.isfinite(e)
    x, e = x[ok], e[ok]
    middle = np.median(x)
    keep = np.abs(x - middle) < 4 * np.maximum(1.4826 * np.median(np.abs(x - middle)), 1e-9)
    x, w = x[keep], 1 / (e[keep] ** 2 + floor**2)
    m = (w * x).sum() / w.sum()
    return m, np.sqrt((w**2 * (x - m) ** 2).sum()) / w.sum(), keep.sum()


def samples(t, limit=23.0):
    a = lambda k: np.asarray(t[k], float)
    star, size = a("POINT_LIKE_PROB") > 0.9, a("SERSIC_SERSIC_VIS_RADIUS")
    base = (a("neighbour") > 2.5) & (a("mag") < limit)
    gal = base & (a("POINT_LIKE_PROB") < 0.1)
    yield "stars", base & star
    for lo, hi in ((0.05, 0.35), (0.35, 0.6), (0.6, 1.0), (1.0, 3.0)):
        yield f'galaxies {lo:.2f}-{hi:.2f}"', gal & (size > lo) & (size < hi)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        t = Table.read(path)
        print(path)
        for name, s in samples(t):
            out = [mean(np.asarray(t[k], float)[s], np.asarray(t[k + "_err"], float)[s], FLOOR[k]) for k in FLOOR]
            print(f"   {name:22s}", "  ".join(f"{k} {m*1e3:+6.1f}±{e*1e3:4.1f}" for k, (m, e, _) in zip(FLOOR, out)), " n", out[2][2])
