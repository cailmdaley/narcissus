"""The PSF change that stars and galaxies ask for, by size and brightness, from tables of leftover.py. Errors: delete-one over 36 patches of the tile."""
import sys

from astropy.table import Table
import numpy as np

from narcissus.measure import shared_error
from narcissus.measure.shared_error import clipped_mean

FLOOR = dict(g1=0.006, g2=0.006, dT=0.045)  # scatter of the PSF model from place to place, held-out bright stars of the development tile


def patches(t):
    return shared_error.patches(t["x"], t["y"])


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
        yield f'galaxies {lo:.2f}-{hi:.2f}"', g & (m > 20) & (m < 23) & (size > lo) & (size < hi)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        t = Table.read(path)
        part = patches(t)
        print(path)
        for name, s in samples(t):
            if s.sum() < 20:
                continue
            out = [clipped_mean(np.asarray(t[k], float)[s], np.asarray(t[k + "_err"], float)[s], f, part[s]) for k, f in FLOOR.items()]
            print(f"   {name:24s}", "  ".join(f"{k} {1e3*m:+6.1f}±{1e3*e:4.1f}" for k, (m, e, _) in zip(FLOOR, out)), " n", out[2][2])
