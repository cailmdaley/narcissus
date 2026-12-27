"""Do galaxies answer a known PSF error as stars do? usage: response.py OUT.json TRUE.fits WRONG.fits [TRUE.fits WRONG.fits ...]

Both tables of a tile come from refit.py: with the PSF model as it is, and spoiled by --wrong 0.01 0 0.03. The pixels are the same, so their noise
cancels in the difference, and each object gives its own response. Stars and galaxies are those of one_number.py, except that the galaxies stop where
the cutouts do.
"""
import json
import sys

from astropy.table import Table
import numpy as np

from by_kind import FLOOR

PUT_IN = dict(g1=0.01, dT=0.03)


def tile(true, wrong):
    """Weighted mean responses in shape and size: stars, then galaxies, each with the error of the shape and the number used."""
    a, b = Table.read(true), Table.read(wrong)
    _, i, j = np.intersect1d(a["row"], b["row"], return_indices=True)
    a, b = a[i], b[j]
    f = lambda t, k: np.asarray(t[k], float)
    first = lambda t, k: f(t, k) + f(t, k + "_bias")  # before the correction for noise in VIS
    r = {k: (first(a, k) - first(b, k)) / v for k, v in PUT_IN.items()}
    p, m, size = f(a, "POINT_LIKE_PROB"), f(a, "mag"), f(a, "SERSIC_SERSIC_VIS_RADIUS")
    e = np.sqrt((f(a, "g1_err") ** 2 + f(a, "g2_err") ** 2 + f(a, "g1_vis") ** 2 + f(a, "g2_vis") ** 2) / 2 + FLOOR["g1"] ** 2)
    alone = (f(a, "neighbour") > 2.5) & np.isfinite(e)
    out = []
    for kind in (alone & (p > 0.9) & (m > 18.5) & (m < 22), alone & (p < 0.1) & (m > 20) & (size > 0.05) & (size < 3)):
        row = []
        for k in PUT_IN:
            ok = kind & np.isfinite(r[k])
            ok &= np.abs(r[k] - np.median(r[k][ok])) < 1
            w = 1 / e[ok] ** 2 / (1 / e[ok] ** 2).sum()
            mean = w @ r[k][ok]
            row += [mean, np.sqrt((w**2 * (r[k][ok] - mean) ** 2).sum()), int(ok.sum())]
        out.append(row)
    return out


if __name__ == "__main__":
    out, *files = sys.argv[1:]
    R = np.array([tile(*pair) for pair in zip(files[::2], files[1::2])])
    result = dict(files=files, responses=R.tolist())
    for k, c in (("shape", 0), ("size", 3)):
        d = R[:, 1, c] / R[:, 0, c] - 1
        result[k] = [d.mean(), d.std(ddof=1) / len(d) ** 0.5, d.tolist()]
        print(f"{k}: stars {R[:, 0, c].mean():.3f}, galaxies {R[:, 1, c].mean():.3f}; galaxies over stars, less one: {d.mean():+.4f} ± {result[k][1]:.4f}, tiles from {d.min():+.4f} to {d.max():+.4f}")
    json.dump(result, open(out, "w"), indent=1)
