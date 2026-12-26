"""How far apart two galaxies must be to be detected as two: pairs drawn with Narcissus, found with SEP.

Fits the numbers of `observe.blends.SplitModel`. ``python validation/blends/pairs.py OUT.npz``"""
import sys

import galsim
import numpy as np
from scipy.optimize import minimize

from fields import Field, detect, fwhm
from narcissus.images.chip import ChipDrawer, stamp_index
from narcissus.observe.blends import SplitModel, split_probability

CELL, SIDE = 130, 50  # pixels of 0.1" per pair, pairs per side


def sky_power(field, n=64):
    """Power spectrum of empty sky in the mosaic, whose pixels are resampled and so correlated."""
    from scipy.spatial import cKDTree

    tree, rng, out = cKDTree(np.column_stack([field.x, field.y])[field.mag < 25.5]), np.random.default_rng(1), []
    while len(out) < 400:
        x, y = rng.integers(n, field.nx - n), rng.integers(n, field.ny - n)
        if tree.query([x, y])[0] > 32:
            s = field.image[y - n // 2 : y + n // 2, x - n // 2 : x + n // 2].astype(float)
            if np.isfinite(s).all() and (s != 0).all():
                out.append(s - s.mean())
    spread = np.std(out, (1, 2))
    out = np.array(out)[spread < 1.25 * np.median(spread)]
    return (abs(np.fft.fft2(out)) ** 2).mean(0) / n**2


def noise(power, shape, rng):
    from scipy.ndimage import zoom

    n = len(power)
    corr = np.fft.fftshift(np.fft.ifft2(power).real)
    big = np.zeros(shape)
    c = 12
    big[: 2 * c + 1, : 2 * c + 1] = corr[n // 2 - c : n // 2 + c + 1, n // 2 - c : n // 2 + c + 1]
    p = np.maximum(np.fft.rfft2(np.roll(big, (-c, -c), (0, 1))).real, 0)
    return np.fft.irfft2(np.fft.rfft2(rng.standard_normal(shape)) * np.sqrt(p), shape)


def header(nx, ny):
    return dict(NAXIS=2, NAXIS1=nx, NAXIS2=ny, CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=0.0, CRVAL2=0.0, CRPIX1=nx / 2, CRPIX2=ny / 2,
                CD1_1=-0.1 / 3600, CD1_2=0.0, CD2_1=0.0, CD2_2=0.1 / 3600)


def drawer(psf, nx, ny):
    return ChipDrawer(header(nx, ny), psf[None], (0.0, 1.0, 0.0, 1.0))


def split_flags(x, y, bright, faint, d, reach=12.0):
    """Whether each pair (rows ``bright``, ``faint`` of the objects ``x, y``) is detected as two: both members are nearest to a detection."""
    from scipy.spatial import cKDTree

    dist, near = cKDTree(np.column_stack([x, y])).query(np.column_stack([d["x"], d["y"]]))
    seen = np.zeros(len(x), bool)
    seen[near[dist < reach]] = True
    return seen[bright], seen[faint]


def main(out):
    deep, rng = Field("deep"), np.random.default_rng(26)
    power = sky_power(deep)
    pool = np.flatnonzero(~deep.star & deep.profile & (deep.mag > 19.5) & (deep.mag < 25.5))
    n, side, rows = SIDE**2, CELL * SIDE, []
    for k, seeing in enumerate(np.tile([0.55, 0.65, 0.75, 0.85], 2)):
        p = galsim.Moffat(beta=3.0, fwhm=seeing).drawImage(nx=65, ny=65, scale=0.1).array
        mag = np.stack([rng.uniform(20, 24, n), np.zeros(n)])
        mag[1] = np.minimum(mag[0] + rng.uniform(0, 2.5, n), 24.5)
        sep, phi = rng.uniform(0.3, 2.6, n), rng.uniform(0, 2 * np.pi, n)
        cy, cx = (g.ravel() * CELL + CELL / 2 + rng.uniform(-1, 1, n) for g in np.mgrid[:SIDE, :SIDE])
        x, y = np.stack([cx, cx + 10 * sep * np.cos(phi)]), np.stack([cy, cy + 10 * sep * np.sin(phi)])
        # Each member takes the size, profile and axis ratio of a Euclid galaxy of its own magnitude.
        order = pool[np.argsort(deep.mag[pool])]
        at = np.searchsorted(deep.mag[order], mag) + rng.integers(-60, 60, mag.shape)
        g = order[np.clip(at, 0, len(order) - 1)]
        e, a = (1 - deep.sersic["q"][g]) / (1 + deep.sersic["q"][g]), rng.uniform(0, np.pi, mag.shape)
        hlr, flux = np.minimum(deep.hlr[g], 1.5), 10 ** (-0.4 * (mag - 23.9))
        image = np.zeros((side, side))
        drawer(p, side, side).add(image, x.ravel() + 1, y.ravel() + 1, flux.ravel(), stamp_index(mag, hlr).ravel(),
                                  tuple(v.ravel() for v in (hlr, np.clip(deep.sersic["n"][g], 0.5, 5.5), e * np.cos(2 * a), e * np.sin(2 * a))))
        d = detect((image + noise(power, image.shape, rng)).astype(np.float32))
        b, f = split_flags(x.ravel(), y.ravel(), np.arange(n), n + np.arange(n), d)
        rows.append(np.stack([sep, mag[1] - mag[0], hlr[0], np.full(n, seeing), b, f, mag[0]], 1))
        print(k, seeing, len(d["x"]), "primary seen", b.mean(), "split", f[b].mean(), flush=True)
    r = np.concatenate(rows)
    np.savez(out, pairs=r, power=power)
    fit(r)


def fit(r):
    s, dm, hlr, seeing, _, f, mag = r[r[:, 4] > 0].T
    mag = mag + dm

    def loss(t, k=slice(None)):
        p = np.clip(split_probability(s[k], mag[k], dm[k], hlr[k], seeing[k], SplitModel(*t)), 1e-3, 1 - 1e-3)
        return -np.mean(np.where(f[k] > 0, np.log(p), np.log(1 - p)))

    find = lambda k=slice(None): minimize(loss, [1.5, 0.2, 0.12, 0.4, -0.05], args=(k,), method="Nelder-Mead", options=dict(maxiter=6000, maxfev=6000, xatol=1e-4, fatol=1e-7)).x
    best, rng = find(), np.random.default_rng(0)
    boot = np.array([find(rng.integers(0, len(s), len(s))) for _ in range(12)])
    print("SplitModel(half, slope, width, size, faint) =", np.round(best, 3), "+-", np.round(boot.std(0), 3))
    p = split_probability(s, mag, dm, hlr, seeing, SplitModel(*best))
    edges = np.arange(0.3, 2.61, 0.2)
    print("sep   drawn  model   n")
    for lo, hi in zip(edges, edges[1:]):
        k = (s >= lo) & (s < hi)
        print(f"{lo:.1f}-{hi:.1f} {f[k].mean():.3f} {p[k].mean():.3f} {k.sum()}")
    for lo, hi in ((20, 22.5), (22.5, 23.5), (23.5, 24.6)):
        k = (mag >= lo) & (mag < hi) & (s > 1.4) & (s < 2.0)
        print(f"companion r {lo}-{hi}, 1.4-2.0 arcsec: drawn {f[k].mean():.3f} model {p[k].mean():.3f}")
    for w in np.unique(seeing):
        k = (seeing == w) & (s > 1.2) & (s < 2.0)
        print(f"seeing {w:.2f}, 1.2-2.0 arcsec: drawn {f[k].mean():.3f} model {p[k].mean():.3f}")
    k = (dm < 0.4) & (abs(seeing - 0.7) < 0.1)
    print("half of pairs within 0.4 mag, seeing 0.65-0.75, split at", next(lo + 0.05 for lo in np.arange(0.4, 2.5, 0.1) if f[k & (s >= lo) & (s < lo + 0.1)].mean() > 0.5))
    return SplitModel(*best)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        fit(np.load(sys.argv[1])["pairs"])
    else:
        main(sys.argv[1])
