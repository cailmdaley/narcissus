"""What is left of each object in a ground-based image once a sharper telescope's image has predicted it.

The sharp image, its PSF taken out and the ground's PSF put in, is the prediction. Two linear fits read what is left after it:

- ``psf``: the shear (g1, g2) and growth of area (dT/T) that the ground's PSF would need. A star asks for them as well as a galaxy.
- ``shape``: the shear (s1, s2) and growth that the galaxy itself, before blurring, would need: this galaxy's additive shear error.

Both also fit the flux, a shift, the neighbors' flux and a sky level. The galaxy's own shape and its cosmic shear are in both images and cancel.
Both images share one pixel grid of `SCALE` arcsec; axes: x to the West, y to the North.
"""

from __future__ import annotations

import os

import numpy as np
from scipy import fft
from scipy.ndimage import affine_transform
from scipy.spatial import cKDTree

from narcissus.images.fast_jax import psf_basis_kspace

__all__ = ["GroundPSF", "distort", "leftovers", "moments", "no_edge", "noise_stamps", "solve", "templates", "transform"]

SCALE, N, CUT, FIT = 0.1, 160, 101, 65
RADIUS = 28  # pixels of the fit
# Noise in the sharp image biases the fits at second order: faint and large galaxies would ask for a PSF broader by several per cent.
# Each fit is repeated DRAWS times with that noise added once more, and the change is taken off.
DRAWS = int(os.environ.get("DRAWS", 2))  # 0 leaves that bias in and is three times faster
KMAX = 2 * np.pi * 2.6 * SCALE  # radians per pixel: MegaCam's own pixels pass nothing beyond 2.67 cycles per arcsec
KX, KY = (a.astype(np.float32) for a in (fft.rfftfreq(N) * 2 * np.pi, (fft.fftfreq(N) * 2 * np.pi)[:, None]))
LOW = np.hypot(KX, KY) < KMAX
DISC = (np.hypot(*np.mgrid[-(FIT // 2) : FIT // 2 + 1, -(FIT // 2) : FIT // 2 + 1]) <= RADIUS).ravel()
BASE, PSF, SHAPE, SHARP = [0, 1, 2, 3, 4], [5, 6, 7], [8, 9, 10], [11, 12, 13]  # columns of `templates`


def transform(a):
    """Transforms ``(..., 4, ky, kx)`` of images ``(..., S, S)``: the image, then its change with shears g1, g2 and with growth of area."""
    a = np.asarray(a, np.float32)
    k = np.asarray(psf_basis_kspace(a.reshape(-1, *a.shape[-2:]), np.eye(2, dtype=np.float32), N))
    return np.moveaxis(k.reshape(4, *a.shape[:-2], *k.shape[-2:]), 0, -3)


def image(F):
    h = FIT // 2
    return np.roll(fft.irfft2(F, s=(N, N)), (h, h), (-2, -1))[..., :FIT, :FIT]


def distort(p, g1, g2, dT):
    """PSF images sheared by g and grown by dT/T in area, same flux."""
    A = np.sqrt(1 + dT) * np.array([[1 + g1, g2], [g2, 1 - g1]]) / np.sqrt(1 - g1**2 - g2**2)
    inv = np.linalg.inv(A)[::-1, ::-1]  # images are [y, x]
    c = np.full(2, p.shape[-1] // 2)
    return np.array([affine_transform(q, inv, c - inv @ c, order=5) for q in p]) * np.linalg.det(inv)


def no_edge(p, inner=18.5):
    """PSF images less the level at their rim, faded to zero between ``inner`` pixels and the edge.

    Sky left under the stars gives the model a pedestal. Its square edge enters the shear templates, no real error looks like that, and the fit then
    returns too little of an error: down to 0.3 of it where the pedestal holds 17% of the flux, and not the same share for stars and galaxies."""
    h = p.shape[-1] // 2
    r = np.hypot(*np.mgrid[-h : h + 1, -h : h + 1])
    fade = np.cos(np.pi / 2 * np.clip((r - inner) / (h + 0.5 - inner), 0, 1)) ** 2
    return (p - p[..., (r > h - 3) & (r <= h + 0.5)].mean(-1)[..., None, None]) * fade


class GroundPSF:
    """A `star_psf.StarPSF` in Fourier space, without its stamps' edge. ``wrong = (g1, g2, dT/T)`` spoils it on purpose."""

    def __init__(self, stars, wrong=None):
        self.stars = stars
        bases = no_edge(np.array([stars.full, *stars.folds]))
        if wrong is not None:
            bases = np.array([distort(b, *wrong) for b in bases])
        self.k = transform(bases)  # (1 + folds, terms, 4, ky, kx)
        self.fold = dict(zip(stars.row, stars.part))

    def of(self, rows, xy):
        T = self.stars.terms(xy)
        out = np.array([np.tensordot(t, self.k[1 + self.fold[r] if r in self.fold else 0], 1) for t, r in zip(T, rows)])
        return out / out[:, :1, :1, :1]


def templates(target, rest, V, P, shift=None):
    """Images ``(n, 14, FIT, FIT)``: object, x and y slope, neighbors, constant; ground PSF g1 g2 dT; galaxy s1 s2 growth; sharp PSF g1 g2 dT.

    ``target`` and ``rest`` are the object's and its neighbors' light in the sharp image; ``V`` and ``P`` the PSFs' `transform`."""
    T, r = transform(target), transform(rest)[:, 0]
    if shift is not None:
        P = P * np.exp(-1j * (KX * shift[:, 0, None, None] + KY * shift[:, 1, None, None])).astype(np.complex64)[:, None]
    Vi = np.where(LOW, 1 / np.where(LOW, V[..., 0, :, :], 1), 0).astype(np.complex64)  # one sharp PSF for all, or one each
    G = T[:, 0] * Vi
    dV = -G[:, None] * V[..., 1:, :, :].astype(np.complex64) * Vi[..., None, :, :]
    P = P.astype(np.complex64)
    p = P[:, 0]
    dG = T[:, 1:] * Vi[..., None, :, :] + dV
    o = image(np.stack([G * p, -1j * KX * G * p, -1j * KY * G * p, r * Vi * p, *(G * P[:, j] for j in (1, 2, 3)), *(dG[:, j] * p for j in range(3)), *(dV[:, j] * p for j in range(3))], 1))
    return np.insert(o, 4, 1.0, axis=1)


def noise_stamps(cut, size, tree, bright, side, n, rng, clear, fill=False):
    """Stamps of a ``size`` pixels wide image with nothing of ``tree`` within ``clear`` pixels of the middle and nothing ``bright`` within 300.

    With ``fill``, pixels within 12 of any source are taken from other stamps, so that only noise is left."""
    out, clean, h = [], [], side // 2
    steps = np.stack(np.meshgrid(np.arange(side) - h, np.arange(side) - h), -1)
    while len(out) < n:
        p = np.rint(rng.uniform(100, size - 100, 2))
        if tree.query(p)[0] > clear and bright.query(p)[0] > 300:
            s, _ = cut(*p, side)
            if s is not None and np.isfinite(s).all() and (s == 0).mean() < 0.01:
                out.append(s)
                clean.append(tree.query(p + steps)[0] > 12 if fill else True)
    out = np.array(out)
    if fill:
        clean = np.array(clean)
        out = out - np.array([np.median(s[c]) for s, c in zip(out, clean)])[:, None, None]
        for _ in range(40):
            other = rng.permutation(len(out))
            use = ~clean & clean[other]
            out, clean = np.where(use, out[other], out), clean | use
        out = np.where(clean, out, 0)
    e = out.std((1, 2))
    return out[e < 1.3 * np.median(e)]


def shift_only(t, d):
    A = t[BASE].reshape(5, -1)[:, DISC].T
    x = np.linalg.lstsq(A, d.ravel()[DISC], rcond=1e-8)[0]
    return np.clip(x[1:3] / x[0], -3, 3)


def solve(A, y, skies, sharp_skies):
    """Least squares of one object. ``A`` (pixels, 14), ``y`` data; noise of the ground, and of the sharp image carried to the ground, (pixels, m)."""
    size = np.maximum(np.sqrt((A**2).sum(0)), 1e-12)
    A = A / size
    M, b, S, W = A.T @ A, A.T @ y, A.T @ skies, A.T @ sharp_skies
    out = {}
    for name, extra in (("psf", PSF), ("shape", SHAPE)):
        use = BASE + extra if size[3] > 1e-3 * size[0] else [0, 1, 2, 4] + extra
        inv = np.linalg.pinv(M[np.ix_(use, use)], rcond=1e-8, hermitian=True)
        x = inv @ b[use]
        f = x[0] / size[0]
        k = [use.index(j) for j in extra]
        to = inv[k] / size[extra][:, None] / f
        # A ratio of two noisy numbers: take off its mean shift to second order.
        d0, d = inv[0] @ S[use] / size[0] / f, to @ S[use]
        ratio = to @ b[use]
        ratio = ratio + (d * d0).mean(1) - ratio * (d0**2).mean()
        out[name] = ratio, np.std(d, 1), np.std(to @ W[use], 1) * abs(f)
        if name == "psf":
            i = [use.index(j) for j in (0, 1, 2)]
            first = x[i] / size[[0, 1, 2]]
            out["flux"] = f, np.std(inv[0] @ S[use]) / size[0]
            out["snr"] = f * size[0] / np.std(S[0])  # of a detection with the right profile
            out["shift"] = first[1:] / f
            left = y - A[:, use] @ x
            out["rms"] = left.std()
            out["rest"] = x[use.index(3)] / size[3] if 3 in use else 0.0
            out["GV"] = (to @ M[np.ix_(use, SHARP)]) * size[SHARP] * f
        else:
            out["R"] = (to @ M[np.ix_(use, PSF)]) * size[PSF] * f
            out["RV"] = (to @ M[np.ix_(use, SHARP)]) * size[SHARP] * f
    return out


def fit(target, others, V, P, data, skies, sharp_skies, moved=None):
    """`solve` for a block of objects, in two passes: stars move between the two images, and a shift left to first order would look like growth."""
    if moved is None:
        T = templates(target, others, V, P)
        moved = np.array([shift_only(t, d) for t, d in zip(T, data)])
    T = templates(target, others, V, P, moved)
    out = [solve(t.reshape(14, -1)[:, DISC].T, d.ravel()[DISC], skies, sharp_skies) for t, d in zip(T, data)]
    for f, m in zip(out, moved):
        f["shift"] = m + f["shift"]
    return out, moved


def moments(p, sigma=4.5):
    """Shear-like shape (e1/2, e2/2) and area (pixels squared) of PSF images, with a fixed Gaussian weight taken out as for a Gaussian."""
    h = p.shape[-1] // 2
    y, x = np.mgrid[-h : h + 1, -h : h + 1]
    w = p * np.exp(-0.5 * (x**2 + y**2) / sigma**2)
    f = w.sum((1, 2))
    q = np.array([[(w * a * b).sum((1, 2)) / f for a in (x, y)] for b in (x, y)]).transpose(2, 0, 1)
    c = np.linalg.inv(np.linalg.inv(q) - np.eye(2) / sigma**2)
    T = c[:, 0, 0] + c[:, 1, 1]
    return (c[:, 0, 0] - c[:, 1, 1]) / T / 2, c[:, 0, 1] / T, T


def leftovers(sharp, ground, size, xy, mag, sharp_psf, psfs, limit=24.5, most=None, draw=None, seed=1, only=None):
    """The leftover of every object of 18.5 < ``mag`` < ``limit`` in a square image of ``size`` pixels: a dict of columns, ``row`` indexing ``xy``.

    ``sharp(x, y, side)`` and ``ground(x, y, side)`` cut the two images as in `star_psf`, with the offset of ``x, y`` from the cut's middle pixel
    as second value. ``mag`` is of every real object, NaN for spurious ones; ``only`` marks the rows to fit, if not all. ``sharp_psf`` is one image, or a function that gives
    the images for rows of ``xy``; ``psfs.of(rows, xy)`` gives the ground's
    PSF transforms, as `GroundPSF` does. ``draw(row, offset, psf)``, if given, returns noiseless images that replace both, and real noise is added.

    Columns: ``g1 g2 dT`` (psf fit) and ``s1 s2 sT`` (shape fit), each with ``_err`` (ground noise), ``_vis`` (sharp noise) and ``_bias`` (the
    correction for sharp noise that was taken off); ``R`` and ``RV``, the response of (s1, s2, sT) to an error of the ground's and the
    sharp PSF; ``GV``, the response of (g1, g2, dT) to an error of the sharp PSF."""
    middle = size / 2
    rng = np.random.default_rng(seed)
    real = np.isfinite(mag)
    index = np.flatnonzero(real & (mag < 27))
    tree, bright = cKDTree(xy[index]), cKDTree(xy[real & (mag < 18)])
    want = np.flatnonzero((mag[index] < limit) & (mag[index] > 18.5))
    want = want[(bright.query(xy[index][want])[0] > 150) & (np.abs(xy[index][want] - middle).max(1) < middle - 100)]
    if only is not None:
        want = want[only[index[want]]]
    if most:
        want = np.sort(rng.permutation(want)[:most])
    sky = noise_stamps(ground, size, cKDTree(xy[real & (mag < 25.3)]), bright, FIT, 1500 if draw else 400, rng, 35)
    sharp_sky = noise_stamps(sharp, size, tree, bright, CUT, 1000 if draw else 400, rng, 15, fill=True)
    each = callable(sharp_psf)
    V = transform(sharp_psf(index[want[:: max(1, len(want) // 200)]]).mean(0) if each else sharp_psf)
    center = psfs.of([-1], [[middle, middle]])
    skies = sky.reshape(len(sky), -1)[:, DISC].T
    sharp_skies = np.concatenate([templates(b, 0 * b, V, np.repeat(center, len(b), 0))[:, 0] for b in np.array_split(sharp_sky, 10)]).reshape(len(sharp_sky), -1)[:, DISC].T
    half = CUT // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    rows = []
    for block in np.array_split(want, max(1, len(want) // 32)):
        items = []
        for i, p in zip(block, psfs.of(index[block], xy[index[block]])):
            row = index[i]
            a, o = sharp(*xy[row], CUT)
            d, _ = ground(*xy[row], FIT)
            if a is None or d is None or not (np.isfinite(a).all() and np.isfinite(d).all()) or (d == 0).mean() > 0.01 or (a == 0).mean() > 0.01:
                continue
            if draw:
                made = draw(row, o, image(p[None, 0])[0])
                if made is None:
                    continue
                a, d = made[0] + sharp_sky[rng.integers(len(sharp_sky))], made[1] + sky[rng.integers(len(sky))]
                own = np.ones_like(a, bool)
            else:  # every pixel belongs to the nearest source
                j = np.array(tree.query_ball_point(xy[row], half * 1.5))
                own = (j[cKDTree(xy[index][j] - np.rint(xy[row])).query(grid)[1]] == i).reshape(xx.shape)
            items.append((row, np.where(own, a, 0), np.where(own, 0, a), d, p, own))
        if not items:
            continue
        target, others, data, P, own = (np.array([t[k] for t in items]) for k in (1, 2, 3, 4, 5))
        Vb = transform(sharp_psf(np.array([t[0] for t in items]))) if each else V
        first, moved = fit(target, others, Vb, P, data, skies, sharp_skies)
        more = []
        for _ in range(DRAWS):
            v = sharp_sky[rng.integers(len(sharp_sky), size=len(own))]
            more.append(fit(target + np.where(own, v, 0), others + np.where(own, 0, v), Vb, P, data, skies[:, ::4], sharp_skies[:, :2], moved)[0])
        for n, (row, *_) in enumerate(items):
            f = first[n]
            for k in ("psf", "shape"):
                again = np.mean([g[n][k][0] for g in more], 0) if more else f[k][0]
                f[k] = 2 * f[k][0] - again, *f[k][1:], again - f[k][0]
            r = dict(row=row, flux=f["flux"][0], flux_err=f["flux"][1], snr=f["snr"], dx=f["shift"][0], dy=f["shift"][1], rest=f["rest"], rms=f["rms"], R=f["R"], RV=f["RV"], GV=f["GV"])
            for name, columns in (("psf", ("g1", "g2", "dT")), ("shape", ("s1", "s2", "sT"))):
                for q, column in enumerate(columns):
                    r[column], r[column + "_err"], r[column + "_vis"], r[column + "_bias"] = (v[q] for v in f[name])
            rows.append(r)
    out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    at = xy[out["row"]]
    out["mag"], out["x"], out["y"] = mag[out["row"]], *at.T
    out["neighbour"] = tree.query(at, k=2)[0][:, 1] * SCALE
    parts = [moments(image(psfs.of(np.full(len(q), -1), q)[:, 0])) for q in np.array_split(at, len(at) // 100 + 1)]
    out["psf_e1"], out["psf_e2"], out["psf_T"] = np.concatenate(parts, 1)
    return out, dict(ground=float(sky.std()), sharp=float(sharp_sky.std()))
