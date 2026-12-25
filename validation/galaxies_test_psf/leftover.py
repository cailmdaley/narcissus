"""What is left of each object in the UNIONS r mosaic once Euclid's VIS image has predicted it.

VIS cutout / VIS PSF x UNIONS PSF is the prediction, on the same 0.1" pixels as the data. Two linear fits read the leftover:
  psf    the shear (g1, g2) and growth of area (dT/T) that the UNIONS PSF would need. A star asks for them as well as a galaxy.
  shape  the shear (s1, s2) and growth that the galaxy itself, before blurring, would need: the additive shear error of this galaxy.
Both also fit the flux, a shift, the neighbours' flux and a sky level. ``R`` is the response of the shape fit to a PSF error.
Errors come from the same fits on empty sky of UNIONS and of VIS. Mosaic axes: x to the West, y to the North.
"""
import argparse
from functools import cached_property
from pathlib import Path
import sys
import warnings

from astropy.io import fits
from astropy.table import Table, hstack
from astropy.wcs import WCS
import numpy as np
from scipy import fft
from scipy.ndimage import affine_transform
from scipy.spatial import cKDTree

sys.path[:0] = [str(Path(__file__).parents[1] / "euclid_truth"), str(Path(__file__).parents[2] / "src")]
from cfis_psf import StarPSF
from star_stack import vis_psf_stack

warnings.filterwarnings("ignore", message=".*did not parse as fits unit.*")
DATA = Path.home() / "data/public/euclid/dr1/MER"
SCALE, N, CUT, FIT = 0.1, 160, 101, 65
RADIUS = 28  # pixels of the fit
# VIS noise in the prediction biases the fits at second order: faint and large galaxies would ask for a PSF broader by several per cent.
# Each fit is repeated DRAWS times with VIS noise added once more, and the change is taken off.
DRAWS = 2
KMAX = 2 * np.pi * 2.6 * SCALE  # radians per pixel: MegaCam's own pixels pass nothing beyond 2.67 cycles per arcsec
KEEP = ("OBJECT_ID", "RIGHT_ASCENSION", "DECLINATION", "POINT_LIKE_PROB", "FLUX_DETECTION_TOTAL", "FLUX_VIS_PSF", "DEBLENDED_FLAG", "SEMIMAJOR_AXIS",
        "SERSIC_SERSIC_VIS_RADIUS", "SERSIC_SERSIC_VIS_INDEX", "SERSIC_SERSIC_VIS_AXIS_RATIO", "SERSIC_ANGLE",
        "FLUX_G_EXT_HSC_TEMPLFIT", "FLUX_R_EXT_MEGACAM_TEMPLFIT", "FLUX_I_EXT_PANSTARRS_TEMPLFIT", "FLUX_Z_EXT_HSC_TEMPLFIT", "FLUX_Y_TEMPLFIT", "FLUX_H_TEMPLFIT")

KX, KY = (a.astype(np.float32) for a in (fft.rfftfreq(N) * 2 * np.pi, (fft.fftfreq(N) * 2 * np.pi)[:, None]))
LOW = np.hypot(KX, KY) < KMAX


class Mosaic:
    def __init__(self, folder, image, psf):
        hdu = fits.open(one(folder, image), memmap=True)[0]
        self.wcs, self.image, self.psf_file = WCS(hdu.header), hdu.data, one(folder, psf)
        self.unit = 10 ** (-0.4 * (hdu.header["MAGZERO"] - 23.9))

    def pixel(self, ra, dec):
        return self.wcs.all_world2pix(ra, dec, 0)

    def cut(self, x, y, side):
        ix, iy, h = int(np.rint(x)), int(np.rint(y)), side // 2
        if ix < h or iy < h or ix + h >= self.image.shape[1] or iy + h >= self.image.shape[0]:
            return None, None
        return np.asarray(self.image[iy - h : iy + h + 1, ix - h : ix + h + 1], float) * self.unit, (x - ix, y - iy)

    @cached_property
    def stamps(self):
        h = fits.open(self.psf_file, memmap=True)
        t = h[2].data
        return h[1].data, np.asarray(t["x_center"], float), np.asarray(t["y_center"], float), cKDTree(np.column_stack([t["x"], t["y"]])), h[1].header["STMPSIZE"]

    def psf(self, x, y):
        """The archive's own PSF stamp nearest to this place, unit sum."""
        images, xc, yc, tree, side = self.stamps
        i = tree.query([x + 1, y + 1])[1]
        cx, cy, h = round(xc[i]) - 1, round(yc[i]) - 1, side // 2
        p = np.asarray(images[cy - h : cy + h + 1, cx - h : cx + h + 1], float)
        return p / p.sum()


def one(folder, pattern):
    (path,) = folder.glob(pattern)
    return path


def open_tile(tile, band="CFIS-R"):
    """VIS, the ground-based mosaic to predict, and Euclid's catalog. ``band``: CFIS-R is UNIONS r; WISHES-R2 and WISHES-I2 are Subaru's, in deep tiles."""
    d = DATA / str(tile)
    c, m = Table.read(one(d, "*FINAL-CAT*"), hdu=1), Table.read(one(d, "*FINAL-MORPH-CAT*"), hdu=1)
    assert (c["OBJECT_ID"] == m["OBJECT_ID"]).all()
    m.remove_column("OBJECT_ID")
    return Mosaic(d, "*BGSUB-MOSAIC-VIS*", "*CATALOG-PSF-VIS*"), Mosaic(d, f"*BGSUB-MOSAIC-{band}_*", f"*CATALOG-PSF-{band}_*"), hstack([c, m])


def transform(a):
    """Transform about the middle pixel, and k . grad of it for shears g1, g2 and growth of area, of images ``(..., S, S)``."""
    h = a.shape[-1] // 2
    y, x = np.mgrid[-h : h + 1, -h : h + 1]

    def f(b):
        big = np.zeros((*b.shape[:-2], N, N), np.float32)
        big[..., : 2 * h + 1, : 2 * h + 1] = b
        return fft.rfft2(np.roll(big, (-h, -h), (-2, -1)))

    F, Fx, Fy = f(a), -1j * f(a * x), -1j * f(a * y)
    return np.stack([F, KX * Fx - KY * Fy, KY * Fx + KX * Fy, 0.5 * (KX * Fx + KY * Fy)], -3)


def image(F):
    h = FIT // 2
    return np.roll(fft.irfft2(F, s=(N, N)), (h, h), (-2, -1))[..., :FIT, :FIT]


def distort(p, g1, g2, dT):
    """PSF images sheared by g and grown by dT/T in area, same flux."""
    A = np.sqrt(1 + dT) * np.array([[1 + g1, g2], [g2, 1 - g1]]) / np.sqrt(1 - g1**2 - g2**2)
    inv = np.linalg.inv(A)[::-1, ::-1]  # images are [y, x]
    c = np.full(2, p.shape[-1] // 2)
    return np.array([affine_transform(q, inv, c - inv @ c, order=5) for q in p]) * np.linalg.det(inv)


class PSFs:
    """The UNIONS PSF of any object in Fourier space: polynomials fitted to the tile's stars, each star judged without its own fold."""

    def __init__(self, U, c, order, wrong=None):
        self.s = StarPSF(U, c, order)
        bases = np.array([self.s.full, *self.s.folds])
        if wrong is not None:
            bases = np.array([distort(b, *wrong) for b in bases])
        self.k = transform(bases)  # (1 + folds, terms, 4, ky, kx)
        self.fold = dict(zip(self.s.row, self.s.part))

    def of(self, rows, xy):
        T = self.s.terms(xy)
        out = np.array([np.tensordot(t, self.k[1 + self.fold[r] if r in self.fold else 0], 1) for t, r in zip(T, rows)])
        return out / out[:, :1, :1, :1]


def templates(target, rest, V, P, shift=None):
    """Images ``(n, 14, FIT, FIT)``: object, x and y slope, neighbours, constant; UNIONS PSF g1 g2 dT; galaxy s1 s2 growth; VIS PSF g1 g2 dT."""
    T, r = transform(target), transform(rest)[:, 0]
    if shift is not None:
        P = P * np.exp(-1j * (KX * shift[:, 0, None, None] + KY * shift[:, 1, None, None])).astype(np.complex64)[:, None]
    Vi = np.where(LOW, 1 / np.where(LOW, V[0], 1), 0).astype(np.complex64)
    G = T[:, 0] * Vi
    dV = -G[:, None] * V[1:].astype(np.complex64) * Vi
    P = P.astype(np.complex64)
    p = P[:, 0]
    dG = T[:, 1:] * Vi + dV
    o = image(np.stack([G * p, -1j * KX * G * p, -1j * KY * G * p, r * Vi * p, *(G * P[:, j] for j in (1, 2, 3)), *(dG[:, j] * p for j in range(3)), *(dV[:, j] * p for j in range(3))], 1))
    return np.insert(o, 4, 1.0, axis=1)


BASE, PSF, SHAPE, VPSF = [0, 1, 2, 3, 4], [5, 6, 7], [8, 9, 10], [11, 12, 13]


def empty(M, tree, bright, side, n, rng, clear, fill=False):
    """Stamps of ``M`` with nothing catalogued within ``clear`` pixels of the middle and nothing bright within 30 arcsec.

    With ``fill``, pixels within 1.2 arcsec of any source are taken from other stamps, so that only noise is left."""
    out, clean, h = [], [], side // 2
    steps = np.stack(np.meshgrid(np.arange(side) - h, np.arange(side) - h), -1)
    while len(out) < n:
        p = np.rint(rng.uniform(100, len(M.image) - 100, 2))
        if tree.query(p)[0] > clear and bright.query(p)[0] > 300:
            s, _ = M.cut(*p, side)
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


def shift_only(t, d, disc):
    A = t[BASE].reshape(5, -1)[:, disc].T
    x = np.linalg.lstsq(A, d.ravel()[disc], rcond=1e-8)[0]
    return np.clip(x[1:3] / x[0], -3, 3)


def solve(A, y, skies, vskies):
    """Least squares of one object. ``A`` (pixels, 14), ``y`` data, ``skies`` (pixels, m), ``vskies`` VIS noise carried to UNIONS (pixels, m)."""
    size = np.maximum(np.sqrt((A**2).sum(0)), 1e-12)
    A = A / size
    M, b, S, W = A.T @ A, A.T @ y, A.T @ skies, A.T @ vskies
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
        else:
            out["R"] = (to @ M[np.ix_(use, PSF)]) * size[PSF] * f
            out["RV"] = (to @ M[np.ix_(use, VPSF)]) * size[VPSF] * f
    return out


def measure(target, others, V, P, data, disc, skies, vskies, moved=None):
    """Fits of a block of objects, in two passes: stars have moved since UNIONS, and a shift left to first order would look like growth."""
    if moved is None:
        T = templates(target, others, V, P)
        moved = np.array([shift_only(t, d, disc) for t, d in zip(T, data)])
    T = templates(target, others, V, P, moved)
    out = [solve(t.reshape(14, -1)[:, disc].T, d.ravel()[disc], skies, vskies) for t, d in zip(T, data)]
    for f, m in zip(out, moved):
        f["shift"] = m + f["shift"]
    return out, moved


def sersic(c, row, o, vpsf, upsf):
    """Noiseless images of object ``row`` as Euclid's Sersic fit (a point if a star), through each PSF."""
    import galsim

    gs = lambda p: galsim.InterpolatedImage(galsim.Image(np.asarray(p, float), scale=SCALE), x_interpolant="lanczos15", flux=1)
    if c["POINT_LIKE_PROB"][row] > 0.9:
        g = galsim.DeltaFunction(flux=float(c["FLUX_VIS_PSF"][row]))
    else:
        n, re, q, f = (float(c[k][row]) for k in ("SERSIC_SERSIC_VIS_INDEX", "SERSIC_SERSIC_VIS_RADIUS", "SERSIC_SERSIC_VIS_AXIS_RATIO", "FLUX_VIS_SERSIC"))
        if not (0.31 < n < 5.4 and 0.05 < re < 3 and q > 0.05 and f > 0):
            return None
        g = galsim.Sersic(n=n, half_light_radius=re * np.sqrt(q), flux=f).shear(q=q, beta=(float(c["SERSIC_ANGLE"][row]) + 90) * galsim.degrees)
    draw = lambda p, side: galsim.Convolve(g, gs(p)).drawImage(nx=side, ny=side, scale=SCALE, offset=o, method="no_pixel", dtype=float).array
    return draw(vpsf, CUT), draw(upsf, FIT)


def run(tile, limit=24.5, order=2, wrong=None, known=None, most=None, shipped=False, seed=1, band="CFIS-R"):
    """Table of leftovers for the tile's objects brighter than ``limit`` in VIS.

    ``wrong`` = (g1, g2, dT) spoils the PSF model that predicts. ``known`` replaces both images by Sersic fits on real empty sky, with
    the UNIONS image drawn through a PSF that differs from the model by ``known``: the psf fit should return it."""
    V, U, c = open_tile(tile, band)
    middle = len(V.image) / 2
    rng = np.random.default_rng(seed)
    xy = np.column_stack(U.pixel(np.array(c["RIGHT_ASCENSION"]), np.array(c["DECLINATION"])))
    flux = np.array(c["FLUX_DETECTION_TOTAL"], float)
    mag = 23.9 - 2.5 * np.log10(np.maximum(flux, 1e-9))
    real = np.array(c["SPURIOUS_FLAG"]) == 0
    index = np.flatnonzero(real & (mag < 27))
    tree, bright = cKDTree(xy[index]), cKDTree(xy[real & (mag < 18)])
    want = np.flatnonzero((mag[index] < limit) & (mag[index] > 18.5))
    want = want[(bright.query(xy[index][want])[0] > 150) & (np.abs(xy[index][want] - middle).max(1) < middle - 100)]
    if most:
        want = np.sort(rng.permutation(want)[:most])
    vstack = vis_psf_stack(V, c)
    psfs = PSFs(U, c, order, wrong)
    print(tile, len(want), "objects,", len(psfs.s.row), "UNIONS PSF stars", flush=True)
    disc = (np.hypot(*np.mgrid[-32:33, -32:33]) <= RADIUS).ravel()
    sky = empty(U, cKDTree(xy[real & (mag < 25.3)]), bright, FIT, 1500 if known is not None else 400, rng, 35)
    vsky = empty(V, tree, bright, CUT, 1000 if known is not None else 400, rng, 15, fill=True)
    vk = transform(vstack)
    center = psfs.of([-1], [[middle, middle]])
    skies = sky.reshape(len(sky), -1)[:, disc].T
    vskies = np.concatenate([templates(b, 0 * b, vk, np.repeat(center, len(b), 0))[:, 0] for b in np.array_split(vsky, 10)]).reshape(len(vsky), -1)[:, disc].T
    print("sky rms per pixel: UNIONS %.4f, VIS %.4f uJy" % (sky.std(), vsky.std()), flush=True)
    half = CUT // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    rows = []
    for block in np.array_split(want, max(1, len(want) // 32)):
        items = []
        P = psfs.of(index[block], xy[index[block]])
        if shipped:
            P = np.array([transform(U.psf(*xy[i])) for i in index[block]])
        for i, p in zip(block, P):
            row = index[i]
            a, o = V.cut(*xy[row], CUT)
            d, _ = U.cut(*xy[row], FIT)
            if a is None or d is None or not (np.isfinite(a).all() and np.isfinite(d).all()) or (d == 0).mean() > 0.01 or (a == 0).mean() > 0.01:
                continue
            if known is not None:
                u = image(p[None, 0])[0]
                made = sersic(c, row, o, vstack, distort(u[None], *known)[0])
                if made is None:
                    continue
                a, d = made[0] + vsky[rng.integers(len(vsky))], made[1] + sky[rng.integers(len(sky))]
                own = np.ones_like(a, bool)
            else:
                j = np.array(tree.query_ball_point(xy[row], half * 1.5))
                own = (j[cKDTree(xy[index][j] - np.rint(xy[row])).query(grid)[1]] == i).reshape(xx.shape)
            items.append((row, np.where(own, a, 0), np.where(own, 0, a), d, p, own))
        if not items:
            continue
        target, others, data, P = (np.array([t[k] for t in items]) for k in (1, 2, 3, 4))
        own = np.array([t[5] for t in items])
        first, moved = measure(target, others, vk, P, data, disc, skies, vskies)
        more = []
        for _ in range(DRAWS):
            v = vsky[rng.integers(len(vsky), size=len(own))]
            more.append(measure(target + np.where(own, v, 0), others + np.where(own, 0, v), vk, P, data, disc, skies[:, ::4], vskies[:, :2], moved)[0])
        for n, (row, *_) in enumerate(items):
            f = first[n]
            for k in ("psf", "shape"):
                again = np.mean([g[n][k][0] for g in more], 0)
                f[k] = 2 * f[k][0] - again, *f[k][1:], again - f[k][0]
            r = dict(row=row, flux=f["flux"][0], flux_err=f["flux"][1], snr=f["snr"], dx=f["shift"][0], dy=f["shift"][1], rest=f["rest"], rms=f["rms"], R=f["R"], RV=f["RV"])
            for name, columns in (("psf", ("g1", "g2", "dT")), ("shape", ("s1", "s2", "sT"))):
                for q, column in enumerate(columns):
                    r[column], r[column + "_err"], r[column + "_vis"], r[column + "_bias"] = (v[q] for v in f[name])
            rows.append(r)
    t = Table(rows)
    for k in KEEP:
        if k in c.colnames:
            t[k] = np.asarray(c[k])[t["row"]]
    t["mag"], t["x"], t["y"] = mag[t["row"]], *xy[t["row"]].T
    t["neighbour"] = tree.query(xy[t["row"]], k=2)[0][:, 1] * SCALE
    t["psf_star"] = np.isin(t["row"], psfs.s.row)
    at = np.column_stack([t["x"], t["y"]])
    parts = [moments(image(psfs.of(np.full(len(q), -1), q)[:, 0])) for q in np.array_split(at, len(at) // 100 + 1)]
    t["psf_e1"], t["psf_e2"], t["psf_T"] = np.concatenate(parts, 1)
    t.meta.update(TILE=str(tile), SKYU=float(sky.std()), SKYV=float(vsky.std()))
    return t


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


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("tile"), a.add_argument("out")
    a.add_argument("--limit", type=float, default=24.5), a.add_argument("--order", type=int, default=2), a.add_argument("--most", type=int)
    a.add_argument("--wrong", type=float, nargs=3), a.add_argument("--known", type=float, nargs=3), a.add_argument("--shipped", action="store_true"), a.add_argument("--band", default="CFIS-R")
    a = a.parse_args()
    run(a.tile, a.limit, a.order, a.wrong, a.known, a.most, a.shipped, band=a.band).write(a.out, overwrite=True)
