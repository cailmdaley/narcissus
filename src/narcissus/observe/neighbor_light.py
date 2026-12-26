"""What light from nearby galaxies does to the magnitude each survey reports for a point source.

A galaxy beside a quasar adds light to it, and surveys remove that light differently. This module draws the
pair without noise and applies a stand-in for each survey's photometry, so that the change of the quasar's
flux is exact however small it is:

- `model_fit`: the quasar as a point source and the galaxy as a Sérsic profile, fitted together. The shape comes
  from one band and is held fixed in the others, as in the Tractor (DESI Legacy Surveys).
- `deblended`: the light is shared between symmetric templates of the two objects, then the quasar is
  measured with the PSF, as in SDSS.
- `window`: all light inside a rectangle that turns with the scan, as in Gaia BP and RP.

`neighbor_flux` picks one from a `Photometry`. A galaxy that the survey didn't detect isn't removed at all.
`sky_absorption` gives the share of faint, undetected light that a local sky estimate takes away.

To get the mean shift of quasars at some distance from lens galaxies, sum over the galaxies that the lens's
matter adds there; `validation/quasar_photometry` does so. These functions copy the principle of each
survey's method, not its code. They don't replace the pipelines for measuring real data.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, NamedTuple

import galsim
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter
from scipy.optimize import least_squares

__all__ = ["Photometry", "Neighbor", "model_fit", "deblended", "window", "neighbor_flux", "sky_absorption"]


class Photometry(NamedTuple):
    """How a survey measures point sources.

    Attributes
    ----------
    method
        `"model_fit"`, `"deblended"` or `"window"`.
    fwhm
        Seeing in arcsec of each band.
    depth
        AB magnitude of a 5 sigma point source in each band.
    shape_band
        Band that sets the galaxy's shape in `model_fit` and the detection of neighbors.
    resolve
        Smallest separation, in units of the FWHM of `shape_band`, at which a neighbor is detected on its own.
    detect_snr
        Point-source signal-to-noise ratio in `shape_band` above which a neighbor is detected.
    size
        Length and width of the window in arcsec.
    """

    method: Literal["model_fit", "deblended", "window"]
    fwhm: Mapping[str, float]
    depth: Mapping[str, float]
    shape_band: str = "r"
    resolve: float = 1.0
    detect_snr: float = 6.0
    size: tuple[float, float] = (3.54, 2.12)


class Neighbor(NamedTuple):
    """A galaxy made of a de Vaucouleurs-like bulge and a disk: fluxes per band, sizes in arcsec, shapes `(e1, e2)`."""

    bulge_flux: Mapping[str, float]
    disk_flux: Mapping[str, float]
    bulge_hlr: float
    disk_hlr: float
    bulge_n: float
    disk_n: float
    bulge_e: tuple[float, float]
    disk_e: tuple[float, float]


_GS = galsim.GSParams(folding_threshold=5e-3, maximum_fft_size=16384)


def _psf(fwhm: float) -> galsim.GSObject:
    return galsim.Moffat(beta=3.0, fwhm=fwhm, gsparams=_GS)


def _sersic(n: float, hlr: float, e1: float, e2: float, exact: bool = False) -> galsim.GSObject:
    # GalSim tabulates each index once, so rounding is fast. A fit needs `exact`: rounding hides the gradient in `n`.
    n = float(np.clip(n if exact else round(n * 10) / 10, 0.4, 6.0))
    return galsim.Sersic(n=n, half_light_radius=hlr, trunc=0 if n < 1.0 else 8.0 * hlr, gsparams=_GS).shear(g1=e1, g2=e2)


def _galaxy(g: Neighbor, band: str) -> galsim.GSObject:
    return g.bulge_flux[band] * _sersic(g.bulge_n, g.bulge_hlr, *g.bulge_e) + g.disk_flux[band] * _sersic(
        g.disk_n, g.disk_hlr, *g.disk_e
    )


def _draw(obj: galsim.GSObject, npix: int, scale: float, offset=(0.0, 0.0)) -> np.ndarray:
    return obj.shift(*offset).drawImage(nx=npix, ny=npix, scale=scale, dtype=float).array


def _npix(d: float, scale: float) -> int:
    return 2 * int((d + 8.0) / scale) + 1


def _psf_flux(image: np.ndarray, psf: np.ndarray) -> float:
    return float((image * psf).sum() / (psf * psf).sum())


def model_fit(
    quasar: Mapping[str, float], galaxy: Neighbor, offset: tuple[float, float], phot: Photometry, scale: float = 0.4
) -> dict[str, float]:
    """Quasar flux in each band when quasar and galaxy are fitted together, with one galaxy shape for all bands."""
    npix = _npix(float(np.hypot(*offset)), scale)
    ref = phot.shape_band
    images, psfs = {}, {}
    for b, q in quasar.items():
        p = _psf(phot.fwhm[b])
        psfs[b] = _draw(p, npix, scale)
        images[b] = q * psfs[b] + _draw(galsim.Convolve(_galaxy(galaxy, b), p), npix, scale, offset)

    def template(x, b):
        n, lr, e1, e2, dx, dy = x
        e = np.hypot(e1, e2)
        s = 0.9 * np.tanh(e) / e if e > 1e-9 else 0.9
        prof = galsim.Convolve(_sersic(n, np.exp(lr), s * e1, s * e2, exact=True), _psf(phot.fwhm[b]))
        return _draw(prof, npix, scale, (offset[0] + dx, offset[1] + dy))

    def solve(x, b):
        a = np.column_stack([psfs[b].ravel(), template(x, b).ravel()])
        c, *_ = np.linalg.lstsq(a, images[b].ravel(), rcond=None)
        return c, images[b].ravel() - a @ c

    norm = np.sqrt((images[ref] ** 2).sum())
    x0 = np.array([1.5, np.log(max(0.7 * galaxy.disk_hlr, 0.05)), *galaxy.disk_e, 0.0, 0.0])
    lo, hi = [0.5, np.log(0.02), -3, -3, -0.5, -0.5], [6.0, np.log(30.0), 3, 3, 0.5, 0.5]
    fit = least_squares(
        lambda x: solve(x, ref)[1] / norm, np.clip(x0, lo, hi), bounds=(lo, hi), diff_step=1e-3, x_scale=[1, 0.3, 0.3, 0.3, 0.1, 0.1], max_nfev=40
    )
    return {b: float(solve(fit.x, b)[0][0]) for b in quasar}


def deblended(
    quasar: Mapping[str, float], galaxy: Neighbor, offset: tuple[float, float], phot: Photometry, scale: float = 0.4
) -> dict[str, float]:
    """Quasar PSF flux after sharing the light between symmetric templates (the SDSS deblender's principle)."""
    k = np.round(np.asarray(offset) / scale).astype(int)
    npix = _npix(2.0 * float(np.hypot(*offset)), scale)  # the quasar's mirror image about the galaxy must fit too
    c = npix // 2
    out = {}
    for b, q in quasar.items():
        p = _psf(phot.fwhm[b])
        psf = _draw(p, npix, scale)
        im = q * psf + _draw(galsim.Convolve(_galaxy(galaxy, b), p), npix, scale, offset)
        yy, xx = np.mgrid[:npix, :npix]

        def mirrored(cx, cy, im=im, yy=yy, xx=xx):
            y, x = 2 * cy - yy, 2 * cx - xx
            ok = (y >= 0) & (y < npix) & (x >= 0) & (x < npix)
            m = np.where(ok, im[np.clip(y, 0, npix - 1), np.clip(x, 0, npix - 1)], im)
            return np.minimum(im, m)

        t = np.stack([mirrored(c, c), mirrored(c + k[0], c + k[1])])
        a = t.reshape(2, -1).T
        w = np.clip(np.linalg.lstsq(a, im.ravel(), rcond=None)[0], 0, None)
        total = (w[:, None, None] * t).sum(0)
        out[b] = _psf_flux(im * np.where(total > 0, w[0] * t[0] / np.where(total > 0, total, 1), 0.0), psf)
    return out


def window(
    quasar: Mapping[str, float],
    galaxy: Neighbor,
    offset: tuple[float, float],
    phot: Photometry,
    scale: float = 0.2,
    n_angles: int = 12,
) -> dict[str, float]:
    """Quasar flux plus the galaxy's light inside a centered window, averaged over scan directions."""
    npix = 2 * int(0.5 * np.hypot(*phot.size) / scale + 2) + 1
    yy, xx = (np.mgrid[:npix, :npix] - npix // 2) * scale
    weight = np.zeros((npix, npix))
    for t in np.pi * np.arange(n_angles) / n_angles:
        u, v = xx * np.cos(t) + yy * np.sin(t), -xx * np.sin(t) + yy * np.cos(t)
        edge = lambda w, half: np.clip((half - np.abs(w)) / scale + 0.5, 0, 1)  # noqa: E731
        weight += edge(u, phot.size[0] / 2) * edge(v, phot.size[1] / 2) / n_angles
    out = {}
    for b, q in quasar.items():
        g = _draw(galsim.Convolve(_galaxy(galaxy, b), _psf(phot.fwhm[b])), npix, scale, offset)
        out[b] = q + float((g * weight).sum())
    return out


def neighbor_flux(
    quasar: Mapping[str, float], galaxy: Neighbor, offset: tuple[float, float], phot: Photometry
) -> tuple[dict[str, float], bool]:
    """Quasar flux in each band that the survey reports beside one galaxy, and whether it still looks like a point source.

    Fluxes are in nanomaggies and offsets in arcsec. An undetected galaxy, or one too close to be split off, is left in
    the image and the quasar is measured with the PSF. If the leftover light then exceeds five times the noise, the
    object counts as extended.
    """
    if phot.method == "window":
        return window(quasar, galaxy, offset, phot), True
    ref, scale = phot.shape_band, 0.4
    limit = 10 ** (0.4 * (22.5 - phot.depth[ref])) * phot.detect_snr / 5
    d = float(np.hypot(*offset))
    npix = _npix(min(d, 12.0), scale)
    psf, light = {}, {}
    for b in quasar:
        p = _psf(phot.fwhm[b])
        psf[b] = _draw(p, npix, scale)
        light[b] = _draw(galsim.Convolve(_galaxy(galaxy, b), p), npix, scale, offset)
    # A point-source filter centered on the galaxy decides detection.
    at_galaxy = _draw(galsim.Convolve(_galaxy(galaxy, ref), _psf(phot.fwhm[ref])), npix, scale)
    if _psf_flux(at_galaxy, psf[ref]) > limit and d > phot.resolve * phot.fwhm[ref]:
        return (model_fit if phot.method == "model_fit" else deblended)(quasar, galaxy, offset, phot), True
    out, left = {}, 0.0
    for b, q in quasar.items():
        extra = _psf_flux(light[b], psf[b])
        out[b] = q + extra
        sigma = 10 ** (0.4 * (22.5 - phot.depth[b])) / 5 * np.sqrt((psf[b] ** 2).sum())  # per pixel
        inner = np.hypot(*(np.mgrid[:npix, :npix] - npix // 2)) * scale < 2 * phot.fwhm[b]
        left += ((((light[b] - extra * psf[b]) * inner) ** 2).sum()) / sigma**2
    return out, bool(left < 25.0)


def sky_absorption(
    galaxies: Sequence[tuple[float, float]],
    extra: Sequence[tuple[float, float]],
    fwhm: float,
    depth: float,
    side: float = 130.0,
    scale: float = 0.4,
    mask_snr: float = 3.0,
    n_fields: int = 40,
    seed: int = 0,
    estimator: Literal["median", "mode"] = "median",
) -> tuple[float, float]:
    """Share of the light of `extra` galaxies that a local sky estimate absorbs, and its error.

    Each field holds `galaxies` at random positions, given as `(flux in nanomaggies, half-light radius in arcsec)`, plus
    `extra` in one of two paired images with the same noise. Pixels brighter than `mask_snr` after smoothing are masked,
    the mask grows by 1 arcsec, and the sky is the clipped median (or 2.5 median - 1.5 mean, the SDSS mode) of the rest.
    Returns the change of sky divided by the mean surface brightness of `extra`.
    """
    n = int(side / scale)
    psf = _psf(fwhm)
    stamp = _draw(psf, 65, scale)
    sigma = 10 ** (0.4 * (22.5 - depth)) / 5 * np.sqrt((stamp**2).sum())
    rng = np.random.default_rng(seed)

    def add(im, objects):
        for f, h in objects:
            m = int(np.clip(2 * (6 * h + 4) / scale, 21, 161)) | 1
            x, y = rng.uniform(0, n, 2)
            ix, iy = int(x), int(y)
            s = _draw(galsim.Convolve(f * _sersic(1.0, max(h, 0.05), 0, 0), psf), m, scale, ((x - ix) * scale, (y - iy) * scale))
            y0, x0 = iy - m // 2, ix - m // 2
            a, b, c, d = max(y0, 0), min(y0 + m, n), max(x0, 0), min(x0 + m, n)
            if b > a and d > c:
                im[a:b, c:d] += s[a - y0 : b - y0, c - x0 : d - x0]
        return im

    def sky(im):
        sm = fwhm / 2.355 / scale
        smooth = gaussian_filter(im, sm)
        base = np.median(im)
        keep = ~binary_dilation(smooth - base > mask_snr * sigma / (2 * np.sqrt(np.pi) * sm), iterations=max(1, round(1 / scale)))
        v = im[keep]
        for _ in range(5):
            m, s = np.median(v), 1.4826 * np.median(np.abs(v - np.median(v)))
            v = v[np.abs(v - m) < 3 * s]
        return np.median(v) if estimator == "median" else 2.5 * np.median(v) - 1.5 * v.mean()

    out = []
    for _ in range(n_fields):
        base = add(np.zeros((n, n)), galaxies)
        more = add(base.copy(), extra)
        noise = rng.normal(0, sigma, (n, n))
        out.append((sky(more + noise) - sky(base + noise)) / ((more - base).mean()))
    return float(np.mean(out)), float(np.std(out) / np.sqrt(n_fields))
