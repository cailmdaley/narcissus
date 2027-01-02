"""Draw a block's tiles in `u`, `g`, `i`, `z` (Subaru) and `z2` (Pan-STARRS z) as the coadds that ShapePipe reads.

Every galaxy and star keeps its place, shape, and shear from the block's truth file, and takes its
five-band magnitude and bulge-plus-disk band fraction. In `g` and `z` its PSF follows its color, where
the truth file has the spectral moments `B_LN_HSC_G` and `B_LN_HSC_Z`. A real donor tile lends each band its PSF
(for `g` and `z` the model of the visits that the coadd holds at each place, plus the light that the donor's stars
have beyond it, and smooth quadratic star stacks for `u`, `i` and `z2`), depth map, mask planes, noise correlation, photon noise, bright-star wing,
and bright-pixel weight scaling. Renders with `lanczos=False` via `narcissus.images.fast_jax`.
"""

from __future__ import annotations

import glob
import hashlib
import os
import warnings
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")

import itertools

import numpy as np
from astropy.io import fits
from scipy.fft import irfft2, rfft2
from scipy.ndimage import (
    distance_transform_cdt,
    distance_transform_edt,
    fourier_shift,
    gaussian_filter,
    gaussian_filter1d,
)
from scipy.spatial import cKDTree

from narcissus.images.artifacts import asteroid_trails, sample_cirrus_wcs, subaru_bright_star_ghosts
from narcissus.images.chip import MARGIN as REACH
from narcissus.images.chip import STAMPS, pin_worker, stamp_index
from narcissus.images.five_band.draw_r import arms_of, displaced_wcs, tile_header
from narcissus.images.five_band.truth import tangent_plane
from narcissus.images.morphology import band_bulge_fraction
from narcissus.images.psf.chromatic import (
    chip_psf_moments,
    star_bp_rp_from_bln,
    star_spectral_moments,
    subaru_growth,
    subaru_star_moments,
)

N = 10000  # tile side, pixels
PATCH, CELL, MARGIN = 1250, 100, 260  # pixels: one task, faint galaxies sharing a PSF, light over a task's edge
WING_JOIN = (8.0, 12.0)  # radius [px] where a coadd's PSF stamp gives way to the donor's star wing
WING_REACH = 100  # pixels; the coadds' own sky subtraction takes a star's light away beyond
VISIT_CELL = 20  # pixels: cells of the sky's variance under objects in a Subaru coadd
SATURATION = {"u": 32760.0, "g": 1500.0, "i": 500000.0, "z": 1500.0, "z2": 500000.0}
HSC = ("g", "z")
PANSTARRS_SKY = {"i": 19.4, "z2": 19.2}  # sky brightness, AB mag per square arcsec
# z2 - z over i - z, from the galaxy templates (z < 3) and the 28 Pickles stars of `galaxies.population.sed_tables`
# @sc [decision:images_and_psf.panstarrs_z]
Z2_COLOR = (0.15, 0.11)  # galaxies, stars
# Spatially correlated PSF model error on Subaru g and z coadds (star minus HscCoaddPsf):
# real bright stars scatter by 0.6-0.8% rms in area and 0.002-0.003 per ellipticity component.
SUBARU_PSF_ERR_E = {"g": 0.0030, "z": 0.0025}
SUBARU_PSF_ERR_T = {"g": 0.0070, "z": 0.0065}
SUBARU_PSF_ERR_LENGTH_ARCMIN = 2.0
SUBARU_PSF_ERR_STEP = 100  # pixels between nodes of the coadd PSF error grid (101 x 101)
# Tile-to-tile zero-point scatter [mag] of real UNIONS coadds before Gaia DR4 calibration
# (measured across 995 tiles: u 18.4, g 23.2, i 13.9, z 13.7, z2 14.8 mmag).
COADD_ZP_SCATTER = {"u": 0.0184, "g": 0.0232, "i": 0.0139, "z": 0.0137, "z2": 0.0148}
# @sc [decision:images_and_psf.coadd_noise_and_zero_point]
COV_REACH = 8  # pixels: half-width of the noise covariance measured on blank sky
COV_CELL = 200  # pixels: side of the cells it is measured in, those of ShapePipe's background
# @sc [decision:images_and_psf.coadd_noise_and_zero_point]
COV_FLAT = 5  # pixels: lags up to here are drawn as measured, and the rest fade to zero
# @sc [decision:images_and_psf.coadd_noise_and_zero_point]
NO_DATA_WEIGHT = 1e-3  # a Pan-STARRS or CFIS u pixel below this share of the tile's usual weight holds no data
# Proper motion of stars by color: median log10 [mas/yr] of 2,383 Gaia DR4 stars, r = 18 to 20.5, on 12 UNIONS tiles,
# against their g - r, and the scatter about it.
# @sc [decision:images_and_psf.star_proper_motion]
STAR_PM_GR_KNOTS = (0.40, 0.70, 1.00, 1.28, 1.55)
# @sc [decision:images_and_psf.star_proper_motion]
STAR_PM_LOG10_MED = (0.617, 0.764, 0.778, 0.927, 1.087)
# @sc [decision:images_and_psf.star_proper_motion]
STAR_PM_LOG10_STD = 0.38


def subaru_epoch(path: str | Path) -> float:
    """Mean date [yr] of a Subaru coadd's visits, each chip weighted by its weight times its good pixels."""
    with fits.open(path) as f:
        tables = [h.data for h in f if isinstance(h, fits.BinTableHDU) and not isinstance(h, fits.CompImageHDU)]
    chips = next(t for t in tables if {"visit", "ccd", "goodpix", "weight"} <= set(t.names))
    visits = next(t for t in tables if "tai" in t.names)
    tai = dict(zip(visits["exposureid"].tolist(), visits["tai"].tolist()))  # nanoseconds since 1970
    when = np.array([tai[i] for i in chips["id"].tolist()], dtype=np.float64)
    return float(1970.0 + np.average(when, weights=chips["weight"].astype(np.float64) * chips["goodpix"]) / (1e9 * 86400 * 365.25))


def megacam_epoch(exposures: Sequence[str], kit_root: Path) -> float:
    """Mean date [yr] of MegaCam exposures, from the headers in their kits."""
    mjd = []
    for exp in exposures:
        with np.load(kit_root / f"kit/exp/{exp}.npz") as kit:
            mjd.append(next(h["MJD-OBS"] for h in map(fits.Header.fromstring, kit["heads"][:2]) if "MJD-OBS" in h))
    return float(1970.0 + (np.mean(mjd) - 40587.0) / 365.25)


# @sc [decision:images_and_psf.star_proper_motion]
def star_proper_motion(g_minus_r: np.ndarray, seed: Sequence[int]) -> np.ndarray:
    """Proper motion of each star [arcsec per yr], ``(2, n)``: its speed follows its color, its direction is random."""
    rng = np.random.default_rng(seed)
    log_speed = np.interp(g_minus_r, STAR_PM_GR_KNOTS, STAR_PM_LOG10_MED) + rng.normal(0.0, STAR_PM_LOG10_STD, len(g_minus_r))
    angle = rng.uniform(0.0, 2.0 * np.pi, len(g_minus_r))
    return 10.0**log_speed / 1e3 * np.stack([np.cos(angle), np.sin(angle)])


def _subaru_psf_error_grid(band: str, seed: Sequence[int]) -> np.ndarray:
    """Draw a smooth ``(3, ny, nx)`` ``(de1, de2, dT/T)`` PSF residual grid over one Subaru coadd."""
    from scipy.ndimage import map_coordinates

    from narcissus.images.psf.residual_draw import _FFT_STEP, _matern_field

    survey = _survey_module()
    n_grid = N // SUBARU_PSF_ERR_STEP + 1
    tile_arcmin = N * survey.PIX_SCALE / 60.0
    pad_arcmin = 6.0 * SUBARU_PSF_ERR_LENGTH_ARCMIN
    n_fft = int(np.ceil((tile_arcmin + pad_arcmin) / _FFT_STEP))
    rng = np.random.default_rng(seed)
    fields = _matern_field((n_fft, n_fft), SUBARU_PSF_ERR_LENGTH_ARCMIN, 3, rng)
    at = np.linspace(0.0, tile_arcmin / _FFT_STEP, n_grid)
    yy, xx = np.meshgrid(at, at, indexing="ij")
    amps = (SUBARU_PSF_ERR_E[band], SUBARU_PSF_ERR_E[band], SUBARU_PSF_ERR_T[band])
    return np.stack([map_coordinates(f, [yy, xx], order=1) * a for f, a in zip(fields, amps)]).astype(np.float32)


def _interp_coadd_grid(grid: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinearly interpolate a ``(3, ny, nx)`` coadd PSF error grid at 0-based pixel positions ``(x, y)``."""
    from scipy.ndimage import map_coordinates

    coords = [np.clip(np.asarray(y, dtype=np.float64) / SUBARU_PSF_ERR_STEP, 0.0, grid.shape[1] - 1.0),
              np.clip(np.asarray(x, dtype=np.float64) / SUBARU_PSF_ERR_STEP, 0.0, grid.shape[2] - 1.0)]
    return np.stack([map_coordinates(grid[c], coords, order=1) for c in range(3)], axis=-1).astype(np.float32)


def _kit_root(kit_dir: str | Path | None = None) -> Path:
    if kit_dir is not None:
        return Path(kit_dir)
    return Path(os.environ.get("K", "/n17data/cdaley/scratch/psf-leakage-sims"))


def _survey_module():
    from shapepipe.modules.tractor_package import tile as survey

    return survey


def _band_zp() -> dict[str, float]:
    from shapepipe.modules.tractor_package.constants import BAND_ZP

    return BAND_ZP


class StackedPsf:
    """PSF of a coadd without a PSF model: ShapePipe's stacks of the stars nearest each of 10 x 10 cells, each pixel a quadratic in position."""

    def __init__(self, image: np.ndarray, ivar: np.ndarray, x: np.ndarray, y: np.ndarray):
        survey = _survey_module()
        stacks, n = survey.nearest_star_psfs(image, ivar, x, y)[0], survey.PSF_CELLS
        at = (np.arange(n * n) % n + 0.5) / n, (np.arange(n * n) // n + 0.5) / n
        self.basis = np.linalg.lstsq(self.terms(*at), stacks.reshape(n * n, -1), rcond=None)[0].reshape(
            6, *stacks.shape[1:]
        )

    @staticmethod
    def terms(u: np.ndarray | float, v: np.ndarray | float) -> np.ndarray:
        return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1)

    def evaluate(self, x: float, y: float) -> np.ndarray:
        p = np.tensordot(self.terms(np.float64(x / N), np.float64(y / N)), self.basis, 1)
        return p / p.sum()


class HscPsf:
    """The PSF of a Subaru coadd, of the visits that the coadd holds at each place, as ShapePipe makes it."""

    def __init__(self, path: str | Path):
        from shapepipe.utilities.hsc import HscCoadd

        self.path, coadd = os.fspath(path), HscCoadd(path)
        self.missing = replace(coadd.defect_model, c_clean_grid=None)  # its map of depth is large, and only the fit reads it
        self.model = None

    def evaluate(self, x: float, y: float) -> np.ndarray | None:
        if self.model is None:  # each process reads it anew
            from shapepipe.utilities.hsc import HscCoaddPsf

            self.model = HscCoaddPsf(self.path)
        there = self.model._project_covering_entries(x, y)
        gone = {n for n, _, chip_x, chip_y, *_ in there if self.missing.lacks(n, chip_x, chip_y)}
        return self.model._render_from_covering(there, 51, (0.0, 0.0), exclude_entries=gone if len(gone) < len(there) else None)

    def __getstate__(self) -> dict[str, Any]:
        return self.__dict__ | {"model": None}


# @sc [decision:images_and_psf.subaru_visits]
def visit_depth(variance: np.ndarray, sky: np.ndarray) -> np.ndarray:
    """Variance of a Subaru coadd's sky, with the steps where a visit begins or ends.

    That is the coadd's own on blank sky, and under objects, whose photons add to it, the median of the blank
    sky in the same cell of ``VISIT_CELL`` pixels, or in the nearest cell that has any.
    """
    n = N // VISIT_CELL
    cells = np.where(sky, variance, np.float32(np.nan)).reshape(n, VISIT_CELL, n, VISIT_CELL).swapaxes(1, 2).reshape(n, n, -1)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        depth = np.nanmedian(cells, -1)
    nearest = distance_transform_edt(np.isnan(depth), return_distances=False, return_indices=True)
    return np.where(sky, variance, depth[tuple(nearest)].repeat(VISIT_CELL, 0).repeat(VISIT_CELL, 1)).astype("f4")


def donor_planes(path: str | Path) -> tuple[np.ndarray, dict[str, int]]:
    """Mask of a Subaru coadd and the bit of each plane, without the planes that mark its own objects."""
    with fits.open(path, memmap=False) as f:
        mask, bits = f[2].data.astype("i4"), {k[3:]: int(v) for k, v in f[2].header.items() if k.startswith("MP_")}
    for plane in ("DETECTED", "DETECTED_NEGATIVE"):
        if plane in bits:
            mask &= ~np.int32(1 << bits.pop(plane))
    return mask, bits


def pixel_covariance(image: np.ndarray, sky: np.ndarray, reach: int) -> np.ndarray:
    """Mean product of two sky pixels by their separation, ``(2 reach + 1, 2 reach + 1)`` with zero lag in the middle."""
    h, w = image.shape
    stride = w + reach
    strip = 128
    num = np.zeros((reach + 1, 2 * reach + 1), dtype=np.float64)
    den = np.zeros((reach + 1, 2 * reach + 1), dtype=np.float64)
    v_buf = np.zeros((min(strip, h) + reach, stride), dtype=np.float32)
    s_buf = np.zeros((min(strip, h) + reach, stride), dtype=np.float32)
    for y0 in range(0, h, strip):
        y1 = min(y0 + strip, h)
        m = y1 - y0
        p = min(y0, reach)
        r0 = y0 - p
        rows = m + p
        s_slice = sky[r0:y1]
        s_buf[:rows, :w] = s_slice
        v_buf[:rows, :w] = np.where(s_slice, image[r0:y1], np.float32(0.0))
        vf = v_buf[:rows].ravel()
        sf = s_buf[:rows].ravel()
        off = p * stride
        a1 = off + m * stride
        for j in range(reach + 1):
            i_start = 0 if j == 0 else -reach
            ry_off = off + max(j - y0, 0) * stride
            for i in range(i_start, reach + 1):
                lag = j * stride + i
                a0 = max(ry_off, lag)
                if a1 > a0:
                    b0 = a0 - lag
                    b1 = a1 - lag
                    num[j, i + reach] += float(np.dot(vf[a0:a1], vf[b0:b1]))
                    den[j, i + reach] += float(np.dot(sf[a0:a1], sf[b0:b1]))
    cov = np.empty((2 * reach + 1, 2 * reach + 1))
    for j in range(reach + 1):
        for i in range(0 if j == 0 else -reach, reach + 1):
            cov[reach + j, reach + i] = cov[reach - j, reach - i] = num[j, i + reach] / den[j, i + reach]
    return cov


def steepness(image: np.ndarray) -> np.ndarray:
    """Slope and curvature of an image, in counts per pixel: Pan-STARRS i weights follow it."""
    gy = gaussian_filter1d(image, 1.0, axis=0, order=0)
    dx = gaussian_filter1d(gy, 1.0, axis=1, order=1)
    dxx = gaussian_filter1d(gy, 1.0, axis=1, order=2)
    del gy
    gx = gaussian_filter1d(image, 1.0, axis=1, order=0)
    dy = gaussian_filter1d(gx, 1.0, axis=0, order=1)
    dyy = gaussian_filter1d(gx, 1.0, axis=0, order=2)
    del gx
    grad2 = dx * dx
    grad2 += dy * dy
    lap = dxx + dyy
    grad2 += lap * lap
    return np.sqrt(grad2, out=grad2)


def blank_sky(image: np.ndarray) -> np.ndarray:
    """Pixels more than 6 (rows plus columns) from any place where the smoothed image is 2 sigma above its median."""
    smooth = gaussian_filter(image, 2.0)
    smooth -= np.median(smooth)
    return distance_transform_cdt(smooth <= 2 * 1.4826 * np.median(np.abs(smooth)), metric="taxicab") > 6


# @sc [decision:images_and_psf.coadd_noise_and_zero_point]
def sky_covariance(level: np.ndarray, sky: np.ndarray) -> np.ndarray:
    """Covariance of blank pixels by separation, up to ``COV_REACH``: the median of cells of ``COV_CELL`` pixels.

    Each cell's is about its own mean, as ShapePipe measures noise. Over the whole tile at once, a few places with
    uneven sky or deeper noise than their weights say would add correlation at every separation.
    """
    n = N // COV_CELL
    cells = lambda a: a[: n * COV_CELL, : n * COV_CELL].reshape(n, COV_CELL, n, COV_CELL).swapaxes(1, 2).reshape(-1, COV_CELL, COV_CELL)
    return np.median([pixel_covariance(v - v[s].mean(), s, COV_REACH) for v, s in zip(cells(level), cells(sky)) if s.mean() > 0.3], 0)


# @sc [decision:images_and_psf.coadd_noise_and_zero_point]
def noise_correlation(cov: np.ndarray) -> tuple[float, dict[tuple[int, int], float]]:
    """Variance of the noise and its correlation between pixels, fading to zero from ``COV_FLAT`` to ``COV_REACH + 1``."""
    lag = np.arange(-COV_REACH, COV_REACH + 1)
    far = np.maximum(np.abs(lag[:, None]), np.abs(lag))
    fade = np.cos(0.5 * np.pi * np.clip((far - COV_FLAT) / (COV_REACH + 1 - COV_FLAT), 0, 1)) ** 2
    variance = float(cov[COV_REACH, COV_REACH])
    return variance, {(int(j), int(i)): float(c) for j, row in zip(lag, cov * fade / variance) for i, c in zip(lag, row)}


# @sc [decision:images_and_psf.coadd_noise_and_zero_point]
def donor_zero_point(
    image: np.ndarray, bad: np.ndarray, psf: Any, light: np.ndarray | None, base: dict[str, Any], band: str, band_zp: float
) -> float:
    """How much fainter [mag] the donor's stars are in its own counts than in its calibrated catalog, at ``band_zp``.

    The median of the stars of r = 18 to 20.5, each fitted with the PSF that the tile is drawn with.
    """
    cat = base["cat"]
    flux = cat[f"FLUX_{band}"] * 10 ** (-0.4 * cat[f"EXTINCTION_{band}"])  # the catalog's fluxes are free of dust
    use = (cat["STAR_FLAG"] == 1) & (cat["FLAGS"] == 0) & (cat["MAG_AUTO"] > 18) & (cat["MAG_AUTO"] < 20.5)
    use &= (cat[f"OK_{band}"] == 1) & (flux > 0)
    share = []
    for x, y, f in zip(base["x"][use], base["y"][use], flux[use] * 10 ** (0.4 * (band_zp - 23.9))):
        stamp, i, j = psf.evaluate(x, y), round(float(x)), round(float(y))
        if stamp is None:
            continue
        t = len(stamp) // 2
        here = np.s_[max(j - t, 0) : j + t + 1, max(i - t, 0) : i + t + 1]
        if image[here].shape != stamp.shape or bad[here].any():
            continue
        stamp = np.fft.ifft2(fourier_shift(np.fft.fft2(stamp), (y - j, x - i))).real
        if light is not None:
            m = len(light) // 2
            stamp = (stamp + light[m - t : m + t + 1, m - t : m + t + 1]) / (1 + light.sum())
        share.append((image[here] * stamp).sum() / (stamp**2).sum() / f)
    return float(-2.5 * np.log10(np.median(share)))


def _read_donor_base(real: str | Path, tile: str, catalogue: str | Path) -> dict[str, Any]:
    """Donor catalogue, star selection, and r-band blank-sky mask shared across all bands."""
    import h5py

    survey = _survey_module()
    with h5py.File(catalogue) as f:
        first = np.unique(f["NUMBER"][:], return_index=True)[1]
        columns = ["XWIN_WORLD", "YWIN_WORLD", "MAG_AUTO", "FLUX_RADIUS", "FLAGS", "SNR_WIN", "STAR_FLAG"]
        columns += [f"{k}_{b}" for b in SATURATION for k in ("FLUX", "OK", "EXTINCTION") if f"FLUX_{b}" in f]
        cat = {k: f[k][:][first] for k in columns}
    r, _w, header, good = survey.load_band_image(tile, "r", [str(real)])
    del _w
    r_cal = survey.calibrate_band(r, None, good, inplace=True)[0]
    del r, good
    sky = blank_sky(r_cal)
    del r_cal
    x, y = survey.pixel_xy(header, cat["XWIN_WORLD"], cat["YWIN_WORLD"])
    stars, size = survey.select_stars(cat["MAG_AUTO"], cat["FLUX_RADIUS"], cat["FLAGS"], x, y)
    bright = (cat["MAG_AUTO"] > 14.5) & (cat["MAG_AUTO"] < 17.5) & (cat["FLUX_RADIUS"] < 1.5 * size)
    return {"cat": cat, "x": x, "y": y, "stars": stars, "size": size, "bright": bright, "sky": sky}


def _upsample_cells_bilinear(depth_cells: np.ndarray) -> np.ndarray:
    """Bilinearly upsample a ``(N // CELL, N // CELL)`` cell grid onto ``(N, N)`` in float32."""
    nc = depth_cells.shape[0]
    d32 = np.asarray(depth_cells, dtype=np.float32)
    at = np.clip((np.arange(N, dtype=np.float32) + np.float32(0.5)) / np.float32(CELL) - np.float32(0.5), 0.0, nc - 1.0)
    i0 = np.minimum(at.astype(np.intp), nc - 2)
    w1 = at - i0
    w0 = np.float32(1.0) - w1
    row_interp = w0 * d32[:, i0] + w1 * d32[:, i0 + 1]
    return w0[:, None] * row_interp[i0] + w1[:, None] * row_interp[i0 + 1]


# @sc [decision:images_and_psf.subaru_light_beyond_psf]
def light_beyond_psf(path: str | Path, cat: dict[str, np.ndarray], size: float) -> np.ndarray:
    """Light per unit of flux that the stars of a Subaru coadd have beyond its PSF model, as an image centred on the star.

    ShapePipe's `missing_light` measures it in rings of 8 to 42 pixels on the stars that ShapePipe takes, those of
    S/N above 500 with a half-light radius within 10% of ``size``, the stars' own. When drawn in `patch` and
    `star_wing`, the PSF model plus this outer light is normalized to unit total flux.
    """
    from shapepipe.utilities.hsc import MISSING_LIGHT_RINGS, HscCoadd, missing_light, with_missing_light

    star = (cat["FLAGS"] == 0) & (cat["SNR_WIN"] > 500) & (np.abs(cat["FLUX_RADIUS"] / size - 1) < 0.1)
    ra, dec = cat["XWIN_WORLD"], cat["YWIN_WORLD"]
    missing = missing_light(HscCoadd(path), ra[star], dec[star], ra, dec)
    middle = int(MISSING_LIGHT_RINGS[-1]) + 1
    light = with_missing_light(np.ones((1, 1)), missing, 2 * middle + 1)  # a point and the light
    light /= light[middle, middle]
    light[middle, middle] = 0
    return light.astype("f4")


def star_wing(
    image: np.ndarray, bad: np.ndarray, x: np.ndarray, y: np.ndarray, psf: Any, light: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, int]:
    """Light around the donor's bright stars per unit of flux, against radius: ``(radius, light, number of stars)``."""
    h, edges = int(1.3 * WING_REACH), np.append(np.geomspace(WING_JOIN[0] - 1, WING_REACH, 16), 1.3 * WING_REACH)
    dy, dx = np.mgrid[-h : h + 1, -h : h + 1]
    ring = np.digitize(np.hypot(dx, dy), edges) - 1
    core = (np.hypot(dx, dy) > WING_JOIN[0]) & (np.hypot(dx, dy) < WING_JOIN[1])
    profiles = []
    for a, b in zip(x, y):
        i, j = round(a), round(b)
        stamp = psf.evaluate(a, b)
        if stamp is None or not (h <= i < N - h and h <= j < N - h):
            continue
        cut = np.where(bad[j - h : j + h + 1, i - h : i + h + 1], np.nan, image[j - h : j + h + 1, i - h : i + h + 1])
        with np.errstate(all="ignore"):
            rings = np.array([np.nanmedian(cut[ring == k]) for k in range(len(edges) - 1)])
            t = len(stamp) // 2
            if light is not None:
                m = len(light) // 2
                stamp = (stamp + light[m - t : m + t + 1, m - t : m + t + 1]) / (1.0 + float(light.sum()))
            cut = cut[h - t : h + t + 1, h - t : h + t + 1]
            on = core[h - t : h + t + 1, h - t : h + t + 1] & np.isfinite(cut)
            flux = (np.median(cut[on]) - rings[-1]) / np.median(stamp[on])
        profiles.append((rings[:-1] - rings[-1]) / flux)
    radius = np.sqrt(edges[1:-1] * edges[:-2])
    if not profiles:
        return radius, np.zeros(len(radius)), 0
    with np.errstate(all="ignore"):
        wing = np.nan_to_num(np.nanmedian(profiles, 0), nan=0.0)
    return radius, np.maximum(np.minimum.accumulate(wing), 0), len(profiles)


def read_donor(
    real: str | Path,
    tile: str,
    band: str,
    catalogue: str | Path,
    *,
    base: dict[str, Any] | None = None,
    star_light: bool = True,
) -> dict[str, Any]:
    """Depth, unusable pixels, noise correlation, photon noise, and PSF of one real coadd."""
    survey = _survey_module()
    band_zp = _band_zp()
    if base is None:
        base = _read_donor_base(real, tile, catalogue)
    cat, x, y, stars = base["cat"], base["x"], base["y"], base["stars"]

    image, weight, own, good = survey.load_band_image(tile, band, [str(real)])
    path, gain = survey.find_band_files(tile, band, [str(real)])[0], own.get("GAIN")
    bad = ~good | ~(weight > 0)
    if band not in HSC:
        bad |= weight < NO_DATA_WEIGHT * np.percentile(weight[~bad], 95)
    if band in HSC:
        image, _, _ = survey.calibrate_band(image, None, ~bad, inplace=True)
        psf = HscPsf(path)
    else:
        image, ivar, _ = survey.calibrate_band(image, np.where(bad, np.float32(0.0), weight), ~bad, inplace=True)
        psf = StackedPsf(image, ivar, x[stars], y[stars])
        del ivar
    del good
    light = light_beyond_psf(path, cat, base["size"]) if star_light and band in HSC else None
    wing = star_wing(image, bad, x[base["bright"]], y[base["bright"]], psf, light)
    zero_point = donor_zero_point(image, bad, psf, light, base, band, band_zp[band])

    sky = base["sky"] & ~bad
    variance = np.where(
        bad, np.float32(0.0), np.float32(1.0) / np.where(bad, np.float32(1.0), weight.astype(np.float32, copy=False))
    )
    del weight
    cells = (
        np.where(sky, variance, np.float32(np.nan))
        .reshape(N // CELL, CELL, N // CELL, CELL)
        .transpose(0, 2, 1, 3)
        .reshape(N // CELL, N // CELL, -1)
    )
    with np.errstate(all="ignore"):
        depth_cells = np.nanmedian(cells, -1)
    del cells
    depth_cells[~np.isfinite(depth_cells)] = np.nanmedian(depth_cells)
    depth = visit_depth(variance, sky) if band in HSC else _upsample_cells_bilinear(depth_cells)

    # A Subaru visit's variance is its own counts over the gain, so a pixel with bright noise has less weight, and the
    # weighted mean of the sky falls below its mean by the slope of variance against noise times the noise's variance.
    weighted_sky = 0.0
    if band in HSC:
        quiet = sky & (image * image < 16 * depth)
        values, w = image[quiet].astype(float), 1 / variance[quiet].astype(float)
        weighted_sky = np.average(values, weights=w) - values.mean()
        del quiet, values, w

    inv_sqrt_depth = np.float32(1.0) / np.sqrt(depth)
    level = image * inv_sqrt_depth
    del inv_sqrt_depth
    excess = variance - depth
    del variance
    steps = [5, 10, 20, 50, 100, 200, 300, 500, 1000, 5000]
    sel = ~bad & (level > steps[0]) & (level < steps[-1])
    lv_s, im_s, ex_s = level[sel], image[sel], excess[sel]
    del sel
    bins = [(lv_s > a) & (lv_s < b) for a, b in itertools.pairwise(steps)]
    counts = np.array([0.0, *(np.median(im_s[k]) for k in bins)])
    added = np.array([0.0, *(np.median(ex_s[k]) for k in bins)])
    del lv_s, im_s, ex_s, bins
    per_count = 1 / gain if band == "u" else np.nanmin(added[1:] / counts[1:])
    if band in PANSTARRS_SKY:
        steep = steepness(image)
        cores = np.zeros((N, N), bool)
        clean = (cat["FLAGS"] == 0) & (cat["MAG_AUTO"] > 18) & (cat["MAG_AUTO"] < 23)
        cores[np.clip(np.rint(y[clean]).astype(int), 0, N - 1), np.clip(np.rint(x[clean]).astype(int), 0, N - 1)] = True
        cores = ((distance_transform_cdt(~cores, metric="taxicab") <= 5) if np.any(cores) else cores) & ~bad
        steps_i = [4, 7, 12, 20, 35, 60, 100, 170, 1000]
        sel_i = cores & (steep > steps_i[0]) & (steep < steps_i[-1])
        st_s, ex_si = steep[sel_i], excess[sel_i]
        del steep, cores, sel_i
        bins_i = [(st_s > a) & (st_s < b) for a, b in itertools.pairwise(steps_i)]
        counts = np.array([0.0, *(np.median(st_s[k]) for k in bins_i)])
        added = np.array([0.0, *(np.median(ex_si[k]) for k in bins_i)])
        del st_s, ex_si, bins_i
    del excess, image
    covariance = sky_covariance(level, sky)
    del level, sky
    variance_ratio = float(covariance[COV_REACH, COV_REACH])
    if band in PANSTARRS_SKY:
        sky_counts = 10 ** (-0.4 * (PANSTARRS_SKY[band] - band_zp[band])) * survey.PIX_SCALE**2
        per_count = float(np.median(depth[~bad])) * variance_ratio / sky_counts
    return {
        "path": str(path),
        "psf": psf,
        "light": light,
        "wing": wing,
        "depth": depth.astype("f4", copy=False),
        "bad": bad,
        "planes": donor_planes(path) if band in HSC else None,
        "covariance": covariance,
        "per_noise": -weighted_sky / variance_ratio,
        "epoch": subaru_epoch(path) if band in HSC else None,
        "zero_point": zero_point,
        "per_count": per_count,
        "in_weight": (counts, added),
    }


def _correlation_power(correlation: dict[tuple[int, int], float], *, workers: int = 1) -> np.ndarray:
    """Square-root power spectrum of a pixel correlation kernel on ``(N, N)``."""
    c = np.zeros((N, N), "f4")
    for k, v in correlation.items():
        c[k] = v
    return np.sqrt(np.maximum(rfft2(c, workers=workers).real, 0))


def correlated_noise(
    rng: np.random.Generator,
    correlation: dict[tuple[int, int], float],
    *,
    power: np.ndarray | None = None,
    workers: int = 1,
) -> np.ndarray:
    """Gaussian noise of unit variance with the given correlation between pixels."""
    if power is None:
        power = _correlation_power(correlation, workers=workers)
    out = irfft2(rfft2(rng.standard_normal((N, N), "f4"), workers=workers) * power, s=(N, N), workers=workers)
    return (out / out.std()).astype("f4")


def galaxy_magnitudes(index: np.ndarray, bands: Sequence[str], *, skills_glob: str | None = None) -> dict[str, np.ndarray]:
    """Read raw SKiLLS magnitudes in ``bands`` for ``index`` when the truth file lacks ``gal_MAG_<band>``."""
    from pyarrow import feather

    pattern = skills_glob or os.environ.get("SKILLS", "/n17data/cdaley/scratch/zslice/skills/galaxies/skills_v07Ds_input_part*.feather")
    cols = ["index", *(f"{b}_SDSS_apparent_corr" for b in bands)]
    paths = sorted(glob.glob(pattern))

    def _read_part(path: str):
        t = feather.read_table(path, columns=cols)
        k = t["index"].to_numpy()
        order = np.argsort(k)
        at = order[np.clip(np.searchsorted(k, index, sorter=order), 0, len(k) - 1)]
        hit = k[at] == index
        return hit, {b: t[f"{b}_SDSS_apparent_corr"].to_numpy()[at[hit]] for b in bands}

    out = {b: np.full(len(index), np.nan, "f4") for b in bands}
    if not paths:
        return out
    with ThreadPoolExecutor(max_workers=min(len(paths), 4)) as ex:
        for hit, vals in ex.map(_read_part, paths):
            for b in bands:
                out[b][hit] = vals[b]
    return out


def star_magnitudes(
    r: np.ndarray,
    bands: Sequence[str],
    cfg: dict[str, Any],
    *,
    kit_dir: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Each star's colors from the matching TRILEGAL field when truth lacks ``star_MAG_<band>``."""
    from pyarrow import feather

    pops = np.load(cfg["star_magnitudes"])
    field = min(pops.files, key=lambda k: abs(len(pops[k]) / 10 - cfg["star_density"]))
    tri_path = _kit_root(kit_dir) / f"kit/skills/stars/trilegal_9band_{field}_10deg2_default.feather"
    if not tri_path.is_file():
        tri_path = Path(cfg["star_magnitudes"]).parents[1] / "skills/stars" / f"trilegal_9band_{field}_10deg2_default.feather"
    t = feather.read_table(tri_path).sort_by("r")
    at = np.clip(
        np.searchsorted(t["r"].to_numpy(), r) + np.random.default_rng([cfg["seed"], 3]).integers(-20, 21, len(r)),
        0,
        t.num_rows - 1,
    )
    column = lambda b: t["Z" if b == "z" else b].to_numpy()[at]
    return {b: r + column(b) - column("r") for b in bands}


def bright_star_magnitudes(
    bright_npz: dict[str, Any],
    bands: Sequence[str],
    cfg: dict[str, Any],
    *,
    kit_dir: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Five-band magnitudes for bright stars (``r < 17.5``), matched in ``(r, bp_rp)`` to the block's TRILEGAL field."""
    from pyarrow import feather

    out = {b: np.asarray(bright_npz[f"star_{b}"], float) for b in bands if f"star_{b}" in bright_npz}
    missing = [b for b in bands if b not in out]
    if not missing:
        return out
    r_star = np.asarray(bright_npz["star_r"], float)
    bp_rp = np.asarray(bright_npz["bp_rp"], float) if "bp_rp" in bright_npz else np.full(len(r_star), np.nan)
    pops = np.load(cfg["star_magnitudes"])
    field = min(pops.files, key=lambda k: abs(len(pops[k]) / 10 - cfg["star_density"]))
    tri_path = _kit_root(kit_dir) / f"kit/skills/stars/trilegal_9band_{field}_10deg2_default.feather"
    if not tri_path.is_file():
        tri_path = Path(cfg["star_magnitudes"]).parents[1] / "skills/stars" / f"trilegal_9band_{field}_10deg2_default.feather"
    t = feather.read_table(tri_path, columns=["u", "g", "r", "i", "Z"])
    tr = t["r"].to_numpy().astype(float)
    pool = np.flatnonzero(tr < 19.0)
    pr, pg, pi = tr[pool], t["g"].to_numpy().astype(float)[pool], t["i"].to_numpy().astype(float)[pool]
    b_ln, _ = star_spectral_moments(r_i=pr - pi, g_r=pg - pr)
    p_col = star_bp_rp_from_bln(b_ln, mag_r=pr)
    at = np.empty(len(r_star), dtype=int)
    has_col = np.isfinite(bp_rp)
    if has_col.any():
        tree = cKDTree(np.column_stack([pr / 0.5, p_col / 0.15]))
        _, idx = tree.query(np.column_stack([r_star[has_col] / 0.5, bp_rp[has_col] / 0.15]))
        at[has_col] = pool[idx]
    if (~has_col).any():
        order = np.argsort(pr)
        pos = np.clip(np.searchsorted(pr[order], r_star[~has_col]), 0, len(order) - 1)
        at[~has_col] = pool[order[pos]]
    for b in missing:
        col = t["Z" if b == "z" else b].to_numpy().astype(float)[at]
        out[b] = r_star + col - tr[at]
    return out


def galaxies_of(
    truth: dict[str, Any],
    layers: dict[str, Any],
    parts: Sequence[str],
    component: str | None = None,
    idx: Any = slice(None),
) -> np.ndarray:
    """Position and shape of every galaxy in one arm; ``component`` selects ``None``, ``"disk"``, or ``"bulge"``."""
    n_out = len(truth["gal_MAG"][idx])
    out = np.zeros((4, n_out))
    sl = truth["gal_SLICE"][idx] if any(layers[part][1] is not None for part in parts) else None
    for part in parts:
        columns, only = layers[part]
        mine = slice(None) if only is None else sl == only
        if component == "disk":
            cols = [columns[0], columns[1], f"DISK_{columns[2]}", f"DISK_{columns[3]}"]
        elif component == "bulge":
            cols = [columns[0], columns[1], f"B{columns[2]}", f"B{columns[3]}"]
        else:
            cols = columns
        for v, c in zip(out, cols):
            col_arr = truth[f"gal_{c}"][idx]
            v[mine] = col_arr if only is None else col_arr[mine]
    return out


PSF = None
_STACKED_CACHE: dict[tuple, tuple[np.ndarray, dict[int, object]]] = {}
_HSC_CACHE: dict[str, HscPsf] = {}


def _start(psf: Any = None) -> None:
    """Worker initializer: pin worker to one core and optionally bind a shared PSF."""
    global PSF
    PSF = psf
    pin_worker()


def _resolve_psf(psf_spec: Any) -> Any:
    if psf_spec is None:
        return PSF
    if isinstance(psf_spec, HscPsf):
        return _HSC_CACHE.setdefault(psf_spec.path, psf_spec)
    return psf_spec


def _stacked_basis_k(psf: StackedPsf):
    import jax.numpy as jnp

    from narcissus.images.fast_jax import _psf_kspace_numpy

    basis32 = np.ascontiguousarray(psf.basis, dtype=np.float32)
    key = (basis32.shape, hashlib.blake2b(basis32, digest_size=16).digest())
    cached = _STACKED_CACHE.get(key)
    if cached is not None:
        return cached
    basis_flux = basis32.sum((1, 2), dtype=np.float64)
    bk_ri = {}
    for _, fft in STAMPS:
        bk = jnp.asarray(_psf_kspace_numpy(basis32, fft))
        bk_ri[fft] = jnp.stack([bk.real, bk.imag], axis=-1)
    cached = (basis_flux, bk_ri)
    _STACKED_CACHE[key] = cached
    return cached


def _step(r: np.ndarray, lo: float, hi: float) -> np.ndarray:
    w = np.clip((r - lo) / (hi - lo), 0.0, 1.0)
    return w * w * (3.0 - 2.0 * w)


def _accumulate_stamps(canvas: np.ndarray, stamps: np.ndarray, ix_i: np.ndarray, iy_i: np.ndarray, x0: int, y0: int, side: int, n: int) -> None:
    h = side // 2
    rs = (iy_i - y0 + MARGIN - h).tolist()
    cs = (ix_i - x0 + MARGIN - h).tolist()
    for q, r, c in zip(stamps, rs, cs):
        if 0 <= r and r + side <= n and 0 <= c and c + side <= n:
            canvas[r : r + side, c : c + side] += q
        else:
            r0, r1 = (max(r, 0)), (min(r + side, n))
            c0, c1 = (max(c, 0)), (min(c + side, n))
            if r0 < r1 and c0 < c1:
                canvas[r0:r1, c0:c1] += q[r0 - r : r1 - r, c0 - c : c1 - c]


def patch(task: tuple) -> tuple[int, int, dict[str, np.ndarray]]:
    """Light of the objects centred in one square of the tile, for every arm: ``(x0, y0, {arm: canvas})``."""
    import galsim

    from narcissus.images.fast_jax import (
        _psf_kspace_numpy,
        growth_kspace,
        psf_basis_kspace,
        render_batch_psf_basis,
        render_batch_psf_k,
    )

    header, x0, y0, (sx, sy, sf, sb), gal, arms, *rest = task
    psf_spec, color_band, star_b_ln, light, psf_err_grid, color_shift = (*rest, None, None, None, None, None, None)[:6]
    psf = _resolve_psf(psf_spec)
    n = PATCH + 2 * MARGIN

    jac = galsim.GSFitsWCS(header=header).local(galsim.PositionD(x0 + PATCH / 2, y0 + PATCH / 2)).getMatrix().astype("f4")
    pixel_scale = float(abs(np.linalg.det(jac)) ** 0.5)
    is_stacked = isinstance(psf, StackedPsf)

    def draw_batched(canvas, x, y, flux, size, sersic, render_fn, joined=None):
        ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
        dx, dy = (x - ix).astype(np.float32), (y - iy).astype(np.float32)
        flux32 = np.asarray(flux, dtype=np.float32)
        multi = sersic is not None and isinstance(sersic[0], tuple)
        if sersic is None:
            sersic32 = None
        elif multi:
            sersic32 = tuple(tuple(np.asarray(v, np.float32) for v in comp) for comp in sersic)
        else:
            sersic32 = tuple(np.asarray(v, np.float32) for v in sersic)
        for s, (side, fft) in enumerate(STAMPS):
            todo = np.flatnonzero((size == s) & (flux32 > 0))
            if not len(todo):
                continue
            nb = 64 >> (2 * s)
            jac_b = np.broadcast_to(jac, (nb, 2, 2))
            for k in range(0, len(todo), nb):
                i = todo[k : k + nb]
                j = i if len(i) == nb else np.resize(i, nb)
                if sersic32 is None:
                    s_batch = None
                elif multi:
                    s_batch = tuple(tuple(v[j] for v in comp) for comp in sersic32)
                else:
                    s_batch = tuple(v[j] for v in sersic32)
                stamps = np.asarray(render_fn(s, side, fft, flux32[j], dx[j], dy[j], j, s_batch, jac_b))
                if joined is not None and joined[i].any():
                    at = np.arange(side) - side // 2
                    r = np.hypot(at - dx[i][:, None, None], at[:, None] - dy[i][:, None, None])
                    stamps = stamps[: len(i)] * np.where(joined[i][:, None, None], 1 - _step(r, *WING_JOIN), 1).astype("f4")
                _accumulate_stamps(canvas, stamps, ix[i], iy[i], x0, y0, side, n)

    if is_stacked:
        basis_flux, bk_ri_map = _stacked_basis_k(psf)

        def make_renderer(x, y, own, _size, flux, _b_ln):
            ax = np.clip(np.where(own, x, (np.floor(x / CELL) + 0.5) * CELL), 0, N - 1)
            ay = np.clip(np.where(own, y, (np.floor(y / CELL) + 0.5) * CELL), 0, N - 1)
            terms = StackedPsf.terms(ax / N, ay / N)
            coef = (terms / (terms @ basis_flux)[:, None]).astype(np.float32)
            return flux, lambda s, side, fft, fl, dx, dy, j, sb, jb: render_batch_psf_basis(
                fl, dx, dy, coef[j], bk_ri_map[fft], sb, jb, nx=side, ny=side, fft_size=fft, lanczos=False
            )
    else:

        def make_renderer(x, y, own, size, flux, b_ln):
            cells: dict[tuple[float, float], int] = {}
            qx, qy = [], []
            ids = np.empty(len(x), dtype=np.int32)
            for idx, (a, b, o) in enumerate(zip(x, y, own)):
                if not o:
                    ca = (np.floor(a / CELL) + 0.5) * CELL
                    cb = (np.floor(b / CELL) + 0.5) * CELL
                    key = (ca, cb)
                    uid = cells.get(key)
                    if uid is None:
                        uid = len(qx)
                        qx.append(np.clip(ca, 0, N - 1))
                        qy.append(np.clip(cb, 0, N - 1))
                        cells[key] = uid
                    ids[idx] = uid
                else:
                    ids[idx] = len(qx)
                    qx.append(np.clip(a, 0, N - 1))
                    qy.append(np.clip(b, 0, N - 1))
            if not qx:
                return np.zeros_like(flux), lambda *args: np.empty((0, 0, 0), dtype=np.float32)
            raw = [psf.evaluate(float(a), float(b)) for a, b in zip(qx, qy)]
            u_valid = np.array([st is not None for st in raw], dtype=bool)
            u_stamps = np.array([np.zeros((51, 51)) if st is None else st for st in raw], dtype=np.float32)
            active_flux = u_valid[ids] * flux
            active_mask = active_flux > 0
            growth = None
            if color_band is not None:
                area = np.array([chip_psf_moments(p, pixel_scale=pixel_scale)[2] if v else 1.0 for p, v in zip(u_stamps, u_valid)])
                growth = subaru_growth(color_band, b_ln, area[ids], shift=color_shift).astype(np.float32)[:, None, None]
            u_err = _interp_coadd_grid(psf_err_grid, qx, qy) if psf_err_grid is not None else None
            light_k_cache = {}
            inv_total = np.float32(1.0 / (1.0 + float(light.sum()))) if light is not None else np.float32(1.0)
            psf_k_by_s = {}
            for s, (_, fft) in enumerate(STAMPS):
                used = np.unique(ids[active_mask & (size == s)])
                if len(used):
                    remap = np.empty(len(u_stamps), dtype=np.int32)
                    remap[used] = np.arange(len(used), dtype=np.int32)
                    if u_err is not None:
                        b_len = len(used)
                        bk = np.asarray(psf_basis_kspace(u_stamps[used], jac, fft))
                        f_k = bk[:b_len]
                        dg1_k = bk[b_len : 2 * b_len]
                        dg2_k = bk[2 * b_len : 3 * b_len]
                        dt_k = bk[3 * b_len :]
                        eu = u_err[used]
                        psf_k = (
                            f_k
                            + eu[:, 0, None, None] * dg1_k
                            + eu[:, 1, None, None] * dg2_k
                            + eu[:, 2, None, None] * dt_k
                        )
                        grown_k = None if growth is None else dt_k
                    else:
                        psf_k = _psf_kspace_numpy(u_stamps[used], fft)
                        grown_k = None if growth is None else growth_kspace(u_stamps[used], fft)
                    if light is not None:
                        lk = light_k_cache.setdefault(fft, _psf_kspace_numpy(light[None], fft))
                        psf_k = (psf_k + lk) * inv_total
                        if grown_k is not None:
                            grown_k = grown_k * inv_total
                    psf_k_by_s[s] = (psf_k, grown_k, remap)

            def render(s, side, fft, fl, dx, dy, j, sb, jb):
                psf_k, grown_k, remap = psf_k_by_s[s]
                at = remap[ids[j]]
                k = psf_k[at] if grown_k is None else psf_k[at] + growth[j] * grown_k[at]
                return render_batch_psf_k(fl, dx, dy, k, sb, jb, nx=side, ny=side, fft_size=fft, lanczos=False)

            return active_flux, render

    base = np.zeros((n, n), "f4")
    if len(sx):
        # beyond the smaller stamp, 1e-6 of a star's flux per pixel
        s_size = np.zeros(len(sx), int) if light is None else np.where(sf > 1e3, 1, 0)
        s_flux, s_render = make_renderer(sx, sy, np.ones(len(sx), bool), s_size, sf, star_b_ln)
        draw_batched(base, sx, sy, s_flux, s_size, None, s_render, joined=sb > 0)
    out = {arm: base.copy() for arm in arms}
    if len(gal["flux"]):
        x0_g, y0_g, _, _ = gal[arms[0]]
        g_size = gal["size"]
        use_bd = "bf" in gal
        split_color = use_bd and ("b_ln_bulge" in gal) and ("b_ln_disk" in gal)
        if split_color:
            w_d = (1.0 - gal["bf"]).astype(np.float32)
            w_b = gal["bf"].astype(np.float32)
            d_hlr, d_n = gal["d_hlr"], gal["d_n"]
            b_hlr, b_n = gal["b_hlr"], gal["b_n"]
            d_flux, d_render = make_renderer(x0_g, y0_g, gal["bright"] & (w_d > 0), g_size, gal["flux"] * w_d, gal["b_ln_disk"])
            b_flux, b_render = make_renderer(x0_g, y0_g, gal["bright"] & (w_b > 0), g_size, gal["flux"] * w_b, gal["b_ln_bulge"])
            for arm in arms:
                x, y, g1, g2 = gal[arm]
                bg1, bg2 = gal[f"b_{arm}"]
                draw_batched(out[arm], x, y, d_flux, g_size, (d_hlr, d_n, g1, g2), d_render)
                draw_batched(out[arm], x, y, b_flux, g_size, (b_hlr, b_n, bg1, bg2), b_render)
        else:
            g_flux, g_render = make_renderer(x0_g, y0_g, gal["bright"], g_size, gal["flux"], gal.get("b_ln"))
            if use_bd:
                w_d = (1.0 - gal["bf"]).astype(np.float32)
                w_b = gal["bf"].astype(np.float32)
                d_hlr, d_n = gal["d_hlr"], gal["d_n"]
                b_hlr, b_n = gal["b_hlr"], gal["b_n"]
            for arm in arms:
                x, y, g1, g2 = gal[arm]
                if use_bd:
                    bg1, bg2 = gal[f"b_{arm}"]
                    sersic = ((w_d, d_hlr, d_n, g1, g2), (w_b, b_hlr, b_n, bg1, bg2))
                else:
                    sersic = (gal["hlr"], gal["n"], g1, g2)
                draw_batched(out[arm], x, y, g_flux, g_size, sersic, g_render)
    return x0, y0, out


def draw_light(
    pool: ProcessPoolExecutor,
    cfg: dict[str, Any],
    k: int,
    truth: dict[str, Any],
    arms: dict[str, Any],
    layers: dict[str, Any],
    gal_mag: np.ndarray,
    star_mag: np.ndarray,
    band: str,
    single_component: bool = False,
    psf_spec: Any = None,
    bright: dict[str, Any] | None = None,
    bright_mag: np.ndarray | None = None,
    wing: tuple[np.ndarray, np.ndarray, int] | None = None,
    light: np.ndarray | None = None,
    *,
    star_shift: np.ndarray,
    achromatic: bool = False,
    position_errors: float = 0.0,
    psf_err_grid: np.ndarray | None = None,
    zp_offset: float = 0.0,
    color_law_shift: tuple[float, float] | None = None,
    kit_dir: str | Path | None = None,
) -> tuple[fits.Header, dict[str, np.ndarray], int]:
    """Noiseless image of tile ``k`` in every arm."""
    band_zp = _band_zp()
    header = tile_header(cfg["tiles"][k], kit_dir=kit_dir)[0]
    wcs = displaced_wcs(header, position_errors, [cfg["seed"], k, int.from_bytes(band.encode()), 2])
    plane = tangent_plane(*truth["centre"])
    pixel = lambda x, y: wcs.all_world2pix(plane.all_pix2world(np.stack([x, y], 1).astype(float) / 3600, 0), 0).T
    centre = plane.all_world2pix([cfg["tile_centres"][k]], 0)[0] * 3600
    near = lambda x, y: np.flatnonzero((np.abs(x - centre[0]) < 960) & (np.abs(y - centre[1]) < 960))
    flux = lambda m: 10 ** (-0.4 * (m + zp_offset - band_zp[band]))
    i = near(truth["gal_X0"], truth["gal_Y0"])
    r, hlr = truth["gal_MAG"][i], truth["gal_HLR"][i]
    use_bd = ("gal_BULGE_FRAC" in truth) and not single_component
    if use_bd:
        d_hlr, b_hlr = truth["gal_DISK_HLR"][i], truth["gal_BULGE_HLR"][i]
        gal = {
            "flux": flux(gal_mag[i]),
            "bright": (r < 25) | (gal_mag[i] < 24.5),
            "bf": band_bulge_fraction(truth["gal_BULGE_FRAC"][i], band[0]).astype("f4"),
            "d_hlr": d_hlr,
            "b_hlr": b_hlr,
            "d_n": truth["gal_DISK_N"][i],
            "b_n": truth["gal_BULGE_N"][i],
            "size": stamp_index(np.minimum(r, gal_mag[i]), np.maximum(d_hlr, b_hlr)),
        }
    else:
        gal = {
            "flux": flux(gal_mag[i]),
            "bright": (r < 25) | (gal_mag[i] < 24.5),
            "hlr": hlr,
            "n": truth["gal_N"][i],
            "size": stamp_index(r, hlr),
        }
    moment = f"B_LN_HSC_{band.upper()}"
    colored = band in HSC and not achromatic and f"gal_{moment}" in truth
    if colored:
        gal["b_ln"] = truth[f"gal_{moment}"][i].astype(float)
        if use_bd and f"gal_{moment}_BULGE" in truth and f"gal_{moment}_DISK" in truth:
            gal["b_ln_bulge"] = truth[f"gal_{moment}_BULGE"][i].astype(float)
            gal["b_ln_disk"] = truth[f"gal_{moment}_DISK"][i].astype(float)
    for arm, (parts, _) in arms.items():
        x, y, g1, g2 = galaxies_of(truth, layers, parts, component="disk" if use_bd else None, idx=i)
        gal[arm] = np.stack([*pixel(x, y), g1, g2])
        if use_bd:
            _, _, bg1, bg2 = galaxies_of(truth, layers, parts, component="bulge", idx=i)
            gal[f"b_{arm}"] = np.stack([bg1, bg2])
    i_star = near(truth["star_X"], truth["star_Y"])
    star_x, star_y = np.stack([truth["star_X"], truth["star_Y"]])[:, i_star] + star_shift[:, i_star]
    stars = np.stack([*pixel(star_x, star_y), flux(star_mag[i_star]), np.zeros(len(i_star))])
    star_b_ln = truth[f"star_{moment}"][i_star].astype(float) if colored else None
    bx = by = bf = np.empty(0)
    if bright is not None:
        bx, by = wcs.all_world2pix(np.stack([bright["ra"], bright["dec"]], 1), 0).T
        i_bright = (np.abs(bx - N / 2) < N / 2 + WING_REACH) & (np.abs(by - N / 2) < N / 2 + WING_REACH)
        bx, by, bf = bx[i_bright], by[i_bright], flux(bright_mag[i_bright])
        stars = np.concatenate([stars, [bx, by, bf, np.ones(len(bx))]], 1)
        if colored:
            star_b_ln = np.append(star_b_ln, subaru_star_moments(band, bright["bp_rp"][i_bright]))

    def patch_of(x, y):
        on = (np.abs(x - N / 2) < N / 2 + REACH) & (np.abs(y - N / 2) < N / 2 + REACH)
        return np.where(on, np.clip(x // PATCH, 0, 7) + 8 * np.clip(y // PATCH, 0, 7), -1)

    names = list(arms)
    gi, si = patch_of(*gal[names[0]][:2]), patch_of(*stars[:2])
    tasks = [
        (header, b % 8 * PATCH, b // 8 * PATCH, stars[:, si == b], {q: v[..., gi == b] for q, v in gal.items()}, names, psf_spec)
        + ((band, star_b_ln[si == b]) if colored else (None, None))
        + (light, psf_err_grid, color_law_shift)
        for b in range(64)
    ]
    full = {arm: np.zeros((N + 2 * MARGIN,) * 2, "f4") for arm in names}
    for x0, y0, light in pool.map(patch, tasks):
        for arm in names:
            full[arm][y0 : y0 + PATCH + 2 * MARGIN, x0 : x0 + PATCH + 2 * MARGIN] += light[arm]
    out = {arm: f[MARGIN:-MARGIN, MARGIN:-MARGIN] for arm, f in full.items()}
    for a, b, f in zip(bx, by, bf):
        columns, rows = (np.arange(max(int(v) - WING_REACH, 0), min(int(v) + WING_REACH + 2, N)) for v in (a, b))
        r_dist = np.hypot(columns - a, rows[:, None] - b)
        light_w = f * np.interp(r_dist, wing[0], wing[0] ** 3 * wing[1], right=0) / np.maximum(r_dist, 1) ** 3 * _step(
            r_dist, *WING_JOIN
        )
        for arm in names:
            out[arm][np.ix_(rows, columns)] += light_w.astype("f4")
    return header, out, int((gi >= 0).sum())


def write_coadd(
    out: Path,
    tile: str,
    band: str,
    header: fits.Header,
    image: np.ndarray,
    donor: dict[str, Any],
    variance: np.ndarray,
    saturated: np.ndarray | None = None,
) -> Path:
    """Write one band's simulated coadd files, named and laid out as the survey's."""
    survey = _survey_module()
    out.mkdir(parents=True, exist_ok=True)
    keys = ["EQUINOX", "RADESYS", "CTYPE1", "CUNIT1", "CRVAL1", "CRPIX1", "CD1_1", "CD1_2", "CTYPE2", "CUNIT2", "CRVAL2", "CRPIX2", "CD2_1", "CD2_2"]
    wcs = fits.Header([(k, header[k]) for k in keys])
    path = out / survey.band_filenames(tile, band)[0]
    sat = np.zeros(image.shape, bool) if saturated is None else np.asarray(saturated, bool)
    if band in HSC:
        mask, bits = donor["planes"]
        mask = mask | (np.int32(1 << bits["SAT"]) * sat.astype("i4"))
        planes = fits.Header([*wcs.cards, *((f"MP_{name}", bit) for name, bit in bits.items())])
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(image, wcs), fits.ImageHDU(mask, planes), fits.ImageHDU(variance, wcs)]).writeto(
            path, overwrite=True
        )
    else:
        bad = donor["bad"] | sat
        fits.PrimaryHDU(image, wcs).writeto(path, overwrite=True)
        fits.PrimaryHDU(np.where(bad, 0, 1 / variance).astype("f4"), wcs).writeto(path.with_suffix(".weight.fits"), overwrite=True)
    return path


def draw_coadd_bands(
    cfg: dict[str, Any],
    truth_path: str | Path,
    out: str | Path,
    *,
    donor: str,
    real_dir: str | Path,
    catalogue: str | Path,
    bands: Sequence[str] = ("u", "g", "i", "z"),
    arms: Sequence[str] | None = None,
    bright_stars: str | Path = "",
    single_component: bool = False,
    achromatic: bool = False,
    star_light: bool = True,
    psf_errors: bool = True,
    zp_scatter: bool = True,
    proper_motion: bool = True,
    position_errors: dict[str, float] | None = None,
    color_law_shift: dict[str, tuple[float, float]] | None = None,
    asteroids: bool = False,
    subaru_ghosts: bool = False,
    cirrus_glow: float = 0.0,
    workers: int | None = None,
    kit_dir: str | Path | None = None,
    skills_glob: str | None = None,
) -> dict[str, str]:
    """Draw ``bands`` coadds for every tile and arm of ``cfg`` into ``out/<arm>/bands/``.

    ``achromatic`` draws ``g`` and ``z`` with the donor's PSF model as it is, one for every color.
    ``star_light=False`` ends the PSF in ``g`` and ``z`` where that model ends, at 2 to 3.4 arcsec.
    ``psf_errors=False`` leaves the Subaru ``g`` and ``z`` PSF models exact; by default draws a
    spatially correlated residual field matching real stars.
    ``zp_scatter=False`` leaves coadd zero points exact; by default shifts each tile by a random
    zero-point error of `COADD_ZP_SCATTER` [mag] so ShapePipe's Gaia calibration acts as on the sky.
    ``proper_motion=False`` leaves the stars of ``g`` and ``z`` where they are in ``r``; by default they move
    for the years between the donor's Subaru visits and its MegaCam exposures.
    ``position_errors`` [mas, rms per axis] by band shifts each coadd off its header's WCS.
    Returns ``{band: donor_file_path}`` so callers can attach rotated HSC PSF archives for ``g`` and ``z``.
    """
    out_dir = Path(out)
    n_workers = int(workers) if workers is not None else int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    truth = dict(np.load(truth_path))
    bright = dict(np.load(bright_stars)) if bright_stars else None
    layers, arm_map = arms_of(truth, arms)

    drawn = [b for b in bands if b != "z2"] + [b for b in "iz" if "z2" in bands and b not in bands]  # z2 follows from i and z
    missing_gal = [b for b in drawn if f"gal_MAG_{b}" not in truth]
    gal_mag = {b: truth[f"gal_MAG_{b}"] for b in drawn if f"gal_MAG_{b}" in truth}
    if missing_gal:
        gal_mag |= galaxy_magnitudes(
            truth["gal_SKILLS_INDEX"],
            missing_gal,
            skills_glob=skills_glob or os.environ.get("SKILLS") or cfg.get("skills"),
        )
    missing_star = [b for b in drawn if f"star_MAG_{b}" not in truth]
    star_mag = {b: truth[f"star_MAG_{b}"] for b in drawn if f"star_MAG_{b}" in truth}
    if missing_star:
        star_mag |= star_magnitudes(truth["star_MAG"], missing_star, cfg, kit_dir=kit_dir)
    bright_mag = bright_star_magnitudes(bright, drawn, cfg, kit_dir=kit_dir) if bright is not None else {}
    if "z2" in bands:
        for mags, slope in zip((gal_mag, star_mag, bright_mag), (Z2_COLOR[0], Z2_COLOR[1], Z2_COLOR[1])):
            if mags:
                mags["z2"] = mags["z"] + slope * (mags["i"] - mags["z"])

    donor_base = _read_donor_base(real_dir, donor, catalogue)
    donor_workers = max(1, min(len(bands), n_workers, 4))
    read_band = partial(read_donor, real_dir, donor, catalogue=catalogue, base=donor_base, star_light=star_light)
    with ThreadPoolExecutor(max_workers=donor_workers) as ex:
        donors = dict(zip(bands, ex.map(read_band, bands)))
    del read_band, donor_base

    donor_paths: dict[str, str] = {}
    fft_workers = max(1, min(n_workers, 8))
    arm_workers = max(1, min(len(arm_map), n_workers, 4))
    motion = star_proper_motion((star_mag["g"] if "g" in star_mag else truth["star_MAG_g"]) - truth["star_MAG"], [cfg["seed"], 8])
    first_arm = next(iter(arm_map))
    sky_of: dict[int, np.ndarray] = {}
    with ProcessPoolExecutor(n_workers, mp_context=get_context("spawn"), initializer=_start) as pool:
        for band in bands:
            donor_info = donors.pop(band)
            donor_paths[band] = donor_info["path"]
            ratio = donor_info["covariance"] / donor_info["covariance"][COV_REACH, COV_REACH]
            years = 0.0
            if proper_motion and band in HSC:
                years = donor_info["epoch"] - megacam_epoch(cfg["tile_exposures"][donor], _kit_root(kit_dir))
            print(
                f"{band}: {Path(donor_info['path']).name}, sky rms {np.median(donor_info['depth'][~donor_info['bad']]) ** 0.5:.3f} in the weights, "
                f"{donor_info['covariance'][COV_REACH, COV_REACH] ** 0.5:.3f} times that in the pixels, "
                f"correlation with the next pixel {ratio[COV_REACH, COV_REACH + 1]:.3f}, stars {donor_info['zero_point']:+.4f} mag fainter in counts, "
                f"variance {donor_info['per_noise']:.5f} per count of noise, stars moved for {years:+.2f} yr, "
                f"photon noise {donor_info['per_count']:.4f} per count, "
                f"wing of {donor_info['wing'][2]} stars [1e-8] {np.round(1e8 * donor_info['wing'][1], 1)}, "
                + ("" if donor_info["light"] is None else f"light beyond the PSF {donor_info['light'].sum():.4f} of the flux, ")
                + f"variance added at {'steepness' if band in PANSTARRS_SKY else 'counts'} {np.round(donor_info['in_weight'][0], 1)}: "
                f"{np.round(donor_info['in_weight'][1], 3)}, unusable {donor_info['bad'].mean():.4f}",
                flush=True,
            )
            for k, tile in enumerate(cfg["tiles"]):
                band_id = int.from_bytes(band.encode())
                psf_err_grid = (
                    _subaru_psf_error_grid(band, [cfg["seed"], k, band_id, 4])
                    if psf_errors and band in HSC
                    else None
                )
                dzp = 0.0
                if zp_scatter:  # the donor's own on its own tile, and the survey's scatter about it on the block's others
                    dzp = donor_info["zero_point"]
                    if k:
                        dzp += float(np.random.default_rng([cfg["seed"], k, band_id, 5]).normal(0.0, COADD_ZP_SCATTER[band]))
                header, light, n_gal = draw_light(
                    pool,
                    cfg,
                    k,
                    truth,
                    arm_map,
                    layers,
                    gal_mag[band],
                    star_mag[band],
                    band,
                    single_component=single_component,
                    psf_spec=donor_info["psf"],
                    bright=bright,
                    bright_mag=bright_mag.get(band),
                    wing=donor_info["wing"],
                    light=donor_info["light"],
                    achromatic=achromatic,
                    position_errors=(position_errors or {}).get(band, 0.0),
                    psf_err_grid=psf_err_grid,
                    zp_offset=dzp,
                    color_law_shift=(color_law_shift or {}).get(band),
                    star_shift=years * motion,
                    kit_dir=kit_dir,
                )
                if k not in sky_of:
                    with fits.open(out_dir / first_arm / f"images/SP_tiles/CFIS_simu_image-{tile.replace('.', '-')}.fits") as f:
                        sky_of[k] = blank_sky(f[0].data.astype("f4"))
                # The donor's blank sky also holds the light of sources too faint to mask, which the tile draws itself.
                blank = sky_of[k] & ~donor_info["bad"]
                unseen = sky_covariance(light[first_arm] / np.sqrt(donor_info["depth"]), blank)
                variance, correlation = noise_correlation(donor_info["covariance"] - unseen)
                noise_power = _correlation_power(correlation, workers=fft_workers)
                sky_scale = np.sqrt(donor_info["depth"] * variance).astype(np.float32)
                rng = np.random.default_rng([cfg["seed"], k, int.from_bytes(band.encode())])
                sky = correlated_noise(rng, correlation, power=noise_power, workers=fft_workers) * sky_scale
                photons = correlated_noise(rng, correlation, power=noise_power, workers=fft_workers)
                extra_coadd: np.ndarray | float = 0.0
                if asteroids and band in HSC:
                    ra_t, dec_t = cfg["tile_centres"][k]
                    ast = asteroid_trails(
                        (N, N),
                        _band_zp()[band] - dzp,
                        200.0,
                        float(ra_t),
                        float(dec_t),
                        np.random.default_rng([cfg["seed"], k, band_id, 6]),
                        east_west=True,
                    )
                    if isinstance(ast, np.ndarray):
                        extra_coadd = extra_coadd + ast
                if subaru_ghosts and band in HSC and bright is not None and band in bright_mag:
                    from astropy.wcs import WCS as _WCS

                    wcs_t = _WCS(header)
                    bx_g, by_g = wcs_t.all_world2pix(np.stack([bright["ra"], bright["dec"]], 1), 0).T
                    bf_g = 10.0 ** (-0.4 * (bright_mag[band] + dzp - _band_zp()[band]))
                    ghosts = subaru_bright_star_ghosts(
                        (N, N),
                        bx_g,
                        by_g,
                        bf_g,
                        rng=np.random.default_rng([cfg["seed"], k, band_id, 7]),
                        band=band,
                    )
                    extra_coadd = extra_coadd + ghosts
                if cirrus_glow and "gal_EBV" in truth:
                    ebv_med = float(np.median(truth["gal_EBV"]))
                    if ebv_med > 0.0:
                        from astropy.wcs import WCS as _WCS

                        extra_coadd = extra_coadd + sample_cirrus_wcs(
                            (N, N),
                            _WCS(header),
                            tangent_plane(*truth["centre"]),
                            float(cirrus_glow) * ebv_med,
                            band,
                            _band_zp()[band] - dzp,
                            [cfg["seed"], 9],
                            high_pass_arcmin=2.5,
                        )
                if isinstance(extra_coadd, np.ndarray):
                    for arm in arm_map:
                        light[arm] = light[arm] + extra_coadd

                def _finalize_arm(
                    arm: str,
                    *,
                    _light=light,
                    _band=band,
                    _sky=sky,
                    _photons=photons,
                    _donor=donor_info,
                    _tile=tile,
                    _header=header,
                ) -> None:
                    saturated = _light[arm] >= SATURATION[_band]
                    img_light = np.minimum(_light[arm], SATURATION[_band])
                    steps = steepness(img_light) if _band in PANSTARRS_SKY else img_light
                    noise = _sky + _photons * np.sqrt(np.maximum(img_light, 0) * _donor["per_count"])
                    variance = _donor["depth"] + np.interp(steps, *_donor["in_weight"]) + _donor["per_noise"] * noise
                    write_coadd(
                        out_dir / arm / "bands",
                        _tile,
                        _band,
                        _header,
                        np.minimum(img_light + noise, SATURATION[_band]).astype("f4"),
                        _donor,
                        variance.astype("f4"),
                        saturated=saturated,
                    )

                if arm_workers > 1:
                    with ThreadPoolExecutor(max_workers=arm_workers) as tex:
                        list(tex.map(_finalize_arm, arm_map))
                else:
                    for arm in arm_map:
                        _finalize_arm(arm)
                print(f"{band} {tile}: {n_gal} galaxies in {len(arm_map)} arms (dzp={dzp:+.4f} mag)", flush=True)
    return donor_paths
