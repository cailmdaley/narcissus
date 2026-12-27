"""Draw a block's tiles in `u`, `g`, `i`, and `z` as the coadds that ShapePipe reads.

Every galaxy and star keeps its place, shape, and shear from the block's truth file, and takes its
five-band magnitude and bulge-plus-disk band fraction. In `g` and `z` its PSF follows its color, where
the truth file has the spectral moments `B_LN_HSC_G` and `B_LN_HSC_Z`. A real donor tile lends each band its PSF
(`HscCoaddPsf` with 12-px aperture weight normalization for `g` and `z`, plus the light that the donor's stars
have beyond it, and smooth quadratic star stacks for `u` and `i`), depth map, bad pixels, noise correlation, photon noise, bright-star wing,
and bright-pixel weight scaling. Renders with `lanczos=False` via `narcissus.images.fast_jax`.
"""

from __future__ import annotations

import glob
import hashlib
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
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
    gaussian_filter,
    gaussian_filter1d,
    map_coordinates,
    spline_filter,
)
from scipy.spatial import cKDTree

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
SATURATION = {"u": 32760.0, "g": 1500.0, "i": 500000.0, "z": 1500.0}
HSC = ("g", "z")
SKY_I = 19.4  # sky brightness of Pan-STARRS i, AB mag per square arcsec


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
    """The PSF model inside an HSC coadd, read in each process that asks."""

    def __init__(self, path: str | Path):
        self.path, self.model, self._prefilt = path, None, {}

    def _ensure_model(self):
        if self.model is None:
            from shapepipe.utilities.hsc import HscCoaddPsf

            self.model = HscCoaddPsf(self.path)
        return self.model

    def evaluate(self, x: float, y: float) -> np.ndarray | None:
        return self._ensure_model().evaluate(x, y, 51)

    def evaluate_batch(self, qx: np.ndarray, qy: np.ndarray, stamp_size: int = 51) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``HscCoaddPsf`` at ``(qx, qy)`` inside one patch using a 4x4 cubic warped PSFEx basis per CCD."""
        model = self._ensure_model()
        n = len(qx)
        if n == 0:
            return np.empty((0, stamp_size, stamp_size), dtype=np.float32), np.zeros(0, dtype=bool)
        if n <= 16:
            stamps = [model.evaluate(float(a), float(b), stamp_size) for a, b in zip(qx, qy)]
            valid = np.array([s is not None for s in stamps], dtype=bool)
            out = np.zeros((n, stamp_size, stamp_size), dtype=np.float32)
            for i, s in enumerate(stamps):
                if s is not None:
                    out[i] = s
            return out, valid

        x0, x1 = float(qx.min()), float(qx.max())
        y0, y1 = float(qy.min()), float(qy.max())
        candidates = [
            e
            for e in model.entries
            if e.coadd_bbox[0] <= x1
            and e.coadd_bbox[1] >= x0
            and e.coadd_bbox[2] <= y1
            and e.coadd_bbox[3] >= y0
        ]
        if not candidates:
            return np.zeros((n, stamp_size, stamp_size), dtype=np.float32), np.zeros(n, dtype=bool)

        ras, decs = model.wcs.all_pix2world(qx, qy, 0)
        half = stamp_size // 2
        ox = np.arange(stamp_size, dtype=np.float64) - half
        gx, gy = np.meshgrid(ox, ox)

        nodes_t = np.array([-1.0, -0.5, 0.5, 1.0])
        eps = 0.5
        nc = 16

        def _lagrange4(t):
            t2 = t * t
            return (
                -(t2 - 0.25) * (t - 1.0) / 1.5,
                (t2 - 1.0) * (t - 0.5) / 0.75,
                -(t2 - 1.0) * (t + 0.5) / 0.75,
                (t2 - 0.25) * (t + 1.0) / 1.5,
            )

        accum = np.zeros((n, stamp_size * stamp_size), dtype=np.float64)
        wsum = np.zeros(n, dtype=np.float64)
        order = model.warp_order

        for entry in candidates:
            idx = np.flatnonzero(
                (qx >= entry.coadd_bbox[0])
                & (qx <= entry.coadd_bbox[1])
                & (qy >= entry.coadd_bbox[2])
                & (qy <= entry.coadd_bbox[3])
            )
            if not idx.size:
                continue
            xc, yc = entry.wcs.sky_to_pixel(ras[idx], decs[idx])
            ok = (xc >= entry.bbox[0]) & (xc <= entry.bbox[2]) & (yc >= entry.bbox[1]) & (yc <= entry.bbox[3])
            if not np.any(ok):
                continue
            idx, xc, yc = idx[ok], xc[ok], yc[ok]
            if entry.polygon is not None:
                vx, vy = entry.polygon[:, 0], entry.polygon[:, 1]
                inside = np.zeros(len(xc), dtype=bool)
                j = len(vx) - 1
                for i in range(len(vx)):
                    yi, yj = vy[i], vy[j]
                    cond = (yi > yc) != (yj > yc)
                    if np.any(cond):
                        inside[cond] ^= xc[cond] < vx[i] + (yc[cond] - yi) * (vx[j] - vx[i]) / (yj - yi)
                    j = i
                if not np.any(inside):
                    continue
                idx, xc, yc = idx[inside], xc[inside], yc[inside]

            qxi, qyi = qx[idx], qy[idx]
            ex0, ex1 = float(qxi.min()), float(qxi.max())
            ey0, ey1 = float(qyi.min()), float(qyi.max())
            gx_r, gy_r = np.meshgrid(
                0.5 * (ex0 + ex1) + 0.5 * (ex1 - ex0) * nodes_t,
                0.5 * (ey0 + ey1) + 0.5 * (ey1 - ey0) * nodes_t,
            )
            rx, ry = gx_r.ravel(), gy_r.ravel()
            xs_fd = np.concatenate([rx + eps, rx - eps, rx, rx])
            ys_fd = np.concatenate([ry, ry, ry + eps, ry - eps])
            ras_fd, decs_fd = model.wcs.all_pix2world(xs_fd, ys_fd, 0)
            xfd, yfd = entry.wcs.sky_to_pixel(ras_fd, decs_fd)
            dxc_dx = (xfd[0:nc] - xfd[nc : 2 * nc]) / (2.0 * eps)
            dyc_dx = (yfd[0:nc] - yfd[nc : 2 * nc]) / (2.0 * eps)
            dxc_dy = (xfd[2 * nc : 3 * nc] - xfd[3 * nc : 4 * nc]) / (2.0 * eps)
            dyc_dy = (yfd[2 * nc : 3 * nc] - yfd[3 * nc : 4 * nc]) / (2.0 * eps)

            tx = np.zeros(len(idx)) if ex1 == ex0 else 2.0 * (qxi - ex0) / (ex1 - ex0) - 1.0
            ty = np.zeros(len(idx)) if ey1 == ey0 else 2.0 * (qyi - ey0) / (ey1 - ey0) - 1.0
            lx, ly = _lagrange4(tx), _lagrange4(ty)
            cw_e = np.stack([ly[j] * lx[i] for j in range(4) for i in range(4)], axis=1)

            ncomp, ny, nx = entry.basis.shape
            key = id(entry)
            basis_pf = self._prefilt.get(key)
            if basis_pf is None:
                basis_pf = (
                    np.stack([spline_filter(entry.basis[k], order=order, mode="constant") for k in range(ncomp)])
                    if order > 1
                    else entry.basis
                )
                self._prefilt[key] = basis_pf

            inv_step = 1.0 / entry.pixstep
            u = (xc - entry.ctx_offset[0]) / entry.ctx_scale[0]
            v = (yc - entry.ctx_offset[1]) / entry.ctx_scale[1]
            poly_m = np.column_stack(
                [(u**ix) * (v**iy) for iy in range(entry.degree + 1) for ix in range(entry.degree + 1 - iy)]
            )

            mx = (nx // 2) + (dxc_dx[:, None, None] * gx + dxc_dy[:, None, None] * gy) * inv_step
            my = (ny // 2) + (dyc_dx[:, None, None] * gx + dyc_dy[:, None, None] * gy) * inv_step
            coords = np.stack([my.ravel(), mx.ravel()], axis=0)
            wb = np.empty((nc, ncomp, stamp_size * stamp_size), dtype=np.float64)
            for k in range(ncomp):
                wb[:, k, :] = map_coordinates(
                    basis_pf[k], coords, order=order, mode="constant", cval=0.0, prefilter=False
                ).reshape(nc, -1)
            weights_c = (cw_e[:, :, None] * poly_m[:, None, :]).reshape(len(idx), nc * ncomp)
            stamps_e = weights_c @ wb.reshape(nc * ncomp, -1)

            if hasattr(model, "entry_weight"):
                wt = model.entry_weight(entry, poly_m)
            elif getattr(model, "ap12_normalize", False) and getattr(entry, "ap12_mask", None) is not None:
                msum = poly_m @ entry.basis.sum(axis=(1, 2))
                ap12 = poly_m @ entry.basis[:, entry.ap12_mask].sum(axis=1)
                good_m = msum > 0.0
                f12 = np.divide(ap12, msum, out=np.zeros_like(msum), where=good_m)
                ok_f = good_m & (f12 >= 0.5) & (f12 <= 1.2)
                wt = np.where(ok_f, entry.weight / np.where(ok_f, f12, 1.0), entry.weight)
            else:
                wt = np.full(len(idx), entry.weight, dtype=np.float64)

            flux = stamps_e.sum(axis=1)
            good_f = np.isfinite(flux) & (flux > 0.0)
            if np.any(good_f):
                idx_g = idx[good_f]
                wt_g = wt[good_f]
                accum[idx_g] += (wt_g / flux[good_f])[:, None] * stamps_e[good_f]
                wsum[idx_g] += wt_g

        valid = wsum > 0.0
        out = np.zeros((n, stamp_size, stamp_size), dtype=np.float32)
        if np.any(valid):
            st = accum[valid] / wsum[valid, None]
            tot = st.sum(axis=1, keepdims=True)
            st = np.where(tot > 0.0, st / np.where(tot > 0.0, tot, 1.0), st)
            out[valid] = st.reshape(-1, stamp_size, stamp_size).astype(np.float32)
        return out, valid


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


def pixel_correlation(image: np.ndarray, sky: np.ndarray, n: int = 3) -> tuple[float, dict[tuple[int, int], float]]:
    """Variance and correlation of the noise at lags up to ``n`` pixels; what is left at 4 and 5 is taken for faint sources."""
    reach = 5
    cov = pixel_covariance(image, sky, reach)
    lag = np.arange(-reach, reach + 1)
    far = np.maximum(abs(lag[:, None]), abs(lag)) > n
    near = cov - np.mean(cov[far])
    var = near[reach, reach]
    return float(var), {(int(j), int(i)): float(near[reach + j, reach + i] / var) for j in lag for i in lag if max(abs(j), abs(i)) <= n}


def subaru_correlation(image: np.ndarray, sky: np.ndarray, n: int = 6) -> tuple[float, dict[tuple[int, int], float]]:
    """Variance and correlation of the noise of a Subaru coadd, at lags up to ``n`` pixels along rows and columns.

    That noise has the power spectrum ``v (1 + A(kx) + A'(ky))``. Faint sources add power only below 0.3 cycles
    per pixel, where the PSF ends, so the mean over ``|ky| > 0.3`` gives ``A`` at every ``kx``, and the same for ``A'``.
    """
    reach, size = 8, 64
    cov = pixel_covariance(image, sky, reach)
    lag = np.arange(-reach, reach + 1)
    taper = np.cos(np.pi * lag / (2 * reach + 2)) ** 2
    padded = np.zeros((size, size))
    padded[np.ix_(lag, lag)] = cov * taper[:, None] * taper
    power = np.fft.fft2(padded).real
    high = abs(np.fft.fftfreq(size)) > 0.3
    along = [power[:, high].mean(1), power[high].mean(0)]  # by ky, by kx
    var = np.mean([2 * p.mean() - p[high].mean() for p in along])
    out = {(0, 0): 1.0}
    for axis, p in enumerate(along):
        c = np.fft.ifft(p).real[1 : n + 1] / taper[reach + 1 : reach + 1 + n] / var
        for k, v in enumerate(c, 1):
            for q in (k, -k):
                out[(q, 0) if axis == 0 else (0, q)] = float(v)
    return float(var), out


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


def _read_donor_base(real: str | Path, tile: str, catalogue: str | Path) -> dict[str, Any]:
    """Donor catalogue, star selection, and r-band blank-sky mask shared across all bands."""
    import h5py

    survey = _survey_module()
    with h5py.File(catalogue) as f:
        first = np.unique(f["NUMBER"][:], return_index=True)[1]
        cat = {k: f[k][:][first] for k in ("XWIN_WORLD", "YWIN_WORLD", "MAG_AUTO", "FLUX_RADIUS", "FLAGS", "SNR_WIN")}
    r, _w, header, good = survey.load_band_image(tile, "r", [str(real)])
    del _w
    r_cal = survey.calibrate_band(r, None, good, inplace=True)[0]
    del r, good
    smooth = gaussian_filter(r_cal, 2.0)
    del r_cal
    med = np.median(smooth)
    smooth -= med
    limit = 1.4826 * np.median(np.abs(smooth))
    bright_r = smooth > 2 * limit
    del smooth
    sky = distance_transform_cdt(~bright_r, metric="taxicab") > 6 if np.any(bright_r) else np.ones(bright_r.shape, bool)
    del bright_r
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
    S/N above 500 with a half-light radius within 10% of ``size``, the stars' own. The PSF model keeps its unit sum
    and this comes on top, because fluxes are calibrated on fits of that model.
    """
    from shapepipe.utilities.hsc import MISSING_LIGHT_RINGS, HscCoadd, missing_light, with_missing_light

    star = (cat["FLAGS"] == 0) & (cat["SNR_WIN"] > 500) & (np.abs(cat["FLUX_RADIUS"] / size - 1) < 0.1)
    ra, dec = cat["XWIN_WORLD"], cat["YWIN_WORLD"]
    missing = missing_light(HscCoadd(path), ra[star], dec[star], ra, dec)
    middle = int(MISSING_LIGHT_RINGS[-1]) + 1
    light = with_missing_light(np.ones((1, 1)), missing, 2 * middle + 1)  # a point and the light, of unit sum together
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
                stamp = stamp + light[m - t : m + t + 1, m - t : m + t + 1]
            cut = cut[h - t : h + t + 1, h - t : h + t + 1]
            on = core[h - t : h + t + 1, h - t : h + t + 1] & np.isfinite(cut)
            flux = (np.median(cut[on]) - rings[-1]) / np.median(stamp[on])
        profiles.append((rings[:-1] - rings[-1]) / flux)
    light = np.nanmedian(profiles, 0)
    return np.sqrt(edges[1:-1] * edges[:-2]), np.maximum(np.minimum.accumulate(light), 0), len(profiles)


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
    bad = weight <= 0
    if band in HSC:
        image, _, _ = survey.calibrate_band(image, None, good, inplace=True)
        psf = HscPsf(path)
    else:
        image, ivar, _ = survey.calibrate_band(image, weight.copy(), good, inplace=True)
        psf = StackedPsf(image, ivar, x[stars], y[stars])
        del ivar
    del good
    light = light_beyond_psf(path, cat, base["size"]) if star_light and band in HSC else None
    wing = star_wing(image, bad, x[base["bright"]], y[base["bright"]], psf, light)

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
    depth = _upsample_cells_bilinear(depth_cells)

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
    if band == "i":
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
    np.clip(level, np.float32(-5.0), np.float32(5.0), out=level)
    scale, correlation = (subaru_correlation if band in HSC else pixel_correlation)(level, sky)
    del level, sky
    if band == "i":
        per_count = np.median(depth) * scale / (10 ** (-0.4 * (SKY_I - band_zp["i"])) * survey.PIX_SCALE**2)
    return {
        "path": str(path),
        "psf": psf,
        "light": light,
        "wing": wing,
        "depth": depth.astype("f4", copy=False),
        "bad": bad,
        "scale": scale,
        "correlation": correlation,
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
    if isinstance(psf_spec, (str, os.PathLike)):
        key = os.fspath(psf_spec)
        model = _HSC_CACHE.get(key)
        if model is None:
            model = HscPsf(key)
            _HSC_CACHE[key] = model
        return model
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
        render_batch_psf_basis,
        render_batch_psf_k,
    )

    header, x0, y0, (sx, sy, sf, sb), gal, arms, *rest = task
    psf_spec, color_band, star_b_ln, light = (*rest, None, None, None, None)[:4]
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
            qxa, qya = np.asarray(qx, dtype=np.float64), np.asarray(qy, dtype=np.float64)
            if hasattr(psf, "evaluate_batch"):
                u_stamps, u_valid = psf.evaluate_batch(qxa, qya, 51)
            else:
                raw = [psf.evaluate(float(a), float(b)) for a, b in zip(qxa, qya)]
                u_valid = np.array([st is not None for st in raw], dtype=bool)
                sz = next((len(st) for st in raw if st is not None), 51)
                u_stamps = np.array([np.zeros((sz, sz)) if st is None else st for st in raw], dtype=np.float32)
            active_flux = u_valid[ids] * flux
            active_mask = active_flux > 0
            growth = None
            if color_band is not None:
                area = np.array([chip_psf_moments(p, pixel_scale=pixel_scale)[2] if v else 1.0 for p, v in zip(u_stamps, u_valid)])
                growth = subaru_growth(color_band, b_ln, area[ids]).astype(np.float32)[:, None, None]
            psf_k_by_s = {}
            for s, (_, fft) in enumerate(STAMPS):
                used = np.unique(ids[active_mask & (size == s)])
                if len(used):
                    remap = np.empty(len(u_stamps), dtype=np.int32)
                    remap[used] = np.arange(len(used), dtype=np.int32)
                    psf_k = _psf_kspace_numpy(u_stamps[used], fft)
                    if light is not None:
                        psf_k += _psf_kspace_numpy(light[None], fft)
                    psf_k_by_s[s] = (
                        psf_k,
                        None if growth is None else growth_kspace(u_stamps[used], fft),
                        remap,
                    )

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
        g_flux, g_render = make_renderer(x0_g, y0_g, gal["bright"], g_size, gal["flux"], gal.get("b_ln"))
        use_bd = "bf" in gal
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
    achromatic: bool = False,
    position_errors: float = 0.0,
    kit_dir: str | Path | None = None,
) -> tuple[fits.Header, dict[str, np.ndarray], int]:
    """Noiseless image of tile ``k`` in every arm."""
    band_zp = _band_zp()
    header = tile_header(cfg["tiles"][k], kit_dir=kit_dir)[0]
    wcs = displaced_wcs(header, position_errors, [cfg["seed"], k, ord(band), 2])
    plane = tangent_plane(*truth["centre"])
    pixel = lambda x, y: wcs.all_world2pix(plane.all_pix2world(np.stack([x, y], 1).astype(float) / 3600, 0), 0).T
    centre = plane.all_world2pix([cfg["tile_centres"][k]], 0)[0] * 3600
    near = lambda x, y: np.flatnonzero((np.abs(x - centre[0]) < 960) & (np.abs(y - centre[1]) < 960))
    flux = lambda m: 10 ** (-0.4 * (m - band_zp[band]))
    i = near(truth["gal_X0"], truth["gal_Y0"])
    r, hlr = truth["gal_MAG"][i], truth["gal_HLR"][i]
    use_bd = ("gal_BULGE_FRAC" in truth) and not single_component
    if use_bd:
        d_hlr, b_hlr = truth["gal_DISK_HLR"][i], truth["gal_BULGE_HLR"][i]
        gal = {
            "flux": flux(gal_mag[i]),
            "bright": (r < 25) | (gal_mag[i] < 24.5),
            "bf": band_bulge_fraction(truth["gal_BULGE_FRAC"][i], band).astype("f4"),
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
    for arm, (parts, _) in arms.items():
        x, y, g1, g2 = galaxies_of(truth, layers, parts, component="disk" if use_bd else None, idx=i)
        gal[arm] = np.stack([*pixel(x, y), g1, g2])
        if use_bd:
            _, _, bg1, bg2 = galaxies_of(truth, layers, parts, component="bulge", idx=i)
            gal[f"b_{arm}"] = np.stack([bg1, bg2])
    i_star = near(truth["star_X"], truth["star_Y"])
    stars = np.stack([*pixel(truth["star_X"][i_star], truth["star_Y"][i_star]), flux(star_mag[i_star]), np.zeros(len(i_star))])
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
        + (light,)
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
        mask = donor["bad"].astype("i4") | (np.int32(2) * sat.astype("i4"))
        planes = fits.Header([*wcs.cards, ("MP_BAD", 0), ("MP_SAT", 1)])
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
    position_errors: dict[str, float] | None = None,
    workers: int | None = None,
    kit_dir: str | Path | None = None,
    skills_glob: str | None = None,
) -> dict[str, str]:
    """Draw ``bands`` coadds for every tile and arm of ``cfg`` into ``out/<arm>/bands/``.

    ``achromatic`` draws ``g`` and ``z`` with the donor's PSF model as it is, one for every color.
    ``star_light=False`` ends the PSF in ``g`` and ``z`` where that model ends, at 2 to 3.4 arcsec.
    ``position_errors`` [mas, rms per axis] by band shifts each coadd off its header's WCS.
    Returns ``{band: donor_file_path}`` so callers can attach rotated HSC PSF archives for ``g`` and ``z``.
    """
    out_dir = Path(out)
    n_workers = int(workers) if workers is not None else int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    truth = dict(np.load(truth_path))
    bright = dict(np.load(bright_stars)) if bright_stars else None
    layers, arm_map = arms_of(truth, arms)

    missing_gal = [b for b in bands if f"gal_MAG_{b}" not in truth]
    gal_mag = {b: truth[f"gal_MAG_{b}"] for b in bands if f"gal_MAG_{b}" in truth}
    if missing_gal:
        gal_mag |= galaxy_magnitudes(
            truth["gal_SKILLS_INDEX"],
            missing_gal,
            skills_glob=skills_glob or os.environ.get("SKILLS") or cfg.get("skills"),
        )
    missing_star = [b for b in bands if f"star_MAG_{b}" not in truth]
    star_mag = {b: truth[f"star_MAG_{b}"] for b in bands if f"star_MAG_{b}" in truth}
    if missing_star:
        star_mag |= star_magnitudes(truth["star_MAG"], missing_star, cfg, kit_dir=kit_dir)
    bright_mag = bright_star_magnitudes(bright, bands, cfg, kit_dir=kit_dir) if bright is not None else {}

    donor_base = _read_donor_base(real_dir, donor, catalogue)
    donor_workers = max(1, min(len(bands), n_workers, 4))
    read_band = partial(read_donor, real_dir, donor, catalogue=catalogue, base=donor_base, star_light=star_light)
    with ThreadPoolExecutor(max_workers=donor_workers) as ex:
        donors = dict(zip(bands, ex.map(read_band, bands)))
    del read_band, donor_base

    donor_paths: dict[str, str] = {}
    fft_workers = max(1, min(n_workers, 8))
    arm_workers = max(1, min(len(arm_map), n_workers, 4))
    with ProcessPoolExecutor(n_workers, mp_context=get_context("spawn"), initializer=_start) as pool:
        for band in bands:
            donor_info = donors.pop(band)
            donor_paths[band] = donor_info["path"]
            print(
                f"{band}: {Path(donor_info['path']).name}, sky rms {np.median(donor_info['depth']) ** 0.5:.3f} in the weights, "
                f"{donor_info['scale'] ** 0.5:.3f} times that in the pixels, "
                f"correlation with the next pixel {donor_info['correlation'][0, 1]:.3f}, "
                f"photon noise {donor_info['per_count']:.4f} per count, "
                f"wing of {donor_info['wing'][2]} stars [1e-8] {np.round(1e8 * donor_info['wing'][1], 1)}, "
                + ("" if donor_info["light"] is None else f"light beyond the PSF {donor_info['light'].sum():.4f} of the flux, ")
                + f"variance added at {'steepness' if band == 'i' else 'counts'} {np.round(donor_info['in_weight'][0], 1)}: "
                f"{np.round(donor_info['in_weight'][1], 3)}, unusable {donor_info['bad'].mean():.4f}",
                flush=True,
            )
            psf_spec = os.fspath(donor_info["psf"].path) if isinstance(donor_info["psf"], HscPsf) else donor_info["psf"]
            noise_power = _correlation_power(donor_info["correlation"], workers=fft_workers)
            sky_scale = np.sqrt(donor_info["depth"] * donor_info["scale"]).astype(np.float32)
            for k, tile in enumerate(cfg["tiles"]):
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
                    psf_spec=psf_spec,
                    bright=bright,
                    bright_mag=bright_mag.get(band),
                    wing=donor_info["wing"],
                    light=donor_info["light"],
                    achromatic=achromatic,
                    position_errors=(position_errors or {}).get(band, 0.0),
                    kit_dir=kit_dir,
                )
                rng = np.random.default_rng([cfg["seed"], k, ord(band)])
                sky = correlated_noise(rng, donor_info["correlation"], power=noise_power, workers=fft_workers) * sky_scale
                photons = correlated_noise(rng, donor_info["correlation"], power=noise_power, workers=fft_workers)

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
                    steps = steepness(img_light) if _band == "i" else img_light
                    noise = _sky + _photons * np.sqrt(np.maximum(img_light, 0) * _donor["per_count"])
                    write_coadd(
                        out_dir / arm / "bands",
                        _tile,
                        _band,
                        _header,
                        np.minimum(img_light + noise, SATURATION[_band]).astype("f4"),
                        _donor,
                        (_donor["depth"] + np.interp(steps, *_donor["in_weight"])).astype("f4"),
                        saturated=saturated,
                    )

                if arm_workers > 1:
                    with ThreadPoolExecutor(max_workers=arm_workers) as tex:
                        list(tex.map(_finalize_arm, arm_map))
                else:
                    for arm in arm_map:
                        _finalize_arm(arm)
                print(f"{band} {tile}: {n_gal} galaxies in {len(arm_map)} arms", flush=True)
    return donor_paths
