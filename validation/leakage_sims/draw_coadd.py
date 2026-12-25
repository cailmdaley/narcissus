"""Draw a block's tiles in another band, as the coadd that ShapePipe's photometry reads.

    draw_coadd.py BLOCK.json TRUTH.npz OUT --bands u g i z --donor 254.289 --real TILES --catalogue final_cat.hdf5 -j 16

`draw.py` draws the r exposures of the same block and truth. Here every galaxy and star keeps its place, shape and
shear, and takes its own magnitude in the band (SKiLLS, TRILEGAL). Each is drawn with a PSF image of its own, not by
`narcissus.images.chip`, whose PSF is a polynomial over the image: a coadd's PSF jumps where its exposures end. OUT/<arm>/bands gets the survey's file names: MegaCam u
and Pan-STARRS i with a weight, Hyper Suprime-Cam (HSC) g and z with a mask and a variance plane.

A real tile, the donor, gives each band what the sky gave it, pixel for pixel:
- the PSF at every object: HSC's own coadd PSF for g and z, a smooth fit to stacked stars for u and i;
- the depth across the tile, unusable pixels, and how the noise of neighboring pixels is correlated;
- photon noise of the objects, correlated like the rest, and what the survey's weights make of bright pixels: nothing in u, their photon noise in
  g and z, and far more than that in i, where Pan-STARRS weights drop wherever the image is steep, up to 200-fold in a star.
The noise is the same in every arm. Galactic extinction is left out, so run the photometry with `dust_scale: 0`."""
import argparse
import glob
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")

import galsim
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.fft import irfft2, rfft2
from scipy.ndimage import distance_transform_cdt, gaussian_filter, gaussian_filter1d, map_coordinates, spline_filter
from scipy.spatial import cKDTree

from block import K, tile_header
from draw import arms_of
from narcissus.images.chip import MARGIN as REACH, STAMPS, pin_worker, stamp_index
from narcissus.images.morphology import band_bulge_fraction
from narcissus.images.psf.chromatic import star_bp_rp_from_bln, star_spectral_moments
from shapepipe.modules.tractor_package import tile as survey
from shapepipe.modules.tractor_package.constants import BAND_ZP
from truth import tangent_plane

N = 10000  # tile side, pixels
PATCH, CELL, MARGIN = 1250, 100, 260  # pixels: one task, faint galaxies sharing a PSF, light over a task's edge
WING_JOIN = (8.0, 12.0)  # radius [px] where a coadd's PSF stamp, which runs out of light near 14, gives way to the donor's star wing
WING_REACH = 100  # pixels; the coadds' own sky subtraction takes a star's light away beyond
# Approximate single-coadd saturation ceilings [band counts] matching real UNIONS coadds (u: MegaCam ZP=30,
# i: Pan-STARRS ZP=30, g/z: HSC ZP=27). Pixels above ceiling are clipped and flagged (MP_SAT in HSC, weight=0 in u/i).
SATURATION = {"u": 32760.0, "g": 1500.0, "i": 500000.0, "z": 1500.0}
SKILLS = os.environ.get("SKILLS", "/n17data/cdaley/scratch/zslice/skills/galaxies/skills_v07Ds_input_part*.feather")
HSC = ("g", "z")
SKY_I = 19.4  # sky brightness of Pan-STARRS i, AB mag per square arcsec; an assumption good to about 0.4 mag


# What the donor's coadd is like ---------------------------------------------------------------------------------------


class StackedPsf:
    """PSF of a coadd without a PSF model: ShapePipe's stacks of the stars nearest each of 10 x 10 cells, each pixel a quadratic in position."""

    def __init__(self, image, ivar, x, y):
        stacks, n = survey.nearest_star_psfs(image, ivar, x, y)[0], survey.PSF_CELLS
        at = (np.arange(n * n) % n + 0.5) / n, (np.arange(n * n) // n + 0.5) / n
        self.basis = np.linalg.lstsq(self.terms(*at), stacks.reshape(n * n, -1), rcond=None)[0].reshape(6, *stacks.shape[1:])

    @staticmethod
    def terms(u, v):
        return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1)

    def evaluate(self, x, y):
        p = np.tensordot(self.terms(np.float64(x / N), np.float64(y / N)), self.basis, 1)
        return p / p.sum()


class HscPsf:
    """The PSF model inside an HSC coadd, read in each process that asks."""

    def __init__(self, path):
        self.path, self.model, self._prefilt = path, None, {}

    def _ensure_model(self):
        if self.model is None:
            from shapepipe.utilities.hsc import HscCoaddPsf

            self.model = HscCoaddPsf(self.path)
        return self.model

    def evaluate(self, x, y):
        return self._ensure_model().evaluate(x, y, 51)

    def evaluate_batch(self, qx, qy, stamp_size=51):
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
            e for e in model.entries
            if e.coadd_bbox[0] <= x1 and e.coadd_bbox[1] >= x0
            and e.coadd_bbox[2] <= y1 and e.coadd_bbox[3] >= y0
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
                (qx >= entry.coadd_bbox[0]) & (qx <= entry.coadd_bbox[1])
                & (qy >= entry.coadd_bbox[2]) & (qy <= entry.coadd_bbox[3])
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

            # Build the 4x4 Chebyshev grid on this CCD's active points so AST PolyMap never extrapolates.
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


def pixel_correlation(image, sky, n=3):
    """Variance and correlation of the noise at lags up to ``n`` pixels; what is left at 4 and 5 is faint sources."""
    h, w = image.shape
    max_lag = 5
    stride = w + max_lag
    strip = 128
    num = np.zeros((max_lag + 1, 2 * max_lag + 1), dtype=np.float64)
    den = np.zeros((max_lag + 1, 2 * max_lag + 1), dtype=np.float64)
    v_buf = np.zeros((min(strip, h) + max_lag, stride), dtype=np.float32)
    s_buf = np.zeros((min(strip, h) + max_lag, stride), dtype=np.float32)
    for y0 in range(0, h, strip):
        y1 = min(y0 + strip, h)
        m = y1 - y0
        p = min(y0, max_lag)
        r0 = y0 - p
        rows = m + p
        s_slice = sky[r0:y1]
        s_buf[:rows, :w] = s_slice
        v_buf[:rows, :w] = np.where(s_slice, image[r0:y1], np.float32(0.0))
        vf = v_buf[:rows].ravel()
        sf = s_buf[:rows].ravel()
        off = p * stride
        a1 = off + m * stride
        for j in range(max_lag + 1):
            i_start = 0 if j == 0 else -max_lag
            ry_off = off + max(j - y0, 0) * stride
            for i in range(i_start, max_lag + 1):
                lag = j * stride + i
                a0 = lag if lag > ry_off else ry_off
                if a1 > a0:
                    b0 = a0 - lag
                    b1 = a1 - lag
                    num[j, i + max_lag] += float(np.dot(vf[a0:a1], vf[b0:b1]))
                    den[j, i + max_lag] += float(np.dot(sf[a0:a1], sf[b0:b1]))
    cov = {}
    for j in range(max_lag + 1):
        for i in range(0 if j == 0 else -max_lag, max_lag + 1):
            cov[j, i] = cov[-j, -i] = float(num[j, i + max_lag] / den[j, i + max_lag])
    floor = np.mean([c for (j, i), c in cov.items() if max(abs(j), abs(i)) > n])
    near = {k: c - floor for k, c in cov.items() if max(map(abs, k)) <= n}
    return near[0, 0], {k: c / near[0, 0] for k, c in near.items()}


def steepness(image):
    """Slope and curvature of an image, in counts per pixel: the variance in Pan-STARRS weights follows it, for stars and galaxies alike."""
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


def _read_donor_base(real, tile, catalogue):
    """Donor catalogue, star selection, and r-band blank-sky mask shared across all bands."""
    import h5py

    with h5py.File(catalogue) as f:
        first = np.unique(f["NUMBER"][:], return_index=True)[1]
        cat = {k: f[k][:][first] for k in ("XWIN_WORLD", "YWIN_WORLD", "MAG_AUTO", "FLUX_RADIUS", "FLAGS")}
    r, _w, header, good = survey.load_band_image(tile, "r", [real])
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
    return dict(cat=cat, x=x, y=y, stars=stars, bright=bright, sky=sky)


def _upsample_cells_bilinear(depth_cells):
    """Bilinearly upsample a ``(N // CELL, N // CELL)`` cell grid onto ``(N, N)`` in float32."""
    nc = depth_cells.shape[0]
    d32 = np.asarray(depth_cells, dtype=np.float32)
    at = np.clip((np.arange(N, dtype=np.float32) + np.float32(0.5)) / np.float32(CELL) - np.float32(0.5), 0.0, nc - 1.0)
    i0 = np.minimum(at.astype(np.intp), nc - 2)
    w1 = at - i0
    w0 = np.float32(1.0) - w1
    row_interp = w0 * d32[:, i0] + w1 * d32[:, i0 + 1]
    return w0[:, None] * row_interp[i0] + w1[:, None] * row_interp[i0 + 1]


def read_donor(real, tile, band, catalogue, *, base=None):
    """Depth, unusable pixels, noise correlation, photon noise and PSF of one real coadd."""
    if base is None:
        base = _read_donor_base(real, tile, catalogue)
    cat, x, y, stars = base["cat"], base["x"], base["y"], base["stars"]

    image, weight, own, good = survey.load_band_image(tile, band, [real])
    path, gain = survey.find_band_files(tile, band, [real])[0], own.get("GAIN")
    bad = weight <= 0
    if band in HSC:
        image, _, _ = survey.calibrate_band(image, None, good, inplace=True)
        psf = HscPsf(path)
    else:
        image, ivar, _ = survey.calibrate_band(image, weight.copy(), good, inplace=True)
        psf = StackedPsf(image, ivar, x[stars], y[stars])
        del ivar
    del good
    wing = star_wing(image, bad, x[base["bright"]], y[base["bright"]], psf)

    # The survey's variance on empty sky, in cells of 100 pixels, then every pixel's.
    sky = base["sky"] & ~bad
    variance = np.where(bad, np.float32(0.0), np.float32(1.0) / np.where(bad, np.float32(1.0), weight.astype(np.float32, copy=False)))
    del weight
    cells = np.where(sky, variance, np.float32(np.nan)).reshape(N // CELL, CELL, N // CELL, CELL).transpose(0, 2, 1, 3).reshape(N // CELL, N // CELL, -1)
    with np.errstate(all="ignore"):
        depth_cells = np.nanmedian(cells, -1)
    del cells
    depth_cells[~np.isfinite(depth_cells)] = np.nanmedian(depth_cells)
    depth = _upsample_cells_bilinear(depth_cells)

    # What a source adds to the survey's variance, by its brightness in the pixel, and the photon noise of one count.
    inv_sqrt_depth = np.float32(1.0) / np.sqrt(depth)
    level = image * inv_sqrt_depth
    del inv_sqrt_depth
    excess = variance - depth
    del variance
    steps = [5, 10, 20, 50, 100, 200, 300, 500, 1000, 5000]
    sel = ~bad & (level > steps[0]) & (level < steps[-1])
    lv_s, im_s, ex_s = level[sel], image[sel], excess[sel]
    del sel
    bins = [(lv_s > a) & (lv_s < b) for a, b in zip(steps, steps[1:])]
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
        bins_i = [(st_s > a) & (st_s < b) for a, b in zip(steps_i, steps_i[1:])]
        counts = np.array([0.0, *(np.median(st_s[k]) for k in bins_i)])
        added = np.array([0.0, *(np.median(ex_si[k]) for k in bins_i)])
        del st_s, ex_si, bins_i
    del excess, image
    np.clip(level, np.float32(-5.0), np.float32(5.0), out=level)
    scale, correlation = pixel_correlation(level, sky)
    del level, sky
    if band == "i":  # the weights hide the photon noise; the sky's own noise and brightness give it
        per_count = np.median(depth) * scale / (10 ** (-0.4 * (SKY_I - BAND_ZP["i"])) * survey.PIX_SCALE**2)
    return dict(path=str(path), psf=psf, wing=wing, depth=depth.astype("f4", copy=False), bad=bad, scale=scale, correlation=correlation, per_count=per_count, in_weight=(counts, added))


def star_wing(image, bad, x, y, psf):
    """Light around the donor's bright stars per unit of flux, against radius: ``(radius, light, number of stars)``.

    Each star's rings are medians, so neighbors and spikes stay out, less the sky at ``WING_REACH``, and are scaled to
    the light of the coadd's PSF stamp where the two are joined. The wing is the median star."""
    h, edges = int(1.3 * WING_REACH), np.append(np.geomspace(WING_JOIN[0] - 1, WING_REACH, 16), 1.3 * WING_REACH)
    dy, dx = np.mgrid[-h : h + 1, -h : h + 1]
    ring = np.digitize(np.hypot(dx, dy), edges) - 1
    core = (np.hypot(dx, dy) > WING_JOIN[0]) & (np.hypot(dx, dy) < WING_JOIN[1])
    profiles = []
    for a, b in zip(x, y):
        i, j = int(round(a)), int(round(b))
        stamp = psf.evaluate(a, b)
        if stamp is None or not (h <= i < N - h and h <= j < N - h):
            continue
        cut = np.where(bad[j - h : j + h + 1, i - h : i + h + 1], np.nan, image[j - h : j + h + 1, i - h : i + h + 1])
        with np.errstate(all="ignore"):
            rings = np.array([np.nanmedian(cut[ring == k]) for k in range(len(edges) - 1)])
            t = len(stamp) // 2
            cut = cut[h - t : h + t + 1, h - t : h + t + 1]
            on = core[h - t : h + t + 1, h - t : h + t + 1] & np.isfinite(cut)
            flux = (np.median(cut[on]) - rings[-1]) / np.median(stamp[on])
        profiles.append((rings[:-1] - rings[-1]) / flux)
    light = np.nanmedian(profiles, 0)
    return np.sqrt(edges[1:-1] * edges[:-2]), np.maximum(np.minimum.accumulate(light), 0), len(profiles)


def _correlation_power(correlation, *, workers=1):
    """Square-root power spectrum of a pixel correlation kernel on ``(N, N)``."""
    c = np.zeros((N, N), "f4")
    for k, v in correlation.items():
        c[k] = v
    return np.sqrt(np.maximum(rfft2(c, workers=workers).real, 0))


def correlated_noise(rng, correlation, *, power=None, workers=1):
    """Gaussian noise of unit variance with the given correlation between pixels."""
    if power is None:
        power = _correlation_power(correlation, workers=workers)
    out = irfft2(rfft2(rng.standard_normal((N, N), "f4"), workers=workers) * power, s=(N, N), workers=workers)
    return (out / out.std()).astype("f4")


# The objects ----------------------------------------------------------------------------------------------------------


def galaxy_magnitudes(index, bands):
    import pyarrow.feather as feather

    cols = ["index", *(f"{b}_SDSS_apparent_corr" for b in bands)]
    paths = sorted(glob.glob(SKILLS))

    def _read_part(path):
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


def star_magnitudes(r, bands, cfg):
    """Each star's colors are those of a TRILEGAL star of its r magnitude, from the field its magnitude came from."""
    import pyarrow.feather as feather

    pops = np.load(cfg["star_magnitudes"])
    field = min(pops.files, key=lambda k: abs(len(pops[k]) / 10 - cfg["star_density"]))
    t = feather.read_table(f"{K}/kit/skills/stars/trilegal_9band_{field}_10deg2_default.feather").sort_by("r")
    at = np.clip(np.searchsorted(t["r"].to_numpy(), r) + np.random.default_rng([cfg["seed"], 3]).integers(-20, 21, len(r)), 0, t.num_rows - 1)
    column = lambda b: t["Z" if b == "z" else b].to_numpy()[at]
    return {b: r + column(b) - column("r") for b in bands}


def bright_star_magnitudes(bright_npz, bands, cfg):
    """Five-band magnitudes for bright stars (`r < 17.5`), matched in `(r, bp_rp)` to the block's TRILEGAL field."""
    import pyarrow.feather as feather

    out = {b: np.asarray(bright_npz[f"star_{b}"], float) for b in bands if f"star_{b}" in bright_npz}
    missing = [b for b in bands if b not in out]
    if not missing:
        return out
    r_star = np.asarray(bright_npz["star_r"], float)
    bp_rp = np.asarray(bright_npz["bp_rp"], float) if "bp_rp" in bright_npz else np.full(len(r_star), np.nan)
    pops = np.load(cfg["star_magnitudes"])
    field = min(pops.files, key=lambda k: abs(len(pops[k]) / 10 - cfg["star_density"]))
    t = feather.read_table(f"{K}/kit/skills/stars/trilegal_9band_{field}_10deg2_default.feather", columns=["u", "g", "r", "i", "Z"])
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


def galaxies_of(truth, layers, parts, component=None, idx=slice(None)):
    """Position and shape of every galaxy in one arm: a layer moves its own slice of redshift, or all galaxies.

    ``component`` selects total catalog shape (``None``), ``"disk"`` (``DISK_G*``), or ``"bulge"`` (``BG*``).
    """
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


# Drawing --------------------------------------------------------------------------------------------------------------


PSF = None
_STACKED_CACHE: dict[tuple, tuple[np.ndarray, dict[int, object]]] = {}
_HSC_CACHE: dict[str, HscPsf] = {}


def start(psf=None):
    global PSF
    PSF = psf
    pin_worker()


def _resolve_psf(psf_spec):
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


def _step(r, lo, hi):
    w = np.clip((r - lo) / (hi - lo), 0.0, 1.0)
    return w * w * (3.0 - 2.0 * w)


def _accumulate_stamps(canvas, stamps, ix_i, iy_i, x0, y0, side, n):
    h = side // 2
    rs = (iy_i - y0 + MARGIN - h).tolist()
    cs = (ix_i - x0 + MARGIN - h).tolist()
    for q, r, c in zip(stamps, rs, cs):
        if 0 <= r and r + side <= n and 0 <= c and c + side <= n:
            canvas[r : r + side, c : c + side] += q
        else:
            r0, r1 = (0 if r < 0 else r), (n if r + side > n else r + side)
            c0, c1 = (0 if c < 0 else c), (n if c + side > n else c + side)
            if r0 < r1 and c0 < c1:
                canvas[r0:r1, c0:c1] += q[r0 - r : r1 - r, c0 - c : c1 - c]


def patch(task):
    """Light of the objects centred in one square of the tile, for every arm: ``(corner, {arm: canvas})``."""
    if len(task) == 7:
        header, x0, y0, (sx, sy, sf, sb), gal, arms, psf_spec = task
    else:
        header, x0, y0, (sx, sy, sf, sb), gal, arms = task
        psf_spec = None
    psf = _resolve_psf(psf_spec)
    n = PATCH + 2 * MARGIN
    from narcissus.images.fast_jax import _psf_kspace_numpy, render_batch_psf_basis, render_batch_psf_k

    jac = galsim.GSFitsWCS(header=header).local(galsim.PositionD(x0 + PATCH / 2, y0 + PATCH / 2)).getMatrix().astype("f4")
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
                if joined is not None and joined[i].any():  # a bright star's stamp ends where its wing begins
                    at = np.arange(side) - side // 2
                    r = np.hypot(at - dx[i][:, None, None], at[:, None] - dy[i][:, None, None])
                    stamps = stamps[: len(i)] * np.where(joined[i][:, None, None], 1 - _step(r, *WING_JOIN), 1).astype("f4")
                _accumulate_stamps(canvas, stamps, ix[i], iy[i], x0, y0, side, n)

    if is_stacked:
        basis_flux, bk_ri_map = _stacked_basis_k(psf)

        def make_renderer(x, y, own, _size, flux):
            ax = np.clip(np.where(own, x, (np.floor(x / CELL) + 0.5) * CELL), 0, N - 1)
            ay = np.clip(np.where(own, y, (np.floor(y / CELL) + 0.5) * CELL), 0, N - 1)
            terms = StackedPsf.terms(ax / N, ay / N)
            coef = (terms / (terms @ basis_flux)[:, None]).astype(np.float32)
            return flux, lambda s, side, fft, fl, dx, dy, j, sb, jb: render_batch_psf_basis(
                fl, dx, dy, coef[j], bk_ri_map[fft], sb, jb, nx=side, ny=side, fft_size=fft, lanczos=False
            )
    else:
        def make_renderer(x, y, own, size, flux):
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
            psf_k_by_s = {}
            for s, (_, fft) in enumerate(STAMPS):
                used = np.unique(ids[active_mask & (size == s)])
                if len(used):
                    remap = np.empty(len(u_stamps), dtype=np.int32)
                    remap[used] = np.arange(len(used), dtype=np.int32)
                    psf_k_by_s[s] = (_psf_kspace_numpy(u_stamps[used], fft), remap)
            return active_flux, lambda s, side, fft, fl, dx, dy, j, sb, jb: render_batch_psf_k(
                fl, dx, dy, psf_k_by_s[s][0][psf_k_by_s[s][1][ids[j]]], sb, jb, nx=side, ny=side, fft_size=fft, lanczos=False
            )

    base = np.zeros((n, n), "f4")
    if len(sx):
        s_size = np.zeros(len(sx), int)
        s_flux, s_render = make_renderer(sx, sy, np.ones(len(sx), bool), s_size, sf)
        draw_batched(base, sx, sy, s_flux, s_size, None, s_render, joined=sb > 0)
    out = {arm: base.copy() for arm in arms}
    if len(gal["flux"]):
        x0_g, y0_g, _, _ = gal[arms[0]]
        g_size = gal["size"]
        g_flux, g_render = make_renderer(x0_g, y0_g, gal["bright"], g_size, gal["flux"])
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


def draw_light(pool, cfg, k, truth, arms, layers, gal_mag, star_mag, band, single_component=False, psf_spec=None,
               bright=None, bright_mag=None, wing=None):
    """Noiseless image of tile ``k`` in every arm."""
    header = tile_header(cfg["tiles"][k])[0]
    wcs, plane = WCS(header), tangent_plane(*truth["centre"])
    pixel = lambda x, y: wcs.all_world2pix(plane.all_pix2world(np.stack([x, y], 1).astype(float) / 3600, 0), 0).T
    centre = plane.all_world2pix([cfg["tile_centres"][k]], 0)[0] * 3600
    near = lambda x, y: np.flatnonzero((np.abs(x - centre[0]) < 960) & (np.abs(y - centre[1]) < 960))
    flux = lambda m: 10 ** (-0.4 * (m - BAND_ZP[band]))
    i = near(truth["gal_X0"], truth["gal_Y0"])
    r, hlr = truth["gal_MAG"][i], truth["gal_HLR"][i]
    use_bd = ("gal_BULGE_FRAC" in truth) and not single_component
    if use_bd:
        d_hlr, b_hlr = truth["gal_DISK_HLR"][i], truth["gal_BULGE_HLR"][i]
        gal = dict(
            flux=flux(gal_mag[i]), bright=(r < 25) | (gal_mag[i] < 24.5),
            bf=band_bulge_fraction(truth["gal_BULGE_FRAC"][i], band).astype("f4"),
            d_hlr=d_hlr, b_hlr=b_hlr, d_n=truth["gal_DISK_N"][i], b_n=truth["gal_BULGE_N"][i],
            size=stamp_index(np.minimum(r, gal_mag[i]), np.maximum(d_hlr, b_hlr)),
        )
    else:
        gal = dict(flux=flux(gal_mag[i]), bright=(r < 25) | (gal_mag[i] < 24.5), hlr=hlr, n=truth["gal_N"][i],
                   size=stamp_index(r, hlr))
    for arm, (parts, _) in arms.items():
        x, y, g1, g2 = galaxies_of(truth, layers, parts, component="disk" if use_bd else None, idx=i)
        gal[arm] = np.stack([*pixel(x, y), g1, g2])
        if use_bd:
            _, _, bg1, bg2 = galaxies_of(truth, layers, parts, component="bulge", idx=i)
            gal[f"b_{arm}"] = np.stack([bg1, bg2])
    i_star = near(truth["star_X"], truth["star_Y"])
    stars = np.stack([*pixel(truth["star_X"][i_star], truth["star_Y"][i_star]), flux(star_mag[i_star]), np.zeros(len(i_star))])
    bx = by = bf = np.empty(0)
    if bright is not None:
        bx, by = wcs.all_world2pix(np.stack([bright["ra"], bright["dec"]], 1), 0).T
        i_bright = (np.abs(bx - N / 2) < N / 2 + WING_REACH) & (np.abs(by - N / 2) < N / 2 + WING_REACH)
        bx, by, bf = bx[i_bright], by[i_bright], flux(bright_mag[i_bright])
        stars = np.concatenate([stars, [bx, by, bf, np.ones(len(bx))]], 1)

    # An object belongs to one patch in every arm: that of its place in the first.
    def patch_of(x, y):
        on = (np.abs(x - N / 2) < N / 2 + REACH) & (np.abs(y - N / 2) < N / 2 + REACH)
        return np.where(on, np.clip(x // PATCH, 0, 7) + 8 * np.clip(y // PATCH, 0, 7), -1)

    names = list(arms)
    gi, si = patch_of(*gal[names[0]][:2]), patch_of(*stars[:2])
    tasks = [
        (header, b % 8 * PATCH, b // 8 * PATCH, stars[:, si == b], {q: v[..., gi == b] for q, v in gal.items()}, names)
        + (() if psf_spec is None else (psf_spec,))
        for b in range(64)
    ]
    full = {arm: np.zeros((N + 2 * MARGIN,) * 2, "f4") for arm in names}
    for x0, y0, light in pool.map(patch, tasks):
        for arm in names:
            full[arm][y0 : y0 + PATCH + 2 * MARGIN, x0 : x0 + PATCH + 2 * MARGIN] += light[arm]
    out = {arm: f[MARGIN:-MARGIN, MARGIN:-MARGIN] for arm, f in full.items()}
    for a, b, f in zip(bx, by, bf):
        columns, rows = (np.arange(max(int(v) - WING_REACH, 0), min(int(v) + WING_REACH + 2, N)) for v in (a, b))
        r = np.hypot(columns - a, rows[:, None] - b)
        light = f * np.interp(r, wing[0], wing[0] ** 3 * wing[1], right=0) / np.maximum(r, 1) ** 3 * _step(r, *WING_JOIN)
        for arm in names:
            out[arm][np.ix_(rows, columns)] += light.astype("f4")
    return header, out, (gi >= 0).sum()


def write(out, tile, band, header, image, donor, variance, saturated=None):
    """The band's files, named and laid out as the survey's."""
    out.mkdir(parents=True, exist_ok=True)
    keys = "EQUINOX RADESYS CTYPE1 CUNIT1 CRVAL1 CRPIX1 CD1_1 CD1_2 CTYPE2 CUNIT2 CRVAL2 CRPIX2 CD2_1 CD2_2".split()
    wcs = fits.Header([(k, header[k]) for k in keys])
    path = out / survey.band_filenames(tile, band)[0]
    sat = np.zeros(image.shape, bool) if saturated is None else np.asarray(saturated, bool)
    if band in HSC:
        mask = donor["bad"].astype("i4") | (np.int32(2) * sat.astype("i4"))
        planes = fits.Header([*wcs.cards, ("MP_BAD", 0), ("MP_SAT", 1)])
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(image, wcs), fits.ImageHDU(mask, planes), fits.ImageHDU(variance, wcs)]).writeto(path, overwrite=True)
    else:
        bad = donor["bad"] | sat
        fits.PrimaryHDU(image, wcs).writeto(path, overwrite=True)
        fits.PrimaryHDU(np.where(bad, 0, 1 / variance).astype("f4"), wcs).writeto(path.with_suffix(".weight.fits"), overwrite=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("block"), p.add_argument("truth"), p.add_argument("out", type=Path)
    p.add_argument("--bands", nargs="+", default=["u", "g", "i", "z"])
    p.add_argument("--arms", nargs="+", help="draw only these")
    p.add_argument("--donor", required=True, help="real tile that gives PSF and noise")
    p.add_argument("--real", required=True, help="directory of the real tiles' coadds")
    p.add_argument("--catalogue", required=True, help="the donor's final_cat from ShapePipe, for its stars")
    p.add_argument("--bright-stars", default="", metavar="STARS.npz", help="add bright stars (r = 7 to 17.5) from bright_stars.py")
    p.add_argument("--single-component", action="store_true", help="draw single-Sérsic galaxies even if truth carries bulge+disk columns")
    p.add_argument("-j", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = p.parse_args()
    cfg, truth = json.load(open(a.block)), dict(np.load(a.truth))
    bright = dict(np.load(a.bright_stars)) if a.bright_stars else None
    layers, arms = arms_of(truth, a.arms)
    missing_gal = [b for b in a.bands if f"gal_MAG_{b}" not in truth]
    gal_mag = {b: truth[f"gal_MAG_{b}"] for b in a.bands if f"gal_MAG_{b}" in truth}
    if missing_gal:
        gal_mag |= galaxy_magnitudes(truth["gal_SKILLS_INDEX"], missing_gal)
    missing_star = [b for b in a.bands if f"star_MAG_{b}" not in truth]
    star_mag = {b: truth[f"star_MAG_{b}"] for b in a.bands if f"star_MAG_{b}" in truth}
    if missing_star:
        star_mag |= star_magnitudes(truth["star_MAG"], missing_star, cfg)
    bright_mag = bright_star_magnitudes(bright, a.bands, cfg) if bright is not None else {}

    donor_base = _read_donor_base(a.real, a.donor, a.catalogue)
    donor_workers = max(1, min(len(a.bands), a.j, 4))
    with ThreadPoolExecutor(max_workers=donor_workers) as ex:
        donors = dict(
            zip(
                a.bands,
                ex.map(lambda b: read_donor(a.real, a.donor, b, a.catalogue, base=donor_base), a.bands),
            )
        )
    del donor_base

    fft_workers = max(1, min(a.j, 8))
    arm_workers = max(1, min(len(arms), a.j, 4))
    with ProcessPoolExecutor(a.j, mp_context=get_context("spawn"), initializer=start) as pool:
        for band in a.bands:
            donor = donors.pop(band)
            print(f"{band}: {Path(donor['path']).name}, sky rms {np.median(donor['depth']) ** 0.5:.3f} in the weights, {donor['scale'] ** 0.5:.3f} times that in the pixels, "
                  f"correlation with the next pixel {donor['correlation'][0, 1]:.3f}, photon noise {donor['per_count']:.4f} per count, "
                  f"wing of {donor['wing'][2]} stars [1e-8] {np.round(1e8 * donor['wing'][1], 1)}, "
                  f"variance added at {'steepness' if band == 'i' else 'counts'} {np.round(donor['in_weight'][0], 1)}: {np.round(donor['in_weight'][1], 3)}, unusable {donor['bad'].mean():.4f}", flush=True)
            psf_spec = os.fspath(donor["psf"].path) if isinstance(donor["psf"], HscPsf) else donor["psf"]
            noise_power = _correlation_power(donor["correlation"], workers=fft_workers)
            sky_scale = np.sqrt(donor["depth"] * donor["scale"]).astype(np.float32)
            for k, tile in enumerate(cfg["tiles"]):
                header, light, n = draw_light(pool, cfg, k, truth, arms, layers, gal_mag[band], star_mag[band], band,
                                              single_component=a.single_component, psf_spec=psf_spec,
                                              bright=bright, bright_mag=bright_mag.get(band), wing=donor["wing"])
                rng = np.random.default_rng([cfg["seed"], k, ord(band)])
                sky = correlated_noise(rng, donor["correlation"], power=noise_power, workers=fft_workers) * sky_scale
                photons = correlated_noise(rng, donor["correlation"], power=noise_power, workers=fft_workers)

                def _finalize_arm(arm):
                    saturated = light[arm] >= SATURATION[band]
                    img_light = np.minimum(light[arm], SATURATION[band])
                    steps = steepness(img_light) if band == "i" else img_light
                    noise = sky + photons * np.sqrt(np.maximum(img_light, 0) * donor["per_count"])
                    write(a.out / arm / "bands", tile, band, header, np.minimum(img_light + noise, SATURATION[band]).astype("f4"), donor,
                          (donor["depth"] + np.interp(steps, *donor["in_weight"])).astype("f4"), saturated=saturated)

                if arm_workers > 1:
                    with ThreadPoolExecutor(max_workers=arm_workers) as tex:
                        list(tex.map(_finalize_arm, arms))
                else:
                    for arm in arms:
                        _finalize_arm(arm)
                print(f"{band} {tile}: {n} galaxies in {len(arms)} arms", flush=True)
