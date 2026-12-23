"""Moments of real stars against a fitted PSF model, CCD by CCD.

For each star on a CCD, adaptive moments (GalSim HSM) of the star's pixels and of the PSF model
evaluated at the star's position give the model's error there: ``de1, de2`` (shear-like ellipticity,
star minus model) and ``dT/T`` with ``T = 2 sigma^2``, all in the CCD's pixel frame.
These residuals are what a ``psf_true`` must add to the model for a simulation's stars to look like
the real ones (``ResidualPsfExField``).
"""

from __future__ import annotations

import galsim
import numpy as np
from astropy.wcs import WCS

from narcissus.survey.surveys.unions_conditions import PsfExField

STAMP = 33


def _hsm(img: np.ndarray, badpix: np.ndarray | None = None):
    im = galsim.Image(np.ascontiguousarray(img, dtype=np.float64), scale=1.0)
    bp = None if badpix is None else galsim.Image(badpix.astype(np.int32), scale=1.0)
    r = galsim.hsm.FindAdaptiveMom(im, badpix=bp, strict=False)
    if r.moments_status != 0:
        return None
    return r.observed_shape.g1, r.observed_shape.g2, 2.0 * r.moments_sigma**2, r.moments_centroid.x, r.moments_centroid.y


def measure_ccd(
    sci: np.ndarray,
    flag: np.ndarray | None,
    wcs: WCS,
    ra: np.ndarray,
    dec: np.ndarray,
    model_stamps,
    *,
    noise_rms: float,
    saturation: float = 30000.0,
    stamp: int = STAMP,
) -> dict[str, np.ndarray]:
    """Residual moments of the stars at ``(ra, dec)`` on one trimmed CCD image.

    ``sci`` is sky-subtracted; ``flag`` is nonzero on bad pixels; ``model_stamps(x1, y1)`` returns the
    PSF model's unit-sum stamps at 1-based pixel positions. Stars with a saturated or flagged pixel
    within the stamp, or whose HSM fit fails, are dropped. Returns per-star arrays including the
    1-based pixel position, the star's S/N inside the stamp and its index in the input."""
    ny, nx = sci.shape
    x0, y0 = wcs.all_world2pix(ra, dec, 0)
    h = stamp // 2
    ix, iy = np.rint(x0).astype(int), np.rint(y0).astype(int)
    ok = (ix >= h) & (ix < nx - h) & (iy >= h) & (iy < ny - h)
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return {}
    models = model_stamps(x0[idx] + 1.0, y0[idx] + 1.0)
    rows = []
    for k, i in enumerate(idx):
        cut = sci[iy[i] - h : iy[i] + h + 1, ix[i] - h : ix[i] + h + 1]
        bad = None if flag is None else flag[iy[i] - h : iy[i] + h + 1, ix[i] - h : ix[i] + h + 1] != 0
        if cut.max() >= saturation or (bad is not None and bad[h - 3 : h + 4, h - 3 : h + 4].any()):
            continue
        s = _hsm(cut, bad)
        m = _hsm(models[k])
        if s is None or m is None:
            continue
        flux = cut.sum()
        rows.append((i, x0[i] + 1.0, y0[i] + 1.0, s[0], s[1], s[2], m[0], m[1], m[2],
                     flux / (noise_rms * stamp), cut.max()))
    if not rows:
        return {}
    a = np.array(rows)
    return dict(
        index=a[:, 0].astype(np.int64), x=a[:, 1], y=a[:, 2],
        g1_star=a[:, 3], g2_star=a[:, 4], T_star=a[:, 5], g1_model=a[:, 6], g2_model=a[:, 7], T_model=a[:, 8],
        snr=a[:, 9], peak=a[:, 10],
    )


GRID_NX, GRID_NY = 9, 19  # residual grid nodes per CCD (256-px spacing over 2048 x 4612)


def ccd_grid(nx: int = 2048, ny: int = 4612):
    """1-based pixel coordinates of the residual grid nodes of one CCD: ``(xg, yg)`` 1-D arrays."""
    return np.linspace(1.0, nx, GRID_NX), np.linspace(1.0, ny, GRID_NY)


def interp_grid(grid: np.ndarray, x1: np.ndarray, y1: np.ndarray, nx: int = 2048, ny: int = 4612) -> np.ndarray:
    """Bilinear interpolation of a residual grid ``(3, any ny, any nx)`` whose outer nodes are the
    chip's corner pixels, at 1-based pixels: ``(N, 3)``."""
    from scipy.ndimage import map_coordinates

    gx = (np.asarray(x1, float) - 1.0) / (nx - 1.0) * (np.shape(grid)[2] - 1)
    gy = (np.asarray(y1, float) - 1.0) / (ny - 1.0) * (np.shape(grid)[1] - 1)
    return np.stack([map_coordinates(g, [gy, gx], order=1, mode="nearest") for g in grid], axis=1)


def static_residual_grids(
    x1: np.ndarray, y1: np.ndarray, ccd: np.ndarray, resid: np.ndarray, *, sigma_px: float = 300.0
) -> dict:
    """The part of the model error that repeats from exposure to exposure: per CCD, the
    Gaussian-kernel (``sigma_px``) weighted mean of the stars' residuals ``(N, 3)`` at the grid
    nodes, from the stars of many exposures at 1-based pixels ``(x1, y1)``. Subtract each exposure's
    mean from ``resid`` first. Returns ``{ccd_id: (3, GRID_NY, GRID_NX)}``."""
    xg, yg = ccd_grid()
    X, Y = np.meshgrid(xg, yg)
    out = {}
    for c in np.unique(ccd):
        m = ccd == c
        w = np.exp(-0.5 * ((X.ravel()[:, None] - x1[m]) ** 2 + (Y.ravel()[:, None] - y1[m]) ** 2) / sigma_px**2)
        out[int(c)] = ((w @ resid[m]) / w.sum(axis=1)[:, None]).T.reshape(3, GRID_NY, GRID_NX)
    return out


def gp8_residual_grids(
    uv: np.ndarray,
    ccd: np.ndarray,
    resid: np.ndarray,
    snr: np.ndarray,
    node_uv: dict,
    *,
    ccd_centers: np.ndarray,
    n_hyper: int = 600,
    seed: int = 0,
    gain: float = 1.0,
    min_length: float = 2.0,
) -> tuple[dict, dict]:
    """Smooth one exposure's star residuals into per-CCD grids with the ``gp8`` kernel.

    ``uv`` are the stars' focal-plane positions [arcmin], ``ccd`` their CCD numbers, ``resid`` their
    ``(N, 3)`` residuals ``(de1, de2, dT/T)`` and ``snr`` their S/N. Hyperparameters (Matérn-5/6
    field with correlation length at least ``min_length`` arcmin, per-CCD constant and gradient,
    S/N-scaled noise) are fitted separately for the ellipticity pair and the size on ``n_hyper``
    random stars; the GP posterior mean from all stars, plus the
    exposure mean, is then evaluated at ``node_uv[ccd_id]`` (``(GRID_NY * GRID_NX, 2)`` arcmin, row
    major over ``ccd_grid``). Returns ``({ccd_id: (3, GRID_NY, GRID_NX)}, {"e": params, "t": params})``,
    the grids multiplied by ``gain`` (the inverse of the fraction of a moment change
    ``apply_moment_residual`` recovers)."""
    from scipy.linalg import cho_factor, cho_solve

    from narcissus.images.psf.atmosphere_gp import fit_gp8_hyperparams, gp8_kernel

    resid = np.asarray(resid, float)
    mean = resid.mean(axis=0)
    y = resid - mean
    q = 1.0 / np.maximum(np.asarray(snr, float), 1.0) ** 2
    q = q / np.median(q)
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(y), min(n_hyper, len(y)), replace=False)
    cids = sorted(node_uv)
    nodes = np.concatenate([node_uv[c] for c in cids])
    node_ccd = np.repeat(cids, [len(node_uv[c]) for c in cids])
    pred = np.zeros((len(nodes), 3))
    params = {}
    for field, cols in (("e", [0, 1]), ("t", [2])):
        yy = y[:, cols] if field == "e" else y[:, 2]
        p = fit_gp8_hyperparams(uv[sub], ccd[sub], yy[sub], snr[sub], ccd_centers=ccd_centers, field=field,
                                min_length=min_length)
        params[field] = p
        k = gp8_kernel(uv, ccd, uv, ccd, p, ccd_centers=ccd_centers, field=field)
        k[np.diag_indices_from(k)] += np.tile(p.s_noise0 + p.s_noise_snr * q, len(cols)) + 1e-12
        alpha = cho_solve(cho_factor(k, lower=True, check_finite=False), y[:, cols].T.ravel(), check_finite=False)
        kq = gp8_kernel(nodes, node_ccd, uv, ccd, p, ccd_centers=ccd_centers, field=field)
        pred[:, cols] = (kq @ alpha).reshape(len(cols), len(nodes)).T
    pred = (pred + mean) * gain
    out, i = {}, 0
    for c in cids:
        n = len(node_uv[c])
        out[c] = pred[i : i + n].T.reshape(3, GRID_NY, GRID_NX)
        i += n
    return out, params


def apply_moment_residual(stamp: np.ndarray, de1: float, de2: float, dt_over_t: float) -> np.ndarray:
    """A unit-sum PSF stamp sheared by ``(de1, de2)`` and dilated so its size ``T`` grows by
    ``dt_over_t``, redrawn on the same grid (the stamp already includes the pixel)."""
    im = galsim.InterpolatedImage(galsim.Image(np.ascontiguousarray(stamp, np.float64), scale=1.0),
                                  normalization="flux", x_interpolant=galsim.Lanczos(5))
    obj = im.shear(g1=float(de1), g2=float(de2)).dilate(float(np.sqrt(max(1.0 + dt_over_t, 0.1))))
    out = obj.drawImage(nx=stamp.shape[1], ny=stamp.shape[0], scale=1.0, method="no_pixel").array
    return out / out.sum()


class ResidualPsfExField(PsfExField):
    """A ``psf_true`` that is the survey's PSFEx model corrected by the error of that model measured on
    real stars: at each position the PSFEx stamp is sheared by ``(de1, de2)`` and dilated by ``dT/T``,
    interpolated from per-CCD grids (``grids[(exp_id, ccd_id)]``, shape ``(3, GRID_NY, GRID_NX)``;
    missing CCDs get no correction). Behaves as the wrapped ``PsfExField`` otherwise, so
    ``images.inject`` streams it the same way."""

    def __init__(self, base: PsfExField, grids: dict):
        self.__dict__.update(base.__dict__)
        self.grids = grids

    def eval_at_pixels(self, x_1based, y_1based, *, exp_id: int, ccd_id: int) -> np.ndarray:
        stamps = super().eval_at_pixels(x_1based, y_1based, exp_id=exp_id, ccd_id=ccd_id)
        g = self.grids.get((int(exp_id), int(ccd_id)))
        if g is None or len(stamps) == 0:
            return stamps
        r = interp_grid(g, x_1based, y_1based)
        return np.stack([apply_moment_residual(s, *ri) for s, ri in zip(stamps, r)])
