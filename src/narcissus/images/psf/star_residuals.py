"""A PSF model's error on a grid over each chip: its nodes, the pattern common to all exposures, and a
PSF field that carries it.

The error of a fitted model is star minus model in ellipticity and size, ``(de1, de2, dT/T)`` with
``T = 2 sigma^2`` from adaptive moments, in the chip's pixel frame.
`residual_draw` draws such grids; ``ResidualPsfExField`` adds them to a PSFEx model, so that a
simulation's stars differ from the model the way real ones do.
ShapePipe measures the residuals of real stars (``psfex_interp`` in validation mode).
"""

from __future__ import annotations

import galsim
import numpy as np

from narcissus.survey.surveys.unions_conditions import PsfExField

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
