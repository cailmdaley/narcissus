"""A PSF model's error on a grid over each chip: its nodes, and the pattern common to all exposures.

The error of a fitted model is star minus model in ellipticity and size, ``(de1, de2, dT/T)`` with
``T = 2 sigma^2`` from adaptive moments, in the chip's pixel frame.
`residual_draw` draws such grids, so that a simulation's stars differ from the model the way real ones do.
ShapePipe measures the residuals of real stars (``psfex_interp`` in validation mode).
"""

from __future__ import annotations

import numpy as np


def ccd_grid(nx: int | None = None, ny: int | None = None):
    """1-based pixel coordinates of the residual grid nodes of one CCD: ``(xg, yg)`` 1-D arrays."""
    from shapepipe.modules.psfex_reg_package import psfex_reg, star_field

    if nx is None and ny is None:
        return (
            psfex_reg.XC + psfex_reg.LX * np.linspace(-1.0, 1.0, star_field.GRID_NX),
            psfex_reg.YC + psfex_reg.LY * np.linspace(-1.0, 1.0, star_field.GRID_NY),
        )
    nx = int(psfex_reg.CCD_NX) if nx is None else nx
    ny = int(psfex_reg.CCD_NY) if ny is None else ny
    return np.linspace(1.0, nx, star_field.GRID_NX), np.linspace(1.0, ny, star_field.GRID_NY)


def interp_grid(
    grid: np.ndarray,
    x1: np.ndarray,
    y1: np.ndarray,
    nx: int | None = None,
    ny: int | None = None,
) -> np.ndarray:
    """Bilinear interpolation of a residual grid ``(3, ny_g, nx_g)`` at 1-based pixels: ``(N, 3)``."""
    from shapepipe.modules.psfex_reg_package import psfex_reg, star_field

    if (nx is None or nx == int(psfex_reg.CCD_NX)) and (ny is None or ny == int(psfex_reg.CCD_NY)):
        pos = np.column_stack([np.atleast_1d(x1), np.atleast_1d(y1)])
        return star_field.on_ccd_grid(grid, pos)
    from scipy.ndimage import map_coordinates

    nx = int(psfex_reg.CCD_NX) if nx is None else nx
    ny = int(psfex_reg.CCD_NY) if ny is None else ny
    gx = (np.asarray(x1, float) - 1.0) / (nx - 1.0) * (np.shape(grid)[2] - 1)
    gy = (np.asarray(y1, float) - 1.0) / (ny - 1.0) * (np.shape(grid)[1] - 1)
    return np.stack([map_coordinates(g, [gy, gx], order=1, mode="nearest") for g in grid], axis=1)


def static_residual_grids(
    x1: np.ndarray, y1: np.ndarray, ccd: np.ndarray, resid: np.ndarray, *, sigma_px: float = 300.0
) -> dict:
    """The part of the model error that repeats from exposure to exposure: per CCD, the
    Gaussian-kernel (``sigma_px``) weighted mean of the stars' residuals ``(N, 3)`` at the grid
    nodes, from the stars of many exposures at 1-based pixels ``(x1, y1)``. Subtract each exposure's
    mean from ``resid`` first. Returns ``{ccd_id: (3, star_field.GRID_NY, star_field.GRID_NX)}``."""
    from shapepipe.modules.psfex_reg_package import star_field

    xg, yg = ccd_grid()
    X, Y = np.meshgrid(xg, yg)
    out = {}
    for c in np.unique(ccd):
        m = ccd == c
        w = np.exp(-0.5 * ((X.ravel()[:, None] - x1[m]) ** 2 + (Y.ravel()[:, None] - y1[m]) ** 2) / sigma_px**2)
        out[int(c)] = ((w @ resid[m]) / w.sum(axis=1)[:, None]).T.reshape(3, star_field.GRID_NY, star_field.GRID_NX)
    return out
