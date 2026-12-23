"""Focal-plane geometry: chip pixels to focal-plane positions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["FocalPlaneLayout"]


@dataclass(frozen=True)
class FocalPlaneLayout:
    """Per-CCD affine mapping from chip pixels `(x, y)` to focal-plane `(u, v)` [arcmin].

    Parameters
    ----------
    coef : np.ndarray
        Affine coefficients of shape `(n_ccd, 2, 3)` mapping `[1, x/1000, y/1000]` to
        `(u, v)` in arcminutes.
    ccd_shape_px : tuple[int, int]
        Nominal `(nx, ny)` chip size in pixels (default `(2048, 4612)` for MegaCam).
    """

    coef: np.ndarray
    ccd_shape_px: tuple[int, int] = (2048, 4612)

    def __post_init__(self) -> None:
        arr = np.asarray(self.coef, dtype=np.float64)
        if arr.ndim != 3 or arr.shape[1:] != (2, 3):
            raise ValueError(f"coef must have shape (n_ccd, 2, 3), got {arr.shape}")
        object.__setattr__(self, "coef", arr)

    @property
    def n_ccd(self) -> int:
        return int(self.coef.shape[0])

    @property
    def ccd_centers_arcmin(self) -> np.ndarray:
        """Chip center coordinates `(n_ccd, 2)` in focal-plane arcminutes."""
        nx, ny = self.ccd_shape_px
        probe = np.array([1.0, 0.5 * nx / 1000.0, 0.5 * ny / 1000.0], dtype=np.float64)
        return np.einsum("cij,j->ci", self.coef, probe)

    def pixel_to_uv(self, ccd: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Map chip pixel coordinates `(x, y)` to focal-plane `(u, v)` [arcmin], shape `(N, 2)`."""
        cc = np.asarray(ccd, dtype=np.int64)
        xf = np.asarray(x, dtype=np.float64)
        yf = np.asarray(y, dtype=np.float64)
        basis = np.stack([np.ones_like(xf), xf / 1000.0, yf / 1000.0], axis=1)
        u = np.sum(basis * self.coef[cc, 0], axis=1)
        v = np.sum(basis * self.coef[cc, 1], axis=1)
        return np.stack([u, v], axis=1)
