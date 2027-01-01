"""Real Milky Way cirrus in simulated images: maps of the filaments that UNIONS's sky-preserving `r` images show, drawn on any chip or coadd.

A cirrus map is a FITS file with one image per band (``EXTNAME`` is the band) of surface brightness [nJy/arcsec^2] on one tangent
plane. All exposures and bands of a block sample the same map, so the filaments stay fixed on the sky.

- `read_cirrus`: one band of a map, and its plane.
- `sample_real_cirrus_wcs`: that light [ADU/pixel] on the pixels of a chip or a coadd.
- `inject_cirrus`: an image with the light added.
- `filament_ebv`: the reddening of a dust map, with the filaments that the map is too coarse to show.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from scipy.ndimage import gaussian_filter, map_coordinates

__all__ = ["filament_ebv", "inject_cirrus", "read_cirrus", "sample_real_cirrus_wcs"]

ZP_NJY = 31.4  # AB magnitude of 1 nJy
DUST_MAP_FWHM = 6.1  # arcmin, of the SFD98 map


def read_cirrus(path: str | Path, band: str = "r") -> tuple[np.ndarray, WCS]:
    """Light of ``band`` [nJy/arcsec^2], mapped from disk, and the plane of its pixels."""
    with fits.open(path, memmap=True) as hdul:
        hdu = hdul[band]
        return hdu.data, WCS(hdu.header)


def _at(cirrus: tuple[np.ndarray, WCS], ra: np.ndarray, dec: np.ndarray, centre: Sequence[float] | None) -> np.ndarray:
    """``(row, column)`` on the map; ``centre`` is where the map's own center comes to lie on the sky."""
    plane = cirrus[1]
    if centre is not None:
        plane = plane.deepcopy()
        plane.wcs.crval = centre
    return plane.all_world2pix(np.column_stack([ra, dec]), 0)[:, ::-1].T


def sample_real_cirrus_wcs(
    cirrus: tuple[np.ndarray, WCS],
    shape: tuple[int, int],
    wcs: WCS,
    zp: float,
    *,
    amplitude: float = 1.0,
    centre: Sequence[float] | None = None,
    pixel_scale: float = 0.1857,
) -> np.ndarray:
    """Light of a cirrus map [ADU/pixel] on the ``shape`` pixels of ``wcs``, zero beyond the map.

    ``cirrus`` comes from `read_cirrus`; ``zp`` is the image's zero point. ``centre`` (ra, dec) moves the map's center there, north
    up, for a block that lies elsewhere than its donor.
    """
    stride = 64
    rows, columns = (np.arange(0, n + stride, stride, dtype=float) for n in shape)
    x, y = np.meshgrid(columns, rows)
    at = _at(cirrus, *wcs.all_pix2world(np.column_stack([x.ravel(), y.ravel()]), 0).T, centre).reshape(2, *x.shape)
    low = np.maximum(np.floor(at.min((1, 2))).astype(int) - 2, 0)
    high = np.maximum(np.ceil(at.max((1, 2))).astype(int) + 3, low)
    light = np.asarray(cirrus[0][low[0] : high[0], low[1] : high[1]], dtype=np.float32)
    if not light.size:
        return np.zeros(shape, np.float32)
    fine = np.meshgrid(*(np.arange(n, dtype=np.float32) / stride for n in shape), indexing="ij")
    on_map = [map_coordinates(c - o, fine, order=1, output=np.float32) for c, o in zip(at, low)]
    to_adu = amplitude * pixel_scale**2 * 10 ** (-0.4 * (ZP_NJY - zp))
    return np.float32(to_adu) * map_coordinates(light, on_map, order=1, output=np.float32)


def inject_cirrus(image: np.ndarray, cirrus: tuple[np.ndarray, WCS], wcs: WCS, zp: float, **options) -> np.ndarray:
    """``image`` [ADU/pixel] with the cirrus added; ``options`` are those of `sample_real_cirrus_wcs`."""
    return image + sample_real_cirrus_wcs(cirrus, image.shape, wcs, zp, **options)


def filament_ebv(
    cirrus: tuple[np.ndarray, WCS],
    ra: np.ndarray,
    dec: np.ndarray,
    ebv: np.ndarray,
    light_per_ebv: float,
    *,
    centre: Sequence[float] | None = None,
) -> np.ndarray:
    """``E(B-V)`` at ``(ra, dec)`` with filaments: the dust map's ``ebv`` plus what the cirrus has beyond that map's resolution.

    ``light_per_ebv`` is the `r` light [nJy/arcsec^2] of one magnitude of reddening. Smoothed with the dust map's beam, the result is
    the dust map again.
    """
    light, plane = np.asarray(cirrus[0], dtype=np.float32), cirrus[1]
    sigma = DUST_MAP_FWHM / 2.3548 / 60 / proj_plane_pixel_scales(plane)[1]
    step = 8  # the beam is smooth on this many pixels
    n, m = (k // step * step for k in light.shape)
    coarse = gaussian_filter(light[:n, :m].reshape(n // step, step, m // step, step).mean((1, 3)), sigma / step, mode="nearest")
    at = _at(cirrus, ra, dec, centre)
    beam = map_coordinates(coarse, (at + 0.5) / step - 0.5, order=1, mode="nearest")
    return np.maximum(ebv + (map_coordinates(light, at, order=1, mode="nearest") - beam) / light_per_ebv, 0.0)
