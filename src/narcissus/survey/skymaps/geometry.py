"""Footprint geometry: polygons, bright-star masks and uniform randoms on HEALPix.

Masks are sparse sets of NEST HEALPix pixels (sorted index arrays), the form
`Coverage.pixels` already takes, so a footprint at `nside = 16384` costs memory
in proportion to its area, not the sphere's. `to_healsparse` in
`narcissus.survey.skymaps.coverage` writes any of them as a HealSparse map.

- `tangent_plane_to_sky`: the inverse gnomonic projection, the geometry of a
  tile or a focal plane.
- `tile_corners`: corners of square tiles (survey tiles, coadd footprints)
  to rasterise with `ccd_coverage`.
- `bright_star_mask`: pixels within a magnitude-dependent radius of stars.
- `in_pixels`: whether positions fall in a pixel set.
- `uniform_randoms`: Poisson random points uniform in solid angle within a
  pixel set, optionally weighted by each pixel's covered fraction.
"""

from __future__ import annotations

import hpgeom as hpg
import jax
import jax.numpy as jnp
import numpy as np


def _rng_from_key(key: jax.Array) -> np.random.Generator:
    """Derive a deterministic NumPy Generator from an explicit JAX PRNG key."""
    seed_words = np.asarray(jax.random.bits(key, shape=(4,), dtype=jnp.uint32), dtype=np.uint32)
    return np.random.default_rng(np.random.SeedSequence(seed_words))

__all__ = [
    "tangent_plane_to_sky",
    "tile_corners",
    "bright_star_mask",
    "in_pixels",
    "uniform_randoms",
]


def tangent_plane_to_sky(
    xi: np.ndarray,
    eta: np.ndarray,
    ra0: np.ndarray | float,
    dec0: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse gnomonic (TAN) projection from a tangent plane to the sky.

    Parameters
    ----------
    xi, eta
        Standard coordinates in degrees, `xi` towards increasing RA and `eta`
        towards the north celestial pole at the tangent point; broadcastable
        with `ra0`, `dec0`.
    ra0, dec0
        Tangent point in degrees.

    Returns
    -------
    ra, dec
        Degrees, `ra` in `[0, 360)`.
    """
    x = np.radians(xi)
    y = np.radians(eta)
    a0 = np.radians(ra0)
    d0 = np.radians(dec0)
    denom = np.cos(d0) - y * np.sin(d0)
    ra = np.degrees(a0 + np.arctan2(x, denom)) % 360.0
    dec = np.degrees(np.arctan2(np.sin(d0) + y * np.cos(d0), np.hypot(x, denom)))
    return ra, dec


def tile_corners(
    ra: np.ndarray,
    dec: np.ndarray,
    *,
    size: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Corners of square tiles of side `size` (degrees) on their own tangent planes.

    Parameters
    ----------
    ra, dec
        Tile centres in degrees, shape `(N,)`.
    size
        Tile side in degrees, measured on the tangent plane.

    Returns
    -------
    ra, dec
        Corners in degrees, shape `(N, 4)`, ready for `ccd_coverage`.
    """
    h = 0.5 * size
    xi = np.array([-h, h, h, -h])
    eta = np.array([-h, -h, h, h])
    return tangent_plane_to_sky(
        xi[None, :], eta[None, :], np.asarray(ra)[:, None], np.asarray(dec)[:, None]
    )


def bright_star_mask(
    ra: np.ndarray,
    dec: np.ndarray,
    radius: np.ndarray | float,
    *,
    nside: int,
) -> np.ndarray:
    """NEST pixels whose centres lie within `radius` of any star.

    Parameters
    ----------
    ra, dec
        Star positions in degrees, shape `(N,)`.
    radius
        Mask radius in degrees, scalar or shape `(N,)`; for example a
        magnitude-dependent radius such as the Legacy Surveys
        `1630 arcsec * 1.396^(-G)`.
    nside
        Mask resolution.

    Returns
    -------
    np.ndarray
        Sorted unique NEST pixels, shape `(P,)`.
    """
    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    radius = np.broadcast_to(np.asarray(radius, dtype=np.float64), ra.shape)
    ranges = [
        hpg.query_circle(nside, a, d, r, nest=True, return_pixel_ranges=True)
        for a, d, r in zip(ra, dec, radius)
    ]
    if not ranges:
        return np.empty(0, dtype=np.int64)
    return hpg.pixel_ranges_to_pixels(hpg.pixel_ranges_union(ranges))


def in_pixels(
    ra: np.ndarray,
    dec: np.ndarray,
    pixels: np.ndarray,
    *,
    nside: int,
) -> np.ndarray:
    """Whether each position falls in the sorted NEST pixel set `pixels`, shape `(N,)`."""
    pix = hpg.angle_to_pixel(nside, np.asarray(ra), np.asarray(dec), nest=True)
    pos = np.searchsorted(pixels, pix)
    hit = pos < pixels.size
    hit[hit] = pixels[pos[hit]] == pix[hit]
    return hit


def uniform_randoms(
    pixels: np.ndarray,
    *,
    nside: int,
    density: float,
    key: jax.Array,
    weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Random points uniform in solid angle within a set of HEALPix pixels.

    The number of points in pixel `p` is Poisson with mean
    `density * area * weight_p`, and each point is the centre of a uniformly
    drawn one of the pixel's equal-area sub-pixels at nside `2**29` (0.4
    milliarcsecond), so the points are a Poisson process of the given density
    on the masked sphere to that resolution.

    Parameters
    ----------
    pixels
        NEST pixels of the footprint, shape `(P,)`.
    nside
        Resolution of `pixels`.
    density
        Points per square degree.
    key
        JAX PRNG key.
    weight
        Per-pixel weight in `[0, 1]` (e.g. `Coverage.fracarea`), shape `(P,)`.

    Returns
    -------
    ra, dec
        Degrees, shape `(N,)`, grouped by pixel.
    """
    rng = _rng_from_key(key)
    mean = density * hpg.nside_to_pixel_area(nside, degrees=True)
    lam = np.full(pixels.size, mean) if weight is None else mean * np.asarray(weight)
    counts = rng.poisson(lam)
    shift = 2 * (29 - (int(nside).bit_length() - 1))
    parent = np.repeat(np.asarray(pixels, dtype=np.int64), counts)
    fine = (parent << shift) + rng.integers(0, 1 << shift, size=parent.size, dtype=np.int64)
    return hpg.pixel_to_angle(2**29, fine, nest=True)
