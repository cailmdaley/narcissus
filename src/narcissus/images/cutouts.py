"""Galaxies given as images from a sharper telescope, for the chip drawer.

A cutout's transform divided by that of its own PSF is the galaxy as it was before the telescope. It is evaluated
at the wavevectors of the chip's pixels, sheared and turned exactly, and multiplied by the PSF of the
chip like a Sersic profile's. A ground-based PSF holds no power where the division would amplify noise:
at the highest frequency of MegaCam's pixels Euclid's VIS PSF still passes about a third of the light.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

__all__ = ["cutout_kspace"]


def _transform(image: jax.Array, ku: jax.Array, kv: jax.Array, scale: jax.Array | float) -> jax.Array:
    """Fourier sum of one image about its middle pixel, at sky wavevectors ``ku, kv`` [radians per arcsec]."""
    ny, nx = image.shape
    x, y = (jnp.arange(nx) - nx // 2) * scale, (jnp.arange(ny) - ny // 2) * scale
    row = jnp.exp(-1j * ku.ravel()[:, None] * x)
    column = jnp.exp(-1j * kv.ravel()[:, None] * y)
    return jnp.einsum("ky,kx,yx->k", column, row, image.astype(row.dtype)).reshape(ku.shape)


def cutout_kspace(images: jax.Array, psfs: jax.Array, matrix: jax.Array, ku: jax.Array, kv: jax.Array, scale: jax.Array | float) -> jax.Array:
    """Transforms ``(N, ...)`` of galaxies seen as ``images``, with the PSFs ``psfs`` taken out.

    ``images`` ``(N, S, S)`` and ``psfs`` ``(N, P, P)``, S and P odd, are centered on their middle pixels, with
    pixels of ``scale`` arcsec along the sky axes ``u`` (West) and ``v`` (North). ``matrix`` ``(N, 2, 2)`` maps the sky
    before to the sky after, about the center: a shear, a turn, or both, at fixed flux. ``ku, kv`` ``(N, ...)`` are
    sky wavevectors. The image is taken to hold no detail beyond its own pixels' highest frequency."""

    def one(image, psf, a, u, v):
        u, v = a[0, 0] * u + a[1, 0] * v, a[0, 1] * u + a[1, 1] * v
        inside = jnp.maximum(abs(u), abs(v)) < jnp.pi / scale
        return jnp.where(inside, _transform(image, u, v, scale) / _transform(psf / psf.sum(), u, v, scale), 0)

    return jax.lax.map(lambda galaxy: one(*galaxy), (images, psfs, matrix, ku, kv))
