"""PSF leakage at catalog level: galaxy shapes that follow the PSF model and its error on every exposure.

A galaxy's shape is measured with a PSF model fitted to noisy stars, one polynomial per chip and
exposure, so it carries ``alpha p + beta (p_true - p) + eta p (T_true - T) / T``, with ``p`` and ``T`` the
model's ellipticity and size averaged over the galaxy's exposures. The three functions follow that order:

- `fit_chips` fits the PSF model of every chip to its stars, all of them or without the held-out ones;
- `average_exposures` averages the PSFs of a galaxy's exposures;
- `leakage` adds up the three terms, with `coefficients` that depend on the galaxy's size and S/N.

PSFs are rows ``(g1, g2, T)``."""

import jax.numpy as jnp
from jax.ops import segment_sum


def _terms(xy, degree):
    """Polynomial terms of total degree up to ``degree``; ``xy`` runs from -1 to 1 across the chip."""
    x, y = jnp.asarray(xy).T
    return jnp.stack([x**i * y**j for i in range(degree + 1) for j in range(degree + 1 - i)], 1)


def fit_chips(star_xy, star_chip, star_psf, star_weight, xy, chip, n_chips, degree=2):
    """PSF model at ``(xy, chip)`` from a weighted polynomial fit to the stars of each chip.

    ``star_psf`` is ``(n_star, k)``, one column per measured quantity; the result is ``(n, k)``. Give the
    held-out stars weight zero to keep them out of the fit. A chip needs at least as many stars as the
    polynomial has terms (six at degree 2)."""
    a, w = _terms(star_xy, degree), jnp.asarray(star_weight)[:, None]
    normal = segment_sum((w * a)[:, :, None] * a[:, None, :], star_chip, n_chips)
    moment = segment_sum((w * a)[:, :, None] * jnp.asarray(star_psf)[:, None, :], star_chip, n_chips)
    return jnp.einsum("ni,nik->nk", _terms(xy, degree), jnp.linalg.solve(normal, moment)[chip])


def average_exposures(psf, weight, galaxy, n_galaxies):
    """Mean PSF of each galaxy over its exposures; row ``i`` of ``psf`` belongs to ``galaxy[i]``.

    ShapePipe's weight is the inverse variance of the sky at the exposure's flux scale."""
    weight = jnp.asarray(weight)
    return segment_sum(weight[:, None] * psf, galaxy, n_galaxies) / segment_sum(weight, galaxy, n_galaxies)[:, None]


def leakage(fitted, true, alpha, beta, eta):
    """What leaks into calibrated shapes, ``(n, 2)``, from the fitted and the true PSF averaged over exposures.

    The coefficients are scalars or one number per galaxy."""
    p, d = fitted[:, :2], true - fitted
    column = lambda c: jnp.broadcast_to(jnp.asarray(c), len(p))[:, None]
    return column(alpha) * p + column(beta) * d[:, :2] + column(eta) * p * (d[:, 2] / fitted[:, 2])[:, None]
