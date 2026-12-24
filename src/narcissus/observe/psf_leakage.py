"""PSF leakage at catalog level: galaxy shapes that follow the PSF model and its error on every exposure.

A galaxy's shape is measured with a PSF model fitted to noisy stars, one polynomial per chip and
exposure, so each exposure leaks ``alpha p + beta (p_true - p) + eta p (T_true - T) / T`` into it, with ``p``
and ``T`` the model's ellipticity and size there. The functions follow that order:

- `fit_chips` fits the PSF model of every chip to its stars, all of them or without the held-out ones;
- `leakage_terms` averages the three terms over a galaxy's exposures as a joint shape fit weighs them;
- `leakage` multiplies them by coefficients;
- `average_exposures` gives the PSF ellipticity a catalog lists, a mean with the sky weights alone.

PSFs are rows ``(g1, g2, T)``."""

import jax.numpy as jnp
from jax.ops import segment_sum

SIZE_POWER = -0.8  # response to a PSF error against T_gal / T_psf, at high S/N
DAMPING = 1.5  # loss of that response in noise, at S/N = 10 and T_gal = T_psf
INFORMATION_POWER = -3.0  # shape information of an exposure against T_gal + T_psf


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


def response(size, snr):
    """How much of a PSF error a shape follows, against ``T_gal / T_psf`` and S/N, up to the coefficient beta:
    ``v / (1 + 1.5 (10 v / snr)**2)`` with ``v = (T_gal / T_psf)**-0.8``."""
    v = size**SIZE_POWER
    return v / (1 + DAMPING * (10 * v / snr) ** 2)


def leakage_terms(fitted, true, weight, galaxy, size, snr):
    """What a galaxy's shape can take from the PSFs of its exposures, ``(n, 2, 3)``, one column per coefficient.

    ``fitted`` and ``true`` are rows ``(g1, g2, T)`` of every object and exposure, and ``weight`` is the sky's
    inverse variance there. ``size = T_gal / T_psf`` and ``snr``, flux over its error as in the survey's catalogs,
    belong to the galaxies. The columns are the model's ellipticity, its error times `response` in that exposure, and
    the ellipticity times the relative size error. Each is averaged over exposures as a joint fit does: an exposure
    counts by its weight times the shape information it holds, ``(T_gal + T_i)**-3``, so the sharp ones count more,
    while `response` makes a galaxy follow an error more in the exposures where the PSF is large."""
    n, (p, t) = len(size), (fitted[:, :2], fitted[:, 2])
    d, weight = true - fitted, jnp.asarray(weight)
    mean = lambda x, w: segment_sum(w[:, None] * x, galaxy, n) / segment_sum(w, galaxy, n)[:, None]
    t_gal = (jnp.asarray(size) * mean(t[:, None], weight)[:, 0])[galaxy]
    follows = response(t_gal / t, jnp.asarray(snr)[galaxy])[:, None]
    columns = p, d[:, :2] * follows, p * (d[:, 2] / t)[:, None]
    return jnp.stack([mean(c, weight * (t_gal + t) ** INFORMATION_POWER) for c in columns], 2)


def leakage(terms, coefficients, shear_response=1.0):
    """What leaks into calibrated shapes, ``(n, 2)``: `leakage_terms` times ``coefficients``.

    ``coefficients``, (alpha, beta, eta), is ``(3,)`` or ``(n, 3)`` and describes shapes before calibration;
    ``shear_response`` is the mean response the shapes are divided by."""
    return jnp.einsum("nck,nk->nc", terms, jnp.broadcast_to(jnp.asarray(coefficients), (len(terms), 3))) / shear_response
