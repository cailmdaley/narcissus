"""Catalog-level PSF leakage: chip fits against least squares, and why a star held out from only one fit hides the error."""

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from narcissus.galaxies.catalog import inject_systematics
from narcissus.observe.psf_leakage import average_exposures, fit_chips, leakage

RNG = np.random.default_rng(3)


def test_each_chip_gets_its_own_least_squares_fit():
    xy, chip, y, w = RNG.uniform(-1, 1, (90, 2)), np.repeat([0, 1, 2], 30), RNG.normal(size=(90, 3)), RNG.uniform(0.1, 2, 90)
    at, on = RNG.uniform(-1, 1, (12, 2)), np.repeat([2, 0, 1], 4)
    got = np.asarray(fit_chips(xy, chip, y, w, at, on, 3))
    terms = lambda p: np.stack([np.ones(len(p)), p[:, 0], p[:, 1], p[:, 0] ** 2, p[:, 0] * p[:, 1], p[:, 1] ** 2], 1)
    for c in range(3):
        m, root = chip == c, np.sqrt(w[chip == c])[:, None]
        want = terms(at[on == c]) @ np.linalg.lstsq(root * terms(xy[m]), root * y[m], rcond=None)[0]
        np.testing.assert_allclose(got[on == c], want, atol=1e-10)


def test_star_residuals_see_the_error_only_of_a_fit_without_them():
    """The error of a best fit is uncorrelated with every datum in it, so held-out stars must stay out of the galaxies' PSF."""
    chips, train, held = 20000, 30, 5
    n = train + held
    chip, sigma = np.repeat(np.arange(chips), n), RNG.uniform(0.5, 2, chips * n)
    xy, star = RNG.uniform(-1, 1, (chips * n, 2)), RNG.normal(size=(chips * n, 1)) * sigma[:, None]  # the truth is zero
    out = np.tile(np.arange(n) >= train, chips)
    model = lambda w: np.asarray(fit_chips(xy, chip, star, w, xy, chip, chips))
    every, training = model(1 / sigma**2), model(~out / sigma**2)
    residual = (star - training)[out].reshape(chips, held)
    other = np.roll(np.arange(held), 1)  # galaxies at the places of other held-out stars
    seen = {k: np.mean(residual * -fit[out].reshape(chips, held)[:, other], 1) for k, fit in (("every", every), ("training", training))}
    rho = np.mean(residual * residual[:, other], 1)
    error = lambda v: v.std() / chips**0.5
    assert abs(seen["every"].mean()) < 4 * error(seen["every"])
    assert abs((seen["training"] - rho).mean()) < 4 * error(seen["training"] - rho)
    assert rho.mean() > 6 * error(rho)


def test_leakage_agrees_with_the_templates_of_inject_systematics():
    n = 50
    galaxy, weight = np.repeat(np.arange(n), 3), RNG.uniform(1, 2, 3 * n)
    fitted, true = (np.asarray(average_exposures(RNG.normal(size=(3 * n, 3)) * 0.01 + [0, 0, 0.3], weight, galaxy, n)) for _ in range(2))
    np.testing.assert_allclose(np.asarray(average_exposures(np.ones((3 * n, 3)), weight, galaxy, n)), 1)
    alpha, beta = RNG.normal(size=(2, n))
    d, size = true - fitted, (true - fitted)[:, 2] / fitted[:, 2]
    pair = lambda v: tuple(jnp.asarray(v.T))
    *_, e1, e2 = inject_systematics(jnp.zeros(n), jnp.zeros(n), psf=pair(fitted[:, :2]), alpha=jnp.asarray(alpha), psf_residual=pair(d[:, :2]),
                                    beta=jnp.asarray(beta), psf_size_residual=pair(fitted[:, :2] * size[:, None]), eta=0.7)
    np.testing.assert_allclose(np.asarray(leakage(fitted, true, alpha, beta, 0.7)), np.stack([e1, e2], 1), atol=1e-14)
