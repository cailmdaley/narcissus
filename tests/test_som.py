"""Unit tests for `narcissus.redshift.som`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from narcissus.redshift.som import SOM, _init_som_code, assign_som, train_som

pytestmark = pytest.mark.decision("redshift.som_distance")


def test_euclidean_som_train_and_assign_parity():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(600, 5))
    x[:, 1] += 2.0 * x[:, 0]

    som = train_som(x, (6, 6), metric="euclidean", epochs=25, key=jax.random.PRNGKey(0))
    assert som.code.shape == (36, 5)
    assert som.shape == (6, 6)

    cells_full, dsq_full = assign_som(som, x, batch_size=None)
    cells_chunk, dsq_chunk = assign_som(som, x, batch_size=73)
    np.testing.assert_array_equal(cells_full, cells_chunk)
    np.testing.assert_allclose(dsq_full, dsq_chunk, rtol=1e-13, atol=1e-13)

    # Check exact distances against brute force
    xs = (x - np.asarray(som.center)) / np.asarray(som.scale)
    d2_ref = np.sum((xs[:, None, :] - np.asarray(som.code)[None, :, :]) ** 2, axis=-1)
    np.testing.assert_array_equal(cells_full, np.argmin(d2_ref, axis=1))
    np.testing.assert_allclose(dsq_full, np.min(d2_ref, axis=1), rtol=1e-13, atol=1e-13)

    # Toroidal training runs cleanly and lowers quantization error
    som_init = SOM(
        code=_init_som_code(jnp.asarray(xs), (6, 6), "pca", jax.random.PRNGKey(1), False, None),
        shape=(6, 6),
        center=som.center,
        scale=som.scale,
        metric="euclidean",
        wrap=True,
    )
    _, dsq0 = assign_som(som_init, x)
    som_wrap = train_som(x, (6, 6), metric="euclidean", epochs=25, wrap=True, key=jax.random.PRNGKey(1))
    _, dsq1 = assign_som(som_wrap, x)
    assert float(jnp.mean(dsq1)) < float(jnp.mean(dsq0))


def test_asinh_som_assign_matches_numpy_reference():
    rng = np.random.default_rng(19)
    cells = np.exp(rng.uniform(0.0, 5.0, size=(25, 4)))
    fluxes = np.exp(rng.uniform(0.0, 5.0, size=(40, 4)))
    errors = 0.05 * fluxes + 0.5
    # Include negative flux (non-detection) and very high S/N (> 500)
    fluxes[0, 0] = -1.2
    fluxes[1, 2] = 5000.0
    errors[1, 2] = 1.0

    # Explicit NumPy reference following Sánchez+2020 Appendix A / NoiseSOM.AsinhMetric
    n_s = int(np.ceil(3.0 * 0.4 / 0.02))
    ln_s = np.linspace(-1.2, 1.2, n_s)
    s_grid = np.exp(ln_s)
    pen = (ln_s / 0.4) ** 2
    vf = fluxes / errors
    vn = cells[None, :, :] / errors[:, None, :]
    df = np.arcsinh(vf)
    w = np.minimum(np.exp(2.0 * np.minimum(vf - 4.0, 10.0)), 1000.0)
    h = np.hypot(1.0, vf)
    dsq_ref = np.full((len(fluxes), len(cells)), np.inf)
    for sk, pk in zip(s_grid, pen):
        vns = sk * vn
        dn = (np.arcsinh(vns) + w[:, None, :] * np.log(2.0 * vns)) / (1.0 + w[:, None, :])
        d = (dn - df[:, None, :]) * h[:, None, :]
        dsq_ref = np.minimum(dsq_ref, np.sum(d * d, axis=-1) + pk)

    som = SOM(code=jnp.asarray(cells), shape=(5, 5), center=jnp.zeros(4), scale=jnp.ones(4), metric="asinh", min_error=0.0)
    for batch_size in (None, 13):
        cell, dsq = assign_som(som, fluxes, errors=errors, batch_size=batch_size)
        np.testing.assert_array_equal(cell, np.argmin(dsq_ref, axis=1))
        np.testing.assert_allclose(dsq, np.min(dsq_ref, axis=1), rtol=1e-13, atol=1e-12)

    # The map keeps the distance it was trained with: a fractional error floor is the same as floored errors
    som = train_som(fluxes, (4, 4), metric="asinh", errors=errors, epochs=5, key=jax.random.PRNGKey(3), min_error=0.3)
    floored = np.maximum(errors, 0.3 * np.abs(fluxes))
    assert np.all(np.isfinite(assign_som(som, fluxes, errors=np.zeros_like(errors))[1]))
    np.testing.assert_allclose(assign_som(som, fluxes, errors=errors)[1], assign_som(som, fluxes, errors=floored)[1], rtol=1e-13)
    leaves, tree = jax.tree.flatten(som)
    assert jax.tree.unflatten(tree, leaves).min_error == 0.3

    # Batch asinh training keeps code strictly positive even with negative fluxes
    som = train_som(fluxes, (4, 4), metric="asinh", errors=errors, epochs=10, key=jax.random.PRNGKey(3))
    assert np.all(np.asarray(som.code) > 0)
    assert np.all(np.isfinite(np.asarray(som.code)))
