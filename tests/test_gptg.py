"""Tests for `narcissus.fields.gptg`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.fields import gptg, lognormal
import pytest

pytestmark = pytest.mark.decision("lightcone_engine.matter_field_model")

jax.config.update("jax_enable_x64", True)


def _synthetic_cls(n_shells: int, lmax: int, amp: float = 2e-3, rho: float = 0.5) -> np.ndarray:
    ell = np.arange(lmax + 1, dtype=np.float64)
    auto = amp * (10.0 / (ell + 10.0)) ** 1.6
    auto[0] = 0.0
    cls = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        for j in range(n_shells):
            cls[i, j] = auto * (rho ** abs(i - j)) * (0.85 ** (0.5 * (i + j)))
    return cls


def test_hermite_orthonormality_and_lognormal_limit():
    shift, std = 0.65, 0.35
    p = jnp.asarray(gptg.lognormal_params(shift, std))
    c = np.asarray(gptg.hermite_coefficients(p, order=32, n_quad=96))
    # Sum of c_k^2 == 1 (unit variance)
    assert np.isclose(np.sum(c**2), 1.0, atol=1e-13)
    # Transform matches shifted lognormal exactly
    alpha = float(p[0])
    x = jnp.linspace(-3.0, 4.0, 25)
    y_g = np.asarray(gptg.transform(x, p, scale=std, n_quad=96))
    y_ln = np.asarray(shift * jnp.expm1(alpha * x - 0.5 * alpha**2))
    assert np.allclose(y_g, y_ln, rtol=1e-12, atol=1e-12)


def test_solve_matches_lognormal_exact():
    lmax = 32
    cls = jnp.asarray(_synthetic_cls(2, lmax, amp=1e-3, rho=0.4))
    shifts = np.array([0.8, 1.4])
    gls_ln = lognormal.solve_gaussian_spectra(cls, shifts=jnp.asarray(shifts), cltol=1e-11)
    # Match the band-limited Gaussian variance solved by lognormal (which differs slightly from
    # log1p(cl2var(cls) / shift^2) because expm1 leaks variance above lmax).
    var_ln = np.asarray(lognormal.cl2var(jnp.diagonal(gls_ln, axis1=0, axis2=1).T))
    alphas = np.sqrt(var_ln)
    scales_ln = shifts * np.sqrt(np.expm1(var_ln))
    params = jnp.asarray([[a, a, 0.0, 1.0] for a in alphas], dtype=jnp.float64)
    coeffs = jnp.asarray(scales_ln)[:, None] * gptg.hermite_coefficients(params, order=32, n_quad=96)
    for i in range(2):
        for j in range(i + 1):
            gl_gp = gptg.solve_gptg_spectrum(cls[i, j], coeffs[i], coeffs[j], cltol=1e-11)
            norm_ln = gls_ln[i, j] / (alphas[i] * alphas[j])
            assert np.allclose(np.asarray(gl_gp), np.asarray(norm_ln), rtol=1e-9, atol=1e-11)


def test_solve_roundtrip_two_tailed():
    lmax = 32
    cls = jnp.asarray(_synthetic_cls(2, lmax, amp=5e-4, rho=0.5))
    params = jnp.array(
        [
            [0.25, 0.70, 0.5, 1.5, 0.05],
            [0.15, 0.55, 0.8, 2.0, 0.02],
        ],
        dtype=jnp.float64,
    )
    gls, scales = gptg.solve_gptg_spectra(cls, params, order=32, n_quad=96, cltol=1e-11)
    c = scales[:, None] * gptg.hermite_coefficients(params, order=32, n_quad=96)
    for i in range(2):
        for j in range(i + 1):
            cl_rec = gptg.gaussian_to_gptg_spectrum(gls[i, j], c[i], c[j])
            assert np.allclose(np.asarray(cl_rec[1:]), np.asarray(cls[i, j, 1:]), rtol=1e-9, atol=1e-12)


def test_fit_gptg_params_recovers_distribution():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200_000)
    # Two-tailed synthetic target (no harsh floor, stronger positive tail)
    true_p = jnp.array([0.2, 0.8, 0.6, 1.5, 0.1], dtype=jnp.float64)
    y = np.asarray(gptg.transform(jnp.asarray(x), true_p, scale=0.02))
    fitted = gptg.fit_gptg_params(y, five_param=True)
    y_fit = np.asarray(gptg.transform(jnp.asarray(x), jnp.asarray(fitted), scale=float(np.std(y))))
    assert np.isclose(np.mean((y_fit / np.std(y_fit)) ** 3), np.mean((y / np.std(y)) ** 3), rtol=0.02)
    assert np.isclose(np.mean((y_fit / np.std(y_fit)) ** 4), np.mean((y / np.std(y)) ** 4), rtol=0.05)


def test_gptg_shells_gradients_vs_finite_diff():
    nside = 8
    lmax = 10
    cls0 = jnp.asarray(_synthetic_cls(2, lmax, amp=4e-4, rho=0.4))
    params0 = jnp.array(
        [[0.25, 0.60, 0.4, 1.4, 0.05], [0.20, 0.50, 0.6, 1.6, 0.02]],
        dtype=jnp.float64,
    )
    k1, k2 = jax.random.split(jax.random.key(9))
    z0 = lognormal.white_noise_latents(k1, lmax, shape=(2,), dtype=jnp.float64)
    w = jax.random.normal(k2, (2, 12 * nside**2), dtype=jnp.float64)

    def loss(a_cls, a_par, a_z):
        sh = gptg.gptg_shells(
            a_cls * cls0, a_par * params0, a_z * z0,
            nside=nside, lmax=lmax, order=24, n_quad=64, cltol=1e-11,
        )
        return jnp.sum(sh * w)

    p0 = (1.0, 1.0, 1.0)
    grads = jax.grad(loss, argnums=(0, 1, 2))(*p0)
    eps = 1e-6
    for i, g in enumerate(grads):
        pp, pm = list(p0), list(p0)
        pp[i] += eps
        pm[i] -= eps
        fd = (float(loss(*pp)) - float(loss(*pm))) / (2.0 * eps)
        assert np.isclose(float(g), fd, rtol=1e-5, atol=1e-10), f"arg {i}: ad={g}, fd={fd}"


def test_solve_gptg_spectra_unit_variance_and_steep_shell():
    """Diagonal Gaussian spectra have unit variance even when nonlinear power leaks above lmax."""
    lmax = 64
    ell = np.arange(lmax + 1, dtype=np.float64)
    # Steep high-ell power spectrum like an unsmoothed matter shell (large band-leakage)
    auto = 1e-4 * (10.0 / (ell + 10.0)) ** 0.7
    auto[0] = 0.0
    cls = np.zeros((2, 2, lmax + 1), dtype=np.float64)
    cls[0, 0] = auto
    cls[1, 1] = 0.8 * auto
    cls[0, 1] = cls[1, 0] = 0.6 * np.sqrt(0.8) * auto
    # Steep heavy-tailed transform (small c_1^2)
    params = jnp.array(
        [[0.4, 1.3, 0.2, 1.5, 0.0], [0.3, 1.1, 0.4, 2.0, 0.05]],
        dtype=jnp.float64,
    )
    gls, scales = gptg.solve_gptg_spectra(jnp.asarray(cls), params, order=32, n_quad=96, cltol=1e-10)
    var_g = np.asarray(lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T))
    assert np.allclose(var_g, 1.0, atol=1e-9), f"expected unit variance, got {var_g}"
    sigma_bl = np.sqrt(np.asarray(lognormal.cl2var(jnp.diagonal(jnp.asarray(cls), axis1=0, axis2=1).T)))
    assert np.all(np.asarray(scales) > sigma_bl), "scales must exceed band-limited std when power leaks above lmax"
    c = scales[:, None] * gptg.hermite_coefficients(params, order=32, n_quad=96)
    for i in range(2):
        for j in range(i + 1):
            cl_rec = gptg.gaussian_to_gptg_spectrum(gls[i, j], c[i], c[j])
            assert np.allclose(np.asarray(cl_rec[1:]), cls[i, j, 1:], rtol=1e-8, atol=1e-12)


def test_fit_gptg_params_monotone_on_heavy_tailed_matter():
    rng = np.random.default_rng(7)
    # Heavy-tailed shifted lognormal mimicking a low-z matter shell (delta > -1, skew ~ 3)
    x = rng.normal(size=200_000)
    delta = np.expm1(0.85 * x - 0.5 * 0.85**2)
    p5 = gptg.fit_gptg_params(delta, five_param=True)
    assert p5[4] >= 0.0, f"expected b >= 0 for monotonicity, got {p5[4]}"
    grid = jnp.linspace(-5.0, 5.0, 200)
    y_grid = np.asarray(gptg.transform(grid, jnp.asarray(p5)))
    assert np.all(np.diff(y_grid) > 0.0), "fitted GPTG transform must be strictly increasing"
    y_fit = np.asarray(gptg.transform(jnp.asarray(x), jnp.asarray(p5), scale=float(np.std(delta))))
    assert np.isclose(np.mean((y_fit / np.std(y_fit)) ** 3), np.mean((delta / np.std(delta)) ** 3), rtol=0.05)


@pytest.mark.parametrize("grid", ["healpix", "GL"])
def test_shells_generated_above_the_output_band_limit(grid):
    """With lognormal parameters the shells are those of the lognormal transform, for a generation band limit above `lmax`."""
    lmax, gen_lmax, nside = 24, 40, 16
    shift, std = 0.7, 0.3
    gls = jnp.asarray(_synthetic_cls(2, gen_lmax))
    latents = jnp.stack([lognormal.white_noise_latents(k, gen_lmax, dtype=jnp.float64) for k in jax.random.split(jax.random.key(1), 2)])
    alms = lognormal.correlate_latents(gls, latents, lmax=gen_lmax)
    params = jnp.asarray(gptg.lognormal_params(shift, std))
    alpha2 = float(params[0]) ** 2
    var = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T)
    unit = alms / jnp.sqrt(var)[:, None]
    ours = gptg.gaussian_alms_to_gptg_shells(unit, params, jnp.full(2, std), nside, lmax=lmax, grid=grid)
    ref = lognormal.gaussian_alms_to_lognormal_shells(unit * float(params[0]), jnp.full(2, alpha2), nside, lmax=lmax, shifts=shift, grid=grid)
    np.testing.assert_allclose(ours, ref, atol=1e-10)
