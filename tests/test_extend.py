"""Tests for `narcissus.fields.extend`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.fields import condition, extend, lognormal, sht

jax.config.update("jax_enable_x64", True)


def _synthetic_cls(n_shells: int, lmax: int, *, amp: float = 1e-3, rho: float = 0.6) -> np.ndarray:
    ell = np.arange(lmax + 1, dtype=np.float64)
    auto = amp * (10.0 / (ell + 10.0)) ** 1.5
    auto[0] = 0.0
    auto[1] = 0.0
    cls = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        for j in range(n_shells):
            cls[i, j] = auto * (rho ** abs(i - j)) * (0.9 ** (0.5 * (i + j)))
    return cls


def test_scale_factor_grid():
    z = extend.scale_factor_grid(2.0, 1090.0, 20)
    assert z.shape == (21,)
    assert np.isclose(z[0], 2.0, rtol=1e-12)
    assert np.isclose(z[-1], 1090.0, rtol=1e-12)
    assert np.all(np.diff(z) > 0)
    da = np.diff(1.0 / (1.0 + z))
    assert np.allclose(da, da[0], rtol=1e-12)


def test_window_sizes_from_chi():
    chi = np.array([100.0, 200.0, 300.0, 400.0, 550.0, 1000.0, 2000.0])
    sizes = extend._window_sizes_from_chi(chi, n_base=4, delta_chi=260.0)
    # s=4 (550): 400 (150), 300 (250) -> 2
    # s=5 (1000): none < 260 -> clamped to 1
    # s=6 (2000): none < 260 -> clamped to 1
    assert sizes == (2, 1, 1)


def test_gaussianize_shells_roundtrip():
    rng = np.random.default_rng(0)
    g = rng.normal(0.0, 0.2, size=(2, 12 * 8**2))
    shifts = np.array([1.0, 2.5])
    var = np.var(g, axis=-1, keepdims=True)
    delta = shifts[:, None] * np.expm1(g - 0.5 * var)
    g_rec = np.asarray(extend.gaussianize_shells(delta, shifts=shifts))
    g_ref = g - np.mean(g, axis=-1, keepdims=True)
    assert np.allclose(g_rec, g_ref, atol=1e-13, rtol=1e-13)


def test_extend_gaussian_alms_matches_condition_hr_when_full():
    lmax = 16
    n_base, n_ext = 2, 3
    gls = jnp.asarray(_synthetic_cls(n_base + n_ext, lmax))
    key = jax.random.key(7)
    k1, k2 = jax.random.split(key)
    z_base = lognormal.white_noise_latents(k1, lmax, shape=(n_base,), dtype=jnp.float64)
    base_alms = lognormal.correlate_latents(gls[:n_base, :n_base], z_base, lmax=lmax)

    # Zero innovation latents -> conditional mean must match condition_hr exactly
    z_zero = jnp.zeros((n_ext, (lmax + 1) ** 2), dtype=jnp.float64)
    mu_ext = extend.extend_gaussian_alms(base_alms, gls, z_zero, lmax=lmax, ncorr=None)

    ops = condition.condition_hr_operators(
        gls[n_base:, n_base:],
        cross_cov=gls[n_base:, :n_base],
        obs_cov=gls[:n_base, :n_base],
        lmax_cond=lmax,
        return_cond_cov=True,
    )
    ell, _ = sht.alm_ell_m(lmax)
    ell_j = jnp.asarray(ell)
    mu_hr = jnp.stack(
        [sum(ops.gain[e, b, ell_j] * base_alms[b] for b in range(n_base)) for e in range(n_ext)],
        axis=0,
    )
    assert np.allclose(np.asarray(mu_ext), np.asarray(mu_hr), atol=1e-13, rtol=1e-12)


def test_extend_gaussian_alms_hybrid_low_ell():
    lmax = 20
    n_base, n_ext = 2, 3
    gls = jnp.asarray(_synthetic_cls(n_base + n_ext, lmax))
    key = jax.random.key(11)
    k1, k2 = jax.random.split(key)
    z_base = lognormal.white_noise_latents(k1, lmax, shape=(n_base,), dtype=jnp.float64)
    base_alms = lognormal.correlate_latents(gls[:n_base, :n_base], z_base, lmax=lmax)
    z_ext = lognormal.white_noise_latents(k2, lmax, shape=(n_ext,), dtype=jnp.float64)

    full = extend.extend_gaussian_alms(base_alms, gls, z_ext, lmax=lmax, ncorr=None)
    hybrid = extend.extend_gaussian_alms(
        base_alms, gls, z_ext, lmax=lmax, ncorr=1, ncorr_full_below_ell=10
    )
    ell, _ = sht.alm_ell_m(lmax)
    low = ell < 10
    assert np.allclose(np.asarray(hybrid[:, low]), np.asarray(full[:, low]), atol=1e-14, rtol=1e-13)


def test_extend_shells_gradients_vs_finite_diff():
    nside = 8
    lmax = 12
    n_base, n_ext = 2, 2
    n_total = n_base + n_ext
    cls0 = jnp.asarray(_synthetic_cls(n_total, lmax, amp=5e-4, rho=0.4))
    shifts0 = jnp.array([1.0, 1.2, 1.0, 1.1], dtype=jnp.float64)
    key = jax.random.key(42)
    k1, k2, k3 = jax.random.split(key, 3)
    base0 = lognormal.lognormal_shells(
        cls0[:n_base, :n_base],
        lognormal.white_noise_latents(k1, lmax, shape=(n_base,), dtype=jnp.float64),
        nside=nside,
        lmax=lmax,
        shifts=shifts0[:n_base],
    )
    z0 = lognormal.white_noise_latents(k2, lmax, shape=(n_ext,), dtype=jnp.float64)
    weight = jax.random.normal(k3, (n_ext, 12 * nside**2), dtype=jnp.float64)

    def loss(alpha_base, alpha_cls, alpha_shifts, alpha_z):
        out = extend.extend_shells(
            alpha_base * base0,
            alpha_cls * cls0,
            alpha_z * z0,
            nside=nside,
            shifts=alpha_shifts * shifts0,
            lmax=lmax,
            lmin=2,
            ncorr=2,
            ridge=1e-3,
        )
        return jnp.sum(out * weight)

    params = (1.0, 1.0, 1.0, 1.0)
    grads = jax.grad(loss, argnums=(0, 1, 2, 3))(*params)
    eps = 1e-6
    for i, g in enumerate(grads):
        p_plus = list(params)
        p_minus = list(params)
        p_plus[i] += eps
        p_minus[i] -= eps
        fd = (float(loss(*p_plus)) - float(loss(*p_minus))) / (2.0 * eps)
        assert np.isclose(float(g), fd, rtol=1e-6, atol=1e-10), f"arg {i}: ad={g}, fd={fd}"
