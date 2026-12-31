"""Tests for morphology-dependent intrinsic alignments and anisotropic initial fields."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.cosmology import theory
from narcissus.fields import nbody
from narcissus.galaxies import morphology_alignments as ma

jax.config.update("jax_enable_x64", True)


def _fd(f, x, h=1e-6):
    return (f(x + h) - f(x - h)) / (2.0 * h)


def test_lsx_calibrated_amplitudes():
    """Default parameters reproduce recorded LSx red-spheroid mass and blue-disc size trends."""
    # Red spheroids: flat ~3 below 11.2, rising to ~4.8 at 11.34, ~9 at 11.58, ~16-18 at 11.81.
    a_red = np.asarray(ma.red_spheroid_a1(np.array([10.5, 11.0, 11.34, 11.58, 11.81]), z=0.30))
    assert 2.9 < a_red[0] < 3.2
    assert 3.0 < a_red[1] < 3.5
    assert 4.2 < a_red[2] < 5.8
    assert 8.0 < a_red[3] < 11.0
    assert 14.0 < a_red[4] < 20.0

    # Blue discs: radial below 4.6 kpc, zero at 4.6 kpc, tangential above 4.6 kpc.
    a_blue = np.asarray(ma.blue_disc_a1(np.array([2.5, 4.6, 8.0, 12.0]), log10_mstar=10.3, z=0.30))
    assert a_blue[0] > 1.5
    np.testing.assert_allclose(a_blue[1], 0.0, atol=1e-12)
    assert a_blue[2] < -1.5
    assert a_blue[3] < a_blue[2]


def test_disc_projection_factor_thin_limit():
    """For a razor-thin disc (q0 = 0), K_disc(0) = 1/3 identically."""
    np.testing.assert_allclose(ma.disc_projection_factor(0.0), 1.0 / 3.0, rtol=1e-12)
    # Thicker discs have smaller projected ellipticity and smaller K_disc.
    assert ma.disc_projection_factor(0.2) < ma.disc_projection_factor(0.0)
    assert ma.disc_projection_factor(0.5) < ma.disc_projection_factor(0.2)


def test_3d_oracles_match_fast_deterministic_model():
    """Mean of 3D disc-spin and spheroid-tidal oracles matches fast evaluator to <1%."""
    n = 200_000
    cosmo = theory.Cosmology()
    ra = jnp.full(n, 30.0)
    dec = jnp.full(n, 15.0)
    # Uniform traceless 3D tidal tensor with modest amplitude in linear regime.
    s_one = jnp.array([0.08, -0.05, -0.03, 0.04, -0.02, 0.03], dtype=jnp.float64)
    s_batch = jnp.broadcast_to(s_one, (n, 6))
    t1, t2 = ma.project_tidal_tensor(ra[:1], dec[:1], s_one[None, :])
    t1_val, t2_val = float(t1[0]), float(t2[0])

    # Use 90-degree sky-plane rotated pairs of isotropic u vectors (exact shape-noise cancellation)
    # to test the analytic calibration factor to <1% without needing 10^8 MC draws.
    u_half = ma._draw_isotropic_unit_vectors(jax.random.PRNGKey(10), n // 2)
    radial, east, north = ma._east_north(ra[:1], dec[:1])
    r_v, e_v, n_v = radial[:, 0], east[:, 0], north[:, 0]
    u_r = jnp.sum(u_half * r_v, axis=-1, keepdims=True)
    u_e = jnp.sum(u_half * e_v, axis=-1, keepdims=True)
    u_n = jnp.sum(u_half * n_v, axis=-1, keepdims=True)
    u_rot = u_r * r_v - u_n * e_v + u_e * n_v
    u_paired = jnp.concatenate([u_half, u_rot], axis=0)

    # 1. Large blue disc (tangential: A1 < 0 -> c1 > 0).
    c1_blue = jnp.full(n, +0.02)
    e1_d, e2_d, _ = ma.draw_disc_spin_shapes(ra, dec, s_batch, c1_blue, jax.random.PRNGKey(0), q0=0.20, u_iso=u_paired)
    exp_d1, exp_d2 = 0.02 * t1_val, 0.02 * t2_val
    np.testing.assert_allclose(float(jnp.mean(e1_d)), exp_d1, rtol=0.01, atol=1e-5)
    np.testing.assert_allclose(float(jnp.mean(e2_d)), exp_d2, rtol=0.01, atol=1e-5)

    # 2. Red spheroid (radial: A1 > 0 -> c1 < 0).
    c1_red = jnp.full(n, -0.02)
    e1_s, e2_s, _ = ma.draw_spheroid_tidal_shapes(ra, dec, s_batch, c1_red, jax.random.PRNGKey(0), q0=0.60, u_iso=u_paired)
    exp_s1, exp_s2 = -0.02 * t1_val, -0.02 * t2_val
    np.testing.assert_allclose(float(jnp.mean(e1_s)), exp_s1, rtol=0.01, atol=1e-5)
    np.testing.assert_allclose(float(jnp.mean(e2_s)), exp_s2, rtol=0.01, atol=1e-5)

    # 3. End-to-end sample_morphology_shapes vs morphology_intrinsic_shear (unpaired MC, check within 3 sigma).
    z = jnp.full(n, 0.30)
    is_red = jnp.concatenate([jnp.ones(n // 2, dtype=bool), jnp.zeros(n // 2, dtype=bool)])
    is_disc = jnp.concatenate([jnp.zeros(n // 2, dtype=bool), jnp.ones(n // 2, dtype=bool)])
    lgm = jnp.concatenate([jnp.full(n // 2, 11.4), jnp.full(n // 2, 10.4)])
    re = jnp.concatenate([jnp.full(n // 2, 5.0), jnp.full(n // 2, 9.0)])

    e1_mc, e2_mc = ma.sample_morphology_shapes(
        cosmo, ra, dec, z, s_batch, is_red, is_disc, lgm, re, jax.random.PRNGKey(12)
    )
    g1_fast, g2_fast = ma.morphology_intrinsic_shear(
        cosmo, z, is_red.astype(jnp.float64), is_disc.astype(jnp.float64), lgm, re,
        jnp.full(n, t1_val), jnp.full(n, t2_val),
    )
    # Red spheroids and large blue discs must have opposite signs.
    assert float(jnp.mean(g1_fast[: n // 2])) * float(jnp.mean(g1_fast[n // 2 :])) < 0.0
    se_red = float(jnp.std(e1_mc[: n // 2])) / np.sqrt(n // 2)
    se_blue = float(jnp.std(e1_mc[n // 2 :])) / np.sqrt(n // 2)
    assert abs(float(jnp.mean(e1_mc[: n // 2])) - float(g1_fast[0])) < 3.5 * se_red
    assert abs(float(jnp.mean(e1_mc[n // 2 :])) - float(g1_fast[-1])) < 3.5 * se_blue


def test_random_orientation_null():
    """Zero amplitude (c1 = c2 = 0) produces isotropic shapes with zero mean."""
    n = 100_000
    ra, dec = jnp.zeros(n), jnp.zeros(n)
    s_batch = jnp.broadcast_to(jnp.array([0.2, -0.1, -0.1, 0.1, 0.0, 0.0]), (n, 6))
    e1, e2, _ = ma.draw_disc_spin_shapes(ra, dec, s_batch, jnp.zeros(n), jax.random.PRNGKey(21))
    se = float(jnp.std(e1)) / np.sqrt(n)
    assert abs(float(jnp.mean(e1))) < 3.5 * se
    assert abs(float(jnp.mean(e2))) < 3.5 * se


def test_gradients_fast_and_oracle():
    """Both fast evaluator and 3D oracle are differentiable and match finite differences."""
    cosmo = theory.Cosmology()
    n = 32
    ra = jnp.linspace(0.0, 60.0, n)
    dec = jnp.linspace(-20.0, 20.0, n)
    z = jnp.linspace(0.1, 0.9, n)
    s_batch = jnp.broadcast_to(jnp.array([0.1, -0.06, -0.04, 0.03, -0.01, 0.02]), (n, 6))
    t1, t2 = ma.project_tidal_tensor(ra, dec, s_batch)
    f_red = jnp.linspace(0.1, 0.9, n)
    f_disc = 1.0 - f_red
    lgm = jnp.linspace(10.0, 11.7, n)
    re = jnp.linspace(2.5, 10.0, n)

    def loss_fast(slope):
        p = ma.MorphologyAlignmentParams(blue_size_slope=slope)
        g1, g2 = ma.morphology_intrinsic_shear(cosmo, z, f_red, f_disc, lgm, re, t1, t2, params=p)
        return jnp.sum(g1 * jnp.arange(n) + g2**2)

    np.testing.assert_allclose(jax.grad(loss_fast)(-7.5), _fd(loss_fast, -7.5), rtol=1e-5)

    u_fixed = ma._draw_isotropic_unit_vectors(jax.random.PRNGKey(33), n)

    def loss_oracle(c1_val):
        e1, e2, _ = ma.draw_disc_spin_shapes(
            ra, dec, s_batch, jnp.full(n, c1_val), jax.random.PRNGKey(0), u_iso=u_fixed
        )
        return jnp.sum(e1**2 + e2 * jnp.arange(n))

    np.testing.assert_allclose(jax.grad(loss_oracle)(0.05), _fd(loss_oracle, 0.05), rtol=1e-5)


def test_anisotropic_linear_field_quadrupole_and_gradient():
    """Anisotropic initial field matches linear_field at alpha=0 and has exact quadrupole ratio."""
    n = 32
    box = 200.0
    k = jnp.geomspace(1e-3, 10.0, 64)
    pk = 1e4 * (k / 0.05) ** -1.5
    latents = jax.random.normal(jax.random.PRNGKey(7), (n, n, n), dtype=jnp.float64)

    d0 = nbody.linear_field(latents, box, k, pk)
    da0 = nbody.anisotropic_linear_field(latents, box, k, pk, alpha=0.0)
    np.testing.assert_allclose(da0, d0, atol=1e-14)

    alpha = 0.3
    dp = nbody.anisotropic_linear_field(latents, box, k, pk, alpha=+alpha)
    dm = nbody.anisotropic_linear_field(latents, box, k, pk, alpha=-alpha)
    # Check exact Fourier-space ratio on non-zero modes: |dp_k|^2 / |d0_k|^2 = 1 + alpha (mu^2 - 1/3).
    fk0 = np.fft.rfftn(np.asarray(d0))
    fkp = np.fft.rfftn(np.asarray(dp))
    kvec = [np.asarray(kv) for kv in nbody._wavevectors(n, box, jnp.float64)]
    k2 = kvec[0] ** 2 + kvec[1] ** 2 + kvec[2] ** 2
    mask = (k2 > 0) & (np.abs(fk0) > 1e-12)
    mu2 = np.where(k2 > 0, kvec[2] ** 2 / np.where(k2 > 0, k2, 1.0), 0.0)
    ratio = (np.abs(fkp[mask]) ** 2) / (np.abs(fk0[mask]) ** 2)
    np.testing.assert_allclose(ratio, 1.0 + alpha * (mu2[mask] - 1.0 / 3.0), rtol=1e-12)

    # Differentiable in alpha.
    def f(a):
        return jnp.mean(nbody.anisotropic_linear_field(latents, box, k, pk, alpha=a) ** 2)

    np.testing.assert_allclose(jax.grad(f)(0.2), _fd(f, 0.2), rtol=1e-5)
    # Exact average variance identity: (P(+alpha) + P(-alpha)) / 2 == P(0) mode-by-mode.
    np.testing.assert_allclose(0.5 * (float(jnp.mean(dp**2)) + float(jnp.mean(dm**2))), float(jnp.mean(d0**2)), rtol=1e-12)
