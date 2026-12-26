"""Tests for dust around foreground galaxies (`narcissus.galaxies.dust`) and its use in `sources`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

from narcissus.cosmology import theory
from narcissus.galaxies import dust, population, sources

jax.config.update("jax_enable_x64", True)
COSMO = theory.Cosmology(sigma_8=0.811, A_s=None)
SHELLS = theory.tophat_windows(np.linspace(0.0, 1.0, 11))
NSIDE = 16
NPIX = 12 * NSIDE**2


def test_mean_column_matches_direct_integral():
    d = dust.HaloDust(av_per_sigma=1.0)
    a = dust.shell_extinction(jnp.zeros((len(SHELLS), 1)), SHELLS, COSMO, d)[:, 0]
    rho = 0.277536627 * float(COSMO.h) ** 2 * float(COSMO.omega_m)
    f = lambda z: (1 + z) ** 2 * theory.C_KMS / (100 * float(COSMO.h) * float(theory.hubble_e(COSMO, jnp.asarray(z))))
    for ai, s in zip(a, SHELLS):
        ref = quad(lambda z: f(z) * np.interp(z, np.asarray(s.za), np.asarray(s.wa)), float(s.za[0]), float(s.za[-1]), limit=200, points=[float(s.zeff)])[0]
        np.testing.assert_allclose(ai, rho * ref, rtol=2e-3)


def test_mean_switch_linearity_and_gradient():
    delta = jnp.asarray(np.random.default_rng(0).normal(0, 0.3, (len(SHELLS), 5)))
    on = dust.shell_extinction(delta, SHELLS, COSMO, dust.HaloDust(1e-4))
    off = dust.shell_extinction(delta, SHELLS, COSMO, dust.HaloDust(1e-4, mean=False))
    flat = dust.shell_extinction(jnp.zeros_like(delta), SHELLS, COSMO, dust.HaloDust(1e-4))
    np.testing.assert_allclose(on - off, flat, rtol=1e-12)
    g = jax.grad(lambda x: jnp.sum(dust.shell_extinction(delta, SHELLS, COSMO, dust.HaloDust(x))))(1e-4)
    np.testing.assert_allclose(g, jnp.sum(on) / 1e-4, rtol=1e-10)


def test_sources_see_only_the_dust_in_front():
    a_v = np.zeros((len(SHELLS), NPIX))
    a_v[4] = 0.01
    za = np.asarray(SHELLS[4].za)
    z = np.array([za[0] - 0.01, 0.5 * (za[0] + za[-1]), za[-1] + 0.01])
    out = dust.foreground_extinction(a_v, SHELLS, np.zeros(3), np.zeros(3), z, [0.48, 0.92])
    k = (0.55 * (1 + float(SHELLS[4].zeff)) / np.array([0.48, 0.92])) ** 1.25
    np.testing.assert_allclose(out[0], 0.0, atol=1e-15)
    np.testing.assert_allclose(out[2], 0.01 * k, rtol=1e-12)
    assert 0 < out[1, 0] < out[2, 0] and out[2, 0] > out[2, 1]


def test_smc_curve_keeps_the_values_of_the_code_it_was_ported_from():
    """Values of A / A_V; a regression check, since both use the same Pei (1992) table."""
    lam = np.array([0.2, 0.375, 0.55, 0.89, 1.35, 2.0, 3.5, 4.45])
    ref = [3.1976896812, 1.5944166354, 1.0, 0.4793344349, 0.2296922933, 0.1101788428, 0.0403855092, 0.0297678257]
    np.testing.assert_allclose(dust.smc_extinction_curve(lam), ref, rtol=1e-8)


def test_foreground_extinction_uses_the_given_curve():
    a_v = np.zeros((len(SHELLS), NPIX))
    a_v[4] = 0.01
    lam = np.array([0.48, 3.5])
    args = (a_v, SHELLS, np.zeros(1), np.zeros(1), np.array([1.0]), lam)
    out = dust.foreground_extinction(*args, curve=dust.smc_extinction_curve)
    np.testing.assert_allclose(out[0], 0.01 * dust.smc_extinction_curve(lam / (1 + float(SHELLS[4].zeff))), rtol=1e-12)
    np.testing.assert_array_equal(dust.foreground_extinction(*args), dust.foreground_extinction(*args, curve=dust.extinction_curve))


def test_sample_sources_dust_switch():
    rng = np.random.default_rng(3)
    deltas = np.expm1(rng.normal(0, 0.2, (len(SHELLS), NPIX)))
    kappa_alm = np.zeros((len(SHELLS), 6), dtype=complex)
    tables = population.sed_tables(("cfht_megacam-r",), z_max=2.0, dz=0.01, omega_m=float(COSMO.omega_m), h=float(COSMO.h))
    a_v = dust.shell_extinction(deltas, SHELLS, COSMO, dust.HaloDust(2e-3))
    kw = dict(tables=tables, mag_limit=22.5, draw_mag_margin=1.0, density_scale=3e-3, magnification=False, deflection=False, shape_noise=False)
    clear = sources.sample_sources(deltas, kappa_alm, SHELLS, jax.random.key(1), **kw)
    dusty = sources.sample_sources(deltas, kappa_alm, SHELLS, jax.random.key(1), dust_extinction=a_v, dust_wavelengths=[0.64], **kw)
    ext = dust.foreground_extinction(a_v, SHELLS, dusty.ra, dusty.dec, dusty.z, [0.64])
    np.testing.assert_allclose(dusty.flux, dusty.flux_true * 10 ** (-0.4 * ext), rtol=1e-12)
    assert dusty.n_parent == clear.n_parent and 0 < dusty.size < clear.size
    smc = sources.sample_sources(deltas, kappa_alm, SHELLS, jax.random.key(1), dust_extinction=a_v, dust_wavelengths=[0.64], dust_curve=dust.smc_extinction_curve, **kw)
    ext = dust.foreground_extinction(a_v, SHELLS, smc.ra, smc.dec, smc.z, [0.64], curve=dust.smc_extinction_curve)
    np.testing.assert_allclose(smc.flux, smc.flux_true * 10 ** (-0.4 * ext), rtol=1e-12)
    zero = sources.sample_sources(deltas, kappa_alm, SHELLS, jax.random.key(1), dust_extinction=0 * a_v, dust_wavelengths=[0.64], **kw)
    np.testing.assert_array_equal(zero.flux, clear.flux)
    with pytest.raises(ValueError, match="dust_wavelengths"):
        sources.sample_sources(deltas, kappa_alm, SHELLS, jax.random.key(1), dust_extinction=a_v, **kw)


def test_map_counts_respond_to_dust_as_a_flux_limited_sample():
    """A power-law sample N(>S) ~ S^-alpha dimmed by A loses the fraction the map weighting predicts."""
    alpha, ext = 2.2, 1e-3
    kappa, gamma = jnp.zeros((1, 4)), jnp.zeros((1, 2, 4))
    n = sources.source_shear_maps(kappa, gamma, jnp.ones((1, 1)), mag_alpha=alpha, extinction_shells=jnp.full((1, 4), ext)).number
    np.testing.assert_allclose(n, (10 ** (-0.4 * ext)) ** alpha, atol=3e-6)


def test_dust_and_convergence_share_one_mass_column():
    """Extinction over convergence of the same shell equals the dust ratio times the critical surface density."""
    from narcissus.fields import lensing

    z = np.array([0.3, 1.0])
    shells = [theory.RadialWindow(np.linspace(0.295, 0.305, 17), np.ones(17), 0.3), theory.RadialWindow(np.linspace(0.995, 1.005, 17), np.ones(17), 1.0)]
    delta = jnp.asarray([[0.1], [0.0]])
    chi = theory.comoving_distance(COSMO, jnp.asarray(z)) / (theory.C_KMS / (100.0 * COSMO.h))
    w = jnp.array([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells])
    kappa = lensing.born_convergence(delta, jnp.asarray(z), w, chi, theory.hubble_e(COSMO, jnp.asarray(z)), COSMO.omega_m)[1, 0]
    a_v = dust.shell_extinction(delta, shells, COSMO, dust.HaloDust(1e-4, mean=False))[0, 0]
    dl, ds = (np.asarray(theory.comoving_distance(COSMO, jnp.asarray(z))) / (1 + z))
    sigma_crit = 1.66289e18 * ds / (dl * (ds - dl * 1.3 / 2.0)) / 1e12
    np.testing.assert_allclose(a_v / kappa, 1e-4 * sigma_crit, rtol=2e-3)
