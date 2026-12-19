"""Tests for baryonic feedback (`narcissus.fields.baryons`)."""

from __future__ import annotations

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.cosmology import theory
from narcissus.fields import baryons, sht

pytestmark = pytest.mark.decision("astrophysics_and_cmb.baryonic_feedback")

jax.config.update("jax_enable_x64", True)

COSMO = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.81, A_s=None)
BCEMU_DIR = Path(os.environ.get("BCEMU_DIR", "/scratch/cdaley/narcissus-campaign/ia-baryons/pkgs/BCemu/input_data"))
FID = jnp.array([0.3, 13.1, 1.0, 6.0, 0.10, 0.22, 0.028, 0.0486 / 0.306])


def _pk_lin(c, k, z):
    return theory.linear_matter_power(c, k, z)


def _pk_nl(c, k, z):
    return theory.nonlinear_matter_power(c, k, z)


def test_amod_limits_and_gradient():
    k = jnp.geomspace(0.01, 5.0, 20)
    z = jnp.array([0.0, 1.0])
    lin, nl = _pk_lin(COSMO, k, z), _pk_nl(COSMO, k, z)
    np.testing.assert_allclose(baryons.amod_pk(_pk_lin, _pk_nl, 1.0)(COSMO, k, z), nl, rtol=1e-12)
    np.testing.assert_allclose(baryons.amod_pk(_pk_lin, _pk_nl, 0.0)(COSMO, k, z), lin, rtol=1e-12)
    g = jax.grad(lambda a: baryons.amod_pk(_pk_lin, _pk_nl, a)(COSMO, k, z)[1, 10])(0.8)
    np.testing.assert_allclose(g, nl[1, 10] - lin[1, 10], rtol=1e-10)


def test_suppressed_pk_multiplies():
    k = jnp.geomspace(0.01, 5.0, 7)
    z = jnp.array([0.3])
    supp = lambda c, k, z: 1.0 - 0.1 * jnp.tanh(k)[None, :]
    np.testing.assert_allclose(
        baryons.suppressed_pk(_pk_nl, supp)(COSMO, k, z), _pk_nl(COSMO, k, z) * (1 - 0.1 * np.tanh(k)), rtol=1e-12
    )


def test_suppress_shells_sets_auto_spectra():
    rng = np.random.default_rng(0)
    lmax, n = 24, 3
    ell, _ = sht.alm_ell_m(lmax)
    alm = jnp.asarray((rng.normal(size=(n, sht.nalm(lmax))) + 1j * rng.normal(size=(n, sht.nalm(lmax)))) / (ell + 2.0))
    den = rng.uniform(1.0, 2.0, (n, lmax + 1))
    num = den * rng.uniform(0.7, 1.0, (n, lmax + 1))
    out = baryons.suppress_shells(alm, num, den)
    ratio = sht.alm2cl(out, lmax=lmax) / sht.alm2cl(alm, lmax=lmax)
    np.testing.assert_allclose(ratio, num / den, rtol=1e-12)


@pytest.mark.skipif(not (BCEMU_DIR / "BCemu2025_meta.json").exists(), reason="BCemu2025 weights not found")
def test_bcemu_limits_units_and_gradient():
    pytest.importorskip("msgpack")
    emu = baryons.load_bcemu(BCEMU_DIR)
    z = jnp.array([0.0, 0.7, 3.5])
    k_h = jnp.geomspace(1e-3, 20.0, 50)
    s1 = baryons.bcemu_suppression(emu, FID, k_h, z, h=1.0)
    s2 = baryons.bcemu_suppression(emu, FID, 0.674 * k_h, z, h=0.674)
    np.testing.assert_allclose(s1, s2, rtol=1e-12)
    assert np.allclose(s1[:, 0], 1.0)
    np.testing.assert_allclose(s1[2], baryons.bcemu_suppression(emu, FID, k_h, jnp.array([3.04]), h=1.0)[0])

    f = lambda t: baryons.bcemu_suppression(emu, FID.at[1].add(t), k_h, z[1:2], h=1.0)[0, 40]
    fd = (f(1e-5) - f(-1e-5)) / 2e-5
    np.testing.assert_allclose(jax.grad(f)(0.0), fd, rtol=1e-5)


def test_diffuse_electron_shells_filter():
    """With b1 = 0 the electrons are the matter through the Lorentzian; b1 adds the advected linear shell."""
    nside, lmax = 16, 31
    rng = np.random.default_rng(0)
    m = rng.standard_normal((2, 12 * nside**2))
    lin = rng.standard_normal((2, 12 * nside**2))
    basis = {"1": jnp.asarray(1.0 + m), "delta": jnp.asarray(lin)}
    edges = [100.0, 300.0, 900.0]
    cf2 = 400.0
    out = baryons.diffuse_electron_shells(basis, 0.0, cf2, edges, lmax=lmax)
    ell = np.arange(lmax + 1)
    for s in range(2):
        a_in = sht.map2alm(jnp.asarray(m[s]), lmax)
        a_out = sht.map2alm(out[s], lmax)
        ratio = np.asarray(sht.alm2cl(a_out, a_in) / sht.alm2cl(a_in))
        # the Lorentzian averaged over the shell volume, in closed form
        a = np.sqrt(cf2) * (ell + 0.5)
        g = lambda c: c**3 / 3 - a**2 * c + a**3 * np.arctan(c / a)  # noqa: E731
        expect = (g(edges[s + 1]) - g(edges[s])) / ((edges[s + 1] ** 3 - edges[s] ** 3) / 3)
        np.testing.assert_allclose(ratio, expect, rtol=1e-4)  # HEALPix quadrature of the second map2alm
    both = baryons.diffuse_electron_shells(basis, 0.7, cf2, edges, lmax=lmax)
    band = np.asarray(sht.alm2map(sht.map2alm(jnp.asarray(lin[0]), lmax), nside, lmax=lmax))
    np.testing.assert_allclose(both[0] - out[0], 0.7 * band, atol=1e-8)
