"""Tests for SuperEasy massive neutrino linear response in `narcissus.fields.nbody`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import nbody
import pytest

pytestmark = pytest.mark.decision("lightcone_engine.nbody_neutrino_response")

jax.config.update("jax_enable_x64", True)


def test_supereasy_limits():
    cosmo0 = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.6766, m_nu=0.0)
    k = jnp.geomspace(1e-5, 10.0, 64)
    assert np.allclose(np.asarray(nbody.supereasy_factor(k, 1.0, cosmo0)), 1.0, atol=1e-15)

    mnu = 0.30
    cosmo = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.6766, m_nu=mnu)
    f_nu = (mnu / 93.14) / (0.31 * 0.6766**2)
    s_lo = float(nbody.supereasy_factor(jnp.array(1e-7), 1.0, cosmo, num_massive_neutrinos=3))
    s_hi = float(nbody.supereasy_factor(jnp.array(1e3), 1.0, cosmo, num_massive_neutrinos=3))
    s_zero = float(nbody.supereasy_factor(jnp.array(0.0), 1.0, cosmo, num_massive_neutrinos=3))
    assert np.isclose(s_lo, 1.0, atol=1e-7)
    assert np.isclose(s_zero, 1.0, atol=1e-15)
    assert np.isclose(s_hi, 1.0 - f_nu, atol=1e-7)

    # Degenerate 3 species matches explicit equal mass_fractions
    s3 = nbody.supereasy_factor(k, 0.5, cosmo, num_massive_neutrinos=3)
    sf = nbody.supereasy_factor(k, 0.5, cosmo, mass_fractions=[1.0, 1.0, 1.0])
    assert np.allclose(np.asarray(s3), np.asarray(sf), atol=1e-15)


def test_pm_particles_massless_unchanged():
    cosmo0 = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.6766, m_nu=0.0)
    cosmo_nu = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.6766, m_nu=0.30)
    n, box = 8, 200.0
    delta = 0.05 * jax.random.normal(jax.random.key(0), (n, n, n), dtype=jnp.float64)
    x0, p0 = nbody.pm_particles(cosmo0, delta, box_size=box, a_init=0.2, n_steps=3, mesh_factor=1)
    x_off, p_off = nbody.pm_particles(
        cosmo_nu, delta, box_size=box, a_init=0.2, n_steps=3, mesh_factor=1, neutrinos=False
    )
    x_on, _ = nbody.pm_particles(
        cosmo_nu, delta, box_size=box, a_init=0.2, n_steps=3, mesh_factor=1, neutrinos=True
    )
    assert np.allclose(np.asarray(x0), np.asarray(x_off), atol=1e-15)
    assert np.allclose(np.asarray(p0), np.asarray(p_off), atol=1e-15)
    # Massive neutrinos suppress growth on small scales (displacement norm strictly smaller)
    assert float(jnp.std(x_on - nbody._lattice(n, box, jnp.float64).reshape(-1, 3))) < float(
        jnp.std(x0 - nbody._lattice(n, box, jnp.float64).reshape(-1, 3))
    )


def test_pm_force_and_particles_grad_wrt_mnu():
    n, box = 8, 150.0
    k1, k2 = jax.random.split(jax.random.key(1))
    delta = 0.1 * jax.random.normal(k1, (n, n, n), dtype=jnp.float64)
    w = jax.random.normal(k2, (n**3, 3), dtype=jnp.float64)

    def loss(m_nu):
        cosmo = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.6766, m_nu=m_nu)
        x, _ = nbody.pm_particles(
            cosmo, delta, box_size=box, a_init=0.2, n_steps=3, mesh_factor=1, num_massive_neutrinos=3
        )
        return jnp.sum(x * w)

    for m0 in (0.15, 0.30):
        ad = float(jax.grad(loss)(m0))
        eps = 1e-5
        fd = (float(loss(m0 + eps)) - float(loss(m0 - eps))) / (2.0 * eps)
        assert np.isclose(ad, fd, rtol=1e-5, atol=1e-10), f"m_nu={m0}: ad={ad}, fd={fd}"

    # Gradient wrt m_nu at m_nu=0 is finite and matches one-sided FD
    ad0 = float(jax.grad(loss)(0.0))
    eps = 1e-5
    fd0 = (float(loss(eps)) - float(loss(0.0))) / eps
    assert np.isfinite(ad0)
    assert np.isclose(ad0, fd0, rtol=1e-3, atol=1e-10), f"m_nu=0: ad={ad0}, fd={fd0}"
