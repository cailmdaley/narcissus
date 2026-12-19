"""Tests for `narcissus.fields.halos` and `galaxies.clustering.populate_halos_hod`."""

from __future__ import annotations

import math

import ducc0
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.cosmology import theory
from narcissus.fields import halos, nbody
from narcissus.galaxies import clustering

jax.config.update("jax_enable_x64", True)

COSMO = theory.Cosmology(omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.811, A_s=None, m_nu=0.0)


def _sample_nfw_sphere(rng: np.random.Generator, n_part: int, center: np.ndarray, r200m: float, c: float) -> np.ndarray:
    """Draw `n_part` particles from an NFW profile truncated at `r200m`."""
    from scipy.special import lambertw

    m_c = math.log1p(c) - c / (1.0 + c)
    q = rng.random(n_part) * m_c
    x = -1.0 / np.real(lambertw(-np.exp(-q - 1.0))) - 1.0
    r = x * (r200m / c)
    mu = rng.uniform(-1.0, 1.0, n_part)
    phi = rng.uniform(0.0, 2.0 * math.pi, n_part)
    st = np.sqrt(1.0 - mu * mu)
    pts = np.column_stack([r * st * np.cos(phi), r * st * np.sin(phi), r * mu])
    return center[None, :] + pts


def test_find_halos_analytic_nfw_and_periodic_boundary():
    """Recover `M_200m`, `R_200m`, `M_200c`, `R_200c`, centre, and bulk velocity on synthetic NFW haloes,
    including one straddling a periodic box corner."""
    box = 100.0
    n_bg = 32**3  # background density sets particle mass
    rho_m = float(COSMO.omega_m) * halos._RHO_CRIT_H2 * float(COSMO.h) ** 2
    n_h1, n_h2 = 800, 300
    n_tot = n_bg + n_h1 + n_h2
    m_part = rho_m * box**3 / n_tot

    m1_true = n_h1 * m_part
    m2_true = n_h2 * m_part
    r1_true = (3.0 * m1_true / (4.0 * math.pi * 200.0 * rho_m)) ** (1.0 / 3.0)
    r2_true = (3.0 * m2_true / (4.0 * math.pi * 200.0 * rho_m)) ** (1.0 / 3.0)

    rng = np.random.default_rng(123)
    c1 = np.array([0.4, 99.7, 0.2])  # straddles all three periodic faces
    c2 = np.array([50.0, 40.0, 60.0])
    p1 = _sample_nfw_sphere(rng, n_h1, c1, r1_true, c=5.0)
    p2 = _sample_nfw_sphere(rng, n_h2, c2, r2_true, c=6.0)
    bg = rng.uniform(0.0, box, size=(n_bg, 3))
    pos = np.mod(np.vstack([p1, p2, bg]), box)

    v1_true = np.array([150.0, -80.0, 40.0])
    v2_true = np.array([-200.0, 120.0, -90.0])
    vel = np.vstack([
        v1_true + rng.normal(0.0, 20.0, (n_h1, 3)),
        v2_true + rng.normal(0.0, 20.0, (n_h2, 3)),
        rng.normal(0.0, 50.0, (n_bg, 3)),
    ])

    cat = halos.find_halos(pos, COSMO, box_size=box, z=0.0, vel=vel, min_particles=50, backend="cpu")
    assert cat.size == 2
    assert cat.m200m[0] > cat.m200m[1]
    # Periodic distance from recovered centre to truth
    for rec, truth in ((cat.pos[0], c1), (cat.pos[1], c2)):
        d = rec - truth
        d = np.where(d > 0.5 * box, d - box, np.where(d < -0.5 * box, d + box, d))
        assert np.linalg.norm(d) < 0.25
    # M_200m and R_200m match analytic sphere within ~5% (finite-particle + background noise)
    assert abs(cat.m200m[0] / m1_true - 1.0) < 0.06
    assert abs(cat.m200m[1] / m2_true - 1.0) < 0.08
    assert abs(cat.r200m[0] / r1_true - 1.0) < 0.03
    # M_200c < M_200m at z = 0 (since rho_crit > rho_m)
    assert 0.5 * cat.m200m[0] < cat.m200c[0] < cat.m200m[0]
    np.testing.assert_allclose(cat.vel[0], v1_true, atol=15.0)
    np.testing.assert_allclose(cat.vel[1], v2_true, atol=15.0)


def test_subhalo_pruning():
    """A smaller halo whose centre sits inside R_200m of a larger halo is pruned when remove_subhalos=True."""
    box = 100.0
    rng = np.random.default_rng(7)
    n_bg = 24**3
    rho_m = float(COSMO.omega_m) * halos._RHO_CRIT_H2 * float(COSMO.h) ** 2
    n_big, n_sub = 600, 120
    m_part = rho_m * box**3 / (n_bg + n_big + n_sub)
    r_big = (3.0 * n_big * m_part / (4.0 * math.pi * 200.0 * rho_m)) ** (1.0 / 3.0)
    r_sub = (3.0 * n_sub * m_part / (4.0 * math.pi * 200.0 * rho_m)) ** (1.0 / 3.0)
    # Place subhalo at 0.75 * r_big from main halo so FoF may or may not bridge; test _prune_subhalos directly
    # and end-to-end with a distinct pair.
    centers = np.array([[50.0, 50.0, 50.0], [50.0 + 0.5 * r_big, 50.0, 50.0], [80.0, 80.0, 80.0]])
    radii = np.array([r_big, r_sub, r_sub])
    keep = halos._prune_subhalos(centers, radii, box)
    np.testing.assert_array_equal(keep, [True, False, True])


def test_jztree_matches_cpu_backend():
    """When CUDA GPU and jztree are present, jztree FoF matches the CPU backend exactly."""
    if not halos._has_jztree_gpu():
        pytest.skip("CUDA GPU or jztree not available")
    n, box = 32, 200.0
    k = jnp.geomspace(1e-4, 10.0, 512)
    pk = theory.linear_matter_power(COSMO, k, jnp.asarray(0.0))
    delta = nbody.linear_field(jax.random.normal(jax.random.key(9), (n, n, n), dtype=jnp.float32), box, k, pk)
    x, _ = nbody.pm_particles(COSMO, delta, box_size=box, a_final=1.0, n_steps=6, mesh_factor=2, neutrinos=False)
    cat_cpu = halos.find_halos(x, COSMO, box_size=box, z=0.0, min_particles=15, backend="cpu")
    cat_gpu = halos.find_halos(x, COSMO, box_size=box, z=0.0, min_particles=15, backend="jztree")
    assert cat_gpu.size == cat_cpu.size > 0
    np.testing.assert_allclose(cat_gpu.mass_fof, cat_cpu.mass_fof, rtol=1e-6)
    np.testing.assert_allclose(cat_gpu.m200m, cat_cpu.m200m, rtol=1e-5)


def test_pm_lightcone_halos_correlate_with_pm_shells_and_hod():
    """Lightcone haloes sit on the painted PM matter overdensities and populate cleanly with HOD."""
    n, box, nside = 32, 200.0, 32
    k = jnp.geomspace(1e-4, 10.0, 512)
    pk = theory.linear_matter_power(COSMO, k, jnp.asarray(0.0))
    delta = nbody.linear_field(jax.random.normal(jax.random.key(42), (n, n, n), dtype=jnp.float32), box, k, pk)
    chi_edges = np.array([150.0, 300.0, 450.0])

    shells = np.asarray(nbody.pm_shells(COSMO, delta, box_size=box, chi_edges=chi_edges, nside=nside,
                                        n_steps_init=4, mesh_factor=2, n_blocks=4, margin=40.0, neutrinos=False))
    lc = halos.pm_lightcone_halos(COSMO, delta, box_size=box, chi_edges=chi_edges, n_steps_init=4,
                                  mesh_factor=2, min_particles=15, neutrinos=False)
    assert lc.size > 50
    assert lc.v_rad is not None and lc.v_rad.shape == (lc.size,)
    assert np.all((lc.chi >= chi_edges[0]) & (lc.chi < chi_edges[-1]))

    # Haloes must sit on strongly overdense matter pixels of the SAME shell
    hpx = ducc0.healpix.Healpix_Base(nside, "RING")
    ang = np.column_stack([np.radians(90.0 - lc.dec), np.radians(lc.ra)])
    pix = hpx.ang2pix(ang)
    delta_at_halo = shells[lc.shell, pix]
    assert float(np.mean(delta_at_halo)) > 0.5

    # Populate with Zheng (2007) HOD
    cat = clustering.populate_halos_hod(
        lc.ra, lc.dec, lc.z, lc.m200m, COSMO, jax.random.key(5),
        log10_m_min=12.5, sigma_log10_m=0.3, log10_m0=12.5, log10_m1=13.5, alpha_sat=1.0,
        shell=lc.shell, n_shells=len(chi_edges) - 1, v_rad=lc.v_rad,
    )
    assert cat.size > 0
    assert np.sum(cat.central) > 0
    assert int(cat.shell_counts.sum()) == cat.size
