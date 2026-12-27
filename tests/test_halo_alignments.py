"""Tests for halo-based intrinsic alignments (`narcissus.galaxies.halo_alignments`) and infusion IA."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.fields import alignments, sht
from narcissus.galaxies import catalog
from narcissus.galaxies import halo_alignments as ha
import pytest

pytestmark = pytest.mark.decision("astrophysics_and_cmb.ia_field_model")

jax.config.update("jax_enable_x64", True)


def _fd(f, x, h=1e-6):
    return (f(x + h) - f(x - h)) / (2 * h)


def test_projection_at_equator_gives_axis_ratio():
    # At (ra, dec) = (0, 0): east = y, north = z. Axes a along y, b along z (squared in the tensor).
    a, b = 2.0, 1.0
    inertia = jnp.array([[0.3, a * a, b * b, 0.0, 0.0, 0.0]])
    e1, e2 = ha.project_inertia_tensor(jnp.zeros(1), jnp.zeros(1), inertia)
    np.testing.assert_allclose(e1, (a - b) / (a + b), atol=1e-14)
    np.testing.assert_allclose(e2, 0.0, atol=1e-14)
    # Rotating the major axis to north flips the sign of e1.
    inertia = jnp.array([[0.3, b * b, a * a, 0.0, 0.0, 0.0]])
    e1, _ = ha.project_inertia_tensor(jnp.zeros(1), jnp.zeros(1), inertia)
    np.testing.assert_allclose(e1, -(a - b) / (a + b), atol=1e-14)


def test_occupation_matches_target_and_gradients():
    rng = np.random.default_rng(1)
    lgm = jnp.asarray(rng.uniform(11.5, 14.5, 4000))
    target, f_sat = 2500.0, 0.25
    p_cen, n_sat, _, hosted = ha.occupation(lgm, target, f_sat)
    np.testing.assert_allclose(jnp.sum(p_cen), (1 - f_sat) * target, rtol=1e-10)
    np.testing.assert_allclose(jnp.sum(n_sat), f_sat * target, rtol=1e-10)
    np.testing.assert_allclose(hosted, 1.0, rtol=1e-10)

    def total_sat_heavy(fs):
        p, n, _, _ = ha.occupation(lgm, target, fs)
        return jnp.sum(n * lgm) + jnp.sum(p * lgm)

    g = jax.grad(total_sat_heavy)(f_sat)
    np.testing.assert_allclose(g, _fd(total_sat_heavy, f_sat), rtol=1e-5)

    def threshold(t):
        return ha.occupation(lgm, t, f_sat)[2]

    np.testing.assert_allclose(jax.grad(threshold)(target), _fd(threshold, target, 1e-2), rtol=1e-5)


def test_occupation_cap_lowers_hosted_fraction():
    lgm = jnp.linspace(11.0, 14.0, 100)
    p_cen, _, _, hosted = ha.occupation(lgm, 1000.0, 0.2, cap=0.98)
    np.testing.assert_allclose(jnp.sum(p_cen), 98.0, rtol=1e-8)
    assert hosted < 0.2


def test_projected_nfw_radius_cdf_and_gradient():
    c = jnp.array([2.0, 5.0, 12.0])
    u = jnp.array([0.1, 0.5, 0.9])
    r = ha.projected_nfw_radius(c, u)
    cdf = ha._nfw_enclosed(c * r) / ha._nfw_enclosed(c)
    np.testing.assert_allclose(cdf, u, atol=1e-13)

    def r_of_c(cc):
        return ha.projected_nfw_radius(cc, 0.5)

    np.testing.assert_allclose(jax.grad(r_of_c)(5.0), _fd(r_of_c, 5.0), rtol=1e-6)
    # Higher concentration puts the median closer in.
    assert r[0] > ha.projected_nfw_radius(12.0, 0.1)


def test_radial_unit_orientation():
    # A satellite due east of its host is radially aligned along east-west: e1 = +1.
    e1, e2 = ha.satellite_radial_unit(jnp.array([1.0]), jnp.array([0.0]), jnp.array([0.0]), jnp.array([0.0]))
    np.testing.assert_allclose([e1[0], e2[0]], [1.0, 0.0], atol=1e-12)
    # Due north: e1 = -1. North-east: e2 = +1.
    e1, e2 = ha.satellite_radial_unit(jnp.array([0.0]), jnp.array([1.0]), jnp.array([0.0]), jnp.array([0.0]))
    np.testing.assert_allclose([e1[0], e2[0]], [-1.0, 0.0], atol=1e-12)
    d = 1e-3
    e1, e2 = ha.satellite_radial_unit(jnp.array([d]), jnp.array([d]), jnp.array([0.0]), jnp.array([0.0]))
    np.testing.assert_allclose([e1[0], e2[0]], [0.0, 1.0], atol=1e-6)


def test_place_satellites_lands_at_drawn_radius():
    n = 200
    rng = np.random.default_rng(2)
    chi, r200 = 1500.0, 1.0
    ra, dec, e1, e2 = ha.place_satellites(
        jnp.full(n, 30.0), jnp.full(n, 10.0), jnp.full(n, chi), jnp.full(n, r200), jnp.full(n, 5.0),
        jnp.zeros(n), jnp.zeros(n), jnp.asarray(rng.uniform(size=n)), jnp.asarray(rng.uniform(size=n)),
    )
    np.testing.assert_allclose(e1**2 + e2**2, 1.0, atol=1e-10)
    v = np.stack(ha._east_north(ra, dec)[0])
    h = np.stack(ha._east_north(jnp.array([30.0]), jnp.array([10.0]))[0])
    sep = np.arccos(np.clip((v * h).sum(0), -1, 1)) * chi
    r = ha.projected_nfw_radius(5.0, jnp.asarray(rng.uniform(size=n)))  # same distribution, not same draws
    assert sep.max() <= r200 * (1 + 1e-9)
    assert abs(np.median(sep) - np.median(np.asarray(r))) < 0.1


def test_tidal_central_unit_mean_and_gradient():
    n = 200_000
    g1 = jnp.full(n, 0.6)
    g2 = jnp.full(n, -0.8)
    e, rho = 0.3, 0.4
    key = jax.random.PRNGKey(0)
    u1, u2 = ha.tidal_central_unit(g1, g2, e, rho, key)
    t_hat = -(0.6 - 0.8j)
    np.testing.assert_allclose(np.mean(u1 + 1j * u2), e * rho * t_hat, atol=3e-3)
    np.testing.assert_allclose(np.hypot(u1, u2), e, atol=1e-12)

    def mean_e1(r):
        return jnp.mean(ha.tidal_central_unit(g1[:2000], g2[:2000], e, r, key)[0])

    np.testing.assert_allclose(jax.grad(mean_e1)(rho), _fd(mean_e1, rho), rtol=1e-6)


def test_halo_intrinsic_shear_gradients():
    rng = np.random.default_rng(3)
    n = 50
    z = jnp.asarray(rng.uniform(0.2, 1.2, n))
    central = rng.uniform(size=n) < 0.7
    u1, u2 = jnp.asarray(rng.normal(size=n)), jnp.asarray(rng.normal(size=n))
    delta = jnp.asarray(rng.normal(size=n))

    def f(params):
        a_c, a_s, eta, b = params
        g1, g2 = ha.halo_intrinsic_shear(z, central, u1, u2, delta, a_c=a_c, a_s=a_s, eta_c=eta, b_s=b)
        return jnp.sum(g1 * jnp.arange(n)) + jnp.sum(g2**2)

    p = jnp.array([1.2, 0.03, 0.7, 0.4])
    grad = jax.grad(f)(p)
    for i in range(4):
        dp = jnp.zeros(4).at[i].set(1e-6)
        np.testing.assert_allclose(grad[i], (f(p + dp) - f(p - dp)) / 2e-6, rtol=1e-6)


def test_infusion_reduces_to_nla_and_tt_identity():
    rng = np.random.default_rng(4)
    delta = jnp.asarray(rng.normal(size=(3, 100)))
    shear = jnp.asarray(rng.normal(size=(3, 2, 100)))
    c1 = jnp.array([0.1, 0.2, 0.3])
    zero = jnp.zeros(3)
    np.testing.assert_allclose(
        alignments.infusion_intrinsic_shear(delta, shear, c1, zero, zero), c1[:, None, None] * shear, atol=1e-15
    )
    c2 = jnp.array([0.6, 0.3, 0.9])
    np.testing.assert_allclose(
        alignments.infusion_intrinsic_shear(delta, shear, zero, zero, c2),
        alignments.infusion_intrinsic_shear(delta, shear, zero, c2 / 3.0, zero),
        atol=1e-15,
    )
    w = jnp.asarray(rng.uniform(size=(2, 3)))
    out = alignments.infusion_intrinsic_shear(delta, shear, c1, c2, zero, weights=w)
    assert out.shape == (2, 2, 100)
    assert math.isfinite(float(jax.grad(lambda c: jnp.sum(alignments.infusion_intrinsic_shear(delta, shear, c, c2, zero)))(c1)[0]))


def test_lensing_is_tangential_and_template_is_radial():
    """Lensing shear around a mass and the radial template have opposite signs in one convention.

    A convergence blob sits at the north pole; 3 deg south of it the radial direction is north-south,
    so the radial template is u = (-1, 0) and tangential lensing shear has gamma1 > 0.
    """
    from narcissus.fields import lensing, sht

    lmax = 256
    ell, m = sht.alm_ell_m(lmax)
    sigma = np.radians(1.0)
    kappa_lm = np.where(m == 0, np.sqrt((2 * ell + 1) / (4 * np.pi)) * np.exp(-0.5 * ell * (ell + 1) * sigma**2), 0.0)
    shear = lensing.kappa_alm_to_shear_alm(jnp.asarray(kappa_lm + 0j))
    g = sht.synthesis_points(shear, jnp.array([0.0]), jnp.array([87.0]), lmax, spin=2)
    u1, u2 = ha.satellite_radial_unit(jnp.array([0.0]), jnp.array([87.0]), jnp.array([0.0]), jnp.array([90.0]))
    np.testing.assert_allclose([u1[0], u2[0]], [-1.0, 0.0], atol=1e-12)
    assert g[0, 0] > 0 and abs(g[1, 0]) < 1e-6 * abs(g[0, 0])


@pytest.mark.parametrize("spin2", ["IAU", "HEALPix"])
def test_painted_satellites_point_at_their_hosts(spin2):
    """In the catalogue, a satellite's position angle is the direction of its host, whichever convention it is written in."""
    rng = np.random.default_rng(8)
    n, lmax = 200, 8
    host_ra, host_dec = rng.uniform(0.0, 360.0, n), rng.uniform(-60.0, 60.0, n)
    angle, d = rng.uniform(0.0, 2 * np.pi, n), 1e-3
    east, north = np.cos(angle), np.sin(angle)
    ra, dec = host_ra + d * east / np.cos(np.radians(host_dec)), host_dec + d * north
    unit = ha.satellite_radial_unit(ra, dec, host_ra, host_dec)
    zero = jnp.zeros((1, sht.nalm(lmax)), dtype=complex)
    cat = catalog.paint_sources(ra, dec, np.zeros(n), kappa_alm=zero, key=jax.random.key(0), spin2=spin2,
                                intrinsic_shear=ha.halo_intrinsic_shear(np.zeros(n), np.zeros(n, bool), *unit, a_c=0.0, a_s=0.1))
    along_ra = -east if spin2 == "IAU" else east  # GalSim's sky frame has its first axis to the west
    np.testing.assert_allclose(np.asarray(cat.e1) + 1j * np.asarray(cat.e2), 0.1 * (along_ra + 1j * north) ** 2, atol=1e-4)
