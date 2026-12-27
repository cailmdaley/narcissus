"""Tests for multi-plane ray tracing on the sphere and lensing deflection of positions."""

from __future__ import annotations

import ducc0
import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.fields import lensing, raytrace, sht

pytestmark = [pytest.mark.decision("lightcone_engine.lensing_transport"), pytest.mark.decision("spin2_convention")]

jax.config.update("jax_enable_x64", True)

NSIDE = 32
LMAX = 2 * NSIDE


def _random_alm(rng, lmax, slope=2.5):
    ell, m = sht.alm_ell_m(lmax)
    alm = (rng.normal(size=ell.size) + 1j * rng.normal(size=ell.size)) / (1.0 + ell) ** slope
    alm[m == 0] = alm[m == 0].real * np.sqrt(2.0)
    alm[ell < 2] = 0.0
    return alm


def _kappa_alm(rng, rms):
    """Random convergence `alm` with pixel rms `rms` at `NSIDE`."""
    alm = _random_alm(rng, LMAX)
    return alm * rms / hp.alm2map(alm, NSIDE, lmax=LMAX).std()


def _shells(n_shells=4, rms=1.0, seed=0):
    """Random band-limited HEALPix shells and a simple flat geometry in units of c / H0."""
    rng = np.random.default_rng(seed)
    maps = []
    for _ in range(n_shells):
        m = hp.alm2map(_random_alm(rng, LMAX), NSIDE, lmax=LMAX)
        maps.append(rms * m / m.std())
    chi = np.linspace(0.15, 0.6, n_shells)
    z_eff = chi * (1.0 + 0.5 * chi)
    h_over_h0 = np.sqrt(0.3 * (1.0 + z_eff) ** 3 + 0.7)
    w_lens = 0.15 * h_over_h0
    return np.asarray(maps), z_eff, w_lens, chi, h_over_h0


@pytest.mark.parametrize("spin", [0, 1, 2])
def test_field_position_derivative_matches_finite_differences(spin):
    rng = np.random.default_rng(1)
    ncomp = 1 if spin == 0 else 2
    alm2 = jnp.asarray(np.stack([_random_alm(rng, LMAX) for _ in range(ncomp)]))
    loc = jnp.asarray(np.stack([rng.uniform(0.2, 2.9, 40), rng.uniform(0.0, 2 * np.pi, 40)], -1))
    d_loc = jnp.asarray(rng.normal(size=loc.shape))
    f = lambda x: raytrace._field(alm2, x, spin, LMAX, 1e-12, 1)
    _, jvp = jax.jvp(f, (loc,), (d_loc,))
    h = 1e-6
    fd = (f(loc + h * d_loc) - f(loc - h * d_loc)) / (2 * h)
    assert np.max(np.abs(jvp - fd)) < 1e-6 * np.max(np.abs(fd))


def test_born_limit_matches_born_weights_and_shear():
    deltas, z_eff, w_lens, chi, h_over_h0 = _shells()
    scale = 1e-6
    chi_src = np.array([0.1, 0.4, 0.65])
    res = raytrace.raytrace(scale * deltas, z_eff, w_lens, chi, h_over_h0, 0.3, chi_src, lmax=LMAX)
    w = lensing.born_weights(chi_src, z_eff, w_lens, chi, h_over_h0, 0.3, quadrature=False)
    for i in range(chi_src.size):
        kappa_alm = lensing.kappa_to_alm(jnp.tensordot(w[i], deltas, axes=1), lmax=LMAX)
        kappa = sht.alm2map(kappa_alm, NSIDE, lmax=LMAX)
        gamma = sht.alm2map(lensing.kappa_alm_to_shear_alm(kappa_alm, lmax=LMAX), NSIDE, lmax=LMAX, spin=2)
        norm = max(float(np.max(np.abs(kappa))), 1e-30)
        assert np.max(np.abs(res.kappa[i] / scale - kappa)) < 1e-4 * norm + 1e-12
        assert np.max(np.abs(res.gamma1[i] / scale - gamma[0])) < 1e-4 * norm + 1e-12
        assert np.max(np.abs(res.gamma2[i] / scale - gamma[1])) < 1e-4 * norm + 1e-12
        assert np.max(np.abs(res.omega[i] / scale)) < 1e-4 * norm + 1e-12
    assert np.all(res.kappa[0] == 0.0)


def test_single_plane_is_exact_and_deflects_like_deflect():
    deltas, z_eff, w_lens, chi, h_over_h0 = _shells(n_shells=1, rms=30.0)
    chi_src = np.array([0.5])
    res = raytrace.raytrace(deltas, z_eff, w_lens, chi, h_over_h0, 0.3, chi_src, lmax=LMAX)
    w = lensing.born_weights(chi_src, z_eff, w_lens, chi, h_over_h0, 0.3, quadrature=False)
    kappa_alm = lensing.kappa_to_alm(w[0, 0] * deltas[0], lmax=LMAX)
    kappa = sht.alm2map(kappa_alm, NSIDE, lmax=LMAX)
    assert float(np.std(kappa)) > 0.02
    np.testing.assert_allclose(res.kappa[0], kappa, atol=1e-9)
    np.testing.assert_allclose(res.omega[0], 0.0, atol=1e-9)
    theta, phi = hp.pix2ang(NSIDE, np.arange(hp.nside2npix(NSIDE)))
    ra_s, dec_s = raytrace.deflect(np.rad2deg(phi), 90.0 - np.rad2deg(theta), kappa_alm, epsilon=1e-12)
    np.testing.assert_allclose(res.dec[0], dec_s, atol=1e-9)
    np.testing.assert_allclose(np.cos(np.deg2rad(res.ra[0] - ra_s)), 1.0, atol=1e-12)


def _rz(a):
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


def _ry(a):
    return np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])


def test_rotation_invariance_of_scalars():
    """Rotating the sky and the rays together leaves kappa and omega unchanged (frames, poles, phi wrap)."""
    _, z_eff, w_lens, chi, h_over_h0 = _shells()
    chi_src = np.array([0.7])
    rng = np.random.default_rng(3)
    alms = [_kappa_alm(rng, 20.0) for _ in range(4)]
    psi, theta, phi = 0.3, 1.1, 0.7
    rot = _rz(phi) @ _ry(theta) @ _rz(psi)
    alms_r = [ducc0.sht.rotate_alm(a, LMAX, psi, theta, phi) for a in alms]
    n = rng.normal(size=(300, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n_r = n @ rot.T
    to_radec = lambda v: (np.rad2deg(np.arctan2(v[:, 1], v[:, 0])) % 360.0, np.rad2deg(np.arcsin(v[:, 2])))
    ra, dec = to_radec(n)
    ra_r, dec_r = to_radec(n_r)
    f = np.asarray(sht.synthesis_points(jnp.asarray(alms[0]), ra, dec, LMAX, epsilon=1e-12))
    f_r = np.asarray(sht.synthesis_points(jnp.asarray(alms_r[0]), ra_r, dec_r, LMAX, epsilon=1e-12))
    np.testing.assert_allclose(f_r, f, atol=1e-9 * np.max(np.abs(f)))

    def trace(alm_list, ra_, dec_):
        maps = np.asarray([hp.alm2map(a, 4 * NSIDE, lmax=LMAX) for a in alm_list])
        return raytrace.raytrace(maps, z_eff, w_lens, chi, h_over_h0, 0.3, chi_src,
                                 ra=ra_, dec=dec_, lmax=LMAX, epsilon=1e-12)

    res = trace(alms, ra, dec)
    res_r = trace(alms_r, ra_r, dec_r)
    assert float(np.std(res.kappa)) > 0.02
    assert float(np.std(res.omega)) > 1e-5
    np.testing.assert_allclose(res_r.kappa, res.kappa, atol=1e-5 * float(np.std(res.kappa)))
    np.testing.assert_allclose(res_r.omega, res.omega, atol=1e-4 * float(np.std(res.omega)))


def test_lens_positions_inverts_deflect():
    rng = np.random.default_rng(7)
    kappa_alm = jnp.asarray(_kappa_alm(rng, 0.05))
    ra = rng.uniform(0.0, 360.0, 200)
    dec = np.rad2deg(np.arcsin(rng.uniform(-0.99, 0.99, 200)))
    ra_o, dec_o = raytrace.lens_positions(ra, dec, kappa_alm, epsilon=1e-12, n_iter=8)
    ra_b, dec_b = raytrace.deflect(ra_o, dec_o, kappa_alm, epsilon=1e-12)
    assert np.max(np.abs(dec_o - dec)) > 1e-3
    np.testing.assert_allclose(dec_b, dec, atol=1e-9)
    np.testing.assert_allclose(np.cos(np.deg2rad(ra_b - ra)), 1.0, atol=1e-12)


def test_gradient_through_ray_positions_matches_finite_differences():
    deltas, z_eff, w_lens, chi, h_over_h0 = _shells(n_shells=3, rms=20.0, seed=11)
    chi_src = np.array([0.6])
    rng = np.random.default_rng(2)
    ra = rng.uniform(0.0, 360.0, 50)
    dec = np.rad2deg(np.arcsin(rng.uniform(-0.9, 0.9, 50)))

    def loss(amplitude, omega_m):
        r = raytrace.raytrace(
            amplitude * deltas, z_eff, w_lens, chi, h_over_h0, omega_m, chi_src,
            ra=ra, dec=dec, lmax=LMAX, epsilon=1e-12,
        )
        return jnp.sum(r.kappa**2) + jnp.sum(r.gamma1 * r.dec) + 1e3 * jnp.sum(r.omega)

    grad = jax.grad(loss, argnums=(0, 1))(1.0, 0.3)
    h = 1e-5
    fd_a = (loss(1.0 + h, 0.3) - loss(1.0 - h, 0.3)) / (2 * h)
    fd_m = (loss(1.0, 0.3 + h) - loss(1.0, 0.3 - h)) / (2 * h)
    np.testing.assert_allclose(grad[0], fd_a, rtol=1e-6)
    np.testing.assert_allclose(grad[1], fd_m, rtol=1e-6)


def test_source_bins_are_weighted_plane_averages():
    deltas, z_eff, w_lens, chi, h_over_h0 = _shells(rms=20.0, seed=4)
    chi_src = np.array([0.3, 0.5, 0.7])
    nz = np.array([[1.0, 2.0, 1.0], [0.0, 1.0, 3.0]])
    per_source = raytrace.raytrace(deltas, z_eff, w_lens, chi, h_over_h0, 0.3, chi_src, lmax=LMAX)
    bins = raytrace.raytrace(deltas, z_eff, w_lens, chi, h_over_h0, 0.3, chi_src, nz_weights=nz, lmax=LMAX)
    w = nz / nz.sum(axis=1, keepdims=True)
    for name in ("kappa", "gamma1", "gamma2", "omega"):
        np.testing.assert_allclose(getattr(bins, name), w @ np.asarray(getattr(per_source, name)), atol=1e-12)
    assert bins.ra is None and bins.dec is None


def test_undeflected_rays_keep_lens_lens_coupling_only():
    deltas, z_eff, w_lens, chi, h_over_h0 = _shells(rms=20.0, seed=6)
    chi_src = np.array([0.7])
    res = raytrace.raytrace(deltas, z_eff, w_lens, chi, h_over_h0, 0.3, chi_src, lmax=LMAX, deflect_rays=False)
    theta, phi = hp.pix2ang(NSIDE, np.arange(hp.nside2npix(NSIDE)))
    np.testing.assert_allclose(res.dec[0], 90.0 - np.rad2deg(theta), atol=1e-9)
    w = lensing.born_weights(chi_src, z_eff, w_lens, chi, h_over_h0, 0.3, quadrature=False)
    kappa_born = sht.alm2map(lensing.kappa_to_alm(jnp.tensordot(w[0], deltas, axes=1), lmax=LMAX), NSIDE, lmax=LMAX)
    full = raytrace.raytrace(deltas, z_eff, w_lens, chi, h_over_h0, 0.3, chi_src, lmax=LMAX)
    lens_lens = np.std(res.kappa[0] - kappa_born)
    assert float(np.std(res.omega)) > 1e-5
    assert 0.0 < lens_lens < np.std(full.kappa[0] - kappa_born)
    single = raytrace.raytrace(deltas[:1], z_eff[:1], w_lens[:1], chi[:1], h_over_h0[:1], 0.3, chi_src,
                               lmax=LMAX, deflect_rays=False)
    k1 = sht.alm2map(lensing.kappa_to_alm(w[0, 0] * deltas[0], lmax=LMAX), NSIDE, lmax=LMAX)
    np.testing.assert_allclose(single.kappa[0], k1, atol=1e-9)


def test_deflection_sign_against_a_dipole_plane():
    """A plane with convergence A cos(theta) has potential -A cos(theta) and deflection A sin(theta) e_theta.

    Sources behind it appear displaced away from the overdense pole: a ray seen at colatitude
    theta comes from theta - xi A sin(theta), with xi = D(chi_k, chi_s) / D(chi_s).
    """
    theta, _ = hp.pix2ang(NSIDE, np.arange(hp.nside2npix(NSIDE)))
    delta = np.cos(theta)[None, :]
    z_eff, chi, h_over_h0, w_lens = np.array([0.3]), np.array([0.3]), np.array([1.2]), np.array([0.15])
    chi_src = np.array([0.6])
    amplitude = float(raytrace._lens_plane_weights(z_eff, w_lens, chi, h_over_h0, 0.3)[0])
    xi = (chi_src[0] - chi[0]) / chi_src[0]
    theta_obs = np.deg2rad(np.array([10.0, 45.0, 80.0, 120.0, 170.0]))
    res = raytrace.raytrace(delta, z_eff, w_lens, chi, h_over_h0, 0.3, chi_src,
                            ra=np.full(5, 30.0), dec=90.0 - np.rad2deg(theta_obs), lmax=8, epsilon=1e-12)
    expected = theta_obs - xi * amplitude * np.sin(theta_obs)
    np.testing.assert_allclose(np.deg2rad(90.0 - res.dec[0]), expected, rtol=0, atol=1e-6 * xi * amplitude)
    np.testing.assert_allclose(res.ra[0], 30.0, atol=1e-9)
    np.testing.assert_allclose(res.kappa[0], xi * amplitude * np.cos(theta_obs), atol=1e-6 * xi * amplitude)


def test_rays_through_the_poles_continue_their_neighbours():
    """At a pole the fields are finite, those of rays 1e-4 deg away on the meridian phi = 0, and differentiable."""
    deltas, z_eff, w_lens, chi, h_over_h0 = _shells(rms=0.05)
    trace = lambda ra, dec: raytrace.raytrace(
        deltas, z_eff, w_lens, chi, h_over_h0, 0.3, np.array([0.65]), lmax=LMAX, ra=ra, dec=dec)
    zero = jnp.zeros(2)
    at, near = trace(zero, jnp.array([90.0, -90.0])), trace(zero, jnp.array([90.0 - 1e-4, -90.0 + 1e-4]))
    for name in ("kappa", "gamma1", "gamma2"):
        a, b = np.asarray(getattr(at, name)), np.asarray(getattr(near, name))
        assert np.all(np.isfinite(a)), name
        np.testing.assert_allclose(a, b, atol=1e-3 * float(np.std(np.asarray(at.kappa)) + 1e-3))
    theta, phi = jnp.array([0.0, 0.3]), jnp.zeros(2)
    grad = jax.grad(lambda t: jnp.sum(raytrace._angles(raytrace._unit_vector(t, phi))[0]))(theta)
    assert np.all(np.isfinite(grad))
