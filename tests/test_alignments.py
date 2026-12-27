"""Tests for intrinsic alignments on shells (`narcissus.fields.alignments`) and their painting."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import alignments, lensing, sht
from narcissus.galaxies import catalog, shapes
import pytest

pytestmark = pytest.mark.decision("astrophysics_and_cmb.ia_field_model")

jax.config.update("jax_enable_x64", True)

COSMO = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.81, A_s=None)
LMAX = 32


def _random_alm(rng: np.random.Generator, n: int, lmax: int = LMAX) -> jax.Array:
    ell, _ = sht.alm_ell_m(lmax)
    re = rng.standard_normal((n, sht.nalm(lmax)))
    im = rng.standard_normal((n, sht.nalm(lmax)))
    im[:, : lmax + 1] = 0.0
    return jnp.asarray((re + 1j * im) / (ell + 2.0) ** 1.5)


def _shells():
    return theory.linear_windows(np.linspace(0.0, 1.5, 7))


def _basis_cls(rng: np.random.Generator, n_shells: int, nl: int) -> dict[str, jax.Array]:
    """Arbitrary smooth basis spectra with neighbour-shell overlap."""
    ell = np.arange(nl)
    out = {}
    for i, name in enumerate(alignments._TATT_BASIS):
        amp = rng.uniform(0.5, 1.5, n_shells)
        m = np.zeros((n_shells, n_shells, nl))
        for s in range(n_shells):
            m[s, s] = amp[s] / (ell + 10.0) ** 1.2
            if s + 1 < n_shells:
                m[s, s + 1] = m[s + 1, s] = 0.25 * np.sqrt(amp[s] * amp[s + 1]) / (ell + 10.0) ** 1.2
        out[name] = jnp.asarray(m * (0.1 if "delta_" in name[:6] else 1.0))
    return out


def test_nla_amplitude_sign_growth_and_redshift_scaling():
    z = jnp.array([0.0, 0.5, 1.0])
    f = np.asarray(alignments.nla_amplitude(COSMO, z, a_ia=2.0))
    d = np.asarray(theory.linear_growth(COSMO, z))
    assert np.all(f < 0.0)
    np.testing.assert_allclose(f, -2.0 * theory.C1_RHO_CRIT * 0.31 / d, rtol=1e-12)
    f_eta = np.asarray(alignments.nla_amplitude(COSMO, z, a_ia=2.0, eta=1.5, z_pivot=0.5))
    np.testing.assert_allclose(f_eta / f, ((1.0 + np.asarray(z)) / 1.5) ** 1.5, rtol=1e-12)


def test_tatt_amplitudes_reduce_to_nla():
    z = jnp.linspace(0.1, 2.0, 5)
    c1, cd, c2 = alignments.tatt_amplitudes(COSMO, z, a1=0.8, bias_ta=1.5, a2=-1.0)
    np.testing.assert_allclose(c1, alignments.nla_amplitude(COSMO, z, a_ia=0.8), rtol=1e-12)
    np.testing.assert_allclose(cd, 1.5 * np.asarray(c1), rtol=1e-12)
    d = np.asarray(theory.linear_growth(COSMO, z))
    np.testing.assert_allclose(c2, -5.0 * theory.C1_RHO_CRIT * 0.31 / d**2, rtol=1e-12)


def _weights(shells, z, nz):
    return theory.partition_nz(z, nz, shells, method="restrict", normalize=True).T


def test_restricted_partition_sums_to_one_and_gradient():
    shells = _shells()
    z = np.linspace(0.0, 1.5, 301)
    nz = jnp.asarray(np.exp(-0.5 * ((z - 0.6) / 0.15) ** 2))
    w = np.asarray(_weights(shells, z, nz))
    assert w.shape == (len(shells),)
    np.testing.assert_allclose(w.sum(), 1.0, rtol=1e-12)
    assert np.argmax(w) == int(np.argmin([abs(s.zeff - 0.6) for s in shells]))
    w2 = _weights(shells, z, jnp.stack([nz, 2.0 * nz]))
    np.testing.assert_allclose(w2[0], w2[1], rtol=1e-12)

    pert = jnp.asarray(np.sin(7.0 * z) ** 2)
    f = lambda t: _weights(shells, z, nz + t * pert)[2]
    fd = (f(1e-5) - f(-1e-5)) / 2e-5
    np.testing.assert_allclose(jax.grad(f)(0.0), fd, rtol=1e-6)


def test_intrinsic_shear_alm_is_kaiser_squires_of_f_delta():
    rng = np.random.default_rng(0)
    delta = _random_alm(rng, 3)
    amp = jnp.array([-0.01, -0.02, -0.03])
    out = alignments.intrinsic_shear_alm(delta, amp)
    for s in range(3):
        ref = lensing.kappa_alm_to_shear_alm(amp[s] * delta[s], lmax=LMAX)
        np.testing.assert_allclose(out[s], ref, atol=1e-15)
    weights = jnp.array([[0.2, 0.5, 0.3], [0.0, 0.1, 0.9]])
    out_b = alignments.intrinsic_shear_alm(delta, amp, weights=weights)
    np.testing.assert_allclose(out_b, jnp.einsum("bs,sci->bci", weights, out), atol=1e-15)
    assert float(jnp.max(jnp.abs(out_b[:, 1]))) == 0.0


def test_tatt_without_quadratic_terms_is_nla():
    rng = np.random.default_rng(1)
    n = 6
    delta = _random_alm(rng, n)
    cls = jnp.asarray(np.eye(n)[:, :, None] / (np.arange(LMAX + 1) + 5.0))
    basis = _basis_cls(rng, n, LMAX + 1)
    c1 = jnp.linspace(-0.01, -0.02, n)
    zero = jnp.zeros(n)
    latents = jax.random.normal(jax.random.key(0), (2, n, (LMAX + 1) ** 2))
    out = alignments.tatt_intrinsic_shear_alm(delta, cls, basis, c1, zero, zero, latents)
    np.testing.assert_allclose(out, alignments.intrinsic_shear_alm(delta, c1), atol=1e-14)


def test_tatt_residual_spectra_and_gradient():
    rng = np.random.default_rng(2)
    n = 6
    cls = jnp.asarray(np.eye(n)[:, :, None] / (np.arange(LMAX + 1) + 5.0))
    basis = _basis_cls(rng, n, LMAX + 1)
    cd = jnp.full(n, -0.01)
    c2 = jnp.full(n, 0.02)
    a, f_e, f_b = alignments._tatt_split(cls, basis, cd, c2)
    _, _, f_b2 = alignments._tatt_split(cls, basis, jnp.zeros(n), c2)
    r_b2 = jnp.einsum("lij,lkj->ikl", f_b2, f_b2)
    np.testing.assert_allclose(r_b2[:, :, 10], 4e-4 * basis["c2_c2_bb"][:, :, 10], rtol=1e-8, atol=1e-16)

    delta = _random_alm(rng, n)
    latents = jax.random.normal(jax.random.key(3), (2, n, (LMAX + 1) ** 2))

    def power(scale):
        out = alignments.tatt_intrinsic_shear_alm(delta, cls, basis, cd, cd, scale * c2, latents)
        return jnp.sum(jnp.abs(out) ** 2)

    fd = (power(1.0 + 1e-6) - power(1.0 - 1e-6)) / 2e-6
    np.testing.assert_allclose(jax.grad(power)(1.0), fd, rtol=1e-5)


def test_correlated_alm_has_target_spectra():
    lmax = 300
    target = np.array([[2.0, 0.6], [0.6, 1.0]])
    factor = jnp.asarray(np.broadcast_to(np.linalg.cholesky(target), (lmax + 1, 2, 2)))
    latents = jax.random.normal(jax.random.key(7), (2, (lmax + 1) ** 2))
    alm = alignments._correlated_alm(factor, latents, lmax, jnp.float64)
    for i, j in ((0, 0), (1, 1), (0, 1)):
        cl = np.asarray(sht.alm2cl(alm[i], alm[j], lmax=lmax))[50:]
        np.testing.assert_allclose(cl.mean(), target[i, j], rtol=0.03, atol=0.02)


def test_intrinsic_shear_at_reads_each_galaxy_field():
    rng = np.random.default_rng(4)
    shear = jnp.stack([jnp.stack([a, jnp.zeros_like(a)]) for a in _random_alm(rng, 2)])
    ra = rng.uniform(0.0, 360.0, 50)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, 50)))
    index = rng.integers(0, 2, 50)
    amp = rng.uniform(0.5, 2.0, 50)
    g1, g2 = alignments.intrinsic_shear_at(ra, dec, shear, index=index, amplitude=amp)
    for f in range(2):
        sel = index == f
        ref = sht.synthesis_points(shear[f], ra[sel], dec[sel], LMAX, spin=2)
        np.testing.assert_allclose(g1[sel], amp[sel] * ref[0], rtol=1e-12)
        np.testing.assert_allclose(g2[sel], amp[sel] * ref[1], rtol=1e-12)


def test_paint_sources_adds_intrinsic_shear_before_lensing():
    rng = np.random.default_rng(5)
    n = 200
    ra = rng.uniform(0.0, 360.0, n)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))
    e_mod = rng.uniform(0.0, 0.4, n)
    kappa = _random_alm(rng, 1)[0] * 0.01
    ia = (jnp.asarray(rng.normal(0, 0.01, n)), jnp.asarray(rng.normal(0, 0.01, n)))
    angle = jnp.asarray(rng.uniform(0, 2 * np.pi, n))
    kw = dict(kappa_alm=kappa, rotation_angle=angle, spin2="IAU")
    base = catalog.paint_sources(ra, dec, e_mod, **kw)
    with_ia = catalog.paint_sources(ra, dec, e_mod, intrinsic_shear=ia, **kw)
    e1_int = base.e1_noise + ia[0]
    e2_int = base.e2_noise - ia[1]
    e1, e2 = shapes.compose_ellipticity(e1_int, e2_int, base.g1_true, base.g2_true)
    np.testing.assert_allclose(with_ia.e1, e1, atol=1e-15)
    np.testing.assert_allclose(with_ia.e2, e2, atol=1e-15)
    chunked = catalog.paint_sources(ra, dec, e_mod, intrinsic_shear=ia, block_size=64, **kw)
    np.testing.assert_allclose(chunked.e1, with_ia.e1, atol=1e-12)
    np.testing.assert_allclose(chunked.e2, with_ia.e2, atol=1e-12)


def test_tatt_basis_pk_pure_jax_and_grad():
    k = np.geomspace(1e-4, 1e2, 256)
    pk0 = theory.linear_matter_power(COSMO, jnp.asarray(k), jnp.array([0.0]))[0]
    basis = alignments.tatt_basis_pk(k, pk0)
    assert set(basis) == set(alignments._TATT_BASIS)
    for arr in basis.values():
        assert arr.shape == k.shape
        assert bool(jnp.all(jnp.isfinite(arr)))
    # Scaling pk_lin by alpha scales one-loop templates by alpha^2
    f = lambda a: jnp.sum(alignments.tatt_basis_pk(k, a * pk0)["c2_c2"])
    np.testing.assert_allclose(jax.grad(f)(1.0), 2.0 * f(1.0), rtol=1e-5)
