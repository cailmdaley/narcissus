"""Latents to sheared galaxies in one chain: gradients, the choice of internal grid, and single precision."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.cosmology import theory
from narcissus.fields import lensing, lognormal, sht
from narcissus.galaxies import catalog

jax.config.update("jax_enable_x64", True)


def _toy_shell_cls(n_shells: int, lmax: int) -> np.ndarray:
    ell = np.arange(lmax + 1, dtype=np.float64)
    base = np.zeros(lmax + 1, dtype=np.float64)
    base[1:] = 2e-4 / (ell[1:] + 20.0) ** 1.3
    cls = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        amp_i = 1.0 + 0.15 * i
        for j in range(n_shells):
            amp_j = 1.0 + 0.15 * j
            lag = abs(i - j)
            corr = np.exp(-0.7 * lag) * np.exp(-lag * ell / (3.0 * lmax))
            cls[i, j] = np.sqrt(amp_i * amp_j) * corr * base
    return cls


def test_gl_end_to_end_lightcone_grad_and_offgrid_painting():
    n_shells, nside, lmax = 3, 16, 24
    cls0 = jnp.asarray(_toy_shell_cls(n_shells, lmax))
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    rng = np.random.default_rng(5000)
    z0 = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    z_eff = jnp.asarray([0.2, 0.6, 1.1])
    w_lens = jnp.asarray([0.3, 0.35, 0.4])
    om0 = jnp.asarray(0.31)
    chi, h_over_h0 = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), z_eff)
    ra = jnp.asarray(rng.uniform(0.0, 360.0, size=256))
    dec = jnp.asarray(np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, size=256))))
    e_mod = jnp.asarray(rng.uniform(0.05, 0.3, size=256))
    angles = jnp.asarray(rng.uniform(0.0, 2.0 * np.pi, size=256))

    # GL internal pipeline -> kappa_alm + shear_alm -> off-grid painting AND HEALPix shear
    def loss(amp, z):
        deltas_gl = lognormal.lognormal_shells(
            amp * cls0, z, lmax=lmax, ncorr=2, grid="GL", cltol=1e-12
        )
        kappas_gl = lensing.born_lensing(deltas_gl, z_eff, w_lens, chi, h_over_h0, om0).kappa_shells
        kappa_alm = lensing.kappa_to_alm(kappas_gl[-1], lmax=lmax)
        shear_alm = lensing.kappa_alm_to_shear_alm(kappa_alm, lmax=lmax)
        gamma_hp = sht.alm2map(shear_alm, nside, lmax=lmax, spin=2)
        painted = catalog.paint_sources(
            ra,
            dec,
            e_mod,
            kappa_alm=kappa_alm,
            shear_alm=shear_alm,
            rotation_angle=angles,
            spin2="IAU",
            epsilon=1e-10,
        )
        return jnp.mean(gamma_hp**2) + jnp.mean(painted.e1**2 + painted.e2**2)

    loss_jit = jax.jit(loss)
    g_amp, g_z = jax.jit(jax.grad(loss, argnums=(0, 1)))(jnp.asarray(1.0), z0)

    eps_a = 1e-6
    fd_a = (loss_jit(1.0 + eps_a, z0) - loss_jit(1.0 - eps_a, z0)) / (2.0 * eps_a)
    np.testing.assert_allclose(float(g_amp), float(fd_a), rtol=1e-6, atol=1e-10)

    v = jnp.asarray(rng.standard_normal(z0.shape))
    v = v / jnp.linalg.norm(v)
    eps_z = 1e-6
    _, jvp_z = jax.jvp(lambda z: loss_jit(1.0, z), (z0,), (v,))
    grad_z_dir = float(jnp.sum(g_z * v))
    fd_z = (loss_jit(1.0, z0 + eps_z * v) - loss_jit(1.0, z0 - eps_z * v)) / (2.0 * eps_z)
    np.testing.assert_allclose(float(jvp_z), grad_z_dir, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(grad_z_dir, float(fd_z), rtol=1e-6, atol=1e-10)


def test_gl_vs_healpix_spectrum_and_skewness_parity():
    """GL and HEALPix internal grids produce matching C_ell and skewness from identical latents."""
    n_shells, nside, lmax = 3, 64, 128
    cls = jnp.asarray(_toy_shell_cls(n_shells, lmax))
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    rng = np.random.default_rng(6000)
    z = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    z_eff = jnp.asarray([0.2, 0.6, 1.1])
    w_lens = jnp.asarray([0.3, 0.35, 0.4])
    om0 = jnp.asarray(0.31)
    chi, h_over_h0 = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), z_eff)

    deltas_hp = lognormal.lognormal_shells(cls, z, nside, lmax=lmax, ncorr=2, grid="healpix")
    deltas_gl = lognormal.lognormal_shells(cls, z, lmax=lmax, ncorr=2, grid="GL")
    kappas_hp = lensing.born_lensing(deltas_hp, z_eff, w_lens, chi, h_over_h0, om0).kappa_shells
    kappas_gl = lensing.born_lensing(deltas_gl, z_eff, w_lens, chi, h_over_h0, om0).kappa_shells

    kalm_hp = lensing.kappa_to_alm(kappas_hp[-1], lmax=lmax, weights="pixel", niter=1)
    kalm_gl = lensing.kappa_to_alm(kappas_gl[-1], lmax=lmax)
    cl_hp = np.asarray(sht.alm2cl(kalm_hp, lmax=lmax))
    cl_gl = np.asarray(sht.alm2cl(kalm_gl, lmax=lmax))
    # Same realization: low-to-mid ell C_ell agree within ~0.2% (tiny exp(g) grid-aliasing difference)
    np.testing.assert_allclose(cl_gl[2:96], cl_hp[2:96], rtol=3e-3)
    # With oversample=1.5, aliasing is suppressed further
    deltas_gl15 = lognormal.lognormal_shells(
        cls, z, lmax=lmax, ncorr=2, grid="GL", gl_oversample=1.5
    )
    kappas_gl15 = lensing.born_lensing(deltas_gl15, z_eff, w_lens, chi, h_over_h0, om0).kappa_shells
    cl_gl15 = np.asarray(sht.alm2cl(lensing.kappa_to_alm(kappas_gl15[-1], lmax=lmax), lmax=lmax))
    np.testing.assert_allclose(cl_gl15[2:96], cl_hp[2:96], rtol=1e-3)

    # Area-weighted skewness on GL vs unweighted skewness on HEALPix
    ntheta, nphi = deltas_gl.shape[1], deltas_gl.shape[2]
    w_gl = sht.gl_weights(ntheta, nphi)[:, None] / (4.0 * math.pi)
    for s in range(n_shells):
        d_h = np.asarray(deltas_hp[s])
        d_g = np.asarray(deltas_gl[s])
        skew_h = float(np.mean((d_h - d_h.mean()) ** 3) / (np.var(d_h) ** 1.5))
        mu_g = float(np.sum(w_gl * d_g))
        var_g = float(np.sum(w_gl * (d_g - mu_g) ** 2))
        skew_g = float(np.sum(w_gl * (d_g - mu_g) ** 3) / (var_g**1.5))
        np.testing.assert_allclose(skew_g, skew_h, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("grid", ["healpix", "GL"])
def test_float32_end_to_end_dtype_and_accuracy(grid: str):
    n_shells, nside, lmax = 3, 64, 128
    cls = jnp.asarray(_toy_shell_cls(n_shells, lmax), dtype=jnp.float64)
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    rng = np.random.default_rng(7000)
    z64 = jnp.asarray(rng.standard_normal((n_shells, n_real)), dtype=jnp.float64)
    z32 = z64.astype(jnp.float32)
    z_eff = jnp.asarray([0.2, 0.6, 1.1], dtype=jnp.float64)
    w_lens = jnp.asarray([0.3, 0.35, 0.4], dtype=jnp.float64)
    om0 = 0.31
    chi, h_over_h0 = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), z_eff)

    def run(z_in, dt):
        deltas = lognormal.lognormal_shells(
            cls, z_in, nside, lmax=lmax, ncorr=2, grid=grid, dtype=dt
        )
        kappas = lensing.born_lensing(deltas, z_eff, w_lens, chi, h_over_h0, om0).kappa_shells
        kappa_alm = lensing.kappa_to_alm(kappas[-1], lmax=lmax)
        shear_alm = lensing.kappa_alm_to_shear_alm(kappa_alm, lmax=lmax)
        gamma_hp = sht.alm2map(shear_alm, nside, lmax=lmax, spin=2)
        return deltas, kappas, kappa_alm, shear_alm, gamma_hp

    d64, k64, ka64, sa64, g64 = jax.jit(lambda z: run(z, jnp.float64))(z64)
    d32, k32, ka32, sa32, g32 = jax.jit(lambda z: run(z, jnp.float32))(z32)

    # Zero silent upcasts anywhere in the float32 path
    assert d32.dtype == jnp.float32
    assert k32.dtype == jnp.float32
    assert ka32.dtype == jnp.complex64
    assert sa32.dtype == jnp.complex64
    assert g32.dtype == jnp.float32

    # Map-level and C_ell parity within 1e-5
    rel_rms = float(np.sqrt(np.mean((np.asarray(g32, dtype=np.float64) - np.asarray(g64)) ** 2)) / np.sqrt(np.mean(np.asarray(g64) ** 2)))
    assert rel_rms < 1e-5, f"float32 vs float64 shear rel RMS {rel_rms} >= 1e-5 ({grid})"

    cl64 = np.asarray(sht.alm2cl(sa64[0], lmax=lmax))
    cl32 = np.asarray(sht.alm2cl(sa32[0], lmax=lmax), dtype=np.float64)
    np.testing.assert_allclose(cl32[2:], cl64[2:], rtol=1e-5, atol=1e-14)

    # Float32 off-grid painting with float64 coordinates
    ra = jnp.asarray(rng.uniform(0.0, 360.0, size=200), dtype=jnp.float64)
    dec = jnp.asarray(np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, size=200))), dtype=jnp.float64)
    e_mod = jnp.asarray(rng.uniform(0.05, 0.3, size=200), dtype=jnp.float32)
    angles = jnp.asarray(rng.uniform(0.0, 2.0 * np.pi, size=200), dtype=jnp.float32)
    p32 = catalog.paint_sources(
        ra, dec, e_mod, kappa_alm=ka32, shear_alm=sa32, rotation_angle=angles, spin2="IAU"
    )
    assert p32.ra.dtype == jnp.float64
    assert p32.e1.dtype == jnp.float32
    assert p32.g1_true.dtype == jnp.float32

    # Float32 gradient runs cleanly and matches float64 gradient to ~1e-4
    def scalar_loss(z_in, dt):
        _, _, _, _, g_hp = run(z_in, dt)
        return jnp.mean(g_hp**2)

    gr64 = np.asarray(jax.jit(jax.grad(lambda z: scalar_loss(z, jnp.float64)))(z64))
    gr32 = np.asarray(jax.jit(jax.grad(lambda z: scalar_loss(z, jnp.float32)))(z32), dtype=np.float64)
    assert np.all(np.isfinite(gr32))
    grad_rel = float(np.linalg.norm(gr32 - gr64) / np.linalg.norm(gr64))
    assert grad_rel < 1e-4, f"float32 vs float64 grad rel error {grad_rel} >= 1e-4 ({grid})"
