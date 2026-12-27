"""Property tests of `narcissus.fullshape.lensing` against the curved-sky spectra and Gaussian random fields."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology import spectra, theory
from narcissus.fullshape import lensing
from narcissus.fullshape.eft import EFTParams

COSMO = theory.Cosmology(omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.811, m_nu=0.06)
Z = 0.5
Z_SRC = np.linspace(0.05, 2.0, 400)
NZ_SRC = np.exp(-0.5 * ((Z_SRC - 0.95) / 0.22) ** 2)


def _pk_cb(cosmo, k, z):
    return theory.nonlinear_matter_power(cosmo, k, z, matter_type="cb")


def _pk_lin(cosmo, k, z):
    return theory.linear_matter_power(cosmo, k, z, matter_type="cb")


@pytest.mark.parametrize("bias", [{}, {"b2": 1.0}, {"bs2": -1.0}, {"b3nl": 0.5}, {"c_gm": -5.0}])
def test_tangential_shear_of_a_thin_lens_bin(bias):
    """gamma_t(theta) = <1/Sigma_crit> DeltaSigma(chi theta), against `spectra.angular_cls` and `spectra.correlation`."""
    params = EFTParams(b1=1.8, **bias)
    chi = float(theory.comoving_distance(COSMO, Z)) * COSMO.h
    r_edges = np.geomspace(4.0, 60.0, 7)
    ours = lensing.mean_inverse_sigma_crit(COSMO, Z, Z_SRC, NZ_SRC) * lensing.delta_sigma(COSMO, Z, r_edges, params)

    z = np.linspace(Z - 0.05, Z + 0.05, 201)
    tracers = [
        spectra.NumberCounts(
            z, np.exp(-0.5 * ((z - Z) / 0.01) ** 2)[None],
            bias=1.8, b2=params.b2, bs=params.bs2, b3nl=params.b3nl, bk2=params.c_gm / COSMO.h**2,
        ),
        spectra.WeakLensing(Z_SRC, NZ_SRC[None]),
    ]
    ell = np.arange(40001)  # half of this leaves the k^2 term of `c_gm` 1% off at 4 Mpc/h
    cl = spectra.angular_cls(
        COSMO, tracers, ell[2:], theory.nonlinear_matter_power,
        pk_lin_fn=_pk_lin, pk_cb_fn=_pk_cb, ell_limber=-1, z_max=2.0, n_z=2001,
    )[0, 1]
    gamma_t = spectra.correlation(jnp.concatenate([jnp.zeros(2), cl]), np.degrees(r_edges / chi), "gamma_t")
    np.testing.assert_allclose(ours, gamma_t, rtol=5e-3)


def test_covariances_match_gaussian_random_fields():
    """Clustering and lensing of Gaussian fields scatter together as the analytic covariances say.

    The projected galaxy density and the surface density are drawn on the plane with the spectra
    of the model and white noise. The multipoles of the volume average its transverse modes, drawn
    here, with the others, which do not correlate with the lensing.
    """
    params = EFTParams(b1=2.0, b2=0.3)
    depth, shot, n_src, sigma_e = 400.0, 3000.0, 5.0, 0.26
    side, n = 2000.0, 256
    r_edges, k_edges = np.array([40.0, 70.0, 110.0, 160.0]), np.array([0.02, 0.05, 0.08, 0.12])
    chi = float(theory.comoving_distance(COSMO, Z)) * COSMO.h
    area_deg2 = (side / chi) ** 2 * (180.0 / np.pi) ** 2
    cov = np.asarray(
        lensing.delta_sigma_covariance(
            COSMO, Z, r_edges, params, z_src=Z_SRC, nz_src=NZ_SRC, n_src=n_src, sigma_e=sigma_e,
            area_deg2=area_deg2, depth=depth, shot_noise=shot,
        )
    )
    cross = np.asarray(
        lensing.pk_delta_sigma_covariance(
            COSMO, Z, k_edges, r_edges, params, volume=side**2 * depth, shot_noise=shot, ells=(0, 2, 4)
        )
    )

    kx, ky = np.meshgrid(np.fft.fftfreq(n, side / n) * 2 * np.pi, np.fft.fftfreq(n, side / n) * 2 * np.pi)
    k = np.hypot(kx, ky)
    k = k[(k > 0) & ((ky > 0) | ((ky == 0) & (kx > 0)))]  # one of each pair k, -k
    p_gg, p_gm = (np.asarray(p) for p in lensing._galaxy_spectra(COSMO, Z, jnp.asarray(k), params))
    ell = np.unique(np.geomspace(2, 5000, 60).astype(int))
    c_ell = spectra.angular_cls(
        COSMO, [spectra.WeakLensing(Z_SRC, NZ_SRC[None])], ell, theory.nonlinear_matter_power, ell_limber=-1
    )[0, 0]
    sigma_crit = 1.0 / float(lensing.mean_inverse_sigma_crit(COSMO, Z, Z_SRC, NZ_SRC))
    noise = sigma_e**2 / (n_src * (180 * 60 / np.pi) ** 2)
    p_ss = (sigma_crit * chi) ** 2 * (np.interp(k * chi, ell, np.asarray(c_ell)) + noise)
    p_g = (p_gg + shot) / depth
    p_gs = 0.277536627 * COSMO.omega_m * p_gm

    rng = np.random.default_rng(1)
    j2 = lensing._annulus_j2(tuple(k), tuple(r_edges))
    shell = np.stack([(k >= lo) & (k < hi) for lo, hi in zip(k_edges[:-1], k_edges[1:])])
    n_modes = side**2 * depth * np.diff(k_edges**3) / (6 * np.pi**2)
    draws = []
    for _ in range(4000):
        a, b = rng.standard_normal((2, 2, k.size)) / np.sqrt(2.0)  # real and imaginary parts
        g = np.sqrt(p_g) * a
        s = p_gs / np.sqrt(p_g) * a + np.sqrt(p_ss - p_gs**2 / p_g) * b
        draws.append(np.concatenate([
            2.0 * shell @ (g**2).sum(0) * depth / n_modes,
            2.0 * j2 @ (g * s).sum(0) / side**2,
        ]))
    measured = np.cov(np.array(draws).T)
    std = np.sqrt(np.diag(measured))
    n_k = k_edges.size - 1
    # the grid loses the noise beyond its Nyquist wavenumber: 4% of the variance of the narrowest annulus
    np.testing.assert_allclose(cov / np.outer(std[n_k:], std[n_k:]), measured[n_k:, n_k:] / np.outer(std[n_k:], std[n_k:]), atol=0.09)
    np.testing.assert_allclose(cross[:n_k] / np.outer(std[:n_k], std[n_k:]), measured[:n_k, n_k:] / np.outer(std[:n_k], std[n_k:]), atol=0.07)
    np.testing.assert_allclose(cross[n_k : 2 * n_k], 5 * -0.5 * cross[:n_k])
    np.testing.assert_allclose(cross[2 * n_k :], 9 * 0.375 * cross[:n_k])


def test_shape_noise_is_that_of_the_pairs():
    """Where shape noise dominates, the variance is sigma_e^2 Sigma_crit^2 / N_pairs, whatever the binning."""
    n_src, sigma_e, shot, depth, area = 0.01, 0.3, 1e6, 500.0, 1000.0
    chi = float(theory.comoving_distance(COSMO, Z)) * COSMO.h
    for r_edges in (np.geomspace(1.5, 45.0, 13), np.geomspace(1.5, 45.0, 5)):
        cov = lensing.delta_sigma_covariance(
            COSMO, Z, r_edges, EFTParams(b1=1.0), z_src=Z_SRC, nz_src=NZ_SRC, n_src=n_src, sigma_e=sigma_e,
            area_deg2=area, depth=depth, shot_noise=shot,
        )
        lenses = area * (np.pi / 180) ** 2 * chi**2 * depth / shot
        sources_per_area = n_src * (180 * 60 / np.pi) ** 2 / chi**2  # per (Mpc/h)^2 at the lens
        pairs = lenses * sources_per_area * np.pi * np.diff(r_edges**2)
        expected = (sigma_e / float(lensing.mean_inverse_sigma_crit(COSMO, Z, Z_SRC, NZ_SRC))) ** 2 / pairs
        np.testing.assert_allclose(np.diag(cov), expected, rtol=0.05)


def test_gradients_match_finite_differences():
    r_edges = np.geomspace(2.0, 40.0, 6)

    def model(theta):
        om, s8, b1, b2, bs2, b3nl, c_gm = theta
        cosmo = theory.Cosmology(omega_m=om, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=s8, m_nu=0.06)
        params = EFTParams(b1=b1, b2=b2, bs2=bs2, b3nl=b3nl, c_gm=c_gm)
        return lensing.mean_inverse_sigma_crit(cosmo, Z, Z_SRC, NZ_SRC) * lensing.delta_sigma(cosmo, Z, r_edges, params)

    theta = jnp.array([0.315, 0.811, 2.0, 0.4, -0.5, 0.1, -3.0])
    jac = jax.jacfwd(model)(theta)
    for i in range(theta.size):
        step = 1e-5 * max(1.0, abs(float(theta[i])))
        fd = (model(theta.at[i].add(step)) - model(theta.at[i].add(-step))) / (2 * step)
        np.testing.assert_allclose(jac[:, i], fd, rtol=1e-4, atol=1e-7 * float(jnp.max(jnp.abs(fd))))
