"""Unit tests for `narcissus.fullshape.eft`."""

from __future__ import annotations

import os
import sys

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.integrate
from scipy.special import erf

from narcissus.fullshape.eft import (
    EFTParams,
    ap_parameters,
    eft_loop_table,
    eft_multipoles,
    eft_multipoles_from_cosmology,
    eft_pk_mu,
    eft_xi_from_cosmology,
    eft_xi_multipoles,
    split_wiggle_nowiggle,
    xi_to_wp,
)
from narcissus.fullshape.window import pk_to_xi_multipoles
from narcissus.cosmology.spectra import coevolution_bias
from narcissus.cosmology.theory import Cosmology, growth_rate, linear_matter_power

pytestmark = pytest.mark.decision("fullshape_clustering.eft_loop_and_ir_resummation")


@pytest.fixture(scope="module")
def fiducial_setup():
    cosmo = Cosmology(
        omega_m=0.3153,
        omega_b=0.0493,
        h=0.6736,
        n_s=0.9649,
        sigma_8=0.8111,
        m_nu=0.06,
    )
    z = 0.5
    k_h = jnp.geomspace(1e-4, 50.0, 512)
    pk_h = linear_matter_power(cosmo, k_h * cosmo.h, z, matter_type="cb") * (cosmo.h**3)
    f0 = growth_rate(cosmo, z)
    lt = eft_loop_table(k_h, pk_h, f0, k_min_out=1e-3, k_max_out=0.6, nk_out=120, h_ref=cosmo.h)
    b1 = 1.85
    bs2, b3nl = coevolution_bias(b1)
    params = EFTParams(
        b1=b1,
        b2=-0.45,
        bs2=float(bs2),
        b3nl=float(b3nl),
        c0=-2.5,
        c2=-6.0,
        c4=1.5,
        ctilde=0.4,
        P_shot=3000.0,
        a0=0.95,
        a2=1.2,
    )
    return cosmo, z, k_h, pk_h, f0, lt, params


def test_wiggle_nowiggle_split_properties(fiducial_setup):
    cosmo, _, k_h, pk_h, _, _, _ = fiducial_setup
    pk_nw, pk_w = split_wiggle_nowiggle(k_h, pk_h, h_ref=cosmo.h)
    assert pk_nw.shape == pk_h.shape
    assert jnp.all(jnp.isfinite(pk_nw))
    assert jnp.all(pk_nw > 0.0)
    np.testing.assert_allclose(np.asarray(pk_nw + pk_w), np.asarray(pk_h), rtol=1e-12)
    # BAO wiggles should be O(5-10%) in 0.04 < k < 0.25 and small at very low k
    low_k = np.asarray(k_h) < 1e-3
    assert np.max(np.abs(np.asarray(pk_w)[low_k] / np.asarray(pk_h)[low_k])) < 1e-2
    bao_k = (np.asarray(k_h) > 0.04) & (np.asarray(k_h) < 0.25)
    wiggle_amp = np.max(np.abs(np.asarray(pk_w)[bao_k] / np.asarray(pk_nw)[bao_k]))
    assert 0.02 < wiggle_amp < 0.15


def test_linear_kaiser_large_scale_limit(fiducial_setup):
    """At very large scales (k -> 0.002 h/Mpc), 1-loop EFT converges to linear Kaiser."""
    _, _, k_h, pk_h, f0, lt, _ = fiducial_setup
    b1 = 2.0
    params = EFTParams(b1=b1, b2=0.0, bs2=0.0, b3nl=0.0, P_shot=0.0)
    k_low = jnp.array([0.002, 0.004])
    pk_mp = eft_multipoles(lt, k_low, params, ir_resum=True)
    p_lin = jnp.interp(k_low, k_h, pk_h)
    f = float(f0)
    kaiser_0 = (b1**2 + (2.0 / 3.0) * b1 * f + (1.0 / 5.0) * f**2) * p_lin
    kaiser_2 = ((4.0 / 3.0) * b1 * f + (4.0 / 7.0) * f**2) * p_lin
    kaiser_4 = ((8.0 / 35.0) * f**2) * p_lin

    np.testing.assert_allclose(np.asarray(pk_mp[0]), np.asarray(kaiser_0), rtol=5e-3)
    np.testing.assert_allclose(np.asarray(pk_mp[1]), np.asarray(kaiser_2), rtol=1e-2)
    np.testing.assert_allclose(np.asarray(pk_mp[2]), np.asarray(kaiser_4), rtol=2e-2)


def test_eft_pk_mu_even_symmetry(fiducial_setup):
    _, _, _, _, _, lt, params = fiducial_setup
    k = jnp.linspace(0.02, 0.2, 10)
    mu = jnp.linspace(0.1, 0.9, 10)
    p_pos = eft_pk_mu(lt, k, mu, params)
    p_neg = eft_pk_mu(lt, k, -mu, params)
    np.testing.assert_allclose(np.asarray(p_pos), np.asarray(p_neg), rtol=1e-13)


def test_ap_isotropic_scaling_exact(fiducial_setup):
    """For isotropic AP (alpha_par == alpha_perp == alpha), P_ell(k) = P_ell(k/alpha) / alpha^3."""
    _, _, _, _, _, lt, params = fiducial_setup
    alpha = 1.04
    k_obs = jnp.linspace(0.02, 0.2, 20)
    pk_ap = eft_multipoles(lt, k_obs, params, alpha_par=alpha, alpha_perp=alpha)
    pk_rescaled = eft_multipoles(lt, k_obs / alpha, params, alpha_par=1.0, alpha_perp=1.0) / (
        alpha**3
    )
    np.testing.assert_allclose(np.asarray(pk_ap), np.asarray(pk_rescaled), rtol=1e-12)


def test_hankel_transform_analytic_gaussian():
    """Exact spherical Hankel transform for P_ell(k) = k^ell * exp(-k^2 R^2 / 2)."""
    R = 12.0
    k = jnp.geomspace(1e-4, 5.0, 512)
    s = jnp.linspace(5.0, 50.0, 46)
    ells = (0, 2, 4)
    pk_gauss = jnp.stack([(k**ell) * jnp.exp(-0.5 * (k * R) ** 2) for ell in ells], axis=0)
    xi_num = np.asarray(pk_to_xi_multipoles(k, pk_gauss, s, ells=ells, n_fftlog=512))

    for idx, ell in enumerate(ells):
        sign = (-1.0) ** (ell // 2)
        xi_exact = (
            sign
            / (2.0 * np.pi**2)
            * np.sqrt(np.pi / 2.0)
            * (np.asarray(s) ** ell)
            / (R ** (2 * ell + 3))
            * np.exp(-0.5 * (np.asarray(s) / R) ** 2)
        )
        peak = np.max(np.abs(xi_exact))
        assert np.max(np.abs(xi_num[idx] - xi_exact)) / peak < 1e-4


def test_xi_to_wp_analytic_gaussian():
    R = 12.0
    s_grid = jnp.geomspace(0.5, 250.0, 400)
    xi0 = jnp.exp(-0.5 * (s_grid / R) ** 2)
    rp = jnp.geomspace(1.0, 40.0, 30)
    pi_max = 60.0
    wp_num = np.asarray(xi_to_wp(s_grid, xi0, rp, pi_max=pi_max, ells=(0,)))
    wp_exact = (
        np.sqrt(2.0 * np.pi)
        * R
        * np.exp(-0.5 * (np.asarray(rp) / R) ** 2)
        * erf(pi_max / (np.sqrt(2.0) * R))
    )
    np.testing.assert_allclose(wp_num, wp_exact, rtol=1e-5)


def test_eft_xi_bao_peak_and_wp(fiducial_setup):
    """Configuration-space xi_0(s) exhibits a clear BAO peak near s ~ 105 Mpc/h."""
    cosmo, z, _, _, _, lt, params = fiducial_setup
    s = jnp.linspace(60.0, 140.0, 81)
    xi = np.asarray(eft_xi_multipoles(lt, s, params))
    assert xi.shape == (3, 81)
    assert np.all(np.isfinite(xi))
    # BAO peak in s^2 * xi_0(s) around 95-115 Mpc/h
    s2_xi0 = (np.asarray(s) ** 2) * xi[0]
    s_peak = float(np.asarray(s)[np.argmax(s2_xi0)])
    assert 95.0 <= s_peak <= 115.0

    # End-to-end cosmology -> xi -> w_p
    s_fine = jnp.geomspace(1.0, 200.0, 120)
    xi_c = eft_xi_from_cosmology(cosmo, z, s_fine, params)
    rp = jnp.geomspace(2.0, 40.0, 15)
    wp = xi_to_wp(s_fine, xi_c, rp, pi_max=60.0)
    assert wp.shape == (15,)
    assert jnp.all(jnp.isfinite(wp))
    assert jnp.all(wp > 0.0)


def test_autodiff_nuisance_and_ap_jacrev(fiducial_setup):
    """Exact jax.jacrev parity against centered finite differences for all EFT + AP params."""
    _, _, _, _, _, lt, _ = fiducial_setup
    kev = jnp.linspace(0.02, 0.20, 10)

    def vec_fn(theta):
        p = EFTParams(*theta[:11])
        return eft_multipoles(lt, kev, p, alpha_par=theta[11], alpha_perp=theta[12]).reshape(-1)

    theta0 = jnp.array(
        [1.85, -0.45, -0.48, 0.09, -2.5, -6.0, 1.5, 0.4, 3000.0, 0.95, 1.2, 1.02, 0.98],
        dtype=jnp.float64,
    )
    J_ad = np.asarray(jax.jacrev(vec_fn)(theta0))
    J_fd = np.zeros_like(J_ad)
    eps = 1e-5
    for i in range(theta0.shape[0]):
        step = eps * max(1.0, abs(float(theta0[i])))
        tp = theta0.at[i].add(step)
        tm = theta0.at[i].add(-step)
        J_fd[:, i] = (np.asarray(vec_fn(tp)) - np.asarray(vec_fn(tm))) / (2.0 * step)

    assert np.all(np.isfinite(J_ad))
    np.testing.assert_allclose(J_ad, J_fd, rtol=1e-5, atol=1e-4)


def test_autodiff_cosmology_end_to_end(fiducial_setup):
    """Exact jax.grad parity through Cosmology -> P_lin -> 1-loop EFT -> AP multipoles."""
    cosmo, z, _, _, _, _, params = fiducial_setup
    cosmo_fid = Cosmology(
        omega_m=0.30, omega_b=0.0493, h=0.6736, n_s=0.9649, sigma_8=0.8111, m_nu=0.06
    )
    kev = jnp.linspace(0.02, 0.20, 10)

    def loss_fn(c_vec):
        c = Cosmology(
            omega_m=c_vec[0],
            omega_b=c_vec[1],
            h=c_vec[2],
            n_s=c_vec[3],
            sigma_8=c_vec[4],
            w0=c_vec[5],
            m_nu=0.06,
        )
        pk = eft_multipoles_from_cosmology(c, z, kev, params, cosmo_fid=cosmo_fid)
        return jnp.sum(pk)

    c0 = jnp.array([0.3153, 0.0493, 0.6736, 0.9649, 0.8111, -1.0], dtype=jnp.float64)
    g_ad = np.asarray(jax.grad(loss_fn)(c0))
    g_fd = np.zeros_like(g_ad)
    eps = 1e-5
    for i in range(c0.shape[0]):
        step = eps * max(1.0, abs(float(c0[i])))
        g_fd[i] = (float(loss_fn(c0.at[i].add(step))) - float(loss_fn(c0.at[i].add(-step)))) / (
            2.0 * step
        )

    assert np.all(np.isfinite(g_ad))
    np.testing.assert_allclose(g_ad, g_fd, rtol=5e-4, atol=1e-4)


@pytest.mark.skipif(
    not os.path.isdir("/scratch/cmurray/narcissus_fullshape/FOLPS-nu"),
    reason="FOLPS-nu reference code not present on this machine",
)
def test_folps_nu_sub_0p1_percent_parity(fiducial_setup):
    """Sub-0.1% parity against FOLPS-nu for P_0, P_2, P_4 with and without AP."""
    if not hasattr(scipy.integrate, "simps"):
        scipy.integrate.simps = scipy.integrate.simpson
    sys.path.insert(0, "/scratch/cmurray/narcissus_fullshape/FOLPS-nu")
    import FOLPSnu as folps

    cosmo, z, k_h, pk_h, _, _, params = fiducial_setup
    k_np = np.asarray(k_h)
    pk_np = np.asarray(pk_h)

    folps.Matrices(Nfftlog=128)
    om_b = cosmo.omega_b * cosmo.h**2
    om_nu = cosmo.m_nu / 93.14
    om_c = (cosmo.omega_m - cosmo.omega_b) * cosmo.h**2 - om_nu
    tab_f, _ = folps.NonLinear(
        [k_np, pk_np], [z, om_b, om_c, om_nu, cosmo.h], kminout=0.001, kmaxout=0.5, nk=120, EdSkernels=True
    )
    f0_folps = float(tab_f[26])

    nuis_f = [
        params.b1,
        params.b2,
        params.bs2,
        params.b3nl,
        params.c0,
        params.c2,
        params.c4,
        params.ctilde,
        params.a0,
        params.a2,
        params.P_shot,
    ]
    kev = np.linspace(0.01, 0.25, 49)
    lt = eft_loop_table(k_h, pk_h, f0_folps, k_min_out=0.001, k_max_out=0.5, nk_out=120, h_ref=cosmo.h)

    # Without AP
    _, P0_f, P2_f, P4_f = folps.RSDmultipoles(kev, nuis_f, AP=False)
    pk_n = np.asarray(eft_multipoles(lt, jnp.asarray(kev), params))
    for idx, P_ref in enumerate([P0_f, P2_f, P4_f]):
        rel_vs_peak = np.max(np.abs(pk_n[idx] - P_ref)) / np.max(np.abs(P_ref))
        assert rel_vs_peak < 1e-3, f"No-AP ell={2*idx} max rel err {rel_vs_peak:.5f} >= 0.1%"

    # With AP (Omfid = 0.28)
    om_fid = 0.28
    _, P0_fa, P2_fa, P4_fa = folps.RSDmultipoles(kev, nuis_f, Omfid=om_fid, AP=True)
    om_m = folps.CosmoParam(cosmo.h, om_b, om_c, om_nu)[1]
    q_perp = folps.DA(om_m, z) / folps.DA(om_fid, z)
    q_par = folps.Hubble(om_fid, z) / folps.Hubble(om_m, z)
    pk_na = np.asarray(
        eft_multipoles(lt, jnp.asarray(kev), params, alpha_par=q_par, alpha_perp=q_perp)
    )
    for idx, P_ref in enumerate([P0_fa, P2_fa, P4_fa]):
        rel_vs_peak = np.max(np.abs(pk_na[idx] - P_ref)) / np.max(np.abs(P_ref))
        assert rel_vs_peak < 1e-3, f"AP ell={2*idx} max rel err {rel_vs_peak:.5f} >= 0.1%"
