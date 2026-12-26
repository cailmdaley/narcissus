"""Tests for `narcissus.fields.baryonify` (S19, S25, Battaglia, baryonification, painting, kSZ, velocities)."""

from __future__ import annotations

import math

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from narcissus.cosmology import theory
from narcissus.fields import baryonify as bfy
from narcissus.fields import lognormal, sht

pytestmark = pytest.mark.decision("astrophysics_and_cmb.baryonic_feedback")

jax.config.update("jax_enable_x64", True)

COSMO = theory.Cosmology(omega_m=0.3175, omega_b=0.049, h=0.6711, n_s=0.9649, sigma_8=0.834, A_s=None, m_nu=0.0)


def test_r200c_and_duffy08_concentration():
    z = jnp.array([0.0, 0.5, 1.2])
    M = jnp.array([1e13, 1e14, 5e14])
    R_com = np.asarray(bfy.r200c(COSMO, M, z))
    R_phys = R_com / (1.0 + np.asarray(z))
    rho_c = bfy._RHO_CRIT0_H2 * COSMO.h**2 * np.asarray(theory.hubble_e(COSMO, z)) ** 2
    M_back = (4.0 / 3.0) * math.pi * R_phys**3 * 200.0 * rho_c
    np.testing.assert_allclose(M_back, np.asarray(M), rtol=1e-12)

    c = np.asarray(bfy.duffy08_concentration(M, z, COSMO.h))
    c_ref = 5.71 * (np.asarray(M) * COSMO.h / 2e12) ** -0.084 * (1.0 + np.asarray(z)) ** -0.47
    np.testing.assert_allclose(c, c_ref, rtol=1e-12)


def test_halo_table_s19_s25_and_battaglia():
    z = jnp.array([0.2, 0.5])
    M = jnp.array([1e14, 5e14])
    c = jnp.array([3.5, 4.5])
    r = np.geomspace(1e-2, 50.0, 64)

    tab_s19 = bfy.halo_table(bfy.S19_PARAMS, COSMO, z, M, c, proj_cutoff=50.0, model="s19", r=r, n_grid=1024)
    tab_tsz = bfy.halo_table(bfy.S19_TSZ_PARAMS, COSMO, z, M, c, proj_cutoff=50.0, model="s19", r=r, n_grid=1024)
    tab_s25 = bfy.halo_table(bfy.S25_PARAMS, COSMO, z, M, c, proj_cutoff=50.0, model="s25", r=r, n_grid=1024)
    tab_bat = bfy.halo_table(bfy.BATTAGLIA_PARAMS, COSMO, z, M, c, proj_cutoff=50.0, model="battaglia", r=r, n_grid=1024)

    for tab in (tab_s19, tab_tsz, tab_s25, tab_bat):
        assert tab.displacement.shape == (2, 2, 2, 64)
        assert tab.y.shape == (2, 2, 2, 64)
        assert tab.tau.shape == (2, 2, 2, 64)
        assert np.all(np.isfinite(np.asarray(tab.displacement)))
        assert np.all(np.asarray(tab.y) >= 0)
        assert np.all(np.asarray(tab.tau) >= 0)

    # S19 and S25 push hot gas outward inside R200c; Battaglia has zero displacement and no c dependence
    assert float(tab_s19.displacement[0, 0, 0, 20]) > 0.0
    assert float(tab_s25.displacement[0, 0, 0, 20]) > 0.0
    np.testing.assert_array_equal(np.asarray(tab_bat.displacement), 0.0)
    np.testing.assert_allclose(np.asarray(tab_bat.y[:, :, 0, :]), np.asarray(tab_bat.y[:, :, 1, :]), rtol=0, atol=0)
    np.testing.assert_allclose(np.asarray(tab_bat.tau[:, :, 0, :]), np.asarray(tab_bat.tau[:, :, 1, :]), rtol=0, atol=0)

    # Calibrated S19_TSZ_PARAMS has substantially higher cluster core pressure than default S19_PARAMS
    assert float(tab_tsz.y[0, 1, 0, 15]) > 2.0 * float(tab_s19.y[0, 1, 0, 15])

    # Independent analytic projection check for Battaglia (2012) y and Battaglia (2016) tau at (z=0.5, M=5e14, R=0.5 Mpc)
    zi, Mi = 0.5, 5e14
    R_com = float(bfy.r200c(COSMO, jnp.asarray(Mi), jnp.asarray(zi)))
    R_phys = R_com / (1.0 + zi)
    rho_c = bfy._RHO_CRIT0_H2 * COSMO.h**2 * float(theory.hubble_e(COSMO, jnp.asarray(zi))) ** 2
    f_b = COSMO.omega_b / COSMO.omega_m
    idx_r = int(np.argmin(np.abs(r - 0.5)))
    R_proj = float(r[idx_r])
    ll = np.geomspace(1e-5, 50.0, 2000)
    rr = np.sqrt(R_proj**2 + ll**2)
    x = rr / R_com
    m14, zp = Mi / 1e14, 1.0 + zi
    xc_p = 0.497 * m14**-0.00865 * zp**0.731
    beta_p = 4.35 * m14**0.0393 * zp**0.415
    P200 = bfy._G * Mi * 200.0 * rho_c * f_b / (2.0 * R_phys)
    P_th = P200 * (18.1 * m14**0.154 * zp**-0.758) * (x / xc_p) ** -0.3 * (1.0 + x / xc_p) ** (-beta_p) * (x <= 10.0)
    y_ref = (bfy._SIGMA_T / (bfy._M_E * bfy._C**2) * bfy._MSUN_KG * bfy._PTH_TO_PE) * (
        2.0 * np.trapezoid(P_th * ll, np.log(ll)) / zp
    )
    alpha_g = 0.88 * m14**-0.03 * zp**0.19
    beta_g = 3.83 * m14**0.04 * zp**-0.025
    rho_g = (
        f_b * rho_c * (4000.0 * m14**0.29 * zp**-0.66)
        * (x / 0.5) ** -0.2 * (1.0 + (x / 0.5) ** alpha_g) ** (-(beta_g - 0.2) / alpha_g)
        * (x <= 10.0)
    )
    tau_ref = (bfy._SIGMA_T / bfy._MPC_M**2 / (bfy._MU_E * bfy._M_P / bfy._MSUN_KG)) * (
        2.0 * np.trapezoid(rho_g * ll, np.log(ll)) / zp
    )
    np.testing.assert_allclose(float(tab_bat.y[1, 1, 0, idx_r]), y_ref, rtol=5e-3)
    np.testing.assert_allclose(float(tab_bat.tau[1, 1, 0, idx_r]), tau_ref, rtol=5e-3)

    with pytest.raises(ValueError, match="Unknown profile model"):
        bfy.halo_table(bfy.S25_PARAMS, COSMO, z, M, c, proj_cutoff=50.0, model="bogus", r=r, n_grid=256)


def test_halo_pairs_matches_healpy_and_chunk_invariance():
    nside = 64
    theta = np.array([0.04, 1.3, 2.9, 1.5])  # includes near-pole and phi=0 wrap
    phi = np.array([0.01, 6.27, 2.1, 3.8])
    z = np.array([0.2, 0.25, 0.3, 0.22])
    M = np.array([4e14, 3e14, 5e14, 2e14])
    eps = 8.0
    pairs = bfy.halo_pairs(COSMO, nside, theta, phi, z, M, epsilon_max=eps, min_pixels=0, chunk=64)
    assert pairs.pix.dtype == jnp.int32
    chi = np.asarray(theory.comoving_distance(COSMO, jnp.asarray(z)))
    R = np.asarray(bfy.r200c(COSMO, jnp.asarray(M), jnp.asarray(z)))
    valid = np.asarray(pairs.valid).ravel()
    pix_flat = np.asarray(pairs.pix)[np.asarray(pairs.slot).ravel()[valid]]
    halo_flat = np.asarray(pairs.halo).ravel()[valid]
    for i in range(theta.size):
        vec = hp.ang2vec(theta[i], phi[i])
        ref = np.sort(hp.query_disc(nside, vec, eps * R[i] / chi[i]))
        got = np.sort(pix_flat[halo_flat == i])
        np.testing.assert_array_equal(got, ref)

    # Tiny halo triggers min_pixels=4 fallback
    pairs_small = bfy.halo_pairs(
        COSMO, 16, np.array([1.2]), np.array([0.7]), np.array([0.8]), np.array([1e12]), epsilon_max=1.0, min_pixels=4
    )
    assert int(np.asarray(pairs_small.valid).sum()) == 4

    # Different pair chunk sizes produce identical painted maps
    r = np.geomspace(1e-2, 50.0, 64)
    tab = bfy.halo_table(
        bfy.BATTAGLIA_PARAMS, COSMO, jnp.array([0.15, 0.35]), jnp.array([1e14, 6e14]), jnp.array([4.0]),
        proj_cutoff=40.0, model="battaglia", r=r, n_grid=512,
    )
    pairs_tiny = bfy.halo_pairs(COSMO, nside, theta, phi, z, M, epsilon_max=eps, min_pixels=0, chunk=13)
    y1 = bfy.paint_shell(pairs, tab, jnp.asarray(z), jnp.asarray(M), jnp.full(4, 4.0), field="y")
    y2 = bfy.paint_shell(pairs_tiny, tab, jnp.asarray(z), jnp.asarray(M), jnp.full(4, 4.0), field="y")
    np.testing.assert_allclose(np.asarray(y1), np.asarray(y2), rtol=1e-13, atol=1e-15)


def test_baryonify_shell_conservation_chunking_and_gradients():
    nside = 32
    rng = np.random.default_rng(42)
    theta = np.array([1.1, 1.9, 2.3])
    phi = np.array([0.6, 2.4, 4.7])
    z = jnp.array([0.22, 0.25, 0.28])
    M = jnp.array([3e14, 5e14, 2.5e14])
    c = jnp.array([4.0, 3.6, 4.2])
    r = np.geomspace(1e-2, 60.0, 96)
    params = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in bfy.S19_PARAMS.items()}
    tab = bfy.halo_table(
        params, COSMO, jnp.array([0.2, 0.3]), jnp.array([2e14, 6e14]), jnp.array([3.5, 4.5]),
        proj_cutoff=40.0, model="s19", r=r, n_grid=512,
    )
    pairs = bfy.halo_pairs(COSMO, nside, theta, phi, np.asarray(z), np.asarray(M), epsilon_max=10.0)

    # Construct non-uniform mass shell peaking at the halo centers
    shell = jnp.asarray(1.0 + rng.uniform(0.0, 0.5, 12 * nside**2))
    center_pix = hp.ang2pix(nside, theta, phi)
    shell = shell.at[jnp.asarray(center_pix)].add(10.0)

    # Zero-displacement table leaves the shell untouched
    tab_zero = bfy.HaloTable(tab.z, tab.M, tab.c, tab.r, jnp.zeros_like(tab.displacement), tab.y, tab.tau)
    out_id = bfy.baryonify_shell(shell, pairs, tab_zero, z, M, c)
    np.testing.assert_allclose(np.asarray(out_id), np.asarray(shell), rtol=1e-13, atol=1e-13)

    # Exact mass conservation and outward mass movement around halo peaks
    out_full = bfy.baryonify_shell(shell, pairs, tab, z, M, c, pix_chunk=1 << 20)
    np.testing.assert_allclose(float(jnp.sum(out_full)), float(jnp.sum(shell)), rtol=1e-13)
    assert float(out_full[center_pix[1]]) < float(shell[center_pix[1]])

    # Chunked redistribution matches unchunked bit-for-bit in value and gradient
    out_chunked = bfy.baryonify_shell(shell, pairs, tab, z, M, c, pix_chunk=17)
    np.testing.assert_allclose(np.asarray(out_chunked), np.asarray(out_full), rtol=1e-13, atol=1e-13)

    w = jnp.asarray(rng.normal(size=12 * nside**2))

    def loss_shell(sh, pchunk):
        return jnp.sum(bfy.baryonify_shell(sh, pairs, tab, z, M, c, pix_chunk=pchunk) * w)

    g_full = jax.grad(lambda sh: loss_shell(sh, 1 << 20))(shell)
    g_chunk = jax.grad(lambda sh: loss_shell(sh, 17))(shell)
    np.testing.assert_allclose(np.asarray(g_chunk), np.asarray(g_full), rtol=1e-12, atol=1e-12)

    # Reverse-mode gradient wrt S19 feedback parameter theta_ej matches central finite difference
    def loss_tej(tej):
        p = dict(params, theta_ej=tej)
        t = bfy.halo_table(
            p, COSMO, jnp.array([0.2, 0.3]), jnp.array([2e14, 6e14]), jnp.array([3.5, 4.5]),
            proj_cutoff=40.0, model="s19", r=r, n_grid=512,
        )
        return jnp.sum(bfy.baryonify_shell(shell, pairs, t, z, M, c, pix_chunk=17) * w)

    g_tej = float(jax.grad(loss_tej)(params["theta_ej"]))
    eps = 1e-4
    fd_tej = float((loss_tej(params["theta_ej"] + eps) - loss_tej(params["theta_ej"] - eps)) / (2.0 * eps))
    np.testing.assert_allclose(g_tej, fd_tej, rtol=1e-4)


def test_paint_shell_battaglia_and_s19_tsz_gradients():
    nside = 64
    theta = np.array([1.2, 1.9])
    phi = np.array([0.5, 3.2])
    z = jnp.array([0.25, 0.25])
    M = jnp.array([3e14, 5e14])
    c = jnp.array([4.0, 3.8])
    r = np.geomspace(1e-2, 50.0, 96)
    pairs = bfy.halo_pairs(COSMO, nside, theta, phi, np.asarray(z), np.asarray(M), epsilon_max=8.0, min_pixels=0)

    # Battaglia gradients wrt P0 (y) and rho0 (tau)
    bparams = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in bfy.BATTAGLIA_PARAMS.items()}

    def loss_bat_y(p0):
        t = bfy.halo_table(
            dict(bparams, P0=p0), COSMO, jnp.array([0.2, 0.3]), jnp.array([2e14, 6e14]), jnp.array([4.0]),
            proj_cutoff=40.0, model="battaglia", r=r, n_grid=512,
        )
        return jnp.sum(bfy.paint_shell(pairs, t, z, M, c, field="y") ** 2)

    g_p0 = float(jax.grad(loss_bat_y)(bparams["P0"]))
    eps = 1e-3
    fd_p0 = float((loss_bat_y(bparams["P0"] + eps) - loss_bat_y(bparams["P0"] - eps)) / (2.0 * eps))
    np.testing.assert_allclose(g_p0, fd_p0, rtol=1e-5)

    def loss_bat_tau(rho0):
        t = bfy.halo_table(
            dict(bparams, rho0=rho0), COSMO, jnp.array([0.2, 0.3]), jnp.array([2e14, 6e14]), jnp.array([4.0]),
            proj_cutoff=40.0, model="battaglia", r=r, n_grid=512,
        )
        return jnp.sum(bfy.paint_shell(pairs, t, z, M, c, field="tau") ** 2)

    g_r0 = float(jax.grad(loss_bat_tau)(bparams["rho0"]))
    eps_r = 1e-1
    fd_r0 = float((loss_bat_tau(bparams["rho0"] + eps_r) - loss_bat_tau(bparams["rho0"] - eps_r)) / (2.0 * eps_r))
    np.testing.assert_allclose(g_r0, fd_r0, rtol=1e-5)

    # S19_TSZ_PARAMS gradient wrt M_c
    sparams = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in bfy.S19_TSZ_PARAMS.items()}

    def loss_s19_y(log_mc):
        t = bfy.halo_table(
            dict(sparams, M_c=jnp.exp(log_mc)), COSMO, jnp.array([0.2, 0.3]), jnp.array([2e14, 6e14]), jnp.array([3.5, 4.5]),
            proj_cutoff=40.0, model="s19", r=r, n_grid=512,
        )
        return jnp.sum(bfy.paint_shell(pairs, t, z, M, c, field="y") ** 2)

    lmc0 = jnp.log(sparams["M_c"])
    g_mc = float(jax.grad(loss_s19_y)(lmc0))
    fd_mc = float((loss_s19_y(lmc0 + 1e-4) - loss_s19_y(lmc0 - 1e-4)) / 2e-4)
    np.testing.assert_allclose(g_mc, fd_mc, rtol=1e-4)


def test_linear_velocity_rms_lagrangian_filter_and_grads():
    z = 0.5
    sig_unfilt = float(bfy.linear_velocity_rms(COSMO, z))
    masses = jnp.array([1e10, 1e13, 1e14, 3e14, 1e15])
    sigs = np.asarray(bfy.linear_velocity_rms(COSMO, z, M=masses))
    # Strictly decreasing with halo mass; tiny mass matches unfiltered linear RMS
    assert np.all(np.diff(sigs) < 0.0)
    np.testing.assert_allclose(sigs[0], sig_unfilt, rtol=2e-3)
    # 3e14 Msun halo is ~0.89x unfiltered linear RMS (explaining the ~0.80x kSZ variance ratio)
    assert 0.86 < sigs[3] / sig_unfilt < 0.92

    # Check exact agreement with direct top-hat W_TH^2(k R_L) integral
    k = np.geomspace(2e-5, 40.0, 2048)
    pk0 = np.asarray(theory.linear_matter_power(COSMO, jnp.asarray(k), jnp.array([0.0]))[0])
    rho_m0 = COSMO.omega_m * bfy._RHO_CRIT0_H2 * COSMO.h**2
    R_L = (3.0 * 3e14 / (4.0 * math.pi * rho_m0)) ** (1.0 / 3.0)
    x = k * R_L
    w_th = np.where(x < 1e-3, 1.0 - 0.1 * x**2, 3.0 * (np.sin(x) - x * np.cos(x)) / np.maximum(x, 1e-12) ** 3)
    disp_direct = math.sqrt(np.trapezoid(k * pk0 * w_th**2, np.log(k)) / (6.0 * math.pi**2))
    disp_unfilt = math.sqrt(np.trapezoid(k * pk0, np.log(k)) / (6.0 * math.pi**2))
    np.testing.assert_allclose(sigs[3] / sig_unfilt, disp_direct / disp_unfilt, rtol=1e-4)

    # Differentiability wrt log M and z
    def f(lm, zi):
        return bfy.linear_velocity_rms(COSMO, zi, M=jnp.exp(lm))

    lm0, z0 = jnp.asarray(math.log(2e14)), jnp.asarray(0.4)
    gm, gz = jax.grad(f, argnums=(0, 1))(lm0, z0)
    eps = 1e-4
    fd_m = float((f(lm0 + eps, z0) - f(lm0 - eps, z0)) / (2.0 * eps))
    fd_z = float((f(lm0, z0 + eps) - f(lm0, z0 - eps)) / (2.0 * eps))
    np.testing.assert_allclose(float(gm), fd_m, rtol=1e-3)
    np.testing.assert_allclose(float(gz), fd_z, rtol=1e-4)


def test_paint_ksz_sign_linearity_and_gradients():
    nside = 64
    z = jnp.array([0.25, 0.25])
    M = jnp.array([3e14, 5e14])
    c = jnp.array([4.0, 3.8])
    theta = np.array([1.2, 1.8])
    phi = np.array([0.5, 3.5])
    r = np.geomspace(1e-2, 50.0, 128)
    params = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in bfy.S25_PARAMS.items()}
    tab = bfy.halo_table(params, COSMO, jnp.array([0.2, 0.3]), jnp.array([2e14, 6e14]), jnp.array([3.5, 4.5]),
                         proj_cutoff=40.0, model="s25", r=r, n_grid=1024)
    pairs = bfy.halo_pairs(COSMO, nside, theta, phi, np.asarray(z), np.asarray(M), epsilon_max=10.0, min_pixels=0)

    # Constant positive velocity (receding) gives -T_cmb * (v / c) * tau
    v_const = jnp.array([300.0, 300.0])
    tau_map = bfy.paint_shell(pairs, tab, z, M, c, field="tau")
    ksz_map = bfy.paint_ksz(pairs, tab, z, M, c, v_const)
    np.testing.assert_allclose(ksz_map, -bfy.T_CMB_UK * (300.0 / theory.C_KMS) * tau_map, rtol=1e-12)
    assert float(jnp.min(ksz_map)) < 0.0

    # Sign reversal and gradient w.r.t. v_los and a profile parameter
    v_signed = jnp.array([250.0, -400.0])
    ksz_pos = bfy.paint_ksz(pairs, tab, z, M, c, v_signed)
    ksz_neg = bfy.paint_ksz(pairs, tab, z, M, c, -v_signed)
    np.testing.assert_allclose(ksz_pos, -ksz_neg, rtol=1e-12)

    def loss_v(v):
        return jnp.sum(bfy.paint_ksz(pairs, tab, z, M, c, v) ** 2)

    gv = jax.grad(loss_v)(v_signed)
    eps = 1e-2
    fd_v = jnp.array([(loss_v(v_signed + eps * jnp.eye(2)[i]) - loss_v(v_signed - eps * jnp.eye(2)[i])) / (2 * eps)
                      for i in range(2)])
    np.testing.assert_allclose(gv, fd_v, rtol=1e-6)

    def loss_p(tc):
        p = dict(params, theta_c=tc)
        t = bfy.halo_table(p, COSMO, jnp.array([0.2, 0.3]), jnp.array([2e14, 6e14]), jnp.array([3.5, 4.5]),
                           proj_cutoff=40.0, model="s25", r=r, n_grid=1024)
        return jnp.sum(bfy.paint_ksz(pairs, t, z, M, c, v_signed) ** 2)

    gp = jax.grad(loss_p)(params["theta_c"])
    fd_p = (loss_p(params["theta_c"] + 1e-5) - loss_p(params["theta_c"] - 1e-5)) / 2e-5
    np.testing.assert_allclose(gp, fd_p, rtol=1e-4)


def test_linear_velocity_cls_and_shells():
    windows = theory.tophat_windows(np.array([0.2, 0.35, 0.5, 0.65]))
    lmax = 32
    nside = 32
    cl_dd, cl_vd, cl_vv = bfy.linear_velocity_cls(COSMO, windows, lmax, n_k=1024)
    assert cl_dd.shape == (3, 3, lmax + 1)
    assert cl_vd.shape == (3, 3, lmax + 1)
    assert cl_vv.shape == (3, 3, lmax + 1)
    # Symmetry and monopole zero
    np.testing.assert_allclose(cl_dd, np.swapaxes(cl_dd, 0, 1), atol=1e-15)
    np.testing.assert_allclose(cl_vv, np.swapaxes(cl_vv, 0, 1), atol=1e-15)
    assert np.all(np.asarray(cl_vv[:, :, 0]) == 0.0)
    # Matter closer to observer (shell 0) falls away (v > 0) into overdensity behind it (shell 1)
    assert float(np.mean(cl_vd[0, 1, 2:15])) > 0.0
    assert float(np.mean(cl_vd[1, 0, 2:15])) < 0.0
    # Matches theory.shell_cls linear diagonal
    ref_dd = np.asarray(theory.shell_cls(COSMO, windows, lmax, nonlinear=False))
    np.testing.assert_allclose(
        np.diagonal(np.asarray(cl_dd), axis1=0, axis2=1)[1:],
        np.diagonal(ref_dd, axis1=0, axis2=1)[1:],
        rtol=2e-2,
    )
    # Joint (delta, v) covariance is positive semi-definite at every ell
    for l in range(1, lmax + 1):
        blk = np.block([[cl_dd[:, :, l], cl_vd[:, :, l].T], [cl_vd[:, :, l], cl_vv[:, :, l]]])
        assert np.min(np.linalg.eigvalsh(blk)) >= -1e-6 * np.max(np.diag(blk))

    # Conditioning returns finite maps and halo_velocities interpolates them
    key = jax.random.key(0)
    lat_d = lognormal.white_noise_latents(key, lmax, (3,))
    d_alms = lognormal.correlate_latents(cl_dd, lat_d, lmax)
    d_maps = jnp.stack([sht.alm2map(d_alms[i], nside, lmax=lmax) for i in range(3)], axis=0)
    v_mean = bfy.linear_velocity_shells(d_maps, cl_dd, cl_vd, cl_vv, None, lmax=lmax)
    v_draw = bfy.linear_velocity_shells(d_maps, cl_dd, cl_vd, cl_vv, lognormal.white_noise_latents(jax.random.key(1), lmax, (3,)), lmax=lmax)
    assert v_mean.shape == (3, 12 * nside**2)
    assert v_draw.shape == (3, 12 * nside**2)
    assert np.all(np.isfinite(np.asarray(v_draw)))
    # Wiener mean has strictly less variance than full constrained draw
    assert float(jnp.var(v_mean[1])) < float(jnp.var(v_draw[1]))
    vh = bfy.halo_velocities(v_draw[1], jnp.array([1.0, 2.0]), jnp.array([0.5, 1.5]))
    assert vh.shape == (2,)


def test_halo_velocities_full_linear_variance_and_grads():
    windows = theory.tophat_windows(np.array([0.2, 0.35]))
    lmax = 64
    nside = 64
    cl_dd, cl_vd, cl_vv = bfy.linear_velocity_cls(COSMO, windows, lmax, n_k=1024)
    z_mid = 0.275
    sig_3d = float(bfy.linear_velocity_rms(COSMO, z_mid))
    assert 250.0 < sig_3d < 400.0
    # Scalar and array z agree
    sig_arr = bfy.linear_velocity_rms(COSMO, jnp.array([0.2, z_mid, 0.35]))
    assert sig_arr.shape == (3,)
    np.testing.assert_allclose(float(sig_arr[1]), sig_3d, rtol=1e-12)

    # Missing required arguments raise ValueError
    with pytest.raises(ValueError, match="Provide cosmo, z, and cl_vv"):
        bfy.halo_velocities(jnp.zeros(12 * nside**2), jnp.array([1.0]), jnp.array([1.0]), latents=jnp.array([0.0]))

    # Across realizations, full-variance halo velocities match 3D linear RMS while preserving v-delta covariance
    rng = np.random.default_rng(123)
    n_h = 8000
    theta = np.arccos(rng.uniform(-1.0, 1.0, n_h))
    phi = rng.uniform(0.0, 2.0 * np.pi, n_h)
    z_h = rng.uniform(0.2, 0.35, n_h)
    var_shell_list, var_full_list = [], []
    cov_shell_list, cov_full_list = [], []
    key = jax.random.key(7)
    for _ in range(12):
        key, kd, kv, ke = jax.random.split(key, 4)
        d_map = sht.alm2map(lognormal.correlate_latents(cl_dd, lognormal.white_noise_latents(kd, lmax, (1,)), lmax)[0],
                            nside, lmax=lmax)
        v_map = bfy.linear_velocity_shells(d_map[None, :], cl_dd, cl_vd, cl_vv,
                                           lognormal.white_noise_latents(kv, lmax, (1,)), lmax=lmax)[0]
        eta = jax.random.normal(ke, (n_h,))
        vs = np.asarray(bfy.halo_velocities(v_map, theta, phi))
        vf = np.asarray(bfy.halo_velocities(v_map, theta, phi, cosmo=COSMO, z=z_h, cl_vv=cl_vv[0, 0], latents=eta))
        dh = np.asarray(bfy.halo_velocities(d_map, theta, phi))
        var_shell_list.append(np.var(vs))
        var_full_list.append(np.var(vf))
        cov_shell_list.append(np.mean(vs * dh))
        cov_full_list.append(np.mean(vf * dh))

    expected_var = float(np.mean(np.asarray(bfy.linear_velocity_rms(COSMO, z_h)) ** 2))
    assert np.mean(var_shell_list) < 0.7 * expected_var
    assert abs(np.sqrt(np.mean(var_full_list)) / np.sqrt(expected_var) - 1.0) < 0.02
    # Mean difference in covariance is small (zero in expectation, bounded by sampling noise)
    assert abs(np.mean(cov_full_list) - np.mean(cov_shell_list)) < 5.0 * sig_3d / np.sqrt(12 * n_h)

    # Zero-clamp safety (no NaN grad when var_shell >= var_tot)
    cl_huge = cl_vv[0, 0] * 1e4
    g_clamp = jax.grad(lambda e: jnp.sum(bfy.halo_velocities(
        jnp.zeros(12 * nside**2), jnp.array([1.0]), jnp.array([1.0]),
        cosmo=COSMO, z=z_mid, cl_vv=cl_huge, latents=e) ** 2))(jnp.array([1.0]))
    assert np.all(np.isfinite(np.asarray(g_clamp))) and float(g_clamp[0]) == 0.0

    # Gradients w.r.t. sigma_8 and latents match finite differences
    eta_s = jnp.array([0.4, -1.1])
    th_s, ph_s = jnp.array([1.0, 2.0]), jnp.array([0.5, 1.5])
    z_s = jnp.array([0.22, 0.31])
    v0 = jnp.zeros(12 * nside**2)

    def loss_s8(s8):
        c = theory.Cosmology(omega_m=COSMO.omega_m, omega_b=COSMO.omega_b, h=COSMO.h, n_s=COSMO.n_s,
                             sigma_8=s8, A_s=None, m_nu=0.0)
        return jnp.sum(bfy.halo_velocities(v0, th_s, ph_s, cosmo=c, z=z_s, cl_vv=cl_vv[0, 0], latents=eta_s) ** 2)

    gs8 = float(jax.grad(loss_s8)(jnp.array(COSMO.sigma_8)))
    eps = 1e-5
    fds8 = float((loss_s8(COSMO.sigma_8 + eps) - loss_s8(COSMO.sigma_8 - eps)) / (2 * eps))
    np.testing.assert_allclose(gs8, fds8, rtol=1e-6)

    # Mass-filtered halo_velocities matches Lagrangian-filtered linear_velocity_rms(COSMO, z, M)
    M_h = np.full(n_h, 3e14)
    v_zero = jnp.zeros(12 * nside**2)
    eta_m = jax.random.normal(jax.random.key(99), (n_h,))
    vf_m = np.asarray(bfy.halo_velocities(v_zero, theta, phi, cosmo=COSMO, z=z_h, M=M_h, cl_vv=jnp.zeros_like(cl_vv[0, 0]), latents=eta_m))
    expected_m = float(np.sqrt(np.mean(np.asarray(bfy.linear_velocity_rms(COSMO, z_h, M=M_h)) ** 2)))
    assert abs(np.std(vf_m) / expected_m - 1.0) < 0.03
    assert expected_m < 0.92 * float(np.sqrt(expected_var))


def test_aperture_photometry_gaussian_closed_form():
    """A Gaussian profile under a Gaussian beam: flux inside theta is 2 pi s^2 (1 - exp(-theta^2 / 2 (s^2 + b^2)))."""
    chi, s, theta = 1500.0, 1.7, np.array([0.5, 1.0, 2.0, 4.0, 8.0])
    r = np.geomspace(1e-3, 50.0, 1024)
    t = np.degrees(r / chi) * 60.0
    profile = jnp.stack([jnp.exp(-0.5 * (t / s) ** 2), 3.0 * jnp.exp(-0.5 * (t / s) ** 2)])
    for fwhm in (0.0, 1.4, 5.0):
        v = s**2 + fwhm**2 / (8.0 * math.log(2.0))
        inside = lambda th: 2.0 * math.pi * s**2 * (1.0 - np.exp(-0.5 * th**2 / v))
        ref = 2.0 * inside(theta) - inside(math.sqrt(2.0) * theta)
        out = np.asarray(bfy.aperture_photometry(r, profile, chi, theta, beam_fwhm_arcmin=fwhm))
        np.testing.assert_allclose(out, np.stack([ref, 3.0 * ref]), rtol=1e-4)


def test_aperture_photometry_cancels_a_constant():
    r = np.geomspace(1e-3, 200.0, 1024)
    out = np.asarray(bfy.aperture_photometry(r, jnp.ones(r.size), 1000.0, np.array([2.0, 5.0]), beam_fwhm_arcmin=1.4))
    np.testing.assert_allclose(out, 0.0, atol=1e-4 * math.pi * 25.0)


def test_aperture_photometry_matches_independent_ksz_prediction():
    """Same kSZ aperture signal as an independent Hankel-space code, for its optical depth profile.

    `tau` is the projected optical depth of a 2e13 Msun halo at z = 0.3 at 24 physical radii, and `ref` that code's
    signal in microkelvin arcmin^2 for v/c = 1e-3, a 1.4 arcmin beam and an angular diameter distance of 900 Mpc.
    """
    R = np.geomspace(1e-2, 10.0, 24)
    tau = np.array([
        4.467424e-04, 4.310177e-04, 4.092482e-04, 3.811247e-04, 3.473103e-04, 3.070598e-04,
        2.638946e-04, 2.199609e-04, 1.771677e-04, 1.386744e-04, 1.053113e-04, 7.774251e-05,
        5.602136e-05, 3.934091e-05, 2.712363e-05, 1.852888e-05, 1.273693e-05, 8.841573e-06,
        5.946614e-06, 3.413570e-06, 1.407949e-06, 2.741891e-07, 1.555867e-08, 3.485992e-10,
    ])
    ref = np.array([0.3052449384, 1.3013013189, 2.2264828275, 3.0330010773, 3.7623399291, 4.4649273276])
    r = np.geomspace(1e-2, 10.0, 1024)
    fine = np.exp(CubicSpline(np.log(R), np.log(tau))(np.log(r)))
    z, theta = 0.3, np.arange(1.0, 7.0)
    out = bfy.aperture_photometry(r * (1 + z), jnp.asarray(fine), 900.0 * (1 + z), theta, beam_fwhm_arcmin=1.4)
    np.testing.assert_allclose(bfy.T_CMB_UK * 1e-3 * np.asarray(out), ref, rtol=2.5e-3)


def test_aperture_photometry_of_a_halo_table_has_gradients():
    r = np.geomspace(1e-2, 50.0, 256)

    def signal(log_mc):
        p = dict(bfy.S19_PARAMS, M_c=10.0**log_mc)
        tab = bfy.halo_table(p, COSMO, jnp.array([0.5]), jnp.array([2e13]), jnp.array([5.0]), proj_cutoff=50.0, r=r, n_grid=1024)
        return bfy.aperture_photometry(tab.r, tab.tau[0, 0, 0], 1900.0, np.array([2.0]), beam_fwhm_arcmin=1.4)[0]

    x = 13.5
    assert signal(x) > 0
    np.testing.assert_allclose(jax.grad(signal)(x), (signal(x + 1e-3) - signal(x - 1e-3)) / 2e-3, rtol=1e-4)
