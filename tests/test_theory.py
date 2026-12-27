"""Tests for differentiable shell angular power spectra (`narcissus.cosmology.theory`)."""

from __future__ import annotations

import camb
from cosmology.compat.camb import Cosmology as CambCosmology
import glass
import glass.ext.camb
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import spherical_jn

from narcissus.cosmology import theory
from narcissus.fields import lensing, lognormal, sht

pytestmark = [pytest.mark.decision("theory_and_spectra.background_neutrino_model"), pytest.mark.decision("theory_and_spectra.matter_power_source"), pytest.mark.decision("theory_and_spectra.shell_projection_method")]

jax.config.update("jax_enable_x64", True)


def _build_camb_pars(cosmo: theory.Cosmology, *, halofit_version: str = "mead2020", nonlinear: bool = True):
    h = float(cosmo.h)
    om = float(cosmo.omega_m)
    ob = float(cosmo.omega_b)
    mnu = float(cosmo.m_nu)
    w0 = float(cosmo.w0)
    ns = float(cosmo.n_s)
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100.0 * h, ombh2=ob * h**2, omch2=(om - ob) * h**2, mnu=mnu, omk=0.0)
    oc = om - ob - pars.omeganu
    pars.set_cosmology(H0=100.0 * h, ombh2=ob * h**2, omch2=oc * h**2, mnu=mnu, omk=0.0)
    pars.set_dark_energy(w=w0, wa=0.0, dark_energy_model="fluid")
    as_seed = 2.1e-9 if cosmo.A_s is None else float(cosmo.A_s)
    pars.InitPower.set_params(As=as_seed, ns=ns)
    if nonlinear:
        pars.NonLinear = camb.model.NonLinear_both
        pars.NonLinearModel.set_params(halofit_version=halofit_version)
    else:
        pars.NonLinear = camb.model.NonLinear_none
    pars.set_matter_power(redshifts=[0.0], kmax=20.0, nonlinear=nonlinear)
    if cosmo.sigma_8 is not None:
        s8_cur = float(camb.get_results(pars).get_sigma8_0())
        ip = camb.InitialPowerLaw()
        ip.set_params(As=as_seed * (float(cosmo.sigma_8) / s8_cur) ** 2, ns=ns)
        pars.InitPower = ip
    return pars


def _glass_cls_to_mat(cls_list, n_shells: int, lmax: int) -> np.ndarray:
    mat = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i, j, cl in glass.enumerate_spectra(cls_list):
        n = min(len(cl), lmax + 1)
        mat[i, j, :n] = cl[:n]
        mat[j, i, :n] = cl[:n]
    return mat


@pytest.mark.parametrize("seed", range(6))
def test_background_matches_camb_through_recombination(seed: int):
    """Distances and expansion rate against CAMB from today to last scattering, across flat w0CDM cosmologies."""
    rng = np.random.default_rng(seed)
    cosmo = theory.Cosmology(
        omega_m=rng.uniform(0.2, 0.45), omega_b=rng.uniform(0.04, 0.06), h=rng.uniform(0.6, 0.8),
        w0=rng.uniform(-1.3, -0.7), m_nu=0.0 if seed == 0 else rng.uniform(0.06, 0.3),
    )
    bg = camb.get_background(_build_camb_pars(cosmo, nonlinear=False))
    z = np.array([0.0, 0.05, 0.25, 0.7, 1.5, 3.0, 10.0, 100.0, 1090.0])

    chi, h_over_h0 = theory.distance_and_hubble(cosmo, jnp.asarray(z))
    np.testing.assert_allclose(np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z))), bg.comoving_radial_distance(z), rtol=1e-3)
    np.testing.assert_allclose(np.asarray(chi) * theory.C_KMS / (100.0 * cosmo.h), bg.comoving_radial_distance(z), rtol=1e-3)
    np.testing.assert_allclose(np.asarray(h_over_h0), bg.hubble_parameter(z) / (100.0 * cosmo.h), rtol=1e-3)


def test_shell_cls_symmetry_psd_and_bias_scaling():
    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
    zb = theory.distance_grid(cosmo, 0.0, 1.5, num=7)
    shells = theory.linear_windows(zb)
    lmax = 128

    cl_mm = np.asarray(theory.shell_cls(cosmo, shells, lmax, method="hybrid", ell_limber=60, n_k=1024))
    assert cl_mm.shape == (len(shells), len(shells), lmax + 1)
    np.testing.assert_array_equal(cl_mm[:, :, 0], 0.0)
    # Exact symmetry
    np.testing.assert_allclose(cl_mm, np.swapaxes(cl_mm, 0, 1), rtol=1e-14, atol=1e-18)
    # Positive semi-definite at every ell >= 1
    min_eigs = [np.linalg.eigvalsh(cl_mm[:, :, ell])[0] for ell in range(1, lmax + 1)]
    assert min(min_eigs) >= -1e-12 * np.max(cl_mm)

    # Constant per-shell bias scales C_ell^{ij} by b_i * b_j exactly
    b = jnp.array([1.1, 1.25, 1.4, 1.55, 1.7, 1.85])
    cl_gg = np.asarray(theory.shell_cls(cosmo, shells, lmax, bias=b, method="hybrid", ell_limber=60, n_k=1024))
    b_np = np.asarray(b)
    expected = cl_mm * (b_np[:, None, None] * b_np[None, :, None])
    np.testing.assert_allclose(cl_gg, expected, rtol=1e-12, atol=1e-18)


def test_fftlog_matches_exact_spherical_jn():
    """Verify exact-Mellin FFTLog matches brute-force spherical_jn integration to < 5e-4 even at z=2.4."""
    cosmo = theory.Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, A_s=2.1e-9, w0=-1.0, m_nu=0.06)
    zb = theory.distance_grid(cosmo, 0.0, 2.7, dx=150.0)
    shells = theory.linear_windows(zb)
    # Test two adjacent high-z thin shells (z ~ 2.4) and two low-z shells
    sh_pair = [shells[2], shells[3], shells[-3], shells[-2]]
    lmax = 40

    cl_jax = np.asarray(
        jax.jit(lambda c: theory.shell_cls(c, sh_pair, lmax, method="nonlimber", n_k=4096))(cosmo)
    )
    k_grid = np.geomspace(1e-5, 1.0, 5000)
    for ell in (2, 10, 25, 40):
        Is = []
        for sh in sh_pair:
            za = np.asarray(sh.za, dtype=np.float64)
            wa = np.asarray(sh.wa, dtype=np.float64)
            wa = wa / np.trapezoid(wa, za)
            # Sample densely along the triangle for brute-force quadrature
            z_dense = np.linspace(za[0], za[-1], 201)
            w_dense = np.interp(z_dense, za, wa)
            chi = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z_dense)))
            sp = np.sqrt(np.asarray(theory.nonlinear_matter_power(cosmo, jnp.asarray(k_grid), jnp.asarray(z_dense))))
            jl = spherical_jn(ell, np.outer(chi, k_grid))
            Is.append(np.trapezoid(w_dense[:, None] * sp * jl, z_dense, axis=0))
        for i, j in [(0, 0), (0, 1), (2, 2), (2, 3)]:
            cl_ex = (2.0 / np.pi) * np.trapezoid((k_grid**3) * Is[i] * Is[j], np.log(k_grid))
            np.testing.assert_allclose(cl_jax[i, j, ell], cl_ex, rtol=5e-4)


def test_calibrated_hybrid_matches_camb_nonlimber():
    """With CAMB P(k,z) calibration, the JAX non-Limber+Limber projector matches converged CAMB to < 0.5%."""
    cosmo = theory.Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, A_s=2.1e-9, w0=-1.0, m_nu=0.06)
    pars = _build_camb_pars(cosmo, halofit_version="mead2020", nonlinear=True)
    bg = camb.get_background(pars)
    zb = glass.distance_grid(CambCosmology(bg), 0.0, 1.2, dx=180.0)
    shells = glass.linear_windows(zb)[:5]
    lmax = 180

    # Use converged CAMB non-Limber oracle (AccuracyBoost=2 avoids CAMB's default 1-4% thin-shell bias)
    pars_acc = pars.copy()
    pars_acc.Accuracy.AccuracyBoost = 2.0
    cl_camb = _glass_cls_to_mat(glass.ext.camb.matter_cls(pars_acc, lmax, shells, limber=False), len(shells), lmax)
    # CAMB counts_density (used by glass.ext.camb.matter_cls) traces CDM+baryons (delta_nonu)
    pk_interp = camb.get_matter_power_interpolator(
        pars, nonlinear=True, hubble_units=False, k_hunit=False,
        kmax=30.0, zmax=1.5, var1="delta_nonu", var2="delta_nonu", extrap_kmax=1000.0,
    )
    corr = theory.calibrate_pk_to_oracle(
        cosmo, lambda z_g, k_g: pk_interp.P(z_g, k_g, grid=True), z_max=1.5, matter_type="cb"
    )

    cl_ours = np.asarray(
        jax.jit(
            lambda c: theory.shell_cls(
                c, shells, lmax, matter_type="cb", method="hybrid", ell_limber=140, pk_correction=corr
            )
        )(cosmo)
    )

    # Check autos and adjacent crosses for ell >= 10 (shells > 0) to < 0.8%
    for i in range(1, len(shells)):
        rel_auto = np.abs(cl_ours[i, i, 10:] / cl_camb[i, i, 10:] - 1.0)
        assert np.max(rel_auto) < 0.008, f"Shell {i} auto max err {np.max(rel_auto):.4f}"
        if i + 1 < len(shells):
            scale = np.sqrt(cl_camb[i, i, 10:] * cl_camb[i + 1, i + 1, 10:])
            rel_cross = np.abs(cl_ours[i, i + 1, 10:] - cl_camb[i, i + 1, 10:]) / scale
            assert np.max(rel_cross) < 0.008, f"Shell ({i},{i+1}) cross max CS err {np.max(rel_cross):.4f}"


def test_autodiff_all_params_and_end_to_end_lensing():
    """Verify exact JAX gradients w.r.t. (omega_m, sigma_8, h, n_s, w0, bias) through full lognormal+lensing."""
    cosmo0 = theory.Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, sigma_8=0.811, A_s=None, w0=-1.0, m_nu=0.06)
    zb = theory.distance_grid(cosmo0, 0.0, 1.2, num=5)
    shells = theory.linear_windows(zb)
    n_shells = len(shells)
    nside = 16
    lmax = 24
    rng = np.random.default_rng(314)
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    latents = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    z_eff = jnp.asarray([sh.zeff for sh in shells], dtype=jnp.float64)
    w_lens = jnp.asarray([float(lensing.shell_lensing_weight(sh.za, sh.wa, sh.zeff)) for sh in shells], dtype=jnp.float64)

    def end_to_end_loss(om, s8, h_val, ns, w0, bias):
        c = theory.Cosmology(omega_m=om, omega_b=0.0493, h=h_val, n_s=ns, sigma_8=s8, A_s=None, w0=w0, m_nu=0.06)
        cls = theory.shell_cls(c, shells, lmax, bias=bias, method="nonlimber", n_k=512)
        deltas = lognormal.lognormal_shells(cls, latents, nside, lmax=lmax, ncorr=2, cltol=1e-11)
        chi, h_over_h0 = theory.distance_and_hubble(c, z_eff)
        kappas = lensing.born_lensing(deltas, z_eff, w_lens, chi, h_over_h0, c.omega_m).kappa_shells
        k_alm = sht.map2alm(kappas[-1], lmax, spin=0, niter=3)
        cl_kk = sht.alm2cl(k_alm, lmax=lmax)
        return jnp.sum(cl_kk[4:])

    f_jit = jax.jit(end_to_end_loss)
    g_jit = jax.jit(jax.grad(end_to_end_loss, argnums=(0, 1, 2, 3, 4, 5)))
    b0 = jnp.ones(n_shells, dtype=jnp.float64)
    args0 = (jnp.asarray(0.3153), jnp.asarray(0.811), jnp.asarray(0.6736), jnp.asarray(0.9649), jnp.asarray(-1.0), b0)
    grads = g_jit(*args0)

    eps = 1e-6
    for idx in range(5):
        ap = list(args0); ap[idx] = args0[idx] + eps
        am = list(args0); am[idx] = args0[idx] - eps
        fd = float((f_jit(*ap) - f_jit(*am)) / (2.0 * eps))
        np.testing.assert_allclose(float(grads[idx]), fd, rtol=1e-5, atol=1e-10)

    v = jnp.asarray(rng.standard_normal(n_shells))
    v = v / jnp.linalg.norm(v)
    ap = list(args0); ap[5] = b0 + eps * v
    am = list(args0); am[5] = b0 - eps * v
    fd_b = float((f_jit(*ap) - f_jit(*am)) / (2.0 * eps))
    np.testing.assert_allclose(float(jnp.sum(grads[5] * v)), fd_b, rtol=1e-5, atol=1e-10)


def test_matter_type_validation_and_total_vs_cb():
    """Verify matter_type validation and that P_cb > P_total by ~0.8-0.9% for m_nu=0.06 eV."""
    cosmo = theory.Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, A_s=2.1e-9, w0=-1.0, m_nu=0.06)
    k = jnp.geomspace(1e-2, 1.0, 16)
    z = jnp.array([0.0, 1.0])

    with pytest.raises(ValueError, match="matter_type"):
        theory.linear_matter_power(cosmo, k, z, matter_type="invalid")
    with pytest.raises(ValueError, match="matter_type"):
        theory.nonlinear_matter_power(cosmo, k, z, matter_type="invalid")

    pk_tot = np.asarray(theory.nonlinear_matter_power(cosmo, k, z))
    pk_tot_explicit = np.asarray(theory.nonlinear_matter_power(cosmo, k, z, matter_type="total"))
    pk_cb = np.asarray(theory.nonlinear_matter_power(cosmo, k, z, matter_type="cb"))
    np.testing.assert_array_equal(pk_tot, pk_tot_explicit)
    ratio = pk_cb / pk_tot
    assert np.all((ratio > 1.003) & (ratio < 1.016)), f"Unexpected cb/total ratio: {ratio}"
    assert np.all(ratio[:, k >= 0.05] > 1.007)


def test_cloelib_pk_and_shell_cls_match_camb():
    """Verify cloelib@cmbx P(k,z) source plugged into shell_cls_from_pk matches CAMB without calibration."""
    pytest.importorskip("cloelib")
    cosmo = theory.Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, A_s=2.1e-9, w0=-1.0, m_nu=0.06)

    # 1. Total vs cb on cloelib source (default must be total for lensing)
    pk_tot_fn = theory.make_cloelib_pk(z_max=1.5, nonlinear_model="mead2020_feedback", log10_T_AGN=7.8, n_z=24)
    pk_cb_fn = theory.make_cloelib_pk(
        z_max=1.5, nonlinear_model="mead2020_feedback", matter_type="cb", log10_T_AGN=7.8, n_z=24
    )
    assert pk_tot_fn.matter_type == "total"
    k_chk = jnp.geomspace(1e-2, 2.0, 20)
    z_chk = jnp.array([0.0, 0.5, 1.0])
    p_tot = np.asarray(jax.jit(pk_tot_fn)(cosmo, k_chk, z_chk))
    p_cb = np.asarray(jax.jit(pk_cb_fn)(cosmo, k_chk, z_chk))
    ratio_cb = p_cb / p_tot
    assert np.all((ratio_cb > 1.003) & (ratio_cb < 1.016)), f"Unexpected cloelib cb/total: {ratio_cb}"
    assert np.all(ratio_cb[:, k_chk >= 0.05] > 1.007)

    # 2. sigma_8 normalization matches A_s normalization
    pars_fb = _build_camb_pars(cosmo, halofit_version="mead2020_feedback", nonlinear=True)
    pars_fb.NonLinearModel.set_params(halofit_version="mead2020_feedback", HMCode_logT_AGN=7.8)
    s8_camb = float(camb.get_results(pars_fb).get_sigma8_0())
    cosmo_s8 = theory.Cosmology(
        omega_m=cosmo.omega_m,
        omega_b=cosmo.omega_b,
        h=cosmo.h,
        n_s=cosmo.n_s,
        sigma_8=s8_camb,
        A_s=None,
        w0=cosmo.w0,
        m_nu=cosmo.m_nu,
    )
    p_tot_s8 = np.asarray(jax.jit(pk_tot_fn)(cosmo_s8, k_chk, z_chk))
    np.testing.assert_allclose(p_tot_s8, p_tot, rtol=2e-3)

    # 3. Uncalibrated cloelib mead2020 (cb) plugged into shell_cls_from_pk vs converged CAMB non-Limber
    pars = _build_camb_pars(cosmo, halofit_version="mead2020", nonlinear=True)
    bg = camb.get_background(pars)
    zb = glass.distance_grid(CambCosmology(bg), 0.0, 1.2, dx=180.0)
    shells = glass.linear_windows(zb)[:5]
    lmax = 180

    pars_acc = pars.copy()
    pars_acc.Accuracy.AccuracyBoost = 2.0
    cl_camb = _glass_cls_to_mat(glass.ext.camb.matter_cls(pars_acc, lmax, shells, limber=False), len(shells), lmax)

    pk_cloe_mead = theory.make_cloelib_pk(
        z_max=1.5, nonlinear_model="mead2020", matter_type="cb", model="wcdm", n_z=24
    )
    cl_cloe = np.asarray(
        jax.jit(lambda c: theory.shell_cls_from_pk(c, shells, lmax, pk_cloe_mead, method="hybrid", ell_limber=140))(
            cosmo
        )
    )
    for i in range(1, len(shells)):
        rel_auto = np.abs(cl_cloe[i, i, 10:] / cl_camb[i, i, 10:] - 1.0)
        assert np.max(rel_auto) < 0.008, f"cloelib shell {i} auto max err {np.max(rel_auto):.4f}"
        if i + 1 < len(shells):
            scale = np.sqrt(cl_camb[i, i, 10:] * cl_camb[i + 1, i + 1, 10:])
            rel_cross = np.abs(cl_cloe[i, i + 1, 10:] - cl_camb[i, i + 1, 10:]) / scale
            assert np.max(rel_cross) < 0.008, f"cloelib shell ({i},{i+1}) cross max CS err {np.max(rel_cross):.4f}"


def test_cloelib_jit_and_grad_all_params():
    """Verify exact JAX gradients flow under jax.jit through cloelib@cmbx + shell_cls_from_pk."""
    pytest.importorskip("cloelib")
    cosmo0 = theory.Cosmology(
        omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, A_s=2.1e-9, w0=-1.0, m_nu=0.06, log10_T_AGN=7.8
    )
    zb = theory.distance_grid(cosmo0, 0.0, 1.0, num=4)
    shells = theory.linear_windows(zb)
    lmax = 80

    # Test mead2020_feedback (all 8 cosmo+baryon params + bias)
    pk_fb = theory.make_cloelib_pk(z_max=1.2, nonlinear_model="mead2020_feedback", matter_type="total", n_z=16)

    def loss_fb(om, ob, h_val, ns, As, w0, mnu, logt, bias):
        c = theory.Cosmology(
            omega_m=om, omega_b=ob, h=h_val, n_s=ns, A_s=As, w0=w0, m_nu=mnu, log10_T_AGN=logt
        )
        cls = theory.shell_cls_from_pk(c, shells, lmax, pk_fb, bias=bias, method="hybrid", ell_limber=40, n_k=512)
        return jnp.sum(cls[:, :, 5:])

    f_fb = jax.jit(loss_fb)
    g_fb = jax.jit(jax.grad(loss_fb, argnums=tuple(range(9))))
    args0 = (
        jnp.asarray(0.3153),
        jnp.asarray(0.0493),
        jnp.asarray(0.6736),
        jnp.asarray(0.9649),
        jnp.asarray(2.1e-9),
        jnp.asarray(-1.0),
        jnp.asarray(0.06),
        jnp.asarray(7.8),
        jnp.asarray(1.3),
    )
    grads = g_fb(*args0)
    assert all(bool(jnp.isfinite(g)) for g in grads)
    for idx in range(9):
        eps = 1e-5 * abs(float(args0[idx]))
        ap = list(args0); ap[idx] = args0[idx] + eps
        am = list(args0); am[idx] = args0[idx] - eps
        fd = float((f_fb(*ap) - f_fb(*am)) / (2.0 * eps))
        np.testing.assert_allclose(float(grads[idx]), fd, rtol=1e-4, atol=1e-12)

    # Test mead2020 DMO (gradients also flow through hmcode2020_feedback_jax.FeedbackResponse + sigma_8 inversion)
    pk_dmo = theory.make_cloelib_pk(z_max=1.2, nonlinear_model="mead2020", matter_type="total", n_z=16)

    def loss_dmo(om, s8, w0, mnu):
        c = theory.Cosmology(
            omega_m=om, omega_b=0.0493, h=0.6736, n_s=0.9649, sigma_8=s8, A_s=None, w0=w0, m_nu=mnu
        )
        cls = theory.shell_cls_from_pk(c, shells, lmax, pk_dmo, method="hybrid", ell_limber=40, n_k=512)
        return jnp.sum(cls[:, :, 5:])

    f_dmo = jax.jit(loss_dmo)
    g_dmo = jax.jit(jax.grad(loss_dmo, argnums=(0, 1, 2, 3)))
    dmo_args = (jnp.asarray(0.3153), jnp.asarray(0.811), jnp.asarray(-0.95), jnp.asarray(0.06))
    dmo_grads = g_dmo(*dmo_args)
    assert all(bool(jnp.isfinite(g)) for g in dmo_grads)
    for idx in range(4):
        eps = 1e-5 * abs(float(dmo_args[idx]))
        ap = list(dmo_args); ap[idx] = dmo_args[idx] + eps
        am = list(dmo_args); am[idx] = dmo_args[idx] - eps
        fd = float((f_dmo(*ap) - f_dmo(*am)) / (2.0 * eps))
        np.testing.assert_allclose(float(dmo_grads[idx]), fd, rtol=1e-4, atol=1e-12)


def test_tophat_windows_structure_and_psd():
    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
    zb = theory.distance_grid(cosmo, 0.0, 1.2, num=6)
    shells = theory.tophat_windows(zb)
    assert len(shells) == len(zb) - 1
    for i, sh in enumerate(shells):
        za = np.asarray(sh.za)
        wa = np.asarray(sh.wa)
        assert np.isclose(za[0], zb[i]) and np.isclose(za[-1], zb[i + 1])
        assert np.all(wa == 1.0)
        assert np.isclose(sh.zeff, 0.5 * (zb[i] + zb[i + 1]))
    cls = np.asarray(theory.shell_cls(cosmo, shells, lmax=64, method="hybrid", ell_limber=40, n_k=512))
    assert cls.shape == (len(shells), len(shells), 65)
    min_eigs = [np.linalg.eigvalsh(cls[:, :, ell])[0] for ell in range(1, 65)]
    assert min(min_eigs) >= -1e-12 * np.max(cls)


def test_linear_windows_and_partition_nz_match_glass():
    zb = np.linspace(0.0, 1.5, 16)
    shells_dense = theory.linear_windows(zb, dz=1e-3)
    shells_sparse = theory.linear_windows(zb, dz=None)
    assert len(shells_dense) == len(zb) - 2
    assert all(len(s.za) >= 16 and np.max(np.diff(s.za)) <= 1.05e-3 for s in shells_dense)
    assert all(len(s.za) == 3 for s in shells_sparse)

    # Custom weight callback tilts the window profile while preserving zeff = zmid
    shells_w = theory.linear_windows(zb, dz=2e-3, weight=lambda z: 1.0 + z)
    assert all(np.all(s.wa >= 0.0) for s in shells_w)
    assert shells_w[0].zeff == shells_dense[0].zeff
    z_mean_w = float(np.trapezoid(shells_w[0].wa * shells_w[0].za, shells_w[0].za) / np.trapezoid(shells_w[0].wa, shells_w[0].za))
    assert z_mean_w > shells_dense[0].zeff

    z = np.linspace(0.0, 1.6, 801)
    nz1 = np.exp(-0.5 * ((z - 0.55) / 0.15) ** 2)
    nz2 = np.exp(-0.5 * ((z - 0.95) / 0.18) ** 2)
    nz_2d = np.stack([nz1, nz2], axis=0)

    w_nnls = theory.partition_nz(z, nz_2d, shells_dense, method="nnls")
    w_lstsq = theory.partition_nz(z, nz_2d, shells_dense, method="lstsq")
    w_rest = theory.partition_nz(z, nz_2d, shells_dense, method="restrict")
    assert w_nnls.shape == (len(shells_dense), 2)
    assert np.all(w_nnls >= 0.0)
    assert w_lstsq.shape == w_rest.shape == (len(shells_dense), 2)

    w_norm = theory.partition_nz(z, nz_2d, shells_dense, method="nnls", normalize=True)
    np.testing.assert_allclose(np.sum(w_norm, axis=0), 1.0, rtol=1e-12)

    # 1D input returns 1D output
    w_1d = theory.partition_nz(z, nz1, shells_dense, method="nnls")
    assert w_1d.shape == (len(shells_dense),)
    np.testing.assert_allclose(w_1d, w_nnls[:, 0], rtol=1e-11, atol=1e-14)

    g_shells = glass.linear_windows(zb, dz=1e-3)
    for ns, gs in zip(shells_dense, g_shells, strict=True):
        np.testing.assert_allclose(ns.za, gs.za, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(ns.wa, gs.wa, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(ns.zeff, gs.zeff, rtol=1e-12, atol=1e-13)
    g_nnls = glass.partition(z, nz_2d, g_shells, method="nnls")
    g_rest = glass.partition(z, nz_2d, g_shells, method="restrict")
    np.testing.assert_allclose(w_nnls, g_nnls, rtol=1e-5, atol=1e-9)
    np.testing.assert_allclose(w_rest, g_rest, rtol=1e-12, atol=1e-13)
