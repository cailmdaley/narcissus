"""Tests for CMB lensing Born plane, Gaussian high-z tail, and observation model."""

from __future__ import annotations

import camb
from cosmology.compat.camb import Cosmology
import glass
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.cosmology import theory
from narcissus.fields import cmb, lensing, lognormal, sht
from narcissus.fields.cmb import observe_cmb
from narcissus.fields.lensing import born_lensing

jax.config.update("jax_enable_x64", True)


def _camb_setup(zmax: float = 1.5, n_shells: int | None = 6, dx: float | None = None, omk: float = 0.0):
    pars = camb.set_params(
        H0=67.36,
        ombh2=0.02237,
        omch2=0.1200,
        mnu=0.06,
        omk=omk,
        ns=0.9649,
        As=2.1e-9,
    )
    bg = camb.get_background(pars)
    cosmo = Cosmology(bg)
    if dx is not None:
        zb = glass.distance_grid(cosmo, 0.0, zmax, dx=dx)
    else:
        assert n_shells is not None
        zb = glass.distance_grid(cosmo, 0.0, zmax, num=n_shells + 1)
    shells = glass.linear_windows(zb)
    z_eff = np.array([w.zeff for w in shells], dtype=np.float64)
    w_lens = np.array(
        [float(lensing.shell_lensing_weight(w.za, w.wa, w.zeff)) for w in shells],
        dtype=np.float64,
    )
    chi = np.array(
        [cosmo.transverse_comoving_distance(z) / cosmo.hubble_distance for z in z_eff],
        dtype=np.float64,
    )
    h_over_h0 = np.array([cosmo.H_over_H0(z) for z in z_eff], dtype=np.float64)
    chi_cmb = float(cosmo.transverse_comoving_distance(1090.0) / cosmo.hubble_distance)
    return pars, bg, cosmo, shells, z_eff, w_lens, chi, h_over_h0, chi_cmb


@pytest.mark.parametrize("omk", [0.0, 0.02, -0.02])
def test_born_cmb_matches_glass_add_plane(omk: float):
    """Compare born_lensing against GLASS add_plane(zeros, z*=1090)."""
    _, _, cosmo, shells, z_eff, w_lens, chi, h_over_h0, chi_cmb = _camb_setup(
        zmax=3.0, n_shells=8, omk=omk
    )
    rng = np.random.default_rng(101)
    npix = sht.nside2npix(16)
    delta = rng.standard_normal((len(shells), npix))

    # Source-bin weights for 2 tomographic bins
    nz_w = np.zeros((2, len(shells)), dtype=np.float64)
    nz_w[0] = np.exp(-0.5 * ((z_eff - 0.6) / 0.25) ** 2)
    nz_w[1] = np.exp(-0.5 * ((z_eff - 1.4) / 0.35) ** 2)

    # GLASS MultiPlaneConvergence + add_plane(zeros, 1090.0)
    mpc = glass.MultiPlaneConvergence(cosmo)
    kappas_glass = []
    for d, w in zip(delta, shells, strict=True):
        mpc.add_window(d.copy(), w)
        kappas_glass.append(mpc.kappa.copy())
    kappas_glass = np.stack(kappas_glass, axis=0)
    mpc.add_plane(np.zeros(npix, dtype=np.float64), 1090.0)
    kappa_cmb_glass = mpc.kappa.copy()

    # GLASS projected source convergence via multi_plane_weights
    w_src_glass = np.stack(
        [np.asarray(glass.multi_plane_weights(nz_w[b], shells, cosmo)) for b in range(2)], axis=0
    )
    kappa_src_glass = w_src_glass @ delta

    res = jax.jit(
        lambda d: born_lensing(
            d,
            jnp.asarray(z_eff),
            jnp.asarray(w_lens),
            jnp.asarray(chi),
            jnp.asarray(h_over_h0),
            cosmo.Omega_m0,
            omega_k0=cosmo.Omega_k0,
            nz_weights=jnp.asarray(nz_w),
            chi_cmb=chi_cmb,
            quadrature=False,
        )
    )(jnp.asarray(delta))

    # Matches GLASS to ~1e-10 (CAMB's angular_diameter_distance2 spline vs exact D_M(z1, z2))
    np.testing.assert_allclose(np.asarray(res.kappa_shells), kappas_glass, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(np.asarray(res.kappa_sources), kappa_src_glass, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(np.asarray(res.kappa_cmb), kappa_cmb_glass, rtol=1e-9, atol=1e-9)

    # return_shells=False avoids materializing kappa_shells while giving identical sources & CMB
    res_noshells = born_lensing(
        jnp.asarray(delta),
        jnp.asarray(z_eff),
        jnp.asarray(w_lens),
        jnp.asarray(chi),
        jnp.asarray(h_over_h0),
        cosmo.Omega_m0,
        omega_k0=cosmo.Omega_k0,
        nz_weights=jnp.asarray(nz_w),
        chi_cmb=chi_cmb,
        quadrature=False,
        return_shells=False,
    )
    assert res_noshells.kappa_shells is None
    np.testing.assert_allclose(np.asarray(res_noshells.kappa_sources), np.asarray(res.kappa_sources), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.asarray(res_noshells.kappa_cmb), np.asarray(res.kappa_cmb), rtol=1e-13, atol=1e-14)

def test_born_cmb_matches_glass_56_shells_z6():
    """Replicate dr1_cmbx 56-shell dx=150 Mpc zmax=6.0 exact z*=1090 plane against GLASS."""
    _, _, cosmo, shells, z_eff, w_lens, chi, h_over_h0, chi_cmb = _camb_setup(
        zmax=6.0, dx=150.0
    )
    assert 50 <= len(shells) <= 60  # ~55-56 shells depending on fiducial H0/Om0

    rng = np.random.default_rng(7)
    npix = sht.nside2npix(16)
    delta = rng.standard_normal((len(shells), npix))

    mpc = glass.MultiPlaneConvergence(cosmo)
    for d, w in zip(delta, shells, strict=True):
        mpc.add_window(d.copy(), w)
    mpc.add_plane(np.zeros(npix, dtype=np.float64), 1090.0)
    kappa_cmb_glass = mpc.kappa.copy()

    kappa_cmb_ours = np.asarray(
        lensing.born_lensing(jnp.asarray(delta), jnp.asarray(z_eff), jnp.asarray(w_lens), jnp.asarray(chi), jnp.asarray(h_over_h0), cosmo.Omega_m0, chi_cmb=chi_cmb, quadrature=False, return_shells=False).kappa_cmb
    )
    # Matches GLASS to ~4e-10 across 56 shells (CAMB angular_diameter_distance2 spline)
    np.testing.assert_allclose(kappa_cmb_ours, kappa_cmb_glass, rtol=1e-9, atol=1e-9)


def test_gaussian_alm_key_latent_equivalence_and_power():
    """Verify explicit key/latent equivalence, no-hidden-RNG check, and ensemble C_ell recovery."""
    lmax = 64
    ell = np.arange(lmax + 1, dtype=np.float64)
    cl = np.zeros(lmax + 1)
    cl[2:] = 1e-6 / (ell[2:] + 10.0) ** 2

    key = jax.random.PRNGKey(1234)
    z = lognormal.white_noise_latents(key, lmax)
    alm_key = cmb.gaussian_alm(jnp.asarray(cl), key=key, lmax=lmax)
    alm_lat = cmb.gaussian_alm(jnp.asarray(cl), latents=z, lmax=lmax)
    np.testing.assert_array_equal(np.asarray(alm_key), np.asarray(alm_lat))

    with pytest.raises(ValueError):
        cmb.gaussian_alm(jnp.asarray(cl))
    with pytest.raises(ValueError):
        cmb.gaussian_alm(jnp.asarray(cl), latents=z, key=key)

    # Check gradient w.r.t. cl is finite (0 where cl == 0)
    def loss_cl(c):
        a = cmb.gaussian_alm(c, latents=z, lmax=lmax)
        return jnp.sum(sht.alm2cl(a, lmax=lmax))

    g_cl = np.asarray(jax.grad(loss_cl)(jnp.asarray(cl)))
    assert np.all(np.isfinite(g_cl))
    assert g_cl[0] == 0.0 and g_cl[1] == 0.0

    # Ensemble power check over 40 draws
    keys = jax.random.split(jax.random.PRNGKey(99), 40)
    cls_emp = np.mean(
        [np.asarray(sht.alm2cl(cmb.gaussian_alm(jnp.asarray(cl), key=k, lmax=lmax), lmax=lmax)) for k in keys],
        axis=0,
    )
    # Band-averaged over ell in [20, 64]
    m = ell >= 20
    w = 2 * ell[m] + 1
    ratio = np.sum(w * cls_emp[m]) / np.sum(w * cl[m])
    # Cosmic variance on sum of modes over 40 skies: ~0.008
    assert abs(ratio - 1.0) < 0.04


def test_observe_cmb_response_filter_mask_and_noise_paths():
    """Verify observe_cmb harmonic transfer, noise, masks, alm input, and separate noise_mask."""
    nside = 32
    lmax = 64
    npix = sht.nside2npix(nside)
    ell = np.arange(lmax + 1, dtype=np.float64)

    cl_sig = np.zeros(lmax + 1)
    cl_sig[2:] = 2e-7 / (ell[2:] + 20.0) ** 2
    cl_noise = np.zeros(lmax + 1)
    cl_noise[2:] = 5e-8 * (1.0 + (ell[2:] / 40.0) ** 2)

    resp = np.ones(lmax + 1)
    resp[2:] = 0.98 - 0.001 * ell[2:]
    filt = ((ell >= 4) & (ell <= 50)).astype(np.float64)

    rng = np.random.default_rng(55)
    mask = np.clip(0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, npix)), 0.0, 1.0)
    noise_mask_sep = mask**0.78

    k_sig = jax.random.PRNGKey(1)
    k_noise = jax.random.PRNGKey(2)
    sig_alm = cmb.gaussian_alm(jnp.asarray(cl_sig), key=k_sig, lmax=lmax)
    sig_map = sht.alm2map(sig_alm, nside, lmax=lmax, spin=0)

    # 1. Exact key vs noise_latents equivalence
    z_noise = lognormal.white_noise_latents(k_noise, lmax)
    obs_key = observe_cmb(
        sig_map,
        lmax=lmax,
        response_ell=jnp.asarray(resp),
        filter_ell=jnp.asarray(filt),
        mask=jnp.asarray(mask),
        noise_cl=jnp.asarray(cl_noise),
        key=k_noise,
    )
    obs_lat = observe_cmb(
        sig_map,
        lmax=lmax,
        response_ell=jnp.asarray(resp),
        filter_ell=jnp.asarray(filt),
        mask=jnp.asarray(mask),
        noise_cl=jnp.asarray(cl_noise),
        noise_latents=z_noise,
    )
    np.testing.assert_array_equal(np.asarray(obs_key), np.asarray(obs_lat))

    # 2. Separate noise_mask == mask agrees with shared-mask single-SHT path to machine precision
    obs_sep_same = observe_cmb(
        sig_map,
        lmax=lmax,
        response_ell=jnp.asarray(resp),
        filter_ell=jnp.asarray(filt),
        mask=jnp.asarray(mask),
        noise_cl=jnp.asarray(cl_noise),
        noise_latents=z_noise,
        noise_mask=jnp.asarray(mask),
    )
    np.testing.assert_allclose(np.asarray(obs_sep_same), np.asarray(obs_lat), rtol=1e-13, atol=1e-15)

    # 3. input_is_alm=True matches map input on a bandlimited signal (up to niter=3 quadrature ~1e-5)
    obs_from_alm = observe_cmb(
        sig_alm,
        nside=nside,
        lmax=lmax,
        response_ell=jnp.asarray(resp),
        filter_ell=jnp.asarray(filt),
        mask=jnp.asarray(mask),
        noise_cl=jnp.asarray(cl_noise),
        noise_latents=z_noise,
        input_is_alm=True,
    )
    rms = float(np.sqrt(np.mean(np.asarray(obs_from_alm) ** 2)))
    diff_rms = float(np.sqrt(np.mean((np.asarray(obs_lat) - np.asarray(obs_from_alm)) ** 2)))
    assert diff_rms / rms < 1e-5

    # 4. Exact harmonic transfer check on full sky (input_is_alm=True): F_l (R_l sig + n)
    obs_full = observe_cmb(
        sig_alm,
        nside=nside,
        lmax=lmax,
        response_ell=jnp.asarray(resp),
        filter_ell=jnp.asarray(filt),
        noise_cl=jnp.asarray(cl_noise),
        noise_latents=z_noise,
        input_is_alm=True,
    )
    obs_alm = sht.map2alm(obs_full, lmax, spin=0, niter=5)
    noise_alm = cmb.gaussian_alm(jnp.asarray(cl_noise), latents=z_noise, lmax=lmax)
    expected_alm = sht.almxfl(
        sht.almxfl(sig_alm, jnp.asarray(resp), lmax=lmax) + noise_alm,
        jnp.asarray(filt),
        lmax=lmax,
    )
    cl_obs = np.asarray(sht.alm2cl(obs_alm, lmax=lmax))
    cl_exp = np.asarray(sht.alm2cl(expected_alm, lmax=lmax))
    np.testing.assert_allclose(cl_obs[4:51], cl_exp[4:51], rtol=1e-5)
    assert np.max(cl_obs[52:]) < 1e-14 * np.max(cl_obs[4:51])

    # 5. Fast path (no filter/response/noise) is exact map * mask
    obs_mask_only = observe_cmb(sig_map, mask=jnp.asarray(mask))
    np.testing.assert_allclose(np.asarray(obs_mask_only), np.asarray(sig_map) * mask, rtol=1e-15)

    # 6. Non-separable noise_mask scales noise independently of signal
    obs_nonsep = observe_cmb(
        sig_alm,
        nside=nside,
        lmax=lmax,
        response_ell=jnp.asarray(resp),
        filter_ell=jnp.asarray(filt),
        mask=jnp.asarray(mask),
        noise_cl=jnp.asarray(cl_noise),
        noise_latents=z_noise,
        noise_mask=jnp.asarray(noise_mask_sep),
        input_is_alm=True,
    )
    sig_only = observe_cmb(
        sig_alm,
        nside=nside,
        lmax=lmax,
        response_ell=jnp.asarray(resp),
        filter_ell=jnp.asarray(filt),
        mask=jnp.asarray(mask),
        input_is_alm=True,
    )
    noise_only_map = sht.alm2map(
        sht.almxfl(noise_alm, jnp.asarray(filt), lmax=lmax), nside, lmax=lmax, spin=0
    )
    np.testing.assert_allclose(
        np.asarray(obs_nonsep),
        np.asarray(sig_only) + np.asarray(noise_only_map) * noise_mask_sep,
        rtol=1e-13,
        atol=1e-15,
    )

    # 7. Noise without key or latents fails loudly
    with pytest.raises(ValueError):
        observe_cmb(sig_map, lmax=lmax, noise_cl=jnp.asarray(cl_noise))


def test_cmb_x_galaxy_bandpower_grad_vs_fd():
    """Verify gradients of a masked kappa_CMB x galaxy bandpower w.r.t. latents and amplitude."""
    nside = 16
    lmax = 24
    n_shells = 4
    npix = sht.nside2npix(nside)
    ell = np.arange(lmax + 1, dtype=np.float64)

    # Smooth positive-definite shell spectra
    base = np.zeros(lmax + 1)
    base[1:] = 2e-4 / (ell[1:] + 15.0) ** 1.3
    cls_shells = np.zeros((n_shells, n_shells, lmax + 1))
    for i in range(n_shells):
        for j in range(n_shells):
            lag = abs(i - j)
            cls_shells[i, j] = np.exp(-0.6 * lag) * base
    cls_shells_j = jnp.asarray(cls_shells)

    z_eff = jnp.asarray([0.25, 0.60, 1.05, 1.60])
    w_lens = jnp.asarray([0.30, 0.35, 0.45, 0.55])
    omega_m0 = 0.315
    chi, h_over_h0 = theory.distance_and_hubble(theory.Cosmology(omega_m=omega_m0), z_eff)
    chi_cmb, _ = theory.distance_and_hubble(theory.Cosmology(omega_m=omega_m0), jnp.asarray(1090.0))

    w_cmb = lensing.born_weights(chi_cmb, z_eff, w_lens, chi, h_over_h0, omega_m0)
    cl_shells_kk = jnp.einsum("i,j,ijl->l", w_cmb, w_cmb, cls_shells_j)
    # Tail carries ~40% of total power
    cl_tail0 = 0.65 * cl_shells_kk
    cl_noise = jnp.asarray(np.where(ell >= 2, 1e-8 * (1.0 + (ell / 20.0) ** 2), 0.0))

    resp_base = jnp.asarray(np.where(ell >= 2, 0.99 - 0.002 * ell, 0.0))
    filt = jnp.asarray(((ell >= 4) & (ell <= 20)).astype(np.float64))
    mask_k = jnp.asarray((np.arange(npix) < (3 * npix) // 4).astype(np.float64))
    mask_g = jnp.asarray((np.arange(npix) >= npix // 4).astype(np.float64))
    gal_weights = jnp.asarray([0.2, 0.5, 0.3, 0.0])  # galaxy lens bin weighted across shells
    band = jnp.asarray(((ell >= 6) & (ell <= 18)).astype(np.float64))
    band = band / jnp.sum(band)

    def kg_bandpower(amp, resp_amp, z_matter, z_tail, z_noise):
        deltas = lognormal.lognormal_shells(
            amp * cls_shells_j, z_matter, nside, lmax=lmax, ncorr=2, cltol=1e-12
        )
        res = born_lensing(
            deltas,
            z_eff,
            w_lens,
            chi,
            h_over_h0,
            omega_m0,
            chi_cmb=chi_cmb,
            cl_tail=amp * cl_tail0,
            tail_latents=z_tail,
            lmax=lmax,
        )
        kappa_obs = observe_cmb(
            res.kappa_cmb,
            lmax=lmax,
            response_ell=resp_amp * resp_base,
            filter_ell=filt,
            mask=mask_k,
            noise_cl=cl_noise,
            noise_latents=z_noise,
            niter=3,
        )
        delta_g = jnp.tensordot(gal_weights, deltas, axes=(0, 0)) * mask_g
        alm_k = sht.map2alm(kappa_obs, lmax, spin=0, niter=3)
        alm_g = sht.map2alm(delta_g, lmax, spin=0, niter=3)
        cl_kg = sht.alm2cl(alm_k, alm_g, lmax=lmax)
        return jnp.sum(band * cl_kg)

    n_real = 2 * sht.nalm(lmax) - lmax - 1
    rng = np.random.default_rng(2026)
    z_m0 = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    z_t0 = jnp.asarray(rng.standard_normal(n_real))
    z_n0 = jnp.asarray(rng.standard_normal(n_real))
    amp0 = jnp.asarray(1.0)
    ramp0 = jnp.asarray(1.0)

    f_jit = jax.jit(kg_bandpower)
    grads = jax.jit(jax.grad(kg_bandpower, argnums=(0, 1, 2, 3, 4)))(
        amp0, ramp0, z_m0, z_t0, z_n0
    )
    g_amp, g_ramp, g_zm, g_zt, g_zn = grads

    eps = 1e-6
    fd_amp = (f_jit(amp0 + eps, ramp0, z_m0, z_t0, z_n0) - f_jit(amp0 - eps, ramp0, z_m0, z_t0, z_n0)) / (2 * eps)
    np.testing.assert_allclose(float(g_amp), float(fd_amp), rtol=1e-6, atol=1e-12)

    fd_ramp = (f_jit(amp0, ramp0 + eps, z_m0, z_t0, z_n0) - f_jit(amp0, ramp0 - eps, z_m0, z_t0, z_n0)) / (2 * eps)
    np.testing.assert_allclose(float(g_ramp), float(fd_ramp), rtol=1e-6, atol=1e-12)

    for idx, (g_arr, z_arr) in enumerate([(g_zm, z_m0), (g_zt, z_t0), (g_zn, z_n0)]):
        v = rng.standard_normal(z_arr.shape)
        v = jnp.asarray(v / np.linalg.norm(v))
        args_p = [amp0, ramp0, z_m0, z_t0, z_n0]
        args_m = [amp0, ramp0, z_m0, z_t0, z_n0]
        args_p[idx + 2] = z_arr + eps * v
        args_m[idx + 2] = z_arr - eps * v
        fd_dir = (f_jit(*args_p) - f_jit(*args_m)) / (2 * eps)
        ad_dir = jnp.sum(g_arr * v)
        np.testing.assert_allclose(float(ad_dir), float(fd_dir), rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("grid", ["healpix", "GL"])
def test_born_cmb_power_matched_tail_default_and_streaming(grid: str):
    """Verify (cl_cmb_full, shell_cls) power-matched residual tail across stacked, streaming, HEALPix, and GL."""
    nside, lmax, n_shells = 16, 24, 5
    ncorr, l_switch = 1, 10
    ell = np.arange(lmax + 1, dtype=np.float64)
    base = np.zeros(lmax + 1, dtype=np.float64)
    base[2:] = 2e-4 / (ell[2:] + 15.0) ** 1.3
    cls_shells = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        for j in range(n_shells):
            lag = abs(i - j)
            if lag <= ncorr:
                cls_shells[i, j] = np.exp(-0.6 * lag) * base
            else:
                cls_shells[i, j] = np.where((ell >= 2) & (ell < l_switch), -0.02 * np.exp(-0.2 * lag) * base, 0.0)
    cls_j = jnp.asarray(cls_shells)

    z_eff = jnp.asarray([0.2, 0.5, 0.85, 1.3, 1.8])
    w_lens = jnp.asarray([0.25, 0.30, 0.35, 0.40, 0.45])
    om0 = jnp.asarray(0.31)
    chi, h_over_h0 = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), z_eff)
    chi_cmb, _ = theory.distance_and_hubble(theory.Cosmology(omega_m=om0), jnp.asarray(1090.0))
    w_cmb = lensing.born_weights(chi_cmb, z_eff, w_lens, chi, h_over_h0, om0)

    cl_shells_eff = jnp.einsum(
        "i,j,ijl->l",
        w_cmb,
        w_cmb,
        jnp.where(
            jnp.asarray(
                (np.abs(np.arange(n_shells)[:, None] - np.arange(n_shells)[None, :]) <= ncorr)[:, :, None]
                | (ell < l_switch)[None, None, :]
            ),
            cls_j,
            0.0,
        ),
    )
    cl_cmb_full = 1.6 * cl_shells_eff
    cl_tail_exp = cmb.tail_power_spectrum(
        cl_cmb_full, cls_j, w_cmb, ncorr=ncorr, ncorr_full_below_ell=l_switch
    )
    np.testing.assert_allclose(np.asarray(cl_shells_eff + cl_tail_exp), np.asarray(cl_cmb_full), rtol=1e-13, atol=1e-16)

    n_real = 2 * sht.nalm(lmax) - lmax - 1
    rng = np.random.default_rng(777)
    z_m = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    z_t = jnp.asarray(rng.standard_normal(n_real))

    gls = lognormal.solve_gaussian_spectra(
        cls_j, ncorr=ncorr, ncorr_full_below_ell=l_switch, cltol=1e-12
    )
    alms = lognormal.correlate_latents(
        gls, z_m, lmax=lmax, ncorr=ncorr, ncorr_full_below_ell=l_switch
    )
    variances = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T)
    deltas = lognormal.gaussian_alms_to_lognormal_shells(alms, variances, nside, lmax=lmax, grid=grid)

    k_default = lensing.born_lensing(deltas, z_eff, w_lens, chi, h_over_h0, om0, chi_cmb=chi_cmb, cl_cmb_full=cl_cmb_full, shell_cls=cls_j, ncorr=ncorr, ncorr_full_below_ell=l_switch, tail_latents=z_t, lmax=lmax, return_shells=False).kappa_cmb
    k_explicit = lensing.born_lensing(deltas, z_eff, w_lens, chi, h_over_h0, om0, chi_cmb=chi_cmb, cl_tail=cl_tail_exp, tail_latents=z_t, lmax=lmax, return_shells=False).kappa_cmb
    res_lensing = born_lensing(
        deltas,
        z_eff,
        w_lens,
        chi,
        h_over_h0,
        om0,
        chi_cmb=chi_cmb,
        cl_cmb_full=cl_cmb_full,
        shell_cls=cls_j,
        ncorr=ncorr,
        ncorr_full_below_ell=l_switch,
        tail_latents=z_t,
        lmax=lmax,
        return_shells=False,
    )
    res_stream = lensing.stream_born_lensing(
        alms,
        variances,
        z_eff,
        w_lens,
        chi,
        h_over_h0,
        om0,
        nside=nside,
        lmax=lmax,
        grid=grid,
        chi_cmb=chi_cmb,
        cl_cmb_full=cl_cmb_full,
        shell_cls=cls_j,
        ncorr=ncorr,
        ncorr_full_below_ell=l_switch,
        tail_latents=z_t,
    )
    np.testing.assert_allclose(np.asarray(k_default), np.asarray(k_explicit), rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(np.asarray(res_lensing.kappa_cmb), np.asarray(k_explicit), rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(np.asarray(res_stream.kappa_cmb), np.asarray(k_explicit), rtol=1e-13, atol=1e-15)

    # Differentiability w.r.t. omega_m0, cl_cmb_full scale, and tail latents
    def loss_fn(om, amp_full, zt):
        chi_l, h_l = theory.distance_and_hubble(theory.Cosmology(omega_m=om), z_eff)
        chi_c, _ = theory.distance_and_hubble(theory.Cosmology(omega_m=om), jnp.asarray(1090.0))
        r = lensing.stream_born_lensing(
            alms,
            variances,
            z_eff,
            w_lens,
            chi_l,
            h_l,
            om,
            nside=nside,
            lmax=lmax,
            grid=grid,
            chi_cmb=chi_c,
            cl_cmb_full=amp_full * cl_cmb_full,
            shell_cls=cls_j,
            ncorr=ncorr,
            ncorr_full_below_ell=l_switch,
            tail_latents=zt,
        )
        return jnp.mean(r.kappa_cmb**2)

    loss_jit = jax.jit(loss_fn)
    g_om, g_af, g_zt = jax.jit(jax.grad(loss_fn, argnums=(0, 1, 2)))(om0, jnp.asarray(1.0), z_t)
    eps = 1e-6
    fd_om = (loss_jit(om0 + eps, 1.0, z_t) - loss_jit(om0 - eps, 1.0, z_t)) / (2 * eps)
    fd_af = (loss_jit(om0, 1.0 + eps, z_t) - loss_jit(om0, 1.0 - eps, z_t)) / (2 * eps)
    np.testing.assert_allclose(float(g_om), float(fd_om), rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(float(g_af), float(fd_af), rtol=1e-6, atol=1e-12)

    v = jnp.asarray(rng.standard_normal(z_t.shape))
    v = v / jnp.linalg.norm(v)
    _, jvp_zt = jax.jvp(lambda z: loss_jit(om0, 1.0, z), (z_t,), (v,))
    vjp_zt = float(jnp.sum(g_zt * v))
    fd_zt = (loss_jit(om0, 1.0, z_t + eps * v) - loss_jit(om0, 1.0, z_t - eps * v)) / (2 * eps)
    np.testing.assert_allclose(float(jvp_zt), vjp_zt, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(vjp_zt, float(fd_zt), rtol=1e-6, atol=1e-12)
