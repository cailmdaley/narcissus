"""Unit tests for ``narcissus.images.reshear`` (Tractor subtract-and-reshear)."""

from __future__ import annotations

import galsim
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from narcissus.images.reshear import (
    _kgrid,
    _render_one_sersic,
    _template_and_grad_one_1b,
    compose_reduced_shear,
    ensure_hankel_table,
    fit_scenes_jax,
    measure_paired_shear_bias,
    polish_global_fluxes,
    precompute_psf_k,
    render_sersic_stamps,
    subtract_and_reshear_image,
)

jax.config.update("jax_enable_x64", True)


def _make_moffat_psf(size: int = 31, fwhm_pix: float = 3.8, beta: float = 3.5) -> np.ndarray:
    """Pixel-integrated Moffat PSF stamp normalized to unit sum."""
    psf_obj = galsim.Moffat(beta=beta, fwhm=fwhm_pix)
    im = psf_obj.drawImage(nx=size, ny=size, scale=1.0, method="auto")
    arr = np.asarray(im.array, dtype=np.float64)
    return (arr / arr.sum()).astype(np.float32)


def test_compose_reduced_shear_matches_galsim():
    """Mobius shear composition matches GalSim Shear matrix composition to <1e-7."""
    rng = np.random.default_rng(42)
    g1_int = rng.uniform(-0.5, 0.5, 40)
    g2_int = rng.uniform(-0.5, 0.5, 40)
    gam1 = rng.uniform(-0.08, 0.08, 40)
    gam2 = rng.uniform(-0.08, 0.08, 40)

    got_g1, got_g2 = compose_reduced_shear(g1_int, g2_int, gam1, gam2)
    for i in range(len(g1_int)):
        # GalSim shear composition: intrinsic shear first, then external lensing shear.
        s_int = galsim.Shear(g1=float(g1_int[i]), g2=float(g2_int[i]))
        s_ext = galsim.Shear(g1=float(gam1[i]), g2=float(gam2[i]))
        m_tot = s_ext.getMatrix() @ s_int.getMatrix()
        # M = S(g_tot) R(theta) => M M^T = S(g_tot) S(g_tot)^T.
        mmt = m_tot @ m_tot.T
        s_got = galsim.Shear(g1=float(got_g1[i]), g2=float(got_g2[i]))
        mmt_got = s_got.getMatrix() @ s_got.getMatrix().T
        np.testing.assert_allclose(mmt_got, mmt, atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("sersic_n,re_pix,g1,g2", [
    (0.5, 2.0, 0.25, -0.15),
    (1.0, 2.5, -0.30, 0.20),
    (2.5, 3.0, 0.15, 0.35),
    (4.0, 2.2, -0.20, -0.25),
])
def test_render_sersic_parity_with_galsim(sersic_n, re_pix, g1, g2):
    """Fourier-Hankel JAX renderer matches GalSim pixel-PSF Sersic profiles."""
    psf = _make_moffat_psf(size=31, fwhm_pix=3.8, beta=3.5)
    stamp_s = 48
    dx, dy = 0.37, -0.41
    flux = 150.0
    cen = (stamp_s - 1) / 2.0

    got = render_sersic_stamps(
        np.array([cen + dx]),
        np.array([cen + dy]),
        np.array([re_pix]),
        np.array([sersic_n]),
        np.array([g1]),
        np.array([g2]),
        np.array([flux]),
        psf,
        stamp_s=stamp_s,
    )[0]

    gsp = galsim.GSParams(folding_threshold=1e-4, maxk_threshold=1e-4)
    psf_gs = galsim.InterpolatedImage(
        galsim.Image(psf.astype(np.float64), scale=1.0),
        normalization="flux",
        gsparams=gsp,
    )
    gal_gs = galsim.Sersic(n=sersic_n, half_light_radius=re_pix, flux=flux, gsparams=gsp)
    gal_gs = gal_gs.shear(g1=g1, g2=g2).shift(dx, dy)
    ref = galsim.Convolve(gal_gs, psf_gs, gsparams=gsp).drawImage(
        nx=stamp_s, ny=stamp_s, scale=1.0, method="no_pixel", dtype=np.float64
    ).array

    rel_rms = np.sqrt(np.mean((got - ref) ** 2)) / np.max(ref)
    assert rel_rms < 5e-4, f"n={sersic_n}: rel_rms={rel_rms:.3e}"
    # Verify quadrupole sign matches GalSim exactly.
    mom_got = galsim.hsm.FindAdaptiveMom(galsim.Image(got.astype(np.float64), scale=1.0))
    mom_ref = galsim.hsm.FindAdaptiveMom(galsim.Image(ref.astype(np.float64), scale=1.0))
    assert abs(mom_got.observed_shape.g1 - mom_ref.observed_shape.g1) < 5e-4
    assert abs(mom_got.observed_shape.g2 - mom_ref.observed_shape.g2) < 5e-4


def test_analytic_jacobian_matches_jax_jacfwd():
    """Analytic k-space Sersic derivatives match jax.jacfwd."""
    stamp_s = 32
    fft_n = 2 * stamp_s
    psf = _make_moffat_psf(size=25, fwhm_pix=3.6)
    psf_k = precompute_psf_k(psf, fft_n)
    kx, ky = _kgrid(fft_n, dtype=jnp.float32)
    tbl = jnp.asarray(ensure_hankel_table()["s_hat"], dtype=jnp.float32)

    theta = jnp.array([0.25, -0.35, np.log(2.3), 1.7, 0.22, -0.18], dtype=jnp.float32)
    x0, y0 = jnp.float32(16.0), jnp.float32(16.0)
    pt = jnp.bool_(False)

    _t0, dt_analytic = _template_and_grad_one_1b(
        theta, x0, y0, pt, psf_k, kx, ky, tbl, stamp_s, fft_n
    )

    def _primal(th):
        return _render_one_sersic(
            x0 + th[0], y0 + th[1], th[2], th[3], th[4], th[5],
            pt, psf_k, kx, ky, tbl, stamp_s, fft_n,
        )

    dt_ad = jax.jacfwd(_primal)(theta)  # (S, S, 6)
    dt_ad = jnp.moveaxis(dt_ad, -1, 0)
    np.testing.assert_allclose(
        np.asarray(dt_analytic), np.asarray(dt_ad), atol=2e-4, rtol=2e-3
    )


def test_fit_scenes_recovers_isolated_and_blended_truth():
    """Joint JAX Tractor fit recovers centroids, shapes, and fluxes of blends and stars."""
    psf = _make_moffat_psf(size=31, fwhm_pix=3.8)
    h, w = 128, 128
    # Two close blended galaxies (6 px apart ~ 1.1") + 1 isolated galaxy + 1 star.
    x_true = np.array([42.3, 48.1, 90.4, 30.7])
    y_true = np.array([45.6, 47.2, 88.2, 92.5])
    re_true = np.array([2.2, 1.8, 3.1, 0.5])
    n_true = np.array([1.0, 2.0, 1.5, 1.0])
    g1_true = np.array([0.25, -0.20, 0.10, 0.0])
    g2_true = np.array([-0.15, 0.30, -0.25, 0.0])
    f_true = np.array([400.0, 280.0, 500.0, 900.0])
    is_star = np.array([False, False, False, True])

    res = subtract_and_reshear_image(
        np.zeros((h, w), dtype=np.float32),
        x_true, y_true, re_true, n_true, g1_true, g2_true, f_true, psf,
        gamma1=0.0, gamma2=0.0, is_star=is_star, return_model_and_residual=True,
    )
    img_clean = res.model
    assert img_clean is not None

    rng = np.random.default_rng(7)
    sigma = 0.05
    img_noisy = img_clean + rng.normal(0.0, sigma, size=(h, w)).astype(np.float32)
    ivar = np.full((h, w), 1.0 / (sigma * sigma), dtype=np.float32)

    # Perturb initial detection positions by ~0.3 px.
    x_det = x_true + np.array([0.25, -0.30, 0.20, -0.15])
    y_det = y_true + np.array([-0.20, 0.28, -0.18, 0.22])

    fit = fit_scenes_jax(
        img_noisy, ivar, x_det, y_det, psf,
        re_guess_pix=np.array([1.8, 1.5, 2.5, 1.0]),
        flux_guess=f_true,
        is_star=is_star,
        n_iter=15,
    )
    assert np.all(fit.ok)
    assert np.max(np.abs(fit.x_fit - x_true)) < 0.03
    assert np.max(np.abs(fit.y_fit - y_true)) < 0.03
    assert np.max(np.abs(fit.flux - f_true) / f_true) < 0.02
    assert np.max(np.abs(fit.g1[:3] - g1_true[:3])) < 0.02
    assert np.max(np.abs(fit.g2[:3] - g2_true[:3])) < 0.02
    assert fit.fracflux[0] > 0.02 and fit.fracflux[2] < 1e-3


def test_zero_shear_and_star_preservation():
    """Zero shear is an exact identity and bright non-PSF stars are untouched."""
    psf = _make_moffat_psf(size=31, fwhm_pix=3.8)
    h, w = 96, 96
    rng = np.random.default_rng(11)
    img = rng.normal(0.0, 0.5, size=(h, w)).astype(np.float32)
    # Add a saturated bright star with horizontal/vertical diffraction spikes at (25, 25).
    img[25, 10:41] += 5000.0
    img[10:41, 25] += 5000.0
    img[23:28, 23:28] = 65000.0

    x = np.array([25.0, 68.4])
    y = np.array([25.0, 66.2])
    re = np.array([0.5, 2.4])
    ns = np.array([1.0, 1.2])
    g1 = np.array([0.0, 0.2])
    g2 = np.array([0.0, -0.1])
    flux = np.array([2e5, 300.0])
    is_star = np.array([True, False])

    # Zero shear identity
    r0 = subtract_and_reshear_image(
        img, x, y, re, ns, g1, g2, flux, psf, gamma1=0.0, gamma2=0.0, is_star=is_star
    )
    np.testing.assert_array_equal(r0.resheared, img)
    assert r0.n_galaxies_resheared == 0
    assert r0.n_stars_preserved == 1

    # Reshearing galaxy leaves the bright star patch bit-for-bit identical!
    rp = subtract_and_reshear_image(
        img, x, y, re, ns, g1, g2, flux, psf,
        gamma1=np.array([0.05, 0.03]), gamma2=0.0, is_star=is_star,
        return_model_and_residual=True,
    )
    assert rp.n_galaxies_resheared == 1
    assert rp.n_stars_preserved == 1
    np.testing.assert_array_equal(rp.resheared[5:45, 5:45], img[5:45, 5:45])
    # Galaxy delta conserves total flux to numerical precision.
    assert abs(float(np.sum(rp.delta))) / 300.0 < 1e-3
    assert np.max(np.abs(rp.delta[50:85, 50:85])) > 0.03


def test_global_flux_polish_reduces_blend_residual():
    """Global flux polish recovers exact true fluxes in a close blend."""
    psf = _make_moffat_psf(size=25, fwhm_pix=3.5)
    h, w = 80, 80
    x = np.array([38.0, 42.5])
    y = np.array([40.0, 41.0])
    re = np.array([2.2, 1.9])
    ns = np.array([1.0, 1.5])
    g1 = np.array([0.15, -0.20])
    g2 = np.array([0.05, 0.10])
    f_true = np.array([300.0, 220.0])

    img = subtract_and_reshear_image(
        np.zeros((h, w), dtype=np.float32),
        x, y, re, ns, g1, g2, f_true, psf, 0.0, 0.0,
        return_model_and_residual=True,
    ).model
    assert img is not None
    ivar = np.ones_like(img)

    f_bad = np.array([250.0, 270.0])
    f_pol = polish_global_fluxes(
        img, ivar, x, y, re, ns, g1, g2, f_bad, psf, n_sweeps=25
    )
    np.testing.assert_allclose(f_pol, f_true, rtol=2e-3)


def test_noiseless_multi_z_blend_exact_closure_and_position_shear():
    """Noiseless two-redshift blended pair closes exactly under subtract-and-reshear."""
    psf = _make_moffat_psf(size=31, fwhm_pix=3.8)
    h, w = 96, 96
    # Close pair: target (z=0.9) blended with foreground neighbour (z=0.3) 5 px (~0.9") away.
    x = np.array([48.0, 53.0])
    y = np.array([48.0, 48.0])
    re = np.array([2.2, 2.0])
    ns = np.array([1.0, 1.4])
    g1 = np.array([0.15, -0.10])
    g2 = np.array([-0.10, 0.20])
    flux = np.array([250.0, 180.0])

    # Unsheared base image
    base = subtract_and_reshear_image(
        np.zeros((h, w), dtype=np.float32),
        x, y, re, ns, g1, g2, flux, psf, 0.0, 0.0,
        return_model_and_residual=True,
    ).model
    assert base is not None

    # Fit Tractor to the unsheared image (high S/N noiseless limit)
    ivar = np.full((h, w), 1e4, dtype=np.float32)
    fit = fit_scenes_jax(
        base, ivar, x, y, psf, re_guess_pix=re, flux_guess=flux, n_iter=20,
        prior_sig=(2.0, 2.0, 3.0, 3.0, 2.0, 2.0),
    )

    # Apply redshift-dependent shear: target gets g_bg = 0.03, foreground neighbour gets g_fg = 0.01.
    gam_pos = np.array([0.03, 0.01])
    gam_neg = -gam_pos

    for shear_pos in (False, True):
        # Ground-truth resheared scenes (applying true shear to base image with exact truth params)
        gt_p = subtract_and_reshear_image(
            base,
            x, y, re, ns, g1, g2, flux, psf, gam_pos, 0.0,
            shear_positions=shear_pos,
        ).resheared
        gt_m = subtract_and_reshear_image(
            base,
            x, y, re, ns, g1, g2, flux, psf, gam_neg, 0.0,
            shear_positions=shear_pos,
        ).resheared

        # Subtract-and-reshear from fitted Tractor parameters
        sr_p = subtract_and_reshear_image(
            base, fit.x_fit, fit.y_fit, fit.re_pix, fit.sersic_n,
            fit.g1, fit.g2, fit.flux, psf, gam_pos, 0.0,
            shear_positions=shear_pos,
        ).resheared
        sr_m = subtract_and_reshear_image(
            base, fit.x_fit, fit.y_fit, fit.re_pix, fit.sersic_n,
            fit.g1, fit.g2, fit.flux, psf, gam_neg, 0.0,
            shear_positions=shear_pos,
        ).resheared

        # Compare HSM ellipticity difference of target (at center 48, 48)
        def _e1(im):
            m = galsim.hsm.FindAdaptiveMom(
                galsim.Image(im[24:72, 24:72].astype(np.float64), scale=1.0),
                guess_centroid=galsim.PositionD(24.5, 24.5),
            )
            return float(m.observed_shape.g1)

        de_gt = _e1(gt_p) - _e1(gt_m)
        de_sr = _e1(sr_p) - _e1(sr_m)
        assert abs(de_sr / de_gt - 1.0) < 5e-3, f"shear_pos={shear_pos}: sr={de_sr:.6f}, gt={de_gt:.6f}"


def test_measure_paired_shear_bias_with_selection():
    """Paired shear-bias estimator recovers exact m with selection response R_S."""
    rng = np.random.default_rng(123)
    n = 4000
    gamma = 0.02
    r_g = 0.72
    m_true = -0.025
    e_int = rng.normal(0.0, 0.25, n)
    ep = e_int + r_g * (1.0 + m_true) * gamma
    em = e_int - r_g * (1.0 + m_true) * gamma
    rp = np.full(n, r_g)
    rm = np.full(n, r_g)
    patch = np.arange(n) % 20

    res = measure_paired_shear_bias(ep, em, rp, rm, gamma, patch=patch)
    assert abs(res["m"] - m_true) < 1e-10
    assert res["m_err"] < 1e-10
    assert abs(res["R_gamma"] - r_g) < 1e-12
    assert res["R_S"] == 0.0
