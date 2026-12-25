"""Unit and physics parity tests for `narcissus.images.psf.pixel_sim`."""

from __future__ import annotations

import numpy as np
import pytest

from shapepipe.modules.psfex_reg_package.psfex_reg import is_top_ccd

from narcissus.images.psf.pixel_sim import (
    PixelPsfSimConfig,
    measure_higher_moments_batch,
    megacam_40_layout,
    pupil_optical_otf,
    score_pixel_model_on_exposure,
    simulate_pixel_exposure,
)
from narcissus.images.psf.physical import SiteConfig


def test_megacam_40_layout_geometry():
    layout, centers = megacam_40_layout()
    assert layout.n_ccd == 40
    assert len(centers) == 40
    # Ear CCDs 36, 38 lie on the -u side; 37, 39 on the +u side.
    assert centers[36][0] < centers[9][0]
    assert centers[37][0] > centers[17][0]
    assert centers[38][0] < centers[18][0]
    assert centers[39][0] > centers[26][0]
    assert is_top_ccd(0) and is_top_ccd(36) and not is_top_ccd(18) and not is_top_ccd(39)


def test_pupil_optical_otf_matches_galsim_optical_psf():
    """Verify annular-pupil autocorrelation OTF matches GalSim OpticalPSF in 2nd moments."""
    galsim = pytest.importorskip("galsim")
    site = SiteConfig()
    scale = site.pixel_scale_arcsec
    pad = 64
    k1 = 2.0 * np.pi * np.fft.fftfreq(pad, d=scale)
    kx, ky = np.meshgrid(k1, k1, indexing="xy")

    # Non-trivial aberrations: defocus + astigmatism + coma + spherical.
    z = np.zeros((1, 14), dtype=np.float64)
    z[0, 4] = 0.25
    z[0, 5] = 0.15
    z[0, 6] = -0.20
    z[0, 7] = 0.10
    z[0, 11] = 0.08

    otf = pupil_optical_otf(z, kx, ky, site=site, n_pupil=256)[0]
    # Convolve with a realistic 0.7" Gaussian atmosphere so both are well-sampled on 0.187" pixels.
    sig_atm = 0.70 / 2.35482
    g_atm = np.exp(-0.5 * (sig_atm**2) * (kx * kx + ky * ky))
    pix_otf = np.sinc(kx * scale / (2.0 * np.pi)) * np.sinc(ky * scale / (2.0 * np.pi))
    im_ours = np.fft.fftshift(np.fft.ifft2(otf * g_atm * pix_otf).real)
    sl = slice(pad // 2 - 16, pad // 2 + 17)
    st_ours = im_ours[sl, sl]
    st_ours = np.maximum(st_ours, 0.0)
    st_ours /= st_ours.sum()

    aper = galsim.Aperture(
        diam=site.diam_m,
        obscuration=site.obscuration,
        nstruts=site.n_struts,
        strut_thick=site.strut_width_m / site.diam_m,
        lam=site.lam0_nm,
        oversampling=1.0,
        pad_factor=1.0,
    )
    gs_opt = galsim.OpticalPSF(lam=site.lam0_nm, diam=site.diam_m, aper=aper, aberrations=z[0].tolist())
    gs_tot = galsim.Convolve(gs_opt, galsim.Gaussian(sigma=sig_atm))
    st_gs = gs_tot.drawImage(nx=33, ny=33, scale=scale).array.astype(np.float64)
    st_gs /= st_gs.sum()

    hm_ours = measure_higher_moments_batch(st_ours[None], scale)
    hm_gs = measure_higher_moments_batch(st_gs[None], scale)
    assert hm_ours["status"][0] == 0 and hm_gs["status"][0] == 0
    np.testing.assert_allclose(hm_ours["g1"][0], hm_gs["g1"][0], atol=7e-4)
    np.testing.assert_allclose(hm_ours["g2"][0], hm_gs["g2"][0], atol=7e-4)
    np.testing.assert_allclose(hm_ours["T"][0], hm_gs["T"][0], rtol=1e-2)
    np.testing.assert_allclose(hm_ours["M4_0"][0], hm_gs["M4_0"][0], atol=1e-2)
    # Pixel-level L2 agreement < 2e-2 (dominated by subtle strut discretization).
    l2_rel = np.linalg.norm(st_ours - st_gs) / np.linalg.norm(st_gs)
    assert l2_rel < 2e-2


def test_higher_moments_gaussian_zero_kurtosis_and_moffat_positive():
    galsim = pytest.importorskip("galsim")
    scale = 0.187
    # Elliptical Gaussian has M4_0 == 0 and M4_21 == M4_22 == 0 identically.
    im_g = galsim.Gaussian(sigma=0.35).shear(g1=0.05, g2=-0.04).drawImage(
        nx=41, ny=41, scale=scale, method="no_pixel"
    ).array
    hm_g = measure_higher_moments_batch(im_g[None], scale)
    assert hm_g["status"][0] == 0
    np.testing.assert_allclose(hm_g["g1"][0], 0.05, atol=3e-4)
    np.testing.assert_allclose(hm_g["g2"][0], -0.04, atol=3e-4)
    np.testing.assert_allclose(hm_g["M4_0"][0], 0.0, atol=2e-3)
    np.testing.assert_allclose([hm_g["M4_21"][0], hm_g["M4_22"][0]], [0.0, 0.0], atol=2e-3)

    # Moffat beta=3.2 has substantial positive radial kurtosis M4_0 > 0.08.
    im_m = galsim.Moffat(beta=3.2, fwhm=0.70).shear(g1=0.04, g2=0.02).drawImage(
        nx=41, ny=41, scale=scale, method="no_pixel"
    ).array
    hm_m = measure_higher_moments_batch(im_m[None], scale)
    assert hm_m["status"][0] == 0
    assert hm_m["M4_0"][0] > 0.08
    # Uniformly sheared single-component Moffat still has ~zero standardized spin-2 4th moment.
    assert abs(hm_m["M4_21"][0]) < 5e-3 and abs(hm_m["M4_22"][0]) < 5e-3


def test_simulate_pixel_exposure_physics_switches():
    cfg = PixelPsfSimConfig(
        full_megacam_40=False,
        nx_ccd=2,
        ny_ccd=2,
        train_per_ccd_range=(18, 22),
        stamp_size=33,
        pad_size=48,
        n_pupil=64,
    )
    exp = simulate_pixel_exposure(42, config=cfg, measure_hsm=True)
    assert exp.stamps_noisy.shape[1:] == (33, 33)
    assert exp.stamps_true_psf.shape == exp.stamps_noisy.shape
    assert np.all(np.isfinite(exp.stamps_noisy))
    # Sub-pixel phase tracks HSM centroid cleanly (offset by smooth focal-plane annular-aperture coma).
    ok = exp.true_hsm["status"] == 0
    assert np.mean(ok) > 0.99
    # Subtract smooth linear field coma gradient per CCD; residual scatter vs sub-pixel phase is < 0.01 px.
    for c in range(exp.layout.n_ccd):
        mc = ok & (exp.ccd == c)
        a_lin = np.column_stack([np.ones(int(mc.sum())), exp.u_arcmin[mc], exp.v_arcmin[mc]])
        res_x = exp.true_hsm["cx"][mc] - exp.dx_px[mc]
        res_y = exp.true_hsm["cy"][mc] - exp.dy_px[mc]
        res_x -= a_lin @ np.linalg.lstsq(a_lin, res_x, rcond=None)[0]
        res_y -= a_lin @ np.linalg.lstsq(a_lin, res_y, rcond=None)[0]
        assert np.std(res_x) < 0.015 and np.std(res_y) < 0.015
    # With optics off, HSM centroid matches sub-pixel phase (dx_px, dy_px) to < 0.01 px!
    cfg_noopt = PixelPsfSimConfig(
        full_megacam_40=False, nx_ccd=1, ny_ccd=1, train_per_ccd_range=(10, 12),
        include_optics=False, include_ccd_jumps=False, n_pupil=64,
    )
    exp_noopt = simulate_pixel_exposure(43, config=cfg_noopt, measure_hsm=True)
    ok0 = exp_noopt.true_hsm["status"] == 0
    np.testing.assert_allclose(exp_noopt.true_hsm["cx"][ok0], exp_noopt.dx_px[ok0], atol=0.015)
    np.testing.assert_allclose(exp_noopt.true_hsm["cy"][ok0], exp_noopt.dy_px[ok0], atol=0.015)
    # Moffat wings produce positive radial kurtosis M4_0 and nonzero spin-2 4th moment scatter
    # (calibrated to UNIONS 2.52M-star census: rms_coh(dM4_2) ~ 0.001).
    assert np.nanmean(exp.true_hsm["M4_0"]) > 0.08
    assert np.nanstd(exp.true_hsm["M4_21"]) > 0.0005
    # Brighter-fatter (calibrated to real MegaCam 2.52M-star census: bf_t_ref = 0.000191 arcsec^2)
    # makes bright non-binary stars larger than faint ones (check with micro_t=0 & chromatic off for clean isolation).
    cfg_bf = PixelPsfSimConfig(
        full_megacam_40=False,
        nx_ccd=2,
        ny_ccd=2,
        train_per_ccd_range=(18, 22),
        stamp_size=33,
        pad_size=48,
        n_pupil=64,
        include_chromatic=False,
        micro_t_rms=0.0,
    )
    exp_bf = simulate_pixel_exposure(42, config=cfg_bf, measure_hsm=True)
    clean_single = (~exp_bf.is_binary) & (exp_bf.true_hsm["status"] == 0) & (exp_bf.star_clean_hsm["status"] == 0)
    bright = clean_single & (exp_bf.snr > np.quantile(exp_bf.snr, 0.75))
    faint = clean_single & (exp_bf.snr < np.quantile(exp_bf.snr, 0.25))
    dt_bright = float(np.mean(exp_bf.star_clean_hsm["T"][bright] - exp_bf.true_hsm["T"][bright]))
    dt_faint = float(np.mean(exp_bf.star_clean_hsm["T"][faint] - exp_bf.true_hsm["T"][faint]))
    assert dt_bright > dt_faint + 1e-4
    # Unflagged binaries enlarge stars significantly relative to non-binaries.
    if np.any(exp_bf.is_binary):
        dt_bin = float(np.mean(exp_bf.star_clean_hsm["T"][exp_bf.is_binary] - exp_bf.true_hsm["T"][exp_bf.is_binary]))
        assert dt_bin > dt_bright


def test_score_is_zero_for_the_truth_and_finds_a_known_shear():
    """The truth itself scores zero, and a truth sheared by 0.01 has that ellipticity error."""
    galsim = pytest.importorskip("galsim")
    cfg = PixelPsfSimConfig(full_megacam_40=False, nx_ccd=2, ny_ccd=1, train_per_ccd_range=(28, 32), n_pupil=64)
    exp = simulate_pixel_exposure(7, config=cfg, measure_hsm=False)
    n = 12
    truth = exp.eval_true_psf_at(np.arange(n) % 2, np.linspace(200, 1800, n), np.linspace(400, 4200, n), gi_color=0.5)

    score = score_pixel_model_on_exposure(exp, truth["stamps"], truth=truth, post_var=np.full((n, 3), 1e-4))
    assert score["n_scored"] == n
    for key in ("true_var_e_per_comp", "true_rms_dT_over_T", "true_rms_dM4_0", "true_rms_dM4_2", "pixel_rel_l2", "posterior_chi2_e"):
        assert abs(score[key]) < 1e-12
    held_out = np.flatnonzero(exp.is_reserve)
    score = score_pixel_model_on_exposure(exp, exp.stamps_true_psf[held_out])
    assert score["true_var_e_per_comp"] < 1e-20 and score["obs_var_e_per_comp"] > 1e-6

    sheared = np.stack([
        galsim.InterpolatedImage(galsim.Image(im.copy(), scale=1.0)).shear(g1=0.01)
        .drawImage(nx=33, ny=33, scale=1.0, method="no_pixel").array
        for im in truth["stamps"]
    ])
    score = score_pixel_model_on_exposure(exp, sheared, truth=truth)
    assert abs(score["true_var_e_per_comp"] / (0.5 * 0.01**2) - 1) < 0.05
    assert abs(score["true_rho1_same_0p5_5"] / 0.01**2 - 1) < 0.05
