"""Unit and closed-loop sanity tests for `narcissus.images.psf.pixel_models`."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.images.psf.pixel_models import (
    fit_predict_jax_rung1,
    fit_predict_jax_rung2,
    fit_predict_piff_oracle,
    fit_predict_rc2_pixels,
    fit_predict_wavediff_oracle,
    run_star_split_metacal,
    score_pixel_model_on_exposure,
    stamp_shift_fft,
    stratified_star_split,
)
from narcissus.images.psf.pixel_sim import (
    PixelPsfSimConfig,
    measure_higher_moments,
    simulate_galaxy_stamps,
    simulate_pixel_exposure,
    simulate_pixel_survey,
)


def test_stamp_shift_fft_roundtrip():
    galsim = pytest.importorskip("galsim")
    im = galsim.Moffat(beta=3.5, fwhm=0.75).drawImage(nx=33, ny=33, scale=0.187).array.astype(float)
    im /= im.sum()
    sh = stamp_shift_fft(im, 0.37, -0.41)
    hm = measure_higher_moments(sh, 0.187)
    assert hm.status == 0
    np.testing.assert_allclose(hm.cx, 0.37, atol=1e-2)
    np.testing.assert_allclose(hm.cy, -0.41, atol=1e-2)
    back = stamp_shift_fft(sh, -0.37, 0.41)
    np.testing.assert_allclose(back, im, atol=2e-4)


def test_stratified_star_split_disjoint_and_balanced():
    cfg = PixelPsfSimConfig(full_megacam_40=False, nx_ccd=2, ny_ccd=2, train_per_ccd_range=(24, 28), n_pupil=64)
    exp = simulate_pixel_exposure(101, config=cfg, measure_hsm=False)
    ma, mb = stratified_star_split(exp)
    assert not np.any(ma & mb)
    assert np.array_equal(ma | mb, ~exp.is_reserve)
    for c in range(exp.layout.n_ccd):
        na = int(np.sum(ma & (exp.ccd == c)))
        nb = int(np.sum(mb & (exp.ccd == c)))
        assert abs(na - nb) <= 1


def test_rc2_jax_rung1_rung2_piff_wavediff_end_to_end():
    cfg = PixelPsfSimConfig(
        full_megacam_40=False,
        nx_ccd=2,
        ny_ccd=2,
        train_per_ccd_range=(28, 32),
        reserve_fraction=0.20,
        stamp_size=33,
        pad_size=48,
        n_pupil=64,
    )
    exp = simulate_pixel_exposure(202, config=cfg, measure_hsm=True)
    res_idx = np.flatnonzero(exp.is_reserve)
    t_ccd = exp.ccd[res_idx]
    t_x = exp.x_px[res_idx]
    t_y = exp.y_px[res_idx]
    t_dx = exp.dx_px[res_idx]
    t_dy = exp.dy_px[res_idx]

    out_rc2 = fit_predict_rc2_pixels(exp, t_ccd, t_x, t_y, t_dx, t_dy, return_stages=True)
    sc_rc2 = score_pixel_model_on_exposure(exp, out_rc2["stamps"], res_idx)
    assert sc_rc2["true_rms_e"] < 0.015
    assert sc_rc2["pixel_rel_l2"] < 0.095

    out_r1 = fit_predict_jax_rung1(exp, t_ccd, t_x, t_y, t_dx, t_dy, n_pca_modes=3)
    sc_r1 = score_pixel_model_on_exposure(exp, out_r1["stamps"], res_idx, post_var_override=out_r1["post_var_tgt"])
    assert sc_r1["true_rms_e"] < 0.015
    assert np.isfinite(sc_r1["posterior_chi2_e"])

    out_r2 = fit_predict_jax_rung2(
        exp, t_ccd, t_x, t_y, t_dx, t_dy, target_gi_color=exp.gi_color[res_idx], n_pca_modes=3
    )
    sc_r2 = score_pixel_model_on_exposure(exp, out_r2["stamps"], res_idx)
    assert sc_r2["true_rms_e"] < 0.015

    out_piff = fit_predict_piff_oracle(exp, t_ccd, t_x, t_y, t_dx, t_dy, model_size=19)
    sc_piff = score_pixel_model_on_exposure(exp, out_piff["stamps"], res_idx)
    assert sc_piff["true_rms_e"] < 0.02

    out_wd = fit_predict_wavediff_oracle(exp, t_ccd, t_x, t_y, t_dx, t_dy, n_pupil=64)
    sc_wd = score_pixel_model_on_exposure(exp, out_wd["stamps"], res_idx)
    assert sc_wd["true_rms_e"] < 0.015


def test_star_split_metacal_zero_m_and_fit_noise_cancellation():
    cfg = PixelPsfSimConfig(
        full_megacam_40=False,
        nx_ccd=2,
        ny_ccd=1,
        train_per_ccd_range=(28, 32),
        stamp_size=33,
        pad_size=48,
        n_pupil=64,
        include_brighter_fatter=False,
        include_chromatic=False,
        include_binaries=False,
    )
    survey = simulate_pixel_survey(303, n_exp=2, config=cfg, measure_hsm=True)
    gals = simulate_galaxy_stamps(
        survey, n_galaxies=24, shear=(0.04, 0.0), snr_range=(200.0, 300.0), shape_noise_cancel=True, seed=9
    )
    out = run_star_split_metacal(survey, gals, psf_fitter=fit_predict_rc2_pixels)
    assert out["n_ok"] >= 20
    # Paired against true-PSF metacal on identical noise seeds, star-split <e_A e_B>/(R_A R_B)
    # and half-sample 1-pt estimators agree within small-N (24-galaxy, 14-star/half-CCD) noise.
    assert abs(out["m_AB_vs_true_2pt"]) < 0.04
    assert abs(0.5 * (out["m_A_1pt"] + out["m_B_1pt"]) - out["m_full_1pt"]) < 0.025
    assert np.isfinite(out["m_AB_opt_a_ind_sel"]) and np.isfinite(out["m_AB_opt_b_int_sel"])
    # Fit-noise cross-product cov_AB is smaller than auto variance AA/BB.
    assert out["psf_err_cov_AB_unresolved"] < 0.5 * (out["psf_err_var_AA"] + out["psf_err_var_BB"])
