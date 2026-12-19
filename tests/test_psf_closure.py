"""Integration and property tests for physical PSF component trace and `psf.closure`."""

from __future__ import annotations

import jax
import numpy as np
import pytest

from narcissus.contracts import RenderMode
from narcissus.images import psf
from narcissus.images.psf import (
    BENCHMARK_LEVELS,
    DEFAULT_CHIP_FLATNESS_AMP_ARCSEC2,
    DEFAULT_JITTER_SIGMA_ANISO_ARCSEC,
    DEFAULT_JITTER_SIGMA_ISO_ARCSEC,
    HELDOUT_LEVEL,
    AtmosphereConfig,
    ChromaticConfig,
    DriftConfig,
    FreshSpatialConfig,
    JitterKernel,
    OpticsConfig,
    OracleWienerFitter,
    PhysicalPsfConfig,
    PhysicalPsfField,
    SiteConfig,
    StarContaminationConfig,
    angular_power_spectrum,
    binary_moments_from_latents,
    brighter_fatter_moments,
    ccd_pathologies_from_latents,
    chip_flatness_delta_t,
    chip_flatness_from_latents,
    chromatic_size_factor,
    draw_psf_latents,
    fit_predict_fp6_gp8,
    fit_predict_poly_ccd,
    fit_predict_psfex_tuned,
    fit_predict_wiener_oracle,
    fresh_spatial_from_latents,
    generate_benchmark_case,
    generate_benchmark_ladder_cases,
    instrument_drift_from_latents,
    jitter_from_latents,
    megacam_layout,
    moments_to_et,
    noll_zernikes,
    paired_difference,
    powerlaw_lam_eff,
    render_gaussian_psf_stamp,
    rho_statistics,
    sed_beta_from_gi,
    shear_bias_from_rho,
    shrinkage_bias,
    simulate_star_moments,
    slice_trace,
    unweighted_moments,
    wiener_bound,
)

pytestmark = pytest.mark.decision("images_and_psf.psf_model")


def test_jitter_kernel_moments_and_calibration():
    pytest.importorskip("galsim")
    z = np.array([1.2, -0.7])
    jk = jitter_from_latents(z, sigma_aniso_arcsec=0.09, sigma_iso_arcsec=0.03)
    assert jk.qxx * jk.qyy - jk.qxy**2 > 0.0

    # Verify PhysicalPsfField convolution matches JitterKernel.moments in unweighted moment space
    # on a Nyquist-sampled seeing-sized PSF.
    site = SiteConfig(pixel_scale_arcsec=0.08, charge_diffusion_arcsec=0.25)
    cfg0 = PhysicalPsfConfig(
        ra0_deg=150.0,
        dec0_deg=30.0,
        site=site,
        jitter=JitterKernel(),
        stamp_size=65,
        include_atmosphere=False,
        include_optics=False,
        include_ccd=False,
        include_jitter=False,
        include_diffusion=True,
        include_dcr=False,
    )
    cfgj = PhysicalPsfConfig(
        ra0_deg=150.0,
        dec0_deg=30.0,
        site=site,
        jitter=jk,
        stamp_size=65,
        include_atmosphere=False,
        include_optics=False,
        include_ccd=False,
        include_jitter=True,
        include_diffusion=True,
        include_dcr=False,
    )
    st0 = PhysicalPsfField(cfg0).eval_with_switches(
        0.0, 0.0, exp_id=0, ccd_id=0, band="r", render_mode=RenderMode.CENTRED, method="auto"
    )
    stj = PhysicalPsfField(cfgj).eval_with_switches(
        0.0, 0.0, exp_id=0, ccd_id=0, band="r", render_mode=RenderMode.CENTRED, method="auto"
    )
    dm = unweighted_moments(stj.image, site.pixel_scale_arcsec) - unweighted_moments(
        st0.image, site.pixel_scale_arcsec
    )
    np.testing.assert_allclose(dm, jk.moments, atol=3e-4)

    # Verify default jitter amplitude bridges 0.0151 -> 0.0264 at MegaCam baseline T0 ~ 0.309 arcsec^2.
    z_ens = np.random.default_rng(0).normal(size=(4000, 2))
    jm = np.array(
        [
            jitter_from_latents(
                zi,
                sigma_aniso_arcsec=DEFAULT_JITTER_SIGMA_ANISO_ARCSEC,
                sigma_iso_arcsec=DEFAULT_JITTER_SIGMA_ISO_ARCSEC,
            ).moments
            for zi in z_ens
        ]
    )
    t0 = 0.309
    e1 = jm[:, 1] / (t0 + jm[:, 0])
    e2 = jm[:, 2] / (t0 + jm[:, 0])
    jit_rms = float(np.sqrt(np.mean(e1**2 + e2**2) / 2.0))
    combined = float(np.sqrt(0.0151**2 + jit_rms**2))
    assert abs(combined - 0.0264) < 5e-4


def test_ccd_height_and_tilt_pathologies():
    layout, centers_as = megacam_layout(nx_ccd=2, ny_ccd=1)
    z_ccd = np.array([[1.0, 1.0, 0.0], [-1.0, -1.0, 0.0]])
    heights, tilts = ccd_pathologies_from_latents(
        z_ccd, centers_as, sigma_height_waves=0.12, sigma_tilt_waves=0.08
    )
    optics = OpticsConfig(
        ccd_height=heights,
        ccd_tilt=tilts,
        ccd_centers_arcsec=centers_as,
    )

    # Linear defocus gradient across CCD 0.
    uc0, vc0 = centers_as[0]
    hu = optics.ccd_half_size_arcsec[0]
    z_left = noll_zernikes(uc0 - hu, vc0, optics=optics, ccd_id=0, include_optics=False, include_ccd=True)
    z_mid = noll_zernikes(uc0, vc0, optics=optics, ccd_id=0, include_optics=False, include_ccd=True)
    z_right = noll_zernikes(uc0 + hu, vc0, optics=optics, ccd_id=0, include_optics=False, include_ccd=True)
    assert np.isclose(z_mid[4], 0.12, atol=1e-12)
    assert np.isclose(z_right[4] - z_left[4], 0.16, atol=1e-12)

    # Discontinuous jump across the chip boundary between CCD 0 (right edge) and CCD 1 (left edge).
    uc1, vc1 = centers_as[1]
    z_edge0 = noll_zernikes(uc0 + hu, vc0, optics=optics, ccd_id=0, include_optics=False, include_ccd=True)
    z_edge1 = noll_zernikes(uc1 - hu, vc1, optics=optics, ccd_id=1, include_optics=False, include_ccd=True)
    assert abs(z_edge0[4] - z_edge1[4]) > 0.2

    # Switching include_ccd=False zeros all per-CCD defocus, height, and tilt.
    z_off = noll_zernikes(uc0 + hu, vc0, optics=optics, ccd_id=0, include_optics=False, include_ccd=False)
    np.testing.assert_allclose(z_off, 0.0, atol=1e-15)


def test_simulate_star_moments_component_switches_and_additivity():
    pytest.importorskip("galsim")
    layout, centers_as = megacam_layout(nx_ccd=2, ny_ccd=2)
    n_ccd = layout.n_ccd
    n_exp = 3
    stars_per_exp = 16
    n_stars = n_exp * stars_per_exp

    rng = np.random.default_rng(13)
    exp_idx = np.repeat(np.arange(n_exp), stars_per_exp)
    ccd = rng.integers(0, n_ccd, size=n_stars)
    x_px = rng.uniform(0.0, layout.ccd_shape_px[0], size=n_stars)
    y_px = rng.uniform(0.0, layout.ccd_shape_px[1], size=n_stars)
    uv = layout.pixel_to_uv(ccd, x_px, y_px)
    snr = rng.uniform(60.0, 180.0, size=n_stars)

    latents = draw_psf_latents(jax.random.key(3), n_exp, n_stars, n_ccd=n_ccd)
    heights, tilts = ccd_pathologies_from_latents(
        latents["ccd"], centers_as, sigma_height_waves=0.10, sigma_tilt_waves=0.07
    )
    optics = OpticsConfig(
        night_state=(0.04, 0.05, -0.04),
        ccd_height=heights,
        ccd_tilt=tilts,
        ccd_centers_arcsec=centers_as,
    )
    atm = AtmosphereConfig(
        airmass=1.15,
        dimm_seeing_arcsec=0.65,
        mass_seeing_arcsec=0.32,
        exptime_s=60.0,
        screen_scale_m=0.5,
        max_screen_size_m=256.0,
        free_alt_km=(2.0, 8.0),
        free_cn2_m13=(0.5, 0.5),
        ground_alt_km=(0.05,),
        ground_weights=(1.0,),
    )

    trace = simulate_star_moments(
        exp_idx,
        ccd,
        uv[:, 0],
        uv[:, 1],
        snr,
        optics=optics,
        atmosphere=atm,
        latents=latents,
        n_photons=50_000,
        stamp_size=37,
        ccd_centers_arcmin=layout.ccd_centers_arcmin,
    )
    for k in ("optics", "ccd_terms", "atmosphere", "jitter", "diffusion", "total", "component_sum", "measured"):
        assert trace[k].shape == (n_stars, 3)
        assert np.all(np.isfinite(trace[k]))

    # Exact trace identities.
    np.testing.assert_allclose(
        trace["component_sum"],
        trace["optics"] + trace["ccd_terms"] + trace["atmosphere"] + trace["jitter"] + trace["diffusion"],
        atol=1e-14,
    )
    np.testing.assert_allclose(trace["measured"] - trace["total"], trace["noise"], atol=1e-14)
    # Jitter is constant within each exposure.
    for e in range(n_exp):
        m = exp_idx == e
        np.testing.assert_allclose(
            trace["jitter"][m], np.broadcast_to(trace["jitter"][m][0], trace["jitter"][m].shape), atol=1e-15
        )

    # Moment additivity check: residual should be < 1.5% in T and < 0.005 in M_{1,2} / T.
    res = trace["additivity_residual"]
    t_tot = trace["total"][:, 0]
    assert float(np.sqrt(np.mean((res[:, 0] / t_tot) ** 2))) < 0.015
    assert float(np.sqrt(np.mean((res[:, 1] / t_tot) ** 2))) < 0.005
    assert float(np.sqrt(np.mean((res[:, 2] / t_tot) ** 2))) < 0.005

    # Component switches turn components cleanly to zero.
    trace_no_jit_ccd = simulate_star_moments(
        exp_idx[:8],
        ccd[:8],
        uv[:8, 0],
        uv[:8, 1],
        snr[:8],
        optics=optics,
        atmosphere=atm,
        latents={
            "jitter": latents["jitter"][:1],
            "noise": latents["noise"][:8],
            "atmosphere_seeds": latents["atmosphere_seeds"][:1],
        },
        include_atmosphere=False,
        include_ccd=False,
        include_jitter=False,
        include_diffusion=False,
        stamp_size=37,
    )
    np.testing.assert_allclose(trace_no_jit_ccd["ccd_terms"], 0.0, atol=1e-15)
    np.testing.assert_allclose(trace_no_jit_ccd["jitter"], 0.0, atol=1e-15)
    np.testing.assert_allclose(trace_no_jit_ccd["diffusion"], 0.0, atol=1e-15)
    np.testing.assert_allclose(trace_no_jit_ccd["additivity_residual"], 0.0, atol=1e-12)


def _synthetic_trace(n_exp: int = 8, stars_per_exp: int = 240, seed: int = 101):
    """Build a noiseless baseline trace on a 4x2 MegaCam-like grid for frame-isolation tests."""
    rng = np.random.default_rng(seed)
    layout, _ = megacam_layout(nx_ccd=4, ny_ccd=2)
    n_ccd = layout.n_ccd
    n_stars = n_exp * stars_per_exp
    exp_idx = np.repeat(np.arange(n_exp), stars_per_exp)
    ccd = rng.integers(0, n_ccd, size=n_stars)
    x_px = rng.uniform(0.0, layout.ccd_shape_px[0], size=n_stars)
    y_px = rng.uniform(0.0, layout.ccd_shape_px[1], size=n_stars)
    uv = layout.pixel_to_uv(ccd, x_px, y_px)
    snr = rng.uniform(60.0, 150.0, size=n_stars)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=n_exp)
    wind = np.column_stack([np.cos(angles), np.sin(angles)])

    t_base = np.full(n_stars, 0.30, dtype=np.float64)
    total = np.column_stack([t_base, np.zeros(n_stars), np.zeros(n_stars)])
    noise_sigma = np.column_stack([np.sqrt(2.0) * t_base / snr, t_base / snr, t_base / snr])
    trace = {
        "exp_idx": exp_idx,
        "ccd": ccd,
        "u_arcmin": uv[:, 0],
        "v_arcmin": uv[:, 1],
        "snr": snr,
        "wind_vec_uv": wind,
        "optics": np.zeros_like(total),
        "ccd_terms": np.zeros_like(total),
        "atmosphere": total.copy(),
        "jitter": np.zeros_like(total),
        "diffusion": np.zeros_like(total),
        "total": total,
        "noise_sigma": noise_sigma,
        "ccd_centers_arcmin": layout.ccd_centers_arcmin,
    }
    return trace, rng


def test_closure_frame_separation_properties():
    trace, rng = _synthetic_trace(n_exp=10, stars_per_exp=240, seed=21)
    tot = trace["total"]
    t0 = tot[:, 0]
    exp_idx = trace["exp_idx"]
    ccd = trace["ccd"]
    u, v = trace["u_arcmin"], trace["v_arcmin"]
    wind = trace["wind_vec_uv"]

    # 1. Pure per-exposure constant (jitter) error.
    jit_e = rng.normal(0.0, 0.02, size=(10, 2))
    err_jit = np.column_stack([np.zeros(len(t0)), jit_e[exp_idx, 0] * t0, jit_e[exp_idx, 1] * t0])
    res_jit = psf.closure(trace, tot - err_jit)
    assert res_jit["frames"]["jitter"]["rms_e"] > 0.01
    assert res_jit["frames"]["optics"]["rms_e_unbiased"] < 1e-12
    assert res_jit["frames"]["atmosphere"]["rms_e"] < 1e-12
    assert res_jit["frames"]["white"]["rms_e"] < 1e-12

    # 2. Pure focal-plane-fixed (optics) error: spatial pattern lands in optics, zero
    # exposure-to-exposure variation in jitter.
    opt_e1 = 0.015 * np.sin(u / 8.0)
    opt_e2 = 0.015 * np.cos(v / 10.0)
    err_opt = np.column_stack([np.zeros(len(t0)), opt_e1 * t0, opt_e2 * t0])
    res_opt = psf.closure(trace, tot - err_opt)
    expected_opt_rms = float(np.sqrt(0.5 * (np.var(opt_e1) + np.var(opt_e2))))
    assert abs(res_opt["frames"]["optics"]["rms_e_unbiased"] - expected_opt_rms) < 0.002
    assert res_opt["frames"]["jitter"]["rms_e_centered"] < 0.002

    # 3. Pure anisotropic per-exposure correlated error stretched along each exposure's wind axis.
    err_atm = np.zeros_like(tot)
    for e in range(10):
        m = exp_idx == e
        wu, wv = wind[e]
        u_par = u[m] * wu + v[m] * wv
        u_perp = -u[m] * wv + v[m] * wu
        # Smooth anisotropic GP draw via random Fourier features: L_par = 10', L_perp = 2.5'.
        n_rf = 60
        k_par = rng.normal(0.0, 1.0 / 10.0, size=n_rf)
        k_perp = rng.normal(0.0, 1.0 / 2.5, size=n_rf)
        for comp in (1, 2):
            phi = rng.uniform(0.0, 2.0 * np.pi, size=n_rf)
            field = np.sqrt(2.0 / n_rf) * np.cos(
                u_par[:, None] * k_par[None, :] + u_perp[:, None] * k_perp[None, :] + phi[None, :]
            ).sum(axis=1)
            err_atm[m, comp] = 0.015 * field * t0[m]
    res_atm = psf.closure(trace, tot - err_atm)
    assert res_atm["frames"]["atmosphere"]["rms_e"] > 0.010
    assert res_atm["frames"]["atmosphere"]["anisotropy_ratio_e"] > 1.3
    assert res_atm["frames"]["atmosphere"]["chip_edge"]["continuity_ratio"][1] > 0.7
    assert res_atm["frames"]["optics"]["rms_e_unbiased"] < 0.003

    # 4. Pure independent per-CCD error (discontinuous at chip boundaries).
    chip_err = rng.normal(0.0, 0.015, size=(10, 8, 2))
    err_chip = np.column_stack(
        [np.zeros(len(t0)), chip_err[exp_idx, ccd, 0] * t0, chip_err[exp_idx, ccd, 1] * t0]
    )
    res_chip = psf.closure(trace, tot - err_chip)
    assert res_chip["frames"]["atmosphere"]["chip_edge"]["continuity_ratio"][1] < 0.25
    assert res_chip["frames"]["atmosphere"]["chip_edge"]["edge_jump_rms_e"] > 0.008

    # 5. Pure white per-star error.
    err_w = np.column_stack(
        [np.zeros(len(t0)), rng.normal(0.0, 0.01, len(t0)) * t0, rng.normal(0.0, 0.01, len(t0)) * t0]
    )
    res_w = psf.closure(trace, tot - err_w)
    assert abs(res_w["frames"]["white"]["rms_e"] - 0.01) < 0.002
    assert res_w["frames"]["atmosphere"]["rms_e"] < 0.003

    # TreeCorr rho1..rho5 check (when installed).
    if res_atm["rho"] is not None:
        rho1 = np.asarray(res_atm["rho"]["rho1"], dtype=np.float64)
        assert np.nanmax(rho1) > 1e-4
        assert all(k in res_atm["rho"] for k in ("rho1", "rho2", "rho3", "rho4", "rho5"))


def test_angular_power_spectrum_recovers_analytic_matern():
    # Generate a 2D Matérn nu=1 field with exact analytical P(k) = 4 pi sigma^2 L^2 / (1 + k^2 L^2)^2.
    rng = np.random.default_rng(77)
    n_exp = 24
    n_per = 400
    l_box = 40.0
    sigma = 0.02
    corr_len = 4.0

    # Sample Fourier modes on a periodic grid and evaluate exactly at scattered star positions.
    ng = 64
    dk = 2.0 * np.pi / l_box
    k1 = np.fft.fftfreq(ng, d=l_box / ng) * 2.0 * np.pi
    kx, ky = np.meshgrid(k1, k1, indexing="xy")
    kmag = np.hypot(kx, ky)
    p_true_2d = 4.0 * np.pi * (sigma**2) * (corr_len**2) / (1.0 + (kmag * corr_len) ** 2) ** 2
    p_true_2d[0, 0] = 0.0

    exp_list, u_list, v_list, val_list = [], [], [], []
    for e in range(n_exp):
        z_re = rng.normal(size=(ng, ng))
        z_im = rng.normal(size=(ng, ng))
        fk = np.sqrt(p_true_2d / (l_box**2)) * (z_re + 1j * z_im)
        grid = np.fft.ifft2(fk).real * (ng * ng)
        # Bilinear sample on the periodic grid at random star positions.
        u = rng.uniform(0.0, l_box, size=n_per)
        v = rng.uniform(0.0, l_box, size=n_per)
        gx = u / l_box * ng
        gy = v / l_box * ng
        ix0 = np.floor(gx).astype(np.int64) % ng
        iy0 = np.floor(gy).astype(np.int64) % ng
        ix1 = (ix0 + 1) % ng
        iy1 = (iy0 + 1) % ng
        fx = gx - np.floor(gx)
        fy = gy - np.floor(gy)
        vals = (
            (1 - fy) * (1 - fx) * grid[iy0, ix0]
            + (1 - fy) * fx * grid[iy0, ix1]
            + fy * (1 - fx) * grid[iy1, ix0]
            + fy * fx * grid[iy1, ix1]
        )
        exp_list.append(np.full(n_per, e))
        u_list.append(u)
        v_list.append(v)
        val_list.append(vals[:, None])

    ps = angular_power_spectrum(
        np.concatenate(exp_list),
        np.concatenate(u_list),
        np.concatenate(v_list),
        np.concatenate(val_list),
        area_arcmin2=l_box**2,
        n_modes_per_axis=12,
    )
    k = np.asarray(ps["k_inv_arcmin"])
    p_hat = np.asarray(ps["power_arcmin2"])[:, 0]
    p_exact = 4.0 * np.pi * (sigma**2) * (corr_len**2) / (1.0 + (k * corr_len) ** 2) ** 2
    # Check mid-k bins where signal is well resolved and below grid aliasing.
    mid = (k > 0.25) & (k < 1.2) & np.isfinite(p_hat)
    assert int(mid.sum()) >= 4
    rel_err = np.abs(p_hat[mid] - p_exact[mid]) / p_exact[mid]
    assert float(np.median(rel_err)) < 0.25


def test_end_to_end_psf_closure_poly_vs_fp6_gp8():
    pytest.importorskip("galsim")
    layout, centers_as = megacam_layout(nx_ccd=2, ny_ccd=2)
    n_ccd = layout.n_ccd
    n_exp = 4
    stars_per_exp = 80
    n_stars = n_exp * stars_per_exp

    rng = np.random.default_rng(55)
    exp_idx = np.repeat(np.arange(n_exp), stars_per_exp)
    ccd = rng.integers(0, n_ccd, size=n_stars)
    x_px = rng.uniform(0.0, layout.ccd_shape_px[0], size=n_stars)
    y_px = rng.uniform(0.0, layout.ccd_shape_px[1], size=n_stars)
    uv = layout.pixel_to_uv(ccd, x_px, y_px)
    snr = rng.uniform(60.0, 160.0, size=n_stars)

    latents = draw_psf_latents(jax.random.key(9), n_exp, n_stars, n_ccd=n_ccd)
    heights, tilts = ccd_pathologies_from_latents(
        latents["ccd"], centers_as, sigma_height_waves=0.10, sigma_tilt_waves=0.07
    )
    optics = OpticsConfig(
        night_state=(0.04, 0.05, -0.04),
        ccd_height=heights,
        ccd_tilt=tilts,
        ccd_centers_arcsec=centers_as,
    )
    atms = [
        AtmosphereConfig(
            airmass=1.15,
            dimm_seeing_arcsec=0.65,
            mass_seeing_arcsec=0.32,
            wind_dir_deg=float(rng.uniform(0, 360)),
            exptime_s=40.0,
            screen_scale_m=0.5,
            max_screen_size_m=256.0,
            free_alt_km=(2.0, 8.0),
            free_cn2_m13=(0.5, 0.5),
            ground_alt_km=(0.05,),
            ground_weights=(1.0,),
        )
        for _ in range(n_exp)
    ]

    trace = simulate_star_moments(
        exp_idx,
        ccd,
        uv[:, 0],
        uv[:, 1],
        snr,
        optics=optics,
        atmosphere=atms,
        latents=latents,
        n_photons=40_000,
        stamp_size=33,
        ccd_centers_arcmin=layout.ccd_centers_arcmin,
    )

    is_test = np.zeros(n_stars, dtype=bool)
    for e in range(n_exp):
        idx = np.flatnonzero(exp_idx == e)
        is_test[idx[rng.permutation(len(idx))[: len(idx) // 4]]] = True
    train = slice_trace(trace, ~is_test)
    test = slice_trace(trace, is_test)

    pred_poly = fit_predict_poly_ccd(train, test, degree=2)
    pred_fp6_gp8 = fit_predict_fp6_gp8(
        train, test, ccd_centers_arcmin=layout.ccd_centers_arcmin, maxiter=25, seed=0
    )

    score_poly = psf.closure(test, pred_poly)
    score_fp6 = psf.closure(test, pred_fp6_gp8)

    assert score_fp6["frames"]["total"]["rms_e"] < score_poly["frames"]["total"]["rms_e"]
    assert np.isfinite(score_fp6["power_spectrum"]["P_noise_e"])
    assert score_fp6["power_spectrum"]["P_noise_e"] > 0.0


def test_instrument_drift_matches_megacam_autocorrelation():
    rng = np.random.default_rng(100)
    # Four timestamps probing 3 min, 1.5 h, and 24 h (next night) lags from t=0.
    times_s = np.array([0.0, 180.0, 5400.0, 86_400.0])
    z = rng.normal(size=(4, 3, 4000))
    traj = instrument_drift_from_latents(z, times_s, config=DriftConfig())
    assert traj.shape == (4, 4000)

    r_3min = float(np.corrcoef(traj[0], traj[1])[0, 1])
    r_1p5h = float(np.corrcoef(traj[0], traj[2])[0, 1])
    r_24h = float(np.corrcoef(traj[0], traj[3])[0, 1])
    assert 0.71 <= r_3min <= 0.80
    assert 0.35 <= r_1p5h <= 0.45
    assert 0.15 <= r_24h <= 0.25


def test_chip_non_flatness_additive_4612px_pattern():
    pytest.importorskip("galsim")
    layout, centers_as = megacam_layout(nx_ccd=1, ny_ccd=1)
    amps, phases = chip_flatness_from_latents(
        np.array([0.0]), [0], amp_arcsec2=DEFAULT_CHIP_FLATNESS_AMP_ARCSEC2
    )
    optics = OpticsConfig(
        ccd_centers_arcsec=centers_as,
        ccd_flatness_amp_arcsec2=amps,
        ccd_flatness_phase=phases,
    )
    hv = optics.ccd_half_size_arcsec[1]
    vs = np.linspace(-hv, hv, 200)
    dts = np.array([chip_flatness_delta_t(float(v), optics=optics, ccd_id=0) for v in vs])
    assert dts.min() >= -1e-12
    # Peak-to-trough depth is ~0.0015 arcsec^2 (0.5% of T ~ 0.30 arcsec^2).
    assert abs((dts.max() - dts.min()) - DEFAULT_CHIP_FLATNESS_AMP_ARCSEC2) < 2e-4

    # Verify additive in arcsec^2 in PhysicalPsfField across two different seeing levels.
    v_peak = float(vs[int(np.argmax(dts))])
    v_trough = float(vs[int(np.argmin(dts))])
    diffs = []
    for sig_see in (0.28, 0.42):
        site = SiteConfig(charge_diffusion_arcsec=sig_see)
        cfg = PhysicalPsfConfig(
            ra0_deg=150.0,
            dec0_deg=30.0,
            site=site,
            optics=optics,
            stamp_size=45,
            include_atmosphere=False,
            include_optics=False,
            include_ccd=False,
            include_chip_flatness=True,
            include_jitter=False,
            include_diffusion=True,
            include_dcr=False,
        )
        f = PhysicalPsfField(cfg)
        m_hi = unweighted_moments(
            f.eval_with_switches(0.0, v_peak, exp_id=0, ccd_id=0, band="r", method="auto").image,
            site.pixel_scale_arcsec,
        )
        m_lo = unweighted_moments(
            f.eval_with_switches(0.0, v_trough, exp_id=0, ccd_id=0, band="r", method="auto").image,
            site.pixel_scale_arcsec,
        )
        diffs.append(m_hi[0] - m_lo[0])
    np.testing.assert_allclose(diffs[0], DEFAULT_CHIP_FLATNESS_AMP_ARCSEC2, atol=2e-4)
    np.testing.assert_allclose(diffs[0], diffs[1], atol=1e-4)


def test_sub_unity_seeing_scaling_and_fresh_spatial_independence():
    pytest.importorskip("galsim")
    # 1. Fixed optical pattern scales as T^-0.80 (within Calum's [-0.86, -0.72]) with astig_mult_shear=0.008.
    optics = OpticsConfig(night_state=(0.05, 0.06, -0.04), astig_mult_shear=0.008)
    ts, es = [], []
    for sig_see in (0.28, 0.36, 0.48):
        site = SiteConfig(charge_diffusion_arcsec=sig_see)
        cfg = PhysicalPsfConfig(
            ra0_deg=150.0,
            dec0_deg=30.0,
            site=site,
            optics=optics,
            stamp_size=49,
            include_atmosphere=False,
            include_optics=True,
            include_ccd=False,
            include_jitter=False,
            include_diffusion=True,
            include_dcr=False,
        )
        st = PhysicalPsfField(cfg).eval_with_switches(
            1200.0, 600.0, exp_id=0, ccd_id=0, band="r", method="auto"
        )
        m = unweighted_moments(st.image, site.pixel_scale_arcsec)
        ts.append(m[0])
        es.append(np.hypot(m[1], m[2]) / m[0])
    slope = float(np.polyfit(np.log(ts), np.log(es), 1)[0])
    assert -0.86 <= slope <= -0.72

    # 2. Seeing-independent fresh per-exposure spatial field keeps ellipticity RMS fixed across seeing.
    rng = np.random.default_rng(7)
    z_f = rng.normal(size=(20, 3, 24))
    u = rng.uniform(-15.0, 15.0, size=20 * 50)
    v = rng.uniform(-15.0, 15.0, size=20 * 50)
    exp = np.repeat(np.arange(20), 50)
    fresh = fresh_spatial_from_latents(z_f, u, v, exp, config=FreshSpatialConfig(e_rms=0.006))
    rms_e = float(np.sqrt(0.5 * (fresh[:, 1].var() + fresh[:, 2].var())))
    assert abs(rms_e - 0.006) < 0.0015


def test_chromatic_lambda_minus_073_and_focal_plane_wedge():
    pytest.importorskip("galsim")
    site = SiteConfig(charge_diffusion_arcsec=0.32)
    chrom_cfg = ChromaticConfig(size_alpha=-0.73, focal_plane_slope=(0.25, -0.15))
    optics = OpticsConfig()
    gis = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
    lams = np.array(
        [powerlaw_lam_eff(float(sed_beta_from_gi(g)), band_nm=site.band_nm, lam0_nm=site.lam0_nm) for g in gis]
    )

    # Check PhysicalPsfField stamps at focal-plane center and +u edge.
    cfg = PhysicalPsfConfig(
        ra0_deg=150.0,
        dec0_deg=30.0,
        site=site,
        optics=optics,
        chromatic=chrom_cfg,
        stamp_size=49,
        include_atmosphere=False,
        include_optics=False,
        include_ccd=False,
        include_jitter=False,
        include_chromatic=True,
        include_diffusion=True,
        include_dcr=False,
    )
    field = PhysicalPsfField(cfg)
    for u_as, expected_alpha in ((0.0, -0.73), (optics.field_radius_arcsec, -0.73 + 0.25)):
        ts = []
        for g in gis:
            st = field.eval_with_switches(
                float(u_as), 0.0, exp_id=0, ccd_id=0, band="r", color=float(g), method="auto"
            )
            ts.append(unweighted_moments(st.image, site.pixel_scale_arcsec)[0])
        measured_alpha = float(np.polyfit(np.log(lams / site.lam0_nm), np.log(ts), 1)[0])
        assert abs(measured_alpha - expected_alpha) < 0.05


def test_binaries_and_brighter_fatter_contaminate_measured_not_truth():
    pytest.importorskip("galsim")
    # Exact binary second-moment check for q=1, sep=0.3" along x (pa=0): dT = 0.25 * 0.09 = 0.0225.
    u_bin = np.array([[0.01, 1.0, 1.0, 0.0], [0.99, 1.0, 1.0, 0.0]])
    cfg = StarContaminationConfig(
        binary_fraction=0.1, binary_sep_range_arcsec=(0.1, 0.3), binary_flux_ratio_range=(0.2, 1.0)
    )
    bm, is_bin = binary_moments_from_latents(u_bin, config=cfg)
    assert bool(is_bin[0]) and not bool(is_bin[1])
    np.testing.assert_allclose(bm[0], [0.0225, 0.01125, 0.0], atol=1e-12)
    np.testing.assert_allclose(bm[1], [0.0, 0.0, 0.0], atol=1e-12)

    bf = brighter_fatter_moments(np.array([50.0, 250.0]), config=cfg)
    assert bf[1, 0] > bf[0, 0] > 0.0
    assert np.isclose(bf[1, 0], cfg.bf_t_at_ref_arcsec2, atol=1e-12)

    # In simulate_star_moments, binaries and BF enter measured but NOT total.
    layout, centers_as = megacam_layout(nx_ccd=1, ny_ccd=1)
    n_stars = 20
    latents = draw_psf_latents(jax.random.key(5), 1, n_stars, n_ccd=1)
    trace = simulate_star_moments(
        np.zeros(n_stars, dtype=np.int64),
        np.zeros(n_stars, dtype=np.int64),
        np.linspace(-2.0, 2.0, n_stars),
        np.linspace(-4.0, 4.0, n_stars),
        np.linspace(50.0, 260.0, n_stars),
        optics=OpticsConfig(ccd_centers_arcsec=centers_as),
        atmosphere=AtmosphereConfig(),
        latents=latents,
        include_atmosphere=False,
        include_optics=True,
        include_ccd=False,
        include_jitter=False,
        include_binaries=True,
        include_brighter_fatter=True,
        contamination_config=StarContaminationConfig(binary_fraction=0.25),
        stamp_size=33,
    )
    assert int(trace["is_binary"].sum()) >= 1
    np.testing.assert_allclose(
        trace["measured"] - trace["total"],
        trace["noise"] + trace["binary_contamination"] + trace["brighter_fatter"],
        atol=1e-14,
    )


def test_wiener_bound_shrinkage_bias_and_shear_propagation():
    trace, rng = _synthetic_trace(n_exp=6, stars_per_exp=200, seed=31)
    tot = trace["total"].copy()
    t0 = tot[:, 0]
    # Add true focal-plane + per-exposure ellipticity signal so shrinkage and Wiener bound are non-trivial.
    e1_true = 0.025 * np.sin(trace["u_arcmin"] / 8.0) + rng.normal(0.0, 0.015, size=6)[trace["exp_idx"]]
    e2_true = 0.025 * np.cos(trace["v_arcmin"] / 10.0) + rng.normal(0.0, 0.015, size=6)[trace["exp_idx"]]
    tot[:, 1] = e1_true * t0
    tot[:, 2] = e2_true * t0
    trace["total"] = tot

    # Shrinkage bias: model that rounds PSF ellipticity by 1% and biases T by -1%.
    mod = np.column_stack([tot[:, 0] * 0.99, tot[:, 1] * 0.99 * 0.99, tot[:, 2] * 0.99 * 0.99])
    sh = shrinkage_bias(tot, mod)
    assert abs(sh["slope_e"] - (-0.01)) < 1e-10
    assert abs(sh["rounding_at_3x_rms"] - (-0.01)) < 1e-10

    # Shear propagation: dT/T = +0.01 -> m = r_gal * 0.01 = 0.0075.
    rho = rho_statistics(trace, mod)
    sb = shear_bias_from_rho(trace, mod, rho, r_gal=0.75, alpha_psf=0.03)
    assert abs(sb["multiplicative_bias"] - 0.0075) < 1e-10
    assert sb["additive_shear_rms"] > 0.0

    # Wiener bound decreases when star count doubles.
    n = len(t0)
    is_te = np.arange(n) % 4 == 0
    tr_full = slice_trace(trace, ~is_te)
    te = slice_trace(trace, is_te)
    tr_half = slice_trace(tr_full, np.arange(len(tr_full["exp_idx"])) % 2 == 0)
    wb_full = wiener_bound(tr_full, te)
    wb_half = wiener_bound(tr_half, te)
    assert 0.0 < wb_full["mean_rms_e"] < wb_half["mean_rms_e"]


def test_benchmark_callable_ladder_and_heldout_isolation():
    pytest.importorskip("galsim")
    assert callable(psf.benchmark)
    assert len(BENCHMARK_LEVELS) == 6
    assert HELDOUT_LEVEL == "heldout"

    # Fast optics-only level + heldout pathology level.
    seen_keys: dict[str, set[str]] = {}

    def _spy_poly(train_stars, test_positions):
        seen_keys["train"] = set(train_stars.keys())
        seen_keys["test"] = set(test_positions.keys())
        return fit_predict_poly_ccd(train_stars, test_positions, degree=2)

    res_opt = psf.benchmark(
        _spy_poly,
        jax.random.key(10),
        level="optics",
        n_keys=1,
        n_exp=2,
        nx_ccd=2,
        ny_ccd=1,
        test_per_ccd=10,
        stamp_size=33,
    )
    # Zero truth leakage into fit_predict inputs.
    for forbidden in ("total", "optics", "atmosphere", "jitter", "noise", "is_binary"):
        assert forbidden not in seen_keys["train"]
        assert forbidden not in seen_keys["test"]
    assert "measured" not in seen_keys["test"]

    for hk in (
        "additive_shear_rms",
        "multiplicative_bias",
        "rms_e",
        "wiener_rms_e",
        "wiener_pooled_rms_e",
        "ratio_to_wiener_rms_e",
        "ratio_to_wiener_pooled_rms_e",
        "shrinkage_slope_e",
    ):
        assert np.isfinite(res_opt["headline"][hk])

    # Held-out seed family produces distinct conditions from dev family for the same key.
    c_dev = generate_benchmark_case(
        jax.random.key(10), level="optics", heldout_seed=False, n_exp=1, nx_ccd=1, ny_ccd=1, test_per_ccd=4, stamp_size=33
    )
    c_ho = generate_benchmark_case(
        jax.random.key(10), level="optics", heldout_seed=True, n_exp=1, nx_ccd=1, ny_ccd=1, test_per_ccd=4, stamp_size=33
    )
    assert c_dev["conditions"]["dimm_seeing_arcsec"] != c_ho["conditions"]["dimm_seeing_arcsec"]

    # Held-out pathology level runs end-to-end with binaries, brighter-fatter, chromatic, and drift.
    res_ho = psf.benchmark(
        fit_predict_poly_ccd,
        jax.random.key(12),
        level=HELDOUT_LEVEL,
        n_keys=1,
        n_exp=2,
        nx_ccd=2,
        ny_ccd=1,
        test_per_ccd=10,
        exptime_s=20.0,
        n_photons=20_000,
        stamp_size=33,
        max_screen_size_m=256.0,
    )
    assert res_ho["heldout_seed"] is True
    assert np.isfinite(res_ho["headline"]["additive_shear_rms"])
    assert np.isfinite(res_ho["headline"]["multiplicative_bias"])


def test_pooled_wiener_bound_exact_limits_and_drift_sensitivity():
    # 1. Pure static focal-plane signal across E=6 exposures: pooled RMS drops by ~sqrt(E) vs single.
    trace_st, rng = _synthetic_trace(n_exp=6, stars_per_exp=160, seed=41)
    tot = trace_st["total"].copy()
    t0 = tot[:, 0]
    e1 = 0.025 * np.sin(trace_st["u_arcmin"] / 8.0) + 0.008 * (trace_st["ccd"] % 3 - 1)
    e2 = 0.025 * np.cos(trace_st["v_arcmin"] / 10.0) - 0.008 * (trace_st["ccd"] // 3)
    tot[:, 1] = e1 * t0
    tot[:, 2] = e2 * t0
    trace_st["total"] = tot
    is_te = np.arange(len(t0)) % 4 == 0
    wb_st = wiener_bound(slice_trace(trace_st, ~is_te), slice_trace(trace_st, is_te))
    assert wb_st["mean_rms_e_pooled"] < wb_st["mean_rms_e"]
    # With 6 identical exposures of a static field, pooled floor should be roughly 2x+ tighter.
    ratio_st = wb_st["mean_rms_e"] / wb_st["mean_rms_e_pooled"]
    assert 1.8 < ratio_st < 2.8

    # 2. Pure independent per-exposure, per-CCD random signal: pooled == single (modulo tiny sampling).
    trace_fr, rng_fr = _synthetic_trace(n_exp=6, stars_per_exp=160, seed=42)
    tot_fr = trace_fr["total"].copy()
    t_fr = tot_fr[:, 0]
    exp_f, ccd_f = trace_fr["exp_idx"], trace_fr["ccd"]
    # Provide explicit component arrays with zero static, zero drift, zero jitter, only fresh spatial.
    chip_slope = rng_fr.normal(0.0, 0.02, size=(6, 8, 2))
    m_fresh = np.column_stack(
        [
            t_fr,
            chip_slope[exp_f, ccd_f, 0] * (trace_fr["u_arcmin"] / 10.0) * t_fr,
            chip_slope[exp_f, ccd_f, 1] * (trace_fr["v_arcmin"] / 10.0) * t_fr,
        ]
    )
    trace_fr["total"] = m_fresh
    trace_fr["component_sum"] = m_fresh
    trace_fr["optics"] = np.zeros_like(m_fresh)
    trace_fr["ccd_terms"] = np.zeros_like(m_fresh)
    trace_fr["chip_flatness"] = np.zeros_like(m_fresh)
    trace_fr["drift"] = np.zeros_like(m_fresh)
    trace_fr["jitter"] = np.zeros_like(m_fresh)
    trace_fr["diffusion"] = np.zeros_like(m_fresh)
    is_te_f = np.arange(len(t_fr)) % 4 == 0
    wb_fr = wiener_bound(slice_trace(trace_fr, ~is_te_f), slice_trace(trace_fr, is_te_f))
    assert wb_fr["mean_rms_e_pooled"] <= wb_fr["mean_rms_e"] + 1e-12
    assert abs(wb_fr["mean_rms_e_pooled"] - wb_fr["mean_rms_e"]) / wb_fr["mean_rms_e"] < 0.08

    # 3. Drifting camera signal: closely spaced exposures (3 min) yield a strictly lower pooled bound
    # than widely spaced exposures (100 h) with the exact same star counts and drift amplitude.
    trace_dr = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in trace_fr.items()}
    trace_dr["drift"] = m_fresh - np.column_stack([t_fr, np.zeros_like(t_fr), np.zeros_like(t_fr)])
    trace_dr["exposure_times_s"] = np.arange(6, dtype=np.float64) * 180.0
    wb_short = wiener_bound(slice_trace(trace_dr, ~is_te_f), slice_trace(trace_dr, is_te_f))
    trace_dr["exposure_times_s"] = np.arange(6, dtype=np.float64) * 360_000.0
    wb_long = wiener_bound(slice_trace(trace_dr, ~is_te_f), slice_trace(trace_dr, is_te_f))
    assert wb_short["mean_rms_e_pooled"] < wb_long["mean_rms_e_pooled"] <= wb_long["mean_rms_e"] + 1e-12


def test_crn_across_levels_and_multi_key_paired_benchmark():
    pytest.importorskip("galsim")
    key = jax.random.key(77)
    kw = dict(
        n_exp=2,
        nx_ccd=2,
        ny_ccd=1,
        test_per_ccd=8,
        exptime_s=20.0,
        n_photons=20_000,
        stamp_size=33,
        max_screen_size_m=256.0,
    )
    # Ladder helper produces exact CRN across levels AND matches standalone generate_benchmark_case.
    ladder = generate_benchmark_ladder_cases(key, levels=("optics", "drift", "sparse_binaries"), **kw)
    for lv in ("optics", "drift", "sparse_binaries"):
        assert ladder[lv]["conditions"]["dimm_seeing_arcsec"] == ladder["optics"]["conditions"]["dimm_seeing_arcsec"]
        assert ladder[lv]["conditions"]["wind_dir_deg"] == ladder["optics"]["conditions"]["wind_dir_deg"]
        np.testing.assert_allclose(
            ladder[lv]["test_positions"]["u_arcmin"], ladder["optics"]["test_positions"]["u_arcmin"], atol=1e-15
        )
    # Sparse training stars are a strict subset of dense training stars, and drift -> sparse_binaries
    # fast path matches standalone generate_benchmark_case to machine precision.
    assert ladder["sparse_binaries"]["conditions"]["train_per_ccd"] < ladder["drift"]["conditions"]["train_per_ccd"]
    standalone_sb = generate_benchmark_case(key, level="sparse_binaries", **kw)
    np.testing.assert_allclose(
        ladder["sparse_binaries"]["test_truth"]["total"], standalone_sb["test_truth"]["total"], atol=1e-12
    )
    np.testing.assert_allclose(
        ladder["sparse_binaries"]["train_stars"]["measured"], standalone_sb["train_stars"]["measured"], atol=1e-12
    )

    # Multi-key benchmark with paired baseline on the exact same conditions and stars.
    res = psf.benchmark(
        lambda tr, te: fit_predict_poly_ccd(tr, te, degree=1),
        key,
        level=("optics", "jitter"),
        baseline=lambda tr, te: fit_predict_poly_ccd(tr, te, degree=2),
        n_keys=3,
        **kw,
    )
    assert res["n_keys"] == 3
    for lv in ("optics", "jitter"):
        rep = res["levels"][lv]
        assert rep["n_keys"] == 3
        assert np.isfinite(rep["headline"]["additive_shear_rms"])
        assert np.isfinite(rep["headline_se"]["additive_shear_rms"])
        pd = rep["paired_diff"]["additive_shear_rms"]
        vals_a = np.asarray(rep["summary"]["additive_shear_rms"]["values"])
        vals_b = np.asarray(rep["baseline"]["summary"]["additive_shear_rms"]["values"])
        np.testing.assert_allclose(pd["values"], vals_a - vals_b, atol=1e-15)
        np.testing.assert_allclose(pd["mean"], float(np.mean(vals_a - vals_b)), atol=1e-15)
        np.testing.assert_allclose(pd["se"], float(np.std(vals_a - vals_b, ddof=1) / np.sqrt(3)), atol=1e-15)
        # Standalone paired_difference matches inline paired_diff.
        pd_ext = paired_difference(rep, rep["baseline"])
        np.testing.assert_allclose(pd_ext["additive_shear_rms"]["mean"], pd["mean"], atol=1e-15)
        np.testing.assert_allclose(pd_ext["additive_shear_rms"]["se"], pd["se"], atol=1e-15)


def test_low_variance_shear_and_dilation_sign():
    pytest.importorskip("galsim")
    atm = AtmosphereConfig(
        exptime_s=20.0,
        screen_scale_m=0.5,
        max_screen_size_m=256.0,
        kcrit=0.2,
        free_alt_km=(2.0,),
        free_cn2_m13=(1.0,),
        ground_alt_km=(0.05,),
        ground_weights=(1.0,),
    )
    cfg = PhysicalPsfConfig(
        ra0_deg=150.0,
        dec0_deg=30.0,
        atmosphere=atm,
        optics=OpticsConfig(),
        stamp_size=37,
        n_photons=40_000,
        include_atmosphere=True,
        include_optics=False,
        include_ccd=False,
        include_jitter=False,
        include_diffusion=True,
        include_dcr=False,
    )
    f = PhysicalPsfField(cfg)
    m0 = f.eval_moments_low_variance(0.0, 0.0, exp_id=0, ccd_id=0, band="r", seed_key=(1, 0, 0))
    m_sh = f.eval_moments_low_variance(
        0.0, 0.0, exp_id=0, ccd_id=0, band="r", extra_shear=(0.04, -0.03), extra_dilation=1.10, seed_key=(1, 0, 0)
    )
    # Dilation by 1.10 increases T by ~1.21x; in unweighted moments M1 = (Qxx - Qyy)/2 and M2 = Qxy,
    # M1/T = 0.5*(Qxx - Qyy)/(Qxx + Qyy) = g1 and M2/T = Qxy/(Qxx + Qyy) = g2 for small shear.
    assert abs(m_sh[0] / m0[0] - 1.21) < 0.04
    de1 = m_sh[1] / m_sh[0] - m0[1] / m0[0]
    de2 = m_sh[2] / m_sh[0] - m0[2] / m0[0]
    assert abs(de1 - 0.04) < 0.008
    assert abs(de2 - (-0.03)) < 0.008


def test_oracle_wiener_predictors_match_dense_gp_and_floors():
    # Build an exact linear-Gaussian degree-2 synthetic PSF dataset with static optics + drifting
    # camera modes + exposure-wide jitter + per-(exp, ccd) fresh residuals + Gaussian star noise,
    # and check:
    # (a) Schur-complement pooled Wiener posterior mean matches brute-force dense (C*E*p) GP solve to 1e-11.
    # (b) Empirical ellipticity RMS of single and pooled oracle Wiener predictors matches W_1exp and W_pool.
    from narcissus.images.psf.scoring import _drift_correlation_matrix, _poly_basis_2d, _solve_wiener_state

    rng = np.random.default_rng(123)
    n_exp, n_ccd = 5, 4
    n_tr_ec, n_te_ec = 36, 20
    n_per = n_tr_ec + n_te_ec
    layout, _ = megacam_layout(nx_ccd=2, ny_ccd=2)
    times_s = np.array([0.0, 180.0, 360.0, 5400.0, 86_400.0])
    r_drift = _drift_correlation_matrix(times_s, DriftConfig())
    chol_r = np.linalg.cholesky(r_drift)
    p = 6

    # True Gaussian coefficients per (e, c) in moment units (T0 = 0.30).
    t0 = 0.30
    sig_s = np.array([0.004, 0.002, 0.002, 0.001, 0.001, 0.001]) * t0
    sig_d = np.array([0.002, 0.001, 0.001, 0.0005, 0.0005, 0.0005]) * t0
    sig_f = np.array([0.0015, 0.0008, 0.0008, 0.0004, 0.0004, 0.0004]) * t0
    sig_j = 0.020 * t0

    c_stat = rng.normal(size=(n_ccd, p, 3)) * sig_s[None, :, None]
    c_dr_z = rng.normal(size=(n_exp, n_ccd, p, 3))
    c_dr = np.einsum("ef,fcpm->ecpm", chol_r, c_dr_z) * sig_d[None, None, :, None]
    c_fr = rng.normal(size=(n_exp, n_ccd, p, 3)) * sig_f[None, None, :, None]
    c_jit = rng.normal(0.0, sig_j, size=(n_exp, 3))

    exp_list, ccd_list, u_list, v_list, snr_list, test_list = [], [], [], [], [], []
    opt_list, dr_list, jit_list, atm_list, tot_list, ns_list, meas_list = [], [], [], [], [], [], []
    for e in range(n_exp):
        for c in range(n_ccd):
            x_n = rng.uniform(-1.0, 1.0, size=n_per)
            y_n = rng.uniform(-1.0, 1.0, size=n_per)
            uc, vc = layout.ccd_centers_arcmin[c]
            u = uc + x_n * 3.0
            v = vc + y_n * 7.0
            a = _poly_basis_2d(x_n, y_n, 2)
            m_st = a @ c_stat[c]
            m_dr = a @ c_dr[e, c]
            m_fr = a @ c_fr[e, c]
            m_jt = np.broadcast_to(c_jit[e], (n_per, 3)).copy()
            m_tot = m_st + m_dr + m_fr + m_jt
            m_tot[:, 0] += t0
            snr = rng.uniform(50.0, 140.0, size=n_per)
            ns = np.column_stack([np.sqrt(2.0) * m_tot[:, 0] / snr, m_tot[:, 0] / snr, m_tot[:, 0] / snr])
            noise = rng.normal(size=(n_per, 3)) * ns
            is_te = np.zeros(n_per, dtype=bool)
            is_te[n_tr_ec:] = True

            exp_list.append(np.full(n_per, e, dtype=np.int64))
            ccd_list.append(np.full(n_per, c, dtype=np.int64))
            u_list.append(u)
            v_list.append(v)
            snr_list.append(snr)
            test_list.append(is_te)
            opt_list.append(m_st)
            dr_list.append(m_dr)
            jit_list.append(m_jt)
            atm_list.append(m_fr + np.column_stack([np.full(n_per, t0), np.zeros(n_per), np.zeros(n_per)]))
            tot_list.append(m_tot)
            ns_list.append(ns)
            meas_list.append(m_tot + noise)

    tot_all = np.vstack(tot_list)
    trace = {
        "exp_idx": np.concatenate(exp_list),
        "ccd": np.concatenate(ccd_list),
        "u_arcmin": np.concatenate(u_list),
        "v_arcmin": np.concatenate(v_list),
        "snr": np.concatenate(snr_list),
        "exposure_times_s": times_s,
        "optics": np.vstack(opt_list),
        "ccd_terms": np.zeros_like(tot_all),
        "chip_flatness": np.zeros_like(tot_all),
        "drift": np.vstack(dr_list),
        "jitter": np.vstack(jit_list),
        "atmosphere": np.vstack(atm_list),
        "diffusion": np.zeros_like(tot_all),
        "total": tot_all,
        "component_sum": tot_all,
        "noise_sigma": np.vstack(ns_list),
        "measured": np.vstack(meas_list),
        "ccd_centers_arcmin": layout.ccd_centers_arcmin,
    }
    is_te_all = np.concatenate(test_list)
    tr = slice_trace(trace, ~is_te_all)
    te = slice_trace(trace, is_te_all)

    # (a) Compare Schur-complement pooled posterior mean against brute-force dense (C*E*p) GP solve.
    pred_p = fit_predict_wiener_oracle(tr, te, pooled=True, degree=2)
    state = _solve_wiener_state(tr, te, degree=2)
    assert state is not None
    # Build the full dense (C*E*p) joint prior covariance, Fisher info, and data score for M1 (j=1).
    j = 1
    dim = n_ccd * n_exp * p
    ep = n_exp * p
    sigma_ccd = (
        np.kron(np.ones((n_exp, n_exp)), state["sigma_static"][j])
        + np.kron(state["r_drift"], state["sigma_drift"][j])
        + np.kron(np.eye(n_exp), state["sigma_fresh"][j])
    )
    e00 = np.zeros((p, p), dtype=np.float64)
    e00[0, 0] = state["var_const"][j]
    sigma_jit_block = np.kron(np.eye(n_exp), e00)
    sigma_full = np.kron(np.eye(n_ccd), sigma_ccd) + np.kron(np.ones((n_ccd, n_ccd)), sigma_jit_block)
    j_full = np.zeros((dim, dim), dtype=np.float64)
    b_full = np.zeros(dim, dtype=np.float64)
    y_tr = tr["measured"][:, j]
    for (e, c), (a_tr, idx_tr) in state["a_tr_map"].items():
        s = slice(c * ep + e * p, c * ep + (e + 1) * p)
        j_full[s, s] = state["info_ec"][e, c, j]
        b_full[s] = a_tr.T @ (y_tr[idx_tr] / state["tr_var"][idx_tr, j])
    c_hat_dense = np.linalg.solve(np.eye(dim) + sigma_full @ j_full, sigma_full @ b_full)
    pred_dense_m1 = np.zeros(len(te["exp_idx"]), dtype=np.float64)
    for (e, c), (a_te, _t_te, _ntr, idx_te) in state["eval_items"].items():
        s = slice(c * ep + e * p, c * ep + (e + 1) * p)
        pred_dense_m1[idx_te] = a_te @ c_hat_dense[s]
    np.testing.assert_allclose(pred_p[:, j], pred_dense_m1, atol=1e-11)

    pred_s = fit_predict_wiener_oracle(tr, te, pooled=False, degree=2)
    wb = wiener_bound(tr, te, degree=2)
    sc_s = psf.closure(te, pred_s, train_truth=tr)
    sc_p = psf.closure(te, pred_p, train_truth=tr)

    # Empirical ellipticity RMS of single & pooled oracle Wiener predictors matches W_1exp & W_pool!
    assert abs(sc_s["frames"]["total"]["rms_e"] - wb["mean_rms_e"]) / wb["mean_rms_e"] < 0.15
    assert abs(sc_p["frames"]["total"]["rms_e"] - wb["mean_rms_e_pooled"]) / wb["mean_rms_e_pooled"] < 0.15
    # Pooled predictor strictly beats single-exposure predictor when static optics & jitter are present.
    assert sc_p["frames"]["total"]["rms_e"] < sc_s["frames"]["total"]["rms_e"]

    # (b) Verify OracleWienerFitter runs cleanly through psf.benchmark on optics level.
    res_w1 = psf.benchmark(
        OracleWienerFitter(pooled=False),
        jax.random.key(5),
        level="optics",
        baseline=OracleWienerFitter(pooled=True),
        n_keys=2,
        n_exp=3,
        nx_ccd=2,
        ny_ccd=1,
        test_per_ccd=10,
        stamp_size=33,
    )
    assert res_w1["headline"]["rms_e"] > res_w1["baseline"]["headline"]["rms_e"]
    assert res_w1["paired_diff"]["rms_e"]["mean"] > 0.0


def test_fresh_spatial_isotropic_matern_and_sky_floor_spectrum():
    """Calibrated FreshSpatialConfig reproduces the UNIONS per-CCD degree 0-2 residual spectrum."""
    layout, _ = megacam_layout(nx_ccd=9, ny_ccd=4)
    n_ccd = layout.n_ccd
    rng = np.random.default_rng(7)
    n_per = 80
    n_exp = 6
    cc = np.repeat(np.arange(n_ccd), n_per)
    uv = layout.pixel_to_uv(
        cc,
        rng.uniform(0.0, layout.ccd_shape_px[0], size=n_ccd * n_per),
        rng.uniform(0.0, layout.ccd_shape_px[1], size=n_ccd * n_per),
    )
    u, v = uv[:, 0], uv[:, 1]
    u_all = np.tile(u, n_exp)
    v_all = np.tile(v, n_exp)
    exp_all = np.repeat(np.arange(n_exp), len(u))

    cfg = FreshSpatialConfig()
    z = rng.normal(size=(n_exp, 3, cfg.n_modes))
    fresh = fresh_spatial_from_latents(z, u_all, v_all, exp_all, config=cfg)

    # Stationary point variance matches e_rms^2.
    rms_e = float(np.sqrt(0.5 * (fresh[:, 1].var() + fresh[:, 2].var())))
    assert abs(rms_e - cfg.e_rms) / cfg.e_rms < 0.20

    # After leave-one-CCD-out degree-6 focal-plane subtraction, deg 0/1/2 variance sums to ~35-55e-6
    # with monotonically decreasing power across degrees 0 > 1 > 2.
    su, sv = float(np.abs(u).max()), float(np.abs(v).max())
    a_fp6 = np.stack([(u / su) ** i * (v / sv) ** j for i in range(7) for j in range(7 - i)], axis=1)
    gram = a_fp6.T @ a_fp6 + 1e-10 * np.eye(a_fp6.shape[1])
    fe = fresh[:, 1:3].reshape(n_exp, len(u), 2)
    deg = np.array([0, 1, 1, 2, 2, 2])
    rb = np.zeros((n_exp, n_ccd, 6, 2))
    for c in range(n_ccd):
        mc = cc == c
        at = a_fp6[mc]
        go_inv = np.linalg.inv(gram - at.T @ at)
        um, uh = 0.5 * (u[mc].min() + u[mc].max()), 0.5 * (u[mc].max() - u[mc].min())
        vm, vh = 0.5 * (v[mc].min() + v[mc].max()), 0.5 * (v[mc].max() - v[mc].min())
        x, y = (u[mc] - um) / uh, (v[mc] - vm) / vh
        p_mat = np.stack(
            [
                np.ones_like(x),
                np.sqrt(3.0) * x,
                np.sqrt(3.0) * y,
                np.sqrt(5.0) * (3.0 * x * x - 1.0) / 2.0,
                3.0 * x * y,
                np.sqrt(5.0) * (3.0 * y * y - 1.0) / 2.0,
            ],
            axis=1,
        )
        p_inv = np.linalg.solve(p_mat.T @ p_mat + 1e-12 * np.eye(6), p_mat.T)
        for e in range(n_exp):
            ft = fe[e, mc]
            beta = go_inv @ (a_fp6.T @ fe[e] - at.T @ ft)
            rb[e, c] = p_inv @ (ft - at @ beta)
    v_deg = np.array([float(np.mean(np.sum(rb[:, :, deg == g, :] ** 2, axis=(2, 3)))) * 1e6 for g in range(3)])
    assert 30.0 < float(v_deg.sum()) < 60.0
    assert v_deg[0] > v_deg[1] > v_deg[2] > 2.0


def test_psfex_tuned_beats_poly_ccd_and_avoids_jitter_rounding():
    """Single-exposure joint focal-plane + per-CCD baseline beats poly_ccd without rounding jitter."""
    rng = np.random.default_rng(2026)
    n_exp, n_ccd = 4, 6
    n_tr_ec, n_te_ec = 60, 20
    n_per = n_tr_ec + n_te_ec
    layout, _ = megacam_layout(nx_ccd=3, ny_ccd=2)
    t0 = 0.30

    exp_list, ccd_list, u_list, v_list, snr_list, test_list = [], [], [], [], [], []
    tot_list, meas_list, ns_list = [], [], []
    jit_e = rng.normal(0.0, 0.025, size=(n_exp, 2))
    for e in range(n_exp):
        for c in range(n_ccd):
            uc, vc = layout.ccd_centers_arcmin[c]
            u = uc + rng.uniform(-3.0, 3.0, size=n_per)
            v = vc + rng.uniform(-7.0, 7.0, size=n_per)
            # Smooth focal-plane optics + moderate per-CCD fresh departure + exposure-wide jitter.
            e1_fp = 0.015 * (u / 15.0) ** 2 - 0.010 * (v / 15.0) ** 2 + jit_e[e, 0]
            e2_fp = 0.018 * (u * v) / 225.0 + jit_e[e, 1]
            e1_ccd = rng.normal(0.0, 0.003) + rng.normal(0.0, 0.0015) * (u - uc) / 3.0
            e2_ccd = rng.normal(0.0, 0.003) + rng.normal(0.0, 0.0015) * (v - vc) / 7.0
            tot = np.column_stack([np.full(n_per, t0), (e1_fp + e1_ccd) * t0, (e2_fp + e2_ccd) * t0])
            snr = np.exp(rng.uniform(np.log(35.0), np.log(380.0), size=n_per))
            ns = np.column_stack([np.sqrt(2.0) * t0 / snr, t0 / snr, t0 / snr])
            meas = tot + rng.normal(size=(n_per, 3)) * ns
            # Inject 6% binary outliers in training stars only.
            is_te = np.zeros(n_per, dtype=bool)
            is_te[n_tr_ec:] = True
            bins = (~is_te) & (rng.uniform(size=n_per) < 0.06)
            meas[bins, 0] += 0.025
            meas[bins, 1] += 0.012

            exp_list.append(np.full(n_per, e, dtype=np.int64))
            ccd_list.append(np.full(n_per, c, dtype=np.int64))
            u_list.append(u)
            v_list.append(v)
            snr_list.append(snr)
            test_list.append(is_te)
            tot_list.append(tot)
            meas_list.append(meas)
            ns_list.append(ns)

    trace = {
        "exp_idx": np.concatenate(exp_list),
        "ccd": np.concatenate(ccd_list),
        "u_arcmin": np.concatenate(u_list),
        "v_arcmin": np.concatenate(v_list),
        "snr": np.concatenate(snr_list),
        "total": np.vstack(tot_list),
        "measured": np.vstack(meas_list),
        "noise_sigma": np.vstack(ns_list),
        "ccd_centers_arcmin": layout.ccd_centers_arcmin,
    }
    is_te = np.concatenate(test_list)
    tr, te = slice_trace(trace, ~is_te), slice_trace(trace, is_te)

    pred_poly = fit_predict_poly_ccd(tr, te, degree=2)
    pred_tuned = fit_predict_psfex_tuned(tr, te)
    sc_poly = psf.closure(te, pred_poly, train_truth=tr)
    sc_tuned = psf.closure(te, pred_tuned, train_truth=tr)

    assert sc_tuned["frames"]["total"]["rms_e"] < sc_poly["frames"]["total"]["rms_e"]
    assert abs(sc_tuned["shrinkage_bias"]["slope_e"]) < 0.03


def test_moments_to_et_matches_reduced_shear_not_distortion():
    """Verify M_k / T = g / (1 + |g|^2) matches HSM reduced shear g, not distortion 2g."""
    galsim = pytest.importorskip("galsim")
    g1_in, g2_in = 0.04, -0.03
    g2_norm = g1_in**2 + g2_in**2
    expected_m_over_t = np.array([g1_in, g2_in]) / (1.0 + g2_norm)

    # 1. GalSim sheared Gaussian compared directly against HSM observed_shape.g1/g2 and e1/e2.
    scale = 0.187
    im = galsim.Gaussian(sigma=0.35).shear(g1=g1_in, g2=g2_in).drawImage(
        nx=41, ny=41, scale=scale, method="no_pixel"
    )
    et = moments_to_et(unweighted_moments(im.array, scale)[None, :])[0]
    hsm = galsim.hsm.FindAdaptiveMom(im)
    np.testing.assert_allclose(et[1:], expected_m_over_t, atol=1e-5)
    np.testing.assert_allclose(et[1:], [hsm.observed_shape.g1, hsm.observed_shape.g2], atol=2e-4)
    np.testing.assert_allclose(2.0 * et[1:], [hsm.observed_shape.e1, hsm.observed_shape.e2], atol=1e-5)

    # 2. render_gaussian_psf_stamp round-trips reduced shear (g1, g2) through unweighted_moments.
    stamp = render_gaussian_psf_stamp(g1_in, g2_in, 0.30, pixel_scale=scale, stamp_size=41)
    et_st = moments_to_et(unweighted_moments(stamp.image, scale)[None, :])[0]
    np.testing.assert_allclose(et_st[1:], expected_m_over_t, atol=1e-5)

    # 3. simulate_star_moments injects reduced-shear noise sigma(M_k / T) = 1 / snr.
    n_stars = 200
    latents = draw_psf_latents(jax.random.key(19), 1, n_stars, n_ccd=1)
    snr = np.full(n_stars, 100.0, dtype=np.float64)
    trace = simulate_star_moments(
        np.zeros(n_stars, dtype=np.int64),
        np.zeros(n_stars, dtype=np.int64),
        np.zeros(n_stars, dtype=np.float64),
        np.zeros(n_stars, dtype=np.float64),
        snr,
        optics=OpticsConfig(),
        atmosphere=AtmosphereConfig(),
        latents=latents,
        include_atmosphere=False,
        include_optics=False,
        include_ccd=False,
        include_chip_flatness=False,
        include_jitter=False,
        include_diffusion=True,
        stamp_size=33,
    )
    sig_g = trace["noise_sigma"][:, 1:] / trace["total"][:, 0:1]
    np.testing.assert_allclose(sig_g, np.broadcast_to(1.0 / snr[:, None], (n_stars, 2)), atol=1e-12)
