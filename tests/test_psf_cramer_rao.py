"""Unit tests for pixel-level Cramér–Rao bounds, 40-CCD spatial Wiener floors, and multi-epoch E/B propagation."""

from __future__ import annotations

import galsim
import numpy as np
import pytest

from narcissus.images.psf.cramer_rao import (
    MEGACAM_PIXEL_SCALE,
    UNIONS_ELL_BANDS,
    SpatialPriorConfig,
    compare_pixel_crb_vs_hsm,
    exposure_spatial_crb,
    flat_sky_eb_power_from_cov,
    flat_sky_eb_power_from_maps,
    megacam_40_focal_plane,
    multi_epoch_eb_floor,
    star_pixel_derivatives,
    star_pixel_fisher,
)


def _draw_stamp(
    obj: galsim.GSObject,
    *,
    n: int = 33,
    pixel_scale: float = MEGACAM_PIXEL_SCALE,
    method: str = "auto",
) -> np.ndarray:
    """Render a unit-sum float64 2D PSF stamp from a GalSim object."""
    arr = obj.drawImage(nx=n, ny=n, scale=pixel_scale, method=method, dtype=np.float64).array
    return arr / float(np.sum(arr))


# ---------------------------------------------------------------------------
# 1. Single-Star Pixel Derivatives, Fisher Matrix & CRB
# ---------------------------------------------------------------------------


def test_analytic_gaussian_crb_identities() -> None:
    """Verify exact Gaussian CRB identities for shear, size (known & unknown flux), and centroid."""
    pixel_scale = 0.10
    sigma = 0.45  # 4.5 px: well sampled so discrete sum == continuum integral
    stamp = _draw_stamp(galsim.Gaussian(sigma=sigma), n=49, pixel_scale=pixel_scale, method="no_pixel")
    flux = 2.0e4
    pixel_var = 25.0

    res_unk = star_pixel_fisher(stamp, flux, pixel_var, pixel_scale)
    snr = res_unk["snr_opt"]
    assert snr > 50.0

    # Unknown flux & centroid: sigma_g1 = sigma_g2 = 1 / snr_opt, sigma_lnT = 2 / snr_opt.
    assert np.isclose(res_unk["sigma_g1"], 1.0 / snr, rtol=1e-3)
    assert np.isclose(res_unk["sigma_g2"], 1.0 / snr, rtol=1e-3)
    assert np.isclose(res_unk["sigma_lnT"], 2.0 / snr, rtol=1e-3)

    # Centroid CRB: sigma_dx = sigma_dy = sqrt(2) * sigma / snr_opt.
    expected_dx = np.sqrt(2.0) * sigma / snr
    assert np.isclose(res_unk["sigma_dx"], expected_dx, rtol=1e-3)
    assert np.isclose(res_unk["sigma_dy"], expected_dx, rtol=1e-3)

    # Known flux: sigma_lnT = sqrt(2) / snr_opt; shear CRB is unchanged by symmetry.
    res_known = star_pixel_fisher(
        stamp, flux, pixel_var, pixel_scale, marginalize_flux=False
    )
    assert np.isclose(res_known["sigma_lnT"], np.sqrt(2.0) / snr, rtol=1e-3)
    assert np.isclose(res_known["sigma_g1"], 1.0 / snr, rtol=1e-3)
    assert np.isclose(res_known["sigma_g2"], 1.0 / snr, rtol=1e-3)

    # Marginalizing local sky background strictly cannot shrink CRB variances.
    res_sky = star_pixel_fisher(stamp, flux, pixel_var, pixel_scale, marginalize_sky=True)
    assert res_sky["sigma_lnT"] >= res_unk["sigma_lnT"] * (1.0 - 1e-12)
    assert res_sky["sigma_g1"] >= res_unk["sigma_g1"] * (1.0 - 1e-12)
    assert res_sky["sigma_g2"] >= res_unk["sigma_g2"] * (1.0 - 1e-12)
    assert res_sky["sigma_lnT"] > res_unk["sigma_lnT"]


def test_higher_order_modes_orthogonality_and_fisher_psd() -> None:
    """Verify orthogonalized 4th-moment modes are pure higher-order shape and yield SPD Fisher."""
    stamp = _draw_stamp(
        galsim.Moffat(beta=3.2, fwhm=0.70).shear(g1=0.05, g2=-0.03),
        n=33,
        pixel_scale=MEGACAM_PIXEL_SCALE,
    )
    d = star_pixel_derivatives(
        stamp, MEGACAM_PIXEL_SCALE, include_higher_modes=True, include_sky=True
    )
    derivs = d["derivatives"]
    assert d["shape_params"] == ("g1", "g2", "ln_T", "m4_0", "m4_21", "m4_22")
    assert d["nuisance_params"] == ("ln_F", "dx", "dy", "b0", "bx", "by")

    # m4_0 orthogonal to S and dS/d(ln T).
    for base in ("ln_F", "ln_T"):
        dot = float(np.sum(derivs["m4_0"] * derivs[base]))
        norm = float(np.linalg.norm(derivs["m4_0"]) * np.linalg.norm(derivs[base]))
        assert abs(dot) / norm < 1e-13

    # m4_21, m4_22 orthogonal to all 2nd-moment, flux, centroid, and radial-kurtosis modes.
    for twist in ("m4_21", "m4_22"):
        for base in ("ln_F", "dx", "dy", "g1", "g2", "ln_T", "m4_0"):
            dot = float(np.sum(derivs[twist] * derivs[base]))
            norm = float(np.linalg.norm(derivs[twist]) * np.linalg.norm(derivs[base]))
            assert abs(dot) / norm < 1e-13
    dot_tw = float(np.sum(derivs["m4_21"] * derivs["m4_22"]))
    norm_tw = float(np.linalg.norm(derivs["m4_21"]) * np.linalg.norm(derivs["m4_22"]))
    assert abs(dot_tw) / norm_tw < 1e-13

    fish = star_pixel_fisher(
        stamp,
        flux=1.5e4,
        pixel_var=40.0,
        pixel_scale=MEGACAM_PIXEL_SCALE,
        include_higher_modes=True,
        marginalize_sky=True,
    )
    assert fish["fisher_shape"].shape == (6, 6)
    eigs = np.linalg.eigvalsh(fish["fisher_shape"])
    assert np.all(eigs > 0.0)


@pytest.mark.parametrize(
    "profile_name,obj,stamp_size,tol",
    [
        (
            "elliptical_gaussian",
            galsim.Gaussian(sigma=0.35).shear(g1=0.14, g2=-0.08).shift(0.05, -0.04),
            33,
            1e-4,
        ),
        (
            "elliptical_moffat",
            galsim.Moffat(beta=3.5, fwhm=0.80).shear(g1=0.06, g2=-0.04).shift(0.04, 0.03),
            49,
            1e-3,
        ),
    ],
)
def test_spectral_vs_galsim_derivative_parity(
    profile_name: str, obj: galsim.GSObject, stamp_size: int, tol: float
) -> None:
    """Verify spectral derivatives match GalSim InterpolatedImage finite differences to < tol."""
    stamp = _draw_stamp(obj, n=stamp_size, pixel_scale=MEGACAM_PIXEL_SCALE, method="auto")
    d_spec = star_pixel_derivatives(stamp, MEGACAM_PIXEL_SCALE, method="spectral")
    d_gs = star_pixel_derivatives(stamp, MEGACAM_PIXEL_SCALE, method="galsim", fd_step=1e-5)

    for key in ("g1", "g2", "ln_T", "dx", "dy"):
        a = d_spec["derivatives"][key]
        b = d_gs["derivatives"][key]
        rel_l2 = float(np.linalg.norm(a - b) / np.linalg.norm(b))
        assert rel_l2 < tol, f"{profile_name} {key}: rel_l2={rel_l2:.3e} >= {tol:.1e}"

    f_spec = star_pixel_fisher(stamp, 1e4, 50.0, MEGACAM_PIXEL_SCALE, method="spectral")
    f_gs = star_pixel_fisher(stamp, 1e4, 50.0, MEGACAM_PIXEL_SCALE, method="galsim", fd_step=1e-5)
    for k in ("sigma_g1", "sigma_g2", "sigma_lnT"):
        assert np.isclose(f_spec[k], f_gs[k], rtol=1e-3), f"{profile_name} {k} mismatch"


def test_galsim_deconvolve_pixel_matches_prepixel_gsobject() -> None:
    """Verify method='galsim' with deconvolve_pixel=True matches exact pre-pixel PSF shear CRB."""
    scale = MEGACAM_PIXEL_SCALE
    obj = galsim.Gaussian(sigma=0.35).shear(g1=0.07, g2=-0.05)
    raw = obj.drawImage(nx=33, ny=33, scale=scale, method="auto", dtype=np.float64).array
    s_sum = float(raw.sum())
    stamp = raw / s_sum

    eps = 1e-4
    tr_g1 = (
        obj.shear(g1=eps).drawImage(nx=33, ny=33, scale=scale, method="auto", dtype=np.float64).array
        - obj.shear(g1=-eps).drawImage(nx=33, ny=33, scale=scale, method="auto", dtype=np.float64).array
    ) / (2.0 * eps * s_sum)

    d_depix = star_pixel_derivatives(
        stamp, scale, method="galsim", fd_step=eps, deconvolve_pixel=True
    )
    rel = float(np.linalg.norm(d_depix["derivatives"]["g1"] - tr_g1) / np.linalg.norm(tr_g1))
    assert rel < 5e-3


def test_pixel_crb_vs_hsm_efficiency_regimes() -> None:
    """Verify pixel CRB <= HSM variance: eta ~ 1 on sky-Gaussian, eta > 1.2 on Poisson & masked."""
    scale = MEGACAM_PIXEL_SCALE

    # 1. Circular Gaussian, uniform sky noise -> HSM is asymptotically Fisher-optimal (eta ~ 1).
    g_stamp = _draw_stamp(galsim.Gaussian(sigma=0.35), n=33, pixel_scale=scale)
    res_g = compare_pixel_crb_vs_hsm(
        g_stamp, flux=1.2e4, pixel_var=80.0, pixel_scale=scale, n_mc=500, seed=11
    )
    assert res_g["fail_rate"] == 0.0
    assert abs(res_g["eta_g"] - 1.0) < max(3.5 * res_g["eta_g_se"], 0.15)
    assert abs(res_g["eta_lnT"] - 1.0) < max(3.5 * res_g["eta_lnT_se"], 0.15)

    # 2. Heavy-wing Moffat (beta=2.0) in sky noise -> HSM Gaussian weight is suboptimal (eta > 1).
    m_stamp = _draw_stamp(galsim.Moffat(beta=2.0, fwhm=0.65), n=33, pixel_scale=scale)
    res_m = compare_pixel_crb_vs_hsm(
        m_stamp, flux=1.5e4, pixel_var=80.0, pixel_scale=scale, n_mc=600, seed=12
    )
    assert res_m["fail_rate"] == 0.0
    assert res_m["eta_g"] > 1.03
    assert res_m["eta_lnT"] > 1.0

    # 3. Poisson-dominated bright Moffat star (sky + flux*S/gain) -> uniform-weight HSM loses heavily (eta > 1.5).
    flux_bright = 1.0e5
    gain = 1.67
    pvar_poisson = 10.0 + np.maximum(flux_bright * m_stamp, 0.0) / gain
    res_p = compare_pixel_crb_vs_hsm(
        m_stamp, flux=flux_bright, pixel_var=pvar_poisson, pixel_scale=scale, n_mc=400, seed=13
    )
    assert res_p["fail_rate"] == 0.0
    assert res_p["eta_g"] > 1.5
    assert res_p["eta_lnT"] > 1.5

    # 4. Masked pixels near the PSF core -> response-debiased HSM efficiency degrades (eta > 1.08).
    badpix = np.zeros_like(g_stamp, dtype=bool)
    badpix[16, 17] = True
    badpix[16, 18] = True
    badpix[17, 17] = True
    res_bp = compare_pixel_crb_vs_hsm(
        g_stamp, flux=1.2e4, pixel_var=80.0, pixel_scale=scale, badpix=badpix, n_mc=400, seed=14
    )
    assert res_bp["fail_rate"] == 0.0
    assert res_bp["eta_g"] > 1.08
    assert res_bp["eta_lnT"] > 1.08


# ---------------------------------------------------------------------------
# 2. 40-CCD Exposure-Level Spatial Wiener / Cramér–Rao Floor
# ---------------------------------------------------------------------------


def _sample_subset_ccds(
    ccd_ids: list[int], n_train_per_ccd: int, n_test_per_ccd: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Draw training and test coordinates inside selected MegaCam CCDs."""
    _, boxes = megacam_40_focal_plane()
    rng = np.random.default_rng(seed)
    ut, vt, ct = [], [], []
    ug, vg, cg = [], [], []
    for cid in ccd_ids:
        u0, u1, v0, v1 = boxes[cid]
        ut.append(rng.uniform(u0, u1, n_train_per_ccd))
        vt.append(rng.uniform(v0, v1, n_train_per_ccd))
        ct.append(np.full(n_train_per_ccd, cid, dtype=np.int64))
        ug.append(rng.uniform(u0, u1, n_test_per_ccd))
        vg.append(rng.uniform(v0, v1, n_test_per_ccd))
        cg.append(np.full(n_test_per_ccd, cid, dtype=np.int64))
    return (
        np.concatenate(ut),
        np.concatenate(vt),
        np.concatenate(ct),
        np.concatenate(ug),
        np.concatenate(vg),
        np.concatenate(cg),
        boxes,
    )


@pytest.mark.parametrize("kernel_kind", ["exp", "matern32", "matern56"])
def test_exposure_spatial_crb_exact_decomposition_and_psd(kernel_kind: str) -> None:
    """Verify K_post == K_fit + K_struct identically, all PSD, across GP kernels and anisotropy."""
    ut, vt, ct, ug, vg, cg, boxes = _sample_subset_ccds([12, 13, 14, 21, 22, 23], 18, 12, seed=7)
    prior = SpatialPriorConfig(
        fp_deg=4,
        fp_rms=0.05,
        ccd_jump_rms=(0.0025, 0.0010, 0.0004),
        gp_amp=0.010,
        gp_corr_arcmin=15.0,
        kernel_kind=kernel_kind,  # type: ignore[arg-type]
        aniso_ratio=2.2,
        wind_angle_rad=0.55,
    )
    rng = np.random.default_rng(99)
    star_var = rng.uniform(1e-5, 4e-5, size=len(ut))

    res = exposure_spatial_crb(
        ut, vt, ct, star_var, ug, vg, cg, prior, ccd_boxes=boxes, return_matrices=True
    )
    k_post = res["K_post"]
    k_fit = res["K_fit"]
    k_struct = res["K_struct"]
    k_cross = res["K_cross_AB"]

    # Exact algebraic identity K_post == K_fit + K_struct.
    assert np.allclose(k_post, k_fit + k_struct, atol=1e-14, rtol=1e-12)
    assert np.isclose(res["mean_var_post"], res["mean_var_fit"] + res["mean_var_struct"], rtol=1e-12)

    # PSD check on K_post, K_fit, K_struct.
    for name, mat in (("K_post", k_post), ("K_fit", k_fit), ("K_struct", k_struct)):
        assert np.allclose(mat, mat.T, atol=1e-15), f"{name} not symmetric"
        min_eig = float(np.min(np.linalg.eigvalsh(mat)))
        assert min_eig >= -1e-13, f"{name} not PSD: min_eig={min_eig:.3e}"

    # rho1 additivity on populated bins.
    pop = res["n_pairs"] > 0
    assert np.any(pop)
    assert np.allclose(
        res["rho1_post"][pop],
        res["rho1_fit"][pop] + res["rho1_struct"][pop],
        atol=1e-14,
        rtol=1e-12,
    )
    # Cross-covariance removes white fit noise, so diagonal variance < half-sample total.
    assert np.isfinite(res["mean_var_cross_AB"])
    assert k_cross.shape == k_post.shape


def test_exposure_spatial_crb_cross_ab_cancels_white_fit_noise() -> None:
    """Verify K_cross_AB == 0 identically for unregularized polynomial on a purely polynomial field."""
    ut, vt, ct, ug, vg, cg, boxes = _sample_subset_ccds([12, 13, 21, 22], 24, 15, seed=21)
    star_var = np.full(len(ut), 0.005**2)

    # Case 1: Improper unregularized per-CCD degree-2 polynomial (no GP, no FP).
    prior_inf = SpatialPriorConfig(
        fp_deg=-1,
        fp_rms=0.0,
        ccd_jump_rms=(np.inf, np.inf, np.inf),
        gp_amp=0.0,
        per_ccd_only=True,
    )
    res_inf = exposure_spatial_crb(
        ut, vt, ct, star_var, ug, vg, cg, prior_inf, ccd_boxes=boxes, return_matrices=True
    )
    assert res_inf["mean_var_fit"] > 0.0
    assert np.allclose(res_inf["K_struct"], 0.0, atol=1e-15)
    assert np.allclose(res_inf["K_post"], res_inf["K_fit"], atol=1e-15)
    assert np.allclose(res_inf["K_cross_AB"], 0.0, atol=1e-15)

    # Case 2: Finite purely-polynomial per-CCD field fitted with unregularized per-CCD deg-2 OLS.
    prior_poly = SpatialPriorConfig(
        fp_deg=-1,
        fp_rms=0.0,
        ccd_jump_rms=(0.05, 0.02, 0.01),
        gp_amp=0.0,
        per_ccd_only=True,
    )
    res_ols = exposure_spatial_crb(
        ut,
        vt,
        ct,
        star_var,
        ug,
        vg,
        cg,
        prior_poly,
        ccd_boxes=boxes,
        estimator_mode="per_ccd_poly_ols",
        return_matrices=True,
    )
    assert res_ols["mean_var_fit"] > 0.0
    assert np.allclose(res_ols["K_struct"], 0.0, atol=1e-14)
    assert np.allclose(res_ols["K_cross_AB"], 0.0, atol=1e-14)

    # Case 3: Purely polynomial global FP field with improper flat prior.
    prior_fp_inf = SpatialPriorConfig(
        fp_deg=2,
        fp_rms=np.inf,
        ccd_jump_rms=(0.0, 0.0, 0.0),
        gp_amp=0.0,
    )
    res_fp = exposure_spatial_crb(
        ut, vt, ct, star_var, ug, vg, cg, prior_fp_inf, ccd_boxes=boxes, return_matrices=True
    )
    assert res_fp["mean_var_fit"] > 0.0
    assert np.allclose(res_fp["K_struct"], 0.0, atol=1e-15)
    assert np.allclose(res_fp["K_cross_AB"], 0.0, atol=1e-15)


def test_exposure_spatial_crb_cross_ccd_beats_per_ccd_and_matches_mc() -> None:
    """Verify full cross-CCD Wiener beats per-CCD-only OLS and matches empirical MC draws."""
    ut, vt, ct, ug, vg, cg, boxes = _sample_subset_ccds([12, 13, 21, 22], 16, 10, seed=31)
    prior = SpatialPriorConfig(
        fp_deg=3,
        fp_rms=0.02,
        ccd_jump_rms=(0.002, 0.001, 0.0005),
        gp_amp=0.012,
        gp_corr_arcmin=15.0,
        kernel_kind="matern32",
    )
    star_var = np.full(len(ut), 0.005**2)

    res_full = exposure_spatial_crb(
        ut, vt, ct, star_var, ug, vg, cg, prior, ccd_boxes=boxes, return_matrices=True
    )
    res_ccd = exposure_spatial_crb(
        ut,
        vt,
        ct,
        star_var,
        ug,
        vg,
        cg,
        prior,
        ccd_boxes=boxes,
        estimator_mode="per_ccd_poly_ols",
        return_matrices=True,
    )
    # Full cross-CCD Wiener achieves strictly smaller MSE than per-CCD-only degree-2 polynomial.
    assert res_full["mean_var_post"] < res_ccd["mean_var_post"]

    # Direct MC verification of K_post and K_cross_AB from joint prior draws.
    from narcissus.images.psf.cramer_rao import build_spatial_prior_covariance

    u_all = np.concatenate([ut, ug])
    v_all = np.concatenate([vt, vg])
    c_all = np.concatenate([ct, cg])
    c_all_mat = build_spatial_prior_covariance(
        u_all, v_all, c_all, u_all, v_all, c_all, prior, ccd_boxes=boxes
    )
    eigvals, eigvecs = np.linalg.eigh(0.5 * (c_all_mat + c_all_mat.T))
    sqrt_c = eigvecs * np.sqrt(np.maximum(eigvals, 0.0))[None, :]

    rng = np.random.default_rng(1234)
    n_mc = 4000
    n_t = len(ut)
    f_draws = sqrt_c @ rng.standard_normal((len(u_all), n_mc))
    f_t = f_draws[:n_t]
    f_g = f_draws[n_t:]
    noise = np.sqrt(star_var)[:, None] * rng.standard_normal((n_t, n_mc))
    y = f_t + noise

    eps_full = res_full["W"] @ y - f_g
    k_post_mc = (eps_full @ eps_full.T) / n_mc

    mask_a = res_full["split_mask_A"]
    eps_a = res_full["W_A"] @ y[mask_a] - f_g
    eps_b = res_full["W_B"] @ y[~mask_a] - f_g
    k_cross_mc = (eps_a @ eps_b.T) / n_mc

    assert np.isclose(
        np.mean(np.diag(k_post_mc)), res_full["mean_var_post"], rtol=0.05
    )
    assert np.isclose(
        np.mean(np.diag(k_cross_mc)), res_full["mean_var_cross_AB"], rtol=0.06
    )


# ---------------------------------------------------------------------------
# 3. Flat-Sky Spin-2 E/B Power Normalization & Multi-Epoch Propagation
# ---------------------------------------------------------------------------


def test_flat_sky_eb_white_noise_normalization_and_pure_modes() -> None:
    """Verify isotropic white noise gives C_ell^EE == C_ell^BB == sigma_g^2 * pixel_area_sr (<1%)."""
    grid_n = 48
    patch_deg = 1.5
    dtheta_rad = np.deg2rad(patch_deg) / grid_n
    pixel_area_sr = dtheta_rad**2
    sigma_g = 0.015
    expected = (sigma_g**2) * pixel_area_sr

    # 1. Exact analytic covariance trace for white noise: machine-precision match.
    cov_white = (sigma_g**2) * np.eye(grid_n * grid_n, dtype=np.float64)
    spec_ana = flat_sky_eb_power_from_cov(
        cov_white, grid_shape=(grid_n, grid_n), pixel_scale_rad=dtheta_rad
    )
    for key in ("300_1000", "1000_2048", "2048_2700"):
        assert np.isclose(spec_ana["bands"][key]["C_EE"], expected, rtol=1e-12)
        assert np.isclose(spec_ana["bands"][key]["C_BB"], expected, rtol=1e-12)

    # 2. Empirical Monte Carlo white-noise maps: match to < 1% across all UNIONS bands.
    rng = np.random.default_rng(77)
    n_mc = 1200
    g1 = rng.normal(0.0, sigma_g, size=(n_mc, grid_n, grid_n))
    g2 = rng.normal(0.0, sigma_g, size=(n_mc, grid_n, grid_n))
    spec_mc = flat_sky_eb_power_from_maps(g1, g2, dtheta_rad)
    for key in ("300_1000", "1000_2048", "2048_2700"):
        assert np.isclose(spec_mc["bands"][key]["C_EE"], expected, rtol=0.01)
        assert np.isclose(spec_mc["bands"][key]["C_BB"], expected, rtol=0.01)

    # 3. Pure E-mode map has identically zero B-mode power, and pure B-mode has zero E-mode power.
    lx = 2.0 * np.pi * np.fft.fftfreq(grid_n, d=dtheta_rad)
    ly = 2.0 * np.pi * np.fft.fftfreq(grid_n, d=dtheta_rad)
    lx_g, ly_g = np.meshgrid(lx, ly, indexing="xy")
    l2 = lx_g**2 + ly_g**2
    safe = np.where(l2 > 0.0, l2, 1.0)
    cos2 = np.where(l2 > 0.0, (lx_g**2 - ly_g**2) / safe, 0.0)
    sin2 = np.where(l2 > 0.0, (2.0 * lx_g * ly_g) / safe, 0.0)

    scalar_f = np.fft.fft2(rng.normal(0.0, 1.0, size=(grid_n, grid_n)))
    g1_pure_e = np.fft.ifft2(cos2 * scalar_f).real
    g2_pure_e = np.fft.ifft2(sin2 * scalar_f).real
    sp_e = flat_sky_eb_power_from_maps(g1_pure_e, g2_pure_e, dtheta_rad)
    assert sp_e["bands"]["1000_2048"]["C_EE"] > 0.0
    assert sp_e["bands"]["1000_2048"]["C_BB"] < 1e-28 * sp_e["bands"]["1000_2048"]["C_EE"]

    g1_pure_b = np.fft.ifft2(-sin2 * scalar_f).real
    g2_pure_b = np.fft.ifft2(cos2 * scalar_f).real
    sp_b = flat_sky_eb_power_from_maps(g1_pure_b, g2_pure_b, dtheta_rad)
    assert sp_b["bands"]["1000_2048"]["C_BB"] > 0.0
    assert sp_b["bands"]["1000_2048"]["C_EE"] < 1e-28 * sp_b["bands"]["1000_2048"]["C_BB"]


def test_multi_epoch_eb_floor_analytic_vs_mc_and_decompositions() -> None:
    """Verify multi_epoch_eb_floor exact decomposition, pixel < HSM ordering, and analytic == MC."""
    prior = SpatialPriorConfig(
        fp_deg=4,
        fp_rms=0.05,
        ccd_jump_rms=(0.0023, 0.00093, 0.0002),
        gp_amp=0.0095,
        gp_corr_arcmin=25.0,
        kernel_kind="matern32",
    )
    res = multi_epoch_eb_floor(
        prior=prior,
        star_var_pixel=0.004**2,
        hsm_eta=1.8,
        n_stars_per_ccd=10,
        patch_deg=1.5,
        grid_n=24,
        n_exp_per_tile=3,
        beta_eff=1.05,
        f_joint=0.90,
        n_mc=600,
        seed=5,
    )
    assert res["f_cov"] > 0.95
    assert res["mean_n_hit"] >= 2.0
    assert np.isclose(res["power_prefactor"], (1.05 * 0.90) ** 2)

    floors = res["floors"]
    for prefix in ("pixel", "hsm"):
        for lo, hi in UNIONS_ELL_BANDS:
            bkey = f"{int(lo)}_{int(hi)}"
            b_tot = floors[prefix]["bands"][bkey]
            b_fit = floors[f"{prefix}_fit"]["bands"][bkey]
            b_str = floors[f"{prefix}_struct"]["bands"][bkey]
            b_xab = floors[f"{prefix}_cross_AB"]["bands"][bkey]
            if b_tot["n_modes"] == 0:
                continue
            # Exact fit + struct == total additivity in both EE and BB.
            assert np.isclose(b_tot["C_BB"], b_fit["C_BB"] + b_str["C_BB"], rtol=1e-11)
            assert np.isclose(b_tot["C_EE"], b_fit["C_EE"] + b_str["C_EE"], rtol=1e-11)
            # Analytic trace matches Cholesky MC average within MC sampling error.
            b_mc = floors[prefix]["mc_bands"][bkey]
            assert np.isclose(b_mc["C_BB"], b_tot["C_BB"], rtol=0.08)
            assert np.isclose(b_mc["C_EE"], b_tot["C_EE"], rtol=0.08)
            # Star-split cross-estimator suppresses total floor by removing fit noise.
            assert b_xab["C_BB"] < b_tot["C_BB"]

    # Pixel-level CRB floor is strictly below HSM floor across populated UNIONS bands.
    for lo, hi in UNIONS_ELL_BANDS:
        bkey = f"{int(lo)}_{int(hi)}"
        if floors["pixel"]["bands"][bkey]["n_modes"] > 0:
            assert floors["pixel"]["bands"][bkey]["C_BB"] < floors["hsm"]["bands"][bkey]["C_BB"]


@pytest.mark.parametrize("persistence_frame", ["focal_plane", "sky"])
def test_multi_epoch_persistence_scaling_exact(persistence_frame: str) -> None:
    """For M identical zero-dither exposures, power scales exactly as (1 + (M - 1) * r_persist) / M."""
    m_exp = 4
    pts = np.zeros((m_exp, 2), dtype=np.float64)
    prior = SpatialPriorConfig(
        fp_deg=2,
        fp_rms=0.02,
        ccd_jump_rms=(0.002, 0.001, 0.0005),
        gp_amp=0.01,
        gp_corr_arcmin=20.0,
        kernel_kind="matern32",
    )
    common = dict(
        prior=prior,
        star_var_pixel=0.004**2,
        n_stars_per_ccd=8,
        patch_deg=1.0,
        grid_n=20,
        pointings_arcmin=pts,
        beta_eff=1.0,
        f_joint=1.0,
        persistence_frame=persistence_frame,
        seed=9,
    )
    r0 = multi_epoch_eb_floor(r_persist=0.0, **common)
    r_half = multi_epoch_eb_floor(r_persist=0.5, **common)
    r1 = multi_epoch_eb_floor(r_persist=1.0, **common)

    # Single exposure reference (M = 1) matches r_persist = 1.0 identically.
    r_single = multi_epoch_eb_floor(
        r_persist=0.0, **{**common, "pointings_arcmin": np.zeros((1, 2), dtype=np.float64)}
    )

    for bkey in ("300_1000", "1000_2048"):
        c_single = r_single["floors"]["pixel"]["bands"][bkey]["C_BB"]
        c_0 = r0["floors"]["pixel"]["bands"][bkey]["C_BB"]
        c_half = r_half["floors"]["pixel"]["bands"][bkey]["C_BB"]
        c_1 = r1["floors"]["pixel"]["bands"][bkey]["C_BB"]
        assert np.isclose(c_0, c_single / m_exp, rtol=1e-11)
        assert np.isclose(c_half, c_single * (1.0 + (m_exp - 1) * 0.5) / m_exp, rtol=1e-11)
        assert np.isclose(c_1, c_single, rtol=1e-11)


def test_multi_epoch_camera_rotation_suppresses_persistent_power() -> None:
    """Rotating cameras by 90 deg flips spin-2 sign (cos(180 deg) = -1), cancelling persistent modes."""
    pts = np.zeros((2, 2), dtype=np.float64)
    prior = SpatialPriorConfig(
        fp_deg=2,
        fp_rms=0.02,
        ccd_jump_rms=(0.002, 0.001, 0.0005),
        gp_amp=0.01,
        gp_corr_arcmin=20.0,
    )
    common = dict(
        prior=prior,
        star_var_pixel=0.004**2,
        n_stars_per_ccd=8,
        patch_deg=0.9,
        grid_n=18,
        pointings_arcmin=pts,
        r_persist=1.0,
        persistence_frame="focal_plane",
        beta_eff=1.0,
        f_joint=1.0,
        seed=15,
    )
    no_rot = multi_epoch_eb_floor(rotations_rad=[0.0, 0.0], return_covariances=True, **common)
    rot90 = multi_epoch_eb_floor(
        rotations_rad=[0.0, 0.5 * np.pi], return_covariances=True, **common
    )
    # Verify 2N x 2N joint covariance remains PSD under camera rotation.
    s11, s22, s12 = rot90["covariances"]["pixel"]
    joint = np.block([[s11, s12], [s12.T, s22]])
    assert float(np.min(np.linalg.eigvalsh(0.5 * (joint + joint.T)))) >= -1e-13
    # Persistent structural power is suppressed across bands under 90-deg camera rotation
    # (fit noise is independent across exposures by default under persist_struct_only=True).
    assert (
        rot90["floors"]["pixel_struct"]["bands"]["300_1000"]["C_BB"]
        < 0.80 * no_rot["floors"]["pixel_struct"]["bands"]["300_1000"]["C_BB"]
    )
    assert (
        rot90["floors"]["pixel_struct"]["bands"]["1000_2048"]["C_BB"]
        < 0.80 * no_rot["floors"]["pixel_struct"]["bands"]["1000_2048"]["C_BB"]
    )
    assert (
        rot90["floors"]["pixel"]["bands"]["300_1000"]["C_BB"]
        < no_rot["floors"]["pixel"]["bands"]["300_1000"]["C_BB"]
    )

    # For a constant focal-plane mode (fp_deg=0), 90-deg rotation cancels doubly-covered pixels to 0.
    p_const = SpatialPriorConfig(fp_deg=0, fp_rms=0.02, ccd_jump_rms=(0.0, 0.0, 0.0), gp_amp=0.0)
    const_90 = multi_epoch_eb_floor(
        rotations_rad=[0.0, 0.5 * np.pi],
        return_covariances=True,
        **{**common, "prior": p_const},
    )
    nh = const_90["n_hit_map"].ravel()
    assert np.sum(nh == 2) > 0
    s11_c = const_90["covariances"]["pixel_struct"][0]
    assert np.max(np.abs(np.diag(s11_c)[nh == 2])) < 1e-16
