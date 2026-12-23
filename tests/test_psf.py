"""Unit tests for `narcissus.images.psf` (focal-plane `fp6`, `gp8`, Piff/PSFEx wrappers, physical `psf_true`)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from narcissus.contracts import PsfField, PsfStamp, RenderMode, StampOrigin
from narcissus.images.psf import (
    AtmosphereConfig,
    FocalPlaneLayout,
    Gp8Hyperparams,
    Gp8Model,
    MomentPsfField,
    OpticsConfig,
    PhysicalPsfConfig,
    PhysicalPsfField,
    PiffPsfField,
    PsfExField,
    SiteConfig,
    anisotropic_zenith_stretch,
    build_atmosphere_layers,
    bufton_wind,
    cn2_from_seeing,
    coarse_cell_index,
    enu_sky_basis,
    fine_cell_index,
    fit_focal_plane_layout,
    fit_fp6_exposure,
    fit_gp8_hyperparams,
    fp6_design_matrix,
    gp8_kernel,
    learn_fp6_prior,
    matern_5_6,
    noll_zernikes,
    powerlaw_lam_eff,
    predict_fp6_moments,
    predict_gp8,
    r0_from_cn2,
    render_gaussian_psf_stamp,
    sed_beta_from_gi,
    zenith_direction_sky,
)


def test_focal_plane_layout_and_ellipticity_rotation():
    rng = np.random.default_rng(7)
    n_ccd = 4
    true_coef = np.zeros((n_ccd, 2, 3), dtype=np.float64)
    for c in range(n_ccd):
        sign = 1.0 if c % 2 == 0 else -1.0
        true_coef[c, 0] = [c * 5.0 - 7.5, sign * 3.1, 0.0]
        true_coef[c, 1] = [0.0, 0.0, sign * 3.1]

    n_exp = 3
    n_per = 30
    exp_list, ccd_list, x_list, y_list, ra_list, dec_list = [], [], [], [], [], []
    ra0_true = np.array([150.0, 152.0, 154.0])
    dec0_true = np.array([30.0, 31.0, 29.0])
    for e in range(n_exp):
        for c in range(n_ccd):
            x = rng.uniform(0.0, 2048.0, n_per)
            y = rng.uniform(0.0, 4612.0, n_per)
            basis = np.stack([np.ones(n_per), x / 1000.0, y / 1000.0], axis=1)
            xi_arcmin = np.sum(basis * true_coef[c, 0], axis=1)
            eta_arcmin = np.sum(basis * true_coef[c, 1], axis=1)
            dec = dec0_true[e] + eta_arcmin / 60.0
            ra = ra0_true[e] + (xi_arcmin / 60.0) / np.cos(np.deg2rad(dec0_true[e]))
            exp_list.append(np.full(n_per, e))
            ccd_list.append(np.full(n_per, c))
            x_list.append(x)
            y_list.append(y)
            ra_list.append(ra)
            dec_list.append(dec)

    layout, _, _ = fit_focal_plane_layout(
        np.concatenate(exp_list),
        np.concatenate(ccd_list),
        np.concatenate(x_list),
        np.concatenate(y_list),
        np.concatenate(ra_list),
        np.concatenate(dec_list),
        n_ccd=n_ccd,
    )
    assert layout.n_ccd == n_ccd
    e1 = rng.uniform(-0.1, 0.1, 20)
    e2 = rng.uniform(-0.1, 0.1, 20)
    cc = rng.integers(0, n_ccd, 20)
    f1, f2 = layout.rotate_ellipticity(e1, e2, cc)
    b1, b2 = layout.rotate_ellipticity(f1, f2, cc, inverse=True)
    np.testing.assert_allclose(b1, e1, atol=1e-12)
    np.testing.assert_allclose(b2, e2, atol=1e-12)

    fc = fine_cell_index(cc, np.full(20, 500.0), np.full(20, 1000.0))
    co = coarse_cell_index(cc, np.full(20, 500.0), np.full(20, 1000.0))
    assert fc.min() >= 0 and co.min() >= 0


def test_fp6_dilation_invariance_and_recovery():
    # A pure size shift c0 must preserve model ellipticity e = (M1, M2) / T.
    mm = np.array([[0.30, 0.03, -0.015], [0.40, -0.02, 0.04]])
    x_mat, names = fp6_design_matrix(mm, parts=("c",))
    idx_c0 = names.index(("c", 0))
    theta = np.zeros(len(names))
    theta[idx_c0] = 0.05
    m_new = mm + np.einsum("nja,a->nj", x_mat, theta)
    np.testing.assert_allclose(m_new[:, 1:] / m_new[:, :1], mm[:, 1:] / mm[:, :1], atol=1e-12)

    # Synthetic multi-exposure recovery.
    rng = np.random.default_rng(123)
    n_exp, n_star = 6, 80
    exp = np.repeat(np.arange(n_exp), n_star)
    ccd = rng.integers(0, 4, size=n_exp * n_star)
    fc = ccd * 4 + rng.integers(0, 4, size=n_exp * n_star)
    t_mod = rng.uniform(0.25, 0.45, size=n_exp * n_star)
    e1_mod = rng.normal(0.0, 0.03, size=n_exp * n_star)
    e2_mod = rng.normal(0.0, 0.03, size=n_exp * n_star)
    mm_all = np.column_stack([t_mod, e1_mod * t_mod, e2_mod * t_mod])
    # True residual: +3% size dilation + small noise.
    ms_all = mm_all * 1.03 + rng.normal(0.0, 1e-4, size=mm_all.shape)

    prior = learn_fp6_prior(exp, ms_all, mm_all, fc, ccd, n_fine=16, n_ccd=4, seed=1)
    sel = exp == 0
    fit = fit_fp6_exposure(ms_all[sel], mm_all[sel], prior, parts=("S", "c", "scale"), fine_cell=fc[sel])
    pred = predict_fp6_moments(fit, mm_all[sel], fine_cell=fc[sel])
    rms_before = np.sqrt(np.mean((ms_all[sel] - mm_all[sel]) ** 2))
    rms_after = np.sqrt(np.mean((ms_all[sel] - pred) ** 2))
    assert rms_after < 0.25 * rms_before


def test_moment_psf_field_protocol_and_moments():
    stamp = render_gaussian_psf_stamp(0.08, -0.05, 0.35, pixel_scale=0.187, stamp_size=41)
    assert isinstance(stamp, PsfStamp)
    assert stamp.stamp_origin is StampOrigin.TRUE_CENTER
    assert np.isclose(stamp.image.sum(), 1.0, atol=1e-12)

    field = MomentPsfField(
        predictor=lambda ra, dec, **kw: (0.04, -0.02, 0.30),
        pixel_scale=0.187,
        stamp_size=33,
    )
    assert isinstance(field, PsfField)
    out = field.eval(150.0, 30.0, exp_id=1, ccd_id=0, band="cfis_megacam_r")
    assert out.image.shape == (33, 33)
    assert np.isclose(out.image.sum(), 1.0, atol=1e-12)


def test_gp8_kernel_fit_and_predict():
    assert np.isclose(matern_5_6(0.0), 1.0)
    assert matern_5_6(5.0) < matern_5_6(1.0) < 1.0

    rng = np.random.default_rng(42)
    n_train = 40
    uv = rng.uniform(-10.0, 10.0, size=(n_train, 2))
    ccd = (uv[:, 0] > 0.0).astype(np.int64)
    centers = np.array([[-5.0, 0.0], [5.0, 0.0]])
    snr = rng.uniform(50.0, 200.0, size=n_train)

    # Smooth spatial signal in (e1, e2, dT/T).
    true_e = np.column_stack([0.02 * np.sin(uv[:, 0] / 5.0), 0.02 * np.cos(uv[:, 1] / 5.0)])
    true_t = 0.03 * np.sin((uv[:, 0] + uv[:, 1]) / 6.0)
    y_e = true_e + rng.normal(0.0, 1e-3, size=true_e.shape)
    y_t = true_t + rng.normal(0.0, 1e-3, size=true_t.shape)

    k_mat = gp8_kernel(uv, ccd, uv, ccd, Gp8Hyperparams(), ccd_centers=centers, field="e")
    np.testing.assert_allclose(k_mat, k_mat.T, atol=1e-12)
    assert np.linalg.eigvalsh(k_mat).min() >= -1e-12

    pe = fit_gp8_hyperparams(uv, ccd, y_e, snr, ccd_centers=centers, field="e", maxiter=25)
    pt = fit_gp8_hyperparams(uv, ccd, y_t, snr, ccd_centers=centers, field="t", maxiter=25)
    q = (1.0 / snr**2) / np.median(1.0 / snr**2)
    model = Gp8Model(
        uv_train=uv,
        ccd_train=ccd,
        fine_train=None,
        q_train=q,
        residuals_train=np.column_stack([y_e, y_t]),
        mean_offset=np.zeros(3),
        t_median=0.35,
        ccd_centers=centers,
        params_e=pe,
        params_t=pt,
        mag_grid=np.array([18.0, 22.0]),
        mag_size_curve=np.array([0.01, 0.0]),
    )
    pred = predict_gp8(model, uv[:5], ccd[:5], mag_query=np.full(5, 18.0))
    assert pred.shape == (5, 3)
    assert np.sqrt(np.mean((pred[:, :2] - true_e[:5]) ** 2)) < 0.01
    # Bright mag_query=18 adds +0.01 * t_median to T.
    pred_faint = predict_gp8(model, uv[:5], ccd[:5], mag_query=np.full(5, 22.0))
    np.testing.assert_allclose(pred[:, 2] - pred_faint[:, 2], 0.01 * 0.35, atol=1e-12)


def test_piff_and_psfex_wrappers():
    class _DummyPiff:
        def draw(self, x, y, chipnum=0, stamp_size=33):
            return render_gaussian_psf_stamp(0.01, 0.0, 0.3, pixel_scale=0.187, stamp_size=stamp_size).image * 5.0

    field = PiffPsfField(
        models={(100, 0, "r"): _DummyPiff()},
        world_to_pixel=lambda ra, dec, e, c, b: (100.0, 200.0),
        pixel_scale=0.187,
        stamp_size=25,
    )
    assert isinstance(field, PsfField)
    stamp = field.eval(150.0, 30.0, exp_id=100, ccd_id=0, band="r")
    assert stamp.image.shape == (25, 25)
    assert np.isclose(stamp.image.sum(), 1.0, atol=1e-12)
    assert PsfExField is not None


def test_physical_psf_helpers_and_field():
    j = cn2_from_seeing(0.7)
    r0 = r0_from_cn2(j)
    expected_r0 = 0.98 * 500e-9 / np.radians(0.7 / 3600.0)
    assert np.isclose(r0, expected_r0, rtol=1e-12)
    assert bufton_wind(9.4) > bufton_wind(2.0)

    los, ew, en = enu_sky_basis(60.0, 180.0)
    for v in (los, ew, en):
        assert np.isclose(np.linalg.norm(v), 1.0, atol=1e-12)
    assert abs(los @ ew) < 1e-12 and abs(los @ en) < 1e-12 and abs(ew @ en) < 1e-12
    zdir = zenith_direction_sky(60.0, 180.0)
    assert np.isclose(np.hypot(*zdir), 1.0, atol=1e-12)

    # Anisotropic zenith stretch vanishes at airmass=1 and adds alpha * tan^2(z) along zenith PA.
    e1_z, e2_z = anisotropic_zenith_stretch(0.0, 0.0, airmass=1.0, zenith_pa_rad=0.3, coeff_tan2z=0.05)
    assert np.isclose(e1_z, 0.0) and np.isclose(e2_z, 0.0)
    e1_s, e2_s = anisotropic_zenith_stretch(0.0, 0.0, airmass=np.sqrt(2.0), zenith_pa_rad=0.0, coeff_tan2z=0.05)
    assert np.isclose(e1_s, 0.05) and np.isclose(e2_s, 0.0)

    # Chromatic sign convention: redder g-i -> larger beta -> longer effective wavelength.
    b_blue = float(sed_beta_from_gi(0.2))
    b_red = float(sed_beta_from_gi(2.0))
    assert b_red > b_blue
    assert powerlaw_lam_eff(b_red) > powerlaw_lam_eff(b_blue)

    zern = noll_zernikes(500.0, -300.0, optics=OpticsConfig(ccd_defocus={2: 0.05}), ccd_id=2)
    assert zern.shape == (12,) and zern[4] != 0.0

    layers = build_atmosphere_layers(
        AtmosphereConfig(airmass=1.2), np.random.default_rng(0), site=SiteConfig(), j_dome=1e-14
    )
    assert len(layers) == 9  # 2 ground + 6 free + 1 dome
    assert all(layer.cn2_eff_m13 > 0.0 for layer in layers)

    cfg = PhysicalPsfConfig(
        ra0_deg=150.0,
        dec0_deg=30.0,
        atmosphere=AtmosphereConfig(
            exptime_s=10.0,
            screen_scale_m=1.0,
            free_alt_km=(4.0,),
            free_cn2_m13=(2e-14,),
            ground_alt_km=(0.05,),
            ground_weights=(1.0,),
        ),
        n_photons=5000,
        stamp_size=21,
        seed=5,
    )
    field = PhysicalPsfField(cfg)
    assert isinstance(field, PsfField)
    pytest.importorskip("galsim")
    stamp = field.eval(
        150.0, 30.0, exp_id=1, ccd_id=0, band="cfis_megacam_r", color=1.0, render_mode=RenderMode.CENTRED
    )
    assert stamp.image.shape == (21, 21)
    assert np.isclose(stamp.image.sum(), 1.0, atol=1e-12)


def test_gp8_residual_grids_recover_a_smooth_field():
    from narcissus.images.psf.star_residuals import GRID_NX, GRID_NY, gp8_residual_grids

    rng = np.random.default_rng(3)
    centers = np.array([[-3.2, 0.0], [3.2, 0.0]])
    n = 400
    ccd = rng.integers(0, 2, n)
    uv = centers[ccd] + rng.uniform([-3.1, -7.0], [3.1, 7.0], (n, 2))

    def field(p, c):
        return np.c_[0.003 * np.sin(p[:, 0] / 4.0) + 0.001 * c, 0.002 * np.cos(p[:, 1] / 5.0), 0.01 * p[:, 1] / 7.0]

    snr = rng.uniform(30, 300, n)
    noise = rng.normal(size=(n, 3)) * np.c_[0.004, 0.004, 0.01] * (50.0 / snr)[:, None]
    y = field(uv, ccd) + noise
    gx, gy = np.meshgrid(np.linspace(-3.1, 3.1, GRID_NX), np.linspace(-7.0, 7.0, GRID_NY))
    nodes = {c: centers[c] + np.c_[gx.ravel(), gy.ravel()] for c in (0, 1)}
    grids, params = gp8_residual_grids(uv, ccd, y, snr, nodes, ccd_centers=centers, n_hyper=200)
    for c in (0, 1):
        truth = field(nodes[c], c).T.reshape(3, GRID_NY, GRID_NX)
        rms = np.sqrt(((grids[c] - truth) ** 2).mean(axis=(1, 2)))
        assert rms[0] < 0.0008 and rms[1] < 0.0008 and rms[2] < 0.003
    assert set(params) == {"e", "t"}


def test_static_residual_grids_recover_a_fixed_pattern():
    from narcissus.images.psf.star_residuals import ccd_grid, interp_grid, static_residual_grids

    rng = np.random.default_rng(5)
    n = 20000
    x, y, ccd = rng.uniform(1, 2048, n), rng.uniform(1, 4612, n), rng.integers(0, 2, n)
    xg, yg = ccd_grid()
    X, Y = np.meshgrid(xg, yg)
    truth = {c: np.stack([0.001 * np.cos(X / 700.0 + c), 0.0 * X, 0.02 * (Y / 4612.0 - 0.5) ** 2]) for c in (0, 1)}
    r = np.zeros((n, 3))
    for c in (0, 1):
        m = ccd == c
        r[m] = interp_grid(truth[c], x[m], y[m])
    grids = static_residual_grids(x, y, ccd, r + rng.normal(size=(n, 3)) * [0.005, 0.005, 0.02], sigma_px=250.0)
    for c in (0, 1):
        assert np.sqrt(((grids[c] - truth[c]) ** 2).mean(axis=(1, 2)))[0] < 3e-4


def test_gridded_psf_field_interpolation_and_physical_render():
    from astropy.io import fits
    from narcissus.images.psf import GriddedPsfField, render_physical_psf_grid

    s = 21
    g00 = render_gaussian_psf_stamp(0.0, 0.0, 0.30, pixel_scale=0.1857, stamp_size=s).image
    g10 = render_gaussian_psf_stamp(0.05, 0.0, 0.30, pixel_scale=0.1857, stamp_size=s).image
    g01 = render_gaussian_psf_stamp(0.0, 0.05, 0.30, pixel_scale=0.1857, stamp_size=s).image
    g11 = render_gaussian_psf_stamp(0.05, 0.05, 0.30, pixel_scale=0.1857, stamp_size=s).image
    grid = np.array([[g00, g10], [g01, g11]], dtype=np.float64)
    gf = GriddedPsfField({(10, 0): grid}, ccd_nx=101, ccd_ny=201)
    assert isinstance(gf, PsfField)
    st = gf.eval_at_pixels(np.array([1.0, 101.0, 51.0]), np.array([1.0, 201.0, 101.0]), exp_id=10, ccd_id=0)
    assert st.shape == (3, s, s)
    np.testing.assert_allclose(st.sum(axis=(1, 2)), 1.0, atol=1e-12)
    np.testing.assert_allclose(st[0], g00, atol=1e-12)
    np.testing.assert_allclose(st[1], g11, atol=1e-12)
    np.testing.assert_allclose(st[2], 0.25 * (g00 + g10 + g01 + g11), atol=1e-12)

    pytest.importorskip("galsim")
    hdr = fits.Header()
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CRVAL1"] = 150.0
    hdr["CRVAL2"] = 30.0
    hdr["CRPIX1"] = 50.0
    hdr["CRPIX2"] = 100.0
    hdr["CD1_1"] = -0.1857 / 3600.0
    hdr["CD1_2"] = 0.0
    hdr["CD2_1"] = 0.0
    hdr["CD2_2"] = 0.1857 / 3600.0
    cfg = PhysicalPsfConfig(
        ra0_deg=150.0,
        dec0_deg=30.0,
        atmosphere=AtmosphereConfig(
            exptime_s=10.0,
            screen_scale_m=1.0,
            free_alt_km=(4.0,),
            free_cn2_m13=(2e-14,),
            ground_alt_km=(0.05,),
            ground_weights=(1.0,),
        ),
        n_photons=5000,
        stamp_size=21,
        seed=5,
    )
    grids = render_physical_psf_grid(
        PhysicalPsfField(cfg), {0: hdr}, exp_id=10, nx_grid=2, ny_grid=2, ccd_nx=100, ccd_ny=200
    )
    assert grids[0].shape == (2, 2, 21, 21)
    np.testing.assert_allclose(grids[0].sum(axis=(2, 3)), 1.0, atol=1e-5)


def test_exposure_ellipticity_shears_the_physical_psf():
    galsim = pytest.importorskip("galsim")

    def shape(ellipticity):
        cfg = PhysicalPsfConfig(
            ra0_deg=150.0,
            dec0_deg=30.0,
            atmosphere=AtmosphereConfig(
                exptime_s=10.0,
                screen_scale_m=1.0,
                free_alt_km=(4.0,),
                free_cn2_m13=(2e-14,),
                ground_alt_km=(0.05,),
                ground_weights=(1.0,),
            ),
            exposure_ellipticity=ellipticity,
            n_photons=40_000,
            seed=5,
            include_optics=False,
            include_dcr=False,
        )
        stamp = PhysicalPsfField(cfg).eval(
            150.0, 30.0, exp_id=1, ccd_id=0, band="r", render_mode=RenderMode.CENTRED
        )
        return galsim.hsm.FindAdaptiveMom(galsim.Image(stamp.image, scale=0.187)).observed_shape

    round_, sheared = shape((0.0, 0.0)), shape((0.04, -0.03))
    # The pixel is not sheared, so the measured change is slightly below the input.
    assert 0.030 < sheared.g1 - round_.g1 < 0.044
    assert -0.034 < sheared.g2 - round_.g2 < -0.022


def test_physical_psf_is_reproducible_at_seed_zero_and_across_processes():
    pytest.importorskip("galsim")
    code = (
        "from narcissus.contracts import RenderMode\n"
        "from narcissus.images.psf import AtmosphereConfig, PhysicalPsfConfig, PhysicalPsfField\n"
        "atm = AtmosphereConfig(exptime_s=10.0, screen_scale_m=1.0, free_alt_km=(4.0,), free_cn2_m13=(2e-14,))\n"
        "cfg = PhysicalPsfConfig(150.0, 30.0, atmosphere=atm, n_photons=2000, seed=0)\n"
        "stamp = PhysicalPsfField(cfg).eval(150.0, 30.0, exp_id=1, ccd_id=0, band='r')\n"
        "print(stamp.image.tobytes().hex())\n"
    )
    first, second = (
        subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True).stdout
        for _ in range(2)
    )
    assert first == second


def test_smooth_wings_remove_the_noise_and_keep_the_core():
    """A Kolmogorov PSF with PSFEx-like pixel noise comes back with its true wing and its own core."""
    import galsim

    from narcissus.images.psf import smooth_wings

    draw = lambda n, g: galsim.Kolmogorov(fwhm=4.0).shear(g1=g, g2=0.01).drawImage(nx=n, ny=n, scale=1, method="no_pixel", dtype=float).array
    clean = np.stack([draw(51, 0.02), draw(51, 0.03) - draw(51, 0.02)])
    y, x = np.mgrid[:65, :65] - 32
    r = np.hypot(x, y)
    noisy = clean + np.random.default_rng(1).normal(scale=1e-4, size=clean.shape) * (r[7:-7, 7:-7] < 25)
    got, truth = smooth_wings(noisy), draw(65, 0.02)
    np.testing.assert_array_equal(got[:, 7:-7, 7:-7][:, r[7:-7, 7:-7] < 5], noisy[:, r[7:-7, 7:-7] < 5])
    for lo, hi in ((9, 14), (14, 20), (20, 32)):
        ring = (r >= lo) & (r < hi)
        assert abs(got[0][ring].mean() / truth[ring].mean() - 1) < 0.25  # turbulence reaches its power law slowly
        assert (got[0] - truth)[ring].std() < 1e-5  # the noise put in is 1e-4
    assert not got[1][r > 9].any()  # the wing is the same across the chip
    moments = [galsim.hsm.FindAdaptiveMom(galsim.Image(im)) for im in (noisy[0].copy(), got[0].copy())]
    assert abs(moments[0].observed_shape.g1 - moments[1].observed_shape.g1) < 1e-4
    assert abs(moments[0].moments_sigma / moments[1].moments_sigma - 1) < 1e-3
