"""Tests of `narcissus.images.psf`: focal-plane geometry, the physical PSF, residual grids and smooth wings."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from scipy.special import gamma, kv

from narcissus.contracts import PsfField, RenderMode
from narcissus.images.psf import (
    AtmosphereConfig,
    FocalPlaneLayout,
    OpticsConfig,
    PhysicalPsfConfig,
    PhysicalPsfField,
    SiteConfig,
    anisotropic_zenith_stretch,
    build_atmosphere_layers,
    bufton_wind,
    cn2_from_seeing,
    enu_sky_basis,
    noll_zernikes,
    powerlaw_lam_eff,
    r0_from_cn2,
    sed_beta_from_gi,
    zenith_direction_sky,
)
from narcissus.images.psf.residual_draw import matern_5_6


def test_focal_plane_layout_places_chips():
    """Two chips side by side, the second mounted upside down."""
    layout = FocalPlaneLayout(
        np.array([[[-7.5, 3.1, 0.0], [0.0, 0.0, 3.1]], [[7.5, -3.1, 0.0], [0.0, 0.0, -3.1]]])
    )
    uv = layout.pixel_to_uv(np.array([0, 1]), np.array([1000.0, 1000.0]), np.array([2000.0, 2000.0]))
    np.testing.assert_allclose(uv, [[-4.4, 6.2], [4.4, -6.2]])
    np.testing.assert_allclose(layout.ccd_centers_arcmin[1], [7.5 - 3.1 * 1.024, -3.1 * 2.306])


def test_matern_5_6_falls_from_one():
    r = np.array([0.0, 0.3, 1.0, 5.0])
    np.testing.assert_allclose(matern_5_6(r), [1.0, *(2 ** (1 / 6) / gamma(5 / 6) * r[1:] ** (5 / 6) * kv(5 / 6, r[1:]))], rtol=1e-4)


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
    y, x = np.mgrid[:s, :s] - s // 2

    def gaussian(e1, e2):
        stamp = np.exp(-0.12 * ((1 - e1) * x**2 + (1 + e1) * y**2 - 2 * e2 * x * y))
        return stamp / stamp.sum()

    g00, g10, g01, g11 = gaussian(0.0, 0.0), gaussian(0.05, 0.0), gaussian(0.0, 0.05), gaussian(0.05, 0.05)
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
