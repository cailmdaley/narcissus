"""Tests for 6-band UNIONS sampling and the bands' PSFs."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from narcissus.images.multiband_sampling import (
    NMGY_TO_UJY,
    UNIONS_BANDS,
    UNIONS_EXTINCTION_RATIOS,
    UNIONS_ZEROPOINTS,
    adu_to_ujy,
    compute_galaxy_chromatic_moments,
    make_multiband_paired_arms,
    native_object_id,
    nmgy_to_adu,
    sample_multiband_tile,
)


def test_interface_contract_constants_and_flux_roundtrip():
    """Verify contract v1 band order, zero points, extinction ratios, OBJECT_ID, and flux conversions."""
    assert UNIONS_BANDS == ("u", "g", "r", "i", "z", "z2")
    assert UNIONS_ZEROPOINTS == {"u": 30.0, "g": 27.0, "r": 30.0, "i": 30.0, "z": 27.0, "z2": 30.0}
    assert UNIONS_EXTINCTION_RATIOS == {
        "u": 4.239,
        "g": 3.303,
        "r": 2.285,
        "i": 1.698,
        "z": 1.263,
        "z2": 1.263,
    }
    # OBJECT_ID = 10**12 + TILE_ID * 10**6 + NUMBER
    assert native_object_id("187.257", 42) == 10**12 + 187257 * 10**6 + 42
    assert native_object_id("005.012", 1) == 10**12 + 5012 * 10**6 + 1

    rng = np.random.default_rng(11)
    f_dered_nmgy = rng.uniform(0.1, 50.0, size=20)
    ebv = rng.uniform(0.005, 0.10, size=20)
    for b in UNIONS_BANDS:
        ext = ebv * UNIONS_EXTINCTION_RATIOS[b]
        f_ext_nmgy = f_dered_nmgy * 10.0 ** (-0.4 * ext)
        counts = nmgy_to_adu(f_ext_nmgy, b)
        f_rec_ujy = adu_to_ujy(counts, b, ext)
        np.testing.assert_allclose(f_rec_ujy, f_dered_nmgy * NMGY_TO_UJY, rtol=1e-12)


def test_multiband_sampler_population_and_paired_arms():
    """Verify 6-band UNIONS sampler invariants, clean Poisson default, chromatic moments, clustering, and paired arms."""
    assert inspect.signature(sample_multiband_tile).parameters["cluster_pair_fraction"].default == 0.0
    cat = sample_multiband_tile(
        tile_id="187.257",
        nx=1024,
        ny=1024,
        seed=17,
        cluster_pair_fraction=0.12,
        include_faint_bg=True,
        bulge_disc=True,
    )
    assert cat.truth.metadata.bands == UNIONS_BANDS
    assert len(cat) > 100
    is_star = cat.truth["object_type"] == 1
    is_prim_gal = (cat.truth["object_type"] == 0) & (~cat.is_faint_bg)
    assert np.any(is_star) and np.any(is_prim_gal) and np.any(cat.is_faint_bg)

    # Bulge + disc fluxes conserve total 6-band flux exactly
    f_tot = cat.fluxes_nmgy(dereddened=False)
    np.testing.assert_allclose(
        cat.bulge_flux_nmgy[is_prim_gal] + cat.disc_flux_nmgy[is_prim_gal],
        f_tot[is_prim_gal],
        rtol=1e-5,
    )
    # Chromatic moments sit in physical MegaCam r.MP9602 bounds
    assert np.all(np.isfinite(cat.b_ln_true)) and np.all(np.isfinite(cat.v_dcr_true))
    assert np.all(np.abs(cat.b_ln_true) < 0.08)
    assert np.all((cat.v_dcr_true > 1e-4) & (cat.v_dcr_true < 1e-2))

    # Redder template (0) vs bluer template (4) at z=0.2 must have lower b_ln (redder lam_eff > lam_ref)
    w_red = np.array([[1.0, 0.0, 0.0, 0.0, 0.0]])
    w_blue = np.array([[0.0, 0.0, 0.0, 0.0, 1.0]])
    b_red, _ = compute_galaxy_chromatic_moments(np.array([0.2]), w_red)
    b_blue, _ = compute_galaxy_chromatic_moments(np.array([0.2]), w_blue)
    assert float(b_blue[0]) > float(b_red[0]) + 0.005

    # Paired arms lock stars and flip e_int on rot90
    arms = make_multiband_paired_arms(cat, dg=0.02, include_rot90=True)
    assert set(arms.keys()) == {"noshear", "1p", "1m", "noshear_rot90", "1p_rot90", "1m_rot90"}
    np.testing.assert_allclose(arms["1p"].truth["gamma1"][is_prim_gal], 0.02)
    np.testing.assert_allclose(arms["1m"].truth["gamma1"][is_prim_gal], -0.02)
    np.testing.assert_allclose(arms["1p"].truth["gamma1"][is_star], 0.0)
    np.testing.assert_allclose(arms["1p"].x_px[is_star], cat.x_px[is_star])
    np.testing.assert_allclose(arms["noshear_rot90"].truth["e1_int"][is_prim_gal], -cat.truth["e1_int"][is_prim_gal])


def test_chromatic_shift_moves_psf_moments():
    """A shift of ``(dlnT, dg1, dg2)`` changes a PSF stamp's size and ellipticity by that much."""
    galsim = pytest.importorskip("galsim")
    from narcissus.images.multiband import apply_chromatic_psf_shift

    scale = 0.1857
    base = galsim.Gaussian(fwhm=0.70).drawImage(nx=45, ny=45, scale=scale, method="no_pixel").array
    m0, ms = (
        galsim.hsm.FindAdaptiveMom(galsim.Image(np.asarray(p, float), scale=scale))
        for p in (base / base.sum(), apply_chromatic_psf_shift(base, dlnT=0.02, dg1=0.005, dg2=-0.004))
    )
    assert abs(2.0 * np.log(ms.moments_sigma / m0.moments_sigma) - 0.02) < 5e-4
    assert abs((ms.observed_shape.g1 - m0.observed_shape.g1) - 0.005) < 3e-4
    assert abs((ms.observed_shape.g2 - m0.observed_shape.g2) + 0.004) < 3e-4


def test_empirical_psfs_recover_the_drawn_ones():
    """Stacked stars return each band's PSF: size within 2%, ellipticity within 0.005."""
    galsim = pytest.importorskip("galsim")
    from narcissus.images.multiband import extract_empirical_band_psfs, make_moffat_psf_stamp

    rng = np.random.default_rng(2)
    true = {"r": dict(fwhm_arcsec=0.7, g1=0.03), "z": dict(fwhm_arcsec=0.6, g2=-0.04)}
    images = {b: rng.normal(0, 1, (900, 900)) for b in true}
    for x, y in np.stack(np.meshgrid(np.arange(60, 860, 75), np.arange(60, 860, 75)), -1).reshape(-1, 2):
        for b, kw in true.items():
            images[b][y - 22 : y + 23, x - 22 : x + 23] += 2e4 * make_moffat_psf_stamp(**kw)
    psfs = extract_empirical_band_psfs(images, dict.fromkeys(true, 1.0))
    assert set(psfs) == set(true)
    for b, kw in true.items():
        a, m = (galsim.hsm.FindAdaptiveMom(galsim.Image(p)) for p in (make_moffat_psf_stamp(**kw), psfs[b]))
        assert abs(m.moments_sigma / a.moments_sigma - 1) < 0.02
        assert abs(m.observed_shape.g1 - a.observed_shape.g1) < 5e-3 and abs(m.observed_shape.g2 - a.observed_shape.g2) < 5e-3
