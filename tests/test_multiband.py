"""Unit and invariant tests for 6-band UNIONS sampling, GPU multiband rendering, and ShapePipe FITS export."""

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


def test_multiband_gpu_renderer_galsim_parity_and_scatter_add():
    """Verify exact FFTLog Hankel parity (<1e-4 shear/flux), chromatic Lie shifts, and bounds-safe scatter_add."""
    galsim = pytest.importorskip("galsim")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from narcissus.images import fast_jax, multiband
    from narcissus.images.multiband import (
        apply_chromatic_psf_shift,
        check_galaxy_params,
        psf_stamp_to_rfft,
        render_fft_batched,
        scatter_add_to_frame,
        stamp_origin_and_offset,
    )

    assert multiband.eval_sersic_hankel is fast_jax.eval_sersic_hankel
    assert multiband.sersic_hankel_table is fast_jax.sersic_hankel_table
    assert multiband.sample_multiband_tile is sample_multiband_tile

    jax.config.update("jax_enable_x64", True)
    scale = 0.1857
    gsp = galsim.GSParams(folding_threshold=1e-4, maximum_fft_size=32768)
    psf_gs = galsim.Moffat(beta=3.5, fwhm=0.70, gsparams=gsp)
    psf_stamp = psf_gs.drawImage(nx=45, ny=45, scale=scale, method="auto").array
    psf_stamp /= psf_stamp.sum()
    psf_ii = galsim.InterpolatedImage(galsim.Image(psf_stamp, scale=scale), x_interpolant=galsim.Lanczos(15), gsparams=gsp)
    psf_k = psf_stamp_to_rfft(psf_stamp, fft_size=256, includes_pixel=True, dtype=jnp.float64)

    n_vals = np.array([0.3, 0.31, 0.32, 0.33, 0.5, 1.0, 2.5, 4.0, 5.5, 6.18])
    rng_p = np.random.default_rng(7)
    g1 = rng_p.uniform(-0.25, 0.25, size=len(n_vals))
    g2 = rng_p.uniform(-0.25, 0.25, size=len(n_vals))
    dx = rng_p.uniform(-0.35, 0.35, size=len(n_vals))
    dy = rng_p.uniform(-0.35, 0.35, size=len(n_vals))
    stamps = np.asarray(
        render_fft_batched(
            profile="sersic",
            flux=np.full(len(n_vals), 100.0),
            hlr=np.full(len(n_vals), 0.45),
            sersic_n=n_vals,
            g1=g1,
            g2=g2,
            dx=dx,
            dy=dy,
            psf_rfft=psf_k,
            nx=64,
            ny=64,
            scale=scale,
            fft_size=256,
            dtype=jnp.float64,
        )
    )
    for i, nv in enumerate(n_vals):
        gal = galsim.Sersic(n=float(nv), half_light_radius=0.45, flux=100.0, gsparams=gsp).shear(
            g1=float(g1[i]), g2=float(g2[i])
        )
        im_gs = galsim.Convolve([gal, psf_ii], gsparams=gsp).drawImage(
            nx=64, ny=64, scale=scale, offset=(float(dx[i]), float(dy[i])), method="no_pixel"
        ).array
        assert np.max(np.abs(stamps[i] - im_gs)) / im_gs.max() < 1e-4
        m1 = galsim.hsm.FindAdaptiveMom(galsim.Image(im_gs, scale=scale))
        m2 = galsim.hsm.FindAdaptiveMom(galsim.Image(stamps[i], scale=scale))
        assert abs(m2.observed_shape.g1 - m1.observed_shape.g1) < 1e-5
        assert abs(m2.observed_shape.g2 - m1.observed_shape.g2) < 1e-5
        assert abs(m2.moments_centroid.x - m1.moments_centroid.x) < 1e-5
        assert abs(m2.moments_centroid.y - m1.moments_centroid.y) < 1e-5

    # Strict parameter validation (never silently clamps out-of-range n or |g| >= 1)
    with pytest.raises(ValueError):
        check_galaxy_params(sersic_n=[0.1])
    with pytest.raises(ValueError):
        check_galaxy_params(sersic_n=[7.0])
    with pytest.raises(ValueError):
        check_galaxy_params(g1=[0.8], g2=[0.7])
    with pytest.raises(ValueError):
        render_fft_batched(
            profile="sersic", flux=[1.0], hlr=[0.5], sersic_n=[1.0], g1=[0.0], g2=[0.0],
            dx=[0.0], dy=[0.0], psf_rfft=psf_k, nx=300, ny=64, scale=scale, fft_size=256,
        )

    # Bounds-safe scatter_add (no wrap-around) + exact centering on both even & odd stamps
    for s in (48, 45):
        xc = jnp.array([25.37, -12.0])
        yc = jnp.array([31.62, 15.0])
        ix0, iy0, sdx, sdy = stamp_origin_and_offset(xc, yc, s, s)
        pk128 = psf_stamp_to_rfft(psf_stamp, fft_size=128, includes_pixel=True, dtype=jnp.float64)
        st = render_fft_batched(
            profile="point", flux=jnp.array([10.0, 10.0]), hlr=jnp.ones(2),
            g1=jnp.zeros(2), g2=jnp.zeros(2), dx=sdx, dy=sdy, psf_rfft=pk128,
            nx=s, ny=s, scale=scale, fft_size=128, dtype=jnp.float64,
        )
        frame = np.asarray(scatter_add_to_frame(st, xc, yc, (64, 64), origins=(ix0, iy0)))
        assert frame[:, -3:].sum() < 1e-3  # off-left source must not wrap onto right edge

    # Chromatic Lie shift moves PSF moments with exact sign and magnitude
    p_base = galsim.Gaussian(fwhm=0.70).drawImage(nx=45, ny=45, scale=scale, method="no_pixel").array
    p_base /= p_base.sum()
    p_sh = np.asarray(apply_chromatic_psf_shift(p_base, dlnT=0.02, dg1=0.005, dg2=-0.004))
    m0 = galsim.hsm.FindAdaptiveMom(galsim.Image(p_base, scale=scale))
    ms = galsim.hsm.FindAdaptiveMom(galsim.Image(p_sh, scale=scale))
    assert abs(2.0 * np.log(ms.moments_sigma / m0.moments_sigma) - 0.02) < 5e-4
    assert abs((ms.observed_shape.g1 - m0.observed_shape.g1) - 0.005) < 3e-4
    assert abs((ms.observed_shape.g2 - m0.observed_shape.g2) + 0.004) < 3e-4


def test_render_multiband_tile_and_export_to_shapepipe_fits(tmp_path):
    """Verify 6-band tile rendering, matched-PSF Balrog injection, and FITS export to ShapePipe."""
    pytest.importorskip("jax")
    from astropy.io import fits

    from narcissus.images.multiband import (
        default_unions_band_conditions,
        export_multiband_tile_fits,
        inject_real_sky_balrog_6band,
        render_multiband_tile,
    )

    cat = sample_multiband_tile(
        tile_id="187.257",
        nx=128,
        ny=128,
        seed=23,
        gal_density_arcmin2=20.0,
        include_faint_bg=False,
    )
    cond = default_unions_band_conditions(tile_id="187.257")
    assert cond.correlated_noise_rho == 0.0
    tile = render_multiband_tile(cat, cond, arm_name="1p", seed_override=23)
    assert tile.bands == UNIONS_BANDS
    assert tile.metadata["correlated_noise_rho"] == 0.0
    for b in UNIONS_BANDS:
        assert tile.images[b].shape == (128, 128)
        assert tile.weights[b].shape == (128, 128)
        assert np.all(np.isfinite(tile.images[b]))
        assert abs(float(np.sum(tile.psf_stamps[b])) - 1.0) < 1e-12

    # Explicit correlated sky noise still works when requested
    cond_corr = default_unions_band_conditions(tile_id="187.257", correlated_noise_rho=0.15)
    assert cond_corr.correlated_noise_rho == 0.15
    tile_corr = render_multiband_tile(cat, cond_corr, arm_name="1p", seed_override=23)
    assert tile_corr.metadata["correlated_noise_rho"] == 0.15
    assert np.all(np.isfinite(tile_corr.images["r"]))
    assert not np.allclose(tile_corr.images["r"], tile.images["r"])

    exported = export_multiband_tile_fits(tile, tmp_path / "sp_tiles", ra0=187.257, dec0=38.5)
    assert exported.tile_id == "187.257"
    assert exported.arm_name == "1p"
    assert tuple(exported.coadds.keys()) == UNIONS_BANDS
    for b in UNIONS_BANDS:
        cset = exported.coadds[b]
        assert cset.science_path.is_file() and cset.weight_path.is_file()
        assert exported.psf_paths[b].is_file()
        np.testing.assert_allclose(cset.read_science(), tile.images[b])
        np.testing.assert_allclose(cset.read_weight(), tile.weights[b])
        hdr = cset.read_header()
        assert hdr["CTYPE1"] == "RA---TAN" and hdr["CTYPE2"] == "DEC--TAN"
        assert hdr["PHOTZP"] == pytest.approx(UNIONS_ZEROPOINTS[b])
        assert hdr["MAGZP"] == pytest.approx(UNIONS_ZEROPOINTS[b])
        assert hdr["TILE_ID"] == "187.257" and hdr["BAND"] == b and hdr["ARM"] == "1p"
        psf_disk = fits.getdata(exported.psf_paths[b], 0)
        np.testing.assert_allclose(psf_disk, tile.psf_stamps[b])

    # Real-sky Balrog injection adds synthetic sources + shot noise onto background without mutating real_bg
    balrog = inject_real_sky_balrog_6band(cat, tile, arm_name="1p")
    assert balrog.bands == UNIONS_BANDS
    assert np.all(np.isfinite(balrog.images["r"]))
    assert float(np.sum(balrog.images["r"] - tile.images["r"])) > 0.0


def test_sheared_arm_sky_coords_and_fits_tan_wcs_consistency(tmp_path):
    """Sheared arms keep stars at identical RA/Dec and agree exactly with exported FITS TAN WCS."""
    pytest.importorskip("jax")
    from astropy.wcs import WCS

    from narcissus.images.multiband import (
        default_unions_band_conditions,
        export_multiband_tile_fits,
        render_multiband_tile,
    )

    ra0, dec0 = 213.45, 51.25
    cat = sample_multiband_tile(
        tile_id="213.512",
        nx=256,
        ny=256,
        ra_center=ra0,
        dec_center=dec0,
        seed=31,
        gal_density_arcmin2=25.0,
        include_faint_bg=False,
    )
    arms = make_multiband_paired_arms(cat, dg=0.02)
    is_star = cat.truth["object_type"] == 1
    assert np.any(is_star)

    # Fixed-pixel stars must keep bit-identical sky coordinates across all shear arms
    for arm_name in ("1p", "1m"):
        arm = arms[arm_name]
        np.testing.assert_array_equal(arm.x_px[is_star], cat.x_px[is_star])
        np.testing.assert_array_equal(arm.y_px[is_star], cat.y_px[is_star])
        np.testing.assert_array_equal(arm.truth["ra"][is_star], cat.truth["ra"][is_star])
        np.testing.assert_array_equal(arm.truth["dec"][is_star], cat.truth["dec"][is_star])

    # Exported FITS TAN WCS inherits catalog (ra_center, dec_center) and matches every object's RA/Dec
    cond = default_unions_band_conditions(tile_id="213.512")
    for arm_name in ("noshear", "1p"):
        arm = arms[arm_name]
        tile = render_multiband_tile(arm, cond, arm_name=arm_name, add_noise=False)
        assert tile.ra_center == ra0 and tile.dec_center == dec0
        exp = export_multiband_tile_fits(tile, tmp_path / arm_name, bands=("r",))
        hdr = exp.coadds["r"].read_header()
        assert hdr["CRVAL1"] == pytest.approx(ra0)
        assert hdr["CRVAL2"] == pytest.approx(dec0)
        wcs = WCS(hdr)
        ra_wcs, dec_wcs = wcs.pixel_to_world_values(arm.x_px, arm.y_px)
        dra_arcsec = ((ra_wcs - arm.truth["ra"] + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec0)) * 3600.0
        ddec_arcsec = (dec_wcs - arm.truth["dec"]) * 3600.0
        assert float(np.max(np.hypot(dra_arcsec, ddec_arcsec))) < 1e-6


def test_band_conditions_zeropoint_scales_flux_and_noise_consistently(tmp_path):
    """Changing BandConditions.zeropoint scales rendered source flux, sky RMS, and FITS headers identically."""
    pytest.importorskip("jax")
    from dataclasses import replace

    from narcissus.images.multiband import (
        MultibandTileConditions,
        default_unions_band_conditions,
        export_multiband_tile_fits,
        render_multiband_tile,
    )

    # Zero dead knobs: psf_fit_noise_var must not exist on conditions or builder
    assert "psf_fit_noise_var" not in MultibandTileConditions.__dataclass_fields__
    assert "psf_fit_noise_var" not in inspect.signature(default_unions_band_conditions).parameters

    cat = sample_multiband_tile(
        tile_id="187.257",
        nx=128,
        ny=128,
        seed=41,
        gal_density_arcmin2=25.0,
        include_faint_bg=False,
    )
    cond30 = default_unions_band_conditions(tile_id="187.257")
    bands27 = {**cond30.bands, "r": replace(cond30.bands["r"], zeropoint=27.0)}
    cond27 = replace(cond30, bands=bands27)

    tile30 = render_multiband_tile(cat, cond30, arm_name="noshear", add_noise=False)
    tile27 = render_multiband_tile(cat, cond27, arm_name="noshear", add_noise=False)

    scale_expected = 10.0 ** (0.4 * (27.0 - 30.0))
    assert tile27.sky_rms["r"] / tile30.sky_rms["r"] == pytest.approx(scale_expected, rel=1e-12)
    peak27 = float(np.max(tile27.images["r"]))
    assert peak27 > 0.0
    np.testing.assert_allclose(
        tile27.images["r"], tile30.images["r"] * scale_expected, rtol=1e-5, atol=1e-6 * peak27
    )

    # Physical flux calibration (uJy) is invariant under zeropoint change
    ujy30 = adu_to_ujy(tile30.images["r"], "r", zeropoint=30.0)
    ujy27 = adu_to_ujy(tile27.images["r"], "r", zeropoint=27.0)
    np.testing.assert_allclose(ujy27, ujy30, rtol=1e-5, atol=1e-6 * float(np.max(ujy27)))

    exp27 = export_multiband_tile_fits(tile27, tmp_path / "zp27", bands=("r",))
    hdr27 = exp27.coadds["r"].read_header()
    assert hdr27["PHOTZP"] == pytest.approx(27.0)
    assert hdr27["MAGZP"] == pytest.approx(27.0)
