"""Tests for `narcissus.survey.skymaps`: coverage, property maps, foregrounds, geometry, synthetic survey."""

from __future__ import annotations

import hpgeom as hpg
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.survey import skymaps

pytestmark = pytest.mark.decision("galaxies_and_survey.galactic_extinction_law")

jax.config.update("jax_enable_x64", True)


def _random_quads(n, rng, size=0.3):
    ra0 = rng.uniform(30.0, 31.0, n)
    dec0 = rng.uniform(10.0, 11.0, n)
    xi = np.array([-1.0, 1.0, 1.0, -1.0]) * size / 2 + rng.normal(0, 0.02, (n, 4))
    eta = np.array([-1.0, -1.0, 1.0, 1.0]) * size / 4 + rng.normal(0, 0.02, (n, 4))
    return skymaps.tangent_plane_to_sky(xi, eta, ra0[:, None], dec0[:, None])


@pytest.fixture(scope="module")
def survey():
    camera = skymaps.camera_grid(3, 2, naxis1=400, naxis2=800, pixel_scale=0.5, gap=20.0)
    ra, dec, _ = skymaps.dither_pointings((150.0, 152.0), (0.0, 1.5), field=camera.size, n_pass=3)
    return skymaps.observe(
        ra, dec, camera, key=jax.random.key(1), band="r", exptime=100.0, zeropoint=26.0,
        exposures_per_night=10,
    )


def test_coverage_matches_brute_force():
    rng = np.random.default_rng(0)
    ra, dec = _random_quads(40, rng)
    nside, nside_render = 256, 4096
    cov = skymaps.ccd_coverage(ra, dec, nside=nside, nside_render=nside_render)
    shift = 2 * 4
    area = np.zeros(cov.pixels.size)
    union = []
    for i in range(ra.shape[0]):
        fine = hpg.query_polygon(nside_render, ra[i], dec[i], nest=True)
        union.append(fine)
        np.add.at(area, np.searchsorted(cov.pixels, fine >> shift), 1.0 / 2**shift)
    np.testing.assert_allclose(np.asarray(skymaps.coverage_sum(cov, np.ones(40))) * cov.fracarea, area)
    fine = np.unique(np.concatenate(union))
    frac = np.bincount(np.searchsorted(cov.pixels, fine >> shift), minlength=cov.pixels.size) / 2**shift
    np.testing.assert_allclose(cov.fracarea, frac)
    assert np.all(cov.area > 0) and np.all(cov.area <= 1) and np.all(cov.fracarea <= 1 + 1e-12)


def test_coverage_by_region_partitions_the_full_table():
    rng = np.random.default_rng(5)
    ra, dec = _random_quads(60, rng, size=0.6)
    ra = ra + np.linspace(0.0, 20.0, 60)[:, None]
    full = skymaps.ccd_coverage(ra, dec, nside=128, nside_render=2048)
    parts = list(skymaps.ccd_coverage_by_region(ra, dec, nside=128, nside_render=2048, nside_region=8))
    assert len(parts) > 1
    pixels = np.concatenate([c.pixels for c in parts])
    np.testing.assert_array_equal(pixels, full.pixels)
    v = rng.uniform(1.0, 2.0, 60)
    np.testing.assert_allclose(np.concatenate([c.fracarea for c in parts]), full.fracarea)
    np.testing.assert_allclose(
        np.concatenate([np.asarray(skymaps.coverage_mean(c, v)) for c in parts]),
        np.asarray(skymaps.coverage_mean(full, v)),
    )


def test_coverage_area_is_polygon_area():
    ra, dec = skymaps.tile_corners(np.array([45.0]), np.array([30.0]), size=0.5)
    cov = skymaps.ccd_coverage(ra, dec, nside=64, nside_render=2**16)
    area = cov.area.sum() * hpg.nside_to_pixel_area(64, degrees=True)
    assert area == pytest.approx(0.25, rel=2e-3)


def test_reductions_and_gradient():
    rng = np.random.default_rng(1)
    ra, dec = _random_quads(30, rng)
    cov = skymaps.ccd_coverage(ra, dec, nside=128, nside_render=2048)
    v = rng.uniform(1.0, 2.0, 30)
    w = rng.uniform(0.5, 1.5, 30)
    mean = np.asarray(skymaps.coverage_mean(cov, v, weights=w))
    assert np.all(mean >= np.asarray(skymaps.coverage_min(cov, v)) - 1e-12)
    assert np.all(mean <= np.asarray(skymaps.coverage_max(cov, v)) + 1e-12)
    np.testing.assert_allclose(skymaps.coverage_mean(cov, np.full(30, 3.0)), 3.0)

    def total_depth(noise_var):
        ivar = skymaps.flux_ivar(25.0, noise_var, psf_fwhm=0.8, pixel_scale=0.2)
        return jnp.sum(skymaps.depth_mag(skymaps.coverage_sum(cov, ivar)))

    nv = rng.uniform(50.0, 100.0, 30)
    grad = jax.grad(total_depth)(jnp.asarray(nv))
    e = np.zeros(30)
    e[3] = 1e-3
    fd = (total_depth(nv + e) - total_depth(nv - e)) / 2e-3
    assert float(grad[3]) == pytest.approx(float(fd), rel=1e-6)


def test_flux_ivar_matches_legacy_surveys_gaussian_depth():
    sig1, fwhm_pix, scale = 0.012, 3.1, 0.45
    ivar = skymaps.flux_ivar(22.5, sig1**2, psf_fwhm=fwhm_pix * scale, pixel_scale=scale)
    gnorm = 1.0 / (2.0 * np.sqrt(np.pi) * (fwhm_pix / 2.35))
    ls_depth = -2.5 * (np.log10(5.0 * sig1 / gnorm) - 9.0)
    # legacypipe uses 2.35 for the FWHM-to-sigma ratio; we use 2 sqrt(2 ln 2) = 2.3548.
    assert float(skymaps.depth_mag(ivar)) == pytest.approx(ls_depth, abs=5e-3)


def test_synthetic_survey(survey):
    exposures, ra, dec = survey
    assert len(exposures) == ra.shape[0]
    cra, cdec = skymaps.ccd_corners(exposures)
    np.testing.assert_allclose(cra, ra, atol=1e-9)
    np.testing.assert_allclose(cdec, dec, atol=1e-9)
    cov = skymaps.ccd_coverage(ra, dec, nside=256, nside_render=8192)
    maps = skymaps.property_maps(cov, exposures)
    interior = np.asarray(maps["fracarea"]) == 1.0
    centre = hpg.pixel_to_angle(256, cov.pixels)
    deep = interior & (np.abs(centre[0] - 151.0) < 0.5) & (np.abs(centre[1] - 0.75) < 0.3)
    nexp = np.asarray(maps["nexp"])[deep]
    assert 2.0 < nexp.mean() < 3.2
    seeing = np.asarray(exposures["psf_fwhm"])
    assert 0.3 < np.median(seeing) < 1.5
    assert np.all(np.isfinite(np.asarray(maps["psfdepth_mag"])))


def test_fitzpatrick99_against_extinction_package():
    extinction = pytest.importorskip("extinction")
    wave = np.geomspace(1100.0, 30000.0, 400)
    ref = extinction.fitzpatrick99(wave, 3.1, 3.1)
    np.testing.assert_allclose(skymaps.fitzpatrick99(wave, r_v=3.1), ref, rtol=1e-3, atol=1e-4)
    f = lambda rv: skymaps.fitzpatrick99(np.array([5000.0]), r_v=rv)[0]  # noqa: E731
    fd = (f(3.1 + 1e-4) - f(3.1 - 1e-4)) / 2e-4
    assert float(jax.grad(f)(3.1)) == pytest.approx(float(fd), rel=1e-5)


def test_randoms_and_masks():
    nside = 512
    pixels = np.sort(hpg.query_circle(nside, 10.0, 20.0, 1.0, nest=True))
    ra, dec = skymaps.uniform_randoms(pixels, nside=nside, density=2000.0, key=jax.random.key(0))
    expected = 2000.0 * pixels.size * hpg.nside_to_pixel_area(nside, degrees=True)
    assert abs(ra.size - expected) < 5 * np.sqrt(expected)
    assert np.all(skymaps.in_pixels(ra, dec, pixels, nside=nside))

    stars_ra = np.array([10.0, 10.3])
    stars_dec = np.array([20.0, 20.2])
    mask = skymaps.bright_star_mask(stars_ra, stars_dec, np.array([0.1, 0.05]), nside=4096)
    inside = skymaps.in_pixels(ra, dec, mask, nside=4096)
    sep = lambda a, d: np.degrees(np.arccos(np.clip(  # noqa: E731
        np.sin(np.radians(dec)) * np.sin(np.radians(d))
        + np.cos(np.radians(dec)) * np.cos(np.radians(d)) * np.cos(np.radians(ra - a)), -1, 1)))
    # Membership is decided at pixel centres, so allow one pixel radius either side.
    eps = hpg.max_pixel_radius(4096)
    near = (sep(10.0, 20.0) < 0.1 - eps) | (sep(10.3, 20.2) < 0.05 - eps)
    far = (sep(10.0, 20.0) > 0.1 + eps) & (sep(10.3, 20.2) > 0.05 + eps)
    assert np.all(inside[near]) and not np.any(inside[far])


def test_star_density_from_gaia_counts():
    rng = np.random.default_rng(3)
    ra = rng.uniform(0, 360, 20000)
    dec = np.degrees(np.arcsin(rng.uniform(-1, 1, 20000)))
    level = 6
    hpx = hpg.angle_to_pixel(2**level, ra, dec, nest=True)
    u, n = np.unique(hpx, return_counts=True)
    np.testing.assert_allclose(
        skymaps.gaia_star_density(u, n, level=level, nside=16),
        skymaps.star_density(ra, dec, nside=16),
    )
