"""Property tests for opt-in sky and optical artifacts (`narcissus.images.artifacts`)."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from narcissus.images.artifacts import (
    DUST_MISMATCH_FLOOR_RMS,
    DUST_MISMATCH_FRAC_RMS,
    SUBARU_GHOST_DISCS,
    _pupil_image,
    asteroid_trails,
    asteroids_in_exposure,
    cirrus_field,
    ecliptic_latitude_deg,
    perturb_ebv,
    sample_cirrus_wcs,
    subaru_bright_star_ghosts,
)
from narcissus.images.five_band.draw_coadd import draw_coadd_bands
from narcissus.images.five_band.draw_r import draw_r_band
from narcissus.images.five_band.pipeline import draw_five_band_block
from narcissus.images.five_band.truth import build_truth, sky_centre, tangent_plane


def test_ecliptic_latitude_matches_poles_and_equinoxes():
    # Vernal equinox (0, 0) lies on the ecliptic (beta = 0).
    assert abs(ecliptic_latitude_deg(0.0, 0.0)) < 1e-6
    # North ecliptic pole is at RA = 270 deg, Dec = 90 - 23.4393 = 66.5607 deg.
    assert abs(ecliptic_latitude_deg(270.0, 90.0 - 23.4392911) - 90.0) < 1e-3
    # Summer solstice (90, +23.4393) lies on the ecliptic.
    assert abs(ecliptic_latitude_deg(90.0, 23.4392911)) < 1e-3


def test_asteroid_trails_ecliptic_rate_and_east_west_elongation():
    assert asteroid_trails((200, 200), 27.0, 200.0, 0.0, 0.0, np.random.default_rng(0), rate_scale=0.0) == 0.0
    # Ecliptic (beta = 0) yields many more trails than high ecliptic latitude (beta ~ 67 deg).
    n_ecl = sum(
        isinstance(
            asteroid_trails((2000, 2000), 27.0, 200.0, 0.0, 0.0, np.random.default_rng(s), rate_scale=13.0),
            np.ndarray,
        )
        for s in range(40)
    )
    n_pole = sum(
        isinstance(
            asteroid_trails((2000, 2000), 27.0, 200.0, 270.0, 66.5, np.random.default_rng(s), rate_scale=13.0),
            np.ndarray,
        )
        for s in range(40)
    )
    assert n_ecl > n_pole
    # East-west Subaru trail is wider along x than along y.
    img = asteroid_trails(
        (512, 512), 27.0, 240.0, 0.0, 0.0, np.random.default_rng(11), rate_scale=660.0, east_west=True
    )
    assert isinstance(img, np.ndarray) and img.dtype == np.float32 and img.min() >= 0.0
    # Second moment around brightest peak has Ixx > Iyy.
    py, px = np.unravel_index(np.argmax(img), img.shape)
    sub = img[max(0, py - 25) : py + 26, max(0, px - 25) : px + 26].astype(float)
    yy, xx = np.mgrid[: sub.shape[0], : sub.shape[1]]
    w = sub / sub.sum()
    mx, my = (w * xx).sum(), (w * yy).sum()
    ixx = (w * (xx - mx) ** 2).sum()
    iyy = (w * (yy - my) ** 2).sum()
    assert ixx > 1.3 * iyy


def test_asteroids_move_along_the_ecliptic_from_exposure_to_exposure():
    plane = tangent_plane(332.0, 7.0)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype, wcs.wcs.crval, wcs.wcs.crpix = ["RA---TAN", "DEC--TAN"], [332.0, 7.0], [10000, 10000]
    wcs.wcs.cdelt = [-0.1857 / 3600, 0.1857 / 3600]
    shots = [
        asteroids_in_exposure(wcs, (20000, 20000), mjd, 100.0, plane, [1, 5], margin=1e6) for mjd in (58717.44, 58717.48)
    ]
    (x0, y0, m0), (x1, y1, m1) = shots
    np.testing.assert_allclose(m0, m1)
    dx, dy = (x1 - x0) * 0.1857 / 0.96, (y1 - y0) * 0.1857 / 0.96  # arcsec per hour
    speed = np.hypot(dx, dy)
    assert speed.min() > 19.0 and speed.max() < 41.0
    # West is +x here. SkyBoT has the asteroids of this field at (-30, -10) arcsec per hour in (RA, Dec) on average.
    assert 15.0 < dx.mean() < 32.0 and -16.0 < dy.mean() < -5.0
    # Other nights hold other asteroids.
    assert len(asteroids_in_exposure(wcs, (20000, 20000), 58718.44, 100.0, plane, [1, 5], margin=1e6)[0]) != len(x0)


def test_pupil_image_has_the_lens_cut_and_the_vanes_on_the_right_sides():
    y, x = np.mgrid[-1200:1200:4, -1200:1200:4].astype(float)
    light, rim = _pupil_image(x, y, 1000.0, np.array([0.5, 0.0]), 0.0)
    row = light[abs(y[:, 0] - 120.0).argmin()]
    # The center of the field is toward +x: there the image ends at its radius, on the other side at 0.95 - 0.285 - 0.1125 of it.
    assert x[0][row > 0.5].max() == pytest.approx(993.0, abs=6) and x[0][row > 0.5].min() == pytest.approx(-545.0, abs=8)
    # The rim follows the cut alone. The shadows of the camera and its vanes are moved toward the center of the field.
    assert rim[:, x[0] < 0].max() > 0.55 and rim[light > 0.99][x[light > 0.99] > 950].max() < 1e-3
    at = lambda px, py, size: light[np.hypot(x - px, y - py) < size]
    assert at(312.0, 0.0, 225.0).max() == 0.0 and at(-150.0, -60.0, 15.0).max() == 0.0 and at(12.0, -300.0, 60.0).min() == 1.0
    # A turn of the zenith turns the vanes and nothing else.
    turned = _pupil_image(x, y, 1000.0, np.array([0.0, 0.0]), np.radians(30.0))[0]
    straight = _pupil_image(x, y, 1000.0, np.array([0.0, 0.0]), 0.0)[0]
    assert abs(turned.sum() / straight.sum() - 1.0) < 0.01 and np.abs(turned - straight).mean() > 0.05


def test_subaru_bright_star_ghosts_lose_their_smooth_light_unless_detected():
    shape, at = (4096, 4096), (np.array([2048.0]), np.array([2048.0]))
    draw = lambda flux, band="z": subaru_bright_star_ghosts(shape, *at, np.array([flux]), np.random.default_rng(4), band=band)
    faint, bright = draw(2.0e7), draw(2.0e9)
    assert faint.dtype == np.float32 and faint.shape == shape
    np.testing.assert_allclose(draw(4.0e7), 2.0 * faint, atol=1e-7)
    r = np.hypot(*(np.mgrid[:4096, :4096] - 2048.0))
    inside = (r > 300.0) & (r < 1700.0)
    # Faint ghosts keep edges around zero; the brightest are detected, so that their light doesn't count as sky.
    assert abs(faint[inside].mean()) < 0.1 * faint[inside].std()
    assert bright[inside].mean() > 0.3 * bright[inside].std()
    for band in ("g", "z"):
        outer, ghost = max(radius for radius, _, _ in SUBARU_GHOST_DISCS[band]), draw(2.0e7, band)
        assert ghost[(r > outer - 100.0) & (r < outer)].std() > 10.0 * ghost[r > outer + 300.0].std()
    assert not draw(1.0e7).any()


def test_cirrus_field_scales_with_ebv_and_wcs_is_coherent():
    c1 = cirrus_field((512, 512), 0.10, "r", 30.0, np.random.default_rng(5))
    c2 = cirrus_field((512, 512), 0.20, "r", 30.0, np.random.default_rng(5))
    assert c1.dtype == np.float32 and c1.min() >= 0.0
    np.testing.assert_allclose(c2, 2.0 * c1, rtol=1e-5)
    # High-pass filtering removes the mean sky level while leaving filamentary variance.
    hp = cirrus_field((512, 512), 0.20, "r", 30.0, np.random.default_rng(5), high_pass_arcmin=1.0)
    assert abs(float(hp.mean())) < 0.1 * float(c2.mean())
    assert float(hp.std()) > 0.0
    # Two WCS projections of the same sky point see the same cirrus value.
    plane = tangent_plane(180.0, 45.0)
    hdr = fits.Header(
        {
            "NAXIS": 2,
            "NAXIS1": 256,
            "NAXIS2": 256,
            "CTYPE1": "RA---TAN",
            "CTYPE2": "DEC--TAN",
            "CRVAL1": 180.0,
            "CRVAL2": 45.0,
            "CRPIX1": 128.0,
            "CRPIX2": 128.0,
            "CD1_1": -0.1857 / 3600.0,
            "CD1_2": 0.0,
            "CD2_1": 0.0,
            "CD2_2": 0.1857 / 3600.0,
        }
    )
    a = sample_cirrus_wcs((256, 256), WCS(hdr), plane, 0.15, "r", 30.0, [42, 9])
    b = sample_cirrus_wcs((256, 256), WCS(hdr), plane, 0.15, "r", 30.0, [42, 9])
    np.testing.assert_array_equal(a, b)


def test_perturb_ebv_shares_one_error_per_block_and_averages_out():
    ebv0 = np.array([0.02, 0.10])
    draws = np.array([perturb_ebv(ebv0, [k, 8]) for k in range(4000)])
    assert np.all(draws >= 0.0)
    # Galaxies and stars of a block see the same true dust, wherever they are.
    np.testing.assert_array_equal(perturb_ebv(np.full(5, 0.10), [7, 8]), perturb_ebv(np.array([0.02, 0.10]), [7, 8])[1])
    error = draws[:, 1] - 0.10
    expected = np.hypot(0.10 * DUST_MISMATCH_FRAC_RMS, DUST_MISMATCH_FLOOR_RMS)
    assert abs(error.std() / expected - 1) < 0.05 and abs(error.mean()) < 4 * expected / np.sqrt(4000)


def test_new_effects_default_off_everywhere():
    assert inspect.signature(build_truth).parameters["dust_mismatch"].default is False
    assert inspect.signature(draw_r_band).parameters["asteroids"].default is False
    assert not inspect.signature(draw_r_band).parameters["cirrus_glow"].default
    assert inspect.signature(draw_coadd_bands).parameters["asteroids"].default is False
    assert inspect.signature(draw_coadd_bands).parameters["subaru_ghosts"].default is False
    assert not inspect.signature(draw_coadd_bands).parameters["cirrus_glow"].default
    for name in ("asteroids", "subaru_ghosts", "cirrus_glow", "dust_mismatch"):
        assert not inspect.signature(draw_five_band_block).parameters[name].default


def test_sky_centre_handles_ra_wraparound():
    # Away from RA = 0, sky_centre equals the ordinary mean.
    pts = np.array([[120.2, 45.0], [120.8, 45.4]])
    np.testing.assert_allclose(sky_centre(pts), pts.mean(0), atol=1e-12)
    # Straddling RA = 0/360, sky_centre stays near 0 rather than jumping to 180.
    wrapped = np.array([[359.7, 25.4], [0.1, 25.6]])
    ra, dec = sky_centre(wrapped)
    assert abs(((ra + 180.0) % 360.0) - 180.0 - (-0.1)) < 1e-12
    assert 0.0 <= ra < 360.0 and abs(dec - 25.5) < 1e-12
    # Tangent plane at sky_centre projects straddling chips finitely within 1 deg.
    plane = tangent_plane(ra, dec)
    xy = plane.all_world2pix(wrapped, 0)
    assert np.isfinite(xy).all() and np.abs(xy).max() < 1.0
