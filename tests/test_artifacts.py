"""Property tests for opt-in sky and optical artifacts (`narcissus.images.artifacts`)."""

from __future__ import annotations

import inspect

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from narcissus.images.artifacts import (
    DUST_MISMATCH_FLOOR_RMS,
    DUST_MISMATCH_FRAC_RMS,
    SUBARU_GHOST_RINGS,
    asteroid_trails,
    cirrus_field,
    ecliptic_latitude_deg,
    perturb_ebv,
    sample_cirrus_wcs,
    subaru_bright_star_ghosts,
)
from narcissus.images.five_band.draw_coadd import draw_coadd_bands
from narcissus.images.five_band.draw_r import draw_r_band
from narcissus.images.five_band.pipeline import draw_five_band_block
from narcissus.images.five_band.truth import build_truth, tangent_plane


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
            asteroid_trails((2000, 2000), 27.0, 200.0, 0.0, 0.0, np.random.default_rng(s), rate_scale=4.0),
            np.ndarray,
        )
        for s in range(40)
    )
    n_pole = sum(
        isinstance(
            asteroid_trails((2000, 2000), 27.0, 200.0, 270.0, 66.5, np.random.default_rng(s), rate_scale=4.0),
            np.ndarray,
        )
        for s in range(40)
    )
    assert n_ecl > n_pole
    # East-west Subaru trail is wider along x than along y.
    img = asteroid_trails(
        (512, 512), 27.0, 240.0, 0.0, 0.0, np.random.default_rng(11), rate_scale=200.0, east_west=True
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


def test_subaru_bright_star_ghosts_rings_and_flux_scaling():
    shape = (4000, 4000)
    cx, cy = np.array([2000.0]), np.array([2000.0])
    f1 = np.array([5.0e7])
    g1 = subaru_bright_star_ghosts(shape, cx, cy, f1, rng=np.random.default_rng(0))
    g2 = subaru_bright_star_ghosts(shape, cx, cy, 2.0 * f1, rng=np.random.default_rng(0))
    assert g1.dtype == np.float32 and g1.min() >= 0.0
    np.testing.assert_allclose(g2, 2.0 * g1, rtol=1e-5)
    # Outer ring at ~1750 px is brighter than background outside 2000 px and brighter than the gap at 1100 px.
    yy, xx = np.mgrid[:4000, :4000]
    r = np.hypot(xx - 2000.0, yy - 2000.0)
    r_outer = SUBARU_GHOST_RINGS[2][0]
    ring_val = float(np.median(g1[(r > r_outer - 50) & (r < r_outer + 50)]))
    gap_val = float(np.median(g1[(r > 1050) & (r < 1150)]))
    outside_val = float(np.median(g1[r > 2100]))
    assert ring_val > gap_val > outside_val == 0.0
    # Faint star below threshold produces zero ghost.
    g_faint = subaru_bright_star_ghosts(shape, cx, cy, np.array([1.0e5]), rng=np.random.default_rng(0))
    assert np.all(g_faint == 0.0)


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


def test_perturb_ebv_is_nonnegative_correlated_and_matches_rms():
    rng = np.random.default_rng(9)
    x = rng.uniform(-1800.0, 1800.0, 4000)
    y = rng.uniform(-1800.0, 1800.0, 4000)
    ebv0 = np.full(len(x), 0.10)
    ebv1 = perturb_ebv(ebv0, x, y, [7, 8])
    assert np.all(ebv1 >= 0.0)
    # Identical coordinates get identical true dust across calls (stars and galaxies share the field).
    np.testing.assert_allclose(perturb_ebv(ebv0[:10], x[:10], y[:10], [7, 8]), ebv1[:10], rtol=1e-12)
    expected_rms = np.hypot(0.10 * DUST_MISMATCH_FRAC_RMS, DUST_MISMATCH_FLOOR_RMS)
    measured_rms = float(np.std(ebv1 - ebv0))
    assert 0.5 * expected_rms < measured_rms < 1.8 * expected_rms


def test_new_effects_default_off_everywhere():
    assert inspect.signature(build_truth).parameters["dust_mismatch"].default is False
    assert inspect.signature(draw_r_band).parameters["asteroids"].default is False
    assert inspect.signature(draw_r_band).parameters["cirrus_glow"].default is False
    assert inspect.signature(draw_coadd_bands).parameters["asteroids"].default is False
    assert inspect.signature(draw_coadd_bands).parameters["subaru_ghosts"].default is False
    assert inspect.signature(draw_coadd_bands).parameters["cirrus_glow"].default is False
    for name in ("asteroids", "subaru_ghosts", "cirrus_glow", "dust_mismatch"):
        assert inspect.signature(draw_five_band_block).parameters[name].default is False
