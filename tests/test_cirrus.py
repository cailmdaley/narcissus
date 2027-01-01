"""Real cirrus lands at the same place on the sky, with the same brightness, in every image that samples it."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter

from narcissus.images.cirrus import (
    DUST_MAP_FWHM,
    filament_ebv,
    inject_cirrus,
    read_cirrus,
    sample_real_cirrus_wcs,
)

CENTRE = (130.0, 62.5)


def _plane(centre, n, arcsec, turn=0.0):
    w = WCS(naxis=2)
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix = ["RA---TAN", "DEC--TAN"], centre, [(n + 1) / 2] * 2
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    w.wcs.cd = np.array([[-c, s], [s, c]]) * arcsec / 3600
    return w


@pytest.fixture(scope="module")
def cirrus(tmp_path_factory):
    """A rough field of 800 x 800 pixels of 1.5 arcsec."""
    white = np.random.default_rng(1).standard_normal((800, 800))
    light = 100 + 300 * gaussian_filter(white, 4) + 2000 * gaussian_filter(white, 40)
    path = tmp_path_factory.mktemp("cirrus") / "map.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(light.astype("f4"), _plane(CENTRE, 800, 1.5).to_header(), name="r")]).writeto(path)
    return read_cirrus(path, "r")


def test_two_images_see_the_same_light_at_the_same_place(cirrus):
    a, b = _plane((130.05, 62.48), 1200, 0.1857), _plane((130.07, 62.5), 1000, 0.1857, turn=30)
    first, second = sample_real_cirrus_wcs(cirrus, (1200, 1200), a, 30.0), sample_real_cirrus_wcs(cirrus, (1000, 1000), b, 30.0)
    y, x = np.mgrid[100:900:50, 100:900:50]
    i, j = np.round(a.all_world2pix(b.all_pix2world(np.column_stack([x.ravel(), y.ravel()]), 0), 0)).astype(int).T
    on = (i >= 0) & (i < 1200) & (j >= 0) & (j < 1200)
    assert on.sum() > 50
    np.testing.assert_allclose(first[j[on], i[on]], second[y.ravel()[on], x.ravel()[on]], rtol=0.02)  # the nearest pixel, up to 0.13 arcsec away


def test_light_is_surface_brightness_times_pixel_area(cirrus):
    at_pixel = sample_real_cirrus_wcs(cirrus, (800, 800), _plane(CENTRE, 800, 1.5), 31.4, pixel_scale=1.5)
    inside = (slice(1, -1),) * 2
    np.testing.assert_allclose(at_pixel[inside], cirrus[0][inside] * 1.5**2, rtol=1e-3)
    magnitude_shallower = sample_real_cirrus_wcs(cirrus, (800, 800), _plane(CENTRE, 800, 1.5), 28.9, pixel_scale=1.5)
    np.testing.assert_allclose(at_pixel, 10 * magnitude_shallower, rtol=1e-5)


def test_a_moved_map_carries_its_light_along(cirrus):
    moved = (20.0, -5.0)
    here = sample_real_cirrus_wcs(cirrus, (600, 500), _plane(CENTRE, 500, 0.1857), 30.0)
    there = sample_real_cirrus_wcs(cirrus, (600, 500), _plane(moved, 500, 0.1857), 30.0, centre=moved)
    np.testing.assert_allclose(here, there, rtol=1e-3)


def test_no_light_beyond_the_map_and_injection_adds(cirrus):
    far = _plane((135.0, 62.5), 300, 0.1857)
    image = np.random.default_rng(2).standard_normal((300, 300)).astype("f4")
    np.testing.assert_array_equal(inject_cirrus(image, cirrus, far, 30.0), image)
    near = _plane(CENTRE, 300, 0.1857)
    added = inject_cirrus(image, cirrus, near, 30.0, amplitude=3.0) - image
    np.testing.assert_allclose(added, 3 * sample_real_cirrus_wcs(cirrus, (300, 300), near, 30.0), rtol=1e-4, atol=1e-4)


def test_filaments_average_to_the_dust_map(cirrus):
    """Seen with the dust map's beam, the reddening with filaments is the dust map; seen finer, it follows the light."""
    plane = cirrus[1]
    y, x = np.mgrid[0:800:4, 0:800:4]
    ra, dec = plane.all_pix2world(np.column_stack([x.ravel(), y.ravel()]), 0).T
    fine = filament_ebv(cirrus, ra, dec, np.full(ra.size, 0.2), light_per_ebv=5000.0).reshape(x.shape)
    sigma = DUST_MAP_FWHM * 60 / 2.3548 / 6
    centre = (slice(60, -60),) * 2
    light = cirrus[0][::4, ::4]
    assert np.corrcoef((light - gaussian_filter(light, sigma))[centre].ravel(), fine[centre].ravel())[0, 1] > 0.95
    assert gaussian_filter(fine - 0.2, sigma)[centre].std() < 0.5 * (fine - 0.2)[centre].std()
