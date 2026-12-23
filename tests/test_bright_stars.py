"""Bright stars on a chip: conserved charge, one light for all stars, and a seamless join to the PSF."""

import galsim
import numpy as np

from narcissus.images.bright_stars import JOIN, add_stars, bleed, star_light
from narcissus.images.chip import ChipDrawer
from narcissus.images.psf.wings import smooth_wings


def test_bleeding_keeps_the_charge_and_stops_at_the_full_well():
    image = np.full((400, 5), 200.0)
    image[195:205, 2] = 5e5
    out = bleed(image, 1e5)
    np.testing.assert_allclose(out.sum(), image.sum())
    assert out.max() == 1e5
    np.testing.assert_array_equal(out[:, [0, 1, 3, 4]], image[:, [0, 1, 3, 4]])
    trail = np.flatnonzero(out[:, 2] > 200)
    assert abs((trail[0] + trail[-1]) / 2 - 199.5) <= 0.5 and len(trail) == np.ceil((5e6 - 2000) / (1e5 - 200) / 2) * 2


def test_two_trails_that_meet_share_their_column():
    image = np.zeros((300, 1))
    image[100], image[120] = 3e6, 3e6
    out = bleed(image, 1e5)
    np.testing.assert_allclose(out.sum(), 6e6)
    assert out.max() <= 1e5 and np.ptp(np.flatnonzero(out[:, 0])) < 63


def test_bright_stars_scale_with_flux_and_join_the_psf():
    header = dict(NAXIS1=1024, NAXIS2=1024, CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=0.0, CRVAL2=0.0, CRPIX1=512.0, CRPIX2=512.0,
                  CD1_1=-5.2e-5, CD1_2=0.0, CD2_1=0.0, CD2_2=5.2e-5)
    psf = galsim.Kolmogorov(fwhm=4.0).drawImage(nx=51, ny=51, scale=1, method="no_pixel", dtype=float).array
    drawer = ChipDrawer(header, smooth_wings(psf[None]), (0.0, 1.0, 0.0, 1.0))
    images = []
    for flux in (1e8, 2e8):
        canvas = np.zeros((1024, 1024), np.float32)
        add_stars(canvas, drawer, np.array([500.0]), np.array([510.0]), np.array([flux]), 120.0, 15.0, (5000.0, 3000.0), faintest=0.0)
        images.append(canvas)
    np.testing.assert_allclose(images[1], 2 * images[0], rtol=1e-4)
    dy, dx = np.mgrid[:1024, :1024] + 1.0
    dx, dy = dx - 500, dy - 510
    outside = np.hypot(dx, dy) > JOIN[1] + 1
    np.testing.assert_allclose(images[0][outside], 1e8 * star_light(dx, dy, 120.0, 15.0, (4500.0, 2490.0))[outside], rtol=1e-3)
    r, diagonal = np.hypot(dx, dy), np.minimum(abs(dx), abs(dy)) > 8
    ring = [np.median(images[0][diagonal & (abs(r - q) < 1)]) for q in range(14, 60, 2)]
    assert np.all(np.diff(ring) < 0)


def test_light_between_pixels_does_not_ring():
    header = dict(NAXIS1=400, NAXIS2=400, CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=0.0, CRVAL2=0.0, CRPIX1=200.0, CRPIX2=200.0,
                  CD1_1=-5.2e-5, CD1_2=0.0, CD2_1=0.0, CD2_2=5.2e-5)
    psf = galsim.Moffat(beta=3.0, fwhm=2.6).drawImage(nx=51, ny=51, scale=1, dtype=float).array  # as undersampled as MegaCam at 0.5"
    canvas = np.zeros((400, 400), np.float32)
    add_stars(canvas, ChipDrawer(header, smooth_wings(psf[None]), (0.0, 1.0, 0.0, 1.0)), *np.array([[200.5], [200.5], [1e8]]), 120.0, 15.0, (0.0, 0.0))
    assert canvas.min() > 0
    for line in (canvas[199, 199:240], canvas[199:240, 199]):  # along the star's row and column
        assert np.all(abs(line[8:-1] - (line[7:-2] + line[9:]) / 2) < 0.5 * line[8:-1])
