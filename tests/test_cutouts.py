"""`images.cutouts` against GalSim, and against the profile the cutout was made from."""

import galsim
import numpy as np
from astropy.io import fits

from narcissus.images.chip import ChipDrawer


def test_a_galaxy_seen_by_vis_is_drawn_as_the_galaxy_itself():
    """Lopsided galaxies drawn on VIS pixels, then on a rotated chip with a shear and a quarter turn, are what GalSim draws from the profile."""
    cd = np.array([[-0.18, 0.03], [0.03, 0.18]]) / 3600
    header = fits.Header(dict(NAXIS=2, NAXIS1=400, NAXIS2=200, CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=150.0, CRVAL2=30.0, CRPIX1=200.0,
                              CRPIX2=100.0, CD1_1=cd[0, 0], CD1_2=cd[0, 1], CD2_1=cd[1, 0], CD2_2=cd[1, 1]))
    wcs = galsim.GSFitsWCS(header=header)
    at = lambda x, y: wcs.local(galsim.PositionD(x, y))
    ground = galsim.Moffat(beta=3.5, fwhm=0.7).shear(g1=0.03, g2=-0.02)
    basis = ground.drawImage(nx=61, ny=61, wcs=at(200, 100), method="no_pixel", dtype=float).array[None]
    vis = galsim.Gaussian(fwhm=0.2).shear(g1=0.04, g2=0.01)
    psf = vis.drawImage(nx=41, ny=41, scale=0.1, method="no_pixel", dtype=float).array

    knot = lambda f, dx, dy: galsim.Gaussian(half_light_radius=0.08, flux=f).shift(dx, dy)
    galaxies = [galsim.Exponential(half_light_radius=0.4).shear(g1=0.3, g2=0.1) + knot(0.2, 0.5, 0.3), galsim.Exponential(half_light_radius=0.25) + knot(0.3, -0.4, 0.2)]
    images = np.stack([galsim.Convolve(g, vis).drawImage(nx=101, ny=101, scale=0.1, method="no_pixel", dtype=float).array for g in galaxies])
    x, y, turn, shear = np.array([120.3, 280.7]), np.array([90.2, 110.6]), np.array([[0.0, -1.0], [1.0, 0.0]]), galsim.Shear(g1=0.05, g2=-0.08)

    want = galsim.ImageD(400, 200)
    kernel = galsim.InterpolatedImage(galsim.Image(basis[0], wcs=at(200, 100)), x_interpolant=galsim.Lanczos(3), flux=1)
    for g, xi, yi in zip(galaxies, x, y):
        galsim.Convolve(g.rotate(90 * galsim.degrees).shear(shear), kernel).drawImage(want, wcs=at(xi, yi), center=galsim.PositionD(xi, yi), method="no_pixel", add_to_image=True)
    got = np.zeros((200, 400))
    matrix = np.broadcast_to(shear.getMatrix() @ turn, (2, 2, 2))
    ChipDrawer(header, basis, (0.0, 1.0, 0.0, 1.0)).add(got, x, y, np.ones(2), np.ones(2, int), cutouts=(images, np.stack([psf, psf]), matrix, 0.1))
    assert np.abs(got - want.array).max() < 2e-3 * want.array.max()
