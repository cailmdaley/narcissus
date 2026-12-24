"""`images.chip` against GalSim, star by star."""

import galsim
import numpy as np
from astropy.io import fits

from narcissus.images.chip import ChipDrawer


def test_every_star_gets_the_psf_of_its_own_position_and_distortion():
    """300 stars in three batches on a rotated chip that is not square, some across its edges: each is its own sum of basis images."""
    nx, ny, frame = 900, 500, (430.0, 450.0, 260.0, 250.0)
    cd = np.array([[-0.18, 0.03], [0.03, 0.18]]) / 3600
    header = fits.Header(dict(NAXIS=2, NAXIS1=nx, NAXIS2=ny, CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=150.0, CRVAL2=30.0, CRPIX1=450.0,
                              CRPIX2=250.0, CD1_1=cd[0, 0], CD1_2=cd[0, 1], CD2_1=cd[1, 0], CD2_2=cd[1, 1]))
    wcs = galsim.GSFitsWCS(header=header)
    moffat = lambda fwhm, g1, g2: galsim.Moffat(beta=3.5, fwhm=fwhm).shear(g1=g1, g2=g2).drawImage(
        nx=51, ny=51, wcs=wcs.local(galsim.PositionD(450, 250)), method="no_pixel", dtype=float).array
    mean = moffat(0.7, 0.02, 0.0)
    basis = np.stack([mean, moffat(0.76, 0.02, 0.05) - mean, moffat(0.72, -0.04, 0.0) - mean])

    rng = np.random.default_rng(5)
    x, y, flux = rng.uniform(-20, nx + 20, 300), rng.uniform(-20, ny + 20, 300), rng.uniform(1, 10, 300)
    distortion = rng.normal(0, [0.01, 0.01, 0.01], (300, 3))
    want = galsim.ImageD(nx, ny)
    for xi, yi, f, (g1, g2, t) in zip(x, y, flux, distortion):
        at = wcs.local(galsim.PositionD(xi, yi))
        own = basis[0] + (xi - frame[0]) / frame[1] * basis[1] + (yi - frame[2]) / frame[3] * basis[2]
        psf = galsim.InterpolatedImage(galsim.Image(own, wcs=at), flux=f, x_interpolant=galsim.Lanczos(3)).shear(g1=g1, g2=g2).dilate(np.sqrt(1 + t))
        stamp = psf.drawImage(nx=65, ny=65, wcs=at, center=galsim.PositionD(xi, yi), method="no_pixel", dtype=float)
        if (on := stamp.bounds & want.bounds).isDefined():
            want[on] += stamp[on]

    drawer, got = ChipDrawer(header, basis, frame), np.zeros((ny, nx))
    drawer.add(got, x, y, flux, np.zeros(300, int), distortion=distortion)
    # GalSim distorts the kernel that interpolates the samples too; the drawer distorts the samples alone.
    assert np.abs(got - want.array).max() < 2e-3 * want.array.max()
    # Leaving out the distortion, or the change of the PSF with position, shows.
    for options, coefficient in ((dict(), 1), (dict(distortion=distortion), 0)):
        other = np.zeros((ny, nx))
        ChipDrawer(header, basis * np.array([1, coefficient, coefficient])[:, None, None], frame).add(other, x, y, flux, np.zeros(300, int), **options)
        assert np.abs(other - want.array).max() > 5e-3 * want.array.max()
