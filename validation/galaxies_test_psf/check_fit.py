"""Noiseless check of the leftover fit: a Sersic galaxy drawn by GalSim, with a known change of the PSF, of the galaxy, or of its place."""
import galsim
import numpy as np

from leftover import CUT, FIT, RADIUS, solve, shift_only, templates, transform

draw = lambda o, n: o.drawImage(nx=n, ny=n, scale=0.1, method="no_pixel", dtype=float).array
vis = galsim.Convolve(galsim.Moffat(beta=2.5, fwhm=0.17), galsim.Pixel(0.1))
unions = galsim.Convolve(galsim.Moffat(beta=3.5, fwhm=0.66).shear(g1=0.02, g2=-0.01), galsim.Pixel(0.187))
V, P = transform(draw(vis, 81)), transform(draw(unions, 49))
V, P = V / V[0, 0, 0], P / P[0, 0, 0]
galaxy = galsim.Sersic(n=1.2, half_light_radius=0.35, flux=10).shear(g1=0.2, g2=0.1)
disc = (np.hypot(*np.mgrid[-32:33, -32:33]) <= RADIUS).ravel()
noise = np.random.default_rng(0).normal(size=(disc.sum(), 50)) * 1e-6
cut = draw(galsim.Convolve(galaxy, vis), CUT)[None]
for name, g, p in (("nothing", galaxy, unions), ("PSF g1 0.01", galaxy, unions.shear(g1=0.01)), ("PSF g2 0.01", galaxy, unions.shear(g2=0.01)),
                   ("PSF dT/T 0.02", galaxy, unions.dilate(1.02**0.5)), ("galaxy s1 0.02", galaxy.shear(g1=0.02), unions), ("galaxy s2 0.02", galaxy.shear(g2=0.02), unions),
                   ("galaxy growth 0.02", galaxy.dilate(1.02**0.5), unions), ("moved by 0.08, -0.05 arcsec", galaxy.shift(0.08, -0.05), unions)):
    d = draw(galsim.Convolve(g, p), FIT)
    m = shift_only(templates(cut, 0 * cut, V, P[None])[0], d, disc)
    f = solve(templates(cut, 0 * cut, V, P[None], m[None])[0].reshape(14, -1)[:, disc].T.astype(float), d.ravel()[disc], noise, noise)
    print(f"{name:28s} PSF g1 g2 dT/T {f['psf'][0].round(4)}  galaxy s1 s2 growth {f['shape'][0].round(4)}  shift [pixels] {(m + f['shift']).round(3)}")
