"""Expected light of detected neighbors inside a 1.5 arcsec DESI fiber (Tractor's FIBERTOTFLUX - FIBERFLUX), at 1 Mpc from a lens.

Tractor quotes both for 1 arcsec Gaussian seeing. Neighbors closer than one FWHM, or too faint, have no entry of their own.
"""

import galsim
import numpy as np

from response import BIAS, COLUMN, SURVEYS, galaxies

rng = np.random.default_rng(11)
n = 6000
flux, s, w = galaxies(0.256, n, rng)
d = 0.3 * (12 / 0.3) ** rng.random(n)
w = w * 2 * np.pi * d**2 * np.log(12 / 0.3) * COLUMN * BIAS
yy, xx = (np.mgrid[:21, :21] - 10) * 0.1
fiber = (np.hypot(xx, yy) < 0.75).astype(float)
psf = galsim.Gaussian(fwhm=1.0)
light = np.zeros(n)
for k in range(n):
    g = galsim.Convolve(galsim.Exponential(half_light_radius=float(max(s["disk_hlr"][k], 0.05))), psf)
    light[k] = flux[k, 1] * (g.shift(float(d[k]), 0).drawImage(nx=21, ny=21, scale=0.1, dtype=float).array * fiber).sum()
phot = SURVEYS["Legacy south"][0]
for resolve in (0.6, 0.8, 1.0, 1.2):
    keep = (d > resolve * phot.fwhm["r"]) & (flux[:, 1] > 10 ** (0.4 * (22.5 - 23.9)))
    print(f"resolved beyond {resolve} FWHM: " + ", ".join(f"cap {c}: {1e4 * (w * keep * np.minimum(light, c)).sum():.3f}" for c in (0.3, 1.0, 3.0)), "x 1e-4 nmgy")
