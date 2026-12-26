"""How much of the undetected light of extra galaxies a local sky estimate removes, and the color change that leaves.

Net effect on a quasar of the light that no survey models: `-(absorbed share) * surface brightness * effective PSF area`
added to the light that `response.py` finds. Writes `results/quasar_photometry_sky.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

import galsim
import jax
import numpy as np

from narcissus.galaxies import population
from narcissus.observe import neighbor_light as nl
from response import BANDS, BIAS, COLUMN, CUSTOM, SURVEYS, WAVELENGTH, color_ratio, galaxies

HERE = Path(__file__).parent
rng = np.random.default_rng(4)
tab = population.sed_tables([*BANDS, *CUSTOM], z_max=4.0, dz=0.01)
par = population.default_params().galaxies
nz = np.asarray(population.galaxy_nz(par, tab, mag_limit=25.5, band="decam2014-r"))
z = np.asarray(tab.z)
FIELD_AREA = (130 / 60) ** 2
n_bg = int(nz.sum() * (z[1] - z[0]) * FIELD_AREA)
p = nz.ravel() / nz.sum()
i = rng.choice(p.size, n_bg, p=p)
bg = population.sample_galaxy_properties(par, tab, z[i % len(z)], (i // len(z)).astype(int), jax.random.key(3), mag_limit=25.5, band="decam2014-r")
flux_l, shape, weight = galaxies(0.256, 20000, rng)
total = (flux_l * weight[:, None]).sum(0) * COLUMN * BIAS  # nmgy / arcsec^2 at 1 Mpc
j = rng.choice(len(weight), 150, p=weight / weight.sum())
out = {}
for name, (phot, cols, qkey, (a, b)) in SURVEYS.items():
    mags = np.load(HERE / "quasar_magnitudes.npz")[qkey]
    dm = {}
    for k, (x, c) in enumerate(zip(phot.fwhm, cols)):
        if phot.method == "window":
            f, area = 1.0, phot.size[0] * phot.size[1]  # Gaia: the most a local background could take
            err = 0.0
        else:
            f, err = nl.sky_absorption(
                list(zip(np.asarray(bg.flux)[:, c], np.asarray(bg.hlr))), list(zip(flux_l[j, c], shape["disk_hlr"][j])),
                phot.fwhm[x], phot.depth[x], n_fields=24, estimator="mode" if name == "SDSS" else "median",
            )
            psf = galsim.Moffat(beta=3.0, fwhm=phot.fwhm[x]).drawImage(nx=81, ny=81, scale=0.4, dtype=float).array
            area = 0.16 / (psf**2).sum()
        inv = np.mean(10 ** (-0.4 * (22.5 - mags[:, k])))
        dm[x] = dict(absorbed=f, absorbed_err=err, area=area, mmag=1085.7 * f * total[c] * area * inv)
    fake = (dm[a]["mmag"] - dm[b]["mmag"]) / color_ratio(name, a, b)
    out[name] = dict(bands=dm, fake_av=fake)
    print(f"{name:13s} sky alone: fake A_V {fake:+.4f} mmag; " + ", ".join(f"{x} share {v['absorbed']:.3f}({v['absorbed_err']:.3f}) {v['mmag']:+.3f} mmag" for x, v in dm.items()), flush=True)
(HERE.parent / "results" / "quasar_photometry_sky.json").write_text(json.dumps(out, indent=1))
