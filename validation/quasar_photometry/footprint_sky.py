"""One simulated sky in front of any list of quasars: matter, lens galaxies over a real footprint, magnification, and dust.

`lightcone.py` draws quasars all over the sky. Here you give the quasars and the footprint, so the same mock quasar can be seen by
several surveys, each with its own coverage, depth, noise, and outliers. The errors of a dust measurement, and how they are
correlated between surveys, then come from the scatter between skies.

    sky = simulate(seed, coverage, lens_z, density, bias, ra, dec, z)
    sky.lens                      # ra, dec, z of the galaxies
    dm = sky.shift(band_um, av_per_sigma, magnify=True)   # change of each quasar's magnitude in one band
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import lognormal
from narcissus.galaxies import clustering, dust

COSMOLOGY = dict(omega_m=0.31, omega_b=0.049, h=0.676, sigma_8=0.81, A_s=None)
C2_4PIG = 1.66289e6
"""c^2 / (4 pi G) in Msun / pc^2 * Mpc."""


@dataclass
class Sky:
    """Lenses, and the matter in front of each quasar: `sigma` is the excess surface density per shell (Msun / pc^2, physical)."""

    lens: dict
    sigma: np.ndarray
    zs: np.ndarray
    kappa: np.ndarray

    def shift(self, wavelength_um: float, av_per_sigma: float = 0.0, magnify: bool = False) -> np.ndarray:
        """Magnitudes added to each quasar in one band: dimming by dust and brightening by magnification."""
        out = np.zeros(self.sigma.shape[1])
        if av_per_sigma:
            for s, z in zip(self.sigma, self.zs):
                out += av_per_sigma * s * float(dust.extinction_curve(wavelength_um / (1 + z)))
        return out - 5 * np.log10(1 / (1 - self.kappa)) if magnify else out


_ZG = np.linspace(0, 5.5, 1101)


@lru_cache
def _matter(edges, nside, nthreads):
    """Cosmology, shells, and the spectra of the Gaussian fields that become lognormal matter with the nonlinear power spectrum."""
    jax.config.update("jax_enable_x64", True)
    cosmo = theory.Cosmology(**COSMOLOGY)
    shells = theory.tophat_windows(np.array(edges))
    cls = theory.shell_cls_from_pk(cosmo, shells, 2 * nside, theory.nonlinear_matter_power, method="limber")
    return cosmo, shells, lognormal.solve_gaussian_spectra(cls, ncorr=1, nthreads=nthreads), np.asarray(theory.comoving_distance(cosmo, jnp.asarray(_ZG)))


def simulate(seed, coverage, lens_z, density, bias, ra, dec, z, edges=np.linspace(0.10, 0.35, 6), nside=2048, nthreads=2) -> Sky:
    """Draw one sky.

    Parameters
    ----------
    coverage
        HEALPix RING map of the lens footprint, 0 to 1.
    lens_z
        Redshifts whose histogram sets the lens n(z).
    density
        Lenses per square degree of full coverage.
    bias
        Log-linear galaxy bias, `1 + delta_g` proportional to `(1 + delta)^bias`: one number, or one per shell.
    ra, dec, z
        The quasars.
    """
    cosmo, shells, gls, chi_grid = _matter(tuple(np.round(edges, 6).tolist()), nside, nthreads)
    lmax = 2 * nside
    k_field, *k_gal = jax.random.split(jax.random.key(seed), 1 + len(shells))
    grid = np.linspace(edges[0], edges[-1], 51)
    nz = np.interp(grid, 0.5 * (grid[1:] + grid[:-1]), np.histogram(lens_z, grid)[0].astype(float))
    vis = hp.ud_grade(np.asarray(coverage, float), nside)
    bias = np.broadcast_to(bias, (len(shells),))
    pix = hp.ang2pix(nside, ra, dec, lonlat=True)
    column = np.asarray(dust.shell_extinction(jnp.zeros((len(shells), 1)), shells, cosmo, dust.HaloDust(1.0)))[:, 0]
    zs = np.array([float(s.zeff) for s in shells])
    chi = lambda x: np.interp(x, _ZG, chi_grid)
    share = np.array([np.histogram(lens_z, [a, b])[0][0] for a, b in zip(edges[:-1], edges[1:])]) / len(lens_z)
    sigma, kappa, parts = np.zeros((len(shells), len(pix)), np.float32), np.zeros(len(pix)), []
    for i, delta in lognormal.iter_lognormal_shells(gls, k_field, nside=nside, lmax=lmax, ncorr=1, dtype=np.float32, nthreads=nthreads):
        delta = np.asarray(delta)
        sigma[i] = column[i] * delta[pix]
        kappa += sigma[i] / C2_4PIG * chi(zs[i]) / (1 + zs[i]) * np.clip(1 - chi(zs[i]) / chi(np.asarray(z)), 0, None)
        g = clustering.sample_galaxies(delta[None], shells[i : i + 1], grid, nz, ngal=float(density * share[i] / 3600 / np.mean((1 + delta) ** bias[i])), key=k_gal[i], bias=float(bias[i]), bias_model="loglinear", visibility=vis, nthreads=nthreads)
        parts.append((np.asarray(g.ra), np.asarray(g.dec), np.asarray(g.z)))
    lens = dict(zip(("ra", "dec", "z"), (np.concatenate(p) for p in zip(*parts))))
    return Sky(lens, sigma, zs, kappa)

