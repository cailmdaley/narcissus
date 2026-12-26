"""Quasars behind lens galaxies on one lightcone, as three surveys would report them, with a switch for every effect.

Matter fills lognormal shells at 0.10 < z < 0.35. Lens galaxies trace it, and the same surface density magnifies the
quasars (`Sigma / Sigma_crit`), dims and reddens them (`galaxies.dust`), and brings the neighbor light that `response.py`
measured from drawn pixels. Quasars have the magnitudes, colors and redshifts of real ones in each survey. A survey then keeps what passes its magnitude limit.

`Lightcone.magnitudes(survey, **switches)` returns the observed magnitudes and the selection. The random numbers don't depend
on the switches, so the difference between two calls isolates an effect. Narcissus only simulates: the estimator that turns
these magnitudes into a dust measurement is the one used on the data, in calumhrmurray/spherex-allsky.
"""

from __future__ import annotations

import json
from pathlib import Path

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

from narcissus.cosmology import theory
from narcissus.fields import lognormal, sht
from narcissus.galaxies import clustering, dust, population

HERE = Path(__file__).parent
WAVELENGTH = {
    "Legacy": dict(g=0.477, r=0.638, z=0.918, W1=3.368), "SDSS": dict(g=0.468, r=0.616, i=0.748, z=0.893),
    "Gaia": dict(bp=0.504, rp=0.762, G=0.622),
}
LIMIT = {"Legacy": ("r", 22.8), "SDSS": ("r", 21.5), "Gaia": ("G", 20.4 + 0.1136)}
KEY = {"Legacy": ("legacy_grzW1", "legacy_z"), "SDSS": ("sdss_griz", "sdss_z"), "Gaia": ("gaia_bprpG", "gaia_z")}
LIGHT = {"Legacy": "Legacy south", "SDSS": "SDSS", "Gaia": "Gaia"}
SWITCHES = dict(magnification=False, dust=False, light=False, sky=False, galactic_map=False, zero_point=False)


class Lightcone:
    """One realization; `gamma` is A_V in mag per solar mass per pc^2 of matter, `light_scale` multiplies the neighbor light."""

    def __init__(self, seed=0, nside=1024, n_lens=4_000_000, n_quasar=1_500_000, bias=1.3, gamma=0.5e-3 / 3.59, light_scale=2.0, nthreads=2):
        self.gamma, self.light_scale = gamma, light_scale
        k = jax.random.split(jax.random.key(seed), 5)
        rng = self.rng = np.random.default_rng(seed)
        self.cosmo = cosmo = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.676, sigma_8=0.81, A_s=None)
        self.shells = shells = theory.tophat_windows(np.linspace(0.10, 0.35, 6))
        lmax = 2 * nside
        cls = theory.shell_cls_from_pk(cosmo, shells, lmax, theory.nonlinear_matter_power, method="limber")
        lat = jax.random.normal(k[0], (len(shells), 2 * sht.nalm(lmax) - (lmax + 1)))
        delta = np.asarray(lognormal.lognormal_shells(cls, lat, nside, lmax=lmax, ncorr=1, nthreads=nthreads))
        zg = np.linspace(0.10, 0.35, 51)
        lens = clustering.sample_galaxies(delta, shells, zg, zg**2, ngal=n_lens / clustering.ARCMIN2_SPHERE, key=k[1], bias=bias, nthreads=nthreads)
        self.lens = dict(ra=np.asarray(lens.ra), dec=np.asarray(lens.dec), z=np.asarray(lens.z))
        # Excess surface density of each shell in front of each quasar.
        self.ra, self.dec = rng.uniform(0, 360, n_quasar), np.degrees(np.arcsin(rng.uniform(-1, 1, n_quasar)))
        pix = hp.ang2pix(nside, self.ra, self.dec, lonlat=True)
        column = np.asarray(dust.shell_extinction(jnp.zeros((len(shells), 1)), shells, cosmo, dust.HaloDust(1.0)))[:, 0]
        self.zs = np.array([float(s.zeff) for s in shells])
        self.sigma = np.stack([c * d[pix] for c, d in zip(column, delta)])  # Msun / pc^2
        self.comoving = self.sigma / column[:, None] * np.array([self._chi(s.za[-1]) - self._chi(s.za[0]) for s in shells])[:, None]
        self.error_field = self._error_map(nside)
        self.quasars = population.sed_tables(["decam2014-r"], z_max=5.0, dz=0.01)

    def _chi(self, z):
        return float(theory.comoving_distance(self.cosmo, jnp.asarray(z)))

    def _error_map(self, nside):
        """Zero-point errors with the correlation measured for Legacy colors: 12 mmag rms, on 0.1 and 2 degrees."""
        ell = np.arange(2 * nside + 1)
        out = 0
        for var, scale in ((120.0, 0.1), (150.0, 2.0)):
            c = np.exp(-0.5 * (ell * np.radians(scale)) ** 2)
            c *= var / np.sum((2 * ell + 1) * c / (4 * np.pi))
            np.random.seed(int(self.rng.integers(2**31)))
            out = out + hp.synfast(c, nside, new=True)
        return 1e-3 * out

    def intrinsic(self, survey, counts="observed"):
        """Redshift and magnitudes of each quasar.

        `counts="observed"` draws whole quasars from the survey, so that its incompleteness near the limit is kept.
        `"luminosity function"` takes the brightness from `galaxies.population` and only the colors from quasars of similar
        redshift and brightness, as if the survey were complete to its limit. The truth lies between the two.
        """
        lib = np.load(HERE / "quasar_magnitudes.npz")
        real, zr = lib[KEY[survey][0]].astype(float), lib[KEY[survey][1]].astype(float)
        n = len(self.ra)
        rng = np.random.default_rng(3)
        if counts == "observed":
            j = rng.choice(np.flatnonzero(zr < 3.5), n)  # beyond, too few to redraw
            return zr[j], real[j]
        ref, lim = LIMIT[survey]
        i = list(WAVELENGTH[survey]).index(ref)
        area = n / 5.0  # deg^2: more than n quasars at any of the limits used here
        cat = population._sample_quasars_in_area(population.default_params().quasars, self.quasars, area, jax.random.key(7), lim + 0.3, 0)
        z, m = cat[2], 22.5 - 2.5 * np.log10(cat[4][:, 0])
        keep = rng.choice(np.flatnonzero((z > 0.8) & (z < 4) & (m > 16)), n, replace=False)
        z, m = z[keep], m[keep]
        _, j = cKDTree(np.column_stack([zr / 0.1, real[:, i] / 0.3])).query(np.column_stack([z / 0.1, m / 0.3]), k=8)
        j = j[np.arange(n), rng.integers(0, 8, n)]
        return z, m[:, None] + real[j] - real[j, i][:, None]

    def shifts(self, survey, z, **on):
        """Change of each band in magnitudes from the effects switched on."""
        on = SWITCHES | on
        lam = np.array(list(WAVELENGTH[survey].values()))
        bands = list(WAVELENGTH[survey])
        out = np.zeros((len(self.ra), len(lam)))
        if on["magnification"]:
            c2_4pig = 1.66289e6  # c^2 / (4 pi G) in Msun / pc^2 * Mpc
            chi_s = np.interp(z, np.linspace(0, 5, 201), np.asarray(theory.comoving_distance(self.cosmo, jnp.linspace(0, 5, 201))))
            kappa = sum(s / c2_4pig * self._chi(zl) / (1 + zl) * np.clip(1 - self._chi(zl) / chi_s, 0, 1) for s, zl in zip(self.sigma, self.zs))
            out -= 2.5 * np.log10(1 / (1 - kappa) ** 2)[:, None]
        if on["dust"]:
            for s, zl in zip(self.sigma, self.zs):
                out += (self.gamma * s)[:, None] * np.asarray(dust.extinction_curve(lam / (1 + zl)))
        if on["light"]:
            r = json.loads((HERE.parent / "results" / "quasar_photometry_response.json").read_text())[LIGHT[survey]][0]["band_mmag"]
            per = np.array([r[b][0] if b in r else 0.0 for b in bands]) * 1e-3 * self.light_scale / 57.9
            out += self.comoving.sum(0)[:, None] * per
        if on["sky"]:
            r = json.loads((HERE.parent / "results" / "quasar_photometry_sky.json").read_text())[LIGHT[survey]]["bands"]
            per = np.array([r[b]["mmag"] if b in r else 0.0 for b in bands]) * 1e-3 * self.light_scale / 57.9
            out += self.comoving.sum(0)[:, None] * per
        if on["galactic_map"]:
            # Galaxies in the SFD map: too much is dereddened behind them. 0.15 mmag of A_V-equivalent g-z at 3.59 Msun / pc^2.
            ebv = 0.15e-3 * 0.888 / 2.003 / 3.59 * self.sigma.sum(0)
            k = dict(g=3.21, r=2.17, i=1.70, z=1.21, W1=0.18, bp=2.90, rp=1.75, G=2.36)
            out -= ebv[:, None] * np.array([k[b] for b in bands])
        if on["zero_point"] and survey == "Legacy":
            nside = hp.npix2nside(len(self.error_field))
            out[:, bands.index("z")] += self.error_field[hp.ang2pix(nside, self.ra, self.dec, lonlat=True)]
        return out

    def lens_weight(self, zero_point=False, response=-0.87):
        """Weights that make the lens counts follow the z-band zero-point error, `dlnN = response * error`."""
        if not zero_point:
            return np.ones(len(self.lens["ra"]))
        nside = hp.npix2nside(len(self.error_field))
        return 1 + response * self.error_field[hp.ang2pix(nside, self.lens["ra"], self.lens["dec"], lonlat=True)]

    def magnitudes(self, survey, z, intrinsic, **on):
        m = intrinsic + self.shifts(survey, z, **on)
        ref, lim = LIMIT[survey]
        return m, m[:, list(WAVELENGTH[survey]).index(ref)] < lim
