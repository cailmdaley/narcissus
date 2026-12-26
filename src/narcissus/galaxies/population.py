"""Galaxy, star and quasar populations with multi-band photometry, noise and spectroscopic selection.

The population model assigns the properties a survey measures to the objects on a lightcone:

- **Galaxies** in two populations, blue (index 0) and red (index 1). Each has a Schechter
  luminosity function in rest-frame B-band absolute magnitude whose characteristic magnitude
  and normalisation evolve with redshift; a spectral energy distribution (SED) mixing the five
  Blanton & Roweis (2007) templates with Dirichlet-distributed light fractions whose mean
  evolves with redshift; a lognormal half-light radius that scales with luminosity and
  redshift; a lognormal Sérsic index and a Beta-distributed ellipticity.
- **Stars** along the Pickles (1998) solar-metallicity main sequence (A0 V to M6 V), in two
  components, each with power-law magnitude counts and a Gaussian distribution of spectral type.
- **Quasars** with the Palanque-Delabrouille et al. (2016) pure-luminosity-evolution
  luminosity function and the Selsing et al. (2016) composite spectrum.

Band fluxes are integrals of the redshifted spectra, with Madau (1995) intergalactic
absorption, through the bandpass curves; `sed_tables` tabulates them once on a redshift grid.
`observe` adds photometric noise and a measured radius given survey depth and seeing;
`spectroscopic_selection` gives the probability that a spectroscopic survey targets an object
and secures its redshift. `galaxy_log_density` and `star_log_density` are the population
densities in their latent variables. They are differentiable in every parameter, which lets
`fit` tune the model to observed distributions by gradient descent on importance-weighted
histograms.

Conventions: magnitudes are AB; fluxes are in nanomaggies (``m = 22.5 - 2.5 log10 f``);
sizes are circularised half-light radii in arcsec; ellipticities are shear-type,
``|e| = (1 - q) / (1 + q)``; the cosmology is flat LambdaCDM, fixed in `sed_tables`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache, partial
import math
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, NamedTuple, Sequence

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln
import numpy as np

from ..contracts.truth import Spin2Convention

if TYPE_CHECKING:
    from ..contracts.truth import TruthCatalog

__all__ = [
    "bandpass_names",
    "SedTables",
    "sed_tables",
    "GalaxyParams",
    "StarParams",
    "QuasarParams",
    "PopulationParams",
    "default_params",
    "galaxy_nz",
    "GalaxyProperties",
    "sample_galaxy_properties",
    "Population",
    "sample_population",
    "NoiseModel",
    "Observation",
    "observe",
    "SpectroscopicSelection",
    "spectroscopic_selection",
    "galaxy_log_density",
    "star_log_density",
    "fit",
    "SersicMorphology",
    "sersic_morphology",
    "truth_catalog",
]

_LIBRARY = Path(__file__).parent / "data" / "population_seds.npz"
_HUBBLE_DISTANCE_H = 2997.92458  # c / (100 km/s/Mpc) in Mpc
_ARCMIN2_PER_SR = (180.0 * 60.0 / math.pi) ** 2
_ARCSEC_PER_RADIAN = 180.0 * 3600.0 / math.pi
_N_QUANTILES = 256
_GALAXY_ABS_MAG_RANGE = (-26.0, -12.0)
_QUASAR_ABS_MAG_RANGE = (-30.0, -20.0)
_STAR_MAG_BRIGHT = 14.0
_SED_REDSHIFTS = (0.0, 3.0)
_SED_PIVOT_ABS_MAG = -20.0
_QUASAR_PIVOT_REDSHIFT = 2.2
# @sc [decision:galaxies_and_survey.galaxy_population_morphology]
_ELLIPTICITY_MAX = 0.98
# @sc [decision:galaxies_and_survey.galaxy_population_morphology]
_SERSIC_RANGE = (0.3, 6.0)
_GALAXY_REFERENCE_BAND = "bessell-B"
_STAR_REFERENCE_BAND = "bessell-V"
_QUASAR_REFERENCE_BAND = "sdss2010-g"
_OBJECT_TYPE_GALAXY = 0
_OBJECT_TYPE_STAR = 1
_OBJECT_TYPE_QUASAR = 2
_LN10 = math.log(10.0)


# ---------------------------------------------------------------------------
# Spectral library and band-flux tables
# ---------------------------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class SedTables:
    """Band fluxes of the spectral templates, tabulated on a uniform redshift grid.

    Attributes
    ----------
    z
        Redshift grid, shape ``(Z,)``, uniform with spacing ``z[0]``.
    distance_modulus
        ``5 log10(D_L / 10 pc)``, shape ``(Z,)``.
    angular_diameter_distance
        Angular diameter distance in Mpc, shape ``(Z,)``.
    dvdz
        Comoving volume per unit redshift per arcmin^2, in Mpc^3, shape ``(Z,)``.
    galaxy
        Band flux in maggies of each galaxy template per unit rest-frame B-band luminosity,
        including the ``(1 + z)`` bandwidth factor and intergalactic absorption, shape
        ``(T, Z, B)``. A galaxy of absolute magnitude ``M_B`` and light fractions ``f``
        has flux ``10**(-0.4 (M_B + distance_modulus)) * sum_t f_t galaxy[t, :, b]``.
    star
        Colours ``m_b - m_V`` of the stellar templates, shape ``(K, B)``.
    quasar
        Band flux of the quasar composite per unit luminosity, such that a quasar of absolute
        magnitude ``M_g(z=2)`` has flux ``10**(-0.4 (M + distance_modulus)) * quasar[:, b]``,
        shape ``(Z, B)``.
    bands
        Bandpass names, length ``B``.
    """

    z: jax.Array
    distance_modulus: jax.Array
    angular_diameter_distance: jax.Array
    dvdz: jax.Array
    galaxy: jax.Array
    star: jax.Array
    quasar: jax.Array
    bands: tuple[str, ...] = field(metadata=dict(static=True))


def bandpass_names() -> tuple[str, ...]:
    """Names of the bandpass curves shipped with the spectral library.

    The curves come from ``speclite``: ``cfht_megacam-{u,ustar,g,r,i,z}``,
    ``hsc2017-{g,r,r2,i,i2,z,y}``, ``panstarrs-{g,r,i,z,y,w}``, ``decam2014-{u,g,r,i,z,Y}``,
    ``sdss2010-{u,g,r,i,z}``, ``lsst2023-{u,g,r,i,z,y}``, ``Euclid-{VIS,Y,J,H}`` and
    ``bessell-{U,B,V,R,I}``.
    """
    return tuple(str(n) for n in _library()["bandpass_names"])


def sed_tables(
    bands: Sequence[str | tuple[np.ndarray, np.ndarray]],
    *,
    z_max: float = 6.0,
    dz: float = 0.002,
    omega_m: float = 0.3,
    h: float = 0.7,
    galaxy_templates: tuple[np.ndarray, np.ndarray] | None = None,
) -> SedTables:
    """Tabulate the band fluxes of every template on a redshift grid.

    Parameters
    ----------
    bands
        Bandpasses: names from `bandpass_names`, or ``(wavelength, response)`` pairs with
        wavelength in Angstrom (named ``"custom-<i>"``).
    z_max, dz
        Redshift grid ``dz, 2 dz, ..., z_max``.
    omega_m, h
        Flat LambdaCDM matter density and Hubble parameter.
    galaxy_templates
        Galaxy spectra to use instead of the five shipped ones: rest-frame wavelength in Angstrom,
        shape ``(L,)``, and ``f_lambda`` in any unit, shape ``(T, L)``. ``T`` must match the last
        axis of ``GalaxyParams.sed_logits``.

    Returns
    -------
    SedTables
        Not differentiable (NumPy integration); every downstream function is.
    """
    lib = _library()
    z = dz * np.arange(1, int(round(z_max / dz)) + 1)
    z0 = np.concatenate([[0.0], z])
    inv_e = 1.0 / np.sqrt(omega_m * (1.0 + z0) ** 3 + 1.0 - omega_m)
    hubble = _HUBBLE_DISTANCE_H / h
    dc = hubble * np.cumsum(np.concatenate([[0.0], 0.5 * (inv_e[1:] + inv_e[:-1]) * dz]))[1:]
    distance_modulus = 5.0 * np.log10((1.0 + z) * dc * 1e5)
    dvdz = hubble * dc**2 * inv_e[1:] / _ARCMIN2_PER_SR

    curves = [_bandpass(b) for b in bands]
    names = tuple(b if isinstance(b, str) else f"custom-{i}" for i, b in enumerate(bands))

    if galaxy_templates is None:
        galaxy_templates = lib["galaxy_wavelength"], lib["galaxy_templates"]
    gal_wave, gal_flam = (np.asarray(a, dtype=np.float64) for a in galaxy_templates)
    gal_fnu = gal_flam * gal_wave**2
    ref = _band_mean(gal_wave, gal_fnu, _bandpass(_GALAXY_REFERENCE_BAND), np.zeros(1), igm=False)[:, 0]
    galaxy = np.stack(
        [(1.0 + z) * _band_mean(gal_wave, gal_fnu, c, z) for c in curves], axis=-1
    ) / ref[:, None, None]

    star_wave = lib["star_wavelength"].astype(np.float64)
    star_fnu = lib["star_templates"].astype(np.float64) * star_wave**2
    v = _band_mean(star_wave, star_fnu, _bandpass(_STAR_REFERENCE_BAND), np.zeros(1), igm=False)
    star = np.concatenate(
        [-2.5 * np.log10(_band_mean(star_wave, star_fnu, c, np.zeros(1), igm=False) / v) for c in curves],
        axis=1,
    )

    q_wave = lib["quasar_wavelength"].astype(np.float64)
    q_fnu = (lib["quasar_template"].astype(np.float64) * q_wave**2)[None]
    q_ref = 3.0 * _band_mean(q_wave, q_fnu, _bandpass(_QUASAR_REFERENCE_BAND), np.array([2.0]))[0, 0]
    quasar = np.stack([(1.0 + z) * _band_mean(q_wave, q_fnu, c, z)[0] for c in curves], axis=-1) / q_ref

    return SedTables(
        z=jnp.asarray(z),
        distance_modulus=jnp.asarray(distance_modulus),
        angular_diameter_distance=jnp.asarray(dc / (1.0 + z)),
        dvdz=jnp.asarray(dvdz),
        galaxy=jnp.asarray(galaxy),
        star=jnp.asarray(star),
        quasar=jnp.asarray(quasar),
        bands=names,
    )


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


class GalaxyParams(NamedTuple):
    """Galaxy population parameters; every field has a leading axis of length 2 (blue, red).

    Luminosity function (Schechter, rest-frame B band, AB), per unit absolute magnitude:
    ``phi(M, z) = 0.4 ln10 phi*(z) x**(alpha + 1) exp(-x)``, ``x = 10**(0.4 (M*(z) - M))``,
    ``M*(z) = m_star + m_star_slope log10(1 + min(z, z_const))``,
    ``phi*(z) = 10**log10_phi_star exp(phi_star_exp z)`` in Mpc^-3 mag^-1.

    SED: light fractions ``f`` of the five templates in the rest-frame B band follow a
    Dirichlet distribution with mean ``softmax(sed_logits + sed_logits_slope (M + 20))`` and total
    concentration ``exp(log_sed_concentration)``. ``sed_logits`` and ``log_sed_concentration`` are
    interpolated linearly between their columns at the redshifts ``sed_redshifts`` (increasing, any
    number ``K >= 2``) and held fixed beyond.

    Size: ``ln r50 = log_r50 + r50_slope (M + 20) + r50_evolution ln(1 + z)`` with Gaussian
    scatter ``r50_scatter``, ``r50`` the physical half-light radius in kpc.

    Morphology: ``ln n`` Gaussian around ``ln sersic_median`` with scatter ``sersic_scatter``,
    clipped to [0.3, 6]; ``|e| / 0.98`` Beta-distributed with mode ``ellipticity_mode`` and
    concentration ``ellipticity_concentration`` (``a + b``), position angle uniform.
    """

    m_star: jax.Array
    m_star_slope: jax.Array
    z_const: jax.Array
    log10_phi_star: jax.Array
    phi_star_exp: jax.Array
    alpha: jax.Array
    sed_logits: jax.Array  # (2, K, T): population, redshift, template
    log_sed_concentration: jax.Array  # (2, K)
    log_r50: jax.Array
    r50_slope: jax.Array
    r50_evolution: jax.Array
    r50_scatter: jax.Array
    sersic_median: jax.Array
    sersic_scatter: jax.Array
    ellipticity_mode: jax.Array
    ellipticity_concentration: jax.Array
    sed_redshifts: jax.Array | tuple[float, ...] = _SED_REDSHIFTS  # (K,)
    sed_logits_slope: jax.Array | float = 0.0  # (2, T), per magnitude


class StarParams(NamedTuple):
    """Stellar population parameters; every field has a leading axis of length 2 (components).

    Counts per deg^2 per V magnitude: ``10**(log10_density + count_slope (V - 20))``.
    Spectral type: a latent ``u ~ N(type_mean, type_scatter)`` maps to the position
    ``(K - 1) / (1 + exp(-u))`` along the main sequence A0 V (0) to M6 V (``K - 1``), between
    whose templates colours are interpolated linearly.
    """

    log10_density: jax.Array
    count_slope: jax.Array
    type_mean: jax.Array
    type_scatter: jax.Array


class QuasarParams(NamedTuple):
    """Double power-law quasar luminosity function in ``M_g(z=2)`` (Palanque-Delabrouille+16 PLE).

    ``phi = 10**log10_phi_star / (10**(0.4 (alpha + 1) (M - M*)) + 10**(0.4 (beta + 1) (M - M*)))``,
    ``M*(z) = m_star - 2.5 (k1 (z - 2.2) + k2 (z - 2.2)**2)``; ``alpha``, ``beta``, ``k1``,
    ``k2`` have length 2 (below, above ``z = 2.2``).
    """

    log10_phi_star: jax.Array
    m_star: jax.Array
    alpha: jax.Array
    beta: jax.Array
    k1: jax.Array
    k2: jax.Array


class PopulationParams(NamedTuple):
    """All population parameters: galaxies, stars and quasars."""

    galaxies: GalaxyParams
    stars: StarParams
    quasars: QuasarParams


def default_params() -> PopulationParams:
    """Parameters tuned to UNIONS DR6 photometry and its spectroscopic subsample.

    See ``docs/tools/population.md`` for how they were obtained and how well they reproduce
    the data. Luminosity-function evolution beyond the data's reach (``z_const``) follows the
    GalSBI Fischbacher et al. (2025) posterior; quasars follow Palanque-Delabrouille et al. (2016).
    """
    p = _DEFAULTS
    return PopulationParams(
        galaxies=GalaxyParams(**{k: jnp.asarray(v) for k, v in p["galaxies"].items()}),
        stars=StarParams(**{k: jnp.asarray(v) for k, v in p["stars"].items()}),
        quasars=QuasarParams(**{k: jnp.asarray(v) for k, v in p["quasars"].items()}),
    )


# ---------------------------------------------------------------------------
# Galaxy redshift distribution and properties
# ---------------------------------------------------------------------------


def galaxy_nz(
    params: GalaxyParams,
    tables: SedTables,
    *,
    mag_limit: float,
    band: str,
) -> jax.Array:
    """Redshift distribution of galaxies that can be brighter than ``mag_limit``.

    Integrates the luminosity function from ``M_B = -26`` to the faintest absolute magnitude
    at which a galaxy of the most favourable SED is still brighter than ``mag_limit`` in
    ``band`` (capped at ``M_B = -12``). The result is complete to ``mag_limit``; it also
    contains fainter galaxies whose SED is less favourable.

    Parameters
    ----------
    params
        Galaxy parameters.
    tables
        Band-flux tables containing ``band``.
    mag_limit
        Apparent AB magnitude limit.
    band
        Bandpass name in ``tables.bands``.

    Returns
    -------
    jax.Array
        ``dN/dz`` in arcmin^-2 per unit redshift on ``tables.z``, shape ``(2, Z)`` (blue, red).
        Pass each row with ``tables.z`` to `narcissus.galaxies.clustering.sample_galaxies`. Differentiable
        in ``params`` and ``mag_limit``.
    """
    density, _ = _galaxy_abs_mag_tables(params, tables, mag_limit, tables.bands.index(band))
    return density * tables.dvdz[None]


class GalaxyProperties(NamedTuple):
    """Per-galaxy properties drawn by `sample_galaxy_properties` (``N`` galaxies, ``B`` bands).

    Attributes
    ----------
    abs_mag
        Rest-frame B-band AB absolute magnitude, ``(N,)``.
    log_sed
        Natural log of the template light fractions, ``(N, T)``.
    flux
        Noise-free band fluxes in nanomaggies, before lensing magnification, ``(N, B)``.
    log_r50
        Natural log of the physical half-light radius in kpc, ``(N,)``.
    hlr
        Circularised half-light radius in arcsec, ``(N,)``.
    sersic_n
        Sérsic index, ``(N,)``.
    e1, e2
        Intrinsic shear-type ellipticity components, ``(N,)``.
    """

    abs_mag: jax.Array
    log_sed: jax.Array
    flux: jax.Array
    log_r50: jax.Array
    hlr: jax.Array
    sersic_n: jax.Array
    e1: jax.Array
    e2: jax.Array


def sample_galaxy_properties(
    params: GalaxyParams,
    tables: SedTables,
    z: jax.Array,
    population: jax.Array,
    key: jax.Array,
    *,
    mag_limit: float,
    band: str,
) -> GalaxyProperties:
    """Draw luminosity, SED, fluxes, size and shape for galaxies at given redshifts.

    The absolute magnitude is drawn from the luminosity function at each galaxy's redshift,
    truncated as in `galaxy_nz`, so that galaxies whose redshifts were drawn from
    ``galaxy_nz(...)[population]`` form a complete sample to ``mag_limit``.

    Parameters
    ----------
    params
        Galaxy parameters.
    tables
        Band-flux tables.
    z
        True redshifts, shape ``(N,)``, within ``tables.z``.
    population
        0 for blue, 1 for red, shape ``(N,)``.
    key
        JAX PRNG key.
    mag_limit, band
        As in `galaxy_nz`.

    Returns
    -------
    GalaxyProperties
        Differentiable in ``params`` by reparameterisation (pathwise for every continuous
        property; the inverse luminosity-function CDF and the Dirichlet and Beta draws have
        implicit gradients).
    """
    return _sample_galaxy_properties(
        params, tables, jnp.asarray(z), jnp.asarray(population), key, jnp.asarray(mag_limit),
        tables.bands.index(band),
    )


@partial(jax.jit, static_argnums=(6,))
def _sample_galaxy_properties(params, tables, z, population, key, mag_limit, band_index):
    _, quantiles = _galaxy_abs_mag_tables(params, tables, mag_limit, band_index)
    k_m, k_sed, k_r, k_n, k_e, k_phi = jax.random.split(key, 6)
    iz, frac = _grid_position(tables, z)
    abs_mag = _draw_from_quantiles(quantiles, population, jnp.rint(iz + frac).astype(int), k_m)

    log_alpha = _log_dirichlet_alpha(params, z, abs_mag)[population, jnp.arange(z.shape[0])]
    log_gamma = jax.random.loggamma(k_sed, jnp.exp(log_alpha))
    log_sed = log_gamma - jax.scipy.special.logsumexp(log_gamma, axis=-1, keepdims=True)

    flux = _galaxy_flux(tables, z, abs_mag, log_sed)
    mu, sigma = _log_r50_moments(params, z, abs_mag, population)
    log_r50 = mu + sigma * jax.random.normal(k_r, z.shape)
    hlr = _hlr_arcsec(tables, z, log_r50)

    ln_n = jnp.log(params.sersic_median[population]) + params.sersic_scatter[population] * jax.random.normal(k_n, z.shape)
    sersic_n = jnp.clip(jnp.exp(ln_n), *_SERSIC_RANGE)

    mode = params.ellipticity_mode[population]
    conc = params.ellipticity_concentration[population]
    a = 1.0 + mode * (conc - 2.0)
    e_abs = _ELLIPTICITY_MAX * jax.random.beta(k_e, a, conc - a)
    phi = jax.random.uniform(k_phi, z.shape, maxval=jnp.pi)
    return GalaxyProperties(
        abs_mag=abs_mag,
        log_sed=log_sed,
        flux=flux,
        log_r50=log_r50,
        hlr=hlr,
        sersic_n=sersic_n,
        e1=e_abs * jnp.cos(2.0 * phi),
        e2=e_abs * jnp.sin(2.0 * phi),
    )


# ---------------------------------------------------------------------------
# Whole populations over an area
# ---------------------------------------------------------------------------


class Population(NamedTuple):
    """An unclustered population of galaxies, stars and quasars over an area (``N`` objects).

    Attributes
    ----------
    object_type
        `narcissus.contracts.truth.ObjectType` code, ``(N,)``.
    population
        0 blue galaxy, 1 red galaxy, -1 otherwise, ``(N,)``.
    z
        True redshift (0 for stars), ``(N,)``.
    abs_mag
        Galaxies: rest-frame B-band absolute magnitude; quasars: ``M_g(z=2)``; stars:
        apparent V magnitude. ``(N,)``.
    flux
        Noise-free band fluxes in nanomaggies, ``(N, B)``.
    hlr, sersic_n, e1, e2
        Galaxy morphology; zero for point sources. ``(N,)``.
    log_sed, log_r50
        Galaxy latent variables (zero for point sources), ``(N, T)`` and ``(N,)``.
    star_type
        Latent spectral-type variable ``u`` of stars (zero otherwise), ``(N,)``.
    """

    object_type: np.ndarray
    population: np.ndarray
    z: np.ndarray
    abs_mag: np.ndarray
    flux: np.ndarray
    hlr: np.ndarray
    sersic_n: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    log_sed: np.ndarray
    log_r50: np.ndarray
    star_type: np.ndarray


def sample_population(
    params: PopulationParams,
    tables: SedTables,
    area: float,
    key: jax.Array,
    *,
    mag_limit: float,
    band: str,
) -> Population:
    """Draw every galaxy, star and quasar over ``area`` deg^2 that can be brighter than ``mag_limit``.

    Counts are Poisson; redshifts follow `galaxy_nz` (galaxies) and the quasar luminosity
    function; galaxies are complete to ``mag_limit`` in ``band`` and include fainter ones (see
    `galaxy_nz`); stars and quasars are cut at ``mag_limit``. Positions are not drawn: for
    clustered galaxies, draw redshifts with `narcissus.galaxies.clustering.sample_galaxies` from
    `galaxy_nz` and call `sample_galaxy_properties`.

    Parameters
    ----------
    params
        Population parameters.
    tables
        Band-flux tables.
    area
        Sky area in deg^2.
    key
        JAX PRNG key.
    mag_limit, band
        Apparent magnitude limit and the bandpass it applies in.

    Returns
    -------
    Population
        NumPy arrays. Not differentiable (Poisson counts); use `galaxy_log_density` and
        `star_log_density` for gradients.
    """
    b = tables.bands.index(band)
    k_gal, k_star, k_qso = jax.random.split(key, 3)
    parts = [
        _sample_galaxies_in_area(params.galaxies, tables, area, k_gal, mag_limit, b),
        _sample_stars_in_area(params.stars, tables, area, k_star, mag_limit, b),
        _sample_quasars_in_area(params.quasars, tables, area, k_qso, mag_limit, b),
    ]
    return Population(*(np.concatenate([np.asarray(p[i]) for p in parts]) for i in range(len(Population._fields))))


# ---------------------------------------------------------------------------
# Observation: photometric noise, measured radius
# ---------------------------------------------------------------------------


class NoiseModel(NamedTuple):
    """Aperture photometry, photometric noise and measured radius of a survey (``B`` bands).

    Fluxes are measured in a Gaussian aperture that adapts to the object, as in GAaP
    photometry: an object of Gaussian-equivalent width ``s = hlr / 1.1774`` is measured with
    a weight of width ``sqrt(s**2 + aperture**2)``, which recovers the fraction
    ``(1 + x) / (1 + 2 x)``, ``x = (s / aperture)**2``, of its total flux (``aperture = inf``
    gives total fluxes). The flux error is
    ``sigma**2 = (sky_noise d)**2 (1 + x) + poisson_scale max(F, 0)`` for measured flux ``F``,
    with ``d = exp(depth_scatter g)``, ``g ~ N(0, 1)``, the variation of depth across the
    footprint. Fields may be arrays broadcastable to ``(N, B)``, e.g. per-object depths drawn
    from a depth map.

    The measured radius is ``radius_scale sqrt(hlr**2 + p**2) exp(radius_noise g' / sqrt(1 + snr**2))``,
    with ``p = psf_hlr exp(psf_scatter g'')`` the PSF half-light radius and ``snr`` the measured
    signal-to-noise ratio in the detection band.
    """

    sky_noise: jax.Array
    aperture: jax.Array
    poisson_scale: jax.Array
    depth_scatter: jax.Array
    psf_hlr: jax.Array
    psf_scatter: jax.Array
    radius_scale: jax.Array
    radius_noise: jax.Array


class Observation(NamedTuple):
    """Measured photometry: ``flux`` and ``flux_err`` in nanomaggies ``(N, B)``, ``radius`` in arcsec ``(N,)``."""

    flux: jax.Array
    flux_err: jax.Array
    radius: jax.Array


@partial(jax.jit, static_argnames=("detection_band",))
def observe(
    flux: jax.Array,
    hlr: jax.Array,
    key: jax.Array,
    noise: NoiseModel,
    *,
    detection_band: int,
) -> Observation:
    """Measure aperture fluxes with noise, and a radius.

    Parameters
    ----------
    flux
        True fluxes in nanomaggies (after any magnification), shape ``(N, B)``.
    hlr
        True half-light radii in arcsec (0 for point sources), shape ``(N,)``.
    key
        JAX PRNG key.
    noise
        Survey noise model.
    detection_band
        Index of the band whose signal-to-noise ratio sets the radius error.

    Returns
    -------
    Observation
        Measured fluxes (which can be negative), their 1-sigma errors and the measured radius.
        Differentiable in ``flux``, ``hlr`` and ``noise`` (pathwise).
    """
    k_depth, k_flux, k_psf, k_rad = jax.random.split(key, 4)
    x = (hlr[:, None] / (1.1774 * noise.aperture)) ** 2
    measured = flux * (1.0 + x) / (1.0 + 2.0 * x)
    depth = jnp.exp(noise.depth_scatter * jax.random.normal(k_depth, flux.shape))
    err = jnp.sqrt((noise.sky_noise * depth) ** 2 * (1.0 + x) + noise.poisson_scale * jnp.maximum(measured, 0.0))
    flux_obs = measured + err * jax.random.normal(k_flux, flux.shape)
    snr = flux_obs[:, detection_band] / err[:, detection_band]
    psf = noise.psf_hlr * jnp.exp(noise.psf_scatter * jax.random.normal(k_psf, hlr.shape))
    scatter = noise.radius_noise * jax.random.normal(k_rad, hlr.shape) / jnp.sqrt(1.0 + snr**2)
    radius = noise.radius_scale * jnp.sqrt(hlr**2 + psf**2) * jnp.exp(scatter)
    return Observation(flux=flux_obs, flux_err=err, radius=radius)


# ---------------------------------------------------------------------------
# Spectroscopic selection
# ---------------------------------------------------------------------------


class SpectroscopicSelection(NamedTuple):
    """Spectroscopic targeting and redshift success as ``K`` overlapping programmes.

    Programme ``k`` targets an object with probability
    ``sigmoid(logit_rate_k) S((mag_limit_k - m_k) / softness) S((colour_weight_k . c - colour_threshold_k) / softness)``,
    with ``m_k`` the magnitude in the programme's band, ``c`` the ``B - 1`` adjacent colours
    and ``S`` the logistic function. An object is targeted if any programme targets it, and its
    redshift is secured with probability ``S((z_max - z) / z_softness)``.
    """

    mag_limit: jax.Array
    colour_weight: jax.Array
    colour_threshold: jax.Array
    logit_rate: jax.Array
    z_max: jax.Array
    softness: jax.Array
    z_softness: jax.Array


def spectroscopic_selection(
    mag: jax.Array,
    z: jax.Array,
    selection: SpectroscopicSelection,
    *,
    programme_bands: Sequence[int],
) -> jax.Array:
    """Probability that each object is targeted and gets a secure spectroscopic redshift.

    Parameters
    ----------
    mag
        Measured AB magnitudes, shape ``(N, B)``.
    z
        True redshifts, shape ``(N,)``.
    selection
        Selection parameters with ``K`` programmes.
    programme_bands
        Band index of each programme's magnitude limit, length ``K``.

    Returns
    -------
    jax.Array
        Probabilities in [0, 1], shape ``(N,)``. Differentiable in ``mag`` and ``selection``.
    """
    colours = mag[:, :-1] - mag[:, 1:]
    m = mag[:, jnp.asarray(programme_bands)]
    s = selection
    log_p = (
        jax.nn.log_sigmoid(s.logit_rate)
        + jax.nn.log_sigmoid((s.mag_limit - m) / s.softness)
        + jax.nn.log_sigmoid((colours @ s.colour_weight.T - s.colour_threshold) / s.softness)
    )
    targeted = -jnp.expm1(jnp.sum(jnp.log1p(-jnp.exp(log_p) * (1.0 - 1e-12)), axis=-1))
    return targeted * jax.nn.sigmoid((s.z_max - z) / s.z_softness)


# ---------------------------------------------------------------------------
# Densities and tuning
# ---------------------------------------------------------------------------


def galaxy_log_density(
    params: GalaxyParams,
    tables: SedTables,
    z: jax.Array,
    abs_mag: jax.Array,
    log_sed: jax.Array,
    log_r50: jax.Array,
    population: jax.Array,
) -> jax.Array:
    """Log number density of galaxies in their latent variables.

    The density is per arcmin^2, per unit redshift, per unit absolute magnitude, per unit
    volume of the light-fraction simplex and per unit ``ln r50``:
    ``dV/dz phi(M, z) Dir(f | z) N(ln r50 | M, z)``. Sérsic index and ellipticity are not
    included. Ratios of this density between two parameter sets are the importance weights
    that turn draws at one parameter set into expectations at another.

    Parameters
    ----------
    params, tables
        Galaxy parameters and band-flux tables.
    z, abs_mag, log_sed, log_r50, population
        Latent variables as returned by `sample_galaxy_properties` (shapes ``(N,)`` and ``(N, T)``).

    Returns
    -------
    jax.Array
        Shape ``(N,)``. Differentiable in ``params`` and in the latents.
    """
    iz, frac = _grid_position(tables, z)
    log_dvdz = jnp.log(_interp_grid(tables.dvdz, iz, frac))
    log_phi = _schechter_log_phi(params, z, abs_mag)[population, jnp.arange(z.shape[0])]
    log_alpha = _log_dirichlet_alpha(params, z, abs_mag)[population, jnp.arange(z.shape[0])]
    alpha = jnp.exp(log_alpha)
    log_dir = gammaln(jnp.sum(alpha, -1)) - jnp.sum(gammaln(alpha), -1) + jnp.sum((alpha - 1.0) * log_sed, -1)
    mu, sigma = _log_r50_moments(params, z, abs_mag, population)
    log_size = -0.5 * ((log_r50 - mu) / sigma) ** 2 - jnp.log(sigma) - 0.5 * math.log(2.0 * math.pi)
    return log_dvdz + log_phi + log_dir + log_size


def star_log_density(params: StarParams, v_mag: jax.Array, star_type: jax.Array) -> jax.Array:
    """Log number density of stars per deg^2 per V magnitude per unit latent type ``u``.

    Parameters
    ----------
    params
        Stellar parameters.
    v_mag, star_type
        Apparent V magnitude and latent type, shape ``(N,)``.

    Returns
    -------
    jax.Array
        Shape ``(N,)``. Differentiable in ``params``.
    """
    log_counts = _LN10 * (params.log10_density[:, None] + params.count_slope[:, None] * (v_mag[None] - 20.0))
    t = (star_type[None] - params.type_mean[:, None]) / params.type_scatter[:, None]
    log_type = -0.5 * t**2 - jnp.log(params.type_scatter[:, None]) - 0.5 * math.log(2.0 * math.pi)
    return jax.scipy.special.logsumexp(log_counts + log_type, axis=0)


def fit(
    loss: Callable[..., jax.Array],
    params: object,
    *args: object,
    steps: int,
    learning_rate: float,
) -> tuple[object, np.ndarray]:
    """Minimise ``loss(params, *args)`` over a pytree of parameters with Adam.

    Parameters
    ----------
    loss
        Scalar function, differentiable in its first argument.
    params
        Initial parameters (any pytree of arrays).
    *args
        Data passed unchanged to ``loss`` (e.g. draws and target histograms).
    steps, learning_rate
        Number of Adam steps and step size.

    Returns
    -------
    params, history
        Final parameters and the loss before every step, shape ``(steps,)``.
    """
    value_and_grad = jax.jit(jax.value_and_grad(loss))
    m = jax.tree.map(jnp.zeros_like, params)
    v = jax.tree.map(jnp.zeros_like, params)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    history = np.empty(steps)
    for t in range(1, steps + 1):
        value, g = value_and_grad(params, *args)
        history[t - 1] = float(value)
        m = jax.tree.map(lambda a, b: beta1 * a + (1 - beta1) * b, m, g)
        v = jax.tree.map(lambda a, b: beta2 * a + (1 - beta2) * b * b, v, g)
        params = jax.tree.map(
            lambda p, a, b: p - learning_rate * (a / (1 - beta1**t)) / (jnp.sqrt(b / (1 - beta2**t)) + eps),
            params, m, v,
        )
    return params, history


# ---------------------------------------------------------------------------
# Sérsic-fit catalogue conversion
# ---------------------------------------------------------------------------


class SersicMorphology(NamedTuple):
    """Sérsic-fit catalogue parameters converted to `population` conventions.

    Attributes
    ----------
    hlr
        Circularised half-light radius ``r_maj * sqrt(q)`` in arcsec, shape ``(N,)``,
        ``NaN`` where `valid` is ``False``.
    e_abs
        Shear-type ellipticity magnitude ``(1 - q) / (1 + q)``, shape ``(N,)``,
        ``NaN`` where `valid` is ``False``.
    e1, e2
        Shear-type ellipticity components in the requested `Spin2Convention`,
        shape ``(N,)``, or ``None`` when no position angle was supplied.
    sersic_n
        Sérsic index ``n`` (unclipped), shape ``(N,)``, ``NaN`` where `valid` is ``False``.
    hlr_flux
        Circular-aperture flux radius in arcsec (``flux_radius_pix * pixel_scale``),
        shape ``(N,)``, or ``None`` when `flux_radius_pix` was not supplied.
    concentration
        Kron-to-flux radius ratio ``kron_radius_pix / flux_radius_pix``, shape ``(N,)``,
        or ``None`` unless both `flux_radius_pix` and `kron_radius_pix` were supplied.
    valid
        Boolean mask of rows passing all finiteness and range checks, shape ``(N,)``.
    """

    hlr: np.ndarray
    e_abs: np.ndarray
    e1: np.ndarray | None
    e2: np.ndarray | None
    sersic_n: np.ndarray
    hlr_flux: np.ndarray | None
    concentration: np.ndarray | None
    valid: np.ndarray


def sersic_morphology(
    r_maj_arcsec: np.ndarray,
    axis_ratio: np.ndarray,
    sersic_n: np.ndarray,
    *,
    pa_deg: np.ndarray | None = None,
    pa_convention: Literal["ccw_from_x", "east_of_north"] = "ccw_from_x",
    spin2: Spin2Convention | str | None = None,
    flux_radius_pix: np.ndarray | None = None,
    kron_radius_pix: np.ndarray | None = None,
    pixel_scale: float | None = None,
    hlr_range: tuple[float, float] = (0.0, math.inf),
    q_min: float = 0.0,
    sersic_range: tuple[float, float] = (0.0, math.inf),
) -> SersicMorphology:
    """Convert semi-major Sérsic fits into `population` and `TruthCatalog` conventions.

    Catalogue fitters such as SourceXtractor++, GALFIT and SKiLLS report the
    semi-major half-light radius ``r_maj`` and axis ratio ``q = b / a``. This
    converts them to the area-preserving circularised half-light radius
    ``hlr = r_maj * sqrt(q)`` and reduced-shear ellipticity
    ``|e| = (1 - q) / (1 + q)`` used by `population` and `images.injection`.
    Sérsic indices are validated against `sersic_range` without clipping; note
    that `population` samples ``n`` in ``[0.3, 6.0]`` and GalSim ``Sersic``
    supports ``[0.3, 6.2]``.

    Parameters
    ----------
    r_maj_arcsec
        Semi-major half-light radius in arcsec, shape ``(N,)``.
    axis_ratio
        Axis ratio ``q = b / a`` in ``(0, 1]``, shape ``(N,)``.
    sersic_n
        Sérsic index ``n``, shape ``(N,)``.
    pa_deg
        Optional position angle in degrees, shape ``(N,)``.
    pa_convention
        Definition of `pa_deg`: ``"ccw_from_x"`` (counter-clockwise from the
        tangent-plane ``+x`` axis, matching GalSim ``beta`` and SourceXtractor++
        image angles) or ``"east_of_north"`` (North through East, where ``+x``
        points West and ``+y`` points North).
    spin2
        Spin-2 sign convention for ``(e1, e2)``; defaults to
        `Spin2Convention.IAU` (GalSim tangent frame, ``e2_HEALPIX = -e2_IAU``).
    flux_radius_pix, kron_radius_pix
        Optional circular-aperture half-light and Kron radii in pixels, shape ``(N,)``.
    pixel_scale
        Plate scale in arcsec/pixel; required when `flux_radius_pix` is given.
    hlr_range
        Exclusive ``(r_min, r_max)`` bounds in arcsec applied to `r_maj_arcsec`.
    q_min
        Exclusive lower bound on `axis_ratio` (upper bound is always ``1.0``).
    sersic_range
        Inclusive ``(n_min, n_max)`` bounds applied to `sersic_n`.

    Returns
    -------
    SersicMorphology
        NumPy arrays (`float64`, `bool`). Not differentiable.
    """
    r_maj = np.asarray(r_maj_arcsec, dtype=np.float64)
    q = np.asarray(axis_ratio, dtype=np.float64)
    n_ser = np.asarray(sersic_n, dtype=np.float64)
    n_obj = r_maj.shape[0]

    r_lo, r_hi = float(hlr_range[0]), float(hlr_range[1])
    n_lo, n_hi = float(sersic_range[0]), float(sersic_range[1])

    valid = (
        np.isfinite(r_maj) & (r_maj > r_lo) & (r_maj < r_hi)
        & np.isfinite(q) & (q > float(q_min)) & (q <= 1.0)
        & np.isfinite(n_ser) & (n_ser >= n_lo) & (n_ser <= n_hi)
    )
    if pa_deg is not None:
        pa = np.asarray(pa_deg, dtype=np.float64)
        valid = valid & np.isfinite(pa)

    hlr = np.full(n_obj, np.nan, dtype=np.float64)
    e_abs = np.full(n_obj, np.nan, dtype=np.float64)
    hlr[valid] = r_maj[valid] * np.sqrt(q[valid])
    e_abs[valid] = (1.0 - q[valid]) / (1.0 + q[valid])

    conv = Spin2Convention.IAU if spin2 is None else Spin2Convention.parse(spin2)
    e1: np.ndarray | None = None
    e2: np.ndarray | None = None
    if pa_deg is not None:
        if pa_convention == "ccw_from_x":
            beta = np.radians(pa[valid])
        elif pa_convention == "east_of_north":
            # In the right-handed (West, North) tangent plane, +y is North (90 deg CCW from +x)
            # and East is -x, so East of North increases beta CCW: beta = pi/2 + theta_EoN.
            beta = 0.5 * math.pi + np.radians(pa[valid])
        else:
            raise ValueError(
                f"pa_convention must be 'ccw_from_x' or 'east_of_north', got {pa_convention!r}"
            )
        e1 = np.full(n_obj, np.nan, dtype=np.float64)
        e2 = np.full(n_obj, np.nan, dtype=np.float64)
        e1[valid] = e_abs[valid] * np.cos(2.0 * beta)
        sin2 = e_abs[valid] * np.sin(2.0 * beta)
        e2[valid] = sin2 if conv is Spin2Convention.IAU else -sin2

    hlr_flux: np.ndarray | None = None
    if flux_radius_pix is not None:
        if pixel_scale is None or float(pixel_scale) <= 0.0:
            raise ValueError("A positive pixel_scale (arcsec/pixel) is required with flux_radius_pix.")
        rf = np.asarray(flux_radius_pix, dtype=np.float64)
        hlr_flux = np.where(np.isfinite(rf) & (rf > 0.0), rf * float(pixel_scale), np.nan)

    concentration: np.ndarray | None = None
    if flux_radius_pix is not None and kron_radius_pix is not None:
        rf = np.asarray(flux_radius_pix, dtype=np.float64)
        rk = np.asarray(kron_radius_pix, dtype=np.float64)
        ok_c = np.isfinite(rf) & (rf > 0.0) & np.isfinite(rk) & (rk > 0.0)
        concentration = np.where(ok_c, rk / np.where(ok_c, rf, 1.0), np.nan)

    return SersicMorphology(
        hlr=hlr,
        e_abs=e_abs,
        e1=e1,
        e2=e2,
        sersic_n=np.where(valid, n_ser, np.nan),
        hlr_flux=hlr_flux,
        concentration=concentration,
        valid=valid,
    )


# ---------------------------------------------------------------------------
# Output contract
# ---------------------------------------------------------------------------


# @sc [decision:spin2_convention]
def truth_catalog(
    population: Population,
    ra: np.ndarray,
    dec: np.ndarray,
    *,
    bands: Sequence[str],
    gamma1: np.ndarray | None = None,
    gamma2: np.ndarray | None = None,
    kappa: np.ndarray | None = None,
    spin2: Spin2Convention | str = Spin2Convention.IAU,
) -> TruthCatalog:
    """Assemble a `narcissus.contracts.truth.TruthCatalog` from a population and its positions.

    Parameters
    ----------
    population
        Objects from `sample_population` (or galaxies assembled from `sample_galaxy_properties`).
    ra, dec
        Positions in degrees, shape ``(N,)``.
    bands
        Band names for the ``flux_<band>`` columns, length ``B`` (e.g. ``("u", "g", "r", "i", "z")``).
    gamma1, gamma2, kappa
        Lensing at each object (zero if omitted), in the declared `spin2` convention.
    spin2
        Spin-2 sign convention of `(gamma1, gamma2)` and intrinsic shapes
        (`Spin2Convention.IAU` by default, matching `TruthCatalog` and `clustering.lens_galaxies`).

    Returns
    -------
    TruthCatalog
        Fluxes and sizes are pre-magnification, ellipticities shear-type and intrinsic.
    """
    from ..contracts.truth import (
        CatalogMetadata,
        EllipticityType,
        MorphType,
        ObjectType,
        Reddening,
        TruthCatalog,
    )

    conv = Spin2Convention.parse(spin2)
    n = len(population.z)
    zeros = np.zeros(n, dtype=np.float32)
    galaxy = population.object_type == int(ObjectType.GALAXY)
    columns = {
        "object_id": np.arange(n, dtype=np.int64),
        "object_type": population.object_type,
        "ra": np.asarray(ra, dtype=np.float64),
        "dec": np.asarray(dec, dtype=np.float64),
        "z_true": population.z.astype(np.float32),
        "e1_int": population.e1.astype(np.float32),
        "e2_int": population.e2.astype(np.float32),
        "gamma1": zeros if gamma1 is None else np.asarray(gamma1, np.float32),
        "gamma2": zeros if gamma2 is None else np.asarray(gamma2, np.float32),
        "kappa": zeros if kappa is None else np.asarray(kappa, np.float32),
        "weight": np.ones(n, dtype=np.float32),
        "sed_id": np.full(n, -1, dtype=np.int32),
        "morph_type": np.where(galaxy, int(MorphType.SERSIC), int(MorphType.POINT)).astype(np.uint8),
        "hlr": population.hlr.astype(np.float32),
        "sersic_n": population.sersic_n.astype(np.float32),
        "bulge_frac": zeros,
        "bulge_hlr": zeros,
        "tomo_bin": np.full(n, -1, dtype=np.int16),
        "inj_tier": np.zeros(n, dtype=np.uint8),
        "inj_weight": np.ones(n, dtype=np.float32),
        "pair_id": np.full(n, -1, dtype=np.int64),
        "rot_angle": zeros,
    }
    for i, b in enumerate(bands):
        columns[f"flux_{b}"] = population.flux[:, i].astype(np.float32)
    metadata = CatalogMetadata(
        spin2=conv,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=Reddening.INTRINSIC,
        bands=tuple(bands),
    )
    return TruthCatalog.from_arrays(columns, metadata)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _library() -> dict[str, np.ndarray]:
    with np.load(_LIBRARY) as f:
        return {k: f[k] for k in f.files}


def _bandpass(band: str | tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(band, str):
        return np.asarray(band[0], dtype=np.float64), np.asarray(band[1], dtype=np.float64)
    lib = _library()
    key = f"bandpass:{band}:"
    if key + "wavelength" not in lib:
        raise ValueError(f"unknown bandpass {band!r}; see population.bandpass_names()")
    return lib[key + "wavelength"].astype(np.float64), lib[key + "response"].astype(np.float64)


def _madau_optical_depth(wave_obs: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Madau (1995) mean intergalactic optical depth, shape ``(Z, L)``."""
    lam = wave_obs[None, :]
    zp1 = 1.0 + z[:, None]
    tau = np.zeros((z.size, wave_obs.size))
    for coeff, line in ((3.6e-3, 1215.67), (1.7e-3, 1025.72), (1.1846e-3, 972.537), (9.41e-4, 949.743)):
        tau += np.where(lam < line * zp1, coeff * (lam / line) ** 3.46, 0.0)
    xc = lam / 911.75
    pe = (
        0.25 * xc**3 * (zp1**0.46 - xc**0.46)
        + 9.4 * xc**1.5 * (zp1**0.18 - xc**0.18)
        - 0.7 * xc**3 * (xc**-1.32 - zp1**-1.32)
        - 0.023 * (zp1**1.68 - xc**1.68)
    )
    tau += np.where((lam < 911.75 * zp1) & (xc >= 1.0), np.maximum(pe, 0.0), 0.0)
    return np.minimum(tau, 700.0)


def _band_mean(
    wave_rest: np.ndarray,
    fnu_rest: np.ndarray,
    curve: tuple[np.ndarray, np.ndarray],
    z: np.ndarray,
    *,
    igm: bool = True,
) -> np.ndarray:
    """Bandpass-averaged ``f_nu`` (photon-counting, ``int f_nu R dlambda/lambda / int R dlambda/lambda``) of spectra redshifted to each ``z``, shape ``(T, Z)``."""
    lam, resp = curve
    support = lam[resp > 0]
    lam_f = np.linspace(support.min(), support.max(), 1200)
    w = np.interp(lam_f, lam, resp) / lam_f
    rest = lam_f[None, :] / (1.0 + z[:, None])
    trans = np.exp(-_madau_optical_depth(lam_f, z)) if igm else 1.0
    norm = np.trapezoid(w, lam_f)
    out = np.empty((fnu_rest.shape[0], z.size))
    for t, f in enumerate(fnu_rest):
        spec = np.interp(rest, wave_rest, f, left=0.0, right=0.0)
        out[t] = np.trapezoid(spec * trans * w, lam_f, axis=-1) / norm
    return out


def _grid_position(tables: SedTables, z: jax.Array) -> tuple[jax.Array, jax.Array]:
    dz = tables.z[0]
    x = jnp.clip(z / dz - 1.0, 0.0, tables.z.shape[0] - 1.000001)
    iz = jnp.floor(x).astype(int)
    return iz, x - iz


def _interp_grid(values: jax.Array, iz: jax.Array, frac: jax.Array) -> jax.Array:
    hi = jnp.minimum(iz + 1, values.shape[0] - 1)
    frac = frac.reshape(frac.shape + (1,) * (values.ndim - 1))
    return values[iz] * (1.0 - frac) + values[hi] * frac


def _schechter_log_phi(params: GalaxyParams, z: jax.Array, abs_mag: jax.Array) -> jax.Array:
    """``ln phi(M, z)`` per Mpc^3 per magnitude; ``z`` and ``abs_mag`` broadcast to ``S``, result ``(2,) + S``."""
    shape = (2,) + (1,) * max(z.ndim, abs_mag.ndim)
    zc = jnp.minimum(z[None], params.z_const.reshape(shape))
    m_star = params.m_star.reshape(shape) + params.m_star_slope.reshape(shape) * jnp.log10(1.0 + zc)
    ln_x = 0.4 * _LN10 * (m_star - abs_mag[None])
    ln_phi_star = _LN10 * params.log10_phi_star.reshape(shape) + params.phi_star_exp.reshape(shape) * z[None]
    return math.log(0.4 * _LN10) + ln_phi_star + (params.alpha.reshape(shape) + 1.0) * ln_x - jnp.exp(ln_x)


def _galaxy_abs_mag_tables(params, tables, mag_limit, band_index):
    """Number density per Mpc^3 ``(2, Z)`` and absolute-magnitude quantile tables ``(2, Z, Q)``."""
    bright = jnp.max(tables.galaxy[:, :, band_index], axis=0)
    m_hi = mag_limit - tables.distance_modulus + 2.5 * jnp.log10(bright)
    m_lo, m_cap = _GALAXY_ABS_MAG_RANGE
    m_hi = jnp.clip(m_hi, m_lo, m_cap)
    log_phi = lambda z, m: _schechter_log_phi(params, z, m)  # noqa: E731
    return _quantile_tables(log_phi, tables.z, m_lo, m_hi)


def _quantile_tables(log_phi, z_grid, m_lo, m_hi):
    t = jnp.linspace(0.0, 1.0, _N_QUANTILES)
    m = m_lo + (m_hi[:, None] - m_lo) * t[None, :]
    phi = jnp.exp(log_phi(z_grid[:, None], m))  # (P, Z, Q)
    seg = 0.5 * (phi[..., 1:] + phi[..., :-1]) * (m[None, :, 1:] - m[None, :, :-1])
    cum = jnp.concatenate([jnp.zeros(seg.shape[:-1] + (1,)), jnp.cumsum(seg, axis=-1)], axis=-1)
    density = cum[..., -1]
    cdf = cum / jnp.where(density > 0, density, 1.0)[..., None]
    cdf = cdf + t * 1e-12  # strictly increasing where the density vanishes
    u = _quantile_levels()
    quantiles = jax.vmap(jax.vmap(lambda c, mm: jnp.interp(u, c / c[-1], mm), in_axes=(0, 0)), in_axes=(0, None))(cdf, m)
    return density, quantiles


def _quantile_levels() -> jax.Array:
    """Quantile levels clustered at both ends, ``(1 - cos(pi k / (Q - 1))) / 2``."""
    return 0.5 * (1.0 - jnp.cos(jnp.pi * jnp.arange(_N_QUANTILES) / (_N_QUANTILES - 1)))


def _draw_from_quantiles(quantiles, population, iz, key):
    u = jax.random.uniform(key, iz.shape)
    x = jnp.arccos(1.0 - 2.0 * u) / jnp.pi * (_N_QUANTILES - 1)
    k = jnp.clip(jnp.floor(x).astype(int), 0, _N_QUANTILES - 2)
    f = x - k
    return quantiles[population, iz, k] * (1.0 - f) + quantiles[population, iz, k + 1] * f


def _log_dirichlet_alpha(params: GalaxyParams, z: jax.Array, abs_mag: jax.Array) -> jax.Array:
    """``ln alpha`` of the light-fraction Dirichlet for both populations, ``(2, N, T)``."""
    knots = jnp.asarray(params.sed_redshifts)
    k = jnp.clip(jnp.searchsorted(knots, z, side="right") - 1, 0, knots.shape[0] - 2)
    w = jnp.clip((z - knots[k]) / (knots[k + 1] - knots[k]), 0.0, 1.0)[None, :, None]
    logits = params.sed_logits[:, k] * (1.0 - w) + params.sed_logits[:, k + 1] * w
    slope = jnp.broadcast_to(jnp.asarray(params.sed_logits_slope), logits.shape[::2])
    logits = logits + slope[:, None] * (abs_mag - _SED_PIVOT_ABS_MAG)[None, :, None]
    log_conc = params.log_sed_concentration[:, k, None] * (1.0 - w) + params.log_sed_concentration[:, k + 1, None] * w
    return jax.nn.log_softmax(logits, axis=-1) + log_conc


def _log_r50_moments(params: GalaxyParams, z, abs_mag, population):
    mu = (
        params.log_r50[population]
        + params.r50_slope[population] * (abs_mag + 20.0)
        + params.r50_evolution[population] * jnp.log1p(z)
    )
    return mu, params.r50_scatter[population]


def _hlr_arcsec(tables: SedTables, z, log_r50):
    iz, frac = _grid_position(tables, z)
    d_a = _interp_grid(tables.angular_diameter_distance, iz, frac)
    return jnp.exp(log_r50) / (1e3 * d_a) * _ARCSEC_PER_RADIAN


def _galaxy_flux(tables: SedTables, z, abs_mag, log_sed):
    iz, frac = _grid_position(tables, z)
    hi = jnp.minimum(iz + 1, tables.z.shape[0] - 1)
    sed = jnp.exp(log_sed)
    per_lum = jnp.einsum("nt,tnb->nb", sed, tables.galaxy[:, iz]) * (1.0 - frac)[:, None] + jnp.einsum(
        "nt,tnb->nb", sed, tables.galaxy[:, hi]
    ) * frac[:, None]
    dm = _interp_grid(tables.distance_modulus, iz, frac)
    return 10.0 ** (-0.4 * (abs_mag + dm - 22.5))[:, None] * per_lum


def _rng_from_key(key: jax.Array) -> np.random.Generator:
    seed = np.asarray(jax.random.bits(key, shape=(4,), dtype=jnp.uint32), dtype=np.uint32)
    return np.random.default_rng(np.random.SeedSequence(seed))


def _draw_redshifts(z_grid: np.ndarray, nz: np.ndarray, n: int | np.integer, rng: np.random.Generator) -> np.ndarray:
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (nz[1:] + nz[:-1]) * np.diff(z_grid))])
    return np.interp(rng.uniform(0.0, cdf[-1], n), cdf, z_grid)


def _chunks(n: int) -> int:
    return min(1 << 20, 1 << max(int(n - 1).bit_length(), 4))


def _sample_galaxies_in_area(params, tables, area, key, mag_limit, band_index):
    k_count, k_props = jax.random.split(key)
    rng = _rng_from_key(k_count)
    nz = np.asarray(galaxy_nz(params, tables, mag_limit=mag_limit, band=tables.bands[band_index]))
    z_grid = np.asarray(tables.z)
    counts = rng.poisson(area * 3600.0 * np.trapezoid(nz, z_grid, axis=1))
    z = np.concatenate([_draw_redshifts(z_grid, nz[p], counts[p], rng) for p in range(2)])
    pop = np.repeat(np.arange(2), counts)
    n = z.size
    size = _chunks(n)
    out = []
    for i, start in enumerate(range(0, n, size)):
        zc = np.zeros(size)
        pc = np.zeros(size, dtype=int)
        m = min(size, n - start)
        zc[:m], pc[:m] = z[start : start + m], pop[start : start + m]
        props = _sample_galaxy_properties(
            params, tables, jnp.asarray(zc), jnp.asarray(pc), jax.random.fold_in(k_props, i),
            jnp.asarray(mag_limit), band_index,
        )
        out.append(jax.tree.map(lambda a: np.asarray(a)[:m], props))
    props = GalaxyProperties(*(np.concatenate([o[i] for o in out]) for i in range(len(GalaxyProperties._fields))))
    return (
        np.full(n, _OBJECT_TYPE_GALAXY, dtype=np.int8),
        pop.astype(np.int8),
        z,
        props.abs_mag,
        props.flux,
        props.hlr,
        props.sersic_n,
        props.e1,
        props.e2,
        props.log_sed,
        props.log_r50,
        np.zeros(n),
    )


def _sample_stars_in_area(params, tables, area, key, mag_limit, band_index):
    rng = _rng_from_key(key)
    star = np.asarray(tables.star)
    v_hi = mag_limit - star[:, band_index].min()
    a = np.asarray(params.log10_density)
    s = np.asarray(params.count_slope)
    lo, hi = 10.0 ** (s * (_STAR_MAG_BRIGHT - 20.0)), 10.0 ** (s * (v_hi - 20.0))
    counts = rng.poisson(area * 10.0**a * (hi - lo) / (s * _LN10))
    comp = np.repeat(np.arange(2), counts)
    v = np.log10(lo[comp] + rng.uniform(size=comp.size) * (hi - lo)[comp]) / s[comp] + 20.0
    u = np.asarray(params.type_mean)[comp] + np.asarray(params.type_scatter)[comp] * rng.standard_normal(comp.size)
    mags = v[:, None] + _star_colours(star, u)
    keep = mags[:, band_index] < mag_limit
    n = int(keep.sum())
    zeros = np.zeros(n)
    return (
        np.full(n, _OBJECT_TYPE_STAR, dtype=np.int8),
        np.full(n, -1, dtype=np.int8),
        zeros,
        v[keep],
        10.0 ** (-0.4 * (mags[keep] - 22.5)),
        zeros, zeros, zeros, zeros,
        np.zeros((n, np.asarray(tables.galaxy).shape[0])),
        zeros,
        u[keep],
    )


def _star_colours(star: np.ndarray, u: np.ndarray) -> np.ndarray:
    x = (star.shape[0] - 1) / (1.0 + np.exp(-u))
    k = np.clip(np.floor(x).astype(int), 0, star.shape[0] - 2)
    f = (x - k)[:, None]
    return star[k] * (1.0 - f) + star[k + 1] * f


def _quasar_log_phi(params: QuasarParams, z, abs_mag):
    high = (z > _QUASAR_PIVOT_REDSHIFT).astype(int)
    dz = z - _QUASAR_PIVOT_REDSHIFT
    m_star = params.m_star - 2.5 * (params.k1[high] * dz + params.k2[high] * dz**2)
    d = abs_mag - m_star
    denom = 10.0 ** (0.4 * (params.alpha[high] + 1.0) * d) + 10.0 ** (0.4 * (params.beta[high] + 1.0) * d)
    return (_LN10 * params.log10_phi_star - jnp.log(denom))[None]


def _sample_quasars_in_area(params, tables, area, key, mag_limit, band_index):
    k_count, k_m = jax.random.split(key)
    rng = _rng_from_key(k_count)
    m_lo, m_cap = _QUASAR_ABS_MAG_RANGE
    m_hi = jnp.clip(mag_limit - tables.distance_modulus + 2.5 * jnp.log10(tables.quasar[:, band_index]), m_lo, m_cap)
    density, quantiles = _quantile_tables(lambda z, m: _quasar_log_phi(params, z, m), tables.z, m_lo, m_hi)
    nz = np.asarray(density[0] * tables.dvdz)
    z_grid = np.asarray(tables.z)
    n = int(rng.poisson(area * 3600.0 * np.trapezoid(nz, z_grid)))
    z = _draw_redshifts(z_grid, nz, n, rng)
    iz, frac = _grid_position(tables, jnp.asarray(z))
    m = _draw_from_quantiles(quantiles, jnp.zeros(n, dtype=int), jnp.rint(iz + frac).astype(int), k_m)
    dm = _interp_grid(tables.distance_modulus, iz, frac)
    q = _interp_grid(tables.quasar, iz, frac)
    flux = np.asarray(10.0 ** (-0.4 * (m + dm - 22.5))[:, None] * q)
    keep = flux[:, band_index] > 10.0 ** (-0.4 * (mag_limit - 22.5))
    k = int(keep.sum())
    zeros = np.zeros(k)
    return (
        np.full(k, _OBJECT_TYPE_QUASAR, dtype=np.int8),
        np.full(k, -1, dtype=np.int8),
        z[keep],
        np.asarray(m)[keep],
        flux[keep],
        zeros, zeros, zeros, zeros,
        np.zeros((k, np.asarray(tables.galaxy).shape[0])),
        zeros,
        zeros,
    )


_DEFAULTS = {
    "galaxies": {
        "m_star": [-19.5322, -20.2524],
        "m_star_slope": [-3.2022, -1.5914],
        "z_const": [4.47, 2.38],
        "log10_phi_star": [-2.4791, -2.3942],
        "phi_star_exp": [0.4981, -1.0072],
        "alpha": [-1.2551, -0.4594],
        "sed_logits": [
            [[-7.4510, -1.1175, -6.1868, -0.5297, -0.1094], [-9.5742, -2.2363, -9.9488, -0.5286, -1.0726]],
            [[-1.7675, -7.8900, 0.6642, -1.6893, -1.9620], [-0.6315, -3.2967, -10.6866, 1.2924, -1.2383]],
        ],
        "log_sed_concentration": [[1.0053, 3.5909], [-0.4014, 0.6077]],
        "log_r50": [1.5535, 0.2348],
        "r50_slope": [-0.2589, 0.1079],
        "r50_evolution": [-0.6733, 1.7659],
        "r50_scatter": [0.3629, 0.4041],
        "sersic_median": [1.40, 3.13],
        "sersic_scatter": [0.4, 0.4],
        "ellipticity_mode": [0.3, 0.2],
        "ellipticity_concentration": [6.0, 6.0],
    },
    "stars": {
        "log10_density": [2.3753, -0.9347],
        "count_slope": [0.1227, 1.0000],
        "type_mean": [0.8247, -1.3568],
        "type_scatter": [0.9289, 0.8390],
    },
    "quasars": {
        "log10_phi_star": -6.01,
        "m_star": -26.71,
        "alpha": [-4.31, -3.04],
        "beta": [-1.54, -1.38],
        "k1": [-0.08, -0.25],
        "k2": [-0.40, -0.05],
    },
}
