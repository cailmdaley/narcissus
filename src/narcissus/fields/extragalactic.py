"""Extragalactic millimeter-wave foregrounds painted from a halo catalog.

Three components, each a HEALPix map at a chosen observed frequency:

- the cosmic infrared background (CIB) of the Shang et al. (2012) halo model,
  with the parameters Websky used: every halo hosts a central infrared galaxy,
  and Poisson-many satellites, with subhalo masses drawn from the Jiang & van
  den Bosch (2014) subhalo mass function and radii from an NFW profile, each
  with luminosity log-normal in (sub)halo mass and a modified-blackbody
  spectrum;
- radio galaxies of the Sehgal et al. (2010) model: Poisson-many FR-I and FR-II
  sources per halo above `1e13` solar masses, luminosities at 151 MHz from a
  broken power-law luminosity function, and core and lobe spectra;
- the thermal Sunyaev-Zel'dovich (tSZ) temperature, from a Compton-y map such
  as `baryonify.paint_shell` paints, times the nonrelativistic spectral function.

The CIB and radio models follow XGPaint.jl (Zack Li et al.), the code behind
the Websky maps, line by line. Discrete draws (satellite counts, masses and
positions, source counts) happen once on the host in `cib_sources` and
`radio_sources`; fluxes are JAX functions of the luminosity and spectral
parameters and of the drawn latents, so maps are differentiable in those. The
draws fix the parameters that set them: the subhalo mass function and
`m_min` (`JIANG14_SHMF`), the satellite radial profile, and the radio occupation
entries of `RADIO_PARAMS` (`min_mass`, `N0`, `M0`, `alpha`, `delta`, `z_p`,
`sigma_l`, `sigma_h`) with the core-spectrum coefficient ranges. `paint_points` deposits
fluxes into the pixel that holds each source, as XGPaint and Websky do, and
`intensity_to_temperature` and `y_to_temperature` convert to CMB thermodynamic
temperature.

Units: comoving Mpc, solar masses (no h), frequencies in GHz, fluxes in Jy,
intensities in Jy/sr, temperatures in K. Halo masses are those the model was
calibrated on (`M_200m` for Websky's halos).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import ducc0
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import lambertw

from ..cosmology import theory
from ..cosmology.theory import T_CMB

__all__ = [
    "CIB_PARAMS",
    "RADIO_PARAMS",
    "JIANG14_SHMF",
    "CIBSources",
    "RadioSources",
    "cib_sources",
    "cib_flux",
    "radio_sources",
    "radio_flux",
    "point_pixels",
    "paint_points",
    "tsz_spectrum",
    "dB_dT",
    "intensity_to_temperature",
    "y_to_temperature",
]

_H = 6.62607015e-34  # J s
_K_B = 1.380649e-23  # J/K
_C = 2.99792458e8  # m/s
_MPC_M = 3.085677581491367e22
_JY = 1e-26  # W m^-2 Hz^-1

# CIB of Shang et al. (2012) with Websky's parameters (Stein et al. 2020, sec. 3.2.3), as XGPaint's
# `CIB_Planck2013`. `sigma2_LM` is the variance of log10 M in the luminosity-mass relation. `L0` (Jy Hz
# Mpc^2 per solar mass, as `_cib_sed` is per Hz) sets the overall normalisation, a free parameter of the
# model. XGPaint's is `XGPAINT_L0`: its fluxes are in MJy (its `Lnu_to_LIR` conversion assumes so) after
# dividing by `shang_I0 = 92`. `CIB_PARAMS` divides that by 1.1765, which matches the mean intensity of the
# Websky v0.4 CIB maps at 143, 353 and 545 GHz to 2% (`validation/validate_extragalactic.py websky_cl`).
XGPAINT_L0 = 1e6 / 92.0
# @sc [decision:astrophysics_and_cmb.mm_foreground_model]
CIB_PARAMS = dict(
    T0=20.7,
    alpha=0.2,
    beta=1.6,
    eta=2.4,
    z_plateau=2.0,
    log10_M_eff=12.3,
    sigma2_LM=0.3,
    L0=XGPAINT_L0 / 1.1765,
)

# Jiang & van den Bosch (2014) subhalo mass function, `dN/dln m` in `mu = m / M`, and the lightest
# subhalo that hosts a satellite (solar masses).
JIANG14_SHMF = dict(gamma1=0.13, alpha1=-0.83, gamma2=1.33, alpha2=-0.02, beta=5.67, zeta=1.19, m_min=1e11)

# Radio sources of Sehgal et al. (2010) as XGPaint's `Radio_Sehgal2009`; luminosities in W/Hz at 151 MHz.
# The `a1, a2, a3` core-spectrum coefficients are drawn per source from uniform ranges (`radio_sources`).
# @sc [decision:astrophysics_and_cmb.mm_foreground_model]
RADIO_PARAMS = dict(
    min_mass=1e13,
    I_R_int=10**-2.6, I_gamma=6.0, I_N0=1.0, I_M0=4e13, I_alpha=0.1, I_L_b=1e24, I_m=-1.55, I_n=0.0,
    I_delta=3.0, I_z_p=0.8, I_L_min=2.5e23,
    II_R_int=10**-2.8, II_gamma=8.0, II_N0=0.015, II_M0=3e15, II_alpha=0.1, II_L_b=10**27.5, II_m=-1.6,
    II_n=-0.65, II_z_p=1.3, II_sigma_l=0.4, II_sigma_h=0.73, II_L_min=4e23,
)
_RADIO_A_RANGES = ((-0.12, 0.07), (-0.34, 0.99), (-0.75, -0.23))
_BLOCK = 1 << 20  # satellites per block of `cib_sources`


def _rng(key: jax.Array, *spawn: int) -> np.random.Generator:
    words = tuple(int(w) for w in np.asarray(jax.random.bits(key, shape=(4,), dtype=jnp.uint32)))
    return np.random.Generator(np.random.SFC64(np.random.SeedSequence(words, spawn_key=spawn)))


def _z_of_chi(cosmo: theory.Cosmology, z_max: float):
    zg = np.linspace(0.0, z_max, 4001)
    chig = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(zg)), dtype=np.float64)
    return lambda chi: np.interp(chi, chig, zg)


def _unit(ra, dec):
    """Unit vectors `(..., 3)` at `(ra, dec)` in degrees."""
    a, d = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], axis=-1)


def _radec(v):
    """`(ra, dec)` in degrees and length of vectors `(..., 3)`."""
    ra = np.degrees(np.arctan2(v[..., 1], v[..., 0])) % 360.0
    return ra, np.degrees(np.arctan2(v[..., 2], np.hypot(v[..., 0], v[..., 1]))), np.linalg.norm(v, axis=-1)


# ---------------------------------------------------------------------------
# CIB
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CIBSources:
    """Infrared galaxies drawn by `cib_sources`: centrals first, then satellites.

    Attributes
    ----------
    ra, dec
        Positions in degrees, shape `(N,)`.
    z, chi
        Redshift and comoving distance (Mpc) of each galaxy's own position.
    mass
        Halo mass of a central, subhalo mass of a satellite (solar masses).
    host
        Index of the host halo in the input catalog.
    n_cen
        Number of centrals (the first `n_cen` entries).
    """

    ra: np.ndarray
    dec: np.ndarray
    z: np.ndarray
    chi: np.ndarray
    mass: np.ndarray
    host: np.ndarray
    n_cen: int


def _shmf(mu, p):
    return (p["gamma1"] * mu ** p["alpha1"] + p["gamma2"] * mu ** p["alpha2"]) * np.exp(-p["beta"] * mu ** p["zeta"])


def _shmf_cumulative(p, n=4000):
    """`ln mu` grid from `ln 1e-8` to 0 and the subhalo count above each `mu`, `int_{ln mu}^0 dN/dln mu`."""
    lnmu = np.linspace(math.log(1e-8), 0.0, n)
    f = _shmf(np.exp(lnmu), p)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(lnmu))])
    return lnmu, cum[-1] - cum


def cib_sources(
    key: jax.Array,
    cosmo: theory.Cosmology,
    ra: np.ndarray,
    dec: np.ndarray,
    z: np.ndarray,
    M: np.ndarray,
    *,
    shmf: dict = JIANG14_SHMF,
    chi: np.ndarray | None = None,
) -> CIBSources:
    """Central and satellite infrared galaxies of every halo.

    Every halo hosts a central at its center. Its number of satellites is Poisson
    with mean `N(M) = int_{m_min}^{M} dN/dln m dln m` from the subhalo mass function
    `shmf`; each satellite gets a subhalo mass from that function, a radius from an
    NFW profile of radius `(3 M / (800 pi rho_m))^(1/3)` and Duffy et al. (2008)
    concentration `7.85 (M / 2e12 h^-1)^-0.081 (1 + z)^-0.71` (XGPaint's choices),
    an isotropic direction, and the redshift of its own comoving distance.

    Not differentiable (discrete draws); `cib_flux` is.

    Parameters
    ----------
    key
        JAX PRNG key.
    cosmo
        Cosmology for distances, `h` and the mean matter density.
    ra, dec, z, M
        Halo position (degrees), redshift, and mass (solar masses).
    shmf
        Subhalo mass function parameters and minimum subhalo mass, as `JIANG14_SHMF`.
    chi
        Halo comoving distances (Mpc); computed from `z` when omitted.
    """
    ra, dec, z, M = (np.asarray(a, np.float64) for a in (ra, dec, z, M))
    h, om = float(cosmo.h), float(cosmo.omega_m)
    if chi is None:
        chi = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z)), np.float64)
    lnmu, n_above = _shmf_cumulative(shmf)
    n_bar = np.interp(np.log(shmf["m_min"] / M), lnmu, n_above, left=n_above[0], right=0.0)
    host = np.repeat(np.arange(M.size), _rng(key, 0).poisson(n_bar))
    n_cen, n = M.size, M.size + host.size
    out = {k: np.empty(n) for k in ("ra", "dec", "z", "chi", "mass")}
    out["ra"][:n_cen], out["dec"][:n_cen], out["z"][:n_cen] = ra % 360.0, dec, z
    out["chi"][:n_cen], out["mass"][:n_cen] = chi, M
    rho_m = 2.78e11 * om * h**2
    z_of_chi = _z_of_chi(cosmo, float(z.max()) * 1.2 + 0.5)

    for b, lo in enumerate(range(0, host.size, _BLOCK)):
        hs = host[lo : lo + _BLOCK]
        rng = _rng(key, 1, b)
        Mh = M[hs]
        # subhalo mass: invert the cumulative count above mu
        m_sat = np.exp(np.interp(rng.random(hs.size) * n_bar[hs], n_above[::-1], lnmu[::-1])) * Mh
        # radius of the enclosed-mass fraction q (floored as XGPaint) of an NFW halo, and a direction
        R = (3.0 * Mh / (4 * math.pi * rho_m)) ** (1 / 3) * 200.0 ** (-1 / 3)
        c = 7.85 * (Mh / (2e12 / h)) ** -0.081 / (1 + z[hs]) ** 0.71
        q = np.maximum(rng.random(hs.size), math.exp(-7.0))
        m_c = np.log1p(c) - c / (1 + c)
        r = R * (-1.0 / np.real(lambertw(-np.exp(-q * m_c - 1.0))) - 1.0) / c
        sin_dec, ra_off = 2 * rng.random(hs.size) - 1, 360.0 * rng.random(hs.size)
        off = r[:, None] * _unit(ra_off, np.degrees(np.arcsin(sin_dec)))
        ra_s, dec_s, chi_s = _radec(chi[hs, None] * _unit(ra[hs], dec[hs]) + off)
        sl = slice(n_cen + lo, n_cen + lo + hs.size)
        out["ra"][sl], out["dec"][sl], out["chi"][sl], out["mass"][sl] = ra_s, dec_s, chi_s, m_sat
        out["z"][sl] = z_of_chi(chi_s)

    return CIBSources(**out, host=np.concatenate([np.arange(n_cen), host]), n_cen=int(n_cen))


def _cib_luminosity(params, mass, z):
    """`L0 Sigma(M) Phi(z)` without the spectrum: log-normal in mass, `(1 + min(z, z_plateau))^eta` in redshift."""
    lm = jnp.log10(mass)
    sigma = mass * jnp.exp(-((lm - params["log10_M_eff"]) ** 2) / (2 * params["sigma2_LM"]))
    sigma = sigma / jnp.sqrt(2 * math.pi * params["sigma2_LM"])
    return params["L0"] * sigma * (1 + jnp.minimum(z, params["z_plateau"])) ** params["eta"]


def _cib_sed(params, nu_hz, z):
    """Modified blackbody per unit frequency, `x^(4 + beta) / (e^x - 1) / nu`, `x = h nu / k T_d(z)`."""
    td = params["T0"] * (1 + z) ** params["alpha"]
    x = _H * nu_hz / (_K_B * td)
    return x ** (4 + params["beta"]) / jnp.expm1(x) / nu_hz


def cib_flux(params: dict, sources: CIBSources, nu_ghz: float) -> jax.Array:
    """Flux density (Jy) of each infrared galaxy at observed frequency `nu_ghz`.

    `S = L0 Sigma(M) Phi(z) Theta((1 + z) nu, z) / (4 pi chi^2 (1 + z))`, with the
    luminosity-mass relation, redshift evolution and spectrum of `CIB_PARAMS`.
    Differentiable with respect to `params` and `nu_ghz`; the subhalo mass function that set the
    satellites is fixed by `cib_sources`.
    """
    z, chi = jnp.asarray(sources.z), jnp.asarray(sources.chi)
    nu = (1 + z) * nu_ghz * 1e9
    lum = _cib_luminosity(params, jnp.asarray(sources.mass), z) * _cib_sed(params, nu, z)
    return lum / (4 * math.pi * chi**2 * (1 + z))


# ---------------------------------------------------------------------------
# Radio
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RadioSources:
    """Radio galaxies drawn by `radio_sources`, each at its host halo's center.

    Attributes
    ----------
    ra, dec, z, chi
        Host position (degrees), redshift, comoving distance (Mpc).
    fr2
        `True` for FR-II sources, `False` for FR-I.
    u_lum
        Uniform latent of the 151 MHz luminosity (inverse CDF of the luminosity function).
    a
        Core-spectrum coefficients `(a1, a2, a3)`, shape `(N, 3)`.
    cos_view
        Cosine of the jet's angle to the line of sight.
    host
        Index of the host halo in the input catalog.
    """

    ra: np.ndarray
    dec: np.ndarray
    z: np.ndarray
    chi: np.ndarray
    fr2: np.ndarray
    u_lum: np.ndarray
    a: np.ndarray
    cos_view: np.ndarray
    host: np.ndarray


def _radio_counts(p, M, z):
    """Mean FR-I and FR-II counts per halo (Sehgal et al. 2010 occupation and redshift evolution)."""
    evo1 = (1 + np.minimum(z, p["I_z_p"])) ** p["I_delta"]
    g = lambda x, s: np.exp(-((x - p["II_z_p"]) ** 2) / (2 * s**2))
    evo2 = np.where(z < p["II_z_p"], g(z, p["II_sigma_l"]), g(z, p["II_sigma_h"])) / g(0.0, p["II_sigma_l"])
    n1 = p["I_N0"] * (M / p["I_M0"]) ** p["I_alpha"] * evo1
    n2 = p["II_N0"] * (M / p["II_M0"]) ** p["II_alpha"] * evo2
    return n1, n2


def radio_sources(
    key: jax.Array,
    cosmo: theory.Cosmology,
    ra: np.ndarray,
    dec: np.ndarray,
    z: np.ndarray,
    M: np.ndarray,
    *,
    params: dict = RADIO_PARAMS,
    chi: np.ndarray | None = None,
) -> RadioSources:
    """FR-I and FR-II radio galaxies in every halo above `params["min_mass"]`.

    Counts are Poisson with the Sehgal et al. (2010) means; each source draws a
    uniform luminosity latent, its core-spectrum coefficients and its viewing angle.
    Only the occupation entries of `params` (and `min_mass`) are used here.
    Not differentiable (discrete draws); `radio_flux` is.
    """
    ra, dec, z, M = (np.asarray(a, np.float64) for a in (ra, dec, z, M))
    if chi is None:
        chi = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z)), np.float64)
    rng = _rng(key, 1)
    keep = np.flatnonzero(M > params["min_mass"])
    n1, n2 = _radio_counts(params, M[keep], z[keep])
    k1, k2 = rng.poisson(n1), rng.poisson(n2)
    host = np.concatenate([np.repeat(keep, k1), np.repeat(keep, k2)])
    n = host.size
    a = np.stack([rng.uniform(lo, hi, n) for lo, hi in _RADIO_A_RANGES], axis=-1)
    return RadioSources(
        ra=ra[host] % 360.0, dec=dec[host], z=z[host], chi=chi[host],
        fr2=np.concatenate([np.zeros(k1.sum(), bool), np.ones(k2.sum(), bool)]),
        u_lum=rng.random(n), a=a, cos_view=rng.random(n), host=host,
    )


def _exprel(t):
    """`expm1(t) / t`, smooth through `t = 0`."""
    small = jnp.abs(t) < 1e-4
    t_ = jnp.where(small, 1.0, t)
    return jnp.where(small, 1 + t / 2 + t**2 / 6, jnp.expm1(t_) / t_)


def _log1prel(t):
    """`log1p(t) / t`, smooth through `t = 0`."""
    small = jnp.abs(t) < 1e-4
    t_ = jnp.where(small, 1.0, t)
    return jnp.where(small, 1 - t / 2 + t**2 / 3, jnp.log1p(t_) / t_)


def _broken_power_law(u, m, n, L_b, L_min):
    """Inverse CDF of `dN/dL ~ (L/L_b)^(n-1)` from `L_min` to `L_b` and `(L/L_b)^(m-1)` above (XGPaint's
    `sehgal_LF` and, at `n = 0`, `sehgal_LFn0`).

    With `E = (1 - (L_min/L_b)^n) / n` (`ln(L_b/L_min)` at `n = 0`) and `d = u (E - 1/m) - E`, the
    luminosity is `L_b (1 + n d)^(1/n)` below the break (`d < 0`) and `L_b (1 + m d)^(1/m)` above.
    Written with `expm1(t)/t` and `log1p(t)/t`, it is smooth in `n` through `n = 0`.
    """
    a = jnp.log(L_min / L_b)
    E = -a * _exprel(n * a)
    d = u * (E - 1 / m) - E
    below = L_b * jnp.exp(d * _log1prel(n * d))
    above = L_b * (1 + m * d) ** (1 / m)
    return jnp.where(d < 0, below, above)


def radio_flux(params: dict, sources: RadioSources, nu_ghz: float) -> jax.Array:
    """Flux density (Jy) of each radio galaxy at observed frequency `nu_ghz`.

    The 151 MHz luminosity from the luminosity function splits into a lobe with
    spectrum `(nu / 151 MHz)^-0.8` and a Doppler-boosted core with spectrum
    `10^(a1 l + a2 l^2 + a3 l^3)`, `l = log10(nu / 1 GHz)`, normalised to 0.3 of its
    151 MHz value (Sehgal et al. 2010, XGPaint's `get_core_lobe_lum`).
    Differentiable with respect to `nu_ghz` and the `R_int`, `gamma`, `m`, `n`, `L_b` and `L_min`
    entries of `params`; the occupation entries enter only through `radio_sources`, so their
    gradient here is zero.
    """
    fr2 = jnp.asarray(sources.fr2)
    pick = lambda k: jnp.where(fr2, params["II_" + k], params["I_" + k])
    L151 = _broken_power_law(jnp.asarray(sources.u_lum), pick("m"), pick("n"), pick("L_b"), pick("L_min"))
    z = jnp.asarray(sources.z)
    nu = (1 + z) * nu_ghz * 1e9
    gamma, R_int = pick("gamma"), pick("R_int")
    b = jnp.sqrt(1 - gamma**-2)
    cv = jnp.asarray(sources.cos_view)
    R_obs = R_int * ((1 - b * cv) ** -2 + (1 + b * cv) ** -2) / 2
    L_int = L151 * (1 + R_int) / (1 + R_obs)
    L_lobe = L_int / (1 + R_int)
    L_core_151 = R_obs * L_lobe
    a = jnp.asarray(sources.a)
    poly = lambda l: a[:, 0] * l + a[:, 1] * l**2 + a[:, 2] * l**3
    f_core = 10 ** (poly(jnp.log10(nu / 1e9)) - poly(math.log10(0.151)))
    lum = 0.3 * L_core_151 * f_core + L_lobe * (nu / 151e6) ** -0.8  # W/Hz
    chi = jnp.asarray(sources.chi)
    return lum / (4 * math.pi * chi**2 * (1 + z)) / _MPC_M**2 / _JY


# ---------------------------------------------------------------------------
# Maps and units
# ---------------------------------------------------------------------------


def point_pixels(nside: int, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """RING pixel index of each point at `(ra, dec)` in degrees (host, once per catalog)."""
    base = ducc0.healpix.Healpix_Base(int(nside), "RING")
    theta, phi = np.radians(90.0 - np.asarray(dec, np.float64)), np.radians(np.asarray(ra, np.float64) % 360.0)
    return base.ang2pix(np.column_stack([theta, phi]))


def paint_points(nside: int, pix: jax.Array, flux: jax.Array) -> jax.Array:
    """Intensity map (flux per steradian) of point sources: each flux lands in its pixel `pix`.

    Differentiable with respect to `flux`.
    """
    npix = 12 * nside**2
    return jnp.zeros(npix, jnp.result_type(flux)).at[jnp.asarray(pix)].add(flux) * (npix / (4 * math.pi))


def tsz_spectrum(nu_ghz) -> jax.Array:
    """Nonrelativistic tSZ spectral function `f(x) = x coth(x / 2) - 4`, `x = h nu / k T_CMB`: `dT / T_CMB = f y`."""
    x = _H * jnp.asarray(nu_ghz) * 1e9 / (_K_B * T_CMB)
    return x / jnp.tanh(x / 2) - 4


def dB_dT(nu_ghz) -> jax.Array:
    """Derivative of the blackbody intensity at `T_CMB`, in Jy/sr per K."""
    nu = jnp.asarray(nu_ghz) * 1e9
    x = _H * nu / (_K_B * T_CMB)
    return 2 * _H * nu**3 / _C**2 * x * jnp.exp(x) / jnp.expm1(x) ** 2 / T_CMB / _JY


def intensity_to_temperature(intensity, nu_ghz) -> jax.Array:
    """CMB thermodynamic temperature (K) of an intensity (Jy/sr) at `nu_ghz`."""
    return intensity / dB_dT(nu_ghz)


def y_to_temperature(y, nu_ghz) -> jax.Array:
    """tSZ temperature (K) of a Compton-y map at `nu_ghz`."""
    return T_CMB * tsz_spectrum(nu_ghz) * y
