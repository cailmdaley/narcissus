"""Halo-based baryonification and gas painting of HEALPix matter shells.

Several operations share one set of halo profiles. `baryonify_shell` moves the mass
of each pixel of a lightcone shell radially around every halo of a halo
lightcone, by the displacement that turns the projected enclosed mass of a
dark-matter-only (DMO) halo into that of a dark-matter-plus-baryons (DMB) halo
(the map-level baryonification of Anbajagane, Pandey & Chang 2024, the
algorithm of BaryonForge's `BaryonifyShell`). `paint_shell` adds the projected
profile of a gas observable around every halo (Compton-y from hydrostatic or
Battaglia pressure, or the Thomson optical depth, with optional signed per-halo
weights), and `paint_ksz` paints the kinetic Sunyaev-Zel'dovich temperature shift
from optical depth times line-of-sight velocity. `aperture_photometry` predicts what a
disc-minus-ring stack on CMB maps measures from the same profiles. All read their profiles from a
`HaloTable` that `halo_table` builds from Schneider et al. (2019) (`model="s19"`,
`S19_PARAMS` or the Battaglia-calibrated tSZ preset `S19_TSZ_PARAMS`), Schneider
et al. (2025, arXiv:2507.07892; `model="s25"`, `S25_PARAMS`), or Battaglia et al.
(2012, 2016) AGN gas profiles (`model="battaglia"`, `BATTAGLIA_PARAMS`, matching
Websky / XGPaint for `y` and `tau`).

For lightcones without particle velocities, `linear_velocity_cls`,
`linear_velocity_rms`, `linear_velocity_shells`, and `halo_velocities` provide an exact
non-Limber linear-theory line-of-sight velocity field correlated with the matter shells,
with optional mass-filtered per-halo residual variance restoring the finite-size halo
3D linear RMS. Everything from the feedback parameters (and halo velocities) to the
maps is JAX and differentiable; only the halo-pixel geometry (`halo_pairs`) is computed
once per halo catalogue on the host.

Units: comoving Mpc, solar masses (no h), halo masses are `M_200c`, velocities
are km/s (positive receding), and kSZ maps default to microkelvin.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np
from scipy.special import chndtr

from ..cosmology import theory
from . import lognormal, sht
from .nbody import healpix_interp_weights

__all__ = [
    "S19_PARAMS",
    "S19_TSZ_PARAMS",
    "S25_PARAMS",
    "BATTAGLIA_PARAMS",
    "T_CMB_UK",
    "HaloTable",
    "HaloPairs",
    "halo_table",
    "halo_pairs",
    "baryonify_shell",
    "paint_shell",
    "paint_ksz",
    "aperture_photometry",
    "linear_velocity_cls",
    "linear_velocity_rms",
    "linear_velocity_shells",
    "halo_velocities",
    "r200c",
    "duffy08_concentration",
]

# Physical constants, as in CCL (BaryonForge's source)
_G_SI = 6.6743e-11
_MSUN_KG = 1.988409871e30
_MPC_M = 3.085677581491367e22
_RHO_CRIT0_H2 = 277536627203.6856  # h^2 Msun Mpc^-3
_G = _G_SI / _MPC_M**3 * _MSUN_KG  # Mpc^3 Msun^-1 s^-2
_SIGMA_T = 6.652458e-29  # m^2
_M_E = 9.10938e-31  # kg
_M_P = 1.67262e-27  # kg
_C = 2.99792458e8  # m s^-1
_Y_HE = 0.24
_PTH_TO_PE = (4 - 2 * _Y_HE) / (8 - 5 * _Y_HE)  # electron share of the thermal pressure
_MU_E = 1.0 / (1.0 - _Y_HE / 2)  # mass per electron in proton masses
T_CMB_UK = 2.7255e6  # CMB monopole temperature in microkelvin

_DELTA_C = 1.686
_CUTOFF = 1000.0  # Mpc, BaryonForge's soft cutoff of every 3D profile
_N_RELAX = 30  # adiabatic-relaxation iterations

S19_PARAMS: dict[str, float] = {
    # dark matter: truncation radius epsilon R_200c; relaxation a, n; two-halo bias q, p
    "epsilon": 4.0,
    "a": 0.3,
    "n": 2.0,
    "q": 0.707,
    "p": 0.3,
    # gas: core theta_co R, ejection theta_ej R, inner slope beta(M) = 3 (M/M_c)^mu_beta / (1 + (M/M_c)^mu_beta),
    # outer slopes gamma, delta
    "theta_ej": 4.0,
    "theta_co": 0.1,
    "M_c": 1e14,
    "mu_beta": 0.1,
    "gamma": 2.5,
    "delta": 7.0,
    "mu_theta_ej": 0.1,
    "mu_theta_co": 0.0,
    "mu_gamma": 0.0,
    "mu_delta": 0.0,
    "M_theta_ej": 5e13,
    "M_theta_co": 5e13,
    "M_gamma": 5e13,
    "M_delta": 5e13,
    "nu_theta_ej": 0.0,
    "nu_theta_co": 0.0,
    "nu_M_c": 0.0,
    "nu_gamma": 0.0,
    "nu_delta": 0.0,
    "zeta_theta_ej": 0.0,
    "zeta_theta_co": 0.0,
    "zeta_M_c": 0.0,
    "zeta_gamma": 0.0,
    "zeta_delta": 0.0,
    # stars: f_star = 2 A / ((M/M1)^tau + (M/M1)^eta), central galaxy with tau + tau_delta, eta + eta_delta,
    # Gaussian-truncated r^-2 profile of size epsilon_h R
    "A": 0.055,
    "M1": 3e11,
    "eta": 0.3,
    "eta_delta": 0.1,
    "tau": -1.5,
    "tau_delta": 0.0,
    "epsilon_h": 0.015,
    "mu_epsilon_h": 0.0,
    "M_epsilon_h": 1e14,
    "nu_A": 0.0,
    "nu_M1": 0.0,
    "nu_eta": 0.0,
    "nu_eta_delta": 0.0,
    "nu_tau": 0.0,
    "nu_tau_delta": 0.0,
    "nu_epsilon_h": 0.0,
    "zeta_A": 0.0,
    "zeta_M1": 0.0,
    "zeta_eta": 0.0,
    "zeta_eta_delta": 0.0,
    "zeta_tau": 0.0,
    "zeta_tau_delta": 0.0,
    "zeta_epsilon_h": 0.0,
    # non-thermal pressure fraction alpha_nt f(z) (r / R)^gamma_nt
    "alpha_nt": 0.2,
    "nu_nt": 0.5,
    "gamma_nt": 0.5,
}

# Schneider et al. (2019) gas parameters calibrated to match Battaglia et al. (2012) AGN
# one-halo Compton-y power C_ell^{yy} to 0.5% across ell = 300..3000 while retaining full
# S19 baryonification displacements (`validation/diagnose_ksz_tsz.py`).
S19_TSZ_PARAMS: dict[str, float] = {
    **S19_PARAMS,
    "M_c": 1.6783e13,
    "mu_beta": 0.6545,
    "theta_ej": 4.0163,
    "theta_co": 0.1327,
    "gamma": 1.8314,
    "alpha_nt": 0.23,
}

# Battaglia et al. (2012, ApJ 758, 75) AGN thermal pressure for `y` and Battaglia et al.
# (2016, JCAP 08, 058) AGN gas density for `tau`, matching Websky / XGPaint (`model="battaglia"`).
BATTAGLIA_PARAMS: dict[str, float] = {
    # Pressure: P_th / P_200 = P0 * (x / xc_p)^gamma_p * (1 + (x / xc_p)^alpha_p)^(-beta_p)
    "P0": 18.1,
    "P0_alpha_m": 0.154,
    "P0_alpha_z": -0.758,
    "xc_p": 0.497,
    "xc_p_alpha_m": -0.00865,
    "xc_p_alpha_z": 0.731,
    "beta_p": 4.35,
    "beta_p_alpha_m": 0.0393,
    "beta_p_alpha_z": 0.415,
    "alpha_p": 1.0,
    "gamma_p": -0.3,
    # Gas density: rho_gas / (f_b rho_crit) = rho0 * (x / xc_g)^gamma_g * (1 + (x / xc_g)^alpha_g)^(-(beta_g + gamma_g) / alpha_g)
    "rho0": 4000.0,
    "rho0_alpha_m": 0.29,
    "rho0_alpha_z": -0.66,
    "xc_g": 0.5,
    "alpha_g": 0.88,
    "alpha_g_alpha_m": -0.03,
    "alpha_g_alpha_z": 0.19,
    "beta_g": 3.83,
    "beta_g_alpha_m": 0.04,
    "beta_g_alpha_z": -0.025,
    "gamma_g": -0.2,
    # 3D truncation radius in units of R_200c
    "r_cut_r200": 10.0,
}

# Schneider et al. (2025) parameters (arXiv:2507.07892), as implemented in BaryonForge's `Schneider25`.
S25_PARAMS: dict[str, float] = {
    # dark matter: truncation epsilon(nu) = max(epsilon0 - epsilon1 * nu, 1e-3); two-halo exclusion and bias
    "epsilon0": 4.0,
    "epsilon1": 0.5,
    "alpha_excl": 0.4,
    "q": 0.707,
    "p": 0.3,
    # non-iterative collisionless relaxation: Q_i(z) = q_i + nu_q_i * z
    "q0": 0.075,
    "q1": 0.25,
    "q2": 0.8,
    "nu_q0": 0.0,
    "nu_q1": 0.0,
    "nu_q2": 0.0,
    "nstep": 1.5,
    # hot gas: (1 + (r / (theta_c R))^alpha)^(-beta/alpha) * (1 + (r / (eps R))^gamma)^(-delta/gamma)
    "theta_c": 0.3,
    "M_c": 1e15,
    "mu_beta": 0.8,
    "alpha": 1.0,
    "gamma": 1.5,
    "delta": 7.0,
    "mu_theta_c": 0.0,
    "mu_alpha": 0.0,
    "mu_gamma": 0.0,
    "mu_delta": 0.0,
    "M_theta_c": 1e14,
    "M_alpha": 1e14,
    "M_gamma": 1e14,
    "M_delta": 1e14,
    "nu_theta_c": 0.5,
    "nu_M_c": 0.0,
    "nu_alpha": 0.0,
    "nu_gamma": 0.0,
    "nu_delta": 0.0,
    "zeta_theta_c": 0.0,
    "zeta_M_c": 0.0,
    "zeta_alpha": 0.0,
    "zeta_gamma": 0.0,
    "zeta_delta": 0.0,
    # cold inner gas: f_iga = f_cga * c_iga * (1 + z)^nu_c_iga, tapered below r_min_iga (comoving Mpc)
    "c_iga": 0.1,
    "nu_c_iga": 1.5,
    "r_min_iga": 5e-3 / 0.7,
    # stars: f_star = Nstar / ((M / Mstar)^tau + (M / Mstar)^eta), central galaxy r^-2 exp(-r / (epsilon_cga R))
    "Nstar": 0.03,
    "Mstar": 3e11,
    "eta": 0.1,
    "eta_delta": 0.22,
    "tau": -1.376,
    "tau_delta": 0.0,
    "epsilon_cga": 0.03,
    # non-thermal pressure fraction alpha_nt f(z) (r / R)^gamma_nt
    "alpha_nt": 0.1,
    "nu_nt": 0.5,
    "gamma_nt": 0.8,
}


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class HaloTable:
    """Halo profiles tabulated on `(z, M, c, r)`.

    `displacement` is the radial displacement (comoving Mpc) of a pixel at projected
    comoving distance `r` from a halo; `y` the Compton-y and `tau` the Thomson
    optical depth of the halo at that distance. Arrays have shape `(nz, nM, nc, nr)`;
    `r` is log-spaced.
    """

    z: jax.Array
    M: jax.Array
    c: jax.Array
    r: jax.Array
    displacement: jax.Array
    y: jax.Array
    tau: jax.Array

    def tree_flatten(self):
        return (self.z, self.M, self.c, self.r, self.displacement, self.y, self.tau), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class HaloPairs:
    """Every (halo, pixel) pair within `epsilon_max R_200c` of a halo, padded into chunks.

    `pix` are the distinct pixels touched (RING), `pix_vec` their unit vectors;
    `slot` (chunks, chunk) indexes `pix` and `halo` the catalogue for each pair;
    padding pairs have `valid = False`. `halo_vec`, `chi` and `r200` (comoving Mpc)
    describe the haloes.
    """

    pix: jax.Array
    pix_vec: jax.Array
    slot: jax.Array
    halo: jax.Array
    valid: jax.Array
    halo_vec: jax.Array
    chi: jax.Array
    r200: jax.Array
    nside: int
    epsilon_max: float

    def tree_flatten(self):
        children = (self.pix, self.pix_vec, self.slot, self.halo, self.valid, self.halo_vec, self.chi, self.r200)
        return children, (self.nside, self.epsilon_max)

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children, *aux)


# ---------------------------------------------------------------------------
# Halo model
# ---------------------------------------------------------------------------


def r200c(cosmo: theory.Cosmology, M: jax.Array, z: jax.Array) -> jax.Array:
    """Comoving radius in Mpc enclosing 200 times the critical density, for `M_200c` in solar masses."""
    rho_c = _RHO_CRIT0_H2 * cosmo.h**2 * theory.hubble_e(cosmo, z) ** 2
    return (3.0 * M / (800.0 * math.pi * rho_c)) ** (1.0 / 3.0) * (1.0 + z)


def duffy08_concentration(M: jax.Array, z: jax.Array, h: float) -> jax.Array:
    """`c_200c(M, z)` of Duffy et al. (2008), full sample, for `M_200c` in solar masses."""
    return 5.71 * (M * h / 2e12) ** -0.084 * (1.0 + z) ** -0.47


def _soft_cutoff(r):
    return 1.0 / (1.0 + jnp.exp(jnp.minimum(2.0 * (r - _CUTOFF), 700.0)))


def _scaling(p, name, M, z, c, mass=True):
    """`p[name] (M / M_name)^mu_name (1 + z)^nu_name c^zeta_name`, the S19 mass, redshift and concentration scaling."""
    out = p[name] * (1.0 + z) ** p[f"nu_{name}"] * c ** p[f"zeta_{name}"]
    return out * (M / p[f"M_{name}"]) ** p[f"mu_{name}"] if mass else out


def _star_fractions(p, M, z, c, f_bar):
    A = _scaling(p, "A", M, z, c, mass=False)
    M1 = _scaling(p, "M1", M, z, c, mass=False)
    eta = _scaling(p, "eta", M, z, c, mass=False)
    tau = _scaling(p, "tau", M, z, c, mass=False)
    eta_cga = eta + _scaling(p, "eta_delta", M, z, c, mass=False)
    tau_cga = tau + _scaling(p, "tau_delta", M, z, c, mass=False)
    f_star = jnp.clip(2 * A / ((M / M1) ** tau + (M / M1) ** eta), 1e-10, f_bar)
    f_cga = jnp.clip(2 * A / ((M / M1) ** tau_cga + (M / M1) ** eta_cga), 1e-10, f_star)
    f_sga = jnp.clip(f_star - f_cga, 1e-10, None)
    f_gas = jnp.clip(f_bar - f_star, 1e-10, None)
    return f_cga, f_sga, f_gas


def _trapz_mass(rho_fn, r_lo, r_hi, n=500):
    """`int 4 pi r^2 rho dr` by the trapezoid rule on `n` log-spaced radii (BaryonForge's normalisation integrals)."""
    t = jnp.linspace(0.0, 1.0, n)
    r = r_lo[..., None] * (r_hi / r_lo)[..., None] ** t
    return jnp.trapezoid(4 * math.pi * r**2 * rho_fn(r), r, axis=-1)


def _cumulative(r, rho):
    """Enclosed mass at each node of the log grid `r`, from shell masses by the trapezoid rule in `ln r`.

    The mass inside the first node is that of a power law matching the first two nodes.
    """
    g = 4 * math.pi * r**3 * rho
    dlnr = jnp.log(r[1] / r[0])
    slope = jnp.log(rho[..., 1] / rho[..., 0]) / dlnr
    core = g[..., 0] / jnp.maximum(3.0 + slope, 0.5)
    shells = 0.5 * dlnr * (g[..., 1:] + g[..., :-1])
    return jnp.concatenate([core[..., None], core[..., None] + jnp.cumsum(shells, axis=-1)], axis=-1)


def _interp_uniform(x, x0, dx, f):
    """Linear interpolation (and extrapolation) of `f (..., n)`, tabulated at `x0 + i dx`, at `x (..., m)`."""
    n = f.shape[-1]
    t = (x - x0) / dx
    i = jnp.clip(jnp.floor(t), 0, n - 2).astype(jnp.int32)
    w = t - i
    return jnp.take_along_axis(f, i, axis=-1) * (1 - w) + jnp.take_along_axis(f, i + 1, axis=-1) * w


def _xi_linear(cosmo, z, r, n_k=8192):
    """Linear matter correlation function `xi(r, z)` on radii `r` (Mpc), shape `(nz, nr)`."""
    k = jnp.geomspace(1e-5, 1e2, n_k)
    pk = theory.linear_matter_power(cosmo, k, z)
    d2 = k**3 * pk / (2 * math.pi**2) * jnp.exp(-((k / 50.0) ** 2))
    kr = k[None, :] * r[:, None]
    j0 = jnp.where(kr < 1e-4, 1.0 - kr**2 / 6.0, jnp.sin(kr) / jnp.where(kr < 1e-4, 1.0, kr))
    return jnp.trapezoid(d2[:, None, :] * j0[None], jnp.log(k), axis=-1)


def _sigma_m(cosmo, M, z, n_k=2048):
    """RMS linear density in a top hat of mass `M`, shape `(nz, nM)`."""
    k = jnp.geomspace(1e-5, 1e2, n_k)
    pk = theory.linear_matter_power(cosmo, k, z)
    rho_m = cosmo.omega_m * _RHO_CRIT0_H2 * cosmo.h**2
    R = (3 * M / (4 * math.pi * rho_m)) ** (1.0 / 3.0)
    return jnp.sqrt(jax.vmap(lambda p: jax.vmap(lambda rr: theory._sigma_r_sq(k, p, rr))(R))(pk))


def _profiles_s19(p, cosmo, z, M, c, r, xi, sigma):
    """3D Schneider et al. (2019) halo components on `r` for one `(z, M, c)` curve."""
    f_bar = cosmo.omega_b / cosmo.omega_m
    R = r200c(cosmo, M, z)
    r_s, r_t = R / c, p["epsilon"] * R

    def nfw_shape(x):
        return 1.0 / (x / r_s * (1 + x / r_s) ** 2) / (1 + (x / r_t) ** 2) ** 2

    rho_nfw0 = M / _trapz_mass(nfw_shape, jnp.asarray(1e-6), R)

    def nfw(x):
        return rho_nfw0 * nfw_shape(x) * _soft_cutoff(x)

    m_tot = _trapz_mass(nfw, jnp.asarray(1e-6), jnp.asarray(1e3))
    f_cga, f_sga, f_gas = _star_fractions(p, M, z, c, f_bar)

    beta = 3 * (M / _scaling(p, "M_c", M, z, c, mass=False)) ** p["mu_beta"]
    beta = beta / (1 + (M / _scaling(p, "M_c", M, z, c, mass=False)) ** p["mu_beta"])
    r_co = _scaling(p, "theta_co", M, z, c) * R
    r_ej = _scaling(p, "theta_ej", M, z, c) * R
    delta = _scaling(p, "delta", M, z, c)
    gamma = _scaling(p, "gamma", M, z, c)

    def gas_shape(x):
        return 1 / (1 + x / r_co) ** beta / (1 + (x / r_ej) ** gamma) ** ((delta - beta) / gamma)

    gas_norm = f_gas * m_tot / _trapz_mass(gas_shape, jnp.asarray(1e-6), jnp.asarray(1e3))
    r_h = _scaling(p, "epsilon_h", M, z, c) * R

    rho_dm = nfw(r)
    rho_gas = gas_norm * gas_shape(r) * _soft_cutoff(r)
    rho_cga = f_cga * m_tot / (4 * math.pi**1.5 * r_h) / r**2 * jnp.exp(-((r / 2 / r_h) ** 2)) * _soft_cutoff(r)

    m_dm = _cumulative(r, rho_dm)
    m_gas = _cumulative(r, rho_gas)
    m_cga = _cumulative(r, rho_cga)

    # adiabatic relaxation of the collisionless matter (dark matter and satellite stars)
    lnr = jnp.log(r)
    x0, dx = lnr[0], lnr[1] - lnr[0]
    ln_m_dm, ln_m_cga, ln_m_gas = jnp.log(m_dm), jnp.log(m_cga), jnp.log(m_gas)
    f_clm = 1 - f_bar + f_sga

    def relax(xi_r, _):
        ln_rf = lnr + jnp.log(xi_r)
        m_f = f_clm * m_dm + jnp.exp(_interp_uniform(ln_rf, x0, dx, ln_m_cga)) + jnp.exp(
            _interp_uniform(ln_rf, x0, dx, ln_m_gas)
        )
        return p["a"] * ((m_dm / m_f) ** p["n"] - 1) + 1, None

    xi_r, _ = jax.lax.scan(relax, jnp.ones_like(r), None, length=_N_RELAX)
    m_clm = f_clm * jnp.exp(_interp_uniform(lnr - jnp.log(xi_r), x0, dx, ln_m_dm))

    at_100 = jnp.array([math.log(100.0)])
    m_dmb_100 = sum(_interp_uniform(at_100, x0, dx, m) for m in (m_clm, m_cga, m_gas))
    factor = _interp_uniform(at_100, x0, dx, m_dm)[0] / m_dmb_100[0]
    m_1h = factor * (m_clm + m_cga + m_gas)

    rho_m = cosmo.omega_m * _RHO_CRIT0_H2 * cosmo.h**2
    nu = _DELTA_C / sigma
    qnu2 = p["q"] * nu**2
    bias = 1 + (qnu2 - 1) / _DELTA_C + 2 * p["p"] / _DELTA_C / (1 + qnu2 ** p["p"])
    m_2h = _cumulative(r, rho_m * (1 + bias * xi) * _soft_cutoff(r))
    return m_dm + m_2h, m_1h + m_2h, m_1h, rho_gas, R


def _profiles_s25(p, cosmo, z, M, c, r, xi, sigma):
    """3D Schneider et al. (2025) halo components on `r` for one `(z, M, c)` curve.

    Returns enclosed masses of DMO, DMB, and one-halo DMB (including both hot and
    cold inner gas), and the hot-gas density used for pressure, `y`, and `tau`.
    """
    f_bar = cosmo.omega_b / cosmo.omega_m
    R = r200c(cosmo, M, z)
    nu = _DELTA_C / sigma
    eps = jnp.maximum(p["epsilon0"] - p["epsilon1"] * nu, 1e-3)
    r_s, r_t = R / c, eps * R

    def nfw_shape(x):
        return 1.0 / (x / r_s * (1.0 + x / r_s) ** 2) / (1.0 + (x / r_t) ** 2) ** 2

    rho_nfw0 = M / _trapz_mass(nfw_shape, jnp.asarray(1e-6), R)

    def nfw(x):
        return rho_nfw0 * nfw_shape(x) * _soft_cutoff(x)

    # BaryonForge's Schneider25Profiles integrates component normalizations to 10 Mpc.
    r_max_norm = jnp.asarray(10.0)
    m_tot = _trapz_mass(nfw, jnp.asarray(1e-6), r_max_norm)

    eta_cga = p["eta"] + p["eta_delta"]
    tau_cga = p["tau"] + p["tau_delta"]
    f_star = jnp.clip(p["Nstar"] / ((M / p["Mstar"]) ** p["tau"] + (M / p["Mstar"]) ** p["eta"]), 1e-10, f_bar)
    f_cga = jnp.clip(p["Nstar"] / ((M / p["Mstar"]) ** tau_cga + (M / p["Mstar"]) ** eta_cga), 1e-10, f_star)
    f_sga = jnp.clip(f_star - f_cga, 1e-10, None)
    f_iga = jnp.clip(f_cga * p["c_iga"] * (1.0 + z) ** p["nu_c_iga"], 1e-10, f_bar - f_star)
    f_hga = jnp.clip(f_bar - f_star - f_iga, 1e-10, f_bar)

    r_cga = p["epsilon_cga"] * R

    def cga_shape(x):
        return x ** -2 * jnp.exp(-x / r_cga)

    rho_cga = f_cga * m_tot / _trapz_mass(cga_shape, jnp.asarray(1e-6), r_max_norm) * cga_shape(r) * _soft_cutoff(r)

    M_c = _scaling(p, "M_c", M, z, c, mass=False)
    mc_ratio = (M / M_c) ** p["mu_beta"]
    beta = 3.0 * mc_ratio / (1.0 + mc_ratio)
    r_c = _scaling(p, "theta_c", M, z, c) * R
    alpha = _scaling(p, "alpha", M, z, c)
    gamma = _scaling(p, "gamma", M, z, c)
    delta = _scaling(p, "delta", M, z, c)

    def hga_shape(x):
        return (1.0 + (x / r_c) ** alpha) ** (-beta / alpha) * (1.0 + (x / r_t) ** gamma) ** (-delta / gamma)

    rho_hga = f_hga * m_tot / _trapz_mass(hga_shape, jnp.asarray(1e-6), r_max_norm) * hga_shape(r) * _soft_cutoff(r)

    r_min_iga = p["r_min_iga"]

    def iga_shape(x, *, cut=False):
        t = jnp.clip(jnp.log10(x / r_min_iga) / 0.02, -50.0, 50.0)
        w = 0.5 * (1.0 + jnp.tanh(t))
        outer = x ** -3 * jnp.exp(-x / R)
        if cut:
            outer = outer * _soft_cutoff(x)
        return (1.0 - w) * cosmo.h**3 + w * outer

    rho_iga = f_iga * m_tot / _trapz_mass(iga_shape, jnp.asarray(1e-6), r_max_norm) * iga_shape(r, cut=True)

    rho_dm = nfw(r)
    m_dm = _cumulative(r, rho_dm)
    m_cga = _cumulative(r, rho_cga)
    m_hga = _cumulative(r, rho_hga)
    m_iga = _cumulative(r, rho_iga)

    # Non-iterative relaxation of collisionless matter (dark matter and satellite stars);
    # Schneider et al. (2025) defines rel_frac = r_i / r_f.
    Q0 = p["q0"] + p["nu_q0"] * z
    Q1 = p["q1"] + p["nu_q1"] * z
    Q2 = p["q2"] + p["nu_q2"] * z
    r_step = eps / p["epsilon0"] * R
    xi0 = Q0 / (1.0 + (r / r_step) ** p["nstep"])
    xi1 = Q1 * (m_cga / m_dm - f_cga)
    xi2 = Q1 * (m_iga / m_dm - f_iga)
    xi3 = Q2 * (m_hga / m_dm - f_hga)
    rel_frac = jnp.maximum(1.0 + xi0 + xi1 + xi2 + xi3, 1e-6)

    lnr = jnp.log(r)
    x0, dx = lnr[0], lnr[1] - lnr[0]
    f_clm = 1.0 - f_bar + f_sga
    m_clm_raw = f_clm * jnp.exp(_interp_uniform(lnr + jnp.log(rel_frac), x0, dx, jnp.log(m_dm)))
    # Drop any finite-mass offset at r[0] and clip negative shells, matching BaryonForge's
    # differentiation of ln M_clm followed by clipping rho_clm >= 0 and re-integration.
    m_clm = jnp.concatenate([jnp.zeros(1, dtype=r.dtype), jnp.cumsum(jnp.maximum(jnp.diff(m_clm_raw), 0.0))])

    m_gas = m_hga + m_iga
    at_100 = jnp.array([math.log(100.0)])
    m_dmb_100 = sum(_interp_uniform(at_100, x0, dx, m) for m in (m_clm, m_cga, m_gas))
    factor = _interp_uniform(at_100, x0, dx, m_dm)[0] / m_dmb_100[0]
    m_1h = factor * (m_clm + m_cga + m_gas)

    rho_m = cosmo.omega_m * _RHO_CRIT0_H2 * cosmo.h**2
    qnu2 = p["q"] * nu**2
    bias = 1.0 + (qnu2 - 1.0) / _DELTA_C + 2.0 * p["p"] / _DELTA_C / (1.0 + qnu2 ** p["p"])
    f_excl = 1.0 - jnp.exp(-p["alpha_excl"] * jnp.clip(r / R, 0.0, 30.0))
    m_2h = _cumulative(r, f_excl * rho_m * (1.0 + bias * xi) * _soft_cutoff(r))
    return m_dm + m_2h, m_1h + m_2h, m_1h, rho_hga, R


def _cylinder_weights(r, R, L, n_sub=16):
    """Share of the mass between consecutive nodes of `r` inside a cylinder of radius `R` and half-length `L`.

    A spherical shell of radius `s` lies inside the cylinder for `|cos theta|` between
    `sqrt(1 - R^2 / s^2)` and `L / s`; the share is averaged over `n_sub` radii per shell.
    Returns `(nR, nr)`: the first column is the mass inside the first node.
    """
    lnr = np.log(r)
    t = (np.arange(n_sub) + 0.5) / n_sub
    s = np.exp(lnr[:-1, None] + t[None, :] * np.diff(lnr)[:, None])  # (nr - 1, n_sub)
    R = np.asarray(R)[:, None, None]
    lo = np.sqrt(np.clip(1 - R**2 / s**2, 0, None))
    f = np.clip(np.minimum(1.0, L / s) - lo, 0, 1).mean(axis=-1)
    return np.concatenate([np.ones((R.shape[0], 1)), f], axis=1)


def _projection_weights(r, R, L, n_t=1025):
    """Matrix taking a 3D profile on the log grid `r` to `2 int_0^L f(sqrt(l^2 + R^2)) dl` at each `R`.

    Substitutes `l = R sinh t` and integrates by Simpson's rule in `t`, with the profile
    linear in `ln r` between nodes. Shape `(nR, nr)`.
    """
    lnr = np.log(r)
    x0, dx, n = lnr[0], lnr[1] - lnr[0], r.size
    K = np.zeros((R.size, n))
    w = np.ones(n_t)
    w[1:-1:2], w[2:-1:2] = 4, 2
    for j, Rj in enumerate(R):
        T = np.arcsinh(L / Rj)
        t = np.linspace(0, T, n_t)
        rr = Rj * np.cosh(t)
        weight = 2 * (T / (n_t - 1) / 3) * w * rr
        u = (np.log(rr) - x0) / dx
        i = np.clip(np.floor(u).astype(int), 0, n - 2)
        f = u - i
        np.add.at(K[j], i, weight * (1 - f))
        np.add.at(K[j], i + 1, weight * f)
    return K


def _profiles_battaglia(p, cosmo, z, M, r):
    """Battaglia et al. (2012) physical thermal pressure and Battaglia et al. (2016) physical gas density.

    Returns `(P_th_phys, rho_gas_phys)` on comoving radii `r`, in physical units
    (`Msun Mpc^-1 s^-2` and `Msun Mpc^-3`), truncated at `r_cut_r200 * R_200c`.
    """
    f_bar = cosmo.omega_b / cosmo.omega_m
    R_com = r200c(cosmo, M, z)
    R_phys = R_com / (1.0 + z)
    rho_c = _RHO_CRIT0_H2 * cosmo.h**2 * theory.hubble_e(cosmo, z) ** 2
    x = r / R_com
    m14 = M / 1e14
    zp = 1.0 + z
    mask = (x <= p["r_cut_r200"]).astype(r.dtype) * _soft_cutoff(r)

    P0 = p["P0"] * m14 ** p["P0_alpha_m"] * zp ** p["P0_alpha_z"]
    xc_p = p["xc_p"] * m14 ** p["xc_p_alpha_m"] * zp ** p["xc_p_alpha_z"]
    beta_p = p["beta_p"] * m14 ** p["beta_p_alpha_m"] * zp ** p["beta_p_alpha_z"]
    xp = x / xc_p
    P200_phys = _G * M * 200.0 * rho_c * f_bar / (2.0 * R_phys)
    P_th_phys = P200_phys * P0 * xp ** p["gamma_p"] * (1.0 + xp ** p["alpha_p"]) ** (-beta_p) * mask

    rho0 = p["rho0"] * m14 ** p["rho0_alpha_m"] * zp ** p["rho0_alpha_z"]
    alpha_g = p["alpha_g"] * m14 ** p["alpha_g_alpha_m"] * zp ** p["alpha_g_alpha_z"]
    beta_g = p["beta_g"] * m14 ** p["beta_g_alpha_m"] * zp ** p["beta_g_alpha_z"]
    xg = x / p["xc_g"]
    rho_gas_phys = (
        f_bar * rho_c * rho0 * xg ** p["gamma_g"]
        * (1.0 + xg ** alpha_g) ** (-(beta_g + p["gamma_g"]) / alpha_g)
        * mask
    )
    return P_th_phys, rho_gas_phys


# @sc [decision:astrophysics_and_cmb.baryonic_feedback]
def halo_table(
    params: dict,
    cosmo: theory.Cosmology,
    z: jax.Array,
    M: jax.Array,
    c: jax.Array,
    *,
    proj_cutoff: float,
    model: str = "s19",
    r: np.ndarray | None = None,
    n_grid: int = 4096,
) -> HaloTable:
    """Displacement, Compton-y and optical-depth profiles on a `(z, M, c, r)` grid.

    For each node, the DMO and DMB haloes of either the Schneider et al. (2019)
    (`model="s19"`) or Schneider et al. (2025) (`model="s25"`) model give their mass
    enclosed in a cylinder of radius `R` and depth `2 proj_cutoff` along the line of
    sight; the displacement `d(R)` solves `M_DMB(R + d) = M_DMO(R)`. Pressure is
    hydrostatic in the DMB one-halo mass, times one minus the non-thermal fraction;
    `y` and `tau` are its and the electron density's projections over the same depth,
    in physical units at the halo's redshift. For `model="s25"`, `y` and `tau` use
    only the ionized hot-gas phase (`HotGas`), while total matter includes the cold
    inner gas as well.

    For `model="battaglia"`, `y` uses the Battaglia et al. (2012) AGN thermal pressure
    profile, `tau` uses the Battaglia et al. (2016) AGN gas density profile (matching
    Websky / XGPaint), and `displacement` is zero (no matter redistribution).

    Differentiable with respect to `params` and the grid values.

    Parameters
    ----------
    params
        Model parameters: keys of `S19_PARAMS` (or `S19_TSZ_PARAMS`) for `"s19"`,
        `S25_PARAMS` for `"s25"`, or `BATTAGLIA_PARAMS` for `"battaglia"`.
    cosmo
        Cosmology (`sigma_8` or `A_s`; `m_nu = 0` to compare with CCL's defaults).
    z, M, c
        Redshift, `M_200c` (solar masses) and concentration nodes, each 1D.
    proj_cutoff
        Half-depth of the projection, comoving Mpc: half the shell thickness.
    model
        Profile set: `"s19"` (Schneider et al. 2019), `"s25"` (Schneider et al. 2025),
        or `"battaglia"` (Battaglia et al. 2012 pressure + 2016 density).
    r
        Log-spaced projected radii, comoving Mpc (default 1024 from 1e-3 to 300).
    n_grid
        Log-spaced radii of the 3D profiles, from 1e-8 Mpc to beyond `sqrt(r_max^2 + proj_cutoff^2)`.

    Returns
    -------
    HaloTable
    """
    if model not in ("s19", "s25", "battaglia"):
        raise ValueError(f"Unknown profile model {model!r}; expected 's19', 's25', or 'battaglia'")
    r = np.geomspace(1e-3, 300.0, 1024) if r is None else np.asarray(r, dtype=np.float64)
    r_hi = max(2e3, 1.1 * math.hypot(r[-1], proj_cutoff))
    r3 = np.geomspace(1e-8, r_hi, n_grid)
    K = jnp.asarray(_projection_weights(r3, r, proj_cutoff))
    z, M, c = jnp.asarray(z, dtype=jnp.float64), jnp.asarray(M, dtype=jnp.float64), jnp.asarray(c, dtype=jnp.float64)
    r3j = jnp.asarray(r3)

    if model == "battaglia":
        y_pref = _SIGMA_T / (_M_E * _C**2) * _MSUN_KG * _PTH_TO_PE
        tau_pref = _SIGMA_T / _MPC_M**2 / (_MU_E * _M_P / _MSUN_KG)

        def b_curve(zi, Mi):
            P_phys, rho_phys = _profiles_battaglia(params, cosmo, zi, Mi, r3j)
            inv_a = 1.0 / (1.0 + zi)
            y = y_pref * inv_a * (K @ P_phys)
            tau = tau_pref * inv_a * (K @ rho_phys)
            return y, tau

        zz, MM = jnp.meshgrid(z, M, indexing="ij")
        y_zm, tau_zm = jax.lax.map(jax.checkpoint(lambda a: b_curve(*a)), (zz.ravel(), MM.ravel()))
        y_zm = y_zm.reshape(z.size, M.size, 1, r.size)
        tau_zm = tau_zm.reshape(z.size, M.size, 1, r.size)
        shape = (z.size, M.size, c.size, r.size)
        y_full = jnp.broadcast_to(y_zm, shape)
        tau_full = jnp.broadcast_to(tau_zm, shape)
        return HaloTable(z, M, c, jnp.asarray(r), jnp.zeros(shape, dtype=y_full.dtype), y_full, tau_full)

    profile_fn = _profiles_s19 if model == "s19" else _profiles_s25
    W = jnp.asarray(_cylinder_weights(r3, r, proj_cutoff))
    xi = _xi_linear(cosmo, z, r3j)  # (nz, n_grid)
    sigma = _sigma_m(cosmo, M, z)  # (nz, nM)

    def curve(zi, Mi, ci, xi_z, sig):
        m_dmo, m_dmb, m_1h, rho_gas, R = profile_fn(params, cosmo, zi, Mi, ci, r3j, xi_z, sig)

        # cylinder masses on the projected grid, then invert
        def cyl(m):
            return W @ jnp.concatenate([m[:1], jnp.diff(m)])

        ln_dmo, ln_dmb = jnp.log(cyl(m_dmo)), jnp.log(cyl(m_dmb))
        lnR = jnp.log(jnp.asarray(r))
        inside = (ln_dmo >= ln_dmb[0]) & (ln_dmo <= ln_dmb[-1])
        disp = jnp.where(inside, jnp.exp(jnp.interp(ln_dmo, ln_dmb, lnR)) - jnp.asarray(r), 0.0)

        # hydrostatic pressure from outside in, in Msun Mpc^-1 s^-2 (comoving)
        lnr = jnp.log(r3j)
        dP = _G * m_1h * rho_gas / r3j
        P = jnp.concatenate([jnp.cumsum((0.5 * (dP[1:] + dP[:-1]) * (lnr[1] - lnr[0]))[::-1])[::-1], jnp.zeros(1)])
        f_max = 6.0 ** -params["gamma_nt"] / params["alpha_nt"]
        f_z = jnp.minimum((1 + zi) ** params["nu_nt"], (f_max - 1) * jnp.tanh(params["nu_nt"] * zi) + 1)
        f_nt = jnp.clip(params["alpha_nt"] * f_z * (r3j / R) ** params["gamma_nt"], 0, 1)
        a3 = (1 + zi) ** 3
        y = (_SIGMA_T / (_M_E * _C**2) * _MSUN_KG * _PTH_TO_PE) * a3 * (K @ (P * (1 - f_nt)))
        tau = (_SIGMA_T / _MPC_M**2 / (_MU_E * _M_P / _MSUN_KG)) * (1 + zi) ** 2 * (K @ rho_gas)
        return disp, y, tau

    zz, MM, cc = jnp.meshgrid(z, M, c, indexing="ij")
    xi_b = jnp.broadcast_to(xi[:, None, None, :], zz.shape + xi.shape[-1:])
    sig_b = jnp.broadcast_to(sigma[:, :, None], zz.shape)
    flat = [a.reshape((-1,) + a.shape[3:]) for a in (zz, MM, cc, xi_b, sig_b)]
    disp, y, tau = jax.lax.map(jax.checkpoint(lambda a: curve(*a)), tuple(flat))
    shape = zz.shape + (r.size,)
    return HaloTable(z, M, c, jnp.asarray(r), disp.reshape(shape), y.reshape(shape), tau.reshape(shape))


# ---------------------------------------------------------------------------
# Halo-pixel geometry (host)
# ---------------------------------------------------------------------------


def _ring_geometry(nside):
    """Colatitude, first pixel, pixel count and half-pixel shift of the RING rings `1 .. 4 nside - 1`."""
    ring = np.arange(1, 4 * nside)
    north = np.where(ring > 2 * nside, 4 * nside - ring, ring)
    npix = 12 * nside * nside
    cap = north < nside
    z = np.where(cap, 1 - north**2 / (3.0 * nside**2), (2 * nside - north) * 2.0 / (3 * nside))
    nr = np.where(cap, 4 * north, 4 * nside)
    start = np.where(cap, 2 * north * (north - 1), 2 * nside * (nside - 1) + (north - nside) * 4 * nside)
    shift = np.where(cap, 1, ((north - nside) & 1) == 0).astype(float)
    south = ring > 2 * nside
    z = np.where(south, -z, z)
    start = np.where(south, npix - start - nr, start)
    return np.arccos(z), start, nr, shift


def _ring_vec(theta, nr, shift, j):
    """Unit vectors of pixels `j` of rings with colatitude `theta`, `nr` pixels and half-pixel `shift`."""
    phi = (j + 0.5 * shift) * (2 * np.pi / nr)
    st = np.sin(theta)
    return np.stack([st * np.cos(phi), st * np.sin(phi), np.cos(theta)], axis=-1)


def _pix2vec(pix, nside):
    theta, start, nr, shift = _ring_geometry(nside)
    ring = np.searchsorted(start, pix, side="right") - 1
    return _ring_vec(theta[ring], nr[ring], shift[ring], pix - start[ring])


def _query_discs(nside, theta, phi, radius, batch=1 << 22):
    """RING pixels whose centres lie within `radius` of each `(theta, phi)`: flat `(pixel, disc)` arrays.

    Candidate pixels (each disc's ring segments) are tested `batch` at a time, so
    memory beyond the output stays bounded.
    """
    t_ring, start, nr, shift = _ring_geometry(nside)
    lo = np.searchsorted(t_ring, theta - radius, side="left")
    hi = np.searchsorted(t_ring, theta + radius, side="right")
    n_rings = hi - lo
    disc = np.repeat(np.arange(theta.size), n_rings)
    ring = np.arange(disc.size) - np.repeat(np.cumsum(n_rings) - n_rings, n_rings) + lo[disc]
    tr, nr_r, sh = t_ring[ring], nr[ring], shift[ring]
    cosdphi = (np.cos(radius[disc]) - np.cos(theta[disc]) * np.cos(tr)) / np.maximum(
        np.sin(theta[disc]) * np.sin(tr), 1e-300
    )
    dphi = np.arccos(np.clip(cosdphi, -1, 1))
    scale = nr_r / (2 * np.pi)
    j_lo = np.floor((phi[disc] - dphi) * scale - 0.5 * sh).astype(np.int64)
    j_hi = np.ceil((phi[disc] + dphi) * scale - 0.5 * sh).astype(np.int64)
    j_lo = np.where(cosdphi <= -1, 0, j_lo)
    count = np.where(cosdphi <= -1, nr_r, np.minimum(j_hi - j_lo + 1, nr_r))
    count = np.where(cosdphi >= 1 + 1e-12, 0, count)
    c = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1)
    cos_r = np.cos(radius)
    edges = np.searchsorted(np.cumsum(count), np.arange(batch, count.sum() + batch, batch), side="right")
    pix, owner_disc = [], []
    for a, b in zip(np.concatenate([[0], edges[:-1]]), edges):
        cnt = count[a:b]
        owner = np.repeat(np.arange(a, b), cnt)
        j = np.mod(np.arange(owner.size) - np.repeat(np.cumsum(cnt) - cnt, cnt) + j_lo[owner], nr_r[owner])
        d = disc[owner]
        keep = np.einsum("ij,ij->i", _ring_vec(tr[owner], nr_r[owner], sh[owner], j), c[d]) > cos_r[d]
        pix.append((start[ring[owner]] + j)[keep].astype(np.int32))
        owner_disc.append(d[keep].astype(np.int32))
    if not pix:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    return np.concatenate(pix), np.concatenate(owner_disc)


def halo_pairs(
    cosmo: theory.Cosmology,
    nside: int,
    theta: np.ndarray,
    phi: np.ndarray,
    z: np.ndarray,
    M: np.ndarray,
    *,
    epsilon_max: float = 20.0,
    min_pixels: int = 4,
    chunk: int = 1 << 20,
) -> HaloPairs:
    """Pixels within `epsilon_max R_200c` of each halo: the geometry `baryonify_shell` and `paint_shell` use.

    A halo with fewer than `min_pixels` pixel centres in its disc uses the four pixels
    around its centre instead (as BaryonForge does when baryonifying; set
    `min_pixels = 0` to paint only pixel centres inside the disc). Runs on the host in
    NumPy, once per halo catalogue.

    Parameters
    ----------
    cosmo
        Cosmology for distances and `R_200c`.
    nside
        HEALPix resolution of the shells (RING ordering).
    theta, phi
        Halo colatitude and longitude, radians.
    z, M
        Halo redshift and `M_200c` (solar masses).
    epsilon_max
        Disc radius in units of `R_200c`.
    min_pixels
        Minimum pixel count of a disc before falling back to the four nearest pixels.
    chunk
        Pairs per chunk of the scatter in `baryonify_shell` and `paint_shell`.

    Returns
    -------
    HaloPairs
    """
    theta, phi = np.asarray(theta, np.float64), np.mod(np.asarray(phi, np.float64), 2 * np.pi)
    z, M = np.asarray(z, np.float64), np.asarray(M, np.float64)
    chi = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z)))
    R = np.asarray(r200c(cosmo, jnp.asarray(M), jnp.asarray(z)))
    pix, halo = _query_discs(nside, theta, phi, epsilon_max * R / chi)
    if min_pixels > 0:
        small = np.flatnonzero(np.bincount(halo, minlength=theta.size) < min_pixels)
        if small.size:
            near, _ = healpix_interp_weights(jnp.asarray(theta[small]), jnp.asarray(phi[small]), nside)
            keep = ~np.isin(halo, small)
            pix = np.concatenate([pix[keep], np.asarray(near).ravel()])
            halo = np.concatenate([halo[keep], np.repeat(small, 4)])
    touched = np.zeros(12 * nside * nside, bool)
    touched[pix] = True
    upix = np.flatnonzero(touched)
    slot = np.cumsum(touched) - 1
    slot = slot[pix]
    n = pix.size
    n_chunks = max(1, -(-n // chunk))
    size = -(-n // n_chunks)
    pad = n_chunks * size - n

    def padded(a):
        return np.concatenate([a, np.zeros(pad, a.dtype)]).reshape(n_chunks, size)

    halo_vec = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1)
    pix_dtype = np.int32 if 12 * nside * nside < (1 << 31) else np.int64
    return HaloPairs(
        pix=jnp.asarray(upix.astype(pix_dtype)),
        pix_vec=jnp.asarray(_pix2vec(upix, nside)),
        slot=jnp.asarray(padded(slot.astype(np.int32))),
        halo=jnp.asarray(padded(halo.astype(np.int32))),
        valid=jnp.asarray(padded(np.ones(n, bool))),
        halo_vec=jnp.asarray(halo_vec),
        chi=jnp.asarray(chi),
        r200=jnp.asarray(R),
        nside=int(nside),
        epsilon_max=float(epsilon_max),
    )


# ---------------------------------------------------------------------------
# Shell operations
# ---------------------------------------------------------------------------


def _axis_weights(grid, x):
    """Lower node and weight of linear interpolation on `grid` at `x`, clamped to the grid."""
    n = grid.shape[0]
    if n == 1:
        return jnp.zeros(x.shape, jnp.int32), jnp.zeros_like(x)
    i = jnp.clip(jnp.searchsorted(grid, x, side="right") - 1, 0, n - 2)
    w = jnp.clip((x - grid[i]) / (grid[i + 1] - grid[i]), 0.0, 1.0)
    return i, w


def _halo_curves(table, values, z, M, c):
    """Profiles of each halo on the table's `r` grid: multilinear in `ln(1 + z)`, `ln M` and `c`. `(nh, nr)`."""
    out = 0.0
    axes = [(jnp.log1p(table.z), jnp.log1p(z)), (jnp.log(table.M), jnp.log(M)), (table.c, c)]
    (iz, wz), (im, wm), (ic, wc) = [_axis_weights(g, x) for g, x in axes]
    for dz in (0, 1):
        for dm in (0, 1):
            for dc in (0, 1):
                w = (wz if dz else 1 - wz) * (wm if dm else 1 - wm) * (wc if dc else 1 - wc)
                jz = jnp.minimum(iz + dz, table.z.size - 1)
                jm = jnp.minimum(im + dm, table.M.size - 1)
                jc = jnp.minimum(ic + dc, table.c.size - 1)
                out = out + w[:, None] * values[jz, jm, jc]
    return out


def _pair_sum(body, shape, curves, consts, chunks):
    """`sum_chunks zeros(shape).at[idx].add(val)` with `idx, val = body(curves, consts, chunk)`.

    The chunks run in a scan; reverse mode replays them, differentiating with respect
    to `curves` only, so memory does not grow with the number of pairs.
    """

    @jax.custom_vjp
    def run(curves, consts, chunks):
        dtype = curves[0].dtype if isinstance(curves, tuple) else curves.dtype

        def step(acc, ch):
            idx, val = body(curves, consts, ch)
            return acc.at[idx].add(val), None

        return jax.lax.scan(step, jnp.zeros(shape, dtype), chunks)[0]

    def fwd(curves, consts, chunks):
        return run(curves, consts, chunks), (curves, consts, chunks)

    def bwd(res, cot):
        curves, consts, chunks = res

        def step(g, ch):
            _, vjp, idx = jax.vjp(lambda cv: body(cv, consts, ch)[::-1], curves, has_aux=True)
            return jax.tree.map(jnp.add, g, vjp(cot[idx])[0]), None

        return jax.lax.scan(step, jax.tree.map(jnp.zeros_like, curves), chunks)[0], None, None

    run.defvjp(fwd, bwd)
    return run(curves, consts, chunks)


def _pair_r(consts, s, h):
    """Each pair's pixel unit vector, offset from its halo, chord length and comoving separation."""
    pix_vec, halo_vec, chi = consts[:3]
    v = pix_vec[s]
    diff = v - halo_vec[h]
    chord = jnp.sqrt(jnp.sum(diff**2, axis=-1))
    return v, diff, chord, chord * chi[h]


def _read_r(r_grid, curves, h, r):
    """Each pair's profile value at comoving separation `r` (linear in `ln r`), and whether `r` is on the grid."""
    lnr = jnp.log(r_grid)
    t = (jnp.log(jnp.maximum(r, 1e-300)) - lnr[0]) / (lnr[1] - lnr[0])
    n = r_grid.size
    i = jnp.clip(jnp.floor(t), 0, n - 2).astype(jnp.int32)
    w = jnp.clip(t - i, 0.0, 1.0)
    val = curves[h, i] * (1 - w) + curves[h, i + 1] * w
    return val, (t >= 0) & (t <= n - 1)


def _displace(curves, consts, chunk):
    s, h, valid = chunk
    v, diff, chord, r = _pair_r(consts, s, h)
    chi, r_max, r_grid = consts[2:]
    d, on_grid = _read_r(r_grid, curves, h, r)
    d = jnp.where(valid & on_grid & (r > 0) & (r < r_max[h]), d, 0.0)
    step = d / chi[h] / jnp.where(chord > 0, chord, 1.0)
    moved = v + step[:, None] * diff
    moved = moved / jnp.sqrt(jnp.sum(moved**2, axis=-1, keepdims=True))
    return s, moved - v


def _paint(curves, consts, chunk):
    cv, weights = curves
    s, h, valid = chunk
    _, _, _, r = _pair_r(consts, s, h)
    pix, r_grid = consts[3:]
    val, _ = _read_r(r_grid, cv, h, r)
    out = jnp.exp(val) if weights is None else jnp.exp(val) * weights[h]
    return pix[s], jnp.where(valid, out, 0.0)


def _redistribute_block(pix, pix_vec, offsets, values, valid, nside):
    """Map one block of displaced pixels onto their four bilinear RING neighbours."""
    new = pix_vec + offsets
    norm = jnp.sqrt(jnp.maximum(jnp.sum(new**2, axis=-1), 1e-30))
    theta = jnp.arccos(jnp.clip(new[:, 2] / norm, -1.0, 1.0))
    phi = jnp.mod(jnp.arctan2(new[:, 1], new[:, 0]), 2 * math.pi)
    p4, w4 = healpix_interp_weights(theta, phi, nside)
    still = jnp.all(offsets == 0, axis=-1) | (~valid)
    p4 = jnp.where(still[:, None], pix[:, None], p4)
    w4 = jnp.where(still[:, None], jnp.array([1.0, 0.0, 0.0, 0.0], dtype=w4.dtype), w4)
    contrib = jnp.where(valid[:, None], w4 * values[:, None], 0.0)
    return p4, contrib


# @sc [decision:astrophysics_and_cmb.baryonic_feedback,label:invariant] baryonify-mass-conservation
# 4-pixel HEALPix bilinear redistribution weights sum identically to 1 so total shell mass is conserved.
def baryonify_shell(
    shell: jax.Array,
    pairs: HaloPairs,
    table: HaloTable,
    z: jax.Array,
    M: jax.Array,
    c: jax.Array,
    *,
    pix_chunk: int = 1 << 22,
) -> jax.Array:
    """Move the mass of a shell radially around every halo by the baryonification displacement.

    Each pixel's unit vector moves by the sum over haloes of its displacement
    `d(r; z, M, c)` along the direction away from the halo centre, where `r` is its
    comoving projected distance (zero beyond `epsilon_max R_200c` or outside the
    table's `r`); the pixel's content is then redistributed onto the four pixels
    around its new position with bilinear weights. Pixels no halo moves keep their
    content, and the total is conserved exactly.

    Redistribution runs in chunks of `pix_chunk` touched pixels (with checkpointed scan)
    so peak device memory stays bounded at `nside = 4096` even in reverse mode.
    Differentiable with respect to `shell` and `table` (hence the model parameters).

    Parameters
    ----------
    shell
        HEALPix RING map of mass (or particle counts, or `1 + delta`): anything proportional to mass per pixel.
    pairs
        `halo_pairs` for the shell's `nside` and these haloes.
    table
        `halo_table` covering the haloes' redshifts, masses and concentrations.
    z, M, c
        Halo redshift, `M_200c` (solar masses) and concentration.
    pix_chunk
        Maximum touched pixels redistributed per scan chunk (default `4_194_304`).

    Returns
    -------
    The baryonified map, same shape as `shell`.
    """
    curves = _halo_curves(table, table.displacement, z, M, c)
    consts = (pairs.pix_vec, pairs.halo_vec, pairs.chi, pairs.epsilon_max * pairs.r200, table.r)
    offsets = _pair_sum(_displace, pairs.pix_vec.shape, curves, consts, (pairs.slot, pairs.halo, pairs.valid))
    values = shell[pairs.pix]
    out = shell.at[pairs.pix].set(0.0)
    n_pix = pairs.pix.shape[0]
    if n_pix <= pix_chunk:
        p4, contrib = _redistribute_block(
            pairs.pix, pairs.pix_vec, offsets, values, jnp.ones(n_pix, dtype=bool), pairs.nside
        )
        return out.at[p4].add(contrib)

    n_chunks = -(-n_pix // pix_chunk)
    size = -(-n_pix // n_chunks)
    pad = n_chunks * size - n_pix
    pix_c = jnp.pad(pairs.pix, (0, pad)).reshape(n_chunks, size)
    vec_c = jnp.pad(pairs.pix_vec, ((0, pad), (0, 0)), constant_values=1.0).reshape(n_chunks, size, 3)
    off_c = jnp.pad(offsets, ((0, pad), (0, 0))).reshape(n_chunks, size, 3)
    val_c = jnp.pad(values, (0, pad)).reshape(n_chunks, size)
    valid_c = jnp.pad(jnp.ones(n_pix, dtype=bool), (0, pad), constant_values=False).reshape(n_chunks, size)

    @jax.checkpoint
    def step(acc, blk):
        p4, contrib = _redistribute_block(*blk, pairs.nside)
        return acc.at[p4].add(contrib), None

    out, _ = jax.lax.scan(step, out, (pix_c, vec_c, off_c, val_c, valid_c))
    return out


def paint_shell(
    pairs: HaloPairs,
    table: HaloTable,
    z: jax.Array,
    M: jax.Array,
    c: jax.Array,
    *,
    field: str = "y",
    weights: jax.Array | None = None,
) -> jax.Array:
    """Paint the projected profile `field` (`"y"` or `"tau"`) of every halo onto a HEALPix map.

    Each pixel within a halo's disc gets the profile value at its centre's comoving
    projected distance, interpolated in the logarithm of the profile (held at the
    table's innermost value below `r[0]`), optionally multiplied by a signed per-halo
    weight `weights`. The map has `12 nside^2` pixels in RING ordering.

    Differentiable with respect to `table` (hence the model parameters) and `weights`.
    """
    curves = _halo_curves(table, jnp.log(jnp.maximum(getattr(table, field), 1e-300)), z, M, c)
    w = None if weights is None else jnp.asarray(weights, dtype=curves.dtype)
    consts = (pairs.pix_vec, pairs.halo_vec, pairs.chi, pairs.pix, table.r)
    return _pair_sum(_paint, (12 * pairs.nside**2,), (curves, w), consts, (pairs.slot, pairs.halo, pairs.valid))


# @sc [decision:astrophysics_and_cmb.baryonic_feedback,label:convention] ksz-receding-velocity-sign
# Delta T_kSZ = -T_cmb * sum_h tau_h * (v_los_h / c) where positive v_los is receding from the observer.
def paint_ksz(
    pairs: HaloPairs,
    table: HaloTable,
    z: jax.Array,
    M: jax.Array,
    c: jax.Array,
    v_los: jax.Array,
    *,
    T_cmb: float = T_CMB_UK,
) -> jax.Array:
    """Paint the kinetic Sunyaev-Zel'dovich temperature decrement from optical depth and velocity.

    Evaluates ``Delta T_kSZ = -T_cmb * sum_h tau_h(theta) * (v_los_h / c)`` on a
    HEALPix RING map of `12 nside^2` pixels. Positive `v_los` points away from the
    observer and produces a negative temperature shift.

    Differentiable with respect to `table` (hence the model parameters) and `v_los`.

    Parameters
    ----------
    pairs
        `halo_pairs` for the shell's `nside` and these haloes (use `min_pixels=0`).
    table
        `halo_table` covering the haloes' redshifts, masses, and concentrations.
    z, M, c
        Halo redshift, `M_200c` (solar masses), and concentration.
    v_los
        Halo line-of-sight peculiar velocity in km/s (positive receding).
    T_cmb
        CMB monopole temperature (default `T_CMB_UK = 2.7255e6` for output in microkelvin;
        pass `1.0` for dimensionless `Delta T / T_cmb`).

    Returns
    -------
    jax.Array
        HEALPix RING map of `Delta T_kSZ`, shape `(12 * nside**2,)`.
    """
    return paint_shell(pairs, table, z, M, c, field="tau", weights=-T_cmb * (jnp.asarray(v_los) / theory.C_KMS))


def aperture_photometry(
    r: np.ndarray,
    profile: jax.Array,
    chi: float,
    theta_arcmin: np.ndarray,
    *,
    beam_fwhm_arcmin: float = 0.0,
    n_sub: int = 16,
) -> jax.Array:
    """Disc-minus-ring flux of a projected halo profile seen through a Gaussian beam.

    The filter of CMB stacks on galaxies: the integral of the profile inside `theta` minus
    that in the ring of equal area out to `sqrt(2) theta`, which cancels any constant
    background. Multiplying the result for `tau` by `-T_cmb v_los / c` gives the kSZ signal
    in microkelvin arcmin^2.

    A ring of the unsmoothed profile at angle `t` puts the fraction `P(theta | t)` of its flux
    inside the disc after smoothing, the non-central chi-squared distribution with two degrees
    of freedom, so the beam enters exactly and no Fourier grid is needed. The sky is flat.

    Parameters
    ----------
    r
        Log-spaced projected radii in comoving Mpc, `(nr,)`, for example `HaloTable.r`. The
        profile is held at its first value inside `r[0]`, which must lie well inside the discs,
        and is zero beyond `r[-1]`.
    profile
        Projected profile on `r`, `(..., nr)`, for example `HaloTable.tau`.
    chi
        Comoving distance of the halo in Mpc.
    theta_arcmin
        Disc radii in arcmin, `(nt,)`.
    beam_fwhm_arcmin
        Full width at half maximum of the beam in arcmin; zero for none.
    n_sub
        Radii per interval of `r` on which the ring fractions are averaged.

    Returns
    -------
    `(..., nt)` in the units of `profile` times arcmin^2; linear in `profile` and differentiable
    with respect to it.
    """
    t_nodes = np.degrees(np.asarray(r, dtype=np.float64) / float(chi)) * 60.0
    ln_t = np.log(t_nodes)
    f = (np.arange(n_sub) + 0.5) / n_sub
    t = np.exp(ln_t[:-1, None] + f * np.diff(ln_t)[:, None])  # (nr - 1, n_sub)
    area = 2.0 * np.pi * t**2 * np.diff(ln_t)[:, None] / n_sub
    half = np.exp(np.diff(ln_t)[:, None] / (2 * n_sub))  # sub-ring edges at t / half and t * half
    sigma = beam_fwhm_arcmin / math.sqrt(8.0 * math.log(2.0))

    def inside(theta, t):
        if sigma == 0.0:  # share of each sub-ring's area, so that the disc edge is not rounded to a node
            return np.clip(((theta / t) ** 2 - half**-2) / (half**2 - half**-2), 0.0, 1.0)
        far = np.abs(t - theta) > 10.0 * sigma
        p = chndtr((theta / sigma) ** 2, 2.0, np.where(far, 0.0, (t / sigma) ** 2))
        return np.where(far, t < theta, p)

    K = np.zeros((np.size(theta_arcmin), t_nodes.size))
    for j, th in enumerate(np.atleast_1d(np.asarray(theta_arcmin, dtype=np.float64))):
        w = area * (2.0 * inside(th, t) - inside(math.sqrt(2.0) * th, t))
        K[j, :-1] += np.sum(w * (1.0 - f), axis=1)
        K[j, 1:] += np.sum(w * f, axis=1)
        core = 1.0 if sigma == 0.0 else 2.0 * inside(th, 0.0) - inside(math.sqrt(2.0) * th, 0.0)
        K[j, 0] += math.pi * t_nodes[0] ** 2 * core
    return jnp.asarray(profile) @ jnp.asarray(K).T


def linear_velocity_rms(
    cosmo: theory.Cosmology,
    z: ArrayLike,
    M: ArrayLike | None = None,
    *,
    k_min: float = 2e-5,
    k_max: float = 40.0,
    n_k: int = 2048,
) -> jax.Array:
    """Line-of-sight (1D) linear-theory peculiar velocity RMS (km/s) at redshift `z`.

    Evaluates ``a H f D * sqrt(int k P_lin(k, 0) W(k R_L)^2 d(ln k) / (6 pi^2))``,
    matching the linear continuity equation and normalization used by `linear_velocity_cls`.
    When `M` (`M_200c` in solar masses) is provided, filters the velocity field with a
    spherical top hat of Lagrangian radius ``R_L(M) = (3 M / (4 pi rho_m0))^(1/3)`` so
    massive haloes carry their peak-averaged (rather than point-particle) velocity variance.
    Works for scalar or broadcastable array `z` and `M`, and is differentiable with respect
    to `cosmo`, `z`, and `M`.
    """
    z_arr = jnp.asarray(z)
    dtype = jnp.result_type(z_arr, jnp.asarray(cosmo.omega_m))
    if M is not None:
        dtype = jnp.result_type(dtype, jnp.asarray(M))
    z_arr = z_arr.astype(dtype)
    lnk = jnp.linspace(math.log(k_min), math.log(k_max), n_k, dtype=dtype)
    k = jnp.exp(lnk)
    pk0 = jnp.maximum(theory.linear_matter_power(cosmo, k, jnp.array([0.0], dtype=dtype))[0], 0.0)
    if M is None:
        disp_rms = jnp.sqrt(jnp.trapezoid(k * pk0, lnk) / (6.0 * math.pi**2))
    else:
        M_arr = jnp.asarray(M, dtype=dtype)
        rho_m0 = jnp.asarray(cosmo.omega_m, dtype=dtype) * _RHO_CRIT0_H2 * jnp.asarray(cosmo.h, dtype=dtype) ** 2
        R_L = (3.0 * M_arr / (4.0 * math.pi * rho_m0)) ** (1.0 / 3.0)
        # Tabulate disp_rms(R) on a 128-node log grid spanning 1e-2..100 Mpc (M ~ 1e8..1e17 Msun)
        # so memory stays O(1) for millions of haloes while keeping exact smoothness in M.
        lnR_grid = jnp.linspace(math.log(1e-2), math.log(100.0), 128, dtype=dtype)
        x = jnp.exp(lnR_grid)[:, None] * k[None, :]
        x_safe = jnp.where(x < 1e-3, 1.0, x)
        w_th = jnp.where(
            x < 1e-3,
            1.0 - 0.1 * x**2 + (1.0 / 280.0) * x**4,
            3.0 * (jnp.sin(x_safe) - x_safe * jnp.cos(x_safe)) / x_safe**3,
        )
        disp_grid = jnp.sqrt(jnp.trapezoid((k * pk0)[None, :] * w_th**2, lnk, axis=-1) / (6.0 * math.pi**2))
        lnR = jnp.log(jnp.maximum(R_L, jnp.asarray(1e-30, dtype=dtype)))
        disp_rms = jnp.interp(lnR, lnR_grid, disp_grid)
    h_z = 100.0 * jnp.asarray(cosmo.h, dtype=dtype) * theory.hubble_e(cosmo, z_arr)
    d_z = theory.linear_growth(cosmo, z_arr, normalized=True)
    f_z = theory.growth_rate(cosmo, z_arr)
    return (h_z * f_z * d_z / (1.0 + z_arr)) * disp_rms


def halo_velocities(
    vel_map: ArrayLike,
    theta: ArrayLike,
    phi: ArrayLike,
    *,
    cosmo: theory.Cosmology | None = None,
    z: ArrayLike | None = None,
    M: ArrayLike | None = None,
    cl_vv: ArrayLike | None = None,
    latents: ArrayLike | None = None,
) -> jax.Array:
    """Sample a HEALPix RING velocity map at halo positions `(theta, phi)` by bilinear interpolation.

    When `latents` (standard-normal draws per halo, shape matching `theta`) is passed
    together with `cosmo`, `z`, and the shell's auto-spectrum `cl_vv` (1D array of
    length `lmax + 1`, matching the constrained realization `vel_map`), adds an
    independent per-halo residual with variance
    ``max(linear_velocity_rms(cosmo, z, M)**2 - sum_ell (2 ell + 1) / (4 pi) cl_vv, 0)``.
    Pass halo masses `M` (`M_200c`, solar masses) to use the Lagrangian top-hat-filtered
    velocity variance of finite-size haloes rather than the unfiltered point-particle RMS;
    omitting `M` restores the unfiltered 3D linear RMS.
    """
    nside = sht.npix2nside(vel_map.shape[-1])
    p4, w4 = healpix_interp_weights(jnp.asarray(theta), jnp.asarray(phi), nside)
    v = jnp.sum(vel_map[p4] * w4, axis=-1)
    if latents is not None:
        if cosmo is None or z is None or cl_vv is None:
            raise ValueError("Provide cosmo, z, and cl_vv when adding residual velocity latents.")
        cl_1d = jnp.asarray(cl_vv, dtype=v.dtype)
        ell = jnp.arange(cl_1d.shape[0], dtype=v.dtype)
        var_shell = jnp.sum((2.0 * ell + 1.0) / (4.0 * math.pi) * cl_1d)
        var_tot = linear_velocity_rms(cosmo, z, M=M).astype(v.dtype) ** 2
        diff = var_tot - var_shell
        sigma_res = jnp.where(diff > 0.0, jnp.sqrt(jnp.where(diff > 0.0, diff, 1.0)), 0.0)
        v = v + sigma_res * jnp.asarray(latents, dtype=v.dtype)
    return v


# ---------------------------------------------------------------------------
# Linear-theory line-of-sight velocity field
# ---------------------------------------------------------------------------


def _velocity_ell_nodes(lmax: int) -> tuple[int, ...]:
    """Dense integer multipoles up to 30, then log-spaced nodes up to `lmax`."""
    if lmax <= 35:
        return tuple(range(1, lmax + 1))
    low = list(range(1, 31))
    n_hi = max(16, int(round(28.0 * math.log(lmax / 30.0))))
    hi = np.unique(np.round(np.geomspace(31, lmax, n_hi)).astype(int)).tolist()
    return tuple(sorted(set(low + hi + [lmax])))


def linear_velocity_cls(
    cosmo: theory.Cosmology,
    windows: Sequence,
    lmax: int,
    *,
    k_min: float = 2e-5,
    l_log: float = 14.5,
    n_k: int = 2048,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact non-Limber linear-theory angular spectra of shell density and radial velocity.

    Uses the linear continuity equation ``v(k) = i a H f (k / k^2) delta(k)`` (positive
    receding) and computes ``Delta_ell^delta(k) = int W D j_ell(k chi) dz`` and
    ``Delta_ell^v(k) = int W a H f D j'_ell(k chi) / k dz`` via exact-Mellin FFTLog,
    with ``j'_ell = (ell j_{ell-1} - (ell + 1) j_{ell+1}) / (2 ell + 1)``. Spectra are
    evaluated on dense multipole nodes and linearly interpolated in `ell` so the joint
    ``(delta, v)`` covariance remains positive semi-definite at every multipole.

    This is strictly a linear-theory model for lightcones without particle velocities;
    it omits nonlinear bulk-flow damping and small-scale velocity dispersion.

    Parameters
    ----------
    cosmo
        Cosmology for linear matter power, growth factor, growth rate, and distances.
    windows
        Sequence of `S` shell `RadialWindow` objects (as accepted by `theory.shell_cls`).
    lmax
        Maximum multipole (velocity power lives primarily at `ell < 300`).

    Returns
    -------
    cl_dd, cl_vd, cl_vv : jax.Array
        Arrays of shape `(S, S, lmax + 1)`: `cl_dd` (dimensionless), `cl_vd` (km/s,
        `cl_vd[i, j]` is velocity shell `i` with density shell `j`), and `cl_vv`
        ((km/s)^2). Monopole (`ell = 0`) entries are zero.
    """
    z_nodes, w_nodes, _, _ = theory._extract_shell_nodes(windows)
    dtype = jnp.float64
    cdtype = jnp.complex128
    z_nodes = z_nodes.astype(dtype)
    w_nodes = w_nodes.astype(dtype)
    n_shells = z_nodes.shape[0]

    ell_nodes = _velocity_ell_nodes(int(lmax))
    ell_arr = np.asarray(ell_nodes, dtype=np.int64)
    orders = tuple(sorted(set(ell_nodes) | {l - 1 for l in ell_nodes} | {l + 1 for l in ell_nodes}))
    idx_of = {o: i for i, o in enumerate(orders)}
    i_0 = jnp.asarray([idx_of[l] for l in ell_nodes])
    i_m = jnp.asarray([idx_of[l - 1] for l in ell_nodes])
    i_p = jnp.asarray([idx_of[l + 1] for l in ell_nodes])

    M_ord_np, eta_np, ord_np = theory._fftlog_mellin_kernel(orders, n_k, l_log)
    M_ord = jnp.asarray(M_ord_np, dtype=cdtype)
    eta = jnp.asarray(eta_np, dtype=dtype)
    ord_arr = jnp.asarray(ord_np, dtype=dtype)

    delta = l_log / n_k
    k = jnp.asarray(k_min, dtype=dtype) * jnp.exp(jnp.arange(n_k, dtype=dtype) * delta)
    chi_nodes = theory.comoving_distance(cosmo, z_nodes)
    e_z = theory.hubble_e(cosmo, z_nodes)
    h_z = 100.0 * jnp.asarray(cosmo.h, dtype=dtype) * e_z  # km/s/Mpc
    h_over_c = h_z / theory.C_KMS
    d_nodes = theory.linear_growth(cosmo, z_nodes, normalized=True)
    f_nodes = theory.growth_rate(cosmo, z_nodes)
    a_h_f = h_z * f_nodes / (1.0 + z_nodes)

    c_d = theory._mellin_pwl_batch(chi_nodes, w_nodes * d_nodes * h_over_c, k_min, eta, l_log)
    c_v = theory._mellin_pwl_batch(chi_nodes, w_nodes * d_nodes * a_h_f * h_over_c, k_min, eta, l_log)

    chi_max_sg = jax.lax.stop_gradient(chi_nodes[:, -1])
    k_cut = jnp.maximum(0.0, (ord_arr[None, :] - 8.0 * (ord_arr[None, :] ** (1.0 / 3.0)) - 12.0) / chi_max_sg[:, None])

    def _to_j(c_arr, ord_idx):
        m_row = M_ord[ord_idx]  # (n_m,)
        mask = k[None, :] >= k_cut[:, ord_idx, None]
        raw = (n_k / k[None, :]) * jnp.fft.irfft(jnp.conj(c_arr * m_row[None, :]), n=n_k, axis=-1)
        return jnp.where(mask, raw, 0.0)

    pk0 = jnp.maximum(theory.linear_matter_power(cosmo, k, jnp.array([0.0], dtype=dtype))[0], 0.0)
    sp = jnp.sqrt(pk0)[None, :]
    w_k = (2.0 / math.pi) * delta * (k**3)

    def one_ell(args):
        ell_f, im, i0, ip = args
        id_sk = sp * _to_j(c_d, i0)
        jm = _to_j(c_v, im)
        jp = _to_j(c_v, ip)
        iv_sk = (sp / k[None, :]) * ((ell_f / (2.0 * ell_f + 1.0)) * jm - ((ell_f + 1.0) / (2.0 * ell_f + 1.0)) * jp)
        dd = (id_sk * w_k[None, :]) @ id_sk.T
        vd = (iv_sk * w_k[None, :]) @ id_sk.T
        vv = (iv_sk * w_k[None, :]) @ iv_sk.T
        return dd, vd, vv

    dd_n, vd_n, vv_n = jax.lax.map(one_ell, (jnp.asarray(ell_arr, dtype=dtype), i_m, i_0, i_p))

    ells = jnp.arange(1, lmax + 1, dtype=dtype)
    nodes_j = jnp.asarray(ell_arr, dtype=dtype)

    def _interp(arr):
        # arr: (n_ell, S, S) -> (S, S, lmax + 1)
        flat = arr.reshape(arr.shape[0], -1)
        interped = jax.vmap(lambda y: jnp.interp(ells, nodes_j, y), in_axes=1, out_axes=0)(flat)
        out = jnp.zeros((n_shells * n_shells, lmax + 1), dtype=dtype)
        return out.at[:, 1:].set(interped).reshape(n_shells, n_shells, lmax + 1)

    return _interp(dd_n), _interp(vd_n), _interp(vv_n)


def linear_velocity_shells(
    delta_shells: ArrayLike,
    cl_dd: ArrayLike,
    cl_vd: ArrayLike,
    cl_vv: ArrayLike,
    latents: ArrayLike | None = None,
    *,
    lmax: int | None = None,
    nside: int | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Draw linear-theory line-of-sight velocity maps (km/s) correlated with matter shells.

    Conditions on the harmonic coefficients of `delta_shells` using the exact joint
    Gaussian distribution with blocks `(cl_dd, cl_vd, cl_vv)` from `linear_velocity_cls`:
    ``v_lm = C_vd C_dd^-1 delta_lm + L eta_lm``, where ``L L^T = C_vv - C_vd C_dd^-1 C_dv``.
    Pass `latents` of shape `(S, (lmax + 1)**2)` (from `lognormal.white_noise_latents`)
    for a constrained realization with the full linear velocity power; pass `latents=None`
    for the Wiener-filtered conditional mean alone.

    Labelled explicitly as a linear-theory approximation for lightcones lacking
    particle velocities; it captures the large-scale linear bulk flows correlated with
    the shell stack and omits nonlinear velocity dispersion.
    """
    delta_shells = jnp.asarray(delta_shells)
    n_shells, npix_in = delta_shells.shape
    out_nside = sht.npix2nside(npix_in) if nside is None else int(nside)
    lmax = cl_dd.shape[-1] - 1 if lmax is None else int(lmax)

    d_alms = jnp.stack([sht.map2alm(delta_shells[i], lmax, nthreads=nthreads) for i in range(n_shells)], axis=0)

    def gain_and_cov(dd, vd, vv):
        scale = jnp.maximum(jnp.max(jnp.diag(dd)), 1e-30)
        dd_reg = dd + (1e-10 * scale) * jnp.eye(n_shells, dtype=dd.dtype)
        gain = jnp.linalg.solve(dd_reg, vd.T).T
        cond = vv - gain @ vd.T
        cond = 0.5 * (cond + cond.T)
        eigvals, eigvecs = jnp.linalg.eigh(cond)
        cond_psd = (eigvecs * jnp.maximum(eigvals, 0.0)[None, :]) @ eigvecs.T
        return gain, cond_psd

    dd_l = jnp.moveaxis(jnp.asarray(cl_dd)[:, :, : lmax + 1], -1, 0)
    vd_l = jnp.moveaxis(jnp.asarray(cl_vd)[:, :, : lmax + 1], -1, 0)
    vv_l = jnp.moveaxis(jnp.asarray(cl_vv)[:, :, : lmax + 1], -1, 0)
    gain_l, cond_l = jax.vmap(gain_and_cov)(dd_l, vd_l, vv_l)
    gain_l = gain_l.at[0].set(0.0)
    cond_l = cond_l.at[0].set(0.0)

    ell, _ = sht.alm_ell_m(lmax)
    ell_j = jnp.asarray(ell)
    v_alms = jnp.einsum("lij,jl->il", gain_l[ell_j].astype(delta_shells.dtype), d_alms)

    if latents is not None:
        v_alms = v_alms + lognormal.correlate_latents(jnp.moveaxis(cond_l, 0, -1), latents, lmax)

    return jnp.stack([sht.alm2map(v_alms[i], out_nside, lmax=lmax, nthreads=nthreads) for i in range(n_shells)], axis=0)
