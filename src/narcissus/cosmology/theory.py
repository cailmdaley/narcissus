"""Differentiable angular power spectra for radial matter and galaxy shells.

Pure-JAX cosmology (flat w0CDM background with photons and massive neutrinos,
linear growth ODE, Eisenstein-Hu 1998 full-BAO transfer function with EH99
massive-neutrino suppression, and Takahashi 2012 Halofit with Bird 2012
neutrino corrections) paired with an exact-Mellin FFTLog non-Limber + Extended
Limber hybrid shell projector (`shell_cls_from_pk`).

Supports three interchangeable `P(k, z)` sources, all explicitly parameterized
by `matter_type` (`"total"` for CDM + baryons + neutrinos, the gravitational
lensing default; `"cb"` for CDM + baryons, matching galaxy clustering and
CAMB's `delta_nonu`; CAMB's `counts_density` shells are CDM alone):
  1. `make_cloelib_pk`: backed by `cailmdaley/cloelib@cmbx`
     (Euclid DR1 CosmoPower-JAX linear/nonlinear/Halofit emulators + JAX HMcode-2020
     baryonic feedback response), sharing one theory code with the likelihood.
  2. `PowerSpectrumCorrection` / `calibrate_pk_to_oracle`: fiducial CAMB-calibrated
     hybrid over the analytic pure-JAX backbone.
  3. Standalone analytic pure-JAX (`linear_matter_power` / `nonlinear_matter_power`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import nnls as _scipy_nnls
from scipy.special import loggamma

C_KMS = 299792.458
# @sc [decision:theory_and_spectra.background_neutrino_model]
T_CMB = 2.7255  # CMB monopole temperature, K
# Present-day photon density Omega_gamma * h^2 at T_cmb = 2.7255 K
_OMEGA_GAMMA_H2_REF = 2.47282e-5
# Single-species massless neutrino factor (7/8) * (4/11)^(4/3)
_NU_FACTOR = 0.22710731766
# m_nu [eV] / (Omega_nu * h^2) for a single massive neutrino species
_MNU_TO_OMEGAH2 = 93.14
RHO_CRIT_H2 = 2.77536627e11  # critical density today, h^2 Msun Mpc^-3
# C_1 rho_crit of the nonlinear-alignment model: C_1 = 5e-14 h^-2 Msun^-1 Mpc^3 (Brown et al.
# 2002) times rho_crit, dimensionless; CCL's and GLASS's value
C1_RHO_CRIT = 5e-14 * RHO_CRIT_H2


# @sc [decision:theory_and_spectra.background_neutrino_model]
@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Cosmology:
    """Flat w0CDM cosmology container registered as a JAX pytree.

    All cosmological parameters (`omega_m`, `omega_b`, `h`, `n_s`, `sigma_8`,
    `A_s`, `w0`, `m_nu`, and optional `log10_T_AGN`) are traced JAX leaves so
    `jax.grad` / `jax.jacfwd` differentiate cleanly through `shell_cls` and
    `shell_cls_from_pk`.

    Amplitude normalization:
        - If `sigma_8` is not None, `P_lin(k, z=0)` is normalized to hit `sigma_8`.
        - Otherwise `A_s` sets the primordial scalar amplitude at `k_pivot`.
    """

    omega_m: float | jax.Array = 0.3153
    omega_b: float | jax.Array = 0.0493
    h: float | jax.Array = 0.6736
    n_s: float | jax.Array = 0.9649
    sigma_8: float | jax.Array | None = None
    A_s: float | jax.Array | None = 2.1e-9
    w0: float | jax.Array = -1.0
    m_nu: float | jax.Array = 0.06
    log10_T_AGN: float | jax.Array | None = None
    T_cmb: float = T_CMB
    N_eff: float = 3.044
    k_pivot: float = 0.05

    def tree_flatten(self):
        traced_names = (
            "omega_m",
            "omega_b",
            "h",
            "n_s",
            "sigma_8",
            "A_s",
            "w0",
            "m_nu",
            "log10_T_AGN",
        )
        children = []
        present = []
        for name in traced_names:
            val = getattr(self, name)
            if val is not None:
                children.append(val)
                present.append(name)
        aux = (tuple(present), self.T_cmb, self.N_eff, self.k_pivot)
        return tuple(children), aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        present, T_cmb, N_eff, k_pivot = aux
        traced_names = (
            "omega_m",
            "omega_b",
            "h",
            "n_s",
            "sigma_8",
            "A_s",
            "w0",
            "m_nu",
            "log10_T_AGN",
        )
        kwargs = {name: None for name in traced_names}
        for name, val in zip(present, children, strict=True):
            kwargs[name] = val
        return cls(**kwargs, T_cmb=T_cmb, N_eff=N_eff, k_pivot=k_pivot)


_COSMO_FIELDS = (
    "omega_m",
    "omega_b",
    "h",
    "n_s",
    "sigma_8",
    "A_s",
    "w0",
    "m_nu",
    "log10_T_AGN",
)


def cosmology_from_theta(
    theta: Mapping[str, ArrayLike],
    fixed: Mapping[str, Any] | None = None,
) -> Cosmology:
    """Build a `Cosmology` from a parameter dict `theta` and optional fixed defaults.

    Copies `fixed` (if given), overlays any cosmology keys present in `theta`,
    and sets `A_s = None` when `sigma_8` is provided without an explicit `A_s`.
    """
    params: dict[str, Any] = {} if fixed is None else dict(fixed)
    for name in _COSMO_FIELDS:
        if name in theta:
            params[name] = theta[name]
    if "sigma_8" in params and "A_s" not in theta:
        params.setdefault("A_s", None)
    return Cosmology(**params)


def _validate_matter_type(matter_type: str) -> str:
    if matter_type not in ("total", "cb"):
        raise ValueError(
            f"Unknown matter_type={matter_type!r}; expected 'total' (CDM + baryons + neutrinos) "
            "or 'cb' (CDM + baryons)."
        )
    return matter_type


@dataclass(frozen=True)
class RadialWindow:
    """Radial shell window `(za, wa, zeff)` duck-compatible with `glass.RadialWindow`."""

    za: ArrayLike
    wa: ArrayLike
    zeff: ArrayLike


# ---------------------------------------------------------------------------
# Background & linear growth (flat w0CDM with photons + 1 massive neutrino)
# ---------------------------------------------------------------------------


def _radiation_params(cosmo: Cosmology, dtype):
    h = jnp.asarray(cosmo.h, dtype=dtype)
    h2 = h * h
    t_ratio = jnp.asarray(cosmo.T_cmb / 2.7255, dtype=dtype)
    omega_gamma_h2 = jnp.asarray(_OMEGA_GAMMA_H2_REF, dtype=dtype) * (t_ratio**4)
    m_nu = jnp.asarray(cosmo.m_nu, dtype=dtype)
    omega_nu0_h2 = m_nu / jnp.asarray(_MNU_TO_OMEGAH2, dtype=dtype)
    omega_nu0 = omega_nu0_h2 / h2
    omega_nu1_h2 = jnp.asarray(_NU_FACTOR, dtype=dtype) * omega_gamma_h2
    # 1 massive neutrino carries ~1.0132 of N_eff when m_nu > 0; otherwise all N_eff massless
    has_mnu = m_nu > 0.0
    n_ur = jnp.where(has_mnu, cosmo.N_eff - 1.0132, cosmo.N_eff)
    omega_ur_h2 = n_ur * omega_nu1_h2
    return omega_gamma_h2, omega_ur_h2, omega_nu1_h2, omega_nu0, has_mnu


def hubble_e(cosmo: Cosmology, z: ArrayLike) -> jax.Array:
    """Dimensionless Hubble rate `E(z) = H(z) / H_0` for flat w0CDM."""
    z = jnp.asarray(z)
    dtype = jnp.result_type(z, jnp.asarray(cosmo.omega_m))
    z = z.astype(dtype)
    om = jnp.asarray(cosmo.omega_m, dtype=dtype)
    h = jnp.asarray(cosmo.h, dtype=dtype)
    w0 = jnp.asarray(cosmo.w0, dtype=dtype)
    m_nu = jnp.asarray(cosmo.m_nu, dtype=dtype)
    h2 = h * h

    og_h2, our_h2, onu1_h2, onu0, has_mnu = _radiation_params(cosmo, dtype)
    zp1 = 1.0 + z
    # Komatsu+2011 smooth massive-neutrino density transition (p = 1.83)
    p = jnp.asarray(1.83, dtype=dtype)
    y_nu0 = (m_nu / jnp.asarray(_MNU_TO_OMEGAH2, dtype=dtype)) / onu1_h2
    # Guard y_nu0 when m_nu == 0 so gradient doesn't produce 0^0.83 NaN
    y_nu_safe = jnp.where(has_mnu, y_nu0, 1.0)
    rho_nu_massive_h2 = jnp.where(
        has_mnu,
        (zp1**4) * onu1_h2 * (1.0 + (y_nu_safe / zp1) ** p) ** (1.0 / p),
        0.0,
    )
    rho_nu_massive0 = jnp.where(
        has_mnu,
        onu1_h2 * (1.0 + y_nu_safe**p) ** (1.0 / p) / h2,
        0.0,
    )
    omega_cb = om - onu0
    omega_r0 = (og_h2 + our_h2) / h2
    omega_de0 = 1.0 - omega_cb - rho_nu_massive0 - omega_r0

    e2 = (
        omega_cb * (zp1**3)
        + rho_nu_massive_h2 / h2
        + omega_r0 * (zp1**4)
        + omega_de0 * (zp1 ** (3.0 * (1.0 + w0)))
    )
    return jnp.sqrt(e2)


def distance_and_hubble(cosmo: Cosmology, z: ArrayLike) -> tuple[jax.Array, jax.Array]:
    """Comoving distance in units of `c / H_0`, and `E(z) = H(z) / H_0`: the `chi` and `h_over_h0` of `fields.lensing`.

    The distance is accurate from `z = 0` through recombination: 32-node Gauss-Legendre
    quadrature in `u = (1 + z)^(-1/2)`, in which the integrand `2 / (u^3 E)` is smooth and
    bounded at every redshift.
    """
    z = jnp.asarray(z)
    dtype = jnp.result_type(z, jnp.asarray(cosmo.omega_m))
    z = z.astype(dtype)
    nodes, weights = (jnp.asarray(a, dtype=dtype) for a in _leggauss_cached(32))
    half_width = -0.5 * jnp.expm1(-0.5 * jnp.log1p(z))
    u = 1.0 - half_width[..., None] * (1.0 - nodes)
    integrand = 2.0 / (u**3 * hubble_e(cosmo, 1.0 / (u * u) - 1.0))
    return half_width * jnp.sum(weights * integrand, axis=-1), hubble_e(cosmo, z)


def comoving_distance(cosmo: Cosmology, z: ArrayLike) -> jax.Array:
    """Radial comoving distance `chi(z)` in Mpc; see `distance_and_hubble`."""
    chi, _ = distance_and_hubble(cosmo, z)
    return C_KMS / 100.0 / jnp.asarray(cosmo.h, dtype=chi.dtype) * chi


@lru_cache(maxsize=32)
def _leggauss_cached(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.polynomial.legendre.leggauss(n)


def _solve_growth_ode(
    cosmo: Cosmology,
    *,
    a_min: float = 1e-3,
    n_steps: int = 128,
    dtype=jnp.float64,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Solve linear growth ODE in ln(a) on [a_min, 1] via RK4 (`jax.lax.scan`).

    Uses the matter + dark-energy expansion rate (matching EH98/CAMB matter-era
    normalization `D_raw(a) -> a` as `a -> 0`).
    Returns `(ln_a_grid, D_raw_grid, dD_raw_dln_a_grid)`.
    """
    om = jnp.asarray(cosmo.omega_m, dtype=dtype)
    w0 = jnp.asarray(cosmo.w0, dtype=dtype)
    ode = 1.0 - om

    ln_a0 = math.log(a_min)
    dln_a = -ln_a0 / n_steps

    def rhs(ln_a, state):
        d, dp = state
        a = jnp.exp(ln_a)
        rho_m = om * (a ** (-3.0))
        rho_de = ode * (a ** (-3.0 * (1.0 + w0)))
        e2 = rho_m + rho_de
        dln_e_dln_a = (-1.5 * rho_m - 1.5 * (1.0 + w0) * rho_de) / e2
        om_a = rho_m / e2
        dpp = -(2.0 + dln_e_dln_a) * dp + 1.5 * om_a * d
        return dp, dpp

    def rk4_step(carry, step_idx):
        d, dp = carry
        ln_a = ln_a0 + step_idx * dln_a
        k1_d, k1_p = rhs(ln_a, (d, dp))
        k2_d, k2_p = rhs(ln_a + 0.5 * dln_a, (d + 0.5 * dln_a * k1_d, dp + 0.5 * dln_a * k1_p))
        k3_d, k3_p = rhs(ln_a + 0.5 * dln_a, (d + 0.5 * dln_a * k2_d, dp + 0.5 * dln_a * k2_p))
        k4_d, k4_p = rhs(ln_a + dln_a, (d + dln_a * k3_d, dp + dln_a * k3_p))
        d_next = d + (dln_a / 6.0) * (k1_d + 2.0 * k2_d + 2.0 * k3_d + k4_d)
        dp_next = dp + (dln_a / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        return (d_next, dp_next), (d_next, dp_next)

    a0 = jnp.asarray(a_min, dtype=dtype)
    _, (d_steps, dp_steps) = jax.lax.scan(rk4_step, (a0, a0), jnp.arange(n_steps, dtype=dtype))
    d_grid = jnp.concatenate([jnp.array([a0], dtype=dtype), d_steps])
    dp_grid = jnp.concatenate([jnp.array([a0], dtype=dtype), dp_steps])
    ln_a_grid = jnp.linspace(ln_a0, 0.0, n_steps + 1, dtype=dtype)
    return ln_a_grid, d_grid, dp_grid


def linear_growth(
    cosmo: Cosmology, z: ArrayLike, *, normalized: bool = True
) -> jax.Array:
    """Linear growth factor `D(z)` (`D(0) = 1` when `normalized=True`, else `D(a) -> a`)."""
    z = jnp.asarray(z)
    dtype = jnp.result_type(z, jnp.asarray(cosmo.omega_m))
    ln_a_grid, d_grid, _ = _solve_growth_ode(cosmo, dtype=dtype)
    ln_a = -jnp.log1p(z.astype(dtype))
    d_raw = jnp.interp(ln_a, ln_a_grid, d_grid)
    if normalized:
        return d_raw / d_grid[-1]
    return d_raw


def growth_rate(cosmo: Cosmology, z: ArrayLike) -> jax.Array:
    """Linear growth rate `f(z) = d ln D / d ln a` from the same growth ODE as `linear_growth`."""
    z = jnp.asarray(z)
    dtype = jnp.result_type(z, jnp.asarray(cosmo.omega_m))
    ln_a_grid, d_grid, dp_grid = _solve_growth_ode(cosmo, dtype=dtype)
    ln_a = -jnp.log1p(z.astype(dtype))
    return jnp.interp(ln_a, ln_a_grid, dp_grid / d_grid)


def distance_grid(
    cosmo: Cosmology,
    zmin: float,
    zmax: float,
    *,
    dx: float | None = None,
    num: int | None = None,
) -> np.ndarray:
    """Build redshift bin edges equally spaced in comoving distance (matches `glass.distance_grid`)."""
    if (dx is None) == (num is None):
        raise ValueError("Specify exactly one of `dx` or `num`.")
    chi_min = float(comoving_distance(cosmo, jnp.asarray(zmin, dtype=jnp.float64)))
    chi_max = float(comoving_distance(cosmo, jnp.asarray(zmax, dtype=jnp.float64)))
    if dx is not None:
        n_intervals = max(1, int(math.ceil((chi_max - chi_min) / dx)))
    else:
        n_intervals = int(num)
    chi_edges = np.linspace(chi_min, chi_max, n_intervals + 1)
    # Invert chi(z) on a dense fine grid via monotonic interpolation
    z_dense = np.linspace(zmin, max(zmax * 1.05, zmax + 0.1), 4096)
    chi_dense = np.asarray(comoving_distance(cosmo, jnp.asarray(z_dense)))
    zb = np.interp(chi_edges, chi_dense, z_dense)
    zb[0] = zmin
    zb[-1] = zmax
    return zb


def linear_windows(
    zb: Sequence[float] | np.ndarray,
    *,
    dz: float | None = 1e-3,
    weight: Callable[[np.ndarray], np.ndarray] | None = None,
) -> list[RadialWindow]:
    """Build triangular radial windows matching `glass.linear_windows(zb, dz=dz, weight=weight)`.

    When `dz` is a positive float (default `1e-3`), each triangle is sampled at
    spacing `~dz` so CAMB's `SplinedSourceWindow` represents the piecewise-linear
    triangle faithfully. Pass `dz=None` for 3-node `[z_{i-1}, z_i, z_{i+1}]` triangles.
    """
    zb_arr = np.asarray(zb, dtype=np.float64)
    if zb_arr.ndim != 1 or len(zb_arr) < 3:
        raise ValueError("linear_windows requires a 1D redshift edge array of length >= 3")
    if dz is not None and dz <= 0.0:
        raise ValueError(f"dz must be positive or None, got {dz}")
    windows = []
    for i in range(1, len(zb_arr) - 1):
        zmin, zmid, zmax = float(zb_arr[i - 1]), float(zb_arr[i]), float(zb_arr[i + 1])
        if dz is None:
            za = np.array([zmin, zmid, zmax], dtype=np.float64)
            wa = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            n_lo = max(round((zmid - zmin) / dz), 2) - 1
            n_hi = max(round((zmax - zmid) / dz), 2)
            za = np.concatenate(
                [np.linspace(zmin, zmid, n_lo, endpoint=False), np.linspace(zmid, zmax, n_hi)]
            )
            wa = np.concatenate(
                [np.linspace(0.0, 1.0, n_lo, endpoint=False), np.linspace(1.0, 0.0, n_hi)]
            )
        if weight is not None:
            wa = wa * np.asarray(weight(za), dtype=np.float64)
        windows.append(RadialWindow(za=jnp.asarray(za), wa=jnp.asarray(wa), zeff=zmid))
    return windows


def _membership_windows(shells: Sequence[RadialWindow]) -> list[RadialWindow]:
    """Unit-sum shell membership windows for restricting or partitioning a galaxy `n(z)`.

    Windows whose weights already lie in `[0, 1]` (such as `linear_windows` or
    `tophat_windows`) are returned unchanged. Volume-weighted windows (such as
    `nbody.shell_windows`, where `wa = chi^2 / E(z)` for matter spectra) are
    converted to unit membership weights: `wa = 1` on disjoint shells, or
    `W_s(z) / sum_k W_k(z)` on overlapping weighted shells.
    """
    if not shells:
        return list(shells)
    was = [np.asarray(sh.wa, dtype=np.float64) for sh in shells]
    if all(float(np.max(w)) <= 1.0 + 1e-6 for w in was):
        return list(shells)
    zas = [np.asarray(sh.za, dtype=np.float64) for sh in shells]
    disjoint = len(shells) > 1 and all(float(zas[i][-1]) <= float(zas[i + 1][0]) + 1e-12 for i in range(len(zas) - 1))
    if disjoint:
        return [
            RadialWindow(za=sh.za, wa=np.ones_like(w), zeff=sh.zeff)
            for sh, w in zip(shells, was, strict=True)
        ]
    zp = np.unique(np.concatenate(zas))
    w_sum = np.sum([np.interp(zp, za, w, left=0.0, right=0.0) for za, w in zip(zas, was, strict=True)], axis=0)
    out = []
    for sh, za, w in zip(shells, zas, was, strict=True):
        za_u = zp[(zp >= za[0]) & (zp <= za[-1])]
        w_u = np.interp(za_u, za, w, left=0.0, right=0.0)
        denom = np.interp(za_u, zp, w_sum, left=0.0, right=0.0)
        w_norm = np.where(denom > 0.0, w_u / np.where(denom > 0.0, denom, 1.0), 0.0)
        out.append(RadialWindow(za=jnp.asarray(za_u), wa=jnp.asarray(w_norm), zeff=sh.zeff))
    return out


def partition_nz(
    z: ArrayLike,
    nz: ArrayLike,
    shells: Sequence[RadialWindow],
    *,
    method: str = "nnls",
    sumtol: float = 0.01,
    normalize: bool = False,
) -> np.ndarray | jax.Array:
    """Partition redshift distribution(s) `nz` onto radial `shells` (matches `glass.partition`).

    Parameters
    ----------
    z
        1D redshift grid of shape `(Nz,)`.
    nz
        Redshift distribution of shape `(Nz,)` or `(..., Nz)` (last axis matches `z`).
    shells
        Sequence of `RadialWindow` (or objects with `.za`, `.wa`).
    method
        `"nnls"` (default, integral-constrained non-negative least squares matching
        `glass.partition(..., method="nnls")`), `"lstsq"` (unconstrained least squares),
        or `"restrict"` (trapezoidal integral of `W_s(z) * nz(z)`, differentiable in JAX).
        The least-squares weights rebuild `nz` from the windows, `sum_s x_s W_s(z)`; the
        restricted ones say what fraction of the galaxies each shell holds, converting
        volume-weighted shells (such as `nbody.shell_windows`) to unit membership weights
        so galaxies are divided by redshift rather than by shell volume.
    sumtol
        Integral-preservation tolerance for `"nnls"` and `"lstsq"` (floored at `1e-4`).
    normalize
        If `True`, divide each partition by its sum along the shell axis so weights sum to 1.

    Returns
    -------
    np.ndarray or jax.Array
        Shell weights of shape `(S,)` for 1D `nz` or `(S, *leading_dims)` for ND `nz`,
        matching `glass.partition`'s axis ordering.
    """
    if method not in ("nnls", "lstsq", "restrict"):
        raise ValueError(f"method must be 'nnls', 'lstsq', or 'restrict', got {method!r}")

    if method == "restrict":
        shells = _membership_windows(shells)
        use_jax = isinstance(nz, jax.Array) or isinstance(z, jax.Array)
        z_np = np.asarray(z, dtype=np.float64)
        nz_arr = jnp.asarray(nz, dtype=jnp.float64) if use_jax else np.asarray(nz, dtype=np.float64)
        xp = jnp if use_jax else np
        parts = []
        for sh in shells:
            za = np.asarray(sh.za, dtype=np.float64)
            wa = np.asarray(sh.wa, dtype=np.float64)
            z_lo, z_hi = float(za[0]), float(za[-1])
            mask = (z_np >= z_lo) & (z_np <= z_hi)
            zp = np.union1d(z_np[mask], za)
            w_zp = np.interp(zp, za, wa, left=0.0, right=0.0)
            if use_jax:
                zp_j = jnp.asarray(zp, dtype=jnp.float64)
                z_j = jnp.asarray(z_np, dtype=jnp.float64)
                flat = nz_arr.reshape((-1, nz_arr.shape[-1]))
                f_zp = jax.vmap(
                    lambda row, _zp=zp_j, _z=z_j: jnp.interp(_zp, _z, row, left=0.0, right=0.0)
                )(flat)
                f_zp = f_zp.reshape(nz_arr.shape[:-1] + (zp.shape[0],))
                parts.append(jnp.trapezoid(f_zp * jnp.asarray(w_zp, dtype=jnp.float64), zp_j, axis=-1))
            else:
                flat = nz_arr.reshape((-1, nz_arr.shape[-1]))
                f_zp = np.stack([np.interp(zp, z_np, row, left=0.0, right=0.0) for row in flat], axis=0)
                f_zp = f_zp.reshape(nz_arr.shape[:-1] + (zp.shape[0],))
                parts.append(np.trapezoid(f_zp * w_zp, zp, axis=-1))
        out = xp.stack(parts, axis=0)
        if normalize:
            denom = xp.sum(out, axis=0, keepdims=True)
            out = xp.where(denom > 0.0, out / xp.where(denom > 0.0, denom, 1.0), 0.0)
        return out

    z_np = np.asarray(z, dtype=np.float64)
    nz_np = np.asarray(nz, dtype=np.float64)
    if z_np.ndim != 1 or nz_np.shape[-1] != z_np.shape[0]:
        raise ValueError(f"Expected z shape (Nz,) and nz shape (..., Nz), got {z_np.shape} and {nz_np.shape}")
    dims = nz_np.shape[:-1]
    n_shells = len(shells)

    zp = z_np.copy()
    for sh in shells:
        zp = np.union1d(zp, np.asarray(sh.za, dtype=np.float64))
    dz_grid = np.gradient(zp)

    a = np.empty((n_shells, zp.shape[0]), dtype=np.float64)
    for s, sh in enumerate(shells):
        za = np.asarray(sh.za, dtype=np.float64)
        wa = np.asarray(sh.wa, dtype=np.float64)
        row = np.interp(zp, za, wa, left=0.0, right=0.0)
        norm = float(np.trapezoid(row, zp))
        a[s] = (row / norm if norm > 0.0 else row) * dz_grid

    flat_nz = nz_np.reshape((-1, z_np.shape[0]))
    b = np.stack([np.interp(zp, z_np, row, left=0.0, right=0.0) * dz_grid for row in flat_nz], axis=0)

    mult = 1.0 / max(float(sumtol), 1e-4)
    a_aug = np.concatenate([a, np.full((n_shells, 1), mult, dtype=np.float64)], axis=-1)
    integ = np.trapezoid(flat_nz, z_np, axis=-1)[:, None]
    b_aug = np.concatenate([b, mult * integ], axis=-1)

    q, r = np.linalg.qr(a_aug.T)
    y = b_aug @ q  # (n_rows, n_shells)
    if method == "nnls":
        x = np.stack([_scipy_nnls(r, y[i])[0] for i in range(y.shape[0])], axis=0)
    else:
        x = np.stack([np.linalg.lstsq(r, y[i], rcond=None)[0] for i in range(y.shape[0])], axis=0)
    out = x.T.reshape((n_shells, *dims))
    if normalize:
        denom = np.sum(out, axis=0, keepdims=True)
        out = np.where(denom > 0.0, out / np.where(denom > 0.0, denom, 1.0), 0.0)
    return out


def tophat_windows(zb: Sequence[float] | np.ndarray, *, n_points: int = 17) -> list[RadialWindow]:
    """Build non-overlapping top-hat radial windows between consecutive edges in `zb`.

    Each shell spans `[zb[i], zb[i + 1]]` with unit weight on `n_points` uniform nodes and
    effective redshift at the midpoint. Compared with `linear_windows` of the same spacing,
    top-hat windows halve the radial variance (cutting galaxy-clustering shell broadening)
    and avoid overlapping-shell correlation bottlenecks in thin-shell lognormal solves.
    """
    zb_arr = np.asarray(zb, dtype=np.float64)
    if zb_arr.ndim != 1 or len(zb_arr) < 2:
        raise ValueError("tophat_windows requires a 1D redshift edge array of length >= 2")
    if n_points < 2:
        raise ValueError("n_points must be at least 2")
    windows = []
    for i in range(len(zb_arr) - 1):
        za = np.linspace(zb_arr[i], zb_arr[i + 1], n_points, dtype=np.float64)
        wa = np.ones(n_points, dtype=np.float64)
        zeff = float(0.5 * (zb_arr[i] + zb_arr[i + 1]))
        windows.append(RadialWindow(za=jnp.asarray(za), wa=jnp.asarray(wa), zeff=zeff))
    return windows


# ---------------------------------------------------------------------------
# 3D Matter Power Spectrum: Eisenstein-Hu (1998/1999) + Takahashi (2012) Halofit
# ---------------------------------------------------------------------------


def _eh98_transfer(cosmo: Cosmology, k: jax.Array) -> jax.Array:
    """Eisenstein & Hu (1998, ApJ 496, 605) full transfer function with BAO wiggles.

    `k` is in Mpc^-1.
    """
    dtype = jnp.result_type(k, jnp.asarray(cosmo.omega_m))
    k = jnp.asarray(k, dtype=dtype)
    om = jnp.asarray(cosmo.omega_m, dtype=dtype)
    ob = jnp.asarray(cosmo.omega_b, dtype=dtype)
    h = jnp.asarray(cosmo.h, dtype=dtype)
    t27 = jnp.asarray(cosmo.T_cmb / 2.7, dtype=dtype)

    wm = om * h * h
    wb = ob * h * h
    fb = wb / wm
    fc = 1.0 - fb

    z_eq = 2.50e4 * wm * (t27 ** (-4.0))
    k_eq = 7.46e-2 * wm * (t27 ** (-2.0))

    b1 = 0.313 * (wm ** (-0.419)) * (1.0 + 0.607 * (wm**0.674))
    b2 = 0.238 * (wm**0.223)
    z_d = 1291.0 * (wm**0.251) / (1.0 + 0.659 * (wm**0.828)) * (1.0 + b1 * (wb**b2))

    R_d = 31.5 * wb * (t27 ** (-4.0)) * (1000.0 / z_d)
    R_eq = 31.5 * wb * (t27 ** (-4.0)) * (1000.0 / z_eq)
    s = (
        (2.0 / (3.0 * k_eq))
        * jnp.sqrt(6.0 / R_eq)
        * jnp.log((jnp.sqrt(1.0 + R_d) + jnp.sqrt(R_d + R_eq)) / (1.0 + jnp.sqrt(R_eq)))
    )
    k_silk = 1.6 * (wb**0.52) * (wm**0.73) * (1.0 + (10.4 * wm) ** (-0.95))

    q = k / (13.41 * k_eq)

    # CDM piece
    a1 = (46.9 * wm) ** 0.670 * (1.0 + (32.1 * wm) ** (-0.532))
    a2 = (12.0 * wm) ** 0.424 * (1.0 + (45.0 * wm) ** (-0.582))
    alpha_c = (a1 ** (-fb)) * (a2 ** (-(fb**3)))

    b1c = 0.944 / (1.0 + (458.0 * wm) ** (-0.708))
    b2c = (0.395 * wm) ** (-0.0266)
    beta_c = 1.0 / (1.0 + b1c * (fc**b2c - 1.0))

    def t0_tilde(alpha, beta):
        c_term = 14.2 / alpha + 386.0 / (1.0 + 69.9 * (q**1.08))
        l_term = jnp.log(math.e + 1.8 * beta * q)
        return l_term / (l_term + c_term * q * q)

    ks = k * s
    f_weight = 1.0 / (1.0 + (ks / 5.4) ** 4)
    T_c = f_weight * t0_tilde(1.0, beta_c) + (1.0 - f_weight) * t0_tilde(alpha_c, beta_c)

    # Baryon piece
    y = (1.0 + z_eq) / (1.0 + z_d)
    sq1y = jnp.sqrt(1.0 + y)
    G_y = y * (-6.0 * sq1y + (2.0 + 3.0 * y) * jnp.log((sq1y + 1.0) / (sq1y - 1.0)))
    alpha_b = 2.07 * k_eq * s * ((1.0 + R_d) ** (-0.75)) * G_y
    beta_node = 8.41 * (wm**0.435)
    beta_b = 0.5 + fb + (3.0 - 2.0 * fb) * jnp.sqrt((17.2 * wm) ** 2 + 1.0)
    s_tilde = s / ((1.0 + (beta_node / ks) ** 3) ** (1.0 / 3.0))

    x_b = k * s_tilde
    j0 = jnp.where(x_b < 1e-4, 1.0 - (x_b**2) / 6.0, jnp.sin(x_b) / jnp.where(x_b < 1e-4, 1.0, x_b))
    T_b = (
        t0_tilde(1.0, 1.0) / (1.0 + (ks / 5.2) ** 2)
        + alpha_b / (1.0 + (beta_b / ks) ** 3) * jnp.exp(-((k / k_silk) ** 1.4))
    ) * j0

    return fb * T_b + fc * T_c


def _eh99_neutrino_suppression(
    cosmo: Cosmology, k: jax.Array, z: jax.Array, d_raw_z: jax.Array, *, matter_type: str = "total"
) -> jax.Array:
    """Scale- and z-dependent transfer ratio from EH99 for `matter_type='total'` or `'cb'`.

    Exact unity when `cosmo.m_nu == 0`.
    """
    dtype = jnp.result_type(k, z, jnp.asarray(cosmo.omega_m))
    om = jnp.asarray(cosmo.omega_m, dtype=dtype)
    ob = jnp.asarray(cosmo.omega_b, dtype=dtype)
    h = jnp.asarray(cosmo.h, dtype=dtype)
    m_nu = jnp.asarray(cosmo.m_nu, dtype=dtype)
    t27 = jnp.asarray(cosmo.T_cmb / 2.7, dtype=dtype)

    wm = om * h * h
    f_nu_raw = (m_nu / jnp.asarray(_MNU_TO_OMEGAH2, dtype=dtype)) / wm
    has_nu = f_nu_raw > 1e-8
    f_nu = jnp.where(has_nu, f_nu_raw, 1e-4)
    f_b = ob / om
    f_c = 1.0 - f_b - f_nu
    f_cb = 1.0 - f_nu
    n_nu = jnp.asarray(1.0, dtype=dtype)

    z_eq = 2.50e4 * wm * (t27 ** (-4.0))
    q = k * (t27**2) / wm

    def _master_t(fn, fcb, fc_val, fnb):
        p_cb = 0.25 * (5.0 - jnp.sqrt(1.0 + 24.0 * fcb))
        d1 = (1.0 + z_eq) * d_raw_z
        y_fs = 17.2 * fn * (1.0 + 0.488 * (fn ** (-7.0 / 6.0))) * ((n_nu * q / fn) ** 2)
        d1_b = d1[..., None]
        y_fs_b = y_fs[None, ...] if (k.ndim == 1 and d1.ndim > 0) else y_fs
        q_b = q[None, ...] if (k.ndim == 1 and d1.ndim > 0) else q
        k_b = k[None, ...] if (k.ndim == 1 and d1.ndim > 0) else k
        base_term = 1.0 if matter_type == "cb" else (fcb ** (0.7 / p_cb))
        d_grow = (
            (base_term + (d1_b / (1.0 + y_fs_b)) ** 0.7) ** (p_cb / 0.7)
            * (d1_b ** (1.0 - p_cb))
        )
        b1 = 0.313 * (wm ** (-0.419)) * (1.0 + 0.607 * (wm**0.674))
        b2 = 0.238 * (wm**0.223)
        z_d = 1291.0 * (wm**0.251) / (1.0 + 0.659 * (wm**0.828)) * (1.0 + b1 * ((ob * h * h) ** b2))
        y_d = (1.0 + z_eq) / (1.0 + z_d)
        p_c = 0.25 * (5.0 - jnp.sqrt(1.0 + 24.0 * fc_val))
        alpha_nu = (
            (fc_val / fcb)
            * (5.0 - 2.0 * (p_c + p_cb))
            / (5.0 - 4.0 * p_cb)
            * (1.0 - 0.553 * fnb + 0.126 * (fnb**3))
            / (1.0 - 0.193 * jnp.sqrt(fn * n_nu) + 0.169 * fn * (n_nu**0.2))
            * ((1.0 + y_d) ** (p_cb - p_c))
            * (
                1.0
                + (p_c - p_cb)
                / 2.0
                * (1.0 + 1.0 / ((3.0 - 4.0 * p_c) * (7.0 - 4.0 * p_cb)))
                / (1.0 + y_d)
            )
        )
        k_eq = 7.46e-2 * wm * (t27 ** (-2.0))
        R_d = 31.5 * ob * h * h * (t27 ** (-4.0)) * (1000.0 / z_d)
        R_eq = 31.5 * ob * h * h * (t27 ** (-4.0)) * (1000.0 / z_eq)
        s = (
            (2.0 / (3.0 * k_eq))
            * jnp.sqrt(6.0 / R_eq)
            * jnp.log((jnp.sqrt(1.0 + R_d) + jnp.sqrt(R_d + R_eq)) / (1.0 + jnp.sqrt(R_eq)))
        )
        gamma_eff = om * h * (
            jnp.sqrt(alpha_nu) + (1.0 - jnp.sqrt(alpha_nu)) / (1.0 + (0.43 * k_b * s) ** 4)
        )
        q_eff = q_b * (om * h / gamma_eff)
        beta_c = 1.0 / (1.0 - 0.949 * fnb)
        L_val = jnp.log(math.e + 1.84 * beta_c * jnp.sqrt(alpha_nu) * q_eff)
        C_val = 14.4 + 325.0 / (1.0 + 60.5 * (q_eff**1.11))
        T_sup = L_val / (L_val + C_val * (q_eff**2))
        q_nu = 3.92 * q_b * jnp.sqrt(n_nu / fn)
        B_k = 1.0 + 1.24 * (fn**0.64) * (n_nu ** (0.3 + 0.6 * fn)) / (
            q_nu ** (-1.6) + q_nu**0.8
        )
        return (d_grow / d1_b) * T_sup * B_k

    def _master_t_zero():
        b1 = 0.313 * (wm ** (-0.419)) * (1.0 + 0.607 * (wm**0.674))
        b2 = 0.238 * (wm**0.223)
        z_d = 1291.0 * (wm**0.251) / (1.0 + 0.659 * (wm**0.828)) * (1.0 + b1 * ((ob * h * h) ** b2))
        y_d = (1.0 + z_eq) / (1.0 + z_d)
        fc0 = 1.0 - f_b
        p_c0 = 0.25 * (5.0 - jnp.sqrt(1.0 + 24.0 * fc0))
        alpha_0 = (
            fc0
            * (5.0 - 2.0 * p_c0)
            / 5.0
            * (1.0 - 0.553 * f_b + 0.126 * (f_b**3))
            * ((1.0 + y_d) ** (-p_c0))
            * (1.0 + 0.5 * p_c0 * (1.0 + 1.0 / (7.0 * (3.0 - 4.0 * p_c0))) / (1.0 + y_d))
        )
        k_eq = 7.46e-2 * wm * (t27 ** (-2.0))
        R_d = 31.5 * ob * h * h * (t27 ** (-4.0)) * (1000.0 / z_d)
        R_eq = 31.5 * ob * h * h * (t27 ** (-4.0)) * (1000.0 / z_eq)
        s = (
            (2.0 / (3.0 * k_eq))
            * jnp.sqrt(6.0 / R_eq)
            * jnp.log((jnp.sqrt(1.0 + R_d) + jnp.sqrt(R_d + R_eq)) / (1.0 + jnp.sqrt(R_eq)))
        )
        q_b = q[None, ...] if (k.ndim == 1 and d_raw_z.ndim > 0) else q
        k_b = k[None, ...] if (k.ndim == 1 and d_raw_z.ndim > 0) else k
        gamma_eff = om * h * (
            jnp.sqrt(alpha_0) + (1.0 - jnp.sqrt(alpha_0)) / (1.0 + (0.43 * k_b * s) ** 4)
        )
        q_eff = q_b * (om * h / gamma_eff)
        beta_c0 = 1.0 / (1.0 - 0.949 * f_b)
        L_val = jnp.log(math.e + 1.84 * beta_c0 * jnp.sqrt(alpha_0) * q_eff)
        C_val = 14.4 + 325.0 / (1.0 + 60.5 * (q_eff**1.11))
        return L_val / (L_val + C_val * (q_eff**2))

    t_with = _master_t(f_nu, f_cb, f_c, f_nu + f_b)
    t_zero = _master_t_zero()
    ratio = t_with / t_zero
    return jnp.where(has_nu, ratio, 1.0)


def _sigma_r_sq(k: jax.Array, pk: jax.Array, r: jax.Array) -> jax.Array:
    """Top-hat variance `sigma^2(R)` on a log-spaced k grid."""
    x = k * r
    # Top-hat window W(x) = 3 (sin x - x cos x) / x^3 with safe small-x Taylor series
    w = jnp.where(
        x < 1e-2,
        1.0 - (x**2) / 10.0 + (x**4) / 280.0,
        3.0 * (jnp.sin(x) - x * jnp.cos(x)) / jnp.where(x < 1e-2, 1.0, x**3),
    )
    integrand = (k**3) * pk * (w**2) / (2.0 * math.pi**2)
    return jnp.trapezoid(integrand, jnp.log(k), axis=-1)


def linear_matter_power(
    cosmo: Cosmology,
    k: ArrayLike,
    z: ArrayLike,
    *,
    matter_type: str = "total",
) -> jax.Array:
    """Linear matter power spectrum `P_lin(k, z)` in Mpc^3 for `k` in Mpc^-1.

    Parameters
    ----------
    cosmo
        Cosmological parameters.
    k
        Wavenumbers in Mpc^-1, shape `(nk,)` or `(nz, nk)`.
    z
        Redshifts, scalar or shape `(nz,)`.
    matter_type
        `"total"` (CDM + baryons + neutrinos) or `"cb"` (CDM + baryons, matching
        CAMB `delta_nonu`; CAMB `counts_density` is CDM alone).
    """
    if matter_type not in ("total", "cb"):
        raise ValueError(f"Unknown matter_type={matter_type!r}; expected 'total' or 'cb'.")
    k = jnp.asarray(k)
    z = jnp.asarray(z)
    scalar_z = z.ndim == 0
    z_1d = z[None] if scalar_z else z
    dtype = jnp.result_type(k, z_1d, jnp.asarray(cosmo.omega_m))
    k = k.astype(dtype)
    z_1d = z_1d.astype(dtype)

    om = jnp.asarray(cosmo.omega_m, dtype=dtype)
    h = jnp.asarray(cosmo.h, dtype=dtype)
    ns = jnp.asarray(cosmo.n_s, dtype=dtype)
    k_piv = jnp.asarray(cosmo.k_pivot, dtype=dtype)
    d_h = jnp.asarray(C_KMS / 100.0, dtype=dtype) / h

    # Growth factor on z_1d and at z = 0
    ln_a_grid, d_grid, _ = _solve_growth_ode(cosmo, dtype=dtype)
    d_raw_0 = d_grid[-1]
    d_raw_z = jnp.interp(-jnp.log1p(z_1d), ln_a_grid, d_grid)

    def _unnorm_pk0(k_eval):
        T_k = _eh98_transfer(cosmo, k_eval)
        return ((k_eval / k_piv) ** (ns - 1.0)) * k_eval * (T_k**2)

    if cosmo.sigma_8 is not None:
        # sigma_8 is defined on total matter (matches CAMB get_sigma8_0)
        k_s8 = jnp.geomspace(1e-4, 50.0, 512, dtype=dtype)
        pk0_unnorm_s8 = _unnorm_pk0(k_s8)
        nu_ratio_0 = _eh99_neutrino_suppression(
            cosmo, k_s8, jnp.array([0.0], dtype=dtype), d_raw_0[None], matter_type="total"
        )[0]
        r8 = jnp.asarray(8.0, dtype=dtype) / h
        sig8_sq_unnorm = _sigma_r_sq(k_s8, pk0_unnorm_s8 * (nu_ratio_0**2), r8)
        norm_amp = (jnp.asarray(cosmo.sigma_8, dtype=dtype) ** 2) / sig8_sq_unnorm
        growth_sq = (d_raw_z / d_raw_0) ** 2
    else:
        A_s = jnp.asarray(cosmo.A_s, dtype=dtype)
        norm_amp = (8.0 * (math.pi**2) / 25.0) * (d_h**4) / (om**2) * A_s * (d_raw_0**2)
        growth_sq = (d_raw_z / d_raw_0) ** 2

    pk0_base = norm_amp * _unnorm_pk0(k)  # (nk,) or (nz, nk)
    nu_ratio = _eh99_neutrino_suppression(cosmo, k, z_1d, d_raw_z, matter_type=matter_type)
    if k.ndim == 1:
        pk = growth_sq[:, None] * pk0_base[None, :] * (nu_ratio**2)
    else:
        pk = growth_sq[:, None] * pk0_base * (nu_ratio**2)
    return pk[0] if scalar_z else pk


def _halofit_takahashi_single_z(
    cosmo: Cosmology,
    z: jax.Array,
    k_int: jax.Array,
    pk_lin_int: jax.Array,
    k_out: jax.Array,
    pk_lin_out: jax.Array,
) -> jax.Array:
    """Takahashi et al. (2012) Halofit + Bird (2012) neutrino terms at a single redshift z."""
    dtype = pk_lin_out.dtype
    ln_k = jnp.log(k_int)
    dlnk = ln_k[1] - ln_k[0]
    delta2_int = (k_int**3) * pk_lin_int / (2.0 * math.pi**2)

    def sigma_moments(ln_r):
        r = jnp.exp(ln_r)
        kr2 = (k_int * r) ** 2
        w = jnp.exp(-kr2)
        i0 = jnp.sum(delta2_int * w) * dlnk
        i1 = jnp.sum(delta2_int * kr2 * w) * dlnk
        i2 = jnp.sum(delta2_int * (kr2**2) * w) * dlnk
        return i0, i1, i2

    # Solve ln(sigma^2(R)) = 0 for ln(R) using safeguarded Newton-Raphson (12 steps)
    # Brackets: ln_r in [ln(1e-4), ln(50.0)]
    ln_r_lo = jnp.asarray(math.log(1e-4), dtype=dtype)
    ln_r_hi = jnp.asarray(math.log(50.0), dtype=dtype)
    # Check whether nonlinearity is reached at all on the grid (very high z)
    s0_lo, _, _ = sigma_moments(ln_r_lo)
    has_nl = s0_lo > 1.0

    # Initialize via coarse grid scan over 32 ln_r values for rock-solid starting point
    ln_r_scan = jnp.linspace(ln_r_lo, ln_r_hi, 32, dtype=dtype)
    kr2_scan = (k_int[None, :] * jnp.exp(ln_r_scan)[:, None]) ** 2
    s_scan = jnp.sum(delta2_int[None, :] * jnp.exp(-kr2_scan), axis=-1) * dlnk
    # Linear interpolation of ln(s_scan) (monotonically decreasing) to find ln(s) == 0
    ln_s_scan = jnp.log(jnp.maximum(s_scan, 1e-30))
    ln_r0 = jnp.interp(0.0, ln_s_scan[::-1], ln_r_scan[::-1])

    def newton_step(ln_r, _):
        i0, i1, _ = sigma_moments(ln_r)
        f = jnp.log(jnp.maximum(i0, 1e-30))
        df = -2.0 * i1 / jnp.maximum(i0, 1e-30)
        step = jnp.clip(-f / jnp.where(jnp.abs(df) > 1e-12, df, -1.0), -1.0, 1.0)
        return jnp.clip(ln_r + step, ln_r_lo, ln_r_hi), None

    ln_r_star, _ = jax.lax.scan(newton_step, ln_r0, None, length=10)
    r_sigma = jnp.exp(ln_r_star)
    k_sigma = 1.0 / r_sigma

    i0, i1, i2 = sigma_moments(ln_r_star)
    r1 = i1 / jnp.maximum(i0, 1e-30)
    r2 = i2 / jnp.maximum(i0, 1e-30)
    n_eff = -3.0 + 2.0 * r1
    C_curv = 4.0 * (r1**2) - 4.0 * (r2 - r1)

    # Background densities at z
    om = jnp.asarray(cosmo.omega_m, dtype=dtype)
    h = jnp.asarray(cosmo.h, dtype=dtype)
    w0 = jnp.asarray(cosmo.w0, dtype=dtype)
    m_nu = jnp.asarray(cosmo.m_nu, dtype=dtype)
    f_nu = (m_nu / jnp.asarray(_MNU_TO_OMEGAH2, dtype=dtype)) / (om * h * h)

    e_z = hubble_e(cosmo, z)
    e2 = e_z * e_z
    om_z = om * ((1.0 + z) ** 3) / e2
    og_h2, our_h2, _, onu0, has_mnu = _radiation_params(cosmo, dtype)
    # Dark energy fraction at z
    omega_de0 = 1.0 - om - (og_h2 + our_h2) / (h * h)
    ode_z = omega_de0 * ((1.0 + z) ** (3.0 * (1.0 + w0))) / e2

    n1 = n_eff
    n2 = n1 * n1
    n3 = n2 * n1
    n4 = n2 * n2

    # Takahashi+2012 Eqs. (A6)-(A13)
    a_n = 10.0 ** (
        1.5222
        + 2.8553 * n1
        + 2.3706 * n2
        + 0.9903 * n3
        + 0.2250 * n4
        - 0.6038 * C_curv
        + 0.1749 * ode_z * (1.0 + w0)
    )
    b_n = 10.0 ** (
        -0.5642
        + 0.5864 * n1
        + 0.5716 * n2
        - 1.5474 * C_curv
        + 0.2279 * ode_z * (1.0 + w0)
    )
    c_n = 10.0 ** (0.3698 + 2.0404 * n1 + 0.8161 * n2 + 0.5869 * C_curv)
    gamma_n = 0.1971 - 0.0843 * n1 + 0.8460 * C_curv
    alpha_n = jnp.abs(6.0835 + 1.3373 * n1 - 0.1959 * n2 - 5.5274 * C_curv)
    beta_n = (
        2.0379
        - 0.7354 * n1
        + 0.3157 * n2
        + 1.2490 * n3
        + 0.3980 * n4
        - 0.1682 * C_curv
        + f_nu * (1.081 + 0.395 * n2)
    )
    nu_n = 10.0 ** (5.2105 + 3.6902 * n1)

    f1 = om_z ** (-0.0307)
    f2 = om_z ** (-0.0585)
    f3 = om_z**0.0743

    delta2_l = (k_out**3) * pk_lin_out / (2.0 * math.pi**2)
    y = k_out / k_sigma
    f_y = 0.25 * y + 0.125 * (y**2)

    kh = k_out / h
    delta2_tilde = delta2_l * (1.0 + f_nu * 47.48 * (kh**2) / (1.0 + 1.5 * (kh**2)))
    delta2_q = delta2_l * ((1.0 + delta2_tilde) ** beta_n) / (1.0 + alpha_n * delta2_tilde) * jnp.exp(-f_y)

    # Guard y^3f1 and nu_n/y^2 for very small y
    y_safe = jnp.maximum(y, 1e-12)
    delta2_hp = (a_n * (y_safe ** (3.0 * f1))) / (
        1.0 + b_n * (y_safe**f2) + (c_n * f3 * y_safe) ** (3.0 - gamma_n)
    )
    nu_halo_corr = 1.0 + f_nu * (0.977 - 18.015 * (om - 0.3))
    delta2_h = (delta2_hp / (1.0 + nu_n / (y_safe**2))) * nu_halo_corr
    delta2_h = jnp.where(y < 1e-6, 0.0, delta2_h)

    delta2_nl = jnp.where(has_nl, delta2_q + delta2_h, delta2_l)
    return delta2_nl * (2.0 * math.pi**2) / (k_out**3)


# @sc [decision:theory_and_spectra.matter_power_source]
def nonlinear_matter_power(
    cosmo: Cosmology,
    k: ArrayLike,
    z: ArrayLike,
    *,
    matter_type: str = "total",
) -> jax.Array:
    """Nonlinear (Takahashi+2012 Halofit) matter power spectrum `P(k, z)` in Mpc^3.

    Parameters
    ----------
    cosmo
        Cosmological parameters.
    k
        Wavenumbers in Mpc^-1, shape `(nk,)` (or `(nz, nk)` when evaluated per redshift).
    z
        Redshifts, scalar or shape `(nz,)`.
    matter_type
        `"total"` (CDM + baryons + neutrinos, default for lensing) or `"cb"`
        (CDM + baryons, matching galaxy clustering and CAMB `counts_density`).
    """
    _validate_matter_type(matter_type)
    k = jnp.asarray(k)
    z = jnp.asarray(z)
    scalar_z = z.ndim == 0
    z_1d = z[None] if scalar_z else z
    dtype = jnp.result_type(k, z_1d, jnp.asarray(cosmo.omega_m))
    z_1d = z_1d.astype(dtype)

    # Internal log-k grid for Halofit sigma(R) integrals (k in [1e-4, 500] Mpc^-1)
    k_int = jnp.geomspace(1e-4, 500.0, 256, dtype=dtype)
    pk_lin_int = linear_matter_power(cosmo, k_int, z_1d, matter_type=matter_type)  # (nz, 256)

    k_out = k.astype(dtype)
    pk_lin_out = linear_matter_power(cosmo, k_out, z_1d, matter_type=matter_type)  # (nz, nk)
    if k_out.ndim == 1:
        pk_nl = jax.vmap(
            lambda zi, pli, plo: _halofit_takahashi_single_z(cosmo, zi, k_int, pli, k_out, plo)
        )(z_1d, pk_lin_int, pk_lin_out)
    else:
        pk_nl = jax.vmap(
            lambda zi, pli, ko, plo: _halofit_takahashi_single_z(cosmo, zi, k_int, pli, ko, plo)
        )(z_1d, pk_lin_int, k_out, pk_lin_out)

    return pk_nl[0] if scalar_z else pk_nl


# ---------------------------------------------------------------------------
# Hybrid CAMB-calibrated P(k, z) wrapper
# ---------------------------------------------------------------------------


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class PowerSpectrumCorrection:
    """Smooth log-space calibration table `log R(z, k) = log(P_oracle / P_jax)` at fiducial cosmo.

    Applying `R(z, k) * P_jax(cosmo, k, z)` reproduces the oracle (e.g., CAMB HMCode-2020)
    exactly at the fiducial cosmology while remaining 100% pure-JAX differentiable
    with respect to cosmological parameters.
    """

    z_grid: jax.Array
    ln_k_grid: jax.Array
    log_ratio: jax.Array  # shape (nz, nk)

    def tree_flatten(self):
        return (self.z_grid, self.ln_k_grid, self.log_ratio), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)

    def eval_ratio(self, k: ArrayLike, z: ArrayLike) -> jax.Array:
        """Bilinear interpolation of `R(z, k) = exp(log_ratio(z, ln k))` clamped at edges."""
        ln_k = jnp.log(jnp.asarray(k))
        z_arr = jnp.asarray(z)
        if z_arr.ndim == 0:
            z_b = jnp.broadcast_to(z_arr, ln_k.shape)
            lnk_b = ln_k
        elif z_arr.ndim == 1 and ln_k.ndim == 1:
            z_b = z_arr[:, None]
            lnk_b = ln_k[None, :]
        elif z_arr.ndim == 1 and ln_k.ndim == 2:
            z_b = z_arr[:, None]
            lnk_b = ln_k
        else:
            z_b, lnk_b = jnp.broadcast_arrays(z_arr, ln_k)

        zg = self.z_grid
        kg = self.ln_k_grid
        # Normalized fractional indices for bilinear interpolation
        iz_f = jnp.interp(z_b, zg, jnp.arange(zg.shape[0], dtype=zg.dtype))
        ik_f = jnp.interp(lnk_b, kg, jnp.arange(kg.shape[0], dtype=kg.dtype))

        iz0 = jnp.clip(jnp.floor(iz_f).astype(jnp.int32), 0, zg.shape[0] - 2)
        ik0 = jnp.clip(jnp.floor(ik_f).astype(jnp.int32), 0, kg.shape[0] - 2)
        tz = iz_f - iz0
        tk = ik_f - ik0

        r00 = self.log_ratio[iz0, ik0]
        r01 = self.log_ratio[iz0, ik0 + 1]
        r10 = self.log_ratio[iz0 + 1, ik0]
        r11 = self.log_ratio[iz0 + 1, ik0 + 1]
        log_r = (1.0 - tz) * ((1.0 - tk) * r00 + tk * r01) + tz * ((1.0 - tk) * r10 + tk * r11)
        return jnp.exp(log_r)


def calibrate_pk_to_oracle(
    cosmo_fid: Cosmology,
    oracle_pk_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    z_max: float = 3.5,
    n_z: int = 64,
    k_min: float = 1e-5,
    k_max: float = 30.0,
    n_k: int = 512,
    matter_type: str = "total",
) -> PowerSpectrumCorrection:
    """Build a `PowerSpectrumCorrection` matching `oracle_pk_fn(z_grid, k_grid) -> (nz, nk)`.

    `matter_type` (`"total"` default for lensing; `"cb"` for galaxy clustering / CAMB
    `counts_density`) must match the field returned by `oracle_pk_fn`.
    """
    _validate_matter_type(matter_type)
    z_grid = np.linspace(0.0, z_max, n_z, dtype=np.float64)
    k_grid = np.geomspace(k_min, k_max, n_k, dtype=np.float64)
    pk_oracle = np.asarray(oracle_pk_fn(z_grid, k_grid), dtype=np.float64)
    pk_jax = np.asarray(
        nonlinear_matter_power(
            cosmo_fid,
            jnp.asarray(k_grid),
            jnp.asarray(z_grid),
            matter_type=matter_type,
        ),
        dtype=np.float64,
    )
    log_ratio = np.log(np.maximum(pk_oracle, 1e-40) / np.maximum(pk_jax, 1e-40))
    return PowerSpectrumCorrection(
        z_grid=jnp.asarray(z_grid),
        ln_k_grid=jnp.asarray(np.log(k_grid)),
        log_ratio=jnp.asarray(log_ratio),
    )


# ---------------------------------------------------------------------------
# cloelib@cmbx P(k, z) source (shared theory code with CLOE likelihood)
# ---------------------------------------------------------------------------


class _CloelibBackgroundAdapter:
    """Minimal `cloelib.cosmology.cosmology.Background` adapter over `Cosmology`.

    All sampled parameters (`H0`, `h`, `Omega_b0`, `Omega_cdm0`, `Omega_nu0`,
    `Omega_m0`, `As`, `ns`, `w0`, `mnu`) remain traced JAX values so gradients
    flow through `cloelib`'s CosmoPower-JAX networks and HMcode-2020 feedback
    response under `jax.jit` and `jax.grad`.
    """

    def __init__(
        self,
        cosmo: Cosmology,
        A_s: jax.Array,
        *,
        n_mnu: int,
        dtype,
    ):
        h = jnp.asarray(cosmo.h, dtype=dtype)
        om = jnp.asarray(cosmo.omega_m, dtype=dtype)
        ob = jnp.asarray(cosmo.omega_b, dtype=dtype)
        if n_mnu > 0:
            mnu = jnp.asarray(cosmo.m_nu, dtype=dtype)
            onu0 = (mnu / jnp.asarray(_MNU_TO_OMEGAH2, dtype=dtype)) / (h * h)
        else:
            mnu = jnp.asarray(0.0, dtype=dtype)
            onu0 = jnp.asarray(0.0, dtype=dtype)
        self.h = h
        self.H0 = jnp.asarray(100.0, dtype=dtype) * h
        self.Omega_b0 = ob
        self.Omega_nu0 = onu0
        self.Omega_cdm0 = om - ob - onu0
        self.Omega_m0 = om
        self.Omega_k0 = 0.0
        self.As = jnp.asarray(A_s, dtype=dtype)
        self.ns = jnp.asarray(cosmo.n_s, dtype=dtype)
        self.w0 = jnp.asarray(cosmo.w0, dtype=dtype)
        self.wa = jnp.asarray(0.0, dtype=dtype)
        self.alpha_s = 0.0
        self.mnu = mnu
        self.N_mnu = int(n_mnu)
        self.gamma_MG = 0.545


def _interp_z_lagrange4(table_zk: jax.Array, x_z: jax.Array) -> jax.Array:
    """4-point Lagrange interpolation along axis 0 of `(nz_tab, nk)` with linear edge continuation."""
    n = table_zk.shape[0]
    x_clamped = jnp.clip(x_z, 0.0, float(n - 1))
    i = jnp.clip(jnp.floor(x_clamped).astype(jnp.int32), 1, n - 3)
    t = x_clamped - i
    tm1 = t - 1.0
    tm2 = t - 2.0
    tp1 = t + 1.0
    val = (
        (-t * tm1 * tm2 / 6.0)[:, None] * table_zk[i - 1]
        + (tp1 * tm1 * tm2 / 2.0)[:, None] * table_zk[i]
        + (-tp1 * t * tm2 / 2.0)[:, None] * table_zk[i + 1]
        + (tp1 * t * tm1 / 6.0)[:, None] * table_zk[i + 2]
    )
    hi = jnp.maximum(x_z - float(n - 1), 0.0)[:, None] * (table_zk[-1] - table_zk[-2])[None, :]
    lo = jnp.minimum(x_z, 0.0)[:, None] * (table_zk[1] - table_zk[0])[None, :]
    return val + hi + lo


_CLOE_DEFAULT_K_MIN = 1e-4
_CLOE_DEFAULT_K_MAX = 500.0
_CLOE_DEFAULT_N_K = 500
# @sc [decision:theory_and_spectra.matter_power_source]
_MEAD2020_LOG_T_AGN = 7.8
_LINEAR_SIGMA_LOG_T_AGN = 7.6
_RESPONSE_K_MIN = 0.01
_RESPONSE_N_K = 32
_RESPONSE_N_MASS = 48
_RESPONSE_K_LINEAR_MAX = 1e4


def _spline_matrix(x_nodes: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    """Matrix of SciPy's not-a-knot cubic spline through `x_nodes`, evaluated at `x_eval`."""
    spline = CubicSpline(np.asarray(x_nodes, dtype=np.float64), np.eye(len(x_nodes)), axis=0)
    return np.asarray(spline(np.asarray(x_eval, dtype=np.float64)), dtype=np.float64)


def _lagrange4(table: jax.Array, x: jax.Array) -> jax.Array:
    """Four-point Lagrange interpolation along axis -1 of `table` at fractional index `x`."""
    n = table.shape[-1]
    i = jnp.clip(jnp.floor(x).astype(jnp.int32), 1, n - 3)
    t = x - i
    if table.ndim == 1:
        take = lambda j: table[i + j]
    else:
        take = lambda j: jnp.take_along_axis(table, i + j, axis=-1)
    return (
        -t * (t - 1.0) * (t - 2.0) / 6.0 * take(-1)
        + (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0 * take(0)
        - (t + 1.0) * t * (t - 2.0) / 2.0 * take(1)
        + (t + 1.0) * t * (t - 1.0) / 6.0 * take(2)
    )


def _extend_logk2_k(
    k_emu: np.ndarray,
    k_minus: np.ndarray,
    k_plus: np.ndarray,
    pk: jax.Array,
    ns: jax.Array,
) -> jax.Array:
    """Extend `(nz, n_emu)` spectrum in `k` matching `cloelib`'s `extend_logk2_power_law`."""
    parts = []
    if len(k_minus):
        slope_lo = (jnp.log(pk[:, 1]) - jnp.log(pk[:, 0])) / (
            math.log(float(k_emu[1])) - math.log(float(k_emu[0]))
        )
        parts.append(pk[:, 0:1] * jnp.asarray(k_minus / k_emu[0], dtype=pk.dtype)[None, :] ** slope_lo[:, None])
    parts.append(pk)
    if len(k_plus):
        a = 4.0 - ns
        k3pk = (float(k_emu[-1]) ** a) * pk[:, -1]
        deriv = (k3pk - (float(k_emu[-2]) ** a) * pk[:, -2]) / (
            math.log(float(k_emu[-1])) - math.log(float(k_emu[-2]))
        )
        amp = 0.25 * (deriv * deriv) / k3pk
        logkstar = math.log(float(k_emu[-1])) - 2.0 * k3pk / deriv
        kp = jnp.asarray(k_plus, dtype=pk.dtype)[None, :]
        ln_kp = jnp.asarray(np.log(k_plus), dtype=pk.dtype)[None, :]
        parts.append((kp ** (-a)) * amp[:, None] * ((ln_kp - logkstar[:, None]) ** 2))
    return jnp.concatenate(parts, axis=1)


class _CloelibPowerSpectrum:
    """Differentiable `P(k, z)` source backed by `cloelib`'s Euclid DR1 CosmoPower-JAX emulators.

    Loads the CosmoPower-JAX network weights once at construction via
    `cloelib.cosmology.cosmopower_jax_cosmology` and evaluates them directly in JAX,
    so the class works identically under both `cloelib 0.11.x` (e.g. `sp_validation`)
    and `cailmdaley/cloelib@cmbx`, caches weights in memory across unjitted calls,
    and feeds `shell_cls_from_pk`'s exact-Mellin FFTLog + Extended Limber projector.
    """

    def __init__(
        self,
        *,
        z_max: float,
        nonlinear_model: str,
        matter_type: str,
        model: str,
        log10_T_AGN: float,
        n_mnu: int,
        n_z: int,
        n_k: int,
        cast_float32: bool,
        correction_reference: Cosmology | None,
    ):
        _validate_matter_type(matter_type)
        if nonlinear_model not in ("mead2020_feedback", "mead2020", "halofit", "linear"):
            raise ValueError(
                f"Unknown nonlinear_model={nonlinear_model!r}; expected "
                "'mead2020_feedback', 'mead2020', 'halofit', or 'linear'."
            )
        if model not in ("wcdm", "lcdm"):
            raise ValueError(f"Unknown model={model!r}; expected 'wcdm' or 'lcdm'.")
        if z_max <= 0.0 or z_max > 5.0:
            raise ValueError(f"z_max={z_max} must satisfy 0 < z_max <= 5.0 for Euclid DR1 emulators.")
        if n_z < 4 or n_k < 4:
            raise ValueError("n_z and n_k must be >= 4 for 4-point Lagrange interpolation.")

        try:
            from cloelib.cosmology.cosmopower_jax_cosmology import (
                CosmoPowerJAXLCDMPerturbations,
                CosmoPowerJAXwCDMPerturbations,
                _emulator_files,
                emulator_data,
                load_pk_emulator,
                load_sigma_emulator,
            )
        except ImportError as exc:
            raise ImportError(
                "make_cloelib_pk requires `cloelib` together with `cosmopower-jax`."
            ) from exc

        self.z_max = float(z_max)
        self.nonlinear_model = nonlinear_model
        self.matter_type = matter_type
        self.model = model
        self.log10_T_AGN = float(log10_T_AGN)
        self.n_mnu = int(n_mnu)
        self.n_z = int(n_z)
        self.n_k = int(n_k)
        self.cast_float32 = bool(cast_float32)

        self._lagrange4 = _lagrange4
        self._mead2020_log_t = float(_MEAD2020_LOG_T_AGN)
        self._pert_family = (
            CosmoPowerJAXwCDMPerturbations if model == "wcdm" else CosmoPowerJAXLCDMPerturbations
        )
        sector = {
            "mead2020_feedback": "nonlinear",
            "mead2020": "nonlinear",
            "halofit": "halofit",
            "linear": "linear",
        }[nonlinear_model]
        self._pert_cls = {
            "nonlinear": self._pert_family.NonLinear,
            "halofit": self._pert_family.NonLinearHalofit,
            "linear": self._pert_family.Linear,
        }[sector]
        self._linear_cls = self._pert_family.Linear
        self._sigma_cls = (
            self._pert_family.NonLinearHalofit if sector == "halofit" else self._pert_family.Linear
        )
        self._sigma_sector = "halofit" if sector == "halofit" else "linear"

        # Concrete uniform redshift grid and extended emulator k-grid
        self.z_grid = np.linspace(0.0, self.z_max, self.n_z, dtype=np.float64)
        self._dz = float(self.z_grid[1] - self.z_grid[0])

        pk_name, cb_name, _ = _emulator_files(self._pert_cls._spec, sector, self.n_mnu)
        target_pk_name = pk_name if self.matter_type == "total" else cb_name
        _, _, sigma_name = _emulator_files(self._sigma_cls._spec, self._sigma_sector, self.n_mnu)

        self._pk_emu = load_pk_emulator(emulator_data(target_pk_name))
        self._sigma_emu = load_sigma_emulator(emulator_data(sigma_name))
        k_emu = np.asarray(self._pk_emu.modes, dtype=np.float64)
        self._k_emu = k_emu

        k_base = np.geomspace(_CLOE_DEFAULT_K_MIN, _CLOE_DEFAULT_K_MAX, _CLOE_DEFAULT_N_K)
        self._k_minus = k_base[k_base < k_emu[0]]
        self._k_plus = k_base[k_base > k_emu[-1]]
        self._i0_emu = len(self._k_minus)
        k_ext = np.concatenate((self._k_minus, k_emu, self._k_plus))
        self._lnk_unif = np.linspace(np.log(k_ext[0]), np.log(k_ext[-1]), self.n_k, dtype=np.float64)
        self._dlnk = float(self._lnk_unif[1] - self._lnk_unif[0])
        self._m_k = jnp.asarray(_spline_matrix(np.log(k_ext), self._lnk_unif), dtype=jnp.float64)

        # HMcode-2020 feedback response maps for dark-matter-only mead2020
        self._response = None
        self._linear_map = None
        self._response_k = None
        self._lin_tot_emu = None
        self._lin_cb_emu = None
        if nonlinear_model == "mead2020":
            try:
                from cloelib.cosmology.hmcode2020_feedback_jax import FeedbackResponse
            except ImportError as exc:
                raise ImportError(
                    "nonlinear_model='mead2020' requires `cloelib.cosmology.hmcode2020_feedback_jax` "
                    "(available in `cailmdaley/cloelib@cmbx`); use 'mead2020_feedback', 'halofit', "
                    "or 'linear' with standard `cloelib 0.11.x`."
                ) from exc

            lin_pk_name, lin_cb_name, _ = _emulator_files(self._linear_cls._spec, "linear", self.n_mnu)
            self._lin_tot_emu = load_pk_emulator(emulator_data(lin_pk_name))
            self._lin_cb_emu = load_pk_emulator(emulator_data(lin_cb_name))

            lnk_emu = np.log(k_emu)
            lnk_linear = np.arange(np.log(1e-5), np.log(_RESPONSE_K_LINEAR_MAX), 0.01)
            inside = lnk_linear <= lnk_emu[-1]
            linear_map = np.zeros((len(lnk_linear), len(lnk_emu)), dtype=np.float64)
            linear_map[inside] = _spline_matrix(lnk_emu, lnk_linear[inside])
            t = (lnk_linear[~inside] - lnk_emu[-1]) / (lnk_emu[-1] - lnk_emu[-2])
            linear_map[~inside, -1] = 1.0 + t
            linear_map[~inside, -2] = -t
            self._linear_map = jnp.asarray(linear_map, dtype=jnp.float64)

            lnk_r = np.linspace(np.log(_RESPONSE_K_MIN), lnk_emu[-1], _RESPONSE_N_K)
            self._response = FeedbackResponse(
                self.z_grid, np.exp(lnk_r), lnk_linear, n_mass=_RESPONSE_N_MASS
            )
            above = self._lnk_unif >= lnk_r[0]
            resp_k = np.zeros((len(self._lnk_unif), _RESPONSE_N_K), dtype=np.float64)
            resp_k[above] = _spline_matrix(lnk_r, np.minimum(self._lnk_unif[above], lnk_r[-1]))
            self._response_k = jnp.asarray(resp_k, dtype=jnp.float64)

        self._ln_correction: jax.Array | float = 0.0
        if correction_reference is not None:
            self._ln_correction = self._build_camb_correction(correction_reference)

    def _eval_emu(
        self,
        emu,
        bg: _CloelibBackgroundAdapter,
        z_vec: jax.Array,
        log_t: jax.Array,
        dtype,
    ) -> jax.Array:
        """Evaluate a cached CosmoPower-JAX emulator directly as a pure JAX function."""
        n_z = z_vec.shape[0]
        h2 = bg.h * bg.h
        p_map = {
            "ombh2": bg.Omega_b0 * h2,
            "omch2": bg.Omega_cdm0 * h2,
            "H0": bg.H0,
            "ns": bg.ns,
            "lnAs": jnp.log(bg.As * jnp.asarray(1e10, dtype=dtype)),
            "w": bg.w0,
            "w0": bg.w0,
            "wa": bg.wa,
            "mnu": bg.mnu,
            "logT_AGN": log_t,
        }
        cols = []
        for pname in emu.parameters:
            if pname == "z":
                cols.append(jnp.asarray(z_vec, dtype=dtype))
            else:
                cols.append(jnp.broadcast_to(jnp.asarray(p_map[pname], dtype=dtype), (n_z,)))
        x = jnp.stack(cols, axis=-1)
        return jnp.atleast_2d(emu.predict(x))

    def _build_camb_correction(self, cosmo_ref: Cosmology) -> jax.Array:
        """Tabulate static `ln[P_CAMB / P_cloe]` on `(z_grid, exp(lnk_unif))` at `cosmo_ref`."""
        import camb

        h = float(cosmo_ref.h)
        om = float(cosmo_ref.omega_m)
        ob = float(cosmo_ref.omega_b)
        mnu = float(cosmo_ref.m_nu) if self.n_mnu > 0 else 0.0
        omnu_h2 = mnu / _MNU_TO_OMEGAH2
        pars = camb.CAMBparams()
        pars.set_cosmology(
            H0=100.0 * h,
            ombh2=ob * h * h,
            omch2=om * h * h - ob * h * h - omnu_h2,
            mnu=mnu,
            num_massive_neutrinos=self.n_mnu,
            omk=0.0,
        )
        pars.set_dark_energy(w=float(cosmo_ref.w0), wa=0.0, dark_energy_model="ppf")
        A_s_ref = float(self._resolve_As(cosmo_ref, jnp.float64))
        pars.InitPower.set_params(As=A_s_ref, ns=float(cosmo_ref.n_s))
        is_nl = self.nonlinear_model != "linear"
        if is_nl:
            if self.nonlinear_model == "mead2020_feedback":
                log_t = (
                    float(cosmo_ref.log10_T_AGN)
                    if cosmo_ref.log10_T_AGN is not None
                    else self.log10_T_AGN
                )
                pars.NonLinearModel.set_params(
                    halofit_version="mead2020_feedback", HMCode_logT_AGN=log_t
                )
            elif self.nonlinear_model == "mead2020":
                pars.NonLinearModel.set_params(halofit_version="mead2020")
            elif self.nonlinear_model == "halofit":
                pars.NonLinearModel.set_params(halofit_version="takahashi")
            pars.NonLinear = camb.model.NonLinear_both
        else:
            pars.NonLinear = camb.model.NonLinear_none

        k_eval = np.exp(self._lnk_unif)
        pars.set_matter_power(redshifts=list(self.z_grid), kmax=min(float(k_eval[-1]), 60.0), nonlinear=is_nl)
        res = camb.get_results(pars)
        var = "delta_tot" if self.matter_type == "total" else "delta_nonu"
        interp = res.get_matter_power_interpolator(
            nonlinear=is_nl,
            hubble_units=False,
            k_hunit=False,
            var1=var,
            var2=var,
            extrap_kmax=float(k_eval[-1]) * 1.1,
        )
        pk_camb = np.asarray([interp.P(float(z), k_eval) for z in self.z_grid], dtype=np.float64)
        lnp_cloe = np.asarray(self._lnp_table(cosmo_ref), dtype=np.float64)
        return jnp.asarray(np.log(np.maximum(pk_camb, 1e-40)) - lnp_cloe, dtype=jnp.float64)

    def _resolve_As(self, cosmo: Cosmology, dtype) -> jax.Array:
        """Return `A_s`, inverting `cosmo.sigma_8` via the cached `sigma8_0` emulator if set."""
        if cosmo.sigma_8 is None:
            if cosmo.A_s is None:
                raise ValueError("Cosmology must specify either `A_s` or `sigma_8`.")
            return jnp.asarray(cosmo.A_s, dtype=dtype)

        target_s8 = jnp.asarray(cosmo.sigma_8, dtype=dtype)
        net_dtype = jnp.float32 if self.cast_float32 else dtype
        z_zero = jnp.zeros((1,), dtype=net_dtype)
        log_t_sig = jnp.asarray(_LINEAR_SIGMA_LOG_T_AGN, dtype=net_dtype)

        def _s8_of_As(a_s):
            bg = _CloelibBackgroundAdapter(cosmo, a_s, n_mnu=self.n_mnu, dtype=net_dtype)
            out = self._eval_emu(self._sigma_emu, bg, z_zero, log_t_sig, net_dtype)
            return jnp.asarray(out[0, 0], dtype=dtype)

        a_s = jnp.asarray(2.1e-9 if cosmo.A_s is None else cosmo.A_s, dtype=dtype)
        # Two multiplicative fixed-point steps (exact in 1 step for linear sigma_8 ~ sqrt(A_s))
        a_s = a_s * (target_s8 / _s8_of_As(a_s)) ** 2
        a_s = a_s * (target_s8 / _s8_of_As(a_s)) ** 2
        return a_s

    def _lnp_table(self, cosmo: Cosmology) -> jax.Array:
        """Evaluate `ln P(z_grid, exp(lnk_unif))` via cached CosmoPower-JAX emulators, shape `(n_z, n_k)`."""
        if self.n_mnu == 0 and not isinstance(cosmo.m_nu, jax.core.Tracer):
            if float(cosmo.m_nu) != 0.0:
                raise ValueError(
                    f"make_cloelib_pk was called with n_mnu=0 but cosmo.m_nu={cosmo.m_nu}; "
                    "pass n_mnu=1 for massive neutrinos."
                )

        dtype = jnp.float64
        net_dtype = jnp.float32 if self.cast_float32 else jnp.float64
        z_net = jnp.asarray(self.z_grid, dtype=net_dtype)

        A_s = self._resolve_As(cosmo, dtype)
        bg_net = _CloelibBackgroundAdapter(cosmo, A_s, n_mnu=self.n_mnu, dtype=net_dtype)

        if self.nonlinear_model == "mead2020":
            log_t = jnp.asarray(self._mead2020_log_t, dtype=net_dtype)
        else:
            raw_t = self.log10_T_AGN if cosmo.log10_T_AGN is None else cosmo.log10_T_AGN
            log_t = jnp.asarray(raw_t, dtype=net_dtype)

        pk_emu = self._eval_emu(self._pk_emu, bg_net, z_net, log_t, net_dtype)
        pk_ext = _extend_logk2_k(
            self._k_emu, self._k_minus, self._k_plus, pk_emu, bg_net.ns
        )
        lnp_unif = jnp.log(jnp.asarray(pk_ext, dtype=dtype)) @ self._m_k.T

        if self.nonlinear_model == "mead2020":
            z_zero = jnp.zeros((1,), dtype=net_dtype)
            lin_tot = self._eval_emu(self._lin_tot_emu, bg_net, z_zero, log_t, net_dtype)[0]
            lin_cb = self._eval_emu(self._lin_cb_emu, bg_net, z_zero, log_t, net_dtype)[0]
            tot0 = jnp.log(jnp.asarray(lin_tot, dtype=dtype)) @ self._linear_map.T
            cb0 = jnp.log(jnp.asarray(lin_cb, dtype=dtype)) @ self._linear_map.T
            bg64 = _CloelibBackgroundAdapter(cosmo, A_s, n_mnu=self.n_mnu, dtype=dtype)
            ln_s = (
                self._response.ln_response(
                    tot0,
                    cb0,
                    bg64.Omega_cdm0,
                    bg64.Omega_b0,
                    bg64.Omega_nu0,
                    bg64.h,
                    self._mead2020_log_t,
                )
                @ self._response_k.T
            )
            lnp_unif = lnp_unif - ln_s

        return lnp_unif + self._ln_correction

    def __call__(self, cosmo: Cosmology, k: jax.Array, z: jax.Array) -> jax.Array:
        """Evaluate `P(k, z)` in Mpc^3 matching the `shell_cls_from_pk` `pk_fn` contract."""
        k_arr = jnp.asarray(k, dtype=jnp.float64)
        z_arr = jnp.asarray(z, dtype=jnp.float64)
        scalar_z = z_arr.ndim == 0
        z_1d = z_arr[None] if scalar_z else z_arr

        lnp_table = self._lnp_table(cosmo)  # (n_z, n_k)
        x_z = z_1d / self._dz
        lnp_at_z = _interp_z_lagrange4(lnp_table, x_z)  # (nz, n_k)

        lnk = jnp.log(k_arr)
        lnk0 = float(self._lnk_unif[0])
        lnk1 = float(self._lnk_unif[-1])
        x_k = (jnp.clip(lnk, lnk0, lnk1) - lnk0) / self._dlnk

        if lnk.ndim == 1:
            x_k_2d = jnp.broadcast_to(x_k[None, :], (z_1d.shape[0], lnk.shape[0]))
            lnk_2d = lnk[None, :]
        else:
            x_k_2d = x_k
            lnk_2d = lnk

        val = self._lagrange4(lnp_at_z, x_k_2d)
        slope_hi = (lnp_at_z[:, -1] - lnp_at_z[:, -2])[:, None] / self._dlnk
        slope_lo = (lnp_at_z[:, 1] - lnp_at_z[:, 0])[:, None] / self._dlnk
        hi = slope_hi * jnp.maximum(lnk_2d - lnk1, 0.0)
        lo = slope_lo * jnp.minimum(lnk_2d - lnk0, 0.0)
        pk = jnp.exp(val + hi + lo)
        return pk[0] if scalar_z else pk


def make_cloelib_pk(
    *,
    z_max: float = 3.5,
    nonlinear_model: str = "mead2020_feedback",
    matter_type: str = "total",
    model: str = "wcdm",
    log10_T_AGN: float = 7.8,
    n_mnu: int = 1,
    n_z: int = 48,
    n_k: int = 800,
    cast_float32: bool = False,
    correction_reference: Cosmology | None = None,
) -> _CloelibPowerSpectrum:
    """Create a differentiable `P(k, z)` for `shell_cls_from_pk`, backed by `cloelib`'s Euclid DR1 emulators.

    Parameters
    ----------
    z_max
        Maximum redshift of the uniform emulator table (`<= 5.0`).
    nonlinear_model
        One of:
        - `"mead2020_feedback"`: HMcode-2020 with AGN feedback (`log10_T_AGN`),
          matching `cloelib`'s `CosmoPowerJAX*Perturbations.NonLinear`.
        - `"mead2020"`: dark-matter-only HMcode-2020 obtained by dividing
          `NonLinear(log10TAGN=7.8)` by `cloelib`'s JAX `FeedbackResponse`
          (requires `cloelib@cmbx`; optionally plus a fiducial CAMB `ln_correction`
          via `correction_reference`).
        - `"halofit"`: Takahashi+2012 Halofit (`NonLinearHalofit`).
        - `"linear"`: linear matter power spectrum (`Linear`).
    matter_type
        `"total"` (CDM + baryons + neutrinos, default — required for weak lensing /
        convergence mocks) or `"cb"` (CDM + baryons, matching galaxy clustering and
        CAMB `counts_density`).
    model
        `"wcdm"` (default; supports traced `w0` and `m_nu`) or `"lcdm"`.
    log10_T_AGN
        Default `log10(T_AGN / K)` for `"mead2020_feedback"` when `cosmo.log10_T_AGN`
        is `None`.
    n_mnu
        Number of massive neutrino species (`0`, `1`, `2`, or `3`) selecting the
        emulator family. When `n_mnu > 0`, `cosmo.m_nu` is traced differentiably.
    n_z, n_k
        Redshift and uniform `ln k` table sizes for 4-point Lagrange evaluation.
    cast_float32
        When `True`, evaluates the CosmoPower neural networks in `float32` (their
        weight precision, as in `cloelib.cosmology.cosmopower_jax_traced`), then
        promotes the log-spectrum table back to `float64`.
    correction_reference
        Optional fiducial `Cosmology` at which to tabulate CAMB's `ln[P_CAMB / P_cloe]`
        once for `"mead2020"` (zero CAMB dependency when `None`).
    """
    return _CloelibPowerSpectrum(
        z_max=z_max,
        nonlinear_model=nonlinear_model,
        matter_type=matter_type,
        model=model,
        log10_T_AGN=log10_T_AGN,
        n_mnu=n_mnu,
        n_z=n_z,
        n_k=n_k,
        cast_float32=cast_float32,
        correction_reference=correction_reference,
    )


class TabulatedPowerSpectrum:
    """`P(k, z)` interpolated from a table, matching the `shell_cls_from_pk` `pk_fn` contract.

    The table is resampled once by cubic splines in `(z, ln k)` onto a grid four times finer
    in `ln k` and spaced `dz` in redshift, and evaluated by four-point Lagrange interpolation
    of `ln P` on that grid (as `make_cloelib_pk`); beyond the tabulated `k` range
    `ln P` continues linearly in `ln k`, and redshifts are clamped to the table. The
    resampling is linear in `ln P`, so the result is differentiable with respect to the
    table values (not with respect to `cosmo`, which is accepted and ignored).

    Parameters
    ----------
    k
        Wavenumbers in Mpc^-1, shape `(nk,)`, increasing.
    z
        Redshifts, shape `(nz,)`, increasing.
    pk
        Power spectrum in Mpc^3, shape `(nz, nk)`.
    dz
        Redshift spacing of the resampled table.

    Attributes
    ----------
    z_max
        Largest tabulated redshift; `narcissus.cosmology.spectra` extrapolates beyond it with linear growth.
    """

    def __init__(self, k: np.ndarray, z: np.ndarray, pk: jax.Array, *, dz: float = 0.02):
        ln_k = np.log(np.asarray(k, dtype=np.float64))
        z = np.asarray(z, dtype=np.float64)
        self._lnk = np.linspace(ln_k[0], ln_k[-1], 4 * len(ln_k) - 3)
        self._z = np.linspace(z[0], z[-1], max(int(math.ceil((z[-1] - z[0]) / dz)) + 1, 4))
        m_k = jnp.asarray(_spline_matrix(ln_k, self._lnk))
        m_z = jnp.asarray(_spline_matrix(z, self._z))
        self._table = m_z @ jnp.log(jnp.asarray(pk, dtype=jnp.float64)) @ m_k.T
        self.z_max = float(z[-1])

    def __call__(self, cosmo: Cosmology, k: jax.Array, z: jax.Array) -> jax.Array:
        """Evaluate `P(k, z)` in Mpc^3; `k` `(nk,)` or `(nz, nk)`, `z` scalar or `(nz,)`."""
        z = jnp.asarray(z, dtype=jnp.float64)
        scalar_z = z.ndim == 0
        z_1d = jnp.atleast_1d(z)
        lnk = jnp.log(jnp.asarray(k, dtype=jnp.float64))
        lnk = jnp.broadcast_to(lnk, (z_1d.shape[0], lnk.shape[-1]))

        xz = jnp.clip((z_1d - self._z[0]) / (self._z[1] - self._z[0]), 0.0, len(self._z) - 1.0)
        rows = _interp_z_lagrange4(self._table, xz)  # (nz, nk_fine)

        lnk0, lnk1 = float(self._lnk[0]), float(self._lnk[-1])
        dlnk = float(self._lnk[1] - self._lnk[0])
        val = _lagrange4(rows, (jnp.clip(lnk, lnk0, lnk1) - lnk0) / dlnk)
        slope_hi = (rows[:, -1] - rows[:, -2])[:, None] / dlnk
        slope_lo = (rows[:, 1] - rows[:, 0])[:, None] / dlnk
        pk = jnp.exp(val + slope_hi * jnp.maximum(lnk - lnk1, 0.0) + slope_lo * jnp.minimum(lnk - lnk0, 0.0))
        return pk[0] if scalar_z else pk


# ---------------------------------------------------------------------------
# Exact-Mellin FFTLog non-Limber + Extended Limber shell C_ell projector
# ---------------------------------------------------------------------------


@lru_cache(maxsize=32)
def _fftlog_mellin_kernel(
    ell_nodes_tuple: tuple[int, ...], n_k: int, l_log: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute static FFTLog Mellin transform kernel `M_ell(1 + i*eta)`."""
    ell_nodes = np.asarray(ell_nodes_tuple, dtype=np.float64)
    m = np.arange(n_k // 2 + 1, dtype=np.float64)
    eta = 2.0 * np.pi * m / l_log
    z_m = 1.0 + 1j * eta[None, :]
    log_M = (
        0.5 * np.log(np.pi)
        + (z_m - 2.0) * np.log(2.0)
        + loggamma(0.5 * (ell_nodes[:, None] + z_m))
        - loggamma(0.5 * (3.0 + ell_nodes[:, None] - z_m))
    )
    return np.exp(log_M), eta, ell_nodes


@lru_cache(maxsize=64)
def _log_ell_spline_matrix(ell_nodes_tuple: tuple[int, ...], ell_out_start: int, ell_out_end: int) -> np.ndarray:
    """Linear matrix mapping values on `ell_nodes` to integer multipoles `[start, end]` via cubic spline in ln(ell)."""
    nodes = np.asarray(ell_nodes_tuple, dtype=np.float64)
    ells = np.arange(ell_out_start, ell_out_end + 1, dtype=np.float64)
    if len(nodes) == 1:
        return np.ones((len(ells), 1), dtype=np.float64)
    cs = CubicSpline(np.log(nodes), np.eye(len(nodes)), axis=0, bc_type="not-a-knot")
    return np.asarray(cs(np.log(ells)), dtype=np.float64)


def _build_nonlimber_ell_nodes(lmax_nl: int) -> tuple[int, ...]:
    """Dense integer multipoles up to 30, then log-spaced nodes up to `lmax_nl`."""
    if lmax_nl <= 35:
        return tuple(range(1, lmax_nl + 1))
    low = list(range(1, 31))
    n_hi = max(12, int(round(18.0 * math.log(lmax_nl / 30.0))))
    hi = np.unique(np.round(np.geomspace(31, lmax_nl, n_hi)).astype(int)).tolist()
    nodes = sorted(set(low + hi + [lmax_nl]))
    return tuple(nodes)


def _build_limber_ell_nodes(lmin: int, lmax: int) -> tuple[int, ...]:
    """Log-spaced multipole nodes covering `[lmin, lmax]` for Extended Limber."""
    if lmax - lmin <= 20:
        return tuple(range(lmin, lmax + 1))
    n_pts = max(16, int(round(20.0 * math.log(max(lmax, 2) / max(lmin, 1)) + 8)))
    nodes = np.unique(np.round(np.geomspace(max(lmin, 1), lmax, n_pts)).astype(int)).tolist()
    nodes = sorted(set([lmin] + nodes + [lmax]))
    return tuple(nodes)


def _is_traced(x) -> bool:
    return isinstance(x, jax.core.Tracer)


def _extract_shell_nodes(
    windows: Sequence, n_sub: int = 12
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sample each shell window on `2 * n_sub + 1` nodes split at `zeff` for exact piecewise-linear Mellin transforms.

    Returns `(z_nodes, w_nodes, z_eff, dz_half)` with `z_nodes, w_nodes` of shape `(S, 2 * n_sub + 1)`.
    """
    any_traced = any(_is_traced(sh.za) or _is_traced(sh.wa) or _is_traced(sh.zeff) for sh in windows)
    t_lo = np.linspace(0.0, 1.0, n_sub, endpoint=False)
    t_hi = np.linspace(0.0, 1.0, n_sub + 1)

    if not any_traced:
        z_lists, w_lists, z_effs, dz_halfs = [], [], [], []
        for sh in windows:
            za = np.asarray(sh.za, dtype=np.float64)
            wa = np.asarray(sh.wa, dtype=np.float64)
            wa_norm = wa / np.trapezoid(wa, za)
            zeff = float(sh.zeff)
            z_effs.append(zeff)
            dz_halfs.append(0.5 * (za[-1] - za[0]))
            z_mid = float(np.clip(zeff, za[0], za[-1]))
            z_seg = np.concatenate(
                [za[0] + (z_mid - za[0]) * t_lo, z_mid + (za[-1] - z_mid) * t_hi]
            )
            w_seg = np.interp(z_seg, za, wa_norm, left=0.0, right=0.0)
            z_lists.append(z_seg)
            w_lists.append(w_seg)
        return (
            jnp.asarray(np.stack(z_lists, axis=0)),
            jnp.asarray(np.stack(w_lists, axis=0)),
            jnp.asarray(np.array(z_effs, dtype=np.float64)),
            jnp.asarray(np.array(dz_halfs, dtype=np.float64)),
        )

    t_lo_j = jnp.asarray(t_lo, dtype=jnp.float64)
    t_hi_j = jnp.asarray(t_hi, dtype=jnp.float64)
    z_lists, w_lists, z_effs, dz_halfs = [], [], [], []
    for sh in windows:
        za = jnp.asarray(sh.za, dtype=jnp.float64)
        wa = jnp.asarray(sh.wa, dtype=jnp.float64)
        wa_norm = wa / jnp.trapezoid(wa, za)
        zeff = jnp.asarray(sh.zeff, dtype=jnp.float64)
        z_effs.append(zeff)
        dz_halfs.append(0.5 * (za[-1] - za[0]))
        z_mid = jnp.clip(zeff, za[0], za[-1])
        z_seg = jnp.concatenate(
            [za[0] + (z_mid - za[0]) * t_lo_j, z_mid + (za[-1] - z_mid) * t_hi_j]
        )
        w_seg = jnp.interp(z_seg, za, wa_norm, left=0.0, right=0.0)
        z_lists.append(z_seg)
        w_lists.append(w_seg)
    return (
        jnp.stack(z_lists, axis=0),
        jnp.stack(w_lists, axis=0),
        jnp.stack(z_effs, axis=0),
        jnp.stack(dz_halfs, axis=0),
    )


def _mellin_pwl_batch(
    chi_nodes: jax.Array,
    f_nodes: jax.Array,
    k_min: float,
    eta: jax.Array,
    l_log: float,
) -> jax.Array:
    """Exact analytic Mellin transform of piecewise-linear `f(chi)` on `(S, M)` nodes.

    Computes `(1 / L) * integral (f(chi) / chi) * (chi * k_min)^(-i * eta) dchi`
    exactly on every segment `[chi_k, chi_{k+1}]` with zero high-frequency oscillation
    aliasing and exact `chi = 0` handling when `f(0) = 0`.
    """
    a = chi_nodes[:, :-1, None]  # (S, M-1, 1)
    b = chi_nodes[:, 1:, None]
    fa = f_nodes[:, :-1, None]
    fb = f_nodes[:, 1:, None]
    dx = b - a
    valid = dx > 0.0
    dx_safe = jnp.where(valid, dx, 1.0)
    beta = jnp.where(valid, (fb - fa) / dx_safe, 0.0)
    alpha = jnp.where(valid, fa - beta * a, 0.0)

    eta_b = eta[None, None, :]  # (1, 1, n_m)
    zero_eta = jnp.abs(eta_b) < 1e-12
    s0 = jax.lax.complex(jnp.zeros_like(eta_b), -eta_b)
    s0_safe = jnp.where(zero_eta, jax.lax.complex(jnp.ones_like(eta_b), jnp.zeros_like(eta_b)), s0)
    s1 = jax.lax.complex(jnp.ones_like(eta_b), -eta_b)

    a_pos = a > 0.0
    b_pos = b > 0.0
    xa_safe = jnp.where(a_pos, a * k_min, 1.0)
    xb_safe = jnp.where(b_pos, b * k_min, 1.0)
    ln_xa = jnp.log(xa_safe)
    ln_xb = jnp.log(xb_safe)

    pa = jnp.where(a_pos, jnp.exp(jax.lax.complex(jnp.zeros_like(ln_xa * eta_b), -ln_xa * eta_b)), 0.0)
    pb = jnp.where(b_pos, jnp.exp(jax.lax.complex(jnp.zeros_like(ln_xb * eta_b), -ln_xb * eta_b)), 0.0)

    log_ba = jnp.where(a_pos & b_pos, jnp.log(jnp.where(b_pos, b, 1.0) / jnp.where(a_pos, a, 1.0)), 0.0)
    term0 = jnp.where(
        a_pos,
        jnp.where(zero_eta, alpha * log_ba, alpha * (pb - pa) / s0_safe),
        0.0,
    )
    term1 = beta * (b * pb - a * pa) / s1
    return jnp.sum(jnp.where(valid, term0 + term1, 0.0), axis=1) / l_log


def _fftlog_nonlimber_cls(
    cosmo: Cosmology,
    z_nodes: jax.Array,
    w_nodes: jax.Array,
    z_eff: jax.Array,
    dz_half: jax.Array,
    pk_fn: Callable[[Cosmology, jax.Array, jax.Array], jax.Array],
    ell_nodes: tuple[int, ...],
    *,
    k_min: float = 2e-5,
    l_log: float = 14.5,
    n_k: int = 4096,
    two_term: bool = True,
) -> jax.Array:
    """Compute exact-Mellin FFTLog non-Limber `C_ell^{ij}` on `ell_nodes`, shape `(S, S, n_nodes)`."""
    dtype = z_nodes.dtype
    M_ell_np, eta_np, ell_np = _fftlog_mellin_kernel(ell_nodes, n_k, l_log)
    cdtype = jnp.complex128 if dtype == jnp.float64 else jnp.complex64
    M_ell = jnp.asarray(M_ell_np, dtype=cdtype)  # (n_ell, n_m)
    eta = jnp.asarray(eta_np, dtype=dtype)  # (n_m,)
    ell_arr = jnp.asarray(ell_np, dtype=dtype)

    delta = l_log / n_k
    k = jnp.asarray(k_min, dtype=dtype) * jnp.exp(jnp.arange(n_k, dtype=dtype) * delta)

    chi_nodes = comoving_distance(cosmo, z_nodes)  # (S, M)
    h_over_c = hubble_e(cosmo, z_nodes) * (100.0 * jnp.asarray(cosmo.h, dtype=dtype) / C_KMS)
    d_nodes = linear_growth(cosmo, z_nodes, normalized=True)  # (S, M)
    d_eff = linear_growth(cosmo, z_eff, normalized=True)  # (S,)
    d_ratio = d_nodes / d_eff[:, None]

    # f_s(chi) = W_s(z) * (D(z) / D(z_eff)) * (dz / dchi) so f_s(chi) dchi = W_s(z) (D/D_eff) dz
    f0 = w_nodes * d_ratio * h_over_c  # (S, M)
    c0 = _mellin_pwl_batch(chi_nodes, f0, k_min, eta, l_log)  # (S, n_m)

    # Physical spherical-Bessel cutoff: j_ell(k * chi) < 1e-10 for k * chi_max < ell - 8*ell^(1/3) - 12
    chi_max_sg = jax.lax.stop_gradient(chi_nodes[:, -1])  # (S,)
    k_cut = jnp.maximum(0.0, (ell_arr[None, :] - 8.0 * (ell_arr[None, :] ** (1.0 / 3.0)) - 12.0) / chi_max_sg[:, None])
    bessel_mask = k[None, None, :] >= k_cut[:, :, None]  # (S, n_ell, n_k)

    def _coeffs_to_j(c_arr):
        prod = jnp.conj(c_arr[:, None, :] * M_ell[None, :, :])  # (S, n_ell, n_m)
        j_raw = (n_k / k[None, None, :]) * jnp.fft.irfft(prod, n=n_k, axis=-1)
        return jnp.where(bessel_mask, j_raw, 0.0)

    J0 = _coeffs_to_j(c0)  # (S, n_ell, n_k)
    pk_eff = jnp.maximum(pk_fn(cosmo, k, z_eff), 0.0)  # (S, n_k)
    I_lk = jnp.sqrt(pk_eff)[:, None, :] * J0

    if two_term:
        u_nodes = (z_nodes - z_eff[:, None]) / jnp.maximum(dz_half[:, None], 1e-8)
        f1 = f0 * u_nodes
        c1 = _mellin_pwl_batch(chi_nodes, f1, k_min, eta, l_log)
        J1 = _coeffs_to_j(c1)

        eps_z = jnp.minimum(0.5 * dz_half, 0.5 * z_eff)
        z_lo = jnp.maximum(z_eff - eps_z, 1e-4)
        z_hi = z_eff + eps_z
        d_lo = linear_growth(cosmo, z_lo, normalized=True)
        d_hi = linear_growth(cosmo, z_hi, normalized=True)
        sp_lo = jnp.sqrt(jnp.maximum(pk_fn(cosmo, k, z_lo), 0.0)) * (d_eff / d_lo)[:, None]
        sp_hi = jnp.sqrt(jnp.maximum(pk_fn(cosmo, k, z_hi), 0.0)) * (d_eff / d_hi)[:, None]
        slope = (sp_hi - sp_lo) / ((z_hi - z_lo) / jnp.maximum(dz_half, 1e-8))[:, None]
        I_lk = I_lk + slope[:, None, :] * J1

    w_k = (2.0 / math.pi) * delta * (k**3)
    # Explicit batched DGEMM: (L, S, K) @ (L, K, S) -> (L, S, S) -> (S, S, L)
    I_lsk = jnp.moveaxis(I_lk, 1, 0)
    cl_lij = jnp.matmul(I_lsk * w_k[None, None, :], jnp.swapaxes(I_lsk, -1, -2))
    return jnp.moveaxis(cl_lij, 0, -1)


def _apply_bias_to_weights(
    w_q: jax.Array,
    z_q: jax.Array,
    bias: float | jax.Array | Callable[[jax.Array], jax.Array] | None,
) -> jax.Array:
    """Multiply per-shell window values `(S, M)` by linear bias."""
    if bias is None:
        return w_q
    if callable(bias):
        return w_q * jnp.asarray(bias(z_q), dtype=w_q.dtype)
    b_arr = jnp.asarray(bias, dtype=w_q.dtype)
    if b_arr.ndim == 0:
        return w_q * b_arr
    if b_arr.ndim == 1:
        return w_q * b_arr[:, None]
    return w_q * b_arr


def _limber_shell_cls_nodes(
    cosmo: Cosmology,
    windows: Sequence,
    ell_nodes: tuple[int, ...],
    pk_fn: Callable[[Cosmology, jax.Array, jax.Array], jax.Array],
    *,
    bias: float | jax.Array | Callable[[jax.Array], jax.Array] | None = None,
    n_quad_seg: int = 12,
) -> jax.Array:
    """Extended Limber `C_ell^{ij}` on `ell_nodes` using vectorized Gauss-Legendre overlap."""
    n_shells = len(windows)
    ells = jnp.asarray(ell_nodes, dtype=jnp.float64)
    n_ell = len(ell_nodes)
    gl_x, gl_w = _leggauss_cached(n_quad_seg)

    any_traced = any(_is_traced(sh.za) or _is_traced(sh.wa) or _is_traced(sh.zeff) for sh in windows)

    idx_i_list: list[int] = []
    idx_j_list: list[int] = []
    pair_zq_list = []
    pair_wq_list = []
    max_q = 0

    if not any_traced:
        za_np = [np.asarray(sh.za, dtype=np.float64) for sh in windows]
        wa_np = [
            np.asarray(sh.wa, dtype=np.float64) / np.trapezoid(np.asarray(sh.wa, dtype=np.float64), za)
            for sh, za in zip(windows, za_np, strict=True)
        ]
        zeff_np = [float(sh.zeff) for sh in windows]
        for i in range(n_shells):
            for j in range(i, n_shells):
                z_lo = max(za_np[i][0], za_np[j][0])
                z_hi = min(za_np[i][-1], za_np[j][-1])
                if z_hi <= z_lo:
                    continue
                kinks = [z_lo, z_hi]
                for zk in (zeff_np[i], zeff_np[j]):
                    if z_lo < zk < z_hi:
                        kinks.append(zk)
                knots = np.unique(kinks)
                a = knots[:-1, None]
                b = knots[1:, None]
                dz = np.maximum(b - a, 0.0)
                zq = (0.5 * dz * gl_x[None, :] + 0.5 * (a + b)).reshape(-1)
                wi = np.interp(zq, za_np[i], wa_np[i], left=0.0, right=0.0)
                wj = np.interp(zq, za_np[j], wa_np[j], left=0.0, right=0.0)
                wq = (0.5 * dz * gl_w[None, :]).reshape(-1) * wi * wj
                idx_i_list.append(i)
                idx_j_list.append(j)
                pair_zq_list.append(zq)
                pair_wq_list.append(wq)
                max_q = max(max_q, len(zq))
    else:
        gl_x_j = jnp.asarray(gl_x, dtype=jnp.float64)
        gl_w_j = jnp.asarray(gl_w, dtype=jnp.float64)
        za_list = [jnp.asarray(sh.za, dtype=jnp.float64) for sh in windows]
        wa_list = [
            jnp.asarray(sh.wa, dtype=jnp.float64) / jnp.trapezoid(jnp.asarray(sh.wa, dtype=jnp.float64), za)
            for sh, za in zip(windows, za_list, strict=True)
        ]
        zeff_list = [jnp.asarray(sh.zeff, dtype=jnp.float64) for sh in windows]
        for i in range(n_shells):
            for j in range(i, n_shells):
                z_lo = jnp.maximum(za_list[i][0], za_list[j][0])
                z_hi = jnp.minimum(za_list[i][-1], za_list[j][-1])
                knots = jnp.sort(jnp.clip(jnp.stack([z_lo, zeff_list[i], zeff_list[j], z_hi]), z_lo, z_hi))
                a = knots[:-1, None]
                b = knots[1:, None]
                dz = jnp.maximum(b - a, 0.0)
                zq = (0.5 * dz * gl_x_j[None, :] + 0.5 * (a + b)).reshape(-1)
                wi = jnp.interp(zq, za_list[i], wa_list[i], left=0.0, right=0.0)
                wj = jnp.interp(zq, za_list[j], wa_list[j], left=0.0, right=0.0)
                wq = (0.5 * dz * gl_w_j[None, :]).reshape(-1) * wi * wj
                idx_i_list.append(i)
                idx_j_list.append(j)
                pair_zq_list.append(zq)
                pair_wq_list.append(wq)
                max_q = max(max_q, zq.shape[0])

    cl = jnp.zeros((n_shells, n_shells, n_ell), dtype=jnp.float64)
    if not idx_i_list:
        return cl

    # Pad all pairs to uniform (P, max_q) so P(k, z) and reduction are fully vectorized
    n_pairs = len(idx_i_list)
    if not any_traced:
        zq_pad = np.empty((n_pairs, max_q), dtype=np.float64)
        wq_pad = np.zeros((n_pairs, max_q), dtype=np.float64)
        for p, (zq, wq) in enumerate(zip(pair_zq_list, pair_wq_list, strict=True)):
            q_len = len(zq)
            zq_pad[p, :q_len] = zq
            zq_pad[p, q_len:] = zq[-1]
            wq_pad[p, :q_len] = wq
        zq_mat = jnp.asarray(zq_pad)
        wq_mat = jnp.asarray(wq_pad)
    else:
        zq_rows, wq_rows = [], []
        for zq, wq in zip(pair_zq_list, pair_wq_list, strict=True):
            pad = max_q - zq.shape[0]
            if pad > 0:
                zq = jnp.concatenate([zq, jnp.full((pad,), zq[-1], dtype=zq.dtype)])
                wq = jnp.concatenate([wq, jnp.zeros((pad,), dtype=wq.dtype)])
            zq_rows.append(zq)
            wq_rows.append(wq)
        zq_mat = jnp.stack(zq_rows, axis=0)
        wq_mat = jnp.stack(wq_rows, axis=0)

    idx_i = jnp.asarray(idx_i_list, dtype=jnp.int32)
    idx_j = jnp.asarray(idx_j_list, dtype=jnp.int32)

    if bias is not None:
        if callable(bias):
            bz = jnp.asarray(bias(zq_mat), dtype=wq_mat.dtype)
            wq_mat = wq_mat * (bz * bz)
        else:
            b_arr = jnp.asarray(bias, dtype=wq_mat.dtype)
            if b_arr.ndim == 0:
                wq_mat = wq_mat * (b_arr * b_arr)
            else:
                wq_mat = wq_mat * (b_arr[idx_i] * b_arr[idx_j])[:, None]

    # Single batched P(k, z) call over (P * max_q, n_ell)
    zq_flat = zq_mat.reshape(-1)
    chi_flat = comoving_distance(cosmo, zq_flat)
    h_over_c_flat = hubble_e(cosmo, zq_flat) * (
        100.0 * jnp.asarray(cosmo.h, dtype=jnp.float64) / C_KMS
    )
    k_mat = (ells[None, :] + 0.5) / chi_flat[:, None]
    pk_flat = pk_fn(cosmo, k_mat, zq_flat)  # (P * max_q, n_ell)
    geom_flat = h_over_c_flat / (chi_flat**2)

    pk_3d = pk_flat.reshape((n_pairs, max_q, n_ell))
    w_eff = wq_mat * geom_flat.reshape((n_pairs, max_q))
    vals = jnp.sum(w_eff[:, :, None] * pk_3d, axis=1)  # (P, n_ell)

    cl = cl.at[idx_i, idx_j].set(vals)
    cl = cl.at[idx_j, idx_i].set(vals)
    return cl


# @sc [decision:theory_and_spectra.shell_projection_method]
def shell_cls_from_pk(
    cosmo: Cosmology,
    windows: Sequence,
    lmax: int,
    pk_fn: Callable[[Cosmology, jax.Array, jax.Array], jax.Array],
    *,
    bias: float | jax.Array | Callable[[jax.Array], jax.Array] | None = None,
    method: str = "hybrid",
    ell_limber: int = 400,
    n_k: int = 4096,
    l_log: float = 14.5,
    k_min: float = 2e-5,
    n_quad_seg: int = 12,
    two_term: bool = True,
) -> jax.Array:
    """Compute `(S, S, lmax + 1)` angular power spectra from a callable `pk_fn(cosmo, k, z)`.

    Parameters
    ----------
    cosmo
        Cosmological parameters (JAX pytree).
    windows
        Sequence of `RadialWindow` (or `glass.RadialWindow`) objects.
    lmax
        Maximum multipole (output has length `lmax + 1` with monopole `cl[..., 0] = 0`).
    pk_fn
        Function `(cosmo, k, z) -> P(k, z)` in Mpc^3 for `k` in Mpc^-1.
        Must accept 1D `k (nk,)` + 1D `z (nz,)` returning `(nz, nk)`, and
        2D `k (nz, nk)` + 1D `z (nz,)` returning `(nz, nk)`.
    bias
        Linear galaxy bias: `None` (matter), scalar, length-`S` array, or callable `b(z)`.
    method
        `"hybrid"` (exact-Mellin FFTLog non-Limber for `ell <= ell_limber` + Extended Limber
        above), `"nonlimber"` (FFTLog for all `ell <= lmax`), or `"limber"` (Extended Limber only).
    ell_limber
        Switch multipole from non-Limber to Extended Limber in `"hybrid"` mode.
    n_k, l_log, k_min
        FFTLog logarithmic wavenumber grid parameters.
    n_quad_seg
        Gauss-Legendre quadrature order per piecewise-linear window segment.
    two_term
        Include linear-in-z slope term for `sqrt(P_nl(k, z))` inside each shell for non-Limber.
    """
    if method not in ("hybrid", "nonlimber", "limber"):
        raise ValueError(f"Unknown method={method!r}; expected 'hybrid', 'nonlimber', or 'limber'.")

    n_shells = len(windows)
    cl_full = jnp.zeros((n_shells, n_shells, lmax + 1), dtype=jnp.float64)
    if lmax < 1:
        return cl_full

    if method == "limber":
        ell_nodes = _build_limber_ell_nodes(1, lmax)
        cl_nodes = _limber_shell_cls_nodes(
            cosmo, windows, ell_nodes, pk_fn, bias=bias, n_quad_seg=n_quad_seg
        )
        m_interp = jnp.asarray(_log_ell_spline_matrix(ell_nodes, 1, lmax), dtype=jnp.float64)
        cl_1_lmax = jnp.einsum("ijk,lk->ijl", cl_nodes, m_interp)
        return cl_full.at[:, :, 1:].set(cl_1_lmax)

    l_switch = lmax if method == "nonlimber" else min(int(ell_limber), lmax)

    # Non-Limber block: ell = 1 .. l_switch
    z_nodes, w_nodes, z_eff, dz_half = _extract_shell_nodes(windows, n_sub=n_quad_seg)
    w_nodes = _apply_bias_to_weights(w_nodes, z_nodes, bias)
    ell_nodes_nl = _build_nonlimber_ell_nodes(l_switch)
    cl_nl_nodes = _fftlog_nonlimber_cls(
        cosmo,
        z_nodes,
        w_nodes,
        z_eff,
        dz_half,
        pk_fn,
        ell_nodes_nl,
        k_min=k_min,
        l_log=l_log,
        n_k=n_k,
        two_term=two_term,
    )
    m_nl = jnp.asarray(_log_ell_spline_matrix(ell_nodes_nl, 1, l_switch), dtype=jnp.float64)
    cl_nl = jnp.einsum("ijk,lk->ijl", cl_nl_nodes, m_nl)
    cl_full = cl_full.at[:, :, 1 : l_switch + 1].set(cl_nl)

    # Extended Limber block: ell = l_switch + 1 .. lmax
    if l_switch < lmax:
        ell_nodes_lim = _build_limber_ell_nodes(l_switch, lmax)
        cl_lim_nodes = _limber_shell_cls_nodes(
            cosmo, windows, ell_nodes_lim, pk_fn, bias=bias, n_quad_seg=n_quad_seg
        )
        m_lim = jnp.asarray(
            _log_ell_spline_matrix(ell_nodes_lim, l_switch + 1, lmax), dtype=jnp.float64
        )
        cl_lim = jnp.einsum("ijk,lk->ijl", cl_lim_nodes, m_lim)
        cl_full = cl_full.at[:, :, l_switch + 1 :].set(cl_lim)

    return cl_full


# @sc [decision:theory_and_spectra.matter_power_source]
def shell_cls(
    cosmo: Cosmology,
    windows: Sequence,
    lmax: int,
    *,
    bias: float | jax.Array | Callable[[jax.Array], jax.Array] | None = None,
    nonlinear: bool = True,
    matter_type: str = "total",
    method: str = "hybrid",
    ell_limber: int = 400,
    pk_correction: PowerSpectrumCorrection | None = None,
    n_k: int = 4096,
    l_log: float = 14.5,
    k_min: float = 2e-5,
    n_quad_seg: int = 12,
    two_term: bool = True,
) -> jax.Array:
    """Differentiable auto and cross angular power spectra `(S, S, lmax + 1)` of matter/galaxy shells.

    Pure JAX function differentiable with respect to `cosmo` (`omega_m`, `omega_b`,
    `h`, `n_s`, `sigma_8` or `A_s`, `w0`, `m_nu`) and `bias`.

    `matter_type` defaults to `"total"` (CDM + baryons + neutrinos), the Poisson source
    needed for gravitational lensing / convergence shells. Pass `matter_type="cb"` for
    CDM + baryon shells matching galaxy clustering and CAMB's `counts_density`.
    """
    _validate_matter_type(matter_type)

    def pk_fn(c: Cosmology, k: jax.Array, z: jax.Array) -> jax.Array:
        pk = (nonlinear_matter_power if nonlinear else linear_matter_power)(c, k, z, matter_type=matter_type)
        if pk_correction is not None:
            pk = pk * pk_correction.eval_ratio(k, z)
        return pk

    return shell_cls_from_pk(
        cosmo,
        windows,
        lmax,
        pk_fn,
        bias=bias,
        method=method,
        ell_limber=ell_limber,
        n_k=n_k,
        l_log=l_log,
        k_min=k_min,
        n_quad_seg=n_quad_seg,
        two_term=two_term,
    )
