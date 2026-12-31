"""Particle lightcones: matter shells from Lagrangian perturbation theory and particle-mesh gravity.

Evolves Gaussian initial conditions in a periodic box with second-order Lagrangian
perturbation theory (2LPT) and, optionally, a particle-mesh (PM) N-body integrator
(the kick-drift-kick scheme of FastPM, whose step factors reproduce linear growth
exactly for any number of steps), and paints the particles crossing the observer's
past lightcone onto full-sky HEALPix shells.

The observer sits at the origin of a box of side `L` that is tiled periodically, so a
modest box fills a lightcone many times deeper than `L / 2`. Each particle image is
placed on the lightcone at its own crossing time, by moving it along its trajectory
until its distance equals the comoving radius of the lightcone at that time. Shell `s`
is the surface-density contrast `Sigma / mean(Sigma) - 1` of the matter between
comoving distances `chi_edges[s]` and `chi_edges[s + 1]`, the definition N-body
lightcone products use; `shell_windows` returns the same shells as redshift windows,
so `theory.shell_cls` and `lognormal` model them on the same footing, and the maps
feed `lensing`, `galaxies.clustering` and `condition` unchanged.

With hard edges the maps jump when a particle crosses from one shell to the next, and no
gradient sees the jump. To sample or climb a likelihood built on the shells, pass `ramp`:
across that distance a particle passes gradually from one shell to the other, and the maps
are continuous in the particle's position (`ramp_centres`).

Particles can also carry weights built from the linear field at their Lagrangian
position `q` (`lagrangian_fields`): the operators of hybrid Lagrangian bias and of
Lagrangian intrinsic alignments, scaled by the linear growth at each particle's own
lightcone crossing. With `operators`, `lpt_shells` and `pm_shells` paint one basis shell
per scalar operator and a spin-2 pair per tensor operator, projected on the sky at the
crossing; any bias or alignment model is then a linear combination of the basis
(`galaxies.clustering.hybrid_bias`, `alignments.lagrangian_intrinsic_shear_alm`).

Every function is a pure JAX function of its inputs: white-noise `latents`, a linear
power spectrum and a `theory.Cosmology`. Gradients flow to all of them; the comoving
shell edges, box geometry and resolution are static. Reverse mode costs memory
independent of the number of steps: painting has a hand-written adjoint, and the
particle-mesh adjoint reconstructs earlier states by integrating backwards in time.
"""

from __future__ import annotations

import math
from functools import lru_cache, partial
from typing import Callable, NamedTuple, Sequence

import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np

from ..cosmology.theory import _MNU_TO_OMEGAH2, C_KMS, Cosmology, RadialWindow

__all__ = [
    "Background",
    "background",
    "supereasy_factor",
    "cb_to_total_matter_mesh",
    "linear_field",
    "anisotropic_linear_field",
    "constrained_linear_field",
    "lpt",
    "pm_particles",
    "ramp_centres",
    "shell_windows",
    "lagrangian_fields",
    "SCALAR_OPERATORS",
    "SPIN2_OPERATORS",
    "lpt_shells",
    "pm_shells",
    "Pgd",
    "pgd_displacement",
    "emulator_displacement",
    "emulator_shells",
    "healpix_interp_weights",
]

# Physical constants for the SuperEasy free-streaming scale (Pierobon et al. 2024).
_KB_EV_PER_K = 8.617333262e-5
_ZETA3 = 1.2020569031595942
_TNU_OVER_TCMB = (4.0 / 11.0) ** (1.0 / 3.0)
_SQRT_LN2_OVER_ZETA3 = math.sqrt(math.log(2.0) / _ZETA3)


class Background(NamedTuple):
    """Expansion history and growth tabulated on a uniform grid in `ln a`.

    Attributes
    ----------
    ln_a
        `(n,)` uniform grid of `ln a` from `ln(a_min)` to `0`.
    e
        `E(a) = H(a) / H_0`.
    chi
        Comoving distance to the observer at the origin, in Mpc.
    d1, f1
        Linear growth `D_1(a)` normalised to `D_1(1) = 1`, and `dD_1 / dln a`.
    d2, f2
        Second-order growth `D_2(a)` (`-3/7 D_1^2` in matter domination) and `dD_2 / dln a`.
    ln_a_of_chi
        `ln a` on a uniform grid of comoving distance from `0` to `chi[0]`.
    """

    ln_a: jax.Array
    e: jax.Array
    chi: jax.Array
    d1: jax.Array
    f1: jax.Array
    d2: jax.Array
    f2: jax.Array
    ln_a_of_chi: jax.Array
    nu: tuple[jax.Array, jax.Array, jax.Array] | None = None

    def at(self, field: jax.Array, a: jax.Array) -> jax.Array:
        """Interpolate one tabulated `field` at scale factors `a` (linear in `ln a`)."""
        return _uniform_interp(jnp.log(a), self.ln_a[0], self.ln_a[-1], field)

    def a_of_chi(self, chi: jax.Array) -> jax.Array:
        """Scale factor at which the past lightcone has comoving radius `chi` (Mpc)."""
        return jnp.exp(_uniform_interp(chi, 0.0, self.chi[0], self.ln_a_of_chi))

    def gp(self, a: jax.Array) -> jax.Array:
        """Momentum growth `a^2 E(a) dD_1/dln a`: linear-theory momentum per unit displacement."""
        return a * a * self.at(self.e, a) * self.at(self.f1, a)


def _supereasy_params(
    cosmo: Cosmology,
    num_massive_neutrinos: int = 1,
    mass_fractions: Sequence[float] | None = None,
    dtype=None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`(f_nu, k_fs0, weights)` for the SuperEasy linear-response kernel (`k_fs0` in Mpc^-1)."""
    if dtype is None:
        dtype = jnp.result_type(float)
    m_nu = jnp.asarray(cosmo.m_nu, dtype=dtype)
    om = jnp.asarray(cosmo.omega_m, dtype=dtype)
    h = jnp.asarray(cosmo.h, dtype=dtype)
    t_nu0 = jnp.asarray(_TNU_OVER_TCMB * float(cosmo.T_cmb), dtype=dtype)
    f_nu = (m_nu / jnp.asarray(_MNU_TO_OMEGAH2, dtype=dtype)) / (om * h * h)
    if mass_fractions is None:
        n_sp = int(num_massive_neutrinos)
        weights = jnp.full((n_sp,), 1.0 / n_sp, dtype=dtype)
    else:
        w = jnp.asarray(mass_fractions, dtype=dtype)
        weights = w / jnp.sum(w)
    m_i = m_nu * weights
    h0_over_c = jnp.asarray(100.0 / C_KMS, dtype=dtype) * h
    k_fs0 = (
        jnp.asarray(_SQRT_LN2_OVER_ZETA3, dtype=dtype)
        * (m_i / (jnp.asarray(_KB_EV_PER_K, dtype=dtype) * t_nu0))
        * h0_over_c
        * jnp.sqrt(om)
    )
    return f_nu, k_fs0, weights


def _supereasy_from_k2(
    k2: jax.Array,
    a: jax.Array,
    nu: tuple[jax.Array, jax.Array, jax.Array],
) -> jax.Array:
    """Evaluate `S(k, a) = (1 - f_nu) / (1 - f_nu * sum_i w_i k_fs_i^2 / (k + k_fs_i)^2)`."""
    dtype = k2.dtype
    f_nu = nu[0].astype(dtype)
    k_fs0 = nu[1].astype(dtype)
    weights = nu[2].astype(dtype)
    k_pos = k2 > 0
    k = jnp.where(k_pos, jnp.sqrt(jnp.where(k_pos, k2, jnp.ones_like(k2))), jnp.zeros_like(k2))
    k_fs = k_fs0 * jnp.sqrt(jnp.asarray(a, dtype=dtype))
    # Broadcast species axis at the end.
    denom = k[..., None] + k_fs
    denom_pos = denom > 0
    ratio = jnp.where(denom_pos, k_fs / jnp.where(denom_pos, denom, jnp.ones_like(denom)), jnp.zeros_like(denom))
    resp = jnp.sum(weights * ratio * ratio, axis=-1)
    factor = (1.0 - f_nu) / (1.0 - f_nu * resp)
    return jnp.where(k_pos, factor, jnp.ones_like(factor))


# @sc [decision:lightcone_engine.nbody_neutrino_response]
def supereasy_factor(
    k: jax.Array,
    a: float | jax.Array,
    cosmo: Cosmology,
    *,
    num_massive_neutrinos: int = 1,
    mass_fractions: Sequence[float] | None = None,
) -> jax.Array:
    """SuperEasy linear-response ratio `delta_m(k, a) / delta_cb(k, a)` for massive neutrinos.

    Implements Chen, Upadhye & Wong (2021, arXiv:2011.12504) and Pierobon et al. (2024,
    arXiv:2410.05816): `S(k, a) = (1 - f_nu) / (1 - f_nu sum_i w_i k_{FS,i}^2 / (k + k_{FS,i})^2)`
    with `k_{FS,i}(a) = sqrt(ln 2 / zeta(3)) (m_{nu,i} / (k_B T_{nu,0})) (H_0 / c) sqrt(a Omega_m)`.
    Returns `1` when `cosmo.m_nu == 0` or `k == 0`, and approaches `1 - f_nu` for `k >> k_FS`.
    Differentiable with respect to `k`, `a`, `cosmo.m_nu`, `cosmo.omega_m`, and `cosmo.h`.

    Parameters
    ----------
    k
        Comoving wavenumber in Mpc^-1, any shape.
    a
        Scale factor `1 / (1 + z)`, scalar or broadcastable to `k`.
    cosmo
        Cosmology; uses `m_nu` (sum of neutrino masses in eV), `omega_m`, `h`, and `T_cmb`.
    num_massive_neutrinos
        Number of degenerate massive neutrino eigenstates (default `1`, matching `theory`).
    mass_fractions
        Optional unnormalised per-species mass fractions `m_{nu,i} / sum m_nu` (overrides
        `num_massive_neutrinos`).
    """
    k_arr = jnp.asarray(k, dtype=jnp.result_type(k, float))
    nu = _supereasy_params(cosmo, num_massive_neutrinos, mass_fractions, dtype=k_arr.dtype)
    return _supereasy_from_k2(k_arr * k_arr, jnp.asarray(a, dtype=k_arr.dtype), nu)


def cb_to_total_matter_mesh(
    delta_cb: jax.Array,
    box_size: float,
    a: float | jax.Array,
    cosmo: Cosmology,
    *,
    num_massive_neutrinos: int = 1,
    mass_fractions: Sequence[float] | None = None,
) -> jax.Array:
    """Convert a 3D CDM+baryon density contrast mesh `(n, n, n)` to total matter via SuperEasy.

    Multiplies `rfftn(delta_cb)` by `supereasy_factor(k, a, cosmo)` and transforms back.
    Differentiable with respect to `delta_cb`, `a`, and `cosmo`.
    """
    delta_cb = jnp.asarray(delta_cb)
    n = delta_cb.shape[0]
    kx, ky, kz = _wavevectors(n, box_size, delta_cb.dtype)
    k2 = kx**2 + ky**2 + kz**2
    nu = _supereasy_params(cosmo, num_massive_neutrinos, mass_fractions, dtype=delta_cb.dtype)
    s = _supereasy_from_k2(k2, jnp.asarray(a, dtype=delta_cb.dtype), nu)
    return jnp.fft.irfftn(jnp.fft.rfftn(delta_cb) * s, s=delta_cb.shape)


def _resolve_nu(
    cosmo: Cosmology,
    neutrinos: bool,
    num_massive_neutrinos: int,
    mass_fractions: Sequence[float] | None,
    dtype,
) -> tuple[jax.Array, jax.Array, jax.Array] | None:
    if not neutrinos:
        return None
    if not isinstance(cosmo.m_nu, jax.core.Tracer) and float(cosmo.m_nu) == 0.0:
        return None
    return _supereasy_params(cosmo, num_massive_neutrinos, mass_fractions, dtype=dtype)


def background(cosmo: Cosmology, *, n: int = 4096, n_ode: int = 256, a_min: float = 1e-3) -> Background:
    """Expansion history, comoving distance and growth factors of a flat w0CDM cosmology.

    Integrates the first- and second-order growth equations

        D1'' + (2 + dln E/dln a) D1' = 1.5 Omega_m(a) D1
        D2'' + (2 + dln E/dln a) D2' = 1.5 Omega_m(a) (D2 - D1^2)

    (primes are `d/dln a`) together with the comoving distance, by fourth-order
    Runge-Kutta in `ln a` from matter domination (`D1 = a`, `D2 = -3/7 a^2`), and
    tabulates the solution on a finer grid by cubic Hermite interpolation.
    `E(a)^2 = Omega_m a^-3 + (1 - Omega_m) a^(-3 (1 + w0))`: radiation and the
    neutrino mass are neglected, as in the particle dynamics.

    Differentiable with respect to `cosmo.omega_m`, `cosmo.w0` and `cosmo.h`.

    Parameters
    ----------
    cosmo
        Cosmology; `omega_m`, `w0` and `h` are used.
    n
        Number of intervals of the tabulated grid.
    n_ode
        Number of Runge-Kutta steps.
    a_min
        Scale factor at which the integration starts.
    """
    dtype = jnp.result_type(float)
    om = jnp.asarray(cosmo.omega_m, dtype=dtype)
    w0 = jnp.asarray(cosmo.w0, dtype=dtype)
    d_hubble = C_KMS / 100.0 / jnp.asarray(cosmo.h, dtype=dtype)
    ln_a0 = math.log(a_min)
    step = -ln_a0 / n_ode

    def e_and_slope(ln_a):
        a = jnp.exp(ln_a)
        rho_m = om * a**-3.0
        rho_de = (1.0 - om) * a ** (-3.0 * (1.0 + w0))
        e2 = rho_m + rho_de
        return jnp.sqrt(e2), -1.5 * (rho_m + (1.0 + w0) * rho_de) / e2, rho_m / e2

    def rhs(ln_a, y):
        d1, f1, d2, f2, _ = y
        e, dln_e, om_a = e_and_slope(ln_a)
        drag = 2.0 + dln_e
        return jnp.stack(
            [f1, -drag * f1 + 1.5 * om_a * d1, f2, -drag * f2 + 1.5 * om_a * (d2 - d1 * d1), 1.0 / (jnp.exp(ln_a) * e)]
        )

    def rk4(y, i):
        x = ln_a0 + i * step
        k1 = rhs(x, y)
        k2 = rhs(x + 0.5 * step, y + 0.5 * step * k1)
        k3 = rhs(x + 0.5 * step, y + 0.5 * step * k2)
        k4 = rhs(x + step, y + step * k3)
        y = y + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return y, y

    y0 = jnp.asarray([a_min, a_min, -3.0 / 7.0 * a_min**2, -6.0 / 7.0 * a_min**2, 0.0], dtype=dtype)
    _, ys = jax.lax.scan(rk4, y0, jnp.arange(n_ode, dtype=dtype))
    ys = jnp.concatenate([y0[None], ys], axis=0)
    nodes = jnp.linspace(ln_a0, 0.0, n_ode + 1, dtype=dtype)
    slopes = jax.vmap(rhs)(nodes, ys)
    ln_a = jnp.linspace(ln_a0, 0.0, n + 1, dtype=dtype)
    # Cubic Hermite interpolation of the solution between Runge-Kutta nodes.
    t = (ln_a - ln_a0) / step
    i = jnp.clip(jnp.floor(t).astype(jnp.int32), 0, n_ode - 1)
    t = (t - i)[:, None]
    ys = (
        (2 * t**3 - 3 * t**2 + 1) * ys[i]
        + (t**3 - 2 * t**2 + t) * step * slopes[i]
        + (-2 * t**3 + 3 * t**2) * ys[i + 1]
        + (t**3 - t**2) * step * slopes[i + 1]
    )
    chi = d_hubble * (ys[-1, 4] - ys[:, 4])
    norm = ys[-1, 0]
    return Background(
        ln_a=ln_a,
        e=e_and_slope(ln_a)[0],
        chi=chi,
        d1=ys[:, 0] / norm,
        f1=ys[:, 1] / norm,
        d2=ys[:, 2] / norm**2,
        f2=ys[:, 3] / norm**2,
        ln_a_of_chi=jnp.interp(jnp.linspace(0.0, 1.0, 4 * n + 1, dtype=dtype) * chi[0], chi[::-1], ln_a[::-1]),
    )


def linear_field(latents: jax.Array, box_size: float, k: jax.Array, pk: jax.Array) -> jax.Array:
    """Gaussian linear overdensity at `z = 0` from white noise, on the particle lattice.

    `delta_k = FFT(latents) * sqrt(P(k) / V_cell)`, with `P(k)` interpolated linearly
    in `ln k - ln P` and the mean (`k = 0`) mode set to zero. A field drawn this way
    has power spectrum `P(k)` (Mpc^3) in the box.

    Differentiable with respect to `latents` and `pk`.

    Parameters
    ----------
    latents
        `(n, n, n)` independent standard-normal variates.
    box_size
        Comoving box side `L` in Mpc.
    k, pk
        Linear matter power spectrum at `z = 0`: wavenumbers in Mpc^-1 (increasing,
        spanning `2 pi / L` to `sqrt(3) pi n / L`) and `P(k)` in Mpc^3.

    Returns
    -------
    delta
        `(n, n, n)` linear density contrast, in the dtype of `latents`.
    """
    n = latents.shape[0]
    dtype = latents.dtype
    kx, ky, kz = _wavevectors(n, box_size, dtype)
    kk = jnp.sqrt(kx**2 + ky**2 + kz**2)
    log_pk = jnp.interp(jnp.log(jnp.where(kk > 0, kk, 1.0)), jnp.log(jnp.asarray(k)), jnp.log(jnp.asarray(pk)))
    amplitude = jnp.where(kk > 0, jnp.exp(0.5 * log_pk) / math.sqrt((box_size / n) ** 3), 0.0)
    return jnp.fft.irfftn(jnp.fft.rfftn(latents) * amplitude.astype(dtype), s=latents.shape)


def anisotropic_linear_field(
    latents: jax.Array,
    box_size: float,
    k: jax.Array,
    pk: jax.Array,
    alpha: float | jax.Array = 0.0,
    *,
    axis: int = 2,
) -> jax.Array:
    """Linear overdensity with quadrupolar anisotropic power for spin-2 $f_{\\rm NL}$ responses.

    Modulates the initial linear power spectrum on an isotropic FLRW background as
    (Akitsu et al. 2021, arXiv:2007.03670):

    $$P_{\\rm init}(\\mathbf{k}) = \\left[1 + \\alpha\\left(\\hat{k}_{\\rm axis}^2 - \\frac{1}{3}\\right)\\right] P(k),$$

    corresponding to a long-wavelength quadrupolar primordial mode
    $\\alpha_{ij} = 4 f_{\\rm NL}^{s=2} \\psi^L_{ij}$ along `axis` (`0=x, 1=y, 2=z`).
    With `alpha = 0` it reduces identically to `linear_field`. Differentiable with
    respect to `latents`, `pk`, and `alpha` (requires `-1.5 < alpha < 3.0`).
    """
    n = latents.shape[0]
    dtype = latents.dtype
    kvec = _wavevectors(n, box_size, dtype)
    k2 = kvec[0] ** 2 + kvec[1] ** 2 + kvec[2] ** 2
    kk = jnp.sqrt(k2)
    mu2 = jnp.where(k2 > 0, (kvec[axis] ** 2) / jnp.where(k2 > 0, k2, 1.0), 1.0 / 3.0)
    mod = jnp.maximum(1.0 + jnp.asarray(alpha, dtype=dtype) * (mu2 - 1.0 / 3.0), 0.0)
    log_pk = jnp.interp(jnp.log(jnp.where(kk > 0, kk, 1.0)), jnp.log(jnp.asarray(k)), jnp.log(jnp.asarray(pk)))
    amplitude = jnp.where(kk > 0, jnp.sqrt(mod) * jnp.exp(0.5 * log_pk) / math.sqrt((box_size / n) ** 3), 0.0)
    return jnp.fft.irfftn(jnp.fft.rfftn(latents) * amplitude.astype(dtype), s=latents.shape)


def constrained_linear_field(
    delta_obs: ArrayLike,
    box_size: float,
    *,
    mask: ArrayLike | None = None,
    latents: ArrayLike | None = None,
    k: ArrayLike | None = None,
    pk: ArrayLike | None = None,
    k_r: ArrayLike | None = None,
    r_k: ArrayLike | None = None,
    k_min: float | None = None,
    k_max: float | None = None,
) -> jax.Array:
    """Prepare a supplied 3D initial density field for lightcone evolution.

    Accepts an externally reconstructed linear overdensity `delta_obs` at `z = 0`
    (for example a 3D Wiener filter or neural reconstruction of a galaxy survey
    defined inside a 3D survey volume `mask`, possibly missing large scales
    `k < k_min` or attenuated at small scales with correlation `r(k)`).

    - With `latents=None` (deterministic posterior-mean evolution), band-limits
      `delta_obs` to `[k_min, k_max]`, multiplies by `mask` if given, and removes
      the box mean.
    - With `latents`, `k`, and `pk` supplied (constrained realization), draws an
      unconstrained Gaussian field `delta_sim` from `linear_field` and fills
      unobserved volume (`1 - mask`), masked scales outside `[k_min, k_max]`, and
      unresolved variance `1 - r(k)^2` inside `mask`:

          delta = mask * (delta_obs_band + delta_res) + (1 - mask) * delta_sim

      where `delta_res` carries `sqrt(1 - r_eff(k)^2)` times `delta_sim_k` and
      `r_eff(k)` equals `r(k)` inside `[k_min, k_max]` (1 if `r_k` is omitted)
      and 0 outside. On masked large scales (`k < k_min`), `delta_res` equals
      `delta_sim`, keeping large-scale modes continuous across the survey boundary
      while restoring full prior power `P(k)` everywhere.

    Differentiable with respect to `delta_obs`, `mask`, `latents`, `pk`, and `r_k`.

    Parameters
    ----------
    delta_obs
        `(n, n, n)` externally supplied linear density contrast at `z = 0`
        (posterior mean / Wiener estimate).
    box_size
        Comoving box side `L` in Mpc.
    mask
        Optional `(n, n, n)` 3D survey volume mask in `[0, 1]`.
    latents
        Optional `(n, n, n)` standard-normal white noise to fill missing modes and
        unobserved volume; requires `k` and `pk`.
    k, pk
        Linear matter power spectrum at `z = 0` (`Mpc^-1`, `Mpc^3`) when `latents`
        is given.
    k_r, r_k
        Optional 1D reconstruction correlation coefficient `r(k)` in `[0, 1]`
        tabulated at `k_r` (`Mpc^-1`; defaults to `k` if `k_r` is omitted).
    k_min, k_max
        Optional minimum and maximum comoving wavenumbers (`Mpc^-1`) retained from
        `delta_obs`; modes outside `[k_min, k_max]` are treated as unobserved.

    Returns
    -------
    delta
        `(n, n, n)` mean-zero linear density contrast ready for `lpt_shells`,
        `pm_shells`, or `emulator_shells`.
    """
    obs = jnp.asarray(delta_obs)
    n = obs.shape[0]
    dtype = obs.dtype
    kx, ky, kz = _wavevectors(n, box_size, dtype)
    kk = jnp.sqrt(kx**2 + ky**2 + kz**2)

    band = kk > 0
    if k_min is not None:
        band = band & (kk >= jnp.asarray(k_min, dtype=dtype))
    if k_max is not None:
        band = band & (kk <= jnp.asarray(k_max, dtype=dtype))

    obs_f = jnp.fft.irfftn(jnp.fft.rfftn(obs) * band.astype(dtype), s=obs.shape)
    m = None if mask is None else jnp.asarray(mask, dtype=dtype)

    if latents is None:
        out = obs_f if m is None else m * obs_f
        return out - jnp.mean(out)

    if k is None or pk is None:
        raise ValueError("`k` and `pk` are required when `latents` is provided.")

    if r_k is None:
        r_eff = band.astype(dtype)
    else:
        kr_arr = jnp.asarray(k if k_r is None else k_r, dtype=dtype)
        rk_arr = jnp.clip(jnp.asarray(r_k, dtype=dtype), 0.0, 1.0)
        r_interp = jnp.interp(kk, kr_arr, rk_arr)
        r_eff = jnp.where(band, r_interp, 0.0)

    lat = jnp.asarray(latents, dtype=dtype)
    log_pk = jnp.interp(jnp.log(jnp.where(kk > 0, kk, 1.0)), jnp.log(jnp.asarray(k)), jnp.log(jnp.asarray(pk)))
    amp = jnp.where(kk > 0, jnp.exp(0.5 * log_pk) / math.sqrt((box_size / n) ** 3), 0.0).astype(dtype)
    sim_k = jnp.fft.rfftn(lat) * amp
    var_res = jnp.maximum(1.0 - r_eff * r_eff, 0.0)
    amp_res = jnp.where(var_res > 0.0, jnp.sqrt(jnp.where(var_res > 0.0, var_res, 1.0)), 0.0)
    delta_res = jnp.fft.irfftn(sim_k * amp_res, s=obs.shape)

    if m is None:
        out = obs_f + delta_res
    else:
        delta_sim = jnp.fft.irfftn(sim_k, s=obs.shape)
        out = m * (obs_f + delta_res) + (1.0 - m) * delta_sim
    return out - jnp.mean(out)


def lpt(delta: jax.Array, box_size: float) -> tuple[jax.Array, jax.Array]:
    """First- and second-order Lagrangian displacement fields of a linear density field.

    A particle starting at lattice site `q` sits at `x = q + D1(a) psi1 + D2(a) psi2`,
    with `psi1 = -grad(phi1)`, `laplacian(phi1) = delta`, and `psi2 = grad(phi2)`,
    `laplacian(phi2) = sum_{i<j} (phi1_ii phi1_jj - phi1_ij^2)` (the 2LPT source);
    `D2 < 0` (`background`). Derivatives are exact spectral ones.

    Differentiable with respect to `delta`.

    Parameters
    ----------
    delta
        `(n, n, n)` linear density contrast at `z = 0` (`linear_field`).
    box_size
        Comoving box side in Mpc.

    Returns
    -------
    psi1, psi2
        `(n, n, n, 3)` displacements in Mpc per unit `D1` and per unit `D2`.
    """
    n = delta.shape[0]
    kvec = _wavevectors(n, box_size, delta.dtype)
    kd = _deriv_wavevectors(n, box_size, delta.dtype)
    k2 = sum(k**2 for k in kvec)
    inv_k2 = jnp.where(k2 > 0, 1.0 / jnp.where(k2 > 0, k2, 1.0), 0.0)
    phi_k = -jnp.fft.rfftn(delta) * inv_k2

    def real(field_k):
        return jnp.fft.irfftn(field_k, s=delta.shape)

    psi1 = jnp.stack([real(-1j * k * phi_k) for k in kd], axis=-1)
    phi_ii = [real(-kvec[i] ** 2 * phi_k) for i in range(3)]
    source = phi_ii[0] * phi_ii[1] + phi_ii[0] * phi_ii[2] + phi_ii[1] * phi_ii[2]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        source = source - real(-kd[i] * kd[j] * phi_k) ** 2
    phi2_k = -jnp.fft.rfftn(source) * inv_k2
    psi2 = jnp.stack([real(1j * k * phi2_k) for k in kd], axis=-1)
    return psi1, psi2


def pm_particles(
    cosmo: Cosmology,
    delta: ArrayLike,
    *,
    box_size: float,
    a_final: ArrayLike = 1.0,
    a_init: float = 0.1,
    n_steps: int = 10,
    mesh_factor: int = 2,
    neutrinos: bool = True,
    num_massive_neutrinos: int = 1,
    mass_fractions: Sequence[float] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Evolve the particle lattice of a periodic box to scale factor `a_final`.

    2LPT initial conditions at `a_init`, then `n_steps` kick-drift-kick particle-mesh
    steps spaced uniformly in `a`. Each kick and drift uses the FastPM factors, which
    make the step exact for linear growth: with force `F = -grad(laplacian^-1 delta)`
    and momentum `p = a^2 E dx/dln a`, a kick from `a0` to `a1` with the force at
    `a` adds `F (gp(a1) - gp(a0)) / D1(a)`, and a drift with the momentum at `am`
    adds `p (D1(a1) - D1(a0)) / gp(am)`, where `gp = a^2 E dD1/dln a`. The force uses
    cloud-in-cell assignment on a mesh of `mesh_factor n` cells per side, the exact
    inverse Laplacian and a fourth-order finite-difference gradient.

    Differentiable with respect to `delta` and `cosmo`, at memory cost independent of
    `n_steps`.

    Parameters
    ----------
    cosmo
        Cosmology (`background`).
    delta
        `(n, n, n)` linear density contrast at `z = 0` (`linear_field`); one particle per cell.
    box_size
        Comoving box side in Mpc.
    a_final, a_init
        Final and initial scale factors.
    n_steps
        Number of particle-mesh steps; with `0`, the 2LPT positions at `a_final`.
    mesh_factor
        Force-mesh cells per particle along each axis.
    neutrinos
        Apply the SuperEasy linear-response factor (`supereasy_factor`) when `cosmo.m_nu > 0`
        and scale the 1LPT initial momentum by its growing-mode rate ratio (default `True`).
    num_massive_neutrinos
        Number of degenerate massive neutrino species (default `1`).
    mass_fractions
        Optional per-species mass fractions overriding `num_massive_neutrinos`.

    Returns
    -------
    x, p
        `(n^3, 3)` positions in Mpc (not wrapped into the box) and momenta
        `a^2 E dx/dln a` in Mpc, in lattice order.
    """
    n = delta.shape[0]
    bg = background(cosmo)
    nu = _resolve_nu(cosmo, neutrinos, num_massive_neutrinos, mass_fractions, bg.ln_a.dtype)
    if nu is not None:
        bg = bg._replace(nu=nu)
    a_steps = jnp.linspace(a_init if n_steps else a_final, a_final, n_steps + 1)
    psi1, psi2 = lpt(delta, box_size)
    psi1_v = _scale_psi1_for_nu(psi1, box_size, a_steps[0], nu) if nu is not None else psi1
    q = _lattice(n, box_size, delta.dtype).reshape(-1, 3)
    x, p = _lpt_state(bg, q, psi1.reshape(-1, 3), psi2.reshape(-1, 3), a_steps[0], psi1_v.reshape(-1, 3))
    x, p, _ = _evolve(mesh_factor * n, box_size, (None,) * n_steps)(x, p, a_steps, bg, (), ())
    return x, p


def ramp_centres(chi_edges: ArrayLike | Sequence[float], ramp: float) -> np.ndarray:
    """Centres `(S + 1,)` of the ramps across which neighbouring shells share their particles.

    A particle at distance `chi` from the observer counts as `1 - u` in the shell below a
    centre `c` and as `u` in the shell above it, with `u = t^2 (3 - 2 t)` and
    `t = (chi - c) / ramp + 1/2` clipped to `[0, 1]`. The ramps between shells are centred on
    their common edge. The two outer ones lie just inside the lightcone, so it holds nothing
    from beyond its edges, and a lightcone that starts at the observer has no ramp there. The
    centres are also the edges of the cells to lens the shells with (`born_weights`): the
    integral of a kernel over a ramped shell is its integral between the centres, exactly for
    a kernel linear across each ramp.
    """
    centres = np.array(chi_edges, dtype=np.float64)
    if ramp:
        if centres[0] > 0.0:
            centres[0] += 0.5 * ramp
        centres[-1] -= 0.5 * ramp
        if ramp < 0.0 or np.diff(centres).min() < ramp:
            raise ValueError(f"ramp={ramp} must be positive and narrow enough that the ramps of a shell do not overlap")
    return centres


def _rise(chi, centre, ramp: float, xp=jnp):
    """Share `u` of a particle at `chi` that lies in the shell beyond the ramp at `centre`."""
    t = xp.clip((chi - centre) / ramp + 0.5, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def shell_windows(
    cosmo: Cosmology, chi_edges: ArrayLike | Sequence[float], *, ramp: float = 0.0, n_nodes: int = 64
) -> list[RadialWindow]:
    """Redshift windows equivalent to the comoving-distance shells of `lpt_shells` and `pm_shells`.

    A shell between `chi_lo` and `chi_hi` is the volume-weighted mean of the density
    contrast, so its redshift window is `W(z) proportional to chi(z)^2 / E(z)` on
    `[z(chi_lo), z(chi_hi)]`, with `zeff` the redshift of the mid-distance. Pass these to
    `theory.shell_cls` and `lognormal` to model the same shells.

    Parameters
    ----------
    cosmo
        Cosmology (`background`); must be concrete.
    chi_edges
        `(S + 1,)` increasing comoving distances in Mpc.
    ramp
        Width in Mpc of the ramps between shells, as given to `lpt_shells`. The windows then
        overlap, and each is multiplied by the shell's share of the particles.
    n_nodes
        Sampling nodes per window.
    """
    bg = background(cosmo)
    edges = np.asarray(chi_edges, dtype=np.float64)
    chi_grid = np.asarray(bg.chi)[::-1]
    z_grid = np.expm1(-np.asarray(bg.ln_a))[::-1]
    e_grid = np.asarray(bg.e)[::-1]
    centres = ramp_centres(edges, ramp)
    windows = []
    for lo, hi, c_lo, c_hi in zip(edges[:-1], edges[1:], centres[:-1], centres[1:]):
        chi = np.linspace(max(c_lo - 0.5 * ramp, 0.0), c_hi + 0.5 * ramp, n_nodes)
        z = np.interp(chi, chi_grid, z_grid)
        wa = chi**2 / np.interp(chi, chi_grid, e_grid)
        if ramp:
            wa = wa * ((_rise(chi, c_lo, ramp, np) if c_lo > 0.0 else 1.0) - _rise(chi, c_hi, ramp, np))
        zeff = float(np.interp(0.5 * (lo + hi), chi_grid, z_grid))
        windows.append(RadialWindow(za=jnp.asarray(z), wa=jnp.asarray(wa), zeff=zeff))
    return windows


# Basis operators, as functions of the linear field at z = 0 at a particle's lattice site `q`,
# each multiplied by D1(a)^order at the particle's lightcone crossing. Scalars:
#   "1"           1                          (the matter)
#   "delta"       delta_L                    order 1
#   "delta2"      delta_L^2 - <delta_L^2>    order 2
#   "s2"          s^2 - <s^2>                order 2, s^2 = s_ab s_ab
#   "nabla2delta" laplacian delta_L          order 1, Mpc^-2
# Traceless tensors, painted as their spin-2 projection on the sky:
#   "s"           s_ab                       order 1
#   "delta_s"     delta_L s_ab               order 2
#   "s_s"         s_ac s_cb                  order 2 (its trace drops out of the projection)
#   "t"           (2/7) D_ab G_2             order 2, G_2 = s^2 - (2/3) delta_L^2
#   "nabla2s"     laplacian s_ab             order 1, Mpc^-2
# with D_ab(k) = k_a k_b / k^2 - delta_ab / 3 and s_ab = D_ab delta_L. `t` is the
# trace-free second-order displacement gradient, (4/3) TF[d_a Psi^(2)_b], the velocity
# shear of Chen & Kokron (2023) and Kokron, Ivanov & Sullivan (2026).
SCALAR_OPERATORS = ("1", "delta", "delta2", "s2", "nabla2delta")
SPIN2_OPERATORS = ("s", "delta_s", "s_s", "t", "nabla2s")
_ORDER = {"1": 0, "delta": 1, "delta2": 2, "s2": 2, "nabla2delta": 1, "s": 1, "delta_s": 2, "s_s": 2, "t": 2, "nabla2s": 1}
# The `lagrangian_fields` columns each operator reads; a tensor column holds the five
# independent components (xx, yy, xy, xz, yz).
_WIDTH = {"delta": 1, "delta2": 1, "s2": 1, "nabla2delta": 1, "s": 5, "t": 5, "nabla2s": 5}
_READS = {"1": (), "delta": ("delta",), "delta2": ("delta2",), "s2": ("s2",), "nabla2delta": ("nabla2delta",),
          "s": ("s",), "delta_s": ("delta", "s"), "s_s": ("s",), "t": ("t",), "nabla2s": ("nabla2s",)}
_PAIRS = ((0, 0), (1, 1), (0, 1), (0, 2), (1, 2))


def _columns(operators: Sequence[str]) -> dict[str, int]:
    """First `lagrangian_fields` column of each field the operators read, in `_WIDTH` order."""
    for o in operators:
        if o not in _ORDER:
            raise ValueError(f"unknown operator {o!r}; choose from {SCALAR_OPERATORS + SPIN2_OPERATORS}")
    names = [c for c in _WIDTH if any(c in _READS[o] for o in operators)]
    return dict(zip(names, np.cumsum([0] + [_WIDTH[c] for c in names])[:-1].tolist()))


def lagrangian_fields(delta: jax.Array, box_size: float, operators: Sequence[str] = SCALAR_OPERATORS + SPIN2_OPERATORS) -> jax.Array:
    """The linear-field columns every particle carries from its lattice site `q`.

    The columns are those the `operators` read, in this order: `delta_L`,
    `delta_L^2 - <delta_L^2>`, `s^2 - <s^2>`, `laplacian delta_L` (Mpc^-2), then the five
    independent components `(xx, yy, xy, xz, yz)` of each traceless tensor `s_ab`, `t_ab`
    and `laplacian s_ab` (Mpc^-2), with `zz = -xx - yy`. Means are over the box and
    derivatives are exact spectral ones; `D_ab` has no `k = 0` mode. The products
    `delta_L s_ab` and `s_ac s_cb` are formed from these at painting time.

    Differentiable with respect to `delta`.

    Parameters
    ----------
    delta
        `(n, n, n)` linear density contrast at `z = 0` (`linear_field`).
    box_size
        Comoving box side in Mpc.
    operators
        Names from `SCALAR_OPERATORS` and `SPIN2_OPERATORS` (static); all by default.

    Returns
    -------
    fields
        `(n, n, n, C)` in the dtype of `delta`, from none (`"1"` alone) to 19 columns (all).
    """
    cols = _columns(operators)
    n = delta.shape[0]
    kvec = _wavevectors(n, box_size, delta.dtype)
    kd = _deriv_wavevectors(n, box_size, delta.dtype)
    k2 = sum(k**2 for k in kvec)
    inv_k2 = jnp.where(k2 > 0, 1.0 / jnp.where(k2 > 0, k2, 1.0), 0.0)

    def tidal(field_k, factor=1.0):
        """`factor * D_ab field` as the five independent components."""
        return [
            jnp.fft.irfftn(
                factor * jnp.where(k2 > 0, (kvec[a] * kvec[b] if a == b else kd[a] * kd[b]) * inv_k2 - (a == b) / 3.0, 0.0) * field_k,
                s=delta.shape,
            )
            for a, b in _PAIRS
        ]

    def square(t):
        zz = -t[0] - t[1]
        return t[0] ** 2 + t[1] ** 2 + zz**2 + 2.0 * (t[2] ** 2 + t[3] ** 2 + t[4] ** 2)

    delta_k = jnp.fft.rfftn(delta)
    s = tidal(delta_k) if {"s", "s2", "t"} & cols.keys() else None
    out = []
    if "delta" in cols:
        out.append(delta)
    if "delta2" in cols:
        out.append(delta**2 - jnp.mean(delta**2))
    if "s2" in cols:
        out.append(square(s) - jnp.mean(square(s)))
    if "nabla2delta" in cols:
        out.append(jnp.fft.irfftn(-k2 * delta_k, s=delta.shape))
    if "s" in cols:
        out.extend(s)
    if "t" in cols:
        out.extend(tidal(jnp.fft.rfftn(square(s) - (2.0 / 3.0) * delta**2), 2.0 / 7.0))
    if "nabla2s" in cols:
        out.extend(tidal(delta_k, -k2))
    return jnp.stack(out, axis=-1) if out else jnp.zeros(delta.shape + (0,), delta.dtype)


def _n_channels(operators: Sequence[str]) -> int:
    return sum(2 if o in SPIN2_OPERATORS else 1 for o in operators)


# @sc [decision:spin2_convention,label:coupling] nbody-spin2-operator-sign
# Spin-2 Lagrangian operators project as (O_phiphi - O_thetatheta, -2*O_thetaphi) to match HEALPix convention of lensing.kappa_alm_to_shear_alm.
def _operator_channels(operators: Sequence[str], background_of: Callable):
    """`channels(lag, params, r, a) -> (m, K)`: each particle's basis weights at its crossing.

    `lag` holds the `lagrangian_fields(..., operators)` columns of the particles `(m, C)`,
    `r` their crossing positions relative to the observer `(m, 3)` and `a` the scale
    factor there `(m,)`. A tensor `O` projects on the sky basis `(e_theta, e_phi)` at `r`
    as the HEALPix spin-2 pair `(O_phi phi - O_theta theta, -2 O_theta phi)`: the sign and
    normalisation in which the tidal tensor of a shell gives the shear of a convergence
    equal to its density (`lensing.kappa_alm_to_shear_alm`), in the Limber limit.
    """
    cols = _columns(operators)

    def tensor_columns(name, lag):
        xx, yy, xy, xz, yz = (lag[:, cols[name] + i] for i in range(5))
        return (xx, yy, -xx - yy, xy, xz, yz)

    def channels(lag, params, r, a):
        bg = background_of(params)
        d1 = bg.at(bg.d1, a).astype(lag.dtype)
        if any(o in SPIN2_OPERATORS for o in operators):
            rho2 = r[:, 0] ** 2 + r[:, 1] ** 2
            on_axis = rho2 == 0
            rho = jnp.sqrt(jnp.where(on_axis, 1.0, rho2))
            chi = jnp.sqrt(rho2 + r[:, 2] ** 2)
            cos_t, sin_t = r[:, 2] / chi, jnp.where(on_axis, 0.0, rho / chi)
            cos_p = jnp.where(on_axis, 1.0, r[:, 0] / rho)
            sin_p = jnp.where(on_axis, 0.0, r[:, 1] / rho)
            e_t = (cos_t * cos_p, cos_t * sin_p, -sin_t)
            e_p = (-sin_p, cos_p, jnp.zeros_like(cos_p))

        def project(o):
            xx, yy, zz, xy, xz, yz = o

            def quad(u, v):
                return (
                    u[0] * v[0] * xx + u[1] * v[1] * yy + u[2] * v[2] * zz
                    + (u[0] * v[1] + u[1] * v[0]) * xy + (u[0] * v[2] + u[2] * v[0]) * xz + (u[1] * v[2] + u[2] * v[1]) * yz
                )

            return [quad(e_p, e_p) - quad(e_t, e_t), -2.0 * quad(e_t, e_p)]

        def tensor(name):
            if name in ("s", "t", "nabla2s"):
                return tensor_columns(name, lag)
            s = tensor_columns("s", lag)
            if name == "delta_s":
                return tuple(lag[:, cols["delta"]] * c for c in s)
            sxx, syy, szz, sxy, sxz, syz = s
            return (
                sxx * sxx + sxy * sxy + sxz * sxz,
                sxy * sxy + syy * syy + syz * syz,
                sxz * sxz + syz * syz + szz * szz,
                sxx * sxy + sxy * syy + sxz * syz,
                sxx * sxz + sxy * syz + sxz * szz,
                sxy * sxz + syy * syz + syz * szz,
            )

        out = []
        for name in operators:
            growth = d1 ** _ORDER[name]
            if name in SPIN2_OPERATORS:
                out.extend(growth * c for c in project(tensor(name)))
            else:
                out.append(growth * (jnp.ones_like(d1) if name == "1" else lag[:, cols[name]]))
        return jnp.stack(out, axis=-1)

    channels.n = _n_channels(operators)
    return channels


def _basis(counts: jax.Array, operators: Sequence[str], chi_edges: np.ndarray, n_particles: int, box_size: float, ramp: float = 0.0) -> dict:
    """Painted operator sums `(S, npix, K)` per mean particle count per pixel, split by operator."""
    norm = _counts_to_delta(jnp.moveaxis(counts, -1, 0), chi_edges, n_particles, box_size, ramp) + 1.0
    out, i = {}, 0
    for name in operators:
        width = 2 if name in SPIN2_OPERATORS else 1
        out[name] = norm[i] if width == 1 else jnp.moveaxis(norm[i : i + 2], 0, 1)
        i += width
    return out


def lpt_shells(
    cosmo: Cosmology,
    delta: ArrayLike,
    *,
    box_size: float,
    chi_edges: ArrayLike | Sequence[float],
    nside: int,
    ramp: float = 0.0,
    observer: Sequence[float] = (0.0, 0.0, 0.0),
    periodic: bool = True,
    n_blocks: int = 8,
    margin: float = 64.0,
    chunk_particles: int = 2**23,
    operators: Sequence[str] | None = None,
) -> jax.Array | dict[str, jax.Array]:
    """Lightcone matter shells from second-order Lagrangian perturbation theory.

    Each particle image is moved along its 2LPT trajectory `q + D1(a) psi1 + D2(a) psi2`
    to the scale factor at which its distance from the observer equals the lightcone
    radius `chi(a)` (fixed-point iteration), then painted onto the shell containing that
    distance with `healpix_interp_weights`.

    Differentiable with respect to `delta` and `cosmo`.

    Parameters
    ----------
    cosmo
        Cosmology (`background`).
    delta
        `(n, n, n)` linear density contrast at `z = 0` (`linear_field`).
    box_size
        Comoving box side in Mpc; the box is tiled periodically around the observer.
    chi_edges
        `(S + 1,)` increasing comoving shell edges in Mpc (static).
    nside
        HEALPix resolution of the output shells.
    ramp
        Width in Mpc of the ramps across which neighbouring shells share their particles
        (`ramp_centres`; static). With `0`, each particle belongs to one shell, the maps jump
        when it crosses an edge, and gradients miss the jumps.
    observer
        `(x, y, z)` comoving coordinates of the observer in the box in Mpc (default
        `(0, 0, 0)`); pass `(box_size / 2,) * 3` for an observer-centred survey box.
    periodic
        Whether to tile periodic replicas of the box across the lightcone (default
        `True`). Set `False` to paint only the primary `[0, box_size)^3` box around
        `observer` without periodic replication.
    n_blocks
        Lattice blocks per axis, used to skip particles far from each shell (static).
    margin
        Largest particle displacement, in Mpc, assumed when skipping blocks.
    chunk_particles
        Particle images processed together on the device without `operators`; with `K`
        painted channels (one per scalar, two per tensor) the chunk shrinks by
        `6 / (6 + K)`, which keeps the painter's memory near that of the matter alone.
    operators
        Names from `SCALAR_OPERATORS` and `SPIN2_OPERATORS` (static). Each particle then
        carries the linear-field columns those operators read at its lattice site
        (`lagrangian_fields`, 1 to 19 floats), and is painted with each operator times
        `D1(a)^order` at its crossing; the shells are their painted sums. In reverse mode
        each particle's columns are kept, and their cotangents accumulate in one array of
        the same size into which every shell's painting adjoint adds.

    Returns
    -------
    delta_shells
        `(S, 12 nside^2)` HEALPix RING surface-density contrast of each shell; or, with
        `operators`, a dict of basis shells: the painted sum of each operator divided by
        the mean number of particles per pixel of the shell, `(S, npix)` for a scalar
        (`"1"` is `1 + delta`) and `(S, 2, npix)` for the spin-2 projection of a tensor,
        in the HEALPix convention.
    """
    n = delta.shape[0]
    edges = np.asarray(chi_edges, dtype=np.float64)
    chunk = _chunk(n, n_blocks, chunk_particles, 0 if operators is None else _n_channels(operators))
    bg = background(cosmo)
    psi1, psi2 = lpt(delta, box_size)
    side = box_size / n_blocks
    cell = box_size / n

    def crossing(fields, params, block, offset):
        s1, s2 = fields[:2]
        bg = params
        local = _lattice(n // n_blocks, cell * (n // n_blocks), s1.dtype).reshape(-1, 3)
        b = jnp.stack([block // n_blocks**2, (block // n_blocks) % n_blocks, block % n_blocks])
        x0 = local + (b * side).astype(s1.dtype) + offset

        def position(a):
            return x0 + bg.at(bg.d1, a)[:, None].astype(s1.dtype) * s1 + bg.at(bg.d2, a)[:, None].astype(s1.dtype) * s2

        a = bg.a_of_chi(jnp.linalg.norm(x0, axis=-1))
        for _ in range(2):
            a = bg.a_of_chi(jnp.linalg.norm(position(a), axis=-1))
        return position(a), a

    fields = (_to_blocks(psi1, n_blocks), _to_blocks(psi2, n_blocks))
    channels = None
    if operators is not None:
        fields = fields + (_to_blocks(lagrangian_fields(delta, box_size, operators), n_blocks),)
        channels = _operator_channels(operators, lambda params: params)
    tiling = _tiling(
        edges[0], edges[-1], box_size, n_blocks, margin, chunk,
        observer=_parse_observer(observer), periodic=periodic,
    )
    counts = _painter(crossing, tiling, edges, nside, channels, ramp=ramp)(fields, bg)
    if operators is None:
        return _counts_to_delta(counts, edges, n**3, box_size, ramp)
    return _basis(counts, operators, edges, n**3, box_size, ramp)


# @sc [decision:lightcone_engine.matter_field_model,decision:lightcone_engine.nbody_neutrino_response,label:adjoint] pm-kdk-reversible-pgd-decoupled
# Reverse-mode KDK checkpointing relies on exact dynamics reversibility; PGD sub-grid shifts apply only to painted particle positions, never to KDK steps.
def pm_shells(
    cosmo: Cosmology,
    delta: ArrayLike,
    *,
    box_size: float,
    chi_edges: ArrayLike | Sequence[float],
    nside: int,
    ramp: float = 0.0,
    observer: Sequence[float] = (0.0, 0.0, 0.0),
    periodic: bool = True,
    a_init: float = 0.1,
    n_steps_init: int = 4,
    shells_per_step: int = 1,
    mesh_factor: int = 2,
    n_blocks: int = 8,
    margin: float = 64.0,
    chunk_particles: int = 2**23,
    neutrinos: bool = True,
    num_massive_neutrinos: int = 1,
    mass_fractions: Sequence[float] | None = None,
    operators: Sequence[str] | None = None,
    pgd: "Pgd | None" = None,
) -> jax.Array | dict[str, jax.Array]:
    """Lightcone matter shells from a particle-mesh N-body simulation.

    Starts from 2LPT at `a_init` and takes `n_steps_init` kick-drift-kick steps
    (uniform in `a`, as `pm_particles`) to the far edge of the lightcone, then one step
    per `shells_per_step` shells, with step boundaries on shell edges. During each
    lightcone step every particle image moves along that step's drift trajectory to its
    own lightcone crossing and is painted onto the shell containing it. With `pgd`, the
    particles painted during a step are first shifted by `pgd_displacement` at the
    step's mid scale factor `sqrt(a_i a_{i+1})`; the shift sharpens halos in the shells
    and does not enter the dynamics.

    Differentiable with respect to `delta`, `cosmo` and `pgd`, at memory cost
    independent of the number of steps.

    Parameters
    ----------
    cosmo
        Cosmology (`background`).
    delta
        `(n, n, n)` linear density contrast at `z = 0` (`linear_field`).
    box_size
        Comoving box side in Mpc; the box is tiled periodically around the observer.
    chi_edges
        `(S + 1,)` increasing comoving shell edges in Mpc (static).
    nside
        HEALPix resolution of the output shells.
    ramp
        As in `lpt_shells`.
    a_init
        Scale factor of the 2LPT initial conditions.
    n_steps_init
        Particle-mesh steps before the lightcone begins; with `0`, the 2LPT initial
        conditions are set at the far edge of the lightcone.
    shells_per_step
        Shells crossed per particle-mesh step inside the lightcone.
    mesh_factor
        Force-mesh cells per particle along each axis.
    neutrinos
        Apply the SuperEasy linear-response factor (`supereasy_factor`) when `cosmo.m_nu > 0`
        and scale the 1LPT initial momentum by its growing-mode rate ratio (default `True`).
    num_massive_neutrinos
        Number of degenerate massive neutrino species (default `1`).
    mass_fractions
        Optional per-species mass fractions overriding `num_massive_neutrinos`.
    n_blocks, margin, chunk_particles, operators
        As in `lpt_shells`.
    observer, periodic
        As in `lpt_shells`. Gravity still uses periodic forces on the box; `periodic=False`
        paints only the primary `[0, box_size)^3` box around `observer`.
    pgd
        Potential-gradient-descent parameters (`Pgd`), or `None` for none.

    Returns
    -------
    delta_shells
        `(S, 12 nside^2)` HEALPix RING surface-density contrast of each shell, or with
        `operators` the dict of basis shells of `lpt_shells`.
    """
    n = delta.shape[0]
    edges = np.asarray(chi_edges, dtype=np.float64)
    chunk = _chunk(n, n_blocks, chunk_particles, 0 if operators is None else _n_channels(operators))
    n_shells = len(edges) - 1
    bg = background(cosmo)
    nu = _resolve_nu(cosmo, neutrinos, num_massive_neutrinos, mass_fractions, bg.ln_a.dtype)
    if nu is not None:
        bg = bg._replace(nu=nu)
    psi1, psi2 = lpt(delta, box_size)
    q = _to_blocks(_lattice(n, box_size, delta.dtype), n_blocks).reshape(-1, 3)
    psi1_b = _to_blocks(psi1, n_blocks).reshape(-1, 3)
    psi2_b = _to_blocks(psi2, n_blocks).reshape(-1, 3)

    groups = [(max(0, hi - shells_per_step), hi) for hi in range(n_shells, 0, -shells_per_step)]
    a_far = bg.a_of_chi(jnp.asarray(edges[-1]))
    a_lightcone = jnp.stack(
        [a_far] + [jnp.asarray(1.0) if edges[lo] == 0.0 else bg.a_of_chi(jnp.asarray(edges[lo])) for lo, _ in groups]
    )
    a_steps = jnp.concatenate([jnp.linspace(a_init if n_steps_init else a_far, a_far, n_steps_init + 1)[:-1], a_lightcone])

    def crossing(fields, params, block, offset):
        x0, p_half = fields[:2]
        a0, a1, bg = params
        x0 = x0 + offset
        d1_start = bg.at(bg.d1, a0)
        gp_mid = bg.gp(jnp.sqrt(a0 * a1))

        def position(a):
            a = jnp.clip(a, a0, a1)
            return x0 + ((bg.at(bg.d1, a) - d1_start) / gp_mid)[:, None].astype(x0.dtype) * p_half

        a = bg.a_of_chi(jnp.linalg.norm(x0, axis=-1))
        for _ in range(2):
            a = jnp.clip(bg.a_of_chi(jnp.linalg.norm(position(a), axis=-1)), a0, a1)
        return position(a), a

    extra, channels = (), None
    if operators is not None:
        extra = (_to_blocks(lagrangian_fields(delta, box_size, operators), n_blocks),)
        channels = _operator_channels(operators, lambda params: params[2])
    obs = _parse_observer(observer)
    painters = (None,) * n_steps_init + tuple(
        _painter(
            crossing,
            _tiling(edges[lo], edges[hi], box_size, n_blocks, margin, chunk, observer=obs, periodic=periodic),
            edges,
            nside,
            channels,
            ramp=ramp,
            group=(lo, hi),
        )
        for lo, hi in groups
    )
    displace = None
    if pgd is not None:
        def displace(x, a0, a1, theta):
            return pgd_displacement(x, jnp.sqrt(a0 * a1), theta, box_size=box_size, n_mesh=mesh_factor * n)

    psi1_v = _to_blocks(_scale_psi1_for_nu(psi1, box_size, a_steps[0], nu), n_blocks).reshape(-1, 3) if nu is not None else psi1_b
    x, p = _lpt_state(bg, q, psi1_b, psi2_b, a_steps[0], psi1_v)
    evolve = _evolve(mesh_factor * n, box_size, painters, n_blocks, displace)
    _, _, counts = evolve(x, p, a_steps, bg, extra, () if pgd is None else pgd)
    counts = _join_groups(counts, groups, n_shells, ramp)
    if operators is None:
        return _counts_to_delta(counts, edges, n**3, box_size, ramp)
    return _basis(counts, operators, edges, n**3, box_size, ramp)


class Pgd(NamedTuple):
    """Parameters of the potential-gradient-descent correction (`pgd_displacement`).

    The shift at scale factor `a` is `alpha a^mu` times the gradient of the potential
    of the particles' own density, band-passed between `k_l` and `k_s` (Mpc^-1).
    """

    alpha: ArrayLike
    mu: ArrayLike
    k_l: ArrayLike
    k_s: ArrayLike


def pgd_displacement(x: jax.Array, a: ArrayLike, pgd: Pgd, *, box_size: float, n_mesh: int) -> jax.Array:
    """Potential-gradient-descent shift of particles towards the centres of their halos.

    The correction of Dai, Feng & Seljak (2018) for the force resolution of a
    particle-mesh simulation: paint the particles to a periodic mesh (cloud in cell),
    form the potential `phi_k = -delta_k / k^2`, filter it with
    `exp(-(k_l / k)^2 - (k / k_s)^4)`, which keeps the scales between the large-scale cut
    `k_l` and the small-scale cut `k_s`, and move each particle by
    `alpha a^mu (-grad phi)` read back at its position (fourth-order finite-difference
    gradient, as in the PM force). With `alpha > 0` the particles move down the
    potential, towards the density peaks, which a softened force leaves too diffuse.

    Differentiable with respect to `x`, `a` and `pgd`.

    Parameters
    ----------
    x
        `(N, 3)` particle positions in Mpc (any periodic image).
    a
        Scale factor at which the shift is applied.
    pgd
        The parameters (`Pgd`).
    box_size
        Comoving box side in Mpc.
    n_mesh
        Mesh cells per side.

    Returns
    -------
    shift
        `(N, 3)` displacements in Mpc.
    """
    dtype = x.dtype
    kx, ky, kz = _wavevectors(n_mesh, box_size, dtype)
    k2 = kx**2 + ky**2 + kz**2
    k_l, k_s = jnp.asarray(pgd.k_l, dtype), jnp.asarray(pgd.k_s, dtype)
    band = jnp.exp(-(k_l**2) / jnp.where(k2 > 0, k2, 1.0) - (k2 / k_s**2) ** 2) * (k2 > 0)
    alpha = (jnp.asarray(pgd.alpha) * jnp.asarray(a) ** jnp.asarray(pgd.mu)).astype(dtype)
    return alpha * _pm_force(x, n_mesh, box_size, band)


def emulator_displacement(psi1: jax.Array, omega_m: ArrayLike, d1: ArrayLike, *, box_size: float, h: ArrayLike, tile: int = 64) -> jax.Array:
    """Nonlinear N-body displacement emulated from the linear one (Jamieson et al. 2025).

    Evaluates the field-level emulator of Jamieson et al. (2025, arXiv:2408.07699),
    `jax_nbody_emulator` (optional dependency, GPL-3), with its pretrained weights. The
    network is a styled 3D V-Net trained on the Quijote latin hypercube (`512^3`
    particles in `1 Gpc/h`, Gadget-III TreePM, LambdaCDM with `0.1 < Omega_m < 0.5`) that
    maps the Zel'dovich displacement at `z = 0` to the N-body displacement at linear
    growth `D1`, conditioned on `Omega_m` and `D1`. It sees 48 lattice cells around each
    output cell, so the box is padded periodically and evaluated in `tile^3` blocks, each
    rematerialised in reverse mode so that a gradient holds one block's residual-block
    inputs.

    The emulator only knows lattice units: it is accurate for a particle spacing
    `box_size / n` of `1000 / 512 Mpc/h` (1.95 Mpc/h), the spacing it was trained at,
    which this function does not check.

    Differentiable with respect to `psi1`, `omega_m` and `d1`.

    Parameters
    ----------
    psi1
        `(n, n, n, 3)` first-order Lagrangian displacement per unit `D1` in Mpc (`lpt`).
    omega_m
        Matter density parameter.
    d1
        Linear growth factor `D1` normalised to 1 today, at the output time.
    box_size
        Comoving box side in Mpc.
    h
        Dimensionless Hubble constant, to convert to the emulator's Mpc/h.
    tile
        Output cells per side of each block; must divide `n`.

    Returns
    -------
    psi
        `(n, n, n, 3)` nonlinear displacement in Mpc.
    """
    params = _emulator()
    n = psi1.shape[0]
    pad = 48
    nt = n // tile
    if nt * tile != n:
        raise ValueError(f"tile={tile} must divide n={n}")
    dtype = psi1.dtype
    x = jnp.pad((psi1 * h).astype(jnp.float32), ((pad, pad),) * 3 + ((0, 0),), mode="wrap")
    om = jnp.asarray(omega_m, jnp.float32)
    dz = jnp.asarray(d1, jnp.float32)
    anchors = jnp.asarray(np.stack(np.meshgrid(*(np.arange(nt) * tile,) * 3, indexing="ij"), -1).reshape(-1, 3))

    @jax.checkpoint
    def block(anchor):
        crop = jax.lax.dynamic_slice(x, (anchor[0], anchor[1], anchor[2], 0), (tile + 2 * pad,) * 3 + (3,))
        return _emulator_apply(params, crop, om, dz)

    out = jax.lax.map(block, anchors).reshape(nt, nt, nt, tile, tile, tile, 3)
    out = out.transpose(0, 3, 1, 4, 2, 5, 6).reshape(n, n, n, 3)
    return (out / h).astype(dtype)


# @sc [decision:lightcone_engine.matter_field_model]
def emulator_shells(
    cosmo: Cosmology,
    delta: jax.Array,
    *,
    box_size: float,
    chi_edges: ArrayLike | Sequence[float],
    nside: int,
    ramp: float = 0.0,
    observer: Sequence[float] = (0.0, 0.0, 0.0),
    periodic: bool = True,
    shells_per_node: int = 1,
    tile: int = 64,
    n_blocks: int = 8,
    margin: float = 64.0,
    chunk_particles: int = 2**23,
    operators: Sequence[str] | None = None,
) -> jax.Array | dict[str, jax.Array]:
    """Lightcone matter shells from emulated N-body displacements (`emulator_displacement`).

    The particle positions are emulated at nodes on the shell edges, one node per
    `shells_per_node` shells from the far edge of the lightcone to the observer. Between
    two nodes each particle moves linearly in the growth factor `D1`, the trajectory a
    particle-mesh drift follows within a step, and each particle image is painted at its
    own lightcone crossing as in `pm_shells`. The emulator replaces the dynamics
    altogether: no particle-mesh steps are taken. It only knows LambdaCDM, so `cosmo.w0`
    enters the distances and growth factors but not the emulated nonlinear structure.

    Differentiable with respect to `delta` and `cosmo.omega_m`.

    Parameters
    ----------
    cosmo
        Cosmology (`background`); `omega_m` also conditions the emulator.
    delta
        `(n, n, n)` linear density contrast at `z = 0` (`linear_field`), with
        `box_size / n` = 1.95 Mpc/h, the emulator's training resolution.
    box_size
        Comoving box side in Mpc; the box is tiled periodically around the observer.
    chi_edges
        `(S + 1,)` increasing comoving shell edges in Mpc (static).
    nside
        HEALPix resolution of the output shells.
    ramp
        As in `lpt_shells`.
    shells_per_node
        Shells between successive emulator evaluations.
    tile
        As in `emulator_displacement`.
    n_blocks, margin, chunk_particles, operators
        As in `lpt_shells`.
    observer, periodic
        As in `lpt_shells`.

    Returns
    -------
    delta_shells
        `(S, 12 nside^2)` HEALPix RING surface-density contrast of each shell, or with
        `operators` the dict of basis shells of `lpt_shells`.
    """
    n = delta.shape[0]
    edges = np.asarray(chi_edges, dtype=np.float64)
    chunk = _chunk(n, n_blocks, chunk_particles, 0 if operators is None else _n_channels(operators))
    n_shells = len(edges) - 1
    bg = background(cosmo)
    psi1, _ = lpt(delta, box_size)
    q = _to_blocks(_lattice(n, box_size, delta.dtype), n_blocks)

    def a_of_edge(chi):
        return jnp.asarray(1.0) if chi == 0.0 else bg.a_of_chi(jnp.asarray(chi))

    def node(a):
        psi = emulator_displacement(psi1, cosmo.omega_m, bg.at(bg.d1, a), box_size=box_size, h=cosmo.h, tile=tile)
        return q + _to_blocks(psi, n_blocks)

    def crossing(fields, params, block, offset):
        x0, x1 = fields[:2]
        a0, a1, bg = params
        d0, d1 = bg.at(bg.d1, a0), bg.at(bg.d1, a1)

        def position(a):
            t = jnp.clip((bg.at(bg.d1, a) - d0) / (d1 - d0), 0.0, 1.0)
            return x0 + offset + t[:, None].astype(x0.dtype) * (x1 - x0)

        a = jnp.clip(bg.a_of_chi(jnp.linalg.norm(x0 + offset, axis=-1)), a0, a1)
        for _ in range(2):
            a = jnp.clip(bg.a_of_chi(jnp.linalg.norm(position(a), axis=-1)), a0, a1)
        return position(a), a

    extra, channels = (), None
    if operators is not None:
        extra = (_to_blocks(lagrangian_fields(delta, box_size, operators), n_blocks),)
        channels = _operator_channels(operators, lambda params: params[2])

    obs = _parse_observer(observer)
    groups = [(max(0, hi - shells_per_node), hi) for hi in range(n_shells, 0, -shells_per_node)]
    counts = []
    a_hi = a_of_edge(edges[-1])
    x_hi = node(a_hi)
    for lo, hi in groups:
        a_lo = a_of_edge(edges[lo])
        x_lo = node(a_lo)
        paint = _painter(
            crossing,
            _tiling(edges[lo], edges[hi], box_size, n_blocks, margin, chunk, observer=obs, periodic=periodic),
            edges,
            nside,
            channels,
            ramp=ramp,
            group=(lo, hi),
        )
        c = paint((x_hi, x_lo) + extra, (a_hi, a_lo, bg))
        x_lo, c = jax.lax.optimization_barrier((x_lo, c))
        counts.append(c)
        a_hi, x_hi = a_lo, x_lo
    counts = _join_groups(counts, groups, n_shells, ramp)
    if operators is None:
        return _counts_to_delta(counts, edges, n**3, box_size, ramp)
    return _basis(counts, operators, edges, n**3, box_size, ramp)


def healpix_interp_weights(theta: ArrayLike, phi: ArrayLike, nside: int) -> tuple[jax.Array, jax.Array]:
    """HEALPix RING bilinear interpolation pixels and weights, as `healpy.get_interp_weights`.

    Painting a point with these weights (the transpose of bilinear interpolation)
    conserves its mass exactly and makes the painted map a continuous function of the
    point's position, so maps are differentiable with respect to positions.

    Differentiable with respect to `theta` and `phi` (weights only).

    Parameters
    ----------
    theta, phi
        Colatitude in `[0, pi]` and longitude in `[0, 2 pi)`, radians, any shape `(...)`.
    nside
        HEALPix resolution.

    Returns
    -------
    pix, weights
        `(..., 4)` int32 RING pixel indices and weights summing to one.
    """
    npix = 12 * nside * nside
    z = jnp.cos(theta)
    az = jnp.abs(z)
    ring_eq = jnp.floor(nside * (2.0 - 1.5 * z)).astype(jnp.int32)
    ring_cap = jnp.floor(nside * jnp.sqrt(3.0 * (1.0 - az))).astype(jnp.int32)
    ring_cap = jnp.where(z > 0, ring_cap, 4 * nside - ring_cap - 1)
    ring1 = jnp.where(az <= 2.0 / 3.0, ring_eq, ring_cap)
    ring2 = ring1 + 1
    p0, p1, w0, w1, theta1 = _ring_neighbours(jnp.clip(ring1, 1, 4 * nside - 1), phi, nside)
    p2, p3, w2, w3, theta2 = _ring_neighbours(jnp.clip(ring2, 1, 4 * nside - 1), phi, nside)

    north_pole = ring1 == 0
    south_pole = ring2 == 4 * nside

    def safe(d):
        return jnp.where(d != 0, d, 1.0)

    wt = jnp.where(
        north_pole,
        theta / safe(theta2),
        jnp.where(south_pole, (theta - theta1) / safe(math.pi - theta1), (theta - theta1) / safe(theta2 - theta1)),
    ).astype(phi.dtype)
    cap_fac = jnp.where(north_pole, 0.25 * (1.0 - wt), jnp.where(south_pole, 0.25 * wt, 0.0))
    upper = jnp.where(north_pole, 0.0, 1.0 - wt)
    lower = jnp.where(south_pole, 0.0, wt)
    w = jnp.stack([w0 * upper + cap_fac, w1 * upper + cap_fac, w2 * lower + cap_fac, w3 * lower + cap_fac], axis=-1)
    p0 = jnp.where(north_pole, (p2 + 2) & 3, p0)
    p1 = jnp.where(north_pole, (p3 + 2) & 3, p1)
    p2 = jnp.where(south_pole, ((p0 + 2) & 3) + npix - 4, p2)
    p3 = jnp.where(south_pole, ((p1 + 2) & 3) + npix - 4, p3)
    return jnp.stack([p0, p1, p2, p3], axis=-1), w


# ---------------------------------------------------------------------------
# Private helpers: background interpolation, lattices, forces
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _emulator():
    """The `jax_nbody_emulator` network and its pretrained parameters."""
    from jax_nbody_emulator import load_default_parameters

    with jax.ensure_compile_time_eval():
        return jax.tree_util.tree_map(jnp.asarray, load_default_parameters())["params"]


def _emulator_apply(params: dict, x: jax.Array, omega_m: jax.Array, d1: jax.Array) -> jax.Array:
    """Forward pass of the `jax_nbody_emulator` V-Net on one channels-last crop.

    The same network as `jax_nbody_emulator.StyleNBodyEmulatorCore.apply` (agreement to
    float32 rounding is tested), written for XLA on CPU, which inside a loop runs
    channels-first convolutions, strided and dilated convolutions, and the convolutions
    that autodiff derives an order of magnitude slower: channels-last, with the down- and
    upsampling as matrix products per tap and the convolution adjoint written by hand
    (`_conv_valid`). `x` is `(m, m, m, 3)` Zel'dovich displacement in Mpc/h; returns the
    `(m - 96)^3` centre of the N-body displacement.
    """
    style = jnp.stack([(omega_m - 0.3) * 5.0, d1 - 1.0])

    def kernel(p):
        w = p["weight"] * (p["style_weight"] @ style + p["style_bias"])[None, :, None, None, None]
        w = w / jnp.sqrt(jnp.sum(w**2, axis=(1, 2, 3, 4), keepdims=True) + 1e-8)
        return w.transpose(2, 3, 4, 1, 0)  # (k, k, k, in, out)

    use_cpu_vjp = jax.default_backend() == "cpu"

    def conv(x, p):
        k = kernel(p)
        if use_cpu_vjp:
            return _conv_valid(x, k) + p["bias"]
        return jax.lax.conv_general_dilated(
            x[None], k, (1, 1, 1), "VALID", dimension_numbers=("NDHWC", "DHWIO", "NDHWC")
        )[0] + p["bias"]

    def down(x, p):
        # Downsampling by 2 (2^3 kernel, stride 2): output cell i takes input cells 2i + a.
        m = x.shape[0] // 2
        return jnp.einsum("xpyqzrc,pqrco->xyzo", x.reshape(m, 2, m, 2, m, 2, -1), kernel(p)) + p["bias"]

    def up(x, p):
        # Upsampling by 2 (input dilation, padding 1, 2^3 kernel): output cell 2i + a
        # takes the single tap 1 - a of input cell i.
        y = jnp.einsum("xyzc,pqrco->xpyqzro", x, kernel(p)[::-1, ::-1, ::-1])
        m = x.shape[0]
        return y.reshape(2 * m, 2 * m, 2 * m, -1) + p["bias"]

    act = partial(jax.nn.leaky_relu, negative_slope=0.01)

    # Rematerialised in reverse mode, so that a gradient holds the residual blocks'
    # inputs rather than every activation inside them.
    @partial(jax.checkpoint, static_argnums=(2,))
    def res(x, p, last_act):
        y = conv(x, p["skip"])[2:-2, 2:-2, 2:-2]
        x = conv(act(conv(x, p["conv_0"])), p["conv_1"])
        return act(x + y) if last_act else x + y

    x = x * (d1 / 6.0)
    x0 = x[48:-48, 48:-48, 48:-48]
    y0 = res(res(x, params["conv_l00"], True), params["conv_l01"], True)
    y1 = res(act(down(y0, params["down_l0"]["conv_0"])), params["conv_l1"], True)
    y2 = res(act(down(y1, params["down_l1"]["conv_0"])), params["conv_l2"], True)
    x = res(act(down(y2, params["down_l2"]["conv_0"])), params["conv_c"], True)
    for skip, crop, level in ((y2, 4, "2"), (y1, 16, "1"), (y0, 40, "0")):
        x = act(up(x, params[f"up_r{level}"]["conv_0"]))
        x = jnp.concatenate([skip[crop:-crop, crop:-crop, crop:-crop], x], axis=-1)
        x = res(x, params[f"conv_r{level}" if level != "0" else "conv_r00"], True)
    x = res(x, params["conv_r01"], False)
    return (x + x0) * 6.0


@jax.custom_vjp
def _conv_valid(x: jax.Array, w: jax.Array) -> jax.Array:
    """Channels-last 3D convolution of `(m, m, m, c)` with `(k, k, k, c, o)`, no padding.

    The adjoint computes the input cotangent as the same convolution of the padded output
    cotangent with the flipped kernel, and the kernel cotangent as one matrix product per
    tap, which XLA on CPU runs about 20 times faster inside a loop than the convolutions
    autodiff derives.
    """
    return jax.lax.conv_general_dilated(x[None], w, (1, 1, 1), "VALID", dimension_numbers=("NDHWC", "DHWIO", "NDHWC"))[0]


def _conv_valid_fwd(x, w):
    return _conv_valid(x, w), (x, w)


def _conv_valid_bwd(res, g):
    x, w = res
    k, m = w.shape[0], g.shape[0]
    x_bar = _conv_valid(jnp.pad(g, ((k - 1, k - 1),) * 3 + ((0, 0),)), jnp.flip(w, (0, 1, 2)).swapaxes(3, 4))

    def tap(offset):
        window = jax.lax.dynamic_slice(x, (offset[0], offset[1], offset[2], 0), (m, m, m, x.shape[-1]))
        return jnp.einsum("xyzc,xyzo->co", window, g)

    w_bar = jax.lax.map(tap, jnp.asarray(np.stack(np.unravel_index(np.arange(k**3), (k, k, k)), axis=-1)))
    return x_bar, w_bar.reshape(w.shape)


_conv_valid.defvjp(_conv_valid_fwd, _conv_valid_bwd)


def _uniform_interp(x: ArrayLike, x0: ArrayLike, x1: ArrayLike, table: ArrayLike) -> jax.Array:
    """Linear interpolation of `table`, tabulated on a uniform grid from `x0` to `x1`, clamped at the ends."""
    n = table.shape[0] - 1
    t = jnp.clip((x - x0) * (n / (x1 - x0)), 0.0, n)
    i = jnp.minimum(jnp.floor(t).astype(jnp.int32), n - 1)
    frac = t - i
    return table[i] * (1.0 - frac) + table[i + 1] * frac


def _wavevectors(n: int, box_size: float, dtype) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Wavenumbers in Mpc^-1 of an `(n, n, n // 2 + 1)` real FFT, broadcastable."""
    kf = 2.0 * math.pi / box_size
    k = jnp.asarray(np.fft.fftfreq(n, 1.0 / n) * kf, dtype=dtype)
    kz = jnp.asarray(np.fft.rfftfreq(n, 1.0 / n) * kf, dtype=dtype)
    return k[:, None, None], k[None, :, None], kz[None, None, :]


def _deriv_wavevectors(n: int, box_size: float, dtype) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Wavenumbers for odd spectral derivatives, zeroed on each axis's Nyquist plane when `n` is even."""
    kx, ky, kz = _wavevectors(n, box_size, dtype)
    if n % 2 == 0:
        kx = kx.at[n // 2, 0, 0].set(0.0)
        ky = ky.at[0, n // 2, 0].set(0.0)
        kz = kz.at[0, 0, n // 2].set(0.0)
    return kx, ky, kz


def _lattice(n: int, box_size: float, dtype) -> jax.Array:
    """`(n, n, n, 3)` Lagrangian lattice positions `q` in Mpc (cell corners)."""
    g = jnp.arange(n, dtype=dtype) * (box_size / n)
    return jnp.stack(jnp.meshgrid(g, g, g, indexing="ij"), axis=-1)


def _to_blocks(field: jax.Array, n_blocks: int) -> jax.Array:
    """Reorder an `(n, n, n, c)` lattice field into `(n_blocks^3, (n / n_blocks)^3, c)` blocks."""
    n, c = field.shape[0], field.shape[-1]
    s = n // n_blocks
    f = field.reshape(n_blocks, s, n_blocks, s, n_blocks, s, c)
    return f.transpose(0, 2, 4, 1, 3, 5, 6).reshape(n_blocks**3, s**3, c)


def _scale_psi1_for_nu(
    psi1: jax.Array, box_size: float, a_init: jax.Array, nu: tuple[jax.Array, jax.Array, jax.Array]
) -> jax.Array:
    """Scale 1LPT momentum by the growing-mode rate ratio `(sqrt(1 + 24 S(k, a_init)) - 1) / 4`."""
    n = psi1.shape[0]
    s = _nu_scale_mesh(n, box_size, psi1.dtype, a_init, nu)
    f_ratio = 0.25 * (jnp.sqrt(1.0 + 24.0 * s) - 1.0)
    return jnp.fft.irfftn(jnp.fft.rfftn(psi1, axes=(0, 1, 2)) * f_ratio[..., None], s=(n, n, n), axes=(0, 1, 2))


def _lpt_state(
    bg: Background, q: jax.Array, psi1: jax.Array, psi2: jax.Array, a: jax.Array, psi1_v: jax.Array | None = None
):
    """2LPT positions and momenta `p = a^2 E dx/dln a` at scale factor `a`."""
    dtype = q.dtype
    momentum = a * a * bg.at(bg.e, a)
    x = q + bg.at(bg.d1, a).astype(dtype) * psi1 + bg.at(bg.d2, a).astype(dtype) * psi2
    p1 = psi1 if psi1_v is None else psi1_v
    p = (momentum * bg.at(bg.f1, a)).astype(dtype) * p1 + (momentum * bg.at(bg.f2, a)).astype(dtype) * psi2
    return x, p


def _cic_corner(x: jax.Array, corner: int, n_mesh: int, cell: float):
    """One of the 8 cloud-in-cell corners of positions `(N, 3)`: flat mesh index, weight and its gradient."""
    u = x / cell
    i0 = jnp.floor(u)
    frac = u - i0
    off = np.array([(corner >> 2) & 1, (corner >> 1) & 1, corner & 1])
    ii = jnp.mod(i0.astype(jnp.int32) + jnp.asarray(off, dtype=jnp.int32), n_mesh)
    f = jnp.where(jnp.asarray(off == 1), frac, 1.0 - frac)
    sign = jnp.asarray(np.where(off == 1, 1.0, -1.0) / cell, dtype=x.dtype)
    grad = sign * jnp.stack([f[:, 1] * f[:, 2], f[:, 0] * f[:, 2], f[:, 0] * f[:, 1]], axis=-1)
    return (ii[:, 0] * n_mesh + ii[:, 1]) * n_mesh + ii[:, 2], f[:, 0] * f[:, 1] * f[:, 2], grad


def _cic_paint(x: jax.Array, values: jax.Array, n_mesh: int, cell: float) -> jax.Array:
    """Cloud-in-cell assignment of `values` `(N,)` at positions `(N, 3)` to a flat `n_mesh^3` mesh."""
    mesh = jnp.zeros(n_mesh**3, dtype=x.dtype)
    for corner in range(8):
        idx, w, _ = _cic_corner(x, corner, n_mesh, cell)
        mesh = mesh.at[idx].add(values * w)
    return mesh


def _cic_read(mesh: jax.Array, x: jax.Array, n_mesh: int, cell: float, *, gradient: bool = False) -> jax.Array:
    """Cloud-in-cell readout of a flat mesh at positions `(N, 3)`: values `(N,)`, or gradients `(N, 3)`."""
    out = jnp.zeros(x.shape if gradient else x.shape[:1], dtype=x.dtype)
    for corner in range(8):
        idx, w, grad = _cic_corner(x, corner, n_mesh, cell)
        out = out + (mesh[idx][:, None] * grad if gradient else mesh[idx] * w)
    return out


def _force_kernel(
    axis: jax.Array, n_mesh: int, box_size: float, dtype, scale: jax.Array | None = None
) -> jax.Array:
    """Fourier kernel `i k_axis / k^2` mapping density contrast to one force component.

    `k_axis` is the fourth-order finite-difference derivative `(8 sin(k h) - sin(2 k h)) / (6 h)`;
    `axis` may be traced, so the three components can be computed one at a time. When `scale`
    is given (e.g. the SuperEasy neutrino linear-response factor), it multiplies the kernel.
    """
    cell = box_size / n_mesh
    kx, ky, kz = _wavevectors(n_mesh, box_size, dtype)
    k2 = kx**2 + ky**2 + kz**2
    k = jnp.where(axis == 0, kx, jnp.where(axis == 1, ky, kz))
    k_fd = (8.0 * jnp.sin(k * cell) - jnp.sin(2.0 * k * cell)) / (6.0 * cell)
    g = 1j * k_fd * jnp.where(k2 > 0, 1.0 / jnp.where(k2 > 0, k2, 1.0), 0.0)
    return g if scale is None else g * scale


def _nu_scale_mesh(
    n_mesh: int, box_size: float, dtype, a: jax.Array, nu: tuple[jax.Array, jax.Array, jax.Array]
) -> jax.Array:
    kx, ky, kz = _wavevectors(n_mesh, box_size, dtype)
    return _supereasy_from_k2(kx**2 + ky**2 + kz**2, a, nu)


def _density_k(x: jax.Array, n_mesh: int, box_size: float) -> jax.Array:
    """Fourier transform of the cloud-in-cell density contrast of positions `(N, 3)`."""
    counts = _cic_paint(x, jnp.ones(x.shape[:1], dtype=x.dtype), n_mesh, box_size / n_mesh)
    return jnp.fft.rfftn(counts.reshape((n_mesh,) * 3) * (n_mesh**3 / x.shape[0]) - 1.0)


@partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def _pm_force(x: jax.Array, n_mesh: int, box_size: float, scale: jax.Array | None = None) -> jax.Array:
    """Force `-grad(laplacian^-1 delta)` (Mpc) at particle positions `(N, 3)`.

    Cloud-in-cell assignment to an `n_mesh^3` periodic mesh, exact inverse Laplacian,
    fourth-order finite-difference gradient, cloud-in-cell readout. Components are
    computed one at a time, and the adjoint is written by hand, so that both directions
    hold a single force mesh. `scale`, on the real-FFT grid, multiplies the Poisson
    kernel: the SuperEasy neutrino response `S(k, a)` (`_nu_scale_mesh`) or the
    potential-gradient-descent band filter (`pgd_displacement`).
    """
    shape = (n_mesh,) * 3
    delta_k = _density_k(x, n_mesh, box_size)

    def component(axis):
        mesh = jnp.fft.irfftn(_force_kernel(axis, n_mesh, box_size, x.dtype, scale) * delta_k, s=shape).ravel()
        return _cic_read(mesh, x, n_mesh, box_size / n_mesh)

    return jax.lax.map(component, jnp.arange(3)).T


def _pm_force_fwd(x, n_mesh, box_size, scale=None):
    return _pm_force(x, n_mesh, box_size, scale), (x, scale)


def _pm_force_bwd(n_mesh, box_size, res, force_bar):
    x, scale = res
    _, x_bar, scale_bar = _pm_force_and_vjp(x, force_bar, n_mesh, box_size, scale)
    return (x_bar, scale_bar)


def _pm_force_and_vjp(
    x: jax.Array, cotangent: jax.Array, n_mesh: int, box_size: float, scale: jax.Array | None = None
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """`_pm_force` and its VJP with `cotangent` `(N, 3)`, sharing the mesh work.

    Returns `(force, x_bar, scale_bar)`, with `scale_bar` `None` when `scale` is.
    """
    shape = (n_mesh,) * 3
    cell = box_size / n_mesh
    delta_k = _density_k(x, n_mesh, box_size)
    s_bar_init = jnp.zeros(delta_k.shape, dtype=x.dtype) if scale is not None else None

    def component(axis, carry):
        force, x_bar, s_bar = carry
        g = _force_kernel(axis, n_mesh, box_size, x.dtype, scale)
        c = cotangent[:, axis]
        mesh = jnp.fft.irfftn(g * delta_k, s=shape).ravel()
        force = jax.lax.dynamic_update_index_in_dim(force, _cic_read(mesh, x, n_mesh, cell), axis, axis=1)
        x_bar = x_bar + c[:, None] * _cic_read(mesh, x, n_mesh, cell, gradient=True)
        force, x_bar, delta_k_ = jax.lax.optimization_barrier((force, x_bar, delta_k))
        mesh_bar = _cic_paint(x, c, n_mesh, cell)
        mesh_bar_k = jnp.fft.rfftn(mesh_bar.reshape(shape))
        g0 = _force_kernel(axis, n_mesh, box_size, x.dtype)
        g_bwd = g0 if scale is None else g0 * scale
        counts_bar = jnp.fft.irfftn(jnp.conj(g_bwd) * mesh_bar_k, s=shape).ravel()
        x_bar = x_bar + (n_mesh**3 / x.shape[0]) * _cic_read(counts_bar, x, n_mesh, cell, gradient=True)
        if s_bar is not None:
            s_bar = s_bar + jnp.real(jnp.conj(mesh_bar_k) * g0 * delta_k_)
        return force, x_bar, s_bar

    force, x_bar, s_bar = jax.lax.fori_loop(0, 3, component, (jnp.zeros_like(x), jnp.zeros_like(x), s_bar_init))
    if scale is None:
        return force, x_bar, None
    w_kz = jnp.ones((1, 1, n_mesh // 2 + 1), dtype=x.dtype).at[:, :, 1 : (n_mesh + 1) // 2].set(2.0)
    return force, x_bar, (s_bar * (w_kz / float(n_mesh**3))).astype(scale.dtype)


_pm_force.defvjp(_pm_force_fwd, _pm_force_bwd)


# ---------------------------------------------------------------------------
# Private helpers: reversible kick-drift-kick integration
# ---------------------------------------------------------------------------


def _step_factors(bg: Background, a0: jax.Array, a1: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """FastPM factors `(kick0, drift, kick1)` of a kick-drift-kick step from `a0` to `a1`."""
    am = jnp.sqrt(a0 * a1)
    gp0, gpm, gp1 = bg.gp(a0), bg.gp(am), bg.gp(a1)
    kick0 = (gpm - gp0) / bg.at(bg.d1, a0)
    drift = (bg.at(bg.d1, a1) - bg.at(bg.d1, a0)) / gpm
    kick1 = (gp1 - gpm) / bg.at(bg.d1, a1)
    return kick0, drift, kick1


def _evolve(n_mesh: int, box_size: float, painters: tuple, n_blocks: int = 1, displace: Callable | None = None):
    """Kick-drift-kick integrator over the steps `a_steps[i] -> a_steps[i + 1]`.

    Returns a function `(x, p, a_steps, bg, extra, theta) -> (x, p, counts)`.
    `painters[i]` is `None` or a `_painter` called during step `i` with fields
    `(x_i, p_half, *extra)` (as `n_blocks^3` blocks; `extra` is a tuple of fixed
    per-particle arrays already in that layout) and parameters `(a_i, a_{i+1}, bg)`;
    `counts` collects their outputs. With `displace`, the painter sees
    `x_i + displace(x_i, a_i, a_{i+1}, theta)` instead of `x_i`, a shift that does not
    feed back into the dynamics. The reverse-mode adjoint reconstructs each earlier state
    by running the step backwards, so it stores no trajectory.
    """

    def force(x, a, nu):
        return _pm_force(x, n_mesh, box_size, None if nu is None else _nu_scale_mesh(n_mesh, box_size, x.dtype, a, nu))

    def force_and_vjp(x, cotangent, a, nu):
        if nu is None:
            f, x_bar, _ = _pm_force_and_vjp(x, cotangent, n_mesh, box_size)
            return f, x_bar, None, None
        scale, scale_vjp = jax.vjp(lambda a_, nu_: _nu_scale_mesh(n_mesh, box_size, x.dtype, a_, nu_), a, nu)
        f, x_bar, scale_bar = _pm_force_and_vjp(x, cotangent, n_mesh, box_size, scale)
        a_bar, nu_bar = scale_vjp(scale_bar)
        return f, x_bar, a_bar.astype(a.dtype), jax.tree_util.tree_map(lambda t, ref: t.astype(ref.dtype), nu_bar, nu)

    def blocks(v):
        return v.reshape(n_blocks**3, -1, 3)

    def factors(a0, a1, bg, dtype):
        return tuple(f.astype(dtype) for f in _step_factors(bg, a0, a1))

    def dot(u, v):
        return jnp.sum(u * v, dtype=jnp.result_type(float))

    def painted(x, a0, a1, theta):
        return x if displace is None else x + displace(x, a0, a1, theta)

    def forward(x, p, a_steps, bg, extra, theta):
        f = force(x, a_steps[0], bg.nu)
        counts = []
        for i, paint in enumerate(painters):
            kick0, drift, kick1 = factors(a_steps[i], a_steps[i + 1], bg, x.dtype)
            p = p + kick0 * f
            if paint is not None:
                # The barrier finishes painting before the particles move on, so the
                # scheduler cannot keep every step's particles alive for later painting.
                xs = painted(x, a_steps[i], a_steps[i + 1], theta)
                x, p, c = jax.lax.optimization_barrier((x, p, paint((blocks(xs), blocks(p)) + extra, (a_steps[i], a_steps[i + 1], bg))))
                counts.append(c)
            x = x + drift * p
            f = force(x, a_steps[i + 1], bg.nu)
            p = p + kick1 * f
        return x, p, tuple(counts), f

    @jax.custom_vjp
    def evolve(x, p, a_steps, bg, extra, theta):
        return forward(x, p, a_steps, bg, extra, theta)[:3]

    def evolve_fwd(x, p, a_steps, bg, extra, theta):
        x, p, counts, _ = forward(x, p, a_steps, bg, extra, theta)
        return (x, p, counts), (x, p, a_steps, bg, extra, theta)

    def evolve_bwd(res, cot):
        # The forward pass is K0 D0 K1 D1 ... D(n-1) Kn: kicks K at positions x_i (the end
        # kick of one step merged with the start kick of the next), drifts D, and painting
        # between each kick and the drift after it. The adjoint runs it backwards,
        # reconstructing every earlier state from the later one, with one force and its
        # vector-Jacobian product per kick.
        x, p, a_steps, bg, extra, theta = res
        x_bar, p_bar, counts_bar = cot
        extra_bar = tuple(jnp.zeros_like(e) for e in extra)
        theta_bar = jax.tree_util.tree_map(jnp.zeros_like, theta)
        n = len(painters)
        zero = jnp.zeros((), dtype=a_steps.dtype)
        factor_vjps, kick0, drift, kick1 = [], [], [], []
        for i in range(n):
            (k0, d, k1), vjp = jax.vjp(lambda a0, a1, bg: _step_factors(bg, a0, a1), a_steps[i], a_steps[i + 1], bg)
            factor_vjps.append(vjp)
            kick0.append(k0.astype(x.dtype))
            drift.append(d.astype(x.dtype))
            kick1.append(k1.astype(x.dtype))
        factor_bars = [[zero, zero, zero] for _ in range(n)]
        a_bar = jnp.zeros_like(a_steps)
        bg_bar = jax.tree_util.tree_map(jnp.zeros_like, bg)

        f, x_add, a_add, nu_add = force_and_vjp(x, kick1[-1] * p_bar, a_steps[-1], bg.nu)
        if nu_add is not None:
            a_bar = a_bar.at[-1].add(a_add)
            bg_bar = bg_bar._replace(nu=jax.tree_util.tree_map(jnp.add, bg_bar.nu, nu_add))
        factor_bars[-1][2] = factor_bars[-1][2] + dot(p_bar, f)
        x_bar = x_bar + x_add
        p = p - kick1[-1] * f
        j = len(counts_bar)
        for i in reversed(range(n)):
            factor_bars[i][1] = factor_bars[i][1] + dot(x_bar, p)
            p_bar = p_bar + drift[i] * x_bar
            x = x - drift[i] * p
            if painters[i] is not None:
                j -= 1
                painted_fn = painted if displace is None else jax.checkpoint(painted)
                xs, painted_vjp = jax.vjp(painted_fn, x, a_steps[i], a_steps[i + 1], theta)
                xs = jax.lax.optimization_barrier(xs)
                # `extra_bar` is the painter's initial carry, so its adjoint adds into it in place.
                fields_bar, (b0, b1, bbg) = painters[i].backward(
                    (blocks(xs), blocks(p)) + extra, (a_steps[i], a_steps[i + 1], bg), counts_bar[j],
                    (jnp.zeros_like(blocks(x)), jnp.zeros_like(blocks(p))) + extra_bar,
                )
                bx, bp, extra_bar = fields_bar[0], fields_bar[1], fields_bar[2:]
                bx, bp, extra_bar = jax.lax.optimization_barrier((bx, bp, extra_bar))
                bx, c0, c1, ctheta = painted_vjp(bx.reshape(x.shape))
                b0, b1 = b0 + c0, b1 + c1
                theta_bar = jax.tree_util.tree_map(jnp.add, theta_bar, ctheta)
                x_bar = x_bar + bx
                p_bar = p_bar + bp.reshape(x.shape)
                a_bar = a_bar.at[i].add(b0).at[i + 1].add(b1)
                bg_bar = jax.tree_util.tree_map(jnp.add, bg_bar, bbg)
                x_bar, p_bar, theta_bar = jax.lax.optimization_barrier((x_bar, p_bar, theta_bar))
            kick = kick0[i] + kick1[i - 1] if i > 0 else kick0[i]
            f, x_add, a_add, nu_add = force_and_vjp(x, kick * p_bar, a_steps[i], bg.nu)
            if nu_add is not None:
                a_bar = a_bar.at[i].add(a_add)
                bg_bar = bg_bar._replace(nu=jax.tree_util.tree_map(jnp.add, bg_bar.nu, nu_add))
            kick_bar = dot(p_bar, f)
            factor_bars[i][0] = factor_bars[i][0] + kick_bar
            if i > 0:
                factor_bars[i - 1][2] = factor_bars[i - 1][2] + kick_bar
            x_bar = x_bar + x_add
            p = p - kick * f
            # Finish this kick's adjoint before reconstructing further back, so the
            # scheduler cannot hold every reconstructed state at once.
            x, p, x_bar, p_bar, extra_bar = jax.lax.optimization_barrier((x, p, x_bar, p_bar, extra_bar))
        for i in range(n):
            b0, b1, bbg = factor_vjps[i](tuple(factor_bars[i]))
            a_bar = a_bar.at[i].add(b0).at[i + 1].add(b1)
            bg_bar = jax.tree_util.tree_map(jnp.add, bg_bar, bbg)
        return x_bar, p_bar, a_bar, bg_bar, extra_bar, theta_bar

    evolve.defvjp(evolve_fwd, evolve_bwd)
    return evolve


# ---------------------------------------------------------------------------
# Private helpers: lightcone painting
# ---------------------------------------------------------------------------


class _Tiling(NamedTuple):
    """Static list of block-replica pairs: lattice block index and replica offset (Mpc)."""

    block: np.ndarray
    offset: np.ndarray
    chunk: int


def _chunk(n: int, n_blocks: int, chunk_particles: int, n_channels: int = 0) -> int:
    """Block-replica pairs per device chunk.

    An image costs about 75 floats in the painter's adjoint plus 12 per weight channel
    (measured on the `pm_shells` gradient), so `K` channels shrink the chunk by
    `6 / (6 + K)` to keep its memory near that of the matter alone.
    """
    if n % n_blocks:
        raise ValueError(f"n_blocks={n_blocks} must divide the lattice size n={n}")
    return max(1, chunk_particles * 6 // ((6 + n_channels) * (n // n_blocks) ** 3))


def _parse_observer(observer: Sequence[float] | None) -> tuple[float, float, float]:
    """Validate and convert `observer` coordinates to a concrete 3-tuple of floats."""
    if observer is None:
        return (0.0, 0.0, 0.0)
    obs = tuple(float(c) for c in observer)
    if len(obs) != 3:
        raise ValueError(f"observer must have 3 coordinates, got {len(obs)}")
    return obs


def _tiling(
    chi_lo: float,
    chi_hi: float,
    box_size: float,
    n_blocks: int,
    margin: float,
    chunk: int,
    *,
    observer: tuple[float, float, float] = (0.0, 0.0, 0.0),
    periodic: bool = True,
) -> _Tiling:
    """Block-replica pairs whose particles can lie between `chi_lo` and `chi_hi` of `observer`.

    Block `b` holds the particles whose lattice sites fill one of `n_blocks^3` sub-cubes;
    their positions stay within `margin` Mpc of it. Pairs are padded to a multiple of
    the chunk, `chunk` or the number of pairs if smaller, with a replica far beyond the
    lightcone. With `periodic=False`, only replica `(0, 0, 0)` (the primary box) is used.
    """
    side = box_size / n_blocks
    b = np.arange(n_blocks)
    reps, near1, far1 = [], [], []
    for obs_a in observer:
        if periodic:
            r_lo = int(math.floor((obs_a - chi_hi - margin) / box_size)) - 1
            r_hi = int(math.ceil((obs_a + chi_hi + margin) / box_size)) + 1
            rep = np.arange(r_lo, r_hi + 1)
        else:
            rep = np.array([0], dtype=np.int64)
        lo1 = (rep[:, None] * box_size + b[None, :] * side - obs_a - margin).ravel()
        hi1 = lo1 + side + 2.0 * margin
        reps.append(rep)
        near1.append(np.maximum(np.maximum(lo1, -hi1), 0.0))
        far1.append(np.maximum(np.abs(lo1), np.abs(hi1)))
    near = np.sqrt(near1[0][:, None, None] ** 2 + near1[1][None, :, None] ** 2 + near1[2][None, None, :] ** 2)
    far = np.sqrt(far1[0][:, None, None] ** 2 + far1[1][None, :, None] ** 2 + far1[2][None, None, :] ** 2)
    keep = np.argwhere((near <= chi_hi) & (far >= chi_lo))
    rep_idx, blk_idx = np.divmod(keep, n_blocks)
    block = (blk_idx[:, 0] * n_blocks + blk_idx[:, 1]) * n_blocks + blk_idx[:, 2]
    offset = np.stack(
        [reps[a][rep_idx[:, a]] * box_size - observer[a] for a in range(3)],
        axis=-1,
    ) if len(block) else np.zeros((0, 3), dtype=np.float64)
    chunk = max(1, min(chunk, len(block)))
    pad = (-len(block)) % chunk
    block = np.concatenate([block, np.zeros(pad, dtype=np.int32)]).astype(np.int32)
    offset = np.concatenate([offset, np.full((pad, 3), 1e3 * (chi_hi + box_size))], axis=0)
    return _Tiling(block=block, offset=offset, chunk=chunk)


def _painted_shells(group: tuple[int, int], n_shells: int, ramp: float) -> tuple[int, int]:
    """Range of shells that particles between the edges `group` reach: with a ramp, one more on each side."""
    lo, hi = group
    return (max(lo - 1, 0), min(hi + 1, n_shells)) if ramp else (lo, hi)


def _join_groups(counts: Sequence[jax.Array], groups: Sequence[tuple[int, int]], n_shells: int, ramp: float) -> jax.Array:
    """Counts of all shells from those painted group by group, far to near."""
    if not ramp:
        return jnp.concatenate(counts[::-1], axis=0)
    out = jnp.zeros((n_shells, *counts[0].shape[1:]), dtype=counts[0].dtype)
    for c, group in zip(counts, groups):
        first, last = _painted_shells(group, n_shells, ramp)
        out = out.at[first:last].add(c)
    return out


def _painter(
    crossing: Callable,
    tiling: _Tiling,
    chi_edges: np.ndarray,
    nside: int,
    channels: Callable | None = None,
    *,
    ramp: float = 0.0,
    group: tuple[int, int] | None = None,
):
    """Paint the lightcone crossings of block-replica pairs onto HEALPix shells.

    Returns `paint(fields, params) -> counts`, with `counts` of shape `(S, npix)` for the
    `S` shells between `chi_edges`. With `group = (lo, hi)`, only images between edges `lo`
    and `hi` are painted, onto the shells `_painted_shells` they reach: a time step paints
    its own stretch of the lightcone, and an image near its boundary gets the same shares of
    the two shells from the step on either side. `fields` is a tuple of `(n_blocks^3, m, c)` particle
    arrays and `crossing(fields_of_one_block, params, block, offset)` returns the `(m, 3)`
    positions, relative to the observer, of that block's images at their lightcone
    crossing and the `(m,)` scale factors there. With `channels`, each image is painted
    with the `K` weights `channels(fields[-1] of its block, params, r, a)` `(m, K)` and
    `counts` has shape `(S, npix, K)`. `paint` has a hand-written reverse-mode adjoint,
    also exposed as `paint.backward(fields, params, counts_bar, fields_bar)`, that
    recomputes each chunk of images instead of storing them and adds the cotangents of
    `fields` to `fields_bar`, so a caller accumulating over several paintings keeps one
    copy.
    """
    centres = ramp_centres(chi_edges, ramp)
    if centres[0] == 0.0:
        centres[0] = -ramp  # no ramp at the observer
    lo, hi = (0, len(chi_edges) - 1) if group is None else group
    first, last = _painted_shells((lo, hi), len(chi_edges) - 1, ramp)
    n_shells = last - first
    npix = 12 * nside * nside
    blocks_np = tiling.block.reshape(-1, tiling.chunk)
    offsets_np = tiling.offset.reshape(-1, tiling.chunk, 3)

    def chunk_weights(gathered, params, block, offset):
        r, a = jax.vmap(crossing, in_axes=(0, None, 0, 0))(gathered, params, block, offset)
        r, a = r.reshape(-1, 3), a.reshape(-1)
        rho = jnp.sqrt(r[:, 0] ** 2 + r[:, 1] ** 2)
        chi = jnp.sqrt(rho**2 + r[:, 2] ** 2)
        shell = jnp.searchsorted(jnp.asarray(chi_edges[lo : hi + 1], dtype=chi.dtype), chi, side="right") - 1
        inside = (shell >= 0) & (shell < hi - lo)
        pix, w = healpix_interp_weights(jnp.arctan2(rho, r[:, 2]), jnp.mod(jnp.arctan2(r[:, 1], r[:, 0]), 2.0 * math.pi), nside)
        shell = shell[:, None]
        if ramp:
            # The nearest ramp, between shells `j - 1` and `j`, sets the shares of the two.
            j = jnp.searchsorted(jnp.asarray(0.5 * (centres[1:] + centres[:-1]), dtype=chi.dtype), chi)
            u = _rise(chi, jnp.asarray(centres, dtype=chi.dtype)[j], ramp)[:, None]
            w, pix = jnp.concatenate([(1.0 - u) * w, u * w], axis=1), jnp.concatenate([pix, pix], axis=1)
            shell = jnp.repeat(jnp.stack([j - 1, j], axis=1), 4, axis=1) - first
        shell = jnp.where(inside[:, None] & (shell >= 0) & (shell < n_shells), shell, n_shells)
        if channels is not None:
            w = w[:, :, None] * channels(gathered[-1].reshape(r.shape[0], -1), params, r, a)[:, None, :]
        return w, (jnp.broadcast_to(shell, pix.shape), pix)

    def pairs(fields):
        return jnp.asarray(blocks_np), jnp.asarray(offsets_np, dtype=fields[0].dtype)

    def forward(fields, params):
        def body(counts, pair):
            block, offset = pair
            w, (shell, pix) = chunk_weights(tuple(f[block] for f in fields), params, block, offset)
            return counts.at[shell.ravel(), pix.ravel()].add(w.reshape(shell.size, *w.shape[2:]), mode="drop"), None

        shape = (n_shells, npix) if channels is None else (n_shells, npix, channels.n)
        counts = jnp.zeros(shape, dtype=fields[0].dtype)
        return jax.lax.scan(body, counts, pairs(fields))[0]

    def backward(fields, params, counts_bar, fields_bar):
        def body(carry, pair):
            fields_bar, params_bar = carry
            block, offset = pair
            gathered = tuple(f[block] for f in fields)
            _, vjp, (shell, pix) = jax.vjp(lambda g, prm: chunk_weights(g, prm, block, offset), gathered, params, has_aux=True)
            w_bar = counts_bar.at[shell, pix].get(mode="fill", fill_value=0.0)
            g_bar, prm_bar = vjp(w_bar)
            fields_bar = tuple(fb.at[block].add(gb) for fb, gb in zip(fields_bar, g_bar))
            return (fields_bar, jax.tree_util.tree_map(jnp.add, params_bar, prm_bar)), None

        init = (tuple(fields_bar), jax.tree_util.tree_map(jnp.zeros_like, params))
        return jax.lax.scan(body, init, pairs(fields))[0]

    @jax.custom_vjp
    def paint(fields, params):
        return forward(fields, params)

    paint.defvjp(
        lambda fields, params: (forward(fields, params), (fields, params)),
        lambda res, bar: backward(*res, bar, tuple(jnp.zeros_like(f) for f in res[0])),
    )
    paint.backward = backward
    return paint


def _counts_to_delta(counts: jax.Array, chi_edges: np.ndarray, n_particles: int, box_size: float, ramp: float = 0.0) -> jax.Array:
    """Convert painted particle counts `(S, npix)` to surface-density contrast."""
    npix = counts.shape[-1]
    density = n_particles / box_size**3
    # The volume below a ramp at `c` is that below a hard edge drawn from the slope of its
    # smoothstep, whose variance is `ramp^2 / 20`: the mean of `x^3` is `c^3 + 3 c ramp^2 / 20`.
    c = ramp_centres(chi_edges, ramp)
    cubed = c**3 + 0.15 * c * ramp**2
    volume = (4.0 * math.pi / npix) * (cubed[1:] - cubed[:-1]) / 3.0
    return counts / jnp.asarray(density * volume, dtype=counts.dtype)[:, None] - 1.0


def _ring_info(ring: jax.Array, nside: int, dtype):
    """Start pixel, pixel count, colatitude and half-pixel shift of HEALPix rings `1 .. 4 nside - 1`."""
    npix = 12 * nside * nside
    north = jnp.where(ring > 2 * nside, 4 * nside - ring, ring)
    cap = north < nside
    tmp = north.astype(dtype) ** 2 * (4.0 / npix)
    theta_cap = jnp.arctan2(jnp.sqrt(tmp * (2.0 - tmp)), 1.0 - tmp)
    theta_belt = jnp.arccos(jnp.clip((2 * nside - north).astype(dtype) * (2.0 / (3.0 * nside)), -1.0, 1.0))
    theta = jnp.where(cap, theta_cap, theta_belt)
    nr = jnp.where(cap, 4 * north, 4 * nside)
    start = jnp.where(cap, 2 * north * (north - 1), 2 * nside * (nside - 1) + (north - nside) * 4 * nside)
    shift = jnp.where(cap, True, ((north - nside) & 1) == 0)
    south = north != ring
    theta = jnp.where(south, math.pi - theta, theta)
    start = jnp.where(south, npix - start - nr, start)
    return start, nr, theta, shift.astype(dtype)


def _ring_neighbours(ring: jax.Array, phi: jax.Array, nside: int):
    """The two pixels of `ring` bracketing longitude `phi`, their linear weights and the ring colatitude."""
    start, nr, theta, shift = _ring_info(ring, nside, phi.dtype)
    t = phi * (nr / (2.0 * math.pi)) - 0.5 * shift
    i1 = jnp.floor(t)
    w1 = (t - i1).astype(phi.dtype)
    i1 = i1.astype(jnp.int32)
    i2 = i1 + 1
    i1 = jnp.where(i1 < 0, i1 + nr, i1)
    i2 = jnp.where(i2 >= nr, i2 - nr, i2)
    return start + i1, start + i2, 1.0 - w1, w1, theta
