"""Joint 3D full-shape galaxy clustering x 2D weak lensing forward model.

Combines 3D redshift-space galaxy clustering multipoles (`P_ell(k)`, `xi_ell(s)`),
2D galaxy-galaxy lensing (`DeltaSigma(R)`, `gamma_t(theta)`), and 3x2pt angular
power spectra (`C_ell^{gg}`, `C_ell^{g kappa}`, `C_ell^{kappa kappa}`) under a
single pure-JAX differentiable parameterization:

- Shared flat w0CDM cosmology (`narcissus.cosmology.theory.Cosmology`)
- Shared Eulerian nonlinear galaxy bias (`b1`, `b2`, `bs2`, `b3nl`)
- Shared intrinsic alignment parameters (`A_IA`, `eta_IA`, optional TATT `A_2`, `b_ta`)
- Optional radial photo-z / spectrophotometric smearing (`sigma_z0`, `f_out`,
  Lorentzian/Gaussian kernel) for SPHEREx x Legacy Surveys (LSx) and high-z
  `sigma_NMAD ~ 0.01` samples, alongside `sigma_z = 0` spectroscopic surveys
  such as DESI.

All distances are in Mpc, wavenumbers in Mpc^-1, 3D power spectra in Mpc^3, and
surface mass densities `DeltaSigma(R)` in comoving Msun / pc^2 (matching
`narcissus.cosmology.theory` Mpc conventions).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Callable, Sequence

import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np
from scipy.optimize import minimize
from scipy.special import jv

from narcissus.cosmology.spectra import _interp_cubic, coevolution_bias, one_loop_pk
from narcissus.cosmology.theory import (
    C_KMS,
    Cosmology,
    _leggauss_cached,
    _sigma_r_sq,
    comoving_distance,
    hubble_e,
    linear_growth,
    linear_matter_power,
    nonlinear_matter_power,
)

# Critical density at z = 0 in (Msun / Mpc^3) / h^2
RHO_CRIT_0_H2 = 2.77536627e11
# Critical density at z = 0 in (Msun / pc^2 / Mpc) / h^2  (1 Mpc^2 = 1e12 pc^2)
RHO_CRIT_0_H2_PC2 = RHO_CRIT_0_H2 * 1e-12
# 4 pi G / c^2 in Mpc / Msun
FOUR_PI_G_OVER_C2_MPC_PER_MSUN = 6.0135376e-19
# Standard NLA normalization C_1 * rho_crit (Bridle & King 2007; Krause+2017)
# @sc [decision:fullshape_clustering.eft_loop_and_ir_resummation]
C1_RHO_CRIT_NLA = 0.0134


# ---------------------------------------------------------------------------
# Shared parameter pytrees
# ---------------------------------------------------------------------------


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class GalaxyBiasParams:
    """Shared Eulerian galaxy bias, EFT counterterms, FoG, and stochasticity.

    Parameters
    ----------
    b1
        Linear Eulerian galaxy bias.
    b2
        Quadratic local bias.
    bs2
        Nonlocal tidal bias (co-evolution prediction: `-4/7 * (b1 - 1)`).
    b3nl
        Third-order nonlocal bias, multiplying `2 b1 sigma_3^2 P_lin` in `P_gg` and
        `sigma_3^2 P_lin` in `P_gm`, with `sigma_3^2` from `cosmology.spectra.sigma3_sq`
        (co-evolution prediction: `32/315 * (b1 - 1)`).
    c0, c2, c4
        3D EFT counterterms in Mpc^2 multiplying `-2 c_ell k^2 mu^ell P_lin(k)`.
    c_gm
        Galaxy-matter counterterm in Mpc^2 multiplying `-c_gm k^2 P_lin(k)`.
    sigma_v
        Comoving Finger-of-God velocity dispersion in Mpc (`sigma_v_phys / (a H)`).
    p_shot
        Residual isotropic shot noise in Mpc^3.
    """

    b1: float | jax.Array = 2.0
    b2: float | jax.Array = 0.0
    bs2: float | jax.Array = 0.0
    b3nl: float | jax.Array = 0.0
    c0: float | jax.Array = 0.0
    c2: float | jax.Array = 0.0
    c4: float | jax.Array = 0.0
    c_gm: float | jax.Array = 0.0
    sigma_v: float | jax.Array = 3.0
    p_shot: float | jax.Array = 0.0

    @classmethod
    def coevolution(
        cls,
        b1: float | jax.Array,
        b2: float | jax.Array = 0.0,
        **kwargs,
    ) -> GalaxyBiasParams:
        """Construct with local-Lagrangian co-evolution relations for `bs2` and `b3nl`."""
        bs2, b3nl = coevolution_bias(b1)
        return cls(b1=b1, b2=b2, bs2=bs2, b3nl=b3nl, **kwargs)

    def tree_flatten(self):
        children = (
            self.b1,
            self.b2,
            self.bs2,
            self.b3nl,
            self.c0,
            self.c2,
            self.c4,
            self.c_gm,
            self.sigma_v,
            self.p_shot,
        )
        return children, None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class IntrinsicAlignmentParams:
    """NLA (and optional TATT-like) intrinsic alignment parameters.

    Follows the Bridle & King (2007) / DES / Euclid NLA convention:
        `A(z) = -A_IA * C1_RHO_CRIT_NLA * (Omega_m / D(z)) * ((1 + z) / (1 + z0_IA))^eta_IA`
    """

    A_IA: float | jax.Array = 0.5
    eta_IA: float | jax.Array = 0.0
    A_2: float | jax.Array = 0.0
    b_ta: float | jax.Array = 0.0
    z0_IA: float = 0.62

    def tree_flatten(self):
        return (self.A_IA, self.eta_IA, self.A_2, self.b_ta), (self.z0_IA,)

    @classmethod
    def tree_unflatten(cls, aux, children):
        (z0_IA,) = aux
        return cls(*children, z0_IA=z0_IA)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class PhotoZSmearingParams:
    """Radial photo-z / spectrophotometric smearing and outlier dilution.

    For a sample with scatter `sigma_z(z) = sigma_z0 * (1 + z)`, the radial
    comoving smearing length is `sigma_chi = (c / H(z)) * sigma_z0 * (1 + z)`.

    The power-spectrum damping factor is:
        `D_pz(k_par) = (1 - f_out)^2 * |W_pz(k_par * sigma_chi)|^2`
    where `W_pz(x)` is either:
      - `"gaussian"`: `exp(-0.5 * x^2)`
      - `"lorentzian"`: `1 / (1 + 0.5 * x^2)`
      - `"double_gaussian"`: `(1 - f_tail) * exp(-0.5 * x^2) + f_tail * exp(-0.5 * (tail_scale * x)^2)`
    """

    sigma_z0: float | jax.Array = 0.0
    f_out: float | jax.Array = 0.0
    f_tail: float | jax.Array = 0.0
    tail_scale: float | jax.Array = 3.0
    kernel: str = "gaussian"

    def tree_flatten(self):
        return (self.sigma_z0, self.f_out, self.f_tail, self.tail_scale), (self.kernel,)

    @classmethod
    def tree_unflatten(cls, aux, children):
        (kernel,) = aux
        return cls(*children, kernel=kernel)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class JointParams:
    """Unified parameter container shared across 3D full-shape and 2D lensing."""

    cosmo: Cosmology
    bias: GalaxyBiasParams = GalaxyBiasParams()
    ia: IntrinsicAlignmentParams = IntrinsicAlignmentParams()
    photoz: PhotoZSmearingParams = PhotoZSmearingParams()
    alpha_par: float | jax.Array | None = None
    alpha_perp: float | jax.Array | None = None

    def tree_flatten(self):
        children = [self.cosmo, self.bias, self.ia, self.photoz]
        has_ap = (self.alpha_par is not None, self.alpha_perp is not None)
        if has_ap[0]:
            children.append(self.alpha_par)
        if has_ap[1]:
            children.append(self.alpha_perp)
        return tuple(children), has_ap

    @classmethod
    def tree_unflatten(cls, aux, children):
        has_par, has_perp = aux
        cosmo, bias, ia, photoz = children[:4]
        idx = 4
        alpha_par = children[idx] if has_par else None
        if has_par:
            idx += 1
        alpha_perp = children[idx] if has_perp else None
        return cls(
            cosmo=cosmo,
            bias=bias,
            ia=ia,
            photoz=photoz,
            alpha_par=alpha_par,
            alpha_perp=alpha_perp,
        )


# ---------------------------------------------------------------------------
# Background, growth rate, sigma_8, and AP scaling
# ---------------------------------------------------------------------------


def growth_rate(cosmo: Cosmology, z: float | jax.Array) -> jax.Array:
    """Linear growth rate `f(z) = d ln D / d ln a = -(1 + z) d ln D / dz` via JAX autodiff."""
    z_arr = jnp.asarray(z)
    dtype = jnp.result_type(z_arr, jnp.asarray(cosmo.omega_m))
    z_arr = z_arr.astype(dtype)

    def _ln_d_scalar(z_s):
        return jnp.log(linear_growth(cosmo, z_s, normalized=False))

    dln_d_dz_fn = jax.grad(_ln_d_scalar)
    if z_arr.ndim == 0:
        return -(1.0 + z_arr) * dln_d_dz_fn(z_arr)
    return -(1.0 + z_arr) * jax.vmap(dln_d_dz_fn)(z_arr)


def sigma8_z(
    cosmo: Cosmology,
    z: float | jax.Array = 0.0,
    *,
    matter_type: str = "total",
) -> jax.Array:
    """RMS linear matter fluctuation in 8 Mpc/h spheres at redshift `z`."""
    z_arr = jnp.asarray(z)
    dtype = jnp.result_type(z_arr, jnp.asarray(cosmo.omega_m))
    k_grid = jnp.geomspace(1e-4, 50.0, 512, dtype=dtype)
    r8 = jnp.asarray(8.0, dtype=dtype) / jnp.asarray(cosmo.h, dtype=dtype)
    pk = linear_matter_power(cosmo, k_grid, z_arr, matter_type=matter_type)
    if z_arr.ndim == 0:
        return jnp.sqrt(_sigma_r_sq(k_grid, pk, r8))
    return jnp.sqrt(jax.vmap(lambda p: _sigma_r_sq(k_grid, p, r8))(pk))


def fsigma8(
    cosmo: Cosmology,
    z: float | jax.Array,
    *,
    matter_type: str = "cb",
) -> jax.Array:
    """Redshift-space distortion amplitude `f(z) * sigma_8(z)`."""
    return growth_rate(cosmo, z) * sigma8_z(cosmo, z, matter_type=matter_type)


def s8_parameter(cosmo: Cosmology, alpha: float = 0.5) -> jax.Array:
    """Lensing amplitude parameter `S_8 = sigma_8(0) * (Omega_m / 0.3)^alpha`."""
    s8_0 = (
        jnp.asarray(cosmo.sigma_8)
        if cosmo.sigma_8 is not None
        else sigma8_z(cosmo, 0.0, matter_type="total")
    )
    om = jnp.asarray(cosmo.omega_m, dtype=s8_0.dtype)
    return s8_0 * (om / 0.3) ** alpha


def ap_scaling_factors(
    cosmo: Cosmology,
    fiducial_cosmo: Cosmology,
    z_eff: float | jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Alcock-Paczynski dilation parameters `(alpha_par, alpha_perp)` in Mpc units.

    Defined so that `k_par_true = k_par_obs / alpha_par` and
    `k_perp_true = k_perp_obs / alpha_perp`, i.e.:
        `alpha_perp = D_M(z) / D_M_fid(z)`
        `alpha_par  = H_fid(z) / H(z)`
    """
    z = jnp.asarray(z_eff)
    dm = comoving_distance(cosmo, z)
    dm_fid = comoving_distance(fiducial_cosmo, z)
    h_z = jnp.asarray(cosmo.h) * hubble_e(cosmo, z)
    h_z_fid = jnp.asarray(fiducial_cosmo.h) * hubble_e(fiducial_cosmo, z)
    alpha_perp = dm / dm_fid
    alpha_par = h_z_fid / h_z
    return alpha_par, alpha_perp


def photoz_radial_damping(
    k_par: jax.Array,
    z_eff: float | jax.Array,
    cosmo: Cosmology,
    photoz: PhotoZSmearingParams,
) -> jax.Array:
    """Power-spectrum radial damping factor `D_pz(k_par)` for photo-z / spec-z samples.

    Returns 1 identically when `sigma_z0 == 0` and `f_out == 0`.
    """
    dtype = jnp.result_type(k_par, jnp.asarray(cosmo.omega_m), jnp.asarray(photoz.sigma_z0))
    k_par = jnp.asarray(k_par, dtype=dtype)
    z = jnp.asarray(z_eff, dtype=dtype)
    sigma_z0 = jnp.asarray(photoz.sigma_z0, dtype=dtype)
    f_out = jnp.asarray(photoz.f_out, dtype=dtype)
    # Comoving radial smearing length sigma_chi = (c / H(z)) * sigma_z0 * (1 + z) [Mpc]
    h_z_kms_mpc = 100.0 * jnp.asarray(cosmo.h, dtype=dtype) * hubble_e(cosmo, z)
    sigma_chi = (jnp.asarray(C_KMS, dtype=dtype) / h_z_kms_mpc) * sigma_z0 * (1.0 + z)
    x = k_par * sigma_chi
    x2 = x * x

    if photoz.kernel == "gaussian":
        w = jnp.exp(-0.5 * x2)
    elif photoz.kernel == "lorentzian":
        w = 1.0 / (1.0 + 0.5 * x2)
    elif photoz.kernel == "double_gaussian":
        f_tail = jnp.asarray(photoz.f_tail, dtype=dtype)
        s_tail = jnp.asarray(photoz.tail_scale, dtype=dtype)
        w = (1.0 - f_tail) * jnp.exp(-0.5 * x2) + f_tail * jnp.exp(-0.5 * (s_tail * x) ** 2)
    else:
        raise ValueError(
            f"Unknown photo-z kernel={photoz.kernel!r}; expected 'gaussian', "
            "'lorentzian', or 'double_gaussian'."
        )
    return ((1.0 - f_out) * w) ** 2


# ---------------------------------------------------------------------------
# Shared 1-loop Eulerian galaxy bias expansion (pure JAX)
# ---------------------------------------------------------------------------

# Wavenumbers [Mpc^-1] of the one-loop templates, fine enough to interpolate the BAO
_LOOP_K = np.geomspace(1e-4, 100.0, 480)


def _loop_templates(cosmo: Cosmology, k: jax.Array, z: float | jax.Array, matter_type: str) -> dict[str, jax.Array]:
    """One-loop bias templates of `cosmology.spectra.one_loop_pk` at `k` (any shape) and redshift `z`, in Mpc^3.

    They are computed from the linear power at `z` itself, so they include its growth.
    """
    pk_lin = linear_matter_power(cosmo, jnp.asarray(_LOOP_K), z, matter_type=matter_type)
    templates = one_loop_pk(_LOOP_K, pk_lin, ("d1d2", "d2d2", "d1s2", "d2s2", "s2s2", "sigma3"))
    ln_k = jnp.log(jnp.clip(k, _LOOP_K[0], _LOOP_K[-1]))
    return {name: _interp_cubic(ln_k, np.log(_LOOP_K), t) for name, t in templates.items()}


def _loop_gm(b: GalaxyBiasParams, t: dict[str, jax.Array]) -> jax.Array:
    """One-loop bias terms of `P_gm`, from the templates `t`."""
    return 0.5 * b.b2 * t["d1d2"] + 0.5 * b.bs2 * t["d1s2"] + b.b3nl * t["sigma3"]


def _loop_gg(b: GalaxyBiasParams, t: dict[str, jax.Array]) -> jax.Array:
    """One-loop bias terms of `P_gg`, from the templates `t`."""
    return (
        2.0 * b.b1 * _loop_gm(b, t)
        + 0.25 * (b.b2 * b.b2) * t["d2d2"]
        + 0.5 * b.b2 * b.bs2 * t["d2s2"]
        + 0.25 * (b.bs2 * b.bs2) * t["s2s2"]
    )


def galaxy_matter_power_3d(
    params: JointParams,
    k: jax.Array,
    z: float | jax.Array,
    *,
    matter_type: str = "total",
    nonlinear_bias: bool = True,
) -> jax.Array:
    """Real-space galaxy-matter cross power spectrum `P_gm(k, z)` in Mpc^3.

    Uses shared `(b1, b2, bs2, b3nl, c_gm)` and `Cosmology`.
    """
    k = jnp.asarray(k)
    dtype = jnp.result_type(k, jnp.asarray(params.cosmo.omega_m))
    k = k.astype(dtype)
    pk_nl = nonlinear_matter_power(params.cosmo, k, z, nonlinear=True, matter_type=matter_type)
    b = params.bias
    pk_lin = linear_matter_power(params.cosmo, k, z, matter_type=matter_type)
    p_gm = b.b1 * pk_nl - b.c_gm * (k * k) * pk_lin
    if nonlinear_bias:
        p_gm = p_gm + _loop_gm(b, _loop_templates(params.cosmo, k, z, matter_type))
    return p_gm


def galaxy_auto_power_3d(
    params: JointParams,
    k: jax.Array,
    z: float | jax.Array,
    *,
    matter_type: str = "cb",
    nonlinear_bias: bool = True,
) -> jax.Array:
    """Real-space galaxy auto power spectrum `P_gg(k, z)` in Mpc^3."""
    k = jnp.asarray(k)
    dtype = jnp.result_type(k, jnp.asarray(params.cosmo.omega_m))
    k = k.astype(dtype)
    pk_nl = nonlinear_matter_power(params.cosmo, k, z, nonlinear=True, matter_type=matter_type)
    b = params.bias
    p_gg = (b.b1 * b.b1) * pk_nl
    if nonlinear_bias:
        p_gg = p_gg + _loop_gg(b, _loop_templates(params.cosmo, k, z, matter_type))
    return p_gg


# ---------------------------------------------------------------------------
# 3D full-shape multipoles P_ell(k) and xi_ell(s)
# ---------------------------------------------------------------------------


def _legendre_poly(ell: int, mu: jax.Array) -> jax.Array:
    if ell == 0:
        return jnp.ones_like(mu)
    if ell == 2:
        return 0.5 * (3.0 * mu * mu - 1.0)
    if ell == 4:
        mu2 = mu * mu
        return 0.125 * (35.0 * mu2 * mu2 - 30.0 * mu2 + 3.0)
    raise ValueError(f"Unsupported multipole ell={ell}; expected 0, 2, or 4.")


def pk_2d_redshift_space(
    params: JointParams,
    k: jax.Array,
    mu: jax.Array,
    z_eff: float | jax.Array,
    *,
    matter_type: str = "cb",
    nonlinear_bias: bool = True,
    fog_model: str = "lorentzian",
    k_grid: jax.Array | None = None,
    pk_gg_grid: jax.Array | None = None,
    pk_gm_grid: jax.Array | None = None,
    pk_mm_grid: jax.Array | None = None,
    pk_lin_grid: jax.Array | None = None,
) -> jax.Array:
    """Anisotropic redshift-space galaxy power spectrum `P_s(k, mu; z_eff)` in Mpc^3.

    Combines nonlinear matter & 1-loop bias (`b1, b2, bs2, b3nl`), Kaiser RSD
    (`f(z)`), Finger-of-God damping (`sigma_v`), EFT counterterms (`c0, c2, c4`),
    radial photo-z smearing (`params.photoz`), and residual shot noise (`p_shot`).
    """
    k = jnp.asarray(k)
    mu = jnp.asarray(mu)
    dtype = jnp.result_type(k, mu, jnp.asarray(params.cosmo.omega_m))
    k = k.astype(dtype)
    mu = mu.astype(dtype)

    f_z = growth_rate(params.cosmo, z_eff).astype(dtype)
    b = params.bias

    if k_grid is not None:
        ln_kg = jnp.log(k_grid)
        ln_k = jnp.log(jnp.clip(k, k_grid[0], k_grid[-1]))
        p_gg = jnp.interp(ln_k, ln_kg, pk_gg_grid)
        p_gm = jnp.interp(ln_k, ln_kg, pk_gm_grid)
        p_mm = jnp.interp(ln_k, ln_kg, pk_mm_grid)
        p_lin = jnp.interp(ln_k, ln_kg, pk_lin_grid)
    else:
        p_gg = galaxy_auto_power_3d(
            params, k.ravel(), z_eff, matter_type=matter_type, nonlinear_bias=nonlinear_bias
        ).reshape(k.shape)
        p_gm = galaxy_matter_power_3d(
            params, k.ravel(), z_eff, matter_type=matter_type, nonlinear_bias=nonlinear_bias
        ).reshape(k.shape)
        p_mm = nonlinear_matter_power(
            params.cosmo, k.ravel(), z_eff, nonlinear=True, matter_type=matter_type
        ).reshape(k.shape)
        p_lin = linear_matter_power(
            params.cosmo, k.ravel(), z_eff, matter_type=matter_type
        ).reshape(k.shape)

    mu2 = mu * mu
    mu4 = mu2 * mu2
    k_par = k * mu

    # FoG damping
    x_fog = k_par * jnp.asarray(b.sigma_v, dtype=dtype)
    if fog_model == "lorentzian":
        d_fog = 1.0 / ((1.0 + 0.5 * x_fog * x_fog) ** 2)
    elif fog_model == "gaussian":
        d_fog = jnp.exp(-(x_fog * x_fog))
    else:
        raise ValueError(f"Unknown fog_model={fog_model!r}; expected 'lorentzian' or 'gaussian'.")

    # Radial photo-z smearing + outlier dilution
    d_pz = photoz_radial_damping(k_par, z_eff, params.cosmo, params.photoz)

    p_kaiser_nl = p_gg + 2.0 * f_z * mu2 * p_gm + (f_z * f_z) * mu4 * p_mm
    p_ct = -2.0 * (b.c0 + b.c2 * mu2 + b.c4 * mu4) * (k * k) * p_lin
    return (p_kaiser_nl * d_fog + p_ct) * d_pz + b.p_shot


def pk_multipoles_3d(
    params: JointParams,
    k: jax.Array,
    z_eff: float | jax.Array,
    *,
    fiducial_cosmo: Cosmology | None = None,
    ells: Sequence[int] = (0, 2, 4),
    matter_type: str = "cb",
    nonlinear_bias: bool = True,
    fog_model: str = "lorentzian",
    n_mu: int = 16,
    pk_multipole_fn: Callable | None = None,
) -> dict[int, jax.Array]:
    """3D redshift-space galaxy power spectrum multipoles `P_ell(k)` in Mpc^3.

    Includes exact Alcock-Paczynski projection from `params.cosmo` vs
    `fiducial_cosmo` (or explicit `params.alpha_par`, `params.alpha_perp`).
    If `pk_multipole_fn` is provided (e.g. from `narcissus.fullshape.eft`), it
    is called directly as `pk_multipole_fn(params, k, z_eff, ells)`.
    """
    if pk_multipole_fn is not None:
        return pk_multipole_fn(params, k, z_eff, ells)

    k = jnp.asarray(k)
    dtype = jnp.result_type(k, jnp.asarray(params.cosmo.omega_m))
    k = k.astype(dtype)

    if params.alpha_par is not None and params.alpha_perp is not None:
        alpha_par = jnp.asarray(params.alpha_par, dtype=dtype)
        alpha_perp = jnp.asarray(params.alpha_perp, dtype=dtype)
    elif fiducial_cosmo is not None:
        alpha_par, alpha_perp = ap_scaling_factors(params.cosmo, fiducial_cosmo, z_eff)
        alpha_par = alpha_par.astype(dtype)
        alpha_perp = alpha_perp.astype(dtype)
    else:
        alpha_par = jnp.asarray(1.0, dtype=dtype)
        alpha_perp = jnp.asarray(1.0, dtype=dtype)

    # Precompute isotropic 1D spectra on a dense log-k grid covering AP-stretched k'
    k_lo = jnp.maximum(jnp.min(k) * 0.4, jnp.asarray(5e-4, dtype=dtype))
    k_hi = jnp.minimum(jnp.max(k) * 2.5, jnp.asarray(10.0, dtype=dtype))
    k_grid = jnp.geomspace(k_lo, k_hi, 384, dtype=dtype)
    pk_gg_grid = galaxy_auto_power_3d(
        params, k_grid, z_eff, matter_type=matter_type, nonlinear_bias=nonlinear_bias
    )
    pk_gm_grid = galaxy_matter_power_3d(
        params, k_grid, z_eff, matter_type=matter_type, nonlinear_bias=nonlinear_bias
    )
    pk_mm_grid = nonlinear_matter_power(
        params.cosmo, k_grid, z_eff, nonlinear=True, matter_type=matter_type
    )
    pk_lin_grid = linear_matter_power(params.cosmo, k_grid, z_eff, matter_type=matter_type)

    # Gauss-Legendre on mu in [0, 1] (even multipoles are symmetric in mu)
    u_mu, w_mu = _leggauss_cached(n_mu)
    mu = 0.5 * (jnp.asarray(u_mu, dtype=dtype) + 1.0)  # (n_mu,)
    wmu = 0.5 * jnp.asarray(w_mu, dtype=dtype)  # (n_mu,), sums to 1

    # Exact AP coordinate map: k'(k, mu), mu'(mu)
    f_ap = alpha_perp / alpha_par
    mu2 = mu * mu
    stretch = jnp.sqrt(1.0 + mu2 * (f_ap * f_ap - 1.0))  # (n_mu,)
    k_prime = (k[:, None] / alpha_perp) * stretch[None, :]  # (nk, n_mu)
    mu_prime = jnp.broadcast_to((mu * f_ap / stretch)[None, :], k_prime.shape)

    pk_2d = pk_2d_redshift_space(
        params,
        k_prime,
        mu_prime,
        z_eff,
        matter_type=matter_type,
        nonlinear_bias=nonlinear_bias,
        fog_model=fog_model,
        k_grid=k_grid,
        pk_gg_grid=pk_gg_grid,
        pk_gm_grid=pk_gm_grid,
        pk_mm_grid=pk_mm_grid,
        pk_lin_grid=pk_lin_grid,
    )  # (nk, n_mu)

    ap_vol = 1.0 / (alpha_perp * alpha_perp * alpha_par)
    out: dict[int, jax.Array] = {}
    for ell in ells:
        leg = _legendre_poly(ell, mu)  # (n_mu,)
        out[int(ell)] = ap_vol * (2 * ell + 1) * jnp.sum(pk_2d * (leg * wmu)[None, :], axis=1)
    return out


def _spherical_bessel_j(ell: int, x: jax.Array) -> jax.Array:
    """Exact differentiable spherical Bessel function `j_ell(x)` for ell in (0, 2, 4)."""
    x_safe = jnp.where(jnp.abs(x) < 1e-3, 1.0, x)
    x2 = x * x
    s = jnp.sin(x_safe)
    c = jnp.cos(x_safe)
    if ell == 0:
        exact = s / x_safe
        taylor = 1.0 - x2 / 6.0 + (x2 * x2) / 120.0
        return jnp.where(jnp.abs(x) < 1e-3, taylor, exact)
    if ell == 2:
        exact = ((3.0 / (x_safe**3)) - 1.0 / x_safe) * s - (3.0 / (x_safe**2)) * c
        taylor = x2 / 15.0 - (x2 * x2) / 210.0
        return jnp.where(jnp.abs(x) < 1e-2, taylor, exact)
    if ell == 4:
        x3 = x_safe**3
        x4 = x_safe**4
        exact = (
            ((105.0 / x4 - 45.0 / (x_safe * x_safe) + 1.0) * s
             + (10.0 / x_safe - 105.0 / x3) * c)
            / x_safe
        )
        taylor = (x2 * x2) / 945.0
        return jnp.where(jnp.abs(x) < 5e-2, taylor, exact)
    raise ValueError(f"Unsupported spherical Bessel ell={ell}; expected 0, 2, or 4.")


def xi_multipoles_from_pk(
    k: jax.Array,
    pk_ells: dict[int, jax.Array],
    s: jax.Array,
    *,
    ells: Sequence[int] | None = None,
    k_damp: float | None = 1.0,
) -> dict[int, jax.Array]:
    """Configuration-space multipoles `xi_ell(s)` via spherical Bessel transform.

    Computes:
        `xi_ell(s) = (i^ell / (2 pi^2)) int dk k^2 P_ell(k) j_ell(k s) exp(-(k/k_damp)^2)`
    using trapezoidal integration in `ln k` so it is pure JAX and differentiable.
    """
    k = jnp.asarray(k)
    s = jnp.asarray(s)
    dtype = jnp.result_type(k, s)
    k = k.astype(dtype)
    s = s.astype(dtype)
    ln_k = jnp.log(k)

    damp = jnp.exp(-((k / k_damp) ** 2)) if k_damp is not None else jnp.ones_like(k)
    ks = s[:, None] * k[None, :]  # (ns, nk)
    use_ells = tuple(pk_ells.keys()) if ells is None else tuple(ells)

    out: dict[int, jax.Array] = {}
    for ell in use_ells:
        sign = 1.0 if (ell // 2) % 2 == 0 else -1.0  # i^ell for even ell
        jl = _spherical_bessel_j(int(ell), ks)  # (ns, nk)
        integrand = (k**3 * pk_ells[int(ell)] * damp)[None, :] * jl
        out[int(ell)] = (sign / (2.0 * math.pi * math.pi)) * jnp.trapezoid(integrand, ln_k, axis=1)
    return out


# ---------------------------------------------------------------------------
# 2D weak lensing: DeltaSigma(R), gamma_t(theta), and 3x2pt C_ell
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _hankel_j2_grid(
    R_tuple: tuple[float, ...],
    k_min: float = 1e-4,
    k_max: float = 30.0,
    n_k: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute `(k_grid, J_2(k R))` on a dense log-k grid for exact `DeltaSigma(R)`."""
    k_grid = np.geomspace(k_min, k_max, n_k)
    R_arr = np.asarray(R_tuple, dtype=np.float64)
    j2 = jv(2, R_arr[:, None] * k_grid[None, :])
    return k_grid, j2


def delta_sigma(
    params: JointParams,
    R: Sequence[float] | np.ndarray | jax.Array,
    z_lens: float | jax.Array,
    *,
    matter_type: str = "total",
    nonlinear_bias: bool = True,
    k_min: float = 1e-4,
    k_max: float = 30.0,
    n_k: int = 512,
) -> jax.Array:
    """Comoving excess surface mass density `DeltaSigma(R)` in `Msun / pc^2`.

    Uses the shared `Cosmology` and `GalaxyBiasParams` (`b1, b2, bs2, b3nl, c_gm`):
        `DeltaSigma(R) = rho_m0 * int_0^inf (dk k / 2pi) P_gm(k, z_lens) J_2(k R)`
    with `R` in comoving Mpc and `rho_m0 = Omega_m * rho_crit,0` in `Msun / pc^2 / Mpc`.
    """
    R_np = np.asarray(R, dtype=np.float64)
    k_np, j2_np = _hankel_j2_grid(tuple(R_np.tolist()), k_min=k_min, k_max=k_max, n_k=n_k)

    dtype = jnp.result_type(jnp.asarray(params.cosmo.omega_m), jnp.asarray(params.bias.b1))
    k_grid = jnp.asarray(k_np, dtype=dtype)
    ln_k = jnp.log(k_grid)
    j2 = jnp.asarray(j2_np, dtype=dtype)

    p_gm = galaxy_matter_power_3d(
        params,
        k_grid,
        z_lens,
        matter_type=matter_type,
        nonlinear_bias=nonlinear_bias,
    )  # (nk,)
    h = jnp.asarray(params.cosmo.h, dtype=dtype)
    om = jnp.asarray(params.cosmo.omega_m, dtype=dtype)
    rho_m0 = om * jnp.asarray(RHO_CRIT_0_H2_PC2, dtype=dtype) * (h * h)  # Msun / pc^2 / Mpc

    # int (dk k / 2pi) P_gm(k) J_2(k R) = int (d ln k) (k^2 / 2pi) P_gm(k) J_2(k R)
    integrand = ((k_grid * k_grid) / (2.0 * math.pi) * p_gm)[None, :] * j2
    return rho_m0 * jnp.trapezoid(integrand, ln_k, axis=1)


def mean_inv_sigma_crit(
    cosmo: Cosmology,
    z_lens: float | jax.Array,
    z_src: jax.Array,
    nz_src: jax.Array,
) -> jax.Array:
    """Comoving mean inverse critical surface density `<Sigma_crit^{-1}>(z_l)` in `pc^2 / Msun`.

    Consistent with comoving `DeltaSigma(R)` in `Msun / pc^2` so that
    `gamma_t(theta) = <Sigma_crit^{-1}> * DeltaSigma(chi(z_l) * theta)`.
    """
    z_src = jnp.asarray(z_src)
    nz_src = jnp.asarray(nz_src)
    dtype = jnp.result_type(z_src, nz_src, jnp.asarray(cosmo.omega_m))
    z_src = z_src.astype(dtype)
    nz_src = nz_src.astype(dtype)
    z_l = jnp.asarray(z_lens, dtype=dtype)

    norm = jnp.trapezoid(nz_src, z_src)
    p_zs = nz_src / jnp.maximum(norm, 1e-30)

    chi_l = comoving_distance(cosmo, z_l)
    chi_s = comoving_distance(cosmo, z_src)
    geom = jnp.where(z_src > z_l, (chi_s - chi_l) / jnp.maximum(chi_s, 1e-12), 0.0)
    mean_geom = jnp.trapezoid(p_zs * geom, z_src)

    # (4 pi G / c^2) [Mpc / Msun] * (1 + z_l) * chi_l [Mpc] * mean_geom -> Mpc^2 / Msun
    # Convert Mpc^2 / Msun to pc^2 / Msun by multiplying by 1e12
    inv_sc_mpc2 = (
        jnp.asarray(FOUR_PI_G_OVER_C2_MPC_PER_MSUN, dtype=dtype)
        * (1.0 + z_l)
        * chi_l
        * mean_geom
    )
    return inv_sc_mpc2 * 1e12


def nla_ia_amplitude(
    cosmo: Cosmology,
    ia: IntrinsicAlignmentParams,
    z: ArrayLike,
) -> jax.Array:
    """NLA intrinsic alignment kernel amplitude `A_IA(z)` (dimensionless)."""
    z = jnp.asarray(z)
    dtype = jnp.result_type(z, jnp.asarray(cosmo.omega_m), jnp.asarray(ia.A_IA))
    z = z.astype(dtype)
    om = jnp.asarray(cosmo.omega_m, dtype=dtype)
    d_z = linear_growth(cosmo, z, normalized=True).astype(dtype)
    z_fac = ((1.0 + z) / (1.0 + ia.z0_IA)) ** jnp.asarray(ia.eta_IA, dtype=dtype)
    return -jnp.asarray(ia.A_IA, dtype=dtype) * jnp.asarray(C1_RHO_CRIT_NLA, dtype=dtype) * (om / d_z) * z_fac


def lensing_efficiency_kernel(
    cosmo: Cosmology,
    z_grid: ArrayLike,
    nz_src: ArrayLike,
) -> jax.Array:
    """Weak-lensing efficiency kernel `W_kappa(z)` in `Mpc^-1` (as a function of `chi`).

    Satisfies `C_ell^{kappa kappa} = int dchi (W_kappa(chi)^2 / chi^2) P_mm((ell+0.5)/chi, z)`
    where `W_kappa(chi) = (3/2) Omega_m (H0/c)^2 (1+z) chi g(chi)`.
    """
    z_grid = jnp.asarray(z_grid)
    nz_src = jnp.asarray(nz_src)
    dtype = jnp.result_type(z_grid, nz_src, jnp.asarray(cosmo.omega_m))
    z_grid = z_grid.astype(dtype)
    nz_src = nz_src.astype(dtype)

    p_z = nz_src / jnp.maximum(jnp.trapezoid(nz_src, z_grid), 1e-30)
    chi = comoving_distance(cosmo, z_grid)  # (nz,)
    # Lensing ratio g(z_i) = int_{z_i}^{z_max} dz' p(z') (chi(z') - chi(z_i)) / chi(z')
    chi_i = chi[:, None]
    chi_j = chi[None, :]
    ratio = jnp.where(chi_j > chi_i, (chi_j - chi_i) / jnp.maximum(chi_j, 1e-12), 0.0)
    g_chi = jnp.trapezoid(ratio * p_z[None, :], z_grid, axis=1)

    h0_over_c = (100.0 * jnp.asarray(cosmo.h, dtype=dtype)) / jnp.asarray(C_KMS, dtype=dtype)
    om = jnp.asarray(cosmo.omega_m, dtype=dtype)
    return 1.5 * om * (h0_over_c * h0_over_c) * (1.0 + z_grid) * chi * g_chi


def cl_3x2pt(
    params: JointParams,
    ell: ArrayLike,
    z_grid: ArrayLike,
    nz_lens: ArrayLike,
    nz_src: ArrayLike,
    *,
    include_ia: bool = True,
    nonlinear_bias: bool = True,
) -> dict[str, jax.Array]:
    """Limber 3x2pt angular power spectra (`C_ell^{gg}`, `C_ell^{g kappa}`, `C_ell^{kappa kappa}`).

    Shares `Cosmology`, `GalaxyBiasParams` (`b1, b2, bs2, b3nl, c_gm`), and
    `IntrinsicAlignmentParams` (`A_IA, eta_IA`) with the 3D full-shape model.

    Parameters
    ----------
    params
        Joint cosmology, galaxy bias, and IA parameters.
    ell
        Angular multipoles, shape `(n_ell,)`.
    z_grid
        Redshift integration grid, shape `(n_z,)`, strictly positive (`z > 0`).
    nz_lens, nz_src
        Lens and source redshift distributions on `z_grid`, shape `(n_z,)` or
        `(n_bins, n_z)`. For 1D inputs, returns 1D arrays of shape `(n_ell,)`.
    """
    ell = jnp.asarray(ell)
    z_grid = jnp.asarray(z_grid)
    nz_lens = jnp.asarray(nz_lens)
    nz_src = jnp.asarray(nz_src)
    dtype = jnp.result_type(ell, z_grid, jnp.asarray(params.cosmo.omega_m))
    ell = ell.astype(dtype)
    z_grid = z_grid.astype(dtype)

    single_lens = nz_lens.ndim == 1
    single_src = nz_src.ndim == 1
    nzl_2d = nz_lens[None, :] if single_lens else nz_lens.astype(dtype)
    nzs_2d = nz_src[None, :] if single_src else nz_src.astype(dtype)

    chi = comoving_distance(params.cosmo, z_grid)  # (nz,)
    h_over_c = (100.0 * jnp.asarray(params.cosmo.h, dtype=dtype) * hubble_e(params.cosmo, z_grid)) / jnp.asarray(
        C_KMS, dtype=dtype
    )  # (nz,) in Mpc^-1; dchi/dz = 1 / h_over_c

    # Galaxy radial kernels W_g(chi) = p_lens(z) * (H(z)/c) [Mpc^-1]
    norm_l = jnp.maximum(jnp.trapezoid(nzl_2d, z_grid, axis=1)[:, None], 1e-30)
    p_l = nzl_2d / norm_l
    w_g = p_l * h_over_c[None, :]  # (n_l, nz)

    # Lensing + IA radial kernels W_L(chi) = W_kappa(chi) + W_I(chi)
    w_k = jax.vmap(lambda nz_s: lensing_efficiency_kernel(params.cosmo, z_grid, nz_s))(nzs_2d)
    if include_ia:
        norm_s = jnp.maximum(jnp.trapezoid(nzs_2d, z_grid, axis=1)[:, None], 1e-30)
        p_s = nzs_2d / norm_s
        a_ia_z = nla_ia_amplitude(params.cosmo, params.ia, z_grid)  # (nz,)
        w_i = a_ia_z[None, :] * p_s * h_over_c[None, :]
        w_tot = w_k + w_i
    else:
        w_tot = w_k

    # Limber wavenumber k(z, ell) = (ell + 0.5) / chi(z)
    k_ze = (ell[None, :] + 0.5) / jnp.maximum(chi[:, None], 1e-6)  # (nz, nell)

    # Evaluate P_mm(k, z) and P_gg / P_gm at the effective lens redshift scaled by D(z)^2
    # for speed & exactness: exact nonlinear P_mm(k, z) at every z, plus 1-loop bias at z_eff
    pk_mm_tot = nonlinear_matter_power(params.cosmo, k_ze, z_grid, nonlinear=True, matter_type="total")
    pk_mm_cb = nonlinear_matter_power(params.cosmo, k_ze, z_grid, nonlinear=True, matter_type="cb")
    pk_lin_cb = linear_matter_power(params.cosmo, k_ze, z_grid, matter_type="cb")

    b = params.bias
    p_gg_ze = (b.b1 * b.b1) * pk_mm_cb
    p_gm_ze = b.b1 * pk_mm_tot - b.c_gm * (k_ze * k_ze) * pk_lin_cb

    if nonlinear_bias:
        # Compute the 1-loop templates at the mean lens redshift and scale by (D(z)/D(z_ref))^4
        z_ref = jnp.trapezoid(z_grid * p_l[0], z_grid)
        d_z = linear_growth(params.cosmo, z_grid, normalized=True).astype(dtype)
        d_ref = linear_growth(params.cosmo, z_ref, normalized=True).astype(dtype)
        growth4 = (d_z / jnp.maximum(d_ref, 1e-12)) ** 4  # (nz,)

        templates = _loop_templates(params.cosmo, k_ze, z_ref, "cb")
        p_gg_ze = p_gg_ze + growth4[:, None] * _loop_gg(b, templates)
        p_gm_ze = p_gm_ze + growth4[:, None] * _loop_gm(b, templates)

    # Integration measure: dchi / chi^2 = dz / (h_over_c * chi^2) with trapezoidal weights
    measure = 1.0 / (h_over_c * jnp.maximum(chi * chi, 1e-12))  # (nz,)
    dz_w = jnp.zeros_like(z_grid)
    dz = z_grid[1:] - z_grid[:-1]
    dz_w = dz_w.at[:-1].add(0.5 * dz).at[1:].add(0.5 * dz)
    w_measure = measure * dz_w

    c_gg = jnp.einsum("iz,jz,z,ze->ije", w_g, w_g, w_measure, p_gg_ze)
    c_gk = jnp.einsum("iz,az,z,ze->iae", w_g, w_tot, w_measure, p_gm_ze)
    c_kk = jnp.einsum("az,bz,z,ze->abe", w_tot, w_tot, w_measure, pk_mm_tot)

    if single_lens and single_src:
        return {"gg": c_gg[0, 0], "gk": c_gk[0, 0], "kk": c_kk[0, 0]}
    if single_lens:
        return {"gg": c_gg[0, 0], "gk": c_gk[0], "kk": c_kk}
    if single_src:
        return {"gg": c_gg, "gk": c_gk[:, 0], "kk": c_kk[0, 0]}
    return {"gg": c_gg, "gk": c_gk, "kk": c_kk}


def gamma_t_theta(
    params: JointParams,
    theta_arcmin: Sequence[float] | ArrayLike,
    z_grid: ArrayLike,
    nz_lens: ArrayLike,
    nz_src: ArrayLike,
    *,
    include_ia: bool = True,
    nonlinear_bias: bool = True,
    ell_min: float = 5.0,
    ell_max: float = 1.5e4,
    n_ell: int = 256,
) -> jax.Array:
    """Tangential shear `gamma_t(theta)` via Hankel transform of `C_ell^{g kappa} + C_ell^{g I}`."""
    theta_rad = np.asarray(theta_arcmin, dtype=np.float64) * (math.pi / (180.0 * 60.0))
    ell_np = np.geomspace(ell_min, ell_max, n_ell)
    j2_np = jv(2, theta_rad[:, None] * ell_np[None, :])

    dtype = jnp.result_type(jnp.asarray(params.cosmo.omega_m), jnp.asarray(params.bias.b1))
    ell_j = jnp.asarray(ell_np, dtype=dtype)
    j2_j = jnp.asarray(j2_np, dtype=dtype)
    ln_ell = jnp.log(ell_j)

    cls = cl_3x2pt(
        params,
        ell_j,
        z_grid,
        nz_lens,
        nz_src,
        include_ia=include_ia,
        nonlinear_bias=nonlinear_bias,
    )
    c_gk = cls["gk"]  # (n_ell,)
    integrand = ((ell_j * ell_j) / (2.0 * math.pi) * c_gk)[None, :] * j2_j
    return jnp.trapezoid(integrand, ln_ell, axis=1)


# ---------------------------------------------------------------------------
# Analytic Gaussian covariances & 3D x 2D cross-covariance
# ---------------------------------------------------------------------------


def cov_pk_multipoles_3d(
    params: JointParams,
    k_bins: np.ndarray | jax.Array,
    dk: float | np.ndarray | jax.Array,
    z_eff: float,
    nbar_3d: float,
    v_eff: float,
    *,
    ells: Sequence[int] = (0, 2, 4),
    matter_type: str = "cb",
    nonlinear_bias: bool = True,
    fog_model: str = "lorentzian",
    n_mu: int = 24,
) -> np.ndarray:
    """Analytic Gaussian 3D multipole covariance `C_{ell1 ell2}(k_i, k_j)` (Grieb+2016).

    Ordering of the output `(n_ell * n_k, n_ell * n_k)` matrix is
    `[P_{ell_0}(k), P_{ell_1}(k), ...]`.
    """
    k_arr = np.asarray(k_bins, dtype=np.float64)
    dk_arr = np.broadcast_to(np.asarray(dk, dtype=np.float64), k_arr.shape)
    nk = k_arr.size
    nell = len(ells)

    u_mu, w_mu = np.polynomial.legendre.leggauss(n_mu)
    mu = 0.5 * (u_mu + 1.0)  # [0, 1]
    wmu = 0.5 * w_mu  # sums to 1

    # Evaluate P_s(k, mu)
    k_2d = jnp.asarray(np.broadcast_to(k_arr[:, None], (nk, n_mu)))
    mu_2d = jnp.asarray(np.broadcast_to(mu[None, :], (nk, n_mu)))
    pk_2d = np.asarray(
        pk_2d_redshift_space(
            params,
            k_2d,
            mu_2d,
            z_eff,
            matter_type=matter_type,
            nonlinear_bias=nonlinear_bias,
            fog_model=fog_model,
        ),
        dtype=np.float64,
    )
    ptot_sq = (pk_2d + 1.0 / float(nbar_3d)) ** 2  # (nk, n_mu)

    # Mode count per k-shell: N_k = V_eff * k^2 * dk / (2 pi^2)
    n_modes = float(v_eff) * (k_arr**2) * dk_arr / (2.0 * math.pi * math.pi)
    legs = [np.asarray(_legendre_poly(int(ell), jnp.asarray(mu)), dtype=np.float64) for ell in ells]

    cov = np.zeros((nell * nk, nell * nk), dtype=np.float64)
    for a, ell1 in enumerate(ells):
        for b, ell2 in enumerate(ells):
            # 2 * (2 ell1 + 1) * (2 ell2 + 1) / N_k * int_0^1 dmu L_ell1 L_ell2 (P_s + 1/n)^2
            mu_int = np.sum(ptot_sq * (legs[a] * legs[b] * wmu)[None, :], axis=1)
            diag_ab = 2.0 * (2 * ell1 + 1) * (2 * ell2 + 1) * mu_int / n_modes
            cov[a * nk : (a + 1) * nk, b * nk : (b + 1) * nk] = np.diag(diag_ab)
    return cov


def cov_delta_sigma(
    params: JointParams,
    R_bins: Sequence[float] | np.ndarray,
    z_lens: float,
    z_src: np.ndarray,
    nz_src: np.ndarray,
    *,
    area_deg2: float,
    l_par_mpc: float,
    nbar_lens_3d: float,
    n_src_arcmin2: float,
    sigma_e: float = 0.26,
    nonlinear_bias: bool = True,
    n_k: int = 512,
) -> np.ndarray:
    """Analytic Gaussian covariance for `DeltaSigma(R)` in `(Msun / pc^2)^2` (Singh+2017)."""
    R_arr = np.asarray(R_bins, dtype=np.float64)
    k_np, j2_np = _hankel_j2_grid(tuple(R_arr.tolist()), k_min=1e-4, k_max=30.0, n_k=n_k)
    ln_k = np.log(k_np)
    k_j = jnp.asarray(k_np)

    chi_l = float(comoving_distance(params.cosmo, z_lens))
    omega_sr = float(area_deg2) * (math.pi / 180.0) ** 2
    a_ov = omega_sr * (chi_l**2)  # Mpc^2

    p_gg = np.asarray(
        galaxy_auto_power_3d(params, k_j, z_lens, matter_type="cb", nonlinear_bias=nonlinear_bias),
        dtype=np.float64,
    )
    p_gm = np.asarray(
        galaxy_matter_power_3d(params, k_j, z_lens, matter_type="total", nonlinear_bias=nonlinear_bias),
        dtype=np.float64,
    )

    h = float(params.cosmo.h)
    om = float(params.cosmo.omega_m)
    rho_m0 = om * RHO_CRIT_0_H2_PC2 * (h * h)  # Msun / pc^2 / Mpc

    # 2D projected lens power: P_gg^{2D}(k_perp) = (P_gg^{3D} + 1/nbar_3d) / L_par [Mpc^2]
    p_gg_2d = (p_gg + 1.0 / float(nbar_lens_3d)) / float(l_par_mpc)
    # 2D cross power: P_{g Sigma}^{2D}(k_perp) = rho_m0 * P_gm(k_perp) [Msun/pc^2 * Mpc^2]
    p_g_sig_2d = rho_m0 * p_gm

    # 2D surface-density auto power: Sigma_crit^2 * chi_l^2 * (C_ell^{kk} + sigma_e^2 / n_s_sr)
    inv_sc = float(mean_inv_sigma_crit(params.cosmo, z_lens, jnp.asarray(z_src), jnp.asarray(nz_src)))
    sigma_crit = 1.0 / max(inv_sc, 1e-30)  # Msun / pc^2
    n_s_sr = float(n_src_arcmin2) * (180.0 * 60.0 / math.pi) ** 2
    ell_k = np.maximum(k_np * chi_l, 2.0)

    z_grid_kk = jnp.linspace(0.02, float(np.max(z_src)), 64)
    nz_s_interp = jnp.interp(z_grid_kk, jnp.asarray(z_src), jnp.asarray(nz_src))
    c_kk = np.asarray(
        cl_3x2pt(
            params,
            jnp.asarray(ell_k),
            z_grid_kk,
            nz_s_interp,
            nz_s_interp,
            include_ia=False,
            nonlinear_bias=False,
        )["kk"],
        dtype=np.float64,
    )
    p_sig_sig_2d = (sigma_crit**2) * (chi_l**2) * (c_kk + (sigma_e**2) / n_s_sr)

    # Cov[DeltaSigma(R_i), DeltaSigma(R_j)] = (1 / A_ov) int (dk k / 2pi) J_2(k R_i) J_2(k R_j) [P_{gS}^2 + P_{gg}^{2D} P_{SS}^{2D}]
    kernel = (p_g_sig_2d**2 + p_gg_2d * p_sig_sig_2d) * (k_np**2) / (2.0 * math.pi)
    integrand = j2_np[:, None, :] * j2_np[None, :, :] * kernel[None, None, :]
    return np.trapezoid(integrand, ln_k, axis=2) / a_ov


def cov_cross_pk3d_delta_sigma(
    params: JointParams,
    k_bins: np.ndarray | jax.Array,
    dk: float | np.ndarray | jax.Array,
    R_bins: Sequence[float] | np.ndarray,
    z_eff: float,
    *,
    v_3d: float,
    v_ov: float,
    nbar_3d: float,
    ells: Sequence[int] = (0, 2, 4),
    nonlinear_bias: bool = True,
) -> np.ndarray:
    """Analytic 3D `P_ell(k)` x 2D `DeltaSigma(R)` cross-covariance in `Mpc^3 * (Msun / pc^2)`.

    Derived from Wick's theorem on the overlapping volume `v_ov <= v_3d`: only
    the transverse (`k_par = 0`, `mu = 0`) modes of the 3D galaxy field correlate
    with the 2D lensing convergence, so the correlation scales as `sqrt(pi / (k L_par))`
    and is proportional to `L_ell(0) = (1, -1/2, 3/8)` for `ell = (0, 2, 4)`.
    """
    k_arr = np.asarray(k_bins, dtype=np.float64)
    dk_arr = np.broadcast_to(np.asarray(dk, dtype=np.float64), k_arr.shape)
    R_arr = np.asarray(R_bins, dtype=np.float64)
    nk = k_arr.size
    nr = R_arr.size
    nell = len(ells)

    k_j = jnp.asarray(k_arr)
    # Transverse (mu = 0) galaxy auto power spectrum + shot noise
    p_gg_mu0 = np.asarray(
        galaxy_auto_power_3d(params, k_j, z_eff, matter_type="cb", nonlinear_bias=nonlinear_bias),
        dtype=np.float64,
    )
    # Note: outlier dilution (1 - f_out)^2 applies even at k_par = 0
    f_out = float(params.photoz.f_out)
    p_gg_mu0_eff = p_gg_mu0 * ((1.0 - f_out) ** 2) + 1.0 / float(nbar_3d)

    p_gm = np.asarray(
        galaxy_matter_power_3d(params, k_j, z_eff, matter_type="total", nonlinear_bias=nonlinear_bias),
        dtype=np.float64,
    )
    h = float(params.cosmo.h)
    om = float(params.cosmo.omega_m)
    rho_m0 = om * RHO_CRIT_0_H2_PC2 * (h * h)  # Msun / pc^2 / Mpc
    p_g_sig = rho_m0 * p_gm * (1.0 - f_out)

    n_modes = float(v_3d) * (k_arr**2) * dk_arr / (2.0 * math.pi * math.pi)
    f_ov = float(v_ov) / float(v_3d)
    j2 = jv(2, k_arr[:, None] * R_arr[None, :])  # (nk, nr)

    # Integral over the k_i shell: (k_i * dk_i / (2 pi)) * J_2(k_i R_j)
    shell_2d = (k_arr * dk_arr / (2.0 * math.pi))[:, None] * j2  # (nk, nr)
    base = (2.0 * f_ov / n_modes)[:, None] * shell_2d * (p_gg_mu0_eff * p_g_sig)[:, None]

    cov_cross = np.zeros((nell * nk, nr), dtype=np.float64)
    for a, ell in enumerate(ells):
        l_zero = float(_legendre_poly(int(ell), jnp.asarray(0.0)))
        cov_cross[a * nk : (a + 1) * nk, :] = (2 * ell + 1) * l_zero * base
    return cov_cross


def cov_3x2pt_knox(
    cls: dict[str, np.ndarray | jax.Array],
    ell: np.ndarray | jax.Array,
    d_ell: np.ndarray | jax.Array,
    *,
    f_sky: float,
    n_lens_arcmin2: float,
    n_src_arcmin2: float,
    sigma_e: float = 0.26,
) -> np.ndarray:
    """Gaussian Knox covariance for single-bin 3x2pt `(C_ell^{gg}, C_ell^{gk}, C_ell^{kk})`."""
    ell_arr = np.asarray(ell, dtype=np.float64)
    dell_arr = np.broadcast_to(np.asarray(d_ell, dtype=np.float64), ell_arr.shape)
    ne = ell_arr.size

    sr_per_arcmin2 = (math.pi / (180.0 * 60.0)) ** 2
    n_g = 1.0 / (float(n_lens_arcmin2) / sr_per_arcmin2)
    n_k = (float(sigma_e) ** 2) / (float(n_src_arcmin2) / sr_per_arcmin2)

    c_gg = np.asarray(cls["gg"], dtype=np.float64) + n_g
    c_gk = np.asarray(cls["gk"], dtype=np.float64)
    c_kk = np.asarray(cls["kk"], dtype=np.float64) + n_k

    pref = 1.0 / ((2.0 * ell_arr + 1.0) * dell_arr * float(f_sky))
    cov = np.zeros((3 * ne, 3 * ne), dtype=np.float64)

    # Blocks: 0=gg, 1=gk, 2=kk
    cov[0:ne, 0:ne] = np.diag(pref * 2.0 * c_gg * c_gg)
    cov[ne : 2 * ne, ne : 2 * ne] = np.diag(pref * (c_gg * c_kk + c_gk * c_gk))
    cov[2 * ne : 3 * ne, 2 * ne : 3 * ne] = np.diag(pref * 2.0 * c_kk * c_kk)

    c_gg_gk = np.diag(pref * 2.0 * c_gg * c_gk)
    c_gg_kk = np.diag(pref * 2.0 * c_gk * c_gk)
    c_gk_kk = np.diag(pref * 2.0 * c_gk * c_kk)

    cov[0:ne, ne : 2 * ne] = c_gg_gk
    cov[ne : 2 * ne, 0:ne] = c_gg_gk
    cov[0:ne, 2 * ne : 3 * ne] = c_gg_kk
    cov[2 * ne : 3 * ne, 0:ne] = c_gg_kk
    cov[ne : 2 * ne, 2 * ne : 3 * ne] = c_gk_kk
    cov[2 * ne : 3 * ne, ne : 2 * ne] = c_gk_kk
    return cov


def assemble_joint_covariance(
    cov_3d: np.ndarray,
    cov_2d: np.ndarray,
    cov_cross: np.ndarray | None = None,
) -> np.ndarray:
    """Assemble symmetric block covariance `[[C_3D, C_cross], [C_cross^T, C_2D]]`."""
    n3 = cov_3d.shape[0]
    n2 = cov_2d.shape[0]
    cov = np.zeros((n3 + n2, n3 + n2), dtype=np.float64)
    cov[:n3, :n3] = cov_3d
    cov[n3:, n3:] = cov_2d
    if cov_cross is not None:
        if cov_cross.shape != (n3, n2):
            raise ValueError(
                f"cov_cross shape {cov_cross.shape} does not match ({n3}, {n2})."
            )
        cov[:n3, n3:] = cov_cross
        cov[n3:, :n3] = cov_cross.T
    return 0.5 * (cov + cov.T)


# ---------------------------------------------------------------------------
# Joint likelihood, Fisher matrix, MAP optimization, and MCMC
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParameterSpec:
    """Specification of free parameters for Fisher / MAP / MCMC inference.

    Attributes
    ----------
    names
        Ordered names of the free parameters.
    fiducial
        Fiducial parameter values, shape `(n_params,)`.
    prior_sigma
        Optional Gaussian prior standard deviations (use `np.inf` for flat prior).
    bounds
        Optional `(low, high)` bounds per parameter.
    unpack_fn
        Pure-JAX callable `(theta: jax.Array) -> JointParams`.
    """

    names: tuple[str, ...]
    fiducial: np.ndarray
    unpack_fn: Callable[[jax.Array], JointParams]
    prior_sigma: np.ndarray | None = None
    bounds: tuple[tuple[float, float], ...] | None = None


def gaussian_log_likelihood(
    data: jax.Array,
    model: jax.Array,
    cov_inv: jax.Array,
) -> jax.Array:
    """Gaussian log-likelihood `-0.5 * (d - m)^T C^{-1} (d - m)` (up to constant)."""
    diff = data - model
    return -0.5 * jnp.einsum("i,ij,j->", diff, cov_inv, diff)


def fisher_matrix(
    theory_fn: Callable[[jax.Array], jax.Array],
    theta_fid: np.ndarray | jax.Array,
    cov: np.ndarray,
    *,
    prior_sigma: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact JAX Fisher matrix `F = J^T C^{-1} J + Sigma_prior^{-1}` and Jacobian `J`.

    Uses `jax.jacfwd` for machine-precision derivatives with respect to all
    cosmology, bias, IA, and photo-z parameters.
    """
    theta_j = jnp.asarray(theta_fid, dtype=jnp.float64)
    jac = np.asarray(jax.jacfwd(theory_fn)(theta_j), dtype=np.float64)  # (n_data, n_param)
    cov_inv_jac = np.linalg.solve(np.asarray(cov, dtype=np.float64), jac)
    fisher = jac.T @ cov_inv_jac
    if prior_sigma is not None:
        ps = np.asarray(prior_sigma, dtype=np.float64)
        inv_var = np.where(np.isfinite(ps) & (ps > 0.0), 1.0 / (ps * ps), 0.0)
        fisher = fisher + np.diag(inv_var)
    fisher = 0.5 * (fisher + fisher.T)
    return fisher, jac


def marginalized_errors(fisher: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(sigma_marg, cov_param)` from a Fisher matrix."""
    cov_param = np.linalg.inv(fisher)
    cov_param = 0.5 * (cov_param + cov_param.T)
    return np.sqrt(np.maximum(np.diag(cov_param), 0.0)), cov_param


def fit_map_lbfgs(
    theory_fn: Callable[[jax.Array], jax.Array],
    data: np.ndarray,
    cov: np.ndarray,
    spec: ParameterSpec,
    *,
    theta_init: np.ndarray | None = None,
    maxiter: int = 200,
) -> dict[str, object]:
    """Maximum-a-posteriori fit using L-BFGS-B with exact JAX gradients."""
    data_j = jnp.asarray(data, dtype=jnp.float64)
    cov_inv_j = jnp.asarray(np.linalg.inv(cov), dtype=jnp.float64)
    fid_j = jnp.asarray(spec.fiducial, dtype=jnp.float64)
    if spec.prior_sigma is not None:
        ps = np.asarray(spec.prior_sigma, dtype=np.float64)
        inv_pvar = jnp.asarray(np.where(np.isfinite(ps) & (ps > 0.0), 1.0 / (ps * ps), 0.0))
    else:
        inv_pvar = jnp.zeros_like(fid_j)

    @jax.jit
    def neg_log_post(theta):
        model = theory_fn(theta)
        diff = data_j - model
        chi2 = jnp.einsum("i,ij,j->", diff, cov_inv_j, diff)
        prior = jnp.sum(inv_pvar * (theta - fid_j) ** 2)
        return 0.5 * (chi2 + prior)

    val_and_grad = jax.jit(jax.value_and_grad(neg_log_post))

    def _obj(x):
        v, g = val_and_grad(jnp.asarray(x, dtype=jnp.float64))
        return float(v), np.asarray(g, dtype=np.float64)

    x0 = np.asarray(spec.fiducial if theta_init is None else theta_init, dtype=np.float64)
    res = minimize(_obj, x0, method="L-BFGS-B", jac=True, bounds=spec.bounds, options={"maxiter": maxiter})
    theta_best = np.asarray(res.x, dtype=np.float64)
    model_best = np.asarray(theory_fn(jnp.asarray(theta_best, dtype=jnp.float64)), dtype=np.float64)
    diff = data - model_best
    chi2 = float(diff @ np.linalg.solve(cov, diff))
    return {
        "theta": theta_best,
        "names": spec.names,
        "model": model_best,
        "chi2": chi2,
        "dof": int(data.size - theta_best.size),
        "success": bool(res.success),
        "message": str(res.message),
    }


def run_mh_mcmc(
    theory_fn: Callable[[jax.Array], jax.Array],
    data: np.ndarray,
    cov: np.ndarray,
    spec: ParameterSpec,
    *,
    proposal_cov: np.ndarray | None = None,
    n_steps: int = 4000,
    burn_in: int = 1000,
    step_scale: float | None = None,
    seed: int = 0,
) -> dict[str, object]:
    """Fisher-preconditioned Metropolis-Hastings MCMC sampler for joint posteriors."""
    data_j = jnp.asarray(data, dtype=jnp.float64)
    cov_inv_j = jnp.asarray(np.linalg.inv(cov), dtype=jnp.float64)
    fid_j = jnp.asarray(spec.fiducial, dtype=jnp.float64)
    if spec.prior_sigma is not None:
        ps = np.asarray(spec.prior_sigma, dtype=np.float64)
        inv_pvar = jnp.asarray(np.where(np.isfinite(ps) & (ps > 0.0), 1.0 / (ps * ps), 0.0))
    else:
        inv_pvar = jnp.zeros_like(fid_j)

    @jax.jit
    def log_post(theta):
        model = theory_fn(theta)
        diff = data_j - model
        chi2 = jnp.einsum("i,ij,j->", diff, cov_inv_j, diff)
        prior = jnp.sum(inv_pvar * (theta - fid_j) ** 2)
        return -0.5 * (chi2 + prior)

    n_dim = spec.fiducial.size
    if proposal_cov is None:
        f_mat, _ = fisher_matrix(theory_fn, spec.fiducial, cov, prior_sigma=spec.prior_sigma)
        _, proposal_cov = marginalized_errors(f_mat)
    scale = (2.38 / math.sqrt(n_dim)) if step_scale is None else float(step_scale)
    chol = np.linalg.cholesky(proposal_cov + 1e-12 * np.eye(n_dim)) * scale

    rng = np.random.default_rng(seed)
    theta_cur = np.asarray(spec.fiducial, dtype=np.float64).copy()
    lp_cur = float(log_post(jnp.asarray(theta_cur)))

    samples = np.empty((n_steps, n_dim), dtype=np.float64)
    log_probs = np.empty(n_steps, dtype=np.float64)
    accepted = 0

    for i in range(n_steps):
        theta_prop = theta_cur + chol @ rng.standard_normal(n_dim)
        in_bounds = True
        if spec.bounds is not None:
            for j, (lo, hi) in enumerate(spec.bounds):
                if theta_prop[j] < lo or theta_prop[j] > hi:
                    in_bounds = False
                    break
        if in_bounds:
            lp_prop = float(log_post(jnp.asarray(theta_prop)))
            if math.isfinite(lp_prop) and math.log(rng.random()) < (lp_prop - lp_cur):
                theta_cur = theta_prop
                lp_cur = lp_prop
                accepted += 1
        samples[i] = theta_cur
        log_probs[i] = lp_cur

    chain = samples[burn_in:]
    return {
        "samples": chain,
        "log_prob": log_probs[burn_in:],
        "mean": np.mean(chain, axis=0),
        "std": np.std(chain, axis=0, ddof=1),
        "acceptance_rate": accepted / float(n_steps),
        "names": spec.names,
    }
