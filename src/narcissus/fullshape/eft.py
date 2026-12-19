"""Pure-JAX differentiable 1-loop EFTofLSS redshift-space galaxy clustering.

Implements:
- 1-loop Eulerian EFTofLSS redshift-space galaxy power spectrum `P_g(k, mu)`
  via FFTLog (Simonovic et al. 2018; Aviles et al. 2021; Noriega et al. 2022,
  arXiv:2208.02791), with full bias basis `(b1, b2, bs2, b3nl)`, counterterms
  `(c0, c2, c4, ctilde)`, and stochastic terms `(P_shot, a0, a2)`.
- Differentiable Hamann et al. (2010) DST-I wiggle/no-wiggle split and
  Baldauf et al. (2015) / Ivanov & Sibiryakov (2018) IR resummation.
- Exact Alcock-Paczynski `(alpha_par, alpha_perp)` multipole projection
  `P_ell(k)` for `ell = 0, 2, 4`.
- Differentiable FFTLog spherical Hankel transform `P_ell(k) -> xi_ell(s)`
  and projected correlation function `w_p(r_p)`.
- End-to-end differentiable bridge from `narcissus.cosmology.theory.Cosmology`.

Units
-----
Core EFT functions (`eft_loop_table`, `eft_pk_mu`, `eft_multipoles`,
`pk_to_xi_multipoles`, `xi_to_wp`) operate in consistent spectroscopic
clustering units: `k` in `h / Mpc`, `P(k)` in `(Mpc / h)^3`, and `s`, `r_p`,
`pi_max` in `Mpc / h`. The high-level wrappers (`eft_multipoles_from_cosmology`,
`eft_xi_from_cosmology`) convert automatically from `narcissus.cosmology.theory` (`Mpc`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gamma as _scipy_gamma

from narcissus.cosmology.spectra import sigma3_sq
from narcissus.cosmology.theory import (
    Cosmology,
    comoving_distance,
    hubble_e,
    linear_growth,
    linear_matter_power,
)


# ---------------------------------------------------------------------------
# Parameter containers (JAX pytrees)
# ---------------------------------------------------------------------------


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class EFTParams:
    """1-loop EFTofLSS galaxy bias, counterterm, and stochastic parameters.

    Follows the McDonald & Roy (2009) / Saito et al. (2014) / FOLPS-nu
    (Noriega et al. 2022, arXiv:2208.02791) basis:

    - Bias: `b1`, `b2`, `bs2`, `b3nl` [`b3nl` multiplies `2 b1 sigma_3^2 P_lin` in
      `P_gg` and `sigma_3^2 P_lin` in `P_g theta`; `sigma_3^2` from `cosmology.spectra.sigma3_sq`]
    - Counterterms: `c0`, `c2`, `c4` [in `(Mpc/h)^2`, multiplying
      `(c0 + c2*mu^2 + c4*mu^4) * k^2 * P_lin(k)`] and NLO counterterm
      `ctilde` [multiplying `ctilde * (mu*k*f0)^4 * (sigma2_w)^2 * P_Kaiser`]
    - Stochastic: `P_shot` [fiducial `1/n_bar` in `(Mpc/h)^3`], `a0`
      [dimensionless shot-noise amplitude], `a2` [in `(Mpc/h)^2`, multiplying
      `(k*mu)^2`], combined as `P_shot * (a0 + a2 * (k*mu)^2)`.
    """

    b1: float | jax.Array = 2.0
    b2: float | jax.Array = 0.0
    bs2: float | jax.Array = 0.0
    b3nl: float | jax.Array = 0.0
    c0: float | jax.Array = 0.0
    c2: float | jax.Array = 0.0
    c4: float | jax.Array = 0.0
    ctilde: float | jax.Array = 0.0
    P_shot: float | jax.Array = 0.0
    a0: float | jax.Array = 1.0
    a2: float | jax.Array = 0.0

    def tree_flatten(self):
        children = (
            self.b1,
            self.b2,
            self.bs2,
            self.b3nl,
            self.c0,
            self.c2,
            self.c4,
            self.ctilde,
            self.P_shot,
            self.a0,
            self.a2,
        )
        return children, None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class EFTLoopTable:
    """Precomputed cosmology-dependent 1-loop EFT spectra on a log-k grid.

    Separating the cosmology-dependent 1-loop FFTLog evaluation from the fast
    nuisance/AP evaluation allows rapid likelihood sampling over `(b_i, c_i,
    a_i, alpha_par, alpha_perp)` while remaining fully differentiable through
    both stages.
    """

    k_out: jax.Array
    f0: jax.Array
    # Stacked (25, nk) arrays for wiggle and no-wiggle 1-loop components:
    # [0] pkl, [1] fk_ratio, [2] Ploop_dd, [3] Ploop_dt, [4] Ploop_tt,
    # [5] Pb1b2, [6] Pb1bs2, [7] Pb22, [8] Pb2bs2, [9] Pb2s2,
    # [10] sigma23pkl, [11] Pb2t, [12] Pbs2t,
    # [13] I1udd_1, [14] I2uud_1, [15] I2uud_2, [16] I3uuu_2, [17] I3uuu_3,
    # [18] I2uudd_1D, [19] I2uudd_2D, [20] I3uuud_2D, [21] I3uuud_3D,
    # [22] I4uuuu_2D, [23] I4uuuu_3D, [24] I4uuuu_4D
    table_wiggle: jax.Array
    table_nw: jax.Array
    sigma2w: jax.Array
    sigma2w_nw: jax.Array
    Sigma2: jax.Array
    deltaSigma2: jax.Array

    def tree_flatten(self):
        return (
            self.k_out,
            self.f0,
            self.table_wiggle,
            self.table_nw,
            self.sigma2w,
            self.sigma2w_nw,
            self.Sigma2,
            self.deltaSigma2,
        ), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


# ---------------------------------------------------------------------------
# Pure-JAX differentiable numerical primitives
# ---------------------------------------------------------------------------


@lru_cache(maxsize=32)
def _leggauss_cached(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.polynomial.legendre.leggauss(n)


def _legendre_poly(ell: int, mu: jax.Array) -> jax.Array:
    """Legendre polynomial `L_ell(mu)` for `ell in {0, 2, 4}`."""
    if ell == 0:
        return jnp.ones_like(mu)
    if ell == 2:
        return 0.5 * (3.0 * mu * mu - 1.0)
    if ell == 4:
        mu2 = mu * mu
        return 0.125 * (35.0 * mu2 * mu2 - 30.0 * mu2 + 3.0)
    raise ValueError(f"Unsupported multipole ell={ell}; expected 0, 2, or 4.")


def _spherical_j0(x: jax.Array) -> jax.Array:
    """Differentiable spherical Bessel function `j_0(x) = sin(x)/x`."""
    small = jnp.abs(x) < 1e-3
    x_safe = jnp.where(small, 1.0, x)
    x2 = x * x
    taylor = 1.0 - x2 / 6.0 + (x2 * x2) / 120.0
    exact = jnp.sin(x_safe) / x_safe
    return jnp.where(small, taylor, exact)


def _spherical_j2(x: jax.Array) -> jax.Array:
    """Differentiable spherical Bessel function `j_2(x)`."""
    small = jnp.abs(x) < 1e-3
    x_safe = jnp.where(small, 1.0, x)
    x2 = x * x
    taylor = x2 / 15.0 - (x2 * x2) / 210.0 + (x2 * x2 * x2) / 7560.0
    inv_x = 1.0 / x_safe
    inv_x2 = inv_x * inv_x
    exact = (3.0 * inv_x2 - 1.0) * inv_x * jnp.sin(x_safe) - 3.0 * inv_x2 * jnp.cos(x_safe)
    return jnp.where(small, taylor, exact)


def _cubic_spline_eval(
    x_eval: jax.Array, x_grid: jax.Array, y_grid: jax.Array
) -> jax.Array:
    """Differentiable natural cubic spline interpolation.

    Parameters
    ----------
    x_eval
        Query coordinates, arbitrary shape `(...)`.
    x_grid
        Strictly increasing 1D knot locations, shape `(n,)`.
    y_grid
        Values at `x_grid`, shape `(..., n)` (last axis matches `x_grid`).

    Returns
    -------
    Interpolated values of shape `(*y_grid.shape[:-1], *x_eval.shape)`.
    """
    x_grid = jnp.asarray(x_grid)
    y_grid = jnp.asarray(y_grid)
    x_eval = jnp.asarray(x_eval)
    dtype = jnp.result_type(x_grid, y_grid, x_eval)
    x_grid = x_grid.astype(dtype)
    y_grid = y_grid.astype(dtype)
    x_eval = x_eval.astype(dtype)

    n = x_grid.shape[0]
    batch_shape = y_grid.shape[:-1]
    y_2d = y_grid.reshape(-1, n)  # (B, n)
    eval_shape = x_eval.shape
    xe_1d = x_eval.reshape(-1)  # (M,)

    h = jnp.diff(x_grid)  # (n-1,)
    # Natural cubic spline tridiagonal system for interior second derivatives M_1..M_{n-2}
    m_int = n - 2
    dl = jnp.concatenate([jnp.zeros((1,), dtype=dtype), h[1:-1]])
    d = 2.0 * (h[:-1] + h[1:])
    du = jnp.concatenate([h[1:-1], jnp.zeros((1,), dtype=dtype)])

    dy = jnp.diff(y_2d, axis=-1) / h[None, :]  # (B, n-1)
    rhs = 6.0 * (dy[:, 1:] - dy[:, :-1])  # (B, n-2)
    # tridiagonal_solve expects (m_int, B)
    M_int = jax.lax.linalg.tridiagonal_solve(dl, d, du, rhs.T).T  # (B, n-2)
    zeros_b = jnp.zeros((y_2d.shape[0], 1), dtype=dtype)
    M = jnp.concatenate([zeros_b, M_int, zeros_b], axis=-1)  # (B, n)

    idx = jnp.clip(jnp.searchsorted(x_grid, xe_1d, side="right") - 1, 0, n - 2)
    x0 = x_grid[idx]
    hi = h[idx]
    t = (xe_1d - x0) / hi
    u = 1.0 - t

    y0 = y_2d[:, idx]
    y1 = y_2d[:, idx + 1]
    M0 = M[:, idx]
    M1 = M[:, idx + 1]

    vals = (
        u[None, :] * y0
        + t[None, :] * y1
        + (hi * hi / 6.0)[None, :] * ((u**3 - u)[None, :] * M0 + (t**3 - t)[None, :] * M1)
    )
    return vals.reshape(batch_shape + eval_shape)


def _dst1_ortho(x: jax.Array) -> jax.Array:
    """Exact orthonormal Discrete Sine Transform Type-I (self-inverse) in JAX.

    Matches `scipy.fft.dst(x, type=1, norm="ortho")` to machine precision.
    """
    n = x.shape[-1]
    zero = jnp.zeros(x.shape[:-1] + (1,), dtype=x.dtype)
    odd_ext = jnp.concatenate([zero, x, zero, -x[..., ::-1]], axis=-1)
    spec = jnp.fft.rfft(odd_ext, axis=-1)
    scale = -1.0 / math.sqrt(2.0 * (n + 1))
    return jnp.imag(spec[..., 1 : n + 1]) * scale


def _trapz(y: jax.Array, x: jax.Array, axis: int = -1) -> jax.Array:
    """Composite trapezoidal rule along `axis`."""
    dx = jnp.diff(x)
    y_left = jnp.take(y, jnp.arange(y.shape[axis] - 1), axis=axis)
    y_right = jnp.take(y, jnp.arange(1, y.shape[axis]), axis=axis)
    shape = [1] * y.ndim
    shape[axis] = dx.shape[0]
    return jnp.sum(0.5 * (y_left + y_right) * dx.reshape(shape), axis=axis)


def _extrapolate_pk_loglog(
    k: jax.Array,
    pk: jax.Array,
    k_target: jax.Array,
) -> jax.Array:
    """Differentiable cubic-spline interpolation in log-log with power-law tails."""
    log_k = jnp.log(k)
    eps = jnp.finfo(pk.dtype).tiny
    pk_safe = jnp.where(pk > eps, pk, eps)
    log_pk = jnp.log(pk_safe)
    log_kt = jnp.log(k_target)

    # Interior cubic spline in (ln k, ln P)
    log_kt_clamped = jnp.clip(log_kt, log_k[0], log_k[-1])
    log_pk_int = _cubic_spline_eval(log_kt_clamped, log_k, log_pk)

    # Endpoint power-law slopes from first/last 4 points (robust & smooth)
    slope_lo = (log_pk[3] - log_pk[0]) / (log_k[3] - log_k[0])
    slope_hi = (log_pk[-1] - log_pk[-4]) / (log_k[-1] - log_k[-4])

    log_pk_lo = log_pk[0] + slope_lo * (log_kt - log_k[0])
    log_pk_hi = log_pk[-1] + slope_hi * (log_kt - log_k[-1])

    log_pk_out = jnp.where(
        log_kt < log_k[0],
        log_pk_lo,
        jnp.where(log_kt > log_k[-1], log_pk_hi, log_pk_int),
    )
    return jnp.exp(log_pk_out)


# ---------------------------------------------------------------------------
# Wiggle / no-wiggle split (Hamann et al. 2010 / FOLPS-nu DST-I method)
# ---------------------------------------------------------------------------


def split_wiggle_nowiggle(
    k: jax.Array,
    pk: jax.Array,
    *,
    h_ref: float = 0.6736,
    n_dst: int = 2**16,
    mcut_min: int = 120,
    mcut_max: int = 240,
) -> tuple[jax.Array, jax.Array]:
    """Differentiable Hamann et al. (2010) DST-I wiggle/no-wiggle split.

    Excises the BAO harmonic band `(mcut_min, mcut_max)` in the orthonormal
    DST-I of `ln(k * P_lin(k))` on a uniform `k`-grid, cubic-spline
    interpolates across the excised harmonics, and transforms back.

    Parameters
    ----------
    k
        Wavenumbers in `h / Mpc`, shape `(nk,)`, strictly increasing.
    pk
        Linear matter power spectrum `P_lin(k)` in `(Mpc / h)^3`, shape `(nk,)`.
    h_ref
        Reference dimensionless Hubble parameter setting the DST grid bounds
        `[7e-5 / h_ref, 7.0 / h_ref]` (matches FOLPS-nu `pknwJ`).
    n_dst
        Number of uniform DST-I points (default `2**16`).
    mcut_min, mcut_max
        Harmonic excision window around the BAO peak.

    Returns
    -------
    `(pk_nw, pk_w)` where `pk_nw` is the smooth no-wiggle spectrum and
    `pk_w = pk - pk_nw` is the oscillatory BAO component.
    """
    k = jnp.asarray(k)
    pk = jnp.asarray(pk)
    dtype = jnp.result_type(k, pk)
    k = k.astype(dtype)
    pk = pk.astype(dtype)

    ks_min = 7e-5 / h_ref
    ks_max = 7.0 / h_ref
    ks = jnp.linspace(ks_min, ks_max, n_dst, dtype=dtype)

    pk_ks = _extrapolate_pk_loglog(k, pk, ks)
    log_kpk = jnp.log(ks * pk_ks)

    fst = _dst1_ortho(log_kpk)
    fst_odd = fst[0::2]
    fst_even = fst[1::2]

    # Local window around the excised band [mcut_min, mcut_max] for fast exact cubic spline
    pad = 32
    lo_e = max(0, mcut_min - 2 - pad)
    hi_e = min(fst_even.shape[0], mcut_max + 1 + pad)
    idx_even_keep = np.concatenate(
        [np.arange(lo_e, mcut_min - 2), np.arange(mcut_max + 1, hi_e)]
    )
    idx_even_gap = np.arange(mcut_min, mcut_max - 1)  # ii with mcut_min < ii+1 < mcut_max

    lo_o = max(0, mcut_min - 1 - pad)
    hi_o = min(fst_odd.shape[0], mcut_max + pad)
    idx_odd_keep = np.concatenate(
        [np.arange(lo_o, mcut_min - 1), np.arange(mcut_max, hi_o)]
    )
    idx_odd_gap = np.arange(mcut_min, mcut_max - 1)

    # Match FOLPSnu 1-based knot positions for even (1..m) and odd (1..m)
    even_fill = _cubic_spline_eval(
        jnp.asarray(idx_even_gap + 1, dtype=dtype),
        jnp.asarray(idx_even_keep + 1, dtype=dtype),
        fst_even[idx_even_keep],
    )
    odd_fill = _cubic_spline_eval(
        jnp.asarray(idx_odd_gap + 1, dtype=dtype),
        jnp.asarray(idx_odd_keep + 1, dtype=dtype),
        fst_odd[idx_odd_keep],
    )

    fst_even_nw = fst_even.at[idx_even_gap].set(even_fill)
    fst_odd_nw = fst_odd.at[idx_odd_gap].set(odd_fill)

    fst_nw = jnp.empty_like(fst)
    fst_nw = fst_nw.at[0::2].set(fst_odd_nw)
    fst_nw = fst_nw.at[1::2].set(fst_even_nw)

    log_kpk_nw = _dst1_ortho(fst_nw)
    pk_nw_ks = jnp.exp(log_kpk_nw) / ks

    # Interpolate back onto input k grid (on uniform ks grid, linear/cubic interp)
    pk_nw_interp = jnp.interp(k, ks, pk_nw_ks)

    # Match FOLPSnu low-k (k < 1e-3) and high-k (k > ks_max) asymptotic matching
    delta_app = k * (pk_ks[7] - pk_nw_ks[7]) / (pk_nw_ks[7] * ks[7])
    pk_nw_low = pk / (delta_app + 1.0)

    pk_nw = jnp.where(
        k < 1e-3,
        pk_nw_low,
        jnp.where(k > ks[-1], pk, pk_nw_interp),
    )
    return pk_nw, pk - pk_nw


# ---------------------------------------------------------------------------
# Cosmology-independent 1-loop FFTLog matrices (Simonovic+18 / Noriega+22)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _eft_matrices_np(
    n_fftlog: int = 128,
    k_min: float = 1e-7,
    k_max: float = 100.0,
    b_nu: float = -0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute cosmology-independent 1-loop FFTLog matrices in float64/complex128.

    Implements Eqs. (4.1)-(4.19) and Appendix A of Noriega et al. (2022,
    arXiv:2208.02791) / Simonovic et al. (2018).
    """
    b_nu_bias = 15.1 * b_nu

    def Imatrix(nu1, nu2):
        return (
            1.0
            / (8.0 * np.pi**1.5)
            * (_scipy_gamma(1.5 - nu1) * _scipy_gamma(1.5 - nu2) * _scipy_gamma(nu1 + nu2 - 1.5))
            / (_scipy_gamma(nu1) * _scipy_gamma(nu2) * _scipy_gamma(3.0 - nu1 - nu2))
        )

    def build_nu(bias: float) -> tuple[np.ndarray, np.ndarray]:
        jj = np.arange(n_fftlog + 1, dtype=np.float64)
        ietam = (2.0 * np.pi * 1j / np.log(k_max / k_min)) * (jj - 0.5 * n_fftlog) * (
            (n_fftlog - 1.0) / n_fftlog
        )
        eta = bias + ietam
        nu = -0.5 * eta
        return eta, nu

    eta_m, nu_m = build_nu(b_nu)
    eta_b, nu_b = build_nu(b_nu_bias)

    # 2D grids: nu1 along axis 0, nu2 along axis 1
    nu2, nu1 = np.meshgrid(nu_m, nu_m)
    I_m = Imatrix(nu1, nu2)
    s = nu1 + nu2

    # 19 matter + RSD M22 matrices
    M22_dd = (
        I_m
        * (1.5 - s)
        * (0.5 - s)
        * ((nu1 * nu2) * (98.0 * s**2 - 14.0 * s + 36.0) - 91.0 * s**2 + 3.0 * s + 58.0)
        / (196.0 * nu1 * (1.0 + nu1) * (0.5 - nu1) * nu2 * (1.0 + nu2) * (0.5 - nu2))
    )
    M22_dt_fp = (
        I_m
        * ((-3.0 + 2.0 * s) * (-1.0 + 2.0 * s) * (-23.0 - 21.0 * nu1 + (-38.0 + 7.0 * nu1 * (-1.0 + 7.0 * nu1)) * nu2 + 7.0 * (3.0 + 7.0 * nu1) * nu2**2))
        / (196.0 * nu1 * (1.0 + nu1) * nu2 * (1.0 + nu2) * (-1.0 + 2.0 * nu2))
    )
    M22_tt_fpfp = (
        I_m
        * ((-3.0 + 2.0 * s) * (-12.0 * (1.0 - 2.0 * nu2) ** 2 + 98.0 * nu1**3 * nu2 + 7.0 * nu1**2 * (1.0 + 2.0 * nu2 * (-8.0 + 7.0 * nu2)) - nu1 * (53.0 + 2.0 * nu2 * (17.0 + 7.0 * nu2))))
        / (98.0 * nu1 * (1.0 + nu1) * nu2 * (1.0 + nu2) * (-1.0 + 2.0 * nu2))
    )
    M22_tt_fkmpfp = (
        I_m
        * ((-3.0 + 2.0 * s) * (-37.0 + 7.0 * nu1**2 * (3.0 + 7.0 * nu2) + nu2 * (-10.0 + 21.0 * nu2) + nu1 * (-10.0 + 7.0 * nu2 * (-1.0 + 7.0 * nu2))))
        / (98.0 * nu1 * (1.0 + nu1) * nu2 * (1.0 + nu2))
    )
    MtAfp_11 = (
        I_m
        * ((-3.0 + 2.0 * s) * (-1.0 + 2.0 * s) * (-5.0 + nu1 * (-4.0 + 7.0 * s)))
        / (7.0 * nu1 * (1.0 + nu1) * (-1.0 + 2.0 * nu1) * nu2)
    )
    MtAfkmpfp_12 = (
        -I_m
        * (((-3.0 + 2.0 * s) * (-1.0 + 2.0 * s) * (6.0 + 7.0 * s)) / (56.0 * nu1 * (1.0 + nu1) * nu2 * (1.0 + nu2)))
    )
    MtAfkmpfp_22 = (
        I_m
        * (
            (-3.0 + 2.0 * s)
            * (
                -18.0
                + 3.0 * nu1 * (1.0 + 4.0 * (10.0 - 9.0 * nu1) * nu1)
                + 75.0 * nu2
                + 8.0 * nu1 * (41.0 + 2.0 * nu1 * (-28.0 + nu1 * (-4.0 + 7.0 * nu1))) * nu2
                + 48.0 * nu1 * (-9.0 + nu1 * (-3.0 + 7.0 * nu1)) * nu2**2
                + 4.0 * (-39.0 + 4.0 * nu1 * (-19.0 + 35.0 * nu1)) * nu2**3
                + 336.0 * nu1 * nu2**4
            )
        )
        / (56.0 * nu1 * (1.0 + nu1) * (-1.0 + 2.0 * nu1) * nu2 * (1.0 + nu2) * (-1.0 + 2.0 * nu2))
    )
    MtAfpfp_22 = (
        I_m * ((-3.0 + 2.0 * s) * (-5.0 + 3.0 * nu2 + nu1 * (-4.0 + 7.0 * s))) / (7.0 * nu1 * (1.0 + nu1) * nu2)
    )
    MtAfkmpfpfp_23 = (
        -I_m
        * (((-1.0 + 7.0 * nu1) * (-3.0 + 2.0 * s) * (-1.0 + 2.0 * s)) / (28.0 * nu1 * (1.0 + nu1) * nu2 * (1.0 + nu2)))
    )
    MtAfkmpfpfp_33 = (
        I_m
        * ((-3.0 + 2.0 * s) * (-1.0 + 2.0 * s) * (-13.0 * (1.0 + nu1) + 2.0 * (-11.0 + nu1 * (-1.0 + 14.0 * nu1)) * nu2 + 4.0 * (3.0 + 7.0 * nu1) * nu2**2))
        / (28.0 * nu1 * (1.0 + nu1) * nu2 * (1.0 + nu2) * (-1.0 + 2.0 * nu2))
    )
    MB1_11 = I_m * (3.0 - 2.0 * s) / (4.0 * nu1 * nu2)
    MC1_11 = I_m * ((-3.0 + 2.0 * nu1) * (-3.0 + 2.0 * s)) / (4.0 * nu2 * (1.0 + nu2) * (-1.0 + 2.0 * nu2))
    MB2_11 = I_m * ((-3.0 + 2.0 * s) * (-1.0 + 2.0 * s)) / (4.0 * nu1 * nu2)
    MC2_11 = I_m * ((-3.0 + 2.0 * s) * (-1.0 + 2.0 * s)) / (4.0 * nu2 * (1.0 + nu2))
    MD2_21 = (
        I_m * ((-1.0 + 2.0 * nu1 - 4.0 * nu2) * (-3.0 + 2.0 * s) * (-1.0 + 2.0 * s)) / (4.0 * nu1 * nu2 * (-1.0 + nu2 + 2.0 * nu2**2))
    )
    MD3_21 = I_m * ((3.0 - 2.0 * s) * (1.0 - 4.0 * s**2)) / (4.0 * nu1 * nu2 * (1.0 + nu2))
    MD2_22 = I_m * (3.0 * (3.0 - 2.0 * s) * (1.0 - 2.0 * s)) / (32.0 * nu1 * (1.0 + nu1) * nu2 * (1.0 + nu2))
    MD3_22 = (
        I_m
        * ((3.0 - 2.0 * s) * (1.0 - 4.0 * s**2) * (1.0 + 2.0 * (nu1**2 - 4.0 * nu1 * nu2 + nu2**2)))
        / (16.0 * nu1 * (1.0 + nu1) * (-1.0 + 2.0 * nu1) * nu2 * (1.0 + nu2) * (-1.0 + 2.0 * nu2))
    )
    MD4_22 = I_m * ((9.0 - 4.0 * s**2) * (1.0 - 4.0 * s**2)) / (32.0 * nu1 * (1.0 + nu1) * nu2 * (1.0 + nu2))

    M22_matter = np.stack(
        [
            M22_dd,
            M22_dt_fp,
            M22_tt_fpfp,
            M22_tt_fkmpfp,
            MtAfp_11,
            MtAfkmpfp_12,
            MtAfkmpfp_22,
            MtAfpfp_22,
            MtAfkmpfpfp_23,
            MtAfkmpfpfp_33,
            MB1_11,
            MC1_11,
            MB2_11,
            MC2_11,
            MD2_21,
            MD3_21,
            MD2_22,
            MD3_22,
            MD4_22,
        ],
        axis=0,
    )

    # 7 bias M22 matrices (using b_nu_bias)
    nu2b, nu1b = np.meshgrid(nu_b, nu_b)
    I_b = Imatrix(nu1b, nu2b)
    sb = nu1b + nu2b

    MPb1b2 = I_b * ((-3.0 + 2.0 * sb) * (-4.0 + 7.0 * sb)) / (28.0 * nu1b * nu2b)
    MPb1bs2 = (
        I_b
        * ((-3.0 + 2.0 * sb) * (2.0 + 14.0 * nu1b**2 * (-1.0 + 2.0 * nu2b) - nu2b * (3.0 + 14.0 * nu2b) + nu1b * (-3.0 + 4.0 * nu2b * (-11.0 + 7.0 * nu2b))))
        / (168.0 * nu1b * (1.0 + nu1b) * nu2b * (1.0 + nu2b))
    )
    MPb22 = 0.5 * I_b
    MPb2bs2 = I_b * ((-3.0 + 2.0 * nu1b) * (-3.0 + 2.0 * nu2b)) / (12.0 * nu1b * nu2b)
    MPb2s2 = (
        I_b
        * (63.0 - 60.0 * nu2b + 4.0 * (3.0 * (-5.0 + nu1b) * nu1b + (17.0 - 4.0 * nu1b) * nu1b * nu2b + (3.0 + 2.0 * (-2.0 + nu1b) * nu1b) * nu2b**2))
        / (36.0 * nu1b * (1.0 + nu1b) * nu2b * (1.0 + nu2b))
    )
    MPb2t = I_b * ((-4.0 + 7.0 * nu1b) * (-3.0 + 2.0 * sb)) / (14.0 * nu1b * nu2b)
    MPbs2t = (
        I_b
        * ((-3.0 + 2.0 * sb) * (-19.0 - 10.0 * nu2b + nu1b * (39.0 - 30.0 * nu2b + 14.0 * nu1b * (-1.0 + 2.0 * nu2b))))
        / (84.0 * nu1b * (1.0 + nu1b) * nu2b * (1.0 + nu2b))
    )

    M22_bias = np.stack([MPb1b2, MPb1bs2, MPb22, MPb2bs2, MPb2s2, MPb2t, MPbs2t], axis=0)

    # 9 matter + RSD M13 vectors
    tan_m = np.tan(nu_m * np.pi)
    denom_m = np.pi * (-3.0 + nu_m) * (-2.0 + nu_m) * (-1.0 + nu_m) * nu_m * (1.0 + nu_m)
    denom_m_no1 = np.pi * (-3.0 + nu_m) * (-2.0 + nu_m) * (-1.0 + nu_m) * nu_m

    M13_dd = ((1.0 + 9.0 * nu_m) / 4.0) * tan_m / (28.0 * denom_m)
    M13_dt_fk = ((-7.0 + 9.0 * nu_m) * tan_m) / (112.0 * denom_m)
    M13_tt_fk = -tan_m / (14.0 * denom_m)
    Mafk_11 = ((15.0 - 7.0 * nu_m) * tan_m) / (56.0 * denom_m_no1)
    Mafp_11 = ((-6.0 + 7.0 * nu_m) * tan_m) / (56.0 * denom_m_no1)
    Mafkfp_12 = (3.0 * (-13.0 + 7.0 * nu_m) * tan_m) / (224.0 * denom_m)
    Mafpfp_12 = (3.0 * (1.0 - 7.0 * nu_m) * tan_m) / (224.0 * denom_m)
    Mafkfkfp_33 = ((21.0 + (53.0 - 28.0 * nu_m) * nu_m) * tan_m) / (224.0 * denom_m)
    Mafkfpfp_33 = ((-21.0 + nu_m * (-17.0 + 28.0 * nu_m)) * tan_m) / (224.0 * denom_m)

    M13_matter = np.stack(
        [
            M13_dd,
            M13_dt_fk,
            M13_tt_fk,
            Mafk_11,
            Mafp_11,
            Mafkfp_12,
            Mafpfp_12,
            Mafkfkfp_33,
            Mafkfpfp_33,
        ],
        axis=0,
    )

    return M22_matter, M22_bias, M13_matter, eta_m, eta_b


# ---------------------------------------------------------------------------
# 1-loop FFTLog evaluation
# ---------------------------------------------------------------------------


def _fftlog_cm(
    k_bins: jax.Array,
    pk_bins: jax.Array,
    k_min: float,
    b_nu: float,
    eta: jax.Array,
) -> jax.Array:
    """Compute FFTLog expansion coefficients `c_m` for `P(k) = sum_m c_m k^{eta_m}`."""
    n = k_bins.shape[0]
    m_half = n // 2
    f_kl = pk_bins * (k_bins / k_min) ** (-b_nu)
    F_m = jnp.fft.fft(f_kl, n=n, norm="forward")
    idx = (jnp.arange(n + 1) - m_half) % n
    c_m = (k_min ** (-eta)) * F_m[idx]
    c_m = c_m.at[0].multiply(0.5)
    c_m = c_m.at[n].multiply(0.5)
    return c_m


def _compute_single_loop_table(
    k_out: jax.Array,
    k_in: jax.Array,
    pk_in: jax.Array,
    fk_ratio_in: jax.Array,
    fk_ratio_out: jax.Array,
    *,
    n_fftlog: int = 128,
    k_min: float = 1e-7,
    k_max: float = 100.0,
    b_nu: float = -0.1,
) -> tuple[jax.Array, jax.Array]:
    """Compute all 25 1-loop spectra on `k_out` plus `sigma2w` for one P_lin(k)."""
    dtype = jnp.result_type(k_out, k_in, pk_in, fk_ratio_in)
    cdtype = jnp.complex128 if dtype == jnp.float64 else jnp.complex64

    M22_m_np, M22_b_np, M13_m_np, eta_m_np, eta_b_np = _eft_matrices_np(
        n_fftlog, k_min, k_max, b_nu
    )
    M22_m = jnp.asarray(M22_m_np, dtype=cdtype)
    M22_b = jnp.asarray(M22_b_np, dtype=cdtype)
    M13_m = jnp.asarray(M13_m_np, dtype=cdtype)
    eta_m = jnp.asarray(eta_m_np, dtype=cdtype)
    eta_b = jnp.asarray(eta_b_np, dtype=cdtype)

    b_nu_bias = 15.1 * b_nu

    # Log-spaced FFTLog sampling grid
    delta = math.log(k_max / k_min) / (n_fftlog - 1)
    k_bins = k_min * jnp.exp(jnp.arange(n_fftlog, dtype=dtype) * delta)

    pk_bins = _extrapolate_pk_loglog(k_in, pk_in, k_bins)
    fk_bins = jnp.interp(jnp.log(k_bins), jnp.log(k_in), fk_ratio_in)

    pkf_bins = pk_bins * fk_bins
    pkff_bins = pkf_bins * fk_bins

    cm = _fftlog_cm(k_bins, pk_bins, k_min, b_nu, eta_m)
    cmf = _fftlog_cm(k_bins, pkf_bins, k_min, b_nu, eta_m)
    cmff = _fftlog_cm(k_bins, pkff_bins, k_min, b_nu, eta_m)
    cm_b = _fftlog_cm(k_bins, pk_bins, k_min, b_nu_bias, eta_b)
    cmf_b = _fftlog_cm(k_bins, pkf_bins, k_min, b_nu_bias, eta_b)

    # Evaluate k_out^(eta) in one vectorized block: shape (nk, N+1)
    k3 = k_out**3
    k2 = k_out**2
    prec = k_out[:, None] ** eta_m[None, :]
    vec = cm[None, :] * prec
    vecf = cmf[None, :] * prec
    vecff = cmff[None, :] * prec

    prec_b = k_out[:, None] ** eta_b[None, :]
    vec_b = cm_b[None, :] * prec_b
    vecf_b = cmf_b[None, :] * prec_b

    def qform(v1, M, v2):
        return (k3 * jnp.einsum("ki,ij,kj->k", v1, M, v2)).real

    # P22 matter & RSD (19 matrices)
    P22_dd = qform(vec, M22_m[0], vec)
    P22_dt = 2.0 * qform(vecf, M22_m[1], vec)
    P22_tt = qform(vecff, M22_m[2], vec) + qform(vecf, M22_m[3], vecf)

    I1udd_1b = qform(vecf, M22_m[4], vec)
    I2uud_1b = qform(vecf, M22_m[5], vecf)
    I2uud_2b = qform(vecf, M22_m[6], vecf) + qform(vecff, M22_m[7], vec)
    I3uuu_2b = qform(vecff, M22_m[8], vecf)
    I3uuu_3b = qform(vecff, M22_m[9], vecf)

    I2uudd_1D = qform(vecf, M22_m[10], vecf) + qform(vec, M22_m[11], vecff)
    I2uudd_2D = qform(vecf, M22_m[12], vecf) + qform(vec, M22_m[13], vecff)
    I3uuud_2D = qform(vecf, M22_m[14], vecff)
    I3uuud_3D = qform(vecf, M22_m[15], vecff)
    I4uuuu_2D = qform(vecff, M22_m[16], vecff)
    I4uuuu_3D = qform(vecff, M22_m[17], vecff)
    I4uuuu_4D = qform(vecff, M22_m[18], vecff)

    # P22 bias (7 matrices)
    Pb1b2 = qform(vec_b, M22_b[0], vec_b)
    Pb1bs2 = qform(vec_b, M22_b[1], vec_b)
    Pb22_raw = qform(vec_b, M22_b[2], vec_b)
    Pb2bs2_raw = qform(vec_b, M22_b[3], vec_b)
    Pb2s2_raw = qform(vec_b, M22_b[4], vec_b)
    Pb2t = qform(vecf_b, M22_b[5], vec_b)
    Pbs2t = qform(vecf_b, M22_b[6], vec_b)

    # Zero-lag shot-noise subtraction for Pb22, Pb2bs2, Pb2s2 (k -> 0 limit)
    k_zero = jnp.asarray(1e-6, dtype=dtype)
    vec_b0 = cm_b * (k_zero**eta_b)
    k0_3 = k_zero**3
    Pb22 = Pb22_raw - (k0_3 * jnp.einsum("i,ij,j->", vec_b0, M22_b[2], vec_b0)).real
    Pb2bs2 = Pb2bs2_raw - (k0_3 * jnp.einsum("i,ij,j->", vec_b0, M22_b[3], vec_b0)).real
    Pb2s2 = Pb2s2_raw - (k0_3 * jnp.einsum("i,ij,j->", vec_b0, M22_b[4], vec_b0)).real

    # Velocity / displacement variance integrals sigma2psi, sigma2v, sigma2w
    # Evaluate on a fine log-k grid spanning [1e-5, 100] for high-accuracy quadrature
    k_sig = jnp.geomspace(1e-5, 100.0, 512, dtype=dtype)
    pk_sig = _extrapolate_pk_loglog(k_in, pk_in, k_sig)
    fk_sig = jnp.interp(jnp.log(k_sig), jnp.log(k_in), fk_ratio_in)
    ln_ksig = jnp.log(k_sig)
    inv_6pi2 = 1.0 / (6.0 * math.pi**2)
    sigma2psi = inv_6pi2 * _trapz(k_sig * pk_sig, ln_ksig)
    sigma2v = inv_6pi2 * _trapz(k_sig * pk_sig * fk_sig, ln_ksig)
    sigma2w = inv_6pi2 * _trapz(k_sig * pk_sig * fk_sig * fk_sig, ln_ksig)

    # P13 / P_L terms (9 matter/RSD + 1 bias)
    vecf_M13dt = vecf @ M13_m[1]
    P13_dd_o = (k3 * (vec @ M13_m[0])).real - (61.0 / 105.0) * k2 * sigma2psi
    P13_dt_o = (
        0.5 * (k3 * (fk_ratio_out * (vec @ M13_m[1]) + vecf_M13dt)).real
        - ((23.0 / 21.0) * sigma2psi * fk_ratio_out + (2.0 / 21.0) * sigma2v) * k2
    )
    P13_tt_o = (
        (k3 * fk_ratio_out * (fk_ratio_out * (vec @ M13_m[2]) + vecf_M13dt)).real
        - ((169.0 / 105.0) * sigma2psi * fk_ratio_out + (4.0 / 21.0) * sigma2v)
        * fk_ratio_out
        * k2
    )
    sigma23_o = sigma3_sq(k_out, k_in, pk_in)

    I1udd_1a = (
        (k3 * (fk_ratio_out * (vec @ M13_m[3]) + (vecf @ M13_m[4]))).real
        + ((92.0 / 35.0) * sigma2psi * fk_ratio_out - (18.0 / 7.0) * sigma2v) * k2
    )
    I2uud_1a = (
        (k3 * (fk_ratio_out * (vecf @ M13_m[5]) + (vecff @ M13_m[6]))).real
        - ((38.0 / 35.0) * fk_ratio_out * sigma2v + (2.0 / 7.0) * sigma2w) * k2
    )
    I3uuu_3a = (
        (k3 * fk_ratio_out * (fk_ratio_out * (vecf @ M13_m[7]) + (vecff @ M13_m[8]))).real
        - ((16.0 / 35.0) * fk_ratio_out * sigma2v + (6.0 / 7.0) * sigma2w)
        * fk_ratio_out
        * k2
    )

    pk_l = _extrapolate_pk_loglog(k_in, pk_in, k_out)
    Ploop_dd = P22_dd + P13_dd_o * pk_l
    Ploop_dt = P22_dt + P13_dt_o * pk_l
    Ploop_tt = P22_tt + P13_tt_o * pk_l
    sigma23pkl = sigma23_o * pk_l

    I1udd_1 = I1udd_1a * pk_l + I1udd_1b
    I2uud_1 = I2uud_1a * pk_l + I2uud_1b
    I2uud_2 = (I3uuu_3a * pk_l) / fk_ratio_out + fk_ratio_out * I1udd_1a * pk_l + I2uud_2b
    I3uuu_2 = fk_ratio_out * I2uud_1a * pk_l + I3uuu_2b
    I3uuu_3 = I3uuu_3a * pk_l + I3uuu_3b

    table = jnp.stack(
        [
            pk_l,
            fk_ratio_out,
            Ploop_dd,
            Ploop_dt,
            Ploop_tt,
            Pb1b2,
            Pb1bs2,
            Pb22,
            Pb2bs2,
            Pb2s2,
            sigma23pkl,
            Pb2t,
            Pbs2t,
            I1udd_1,
            I2uud_1,
            I2uud_2,
            I3uuu_2,
            I3uuu_3,
            I2uudd_1D,
            I2uudd_2D,
            I3uuud_2D,
            I3uuud_3D,
            I4uuuu_2D,
            I4uuuu_3D,
            I4uuuu_4D,
        ],
        axis=0,
    )
    return table, sigma2w


# @sc [decision:fullshape_clustering.eft_loop_and_ir_resummation,label:units] fullshape-eft-hmpc-boundary
# Core fullshape.eft operates in h/Mpc and (Mpc/h)^3; conversions to/from Mpc happen strictly at eft_multipoles_from_cosmology / fullshape.joint.
def eft_loop_table(
    k_lin: jax.Array,
    pk_lin: jax.Array,
    f0: float | jax.Array,
    *,
    fk_ratio: jax.Array | None = None,
    pk_nw: jax.Array | None = None,
    k_out: jax.Array | None = None,
    k_min_out: float = 1e-3,
    k_max_out: float = 0.6,
    nk_out: int = 120,
    n_fftlog: int = 128,
    h_ref: float = 0.6736,
    r_bao: float = 104.0,
    k_s: float = 0.4,
) -> EFTLoopTable:
    """Compute the cosmology-dependent 1-loop EFTofLSS table (wiggle + no-wiggle).

    Parameters
    ----------
    k_lin
        Input linear power spectrum wavenumbers in `h / Mpc`, shape `(nk_in,)`.
    pk_lin
        Input linear power spectrum `P_lin(k)` in `(Mpc / h)^3`, shape `(nk_in,)`.
    f0
        Linear growth rate `f = d ln D / d ln a` at the target redshift.
    fk_ratio
        Optional scale-dependent growth ratio `f(k) / f0` on `k_lin` (for
        massive-neutrino `fk`-kernels). When `None`, uses EdS kernels (`1.0`).
    pk_nw
        Optional user-supplied no-wiggle linear power spectrum on `k_lin`.
        When `None`, computed differentiably via `split_wiggle_nowiggle`.
    k_out
        Optional 1D output `k` grid (strictly increasing) on which the loop
        table is tabulated. Defaults to `geomspace(k_min_out, k_max_out, nk_out)`.
    n_fftlog
        Number of FFTLog sampling points (default `128`).
    h_ref
        Reference `h` for the DST-I wiggle/no-wiggle grid bounds.
    r_bao
        BAO scale `1 / k_BAO` in `Mpc / h` for IR resummation (default `104.0`).
    k_s
        UV cutoff `k_S` in `h / Mpc` for the IR damping integrals (default `0.4`).
    """
    k_lin = jnp.asarray(k_lin)
    pk_lin = jnp.asarray(pk_lin)
    f0_arr = jnp.asarray(f0)
    dtype = jnp.result_type(k_lin, pk_lin, f0_arr)
    k_lin = k_lin.astype(dtype)
    pk_lin = pk_lin.astype(dtype)
    f0_arr = f0_arr.astype(dtype)

    if k_out is None:
        k_out_arr = jnp.geomspace(k_min_out, k_max_out, nk_out, dtype=dtype)
    else:
        k_out_arr = jnp.asarray(k_out, dtype=dtype)

    if fk_ratio is None:
        fk_ratio_in = jnp.ones_like(k_lin)
        fk_ratio_out = jnp.ones_like(k_out_arr)
    else:
        fk_ratio_in = jnp.asarray(fk_ratio, dtype=dtype)
        fk_ratio_out = jnp.interp(jnp.log(k_out_arr), jnp.log(k_lin), fk_ratio_in)

    if pk_nw is None:
        pk_nw_arr, _ = split_wiggle_nowiggle(k_lin, pk_lin, h_ref=h_ref)
    else:
        pk_nw_arr = jnp.asarray(pk_nw, dtype=dtype)

    table_w, sigma2w = _compute_single_loop_table(
        k_out_arr, k_lin, pk_lin, fk_ratio_in, fk_ratio_out, n_fftlog=n_fftlog
    )
    table_nw, sigma2w_nw = _compute_single_loop_table(
        k_out_arr, k_lin, pk_nw_arr, fk_ratio_in, fk_ratio_out, n_fftlog=n_fftlog
    )

    # IR resummation damping scalars Sigma^2 and deltaSigma^2 (Baldauf+15, Noriega+22 Eq. 3.59)
    p_grid = jnp.geomspace(1e-6, k_s, 256, dtype=dtype)
    pk_nw_p = _extrapolate_pk_loglog(k_lin, pk_nw_arr, p_grid)
    pr = p_grid * r_bao
    j0_pr = _spherical_j0(pr)
    j2_pr = _spherical_j2(pr)
    ln_p = jnp.log(p_grid)
    Sigma2 = (1.0 / (6.0 * math.pi**2)) * _trapz(
        p_grid * pk_nw_p * (1.0 - j0_pr + 2.0 * j2_pr), ln_p
    )
    deltaSigma2 = (1.0 / (2.0 * math.pi**2)) * _trapz(p_grid * pk_nw_p * j2_pr, ln_p)

    return EFTLoopTable(
        k_out=k_out_arr,
        f0=f0_arr,
        table_wiggle=table_w,
        table_nw=table_nw,
        sigma2w=sigma2w,
        sigma2w_nw=sigma2w_nw,
        Sigma2=Sigma2,
        deltaSigma2=deltaSigma2,
    )


# ---------------------------------------------------------------------------
# Redshift-space 2D P_g(k, mu) & Alcock-Paczynski multipoles P_ell(k)
# ---------------------------------------------------------------------------


def _peft_nonlin(
    k: jax.Array,
    mu: jax.Array,
    f0: jax.Array,
    params: EFTParams,
    tab: jax.Array,
    sigma2w: jax.Array,
) -> jax.Array:
    """1-loop SPT + EFT counterterms + NLO + stochastic terms (excluding linear Kaiser)."""
    pkl = tab[0]
    fk_ratio = tab[1]
    Ploop_dd, Ploop_dt, Ploop_tt = tab[2], tab[3], tab[4]
    Pb1b2, Pb1bs2, Pb22, Pb2bs2, Pb2s2 = tab[5], tab[6], tab[7], tab[8], tab[9]
    sigma23pkl, Pb2t, Pbs2t = tab[10], tab[11], tab[12]
    I1udd_1, I2uud_1, I2uud_2, I3uuu_2, I3uuu_3 = tab[13], tab[14], tab[15], tab[16], tab[17]
    I2uudd_1D, I2uudd_2D = tab[18], tab[19]
    I3uuud_2D, I3uuud_3D = tab[20], tab[21]
    I4uuuu_2D, I4uuuu_3D, I4uuuu_4D = tab[22], tab[23], tab[24]

    b1, b2, bs2, b3nl = params.b1, params.b2, params.bs2, params.b3nl
    c0, c2, c4, ctilde = params.c0, params.c2, params.c4, params.ctilde
    P_shot, a0, a2 = params.P_shot, params.a0, params.a2

    fk = fk_ratio * f0
    mu2 = mu * mu
    mu4 = mu2 * mu2
    mu6 = mu4 * mu2
    mu8 = mu4 * mu4

    Pdt_L = pkl * fk_ratio
    Ptt_L = pkl * fk_ratio * fk_ratio

    # Biased 1-loop matter-matter, matter-velocity, velocity-velocity
    Pdd_loop = (
        b1 * b1 * Ploop_dd
        + 2.0 * b1 * b2 * Pb1b2
        + 2.0 * b1 * bs2 * Pb1bs2
        + b2 * b2 * Pb22
        + 2.0 * b2 * bs2 * Pb2bs2
        + bs2 * bs2 * Pb2s2
        + 2.0 * b1 * b3nl * sigma23pkl
    )
    Pdt_loop = b1 * Ploop_dt + b2 * Pb2t + bs2 * Pbs2t + b3nl * fk_ratio * sigma23pkl
    Ptt_loop = Ploop_tt

    # A-TNS and D-RSD functions with linear bias scaling (Aviles+21 / Noriega+22 Eqs. A.32-A.33)
    # b1^3 * Af(mu, f0/b1) and b1^4 * Df(mu, f0/b1) avoid division by b1
    A_tns = (
        (b1 * b1 * f0) * mu2 * I1udd_1
        + (b1 * f0 * f0) * (mu2 * I2uud_1 + mu4 * I2uud_2)
        + (f0**3) * (mu4 * I3uuu_2 + mu6 * I3uuu_3)
    )
    D_rsd = (
        (b1 * b1 * f0 * f0) * (mu2 * I2uudd_1D + mu4 * I2uudd_2D)
        + (b1 * f0**3) * (mu4 * I3uuud_2D + mu6 * I3uuud_3D)
        + (f0**4) * (mu4 * I4uuuu_2D + mu6 * I4uuuu_3D + mu8 * I4uuuu_4D)
    )
    G_tns = -(
        (k * mu * f0) ** 2
        * sigma2w
        * (b1 * b1 * pkl + 2.0 * b1 * f0 * mu2 * Pdt_L + (f0 * f0) * mu4 * Ptt_L)
    )

    P_loop_spt = (
        Pdd_loop
        + 2.0 * f0 * mu2 * Pdt_loop
        + (f0 * f0) * mu4 * Ptt_loop
        + A_tns
        + D_rsd
        + G_tns
    )

    P_kaiser = ((b1 + mu2 * fk) ** 2) * pkl
    P_ct = (c0 + c2 * mu2 + c4 * mu4) * (k * k) * pkl
    P_ct_nlo = ctilde * ((mu * k * f0) ** 4) * (sigma2w * sigma2w) * P_kaiser
    P_stoch = P_shot * (a0 + a2 * (k * mu) ** 2)

    return P_loop_spt + P_ct + P_ct_nlo + P_stoch


def _sigma2_tot(loop_table: EFTLoopTable, mu: jax.Array) -> jax.Array:
    """Anisotropic IR damping variance `Sigma^2_tot(mu)` (Noriega+22 Eq. 3.59)."""
    f0 = loop_table.f0
    mu2 = mu * mu
    return (1.0 + f0 * mu2 * (2.0 + f0)) * loop_table.Sigma2 + (
        (f0 * f0) * mu2 * (mu2 - 1.0)
    ) * loop_table.deltaSigma2


def eft_pk_mu(
    loop_table: EFTLoopTable,
    k: jax.Array,
    mu: jax.Array,
    params: EFTParams,
    *,
    ir_resum: bool = True,
) -> jax.Array:
    """1-loop EFTofLSS redshift-space galaxy power spectrum `P_g(k, mu)`.

    Parameters
    ----------
    loop_table
        Precomputed `EFTLoopTable` from `eft_loop_table`.
    k
        Wavenumbers in `h / Mpc` (broadcastable with `mu`).
    mu
        Cosine of angle to line of sight (broadcastable with `k`).
    params
        `EFTParams` holding bias, counterterm, and stochastic parameters.
    ir_resum
        If `True` (default), apply 1-loop wiggle/no-wiggle IR resummation.
    """
    k_b, mu_b = jnp.broadcast_arrays(jnp.asarray(k), jnp.asarray(mu))
    log_k_grid = jnp.log(loop_table.k_out)
    log_k_eval = jnp.log(k_b)

    tab_w = _cubic_spline_eval(log_k_eval, log_k_grid, loop_table.table_wiggle)
    f0 = loop_table.f0
    fk = tab_w[1] * f0
    pkl = tab_w[0]
    kaiser_fac = (params.b1 + fk * (mu_b * mu_b)) ** 2

    peft_w = _peft_nonlin(k_b, mu_b, f0, params, tab_w, loop_table.sigma2w)

    if not ir_resum:
        return kaiser_fac * pkl + peft_w

    tab_nw = _cubic_spline_eval(log_k_eval, log_k_grid, loop_table.table_nw)
    pkl_nw = tab_nw[0]
    peft_nw = _peft_nonlin(k_b, mu_b, f0, params, tab_nw, loop_table.sigma2w_nw)

    sig2 = _sigma2_tot(loop_table, mu_b)
    k2_sig2 = (k_b * k_b) * sig2
    damp = jnp.exp(-k2_sig2)

    p_lin_ir = kaiser_fac * (pkl_nw + damp * (pkl - pkl_nw) * (1.0 + k2_sig2))
    return p_lin_ir + damp * peft_w + (1.0 - damp) * peft_nw


# @sc [decision:fullshape_clustering.eft_loop_and_ir_resummation]
def eft_multipoles(
    loop_table: EFTLoopTable,
    k_obs: jax.Array,
    params: EFTParams,
    *,
    alpha_par: float | jax.Array = 1.0,
    alpha_perp: float | jax.Array = 1.0,
    ells: Sequence[int] = (0, 2, 4),
    n_mu: int = 8,
    ir_resum: bool = True,
) -> jax.Array:
    """Alcock-Paczynski redshift-space power spectrum multipoles `P_ell(k_obs)`.

    Integrates over `mu_obs in [0, 1]` using `n_mu`-point Gauss-Legendre
    quadrature (exploiting even symmetry `P(k, -mu) = P(k, mu)` for even
    `ell`, equivalent to `2 * n_mu` nodes on `[-1, 1]`).

    Parameters
    ----------
    loop_table
        Precomputed `EFTLoopTable`.
    k_obs
        Observed wavenumbers in `h / Mpc`, shape `(nk,)`.
    params
        `EFTParams` nuisance parameters.
    alpha_par, alpha_perp
        Alcock-Paczynski dilation parameters `alpha_par = H_fid / H_true`
        and `alpha_perp = D_A_true / D_A_fid` (denoted `q_par, q_perp` in
        FOLPS-nu).
    ells
        Multipole orders to compute (default `(0, 2, 4)`).
    n_mu
        Number of Gauss-Legendre nodes on `[0, 1]` (default `8`, equivalent
        to 16-point quadrature on `[-1, 1]`).
    ir_resum
        Whether to apply 1-loop IR resummation (default `True`).

    Returns
    -------
    `pk_ells` of shape `(len(ells), len(k_obs))` in `(Mpc / h)^3`.
    """
    k_obs = jnp.asarray(k_obs)
    dtype = jnp.result_type(k_obs, loop_table.f0, jnp.asarray(alpha_par), jnp.asarray(alpha_perp))
    k_obs = k_obs.astype(dtype)
    q_par = jnp.asarray(alpha_par, dtype=dtype)
    q_perp = jnp.asarray(alpha_perp, dtype=dtype)

    # Map Gauss-Legendre nodes from [-1, 1] to [0, 1]
    x_gl, w_gl = _leggauss_cached(n_mu)
    mu_obs = jnp.asarray(0.5 * (x_gl + 1.0), dtype=dtype)  # (n_mu,)
    w_mu = jnp.asarray(0.5 * w_gl, dtype=dtype)  # (n_mu,)

    # Exact AP coordinate mapping: shape (n_mu, nk)
    F = q_par / q_perp
    inv_F2_m1 = 1.0 / (F * F) - 1.0
    fac = jnp.sqrt(1.0 + (mu_obs * mu_obs) * inv_F2_m1)  # (n_mu,)
    k_true = (k_obs[None, :] / q_perp) * fac[:, None]
    mu_true = (mu_obs / (F * fac))[:, None]

    pk_2d = eft_pk_mu(loop_table, k_true, mu_true, params, ir_resum=ir_resum)  # (n_mu, nk)
    vol_fac = 1.0 / (q_perp * q_perp * q_par)

    out = []
    for ell in ells:
        # Factor of 2 from symmetry on [-1, 1] cancels the 1/2 in (2*ell + 1)/2
        leg = _legendre_poly(int(ell), mu_obs)
        p_ell = (2 * int(ell) + 1) * vol_fac * jnp.sum((w_mu * leg)[:, None] * pk_2d, axis=0)
        out.append(p_ell)
    return jnp.stack(out, axis=0)


# ---------------------------------------------------------------------------
# Differentiable FFTLog Hankel transform: P_ell(k) -> xi_ell(s) and w_p(r_p)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _hankel_mellin_kernel_np(
    ells: tuple[int, ...],
    n_fftlog: int,
    k_min: float,
    k_max: float,
    bias_b: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute Mellin transform kernel `M_ell(z_m)` for spherical Hankel transform.

    For `P_ell(k) = sum_m c_m k^{b + i eta_m}`, we have `z_m = (3 + b) + i eta_m`
    and:
        xi_ell(s) = (i^ell / (2 pi^2)) int_0^inf (dk/k) [k^3 P_ell(k)] j_ell(ks)
                  = sum_m c_m * M_ell(z_m) * s^{-z_m}
    where `M_ell(z) = (i^ell / (2 pi^2)) * 2^{z - 2} * sqrt(pi)
                      * Gamma((ell + z)/2) / Gamma((ell + 3 - z)/2)`.
    """
    m_half = n_fftlog // 2
    jj = np.arange(n_fftlog + 1, dtype=np.float64)
    ietam = (2.0 * np.pi * 1j / np.log(k_max / k_min)) * (jj - m_half) * (
        (n_fftlog - 1.0) / n_fftlog
    )
    eta = bias_b + ietam
    z = 3.0 + eta  # Re(z) = 3 + bias_b

    kernels = []
    for ell in ells:
        sign = (-1.0) ** (ell // 2)  # i^ell for even ell
        pref = sign / (2.0 * np.pi**2)
        m_val = (
            pref
            * (2.0 ** (z - 2.0))
            * np.sqrt(np.pi)
            * _scipy_gamma(0.5 * (ell + z))
            / _scipy_gamma(0.5 * (ell + 3.0 - z))
        )
        kernels.append(m_val)
    return np.stack(kernels, axis=0), eta, z


def pk_to_xi_multipoles(
    k: jax.Array,
    pk_ells: jax.Array,
    s: jax.Array,
    *,
    ells: Sequence[int] = (0, 2, 4),
    n_fftlog: int = 512,
    k_min: float = 1e-5,
    k_max: float = 1e2,
    k_damp: float | None = None,
    bias_b: float = -2.0,
) -> jax.Array:
    """Differentiable FFTLog spherical Hankel transform `P_ell(k) -> xi_ell(s)`.

    Computes:
        `xi_ell(s) = (i^ell / (2 pi^2)) * int_0^inf dk k^2 P_ell(k) j_ell(k s)`
    in pure JAX, exact under `jax.grad` / `jax.jacrev`.

    Parameters
    ----------
    k
        Wavenumbers in `h / Mpc`, shape `(nk,)`, strictly increasing.
    pk_ells
        Power spectrum multipoles, shape `(len(ells), nk)` (or `(nk,)` if a
        single multipole is passed).
    s
        Separation radii in `Mpc / h`, shape `(ns,)`.
    ells
        Multipole orders matching axis 0 of `pk_ells` (default `(0, 2, 4)`).
    n_fftlog
        Number of log-spaced FFTLog nodes (default `512`).
    k_min, k_max
        Log-grid integration range in `h / Mpc` (default `[1e-5, 1e2]`).
    k_damp
        Optional Gaussian UV damping scale `exp(-(k / k_damp)^2)` in `h / Mpc`
        to suppress high-`k` truncation ringing (e.g. `k_damp=1.0`).
    bias_b
        FFTLog power-law bias (default `-2.0`, placing `Re(z) = 1.0` at the
        center of the convergence strip `(0, 2)` for all `ell = 0, 2, 4`).

    Returns
    -------
    `xi_ells` of shape `(len(ells), len(s))` (or `(len(s),)` for 1D input).
    """
    k = jnp.asarray(k)
    pk_ells = jnp.asarray(pk_ells)
    s = jnp.asarray(s)
    dtype = jnp.result_type(k, pk_ells, s)
    cdtype = jnp.complex128 if dtype == jnp.float64 else jnp.complex64
    k = k.astype(dtype)
    pk_ells = pk_ells.astype(dtype)
    s = s.astype(dtype)

    squeeze_out = pk_ells.ndim == 1
    if squeeze_out:
        pk_2d = pk_ells[None, :]
        ells_tuple = (int(ells[0]),)
    else:
        pk_2d = pk_ells
        ells_tuple = tuple(int(e) for e in ells)

    kernels_np, eta_np, z_np = _hankel_mellin_kernel_np(
        ells_tuple, n_fftlog, k_min, k_max, bias_b
    )
    kernels = jnp.asarray(kernels_np, dtype=cdtype)  # (n_ell, N+1)
    eta = jnp.asarray(eta_np, dtype=cdtype)  # (N+1,)
    z = jnp.asarray(z_np, dtype=cdtype)  # (N+1,)

    delta = math.log(k_max / k_min) / (n_fftlog - 1)
    k_bins = k_min * jnp.exp(jnp.arange(n_fftlog, dtype=dtype) * delta)
    log_k = jnp.log(k)
    log_kb = jnp.log(k_bins)

    # Interpolate P_ell(k) onto k_bins; smoothly power-law extrapolate at low-k
    # and damp smoothly at high-k outside [k[0], k[-1]]
    log_kb_clamped = jnp.clip(log_kb, log_k[0], log_k[-1])
    pk_int = _cubic_spline_eval(log_kb_clamped, log_k, pk_2d)  # (n_ell, N)

    # Low-k power-law continuation: P_ell(k) ~ P_ell(k0) * (k / k0)^n_lo
    # (for positive P0, slope ~ n_s ~ 1; using safe linear-in-k continuation for signed multipoles)
    low_ratio = k_bins / k[0]
    pk_lo = pk_2d[:, 0:1] * low_ratio[None, :]
    # High-k smooth power-law/Gaussian roll-off beyond k[-1]
    hi_ratio = k_bins / k[-1]
    pk_hi = pk_2d[:, -1:] * (hi_ratio[None, :] ** (-3.0)) * jnp.exp(-0.5 * (hi_ratio[None, :] - 1.0) ** 2)

    pk_bins = jnp.where(
        k_bins[None, :] < k[0],
        pk_lo,
        jnp.where(k_bins[None, :] > k[-1], pk_hi, pk_int),
    )

    if k_damp is not None:
        pk_bins = pk_bins * jnp.exp(-((k_bins / k_damp) ** 2))[None, :]

    # Vectorized FFTLog coefficients c_m: shape (n_ell, N+1)
    m_half = n_fftlog // 2
    f_kl = pk_bins * ((k_bins / k_min) ** (-bias_b))[None, :]
    F_m = jnp.fft.fft(f_kl, n=n_fftlog, axis=-1, norm="forward")
    idx = (jnp.arange(n_fftlog + 1) - m_half) % n_fftlog
    c_m = (k_min ** (-eta))[None, :] * F_m[:, idx]
    c_m = c_m.at[:, 0].multiply(0.5)
    c_m = c_m.at[:, n_fftlog].multiply(0.5)

    # Evaluate xi_ell(s) = Re[ sum_m c_m * M_ell(z_m) * s^{-z_m} ]
    s_pow = s[:, None] ** (-z[None, :])  # (ns, N+1)
    xi = jnp.einsum("lm,sm->ls", c_m * kernels, s_pow).real
    return xi[0] if squeeze_out else xi


def eft_xi_multipoles(
    loop_table: EFTLoopTable,
    s: jax.Array,
    params: EFTParams,
    *,
    alpha_par: float | jax.Array = 1.0,
    alpha_perp: float | jax.Array = 1.0,
    ells: Sequence[int] = (0, 2, 4),
    n_mu: int = 8,
    ir_resum: bool = True,
    k_damp: float | None = 1.0,
    n_fftlog: int = 512,
) -> jax.Array:
    """Configuration-space 1-loop EFT multipoles `xi_ell(s)` directly from `EFTLoopTable`.

    Evaluates `P_ell(k)` with `P_shot = 0` (since constant shot noise is a
    Dirac delta at `s = 0` and vanishes for `s > 0`) on the loop table's
    `k_out` grid and applies `pk_to_xi_multipoles`.
    """
    params_nosh = EFTParams(
        b1=params.b1,
        b2=params.b2,
        bs2=params.bs2,
        b3nl=params.b3nl,
        c0=params.c0,
        c2=params.c2,
        c4=params.c4,
        ctilde=params.ctilde,
        P_shot=0.0,
        a0=0.0,
        a2=0.0,
    )
    # Keep k_eval strictly inside [k_out[0], k_out[-1]] after AP rescaling
    q_min = jnp.minimum(jnp.asarray(alpha_par), jnp.asarray(alpha_perp))
    q_max = jnp.maximum(jnp.asarray(alpha_par), jnp.asarray(alpha_perp))
    ap_margin = jnp.maximum(q_max, 1.0 / q_min)
    k_lo = loop_table.k_out[0] * ap_margin
    k_hi = loop_table.k_out[-1] / ap_margin
    k_eval = jnp.geomspace(k_lo, k_hi, loop_table.k_out.shape[0])

    pk_ells = eft_multipoles(
        loop_table,
        k_eval,
        params_nosh,
        alpha_par=alpha_par,
        alpha_perp=alpha_perp,
        ells=ells,
        n_mu=n_mu,
        ir_resum=ir_resum,
    )
    return pk_to_xi_multipoles(
        k_eval,
        pk_ells,
        s,
        ells=ells,
        n_fftlog=n_fftlog,
        k_damp=k_damp,
    )


def xi_to_wp(
    s: jax.Array,
    xi_ells: jax.Array,
    rp: jax.Array,
    *,
    pi_max: float = 60.0,
    ells: Sequence[int] = (0, 2, 4),
    n_quad: int = 64,
) -> jax.Array:
    """Differentiable projected correlation function `w_p(r_p)` from `xi_ell(s)`.

    Computes:
        `w_p(r_p) = 2 * int_0^{pi_max} d(pi) sum_ell xi_ell(s) L_ell(pi / s)`
    with `s = sqrt(r_p^2 + pi^2)`, using the smooth change of variable
    `pi = r_p * sinh(u)` (`u in [0, arcsinh(pi_max / r_p)]`) and Gauss-Legendre
    quadrature so the sharp peak at `pi << r_p` is resolved accurately.

    Parameters
    ----------
    s
        Separation grid in `Mpc / h` on which `xi_ells` is tabulated, shape `(ns,)`.
    xi_ells
        Correlation multipoles, shape `(len(ells), ns)` (or `(ns,)` for monopole only).
    rp
        Transverse separations `r_p` in `Mpc / h`, shape `(nrp,)`.
    pi_max
        Line-of-sight integration limit in `Mpc / h` (default `60.0`).
    ells
        Multipole orders matching axis 0 of `xi_ells` (default `(0, 2, 4)`).
    n_quad
        Number of Gauss-Legendre quadrature nodes (default `64`).

    Returns
    -------
    `wp` of shape `(len(rp),)` in `Mpc / h`.
    """
    s = jnp.asarray(s)
    xi_ells = jnp.asarray(xi_ells)
    rp = jnp.asarray(rp)
    dtype = jnp.result_type(s, xi_ells, rp)
    s = s.astype(dtype)
    xi_ells = xi_ells.astype(dtype)
    rp = rp.astype(dtype)

    if xi_ells.ndim == 1:
        xi_2d = xi_ells[None, :]
        ells_tuple = (int(ells[0]),)
    else:
        xi_2d = xi_ells
        ells_tuple = tuple(int(e) for e in ells)

    x_gl, w_gl = _leggauss_cached(n_quad)
    x_j = jnp.asarray(x_gl, dtype=dtype)
    w_j = jnp.asarray(w_gl, dtype=dtype)

    # pi = r_p * sinh(u), u in [0, u_max], d(pi) = r_p * cosh(u) du = s du
    u_max = jnp.arcsinh(pi_max / rp)  # (nrp,)
    half_u = 0.5 * u_max[:, None]
    u = half_u * (x_j[None, :] + 1.0)  # (nrp, n_quad)
    s_eval = rp[:, None] * jnp.cosh(u)  # (nrp, n_quad)
    mu_eval = jnp.tanh(u)  # pi / s = sinh(u) / cosh(u) = tanh(u)

    log_s = jnp.log(s)
    log_se = jnp.log(jnp.clip(s_eval, s[0], s[-1]))
    xi_eval = _cubic_spline_eval(log_se, log_s, xi_2d)  # (n_ell, nrp, n_quad)
    # Zero out beyond tabulated s[-1] smoothly if pi_max exceeds s[-1]
    in_range = s_eval <= s[-1]
    xi_eval = jnp.where(in_range[None, :, :], xi_eval, 0.0)

    xi_2d_sum = jnp.zeros_like(s_eval)
    for idx, ell in enumerate(ells_tuple):
        xi_2d_sum = xi_2d_sum + xi_eval[idx] * _legendre_poly(ell, mu_eval)

    # 2 * int_0^{u_max} xi(r_p, pi) * s(u) du = u_max * sum_q w_q * xi * s
    return u_max * jnp.sum(w_j[None, :] * xi_2d_sum * s_eval, axis=-1)


# ---------------------------------------------------------------------------
# End-to-end differentiable bridge from narcissus.cosmology.theory.Cosmology
# ---------------------------------------------------------------------------


def linear_growth_rate(cosmo: Cosmology, z: float | jax.Array) -> jax.Array:
    """Linear growth rate `f(z) = d ln D(a) / d ln a` consistent with `narcissus.cosmology.theory`."""
    z_arr = jnp.asarray(z)
    dtype = jnp.result_type(z_arr, jnp.asarray(cosmo.omega_m))
    z_arr = z_arr.astype(dtype)

    def _log_d_of_lna(ln_a):
        z_from_lna = jnp.expm1(-ln_a)
        return jnp.log(linear_growth(cosmo, z_from_lna, normalized=False))

    ln_a = -jnp.log1p(z_arr)
    if z_arr.ndim == 0:
        return jax.grad(_log_d_of_lna)(ln_a)
    return jax.vmap(jax.grad(_log_d_of_lna))(ln_a)


def ap_parameters(
    cosmo: Cosmology,
    cosmo_fid: Cosmology,
    z: float | jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Alcock-Paczynski parameters `(alpha_par, alpha_perp)` in `h / Mpc` units.

    Follows the standard spectroscopic clustering convention:
        `alpha_par  = (H_fid(z) / h_fid) / (H(z) / h) = E_fid(z) / E(z)`
        `alpha_perp = (h * D_A(z)) / (h_fid * D_A_fid(z)) = (h * chi(z)) / (h_fid * chi_fid(z))`
    """
    z_arr = jnp.asarray(z)
    alpha_par = hubble_e(cosmo_fid, z_arr) / hubble_e(cosmo, z_arr)
    chi = comoving_distance(cosmo, z_arr)
    chi_fid = comoving_distance(cosmo_fid, z_arr)
    alpha_perp = (cosmo.h * chi) / (cosmo_fid.h * chi_fid)
    return alpha_par, alpha_perp


def eft_multipoles_from_cosmology(
    cosmo: Cosmology,
    z: float | jax.Array,
    k_obs: jax.Array,
    params: EFTParams,
    *,
    cosmo_fid: Cosmology | None = None,
    ells: Sequence[int] = (0, 2, 4),
    matter_type: str = "cb",
    k_min_out: float = 1e-3,
    k_max_out: float = 0.6,
    n_fftlog: int = 128,
    n_mu: int = 8,
    ir_resum: bool = True,
    h_ref: float = 0.6736,
) -> jax.Array:
    """End-to-end differentiable `Cosmology` + `EFTParams` -> `P_ell(k_obs)`.

    Converts `narcissus.cosmology.theory.linear_matter_power` (`Mpc`) to `h / Mpc`
    units, builds the 1-loop EFT table, and projects AP multipoles.
    """
    k_obs = jnp.asarray(k_obs)
    dtype = jnp.result_type(k_obs, jnp.asarray(cosmo.omega_m))
    k_h = jnp.geomspace(1e-4, 50.0, 512, dtype=dtype)
    pk_mpc = linear_matter_power(cosmo, k_h * cosmo.h, z, matter_type=matter_type)
    pk_h = pk_mpc * (cosmo.h**3)
    f0 = linear_growth_rate(cosmo, z)

    loop_table = eft_loop_table(
        k_h,
        pk_h,
        f0,
        k_min_out=k_min_out,
        k_max_out=k_max_out,
        n_fftlog=n_fftlog,
        h_ref=h_ref,
    )
    if cosmo_fid is not None:
        alpha_par, alpha_perp = ap_parameters(cosmo, cosmo_fid, z)
    else:
        alpha_par = jnp.asarray(1.0, dtype=dtype)
        alpha_perp = jnp.asarray(1.0, dtype=dtype)

    return eft_multipoles(
        loop_table,
        k_obs,
        params,
        alpha_par=alpha_par,
        alpha_perp=alpha_perp,
        ells=ells,
        n_mu=n_mu,
        ir_resum=ir_resum,
    )


def eft_xi_from_cosmology(
    cosmo: Cosmology,
    z: float | jax.Array,
    s: jax.Array,
    params: EFTParams,
    *,
    cosmo_fid: Cosmology | None = None,
    ells: Sequence[int] = (0, 2, 4),
    matter_type: str = "cb",
    n_fftlog_loop: int = 128,
    n_fftlog_hankel: int = 512,
    k_damp: float | None = 1.0,
    ir_resum: bool = True,
    h_ref: float = 0.6736,
) -> jax.Array:
    """End-to-end differentiable `Cosmology` + `EFTParams` -> `xi_ell(s)`."""
    s = jnp.asarray(s)
    dtype = jnp.result_type(s, jnp.asarray(cosmo.omega_m))
    k_h = jnp.geomspace(1e-4, 50.0, 512, dtype=dtype)
    pk_mpc = linear_matter_power(cosmo, k_h * cosmo.h, z, matter_type=matter_type)
    pk_h = pk_mpc * (cosmo.h**3)
    f0 = linear_growth_rate(cosmo, z)

    loop_table = eft_loop_table(
        k_h,
        pk_h,
        f0,
        k_min_out=1e-3,
        k_max_out=3.0,
        nk_out=160,
        n_fftlog=n_fftlog_loop,
        h_ref=h_ref,
    )
    if cosmo_fid is not None:
        alpha_par, alpha_perp = ap_parameters(cosmo, cosmo_fid, z)
    else:
        alpha_par = jnp.asarray(1.0, dtype=dtype)
        alpha_perp = jnp.asarray(1.0, dtype=dtype)

    return eft_xi_multipoles(
        loop_table,
        s,
        params,
        alpha_par=alpha_par,
        alpha_perp=alpha_perp,
        ells=ells,
        ir_resum=ir_resum,
        k_damp=k_damp,
        n_fftlog=n_fftlog_hankel,
    )
