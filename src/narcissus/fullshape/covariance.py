"""Analytic 3D clustering multipole covariance in JAX (P_l(k) and xi_l(s)).

Implements pure-JAX, differentiable analytic covariance matrices for 3D redshift-space
clustering multipoles (ell = 0, 2, 4):
- Gaussian multipole covariance `gaussian_pk_covariance` (Grieb et al. 2016; Wadekar &
  Scoccimarro 2020), supporting both uniform periodic boxes `(volume, shot_noise)` and
  varying-nbar(z) FKP surveys `(I22, I44, I34, I24)`.
- Supersample covariance `ssc_pk_covariance` from survey background-mode variance
  `sigma_b^2` and beat-coupling/dilation/local-average response `d P_l / d delta_b`.
- Survey window-coupled covariance `window_coupled_pk_covariance`.
- Configuration-space multipole covariance `gaussian_xi_covariance` via exact Grieb et al.
  (2016) bin-averaged spherical Bessel integration with analytic pure-shot-noise diagonal
  (eliminating high-k Bessel ringing), plus general double-Hankel transform
  `pk_cov_to_xi_cov` for arbitrary non-diagonal P_l(k) covariances (SSC, window-coupled).
"""

from __future__ import annotations

import math
from typing import Literal, NamedTuple, Sequence

import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np

from .window import WindowMatrix

__all__ = [
    "MultipoleCovariance",
    "fkp_covariance_integrals",
    "pk_from_multipoles",
    "sigma_b_sq_sphere",
    "gaussian_pk_covariance",
    "ssc_pk_covariance",
    "window_coupled_pk_covariance",
    "spherical_bessel_j",
    "bin_averaged_spherical_bessel",
    "gaussian_xi_covariance",
    "pk_cov_to_xi_cov",
    "multipole_covariance",
]


class MultipoleCovariance(NamedTuple):
    """Analytic covariance matrix for 3D clustering multipoles P_l(k) or xi_l(s).

    Attributes
    ----------
    x
        `(n_x,)` bin centers (`k` or `s`).
    x_edges
        `(n_x + 1,)` bin edges, or `None` behind a window, whose output wavenumbers are `x`.
    ells
        Tuple of multipole orders (e.g. `(0, 2, 4)`).
    cov
        `(n_ells * n_x, n_ells * n_x)` total covariance matrix, flattened in `(ell, bin)` order.
    blocks
        `(n_ells, n_ells, n_x, n_x)` block-indexed covariance tensor.
    cov_gaussian
        `(n_ells * n_x, n_ells * n_x)` Gaussian covariance contribution.
    cov_ssc
        `(n_ells * n_x, n_ells * n_x)` supersample covariance contribution.
    """

    x: jax.Array
    x_edges: jax.Array | None
    ells: tuple[int, ...]
    cov: jax.Array
    blocks: jax.Array
    cov_gaussian: jax.Array
    cov_ssc: jax.Array


# ---------------------------------------------------------------------------
# Legendre & FKP helpers
# ---------------------------------------------------------------------------


def _legendre(ell: int, mu: jax.Array) -> jax.Array:
    if ell == 0:
        return jnp.ones_like(mu)
    if ell == 2:
        return 0.5 * (3.0 * mu * mu - 1.0)
    if ell == 4:
        mu2 = mu * mu
        return 0.125 * (35.0 * mu2 * mu2 - 30.0 * mu2 + 3.0)
    raise ValueError(f"Unsupported multipole ell={ell}; supported are (0, 2, 4)")


def pk_from_multipoles(
    poles: ArrayLike,
    mu: ArrayLike,
    ells: Sequence[int] = (0, 2, 4),
) -> jax.Array:
    """Reconstruct `P(k, mu) = sum_l P_l(k) L_l(mu)` from multipoles `(n_ells, n_k)`."""
    poles = jnp.asarray(poles)
    mu = jnp.asarray(mu)
    out = jnp.zeros(poles.shape[1:] + mu.shape, dtype=poles.dtype)
    for i, ell in enumerate(ells):
        out = out + poles[i][..., None] * _legendre(int(ell), mu)
    return out


def fkp_covariance_integrals(
    randoms_weights: ArrayLike,
    randoms_nbar: ArrayLike,
    alpha: ArrayLike,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute FKP normalization integrals `(I22, I44, I34, I24)` from a random catalog.

    Definitions (Feldman, Kaiser & Peacock 1994; Wadekar & Scoccimarro 2020):
    - `I_22 = int d^3x nbar^2 w^2  ~= alpha * sum_r w_r^2 nbar_r`
    - `I_44 = int d^3x nbar^4 w^4  ~= alpha * sum_r w_r^4 nbar_r^3`
    - `I_34 = int d^3x nbar^3 w^4  ~= alpha * sum_r w_r^4 nbar_r^2`
    - `I_24 = int d^3x nbar^2 w^4  ~= alpha * sum_r w_r^4 nbar_r`
    """
    w = jnp.asarray(randoms_weights)
    nb = jnp.asarray(randoms_nbar)
    a = jnp.asarray(alpha, dtype=w.dtype)
    w2 = w * w
    w4 = w2 * w2
    i22 = a * jnp.sum(w2 * nb)
    i24 = a * jnp.sum(w4 * nb)
    i34 = a * jnp.sum(w4 * nb * nb)
    i44 = a * jnp.sum(w4 * nb * nb * nb)
    return (i22, i44, i34, i24)


def _sigma2_ell1_ell2(
    poles: jax.Array,
    ells: tuple[int, ...],
    c_sig: jax.Array,
    c_cross: jax.Array,
    c_shot: jax.Array,
    n_mu_quad: int = 16,
) -> jax.Array:
    """Compute per-mode covariance kernel `sigma^2_{l1, l2}(k)` of shape `(n_ells, n_ells, n_k)`.

    `sigma^2_{l1, l2}(k) = 2 (2 l1 + 1)(2 l2 + 1) * (1/2) int_{-1}^1 d mu L_{l1}(mu) L_{l2}(mu)
                           * [c_sig * P(k, mu)^2 + 2 c_cross * P(k, mu) + c_shot]`
    where for a uniform box `(c_sig, c_cross, c_shot) = (1/V, P_shot/V, P_shot^2/V)`,
    and for a varying-nbar FKP survey `(I44/I22^2, I34/I22^2, I24/I22^2)`.
    """
    mu_np, w_np = np.polynomial.legendre.leggauss(n_mu_quad)
    dtype = poles.dtype
    mu = jnp.asarray(mu_np, dtype=dtype)
    w_mu = jnp.asarray(0.5 * w_np, dtype=dtype)  # (1/2) int_{-1}^1 d mu

    pk_mu = pk_from_multipoles(poles, mu, ells)  # (n_k, n_mu)
    integrand = c_sig * (pk_mu * pk_mu) + 2.0 * c_cross * pk_mu + c_shot  # (n_k, n_mu)

    leg = jnp.stack([_legendre(e, mu) for e in ells], axis=0)  # (n_ells, n_mu)
    pref = jnp.asarray([2 * e + 1 for e in ells], dtype=dtype)
    # (n_ells, n_ells, n_mu) * (n_k, n_mu) -> (n_ells, n_ells, n_k)
    ker = 2.0 * jnp.einsum("am,bm,m,km->abk", leg, leg, w_mu, integrand)
    return ker * (pref[:, None, None] * pref[None, :, None])


def _fkp_coefficients(
    volume: ArrayLike | None,
    shot_noise: ArrayLike,
    fkp_integrals: tuple[ArrayLike, ArrayLike, ArrayLike, ArrayLike] | None,
    dtype,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    if fkp_integrals is not None:
        i22, i44, i34, i24 = (jnp.asarray(v, dtype=dtype) for v in fkp_integrals)
        inv_i22_2 = 1.0 / (i22 * i22)
        return i44 * inv_i22_2, i34 * inv_i22_2, i24 * inv_i22_2
    if volume is None:
        raise ValueError("Provide either `volume` or `fkp_integrals`")
    V = jnp.asarray(volume, dtype=dtype)
    ps = jnp.asarray(shot_noise, dtype=dtype)
    return 1.0 / V, ps / V, (ps * ps) / V


# ---------------------------------------------------------------------------
# Gaussian, SSC, and window-coupled P_l(k) covariance
# ---------------------------------------------------------------------------


def gaussian_pk_covariance(
    poles: ArrayLike,
    k_edges: ArrayLike | Sequence[float],
    *,
    ells: Sequence[int] = (0, 2, 4),
    volume: ArrayLike | None = None,
    shot_noise: ArrayLike = 0.0,
    fkp_integrals: tuple[ArrayLike, ArrayLike, ArrayLike, ArrayLike] | None = None,
    n_modes: ArrayLike | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Analytic Gaussian 3D power-spectrum multipole covariance `C^G_{l1 l2}(k_i, k_j)`.

    Diagonal in `k_i, k_j` and coupled across multipoles `(l1, l2)`:
        `C^G_{l1 l2}(k_i, k_j) = delta_{ij} * ((2 pi)^3 / V_{k_i}) * sigma^2_{l1 l2}(k_i)`
    where `V_{k_i} = (4 pi / 3) (k_{i+1}^3 - k_i^3)` (or if `n_modes` is supplied from
    a finite-grid estimator, `V_{k_i} / (2 pi)^3` is replaced by `n_modes / V`).

    Parameters
    ----------
    poles
        `(n_ells, n_k)` theory (or smooth) power-spectrum multipoles evaluated at bin centers.
    k_edges
        `(n_k + 1,)` wavenumber bin edges.
    ells
        Multipole orders matching axis 0 of `poles`.
    volume
        Survey or box volume (same cubic length units as `poles`).
    shot_noise
        Shot-noise power `1 / nbar` (used when `fkp_integrals is None`).
    fkp_integrals
        Optional `(I22, I44, I34, I24)` from `fkp_covariance_integrals` for varying `nbar(z)`.
    n_modes
        Optional `(n_k,)` exact mode counts per bin from a periodic mesh (overrides
        the continuous shell-volume mode count `V * V_{k_i} / (2 pi)^3`).

    Returns
    -------
    cov, blocks
        `cov` of shape `(n_ells * n_k, n_ells * n_k)` and `blocks` of shape
        `(n_ells, n_ells, n_k, n_k)`.
    """
    ells_tuple = tuple(int(e) for e in ells)
    poles_arr = jnp.asarray(poles)
    dtype = poles_arr.dtype
    ke = jnp.asarray(k_edges, dtype=dtype)
    n_ells, n_k = poles_arr.shape
    if n_ells != len(ells_tuple):
        raise ValueError(f"poles.shape[0]={n_ells} does not match len(ells)={len(ells_tuple)}")
    if ke.shape[0] != n_k + 1:
        raise ValueError(f"len(k_edges)={ke.shape[0]} must equal n_k + 1 = {n_k + 1}")

    c_sig, c_cross, c_shot = _fkp_coefficients(volume, shot_noise, fkp_integrals, dtype)
    sigma2 = _sigma2_ell1_ell2(poles_arr, ells_tuple, c_sig, c_cross, c_shot)  # (n_ells, n_ells, n_k)

    if n_modes is not None:
        if volume is None:
            raise ValueError("volume is required when n_modes is provided")
        V = jnp.asarray(volume, dtype=dtype)
        # sigma2 already carries 1/V; multiply by V / n_modes
        mode_factor = V / jnp.asarray(n_modes, dtype=dtype)
    else:
        vk = (4.0 * math.pi / 3.0) * (ke[1:] ** 3 - ke[:-1] ** 3)
        mode_factor = ((2.0 * math.pi) ** 3) / vk

    diag_vals = sigma2 * mode_factor[None, None, :]  # (n_ells, n_ells, n_k)
    eye_k = jnp.eye(n_k, dtype=dtype)
    blocks = diag_vals[:, :, :, None] * eye_k[None, None, :, :]
    cov = blocks.transpose(0, 2, 1, 3).reshape(n_ells * n_k, n_ells * n_k)
    return cov, blocks


def sigma_b_sq_sphere(
    k: ArrayLike,
    pk_lin: ArrayLike,
    volume: ArrayLike,
) -> jax.Array:
    """Background-mode variance `sigma_b^2(R)` of a spherical survey of volume `V = 4/3 pi R^3`."""
    k_arr = jnp.asarray(k)
    pk_arr = jnp.asarray(pk_lin, dtype=k_arr.dtype)
    R = (3.0 * jnp.asarray(volume, dtype=k_arr.dtype) / (4.0 * math.pi)) ** (1.0 / 3.0)
    x = k_arr * R
    # Top-hat Fourier window W(x) = 3 (sin x - x cos x) / x^3 with safe small-x Taylor series
    w_th = jnp.where(
        x < 1e-2,
        1.0 - 0.1 * x * x + (1.0 / 280.0) * (x ** 4),
        3.0 * (jnp.sin(x) - x * jnp.cos(x)) / jnp.where(x < 1e-2, 1.0, x ** 3),
    )
    integrand = (k_arr * k_arr / (2.0 * math.pi * math.pi)) * pk_arr * (w_th * w_th)
    return jnp.trapezoid(integrand, k_arr)


# @sc [decision:fullshape_clustering.fullshape_window_and_cov]
def ssc_pk_covariance(
    k: ArrayLike,
    poles: ArrayLike,
    sigma_b_sq: ArrayLike,
    *,
    response: ArrayLike | None = None,
    growth_coeff: float = 68.0 / 21.0,
    local_average: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Supersample covariance `C^SSC_{l1 l2}(k_i, k_j) = sigma_b^2 R_{l1}(k_i) R_{l2}(k_j)`.

    If `response` (`d P_l / d delta_b`, shape `(n_ells, n_k)`) is not provided, uses the
    standard Takada & Hu (2013) / Li et al. (2014) beat-coupling + dilation (+ optional
    local-average subtraction `-2 P_l`) approximation:
        `R_l(k) = (growth_coeff - c_LA - 1/3 * d ln(k^3 P_l) / d ln k) * P_l(k)`
    where `d(k^3 P_l)/d ln k` is evaluated safely via finite differences in `ln k`
    (handling sign changes in `P_2` and `P_4` cleanly via `d(k^3 P_l) / (k^3 d ln k)`).
    """
    k_arr = jnp.asarray(k)
    poles_arr = jnp.asarray(poles, dtype=k_arr.dtype)
    n_ells, n_k = poles_arr.shape
    sb2 = jnp.asarray(sigma_b_sq, dtype=k_arr.dtype)

    if response is None:
        lnk = jnp.log(k_arr)
        k3p = (k_arr ** 3)[None, :] * poles_arr
        # Differentiate k^3 P_l(k) w.r.t. ln k cleanly even where P_l crosses zero
        dk3p_dlnk = jnp.gradient(k3p, lnk, axis=1)
        dilation = -(1.0 / 3.0) * dk3p_dlnk / (k_arr ** 3)[None, :]
        c_la = 2.0 if local_average else 0.0
        resp = (growth_coeff - c_la) * poles_arr + dilation
    else:
        resp = jnp.asarray(response, dtype=k_arr.dtype)

    blocks = sb2 * jnp.einsum("ai,bj->abij", resp, resp)
    cov = blocks.transpose(0, 2, 1, 3).reshape(n_ells * n_k, n_ells * n_k)
    return cov, blocks


def window_coupled_pk_covariance(
    cov_pk: ArrayLike,
    window_matrix: ArrayLike,
) -> jax.Array:
    """Propagate a survey window mixing matrix `M` onto a P_l(k) covariance: `M @ C @ M^T`."""
    M = jnp.asarray(window_matrix)
    C = jnp.asarray(cov_pk, dtype=M.dtype)
    return M @ C @ M.T


# ---------------------------------------------------------------------------
# Configuration-space xi_l(s) covariance via double-Hankel transform
# ---------------------------------------------------------------------------


def spherical_bessel_j(ell: int, x: ArrayLike) -> jax.Array:
    """Exact spherical Bessel function `j_l(x)` for `ell in (0, 2, 4)` with safe small-x expansion."""
    x = jnp.asarray(x)
    x2 = x * x

    if ell == 0:
        small = jnp.abs(x) < 0.05
        xs = jnp.where(small, 1.0, x)
        taylor = 1.0 - x2 / 6.0 + (x2 * x2) / 120.0 - (x2 ** 3) / 5040.0
        exact = jnp.sin(xs) / xs
        return jnp.where(small, taylor, exact)
    if ell == 2:
        small = jnp.abs(x) < 0.2
        xs = jnp.where(small, 1.0, x)
        xs2 = xs * xs
        taylor = (
            x2 / 15.0
            - (x2 * x2) / 210.0
            + (x2 ** 3) / 7560.0
            - (x2 ** 4) / 498960.0
            + (x2 ** 5) / 51891840.0
        )
        exact = ((3.0 / xs2 - 1.0) * jnp.sin(xs) - (3.0 / xs) * jnp.cos(xs)) / xs
        return jnp.where(small, taylor, exact)
    if ell == 4:
        # Use Taylor expansion below |x| = 0.5 to avoid 1/x^5 catastrophic cancellation
        small = jnp.abs(x) < 0.5
        xs = jnp.where(small, 1.0, x)
        xs2 = xs * xs
        xs3 = xs2 * xs
        xs4 = xs2 * xs2
        # j_4(x) = sum_{k=0}^inf (-1)^k x^{4+2k} / (2^k k! (2k + 9)!!)
        taylor = (
            (x2 * x2) / 945.0
            - (x2 ** 3) / 20790.0
            + (x2 ** 4) / 1081080.0
            - (x2 ** 5) / 97297200.0
            + (x2 ** 6) / 13232419200.0
            - (x2 ** 7) / 2514159648000.0
        )
        exact = (
            ((105.0 / xs4 - 45.0 / xs2 + 1.0) * jnp.sin(xs) - (105.0 / xs3 - 10.0 / xs) * jnp.cos(xs))
            / xs
        )
        return jnp.where(small, taylor, exact)
    raise ValueError(f"Unsupported multipole ell={ell}; supported are (0, 2, 4)")


def bin_averaged_spherical_bessel(
    ell: int,
    k: ArrayLike,
    s_edges: ArrayLike | Sequence[float],
    *,
    n_quad: int = 16,
) -> jax.Array:
    """Bin-averaged spherical Bessel `jbar_l(k; s_i) = (3 / (s_{i+1}^3 - s_i^3)) int s^2 j_l(k s) ds`.

    Returns array of shape `(n_s, n_k)`. Uses `n_quad`-point Gauss-Legendre quadrature per bin.
    """
    k_arr = jnp.asarray(k)
    dtype = k_arr.dtype
    se = jnp.asarray(s_edges, dtype=dtype)
    t_np, w_np = np.polynomial.legendre.leggauss(n_quad)
    t = jnp.asarray(t_np, dtype=dtype)
    w = jnp.asarray(w_np, dtype=dtype)

    s_lo = se[:-1]
    s_hi = se[1:]
    mid = 0.5 * (s_lo + s_hi)
    half = 0.5 * (s_hi - s_lo)
    # s_nodes: (n_s, n_quad)
    s_nodes = mid[:, None] + half[:, None] * t[None, :]
    # Argument x = k * s: (n_s, n_quad, n_k)
    x = s_nodes[:, :, None] * k_arr[None, None, :]
    jl = spherical_bessel_j(ell, x)
    # Integral int s^2 j_l(k s) ds
    integrand = (s_nodes * s_nodes)[:, :, None] * jl
    integ = half[:, None] * jnp.einsum("q,sqk->sk", w, integrand)
    norm = 3.0 / (s_hi ** 3 - s_lo ** 3)
    return integ * norm[:, None]


def gaussian_xi_covariance(
    k: ArrayLike,
    poles: ArrayLike,
    s_edges: ArrayLike | Sequence[float],
    *,
    ells: Sequence[int] = (0, 2, 4),
    volume: ArrayLike | None = None,
    shot_noise: ArrayLike = 0.0,
    fkp_integrals: tuple[ArrayLike, ArrayLike, ArrayLike, ArrayLike] | None = None,
    n_quad: int = 16,
) -> tuple[jax.Array, jax.Array]:
    """Analytic Gaussian configuration-space multipole covariance `C^G_{l1 l2}(s_i, s_j)`.

    Implements Grieb et al. (2016) Eq. (18)-(20):
        `C^G_{l1 l2}(s_i, s_j) = (i^{l1 + l2} / (2 pi^2)) int_0^inf k^2 dk sigma^2_{l1 l2}(k)
                                 * jbar_{l1}(k; s_i) jbar_{l2}(k; s_j)`
    with the pure shot-noise contribution integrated analytically:
        `C^shot_{l1 l2}(s_i, s_j) = delta_{ij} delta_{l1 l2} * 2 (2 l1 + 1) c_shot / V_{s_i}`
    so that the numerical `k`-integral only integrates the smoothly decaying signal + cross
    terms without high-`k` Bessel ringing.

    Parameters
    ----------
    k
        `(n_k,)` fine wavenumber grid covering the support of `P_l(k)`, e.g. 1000 log-spaced points
        from `1e-4` to `10 h/Mpc`: for bins of 5 Mpc/h out to 200 Mpc/h they keep every eigenvalue
        within 0.1% of the converged covariance, where 400 points leave errors up to 17%.
    poles
        `(n_ells, n_k)` theory multipoles on `k`.
    s_edges
        `(n_s + 1,)` separation bin edges.
    ells
        Multipole orders matching axis 0 of `poles`.
    volume, shot_noise, fkp_integrals
        Survey volume / shot-noise or FKP integrals `(I22, I44, I34, I24)`.
    n_quad
        Gauss-Legendre nodes per separation bin for `jbar_l`.

    Returns
    -------
    cov, blocks
        `cov` of shape `(n_ells * n_s, n_ells * n_s)` and `blocks` of shape
        `(n_ells, n_ells, n_s, n_s)`.
    """
    ells_tuple = tuple(int(e) for e in ells)
    k_arr = jnp.asarray(k)
    dtype = k_arr.dtype
    poles_arr = jnp.asarray(poles, dtype=dtype)
    se = jnp.asarray(s_edges, dtype=dtype)
    n_ells = len(ells_tuple)
    n_s = se.shape[0] - 1

    c_sig, c_cross, c_shot = _fkp_coefficients(volume, shot_noise, fkp_integrals, dtype)

    # Smooth signal + signal-shot-noise kernel (set c_shot=0 here; add analytically below)
    sigma2_smooth = _sigma2_ell1_ell2(poles_arr, ells_tuple, c_sig, c_cross, jnp.asarray(0.0, dtype=dtype))

    # Trapezoidal integration weights on k
    dk = jnp.zeros_like(k_arr)
    dk = dk.at[0].set(0.5 * (k_arr[1] - k_arr[0]))
    dk = dk.at[-1].set(0.5 * (k_arr[-1] - k_arr[-2]))
    dk = dk.at[1:-1].set(0.5 * (k_arr[2:] - k_arr[:-2]))
    k2dk = (k_arr * k_arr) * dk

    # Bin-averaged spherical Bessel matrices: (n_ells, n_s, n_k)
    jbar = jnp.stack(
        [bin_averaged_spherical_bessel(ell, k_arr, se, n_quad=n_quad) for ell in ells_tuple],
        axis=0,
    )

    # Phase factor i^{l1 + l2} = (-1)^{(l1 + l2)/2} for even l1, l2
    phases = jnp.asarray(
        [[(-1) ** ((e1 + e2) // 2) for e2 in ells_tuple] for e1 in ells_tuple],
        dtype=dtype,
    )

    # Smooth double-Hankel integral: (n_ells, n_ells, n_s, n_s)
    blocks = (
        (phases[:, :, None, None] / (2.0 * math.pi * math.pi))
        * jnp.einsum("abk,k,aik,bjk->abij", sigma2_smooth, k2dk, jbar, jbar)
    )

    # Exact analytic pure-shot-noise diagonal: delta_{ij} delta_{l1 l2} * 2 (2 l + 1) c_shot / V_{s_i}
    vs = (4.0 * math.pi / 3.0) * (se[1:] ** 3 - se[:-1] ** 3)
    shot_diag = jnp.asarray([2.0 * (2 * e + 1) for e in ells_tuple], dtype=dtype)[:, None] * (c_shot / vs[None, :])
    eye_l = jnp.eye(n_ells, dtype=dtype)
    eye_s = jnp.eye(n_s, dtype=dtype)
    blocks = blocks + shot_diag[:, None, :, None] * eye_l[:, :, None, None] * eye_s[None, None, :, :]

    cov = blocks.transpose(0, 2, 1, 3).reshape(n_ells * n_s, n_ells * n_s)
    return cov, blocks


def pk_cov_to_xi_cov(
    cov_pk: ArrayLike,
    k: ArrayLike,
    s_edges: ArrayLike | Sequence[float],
    *,
    ells: Sequence[int] = (0, 2, 4),
    dk: ArrayLike | None = None,
    n_quad: int = 16,
) -> tuple[jax.Array, jax.Array]:
    """Double-Hankel transform an arbitrary (e.g. SSC or window-coupled) `P_l(k)` covariance to `xi_l(s)`.

    Computes `C_xi = T @ C_pk @ T^T` where for each multipole `ell`:
        `T_ell[i, a] = (i^ell / (2 pi^2)) * k_a^2 dk_a * jbar_ell(k_a; s_i)`.
    """
    ells_tuple = tuple(int(e) for e in ells)
    k_arr = jnp.asarray(k)
    dtype = k_arr.dtype
    se = jnp.asarray(s_edges, dtype=dtype)
    n_ells = len(ells_tuple)
    n_k = k_arr.shape[0]
    n_s = se.shape[0] - 1

    if dk is None:
        dk_arr = jnp.zeros_like(k_arr)
        dk_arr = dk_arr.at[0].set(0.5 * (k_arr[1] - k_arr[0]))
        dk_arr = dk_arr.at[-1].set(0.5 * (k_arr[-1] - k_arr[-2]))
        dk_arr = dk_arr.at[1:-1].set(0.5 * (k_arr[2:] - k_arr[:-2]))
    else:
        dk_arr = jnp.asarray(dk, dtype=dtype)

    k2dk = (k_arr * k_arr) * dk_arr / (2.0 * math.pi * math.pi)
    c_blocks = jnp.asarray(cov_pk, dtype=dtype).reshape(n_ells, n_k, n_ells, n_k).transpose(0, 2, 1, 3)

    # T_blocks: (n_ells, n_s, n_k) with real sign (-1)^{ell/2}
    t_list = []
    for ell in ells_tuple:
        sign = (-1.0) ** (ell // 2)
        jb = bin_averaged_spherical_bessel(ell, k_arr, se, n_quad=n_quad)
        t_list.append(sign * jb * k2dk[None, :])
    T = jnp.stack(t_list, axis=0)  # (n_ells, n_s, n_k)

    blocks = jnp.einsum("aik,abkl,bjl->abij", T, c_blocks, T)
    cov = blocks.transpose(0, 2, 1, 3).reshape(n_ells * n_s, n_ells * n_s)
    return cov, blocks


def multipole_covariance(
    poles: ArrayLike,
    edges: ArrayLike | Sequence[float],
    *,
    space: Literal["pk", "xi"] = "pk",
    k: ArrayLike | None = None,
    ells: Sequence[int] = (0, 2, 4),
    volume: ArrayLike | None = None,
    shot_noise: ArrayLike = 0.0,
    fkp_integrals: tuple[ArrayLike, ArrayLike, ArrayLike, ArrayLike] | None = None,
    n_modes: ArrayLike | None = None,
    sigma_b_sq: ArrayLike | None = None,
    ssc_response: ArrayLike | None = None,
    window_matrix: WindowMatrix | None = None,
    local_average: bool = True,
) -> MultipoleCovariance:
    """High-level analytic covariance builder for `P_l(k)` or `xi_l(s)` multipoles.

    Combines Gaussian covariance with optional supersample covariance (`sigma_b_sq`)
    and optional survey window coupling. `window_matrix` takes the multipoles `ells` in the bins `edges`
    (its `k_in`) to its own `ells_out` at its own `k_out`, which the result carries.
    """
    ells_tuple = tuple(int(e) for e in ells)
    edges_arr = jnp.asarray(edges)
    x_centers = 0.5 * (edges_arr[:-1] + edges_arr[1:])
    n_ells = len(ells_tuple)
    n_x = edges_arr.shape[0] - 1

    if space == "pk":
        cov_g, _ = gaussian_pk_covariance(
            poles,
            edges_arr,
            ells=ells_tuple,
            volume=volume,
            shot_noise=shot_noise,
            fkp_integrals=fkp_integrals,
            n_modes=n_modes,
        )
        k_use = x_centers if k is None else jnp.asarray(k)
        if sigma_b_sq is not None:
            cov_s, _ = ssc_pk_covariance(
                k_use, poles, sigma_b_sq, response=ssc_response, local_average=local_average
            )
        else:
            cov_s = jnp.zeros_like(cov_g)

        cov_tot = cov_g + cov_s
        if window_matrix is not None:
            cov_g = window_coupled_pk_covariance(cov_g, window_matrix.as_2d())
            cov_s = window_coupled_pk_covariance(cov_s, window_matrix.as_2d())
            cov_tot = cov_g + cov_s
            x_centers, edges_arr, ells_tuple = window_matrix.k_out, None, window_matrix.ells_out
            n_ells, n_x = len(ells_tuple), x_centers.shape[0]

    elif space == "xi":
        if k is None:
            raise ValueError("Fine wavenumber grid `k` is required when space='xi'")
        k_arr = jnp.asarray(k)
        cov_g, _ = gaussian_xi_covariance(
            k_arr,
            poles,
            edges_arr,
            ells=ells_tuple,
            volume=volume,
            shot_noise=shot_noise,
            fkp_integrals=fkp_integrals,
        )
        if sigma_b_sq is not None:
            cov_s_pk, _ = ssc_pk_covariance(
                k_arr, poles, sigma_b_sq, response=ssc_response, local_average=local_average
            )
            cov_s, _ = pk_cov_to_xi_cov(cov_s_pk, k_arr, edges_arr, ells=ells_tuple)
        else:
            cov_s = jnp.zeros_like(cov_g)
        cov_tot = cov_g + cov_s
    else:
        raise ValueError(f"space must be 'pk' or 'xi', got {space!r}")

    blocks = cov_tot.reshape(n_ells, n_x, n_ells, n_x).transpose(0, 2, 1, 3)
    return MultipoleCovariance(
        x=x_centers,
        x_edges=edges_arr,
        ells=ells_tuple,
        cov=cov_tot,
        blocks=blocks,
        cov_gaussian=cov_g,
        cov_ssc=cov_s,
    )
