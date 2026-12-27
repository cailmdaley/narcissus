"""Pure-JAX differentiable 3D survey window, wide-angle, fiber-assignment, and photo-z smearing.

Implements the observational forward-modeling operators for 3D redshift-space galaxy
clustering (`narcissus.fullshape`) following `pypower` / `desilike` conventions
(Beutler & McDonald 2021; de Mattia & Ruhlmann-Kleider 2019; Castorina & White 2018;
Hahn et al. 2017; Bianchi & Percival 2017):

- Spherical Hankel transforms (`fftlog_spherical_hankel`, `pk_to_xi_multipoles`,
  `xi_to_pk_multipoles`) via exact-Mellin low-ringing FFTLog in pure JAX.
- 3D survey window convolution operator and explicit matrix `W_{\\ell\\ell'}^{(n)}(k, k')`
  (`convolve_pk_multipoles`, `build_window_matrix`, `WindowMatrix`), differentiable with
  respect to both theory multipoles and configuration-space window multipoles `Q_p(s)`.
- Global and radial integral constraint corrections (`global_integral_constraint_window`,
  `radial_integral_constraint_window`, `apply_integral_constraint`).
- Yamamoto wide-angle expansion at orders `(ks)^{-1}` and `(ks)^{-2}`
  (`build_wide_angle_matrix`, `wide_angle_pk_multipoles`, `wide_angle_xi_coupling`)
  and line-of-sight evolution / effective-redshift kernels (`effective_redshift`,
  `los_evolution_average`, `radial_selection_alpha`).
- Fiber-assignment / PIP / angular-upweighting hooks: DESI/Euclid `theta`-cut window
  modification (`theta_cut_window_multipoles`, `apply_theta_cut_to_window`), Bianchi &
  Percival PIP+ANG upweights (`pip_angular_upweights`), and Hahn et al. top-hat
  fiber-collision model (`fiber_collision_tophat_delta_pk`).
- Spectrophotometric / photo-z radial smearing kernels (`photoz_characteristic_fn`,
  `photoz_damping_kernel`, `photoz_multipole_matrix`, `apply_photoz_smearing`,
  `apply_photoz_smearing_2d`, `los_photoz_multipole_matrix`) supporting Gaussian,
  Lorentzian, double-Gaussian, and Cauchy tails plus catastrophic outlier dilution,
  calibrated for SPHEREx/LSx and precise higher-z `sigma_NMAD ~ 0.01` samples.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial import legendre as np_legendre
from scipy.special import gamma, loggamma

from ..cosmology.theory import C_KMS
from ._math import cubic_spline, legendre



# ---------------------------------------------------------------------------
# Wigner 3j (m = 0), Gaunt Legendre couplings, and Legendre polynomials
# ---------------------------------------------------------------------------


@lru_cache(maxsize=512)
def wigner_3j_zero(l1: int, l2: int, l3: int) -> float:
    """Exact Wigner 3j symbol `((l1, l2, l3), (0, 0, 0))`."""
    l1, l2, l3 = int(l1), int(l2), int(l3)
    if l1 < 0 or l2 < 0 or l3 < 0:
        return 0.0
    if abs(l1 - l2) > l3 or l3 > l1 + l2:
        return 0.0
    L = l1 + l2 + l3
    if L % 2 != 0:
        return 0.0
    g = L // 2
    num = (
        math.factorial(L - 2 * l1)
        * math.factorial(L - 2 * l2)
        * math.factorial(L - 2 * l3)
    )
    den = math.factorial(L + 1)
    pref = math.sqrt(num / den)
    mid = math.factorial(g) / (
        math.factorial(g - l1) * math.factorial(g - l2) * math.factorial(g - l3)
    )
    sign = -1.0 if (g % 2 == 1) else 1.0
    return sign * pref * mid


@lru_cache(maxsize=512)
def gaunt_legendre_coupling(ell_out: int, ell_in: int, p: int) -> float:
    """Configuration-space window coupling `A_{ell_out, ell_in}^p`.

    Defined by:
        `tilde_xi_{ell_out}(s) = sum_{ell_in, p} A_{ell_out, ell_in}^p Q_p(s) xi_{ell_in}(s)`
    where `A_{ell_out, ell_in}^p = (2 * ell_out + 1) * ((ell_out, ell_in, p), (0, 0, 0))^2`.
    """
    w = wigner_3j_zero(ell_out, ell_in, p)
    return float(2 * int(ell_out) + 1) * (w * w)


def _multipole_phase(ell: int) -> float:
    """Real phase factor for `pypower` multipole convention.

    Even `ell`: `(-1)^{ell/2}` (from `i^ell = (-i)^ell`).
    Odd `ell`: `+1.0` (odd wide-angle multipoles store `i^ell P_ell^{complex}`, real).
    """
    ell = int(ell)
    if ell % 2 == 0:
        return -1.0 if ((ell // 2) % 2 == 1) else 1.0
    return 1.0


# ---------------------------------------------------------------------------
# Pure-JAX low-ringing FFTLog spherical Hankel transform
# ---------------------------------------------------------------------------


@lru_cache(maxsize=256)
def _fftlog_spherical_kernel(
    ell: int, n: int, dln: float, bias: float, lowring: bool
) -> tuple[np.ndarray, float]:
    """Precompute static FFTLog Mellin kernel `M_ell(3 + bias + i*eta)` and `ln(k0 * r0)`.

    For `g(k) = int_0^inf dr r^2 f(r) j_ell(k r)`, writing `f(r) = r^bias * tilde_f(r)`:
        `g(k) = k^{-(3 + bias)} * (1/N) sum_m c_m (k r0)^{-i eta_m} M_ell(3 + bias + i eta_m)`
    where `M_ell(z) = sqrt(pi) * 2^{z - 2} * Gamma((ell + z)/2) / Gamma((3 + ell - z)/2)`.
    Convergence requires `-ell - 3 < bias < -1`; default `bias = -1.5` is the symmetric
    center `Re(z) = 1.5` for all `ell >= 0`.
    """
    n = int(n)
    ell = int(ell)
    l_log = n * float(dln)
    m = np.arange(n // 2 + 1, dtype=np.float64)
    eta = 2.0 * np.pi * m / l_log
    z_m = (3.0 + float(bias)) + 1j * eta

    log_m = (
        0.5 * np.log(np.pi)
        + (z_m - 2.0) * np.log(2.0)
        + loggamma(0.5 * (ell + z_m))
        - loggamma(0.5 * (3.0 + ell - z_m))
    )
    m_kernel = np.exp(log_m)

    if lowring:
        # Hamilton (2000) low-ringing condition: make Nyquist kernel real.
        nyq_phase = float(np.angle(m_kernel[-1]))
        ln_kr0 = (dln / np.pi) * nyq_phase
        # Shift into [-dln/2, dln/2] around 0 so k_grid aligns cleanly with 1/r_grid.
        ln_kr0 = ln_kr0 - dln * round(ln_kr0 / dln)
    else:
        ln_kr0 = 0.0

    # Apply (k0 * r0)^{-i eta_m} shift; zero imaginary part at Nyquist for real irfft.
    kernel = m_kernel * np.exp(-1j * eta * ln_kr0)
    if n % 2 == 0:
        kernel[-1] = np.real(kernel[-1]) + 0.0j
    return kernel, ln_kr0


def fftlog_spherical_hankel(
    r: jax.Array,
    f: jax.Array,
    ell: int,
    *,
    bias: float = -1.5,
    lowring: bool = True,
    r_range: tuple[float, float] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX 3D spherical Hankel transform via low-ringing FFTLog.

    Computes:
        `F_ell(k) = int_0^inf dr r^2 f(r) j_ell(k r)`
    for log-spaced `r` of length `N` (even) and `f` of shape `(..., N)`.

    Returns `(k, F_ell)` where `k` is an increasing log-spaced grid of length `N`
    with `k[j] * r[N - 1 - j] = exp(ln_kr0)` (exact dual grid).
    Pass `r_range=(r_min, r_max)` if `r` is a traced array inside `jax.jit`.
    """
    r_arr = jnp.asarray(r)
    f_arr = jnp.asarray(f)
    n = r_arr.shape[0]
    if n < 4 or n % 2 != 0:
        raise ValueError(f"FFTLog requires an even grid length >= 4, got {n}.")

    if r_range is not None:
        r_min, r_max = float(r_range[0]), float(r_range[1])
    else:
        r_np = np.asarray(r_arr, dtype=np.float64)
        r_min, r_max = float(r_np[0]), float(r_np[-1])

    dln = math.log(r_max / r_min) / (n - 1)
    ln_rmax = math.log(r_max)

    kernel_np, ln_kr0 = _fftlog_spherical_kernel(int(ell), n, dln, float(bias), bool(lowring))
    dtype = jnp.result_type(r_arr.dtype, f_arr.dtype)
    cdtype = jnp.complex128 if dtype == jnp.float64 else jnp.complex64
    kernel = jnp.asarray(kernel_np, dtype=cdtype)

    # Dual increasing k-grid: k_j = k_min * exp(j * dln), with k_min = exp(ln_kr0 - ln_rmax).
    ln_k_min = ln_kr0 - ln_rmax
    j_idx = jnp.arange(n, dtype=dtype)
    k_grid = jnp.exp(ln_k_min + j_idx * dln)

    # Note: in terms of r_0, k_min * r_0 = exp(ln_kr0 - (n - 1) * dln).
    # For k_j = k_min * exp(j * dln):
    #   (k_j * r_0)^{-i eta_m} = exp(-i eta_m (ln_kr0 - (n - 1) * dln)) * exp(-i 2pi j m / n)
    # Using irfft(conj(X))[j] = (1/n) sum_m X_m exp(-i 2pi j m / n) for real output!
    # The shift by +(n - 1) * dln corresponds to cyclic shift by (n - 1) = -1, i.e.
    # multiplying kernel by exp(+i 2pi m (n - 1) / n) = exp(-i 2pi m / n).
    m_idx = np.arange(n // 2 + 1, dtype=np.float64)
    shift = jnp.asarray(np.exp(-1j * 2.0 * np.pi * m_idx / n), dtype=cdtype)

    f_biased = f_arr * jnp.power(r_arr, -bias)
    c_m = jnp.fft.rfft(f_biased, axis=-1)
    prod = c_m * kernel * shift
    if n % 2 == 0:
        prod = prod.at[..., -1].set(jnp.real(prod[..., -1]).astype(cdtype))
    g_raw = jnp.fft.irfft(jnp.conj(prod), n=n, axis=-1)
    out = g_raw * jnp.power(k_grid, -(3.0 + bias))
    return k_grid, out


def _linear_interp_matrix_logx_jax(
    x_src: jax.Array,
    x_dst: jax.Array,
    *,
    left_const: bool = False,
    right_zero: bool = True,
) -> jax.Array:
    """Pure-JAX linear interpolation matrix `M` of shape `(len(x_dst), len(x_src))` in `ln x`."""
    lx_src = jnp.log(jnp.asarray(x_src))
    lx_dst = jnp.log(jnp.asarray(x_dst))
    dtype = jnp.result_type(lx_src.dtype, lx_dst.dtype)
    n_src = lx_src.shape[0]
    n_dst = lx_dst.shape[0]

    idx = jnp.searchsorted(lx_src, lx_dst, side="right") - 1
    i0 = jnp.clip(idx, 0, n_src - 2)
    t = (lx_dst - lx_src[i0]) / (lx_src[i0 + 1] - lx_src[i0])
    in_bounds = (lx_dst >= lx_src[0]) & (lx_dst <= lx_src[-1])
    w0 = jnp.where(in_bounds, 1.0 - t, 0.0).astype(dtype)
    w1 = jnp.where(in_bounds, t, 0.0).astype(dtype)

    if left_const:
        is_left = lx_dst < lx_src[0]
        w0 = jnp.where(is_left, 1.0, w0).astype(dtype)
        w1 = jnp.where(is_left, 0.0, w1).astype(dtype)
    if not right_zero:
        is_right = lx_dst > lx_src[-1]
        w0 = jnp.where(is_right, 0.0, w0).astype(dtype)
        w1 = jnp.where(is_right, 1.0, w1).astype(dtype)

    rows = jnp.arange(n_dst)
    mat = jnp.zeros((n_dst, n_src), dtype=dtype)
    mat = mat.at[rows, i0].add(w0)
    mat = mat.at[rows, i0 + 1].add(w1)
    return mat


def _log_interp_1d_jax(
    x_dst: jax.Array, x_src: jax.Array, y_src: jax.Array, *, left_const: bool = False
) -> jax.Array:
    """Pure-JAX linear interpolation in `ln x` along the last axis of `y_src`."""
    lx_dst = jnp.log(jnp.asarray(x_dst))
    lx_src = jnp.log(jnp.asarray(x_src))
    y_src = jnp.asarray(y_src)
    flat = y_src.reshape(-1, y_src.shape[-1])
    if left_const:
        out = jax.vmap(lambda row: jnp.interp(lx_dst, lx_src, row, left=row[0], right=0.0))(flat)
    else:
        out = jax.vmap(lambda row: jnp.interp(lx_dst, lx_src, row, left=0.0, right=0.0))(flat)
    return out.reshape(y_src.shape[:-1] + (lx_dst.shape[0],))


def _fftlog_dual_range(r_min: float, r_max: float, n: int, ell: int, bias: float, lowring: bool) -> tuple[float, float]:
    """Static `(k_min, k_max)` of the dual FFTLog grid for `(r_min, r_max)`."""
    dln = math.log(r_max / r_min) / (n - 1)
    _, ln_kr0 = _fftlog_spherical_kernel(int(ell), int(n), dln, float(bias), bool(lowring))
    ln_k_min = ln_kr0 - math.log(r_max)
    ln_k_max = ln_k_min + (n - 1) * dln
    return math.exp(ln_k_min), math.exp(ln_k_max)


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
        xi_ell(s) = (phase(ell) / (2 pi^2)) int_0^inf (dk/k) [k^3 P_ell(k)] j_ell(ks)
                  = sum_m c_m * M_ell(z_m) * s^{-z_m}
    where `M_ell(z) = (phase(ell) / (2 pi^2)) * 2^{z - 2} * sqrt(pi)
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
        sign = _multipole_phase(ell)
        pref = sign / (2.0 * np.pi**2)
        m_val = (
            pref
            * (2.0 ** (z - 2.0))
            * np.sqrt(np.pi)
            * gamma(0.5 * (ell + z))
            / gamma(0.5 * (ell + 3.0 - z))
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
        `xi_ell(s) = phase(ell) / (2 pi^2) * int_0^inf dk k^2 P_ell(k) j_ell(k s)`
    with `phase(ell) = (-1)^{ell/2}` for even `ell` and `+1` for odd `ell` (`pypower` / Beutler & McDonald 2021).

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
        center of the convergence strip `(0, 2)` for every `ell`).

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
    pk_int = cubic_spline(log_kb_clamped, log_k, pk_2d)  # (n_ell, N)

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


def xi_to_pk_multipoles(
    s: jax.Array,
    xi_poles: jax.Array,
    ells: Sequence[int] = (0, 2, 4),
    *,
    k_out: jax.Array | None = None,
    n_fft: int = 512,
    s_fft_range: tuple[float, float] | None = None,
    bias: float = -1.5,
) -> tuple[jax.Array, jax.Array]:
    """Transform correlation-function multipoles `xi_ell(s)` to `P_ell(k)` via FFTLog.

    Convention (`pypower` / Beutler & McDonald 2021):
        `P_ell(k) = 4 pi * phase(ell) * int_0^inf ds s^2 xi_ell(s) j_ell(k s)`
    """
    s_arr = jnp.asarray(s)
    xi_arr = jnp.asarray(xi_poles)
    ells = tuple(int(e) for e in ells)

    if s_fft_range is None:
        s_np = np.asarray(s_arr, dtype=np.float64)
        s_lo = min(1e-2, float(s_np[0]))
        s_hi = max(1e4, float(s_np[-1]))
    else:
        s_lo, s_hi = float(s_fft_range[0]), float(s_fft_range[1])

    dtype = jnp.result_type(s_arr.dtype, xi_arr.dtype)
    s_grid = jnp.asarray(np.geomspace(s_lo, s_hi, int(n_fft)), dtype=dtype)

    pk_list = []
    k_ref = None
    for i, ell in enumerate(ells):
        xi_i = _log_interp_1d_jax(s_grid, s_arr, xi_arr[i], left_const=(ell == 0))
        k_g, h_val = fftlog_spherical_hankel(
            s_grid, xi_i, ell, bias=bias, lowring=True, r_range=(s_lo, s_hi)
        )
        pk_g = (4.0 * math.pi * _multipole_phase(ell)) * h_val
        if k_out is not None:
            pk_list.append(_log_interp_1d_jax(k_out, k_g, pk_g, left_const=(ell == 0)))
        else:
            if k_ref is None:
                k_ref = k_g
                pk_list.append(pk_g)
            else:
                pk_list.append(_log_interp_1d_jax(k_ref, k_g, pk_g, left_const=(ell == 0)))

    k_ret = jnp.asarray(k_out, dtype=dtype) if k_out is not None else k_ref
    return k_ret, jnp.stack(pk_list, axis=0)


# ---------------------------------------------------------------------------
# 3D Survey Window Matrix & Integral Constraints (GIC / RIC)
# ---------------------------------------------------------------------------


def _normalize_q_win_dict(
    q_win: jax.Array | Mapping[int, jax.Array],
) -> dict[int, jax.Array]:
    """Normalize `q_win` input to `{wa_order: array_of_shape_(n_q_ells, n_s)}`."""
    if isinstance(q_win, Mapping):
        return {int(k): jnp.asarray(v) for k, v in q_win.items()}
    return {0: jnp.asarray(q_win)}


def normalize_window_multipoles(
    s_win: jax.Array,
    q_win: jax.Array | Mapping[int, jax.Array],
    q_ells: Sequence[int] = (0, 2, 4),
) -> jax.Array | dict[int, jax.Array]:
    """Normalize configuration-space window multipoles so `Q_0^{(0)}(s -> 0) = 1`."""
    q_ells = tuple(int(e) for e in q_ells)
    if 0 not in q_ells:
        raise ValueError("q_ells must contain monopole ell=0 to normalize.")
    i0 = q_ells.index(0)
    if isinstance(q_win, Mapping):
        q0_0 = jnp.asarray(q_win[0])[i0, 0]
        return {int(n): jnp.asarray(v) / q0_0 for n, v in q_win.items()}
    arr = jnp.asarray(q_win)
    return arr / arr[i0, 0]


def _window_kernel_s(
    ell_out: int,
    ell_in: int,
    q_ells: Sequence[int],
    q_s: jax.Array,
) -> jax.Array:
    """Compute `W_{ell_out, ell_in}(s) = sum_p A_{ell_out, ell_in}^p Q_p(s)`."""
    out = jnp.zeros_like(q_s[0])
    for ip, p in enumerate(q_ells):
        c = gaunt_legendre_coupling(ell_out, ell_in, p)
        if c != 0.0:
            out = out + c * q_s[ip]
    return out


def _trapezoid_log_s_integral(s_grid: jax.Array, f_s: jax.Array) -> jax.Array:
    """Compute `4 pi int_0^inf ds s^2 f(s) = 4 pi int d(ln s) s^3 f(s)` along last axis."""
    ln_s = jnp.log(s_grid)
    dln = ln_s[1] - ln_s[0]
    integrand = (s_grid**3) * f_s
    # Trapezoidal rule on uniform ln(s) grid.
    return (4.0 * math.pi * dln) * (
        jnp.sum(integrand, axis=-1) - 0.5 * (integrand[..., 0] + integrand[..., -1])
    )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class WindowMatrix:
    """3D survey window convolution matrix `W_{ell_out, ell_in}^{(n)}(k_out, k_in)`.

    Attributes
    ----------
    matrix : jax.Array, shape `(n_ell_out, n_k_out, n_in_projs, n_k_in)`
        Discrete window convolution kernel including quadrature weights so that
        `P_obs[i, :] = sum_{j, m} matrix[i, :, j, m] * P_in[j, m]`.
    k_out : jax.Array, shape `(n_k_out,)`
    k_in : jax.Array, shape `(n_k_in,)`
    ells_out : tuple[int, ...]
    ells_in : tuple[int, ...]
    wa_orders_in : tuple[int, ...]
        Wide-angle order `n` for each input projection along axis 2.
    w_k0 : jax.Array | None, shape `(n_in_projs, n_k_in)`
        Monopole row `W_{0, ell_in}^{(n)}(k_out=0, k_in)` used for integral constraints.
    """

    matrix: jax.Array
    k_out: jax.Array
    k_in: jax.Array
    ells_out: tuple[int, ...]
    ells_in: tuple[int, ...]
    wa_orders_in: tuple[int, ...]
    w_k0: jax.Array | None = None

    def tree_flatten(self):
        children = (self.matrix, self.k_out, self.k_in, self.w_k0)
        aux = (self.ells_out, self.ells_in, self.wa_orders_in)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        ells_out, ells_in, wa_orders_in = aux
        matrix, k_out, k_in, w_k0 = children
        return cls(
            matrix=matrix,
            k_out=k_out,
            k_in=k_in,
            ells_out=ells_out,
            ells_in=ells_in,
            wa_orders_in=wa_orders_in,
            w_k0=w_k0,
        )

    def as_2d(self) -> jax.Array:
        """Return flattened 2D matrix of shape `(n_ell_out * n_k_out, n_in_projs * n_k_in)`."""
        no, nko, ni, nki = self.matrix.shape
        return self.matrix.reshape(no * nko, ni * nki)

    def apply(self, pk_in: jax.Array) -> jax.Array:
        """Convolve input theory multipoles `pk_in` of shape `(n_in_projs, n_k_in)`."""
        return jnp.einsum("oikj,kj->oi", self.matrix, jnp.asarray(pk_in))


def convolve_pk_multipoles(
    k_in: jax.Array,
    pk_in: jax.Array,
    s_win: jax.Array,
    q_win: jax.Array | Mapping[int, jax.Array],
    k_out: jax.Array,
    *,
    ells_out: Sequence[int] = (0, 2, 4),
    ells_in: Sequence[int] = (0, 2, 4),
    q_ells: Sequence[int] = (0, 2, 4),
    wa_orders_in: Sequence[int] | None = None,
    n_fft: int = 512,
    k_fft_range: tuple[float, float] | None = None,
    bias: float = -1.5,
) -> jax.Array:
    """Direct pure-JAX FFTLog convolution of `P_{ell_in}^{(n)}(k_in)` with `Q_p^{(n)}(s)`.

    Differentiable with respect to both `pk_in` and `q_win`.
    Returns convolved multipoles of shape `(len(ells_out), len(k_out))`.
    """
    k_in_arr = jnp.asarray(k_in)
    pk_in_arr = jnp.asarray(pk_in)
    s_win_arr = jnp.asarray(s_win)
    k_out_arr = jnp.asarray(k_out)
    ells_out = tuple(int(e) for e in ells_out)
    ells_in = tuple(int(e) for e in ells_in)
    q_ells = tuple(int(e) for e in q_ells)
    if wa_orders_in is None:
        wa_orders_in = tuple(0 for _ in ells_in)
    else:
        wa_orders_in = tuple(int(n) for n in wa_orders_in)

    q_dict = _normalize_q_win_dict(q_win)
    dtype = jnp.result_type(k_in_arr.dtype, pk_in_arr.dtype, k_out_arr.dtype)

    if k_fft_range is None:
        k_in_np = np.asarray(k_in_arr, dtype=np.float64)
        k_out_np = np.asarray(k_out_arr, dtype=np.float64)
        k_lo = min(1e-4, 0.05 * float(min(k_in_np[0], k_out_np[0])))
        k_hi = max(50.0, 20.0 * float(max(k_in_np[-1], k_out_np[-1])))
    else:
        k_lo, k_hi = float(k_fft_range[0]), float(k_fft_range[1])

    k_grid = jnp.asarray(np.geomspace(k_lo, k_hi, int(n_fft)), dtype=dtype)

    # Transform each input (ell_in, n) to configuration space s^n * xi_{ell_in}^{(n)}(s).
    xi_in_list = []
    s_grids = []
    for j, (ell_in, wa_n) in enumerate(zip(ells_in, wa_orders_in)):
        pk_j = _log_interp_1d_jax(k_grid, k_in_arr, pk_in_arr[j], left_const=(ell_in == 0 and wa_n == 0))
        f_k = pk_j * jnp.power(k_grid, -wa_n)
        s_g, h_val = fftlog_spherical_hankel(
            k_grid, f_k, ell_in, bias=bias, lowring=True, r_range=(k_lo, k_hi)
        )
        xi_s = (_multipole_phase(ell_in) / (2.0 * math.pi * math.pi)) * h_val
        s_grids.append(s_g)
        xi_in_list.append(xi_s)

    # Use s_grids[0] as the common configuration-space grid.
    s_common = s_grids[0]
    s_common_range = _fftlog_dual_range(k_lo, k_hi, int(n_fft), ells_in[0], bias, True)
    xi_common = [
        xi_in_list[0]
        if j == 0
        else _log_interp_1d_jax(s_common, s_grids[j], xi_in_list[j])
        for j in range(len(ells_in))
    ]

    # Interpolate Q_p^{(n)}(s) onto s_common (constant at s < s_win[0], zero at s > s_win[-1]).
    def _interp_q(q_arr: jax.Array) -> jax.Array:
        ls_dst = jnp.log(s_common)
        ls_src = jnp.log(s_win_arr)
        return jax.vmap(lambda row: jnp.interp(ls_dst, ls_src, row, left=row[0], right=0.0))(
            q_arr
        )

    q_common = {n: _interp_q(q_arr) for n, q_arr in q_dict.items()}

    # Multiply in configuration space and Hankel-transform back to k_out.
    p_out_list = []
    for ell_out in ells_out:
        xi_tilde = jnp.zeros_like(s_common)
        for j, (ell_in, wa_n) in enumerate(zip(ells_in, wa_orders_in)):
            if wa_n not in q_common:
                continue
            w_s = _window_kernel_s(ell_out, ell_in, q_ells, q_common[wa_n])
            xi_tilde = xi_tilde + w_s * xi_common[j]
        k_g, h_val = fftlog_spherical_hankel(
            s_common, xi_tilde, ell_out, bias=bias, lowring=True, r_range=s_common_range
        )
        p_g = (4.0 * math.pi * _multipole_phase(ell_out)) * h_val
        p_out_list.append(_log_interp_1d_jax(k_out_arr, k_g, p_g))

    return jnp.stack(p_out_list, axis=0)


# @sc [decision:fullshape_clustering.fullshape_window_and_cov]
def build_window_matrix(
    k_out: jax.Array,
    k_in: jax.Array,
    s_win: jax.Array,
    q_win: jax.Array | Mapping[int, jax.Array],
    *,
    ells_out: Sequence[int] = (0, 2, 4),
    ells_in: Sequence[int] = (0, 2, 4),
    q_ells: Sequence[int] = (0, 2, 4),
    wa_orders_in: Sequence[int] | None = None,
    n_fft: int = 512,
    k_fft_range: tuple[float, float] | None = None,
    bias: float = -1.5,
) -> WindowMatrix:
    """Construct the exact explicit 3D window matrix `W_{ell_out, ell_in}^{(n)}(k_out, k_in)`.

    Uses batched pure-JAX FFTLog over the `k_in` interpolation basis so that
    `W.apply(pk_in)` agrees with `convolve_pk_multipoles(pk_in)` to machine precision
    while remaining fully differentiable with respect to `q_win`.
    """
    k_out_arr = jnp.asarray(k_out)
    k_in_arr = jnp.asarray(k_in)
    s_win_arr = jnp.asarray(s_win)
    ells_out = tuple(int(e) for e in ells_out)
    ells_in = tuple(int(e) for e in ells_in)
    q_ells = tuple(int(e) for e in q_ells)
    if wa_orders_in is None:
        wa_orders_in = tuple(0 for _ in ells_in)
    else:
        wa_orders_in = tuple(int(n) for n in wa_orders_in)

    q_dict = _normalize_q_win_dict(q_win)
    first_q = next(iter(q_dict.values()))
    dtype = jnp.result_type(k_out_arr.dtype, k_in_arr.dtype, first_q.dtype)

    if k_fft_range is None:
        k_in_np = np.asarray(k_in_arr, dtype=np.float64)
        k_out_np = np.asarray(k_out_arr, dtype=np.float64)
        k_lo = min(1e-4, 0.05 * float(min(k_in_np[0], k_out_np[0])))
        k_hi = max(50.0, 20.0 * float(max(k_in_np[-1], k_out_np[-1])))
    else:
        k_lo, k_hi = float(k_fft_range[0]), float(k_fft_range[1])

    k_grid = jnp.asarray(np.geomspace(k_lo, k_hi, int(n_fft)), dtype=dtype)

    # Basis functions for linear interpolation in ln(k): shape (n_k_in, n_fft).
    # Constant left-extrapolation only for (ell_in=0, wa_n=0); zero-pad left for ell_in>0 or wa_n>=1.
    basis_in_const = _linear_interp_matrix_logx_jax(k_in_arr, k_grid, left_const=True, right_zero=True).T
    basis_in_zero = _linear_interp_matrix_logx_jax(k_in_arr, k_grid, left_const=False, right_zero=True).T

    # Step 1: Inverse Hankel transform of the k_in basis for each input (ell_in, wa_n).
    s_grids = []
    xi_basis_list = []
    for ell_in, wa_n in zip(ells_in, wa_orders_in):
        basis_in = basis_in_const if (ell_in == 0 and wa_n == 0) else basis_in_zero
        f_k = basis_in * jnp.power(k_grid, -wa_n)[None, :]
        s_g, h_val = fftlog_spherical_hankel(
            k_grid, f_k, ell_in, bias=bias, lowring=True, r_range=(k_lo, k_hi)
        )
        xi_b = (_multipole_phase(ell_in) / (2.0 * math.pi * math.pi)) * h_val
        s_grids.append(s_g)
        xi_basis_list.append(xi_b)  # (n_k_in, n_fft)

    s_common = s_grids[0]
    s_common_range = _fftlog_dual_range(k_lo, k_hi, int(n_fft), ells_in[0], bias, True)
    xi_common_list = []
    for j, (s_g, xi_b) in enumerate(zip(s_grids, xi_basis_list)):
        if j == 0:
            xi_common_list.append(xi_b)
        else:
            interp_s = _linear_interp_matrix_logx_jax(s_g, s_common, left_const=False, right_zero=True)
            xi_common_list.append(xi_b @ interp_s.T)

    # Interpolate Q_p^{(n)}(s) onto s_common (differentiable wrt q_win).
    ls_dst = jnp.log(s_common)
    ls_src = jnp.log(s_win_arr)

    def _interp_q(q_arr: jax.Array) -> jax.Array:
        return jax.vmap(lambda row: jnp.interp(ls_dst, ls_src, row, left=row[0], right=0.0))(
            q_arr
        )

    q_common = {n: _interp_q(q_arr) for n, q_arr in q_dict.items()}

    # Step 2: Multiply by W_{ell_out, ell_in}^{(n)}(s) and forward Hankel transform.
    n_k_out = k_out_arr.shape[0]
    n_k_in = k_in_arr.shape[0]
    blocks = []
    w_k0_rows = []

    for ell_out in ells_out:
        row_blocks = []
        for j, (ell_in, wa_n) in enumerate(zip(ells_in, wa_orders_in)):
            if wa_n not in q_common:
                row_blocks.append(jnp.zeros((n_k_out, n_k_in), dtype=dtype))
                continue
            w_s = _window_kernel_s(ell_out, ell_in, q_ells, q_common[wa_n])
            prod_s = xi_common_list[j] * w_s[None, :]  # (n_k_in, n_fft)
            k_g, h_val = fftlog_spherical_hankel(
                s_common, prod_s, ell_out, bias=bias, lowring=True, r_range=s_common_range
            )
            p_g = (4.0 * math.pi * _multipole_phase(ell_out)) * h_val  # (n_k_in, n_fft)
            i_out = _linear_interp_matrix_logx_jax(k_g, k_out_arr, left_const=False, right_zero=True)
            block = i_out @ p_g.T  # (n_k_out, n_k_in)
            row_blocks.append(block)
        blocks.append(jnp.stack(row_blocks, axis=1))  # (n_k_out, n_in_projs, n_k_in)

    # Monopole row at k_out = 0: W_{0, ell_in}^{(n)}(0, k_in) for GIC/RIC.
    for j, (ell_in, wa_n) in enumerate(zip(ells_in, wa_orders_in)):
        if wa_n not in q_common:
            w_k0_rows.append(jnp.zeros((n_k_in,), dtype=dtype))
        else:
            w_s0 = _window_kernel_s(0, ell_in, q_ells, q_common[wa_n])
            prod_s0 = xi_common_list[j] * w_s0[None, :]
            w_k0_rows.append(_trapezoid_log_s_integral(s_common, prod_s0))

    mat = jnp.stack(blocks, axis=0)  # (n_ell_out, n_k_out, n_in_projs, n_k_in)
    w_k0 = jnp.stack(w_k0_rows, axis=0)  # (n_in_projs, n_k_in)
    return WindowMatrix(
        matrix=mat,
        k_out=k_out_arr,
        k_in=k_in_arr,
        ells_out=ells_out,
        ells_in=ells_in,
        wa_orders_in=wa_orders_in,
        w_k0=w_k0,
    )


def window_power_multipoles(
    s_win: jax.Array,
    q_win: jax.Array,
    k_out: jax.Array,
    *,
    ells_out: Sequence[int] = (0, 2, 4),
    q_ells: Sequence[int] = (0, 2, 4),
    n_fft: int = 512,
    s_fft_range: tuple[float, float] | None = None,
    bias: float = -1.5,
) -> tuple[jax.Array, jax.Array]:
    """Compute window power-spectrum multipoles `P_{W,ell}(k_out)` and `P_{W,0}(0)`.

    Defined by:
        `P_{W,ell}(k) = 4 pi * phase(ell) * int_0^inf ds s^2 Q_ell(s) j_ell(k s)`
        `P_{W,0}(0)   = 4 pi * int_0^inf ds s^2 Q_0(s)`
    """
    s_arr = jnp.asarray(s_win)
    q_arr = jnp.asarray(q_win)
    k_arr = jnp.asarray(k_out)
    ells_out = tuple(int(e) for e in ells_out)
    q_ells = tuple(int(e) for e in q_ells)
    dtype = jnp.result_type(s_arr.dtype, q_arr.dtype, k_arr.dtype)

    if s_fft_range is None:
        s_np = np.asarray(s_arr, dtype=np.float64)
        k_np = np.asarray(k_arr, dtype=np.float64)
        s_lo = min(1e-2, 0.05 * float(s_np[0]))
        s_hi = max(1e4, 5.0 * float(s_np[-1]), 2.0 / max(float(k_np[0]), 1e-6))
    else:
        s_lo, s_hi = float(s_fft_range[0]), float(s_fft_range[1])

    s_grid = jnp.asarray(np.geomspace(s_lo, s_hi, int(n_fft)), dtype=dtype)
    ls_dst = jnp.log(s_grid)
    ls_src = jnp.log(s_arr)
    q_grid = jax.vmap(lambda row: jnp.interp(ls_dst, ls_src, row, left=row[0], right=0.0))(q_arr)

    pw_0 = jnp.zeros((), dtype=dtype)
    if 0 in q_ells:
        pw_0 = _trapezoid_log_s_integral(s_grid, q_grid[q_ells.index(0)])

    pw_list = []
    lk_out = jnp.log(k_arr)
    for ell in ells_out:
        if ell in q_ells:
            idx = q_ells.index(ell)
            k_g, h_val = fftlog_spherical_hankel(
                s_grid, q_grid[idx], ell, bias=bias, lowring=True, r_range=(s_lo, s_hi)
            )
            p_g = (4.0 * math.pi * _multipole_phase(ell)) * h_val
            left_val = pw_0 if ell == 0 else 0.0
            pw_list.append(jnp.interp(lk_out, jnp.log(k_g), p_g, left=left_val, right=0.0))
        else:
            pw_list.append(jnp.zeros_like(k_arr, dtype=dtype))

    return jnp.stack(pw_list, axis=0), pw_0


def global_integral_constraint_window(
    window: WindowMatrix,
    s_win: jax.Array,
    q_win: jax.Array | Mapping[int, jax.Array],
    *,
    q_ells: Sequence[int] = (0, 2, 4),
    n_fft: int = 512,
    s_fft_range: tuple[float, float] | None = None,
    bias: float = -1.5,
) -> WindowMatrix:
    """Apply the Global Integral Constraint (GIC) to `window`.

    Computes `W^{GIC}_{ell, ell'}(k, k') = W_{ell, ell'}(k, k') - W^{GIC}_ell(k) W_{0, ell'}(0, k')`
    where `W^{GIC}_ell(k) = P_{W,ell}(k) / P_{W,0}(0)`, enforcing `tilde_P_0^{GIC}(0) = 0`.
    """
    if window.w_k0 is None:
        raise ValueError("WindowMatrix.w_k0 is required for GIC; build via build_window_matrix.")
    q_dict = _normalize_q_win_dict(q_win)
    pw_k, pw_0 = window_power_multipoles(
        s_win,
        q_dict[0],
        window.k_out,
        ells_out=window.ells_out,
        q_ells=q_ells,
        n_fft=n_fft,
        s_fft_range=s_fft_range,
        bias=bias,
    )
    w_gic_k = pw_k / pw_0  # (n_ell_out, n_k_out)
    correction = jnp.einsum("ok,ij->okij", w_gic_k, window.w_k0)
    new_w_k0 = jnp.zeros_like(window.w_k0)
    return WindowMatrix(
        matrix=window.matrix - correction,
        k_out=window.k_out,
        k_in=window.k_in,
        ells_out=window.ells_out,
        ells_in=window.ells_in,
        wa_orders_in=window.wa_orders_in,
        w_k0=new_w_k0,
    )


def radial_integral_constraint_window(
    window: WindowMatrix,
    shell_windows: Sequence[WindowMatrix],
    shell_s_win: Sequence[jax.Array],
    shell_q_win: Sequence[jax.Array | Mapping[int, jax.Array]],
    shell_weights: jax.Array,
    *,
    q_ells: Sequence[int] = (0, 2, 4),
    n_fft: int = 512,
    shell_s_fft_ranges: Sequence[tuple[float, float] | None] | None = None,
    bias: float = -1.5,
) -> WindowMatrix:
    """Apply multi-shell Radial Integral Constraint (RIC) to `window`.

    Following de Mattia & Ruhlmann-Kleider (2019), subtracts the radial-shell-averaged
    zero-mode contribution:
        `W^{RIC} = W - sum_a f_a * (P_{W,ell}^{(a)}(k) / P_{W,0}^{(a)}(0)) * W_{0,ell'}^{(a)}(0, k')`
    Reduces identically to `global_integral_constraint_window` for 1 shell with weight 1.
    """
    weights = jnp.asarray(shell_weights)
    correction = jnp.zeros_like(window.matrix)
    w_k0_corr = jnp.zeros_like(window.w_k0) if window.w_k0 is not None else None
    for a, (sw, s_a, q_a) in enumerate(zip(shell_windows, shell_s_win, shell_q_win)):
        if sw.w_k0 is None:
            raise ValueError("Each shell WindowMatrix must have w_k0 populated.")
        q_dict = _normalize_q_win_dict(q_a)
        s_range_a = None if shell_s_fft_ranges is None else shell_s_fft_ranges[a]
        pw_k, pw_0 = window_power_multipoles(
            s_a,
            q_dict[0],
            window.k_out,
            ells_out=window.ells_out,
            q_ells=q_ells,
            n_fft=n_fft,
            s_fft_range=s_range_a,
            bias=bias,
        )
        w_a_k = pw_k / pw_0
        correction = correction + weights[a] * jnp.einsum("ok,ij->okij", w_a_k, sw.w_k0)
        if w_k0_corr is not None:
            w_k0_corr = w_k0_corr + weights[a] * sw.w_k0

    return WindowMatrix(
        matrix=window.matrix - correction,
        k_out=window.k_out,
        k_in=window.k_in,
        ells_out=window.ells_out,
        ells_in=window.ells_in,
        wa_orders_in=window.wa_orders_in,
        w_k0=(window.w_k0 - w_k0_corr) if window.w_k0 is not None else None,
    )


def apply_integral_constraint(
    window: WindowMatrix,
    w_ic_matrix: jax.Array,
) -> WindowMatrix:
    """Subtract a precomputed integral-constraint matrix `w_ic_matrix` (e.g. from shuffled randoms)."""
    return WindowMatrix(
        matrix=window.matrix - jnp.asarray(w_ic_matrix),
        k_out=window.k_out,
        k_in=window.k_in,
        ells_out=window.ells_out,
        ells_in=window.ells_in,
        wa_orders_in=window.wa_orders_in,
        w_k0=window.w_k0,
    )


# ---------------------------------------------------------------------------
# Yamamoto Wide-Angle Expansion & Line-of-Sight Evolution
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _wide_angle_geom_coeff(ell_out: int, ell_in: int, order: int) -> float:
    """Exact geometric wide-angle coupling `G^{(order)}_{ell_out, ell_in}` for first-point LOS.

    Derived from expanding `L_{ell_in}(mu_mid(mu, x))` in powers of `x = s / d` where
    `s = s_1 - s_2`, `d = s_1`, `mu = s_hat . d_hat`, and
    `mu_mid = (mu - x/2) / sqrt(1 - x*mu + x^2/4)`:
      - `order = 0`: `delta_{ell_out, ell_in}`
      - `order = 1`: projection of `-1/2 (1 - mu^2) L'_{ell_in}(mu)` onto `L_{ell_out}(mu)`
      - `order = 2`: projection of `1/8 [(1 - mu^2)^2 L''_{ell_in} - 3 mu (1 - mu^2) L'_{ell_in}]`
    """
    ell_out, ell_in, order = int(ell_out), int(ell_in), int(order)
    if order == 0:
        return 1.0 if ell_out == ell_in else 0.0
    if order not in (1, 2):
        raise ValueError(f"Wide-angle order must be 0, 1, or 2; got {order}.")

    n_quad = max(32, ell_out + ell_in + 8)
    mu, w = np_legendre.leggauss(n_quad)
    c_in = np.zeros(ell_in + 1)
    c_in[ell_in] = 1.0
    dc = np_legendre.legder(c_in, 1)
    if order == 1:
        f = -0.5 * (1.0 - mu * mu) * np_legendre.legval(mu, dc)
    else:
        d2c = np_legendre.legder(c_in, 2)
        f = 0.125 * (
            (1.0 - mu * mu) ** 2 * np_legendre.legval(mu, d2c)
            - 3.0 * mu * (1.0 - mu * mu) * np_legendre.legval(mu, dc)
        )
    c_out = np.zeros(ell_out + 1)
    c_out[ell_out] = 1.0
    val = (2 * ell_out + 1) / 2.0 * float(np.sum(w * f * np_legendre.legval(mu, c_out)))
    return 0.0 if abs(val) < 1e-13 else val


def wide_angle_xi_coupling(
    ells_out: Sequence[int],
    ells_in: Sequence[int],
    *,
    order: int = 1,
    los: str = "firstpoint",
) -> jax.Array:
    """Geometric configuration-space wide-angle coupling matrix `G^{(order)}_{ell_out, ell_in}`.

    Maps plane-parallel multipoles `xi_{ell_in}^{(0)}(s)` to wide-angle multipoles
    `xi_{ell_out}^{(order)}(s) = sum_{ell_in} G^{(order)}_{ell_out, ell_in} xi_{ell_in}^{(0)}(s)`.
    """
    if los not in ("firstpoint", "endpoint", "midpoint"):
        raise ValueError(f"los must be 'firstpoint', 'endpoint', or 'midpoint', got {los!r}.")
    ells_out = tuple(int(e) for e in ells_out)
    ells_in = tuple(int(e) for e in ells_in)
    mat = np.zeros((len(ells_out), len(ells_in)), dtype=np.float64)
    for i, lo in enumerate(ells_out):
        for j, li in enumerate(ells_in):
            if los == "midpoint":
                mat[i, j] = 1.0 if (order == 0 and lo == li) else 0.0
            else:
                mat[i, j] = _wide_angle_geom_coeff(lo, li, order)
    return jnp.asarray(mat)


def log_k_diff_matrices(k: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Build 3-point Lagrange 1st and 2nd derivative matrices `(D1, D2)` in `ln k`.

    `D1 @ f ≈ k df/dk = df/d(ln k)` and `D2 @ f ≈ d^2 f / d(ln k)^2`,
    second-order accurate on arbitrary (linear or log-spaced) strictly increasing `k`.
    """
    k_arr = jnp.asarray(k)
    x = jnp.log(k_arr)
    n = x.shape[0]
    if n < 3:
        raise ValueError(f"Need at least 3 k-points for differentiation matrices, got {n}.")
    dtype = k_arr.dtype

    # For each point i, choose 3-point stencil indices (i0, i1, i2).
    idx = np.arange(n)
    i0 = np.clip(idx - 1, 0, n - 3)
    i1 = i0 + 1
    i2 = i0 + 2

    x0 = x[i0]
    x1 = x[i1]
    x2 = x[i2]
    xi = x

    # Lagrange basis derivatives at xi:
    # L0(t) = (t - x1)(t - x2) / ((x0 - x1)(x0 - x2))
    d0 = (x0 - x1) * (x0 - x2)
    d1 = (x1 - x0) * (x1 - x2)
    d2 = (x2 - x0) * (x2 - x1)

    w1_0 = (2.0 * xi - x1 - x2) / d0
    w1_1 = (2.0 * xi - x0 - x2) / d1
    w1_2 = (2.0 * xi - x0 - x1) / d2

    w2_0 = 2.0 / d0
    w2_1 = 2.0 / d1
    w2_2 = 2.0 / d2

    rows = jnp.arange(n)
    D1 = jnp.zeros((n, n), dtype=dtype)
    D1 = D1.at[rows, i0].set(w1_0)
    D1 = D1.at[rows, i1].set(w1_1)
    D1 = D1.at[rows, i2].set(w1_2)

    D2 = jnp.zeros((n, n), dtype=dtype)
    D2 = D2.at[rows, i0].set(w2_0)
    D2 = D2.at[rows, i1].set(w2_1)
    D2 = D2.at[rows, i2].set(w2_2)
    return D1, D2


def _bessel_k_operator(
    ell_out: int,
    ell_in: int,
    order: int,
    eye: jax.Array,
    D1: jax.Array,
    D2: jax.Array,
) -> jax.Array:
    """Exact differential operator in `ln k` mapping `P_{ell_in}^{(0)}(k)` to `P_{ell_out}^{(order)}(k)`.

    Matches the exact `s^order * xi_{ell_in}^{(0)}(s)` spherical Hankel transform with
    `pypower` real-multipole phase convention (`i^ell` absorbed for odd `ell`).
    """
    dl = ell_out - ell_in
    if order == 0:
        return eye if dl == 0 else jnp.zeros_like(eye)

    if order == 1:
        # Phase factor:
        #   ell_out = ell_in - 1: s j_{l-1} = k^{-(l+1)} d/dk [k^{l+1} j_l] -> (l + 1 + D1)
        #   ell_out = ell_in + 1: s j_{l+1} = -k^l d/dk [k^{-l} j_l] -> -(-l + D1)
        # Combined with (-i)^{ell_out} / (-i)^{ell_in} and i^{ell_out} (real convention):
        # For even ell_in, odd ell_out:
        #   (-i)^{ell_out} * i^{ell_out} = +1, and 1 / (-i)^{ell_in} = (-1)^{ell_in/2}.
        #   Wait: let's match our verified signs directly:
        #     (l_in=2 -> l_out=1): -(3 + D1)  times G^(1)_{1,2} = -3/5 => +3/5 (3 + D1)
        #     (l_in=2 -> l_out=3): +(-2 + D1) times G^(1)_{3,2} = +3/5 => +3/5 (-2 + D1)
        #     (l_in=4 -> l_out=3): +(5 + D1)  times G^(1)_{3,4} = -10/9 => -10/9 (5 + D1)
        #     (l_in=4 -> l_out=5): -(-4 + D1) times G^(1)_{5,4} = +10/9 => -10/9 (-4 + D1)
        # Pattern: sign_in = (-1)^{ell_in // 2} (which is -1 for l_in=2, +1 for l_in=4):
        #   dl = -1: +sign_in * (ell_in + 1 + D1)
        #   dl = +1: -sign_in * (-ell_in + D1)
        sign_in = _multipole_phase(ell_in)
        if dl == -1:
            return sign_in * ((ell_in + 1) * eye + D1)
        if dl == 1:
            return -sign_in * (-ell_in * eye + D1)
        return jnp.zeros_like(eye)

    if order == 2:
        # Exact second-order Bessel differential operators (even -> even):
        #   dl =  0: [ell_in(ell_in + 1) - D1 - D2]
        #   dl = -2: -(ell_in - 1 + D1)(ell_in + 1 + D1)
        #          = -[(ell_in^2 - 1) + 2*ell_in*D1 + D2]
        #   dl = +2: -(-ell_in - 2 + D1)(-ell_in + D1)
        #          = -[ell_in*(ell_in + 2) - 2*(ell_in + 1)*D1 + D2]
        if dl == 0:
            return (ell_in * (ell_in + 1)) * eye - D1 - D2
        if dl == -2:
            return -((ell_in * ell_in - 1) * eye + (2 * ell_in) * D1 + D2)
        if dl == 2:
            return -((ell_in * (ell_in + 2)) * eye - (2 * (ell_in + 1)) * D1 + D2)
        return jnp.zeros_like(eye)

    raise ValueError(f"Unsupported wide-angle order {order}.")


def build_wide_angle_matrix(
    k: jax.Array,
    *,
    ells_in: Sequence[int] = (0, 2, 4),
    projs_out: Sequence[tuple[int, int]] | None = None,
    orders: Sequence[int] = (0, 1),
    los: str = "firstpoint",
) -> tuple[jax.Array, tuple[tuple[int, int], ...]]:
    """Build the Yamamoto wide-angle expansion matrix `M` in `pypower` / `desilike` convention.

    Maps plane-parallel theory multipoles `P_{ell_in}^{(0)}(k)` of shape `(n_ell_in, n_k)`
    to wide-angle multipoles `P_{ell_out}^{(n)}(k)` of shape `(n_projs_out, n_k)` via:
        `P_wa = jnp.einsum("oikj,kj->oi", M, P_in)`

    Parameters
    ----------
    k : array, shape `(n_k,)`
        Wavenumber grid.
    ells_in : sequence of int
        Plane-parallel input multipoles (typically `(0, 2, 4)`).
    projs_out : sequence of `(ell, wa_order)`, optional
        Explicit output projections. If None, constructed from `orders`:
        order 0 -> `(0, 0), (2, 0), (4, 0)`, order 1 -> `(1, 1), (3, 1)`,
        order 2 -> `(0, 2), (2, 2), (4, 2)`.
    orders : sequence of int
        Wide-angle orders to include when `projs_out` is None.
    los : str
        Line-of-sight definition: `"firstpoint"` (alias `"endpoint"`) or `"midpoint"`.

    Returns
    -------
    M : jax.Array, shape `(n_projs_out, n_k, n_ell_in, n_k)`
    projs_out : tuple[tuple[int, int], ...]
    """
    k_arr = jnp.asarray(k)
    ells_in = tuple(int(e) for e in ells_in)
    if projs_out is None:
        plist = []
        for n in orders:
            if n == 0:
                plist.extend((e, 0) for e in ells_in)
            elif n == 1:
                plist.extend([(1, 1), (3, 1)])
            elif n == 2:
                plist.extend((e, 2) for e in ells_in)
            else:
                raise ValueError(f"Unsupported wide-angle order {n}.")
        projs_out = tuple(plist)
    else:
        projs_out = tuple((int(e), int(n)) for e, n in projs_out)

    n_k = k_arr.shape[0]
    dtype = k_arr.dtype
    eye = jnp.eye(n_k, dtype=dtype)
    D1, D2 = log_k_diff_matrices(k_arr)

    rows = []
    for ell_out, order in projs_out:
        cols = []
        for ell_in in ells_in:
            if los == "midpoint":
                g_coeff = 1.0 if (order == 0 and ell_out == ell_in) else 0.0
            else:
                g_coeff = _wide_angle_geom_coeff(ell_out, ell_in, order)
            if g_coeff == 0.0:
                cols.append(jnp.zeros((n_k, n_k), dtype=dtype))
            else:
                op = _bessel_k_operator(ell_out, ell_in, order, eye, D1, D2)
                cols.append(g_coeff * op)
        rows.append(jnp.stack(cols, axis=1))  # (n_k, n_ell_in, n_k)

    return jnp.stack(rows, axis=0), projs_out


def wide_angle_pk_multipoles(
    k: jax.Array,
    pk_poles: jax.Array,
    *,
    ells_in: Sequence[int] = (0, 2, 4),
    projs_out: Sequence[tuple[int, int]] | None = None,
    orders: Sequence[int] = (0, 1),
    los: str = "firstpoint",
) -> tuple[jax.Array, tuple[tuple[int, int], ...]]:
    """Compute wide-angle multipoles `P_{ell}^{(n)}(k)` from plane-parallel `P_{ell_in}^{(0)}(k)`."""
    M, projs = build_wide_angle_matrix(
        k, ells_in=ells_in, projs_out=projs_out, orders=orders, los=los
    )
    pk_wa = jnp.einsum("oikj,kj->oi", M, jnp.asarray(pk_poles))
    return pk_wa, projs


def effective_redshift(
    z: jax.Array,
    nz: jax.Array,
    w_fkp: jax.Array,
    dv_dz: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute pair-weighted effective redshift, variance, and normalized radial kernel.

    Uses the standard FKP pair-weighting kernel `W_pair(z) ∝ n(z)^2 w_FKP(z)^2 (dV/dz)`.

    Returns `(z_eff, sigma_z2, pair_weights)` where `int dz pair_weights(z) = 1`.
    """
    z_arr = jnp.asarray(z)
    raw = (jnp.asarray(nz) ** 2) * (jnp.asarray(w_fkp) ** 2) * jnp.asarray(dv_dz)
    norm = jnp.trapezoid(raw, z_arr)
    pair_weights = raw / norm
    z_eff = jnp.trapezoid(z_arr * pair_weights, z_arr)
    sigma_z2 = jnp.trapezoid(((z_arr - z_eff) ** 2) * pair_weights, z_arr)
    return z_eff, sigma_z2, pair_weights


def los_evolution_average(
    z: jax.Array,
    pk_z: jax.Array,
    pair_weights: jax.Array,
) -> jax.Array:
    """Integrate redshift-dependent spectra `pk_z` across the radial selection kernel.

    Parameters
    ----------
    z : array, shape `(n_z,)`
    pk_z : array, shape `(n_z, ...)`
        Spectra evaluated at each redshift `z` (e.g., `(n_z, n_ell, n_k)`).
    pair_weights : array, shape `(n_z,)`
        Radial selection weights (normalized automatically if not unit-integral).
    """
    z_arr = jnp.asarray(z)
    w_arr = jnp.asarray(pair_weights)
    w_norm = w_arr / jnp.trapezoid(w_arr, z_arr)
    pk_arr = jnp.asarray(pk_z)
    expand_shape = (z_arr.shape[0],) + (1,) * (pk_arr.ndim - 1)
    return jnp.trapezoid(pk_arr * w_norm.reshape(expand_shape), z_arr, axis=0)


def radial_selection_alpha(
    chi: jax.Array,
    nz: jax.Array,
    w_fkp: jax.Array | None = None,
) -> jax.Array:
    """Compute radial selection logarithmic slope `alpha(chi) = d ln(chi^2 n_bar w_FKP) / d ln(chi)`."""
    chi_arr = jnp.asarray(chi)
    nz_arr = jnp.asarray(nz)
    if w_fkp is not None:
        nz_arr = nz_arr * jnp.asarray(w_fkp)
    phi = (chi_arr**2) * jnp.maximum(nz_arr, 1e-30)
    D1, _ = log_k_diff_matrices(chi_arr)
    return D1 @ jnp.log(phi)


# ---------------------------------------------------------------------------
# Fiber Assignment / PIP / Angular Upweighting Hooks
# ---------------------------------------------------------------------------


def theta_cut_window_multipoles(
    s: jax.Array,
    theta_cut_rad: float | jax.Array,
    chi_eff: float | jax.Array,
    *,
    q_ells: Sequence[int] = (0, 2, 4),
    chi_grid: jax.Array | None = None,
    chi_weights: jax.Array | None = None,
) -> jax.Array:
    """Analytic Legendre multipoles `Q_p^{theta-cut}(s)` of a small-angle `theta`-cut mask.

    Removing pairs with angular separation `theta < theta_cut` removes `|mu| > mu_cut(s)`
    where `mu_cut(s) = sqrt(max(0, 1 - (chi * theta_cut / s)^2))` (Pinol et al. 2017;
    DESI 2024 `theta`-cut method).

    For even `p`:
        `Q_0(s) = mu_cut(s)`
        `Q_p(s) = L_{p+1}(mu_cut(s)) - L_{p-1}(mu_cut(s))`   (`p >= 2`)
    Odd `p` vanish by symmetry.

    If `chi_grid` and `chi_weights` are provided, integrates `Q_p^{theta-cut}(s; chi)`
    smoothly over the pair-distance distribution `p(chi)`.
    """
    s_arr = jnp.asarray(s)
    theta = jnp.asarray(theta_cut_rad)
    q_ells = tuple(int(e) for e in q_ells)

    def _for_chi(chi_val: jax.Array) -> jax.Array:
        s_perp_cut = chi_val * theta
        ratio2 = (s_perp_cut / jnp.maximum(s_arr, 1e-30)) ** 2
        # Safe-sqrt pattern so jax.grad never evaluates d/dx sqrt(x) at x = 0.
        arg = 1.0 - ratio2
        safe_arg = jnp.where(arg > 0.0, arg, 1.0)
        mu_cut = jnp.where(arg > 0.0, jnp.sqrt(safe_arg), 0.0)
        out = []
        for p in q_ells:
            if p == 0:
                out.append(mu_cut)
            elif p % 2 == 1:
                out.append(jnp.zeros_like(mu_cut))
            else:
                out.append(legendre(p + 1, mu_cut) - legendre(p - 1, mu_cut))
        return jnp.stack(out, axis=0)

    if chi_grid is not None and chi_weights is not None:
        cg = jnp.asarray(chi_grid)
        cw = jnp.asarray(chi_weights)
        cw = cw / jnp.trapezoid(cw, cg)
        q_all = jax.vmap(_for_chi)(cg)  # (n_chi, n_q_ells, n_s)
        return jnp.trapezoid(q_all * cw[:, None, None], cg, axis=0)

    return _for_chi(jnp.asarray(chi_eff))


def apply_theta_cut_to_window(
    s_win: jax.Array,
    q_win: jax.Array,
    theta_cut_rad: float | jax.Array,
    chi_eff: float | jax.Array,
    *,
    q_ells: Sequence[int] = (0, 2, 4),
    q_cut_ells: Sequence[int] | None = None,
    chi_grid: jax.Array | None = None,
    chi_weights: jax.Array | None = None,
) -> jax.Array:
    """Multiply configuration-space window `Q(s, mu)` by the `theta`-cut mask `M_theta(s, mu)`.

    Computes `Q_ell^{cut}(s) = sum_{ell', p} A_{ell, ell'}^p Q_p^{theta-cut}(s) Q_{ell'}(s)`
    using exact Gaunt Legendre couplings.
    """
    q_ells = tuple(int(e) for e in q_ells)
    if q_cut_ells is None:
        q_cut_ells = tuple(range(0, 2 * max(q_ells) + 1, 2))
    else:
        q_cut_ells = tuple(int(e) for e in q_cut_ells)

    q_arr = jnp.asarray(q_win)
    q_cut = theta_cut_window_multipoles(
        s_win,
        theta_cut_rad,
        chi_eff,
        q_ells=q_cut_ells,
        chi_grid=chi_grid,
        chi_weights=chi_weights,
    )
    out = []
    for ell_out in q_ells:
        acc = jnp.zeros_like(q_arr[0])
        for j, ell_in in enumerate(q_ells):
            for ip, p in enumerate(q_cut_ells):
                c = gaunt_legendre_coupling(ell_out, ell_in, p)
                if c != 0.0:
                    acc = acc + c * q_cut[ip] * q_arr[j]
        out.append(acc)
    return jnp.stack(out, axis=0)


def pip_angular_upweights(
    dd_parent: jax.Array,
    dd_fiber: jax.Array,
    *,
    dr_parent: jax.Array | None = None,
    dr_fiber: jax.Array | None = None,
    eps: float = 1e-12,
) -> tuple[jax.Array, jax.Array | None]:
    """Bianchi & Percival (2017) angular upweighting ratios for PIP fiber assignment.

    Computes:
        `w_ang^{DD}(theta) = DD_parent(theta) / DD_fiber(theta)`
        `w_ang^{DR}(theta) = DR_parent(theta) / DR_fiber(theta)` (if provided)
    with safe zero-count fallback to `1.0`.
    """
    dd_p = jnp.asarray(dd_parent)
    dd_f = jnp.asarray(dd_fiber)
    w_dd = jnp.where(dd_f > eps, dd_p / jnp.where(dd_f > eps, dd_f, 1.0), 1.0)
    if dr_parent is None or dr_fiber is None:
        return w_dd, None
    dr_p = jnp.asarray(dr_parent)
    dr_f = jnp.asarray(dr_fiber)
    w_dr = jnp.where(dr_f > eps, dr_p / jnp.where(dr_f > eps, dr_f, 1.0), 1.0)
    return w_dd, w_dr


def _two_j1_over_x_jax(x: jax.Array, n_cheb: int = 32) -> jax.Array:
    """Pure-JAX `2 J_1(x) / x` via Gauss-Chebyshev (2nd kind) Poisson integral.

    Exact to `~6e-16` for `|x| <= 20`, smooth and singularity-free at `x = 0`.
    """
    j = np.arange(1, n_cheb + 1, dtype=np.float64)
    th = j * np.pi / (n_cheb + 1)
    w = jnp.asarray((2.0 / (n_cheb + 1)) * (np.sin(th) ** 2), dtype=x.dtype)
    t = jnp.asarray(np.cos(th), dtype=x.dtype)
    return jnp.sum(w * jnp.cos(x[..., None] * t), axis=-1)


def fiber_collision_tophat_delta_pk(
    k: jax.Array,
    d_fc: float | jax.Array,
    f_s: float | jax.Array,
    *,
    ells: Sequence[int] = (0, 2, 4),
) -> jax.Array:
    """Hahn et al. (2017, eq. 21) uncorrelated top-hat fiber-collision multipole subtraction.

    The 2D transverse top-hat deficit `Delta xi^{uncorr}(s_perp, s_par) = -f_s W_2D(s_perp / D_fc)`
    Fourier-transforms to `-f_s (pi D_fc^2) [2 J_1(k_perp D_fc)/(k_perp D_fc)] * (2 pi) delta_D(k_par)`.
    Projecting onto Legendre multipoles using `delta_D(k_par) = delta_D(mu) / k` gives:
        `Delta P_ell^{fc,uncorr}(k) = -f_s * (2*ell + 1) * L_ell(0) * (pi^2 D_fc^2 / k) * [2 J_1(k D_fc) / (k D_fc)]`
    with units `(Mpc/h)^3`, `1/k` scaling, and `Delta P_2 / Delta P_0 = -5/2`, `Delta P_4 / Delta P_0 = +27/8`.
    """
    k_arr = jnp.asarray(k)
    d_fc_arr = jnp.asarray(d_fc)
    f_s_arr = jnp.asarray(f_s)
    ells = tuple(int(e) for e in ells)
    dtype = jnp.result_type(k_arr.dtype, d_fc_arr.dtype, f_s_arr.dtype)

    w_2d = _two_j1_over_x_jax(k_arr * d_fc_arr)  # (n_k,)
    base = -f_s_arr * (math.pi**2) * (d_fc_arr**2) * w_2d / k_arr

    out = []
    zero = jnp.zeros((), dtype=dtype)
    for ell in ells:
        if ell % 2 == 1:
            out.append(jnp.zeros_like(k_arr, dtype=dtype))
        else:
            leg0 = legendre(ell, zero)
            out.append((2 * ell + 1) * leg0 * base)
    return jnp.stack(out, axis=0)


# ---------------------------------------------------------------------------
# Spectrophotometric / Photo-z Radial Smearing (SPHEREx / LSx / sigma_NMAD ~ 0.01)
# ---------------------------------------------------------------------------


def sigma_r_from_sigma_nmad(
    sigma_nmad: float | jax.Array,
    z: float | jax.Array,
    H_z: float | jax.Array,
) -> jax.Array:
    """Convert `sigma_NMAD = sigma_z / (1 + z)` to comoving radial smearing `sigma_r`.

    `sigma_r = (c / H(z)) * (1 + z) * sigma_NMAD`, in Mpc for `H_z` in km/s/Mpc and in Mpc/h for
    `H_z = 100 E(z)`.
    For `sigma_NMAD = 0.01` at `z = 0.5–1.0`, `sigma_r ~ 34 Mpc/h` (`~50 Mpc`).
    """
    return C_KMS * (1.0 + jnp.asarray(z)) * jnp.asarray(sigma_nmad) / jnp.asarray(H_z)


def photoz_characteristic_fn(
    k_par: jax.Array,
    sigma_r: float | jax.Array,
    *,
    model: str = "gaussian",
    f_tail: float | jax.Array = 0.0,
    sigma_r_tail: float | jax.Array | None = None,
    f_cat: float | jax.Array = 0.0,
) -> jax.Array:
    """1D Fourier characteristic function `G(k_par)` of a radial redshift error PDF.

    Supported models (all multiplied by catastrophic outlier dilution `(1 - f_cat)`):
    - `"gaussian"`: `exp(-0.5 * (k_par * sigma_r)^2)` -> auto `|G|^2 = exp(-(k_par * sigma_r)^2)`.
    - `"lorentzian"`: `(1 + 0.5 * (k_par * sigma_r)^2)^{-1}` (Laplace wings in real space,
      same variance `sigma_r^2` as the Gaussian).
    - `"double_gaussian"`: `(1 - f_tail) exp(-0.5 (k_par sigma_r)^2)
      + f_tail exp(-0.5 (k_par sigma_r_tail)^2)`.
    - `"cauchy"` / `"exponential_k"`: `exp(-|k_par| * sigma_r)` (Cauchy wings in real space).
    """
    kp = jnp.asarray(k_par)
    sr = jnp.asarray(sigma_r)
    x = kp * sr
    x2 = x * x

    if model == "gaussian":
        g_core = jnp.exp(-0.5 * x2)
    elif model == "lorentzian":
        g_core = 1.0 / (1.0 + 0.5 * x2)
    elif model == "double_gaussian":
        if sigma_r_tail is None:
            raise ValueError("sigma_r_tail must be provided for model='double_gaussian'.")
        ft = jnp.asarray(f_tail)
        sr_t = jnp.asarray(sigma_r_tail)
        g_core = (1.0 - ft) * jnp.exp(-0.5 * x2) + ft * jnp.exp(-0.5 * (kp * sr_t) ** 2)
    elif model in ("cauchy", "exponential_k"):
        # Smooth abs at 0 via sqrt(x^2 + eps) only if needed; for k_par >= 0, jnp.abs is fine.
        g_core = jnp.exp(-jnp.abs(x))
    else:
        raise ValueError(
            f"Unknown photo-z model {model!r}; expected 'gaussian', 'lorentzian', "
            "'double_gaussian', or 'cauchy'."
        )

    return (1.0 - jnp.asarray(f_cat)) * g_core


def photoz_damping_kernel(
    k_par: jax.Array,
    sigma_r: float | jax.Array,
    *,
    model: str = "gaussian",
    f_tail: float | jax.Array = 0.0,
    sigma_r_tail: float | jax.Array | None = None,
    f_cat: float | jax.Array = 0.0,
    sigma_r_b: float | jax.Array | None = None,
    model_b: str | None = None,
    f_tail_b: float | jax.Array | None = None,
    sigma_r_tail_b: float | jax.Array | None = None,
    f_cat_b: float | jax.Array | None = None,
) -> jax.Array:
    """Power-spectrum radial damping kernel `D(k_par) = G_A(k_par) * G_B(k_par)`.

    Defaults to auto-spectrum `|G_A(k_par)|^2` when `*_b` parameters are None (e.g.,
    `(1 - f_cat)^2 * exp(-(k_par * sigma_r)^2)` for Gaussian). Supply `sigma_r_b`
    (e.g., `sigma_r_b = 0.0` for photo-z x spec-z cross-correlation) for cross-spectra.
    """
    g_a = photoz_characteristic_fn(
        k_par,
        sigma_r,
        model=model,
        f_tail=f_tail,
        sigma_r_tail=sigma_r_tail,
        f_cat=f_cat,
    )
    if (
        sigma_r_b is None
        and model_b is None
        and f_tail_b is None
        and sigma_r_tail_b is None
        and f_cat_b is None
    ):
        return g_a * g_a

    # For cross-spectra, do not silently inherit tracer A's tail parameters when tracer B
    # specifies its own sigma_r_b (e.g., sigma_r_b = 0.0 for photo-z x spec-z).
    eff_model_b = ("gaussian" if sigma_r_b is not None else model) if model_b is None else model_b
    eff_f_tail_b = (0.0 if sigma_r_b is not None else f_tail) if f_tail_b is None else f_tail_b
    eff_sr_tail_b = (None if sigma_r_b is not None else sigma_r_tail) if sigma_r_tail_b is None else sigma_r_tail_b
    eff_f_cat_b = (0.0 if sigma_r_b is not None else f_cat) if f_cat_b is None else f_cat_b
    g_b = photoz_characteristic_fn(
        k_par,
        sigma_r if sigma_r_b is None else sigma_r_b,
        model=eff_model_b,
        f_tail=eff_f_tail_b,
        sigma_r_tail=eff_sr_tail_b,
        f_cat=eff_f_cat_b,
    )
    return g_a * g_b


def photoz_multipole_matrix(
    k: jax.Array,
    sigma_r: float | jax.Array,
    *,
    ells_out: Sequence[int] = (0, 2, 4),
    ells_in: Sequence[int] = (0, 2, 4),
    model: str = "gaussian",
    f_tail: float | jax.Array = 0.0,
    sigma_r_tail: float | jax.Array | None = None,
    f_cat: float | jax.Array = 0.0,
    sigma_r_b: float | jax.Array | None = None,
    model_b: str | None = None,
    f_tail_b: float | jax.Array | None = None,
    sigma_r_tail_b: float | jax.Array | None = None,
    f_cat_b: float | jax.Array | None = None,
    n_mu: int = 128,
) -> jax.Array:
    """Compute the exact photo-z smearing multipole coupling matrix `S_{ell_out, ell_in}(k)`.

    Defined by:
        `S_{ell_out, ell_in}(k) = (2 * ell_out + 1) / 2 * int_{-1}^1 dmu L_{ell_out}(mu) L_{ell_in}(mu) D(k * mu)`
    so that `P_{ell_out}^{smeared}(k) = sum_{ell_in} S_{ell_out, ell_in}(k) P_{ell_in}(k)`.

    Uses `n_mu` Gauss-Legendre nodes on `[0, 1]` (equivalent to `2 * n_mu` nodes on `[-1, 1]`
    by even symmetry of `D(k * mu)`), remaining accurate to `~1e-14` even in the strong
    damping regime `k * sigma_r ~ 30–50` relevant for `sigma_NMAD ~ 0.01` at `k ~ 0.3–0.5 h/Mpc`.

    Returns array of shape `(len(ells_out), len(ells_in), len(k))`.
    """
    k_arr = jnp.asarray(k)
    ells_out = tuple(int(e) for e in ells_out)
    ells_in = tuple(int(e) for e in ells_in)
    dtype = jnp.result_type(k_arr.dtype, jnp.asarray(sigma_r).dtype)

    mu_np, w_np = np_legendre.leggauss(int(n_mu))
    mu_pos = jnp.asarray(0.5 * (mu_np + 1.0), dtype=dtype)
    w_pos = jnp.asarray(0.5 * w_np, dtype=dtype)

    k_par = k_arr[:, None] * mu_pos[None, :]  # (n_k, n_mu)
    damp = photoz_damping_kernel(
        k_par,
        sigma_r,
        model=model,
        f_tail=f_tail,
        sigma_r_tail=sigma_r_tail,
        f_cat=f_cat,
        sigma_r_b=sigma_r_b,
        model_b=model_b,
        f_tail_b=f_tail_b,
        sigma_r_tail_b=sigma_r_tail_b,
        f_cat_b=f_cat_b,
    )  # (n_k, n_mu)

    leg_out = jnp.stack([legendre(e, mu_pos) for e in ells_out], axis=0)  # (no, n_mu)
    leg_in = jnp.stack([legendre(e, mu_pos) for e in ells_in], axis=0)  # (ni, n_mu)

    # Even symmetry: integral over [-1, 1] is 2 * integral over [0, 1] when (ell_out + ell_in) is even,
    # and 0 when (ell_out + ell_in) is odd.
    parity_mask = jnp.asarray(
        [[1.0 if ((eo + ei) % 2 == 0) else 0.0 for ei in ells_in] for eo in ells_out],
        dtype=dtype,
    )
    pref = jnp.asarray([2 * eo + 1 for eo in ells_out], dtype=dtype)[:, None] * parity_mask

    # (no, ni, n_k)
    integrals = jnp.einsum("m,om,im,km->oik", w_pos, leg_out, leg_in, damp)
    return pref[:, :, None] * integrals


def apply_photoz_smearing(
    k: jax.Array,
    pk_poles: jax.Array,
    sigma_r: float | jax.Array,
    *,
    ells_out: Sequence[int] = (0, 2, 4),
    ells_in: Sequence[int] = (0, 2, 4),
    model: str = "gaussian",
    f_tail: float | jax.Array = 0.0,
    sigma_r_tail: float | jax.Array | None = None,
    f_cat: float | jax.Array = 0.0,
    sigma_r_b: float | jax.Array | None = None,
    model_b: str | None = None,
    f_tail_b: float | jax.Array | None = None,
    sigma_r_tail_b: float | jax.Array | None = None,
    f_cat_b: float | jax.Array | None = None,
    n_mu: int = 128,
) -> jax.Array:
    """Apply radial photo-z smearing to power-spectrum multipoles `pk_poles` `(n_ell_in, n_k)`."""
    S = photoz_multipole_matrix(
        k,
        sigma_r,
        ells_out=ells_out,
        ells_in=ells_in,
        model=model,
        f_tail=f_tail,
        sigma_r_tail=sigma_r_tail,
        f_cat=f_cat,
        sigma_r_b=sigma_r_b,
        model_b=model_b,
        f_tail_b=f_tail_b,
        sigma_r_tail_b=sigma_r_tail_b,
        f_cat_b=f_cat_b,
        n_mu=n_mu,
    )
    return jnp.einsum("oik,ik->ok", S, jnp.asarray(pk_poles))


def apply_photoz_smearing_2d(
    k: jax.Array,
    mu: jax.Array,
    pk_kmu: jax.Array,
    sigma_r: float | jax.Array,
    *,
    ells_out: Sequence[int] = (0, 2, 4),
    mu_weights: jax.Array | None = None,
    model: str = "gaussian",
    f_tail: float | jax.Array = 0.0,
    sigma_r_tail: float | jax.Array | None = None,
    f_cat: float | jax.Array = 0.0,
    sigma_r_b: float | jax.Array | None = None,
    model_b: str | None = None,
    f_tail_b: float | jax.Array | None = None,
    sigma_r_tail_b: float | jax.Array | None = None,
    f_cat_b: float | jax.Array | None = None,
) -> jax.Array:
    """Apply photo-z radial smearing directly to 2D `P(k, mu)` and project onto multipoles.

    Parameters
    ----------
    k : array, shape `(n_k,)`
    mu : array, shape `(n_mu,)`
        Cosine of angle to line of sight on `[-1, 1]` (or `[0, 1]` if symmetric with
        corresponding `mu_weights` summing to 2 or 1).
    pk_kmu : array, shape `(n_k, n_mu)`
    mu_weights : array, optional
        Quadrature weights on `mu`. If None, uses trapezoidal integration over `mu`
        (normalized by `mu[-1] - mu[0]` so both `[0, 1]` and `[-1, 1]` grids work).
    """
    k_arr = jnp.asarray(k)
    mu_arr = jnp.asarray(mu)
    pk_arr = jnp.asarray(pk_kmu)
    ells_out = tuple(int(e) for e in ells_out)

    k_par = k_arr[:, None] * mu_arr[None, :]
    damp = photoz_damping_kernel(
        k_par,
        sigma_r,
        model=model,
        f_tail=f_tail,
        sigma_r_tail=sigma_r_tail,
        f_cat=f_cat,
        sigma_r_b=sigma_r_b,
        model_b=model_b,
        f_tail_b=f_tail_b,
        sigma_r_tail_b=sigma_r_tail_b,
        f_cat_b=f_cat_b,
    )
    smeared = pk_arr * damp

    out = []
    for ell in ells_out:
        leg = legendre(ell, mu_arr)
        if mu_weights is not None:
            w = jnp.asarray(mu_weights)
            span = jnp.sum(w)
            val = (2 * ell + 1) / span * jnp.sum(smeared * leg[None, :] * w[None, :], axis=-1)
        else:
            span = mu_arr[-1] - mu_arr[0]
            val = (2 * ell + 1) / span * jnp.trapezoid(smeared * leg[None, :], mu_arr, axis=-1)
        out.append(val)
    return jnp.stack(out, axis=0)


def los_photoz_multipole_matrix(
    k: jax.Array,
    z: jax.Array,
    sigma_r_z: jax.Array,
    pair_weights: jax.Array,
    *,
    ells_out: Sequence[int] = (0, 2, 4),
    ells_in: Sequence[int] = (0, 2, 4),
    model: str = "gaussian",
    f_tail: float | jax.Array = 0.0,
    sigma_r_tail_z: jax.Array | None = None,
    f_cat: float | jax.Array = 0.0,
    n_mu: int = 128,
) -> jax.Array:
    """Average the photo-z smearing multipole matrix `S(k; z)` over a redshift bin.

    Accounts for the evolution of `sigma_r(z) = c (1 + z) sigma_NMAD(z) / H(z)` across
    a broad SPHEREx/LSx or photometric redshift bin.
    """
    z_arr = jnp.asarray(z)
    sr_arr = jnp.asarray(sigma_r_z)
    if sigma_r_tail_z is not None:
        srt_arr = jnp.asarray(sigma_r_tail_z)
        S_z = jax.vmap(
            lambda sr, srt: photoz_multipole_matrix(
                k,
                sr,
                ells_out=ells_out,
                ells_in=ells_in,
                model=model,
                f_tail=f_tail,
                sigma_r_tail=srt,
                f_cat=f_cat,
                n_mu=n_mu,
            )
        )(sr_arr, srt_arr)
    else:
        S_z = jax.vmap(
            lambda sr: photoz_multipole_matrix(
                k,
                sr,
                ells_out=ells_out,
                ells_in=ells_in,
                model=model,
                f_tail=f_tail,
                f_cat=f_cat,
                n_mu=n_mu,
            )
        )(sr_arr)
    return los_evolution_average(z_arr, S_z, pair_weights)


# ---------------------------------------------------------------------------
# End-to-End Forward Observational Pipeline
# ---------------------------------------------------------------------------


# @sc [decision:fullshape_clustering.fullshape_window_and_cov,label:ordering] fullshape-observational-operator-order
# Observational operators apply strictly in order: (1) photo-z radial smearing -> (2) Yamamoto wide-angle -> (3) 3D window/IC/theta-cut -> (4) additive fiber collision.
def observe_pk_multipoles(
    pk_in: jax.Array,
    window: WindowMatrix,
    *,
    wide_angle_matrix: jax.Array | None = None,
    photoz_matrix: jax.Array | None = None,
    delta_pk_fc: jax.Array | None = None,
) -> jax.Array:
    """Apply the full 3D observational forward model to theory multipoles `pk_in`.

    Composes in physical order:
      1. Photo-z radial smearing (`photoz_matrix`: `(n_ell, n_ell, n_k_in)`).
      2. Yamamoto wide-angle expansion (`wide_angle_matrix`: `(n_wa_projs, n_k_in, n_ell, n_k_in)`).
      3. 3D survey window convolution + GIC/RIC + `theta`-cut (`window: WindowMatrix`).
      4. Additive residual fiber-collision correction (`delta_pk_fc`: `(n_ell_out, n_k_out)`).
    """
    pk = jnp.asarray(pk_in)
    if photoz_matrix is not None:
        pk = jnp.einsum("oik,ik->ok", jnp.asarray(photoz_matrix), pk)
    if wide_angle_matrix is not None:
        pk = jnp.einsum("oikj,kj->oi", jnp.asarray(wide_angle_matrix), pk)
    pk_obs = window.apply(pk)
    if delta_pk_fc is not None:
        pk_obs = pk_obs + jnp.asarray(delta_pk_fc)
    return pk_obs


__all__ = [
    "WindowMatrix",
    "apply_integral_constraint",
    "apply_photoz_smearing",
    "apply_photoz_smearing_2d",
    "apply_theta_cut_to_window",
    "build_wide_angle_matrix",
    "build_window_matrix",
    "convolve_pk_multipoles",
    "effective_redshift",
    "fftlog_spherical_hankel",
    "fiber_collision_tophat_delta_pk",
    "gaunt_legendre_coupling",
    "global_integral_constraint_window",
    "log_k_diff_matrices",
    "los_evolution_average",
    "los_photoz_multipole_matrix",
    "normalize_window_multipoles",
    "observe_pk_multipoles",
    "photoz_characteristic_fn",
    "photoz_damping_kernel",
    "photoz_multipole_matrix",
    "pip_angular_upweights",
    "pk_to_xi_multipoles",
    "radial_integral_constraint_window",
    "radial_selection_alpha",
    "sigma_r_from_sigma_nmad",
    "theta_cut_window_multipoles",
    "wide_angle_pk_multipoles",
    "wide_angle_xi_coupling",
    "wigner_3j_zero",
    "window_power_multipoles",
    "xi_to_pk_multipoles",
]
