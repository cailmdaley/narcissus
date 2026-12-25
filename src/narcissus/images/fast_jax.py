"""Batched stamps of point sources and Sersic galaxies on a fixed FFT grid, each with its own PSF.

A sheared Sersic profile's Fourier transform depends on the wavevector only through
q = r_e |A k|, so one radial Hankel table S_hat(n, ln q) serves every galaxy. Each stamp
multiplies that table by the transform of the object's PSF, inverse-transforms on a
``fft_size`` grid, and crops. The PSFs are sums of the basis images of one linear model,
transformed once. The renderer is one jitted function of the object columns, the PSF
coefficients, and the WCS Jacobians, differentiable in all of them, and batches on a GPU.
`narcissus.images.chip` draws whole chips with it. `render_batch` takes one PSF image per object instead.

The table is built in memory on first use (about 0.15 s) via exact single-threaded
FFTLog 2D Hankel transforms over ``n in [0.3, 6.2]`` (padded by one ghost knot on
each side and preserving signed oscillatory lobes for ``n < 0.5``). `eval_sersic_hankel`
evaluates it with C^1 bicubic Catmull-Rom interpolation in ``(n, ln q)`` over ``q in [1e-3, 1e4]``;
batched k-space rendering evaluates an 8-piece degree-10 polynomial expansion in ``ln q`` (exact
to ``1e-6`` across all ``n in [0.3, 6.2]``) using gather-free SIMD Horner evaluation.
"""

from __future__ import annotations

from functools import lru_cache, partial
from typing import Any

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np
from scipy.fft import fft as sp_fft, fht, fhtoffset, rfft as sp_rfft, set_workers
from scipy.special import gammaincinv, gammaln

from narcissus.images.cutouts import cutout_kspace

SERSIC_N_MIN = 0.3
SERSIC_N_MAX = 6.2
_HANKEL_DN: float = 0.025
_HANKEL_N_SAMPLES: int = round((SERSIC_N_MAX - SERSIC_N_MIN) / _HANKEL_DN) + 3  # 1 ghost knot each side
_HANKEL_Q_MIN: float = 1e-3
_HANKEL_Q_MAX: float = 1e4
_POLY_DEG: int = 10
_POLY_Q_INNER: tuple[float, ...] = (0.1, 0.5, 1.5, 3.5, 8.0, 20.0, 100.0)  # 7 interior knots -> 8 pieces


@lru_cache(maxsize=1)
def sersic_hankel_table() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build and cache the exact 2D Hankel transform table ``S_hat(n, ln q)`` via FFTLog.

    Computes the order-0 2D Hankel transform of the untruncated unit-flux,
    unit-half-light-radius Sersic profile on ``r in [1e-8, 1e6]`` using
    single-threaded ``scipy.fft.fht``, then crops to the verified artifact-free
    interior ``q in [1e-3, 1e4]``. The ``n`` grid is padded by one ghost knot
    (``dn = 0.025``) below ``SERSIC_N_MIN`` and above ``SERSIC_N_MAX`` so all
    four Catmull-Rom stencil knots stay strictly in-bounds across ``[0.3, 6.2]``.
    """
    n_pts = 4096
    ln_r = np.linspace(np.log(1e-8), np.log(1e6), n_pts)
    dln = float(ln_r[1] - ln_r[0])
    r = np.exp(ln_r)
    bias = 0.0
    offset = float(fhtoffset(dln, mu=0.0, bias=bias))
    ln_rc = 0.5 * (ln_r[0] + ln_r[-1])
    ln_kc = offset - ln_rc
    ln_k_full = ln_kc + (np.arange(n_pts, dtype=np.float64) - 0.5 * (n_pts - 1)) * dln
    k_full = np.exp(ln_k_full)

    keep = (k_full >= _HANKEL_Q_MIN * 0.9) & (k_full <= _HANKEL_Q_MAX * 1.1)
    ln_q = ln_k_full[keep].copy()
    k_keep = k_full[keep]

    n_grid = np.linspace(
        SERSIC_N_MIN - _HANKEL_DN,
        SERSIC_N_MAX + _HANKEL_DN,
        _HANKEL_N_SAMPLES,
        dtype=np.float64,
    )
    table = np.empty((_HANKEL_N_SAMPLES, ln_q.size), dtype=np.float64)

    with set_workers(1):
        for i, n_val in enumerate(n_grid):
            bn = float(gammaincinv(2.0 * n_val, 0.5))
            log_pref = 2.0 * n_val * np.log(bn) - np.log(n_val) - float(gammaln(2.0 * n_val))
            arg = bn * np.power(r, 1.0 / n_val)
            a = np.where(arg < 700.0, np.exp(np.clip(log_pref + ln_r - arg, -700.0, 700.0)), 0.0)
            A = fht(a, dln, mu=0.0, offset=offset, bias=bias)
            table[i] = (A[keep] / k_keep).astype(np.float64)

    return n_grid, ln_q, table


@lru_cache(maxsize=1)
def _sersic_poly_table() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """8-piece degree-10 monomial coefficients in scaled ``ln q`` for gather-free SIMD evaluation."""
    n_grid, ln_q, table = sersic_hankel_table()
    edges = np.array([ln_q[0], *(np.log(q) for q in _POLY_Q_INNER), ln_q[-1]], dtype=np.float64)
    mids = 0.5 * (edges[:-1] + edges[1:])
    inv_half = 2.0 / (edges[1:] - edges[:-1])
    deg = _POLY_DEG
    c2p = np.zeros((deg + 1, deg + 1), dtype=np.float64)
    for k in range(deg + 1):
        ek = np.zeros(deg + 1)
        ek[k] = 1.0
        pk = np.polynomial.chebyshev.cheb2poly(ek)
        c2p[: len(pk), k] = pk
    coeffs = np.empty((len(n_grid), 8, deg + 1), dtype=np.float64)
    for pi in range(8):
        m = (ln_q >= edges[pi]) & (ln_q <= edges[pi + 1])
        u = (ln_q[m] - mids[pi]) * inv_half[pi]
        T = np.polynomial.chebyshev.chebvander(u, deg)
        c_cheb, *_ = np.linalg.lstsq(T, table[:, m].T, rcond=None)
        coeffs[:, pi, :] = (c2p @ c_cheb).T
    return edges, mids, inv_half, coeffs


def _catmull_rom_weights(t: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """C^1-smooth cubic Catmull-Rom interpolation weights for fractional coordinate ``t in [0, 1]``."""
    t2 = t * t
    t3 = t2 * t
    w0 = -0.5 * t + t2 - 0.5 * t3
    w1 = 1.0 - 2.5 * t2 + 1.5 * t3
    w2 = 0.5 * t + 2.0 * t2 - 1.5 * t3
    w3 = -0.5 * t2 + 0.5 * t3
    return w0, w1, w2, w3


def eval_sersic_hankel(
    sersic_n: jax.Array,
    q: jax.Array,
    *,
    dtype: Any = jnp.float64,
) -> jax.Array:
    """Evaluate smooth bicubic Catmull-Rom ``S_hat(n, q)`` for arbitrary broadcastable arrays.

    Returns ``1.0`` below ``q_min`` and ``0.0`` above ``q_max``. Differentiable in both
    ``sersic_n`` and ``q``.
    """
    n_grid_np, ln_q_np, table_np = sersic_hankel_table()
    tab = jnp.asarray(table_np, dtype=dtype)
    n0 = jnp.asarray(n_grid_np[0], dtype=dtype)
    dn = jnp.asarray(n_grid_np[1] - n_grid_np[0], dtype=dtype)
    lq0 = jnp.asarray(ln_q_np[0], dtype=dtype)
    dlq = jnp.asarray(ln_q_np[1] - ln_q_np[0], dtype=dtype)
    q_min = jnp.asarray(np.exp(ln_q_np[0]), dtype=dtype)
    q_max = jnp.asarray(np.exp(ln_q_np[-1]), dtype=dtype)
    n_len, q_len = tab.shape

    u_n = (jnp.asarray(sersic_n, dtype=dtype) - n0) / dn
    u_n_clip = jnp.clip(u_n, 1.0, float(n_len - 2) - 1e-6)
    i_n = jnp.floor(u_n_clip).astype(jnp.int32)
    t_n = u_n_clip - i_n.astype(dtype)

    q_arr = jnp.asarray(q, dtype=dtype)
    q_safe = jnp.maximum(q_arr, q_min)
    u_q = (jnp.log(q_safe) - lq0) / dlq
    u_q_clip = jnp.clip(u_q, 0.0, float(q_len - 1) - 1e-6)
    i_q = jnp.floor(u_q_clip).astype(jnp.int32)
    t_q = u_q_clip - i_q.astype(dtype)

    wn = _catmull_rom_weights(t_n)
    wq = _catmull_rom_weights(t_q)
    in_idx = [jnp.clip(i_n + k, 0, n_len - 1) for k in (-1, 0, 1, 2)]
    iq_idx = [jnp.clip(i_q + k, 0, q_len - 1) for k in (-1, 0, 1, 2)]

    val = jnp.zeros_like(q_safe)
    for a, w_a in enumerate(wn):
        row_val = jnp.zeros_like(q_safe)
        for b, w_b in enumerate(wq):
            row_val = row_val + w_b * tab[in_idx[a], iq_idx[b]]
        val = val + w_a * row_val

    val = jnp.where(q_arr <= q_min, jnp.asarray(1.0, dtype=dtype), val)
    val = jnp.where(q_arr >= q_max, jnp.asarray(0.0, dtype=dtype), val)
    return val


def _select8(v, b0: jax.Array, b1: jax.Array, b2: jax.Array) -> jax.Array:
    """Select one of 8 arrays with a 3-level binary ``jnp.where`` tree (gather-free SIMD blend)."""
    l0 = jnp.where(b0, v[1], v[0])
    l1 = jnp.where(b0, v[3], v[2])
    l2 = jnp.where(b0, v[5], v[4])
    l3 = jnp.where(b0, v[7], v[6])
    return jnp.where(b2, jnp.where(b1, l3, l2), jnp.where(b1, l1, l0))


def _eval_sersic_hankel_q2(sersic_n: jax.Array, q2: jax.Array, *, dtype: Any) -> jax.Array:
    """Gather-free 8-piece degree-10 Horner evaluation of ``S_hat(n, sqrt(q2))`` for 1D ``sersic_n`` ``(N,)``."""
    n_grid_np, _, _ = sersic_hankel_table()
    edges_np, mids_np, inv_half_np, coeffs_np = _sersic_poly_table()
    n_len = len(n_grid_np)
    n0 = jnp.asarray(n_grid_np[0], dtype=dtype)
    inv_dn = jnp.asarray(1.0 / (n_grid_np[1] - n_grid_np[0]), dtype=dtype)
    c_tab = jnp.asarray(coeffs_np, dtype=dtype)

    u_n = jnp.clip((jnp.asarray(sersic_n, dtype=dtype) - n0) * inv_dn, 1.0, float(n_len - 2) - 1e-4)
    i_n = jnp.minimum(jnp.floor(u_n).astype(jnp.int32), n_len - 3)
    wn = _catmull_rom_weights(u_n - i_n.astype(dtype))
    c = (
        wn[0][:, None, None] * c_tab[i_n - 1]
        + wn[1][:, None, None] * c_tab[i_n]
        + wn[2][:, None, None] * c_tab[i_n + 1]
        + wn[3][:, None, None] * c_tab[i_n + 2]
    )  # (N, 8, D+1)

    q2_min = jnp.asarray(np.exp(2.0 * edges_np[0]), dtype=dtype)
    q2_max = jnp.asarray(np.exp(2.0 * edges_np[-1]), dtype=dtype)
    q2_arr = jnp.asarray(q2, dtype=dtype)
    lq = jnp.asarray(0.5, dtype=dtype) * jnp.log(jnp.maximum(q2_arr, q2_min))

    e1, e2, e3, e4, e5, e6, e7 = (jnp.asarray(edges_np[k], dtype=dtype) for k in range(1, 8))
    b2 = lq >= e4
    b1 = lq >= jnp.where(b2, e6, e2)
    b0 = lq >= jnp.where(b2, jnp.where(b1, e7, e5), jnp.where(b1, e3, e1))

    mids = [jnp.asarray(mids_np[p], dtype=dtype) for p in range(8)]
    invh = [jnp.asarray(inv_half_np[p], dtype=dtype) for p in range(8)]
    u = (lq - _select8(mids, b0, b1, b2)) * _select8(invh, b0, b1, b2)

    deg = _POLY_DEG
    val = _select8([c[:, p, deg][:, None, None] for p in range(8)], b0, b1, b2)
    for k in range(deg - 1, -1, -1):
        val = val * u + _select8([c[:, p, k][:, None, None] for p in range(8)], b0, b1, b2)
    return jnp.where(q2_arr <= q2_min, jnp.asarray(1.0, dtype=dtype), jnp.where(q2_arr >= q2_max, jnp.asarray(0.0, dtype=dtype), val))


def _kgrid_1d(fft_size: int, dtype) -> tuple[jax.Array, jax.Array]:
    """1D ``(kx, ky)`` in radians per pixel on the rfft2 grid."""
    ky = 2.0 * jnp.pi * jnp.fft.fftfreq(fft_size).astype(dtype)
    kx = 2.0 * jnp.pi * jnp.fft.rfftfreq(fft_size).astype(dtype)
    return kx, ky


def _kgrid(fft_size: int, dtype) -> tuple[jax.Array, jax.Array]:
    """(kx, ky) in radians per pixel on the rfft2 grid."""
    kx, ky = _kgrid_1d(fft_size, dtype)
    return jnp.meshgrid(kx, ky, indexing="xy")


def _psf_kspace(psf_image: jax.Array, fft_size: int) -> jax.Array:
    """Transform of a PSF image about its middle pixel, running 1D row rfft only on nonzero rows."""
    py, px = psf_image.shape
    hy, hx = py // 2, px // 2
    row_pad = jnp.zeros((py, fft_size), psf_image.dtype).at[:, : px - hx].set(psf_image[:, hx:])
    if hx > 0:
        row_pad = row_pad.at[:, fft_size - hx :].set(psf_image[:, :hx])
    row_k = jnp.fft.rfft(row_pad, axis=-1)
    col_pad = jnp.zeros((fft_size, fft_size // 2 + 1), row_k.dtype).at[: py - hy, :].set(row_k[hy:, :])
    if hy > 0:
        col_pad = col_pad.at[fft_size - hy :, :].set(row_k[:hy, :])
    return jnp.fft.fft(col_pad, axis=-2)


def _psf_kspace_numpy(psf_images: np.ndarray, fft_size: int) -> np.ndarray:
    """Batched NumPy/SciPy equivalent of ``vmap(_psf_kspace)`` for ``(B, P, P)`` stamps."""
    b, py, px = psf_images.shape
    hy, hx = py // 2, px // 2
    row_pad = np.zeros((b, py, fft_size), dtype=psf_images.dtype)
    row_pad[:, :, : px - hx] = psf_images[:, :, hx:]
    if hx > 0:
        row_pad[:, :, fft_size - hx :] = psf_images[:, :, :hx]
    row_k = sp_rfft(row_pad, axis=-1, workers=1)
    col_pad = np.zeros((b, fft_size, fft_size // 2 + 1), dtype=row_k.dtype)
    col_pad[:, : py - hy, :] = row_k[:, hy:, :]
    if hy > 0:
        col_pad[:, fft_size - hy :, :] = row_k[:, :hy, :]
    return sp_fft(col_pad, axis=-2, workers=1)


def _stamp_center(nx: int, ny: int, fft_size: int) -> tuple[float, float]:
    """Position of a stamp's true center relative to the FFT origin at ``fft_size // 2``."""
    x_start, y_start = (fft_size - nx) // 2, (fft_size - ny) // 2
    return x_start + 0.5 * (nx - 1) - fft_size // 2, y_start + 0.5 * (ny - 1) - fft_size // 2


def _pruned_crop(total_k: jax.Array, nx: int, ny: int, fft_size: int) -> jax.Array:
    """Inverse transform and crop when ``(-1)^(kx+ky)`` has already centered the output at ``fft_size // 2``.

    Slices the ``ny`` kept rows between the column ``ifft`` and row ``irfft``, skipping unused row FFTs
    and avoiding any ``fftshift`` copy.
    """
    if fft_size % 2 != 0:
        raise ValueError(f"fft_size must be even, got {fft_size}")
    x_start, y_start = (fft_size - nx) // 2, (fft_size - ny) // 2
    y_space = jnp.fft.ifft(total_k, axis=-2)[:, y_start : y_start + ny, :]
    return jnp.fft.irfft(y_space, n=fft_size, axis=-1)[:, :, x_start : x_start + nx]


def _inv2x2(j: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Entries ``(j00, j01, j10, j11)`` of the inverse of ``(N, 2, 2)`` Jacobians."""
    inv_det = 1.0 / (j[:, 0, 0] * j[:, 1, 1] - j[:, 0, 1] * j[:, 1, 0])
    return j[:, 1, 1] * inv_det, -j[:, 0, 1] * inv_det, -j[:, 1, 0] * inv_det, j[:, 0, 0] * inv_det


def _sersic_kspace_from_inv(
    hlr: jax.Array,
    sersic_n: jax.Array,
    g1: jax.Array,
    g2: jax.Array,
    inv_j: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    kx2: jax.Array,
    ky2: jax.Array,
    kxky: jax.Array,
) -> jax.Array:
    """Transforms ``(N, fft_size, fft_size // 2 + 1)`` of centered unit-flux Sersic galaxies."""
    j00, j01, j10, j11 = inv_j
    # As GSObject.shear(g): the profile's covariance becomes A A^T with
    # A = [[1 + g1, g2], [g2, 1 - g1]] / sqrt(1 - |g|^2).
    norm = 1.0 / jnp.maximum(1.0 - g1 * g1 - g2 * g2, 1e-6)
    m_uu = ((1.0 + g1) ** 2 + g2 * g2) * norm
    m_vv = ((1.0 - g1) ** 2 + g2 * g2) * norm
    m_uv = 2.0 * g2 * norm
    hlr2 = hlr * hlr
    a_xx = (hlr2 * (m_uu * j00 * j00 + 2.0 * m_uv * j00 * j01 + m_vv * j01 * j01))[:, None, None]
    a_yy = (hlr2 * (m_uu * j10 * j10 + 2.0 * m_uv * j10 * j11 + m_vv * j11 * j11))[:, None, None]
    a_2xy = (2.0 * hlr2 * (m_uu * j00 * j10 + m_uv * (j00 * j11 + j01 * j10) + m_vv * j01 * j11))[:, None, None]
    q2 = (a_xx * kx2 + a_yy * ky2) + a_2xy * kxky
    return _eval_sersic_hankel_q2(sersic_n, q2, dtype=hlr.dtype)


@partial(jax.jit, static_argnames=("fft_size",))
def _psf_basis_kspace_jax(basis: jax.Array, wcs_jacobian: jax.Array, fft_size: int) -> jax.Array:
    dtype = basis.dtype
    J = jnp.asarray(wcs_jacobian, dtype=dtype)
    kx, ky = _kgrid(fft_size, dtype)
    JinvT = jnp.linalg.inv(J).T
    ku, kv = JinvT[0, 0] * kx + JinvT[0, 1] * ky, JinvT[1, 0] * kx + JinvT[1, 1] * ky
    c = jnp.arange(basis.shape[-1], dtype=dtype) - 0.5 * (basis.shape[-1] - 1)
    x, y = jnp.meshgrid(c, c, indexing="xy")
    transform = jax.vmap(lambda im: _psf_kspace(im, fft_size))
    f = transform(basis)
    fu = -1j * transform(basis * (J[0, 0] * x + J[0, 1] * y))  # df/dku is the transform of -i u f(u, v)
    fv = -1j * transform(basis * (J[1, 0] * x + J[1, 1] * y))
    return jnp.concatenate([f, ku * fu - kv * fv, kv * fu + ku * fv, 0.5 * (ku * fu + kv * fv)])


def psf_basis_kspace(basis: ArrayLike, wcs_jacobian: ArrayLike, fft_size: int) -> jax.Array:
    """Transforms of a linear PSF model's basis images and of their small distortions.

    ``basis`` is ``(B, P, P)``, P odd, on the pixel grid (a PSFEx model's images, pixel response included).
    Returns ``(4 B, fft_size, fft_size // 2 + 1)``: the images, then their derivatives with respect
    to a shear ``g1``, a shear ``g2`` and a fractional growth ``dT/T`` of the area, all applied in
    the sky frame of the local Jacobian ``wcs_jacobian``. Any PSF of the model, distorted to first
    order, is a sum of these with the coefficients of `psf_basis_coefficients`."""
    if isinstance(basis, np.ndarray) and isinstance(wcs_jacobian, np.ndarray):
        dtype = basis.dtype
        J = np.asarray(wcs_jacobian, dtype=dtype)
        ky_1d = (2.0 * np.pi * np.fft.fftfreq(fft_size)).astype(dtype)
        kx_1d = (2.0 * np.pi * np.fft.rfftfreq(fft_size)).astype(dtype)
        JinvT = np.linalg.inv(J).T.astype(dtype)
        ku = JinvT[0, 0] * kx_1d[None, :] + JinvT[0, 1] * ky_1d[:, None]
        kv = JinvT[1, 0] * kx_1d[None, :] + JinvT[1, 1] * ky_1d[:, None]
        c = np.arange(basis.shape[-1], dtype=dtype) - np.asarray(0.5 * (basis.shape[-1] - 1), dtype=dtype)
        u_grid = J[0, 0] * c[None, :] + J[0, 1] * c[:, None]
        v_grid = J[1, 0] * c[None, :] + J[1, 1] * c[:, None]
        stacked = np.concatenate([basis, basis * u_grid, basis * v_grid], axis=0)
        tr = _psf_kspace_numpy(stacked, fft_size)
        b_len = basis.shape[0]
        neg_i = np.dtype(tr.dtype).type(-1j)
        f = tr[:b_len]
        fu = neg_i * tr[b_len : 2 * b_len]
        fv = neg_i * tr[2 * b_len :]
        out = np.concatenate([f, ku * fu - kv * fv, kv * fu + ku * fv, np.asarray(0.5, dtype) * (ku * fu + kv * fv)])
        return jnp.asarray(out)
    return _psf_basis_kspace_jax(jnp.asarray(basis), jnp.asarray(wcs_jacobian), fft_size)


def psf_basis_coefficients(basis_flux, poly, distortion) -> np.ndarray:
    """Coefficients ``(N, 4 B)`` on `psf_basis_kspace` of unit-flux PSFs.

    ``basis_flux`` ``(B,)`` is each basis image's sum, ``poly`` ``(N, B)`` the model's polynomial
    terms at each object, and ``distortion`` ``(N, 3)`` the shear and growth ``(g1, g2, dT/T)``."""
    a = np.asarray(poly, float) / (np.asarray(poly, float) @ np.asarray(basis_flux, float))[:, None]
    d = np.asarray(distortion, float)
    return np.concatenate([a, *(a * d[:, k : k + 1] for k in range(3))], axis=1)


# @sc [decision:images_and_psf.drawn_psf_between_pixels]
LANCZOS_ORDER = 3


def _lanczos_weights(t, xp=jnp):
    """Weights of the samples at distances ``t`` [pixels] from a point, along the last axis; they add up to 1."""
    w = xp.sinc(t) * xp.sinc(t / LANCZOS_ORDER) * (abs(t) < LANCZOS_ORDER)
    return w / w.sum(-1, keepdims=True)


def _lanczos_shift(k: jax.Array, d: jax.Array) -> jax.Array:
    """Factors ``(N, len(k))`` that move a sampled image by ``d`` pixels and read it at the pixels again.

    For a whole number of pixels it is the phase ``exp(-i k d)``. In between, a phase would ring over the
    whole image wherever the image has light at the pixels' highest frequency; this reaches three pixels."""
    whole = jnp.rint(d)
    j = jnp.arange(-LANCZOS_ORDER, LANCZOS_ORDER + 1, dtype=d.dtype)
    return jnp.exp(-1j * k * whole[:, None]) * (_lanczos_weights(j - (d - whole)[:, None]) @ jnp.exp(-1j * j[:, None] * k))


def _lanczos_transform(k: np.ndarray) -> np.ndarray:
    """Transform of the kernel at ``k`` [radians per pixel]: that of the interpolated image over that of its samples."""
    fraction = (np.arange(256) + 0.5) / 256
    t = fraction[:, None] + np.arange(-LANCZOS_ORDER, LANCZOS_ORDER)
    return np.cos(np.multiply.outer(k, t)).reshape(len(k), -1) @ _lanczos_weights(t, np).ravel() / len(fraction)


@lru_cache(maxsize=16)
def _shift_factors_np(fft_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Static 1D alternating signs ``(-1)^k`` (folding ``fftshift`` into k-space) and Lanczos kernels."""
    sign_x = np.where((np.arange(fft_size // 2 + 1) & 1) == 0, 1.0, -1.0)
    sign_y = np.where((np.arange(fft_size) & 1) == 0, 1.0, -1.0)
    kernel = _lanczos_transform(2 * np.pi * np.fft.fftfreq(fft_size))
    return sign_x, sign_y, kernel[: fft_size // 2 + 1] * sign_x, kernel * sign_y


def galaxy_psf(samples) -> np.ndarray:
    """The PSF that a drawn galaxy is convolved with, on the pixels, from the PSF model's samples ``(..., P, P)``.

    It is the samples times the transform of the kernel that interpolates them. Divide by it, not by the
    samples, when you measure drawn galaxies with their own PSF: the samples of a UNIONS PSFEx model raise the
    shear of metacalibration by 3e-3 to 28e-3, more for smaller galaxies."""
    samples = np.asarray(samples, float)
    n = samples.shape[-1]
    k = _lanczos_transform(2 * np.pi * np.fft.fftfreq(2 * n))
    return np.fft.ifft2(np.fft.fft2(samples, (2 * n, 2 * n)) * k[:, None] * k).real[..., :n, :n]


def _fourier_shift(k: jax.Array, d: jax.Array, nyquist: int) -> jax.Array:
    """Hermitian-symmetric Fourier phase ``exp(-i k d)`` with real Nyquist entry ``cos(pi d)``."""
    phase = jnp.exp(-1j * k * d[:, None])
    return phase.at[:, nyquist].set(phase[:, nyquist].real)


def _render(
    flux,
    dx,
    dy,
    psf_k,
    sersic,
    wcs_jacobian,
    nx: int,
    ny: int,
    fft_size: int,
    *,
    lanczos: bool = True,
    cutouts: tuple | None = None,
) -> jax.Array:
    """Stamps of point sources, Sersic galaxies (single or multi-component) or galaxies seen as cutouts, with PSF transforms ``psf_k``."""
    dtype = flux.dtype
    kx_1d, ky_1d = _kgrid_1d(fft_size, dtype)
    sign_x, sign_y, kx_kern, ky_kern = _shift_factors_np(fft_size)
    center_x, center_y = _stamp_center(nx, ny, fft_size)
    x, y = center_x + dx, center_y + dy
    if sersic is None and cutouts is None:
        sx = _lanczos_shift(kx_1d, x) if lanczos else _fourier_shift(kx_1d, x, -1)
        sy = _lanczos_shift(ky_1d, y) if lanczos else _fourier_shift(ky_1d, y, fft_size // 2)
        px = (flux[:, None] * jnp.asarray(sign_x, dtype)) * sx
        py = jnp.asarray(sign_y, dtype) * sy
        total_k = (psf_k * py[:, :, None]) * px[:, None, :]
    else:
        kx2 = (kx_1d * kx_1d)[None, None, :]
        ky2 = (ky_1d * ky_1d)[None, :, None]
        kxky = (ky_1d[:, None] * kx_1d[None, :])[None, :, :]
        inv_j = _inv2x2(wcs_jacobian)
        if cutouts is not None:
            # The sky wavevector of each pixel wavevector, k_sky = J^-T k_pix.
            j00, j01, j10, j11 = (v[:, None, None] for v in inv_j)
            ku, kv = j00 * kx_1d + j10 * ky_1d[:, None], j01 * kx_1d + j11 * ky_1d[:, None]
            gal_k = cutout_kspace(*cutouts[:3], ku, kv, cutouts[3])
        elif isinstance(sersic[0], tuple):
            # Multi-component galaxy: sequence of (weight, hlr, n, g1, g2) sharing PSF, phase, and IFFT.
            w0, hlr0, n0, g10, g20 = sersic[0]
            gal_k = w0[:, None, None] * _sersic_kspace_from_inv(hlr0, n0, g10, g20, inv_j, kx2, ky2, kxky)
            for w, hlr, n, g1, g2 in sersic[1:]:
                gal_k = gal_k + w[:, None, None] * _sersic_kspace_from_inv(hlr, n, g1, g2, inv_j, kx2, ky2, kxky)
        else:
            gal_k = _sersic_kspace_from_inv(*sersic, inv_j, kx2, ky2, kxky)
        fx = kx_kern if lanczos else sign_x
        fy = ky_kern if lanczos else sign_y
        px = (flux[:, None] * jnp.asarray(fx, dtype)) * _fourier_shift(kx_1d, x, -1)
        py = jnp.asarray(fy, dtype) * _fourier_shift(ky_1d, y, fft_size // 2)
        total_k = ((gal_k * psf_k) * py[:, :, None]) * px[:, None, :]
    return _pruned_crop(total_k, nx, ny, fft_size)


@partial(jax.jit, static_argnames=("nx", "ny", "fft_size", "lanczos"))
def render_batch_psf_basis(
    flux: jax.Array,
    dx: jax.Array,
    dy: jax.Array,
    psf_coefficients: jax.Array,
    basis_k: jax.Array,
    sersic: tuple[jax.Array, jax.Array, jax.Array, jax.Array]
    | tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array], ...]
    | None,
    wcs_jacobian: jax.Array | None,
    *,
    nx: int,
    ny: int,
    fft_size: int,
    lanczos: bool = True,
    cutouts: tuple | None = None,
) -> jax.Array:
    """Draw ``N`` stamps, each with its own PSF from one linear model, shape ``(N, ny, nx)``.

    With ``lanczos=True`` (the default), the model is interpolated between pixels with a Lanczos-3 kernel,
    as PSFEx defines it: a star reads that function at the pixels, and a galaxy is convolved with it.
    With ``lanczos=False``, stars and galaxies use direct Fourier phase shifts without an interpolation
    kernel, preserving the exact Fourier spectrum of pre-evaluated coadd PSF stamps that downstream
    measurement reads directly without refitting PSFEx.

    Parameters
    ----------
    flux, dx, dy : jax.Array
        Columns of length ``N``: flux, and offset [pixels] of the object from the stamp's
        true center ((nx-1)/2, (ny-1)/2), as GalSim's ``offset``. The dtype of ``flux`` is the stamps'.
    psf_coefficients : jax.Array
        ``(N, 4 B)`` from `psf_basis_coefficients`. The PSF of object ``i`` is
        ``psf_coefficients[i] @ basis_k``.
    basis_k : jax.Array
        `psf_basis_kspace` of the model's ``B`` images on the same ``fft_size`` (shape
        ``(M, fft_size, fft_size // 2 + 1)`` complex, or pre-stacked real/imag
        ``(M, fft_size, fft_size // 2 + 1, 2)`` for real-valued BLAS contraction). The first ``B`` rows,
        with the first ``B`` coefficients, are enough for undistorted PSFs. The renderer adds no pixel
        response of its own.
    sersic : tuple of jax.Array | tuple of (weight, hlr, n, g1, g2) tuples | None
        Columns ``(hlr, n, g1, g2)`` of single-component galaxies (half-light radius [arcsec], Sersic
        index clamped to [0.3, 6.2], and reduced shear in the sky frame), a tuple of
        ``(weight, hlr, n, g1, g2)`` tuples for multi-component galaxies sharing one PSF and IFFT,
        or None for point sources.
    wcs_jacobian : jax.Array | None
        ``(N, 2, 2)`` local Jacobians ``[[du/dx, du/dy], [dv/dx, dv/dy]]`` [arcsec / pixel], as
        ``galsim.BaseWCS.local(pos).getMatrix()``. Point sources don't use it.
    nx, ny, fft_size : int
        Stamp shape and the FFT grid it is cropped from. The image is periodic on that
        grid: light beyond ``fft_size / 2`` of the center wraps back into the stamp.
    lanczos : bool, optional
        If ``True`` (default), interpolate the PSF samples with the Lanczos-3 kernel matching PSFEx.
        If ``False``, shift and convolve directly in Fourier space without the Lanczos-3 kernel.
    cutouts : tuple | None
        ``(images, psfs, matrix, scale)`` of galaxies seen by a sharper telescope instead of ``sersic``, as in
        `cutouts.cutout_kspace`. ``flux`` multiplies the images.
    """
    if basis_k.ndim == 4:
        pk_ri = jnp.tensordot(psf_coefficients.astype(basis_k.dtype), basis_k, axes=1)
        psf_k = jax.lax.complex(pk_ri[..., 0], pk_ri[..., 1])
    else:
        psf_k = jnp.tensordot(psf_coefficients.astype(basis_k.dtype), basis_k, axes=1)
    return _render(flux, dx, dy, psf_k, sersic, wcs_jacobian, nx, ny, fft_size, lanczos=lanczos, cutouts=cutouts)


@partial(jax.jit, static_argnames=("nx", "ny", "fft_size", "lanczos"))
def render_batch_psf_k(
    flux: jax.Array,
    dx: jax.Array,
    dy: jax.Array,
    psf_k: jax.Array,
    sersic: tuple[jax.Array, jax.Array, jax.Array, jax.Array]
    | tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array], ...]
    | None,
    wcs_jacobian: jax.Array | None,
    *,
    nx: int,
    ny: int,
    fft_size: int,
    lanczos: bool = True,
    cutouts: tuple | None = None,
) -> jax.Array:
    """Draw ``N`` stamps from precomputed PSF transforms ``psf_k`` of shape ``(N, fft_size, fft_size // 2 + 1)``."""
    return _render(flux, dx, dy, psf_k, sersic, wcs_jacobian, nx, ny, fft_size, lanczos=lanczos, cutouts=cutouts)


@partial(jax.jit, static_argnames=("nx", "ny", "fft_size", "lanczos"))
def render_batch(
    flux: jax.Array,
    dx: jax.Array,
    dy: jax.Array,
    psf: jax.Array,
    sersic: tuple[jax.Array, jax.Array, jax.Array, jax.Array]
    | tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array], ...]
    | None,
    wcs_jacobian: jax.Array | None,
    *,
    nx: int,
    ny: int,
    fft_size: int,
    lanczos: bool = True,
    cutouts: tuple | None = None,
) -> jax.Array:
    """Draw ``N`` stamps, each with a PSF image of its own, shape ``(N, ny, nx)``.

    ``psf`` is ``(N, P, P)``, P odd, on the pixel grid, with the pixel response included. The rest is as in
    `render_batch_psf_basis`, which is for PSFs that are sums of a few images."""
    psf_k = jax.vmap(lambda p: _psf_kspace(p, fft_size))(psf)
    return _render(flux, dx, dy, psf_k, sersic, wcs_jacobian, nx, ny, fft_size, lanczos=lanczos, cutouts=cutouts)
