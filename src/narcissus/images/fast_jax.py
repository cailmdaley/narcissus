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
each side and preserving signed oscillatory lobes for ``n < 0.5``), and evaluated
with C^1 bicubic Catmull-Rom interpolation in ``(n, ln q)`` over ``q in [1e-3, 1e4]``.
"""

from __future__ import annotations

from functools import lru_cache, partial
from typing import Any

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
import numpy as np
from scipy.fft import fht, fhtoffset, set_workers
from scipy.special import gammaincinv, gammaln

from narcissus.images.cutouts import cutout_kspace

SERSIC_N_MIN = 0.3
SERSIC_N_MAX = 6.2
_HANKEL_DN: float = 0.025
_HANKEL_N_SAMPLES: int = round((SERSIC_N_MAX - SERSIC_N_MIN) / _HANKEL_DN) + 3  # 1 ghost knot each side
_HANKEL_Q_MIN: float = 1e-3
_HANKEL_Q_MAX: float = 1e4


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

    # Ghost knots at indices 0 and n_len - 1 bracket [SERSIC_N_MIN, SERSIC_N_MAX] cleanly
    u_n = (jnp.asarray(sersic_n, dtype=dtype) - n0) / dn
    u_n_clip = jnp.clip(u_n, 1.0, float(n_len - 2) - 1e-6)
    i_n = jnp.floor(u_n_clip).astype(jnp.int32)
    t_n = u_n_clip - i_n.astype(dtype)

    q_arr = jnp.asarray(q, dtype=dtype)
    # Safe log above q_min so autodiff never sees log(0)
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


def _kgrid(fft_size: int, dtype) -> tuple[jax.Array, jax.Array]:
    """(kx, ky) in radians per pixel on the rfft2 grid."""
    ky = 2.0 * jnp.pi * jnp.fft.fftfreq(fft_size).astype(dtype)
    kx = 2.0 * jnp.pi * jnp.fft.rfftfreq(fft_size).astype(dtype)
    return jnp.meshgrid(kx, ky, indexing="xy")


def _psf_kspace(psf_image: jax.Array, fft_size: int) -> jax.Array:
    """Transform of a unit-sum PSF image, whose side is odd, about its middle pixel."""
    py, px = psf_image.shape
    y0, x0 = fft_size // 2 - py // 2, fft_size // 2 - px // 2
    padded = jnp.zeros((fft_size, fft_size), psf_image.dtype).at[y0 : y0 + py, x0 : x0 + px].set(psf_image)
    return jnp.fft.rfft2(jnp.fft.ifftshift(padded))


def _stamp_center(nx: int, ny: int, fft_size: int) -> tuple[float, float]:
    """Position of a stamp's true center relative to the FFT origin at ``fft_size // 2``."""
    x_start, y_start = (fft_size - nx) // 2, (fft_size - ny) // 2
    return x_start + 0.5 * (nx - 1) - fft_size // 2, y_start + 0.5 * (ny - 1) - fft_size // 2


def _crop(total_k: jax.Array, nx: int, ny: int, fft_size: int) -> jax.Array:
    """Stamps ``(N, ny, nx)`` cut from the middle of the inverse transforms of ``total_k``."""
    x_start, y_start = (fft_size - nx) // 2, (fft_size - ny) // 2
    images = jnp.fft.fftshift(jnp.fft.irfft2(total_k, s=(fft_size, fft_size)), axes=(-2, -1))
    return images[:, y_start : y_start + ny, x_start : x_start + nx]


def _sky_kgrid(wcs_jacobian, fft_size: int) -> tuple[jax.Array, jax.Array]:
    """The sky wavevector of each pixel wavevector, k_sky = J^-T k_pix, ``(N, fft_size, fft_size // 2 + 1)`` each."""
    kx, ky = _kgrid(fft_size, wcs_jacobian.dtype)
    column = lambda v: v[:, None, None]
    inverse = jnp.linalg.inv(wcs_jacobian)
    return column(inverse[:, 0, 0]) * kx + column(inverse[:, 1, 0]) * ky, column(inverse[:, 0, 1]) * kx + column(inverse[:, 1, 1]) * ky


def _sersic_kspace(hlr, sersic_n, g1, g2, wcs_jacobian, fft_size: int) -> jax.Array:
    """Transforms ``(N, fft_size, fft_size // 2 + 1)`` of centered unit-flux Sersic galaxies."""
    column = lambda v: v[:, None, None]
    ku, kv = _sky_kgrid(wcs_jacobian, fft_size)
    # As GSObject.shear(g): the profile's covariance becomes A A^T with
    # A = [[1 + g1, g2], [g2, 1 - g1]] / sqrt(1 - |g|^2).
    norm = 1.0 / jnp.maximum(1.0 - g1 * g1 - g2 * g2, 1e-6)
    m_uu = column(((1.0 + g1) ** 2 + g2 * g2) * norm)
    m_vv = column(((1.0 - g1) ** 2 + g2 * g2) * norm)
    m_uv = column(2.0 * g2 * norm)
    q = column(hlr) * jnp.sqrt(jnp.maximum(m_uu * ku * ku + 2.0 * m_uv * ku * kv + m_vv * kv * kv, 0.0) + 1e-30)
    return eval_sersic_hankel(column(sersic_n), q, dtype=hlr.dtype)


def psf_basis_kspace(basis: ArrayLike, wcs_jacobian: ArrayLike, fft_size: int) -> jax.Array:
    """Transforms of a linear PSF model's basis images and of their small distortions.

    ``basis`` is ``(B, P, P)``, P odd, on the pixel grid (a PSFEx model's images, pixel response included).
    Returns ``(4 B, fft_size, fft_size // 2 + 1)``: the images, then their derivatives with respect
    to a shear ``g1``, a shear ``g2`` and a fractional growth ``dT/T`` of the area, all applied in
    the sky frame of the local Jacobian ``wcs_jacobian``. Any PSF of the model, distorted to first
    order, is a sum of these with the coefficients of `psf_basis_coefficients`."""
    basis = jnp.asarray(basis)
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


def galaxy_psf(samples) -> np.ndarray:
    """The PSF that a drawn galaxy is convolved with, on the pixels, from the PSF model's samples ``(..., P, P)``.

    It is the samples times the transform of the kernel that interpolates them. Divide by it, not by the
    samples, when you measure drawn galaxies with their own PSF: the samples of a UNIONS PSFEx model raise the
    shear of metacalibration by 3e-3 to 28e-3, more for smaller galaxies."""
    samples = np.asarray(samples, float)
    n = samples.shape[-1]
    k = _lanczos_transform(2 * np.pi * np.fft.fftfreq(2 * n))
    return np.fft.ifft2(np.fft.fft2(samples, (2 * n, 2 * n)) * k[:, None] * k).real[..., :n, :n]


def _render(flux, dx, dy, psf_k, sersic, wcs_jacobian, nx: int, ny: int, fft_size: int, cutouts=None) -> jax.Array:
    """Stamps of point sources, Sersic galaxies or galaxies seen as cutouts, with the PSF transforms ``psf_k``."""
    kx, ky = _kgrid(fft_size, flux.dtype)
    center_x, center_y = _stamp_center(nx, ny, fft_size)
    x, y = center_x + dx, center_y + dy
    if sersic is None and cutouts is None:
        obj_k = _lanczos_shift(kx[0], x)[:, None, :] * _lanczos_shift(ky[:, 0], y)[:, :, None]
    else:
        kernel = jnp.asarray(_lanczos_transform(2 * np.pi * np.fft.fftfreq(fft_size)), flux.dtype)
        phase = jnp.exp(-1j * (kx * x[:, None, None] + ky * y[:, None, None]))
        if cutouts is None:
            galaxy_k = _sersic_kspace(*sersic, wcs_jacobian, fft_size)
        else:
            galaxy_k = cutout_kspace(*cutouts[:3], *_sky_kgrid(wcs_jacobian, fft_size), cutouts[3])
        obj_k = kernel[:, None] * kernel[: fft_size // 2 + 1] * galaxy_k * phase
    return _crop(flux[:, None, None] * obj_k * psf_k, nx, ny, fft_size)


@partial(jax.jit, static_argnames=("nx", "ny", "fft_size"))
def render_batch_psf_basis(
    flux: jax.Array,
    dx: jax.Array,
    dy: jax.Array,
    psf_coefficients: jax.Array,
    basis_k: jax.Array,
    sersic: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None,
    wcs_jacobian: jax.Array | None,
    *,
    nx: int,
    ny: int,
    fft_size: int,
    cutouts: tuple | None = None,
) -> jax.Array:
    """Draw ``N`` stamps, each with its own PSF from one linear model, shape ``(N, ny, nx)``.

    Between pixels the model is its samples interpolated with a Lanczos-3 kernel, as PSFEx defines it.
    A star reads that function at the pixels. A galaxy is convolved with it; its own light is taken to
    be negligible beyond the pixels' highest frequency, which is good to 1e-3 of its peak at 0.5" seeing.

    Parameters
    ----------
    flux, dx, dy : jax.Array
        Columns of length ``N``: flux, and offset [pixels] of the object from the stamp's
        true center ((nx-1)/2, (ny-1)/2), as GalSim's ``offset``. The dtype of ``flux`` is the stamps'.
    psf_coefficients : jax.Array
        ``(N, 4 B)`` from `psf_basis_coefficients`. The PSF of object ``i`` is
        ``psf_coefficients[i] @ basis_k``.
    basis_k : jax.Array
        `psf_basis_kspace` of the model's ``B`` images on the same ``fft_size``. The first ``B`` rows,
        with the first ``B`` coefficients, are enough for undistorted PSFs. The renderer adds no pixel
        response of its own.
    sersic : tuple of jax.Array | None
        Columns ``(hlr, n, g1, g2)`` of galaxies: half-light radius [arcsec], Sersic index, clamped
        to [0.3, 6.2], and reduced shear in the sky frame. None draws point sources.
    cutouts : tuple | None
        ``(images, psfs, matrix, scale)`` of galaxies seen as images instead, as in `cutouts.cutout_kspace`.
        ``flux`` multiplies the images.
    wcs_jacobian : jax.Array | None
        ``(N, 2, 2)`` local Jacobians ``[[du/dx, du/dy], [dv/dx, dv/dy]]`` [arcsec / pixel], as
        ``galsim.BaseWCS.local(pos).getMatrix()``. Point sources don't use it.
    nx, ny, fft_size : int
        Stamp shape and the FFT grid it is cropped from. The image is periodic on that
        grid: light beyond ``fft_size / 2`` of the center wraps back into the stamp.
    """
    psf_k = jnp.tensordot(psf_coefficients.astype(basis_k.dtype), basis_k, axes=1)
    return _render(flux, dx, dy, psf_k, sersic, wcs_jacobian, nx, ny, fft_size, cutouts)


@partial(jax.jit, static_argnames=("nx", "ny", "fft_size"))
def render_batch(
    flux: jax.Array,
    dx: jax.Array,
    dy: jax.Array,
    psf: jax.Array,
    sersic: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None,
    wcs_jacobian: jax.Array | None,
    *,
    nx: int,
    ny: int,
    fft_size: int,
    cutouts: tuple | None = None,
) -> jax.Array:
    """Draw ``N`` stamps, each with a PSF image of its own, shape ``(N, ny, nx)``.

    ``psf`` is ``(N, P, P)``, P odd, on the pixel grid, with the pixel response included. The rest is as in
    `render_batch_psf_basis`, which is for PSFs that are sums of a few images."""
    psf_k = jax.vmap(lambda p: _psf_kspace(p, fft_size))(psf)
    return _render(flux, dx, dy, psf_k, sersic, wcs_jacobian, nx, ny, fft_size, cutouts)
