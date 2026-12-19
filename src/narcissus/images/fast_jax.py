"""Batched Sersic stamps on a fixed FFT grid, for `render_batch(backend="fast_jax")`.

A sheared, magnified Sersic profile's Fourier transform depends on the wavevector
only through q = r_e |A k|, so one radial table S_n(q) serves every galaxy. Each
stamp is that table times the PSF's transform (and the pixel's, for
``method="fft"``), inverse-transformed on a ``fft_size`` grid and cropped.
Everything after the PSF is drawn is one jitted function of the galaxy columns,
so it is differentiable in them and batches on a GPU.

The table is built in memory on first use (about 0.1 s): each row is the analytic
transform of a 20-component Gaussian mixture fitted to the Sersic profile, so
S_n(0) = 1 analytically (clamped at q = 1e-4 in lookup, within ~3e-7 of 1). The index runs over
[0.3, 6.2]. Lookups are bilinear in (n, log10 q), so gradients are exact for the
table but not smooth: the n-gradient is constant between knots 0.05 apart, and
gradients in size, shear and magnification jump by up to ~2e-4 (relative) where a
pixel's q crosses a knot.
"""

from __future__ import annotations

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import nnls
from scipy.special import gamma, gammaincinv

SERSIC_N_MIN = 0.3
SERSIC_N_MAX = 6.2
_N_KNOTS = 119  # dn = 0.05
_LOGQ_MIN = -4.0
_LOGQ_MAX = 3.0
_Q_KNOTS = 512


def _fit_sersic_mixture(n: float, k_comp: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Weights and widths (in units of r_e) of a Gaussian mixture fitted to a unit-flux,
    unit-half-light-radius Sersic(n), rescaled so its half-light radius is exactly 1."""
    if abs(n - 0.5) < 1e-6:
        return np.array([1.0]), np.array([1.0 / np.sqrt(2.0 * np.log(2.0))])
    bn = float(gammaincinv(2.0 * n, 0.5))
    norm = bn ** (2.0 * n) / (2.0 * np.pi * n * gamma(2.0 * n))
    log_r_min = -3.2 - 1.3 * np.clip((n - 0.5) / 3.0, 0.0, 1.0)
    log_r_max = min(2.2, 0.9 + 0.25 * n)
    r = np.logspace(log_r_min, log_r_max, 900)
    sigmas = np.logspace(log_r_min + 0.1, log_r_max - 0.1, k_comp)
    profile = norm * np.exp(-bn * r ** (1.0 / n))
    basis = np.exp(-0.5 * (r[:, None] / sigmas[None, :]) ** 2) / (2.0 * np.pi * sigmas[None, :] ** 2)
    # Rows weighted for both enclosed flux (r dr) and surface brightness in the wings,
    # plus a strong unit-flux row.
    w_flux = r ** 1.25
    w_sb = np.maximum(profile, 1e-14 * norm) ** -0.35 * r ** 0.75
    w_row = w_flux / np.max(w_flux * profile) + 0.15 * w_sb / np.max(w_sb * profile)
    a = np.vstack([basis * w_row[:, None], np.full((1, k_comp), 100.0)])
    b = np.concatenate([profile * w_row, [100.0]])
    weights, _ = nnls(a, b, maxiter=5000)
    weights /= weights.sum()
    lo, hi = 0.5, 1.8
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        enclosed = np.sum(weights * (1.0 - np.exp(-0.5 / (mid * sigmas) ** 2)))
        lo, hi = (mid, hi) if enclosed > 0.5 else (lo, mid)
    return weights, sigmas * 0.5 * (lo + hi)


@lru_cache(maxsize=1)
def sersic_kspace_table() -> np.ndarray:
    """S_n(q) on the (n, log10 q) grid, shape (119, 512), float64."""
    q = 10.0 ** np.linspace(_LOGQ_MIN, _LOGQ_MAX, _Q_KNOTS)
    table = np.empty((_N_KNOTS, _Q_KNOTS))
    for i, n in enumerate(np.linspace(SERSIC_N_MIN, SERSIC_N_MAX, _N_KNOTS)):
        w, s = _fit_sersic_mixture(float(n))
        table[i] = np.sum(w[:, None] * np.exp(-0.5 * (s[:, None] * q[None, :]) ** 2), axis=0)
    return table


def check_columns(hlr, sersic_n, g1, g2, mu, *, flux=None, dx=None, dy=None) -> None:
    """Raise on values the jitted renderer would draw wrongly without complaint:
    it clamps n to [0.3, 6.2] and regularises 1 - |g|^2."""
    hlr, n, g1, g2, mu = (np.asarray(v, dtype=np.float64) for v in (hlr, sersic_n, g1, g2, mu))
    extras = [np.asarray(v, dtype=np.float64) for v in (flux, dx, dy) if v is not None]
    if not all(np.all(np.isfinite(v)) for v in (hlr, n, g1, g2, mu, *extras)):
        raise ValueError("fast_jax columns contain non-finite values.")
    if np.any(hlr <= 0.0) or np.any(mu <= 0.0):
        raise ValueError("fast_jax needs hlr > 0 and mu > 0.")
    if np.any((n < SERSIC_N_MIN) | (n > SERSIC_N_MAX)):
        raise ValueError(f"fast_jax supports Sersic n in [{SERSIC_N_MIN}, {SERSIC_N_MAX}]; got [{n.min():.3g}, {n.max():.3g}].")
    if np.any(g1 * g1 + g2 * g2 >= 1.0):
        raise ValueError("fast_jax needs |g| < 1.")


def _kgrid(fft_size: int, dtype) -> tuple[jax.Array, jax.Array]:
    """(kx, ky) in radians per pixel on the rfft2 grid."""
    ky = 2.0 * jnp.pi * jnp.fft.fftfreq(fft_size).astype(dtype)
    kx = 2.0 * jnp.pi * jnp.fft.rfftfreq(fft_size).astype(dtype)
    return jnp.meshgrid(kx, ky, indexing="xy")


def _psf_kspace(psf_image: jax.Array, fft_size: int) -> jax.Array:
    """Transform of a unit-sum PSF image whose true centre ((P-1)/2) is the origin."""
    py, px = psf_image.shape
    y0, x0 = fft_size // 2 - py // 2, fft_size // 2 - px // 2
    padded = jnp.zeros((fft_size, fft_size), psf_image.dtype).at[y0 : y0 + py, x0 : x0 + px].set(psf_image)
    psf_k = jnp.fft.rfft2(jnp.fft.ifftshift(padded))
    # An even side puts the true centre half a pixel below the origin; shift it back.
    cy, cx = (py - 1) / 2 - py // 2, (px - 1) / 2 - px // 2
    if cy or cx:
        kx, ky = _kgrid(fft_size, psf_image.dtype)
        psf_k = psf_k * jnp.exp(1j * (kx * cx + ky * cy))
    return psf_k


@partial(jax.jit, static_argnames=("nx", "ny", "fft_size", "convolve_pixel"))
def render_sersic_batch(
    flux: jax.Array,
    hlr: jax.Array,
    sersic_n: jax.Array,
    g1: jax.Array,
    g2: jax.Array,
    mu: jax.Array,
    dx: jax.Array,
    dy: jax.Array,
    psf_image: jax.Array,
    *,
    nx: int,
    ny: int,
    fft_size: int,
    scale: float | jax.Array,
    convolve_pixel: bool = True,
) -> jax.Array:
    """Draw ``N`` PSF-convolved Sersic stamps, shape ``(N, ny, nx)``.

    Parameters
    ----------
    flux, hlr, sersic_n, g1, g2, mu, dx, dy : jax.Array
        Columns of length ``N``: flux before magnification, half-light radius [arcsec],
        Sersic index, reduced shear, magnification, and offset [pixels] of the centre
        from the stamp's true centre ((nx-1)/2, (ny-1)/2), as GalSim's ``offset``.
    psf_image : jax.Array
        Unit-sum PSF image at pixel scale ``scale``, sampled without the pixel
        response; at most ``fft_size`` on a side.
    nx, ny, fft_size : int
        Stamp shape and the FFT grid it is cropped from. The image is periodic on that
        grid: light beyond ``fft_size / 2`` of the centre wraps back into the stamp.
    scale : float
        Pixel scale [arcsec / pixel].
    convolve_pixel : bool
        Convolve with the square pixel, as GalSim's ``method="fft"``; ``False`` is
        ``method="no_pixel"``.
    """
    if nx <= 0 or ny <= 0 or fft_size <= 0:
        raise ValueError(f"nx, ny and fft_size must be positive; got ({nx}, {ny}, {fft_size}).")
    if max(nx, ny) > fft_size or max(psf_image.shape) > fft_size:
        raise ValueError(f"Stamp ({ny}, {nx}) and PSF {psf_image.shape} must fit in fft_size={fft_size}.")
    dtype = jnp.result_type(flux, hlr, sersic_n, g1, g2, mu, dx, dy, psf_image, jnp.float32)
    flux = jnp.asarray(flux, dtype=dtype)
    hlr = jnp.asarray(hlr, dtype=dtype)
    sersic_n = jnp.asarray(sersic_n, dtype=dtype)
    g1 = jnp.asarray(g1, dtype=dtype)
    g2 = jnp.asarray(g2, dtype=dtype)
    mu = jnp.asarray(mu, dtype=dtype)
    dx = jnp.asarray(dx, dtype=dtype)
    dy = jnp.asarray(dy, dtype=dtype)
    scale = jnp.asarray(scale, dtype=dtype)
    kx, ky = _kgrid(fft_size, dtype)
    table = jnp.asarray(sersic_kspace_table(), dtype=dtype)
    dn = (SERSIC_N_MAX - SERSIC_N_MIN) / (_N_KNOTS - 1)
    dlq = (_LOGQ_MAX - _LOGQ_MIN) / (_Q_KNOTS - 1)
    x_start, y_start = (fft_size - nx) // 2, (fft_size - ny) // 2
    # Position of each stamp's true centre relative to the FFT origin at fft_size // 2.
    base_x = x_start + 0.5 * (nx - 1) - fft_size // 2
    base_y = y_start + 0.5 * (ny - 1) - fft_size // 2

    # Shear then magnify, as GSObject.shear(g).magnify(mu): the profile's covariance
    # scales by mu * J J^T with J = [[1 + g1, g2], [g2, 1 - g1]] / sqrt(1 - |g|^2).
    scale_sq = mu / jnp.maximum(1.0 - g1 * g1 - g2 * g2, 1e-6)
    m_xx = ((1.0 + g1) ** 2 + g2 * g2) * scale_sq
    m_yy = ((1.0 - g1) ** 2 + g2 * g2) * scale_sq
    m_xy = 2.0 * g2 * scale_sq
    hlr_pix = hlr / scale

    def one(f, r_e, n, mxx, mxy, myy, sx, sy):
        q = r_e * jnp.sqrt(jnp.maximum(mxx * kx * kx + 2.0 * mxy * kx * ky + myy * ky * ky, 0.0) + 1e-30)
        logq = jnp.log10(jnp.maximum(q, 10.0 ** _LOGQ_MIN))
        pn = jnp.clip((n - SERSIC_N_MIN) / dn, 0.0, _N_KNOTS - 1.0001)
        pq = jnp.clip((logq - _LOGQ_MIN) / dlq, 0.0, _Q_KNOTS - 1.0001)
        i_n, i_q = jnp.floor(pn).astype(jnp.int32), jnp.floor(pq).astype(jnp.int32)
        fn, fq = pn - i_n, pq - i_q
        amp = (1.0 - fn) * ((1.0 - fq) * table[i_n, i_q] + fq * table[i_n, i_q + 1]) + fn * (
            (1.0 - fq) * table[i_n + 1, i_q] + fq * table[i_n + 1, i_q + 1]
        )
        amp = jnp.where(logq > _LOGQ_MAX, 0.0, amp)
        return f * amp * jnp.exp(-1j * (kx * sx + ky * sy))

    gal_k = jax.vmap(one)(flux * mu, hlr_pix, sersic_n, m_xx, m_xy, m_yy, base_x + dx, base_y + dy)
    total_k = gal_k * _psf_kspace(psf_image.astype(dtype), fft_size)[None]
    if convolve_pixel:
        total_k = total_k * (jnp.sinc(kx / (2.0 * jnp.pi)) * jnp.sinc(ky / (2.0 * jnp.pi)))[None]
    images = jnp.fft.fftshift(jnp.fft.irfft2(total_k, s=(fft_size, fft_size)), axes=(-2, -1))
    return images[:, y_start : y_start + ny, x_start : x_start + nx]
