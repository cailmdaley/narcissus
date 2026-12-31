"""Conditional lumpy, lopsided galaxy substructure in the pre-PSF, noiseless source plane.

Adds ``K`` analytic Gaussian knots to a smooth Sérsic (or bulge+disk) base profile while
strictly conserving total flux and flux-weighted centroid. Knot flux fraction is conditioned
on galaxy size, brightness, colour and redshift, with default parameters learned by
forward-modeling through Euclid Q1 PSFs and sky noise (zero training-image PSF or noise
enters the model).

Follows Narcissus's two-tier design:
- **Exact reference:** `galsim_lumpy_profile` builds an exact `galsim.Add` of the shifted
  smooth base and analytic `galsim.Gaussian` knots, sheared coherently by cosmic shear.
- **Fast JAX renderer:** `render_lumpy_batch_psf_k` adds the closed-form Fourier transform
  of the knots directly onto `narcissus.images.fast_jax`'s Hankel-table Sérsic spectrum,
  sharing one PSF multiply and inverse FFT per galaxy.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.images.fast_jax import (
    _fourier_shift,
    _inv2x2,
    _kgrid_1d,
    _pruned_crop,
    _sersic_kspace_from_inv,
    _stamp_center,
)

__all__ = [
    "DEFAULT_LUMPY_MODEL",
    "LumpyModel",
    "LumpyRealization",
    "galsim_lumpy_profile",
    "render_lumpy_batch_psf_k",
    "sample_substructure",
    "shear_substructure",
]


@dataclass(frozen=True)
class LumpyModel:
    """Conditional pre-PSF lumpy galaxy model parameters.

    Default values were learned on four Euclid Q1 tiles (102158581, 102158584, 102158587,
    102159188) by forward-modeling through each tile's measured oversampled PSF and empty-sky
    noise, and validated blind on two held-out tiles (102159190, 102159195).

    Attributes
    ----------
    b0, bm, br, bc, bz : float
        Logit-scale linear predictors of lump flux fraction ``f_lump`` on
        ``(mag - 23)``, ``ln(hlr / 0.30")``, ``(g - i) - 0.80``, and ``(z - 0.80)``.
    sig_f : float
        Galaxy-to-galaxy log-scatter in lump fraction.
    alpha_r : float
        Radial placement scale of knots in units of ``hlr``.
    alpha_sig : float
        Knot Gaussian width ``sigma_k`` in units of ``hlr``.
    log_aw : float
        Log Dirichlet concentration for knot flux weights (negative gives 1-3 dominant knots).
    n_knots : int
        Fixed number of knots per galaxy (static shape for JAX batching).
    f_max : float
        Maximum lump flux fraction.
    sigma_min : float
        Minimum knot Gaussian width [arcsec].
    """

    b0: float = -1.5285
    bm: float = 0.2545
    br: float = 0.2636
    bc: float = -0.5236
    bz: float = 0.5255
    sig_f: float = 0.7975
    alpha_r: float = 1.1500
    alpha_sig: float = 0.2735
    log_aw: float = -0.3996
    n_knots: int = 6
    f_max: float = 0.70
    sigma_min: float = 0.03


DEFAULT_LUMPY_MODEL = LumpyModel()


@dataclass(frozen=True)
class LumpyRealization:
    """Pre-PSF, noiseless knot realization for ``N`` galaxies, strictly centroid-conserved.

    All positions and widths are in sky arcsec relative to the galaxy centroid:
    ``(1 - f_lump) * base_x + sum_k(knot_flux * knot_x) == 0`` (and identically for ``y``).
    """

    f_lump: np.ndarray      # (N,) total lump flux fraction
    knot_flux: np.ndarray   # (N, K) individual knot flux fractions, sum_k = f_lump
    knot_x: np.ndarray      # (N, K) sky x [arcsec]
    knot_y: np.ndarray      # (N, K) sky y [arcsec]
    base_x: np.ndarray      # (N,) smooth base shift x [arcsec]
    base_y: np.ndarray      # (N,) smooth base shift y [arcsec]
    knot_sigma: np.ndarray  # (N, K) intrinsic circular Gaussian sigma [arcsec]


def sample_substructure(
    hlr: np.ndarray,
    mag: np.ndarray,
    color_gi: np.ndarray,
    z: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    rng: np.random.Generator,
    *,
    model: LumpyModel = DEFAULT_LUMPY_MODEL,
) -> LumpyRealization:
    """Sample pre-PSF analytic knots conditioned on ``(size, brightness, colour, redshift)``."""
    hlr_a = np.clip(np.asarray(hlr, dtype=np.float64), 0.06, 2.0)
    mag_a = np.clip(np.asarray(mag, dtype=np.float64), 20.0, 25.5)
    gi_raw = np.asarray(color_gi, dtype=np.float64)
    z_raw = np.asarray(z, dtype=np.float64)
    gi_a = np.where(np.isfinite(gi_raw), np.clip(gi_raw, -0.5, 3.0), 0.80)
    z_a = np.where(np.isfinite(z_raw), np.clip(z_raw, 0.05, 3.0), 0.80)
    e1_a = np.asarray(e1, dtype=np.float64)
    e2_a = np.asarray(e2, dtype=np.float64)

    n_gal = len(hlr_a)
    k_n = model.n_knots

    mu = (
        model.b0
        + model.bm * (mag_a - 23.0)
        + model.br * np.log(hlr_a / 0.30)
        + model.bc * (gi_a - 0.80)
        + model.bz * (z_a - 0.80)
    )
    log_f = mu + abs(model.sig_f) * rng.normal(size=n_gal)
    f_lump = model.f_max / (1.0 + np.exp(-np.clip(log_f, -10.0, 10.0)))

    aw = float(np.exp(np.clip(model.log_aw, -2.0, 2.0)))
    raw_w = rng.gamma(aw, 1.0, size=(n_gal, k_n))
    raw_w /= np.maximum(raw_w.sum(axis=1, keepdims=True), 1e-12)
    knot_flux = f_lump[:, None] * raw_w

    scale_r = np.clip(model.alpha_r, 0.15, 1.8) * hlr_a[:, None]
    r_circ = np.minimum(rng.gamma(2.0, 0.5 * scale_r, size=(n_gal, k_n)), 2.5 * hlr_a[:, None])
    phi = rng.uniform(0.0, 2.0 * np.pi, size=(n_gal, k_n))
    ux = r_circ * np.cos(phi)
    uy = r_circ * np.sin(phi)

    # Map circular disk coordinates into the galaxy's intrinsic elliptical frame
    e_abs2 = e1_a * e1_a + e2_a * e2_a
    norm = 1.0 / np.sqrt(np.maximum(1.0 - e_abs2, 0.05))
    gx = norm[:, None] * ((1.0 + e1_a[:, None]) * ux + e2_a[:, None] * uy)
    gy = norm[:, None] * (e2_a[:, None] * ux + (1.0 - e1_a[:, None]) * uy)

    # Exact flux-weighted centroid conservation: (1-f)*x0 + sum_k w_k*(gx_k + x0) = 0
    base_x = -(knot_flux * gx).sum(axis=1)
    base_y = -(knot_flux * gy).sum(axis=1)
    knot_x = gx + base_x[:, None]
    knot_y = gy + base_y[:, None]

    knot_sigma = np.maximum(np.clip(model.alpha_sig, 0.05, 0.8) * hlr_a[:, None], model.sigma_min)
    knot_sigma = knot_sigma * np.exp(0.2 * rng.normal(size=(n_gal, k_n)))

    return LumpyRealization(
        f_lump=f_lump,
        knot_flux=knot_flux,
        knot_x=knot_x,
        knot_y=knot_y,
        base_x=base_x,
        base_y=base_y,
        knot_sigma=knot_sigma,
    )


def shear_substructure(
    realization: LumpyRealization,
    g1: np.ndarray | float,
    g2: np.ndarray | float,
) -> LumpyRealization:
    """Apply area-preserving reduced shear ``(g1, g2)`` to knot and base positions."""
    g1_a = np.broadcast_to(np.asarray(g1, dtype=np.float64), realization.f_lump.shape)
    g2_a = np.broadcast_to(np.asarray(g2, dtype=np.float64), realization.f_lump.shape)
    norm = 1.0 / np.sqrt(np.maximum(1.0 - g1_a * g1_a - g2_a * g2_a, 1e-6))

    bx = norm * ((1.0 + g1_a) * realization.base_x + g2_a * realization.base_y)
    by = norm * (g2_a * realization.base_x + (1.0 - g1_a) * realization.base_y)
    kx = norm[:, None] * ((1.0 + g1_a[:, None]) * realization.knot_x + g2_a[:, None] * realization.knot_y)
    ky = norm[:, None] * (g2_a[:, None] * realization.knot_x + (1.0 - g1_a[:, None]) * realization.knot_y)

    return LumpyRealization(
        f_lump=realization.f_lump,
        knot_flux=realization.knot_flux,
        knot_x=kx,
        knot_y=ky,
        base_x=bx,
        base_y=by,
        knot_sigma=realization.knot_sigma,
    )


def galsim_lumpy_profile(
    base_profile,
    realization: LumpyRealization,
    index: int,
    *,
    flux: float = 1.0,
    g1_cosmic: float = 0.0,
    g2_cosmic: float = 0.0,
    gsparams=None,
):
    """Exact GalSim reference profile for galaxy ``index``: smooth base + analytic Gaussian knots,
    sheared coherently by ``(g1_cosmic, g2_cosmic)``."""
    import galsim

    f_l = float(realization.f_lump[index])
    comps = [
        base_profile.withFlux(flux * (1.0 - f_l)).shift(
            float(realization.base_x[index]), float(realization.base_y[index])
        )
    ]
    for k in range(realization.knot_flux.shape[1]):
        wk = float(realization.knot_flux[index, k])
        if wk <= 0.0:
            continue
        knot = galsim.Gaussian(
            sigma=float(realization.knot_sigma[index, k]),
            flux=flux * wk,
            gsparams=gsparams,
        ).shift(float(realization.knot_x[index, k]), float(realization.knot_y[index, k]))
        comps.append(knot)
    prof = galsim.Add(comps, gsparams=gsparams)
    if g1_cosmic != 0.0 or g2_cosmic != 0.0:
        prof = prof.shear(g1=float(g1_cosmic), g2=float(g2_cosmic))
    return prof


@partial(jax.jit, static_argnames=("nx", "ny", "fft_size"))
def render_lumpy_batch_psf_k(
    flux: jax.Array,
    dx: jax.Array,
    dy: jax.Array,
    psf_k: jax.Array,
    hlr: jax.Array,
    sersic_n: jax.Array,
    e1_total: jax.Array,
    e2_total: jax.Array,
    f_lump: jax.Array,
    base_x: jax.Array,
    base_y: jax.Array,
    knot_flux: jax.Array,
    knot_x: jax.Array,
    knot_y: jax.Array,
    knot_sigma: jax.Array,
    g1_cosmic: jax.Array,
    g2_cosmic: jax.Array,
    wcs_jacobian: jax.Array,
    *,
    nx: int,
    ny: int,
    fft_size: int,
) -> jax.Array:
    """Fast JAX FFT renderer for ``N`` lumpy galaxies sharing one PSF multiply and IFFT.

    ``base_x, base_y, knot_x, knot_y`` are the **post-cosmic-shear** sky-frame offsets [arcsec]
    (from `shear_substructure(realization, g1_cosmic, g2_cosmic)`), ``e1_total, e2_total`` are
    the post-cosmic-shear base ellipticities with cosmic shear applied **after** intrinsic
    ellipticity (``compose_ellipticity(e1_int, e2_int, g1_cosmic, g2_cosmic)``, i.e.
    ``galsim.Shear(g_cosmic) + galsim.Shear(e_int)`` — non-collinear shears do not commute),
    and ``g1_cosmic, g2_cosmic`` shear each knot's intrinsic Gaussian covariance coherently.
    Matches `galsim_lumpy_profile` with `no_pixel`.
    """
    dtype = flux.dtype
    kx_1d, ky_1d = _kgrid_1d(fft_size, dtype)
    kx2 = (kx_1d * kx_1d)[None, None, :]
    ky2 = (ky_1d * ky_1d)[None, :, None]
    kxky = (ky_1d[:, None] * kx_1d[None, :])[None, :, :]

    inv_j = _inv2x2(wcs_jacobian)
    j00, j01, j10, j11 = inv_j

    # Smooth base Sérsic shifted by (base_x, base_y) in sky arcsec -> pixel shift via J^-1
    base_k = _sersic_kspace_from_inv(hlr, sersic_n, e1_total, e2_total, inv_j, kx2, ky2, kxky)
    bdx = j00 * base_x + j01 * base_y
    bdy = j10 * base_x + j11 * base_y
    b_px = _fourier_shift(kx_1d, bdx, -1)
    b_py = _fourier_shift(ky_1d, bdy, fft_size // 2)
    gal_k = ((1.0 - f_lump)[:, None, None] * base_k) * b_py[:, :, None] * b_px[:, None, :]

    # Cosmic shear covariance matrix A A^T for each knot Gaussian
    norm = 1.0 / jnp.maximum(1.0 - g1_cosmic * g1_cosmic - g2_cosmic * g2_cosmic, 1e-6)
    m_uu = ((1.0 + g1_cosmic) ** 2 + g2_cosmic * g2_cosmic) * norm
    m_vv = ((1.0 - g1_cosmic) ** 2 + g2_cosmic * g2_cosmic) * norm
    m_uv = 2.0 * g2_cosmic * norm
    c_xx = m_uu * j00 * j00 + 2.0 * m_uv * j00 * j01 + m_vv * j01 * j01
    c_yy = m_uu * j10 * j10 + 2.0 * m_uv * j10 * j11 + m_vv * j11 * j11
    c_2xy = 2.0 * (m_uu * j00 * j10 + m_uv * (j00 * j11 + j01 * j10) + m_vv * j01 * j11)
    k2_unit = c_xx[:, None, None] * kx2 + c_yy[:, None, None] * ky2 + c_2xy[:, None, None] * kxky

    n_knots = knot_flux.shape[1]
    for k in range(n_knots):
        sig2 = (knot_sigma[:, k] * knot_sigma[:, k])[:, None, None]
        kdx = j00 * knot_x[:, k] + j01 * knot_y[:, k]
        kdy = j10 * knot_x[:, k] + j11 * knot_y[:, k]
        k_px = _fourier_shift(kx_1d, kdx, -1)
        k_py = _fourier_shift(ky_1d, kdy, fft_size // 2)
        knot_k = (knot_flux[:, k][:, None, None] * jnp.exp(-0.5 * sig2 * k2_unit)) * k_py[:, :, None] * k_px[:, None, :]
        gal_k = gal_k + knot_k

    # Stamp center offset + alternating sign for _pruned_crop
    cx_off, cy_off = _stamp_center(nx, ny, fft_size)
    x_tot = dx + jnp.asarray(cx_off, dtype)
    y_tot = dy + jnp.asarray(cy_off, dtype)
    sign_x = jnp.where(jnp.arange(fft_size // 2 + 1) % 2 == 0, 1.0, -1.0).astype(dtype)
    sign_y = jnp.where(jnp.arange(fft_size) % 2 == 0, 1.0, -1.0).astype(dtype)
    px = (flux[:, None] * sign_x[None, :]) * _fourier_shift(kx_1d, x_tot, -1)
    py = sign_y[None, :] * _fourier_shift(ky_1d, y_tot, fft_size // 2)
    total_k = ((gal_k * psf_k) * py[:, :, None]) * px[:, None, :]
    return _pruned_crop(total_k, nx, ny, fft_size)
