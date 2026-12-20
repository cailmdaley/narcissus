"""GPU-batched 6-band UNIONS (`u, g, r, i, z, z2`) synthetic & real-sky Balrog tile simulator.

Builds atop ``narcissus.images.fast_jax`` to render full 6-band UNIONS
coadd tiles on the shared ``0.1857"/px`` TAN grid and export FITS science, weight, and PSF
products directly for real ShapePipe measurement:

- Exact signed FFTLog 2D Sérsic Hankel engine (``n in [0.3, 6.2]``, smooth bicubic Catmull-Rom
  lookup with ``< 1e-8`` autodiff accuracy and ``< 3e-6`` shear parity against C++ GalSim)
  supporting per-galaxy chromatic PSF FFTs, bulge+disc colour gradients, and bounds-safe GPU
  ``scatter_add_to_frame`` with exact even/odd centering.
- Calibrated MegaCam ``r.MP9602`` WFC+DCR chromatic PSF shifts (``MEGACAM_CALIBRATED_CHROM``)
  applied via exact zero-sum Fourier Lie derivatives.
- Correlated Lanczos-3 resampled sky noise, optional structured Galactic cirrus, and CRN
  per-pixel source Poisson shot noise locked across paired shear arms ``(+gamma, -gamma, 0)``.
- Real-sky multi-band Balrog (``bg="real"``): loads staged 6-band UNIONS tiles, extracts
  matched empirical PSFs from the tile's own stars (keeping ``dT/T ~ 0``), and injects sources
  strictly following ``RENDER_POISSON_THEN_ADD_BACKGROUND``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.signal import fftconvolve

from narcissus.contracts import BackgroundMode, MorphType, ObjectType
from narcissus.images.coaddition import CoaddSet
from narcissus.images.fast_jax import (
    SERSIC_N_MAX,
    SERSIC_N_MIN,
    eval_sersic_hankel,
    sersic_hankel_table,
)
from narcissus.images.multiband_sampling import (
    CHROM_V_DCR_REF_ARCSEC2,
    NMGY_TO_UJY,
    UNIONS_BANDS,
    UNIONS_EXTINCTION_RATIOS,
    UNIONS_ZEROPOINTS,
    MultibandTruthCatalog,
    adu_to_ujy,
    compute_galaxy_chromatic_moments,
    make_multiband_paired_arms,
    native_object_id,
    nmgy_to_adu,
    sample_multiband_tile,
)

__all__ = [
    "MEGACAM_CALIBRATED_CHROM",
    "NMGY_TO_UJY",
    "SERSIC_N_MAX",
    "SERSIC_N_MIN",
    "UNIONS_BANDS",
    "UNIONS_EXTINCTION_RATIOS",
    "UNIONS_ZEROPOINTS",
    "BandConditions",
    "ChromaticPsfModel",
    "MultibandFitsExport",
    "MultibandTileConditions",
    "MultibandTileImage",
    "MultibandTruthCatalog",
    "adu_to_ujy",
    "apply_chromatic_psf_shift",
    "check_galaxy_params",
    "chromatic_psf_lie_modes",
    "compute_chromatic_psf_shifts",
    "compute_galaxy_chromatic_moments",
    "crn_normal_plane",
    "crn_sky_noise",
    "default_unions_band_conditions",
    "eval_sersic_hankel",
    "export_multiband_tile_fits",
    "extract_empirical_band_psfs",
    "inject_real_sky_balrog_6band",
    "load_real_unions_6band_patch",
    "make_moffat_psf_stamp",
    "make_multiband_paired_arms",
    "native_object_id",
    "nmgy_to_adu",
    "psf_stamp_to_rfft",
    "render_bdf_fft_batched",
    "render_fft_batched",
    "render_multiband_tile",
    "sample_multiband_tile",
    "scatter_add_to_frame",
    "sersic_hankel_table",
    "stamp_origin_and_offset",
]


def check_galaxy_params(
    *,
    sersic_n: Any | None = None,
    g1: Any | None = None,
    g2: Any | None = None,
    hlr: Any | None = None,
) -> None:
    """Validate host galaxy morphology parameters instead of silently clamping."""
    if sersic_n is not None:
        n_arr = np.asarray(sersic_n, dtype=np.float64)
        if np.any(~np.isfinite(n_arr)) or np.any(n_arr < SERSIC_N_MIN) or np.any(n_arr > SERSIC_N_MAX):
            raise ValueError(
                f"sersic_n must lie in [{SERSIC_N_MIN}, {SERSIC_N_MAX}], "
                f"got range [{float(np.nanmin(n_arr)):.4g}, {float(np.nanmax(n_arr)):.4g}]."
            )
    if g1 is not None or g2 is not None:
        g1_a = np.asarray(0.0 if g1 is None else g1, dtype=np.float64)
        g2_a = np.asarray(0.0 if g2 is None else g2, dtype=np.float64)
        g2_sq = g1_a * g1_a + g2_a * g2_a
        if np.any(~np.isfinite(g2_sq)) or np.any(g2_sq >= 1.0):
            raise ValueError(
                f"Reduced shear magnitude must satisfy |g| < 1, got max |g|^2 = {float(np.nanmax(g2_sq)):.6g}."
            )
    if hlr is not None:
        r_arr = np.asarray(hlr, dtype=np.float64)
        if np.any(~np.isfinite(r_arr)) or np.any(r_arr <= 0.0):
            raise ValueError(
                f"hlr must be finite and positive, got min = {float(np.nanmin(r_arr)):.6g}."
            )


def _rfft_kgrid(fft_size: int, dtype: Any = jnp.float64) -> tuple[jax.Array, jax.Array]:
    """Return half-plane angular pixel wavevector grids ``(kxg, kyg)`` of shape ``(fft, fft//2+1)``."""
    ky = jnp.asarray(2.0 * np.pi * np.fft.fftfreq(fft_size), dtype=dtype)
    kx = jnp.asarray(2.0 * np.pi * np.fft.rfftfreq(fft_size), dtype=dtype)
    return jnp.meshgrid(kx, ky)


def psf_stamp_to_rfft(
    psf_stamp: Any,
    *,
    fft_size: int,
    includes_pixel: bool = True,
    dtype: Any = jnp.float64,
) -> jax.Array:
    """Convert a 2D (or batched ``(B, py, px)``) PSF stamp to a centered half-plane ``rfft2``.

    Centers the PSF exactly at ``(0, 0)`` in periodic FFT coordinates for both even and
    odd stamp dimensions using the exact ``((px - 1)/2, (py - 1)/2)`` phase ramp.
    Multiplies by the exact pixel response ``sinc(kx / 2pi) * sinc(ky / 2pi)`` when
    ``includes_pixel=False``.
    """
    arr = jnp.asarray(psf_stamp, dtype=dtype)
    if arr.ndim not in (2, 3):
        raise ValueError(f"psf_stamp must be 2D or 3D, got shape {arr.shape}.")
    py, px = int(arr.shape[-2]), int(arr.shape[-1])
    if py > fft_size or px > fft_size:
        raise ValueError(
            f"PSF stamp shape ({py}, {px}) exceeds fft_size={fft_size}; increase fft_size."
        )

    # Normalize each PSF stamp to unit sum
    norm = jnp.sum(arr, axis=(-2, -1), keepdims=True)
    arr = arr / jnp.maximum(norm, jnp.asarray(1e-30, dtype=dtype))

    pad_shape = (*arr.shape[:-2], fft_size, fft_size)
    pad = jnp.zeros(pad_shape, dtype=dtype)
    if arr.ndim == 2:
        pad = pad.at[:py, :px].set(arr)
    else:
        pad = pad.at[:, :py, :px].set(arr)

    kxg, kyg = _rfft_kgrid(fft_size, dtype=dtype)
    pcx = 0.5 * (px - 1)
    pcy = 0.5 * (py - 1)
    phase = jnp.exp(1j * (kxg * pcx + kyg * pcy))
    psf_k = jnp.fft.rfft2(pad, axes=(-2, -1)) * phase

    if not includes_pixel:
        # Exact pixel boxcar response: sinc(kx / 2pi) * sinc(ky / 2pi)
        pix_resp = jnp.sinc(kxg / (2.0 * np.pi)) * jnp.sinc(kyg / (2.0 * np.pi))
        psf_k = psf_k * pix_resp
    return psf_k


def chromatic_psf_lie_modes(
    psf_stamp: Any,
    *,
    dtype: Any = jnp.float64,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute exact zero-sum Lie-derivative modes ``(P0, L_dil, L_g1, L_g2)`` of a PSF stamp.

    For small chromatic size/ellipticity shifts ``(dlnT, dg1, dg2)`` relative to the
    reference star colour, the chromatically shifted PSF stamp is:

        ``P_chrom = P0 + dlnT * L_dil + dg1 * L_g1 + dg2 * L_g2``

    where ``L_dil = -0.5 * (2*P + x*dP/dx + y*dP/dy)``,
    ``L_g1 = -(x*dP/dx - y*dP/dy)``, ``L_g2 = -(y*dP/dx + x*dP/dy)`` (evaluated with exact
    Fourier spatial derivatives so flux conservation ``sum(L_*) == 0`` holds to machine
    precision and signs match ``+dlnT`` broadening and ``+dg1/+dg2`` IAU shear).
    """
    p0 = jnp.asarray(psf_stamp, dtype=dtype)
    p0 = p0 / jnp.maximum(jnp.sum(p0), jnp.asarray(1e-30, dtype=dtype))
    ny, nx = p0.shape
    cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
    x = jnp.arange(nx, dtype=dtype) - cx
    y = jnp.arange(ny, dtype=dtype) - cy
    xx, yy = jnp.meshgrid(x, y)

    # Exact Fourier derivatives on zero-padded 2x grid to prevent boundary wrap
    py, px = 2 * ny, 2 * nx
    pad = jnp.zeros((py, px), dtype=dtype).at[:ny, :nx].set(p0)
    ky = jnp.asarray(2.0 * np.pi * np.fft.fftfreq(py), dtype=dtype)
    kx = jnp.asarray(2.0 * np.pi * np.fft.rfftfreq(px), dtype=dtype)
    kxg, kyg = jnp.meshgrid(kx, ky)
    pk = jnp.fft.rfft2(pad)
    dp_dx = jnp.fft.irfft2(1j * kxg * pk, s=(py, px))[:ny, :nx]
    dp_dy = jnp.fft.irfft2(1j * kyg * pk, s=(py, px))[:ny, :nx]

    # For P(s^-1 x) / s^2 with s = exp(0.5 * dlnT): d/d(dlnT) = -0.5 * (2*P + x*dP/dx + y*dP/dy)
    l_dil = -0.5 * (2.0 * p0 + xx * dp_dx + yy * dp_dy)
    # For shear A(g1, g2) stretching x by (1+g1) and y by (1-g1):
    # P(A^-1 x) = P((1-g1)x - g2 y, -g2 x + (1+g1)y) =>
    # d/dg1 = -(x dP/dx - y dP/dy), d/dg2 = -(y dP/dx + x dP/dy)
    l_g1 = -(xx * dp_dx - yy * dp_dy)
    l_g2 = -(yy * dp_dx + xx * dp_dy)
    # Enforce exact zero sum (removes sub-1e-6 stamp boundary truncation residual)
    l_dil = l_dil - jnp.mean(l_dil)
    l_g1 = l_g1 - jnp.mean(l_g1)
    l_g2 = l_g2 - jnp.mean(l_g2)
    return p0, l_dil, l_g1, l_g2


def apply_chromatic_psf_shift(
    psf_stamp: Any,
    dlnT: Any,
    dg1: Any,
    dg2: Any,
    *,
    dtype: Any = jnp.float64,
) -> jax.Array:
    """Apply per-galaxy chromatic shifts ``(dlnT, dg1, dg2)`` to a base PSF stamp.

    Accepts scalar or 1D batched ``(B,)`` shifts and returns ``(ny, nx)`` or ``(B, ny, nx)``
    unit-sum PSF stamps.
    """
    p0, l_dil, l_g1, l_g2 = chromatic_psf_lie_modes(psf_stamp, dtype=dtype)
    dt = jnp.asarray(dlnT, dtype=dtype)
    e1 = jnp.asarray(dg1, dtype=dtype)
    e2 = jnp.asarray(dg2, dtype=dtype)
    if dt.ndim == 0:
        out = p0 + dt * l_dil + e1 * l_g1 + e2 * l_g2
        return out / jnp.maximum(jnp.sum(out), jnp.asarray(1e-30, dtype=dtype))
    # Batched shifts are combined on the host: as eager device ops, every new batch length
    # would compile a fresh program per primitive.
    p0, l_dil, l_g1, l_g2, dt, e1, e2 = (np.asarray(a) for a in (p0, l_dil, l_g1, l_g2, dt, e1, e2))
    out = (
        p0[None, :, :]
        + dt[:, None, None] * l_dil[None, :, :]
        + e1[:, None, None] * l_g1[None, :, :]
        + e2[:, None, None] * l_g2[None, :, :]
    )
    return jnp.asarray(out / np.maximum(np.sum(out, axis=(-2, -1), keepdims=True), 1e-30), dtype=dtype)


def _profile_k_response(
    profile: str,
    hlr: jax.Array,
    sersic_n: jax.Array,
    g1: jax.Array,
    g2: jax.Array,
    mu: jax.Array,
    kxg_sky: jax.Array,
    kyg_sky: jax.Array,
    dtype: Any,
) -> jax.Array:
    """Evaluate unit-flux galaxy k-space profile ``(B, fft, fft//2+1)``."""
    kind = profile.lower()
    if kind == "point":
        return jnp.ones((hlr.shape[0], kxg_sky.shape[0], kxg_sky.shape[1]), dtype=dtype)

    hlr_eff = hlr * jnp.sqrt(mu)
    inv_det = jax.lax.rsqrt(jnp.maximum(1.0 - g1 * g1 - g2 * g2, jnp.asarray(1e-12, dtype=dtype)))
    a11 = (1.0 + g1) * inv_det
    a12 = g2 * inv_det
    a22 = (1.0 - g1) * inv_det

    qx = hlr_eff[:, None, None] * (a11[:, None, None] * kxg_sky[None, :, :] + a12[:, None, None] * kyg_sky[None, :, :])
    qy = hlr_eff[:, None, None] * (a12[:, None, None] * kxg_sky[None, :, :] + a22[:, None, None] * kyg_sky[None, :, :])
    q2 = qx * qx + qy * qy

    if kind == "gaussian":
        return jnp.exp(-q2 / jnp.asarray(4.0 * np.log(2.0), dtype=dtype))
    if kind == "exponential":
        b1 = jnp.asarray(1.6783469900166605, dtype=dtype)
        return jnp.power(1.0 + q2 / (b1 * b1), jnp.asarray(-1.5, dtype=dtype))
    if kind == "devaucouleurs":
        n_dev = jnp.full_like(hlr, 4.0)
        q = jnp.sqrt(jnp.maximum(q2, jnp.asarray(1e-30, dtype=dtype)))
        return eval_sersic_hankel(n_dev[:, None, None], q, dtype=dtype)
    if kind == "sersic":
        q = jnp.sqrt(jnp.maximum(q2, jnp.asarray(1e-30, dtype=dtype)))
        return eval_sersic_hankel(sersic_n[:, None, None], q, dtype=dtype)
    raise ValueError(
        f"Unsupported fast_jax profile {profile!r}; expected one of "
        "'point', 'gaussian', 'exponential', 'devaucouleurs', 'sersic', 'bdf'."
    )


def render_fft_batched(
    *,
    profile: str,
    flux: Any,
    hlr: Any,
    g1: Any,
    g2: Any,
    dx: Any,
    dy: Any,
    psf_rfft: jax.Array,
    nx: int,
    ny: int,
    scale: float,
    fft_size: int = 128,
    sersic_n: Any | None = None,
    mu: Any | None = None,
    bulge_frac: Any | None = None,
    bulge_hlr: Any | None = None,
    dtype: Any = jnp.float64,
    validate: bool = True,
) -> jax.Array:
    """Render a batch of ``B`` PSF-convolved stamps ``(B, ny, nx)`` in pure JAX.

    Parameters
    ----------
    profile : str
        One of ``"point"``, ``"gaussian"``, ``"exponential"``, ``"devaucouleurs"``,
        ``"sersic"``, or ``"bdf"``.
    flux, hlr, g1, g2, dx, dy : array-like of shape ``(B,)``
        Pre-magnification flux, circularized HLR [arcsec], reduced shear ``(g1, g2)``,
        and sub-pixel offset ``(dx, dy)`` [pixels] relative to ``((nx-1)/2, (ny-1)/2)``.
    psf_rfft : jax.Array
        Centered half-plane PSF FFT of shape ``(fft_size, fft_size//2+1)`` or
        ``(B, fft_size, fft_size//2+1)`` from :func:`psf_stamp_to_rfft`.
    nx, ny : int
        Output stamp dimensions (must satisfy ``nx <= fft_size`` and ``ny <= fft_size``).
    scale : float
        Pixel scale [arcsec/px].
    fft_size : int
        FFT grid size (power of 2, >= ``max(nx, ny)``).
    """
    if nx > fft_size or ny > fft_size:
        raise ValueError(f"Stamp size ({ny}, {nx}) exceeds fft_size={fft_size}.")

    kind = profile.lower()
    flux_j = jnp.asarray(flux, dtype=dtype)
    n_batch = int(flux_j.shape[0])
    hlr_j = jnp.asarray(hlr, dtype=dtype)
    g1_j = jnp.asarray(g1, dtype=dtype)
    g2_j = jnp.asarray(g2, dtype=dtype)
    dx_j = jnp.asarray(dx, dtype=dtype)
    dy_j = jnp.asarray(dy, dtype=dtype)
    mu_j = jnp.ones((n_batch,), dtype=dtype) if mu is None else jnp.asarray(mu, dtype=dtype)
    sn_j = (
        jnp.ones((n_batch,), dtype=dtype)
        if sersic_n is None
        else jnp.asarray(sersic_n, dtype=dtype)
    )

    if validate and not isinstance(flux, jax.core.Tracer):
        check_galaxy_params(
            sersic_n=(None if kind != "sersic" else sersic_n),
            g1=(None if kind == "point" else g1),
            g2=(None if kind == "point" else g2),
            hlr=(None if kind == "point" else hlr),
        )

    kxg, kyg = _rfft_kgrid(fft_size, dtype=dtype)
    inv_scale = jnp.asarray(1.0 / float(scale), dtype=dtype)
    kxg_sky = kxg * inv_scale
    kyg_sky = kyg * inv_scale

    if kind == "bdf":
        bf_j = jnp.zeros((n_batch,), dtype=dtype) if bulge_frac is None else jnp.asarray(bulge_frac, dtype=dtype)
        bhlr_j = hlr_j if bulge_hlr is None else jnp.asarray(bulge_hlr, dtype=dtype)
        k_disc = _profile_k_response("exponential", hlr_j, sn_j, g1_j, g2_j, mu_j, kxg_sky, kyg_sky, dtype)
        k_bulge = _profile_k_response("devaucouleurs", bhlr_j, sn_j, g1_j, g2_j, mu_j, kxg_sky, kyg_sky, dtype)
        s_hat = (1.0 - bf_j)[:, None, None] * k_disc + bf_j[:, None, None] * k_bulge
    else:
        s_hat = _profile_k_response(kind, hlr_j, sn_j, g1_j, g2_j, mu_j, kxg_sky, kyg_sky, dtype)

    # Exact centering phase for both even and odd stamps: center = ((nx-1)/2 + dx, (ny-1)/2 + dy)
    xc = jnp.asarray(0.5 * (nx - 1), dtype=dtype) + dx_j
    yc = jnp.asarray(0.5 * (ny - 1), dtype=dtype) + dy_j
    shift_phase = jnp.exp(-1j * (xc[:, None, None] * kxg[None, :, :] + yc[:, None, None] * kyg[None, :, :]))

    flux_eff = flux_j * mu_j
    psf_k = psf_rfft[None, :, :] if psf_rfft.ndim == 2 else psf_rfft
    total_k = flux_eff[:, None, None] * s_hat * psf_k * shift_phase
    stamps_full = jnp.fft.irfft2(total_k, s=(fft_size, fft_size), axes=(-2, -1))
    return stamps_full[:, :ny, :nx]


def render_bdf_fft_batched(
    *,
    disc_flux: Any,
    bulge_flux: Any,
    disc_hlr: Any,
    bulge_hlr: Any,
    g1: Any,
    g2: Any,
    dx: Any,
    dy: Any,
    psf_rfft: jax.Array,
    nx: int,
    ny: int,
    scale: float,
    fft_size: int = 128,
    mu: Any | None = None,
    dtype: Any = jnp.float64,
) -> jax.Array:
    """Render bulge+disc galaxies with independent per-band bulge and disc fluxes (colour gradients)."""
    df = jnp.asarray(disc_flux, dtype=dtype)
    bf = jnp.asarray(bulge_flux, dtype=dtype)
    tot = df + bf
    safe_tot = jnp.where(jnp.abs(tot) > 1e-30, tot, jnp.asarray(1.0, dtype=dtype))
    bfrac = jnp.where(jnp.abs(tot) > 1e-30, bf / safe_tot, jnp.asarray(0.0, dtype=dtype))
    return render_fft_batched(
        profile="bdf",
        flux=tot,
        hlr=disc_hlr,
        g1=g1,
        g2=g2,
        dx=dx,
        dy=dy,
        psf_rfft=psf_rfft,
        nx=nx,
        ny=ny,
        scale=scale,
        fft_size=fft_size,
        mu=mu,
        bulge_frac=bfrac,
        bulge_hlr=bulge_hlr,
        dtype=dtype,
        validate=False,
    )


def stamp_origin_and_offset(
    x_center: Any,
    y_center: Any,
    nx: int,
    ny: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return exact integer stamp origins ``(ix0, iy0)`` and sub-pixel offsets ``(dx, dy) in [-0.5, 0.5]``.

    Guarantees that placing a stamp rendered with ``(dx, dy)`` at ``[iy0:iy0+ny, ix0:ix0+nx]``
    lands its true centroid at exactly ``(x_center, y_center)`` for both even and odd ``(nx, ny)``.
    """
    xc = jnp.asarray(x_center)
    yc = jnp.asarray(y_center)
    hx = 0.5 * (int(nx) - 1)
    hy = 0.5 * (int(ny) - 1)
    ix0 = jnp.rint(xc - hx).astype(jnp.int32)
    iy0 = jnp.rint(yc - hy).astype(jnp.int32)
    dx = xc - (ix0.astype(xc.dtype) + hx)
    dy = yc - (iy0.astype(yc.dtype) + hy)
    return ix0, iy0, dx, dy


def scatter_add_to_frame(
    stamps: jax.Array,
    x_center: Any,
    y_center: Any,
    frame_shape: tuple[int, int],
    *,
    origins: tuple[jax.Array, jax.Array] | None = None,
) -> jax.Array:
    """Bounds-safe GPU scatter-add of ``(B, ny, nx)`` stamps onto a ``(H, W)`` frame.

    When ``origins=(ix0, iy0)`` is omitted, derives exact integer origins via
    :func:`stamp_origin_and_offset` so even and odd stamps both land at exact
    ``(x_center, y_center)`` without half-pixel bias. Pixels falling outside
    ``[0, H) x [0, W)`` are strictly dropped (never wrapped).
    """
    H, W = int(frame_shape[0]), int(frame_shape[1])
    B, ny, nx = stamps.shape
    if origins is None:
        ix0, iy0, _, _ = stamp_origin_and_offset(x_center, y_center, nx, ny)
    else:
        ix0 = jnp.asarray(origins[0], dtype=jnp.int32)
        iy0 = jnp.asarray(origins[1], dtype=jnp.int32)

    oy = jnp.arange(ny, dtype=jnp.int32)[None, :, None]  # (1, ny, 1)
    ox = jnp.arange(nx, dtype=jnp.int32)[None, None, :]  # (1, 1, nx)
    yy = iy0[:, None, None] + oy  # (B, ny, 1)
    xx = ix0[:, None, None] + ox  # (B, 1, nx)
    yy = jnp.broadcast_to(yy, (B, ny, nx))
    xx = jnp.broadcast_to(xx, (B, ny, nx))

    in_bounds = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
    # Map out-of-bounds indices to H/W (strictly outside valid [0, H-1]/[0, W-1]) so mode="drop" ignores them!
    yy_safe = jnp.where(in_bounds, yy, H)
    xx_safe = jnp.where(in_bounds, xx, W)
    vals_safe = jnp.where(in_bounds, stamps, jnp.zeros_like(stamps))

    frame = jnp.zeros((H, W), dtype=stamps.dtype)
    return frame.at[yy_safe.ravel(), xx_safe.ravel()].add(vals_safe.ravel(), mode="drop")




@dataclass(frozen=True)
class ChromaticPsfModel:
    """UNIONS-calibrated MegaCam `r.MP9602` WFC + Maunakea DCR chromatic PSF response.

    Matches ``PhysicalChromaticParams`` / ``MEGACAM_CALIBRATED_PHYS`` from
    ``shapepipe:feat/jax-psf-chromatic`` (716-exposure UNIONS rc.2 benchmark).
    """

    p_see: float = 0.78
    dT_opt_arcsec2: float = 0.010
    dT_opt_x_arcsec2: float = 0.04149
    dT_opt_y_arcsec2: float = 0.03618
    c_dcr_size: float = 1.13
    c_dcr_ellip: float = 1.13
    M1_opt_arcsec2: float = -0.00632
    M1_opt_x_arcsec2: float = 0.01715
    M1_opt_y_arcsec2: float = 0.00155
    M2_opt_arcsec2: float = -0.00179
    M2_opt_x_arcsec2: float = -0.00735
    M2_opt_y_arcsec2: float = 0.00717
    ref_b_ln: float = 0.0
    ref_v_dcr_45: float = CHROM_V_DCR_REF_ARCSEC2


MEGACAM_CALIBRATED_CHROM = ChromaticPsfModel()


@dataclass(frozen=True)
class BandConditions:
    """Per-band observing conditions on the shared UNIONS TAN tile grid."""

    band: str
    zeropoint: float
    seeing_fwhm: float         # arcsec
    psf_beta: float = 3.5
    psf_g1: float = 0.0
    psf_g2: float = 0.0
    mag5_depth: float = 24.5   # 5-sigma optimal point-source AB depth
    gain_eff: float = 8.0      # effective coadd gain [e-/ADU]
    psf_stamp: np.ndarray | None = None  # optional empirical (P, P) unit-sum pixel PSF
    available: bool = True


@dataclass(frozen=True)
class MultibandTileConditions:
    """Observing conditions for all 6 UNIONS bands (`u, g, r, i, z, z2`) on one tile."""

    tile_id: str
    bands: dict[str, BandConditions]
    pixel_scale: float = 0.1857
    zenith_deg: float = 28.0
    parallactic_rad: float = 0.45
    x_fp_deg: float = 0.15
    y_fp_deg: float = -0.10
    correlated_noise_rho: float = 0.0
    cirrus_rms_r_ujy_arcsec2: float = 0.0
    stray_light_amp_ujy_arcsec2: float = 0.0
    use_chromatic_psf: bool = True
    chrom_model: ChromaticPsfModel = MEGACAM_CALIBRATED_CHROM
    psf_stamp_size: int = 45
    stamp_size: int = 64
    fft_size: int = 128


@dataclass
class MultibandTileImage:
    """Simulated or real-sky-injected 6-band UNIONS tile image cube on the shared TAN grid."""

    tile_id: str
    bands: tuple[str, ...]
    pixel_scale: float
    images: dict[str, np.ndarray]        # band -> (ny, nx) float32 ADU
    weights: dict[str, np.ndarray]       # band -> (ny, nx) float32 inverse variance [1/ADU^2]
    sky_rms: dict[str, float]            # band -> per-pixel sky RMS [ADU]
    psf_stamps: dict[str, np.ndarray]    # band -> (P, P) float64 unit-sum reference PSF
    psf_T_arcsec2: dict[str, float]      # band -> reference PSF trace T [arcsec^2]
    psf_g: dict[str, tuple[float, float]]
    zeropoints: dict[str, float]
    background_mode: BackgroundMode
    arm_name: str = "noshear"
    ra_center: float = 187.0
    dec_center: float = 38.5
    metadata: dict[str, Any] = field(default_factory=dict)


def make_moffat_psf_stamp(
    *,
    fwhm_arcsec: float,
    pixel_scale: float = 0.1857,
    beta: float = 3.5,
    g1: float = 0.0,
    g2: float = 0.0,
    stamp_size: int = 45,
) -> np.ndarray:
    """Render a unit-sum pixel-integrated elliptical Moffat PSF stamp (pure NumPy, 3x3 oversampled)."""
    s = int(stamp_size)
    oversamp = 3
    sub = np.arange(s * oversamp, dtype=np.float64)
    c = 0.5 * (s * oversamp - 1)
    x = (sub - c) * (pixel_scale / oversamp)
    xx, yy = np.meshgrid(x, x)

    # Apply inverse reduced shear A^-1 to sky coords so PSF has ellipticity (g1, g2)
    g2_sq = float(g1) ** 2 + float(g2) ** 2
    if g2_sq >= 1.0:
        raise ValueError(f"PSF |g|^2 must be < 1, got {g2_sq}")
    fac = 1.0 / math.sqrt(1.0 - g2_sq)
    u = fac * ((1.0 - g1) * xx - g2 * yy)
    v = fac * (-g2 * xx + (1.0 + g1) * yy)
    r2 = u * u + v * v

    alpha = float(fwhm_arcsec) / (2.0 * math.sqrt(2.0 ** (1.0 / float(beta)) - 1.0))
    prof = (1.0 + r2 / (alpha * alpha)) ** (-float(beta))
    # Boxcar average over oversamp x oversamp sub-pixels (= exact pixel integration)
    stamp = prof.reshape(s, oversamp, s, oversamp).mean(axis=(1, 3))
    stamp /= float(np.sum(stamp))
    return stamp.astype(np.float64)


def _stamp_second_moments(stamp: np.ndarray, pixel_scale: float) -> tuple[float, float, float]:
    """Return adaptive Gaussian-weighted ``(T [arcsec^2], g1, g2)`` of a unit-sum PSF stamp."""
    ny, nx = stamp.shape
    cx, cy = 0.5 * (nx - 1), 0.5 * (ny - 1)
    x = (np.arange(nx, dtype=np.float64) - cx) * pixel_scale
    y = (np.arange(ny, dtype=np.float64) - cy) * pixel_scale
    xx, yy = np.meshgrid(x, y)
    p = np.asarray(stamp, dtype=np.float64)
    p = p / max(float(np.sum(p)), 1e-30)

    # 8 iterations of circular/elliptical adaptive Gaussian weighting (fast, robust to Moffat wings)
    sig2 = (0.35) ** 2
    mxx = myy = sig2
    mxy = 0.0
    for _ in range(12):
        det = max(mxx * myy - mxy * mxy, 1e-12)
        ixx, iyy, ixy = myy / det, mxx / det, -mxy / det
        w = p * np.exp(-0.5 * (ixx * xx * xx + iyy * yy * yy + 2.0 * ixy * xx * yy))
        ws = max(float(np.sum(w)), 1e-30)
        qxx = float(np.sum(w * xx * xx)) / ws
        qyy = float(np.sum(w * yy * yy)) / ws
        qxy = float(np.sum(w * xx * yy)) / ws
        # Deweight: M_psf^{-1} = Q^{-1} - W^{-1}
        dq = max(qxx * qyy - qxy * qxy, 1e-12)
        nxx = qyy / dq - ixx
        nyy = qxx / dq - iyy
        nxy = -qxy / dq - ixy
        dn = nxx * nyy - nxy * nxy
        if dn <= 1e-12:
            break
        mxx, myy, mxy = nyy / dn, nxx / dn, -nxy / dn
    T = max(mxx + myy, 1e-6)
    det = max(mxx * myy - mxy * mxy, 0.0)
    denom = T + 2.0 * math.sqrt(det)
    return float(T), float((mxx - myy) / denom), float(2.0 * mxy / denom)


def default_unions_band_conditions(
    *,
    tile_id: str = "187.257",
    seeing_r: float = 0.68,
    psf_g1_r: float = 0.015,
    psf_g2_r: float = -0.010,
    depth_shift_mag: float = 0.0,
    zenith_deg: float = 28.0,
    parallactic_rad: float = 0.45,
    correlated_noise_rho: float = 0.0,
    cirrus_rms_r_ujy_arcsec2: float = 0.0,
    stray_light_amp_ujy_arcsec2: float = 0.0,
    use_chromatic_psf: bool = True,
) -> MultibandTileConditions:
    """Build realistic 6-band UNIONS observing conditions anchored to contract v1 zero points."""
    scale_see = float(seeing_r) / 0.68
    specs = {
        "u": (0.85 * scale_see, 23.8 + depth_shift_mag, 0.8 * psf_g1_r, 0.8 * psf_g2_r, 6.0),
        "g": (0.72 * scale_see, 25.1 + depth_shift_mag, 0.6 * psf_g1_r, -0.5 * psf_g2_r, 12.0),
        "r": (float(seeing_r), 24.7 + depth_shift_mag, float(psf_g1_r), float(psf_g2_r), 10.0),
        "i": (0.95 * scale_see, 23.5 + depth_shift_mag, -0.4 * psf_g1_r, 0.7 * psf_g2_r, 8.0),
        "z": (0.65 * scale_see, 24.3 + depth_shift_mag, 0.5 * psf_g1_r, 0.5 * psf_g2_r, 12.0),
        "z2": (0.90 * scale_see, 22.8 + depth_shift_mag, -0.5 * psf_g1_r, -0.4 * psf_g2_r, 8.0),
    }
    bands = {
        b: BandConditions(
            band=b,
            zeropoint=UNIONS_ZEROPOINTS[b],
            seeing_fwhm=fwhm,
            psf_beta=3.5,
            psf_g1=g1,
            psf_g2=g2,
            mag5_depth=m5,
            gain_eff=gain,
        )
        for b, (fwhm, m5, g1, g2, gain) in specs.items()
    }
    return MultibandTileConditions(
        tile_id=tile_id,
        bands=bands,
        zenith_deg=zenith_deg,
        parallactic_rad=parallactic_rad,
        correlated_noise_rho=correlated_noise_rho,
        cirrus_rms_r_ujy_arcsec2=cirrus_rms_r_ujy_arcsec2,
        stray_light_amp_ujy_arcsec2=stray_light_amp_ujy_arcsec2,
        use_chromatic_psf=use_chromatic_psf,
    )


def compute_chromatic_psf_shifts(
    b_ln: np.ndarray,
    v_dcr: np.ndarray,
    *,
    T_psf_arcsec2: float,
    zenith_deg: float = 28.0,
    parallactic_rad: float = 0.45,
    x_fp_deg: float = 0.0,
    y_fp_deg: float = 0.0,
    model: ChromaticPsfModel = MEGACAM_CALIBRATED_CHROM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-object chromatic PSF shifts ``(dlnT, dg1, dg2)`` matching `rung2_nonaffine`."""
    db = np.asarray(b_ln, dtype=np.float64) - model.ref_b_ln
    dv = np.asarray(v_dcr, dtype=np.float64) - model.ref_v_dcr_45
    t2z = math.tan(math.radians(float(zenith_deg))) ** 2
    u1 = -math.cos(2.0 * float(parallactic_rad))
    u2 = -math.sin(2.0 * float(parallactic_rad))
    T_p = max(float(T_psf_arcsec2), 0.02)

    dT_opt = model.dT_opt_arcsec2 + model.dT_opt_x_arcsec2 * x_fp_deg + model.dT_opt_y_arcsec2 * y_fp_deg
    M1_opt = model.M1_opt_arcsec2 + model.M1_opt_x_arcsec2 * x_fp_deg + model.M1_opt_y_arcsec2 * y_fp_deg
    M2_opt = model.M2_opt_arcsec2 + model.M2_opt_x_arcsec2 * x_fp_deg + model.M2_opt_y_arcsec2 * y_fp_deg

    dlnT = model.p_see * db + (dT_opt * db + model.c_dcr_size * dv * t2z) / T_p
    dg1 = (0.5 * model.c_dcr_ellip * dv * t2z * u1 + M1_opt * db) / T_p
    dg2 = (0.5 * model.c_dcr_ellip * dv * t2z * u2 + M2_opt * db) / T_p
    return dlnT, dg1, dg2


def _correlated_kernel(rho: float) -> np.ndarray:
    """Separable 3-tap ``[a, 1-2a, a]`` outer-product kernel with unit sum of squares (variance-preserving)."""
    # Lag-1 autocorrelation is ~2a(1-2a)/((1-2a)^2 + 2a^2); rho ~ 0.15 -> a ~ 0.075
    a = min(max(0.5 * float(rho), 0.0), 0.22)
    k1 = np.array([a, 1.0 - 2.0 * a, a], dtype=np.float64)
    k2 = np.outer(k1, k1)
    return k2 / math.sqrt(float(np.sum(k2 * k2)))


@jax.jit
def _convolve3_same(white: jax.Array, k2: jax.Array) -> jax.Array:
    """Zero-padded ``"same"`` 2D convolution of ``white`` with a 3x3 kernel (matches ``fftconvolve``)."""
    ny, nx = white.shape
    p = jnp.pad(white, 1)
    out = jnp.zeros_like(white)
    for i in range(3):
        for j in range(3):
            out = out + k2[i, j] * p[2 - i : 2 - i + ny, 2 - j : 2 - j + nx]
    return out


def _make_correlated_sky_noise(
    ny: int,
    nx: int,
    sigma_pix: float,
    rho: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate unit-variance Lanczos-3-like correlated MegaCam coadd sky noise scaled by `sigma_pix`."""
    white = rng.standard_normal((ny, nx)).astype(np.float64)
    if rho <= 0.0:
        return (white * sigma_pix).astype(np.float32)
    corr = fftconvolve(white, _correlated_kernel(rho), mode="same")
    return (corr * sigma_pix).astype(np.float32)


@lru_cache(maxsize=8)
def crn_normal_plane(seed: int, ny: int, nx: int) -> jax.Array:
    """Device-resident unit-normal plane drawn from ``np.random.default_rng(seed)``.

    Every shear arm of a tile draws its CRN noise from the same seeds, so the plane is
    drawn once on the host and reused from this cache for the remaining arms.
    """
    return jnp.asarray(np.random.default_rng(seed).standard_normal((ny, nx)), dtype=jnp.float64)


@lru_cache(maxsize=8)
def crn_sky_noise(seed: int, ny: int, nx: int, sigma_pix: float, rho: float) -> jax.Array:
    """Device-resident ``float32`` correlated sky noise; same draws as ``_make_correlated_sky_noise``."""
    white = crn_normal_plane.__wrapped__(seed, ny, nx)
    if rho > 0.0:
        white = _convolve3_same(white, jnp.asarray(_correlated_kernel(rho), dtype=white.dtype))
    return (white * sigma_pix).astype(jnp.float32)


def _make_cirrus_field(
    ny: int,
    nx: int,
    rms_adu: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a smooth k^-2.8 Galactic cirrus background field with zero mean and given RMS."""
    if rms_adu <= 0.0:
        return np.zeros((ny, nx), dtype=np.float32)
    white = rng.standard_normal((ny, nx))
    ky = np.fft.fftfreq(ny)
    kx = np.fft.rfftfreq(nx)
    k2 = kx[None, :] ** 2 + ky[:, None] ** 2
    pk = np.where(k2 > 0.0, np.power(np.maximum(k2, 1e-12), -1.4), 0.0)
    # Suppress tiny pixel scales so cirrus is genuinely diffuse (> 10 px)
    pk *= np.exp(-k2 * (12.0 ** 2))
    field = np.fft.irfft2(np.fft.rfft2(white) * pk, s=(ny, nx))
    field -= np.mean(field)
    std = float(np.std(field))
    if std > 0.0:
        field *= rms_adu / std
    return field.astype(np.float32)


@lru_cache(maxsize=2)
def _cirrus_unit_plane(seed: int, ny: int, nx: int) -> jax.Array:
    """Device-resident unit-RMS cirrus field for one tile, shared by all bands and shear arms."""
    return jnp.asarray(_make_cirrus_field(ny, nx, 1.0, np.random.default_rng(seed)))


def _stray_light_plane(ny: int, nx: int, sl_adu_px: float, band: str, rng: np.random.Generator) -> jax.Array:
    """Flat/ramp stray-light pedestal plus Pan-STARRS-like `i`-band scattered-light blobs [ADU/px]."""
    yy_n = jnp.linspace(-1.0, 1.0, ny, dtype=jnp.float32)[:, None]
    xx_n = jnp.linspace(-1.0, 1.0, nx, dtype=jnp.float32)[None, :]
    theta_sl = float(rng.uniform(0.0, 2.0 * math.pi))
    field = (0.5 + 0.5 * (math.cos(theta_sl) * xx_n + math.sin(theta_sl) * yy_n)) * sl_adu_px
    if band == "i":
        for _ in range(3):
            cx_s = float(rng.uniform(0.15, 0.85)) * nx
            cy_s = float(rng.uniform(0.15, 0.85)) * ny
            sx_s = float(rng.uniform(70.0, 180.0))
            sy_s = float(rng.uniform(20.0, 60.0))
            dy_g = (jnp.arange(ny, dtype=jnp.float32) - cy_s)[:, None] / sy_s
            dx_g = (jnp.arange(nx, dtype=jnp.float32) - cx_s)[None, :] / sx_s
            field = field + (2.5 * sl_adu_px) * jnp.exp(-0.5 * (dx_g * dx_g + dy_g * dy_g))
    return field.astype(jnp.float32)


@jax.jit
def _add_crn_noise(sig: jax.Array, z_shot: jax.Array, sky: jax.Array, gain: float | jax.Array) -> jax.Array:
    """Add CRN Poisson shot noise (Gaussian limit, in electrons) and sky noise to a signal frame."""
    s = sig.astype(z_shot.dtype)
    lam_e = jnp.maximum(s, 0.0) * gain
    shot = jnp.where(lam_e > 0.0, z_shot * jnp.sqrt(lam_e) / gain, 0.0)
    return (s + shot + sky.astype(z_shot.dtype)).astype(jnp.float32)


@jax.jit
def _inject_with_shot_noise(
    syn: jax.Array, z_shot: jax.Array, real_sci: Any, valid: Any, gain: float | jax.Array
) -> jax.Array:
    """``RENDER_POISSON_THEN_ADD_BACKGROUND``: shot-noise the synthetic buffer, add real sky, zero masked pixels."""
    s = syn.astype(z_shot.dtype)
    lam_e = jnp.maximum(s, 0.0) * gain
    shot = jnp.where(lam_e > 0.0, z_shot * jnp.sqrt(lam_e) / gain, 0.0)
    return jnp.where(valid, real_sci.astype(z_shot.dtype) + s + shot, 0.0).astype(jnp.float32)


def _compose_reduced_shear(e1: np.ndarray, e2: np.ndarray, g1: np.ndarray, g2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Seitz & Schneider (1997) nonlinear reduced shear composition ``(e + g) / (1 + g* e)``."""
    e_c = e1.astype(np.float64) + 1j * e2.astype(np.float64)
    g_c = g1.astype(np.float64) + 1j * g2.astype(np.float64)
    tot = (e_c + g_c) / (1.0 + np.conj(g_c) * e_c)
    return tot.real, tot.imag


@partial(jax.jit, static_argnames=("kind", "stamp_size", "fft_size", "scale"), donate_argnums=(0,))
def _add_rendered_chunk(
    frame: jax.Array,
    x: jax.Array,
    y: jax.Array,
    flux: jax.Array,
    bulge_flux: jax.Array,
    hlr: jax.Array,
    bulge_hlr: jax.Array,
    sersic_n: jax.Array,
    g1: jax.Array,
    g2: jax.Array,
    mu: jax.Array,
    chrom: jax.Array | None,
    psf_k_base: jax.Array,
    lie_k: jax.Array | None,
    *,
    kind: str,
    stamp_size: int,
    fft_size: int,
    scale: float,
) -> jax.Array:
    """Render one chunk of same-kind objects and scatter-add it onto ``frame`` in a single XLA program."""
    dtype = frame.dtype
    ix0, iy0, dx, dy = stamp_origin_and_offset(x, y, stamp_size, stamp_size)
    if chrom is None:
        psf_k = psf_k_base
    else:
        psf_k = (
            psf_k_base[None, :, :]
            + chrom[:, 0, None, None] * lie_k[0][None, :, :]
            + chrom[:, 1, None, None] * lie_k[1][None, :, :]
            + chrom[:, 2, None, None] * lie_k[2][None, :, :]
        )
    common = {
        "dx": dx,
        "dy": dy,
        "psf_rfft": psf_k,
        "nx": stamp_size,
        "ny": stamp_size,
        "scale": scale,
        "fft_size": fft_size,
        "dtype": dtype,
    }
    if kind == "point":
        ones = jnp.ones_like(flux)
        st = render_fft_batched(profile="point", flux=flux, hlr=ones, g1=0.0 * ones, g2=0.0 * ones, mu=ones, validate=False, **common)
    elif kind == "bdf":
        st = render_bdf_fft_batched(
            disc_flux=flux, bulge_flux=bulge_flux, disc_hlr=hlr, bulge_hlr=bulge_hlr, g1=g1, g2=g2, mu=mu, **common
        )
    else:
        st = render_fft_batched(
            profile="sersic", flux=flux, hlr=hlr, sersic_n=sersic_n, g1=g1, g2=g2, mu=mu, validate=False, **common
        )
    return frame + scatter_add_to_frame(st, x, y, frame.shape, origins=(ix0, iy0))


def _render_band_noiseless_jax(
    cat: MultibandTruthCatalog,
    band: str,
    psf_stamp: np.ndarray,
    *,
    zeropoint: float | None = None,
    chromatic_shifts: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    stamp_size: int = 64,
    fft_size: int = 128,
    chunk_size: int = 2048,
    dtype: Any = jnp.float32,
) -> jax.Array:
    """GPU-batched rendering of all stars, Sérsic, and BDF galaxies onto one device-resident `(ny, nx)` band frame.

    Objects are rendered in fixed power-of-two chunks (zero-flux padding, at least 256) so
    every tile and arm reuses the same few compiled programs.
    """
    t = cat.truth
    frame = jnp.zeros((cat.ny, cat.nx), dtype=dtype)
    if len(cat) == 0:
        return frame

    ib = UNIONS_BANDS.index(band)
    flux_adu = nmgy_to_adu(t[f"flux_{band}"], band, zeropoint=zeropoint)
    bulge_adu = nmgy_to_adu(cat.bulge_flux_nmgy[:, ib], band, zeropoint=zeropoint)
    disc_adu = nmgy_to_adu(cat.disc_flux_nmgy[:, ib], band, zeropoint=zeropoint)

    obj_type = t["object_type"]
    morph_type = t["morph_type"]
    g1_tot, g2_tot = _compose_reduced_shear(t["e1_int"], t["e2_int"], t["gamma1"], t["gamma2"])
    # Clip safely below 0.99 for numerical stability under extreme intrinsic + cosmic shear
    g_mag = np.hypot(g1_tot, g2_tot)
    g_clip = np.where(g_mag > 0.95, 0.95 / np.maximum(g_mag, 1e-12), 1.0)
    g1_tot = g1_tot * g_clip
    g2_tot = g2_tot * g_clip
    mu = t.magnification().astype(np.float64)

    psf_k_base = psf_stamp_to_rfft(psf_stamp, fft_size=fft_size, includes_pixel=True, dtype=dtype)
    if chromatic_shifts is not None:
        # Exact zero-sum Lie-derivative mode FFTs (not re-normalized)
        _, l_dil, l_g1, l_g2 = chromatic_psf_lie_modes(psf_stamp, dtype=jnp.float64)
        py, px = l_dil.shape
        kxg, kyg = _rfft_kgrid(fft_size, dtype=jnp.float64)
        phase = jnp.exp(1j * (kxg * (0.5 * (px - 1)) + kyg * (0.5 * (py - 1))))
        cdtype = jnp.complex64 if dtype == jnp.float32 else jnp.complex128
        lie_k = jnp.stack(
            [(jnp.fft.rfft2(jnp.zeros((fft_size, fft_size)).at[:py, :px].set(lm)) * phase).astype(cdtype) for lm in (l_dil, l_g1, l_g2)]
        )
        chrom_all = np.stack(chromatic_shifts, axis=1)
    else:
        lie_k = None
        chrom_all = None

    valid_flux = np.isfinite(flux_adu) & (flux_adu > 0.0)
    is_star = valid_flux & ((obj_type == int(ObjectType.STAR)) | (morph_type == int(MorphType.POINT)))
    is_bdf = valid_flux & (~is_star) & (morph_type == int(MorphType.BDF))
    is_ser = valid_flux & (~is_star) & (~is_bdf)

    cols = {
        "x": cat.x_px, "y": cat.y_px, "hlr": t["hlr"], "bulge_hlr": t["bulge_hlr"],
        "sersic_n": np.clip(t["sersic_n"], 0.3, 6.2), "g1": g1_tot, "g2": g2_tot, "mu": mu,
    }
    pad_vals = {"x": 0.0, "y": 0.0, "flux": 0.0, "bulge_flux": 0.0, "hlr": 1.0, "bulge_hlr": 1.0,
                "sersic_n": 1.0, "g1": 0.0, "g2": 0.0, "mu": 1.0}
    for kind, mask in (("point", is_star), ("bdf", is_bdf), ("sersic", is_ser)):
        idx = np.flatnonzero(mask)
        flux_k = disc_adu if kind == "bdf" else flux_adu
        for start in range(0, idx.size, chunk_size):
            sl = idx[start : start + chunk_size]
            n_bucket = min(chunk_size, max(256, 1 << (sl.size - 1).bit_length()))

            def _col(name, arr, *, _sl=sl, _nb=n_bucket):
                out = np.full(_nb, pad_vals[name], dtype=np.float32)
                out[: _sl.size] = arr[_sl]
                return jnp.asarray(out, dtype=dtype)

            chrom = None
            if chrom_all is not None:
                c = np.zeros((n_bucket, 3), dtype=np.float32)
                c[: sl.size] = chrom_all[sl]
                chrom = jnp.asarray(c, dtype=dtype)
            frame = _add_rendered_chunk(
                frame,
                _col("x", cols["x"]), _col("y", cols["y"]), _col("flux", flux_k), _col("bulge_flux", bulge_adu),
                _col("hlr", cols["hlr"]), _col("bulge_hlr", cols["bulge_hlr"]), _col("sersic_n", cols["sersic_n"]),
                _col("g1", cols["g1"]), _col("g2", cols["g2"]), _col("mu", cols["mu"]),
                chrom, psf_k_base, lie_k,
                kind=kind, stamp_size=stamp_size, fft_size=fft_size, scale=float(cat.pixel_scale),
            )
    return frame


def render_multiband_tile(
    cat: MultibandTruthCatalog,
    cond: MultibandTileConditions,
    *,
    arm_name: str = "noshear",
    add_noise: bool = True,
    seed_override: int | None = None,
    dtype: Any = jnp.float32,
) -> MultibandTileImage:
    """Render a full synthetic 6-band UNIONS tile (`u, g, r, i, z, z2`) on GPU with CRN noise.

    Signal, cirrus, stray light and noise are composed on the device; only the final
    `float32` images cross to the host. The CRN noise planes depend only on the tile's
    seeds, so all shear arms of a tile share one cached draw.
    """
    seed_manifest = dict(cat.truth.metadata.seed_manifest or {})
    shot_seed = int(seed_override if seed_override is not None else seed_manifest.get("shot_noise", 1001))
    bg_seed = int(seed_override if seed_override is not None else seed_manifest.get("background", 2002))
    ny, nx = cat.ny, cat.nx

    images: dict[str, np.ndarray] = {}
    weights: dict[str, np.ndarray] = {}
    sky_rms_map: dict[str, float] = {}
    psf_stamps: dict[str, np.ndarray] = {}
    psf_T_map: dict[str, float] = {}
    psf_g_map: dict[str, tuple[float, float]] = {}
    zps: dict[str, float] = {}

    # Shared cirrus geometry across all 6 bands (scaled by extinction ratio A_b/A_r & optical albedo)
    cirrus_unit = _cirrus_unit_plane(bg_seed + 777, ny, nx) if cond.cirrus_rms_r_ujy_arcsec2 > 0.0 else None

    for ib, band in enumerate(UNIONS_BANDS):
        bc = cond.bands[band]
        zps[band] = float(bc.zeropoint)
        if bc.psf_stamp is not None:
            psf_s = np.asarray(bc.psf_stamp, dtype=np.float64)
            psf_s = psf_s / float(np.sum(psf_s))
        else:
            psf_s = make_moffat_psf_stamp(
                fwhm_arcsec=bc.seeing_fwhm,
                pixel_scale=cond.pixel_scale,
                beta=bc.psf_beta,
                g1=bc.psf_g1,
                g2=bc.psf_g2,
                stamp_size=cond.psf_stamp_size,
            )
        psf_stamps[band] = psf_s
        T_p, pg1, pg2 = _stamp_second_moments(psf_s, cond.pixel_scale)
        psf_T_map[band] = T_p
        psf_g_map[band] = (pg1, pg2)

        # Exact per-pixel sky RMS from 5-sigma optimal point-source depth
        f5_adu = 10.0 ** (-0.4 * (bc.mag5_depth - bc.zeropoint))
        sigma_pix = float((f5_adu / 5.0) * math.sqrt(float(np.sum(psf_s * psf_s))))
        sky_rms_map[band] = sigma_pix

        chrom_shifts = None
        if band == "r" and cond.use_chromatic_psf:
            chrom_shifts = compute_chromatic_psf_shifts(
                cat.b_ln_true,
                cat.v_dcr_true,
                T_psf_arcsec2=T_p,
                zenith_deg=cond.zenith_deg,
                parallactic_rad=cond.parallactic_rad,
                x_fp_deg=cond.x_fp_deg,
                y_fp_deg=cond.y_fp_deg,
                model=cond.chrom_model,
            )

        sig = _render_band_noiseless_jax(
            cat,
            band,
            psf_s,
            zeropoint=bc.zeropoint,
            chromatic_shifts=chrom_shifts,
            stamp_size=cond.stamp_size,
            fft_size=cond.fft_size,
            dtype=dtype,
        )
        flux_scale = (cond.pixel_scale ** 2) * (10.0 ** (0.4 * (bc.zeropoint - 23.9)))  # uJy/arcsec^2 -> ADU/px
        if cirrus_unit is not None:
            # Optical cirrus scales smoothly with band wavelength (redder cirrus scattering)
            band_cirrus_scale = (UNIONS_EXTINCTION_RATIOS["r"] / UNIONS_EXTINCTION_RATIOS[band]) ** 0.5
            sig = sig + (cirrus_unit * (cond.cirrus_rms_r_ujy_arcsec2 * flux_scale * band_cirrus_scale)).astype(jnp.float32)
        if cond.stray_light_amp_ujy_arcsec2 > 0.0:
            band_sl_mult = 2.4 if band == "i" else (1.3 if band == "z2" else 0.7)
            sl_adu_px = cond.stray_light_amp_ujy_arcsec2 * band_sl_mult * flux_scale
            sig = sig + _stray_light_plane(ny, nx, sl_adu_px, band, np.random.default_rng(bg_seed + 911 + 37 * ib))

        if add_noise:
            # CRN per-pixel source Poisson shot noise and sky noise, locked across shear arms
            z_shot = crn_normal_plane(shot_seed + 101 * (ib + 1), ny, nx)
            sky = crn_sky_noise(bg_seed + 211 * (ib + 1), ny, nx, sigma_pix, float(cond.correlated_noise_rho))
            sig = _add_crn_noise(sig, z_shot, sky, float(bc.gain_eff))

        images[band] = np.asarray(sig, dtype=np.float32)
        weights[band] = np.full((ny, nx), 1.0 / max(sigma_pix * sigma_pix, 1e-20), dtype=np.float32)

    return MultibandTileImage(
        tile_id=cond.tile_id,
        bands=UNIONS_BANDS,
        pixel_scale=cond.pixel_scale,
        images=images,
        weights=weights,
        sky_rms=sky_rms_map,
        psf_stamps=psf_stamps,
        psf_T_arcsec2=psf_T_map,
        psf_g=psf_g_map,
        zeropoints=zps,
        background_mode=BackgroundMode.SYNTHETIC,
        arm_name=arm_name,
        ra_center=cat.ra_center,
        dec_center=cat.dec_center,
        metadata={
            "use_chromatic_psf": cond.use_chromatic_psf,
            "correlated_noise_rho": cond.correlated_noise_rho,
            "cirrus_rms_r_ujy_arcsec2": cond.cirrus_rms_r_ujy_arcsec2,
            "stray_light_amp_ujy_arcsec2": cond.stray_light_amp_ujy_arcsec2,
        },
    )


# ---------------------------------------------------------------------------
# Real-sky 6-band UNIONS tile loader, matched empirical PSF extractor & Balrog
# ---------------------------------------------------------------------------


def _read_fits_cutout(path: Path, y0: int, y1: int, x0: int, x1: int, hdu: int = 0) -> np.ndarray:
    """Read a `(y0:y1, x0:x1)` cutout cleanly via `fitsio` (handles `.weight.fits.fz` float tiles)."""
    import fitsio

    with fitsio.FITS(str(path), "r") as f:
        if hdu < len(f) and f[hdu].has_data():
            return np.asarray(f[hdu][y0:y1, x0:x1], dtype=np.float32)
        # Compressed `.fz` images store image data in HDU 1
        for k in range(len(f)):
            if f[k].has_data():
                return np.asarray(f[k][y0:y1, x0:x1], dtype=np.float32)
    raise ValueError(f"No image data found in {path}")


def _robust_sky_bg_and_rms(img: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    """Estimate background median and robust MAD sky RMS on valid pixels."""
    vals = img[valid]
    if vals.size < 100:
        return 0.0, 1.0
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sigma = max(1.4826 * mad, 1e-6)
    # 1-iteration 3-sigma clip to reject sources
    core = vals[np.abs(vals - med) < 3.0 * sigma]
    if core.size > 100:
        med = float(np.median(core))
        sigma = max(1.4826 * float(np.median(np.abs(core - med))), 1e-6)
    return med, sigma


def extract_empirical_band_psfs(
    images: dict[str, np.ndarray],
    weights: dict[str, np.ndarray],
    sky_rms: dict[str, float],
    *,
    stamp_size: int = 45,
    aperture_radius_px: float = 12.0,
    pixel_scale: float = 0.1857,
) -> dict[str, np.ndarray]:
    """Extract matched empirical PSFs for all 6 bands stacked from bright stars at `r` positions.

    Follows interface-contract v1: stars are selected on the `r`-band stellar locus (bright,
    isolated, compact) and stacked at their `r`-band centroids across all 6 bands, normalized
    in a 12-pixel aperture so inter-band astrometric offsets and aperture losses cancel in colours.
    """
    r_img = images["r"].astype(np.float64)
    r_sig = float(sky_rms["r"])
    ny, nx = r_img.shape
    half = stamp_size // 2

    # Find isolated bright peaks in r band (S/N > 40, unsaturated, away from border)
    loc_max = r_img == maximum_filter(r_img, size=15, mode="constant", cval=-np.inf)
    cand = loc_max & (r_img > 40.0 * r_sig) & (r_img < 25000.0)
    cand[: half + 8, :] = False
    cand[-(half + 8) :, :] = False
    cand[:, : half + 8] = False
    cand[:, -(half + 8) :] = False
    yy, xx = np.nonzero(cand)

    # Measure compact FWHM / second moment of each candidate to isolate the stellar locus
    star_coords: list[tuple[float, float]] = []
    sizes: list[float] = []
    yy_s, xx_s = np.mgrid[-8:9, -8:9]
    r2_s = xx_s * xx_s + yy_s * yy_s
    for y0, x0 in zip(yy, xx):
        cut = r_img[y0 - 8 : y0 + 9, x0 - 8 : x0 + 9]
        if not np.all(np.isfinite(cut)) or float(np.max(cut)) <= 0.0:
            continue
        w = np.maximum(cut, 0.0) * np.exp(-0.5 * r2_s / (3.0 ** 2))
        ws = float(np.sum(w))
        if ws <= 0.0:
            continue
        dx = float(np.sum(w * xx_s) / ws)
        dy = float(np.sum(w * yy_s) / ws)
        if abs(dx) > 1.5 or abs(dy) > 1.5:
            continue
        m2 = float(np.sum(w * ((xx_s - dx) ** 2 + (yy_s - dy) ** 2)) / ws)
        star_coords.append((x0 + dx, y0 + dy))
        sizes.append(m2)

    # Keep objects tight around the lower 35th-percentile compact stellar locus
    if len(sizes) >= 8:
        s_arr = np.asarray(sizes)
        locus = float(np.percentile(s_arr, 30))
        mad = max(float(np.median(np.abs(s_arr - locus))), 0.15 * locus)
        keep_stars = [c for c, sv in zip(star_coords, sizes) if abs(sv - locus) < 2.2 * mad]
    else:
        keep_stars = star_coords

    # Aperture normalization mask (radius 12 px per contract)
    oy, ox = np.mgrid[-half : half + 1, -half : half + 1]
    ap_mask = (ox * ox + oy * oy) <= (aperture_radius_px ** 2)

    psfs: dict[str, np.ndarray] = {}
    for band in UNIONS_BANDS:
        if band not in images:
            continue
        im = images[band].astype(np.float64)
        stamps = []
        for cx_r, cy_r in keep_stars[:80]:
            ix, iy = round(float(cx_r)), round(float(cy_r))
            if iy - half < 0 or iy + half + 1 > ny or ix - half < 0 or ix + half + 1 > nx:
                continue
            sub = im[iy - half : iy + half + 1, ix - half : ix + half + 1].copy()
            if not np.all(np.isfinite(sub)):
                continue
            # Local outer-annulus sky subtraction
            ann = (ox * ox + oy * oy) >= ((half - 4) ** 2)
            sub -= float(np.median(sub[ann]))
            ap_flux = float(np.sum(sub[ap_mask]))
            if ap_flux <= 15.0 * float(sky_rms[band]):
                continue
            # Sub-pixel shift to exact stamp center using Fourier shift
            sx = cx_r - ix
            sy = cy_r - iy
            ky = 2.0 * np.pi * np.fft.fftfreq(stamp_size)
            kx = 2.0 * np.pi * np.fft.rfftfreq(stamp_size)
            kxg, kyg = np.meshgrid(kx, ky)
            shifted = np.fft.irfft2(
                np.fft.rfft2(sub) * np.exp(1j * (kxg * sx + kyg * sy)),
                s=(stamp_size, stamp_size),
            )
            shifted /= max(float(np.sum(shifted[ap_mask])), 1e-12)
            stamps.append(shifted)

        if len(stamps) >= 3:
            med_psf = np.median(np.stack(stamps, axis=0), axis=0)
            # Soft radial taper beyond 18 px to eliminate sky noise in stamp corners
            r_px = np.hypot(ox, oy)
            taper = 1.0 / (1.0 + np.exp((r_px - 18.0) / 2.0))
            med_psf = np.maximum(med_psf * taper, 0.0)
            med_psf /= max(float(np.sum(med_psf)), 1e-12)
            psfs[band] = med_psf.astype(np.float64)
        else:
            psfs[band] = make_moffat_psf_stamp(
                fwhm_arcsec=0.75, pixel_scale=pixel_scale, stamp_size=stamp_size
            )
    return psfs


def load_real_unions_6band_patch(
    tile_dir: str | Path,
    tile_id: str = "187.257",
    *,
    x0: int = 3000,
    y0: int = 3000,
    size: int = 2048,
    psf_stamp_size: int = 45,
) -> MultibandTileImage:
    """Load a `(size, size)` 6-band cutout from a staged real UNIONS tile and extract matched PSFs."""
    d = Path(tile_dir)
    rrr, ddd = tile_id.split(".")
    rrr_nz, ddd_nz = str(int(rrr)), str(int(ddd))

    # Interface-contract v1 file mapping
    file_spec: dict[str, tuple[Path, Path | None, int, int | None]] = {
        "u": (d / f"CFIS.{tile_id}.u.fits", d / f"CFIS.{tile_id}.u.weight.fits.fz", 0, 1),
        "g": (d / f"calexp-CFIS_{rrr_nz}_{ddd_nz}.fits", d / f"calexp-CFIS_{rrr_nz}_{ddd_nz}.fits", 1, 3),
        "r": (d / f"CFIS.{tile_id}.r.fits", d / f"CFIS.{tile_id}.r.weight.fits.fz", 0, 1),
        "i": (d / f"PSS.DR4gold.{tile_id}.i.fits", d / f"PSS.DR4gold.{tile_id}.i.weight.fits", 0, 0),
        "z": (d / f"WISHES.{tile_id}.z.fits", None, 0, None),
        "z2": (d / f"PSS.DR4gold.{tile_id}.z.fits", d / f"PSS.DR4gold.{tile_id}.z.weight.fits", 0, 0),
    }

    y1, x1 = y0 + size, x0 + size
    images: dict[str, np.ndarray] = {}
    weights: dict[str, np.ndarray] = {}
    sky_rms: dict[str, float] = {}
    zps: dict[str, float] = {}

    for band in UNIONS_BANDS:
        img_path, wht_path, img_hdu, wht_hdu = file_spec[band]
        if not img_path.exists():
            continue
        raw = _read_fits_cutout(img_path, y0, y1, x0, x1, hdu=img_hdu)
        valid = np.isfinite(raw) & (raw != 0.0)
        bg_med, sig_mad = _robust_sky_bg_and_rms(raw, valid)
        sci = np.where(valid, raw - bg_med, 0.0).astype(np.float32)

        if wht_path is not None and wht_path.exists() and wht_hdu is not None:
            w_raw = _read_fits_cutout(wht_path, y0, y1, x0, x1, hdu=wht_hdu)
            if band == "g":
                # HSC calexp HDU 3 is VARIANCE, not inverse variance!
                w_ok = valid & np.isfinite(w_raw) & (w_raw > 0.0)
                wht = np.where(w_ok, 1.0 / np.where(w_ok, w_raw, 1.0), 0.0).astype(np.float32)
            else:
                w_ok = valid & np.isfinite(w_raw) & (w_raw > 0.0)
                wht = np.where(w_ok, w_raw, 0.0).astype(np.float32)
            # Rescale weight plane to match measured correlated sky noise RMS (utp/tile.py rule)
            pos = wht > 0.0
            if np.any(pos):
                med_w = float(np.median(wht[pos]))
                target_w = 1.0 / (sig_mad * sig_mad)
                wht = (wht * (target_w / max(med_w, 1e-30))).astype(np.float32)
        else:
            wht = np.where(valid, 1.0 / (sig_mad * sig_mad), 0.0).astype(np.float32)

        images[band] = sci
        weights[band] = wht
        sky_rms[band] = sig_mad
        zps[band] = UNIONS_ZEROPOINTS[band]

    psfs = extract_empirical_band_psfs(
        images, weights, sky_rms, stamp_size=psf_stamp_size, pixel_scale=0.1857
    )
    psf_T = {}
    psf_g = {}
    for b, st in psfs.items():
        T_b, g1_b, g2_b = _stamp_second_moments(st, 0.1857)
        psf_T[b] = T_b
        psf_g[b] = (g1_b, g2_b)

    return MultibandTileImage(
        tile_id=tile_id,
        bands=tuple(b for b in UNIONS_BANDS if b in images),
        pixel_scale=0.1857,
        images=images,
        weights=weights,
        sky_rms=sky_rms,
        psf_stamps=psfs,
        psf_T_arcsec2=psf_T,
        psf_g=psf_g,
        zeropoints=zps,
        background_mode=BackgroundMode.REAL,
        arm_name="real_baseline",
        metadata={"x0": x0, "y0": y0, "size": size, "tile_dir": str(d)},
    )


def inject_real_sky_balrog_6band(
    cat: MultibandTruthCatalog,
    real_bg: MultibandTileImage,
    *,
    arm_name: str = "noshear",
    use_chromatic_psf: bool = True,
    psf_mismatch_dT_over_T: float = 0.0,
    zenith_deg: float = 28.0,
    parallactic_rad: float = 0.45,
    gain_eff: float = 10.0,
    stamp_size: int = 64,
    fft_size: int = 128,
    dtype: Any = jnp.float32,
) -> MultibandTileImage:
    """Real-sky 6-band matched-PSF Balrog injection (`RENDER_POISSON_THEN_ADD_BACKGROUND`).

    Injects synthetic 6-band sources using the real tile's own empirical PSFs (guaranteeing
    matched-PSF `dT/T ~ 0` when ``psf_mismatch_dT_over_T=0``, or simulating an analytical-PSF
    mismatch when nonzero), adds CRN Poisson shot noise to the synthetic signal buffer, and
    adds the real-sky pixels last.
    """
    seed_manifest = dict(cat.truth.metadata.seed_manifest or {})
    shot_seed = int(seed_manifest.get("shot_noise", 1001))

    out_images: dict[str, np.ndarray] = {}
    for ib, band in enumerate(real_bg.bands):
        psf_s = real_bg.psf_stamps[band]
        if abs(float(psf_mismatch_dT_over_T)) > 1e-6:
            psf_s = np.asarray(
                apply_chromatic_psf_shift(psf_s, dlnT=float(psf_mismatch_dT_over_T), dg1=0.0, dg2=0.0, dtype=jnp.float64),
                dtype=np.float64,
            )
            psf_s = np.maximum(psf_s, 0.0)
            psf_s /= float(np.sum(psf_s))
        chrom_shifts = None
        if band == "r" and use_chromatic_psf:
            chrom_shifts = compute_chromatic_psf_shifts(
                cat.b_ln_true,
                cat.v_dcr_true,
                T_psf_arcsec2=real_bg.psf_T_arcsec2[band],
                zenith_deg=zenith_deg,
                parallactic_rad=parallactic_rad,
            )

        syn = _render_band_noiseless_jax(
            cat,
            band,
            psf_s,
            zeropoint=real_bg.zeropoints[band],
            chromatic_shifts=chrom_shifts,
            stamp_size=stamp_size,
            fft_size=fft_size,
            dtype=dtype,
        )
        # Strict NoiseOrder.RENDER_POISSON_THEN_ADD_BACKGROUND: Poisson shot noise on syn, then + real_bg;
        # injected flux is zeroed wherever the real weight is zero (masked/chip-gap)
        z_shot = crn_normal_plane(shot_seed + 101 * (ib + 1), *syn.shape)
        out_images[band] = np.asarray(
            _inject_with_shot_noise(syn, z_shot, real_bg.images[band], real_bg.weights[band] > 0.0, float(gain_eff))
        )

    return MultibandTileImage(
        tile_id=real_bg.tile_id,
        bands=real_bg.bands,
        pixel_scale=real_bg.pixel_scale,
        images=out_images,
        weights=real_bg.weights,
        sky_rms=real_bg.sky_rms,
        psf_stamps=real_bg.psf_stamps,
        psf_T_arcsec2=real_bg.psf_T_arcsec2,
        psf_g=real_bg.psf_g,
        zeropoints=real_bg.zeropoints,
        background_mode=BackgroundMode.REAL,
        arm_name=arm_name,
        ra_center=real_bg.ra_center,
        dec_center=real_bg.dec_center,
        metadata={**real_bg.metadata, "matched_psf_balrog": True, "use_chromatic_psf": use_chromatic_psf},
    )


@dataclass(frozen=True)
class MultibandFitsExport:
    """On-disk FITS science, weight, and PSF stamps exported from a `MultibandTileImage`.

    Each entry in ``coadds`` is a `CoaddSet` ready to pass directly into real ShapePipe
    (SExtractor + `ngmix_jax` + Tractor + `frostz`) or `narcissus.measure.sextractor`.
    """

    tile_id: str
    arm_name: str
    outdir: Path
    coadds: dict[str, CoaddSet]
    psf_paths: dict[str, Path]


def _tan_wcs_header(
    shape: tuple[int, int],
    *,
    pixel_scale: float,
    ra0: float,
    dec0: float,
    zeropoint: float,
    tile_id: str,
    band: str,
    arm_name: str,
    sky_rms: float,
) -> Any:
    """Build a standard TAN WCS FITS header matching UNIONS/ShapePipe conventions."""
    from astropy.io import fits

    ny, nx = int(shape[0]), int(shape[1])
    hdr = fits.Header()
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CUNIT1"] = "deg"
    hdr["CUNIT2"] = "deg"
    hdr["CRPIX1"] = 0.5 * (nx + 1)
    hdr["CRPIX2"] = 0.5 * (ny + 1)
    hdr["CRVAL1"] = float(ra0)
    hdr["CRVAL2"] = float(dec0)
    cd = float(pixel_scale) / 3600.0
    hdr["CD1_1"] = -cd
    hdr["CD1_2"] = 0.0
    hdr["CD2_1"] = 0.0
    hdr["CD2_2"] = cd
    hdr["EQUINOX"] = 2000.0
    hdr["RADESYS"] = "ICRS"
    hdr["PHOTZP"] = float(zeropoint)
    hdr["MAGZP"] = float(zeropoint)
    hdr["TILE_ID"] = str(tile_id)
    hdr["BAND"] = str(band)
    hdr["ARM"] = str(arm_name)
    hdr["SKY_RMS"] = float(sky_rms)
    return hdr


def export_multiband_tile_fits(
    tile: MultibandTileImage,
    outdir: str | Path,
    *,
    bands: Sequence[str] | None = None,
    ra0: float | None = None,
    dec0: float | None = None,
) -> MultibandFitsExport:
    """Write a `MultibandTileImage` to TAN-WCS FITS science, weight, and PSF files for ShapePipe.

    Uses ``tile.ra_center`` and ``tile.dec_center`` as the TAN tangent point when ``ra0``/``dec0``
    are omitted. Returns a `MultibandFitsExport` containing one `CoaddSet` and one unit-sum PSF
    FITS path per exported band.
    """
    from astropy.io import fits

    out_path = Path(outdir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    export_bands = tuple(tile.bands if bands is None else bands)
    safe_tile = tile.tile_id.replace("/", "_")
    safe_arm = tile.arm_name.replace("/", "_")
    ra_tan = tile.ra_center if ra0 is None else float(ra0)
    dec_tan = tile.dec_center if dec0 is None else float(dec0)

    coadds: dict[str, CoaddSet] = {}
    psf_paths: dict[str, Path] = {}
    for band in export_bands:
        if band not in tile.images:
            raise KeyError(f"Band {band!r} is not present in MultibandTileImage (available: {tile.bands}).")
        sci = np.ascontiguousarray(tile.images[band], dtype=np.float32)
        wht = np.ascontiguousarray(tile.weights[band], dtype=np.float32)
        psf = np.ascontiguousarray(tile.psf_stamps[band], dtype=np.float64)

        hdr = _tan_wcs_header(
            sci.shape,
            pixel_scale=tile.pixel_scale,
            ra0=ra_tan,
            dec0=dec_tan,
            zeropoint=tile.zeropoints[band],
            tile_id=tile.tile_id,
            band=band,
            arm_name=tile.arm_name,
            sky_rms=tile.sky_rms[band],
        )
        prefix = f"{safe_tile}_{safe_arm}_{band}"
        sci_path = out_path / f"{prefix}_sci.fits"
        wht_path = out_path / f"{prefix}_wht.fits"
        psf_path = out_path / f"{prefix}_psf.fits"

        fits.PrimaryHDU(sci, header=hdr).writeto(sci_path, overwrite=True)
        fits.PrimaryHDU(wht, header=hdr).writeto(wht_path, overwrite=True)

        psf_hdr = fits.Header()
        psf_hdr["PIXSCALE"] = float(tile.pixel_scale)
        psf_hdr["TILE_ID"] = str(tile.tile_id)
        psf_hdr["BAND"] = str(band)
        psf_hdr["PSF_T"] = float(tile.psf_T_arcsec2[band])
        psf_hdr["PSF_G1"] = float(tile.psf_g[band][0])
        psf_hdr["PSF_G2"] = float(tile.psf_g[band][1])
        fits.PrimaryHDU(psf, header=psf_hdr).writeto(psf_path, overwrite=True)

        coadds[band] = CoaddSet(
            tile_id=tile.tile_id,
            band=band,
            science_path=sci_path,
            weight_path=wht_path,
            backend="multiband_jax",
            exposure_ids=(),
            workdir=out_path,
            metadata={
                "arm_name": tile.arm_name,
                "background_mode": str(tile.background_mode),
                "psf_path": str(psf_path),
                "zeropoint": float(tile.zeropoints[band]),
                "sky_rms": float(tile.sky_rms[band]),
            },
        )
        psf_paths[band] = psf_path

    return MultibandFitsExport(
        tile_id=tile.tile_id,
        arm_name=tile.arm_name,
        outdir=out_path,
        coadds=coadds,
        psf_paths=psf_paths,
    )
