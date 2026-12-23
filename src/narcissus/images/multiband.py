"""PSFs of UNIONS' six bands (`u, g, r, i, z, z2`): how they change with an object's color, and empirical ones from stars.

- `compute_chromatic_psf_shifts` gives the change of size and shape of MegaCam's r-band PSF with the slope of
  an object's spectrum, from the optics and from atmospheric refraction; `apply_chromatic_psf_shift` applies it to a stamp.
- `extract_empirical_band_psfs` stacks the same stars in every band of a tile.

`multiband_sampling` draws the galaxies and stars with their colors, and `chip` draws them, one band at a time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import maximum_filter

from narcissus.images.multiband_sampling import CHROM_V_DCR_REF_ARCSEC2, UNIONS_BANDS

__all__ = [
    "MEGACAM_CALIBRATED_CHROM",
    "ChromaticPsfModel",
    "apply_chromatic_psf_shift",
    "chromatic_psf_lie_modes",
    "compute_chromatic_psf_shifts",
    "extract_empirical_band_psfs",
    "make_moffat_psf_stamp",
]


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


def extract_empirical_band_psfs(
    images: dict[str, np.ndarray],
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
