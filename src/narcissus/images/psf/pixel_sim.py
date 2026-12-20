"""Pixel-level MegaCam PSF star and galaxy stamp simulator (`psf_true` in 2D pixels).

Upgrades :func:`narcissus.images.psf.physical.simulate_star_moments` from unweighted
second moments to full noisy 2D postage stamps (`0.187"/px`, realistic sub-pixel phase,
full 40-CCD MegaCam geometry) injecting every physical effect calibrated on UNIONS
`v2.1.0-rc.2` stars:

1. Focal-plane optical aberrations via exact annular-pupil Fourier optics with Noll
   Zernikes $Z_4$–$Z_{13}$ (defocus, astigmatism, coma, trefoil, spherical, secondary
   astigmatism), per-CCD height and tilt jumps, chip non-flatness, and two-timescale
   temporal instrument drift.
2. Anisotropic wind-blown atmospheric PSF with realistic Moffat/von Kármán radial wings,
   spatially varying radial kurtosis ($M^{(4)}_0$) and core-vs-wing spin-2 fourth moments
   ($M^{(4)}_{2,1}, M^{(4)}_{2,2}$), plus calibrated per-exposure Matérn-3/2 spatial
   structure continuous across CCD edges and independent per-CCD Legendre departures.
3. Flux-linear brighter-fatter broadening directly in 2D pixels (acting on bright stars,
   negligible on faint galaxies).
4. Unflagged unresolved Gaia binaries rendered as shifted two-component 2D superpositions.
5. Chromatic PSF integrated over the CFHT MegaCam $r$ bandpass with star vs galaxy SEDs,
   wavelength-dependent seeing $\\lambda^{\\alpha(u,v)}$, and exact differential chromatic
   refraction (DCR) toward zenith.
6. Realistic star S/N and flux distribution, sky + Poisson pixel noise (`gain = 1.67 e-/ADU`),
   masked bad pixels/columns/cosmic rays, and local sky-background offset and gradient
   residuals.
7. Multi-epoch noisy sheared galaxy stamp simulation with exact ground-truth PSF at galaxy
   positions, sub-pixel phases, and galaxy colours.

Ellipticity follows the reduced-shear convention ``g = (g1, g2)`` everywhere, matching
UNIONS HSM ``HSM_G1/G2`` and ``M_k / T = g / (1 + |g|^2)``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import gamma as gamma_fn
from scipy.special import kv as bessel_kv

from .chromatic import load_bandpass, sed_photon_weights
from .focal_plane import FocalPlaneLayout
from .physical import (
    DEFAULT_CHIP_FLATNESS_AMP_ARCSEC2,
    DEFAULT_JITTER_SIGMA_ANISO_ARCSEC,
    DEFAULT_JITTER_SIGMA_ISO_ARCSEC,
    AtmosphereConfig,
    ChromaticConfig,
    DriftConfig,
    FreshSpatialConfig,
    JitterKernel,
    OpticsConfig,
    SiteConfig,
    StarContaminationConfig,
    ccd_pathologies_from_latents,
    chip_flatness_delta_t,
    chip_flatness_from_latents,
    chromatic_size_factor,
    instrument_drift_from_latents,
    jitter_from_latents,
    megacam_layout,
    sed_beta_from_gi,
    unweighted_moments,
    zenith_direction_sky,
)

__all__ = [
    "HigherMoments",
    "PixelExposure",
    "PixelPsfSimConfig",
    "WingAndFourthMomentConfig",
    "is_megacam_top_ccd",
    "measure_higher_moments",
    "measure_higher_moments_batch",
    "megacam_40_layout",
    "noll_zernikes_extended",
    "pupil_optical_otf",
    "simulate_galaxy_stamps",
    "simulate_pixel_exposure",
    "simulate_pixel_survey",
]

# Real CFHT MegaCam geometry matching ShapePipe psfex_reg.py.
MEGACAM_CCD_NX: int = 2048
MEGACAM_CCD_NY: int = 4612
MEGACAM_PIXEL_SCALE: float = 0.187
MEGACAM_X_GAP_PX: float = 70.0
MEGACAM_Y_GAP_PX: float = 425.0
MEGACAM_GAIN_E_PER_ADU: float = 1.67


def is_megacam_top_ccd(ccd: int) -> bool:
    """Return True for MegaCam top-half CCDs rotated 180 deg relative to bottom half."""
    c = int(ccd)
    return (c < 18) or (c in (36, 37))


def megacam_40_layout(
    *,
    pixel_scale_arcsec: float = MEGACAM_PIXEL_SCALE,
    rotate_top_half: bool = False,
) -> tuple[FocalPlaneLayout, dict[int, tuple[float, float]]]:
    """Build the full 40-CCD CFHT MegaCam layout (36 main 9x4 + 4 ear CCDs 36–39).

    Coordinates match ShapePipe's ``psfex_reg.ccd_center_fp`` pixel-for-pixel, centred
    on the focal plane in arcminutes. Set ``rotate_top_half=True`` to include the
    180-degree pixel-frame flip of CCDs 0–17 and 36–37.
    """
    nx, ny = MEGACAM_CCD_NX, MEGACAM_CCD_NY
    dx_step = MEGACAM_X_GAP_PX + nx
    dy_step = MEGACAM_Y_GAP_PX + ny
    xc = 0.5 * nx
    yc = 0.5 * ny
    arcmin_per_px = float(pixel_scale_arcsec) / 60.0

    # Raw corner origins (xs, ys) in focal-plane pixels from ShapePipe psfex_reg.py.
    centers_px = np.zeros((40, 2), dtype=np.float64)
    for c in range(40):
        if c < 9:
            xs, ys = (c - 4) * dx_step, dy_step
        elif c < 18:
            xs, ys = (c - 13) * dx_step, 0.0
        elif c < 27:
            xs, ys = (c - 22) * dx_step, -dy_step
        elif c < 36:
            xs, ys = (c - 31) * dx_step, -2.0 * dy_step
        elif c == 36:
            xs, ys = -5.0 * dx_step, 0.0
        elif c == 37:
            xs, ys = 5.0 * dx_step, 0.0
        elif c == 38:
            xs, ys = -5.0 * dx_step, -dy_step
        else:
            xs, ys = 5.0 * dx_step, -dy_step
        centers_px[c, 0] = xs + xc
        centers_px[c, 1] = ys + yc

    # Recenter focal plane to (0, 0).
    fp_mean = centers_px[:36].mean(axis=0)
    centers_px -= fp_mean[None, :]

    scale_1k = 1000.0 * arcmin_per_px
    coef = np.zeros((40, 2, 3), dtype=np.float64)
    for c in range(40):
        cu = centers_px[c, 0] * arcmin_per_px
        cv = centers_px[c, 1] * arcmin_per_px
        sgn = -1.0 if (rotate_top_half and is_megacam_top_ccd(c)) else 1.0
        u0 = cu - sgn * xc * arcmin_per_px
        v0 = cv - sgn * yc * arcmin_per_px
        coef[c, 0] = [u0, sgn * scale_1k, 0.0]
        coef[c, 1] = [v0, 0.0, sgn * scale_1k]

    layout = FocalPlaneLayout(coef=coef, ccd_shape_px=(nx, ny))
    c_am = layout.ccd_centers_arcmin
    centers_arcsec = {c: (float(c_am[c, 0] * 60.0), float(c_am[c, 1] * 60.0)) for c in range(40)}
    return layout, centers_arcsec


@dataclass(frozen=True)
class HigherMoments:
    """2nd, 3rd, and 4th moments of a 2D PSF postage stamp (HSC Y3 / Zhang+23 conventions).

    Attributes
    ----------
    g1, g2 : float
        HSM adaptive reduced-shear ellipticity components.
    T : float
        HSM adaptive size ``2 * (sigma_px * pixel_scale)^2`` [arcsec^2].
    cx, cy : float
        HSM adaptive centroid in 0-based pixel coordinates relative to stamp centre.
    flux : float
        HSM adaptive flux estimate.
    status : int
        GalSim HSM status code (`0` means converged).
    rho4 : float
        Standardized radial fourth moment ``<(u^2 + v^2)^2>_WI / (<u^2 + v^2>_WI)^2``
        (`2.0` identically for any elliptical Gaussian; `> 2.0` for Moffat/Kolmogorov wings).
    M4_0 : float
        Excess radial kurtosis ``rho4 - 2.0`` (`0.0` for a Gaussian).
    M4_21, M4_22 : float
        Standardized spin-2 fourth moments ``<(u^2 - v^2)(u^2 + v^2)>_WI / <r^2>^2`` and
        ``<2 u v (u^2 + v^2)>_WI / <r^2>^2`` (Zhang et al. 2023; `0` for any pure Gaussian
        or uniformly sheared single-component Moffat, nonzero for core-vs-wing twist).
    e4_1, e4_2 : float
        Spin-2 fourth moments normalized by ``rho4``.
    M3_31, M3_32 : float
        Standardized spin-3 trefoil third moments ``<u^3 - 3 u v^2>_WI`` and ``<3 u^2 v - v^3>_WI``.
    M3_11, M3_12 : float
        Standardized spin-1 coma third moments ``<u(u^2 + v^2)>_WI`` and ``<v(u^2 + v^2)>_WI``.
    radial_profile : np.ndarray
        Azimuthally averaged unit-sum radial profile in 1-pixel annuli ``r = 0..15`` px.
    """

    g1: float
    g2: float
    T: float
    cx: float
    cy: float
    flux: float
    status: int
    rho4: float
    M4_0: float
    M4_21: float
    M4_22: float
    e4_1: float
    e4_2: float
    M3_31: float
    M3_32: float
    M3_11: float
    M3_12: float
    radial_profile: np.ndarray


def _symmetric_inv_sqrt_2x2(mxx: float, myy: float, mxy: float) -> tuple[float, float, float]:
    """Symmetric matrix inverse square root ``M^{-1/2}`` for a 2x2 SPD matrix."""
    tr = mxx + myy
    det = max(mxx * myy - mxy * mxy, 1e-24)
    s = float(np.sqrt(det))
    t = float(np.sqrt(max(tr + 2.0 * s, 1e-24)))
    # M^{1/2} = (M + s I) / t; invert analytically using det(M^{1/2}) = s.
    inv_det = 1.0 / (s * t)
    a = (myy + s) * inv_det
    d = (mxx + s) * inv_det
    b = -mxy * inv_det
    return a, b, d


def measure_higher_moments(
    stamp: np.ndarray,
    pixel_scale: float = MEGACAM_PIXEL_SCALE,
    *,
    badpix: np.ndarray | None = None,
    max_radius_px: int = 16,
) -> HigherMoments:
    """Measure HSM adaptive 2nd moments plus standardized 3rd/4th moments and radial profile."""
    import galsim

    arr = np.ascontiguousarray(stamp, dtype=np.float64)
    ny, nx = arr.shape
    bp = None if badpix is None else galsim.Image(np.asarray(badpix, dtype=np.int32), scale=1.0)
    im = galsim.Image(arr, scale=1.0)
    hsm = galsim.hsm.FindAdaptiveMom(im, badpix=bp, strict=False)
    nan_prof = np.full(int(max_radius_px), np.nan, dtype=np.float64)
    if hsm.moments_status != 0 or not np.isfinite(hsm.moments_sigma) or hsm.moments_sigma <= 0.0:
        return HigherMoments(
            g1=float("nan"),
            g2=float("nan"),
            T=float("nan"),
            cx=float("nan"),
            cy=float("nan"),
            flux=float("nan"),
            status=int(hsm.moments_status),
            rho4=float("nan"),
            M4_0=float("nan"),
            M4_21=float("nan"),
            M4_22=float("nan"),
            e4_1=float("nan"),
            e4_2=float("nan"),
            M3_31=float("nan"),
            M3_32=float("nan"),
            M3_11=float("nan"),
            M3_12=float("nan"),
            radial_profile=nan_prof,
        )

    g1 = float(hsm.observed_shape.g1)
    g2 = float(hsm.observed_shape.g2)
    e1 = float(hsm.observed_shape.e1)
    e2 = float(hsm.observed_shape.e2)
    sigma_px = float(hsm.moments_sigma)
    # GalSim Image uses 1-based pixel indices; convert centroid to 0-based stamp coordinates.
    cx0 = float(hsm.moments_centroid.x) - 1.0
    cy0 = float(hsm.moments_centroid.y) - 1.0
    cx_rel = cx0 - 0.5 * (nx - 1)
    cy_rel = cy0 - 0.5 * (ny - 1)
    t_arcsec2 = 2.0 * (sigma_px * float(pixel_scale)) ** 2

    e2_norm = min(e1 * e1 + e2 * e2, 1.0 - 1e-8)
    fac = (sigma_px * sigma_px) / float(np.sqrt(1.0 - e2_norm))
    mxx = fac * (1.0 + e1)
    myy = fac * (1.0 - e1)
    mxy = fac * e2
    a, b, d = _symmetric_inv_sqrt_2x2(mxx, myy, mxy)

    yy, xx = np.mgrid[:ny, :nx]
    dx = xx.astype(np.float64) - cx0
    dy = yy.astype(np.float64) - cy0
    u = a * dx + b * dy
    v = b * dx + d * dy
    r2 = u * u + v * v
    w_gauss = np.exp(-0.5 * r2)
    if badpix is not None:
        w_gauss = np.where(np.asarray(badpix, dtype=bool), 0.0, w_gauss)
    wi = w_gauss * arr
    norm = float(np.sum(wi))
    if abs(norm) <= 1e-30:
        return HigherMoments(
            g1=g1,
            g2=g2,
            T=t_arcsec2,
            cx=cx_rel,
            cy=cy_rel,
            flux=float(hsm.moments_amp),
            status=1,
            rho4=float("nan"),
            M4_0=float("nan"),
            M4_21=float("nan"),
            M4_22=float("nan"),
            e4_1=float("nan"),
            e4_2=float("nan"),
            M3_31=float("nan"),
            M3_32=float("nan"),
            M3_11=float("nan"),
            M3_12=float("nan"),
            radial_profile=nan_prof,
        )

    w_norm = wi / norm
    m_r2 = float(np.sum(w_norm * r2))
    r2_scale2 = max(m_r2 * m_r2, 1e-24)
    r2_scale15 = max(abs(m_r2) ** 1.5, 1e-24)
    rho4 = float(np.sum(w_norm * r2 * r2)) / r2_scale2
    m4_0 = rho4 - 2.0
    m4_21 = float(np.sum(w_norm * (u * u - v * v) * r2)) / r2_scale2
    m4_22 = float(np.sum(w_norm * (2.0 * u * v) * r2)) / r2_scale2
    e4_1 = m4_21 / max(abs(rho4), 1e-12)
    e4_2 = m4_22 / max(abs(rho4), 1e-12)
    m3_31 = float(np.sum(w_norm * (u * u * u - 3.0 * u * v * v))) / r2_scale15
    m3_32 = float(np.sum(w_norm * (3.0 * u * u * v - v * v * v))) / r2_scale15
    m3_11 = float(np.sum(w_norm * u * r2)) / r2_scale15
    m3_12 = float(np.sum(w_norm * v * r2)) / r2_scale15

    # Azimuthally averaged normalized radial profile in 1-px annuli.
    r_px = np.hypot(dx, dy)
    valid = np.ones_like(arr, dtype=bool) if badpix is None else ~np.asarray(badpix, dtype=bool)
    f_tot = float(np.sum(arr[valid]))
    arr_n = arr / f_tot if abs(f_tot) > 1e-30 else arr
    prof = np.full(int(max_radius_px), np.nan, dtype=np.float64)
    r_bin = np.floor(r_px).astype(np.int64)
    for rb in range(int(max_radius_px)):
        sel = valid & (r_bin == rb)
        if np.any(sel):
            prof[rb] = float(np.mean(arr_n[sel]))

    return HigherMoments(
        g1=g1,
        g2=g2,
        T=t_arcsec2,
        cx=cx_rel,
        cy=cy_rel,
        flux=float(hsm.moments_amp),
        status=0,
        rho4=rho4,
        M4_0=m4_0,
        M4_21=m4_21,
        M4_22=m4_22,
        e4_1=e4_1,
        e4_2=e4_2,
        M3_31=m3_31,
        M3_32=m3_32,
        M3_11=m3_11,
        M3_12=m3_12,
        radial_profile=prof,
    )


def measure_higher_moments_batch(
    stamps: np.ndarray,
    pixel_scale: float = MEGACAM_PIXEL_SCALE,
    *,
    badpix: np.ndarray | None = None,
    max_radius_px: int = 16,
) -> dict[str, np.ndarray]:
    """Batch wrapper over :func:`measure_higher_moments` returning vectorized arrays."""
    st = np.asarray(stamps, dtype=np.float64)
    n = st.shape[0]
    keys = (
        "g1",
        "g2",
        "T",
        "cx",
        "cy",
        "flux",
        "rho4",
        "M4_0",
        "M4_21",
        "M4_22",
        "e4_1",
        "e4_2",
        "M3_31",
        "M3_32",
        "M3_11",
        "M3_12",
    )
    out: dict[str, np.ndarray] = {k: np.full(n, np.nan, dtype=np.float64) for k in keys}
    out["status"] = np.full(n, -1, dtype=np.int64)
    out["radial_profile"] = np.full((n, int(max_radius_px)), np.nan, dtype=np.float64)
    for i in range(n):
        bp_i = None if badpix is None else badpix[i]
        hm = measure_higher_moments(st[i], pixel_scale=pixel_scale, badpix=bp_i, max_radius_px=max_radius_px)
        for k in keys:
            out[k][i] = getattr(hm, k)
        out["status"][i] = hm.status
        out["radial_profile"][i] = hm.radial_profile
    return out


# ---------------------------------------------------------------------------
# Extended Noll Zernikes (Z4..Z13) and exact annular-pupil Fourier optics OTF
# ---------------------------------------------------------------------------


def noll_zernikes_extended(
    u_arcsec: np.ndarray,
    v_arcsec: np.ndarray,
    ccd_id: np.ndarray,
    *,
    optics: OpticsConfig,
    trefoil_field: float = 0.045,
    spherical_const: float = 0.06,
    spherical_field: float = 0.04,
    sec_astig_field: float = 0.035,
    include_optics: bool = True,
    include_ccd: bool = True,
) -> np.ndarray:
    """Vectorized Noll Zernike coefficients ``z[:, 0..13]`` [waves] across stars.

    Extends ``physical.noll_zernikes`` ($Z_4$–$Z_8$) with trefoil ($Z_9, Z_{10}$),
    spherical aberration ($Z_{11}$, controlling optical radial wings/kurtosis), and
    secondary astigmatism ($Z_{12}, Z_{13}$, generating optical spin-2 4th moments).
    """
    u = np.asarray(u_arcsec, dtype=np.float64)
    v = np.asarray(v_arcsec, dtype=np.float64)
    cc = np.asarray(ccd_id, dtype=np.int64)
    n = len(u)
    z = np.zeros((n, 14), dtype=np.float64)
    if include_optics:
        rf = float(optics.field_radius_arcsec)
        x = u / rf
        y = v / rf
        r2 = x * x + y * y
        piston, tx, ty = optics.night_state
        z[:, 4] += piston + tx * x + ty * y + float(optics.defocus_curv) * r2
        a5, a6 = optics.astig_const
        af, ar = float(optics.astig_field), float(optics.astig_rot)
        z[:, 5] += float(a5) + af * 2.0 * x * y + ar * (x * x - y * y)
        z[:, 6] += float(a6) + af * (x * x - y * y) - ar * 2.0 * x * y
        z[:, 7] += float(optics.coma_field) * y
        z[:, 8] += float(optics.coma_field) * x
        # Higher-order aberrations across the focal plane:
        # Z9, Z10 (trefoil, m=3): cubic field dependence + small constant term.
        z[:, 9] += float(trefoil_field) * (3.0 * x * x * y - y * y * y + 0.25 * y)
        z[:, 10] += float(trefoil_field) * (x * x * x - 3.0 * x * y * y + 0.25 * x)
        # Z11 (primary spherical, m=0): constant + quadratic field curvature.
        z[:, 11] += float(spherical_const) + float(spherical_field) * r2
        # Z12, Z13 (secondary astigmatism, m=2): radial-weighted quadratic astigmatism.
        z[:, 12] += float(sec_astig_field) * (x * x - y * y) * (0.5 + r2)
        z[:, 13] += float(sec_astig_field) * (2.0 * x * y) * (0.5 + r2)

    if include_ccd:
        hu, hv = float(optics.ccd_half_size_arcsec[0]), float(optics.ccd_half_size_arcsec[1])
        for cid in np.unique(cc):
            c_int = int(cid)
            m = cc == c_int
            dz = float(optics.ccd_defocus.get(c_int, 0.0)) + float(optics.ccd_height.get(c_int, 0.0))
            if c_int in optics.ccd_tilt:
                tu, tv = optics.ccd_tilt[c_int]
                uc, vc = optics.ccd_centers_arcsec.get(c_int, (0.0, 0.0))
                dz_arr = (
                    dz
                    + float(tu) * (u[m] - float(uc)) / hu
                    + float(tv) * (v[m] - float(vc)) / hv
                )
                z[m, 4] += dz_arr
            elif dz != 0.0:
                z[m, 4] += dz
    return z


def _noll_basis_on_pupil(
    n_pupil: int = 64,
    *,
    obscuration: float = 0.38,
    n_struts: int = 4,
    strut_frac: float = 0.05 / 3.58,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute annular+strut aperture mask and Noll Zernike modes ``Z_4..Z_13`` on a pupil grid.

    Returns ``(aperture_mask, zernike_stack)`` where ``zernike_stack`` has shape ``(14, n_pupil, n_pupil)``.
    The aperture spans radius ``R = 0.25 * n_pupil`` (2x zero-padding for exact non-aliased OTF).
    """
    n = int(n_pupil)
    rad_px = 0.25 * n
    # Center pupil at (n/2, n/2) with exact 2x zero-padding for alias-free autocorrelation OTF.
    coords = (np.arange(n, dtype=np.float64) - 0.5 * n) / rad_px
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    rho = np.hypot(xx, yy)
    theta = np.arctan2(yy, xx)

    mask = (rho <= 1.0) & (rho >= float(obscuration))
    if int(n_struts) > 0 and strut_frac > 0.0:
        half_w = float(strut_frac)  # in units of pupil radius (diameter = 2)
        for s in range(int(n_struts)):
            ang = s * np.pi / int(n_struts)
            perp = np.abs(-np.sin(ang) * xx + np.cos(ang) * yy)
            mask &= perp >= half_w

    r2 = rho * rho
    r3 = r2 * rho
    r4 = r2 * r2
    zb = np.zeros((14, n, n), dtype=np.float64)
    # Standard Noll (1976) orthonormal Zernike polynomials on unit disk.
    zb[4] = np.sqrt(3.0) * (2.0 * r2 - 1.0)
    zb[5] = np.sqrt(6.0) * r2 * np.sin(2.0 * theta)
    zb[6] = np.sqrt(6.0) * r2 * np.cos(2.0 * theta)
    zb[7] = np.sqrt(8.0) * (3.0 * r3 - 2.0 * rho) * np.sin(theta)
    zb[8] = np.sqrt(8.0) * (3.0 * r3 - 2.0 * rho) * np.cos(theta)
    zb[9] = np.sqrt(8.0) * r3 * np.sin(3.0 * theta)
    zb[10] = np.sqrt(8.0) * r3 * np.cos(3.0 * theta)
    zb[11] = np.sqrt(5.0) * (6.0 * r4 - 6.0 * r2 + 1.0)
    zb[12] = np.sqrt(10.0) * (4.0 * r4 - 3.0 * r2) * np.cos(2.0 * theta)
    zb[13] = np.sqrt(10.0) * (4.0 * r4 - 3.0 * r2) * np.sin(2.0 * theta)
    return mask.astype(np.float64), zb


_PUPIL_CACHE: dict[tuple[int, float, int, float], tuple[np.ndarray, np.ndarray]] = {}


def pupil_optical_otf(
    zernikes: np.ndarray,
    kx_inv_arcsec: np.ndarray,
    ky_inv_arcsec: np.ndarray,
    *,
    site: SiteConfig = SiteConfig(),
    lam_nm: float | None = None,
    n_pupil: int = 128,
) -> np.ndarray:
    """Evaluate exact optical OTF ``(N, nk_y, nk_x)`` at angular frequencies ``(kx, ky)`` [rad/arcsec].

    Computes the exact autocorrelation of the complex annular+strut pupil function
    ``A(r) exp(2 pi i sum_j z_j Z_j(r))`` on an ``(n_pupil, n_pupil)`` padded grid and
    interpolates the smooth OTF onto the requested frequency grid.
    """
    z = np.atleast_2d(np.asarray(zernikes, dtype=np.float64))
    n_obj = z.shape[0]
    lam = float(site.lam0_nm if lam_nm is None else lam_nm)
    key = (int(n_pupil), round(float(site.obscuration), 5), int(site.n_struts), round(float(site.strut_width_m / site.diam_m), 6))
    if key not in _PUPIL_CACHE:
        _PUPIL_CACHE[key] = _noll_basis_on_pupil(
            int(n_pupil),
            obscuration=float(site.obscuration),
            n_struts=int(site.n_struts),
            strut_frac=float(site.strut_width_m / site.diam_m),
        )
    mask, zb = _PUPIL_CACHE[key]

    # Map angular frequency k [rad/arcsec] -> pupil lag in pixels of the n_pupil grid.
    # Pupil diameter D spans 0.5 * n_pupil pixels -> dr_m = D / (0.5 * n_pupil).
    arcsec_to_rad = np.pi / (180.0 * 3600.0)
    dr_m = float(site.diam_m) / (0.5 * float(n_pupil))
    freq_to_px = (lam * 1e-9) / (2.0 * np.pi * arcsec_to_rad * dr_m)
    px_x = np.asarray(kx_inv_arcsec, dtype=np.float64) * freq_to_px + 0.5 * float(n_pupil)
    px_y = np.asarray(ky_inv_arcsec, dtype=np.float64) * freq_to_px + 0.5 * float(n_pupil)
    coords = np.stack([px_y.ravel(), px_x.ravel()], axis=0)

    ny_k, nx_k = kx_inv_arcsec.shape
    out = np.empty((n_obj, ny_k, nx_k), dtype=np.complex128)
    # Process in chunks to keep peak memory small even for 3000+ stars.
    chunk = 64
    z_sub = z[:, 4:14] * (float(site.lam0_nm) / lam)  # waves at lam
    zb_sub = zb[4:14]  # (10, n_pupil, n_pupil)
    mask_sum = float(np.sum(mask * mask))

    for i0 in range(0, n_obj, chunk):
        i1 = min(i0 + chunk, n_obj)
        phase = np.tensordot(z_sub[i0:i1], zb_sub, axes=(1, 0))  # (b, n_p, n_p)
        pupil = mask[None, :, :] * np.exp((2.0j * np.pi) * phase)
        # Autocorrelation of pupil = OTF via FFT -> |FFT|^2 -> IFFT.
        psf_amp = np.fft.fft2(pupil, axes=(-2, -1))
        otf_grid = np.fft.fftshift(
            np.fft.ifft2(np.abs(psf_amp) ** 2, axes=(-2, -1)), axes=(-2, -1)
        ) / mask_sum
        for bi in range(i1 - i0):
            re = map_coordinates(otf_grid[bi].real, coords, order=3, mode="constant", cval=0.0)
            im = map_coordinates(otf_grid[bi].imag, coords, order=3, mode="constant", cval=0.0)
            out[i0 + bi] = (re + 1j * im).reshape(ny_k, nx_k)
    return out


# ---------------------------------------------------------------------------
# Atmospheric Moffat/von Karman OTF and spatial fields
# ---------------------------------------------------------------------------


_MOFFAT_OTF_LUT: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


def _get_moffat_otf_lut() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute 2D lookup table of exact Moffat OTF ``(n_beta, n_logz)`` for fast vectorized eval."""
    global _MOFFAT_OTF_LUT
    if _MOFFAT_OTF_LUT is None:
        betas = np.linspace(1.8, 8.2, 65, dtype=np.float64)
        log_z = np.linspace(np.log(1e-5), np.log(40.0), 257, dtype=np.float64)
        z = np.exp(log_z)[None, :]
        nu = (betas - 1.0)[:, None]
        tbl = (2.0 ** (1.0 - nu) / gamma_fn(nu)) * (z**nu) * bessel_kv(nu, z)
        tbl = np.where(np.isfinite(tbl), np.clip(tbl, 0.0, 1.0), 0.0)
        tbl[:, 0] = 1.0
        _MOFFAT_OTF_LUT = (betas, log_z, tbl)
    return _MOFFAT_OTF_LUT


def _moffat_otf_from_kr(kr: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Fast vectorized 2D Fourier transform of a unit-flux Moffat profile ``(1 + (r/R)^2)^{-beta}``.

    Bilinearly interpolates a precomputed ``(beta, log(k R))`` table of the exact Bessel
    formula ``2^{2-beta} / Gamma(beta - 1) * z^{beta - 1} * K_{beta - 1}(z)`` (accurate to
    ``< 5e-5`` across ``beta in [1.8, 8.2]`` and ~200x faster than scalar ``scipy.special.kv``).
    """
    betas, log_z, tbl = _get_moffat_otf_lut()
    b0, db = float(betas[0]), float(betas[1] - betas[0])
    lz0, dlz = float(log_z[0]), float(log_z[1] - log_z[0])
    nb, nz = tbl.shape

    kr_arr = np.asarray(kr, dtype=np.float64)
    b_arr = np.broadcast_to(np.asarray(beta, dtype=np.float64), kr_arr.shape)

    fb = np.clip((b_arr - b0) / db, 0.0, nb - 1.000001)
    ib = fb.astype(np.int64)
    wb = fb - ib

    flz = np.clip((np.log(np.maximum(kr_arr, 1e-5)) - lz0) / dlz, 0.0, nz - 1.000001)
    iz = flz.astype(np.int64)
    wz = flz - iz

    v00 = tbl[ib, iz]
    v01 = tbl[ib, iz + 1]
    v10 = tbl[ib + 1, iz]
    v11 = tbl[ib + 1, iz + 1]
    val = (1.0 - wb) * ((1.0 - wz) * v00 + wz * v01) + wb * ((1.0 - wz) * v10 + wz * v11)
    val = np.where(kr_arr <= 1e-5, 1.0, val)
    return np.where(kr_arr >= 40.0, 0.0, val)


def _moffat_scale_radius(fwhm_arcsec: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Convert Moffat FWHM [arcsec] to scale radius ``R`` [arcsec]: ``FWHM = 2 R sqrt(2^{1/beta} - 1)``."""
    return fwhm_arcsec / (2.0 * np.sqrt(np.maximum(2.0 ** (1.0 / beta) - 1.0, 1e-12)))


def _anisotropic_matern32_field(
    z_modes: np.ndarray,
    u_arcmin: np.ndarray,
    v_arcmin: np.ndarray,
    *,
    corr_arcmin: float,
    aniso_ratio: float = 1.0,
    wind_dir_rad: float = 0.0,
    seed: int = 12345,
) -> np.ndarray:
    """Stationary 2D wind-anisotropic Matérn-3/2 random Fourier field evaluated at ``(u, v)``.

    ``z_modes`` has shape ``(n_comp, n_modes)`` of unit-normal latents; returns ``(N, n_comp)``
    with unit marginal variance per component and correlation length ``corr_arcmin * sqrt(aniso_ratio)``
    along ``wind_dir_rad`` and ``corr_arcmin / sqrt(aniso_ratio)`` across it (area-preserving).
    """
    n_comp, n_modes = z_modes.shape
    half = n_modes // 2
    ang = (np.arange(half, dtype=np.float64) + 0.5) * np.pi / max(half, 1)
    perm = np.random.default_rng(seed).permutation(half)
    u_q = ((np.arange(half, dtype=np.float64) + 0.5) / max(half, 1))[perm]
    # Exact 2D Matérn-3/2 spectral density S(k) ~ (1 + k^2 L^2 / 3)^(-5/2) has radial CDF
    # P(K <= k) = 1 - (1 + k^2 L^2 / 3)^(-3/2) -> k = sqrt(3) * sqrt((1 - u)^(-2/3) - 1) / L.
    rad = np.sqrt(3.0 * ((1.0 - u_q) ** (-2.0 / 3.0) - 1.0)) / max(float(corr_arcmin), 1e-3)

    # Stretch correlation length along wind: compress k_along, expand k_across.
    s = float(np.sqrt(max(float(aniso_ratio), 1e-3)))
    k_along = (rad * np.cos(ang)) / s
    k_across = (rad * np.sin(ang)) * s
    cw, sw = float(np.cos(wind_dir_rad)), float(np.sin(wind_dir_rad))
    ku = cw * k_along - sw * k_across
    kv = sw * k_along + cw * k_across

    arg = u_arcmin[:, None] * ku[None, :] + v_arcmin[:, None] * kv[None, :]
    c_b = np.cos(arg)
    s_b = np.sin(arg)
    norm = np.sqrt(1.0 / max(half, 1))
    out = np.empty((len(u_arcmin), n_comp), dtype=np.float64)
    for j in range(n_comp):
        out[:, j] = norm * (c_b @ z_modes[j, :half] + s_b @ z_modes[j, half : 2 * half])
    return out


def _legendre2_ccd(u_norm: np.ndarray, v_norm: np.ndarray) -> np.ndarray:
    """Orthonormal Legendre degree-2 basis on [-1, 1]^2 (shape ``(N, 6)``)."""
    s3 = np.sqrt(3.0)
    s5 = np.sqrt(5.0)
    return np.column_stack(
        [
            np.ones_like(u_norm),
            s3 * u_norm,
            s3 * v_norm,
            s5 * 0.5 * (3.0 * u_norm * u_norm - 1.0),
            3.0 * u_norm * v_norm,
            s5 * 0.5 * (3.0 * v_norm * v_norm - 1.0),
        ]
    )


# ---------------------------------------------------------------------------
# Configuration & Simulation Output Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WingAndFourthMomentConfig:
    """Radial wing (Moffat beta / kurtosis) and spin-2 fourth-moment spatial structure.

    - ``moffat_beta_mean`` sets the mean PSF radial wing steepness (real MegaCam PSFs
      typically sit at ``beta ~ 3.0–3.8``, heavier wings than a pure Gaussian ``beta=inf``).
    - ``delta_beta_rms`` modulates ``beta(u, v)`` spatially across the focal plane with
      correlation length ``wing_corr_arcmin``, producing spatially correlated radial kurtosis
      residuals ``delta M4_0``.
    - ``wing_flux_frac`` + ``wing_size_ratio`` + ``core_wing_twist_rms`` implement a strictly
      positive two-component core+wing differential shear (core and wing sheared oppositely so
      net 2nd moment is unchanged while standardized spin-2 4th moments ``M4_21, M4_22`` vary
      spatially across the exposure — an effect 2nd-moment warps like ``star_field.py`` cannot
      remove).
    """

    moffat_beta_mean: float = 3.4
    delta_beta_rms: float = 0.11
    wing_corr_arcmin: float = 5.2
    wing_flux_frac: float = 0.20
    wing_size_ratio: float = 1.70
    core_wing_twist_rms: float = 0.0055
    trefoil_field: float = 0.045
    spherical_const: float = 0.06
    spherical_field: float = 0.04
    sec_astig_field: float = 0.035


@dataclass(frozen=True)
class PixelPsfSimConfig:
    """Complete physical configuration for the pixel-level MegaCam PSF simulator.

    Defaults are calibrated within 20% to UNIONS ``v2.1.0-rc.2`` MegaCam r-band reserve
    stars (200 s, 40 CCDs, ``0.187"/px``) and can be updated cleanly from real-sky censuses.
    """

    # Geometry & stamp setup
    full_megacam_40: bool = True
    nx_ccd: int = 9
    ny_ccd: int = 4
    pixel_scale_arcsec: float = MEGACAM_PIXEL_SCALE
    stamp_size: int = 33
    pad_size: int = 48
    n_pupil: int = 128

    # Star & reserve budget (UNIONS rc.2 uses ~90% train / ~10% reserve, ~60-75 stars/CCD total)
    train_per_ccd_range: tuple[int, int] = (54, 72)
    reserve_fraction: float = 0.10
    snr_range: tuple[float, float] = (32.0, 340.0)
    sky_rms_adu: float = 20.0
    gain_e_per_adu: float = MEGACAM_GAIN_E_PER_ADU

    # Atmospheric & fresh-spatial field (calibrated to UNIONS rc.2 reserve stars + sky floor)
    seeing_fwhm_range_arcsec: tuple[float, float] = (0.55, 0.90)
    airmass_range: tuple[float, float] = (1.03, 1.45)
    wind_aniso_ratio: float = 1.30
    fresh_spatial: FreshSpatialConfig = field(
        default_factory=lambda: FreshSpatialConfig(
            e_rms=0.0045,
            t_rel_rms=0.0080,
            corr_arcmin=2.77,
            n_modes=48,
        )
    )
    # Per-CCD independent Legendre jumps (deg 0, 1, 2) in reduced shear g and fractional size dT/T.
    # Calibrated to ShapePipe star_field.py / cross-ccd-guard sky continuity.
    ccd_jump_e_rms: tuple[float, float, float] = (0.00062, 0.00025, 0.00009)
    ccd_jump_t_rms: tuple[float, float, float] = (0.0065, 0.0026, 0.0010)
    # Uncorrelated star-to-star scatter floor (sub-arcmin atmosphere + detector pixel structure).
    micro_e_rms: float = 0.0019
    micro_t_rms: float = 0.0130

    # Optics, jitter, drift, wings/4th-moments, chromaticity, contamination
    site: SiteConfig = field(default_factory=SiteConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    chromatic: ChromaticConfig = field(default_factory=ChromaticConfig)
    wings: WingAndFourthMomentConfig = field(default_factory=WingAndFourthMomentConfig)
    contamination: StarContaminationConfig = field(
        default_factory=lambda: StarContaminationConfig(
            binary_fraction=0.021,
            binary_sep_range_arcsec=(0.07, 0.21),
            binary_flux_ratio_range=(0.15, 1.0),
            bf_t_at_ref_arcsec2=0.000191,
            bf_snr_ref=250.0,
            bf_max_t_arcsec2=0.0010,
            bf_e1_fraction=0.108,
        )
    )
    jitter_sigma_aniso_arcsec: float = DEFAULT_JITTER_SIGMA_ANISO_ARCSEC
    jitter_sigma_iso_arcsec: float = DEFAULT_JITTER_SIGMA_ISO_ARCSEC
    ccd_height_sigma_waves: float = 0.012
    ccd_tilt_sigma_waves: float = 0.010
    chip_flatness_amp_arcsec2: float = DEFAULT_CHIP_FLATNESS_AMP_ARCSEC2

    # Detector defects & sky-background residuals (ShapePipe star selection rejects stars with bad
    # pixels inside the central 9x9 core; defects survive only in the outer stamp wings).
    bad_col_rate: float = 0.0015
    hot_pixel_rate: float = 0.0010
    sky_pedestal_sigma_frac: float = 0.06  # fraction of sky_rms_adu
    sky_grad_sigma_frac: float = 0.004  # fraction of sky_rms_adu per pixel
    n_lam_chromatic: int = 5

    # Physical switches
    include_optics: bool = True
    include_ccd_jumps: bool = True
    include_chip_flatness: bool = True
    include_jitter: bool = True
    include_fresh_spatial: bool = True
    include_wings_m4: bool = True
    include_chromatic: bool = True
    include_dcr: bool = True
    include_brighter_fatter: bool = True
    include_binaries: bool = True
    include_poisson_noise: bool = True
    include_bad_pixels: bool = True
    include_sky_residuals: bool = True
    include_subpixel_phase: bool = True


@dataclass
class PixelExposure:
    """Single simulated MegaCam exposure containing noisy & truth 2D stamps and metadata."""

    exp_id: int
    layout: FocalPlaneLayout
    config: PixelPsfSimConfig
    conditions: dict[str, Any]
    # Star arrays (training + reserve concatenated; `is_reserve` selects reserve stars)
    ccd: np.ndarray
    x_px: np.ndarray
    y_px: np.ndarray
    u_arcmin: np.ndarray
    v_arcmin: np.ndarray
    dx_px: np.ndarray
    dy_px: np.ndarray
    snr: np.ndarray
    flux: np.ndarray
    gi_color: np.ndarray
    is_reserve: np.ndarray
    is_binary: np.ndarray
    bf_dT_arcsec2: np.ndarray
    # 2D postage stamps `(N, stamp_size, stamp_size)`
    stamps_noisy: np.ndarray
    stamps_clean_star: np.ndarray  # includes star BF, binary, star colour, sub-pixel phase
    stamps_true_psf: np.ndarray  # pure galaxy-like PSF at star pos, reference colour, no BF/binary
    pixel_var: np.ndarray  # exact per-pixel variance map `(N, ny, nx)`
    badpix: np.ndarray  # boolean mask `(N, ny, nx)`
    # Exact truth & observed moments
    true_moments_unw: np.ndarray  # `(N, 3)` [T, M1, M2] of stamps_true_psf
    true_hsm: dict[str, np.ndarray]  # measure_higher_moments_batch on stamps_true_psf
    star_clean_hsm: dict[str, np.ndarray]  # on stamps_clean_star
    star_noisy_hsm: dict[str, np.ndarray]  # on stamps_noisy (with badpix)
    # Exposure-level field evaluator state for evaluating exact ground truth at arbitrary galaxy positions
    _field_state: dict[str, Any] = field(repr=False)

    def eval_true_psf_at(
        self,
        ccd: np.ndarray,
        x_px: np.ndarray,
        y_px: np.ndarray,
        *,
        gi_color: np.ndarray | float | None = None,
        dx_px: np.ndarray | None = None,
        dy_px: np.ndarray | None = None,
        flux_bf: np.ndarray | None = None,
        include_pixel: bool = True,
    ) -> dict[str, np.ndarray]:
        """Evaluate exact ground-truth noise-free PSF stamps at arbitrary galaxy/test positions and colours."""
        return _render_psf_stamps_from_state(
            self._field_state,
            np.asarray(ccd, dtype=np.int64),
            np.asarray(x_px, dtype=np.float64),
            np.asarray(y_px, dtype=np.float64),
            gi_color=gi_color,
            dx_px=dx_px,
            dy_px=dy_px,
            flux_bf=flux_bf,
            include_pixel=include_pixel,
        )


def _load_r_bandpass_cached() -> tuple[np.ndarray, np.ndarray]:
    """Load real CFHT MegaCam r-band throughput (falling back to top-hat if unavailable)."""
    try:
        return load_bandpass("cfht_megacam-r")
    except Exception:
        w = np.linspace(566.0, 714.0, 64)
        return w, np.ones_like(w)


_R_BANDPASS: tuple[np.ndarray, np.ndarray] | None = None


def _sed_nodes_for_gi(gi_values: np.ndarray, n_lam: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(lam_nodes, weights)`` of shape ``(N, n_lam)`` across CFHT MegaCam r."""
    global _R_BANDPASS
    if _R_BANDPASS is None:
        _R_BANDPASS = _load_r_bandpass_cached()
    bp_lam, bp_trans = _R_BANDPASS
    # Quantize g-i to 0.05 mag bins to reuse exact sed_photon_weights rapidly.
    gi = np.asarray(gi_values, dtype=np.float64)
    gi_q = np.round(gi * 20.0) / 20.0
    uniq, inv = np.unique(gi_q, return_inverse=True)
    wave_grid = np.linspace(bp_lam[0] - 5.0, bp_lam[-1] + 5.0, 128)
    lam_u = np.empty((len(uniq), int(n_lam)), dtype=np.float64)
    w_u = np.empty((len(uniq), int(n_lam)), dtype=np.float64)
    for idx, g_val in enumerate(uniq):
        beta = float(sed_beta_from_gi(float(g_val)))
        sed_flam = (wave_grid / 640.0) ** beta
        ln, wn = sed_photon_weights(wave_grid, sed_flam, (bp_lam, bp_trans), n_lam=int(n_lam))
        lam_u[idx] = ln
        w_u[idx] = wn
    return lam_u[inv], w_u[inv]


def _eval_optical_otf_per_ccd_fast(
    ccd: np.ndarray,
    x_px: np.ndarray,
    y_px: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
    *,
    layout: FocalPlaneLayout,
    optics: OpticsConfig,
    cfg: PixelPsfSimConfig,
    grid_n: int = 3,
) -> np.ndarray:
    """Evaluate smooth per-CCD optical OTF ``(N, ny_k, nx_k)`` via degree-(grid_n-1) Chebyshev nodes.

    Zernike aberrations vary quadratically/cubically across the full 1.3-deg focal plane
    and linearly across each 6'x14' CCD, so a 3x3 Chebyshev grid per CCD (9 FFTs/CCD vs
    ~70 stars/CCD) matches direct per-star pupil evaluation to ``< 1e-5`` while cutting
    runtime ~8x.
    """
    n = len(ccd)
    ny_k, nx_k = kx.shape
    nx_px, ny_px = layout.ccd_shape_px
    out = np.empty((n, ny_k, nx_k), dtype=np.complex128)
    gn = int(grid_n)
    nodes_1d = -np.cos(np.pi * np.arange(gn, dtype=np.float64) / max(gn - 1, 1))
    gu_g, gv_g = np.meshgrid(nodes_1d, nodes_1d, indexing="xy")
    gu, gv = gu_g.ravel(), gv_g.ravel()
    # Degree-2 2D basis on [-1, 1]^2 (6 modes for 3x3 grid -> well-conditioned lstsq).
    a_grid = _legendre2_ccd(gu, gv)
    pinv_grid = np.linalg.pinv(a_grid)  # (6, gn*gn)

    u_loc = 2.0 * (x_px / float(nx_px)) - 1.0
    v_loc = 2.0 * (y_px / float(ny_px)) - 1.0
    x_nodes = 0.5 * (gu + 1.0) * float(nx_px)
    y_nodes = 0.5 * (gv + 1.0) * float(ny_px)

    # Batch all CCD grid nodes in one call to pupil_optical_otf.
    uniq_ccds = np.unique(ccd)
    small_idx = []
    grid_ccds = []
    for ci in uniq_ccds:
        c_int = int(ci)
        mc = np.flatnonzero(ccd == c_int)
        if mc.size <= gn * gn:
            small_idx.append(mc)
        else:
            grid_ccds.append(c_int)

    if small_idx:
        s_all = np.concatenate(small_idx)
        uv_s = layout.pixel_to_uv(ccd[s_all], x_px[s_all], y_px[s_all])
        z_s = noll_zernikes_extended(
            uv_s[:, 0] * 60.0,
            uv_s[:, 1] * 60.0,
            ccd[s_all],
            optics=optics,
            trefoil_field=cfg.wings.trefoil_field if cfg.include_wings_m4 else 0.0,
            spherical_const=cfg.wings.spherical_const if cfg.include_wings_m4 else 0.0,
            spherical_field=cfg.wings.spherical_field if cfg.include_wings_m4 else 0.0,
            sec_astig_field=cfg.wings.sec_astig_field if cfg.include_wings_m4 else 0.0,
            include_optics=cfg.include_optics,
            include_ccd=cfg.include_ccd_jumps,
        )
        out[s_all] = pupil_optical_otf(z_s, kx, ky, site=cfg.site, n_pupil=cfg.n_pupil)

    if grid_ccds:
        n_nodes = gn * gn
        c_nodes = np.repeat(np.asarray(grid_ccds, dtype=np.int64), n_nodes)
        x_all = np.tile(x_nodes, len(grid_ccds))
        y_all = np.tile(y_nodes, len(grid_ccds))
        uv_all = layout.pixel_to_uv(c_nodes, x_all, y_all)
        z_all = noll_zernikes_extended(
            uv_all[:, 0] * 60.0,
            uv_all[:, 1] * 60.0,
            c_nodes,
            optics=optics,
            trefoil_field=cfg.wings.trefoil_field if cfg.include_wings_m4 else 0.0,
            spherical_const=cfg.wings.spherical_const if cfg.include_wings_m4 else 0.0,
            spherical_field=cfg.wings.spherical_field if cfg.include_wings_m4 else 0.0,
            sec_astig_field=cfg.wings.sec_astig_field if cfg.include_wings_m4 else 0.0,
            include_optics=cfg.include_optics,
            include_ccd=cfg.include_ccd_jumps,
        )
        otf_nodes = pupil_optical_otf(z_all, kx, ky, site=cfg.site, n_pupil=cfg.n_pupil)
        otf_nodes = otf_nodes.reshape(len(grid_ccds), n_nodes, ny_k * nx_k)
        for k_i, c_int in enumerate(grid_ccds):
            mc = np.flatnonzero(ccd == c_int)
            coef = pinv_grid @ otf_nodes[k_i]  # (6, ny_k * nx_k)
            psi_mc = _legendre2_ccd(u_loc[mc], v_loc[mc])  # (m, 6)
            out[mc] = (psi_mc @ coef).reshape(mc.size, ny_k, nx_k)
    return out


def _render_psf_stamps_from_state(
    state: Mapping[str, Any],
    ccd: np.ndarray,
    x_px: np.ndarray,
    y_px: np.ndarray,
    *,
    gi_color: np.ndarray | float | None = None,
    dx_px: np.ndarray | None = None,
    dy_px: np.ndarray | None = None,
    flux_bf: np.ndarray | None = None,
    binary_params: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    micro_et: np.ndarray | None = None,
    include_pixel: bool = True,
    otf_opt_override: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Core Fourier-optics + Moffat-wing + chromatic + BF + binary 2D stamp renderer."""
    import galsim

    cfg: PixelPsfSimConfig = state["config"]
    layout: FocalPlaneLayout = state["layout"]
    optics: OpticsConfig = state["optics"]
    site = cfg.site

    n = len(ccd)
    uv = layout.pixel_to_uv(ccd, x_px, y_px)
    u_am, v_am = uv[:, 0], uv[:, 1]
    u_as, v_as = u_am * 60.0, v_am * 60.0
    nx_ccd, ny_ccd = layout.ccd_shape_px
    u_loc = 2.0 * (x_px / float(nx_ccd)) - 1.0
    v_loc = 2.0 * (y_px / float(ny_ccd)) - 1.0

    if gi_color is None:
        gi_arr = np.full(n, 0.90, dtype=np.float64)
    elif np.ndim(gi_color) == 0:
        gi_arr = np.full(n, float(gi_color), dtype=np.float64)
    else:
        gi_arr = np.asarray(gi_color, dtype=np.float64)

    dx_arr = np.zeros(n, dtype=np.float64) if dx_px is None else np.asarray(dx_px, dtype=np.float64)
    dy_arr = np.zeros(n, dtype=np.float64) if dy_px is None else np.asarray(dy_px, dtype=np.float64)

    # Frequency grid on padded stamp (native pixel scale).
    pad = int(cfg.pad_size)
    st_n = int(cfg.stamp_size)
    if pad < st_n + 8:
        pad = st_n + 16
    if pad % 2 != 0:
        pad += 1
    dx_scale = float(cfg.pixel_scale_arcsec)
    k1 = 2.0 * np.pi * np.fft.fftfreq(pad, d=dx_scale)  # rad / arcsec
    kx, ky = np.meshgrid(k1, k1, indexing="xy")  # (pad, pad)

    # 1. Exact annular-pupil optical OTF from Noll Zernikes Z4..Z13 (cached via 3x3 Chebyshev grid/CCD).
    if otf_opt_override is not None:
        otf_opt = otf_opt_override
    elif cfg.include_optics or cfg.include_ccd_jumps:
        otf_opt = _eval_optical_otf_per_ccd_fast(
            ccd, x_px, y_px, kx, ky, layout=layout, optics=optics, cfg=cfg, grid_n=3
        )
    else:
        otf_opt = np.ones((n, pad, pad), dtype=np.complex128)

    # 2. Spatially varying atmospheric/fresh shear + size + per-CCD jumps + wing/4th-moment fields.
    dt_rel = np.zeros(n, dtype=np.float64)
    dg1 = np.zeros(n, dtype=np.float64)
    dg2 = np.zeros(n, dtype=np.float64)

    if cfg.include_fresh_spatial:
        fs = _anisotropic_matern32_field(
            state["z_fresh"],
            u_am,
            v_am,
            corr_arcmin=cfg.fresh_spatial.corr_arcmin,
            aniso_ratio=cfg.wind_aniso_ratio,
            wind_dir_rad=float(state["wind_dir_rad"]),
            seed=12345,
        )
        dt_rel += float(cfg.fresh_spatial.t_rel_rms) * fs[:, 0]
        dg1 += float(cfg.fresh_spatial.e_rms) * fs[:, 1]
        dg2 += float(cfg.fresh_spatial.e_rms) * fs[:, 2]

    if cfg.include_ccd_jumps:
        psi_ccd = _legendre2_ccd(u_loc, v_loc)  # (N, 6)
        ccd_jumps_t = state["ccd_jumps_t"]  # (n_ccd, 6)
        ccd_jumps_e1 = state["ccd_jumps_e1"]
        ccd_jumps_e2 = state["ccd_jumps_e2"]
        dt_rel += np.sum(psi_ccd * ccd_jumps_t[ccd], axis=1)
        dg1 += np.sum(psi_ccd * ccd_jumps_e1[ccd], axis=1)
        dg2 += np.sum(psi_ccd * ccd_jumps_e2[ccd], axis=1)

    if micro_et is not None:
        dt_rel += micro_et[:, 0]
        dg1 += micro_et[:, 1]
        dg2 += micro_et[:, 2]

    # Spatially varying Moffat beta (radial kurtosis M4_0) and core-vs-wing twist (spin-2 M4_2).
    beta_base = float(cfg.wings.moffat_beta_mean)
    if cfg.include_wings_m4:
        wfield = _anisotropic_matern32_field(
            state["z_wings"],
            u_am,
            v_am,
            corr_arcmin=cfg.wings.wing_corr_arcmin,
            aniso_ratio=cfg.wind_aniso_ratio,
            wind_dir_rad=float(state["wind_dir_rad"]),
            seed=54321,
        )
        beta_arr = np.clip(beta_base + float(cfg.wings.delta_beta_rms) * wfield[:, 0], 2.2, 8.0)
        twist_g1 = float(cfg.wings.core_wing_twist_rms) * wfield[:, 1]
        twist_g2 = float(cfg.wings.core_wing_twist_rms) * wfield[:, 2]
        f_w = float(cfg.wings.wing_flux_frac)
        r_w = float(cfg.wings.wing_size_ratio)
    else:
        beta_arr = np.full(n, beta_base, dtype=np.float64)
        twist_g1 = np.zeros(n, dtype=np.float64)
        twist_g2 = np.zeros(n, dtype=np.float64)
        f_w = 0.0
        r_w = 1.0

    # Local affine shear/dilation matrix in Fourier space:
    # Real-space x' = A x -> Fourier k' = A^T k.
    # For reduced shear (g1, g2) and dilation s = sqrt(1 + dt_rel):
    # A = (s / sqrt(1 - g^2)) * [[1+g1, g2], [g2, 1-g1]].
    fwhm0 = float(state["seeing_fwhm_arcsec"])
    s_dil = np.sqrt(np.clip(1.0 + dt_rel, 0.4, 2.5))
    # Clamp extreme shears for numerical stability.
    g1_c = np.clip(dg1, -0.25, 0.25)
    g2_c = np.clip(dg2, -0.25, 0.25)

    # Chromatic wavelength nodes and DCR shifts.
    if cfg.include_chromatic:
        lam_nodes, lam_weights = _sed_nodes_for_gi(gi_arr, cfg.n_lam_chromatic)
        su, sv = cfg.chromatic.focal_plane_slope
        rf = float(optics.field_radius_arcsec)
        alpha_uv = (
            float(cfg.chromatic.size_alpha)
            + float(su) * (u_as / rf)
            + float(sv) * (v_as / rf)
        )  # T ~ lam^alpha -> FWHM ~ lam^(alpha/2)
    else:
        lam_nodes = np.full((n, 1), float(site.lam0_nm), dtype=np.float64)
        lam_weights = np.ones((n, 1), dtype=np.float64)
        alpha_uv = np.zeros(n, dtype=np.float64)

    n_lam = lam_nodes.shape[1]
    if cfg.include_chromatic and cfg.include_dcr and n_lam > 1:
        z_deg = float(90.0 - state["alt_deg"])
        zdir = state["zdir"]
        r0_ref = float(
            galsim.dcr.get_refraction(
                float(site.lam0_nm),
                z_deg * galsim.degrees,
                pressure=float(state["pressure_kpa"]),
                temperature=float(state["temp_k"]),
                H2O_pressure=0.1,
            )
            * (galsim.radians / galsim.arcsec)
        )
        dcr_shift = (
            galsim.dcr.get_refraction(
                lam_nodes,
                z_deg * galsim.degrees,
                pressure=float(state["pressure_kpa"]),
                temperature=float(state["temp_k"]),
                H2O_pressure=0.1,
            )
            * (galsim.radians / galsim.arcsec)
            - r0_ref
        )  # (N, n_lam) [arcsec]
        # Subtract object's photon-weighted mean DCR shift so stars stay centred at (dx, dy)
        # while retaining exact broadband DCR elongation & asymmetry.
        dcr_shift = dcr_shift - np.sum(lam_weights * dcr_shift, axis=1, keepdims=True)
    else:
        zdir = (0.0, 1.0)
        dcr_shift = np.zeros((n, n_lam), dtype=np.float64)

    # 3. Gaussian kernels: guiding jitter + charge diffusion + chip flatness + brighter-fatter.
    jit: JitterKernel = state["jitter"] if cfg.include_jitter else JitterKernel()
    sig2_iso = np.full(n, float(site.charge_diffusion_arcsec) ** 2, dtype=np.float64)
    if cfg.include_chip_flatness and optics.ccd_flatness_amp_arcsec2:
        for i in range(n):
            sig2_iso[i] += 0.5 * chip_flatness_delta_t(float(v_as[i]), optics=optics, ccd_id=int(ccd[i]))

    qxx = sig2_iso + float(jit.qxx)
    qyy = sig2_iso + float(jit.qyy)
    qxy = np.full(n, float(jit.qxy), dtype=np.float64)

    bf_dt = np.zeros(n, dtype=np.float64)
    if cfg.include_brighter_fatter and flux_bf is not None:
        ccfg = cfg.contamination
        f_ref = float(state["flux_at_bf_ref"])
        bf_dt = np.minimum(
            float(ccfg.bf_t_at_ref_arcsec2) * np.maximum(flux_bf, 0.0) / max(f_ref, 1e-12),
            float(ccfg.bf_max_t_arcsec2),
        )
        bf_m1 = float(ccfg.bf_e1_fraction) * bf_dt
        qxx = qxx + 0.5 * bf_dt + bf_m1
        qyy = qyy + 0.5 * bf_dt - bf_m1

    # Pixel-response OTF: sinc(kx * dx / (2 pi)) * sinc(ky * dx / (2 pi)).
    if include_pixel:
        pix_otf = np.sinc(kx * dx_scale / (2.0 * np.pi)) * np.sinc(ky * dx_scale / (2.0 * np.pi))
    else:
        pix_otf = np.ones_like(kx)

    # 4. Assemble total OTF per star in chunks and inverse-FFT to 2D postage stamps.
    stamps = np.empty((n, st_n, st_n), dtype=np.float64)
    c0 = pad // 2
    half_st = st_n // 2
    sl = slice(c0 - half_st, c0 - half_st + st_n)

    # Pre-split core & wing sizes so flux-weighted mean size matches fwhm0:
    # (1 - f_w) * s_c^2 + f_w * (r_w * s_c)^2 = 1 -> s_c = 1 / sqrt(1 - f_w + f_w * r_w^2).
    s_core_norm = 1.0 / float(np.sqrt(1.0 - f_w + f_w * r_w * r_w)) if f_w > 0.0 else 1.0
    s_wing_norm = r_w * s_core_norm

    chunk = 128
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        b = i1 - i0

        # Evaluate chromatic-averaged atmospheric Moffat OTF (core + optional twisted wing).
        otf_atm = np.zeros((b, pad, pad), dtype=np.complex128)
        g1_b = g1_c[i0:i1]
        g2_b = g2_c[i0:i1]
        tw1_b = twist_g1[i0:i1]
        tw2_b = twist_g2[i0:i1]
        beta_b = beta_arr[i0:i1, None, None]
        sd_b = s_dil[i0:i1]

        # Core and wing shear vectors: zero net 2nd-moment shift when weighted by (1-f_w)*s_c^2 and f_w*s_w^2.
        if f_w > 0.0:
            wc_2 = (1.0 - f_w) * (s_core_norm**2)
            ww_2 = f_w * (s_wing_norm**2)
            # Wing gets +twist, core gets -(ww_2/wc_2)*twist -> weighted 2nd-moment shear unchanged!
            g1_core = np.clip(g1_b - (ww_2 / wc_2) * tw1_b, -0.35, 0.35)
            g2_core = np.clip(g2_b - (ww_2 / wc_2) * tw2_b, -0.35, 0.35)
            g1_wing = np.clip(g1_b + tw1_b, -0.35, 0.35)
            g2_wing = np.clip(g2_b + tw2_b, -0.35, 0.35)
        else:
            g1_core, g2_core = g1_b, g2_b
            g1_wing, g2_wing = g1_b, g2_b

        def _sheared_kmag(g1_v: np.ndarray, g2_v: np.ndarray) -> np.ndarray:
            inv_det = 1.0 / np.sqrt(np.maximum(1.0 - g1_v * g1_v - g2_v * g2_v, 1e-4))
            a00 = (sd_b * inv_det * (1.0 + g1_v))[:, None, None]
            a01 = (sd_b * inv_det * g2_v)[:, None, None]
            a11 = (sd_b * inv_det * (1.0 - g1_v))[:, None, None]
            kxp = a00 * kx[None, :, :] + a01 * ky[None, :, :]
            kyp = a01 * kx[None, :, :] + a11 * ky[None, :, :]
            return np.hypot(kxp, kyp)

        kmag_core = _sheared_kmag(g1_core, g2_core)
        kmag_wing = _sheared_kmag(g1_wing, g2_wing) if f_w > 0.0 else kmag_core

        for l_idx in range(n_lam):
            lam_l = lam_nodes[i0:i1, l_idx]
            w_l = lam_weights[i0:i1, l_idx]
            size_fac = (lam_l / float(site.lam0_nm)) ** (0.5 * alpha_uv[i0:i1])
            fwhm_l = fwhm0 * size_fac
            r_scale = _moffat_scale_radius(fwhm_l[:, None, None], beta_b)
            if f_w > 0.0:
                otf_l = (1.0 - f_w) * _moffat_otf_from_kr(kmag_core * (r_scale * s_core_norm), beta_b) + (
                    f_w * _moffat_otf_from_kr(kmag_wing * (r_scale * s_wing_norm), beta_b)
                )
            else:
                otf_l = _moffat_otf_from_kr(kmag_core * r_scale, beta_b)
            if cfg.include_chromatic and cfg.include_dcr and n_lam > 1:
                ds = dcr_shift[i0:i1, l_idx]
                ph_dcr = np.exp(
                    -1j
                    * (
                        (ds * float(zdir[0]))[:, None, None] * kx[None, :, :]
                        + (ds * float(zdir[1]))[:, None, None] * ky[None, :, :]
                    )
                )
                otf_atm += w_l[:, None, None] * otf_l * ph_dcr
            else:
                otf_atm += w_l[:, None, None] * otf_l

        # Gaussian kernel (jitter + diffusion + chip flatness + brighter-fatter).
        otf_gauss = np.exp(
            -0.5
            * (
                qxx[i0:i1, None, None] * (kx[None, :, :] ** 2)
                + 2.0 * qxy[i0:i1, None, None] * (kx[None, :, :] * ky[None, :, :])
                + qyy[i0:i1, None, None] * (ky[None, :, :] ** 2)
            )
        )

        # Total continuous OTF * pixel OTF * sub-pixel phase shift.
        # Shift by (dx_px, dy_px) pixels = (dx_px * dx_scale, dy_px * dx_scale) arcsec.
        shift_x = dx_arr[i0:i1] * dx_scale
        shift_y = dy_arr[i0:i1] * dx_scale
        ph_sub = np.exp(
            -1j * (shift_x[:, None, None] * kx[None, :, :] + shift_y[:, None, None] * ky[None, :, :])
        )
        otf_tot = otf_opt[i0:i1] * otf_atm * otf_gauss * pix_otf[None, :, :] * ph_sub

        # Optional unresolved Gaia binary superposition (centered on light centroid).
        if binary_params is not None:
            is_b, sep_b, q_b, pa_b = binary_params
            is_bi = is_b[i0:i1]
            if np.any(is_bi):
                dx_b = sep_b[i0:i1] * np.cos(pa_b[i0:i1])
                dy_b = sep_b[i0:i1] * np.sin(pa_b[i0:i1])
                qb = q_b[i0:i1]
                # Primary shifted by -q/(1+q)*d, secondary by +1/(1+q)*d so light centroid stays fixed!
                f1 = -qb / (1.0 + qb)
                f2 = 1.0 / (1.0 + qb)
                kd = dx_b[:, None, None] * kx[None, :, :] + dy_b[:, None, None] * ky[None, :, :]
                bin_fac = (np.exp(-1j * f1[:, None, None] * kd) + qb[:, None, None] * np.exp(-1j * f2[:, None, None] * kd)) / (
                    1.0 + qb[:, None, None]
                )
                otf_tot = np.where(is_bi[:, None, None], otf_tot * bin_fac, otf_tot)

        # Inverse FFT and shift origin to center of pad x pad, then crop to st_n x st_n.
        img_pad = np.fft.fftshift(np.fft.ifft2(otf_tot, axes=(-2, -1)).real, axes=(-2, -1))
        crop = np.maximum(img_pad[:, sl, sl], 0.0)
        sums = crop.sum(axis=(1, 2), keepdims=True)
        stamps[i0:i1] = crop / np.where(sums > 0.0, sums, 1.0)

    return {
        "stamps": stamps,
        "u_arcmin": u_am,
        "v_arcmin": v_am,
        "bf_dT_arcsec2": bf_dt,
        "otf_opt": otf_opt,
    }


def _flux_for_target_snr(
    stamp_unit: np.ndarray,
    target_snr: float,
    sky_rms_adu: float,
    gain_e_per_adu: float,
    include_poisson: bool,
) -> float:
    """Solve for star flux ``F`` [ADU] achieving exact optimal matched-filter ``SNR = target_snr``.

    With per-pixel variance ``v_p = sigma_sky^2 + F * S_p / G``,
    ``SNR^2(F) = sum_p (F^2 S_p^2) / (sigma_sky^2 + F S_p / G)``.
    Monotone in ``F > 0``; 6 Newton iterations reach ``1e-12`` precision.
    """
    s2 = stamp_unit * stamp_unit
    sum_s2 = float(np.sum(s2))
    sig2 = float(sky_rms_adu) ** 2
    f = float(target_snr) * float(sky_rms_adu) / float(np.sqrt(max(sum_s2, 1e-30)))
    if not include_poisson or gain_e_per_adu <= 0.0:
        return f
    inv_g = 1.0 / float(gain_e_per_adu)
    target2 = float(target_snr) ** 2
    for _ in range(8):
        v = sig2 + f * stamp_unit * inv_g
        val = float(np.sum((f * f * s2) / v)) - target2
        dval = float(np.sum((2.0 * f * s2 * v - f * f * s2 * stamp_unit * inv_g) / (v * v)))
        if abs(dval) <= 1e-30:
            break
        step = val / dval
        f = max(f - step, 1e-3)
        if abs(step) <= 1e-10 * f:
            break
    return float(f)


def simulate_pixel_exposure(
    seed: int,
    *,
    config: PixelPsfSimConfig = PixelPsfSimConfig(),
    exp_id: int = 0,
    static_optics: OpticsConfig | None = None,
    drift_offset: np.ndarray | None = None,
    layout_override: tuple[FocalPlaneLayout, dict[int, tuple[float, float]]] | None = None,
    measure_hsm: bool = True,
) -> PixelExposure:
    """Simulate one full noisy 2D-pixel MegaCam exposure with exact ground truth."""
    rng = np.random.default_rng(int(seed))
    cfg = config

    if layout_override is not None:
        layout, centers_as = layout_override
    elif cfg.full_megacam_40:
        layout, centers_as = megacam_40_layout(pixel_scale_arcsec=cfg.pixel_scale_arcsec)
    else:
        layout, centers_as = megacam_layout(
            nx_ccd=cfg.nx_ccd,
            ny_ccd=cfg.ny_ccd,
            pixel_scale_arcsec=cfg.pixel_scale_arcsec,
        )
    n_ccd = layout.n_ccd
    nx_px, ny_px = layout.ccd_shape_px

    # Draw exposure observing conditions.
    seeing_fwhm = float(rng.uniform(*cfg.seeing_fwhm_range_arcsec))
    airmass = float(rng.uniform(*cfg.airmass_range))
    alt_deg = float(np.degrees(np.arcsin(1.0 / airmass)))
    az_deg = float(rng.uniform(0.0, 360.0))
    wind_dir_deg = float(rng.uniform(0.0, 360.0))
    wind_dir_rad = float(np.radians(wind_dir_deg))
    zdir = zenith_direction_sky(alt_deg, az_deg, lat_deg=cfg.site.lat_deg)

    # Optics baseline (shared static camera if supplied, else fresh draw).
    if static_optics is None:
        z_ccd = rng.normal(0.0, 1.0, size=(n_ccd, 3))
        heights, tilts = (
            ccd_pathologies_from_latents(
                z_ccd,
                centers_as,
                sigma_height_waves=cfg.ccd_height_sigma_waves,
                sigma_tilt_waves=cfg.ccd_tilt_sigma_waves,
            )
            if cfg.include_ccd_jumps
            else ({}, {})
        )
        u_flat = rng.uniform(0.0, 1.0, size=n_ccd)
        flat_amps, flat_phases = (
            chip_flatness_from_latents(u_flat, list(range(n_ccd)), amp_arcsec2=cfg.chip_flatness_amp_arcsec2)
            if cfg.include_chip_flatness
            else ({}, {})
        )
        optics = OpticsConfig(
            astig_field=float(rng.uniform(0.18, 0.30)),
            coma_field=float(rng.uniform(0.08, 0.15)),
            night_state=tuple(float(v) for v in rng.normal(0.0, 0.05, size=3)),
            ccd_height=heights,
            ccd_tilt=tilts,
            ccd_centers_arcsec=centers_as,
            ccd_flatness_amp_arcsec2=flat_amps,
            ccd_flatness_phase=flat_phases,
        )
    else:
        optics = static_optics

    # Apply optional per-exposure temporal drift offset onto optics.
    if drift_offset is not None:
        from dataclasses import replace

        p0, tx0, ty0 = optics.night_state
        sp, stx, sty = cfg.drift.sigma_night_state_waves
        ns_e = (
            p0 + sp * float(drift_offset[0]),
            tx0 + stx * float(drift_offset[1]),
            ty0 + sty * float(drift_offset[2]),
        )
        ccd_def = dict(optics.ccd_defocus)
        ccd_tilt = dict(optics.ccd_tilt)
        for c in range(n_ccd):
            ccd_def[c] = float(ccd_def.get(c, 0.0)) + float(cfg.drift.sigma_ccd_defocus_waves * drift_offset[3 + c])
            if len(drift_offset) >= 3 + 3 * n_ccd:
                tu0, tv0 = ccd_tilt.get(c, (0.0, 0.0))
                ccd_tilt[c] = (
                    float(tu0) + float(cfg.drift.sigma_ccd_tilt_waves * drift_offset[3 + n_ccd + 2 * c]),
                    float(tv0) + float(cfg.drift.sigma_ccd_tilt_waves * drift_offset[3 + n_ccd + 2 * c + 1]),
                )
        optics = replace(optics, night_state=ns_e, ccd_defocus=ccd_def, ccd_tilt=ccd_tilt)

    jitter = (
        jitter_from_latents(
            rng.normal(0.0, 1.0, size=2),
            sigma_aniso_arcsec=cfg.jitter_sigma_aniso_arcsec,
            sigma_iso_arcsec=cfg.jitter_sigma_iso_arcsec,
        )
        if cfg.include_jitter
        else JitterKernel()
    )

    # Per-exposure spatial field latents.
    z_fresh = rng.normal(0.0, 1.0, size=(3, int(cfg.fresh_spatial.n_modes)))
    z_wings = rng.normal(0.0, 1.0, size=(3, 32))
    ce0, ce1, ce2 = cfg.ccd_jump_e_rms
    ct0, ct1, ct2 = cfg.ccd_jump_t_rms
    s_e = np.array([ce0, ce1, ce1, ce2, ce2, ce2], dtype=np.float64)
    s_t = np.array([ct0, ct1, ct1, ct2, ct2, ct2], dtype=np.float64)
    ccd_jumps_t = rng.normal(0.0, 1.0, size=(n_ccd, 6)) * s_t[None, :]
    ccd_jumps_e1 = rng.normal(0.0, 1.0, size=(n_ccd, 6)) * s_e[None, :]
    ccd_jumps_e2 = rng.normal(0.0, 1.0, size=(n_ccd, 6)) * s_e[None, :]

    # Draw star positions, S/N, colour, sub-pixel phase, and train/reserve split.
    n_train_ccd = int(
        round(
            np.exp(
                rng.uniform(
                    np.log(max(cfg.train_per_ccd_range[0], 6)),
                    np.log(max(cfg.train_per_ccd_range[1], cfg.train_per_ccd_range[0])),
                )
            )
        )
    )
    n_res_ccd = max(int(round(n_train_ccd * cfg.reserve_fraction / max(1.0 - cfg.reserve_fraction, 1e-3))), 2)
    n_tot_ccd = n_train_ccd + n_res_ccd
    n_stars = n_ccd * n_tot_ccd

    margin_px = float(cfg.stamp_size // 2 + 4)
    ccd_arr = np.repeat(np.arange(n_ccd, dtype=np.int64), n_tot_ccd)
    x_px = rng.uniform(margin_px, float(nx_px) - margin_px, size=n_stars)
    y_px = rng.uniform(margin_px, float(ny_px) - margin_px, size=n_stars)
    is_reserve = np.zeros((n_ccd, n_tot_ccd), dtype=bool)
    is_reserve[:, n_train_ccd:] = True
    is_reserve = is_reserve.ravel()

    snr = np.exp(rng.uniform(np.log(cfg.snr_range[0]), np.log(cfg.snr_range[1]), size=n_stars))
    gi_star = np.clip(rng.normal(1.15, 0.35, size=n_stars), 0.1, 2.4)
    dx_px = rng.uniform(-0.5, 0.5, size=n_stars) if cfg.include_subpixel_phase else np.zeros(n_stars)
    dy_px = rng.uniform(-0.5, 0.5, size=n_stars) if cfg.include_subpixel_phase else np.zeros(n_stars)

    # Compute reference flux at bf_snr_ref using a representative PSF stamp.
    # Build provisional field state first.
    field_state: dict[str, Any] = {
        "config": cfg,
        "layout": layout,
        "optics": optics,
        "jitter": jitter,
        "seeing_fwhm_arcsec": seeing_fwhm,
        "airmass": airmass,
        "alt_deg": alt_deg,
        "az_deg": az_deg,
        "zdir": zdir,
        "wind_dir_rad": wind_dir_rad,
        "pressure_kpa": 61.7,
        "temp_k": 275.0,
        "z_fresh": z_fresh,
        "z_wings": z_wings,
        "ccd_jumps_t": ccd_jumps_t,
        "ccd_jumps_e1": ccd_jumps_e1,
        "ccd_jumps_e2": ccd_jumps_e2,
        "flux_at_bf_ref": 1.0,
    }

    # Reference stamp on a central CCD near the focal-plane centre to calibrate flux scale for BF & S/N.
    ref_ccd = 13 if cfg.full_megacam_40 else (layout.n_ccd // 2)
    ref_out = _render_psf_stamps_from_state(
        field_state,
        np.array([ref_ccd], dtype=np.int64),
        np.array([0.5 * nx_px]),
        np.array([0.5 * ny_px]),
        gi_color=np.array([1.15]),
    )
    f_ref = _flux_for_target_snr(
        ref_out["stamps"][0],
        cfg.contamination.bf_snr_ref,
        cfg.sky_rms_adu,
        cfg.gain_e_per_adu,
        cfg.include_poisson_noise,
    )
    field_state["flux_at_bf_ref"] = f_ref

    # Render pure ground-truth PSF at star positions (reference colour g-i=1.15, no BF, no binaries).
    true_out = _render_psf_stamps_from_state(
        field_state,
        ccd_arr,
        x_px,
        y_px,
        gi_color=np.full(n_stars, 1.15, dtype=np.float64),
        dx_px=dx_px,
        dy_px=dy_px,
    )
    stamps_true = true_out["stamps"]
    u_am = true_out["u_arcmin"]
    v_am = true_out["v_arcmin"]

    # Solve exact star flux for each star's target S/N.
    flux = np.array(
        [
            _flux_for_target_snr(
                stamps_true[i],
                float(snr[i]),
                cfg.sky_rms_adu,
                cfg.gain_e_per_adu,
                cfg.include_poisson_noise,
            )
            for i in range(n_stars)
        ],
        dtype=np.float64,
    )

    # Unresolved Gaia binary parameters (only on stars).
    if cfg.include_binaries:
        is_bin = rng.uniform(0.0, 1.0, size=n_stars) < float(cfg.contamination.binary_fraction)
        s0, s1 = cfg.contamination.binary_sep_range_arcsec
        q0, q1 = cfg.contamination.binary_flux_ratio_range
        bin_sep = rng.uniform(s0, s1, size=n_stars)
        bin_q = rng.uniform(q0, q1, size=n_stars)
        bin_pa = rng.uniform(0.0, 2.0 * np.pi, size=n_stars)
        binary_params = (is_bin, bin_sep, bin_q, bin_pa)
    else:
        is_bin = np.zeros(n_stars, dtype=bool)
        binary_params = None

    # Micro-scale irreducible star-to-star scatter (sub-arcmin atmosphere).
    micro_et = np.column_stack(
        [
            rng.normal(0.0, cfg.micro_t_rms, size=n_stars),
            rng.normal(0.0, cfg.micro_e_rms, size=n_stars),
            rng.normal(0.0, cfg.micro_e_rms, size=n_stars),
        ]
    )

    # Render clean observed star stamps reusing exact precomputed optical OTF!
    star_out = _render_psf_stamps_from_state(
        field_state,
        ccd_arr,
        x_px,
        y_px,
        gi_color=gi_star,
        dx_px=dx_px,
        dy_px=dy_px,
        flux_bf=flux,
        binary_params=binary_params,
        micro_et=micro_et,
        otf_opt_override=true_out["otf_opt"],
    )
    stamps_clean_star = star_out["stamps"]
    bf_dt = star_out["bf_dT_arcsec2"]

    # Add sky-background pedestal/gradient residuals, sky + Poisson noise, and bad-pixel masks.
    st_n = int(cfg.stamp_size)
    sig2_sky = float(cfg.sky_rms_adu) ** 2
    signal = flux[:, None, None] * stamps_clean_star
    if cfg.include_poisson_noise and cfg.gain_e_per_adu > 0.0:
        pixel_var = sig2_sky + np.maximum(signal, 0.0) / float(cfg.gain_e_per_adu)
    else:
        pixel_var = np.full_like(signal, sig2_sky)

    sky_res = np.zeros_like(signal)
    if cfg.include_sky_residuals:
        c_grid = np.arange(st_n, dtype=np.float64) - 0.5 * (st_n - 1)
        yy_g, xx_g = np.meshgrid(c_grid, c_grid, indexing="ij")
        b0 = rng.normal(0.0, cfg.sky_pedestal_sigma_frac * cfg.sky_rms_adu, size=n_stars)
        bx = rng.normal(0.0, cfg.sky_grad_sigma_frac * cfg.sky_rms_adu, size=n_stars)
        by = rng.normal(0.0, cfg.sky_grad_sigma_frac * cfg.sky_rms_adu, size=n_stars)
        sky_res = b0[:, None, None] + bx[:, None, None] * xx_g[None, :, :] + by[:, None, None] * yy_g[None, :, :]

    noise = rng.normal(0.0, 1.0, size=signal.shape) * np.sqrt(pixel_var)
    stamps_noisy = signal + sky_res + noise

    badpix = np.zeros(signal.shape, dtype=bool)
    if cfg.include_bad_pixels:
        # Random hot/dead pixels + occasional bad columns in outer wings (central 9x9 core is clean,
        # matching ShapePipe star_selection / star_residuals core bad-pixel vetting).
        badpix |= rng.uniform(0.0, 1.0, size=signal.shape) < float(cfg.hot_pixel_rate)
        bad_cols = rng.uniform(0.0, 1.0, size=(n_stars, st_n)) < float(cfg.bad_col_rate)
        badpix |= bad_cols[:, None, :]
        mid = st_n // 2
        badpix[:, mid - 4 : mid + 5, mid - 4 : mid + 5] = False
        stamps_noisy = np.where(badpix, 0.0, stamps_noisy)

    # Measure unweighted & HSM/4th moments.
    true_unw = np.array([unweighted_moments(stamps_true[i], cfg.pixel_scale_arcsec) for i in range(n_stars)])
    if measure_hsm:
        true_hsm = measure_higher_moments_batch(stamps_true, cfg.pixel_scale_arcsec)
        star_clean_hsm = measure_higher_moments_batch(stamps_clean_star, cfg.pixel_scale_arcsec)
        star_noisy_hsm = measure_higher_moments_batch(stamps_noisy, cfg.pixel_scale_arcsec, badpix=badpix)
    else:
        true_hsm, star_clean_hsm, star_noisy_hsm = {}, {}, {}

    conditions = {
        "exp_id": int(exp_id),
        "n_ccd": int(n_ccd),
        "train_per_ccd": int(n_train_ccd),
        "reserve_per_ccd": int(n_res_ccd),
        "seeing_fwhm_arcsec": seeing_fwhm,
        "airmass": airmass,
        "alt_deg": alt_deg,
        "az_deg": az_deg,
        "wind_dir_deg": wind_dir_deg,
        "sky_rms_adu": float(cfg.sky_rms_adu),
        "gain_e_per_adu": float(cfg.gain_e_per_adu),
        "n_binaries": int(np.sum(is_bin)),
        "median_snr": float(np.median(snr)),
        "mean_T_true_arcsec2": float(np.nanmean(true_hsm["T"])) if measure_hsm else float(np.mean(true_unw[:, 0])),
    }

    return PixelExposure(
        exp_id=int(exp_id),
        layout=layout,
        config=cfg,
        conditions=conditions,
        ccd=ccd_arr,
        x_px=x_px,
        y_px=y_px,
        u_arcmin=u_am,
        v_arcmin=v_am,
        dx_px=dx_px,
        dy_px=dy_px,
        snr=snr,
        flux=flux,
        gi_color=gi_star,
        is_reserve=is_reserve,
        is_binary=is_bin,
        bf_dT_arcsec2=bf_dt,
        stamps_noisy=stamps_noisy,
        stamps_clean_star=stamps_clean_star,
        stamps_true_psf=stamps_true,
        pixel_var=pixel_var,
        badpix=badpix,
        true_moments_unw=true_unw,
        true_hsm=true_hsm,
        star_clean_hsm=star_clean_hsm,
        star_noisy_hsm=star_noisy_hsm,
        _field_state=field_state,
    )


def simulate_pixel_survey(
    seed: int,
    *,
    n_exp: int = 5,
    config: PixelPsfSimConfig = PixelPsfSimConfig(),
    exposure_times_s: Sequence[float] | None = None,
    measure_hsm: bool = True,
) -> list[PixelExposure]:
    """Simulate a multi-exposure survey sharing static camera optics and correlated temporal drift."""
    rng = np.random.default_rng(int(seed))
    cfg = config
    if cfg.full_megacam_40:
        layout, centers_as = megacam_40_layout(pixel_scale_arcsec=cfg.pixel_scale_arcsec)
    else:
        layout, centers_as = megacam_layout(
            nx_ccd=cfg.nx_ccd,
            ny_ccd=cfg.ny_ccd,
            pixel_scale_arcsec=cfg.pixel_scale_arcsec,
        )
    n_ccd = layout.n_ccd

    z_ccd = rng.normal(0.0, 1.0, size=(n_ccd, 3))
    heights, tilts = (
        ccd_pathologies_from_latents(
            z_ccd,
            centers_as,
            sigma_height_waves=cfg.ccd_height_sigma_waves,
            sigma_tilt_waves=cfg.ccd_tilt_sigma_waves,
        )
        if cfg.include_ccd_jumps
        else ({}, {})
    )
    u_flat = rng.uniform(0.0, 1.0, size=n_ccd)
    flat_amps, flat_phases = (
        chip_flatness_from_latents(u_flat, list(range(n_ccd)), amp_arcsec2=cfg.chip_flatness_amp_arcsec2)
        if cfg.include_chip_flatness
        else ({}, {})
    )
    static_optics = OpticsConfig(
        astig_field=float(rng.uniform(0.18, 0.30)),
        coma_field=float(rng.uniform(0.08, 0.15)),
        night_state=tuple(float(v) for v in rng.normal(0.0, 0.05, size=3)),
        ccd_height=heights,
        ccd_tilt=tilts,
        ccd_centers_arcsec=centers_as,
        ccd_flatness_amp_arcsec2=flat_amps,
        ccd_flatness_phase=flat_phases,
    )

    if exposure_times_s is None:
        times = np.arange(int(n_exp), dtype=np.float64) * 200.0
    else:
        times = np.asarray(exposure_times_s, dtype=np.float64)
    z_drift = rng.normal(0.0, 1.0, size=(int(n_exp), 3, 3 + 3 * n_ccd))
    drift_traj = instrument_drift_from_latents(z_drift, times, config=cfg.drift)

    exp_seeds = rng.integers(1, 2**31 - 1, size=int(n_exp))
    return [
        simulate_pixel_exposure(
            int(exp_seeds[e]),
            config=cfg,
            exp_id=e,
            static_optics=static_optics,
            drift_offset=drift_traj[e],
            layout_override=(layout, centers_as),
            measure_hsm=measure_hsm,
        )
        for e in range(int(n_exp))
    ]


def simulate_galaxy_stamps(
    exposures: Sequence[PixelExposure],
    *,
    n_galaxies: int = 200,
    shear: tuple[float, float] = (0.02, 0.0),
    hlr_range_arcsec: tuple[float, float] = (0.28, 0.70),
    snr_range: tuple[float, float] = (15.0, 80.0),
    intrinsic_e_rms: float = 0.22,
    shape_noise_cancel: bool = True,
    seed: int = 0,
    stamp_size: int = 33,
    ccd_pool: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Simulate multi-epoch noisy sheared galaxy stamps observed with exact ground-truth PSFs.

    Each galaxy is placed at a sky position ``(u_sky, v_sky)`` covered by ``exposures``
    (with realistic dithered focal-plane offsets so each exposure lands on a distinct
    local CCD position and sub-pixel phase), assigned a realistic bluer galaxy colour
    ``g - i ~ N(0.55, 0.45)``, sheared by ``(g1_shear, g2_shear)``, convolved with the
    exact ground-truth chromatic PSF at that position/exposure/colour, and rendered with
    realistic sky noise. When ``shape_noise_cancel=True``, galaxies are generated in
    orthogonal 90-degree rotated intrinsic-shape pairs for tight multiplicative-bias checks.
    """
    import galsim

    rng = np.random.default_rng(int(seed))
    n_exp = len(exposures)
    if n_exp == 0:
        raise ValueError("exposures must be non-empty")
    cfg0 = exposures[0].config
    layout = exposures[0].layout
    nx_px, ny_px = layout.ccd_shape_px
    scale = float(cfg0.pixel_scale_arcsec)
    n_ccd = layout.n_ccd

    n_gal = int(n_galaxies)
    if shape_noise_cancel and n_gal % 2 != 0:
        n_gal += 1

    # Draw intrinsic galaxy properties.
    if shape_noise_cancel:
        half = n_gal // 2
        hlr_h = np.exp(rng.uniform(np.log(hlr_range_arcsec[0]), np.log(hlr_range_arcsec[1]), size=half))
        snr_h = np.exp(rng.uniform(np.log(snr_range[0]), np.log(snr_range[1]), size=half))
        gi_h = np.clip(rng.normal(0.55, 0.45, size=half), -0.3, 2.2)
        e1_h = np.clip(rng.normal(0.0, intrinsic_e_rms, size=half), -0.55, 0.55)
        e2_h = np.clip(rng.normal(0.0, intrinsic_e_rms, size=half), -0.55, 0.55)
        hlr = np.repeat(hlr_h, 2)
        snr_tot = np.repeat(snr_h, 2)
        gi_gal = np.repeat(gi_h, 2)
        e1_int = np.empty(n_gal, dtype=np.float64)
        e2_int = np.empty(n_gal, dtype=np.float64)
        e1_int[0::2], e1_int[1::2] = e1_h, -e1_h
        e2_int[0::2], e2_int[1::2] = e2_h, -e2_h
        # Place pair members at identical sky positions so PSF errors match across pairs.
        pool_arr = np.arange(n_ccd, dtype=np.int64) if ccd_pool is None else np.asarray(list(ccd_pool), dtype=np.int64)
        ccd_base_h = rng.choice(pool_arr, size=half)
        x_base_h = rng.uniform(120.0, float(nx_px) - 120.0, size=half)
        y_base_h = rng.uniform(120.0, float(ny_px) - 120.0, size=half)
        ccd_base = np.repeat(ccd_base_h, 2)
        x_base = np.repeat(x_base_h, 2)
        y_base = np.repeat(y_base_h, 2)
    else:
        hlr = np.exp(rng.uniform(np.log(hlr_range_arcsec[0]), np.log(hlr_range_arcsec[1]), size=n_gal))
        snr_tot = np.exp(rng.uniform(np.log(snr_range[0]), np.log(snr_range[1]), size=n_gal))
        gi_gal = np.clip(rng.normal(0.55, 0.45, size=n_gal), -0.3, 2.2)
        e1_int = np.clip(rng.normal(0.0, intrinsic_e_rms, size=n_gal), -0.55, 0.55)
        e2_int = np.clip(rng.normal(0.0, intrinsic_e_rms, size=n_gal), -0.55, 0.55)
        pool_arr = np.arange(n_ccd, dtype=np.int64) if ccd_pool is None else np.asarray(list(ccd_pool), dtype=np.int64)
        ccd_base = rng.choice(pool_arr, size=n_gal)
        x_base = rng.uniform(120.0, float(nx_px) - 120.0, size=n_gal)
        y_base = rng.uniform(120.0, float(ny_px) - 120.0, size=n_gal)

    # Dithered per-exposure pixel positions (small realistic UNIONS dither shifts).
    dither_x = rng.uniform(-60.0, 60.0, size=n_exp)
    dither_y = rng.uniform(-60.0, 60.0, size=n_exp)
    dither_x[0], dither_y[0] = 0.0, 0.0

    g1_sh, g2_sh = float(shear[0]), float(shear[1])
    st_n = int(stamp_size)
    gal_stamps_noisy = np.empty((n_gal, n_exp, st_n, st_n), dtype=np.float64)
    gal_stamps_clean = np.empty((n_gal, n_exp, st_n, st_n), dtype=np.float64)
    true_psf_stamps = np.empty((n_gal, n_exp, cfg0.stamp_size, cfg0.stamp_size), dtype=np.float64)
    gal_ccd = np.empty((n_gal, n_exp), dtype=np.int64)
    gal_x_px = np.empty((n_gal, n_exp), dtype=np.float64)
    gal_y_px = np.empty((n_gal, n_exp), dtype=np.float64)
    gal_u_am = np.empty((n_gal, n_exp), dtype=np.float64)
    gal_v_am = np.empty((n_gal, n_exp), dtype=np.float64)
    gal_dx_px = rng.uniform(-0.5, 0.5, size=(n_gal, n_exp))
    gal_dy_px = rng.uniform(-0.5, 0.5, size=(n_gal, n_exp))
    sky_var = np.full((n_gal, n_exp), float(cfg0.sky_rms_adu) ** 2, dtype=np.float64)

    for e, exp in enumerate(exposures):
        # Assign dithered pixel coordinates (wrapping smoothly inside CCD).
        xe = np.clip(x_base + dither_x[e], 40.0, float(nx_px) - 40.0)
        ye = np.clip(y_base + dither_y[e], 40.0, float(ny_px) - 40.0)
        ce = ccd_base.copy()
        gal_ccd[:, e] = ce
        gal_x_px[:, e] = xe
        gal_y_px[:, e] = ye

        # Exact ground-truth PSF (without pixel convolution for exact GalSim convolution with galaxy).
        psf_nopix = exp.eval_true_psf_at(
            ce,
            xe,
            ye,
            gi_color=gi_gal,
            dx_px=np.zeros(n_gal),
            dy_px=np.zeros(n_gal),
            include_pixel=False,
        )
        psf_pix = exp.eval_true_psf_at(
            ce,
            xe,
            ye,
            gi_color=gi_gal,
            dx_px=gal_dx_px[:, e],
            dy_px=gal_dy_px[:, e],
            include_pixel=True,
        )
        true_psf_stamps[:, e] = psf_pix["stamps"]
        gal_u_am[:, e] = psf_pix["u_arcmin"]
        gal_v_am[:, e] = psf_pix["v_arcmin"]

        snr_e = snr_tot / np.sqrt(float(n_exp))
        has_shear = (abs(g1_sh) > 0.0) or (abs(g2_sh) > 0.0)
        for i in range(n_gal):
            gal0 = galsim.Exponential(half_light_radius=float(hlr[i]), flux=1.0)
            gal0 = gal0.shear(g1=float(e1_int[i]), g2=float(e2_int[i]))
            psf_im = galsim.Image(np.ascontiguousarray(psf_nopix["stamps"][i], dtype=np.float64), scale=scale)
            psf_obj = galsim.InterpolatedImage(psf_im, x_interpolant="lanczos5", normalization="flux")
            # Calibrate flux strictly on the unsheared galaxy so flux is conserved under cosmic shear.
            im0 = galsim.Convolve(gal0, psf_obj).drawImage(
                nx=st_n,
                ny=st_n,
                scale=scale,
                offset=(float(gal_dx_px[i, e]), float(gal_dy_px[i, e])),
            ).array.astype(np.float64)
            s2_sum = float(np.sum(im0 * im0))
            f_gal = float(snr_e[i]) * float(cfg0.sky_rms_adu) / float(np.sqrt(max(s2_sum, 1e-30)))
            if has_shear:
                gal = gal0.shear(g1=g1_sh, g2=g2_sh)
                im = galsim.Convolve(gal, psf_obj).drawImage(
                    nx=st_n,
                    ny=st_n,
                    scale=scale,
                    offset=(float(gal_dx_px[i, e]), float(gal_dy_px[i, e])),
                ).array.astype(np.float64)
            else:
                im = im0
            clean_i = f_gal * im
            gal_stamps_clean[i, e] = clean_i
            gal_stamps_noisy[i, e] = clean_i + rng.normal(0.0, float(cfg0.sky_rms_adu), size=(st_n, st_n))

    return {
        "n_galaxies": n_gal,
        "n_exp": n_exp,
        "shear": (g1_sh, g2_sh),
        "hlr_arcsec": hlr,
        "snr_total": snr_tot,
        "gi_color": gi_gal,
        "e1_intrinsic": e1_int,
        "e2_intrinsic": e2_int,
        "ccd": gal_ccd,
        "x_px": gal_x_px,
        "y_px": gal_y_px,
        "u_arcmin": gal_u_am,
        "v_arcmin": gal_v_am,
        "dx_px": gal_dx_px,
        "dy_px": gal_dy_px,
        "sky_var": sky_var,
        "stamps_clean": gal_stamps_clean,
        "stamps_noisy": gal_stamps_noisy,
        "true_psf_stamps": true_psf_stamps,
        "pixel_scale": scale,
    }
