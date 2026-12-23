"""Pixel-level PSF models and closed-loop validation harness for MegaCam twins.

Implements the campaign's candidate PSF models and validation engines on noisy 2D star
and multi-epoch galaxy stamps from :mod:`narcissus.images.psf.pixel_sim`:

1. **UNIONS ``v2.1.0-rc.2`` baseline** (:func:`fit_predict_rc2_pixels`, plus real
   ``/usr/bin/psfex`` verifier :func:`fit_predict_real_psfex_ccd`):
   Per-CCD pixel-level degree-2 PSF basis fit -> ``psfex_reg.fit_exposure_jointly``
   40-CCD degree-8 focal-plane + per-CCD Legendre shrinkage -> ``star_field.py``
   HSM cross-CCD GP correction applied via 1st-order Taylor warp ``STAR_FIELD_STAMPS``.
2. **``jax-pixel-psf`` Rung 1** (:func:`fit_predict_jax_rung1`):
   Fisher-optimal pixel-level linear-Gaussian layer in JAX over ``dS/d(g1, g2, ln T)``,
   top-K PCA residual wing/4th-moment pixel modes, and a flux-linear brighter-fatter mode,
   analytically marginalizing per-star ``(flux, dx, dy)`` via Schur complement using exact
   per-pixel inverse variance and bad-pixel masks, with Huber/IRLS outlier downweighting,
   closed-form LOO residuals, and exact per-galaxy posterior covariance ``Sigma_PSF``.
3. **``jax-pixel-psf`` Rung 2** (:func:`fit_predict_jax_rung2`):
   Standalone from-scratch differentiable pixel-level PSF model (no PSFEx dependency):
   40-CCD focal-plane + per-CCD optical/atmospheric Moffat-mixture + low-rank pixel
   residual + flux-linear BF + optional colour term, rendered at exact sub-pixel phase.
4. **External Oracles** (:func:`fit_predict_piff_oracle`, :func:`fit_predict_wavediff_oracle`):
   Real ``piff`` ``PixelGrid`` + ``BasisPolynomial`` (+ optional cross-CCD GP), and a
   pupil-plane Zernike wavefront + atmospheric Moffat WaveDiff-style oracle pooling
   low-order Zernike modes across all 40 CCDs.
5. **``star-split-bmodes`` multi-epoch metacalibration validator**
   (:func:`stratified_star_split`, :func:`run_star_split_metacal`):
   Deterministic spatially-stratified 50/50 star split into disjoint halves A and B,
   full multi-epoch GalSim metacalibration shear measurement, verifying zero multiplicative
   bias ``m`` for ``<e_A e_B> / (R_A R_B)``, exact fit-noise cancellation, and the
   unresolved-structure floor.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .pixel_sim import (
    MEGACAM_CCD_NX,
    MEGACAM_CCD_NY,
    MEGACAM_PIXEL_SCALE,
    PixelExposure,
    _legendre2_ccd,
    _moffat_otf_from_kr,
    _moffat_scale_radius,
    is_megacam_top_ccd,
    measure_higher_moments_batch,
    pupil_optical_otf,
)

__all__ = [
    "RC2_JOINT_SCALES",
    "RC2_STAR_FIELD_SCALES",
    "fit_predict_jax_rung1",
    "fit_predict_jax_rung2",
    "fit_predict_piff_oracle",
    "fit_predict_rc2_pixels",
    "fit_predict_real_psfex_ccd",
    "fit_predict_wavediff_oracle",
    "measure_multiepoch_metacal",
    "run_star_split_metacal",
    "score_pixel_model_on_exposure",
    "stamp_shift_fft",
    "stratified_star_split",
]

# Exact ShapePipe v2.1.0-rc.2 hyperparameters from psfex_reg.py and star_field.py.
RC2_JOINT_SCALES: dict[str, dict[str, tuple[float, ...]]] = {
    "shape": {"ccd": (0.0027, 0.0015, 0.00088), "star": (0.0030, 0.98)},
    "size": {"ccd": (0.023, 0.0080, 0.0047), "star": (0.015, 2.35)},
}
RC2_STAR_FIELD_SCALES: dict[str, dict[str, tuple[float, ...]]] = {
    "shape": {
        "ccd": (0.0023, 0.00093, 0.0002),
        "atmosphere": (0.0095, 30.0),
        "star": (0.0022, 0.985),
    },
    "size": {
        "ccd": (0.0215, 0.0001, 0.0028),
        "atmosphere": (0.0465, 30.0),
        "star": (0.0115, 2.35),
    },
}
RC2_FP_DEGREE: int = 8
RC2_FP_RMS: float = 0.1
RC2_MAX_RESIDUAL = np.array([0.08, 0.08, 0.3], dtype=np.float64)


# ---------------------------------------------------------------------------
# Fast Fourier stamp shifting & derivatives
# ---------------------------------------------------------------------------


def stamp_shift_fft(
    stamps: np.ndarray,
    dx_px: float | np.ndarray,
    dy_px: float | np.ndarray,
) -> np.ndarray:
    """Shift 2D stamps ``(N, ny, nx)`` by ``(dx_px, dy_px)`` pixels via Fourier phase shift.

    Uses zero-padding by 4 pixels to avoid edge wraparound and preserves unit flux.
    """
    st = np.asarray(stamps, dtype=np.float64)
    single = st.ndim == 2
    if single:
        st = st[None, :, :]
        dx = np.atleast_1d(np.asarray(dx_px, dtype=np.float64))
        dy = np.atleast_1d(np.asarray(dy_px, dtype=np.float64))
    else:
        dx = np.asarray(dx_px, dtype=np.float64)
        dy = np.asarray(dy_px, dtype=np.float64)

    n, ny, nx = st.shape
    p = 4
    padded = np.pad(st, ((0, 0), (p, p), (p, p)), mode="constant")
    py, px = ny + 2 * p, nx + 2 * p
    kx = 2.0 * np.pi * np.fft.fftfreq(px)[None, None, :]
    ky = 2.0 * np.pi * np.fft.fftfreq(py)[None, :, None]
    ft = np.fft.fft2(padded, axes=(-2, -1))
    phase = np.exp(-1j * (dx[:, None, None] * kx + dy[:, None, None] * ky))
    shifted = np.fft.ifft2(ft * phase, axes=(-2, -1)).real[:, p : p + ny, p : p + nx]
    return shifted[0] if single else shifted


def _spectral_stamp_derivatives(stamp: np.ndarray, pixel_scale: float) -> dict[str, np.ndarray]:
    """Exact spectral partial derivatives of a unit-sum stamp wrt ``(g1, g2, ln_T, dx, dy)``.

    Coordinates ``(x, y)`` are in arcseconds relative to the stamp's light centroid.
    """
    arr = np.asarray(stamp, dtype=np.float64)
    ny, nx = arr.shape
    s = float(pixel_scale)
    yy, xx = np.mgrid[:ny, :nx]
    x = (xx.astype(np.float64) - 0.5 * (nx - 1)) * s
    y = (yy.astype(np.float64) - 0.5 * (ny - 1)) * s
    w_sum = float(np.sum(arr))
    if abs(w_sum) > 1e-30:
        cx = float(np.sum(arr * x) / w_sum)
        cy = float(np.sum(arr * y) / w_sum)
    else:
        cx, cy = 0.0, 0.0
    x = x - cx
    y = y - cy

    # Padded spectral derivatives eliminate wrap-around ringing.
    p = 8
    pad = np.pad(arr, ((p, p), (p, p)), mode="constant")
    py, px = pad.shape
    kx = 2.0 * np.pi * np.fft.fftfreq(px, d=s)[None, :]
    ky = 2.0 * np.pi * np.fft.fftfreq(py, d=s)[:, None]
    ft = np.fft.fft2(pad)
    ds_dx = np.fft.ifft2(1j * kx * ft).real[p : p + ny, p : p + nx]
    ds_dy = np.fft.ifft2(1j * ky * ft).real[p : p + ny, p : p + nx]

    return {
        "g1": -x * ds_dx + y * ds_dy,
        "g2": -y * ds_dx - x * ds_dy,
        "ln_T": -arr - 0.5 * (x * ds_dx + y * ds_dy),
        "dx": -ds_dx,
        "dy": -ds_dy,
        "flux": arr,
    }


def _fp_poly_basis(u_arcmin: np.ndarray, v_arcmin: np.ndarray, degree: int = RC2_FP_DEGREE) -> np.ndarray:
    """2D focal-plane monomial basis matching ShapePipe ``psfex_reg.focal_plane_poly``."""
    # Scale by ~31.17 arcmin (= 10,000 MegaCam pixels) matching psfex_reg.py line 277.
    scale_am = 10000.0 * MEGACAM_PIXEL_SCALE / 60.0
    x = np.asarray(u_arcmin, dtype=np.float64) / scale_am
    y = np.asarray(v_arcmin, dtype=np.float64) / scale_am
    return np.column_stack(
        [(x**i) * (y ** (d - i)) for d in range(int(degree) + 1) for i in range(d + 1)]
    )


def _ellipticity_part(stamps: np.ndarray) -> np.ndarray:
    """Spin-2 (90-degree antisymmetric) component of stamps, matching ``psfex_reg.ellipticity_part``."""
    q = [np.rot90(stamps, k, axes=(-2, -1)) for k in range(4)]
    return (q[0] - q[1] + q[2] - q[3]) * 0.25


def _ccd_norm_uv(
    x_px: np.ndarray,
    y_px: np.ndarray,
    ccd_shape_px: tuple[int, int] = (MEGACAM_CCD_NX, MEGACAM_CCD_NY),
) -> tuple[np.ndarray, np.ndarray]:
    nx, ny = float(ccd_shape_px[0]), float(ccd_shape_px[1])
    return 2.0 * (np.asarray(x_px, dtype=np.float64) / nx) - 1.0, 2.0 * (
        np.asarray(y_px, dtype=np.float64) / ny
    ) - 1.0


def _rc2_prior_covariance(
    u_a: np.ndarray,
    v_a: np.ndarray,
    ccd_a: np.ndarray,
    u_loc_a: np.ndarray,
    v_loc_a: np.ndarray,
    u_b: np.ndarray,
    v_b: np.ndarray,
    ccd_b: np.ndarray,
    u_loc_b: np.ndarray,
    v_loc_b: np.ndarray,
    scales: Mapping[str, tuple[float, ...]],
    *,
    fp_degree: int = RC2_FP_DEGREE,
    fp_rms: float = RC2_FP_RMS,
    kernel_kind: str = "exp",
) -> np.ndarray:
    """Focal-plane poly + per-CCD Legendre deg-2 + cross-CCD atmospheric GP prior covariance."""
    poly_a = _fp_poly_basis(u_a, v_a, degree=fp_degree) * float(fp_rms)
    poly_b = _fp_poly_basis(u_b, v_b, degree=fp_degree) * float(fp_rms)
    cov = poly_a @ poly_b.T

    c0, c1, c2 = scales["ccd"]
    rms_ccd = np.array([c0, c1, c1, c2, c2, c2], dtype=np.float64)
    psi_a = _legendre2_ccd(u_loc_a, v_loc_a)
    psi_b = _legendre2_ccd(u_loc_b, v_loc_b)
    same = (ccd_a[:, None] == ccd_b[None, :]).astype(np.float64)
    cov = cov + same * ((psi_a * (rms_ccd**2)) @ psi_b.T)

    if "atmosphere" in scales:
        amp, length = scales["atmosphere"]
        if amp > 0.0 and length > 0.0:
            dist = np.hypot(u_a[:, None] - u_b[None, :], v_a[:, None] - v_b[None, :])
            if kernel_kind == "matern32":
                r = np.sqrt(3.0) * dist / float(length)
                k_atm = (1.0 + r) * np.exp(-r)
            else:
                k_atm = np.exp(-dist / float(length))
            cov = cov + (float(amp) ** 2) * k_atm
    return cov


# ---------------------------------------------------------------------------
# 1. Exact ShapePipe v2.1.0-rc.2 baseline (pixel deg-2 + psfex_reg + star_field)
# ---------------------------------------------------------------------------


def _measure_observed_star_inputs(
    exp: PixelExposure,
    tr_idx: np.ndarray,
) -> dict[str, np.ndarray | float]:
    """Measure SExtractor-equivalent noisy observables strictly from noisy stamps + badpix.

    Zero ground-truth leakage: does NOT read ``stamps_clean_star``, ``stamps_true_psf``,
    ``exp.dx_px``, ``exp.dy_px``, ``exp.pixel_var``, ``exp.snr``, or true seeing.
    Returns outer-annulus sky-subtracted stamps, Gaussian-windowed centroids initialized at
    the stamp center, smooth-template Poisson+sky pixel variance, aperture flux, and S/N.
    """
    stamps = exp.stamps_noisy[tr_idx]
    bad = exp.badpix[tr_idx]
    n_s, ny, nx = stamps.shape
    sky_rms = float(exp.config.sky_rms_adu)
    sky_var = sky_rms * sky_rms
    gain = float(exp.config.gain_e_per_adu)
    include_poisson = bool(exp.config.include_poisson_noise)

    yy, xx = np.mgrid[:ny, :nx]
    xc0 = xx.astype(np.float64) - 0.5 * (nx - 1)
    yc0 = yy.astype(np.float64) - 0.5 * (ny - 1)
    rr = np.hypot(xc0, yc0)
    sky_ann = rr >= max(0.35 * ny, 10.0)

    # Outer-annulus median sky subtraction (identical to SExtractor / ShapePipe local sky).
    st_bgsub = stamps.copy()
    for i_s in range(n_s):
        ok_sky = sky_ann & (~bad[i_s])
        if np.any(ok_sky):
            st_bgsub[i_s] = np.where(bad[i_s], 0.0, stamps[i_s] - float(np.median(stamps[i_s][ok_sky])))
        else:
            st_bgsub[i_s] = np.where(bad[i_s], 0.0, stamps[i_s])

    mid = ny // 2
    f_ap = np.maximum(np.sum(st_bgsub[:, mid - 6 : mid + 7, mid - 6 : mid + 7], axis=(1, 2)), 1.0)
    # Estimate exposure median Gaussian window sigma_px directly from the bright noisy stack.
    bright_m = f_ap >= np.median(f_ap)
    stack0 = np.median(st_bgsub[bright_m] / f_ap[bright_m, None, None], axis=0)
    core_w = np.exp(-0.5 * (rr / 3.5) ** 2) * np.maximum(stack0, 0.0)
    cw_sum = float(np.sum(core_w))
    if cw_sum > 1e-12:
        r2_eff = float(np.sum(core_w * (rr * rr))) / cw_sum
        inv_s2 = max(2.0 / max(r2_eff, 0.5) - 1.0 / (3.5**2), 1.0 / 16.0)
        sig_win = float(np.clip(1.0 / np.sqrt(inv_s2), 1.2, 4.0))
    else:
        sig_win = 2.0

    # Iterative matched-filter Gaussian-windowed centroids initialized strictly at (0, 0).
    ok_pix = (~bad).astype(np.float64)
    cx_est = np.zeros(n_s, dtype=np.float64)
    cy_est = np.zeros(n_s, dtype=np.float64)
    inv_2s2 = 0.5 / (sig_win * sig_win)
    for _ in range(8):
        dx_m = xc0[None, :, :] - cx_est[:, None, None]
        dy_m = yc0[None, :, :] - cy_est[:, None, None]
        wi = ok_pix * np.exp(-inv_2s2 * (dx_m * dx_m + dy_m * dy_m)) * st_bgsub
        den = np.sum(wi, axis=(1, 2))
        good_d = np.abs(den) > 1e-12
        step_x = np.where(good_d, 1.5 * np.sum(wi * dx_m, axis=(1, 2)) / np.where(good_d, den, 1.0), 0.0)
        step_y = np.where(good_d, 1.5 * np.sum(wi * dy_m, axis=(1, 2)) / np.where(good_d, den, 1.0), 0.0)
        cx_est = np.clip(cx_est + np.clip(step_x, -0.8, 0.8), -1.5, 1.5)
        cy_est = np.clip(cy_est + np.clip(step_y, -0.8, 0.8), -1.5, 1.5)

    # Smooth centered median template -> smooth model-based Poisson+sky variance & matched-filter S/N.
    st_cent_b = stamp_shift_fft(st_bgsub[bright_m], -cx_est[bright_m], -cy_est[bright_m])
    tmpl = np.median(st_cent_b / f_ap[bright_m, None, None], axis=0)
    tmpl = np.maximum(tmpl, 0.0)
    tmpl /= max(float(tmpl.sum()), 1e-30)

    tmpl_shifted = stamp_shift_fft(np.broadcast_to(tmpl, (n_s, ny, nx)), cx_est, cy_est)
    tmpl_pos = np.maximum(tmpl_shifted, 0.0)
    if include_poisson:
        pvar_est = sky_var + (f_ap[:, None, None] * tmpl_pos) / max(gain, 1e-6)
    else:
        pvar_est = np.full((n_s, ny, nx), sky_var, dtype=np.float64)
    inv_v = np.where(~bad, 1.0 / np.maximum(pvar_est, 1e-12), 0.0)
    flux_mf = np.maximum(
        np.sum(inv_v * tmpl_shifted * st_bgsub, axis=(1, 2))
        / np.maximum(np.sum(inv_v * tmpl_shifted * tmpl_shifted, axis=(1, 2)), 1e-30),
        1.0,
    )
    if include_poisson:
        pvar_est = sky_var + (flux_mf[:, None, None] * tmpl_pos) / max(gain, 1e-6)
        inv_v = np.where(~bad, 1.0 / np.maximum(pvar_est, 1e-12), 0.0)
    snr_est = np.sqrt(np.maximum(np.sum(inv_v * (flux_mf[:, None, None] * tmpl_shifted) ** 2, axis=(1, 2)), 1.0))

    return {
        "st_bgsub": st_bgsub,
        "dx_px": cx_est,
        "dy_px": cy_est,
        "flux": flux_mf,
        "snr": snr_est,
        "pixel_var": pvar_est,
        "sig_win_px": sig_win,
        "median_template": tmpl,
    }


def _fit_pixel_deg2_per_ccd(
    exp: PixelExposure,
    train_mask: np.ndarray,
    *,
    clip_sigma: float = 3.5,
    obs: dict[str, np.ndarray | float] | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Fit per-CCD inverse-variance-weighted degree-2 pixel PSF models with binary clipping.

    Returns ``(ccd_L_raw, ccd_stars_info, accepted_mask)`` where ``ccd_L_raw[c]`` has
    shape ``(6, ny, nx)`` in orthonormal Legendre modes on ``[-1, 1]^2``.
    """
    tr_idx = np.flatnonzero(train_mask)
    ccd = exp.ccd[tr_idx]
    x_px = exp.x_px[tr_idx]
    y_px = exp.y_px[tr_idx]
    obs_in = _measure_observed_star_inputs(exp, tr_idx) if obs is None else obs
    cx_est = np.asarray(obs_in["dx_px"], dtype=np.float64)
    cy_est = np.asarray(obs_in["dy_px"], dtype=np.float64)
    snr = np.asarray(obs_in["snr"], dtype=np.float64)
    stamps_bgsub = np.asarray(obs_in["st_bgsub"], dtype=np.float64)
    pvar = np.asarray(obs_in["pixel_var"], dtype=np.float64)
    bad = exp.badpix[tr_idx]
    u_loc, v_loc = _ccd_norm_uv(x_px, y_px, exp.layout.ccd_shape_px)

    ny, nx = stamps_bgsub.shape[1:]
    n_pix = ny * nx
    n_ccd = exp.layout.n_ccd
    accepted = np.zeros(len(tr_idx), dtype=bool)
    ccd_L_raw: dict[int, np.ndarray] = {}
    ccd_stars: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    # Shift background-subtracted stamps back to centered grid (pad with 8 px to prevent wrap).
    st_centered = stamp_shift_fft(stamps_bgsub, -cx_est, -cy_est)
    # Optimal matched-filter flux normalization per star (iterated once using CCD median stamp).
    for c in range(n_ccd):
        mc = np.flatnonzero(ccd == c)
        if mc.size < 6:
            continue
        psi_c = _legendre2_ccd(u_loc[mc], v_loc[mc])
        st_c = st_centered[mc]
        bad_c = bad[mc]
        var_c = np.maximum(pvar[mc], 1e-12)
        snr_c = np.maximum(snr[mc], 1.0)

        # Initial flux from positive inner-aperture sum.
        mid = ny // 2
        f_est = np.maximum(np.sum(st_c[:, mid - 6 : mid + 7, mid - 6 : mid + 7], axis=(1, 2)), 1.0)
        keep = np.ones(mc.size, dtype=bool)

        # 2-pass IRLS / sigma-clipping matching PSFEx's outlier rejection.
        L_c = np.zeros((6, ny, nx), dtype=np.float64)
        for it in range(2):
            use = np.flatnonzero(keep)
            if use.size < 6:
                use = np.arange(mc.size)
            y_norm = st_c[use] / f_est[use, None, None]  # (n_u, ny, nx)
            # Effective per-pixel weight matching PSFEx (PSF_ACCURACY=0.01 caps bright-star weight).
            acc_var = (0.01 * np.maximum(st_c[use], 0.0)) ** 2
            w_pix = np.where(bad_c[use], 0.0, (f_est[use, None, None] ** 2) / (var_c[use] + acc_var))
            w_star = 1.0 / (0.003**2 + (1.0 / snr_c[use]) ** 2)
            psi_u = psi_c[use]  # (n_u, 6)
            w_flat = w_pix.reshape(use.size, n_pix) * (w_star / np.mean(w_star))[:, None]
            y_flat = y_norm.reshape(use.size, n_pix)
            # Normalize weights per pixel so core and wing solves are identically conditioned.
            w_col_scale = np.maximum(np.mean(w_flat, axis=0, keepdims=True), 1e-30)
            w_flat = w_flat / w_col_scale
            # G[p, a, b] = sum_s w[s, p] psi[s, a] psi[s, b]
            # Vectorized via einsum: (n_pix, 6, 6)
            gram = np.einsum("sp,sa,sb->pab", w_flat, psi_u, psi_u) + 1e-8 * np.eye(6)[None, :, :]
            rhs = np.einsum("sp,sa,sp->pa", w_flat, psi_u, y_flat)
            coef = np.linalg.solve(gram, rhs[:, :, None])[:, :, 0]  # (n_pix, 6)
            L_c = coef.T.reshape(6, ny, nx)

            # Recompute matched-filter fluxes and per-star reduced pixel chi2 for clipping.
            mod_c = np.tensordot(psi_c, L_c, axes=(1, 0))  # (m, ny, nx)
            # Enforce unit sum on piston mode.
            tot0 = float(np.sum(L_c[0]))
            if tot0 > 0.0:
                L_c /= tot0
                mod_c /= tot0
            inv_v = np.where(bad_c, 0.0, 1.0 / var_c)
            num_f = np.sum(inv_v * mod_c * st_c, axis=(1, 2))
            den_f = np.maximum(np.sum(inv_v * mod_c * mod_c, axis=(1, 2)), 1e-30)
            f_est = np.maximum(num_f / den_f, 1.0)
            chi2_s = np.sum(inv_v * ((st_c - f_est[:, None, None] * mod_c) ** 2), axis=(1, 2)) / np.maximum(
                np.sum(~bad_c, axis=(1, 2)) - 3, 1
            )
            if it == 0 and clip_sigma is not None:
                med_c = float(np.median(chi2_s))
                mad_c = max(1.4826 * float(np.median(np.abs(chi2_s - med_c))), 0.15)
                cand = chi2_s <= med_c + float(clip_sigma) * mad_c
                if int(cand.sum()) >= max(8, mc.size // 2):
                    keep = cand

        accepted[mc[keep]] = True
        ccd_L_raw[c] = L_c
        ccd_stars[c] = (psi_c[keep], snr_c[keep])

    return ccd_L_raw, ccd_stars, accepted


def _fit_exposure_jointly_rc2(
    ccd_L_raw: Mapping[int, np.ndarray],
    ccd_stars: Mapping[int, tuple[np.ndarray, np.ndarray]],
    exp: PixelExposure,
) -> dict[int, np.ndarray]:
    """Exact reproduction of ShapePipe ``psfex_reg.fit_exposure_jointly``."""
    ccds = sorted(ccd_L_raw)
    if not ccds:
        return {}
    raw = np.array([ccd_L_raw[c] for c in ccds], dtype=np.float64)  # (nc, 6, ny, nx)
    mean = np.zeros_like(raw)
    mean[:, 0] = np.average(raw[:, 0], axis=0, weights=[len(ccd_stars[c][1]) for c in ccds])
    delta = raw - mean
    shape = _ellipticity_part(delta)

    # Project degree-8 focal-plane polynomial onto each CCD's 6 Legendre modes via 4x4 Gauss-Legendre.
    nodes, weights = np.polynomial.legendre.leggauss(4)
    u_g, v_g = (a.ravel() for a in np.meshgrid(nodes, nodes))
    proj = _legendre2_ccd(u_g, v_g) * (np.outer(weights, weights).ravel() / 4.0)[:, None]
    nx_px, ny_px = exp.layout.ccd_shape_px
    x_g = 0.5 * (u_g + 1.0) * float(nx_px)
    y_g = 0.5 * (v_g + 1.0) * float(ny_px)
    modes_list = []
    for c in ccds:
        uv_g = exp.layout.pixel_to_uv(np.full(len(u_g), c, dtype=np.int64), x_g, y_g)
        modes_list.append(proj.T @ _fp_poly_basis(uv_g[:, 0], uv_g[:, 1], degree=RC2_FP_DEGREE))
    fp_modes = np.concatenate(modes_list, axis=0) * RC2_FP_RMS
    fp_cov = fp_modes @ fp_modes.T

    out = mean.copy()
    dim = 6 * len(ccds)
    eye_dim = np.eye(dim, dtype=np.float64)
    for part, scales in ((shape, RC2_JOINT_SCALES["shape"]), (delta - shape, RC2_JOINT_SCALES["size"])):
        c0, c1, c2 = scales["ccd"]
        rms = np.tile([c0, c1, c1, c2, c2, c2], len(ccds))
        prior = fp_cov + np.diag(rms**2)
        info = np.zeros((dim, dim), dtype=np.float64)
        floor, a_s = scales["star"]
        for i, c in enumerate(ccds):
            psi, snr = ccd_stars[c]
            w = 1.0 / (floor**2 + (a_s / np.maximum(snr, 1.0)) ** 2)
            sl = slice(6 * i, 6 * i + 6)
            info[sl, sl] = (psi * w[:, None]).T @ psi
        flat = part.reshape(dim, -1)
        solved = np.linalg.solve(eye_dim + info @ prior, info @ flat)
        out = out + (prior @ solved).reshape(raw.shape)

    return dict(zip(ccds, out))


def _eval_legendre_stamps(
    ccd_modes: Mapping[int, np.ndarray],
    ccd: np.ndarray,
    x_px: np.ndarray,
    y_px: np.ndarray,
    dx_px: np.ndarray,
    dy_px: np.ndarray,
    ccd_shape_px: tuple[int, int],
) -> np.ndarray:
    """Evaluate per-CCD Legendre pixel basis ``ccd_modes`` at positions and sub-pixel phases."""
    n = len(ccd)
    any_mode = next(iter(ccd_modes.values()))
    ny, nx = any_mode.shape[1:]
    mean_stamp = np.mean([m[0] for m in ccd_modes.values()], axis=0)
    u_loc, v_loc = _ccd_norm_uv(x_px, y_px, ccd_shape_px)
    psi = _legendre2_ccd(u_loc, v_loc)
    out = np.empty((n, ny, nx), dtype=np.float64)
    for c in np.unique(ccd):
        ci = int(c)
        mc = np.flatnonzero(ccd == ci)
        if ci in ccd_modes:
            st_c = np.tensordot(psi[mc], ccd_modes[ci], axes=(1, 0))
        else:
            st_c = np.broadcast_to(mean_stamp, (mc.size, ny, nx)).copy()
        out[mc] = st_c
    out = stamp_shift_fft(out, dx_px, dy_px)
    sums = out.sum(axis=(1, 2), keepdims=True)
    return out / np.where(sums > 0.0, sums, 1.0)


def fit_predict_rc2_pixels(
    exp: PixelExposure,
    target_ccd: np.ndarray,
    target_x_px: np.ndarray,
    target_y_px: np.ndarray,
    target_dx_px: np.ndarray,
    target_dy_px: np.ndarray,
    *,
    train_mask: np.ndarray | None = None,
    use_star_field: bool = True,
    return_stages: bool = False,
    gp_scales: dict[str, dict[str, Any]] | None = None,
    gp_kernel_kind: str = "exp",
) -> dict[str, Any]:
    """Fit exact ShapePipe ``v2.1.0-rc.2`` (pixel deg-2 + ``psfex_reg`` joint + ``star_field`` GP).

    Fits strictly on ``train_mask`` (defaults to ``~exp.is_reserve``) using only noisy observed
    star stamps and returns predicted unit-sum stamps at target positions and sub-pixel phases.
    Pass ``gp_scales`` / ``gp_kernel_kind`` to evaluate prior-matched controls cleanly.
    """
    t0 = time.perf_counter()
    tr_mask = (~exp.is_reserve) if train_mask is None else np.asarray(train_mask, dtype=bool)
    tr_idx = np.flatnonzero(tr_mask)
    obs = _measure_observed_star_inputs(exp, tr_idx)
    dx_obs = np.asarray(obs["dx_px"], dtype=np.float64)
    dy_obs = np.asarray(obs["dy_px"], dtype=np.float64)
    snr_obs = np.asarray(obs["snr"], dtype=np.float64)

    # Stage A: per-CCD pixel deg-2 fit (PSFEx-like)
    ccd_raw, ccd_stars, accepted_local = _fit_pixel_deg2_per_ccd(exp, tr_mask, obs=obs)
    # Stage B: 40-CCD joint focal-plane + CCD shrinkage (psfex_reg.fit_exposure_jointly)
    ccd_joint = _fit_exposure_jointly_rc2(ccd_raw, ccd_stars, exp)

    # Evaluate Stage B base stamps at targets.
    st_joint_tgt = _eval_legendre_stamps(
        ccd_joint,
        target_ccd,
        target_x_px,
        target_y_px,
        target_dx_px,
        target_dy_px,
        exp.layout.ccd_shape_px,
    )
    if not use_star_field:
        out: dict[str, Any] = {"stamps": st_joint_tgt, "elapsed_s": time.perf_counter() - t0}
        if return_stages:
            out["stamps_raw"] = _eval_legendre_stamps(
                ccd_raw, target_ccd, target_x_px, target_y_px, target_dx_px, target_dy_px, exp.layout.ccd_shape_px
            )
        return out

    # Stage C: exact star_field.py HSM cross-CCD GP + STAR_FIELD_STAMPS Taylor warp.
    scale = float(exp.config.pixel_scale_arcsec)
    scales_use = RC2_STAR_FIELD_SCALES if gp_scales is None else gp_scales
    mean_stamp = np.mean([m[0] for m in ccd_joint.values()], axis=0)
    mean_hm = measure_higher_moments_batch(mean_stamp[None, :, :], scale)
    ref_g1, ref_g2, ref_T = float(mean_hm["g1"][0]), float(mean_hm["g2"][0]), float(mean_hm["T"][0])

    # Evaluate Stage B model stamps at accepted training stars (using observed noisy centroids).
    acc_idx = tr_idx[accepted_local]
    st_mod_tr = _eval_legendre_stamps(
        ccd_joint,
        exp.ccd[acc_idx],
        exp.x_px[acc_idx],
        exp.y_px[acc_idx],
        dx_obs[accepted_local],
        dy_obs[accepted_local],
        exp.layout.ccd_shape_px,
    )
    hm_mod_tr = measure_higher_moments_batch(st_mod_tr, scale)
    if exp.star_noisy_hsm and "g1" in exp.star_noisy_hsm:
        hm_star_tr = {k: v[acc_idx] for k, v in exp.star_noisy_hsm.items()}
    else:
        hm_star_tr = measure_higher_moments_batch(exp.stamps_noisy[acc_idx], scale, badpix=exp.badpix[acc_idx])

    ok = (hm_star_tr["status"] == 0) & (hm_mod_tr["status"] == 0)
    res_g1 = hm_star_tr["g1"] - hm_mod_tr["g1"]
    res_g2 = hm_star_tr["g2"] - hm_mod_tr["g2"]
    res_dt = (hm_star_tr["T"] - hm_mod_tr["T"]) / np.maximum(hm_mod_tr["T"], 1e-12)
    resid = np.column_stack([res_g1, res_g2, res_dt])
    snr_acc = snr_obs[accepted_local]
    with np.errstate(invalid="ignore"):
        keep = ok & np.all(np.abs(resid) < RC2_MAX_RESIDUAL[None, :], axis=1) & (snr_acc > 0.0)

    k_idx = acc_idx[keep]
    # value = star moment relative to exposure mean = residual + (model - mean).
    mod_rel = np.column_stack(
        [
            hm_mod_tr["g1"][keep] - ref_g1,
            hm_mod_tr["g2"][keep] - ref_g2,
            (hm_mod_tr["T"][keep] - ref_T) / max(ref_T, 1e-12),
        ]
    )
    val = resid[keep] + mod_rel
    snr_k = np.maximum(snr_acc[keep], 1.0)

    # Subtract inverse-variance-weighted mean size residual (star_field.py line 258).
    fl_s, a_s = scales_use["size"]["star"]
    w_size = 1.0 / (fl_s**2 + (a_s / snr_k) ** 2)
    mean_size_res = float(np.average(resid[keep, 2], weights=w_size))
    val_adj = val.copy()
    val_adj[:, 2] -= mean_size_res

    u_tr, v_tr, c_tr = exp.u_arcmin[k_idx], exp.v_arcmin[k_idx], exp.ccd[k_idx]
    ul_tr, vl_tr = _ccd_norm_uv(exp.x_px[k_idx], exp.y_px[k_idx], exp.layout.ccd_shape_px)
    uv_tgt = exp.layout.pixel_to_uv(target_ccd, target_x_px, target_y_px)
    u_tg, v_tg = uv_tgt[:, 0], uv_tgt[:, 1]
    ul_tg, vl_tg = _ccd_norm_uv(target_x_px, target_y_px, exp.layout.ccd_shape_px)

    # Solve exact 40-CCD star_field.py GP for shape (g1, g2) and size (dT/T).
    pred_field = np.zeros((len(target_ccd), 3), dtype=np.float64)
    for cols, sc_key in ((slice(0, 2), "shape"), (slice(2, 3), "size")):
        sc = scales_use[sc_key]
        k_tt = _rc2_prior_covariance(
            u_tr, v_tr, c_tr, ul_tr, vl_tr, u_tr, v_tr, c_tr, ul_tr, vl_tr, sc, kernel_kind=gp_kernel_kind
        )
        fl, aa = sc["star"]
        k_tt[np.diag_indices(len(snr_k))] += fl**2 + (aa / snr_k) ** 2
        alpha = cho_solve(cho_factor(k_tt, lower=True), val_adj[:, cols])
        k_gt = _rc2_prior_covariance(
            u_tg, v_tg, target_ccd, ul_tg, vl_tg, u_tr, v_tr, c_tr, ul_tr, vl_tr, sc, kernel_kind=gp_kernel_kind
        )
        pred_field[:, cols] = k_gt @ alpha

    # Compute delta = GP_field - Stage_B_model_moments, then apply 1st-order Taylor warp.
    hm_joint_tgt = measure_higher_moments_batch(st_joint_tgt, scale)
    mod_tgt_rel = np.column_stack(
        [
            np.nan_to_num(hm_joint_tgt["g1"] - ref_g1, nan=0.0),
            np.nan_to_num(hm_joint_tgt["g2"] - ref_g2, nan=0.0),
            np.nan_to_num((hm_joint_tgt["T"] - ref_T) / max(ref_T, 1e-12), nan=0.0),
        ]
    )
    delta_tgt = pred_field - mod_tgt_rel

    # Per-CCD constant stamp derivatives (STAR_FIELD_STAMPS) shifted to target sub-pixel phase.
    ccd_derivs: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for c, modes_c in ccd_joint.items():
        d = _spectral_stamp_derivatives(modes_c[0], scale)
        ccd_derivs[c] = (d["g1"], d["g2"], d["ln_T"])
    d_mean = _spectral_stamp_derivatives(mean_stamp, scale)
    mean_derivs = (d_mean["g1"], d_mean["g2"], d_mean["ln_T"])

    st_rc2 = st_joint_tgt.copy()
    for c in np.unique(target_ccd):
        ci = int(c)
        mc = np.flatnonzero(target_ccd == ci)
        dg1_s, dg2_s, dlnT_s = ccd_derivs.get(ci, mean_derivs)
        # Shift derivatives to target sub-pixel phases.
        d1 = stamp_shift_fft(np.broadcast_to(dg1_s, (mc.size, *dg1_s.shape)), target_dx_px[mc], target_dy_px[mc])
        d2 = stamp_shift_fft(np.broadcast_to(dg2_s, (mc.size, *dg2_s.shape)), target_dx_px[mc], target_dy_px[mc])
        dt = stamp_shift_fft(np.broadcast_to(dlnT_s, (mc.size, *dlnT_s.shape)), target_dx_px[mc], target_dy_px[mc])
        st_rc2[mc] = st_joint_tgt[mc] + (
            delta_tgt[mc, 0, None, None] * d1
            + delta_tgt[mc, 1, None, None] * d2
            + delta_tgt[mc, 2, None, None] * dt
        )
    # Do NOT clip outer pixel noise to 0 (rectifying zero-mean noise adds ~2% spurious wing flux
    # that biases metacalibration m by ~-1%); preserve zero-mean outer noise just like PSFEx/ShapePipe.
    sums = st_rc2.sum(axis=(1, 2), keepdims=True)
    st_rc2 = st_rc2 / np.where(np.abs(sums) > 1e-12, sums, 1.0)

    res: dict[str, Any] = {
        "stamps": st_rc2,
        "delta_moments": delta_tgt,
        "n_accepted_star_field": int(keep.sum()),
        "mean_size_residual_subtracted": mean_size_res,
        "elapsed_s": time.perf_counter() - t0,
    }
    if return_stages:
        res["stamps_raw"] = _eval_legendre_stamps(
            ccd_raw, target_ccd, target_x_px, target_y_px, target_dx_px, target_dy_px, exp.layout.ccd_shape_px
        )
        res["stamps_joint"] = st_joint_tgt
    return res


def fit_predict_real_psfex_ccd(
    exp: PixelExposure,
    ccd_id: int,
    target_x_px: np.ndarray,
    target_y_px: np.ndarray,
    target_dx_px: np.ndarray,
    target_dy_px: np.ndarray,
    *,
    train_mask: np.ndarray | None = None,
    sif_path: str = "/scratch/cdaley/shapepipe-feat-run2-planning.sif",
    psf_sampling: float = 0.7,
    psf_size: int = 47,
) -> dict[str, Any]:
    """Run the real ``/usr/bin/psfex`` binary inside the ShapePipe Apptainer container on one CCD.

    Used to cross-verify our fast Python pixel degree-2 fitter against real PSFEx 3.21.1.
    Writes a valid FITS_LDAC table via ``fitsio`` with ``SEXBKDEV`` set to ``sky_rms_adu``
    and evaluates the fitted ``.psf`` polynomial basis via :class:`narcissus.images.psf.PsfExModel`.
    """
    import fitsio
    from narcissus.survey.surveys.unions_conditions import PsfExModel

    tr_mask = (~exp.is_reserve) if train_mask is None else np.asarray(train_mask, dtype=bool)
    idx = np.flatnonzero(tr_mask & (exp.ccd == int(ccd_id)))
    n_s = len(idx)
    if n_s < 8:
        raise ValueError(f"Need >= 8 training stars on CCD {ccd_id}, got {n_s}")

    st_n = exp.stamps_noisy.shape[1]
    sky_rms = float(exp.config.sky_rms_adu)
    obs = _measure_observed_star_inputs(exp, idx)
    vignets = np.where(exp.badpix[idx], -1e30, exp.stamps_noisy[idx]).astype(np.float32)
    f_auto = np.maximum(np.asarray(obs["flux"], dtype=np.float64), 10.0).astype(np.float32)
    snr_obs = np.maximum(np.asarray(obs["snr"], dtype=np.float64), 1.0)
    ferr = (f_auto / snr_obs).astype(np.float32)
    fwhm_px = np.full(n_s, float(obs["sig_win_px"]) * 2.35482, dtype=np.float32)
    # Build minimal FITS_LDAC catalog matching PSFEx expectations.
    dtype = [
        ("NUMBER", "i4"),
        ("XWIN_IMAGE", "f8"),
        ("YWIN_IMAGE", "f8"),
        ("X_IMAGE", "f4"),
        ("Y_IMAGE", "f4"),
        ("FLUX_AUTO", "f4"),
        ("FLUXERR_AUTO", "f4"),
        ("FLUX_RADIUS", "f4"),
        ("SNR_WIN", "f4"),
        ("ELONGATION", "f4"),
        ("FLAGS", "i2"),
        ("FLAGS_WEIGHT", "i2"),
        ("IMAFLAGS_ISO", "i4"),
        ("VIGNET", "f4", (st_n, st_n)),
    ]
    cat = np.zeros(n_s, dtype=dtype)
    cat["NUMBER"] = np.arange(1, n_s + 1, dtype=np.int32)
    # PSFEx uses (XWIN_IMAGE - floor(XWIN_IMAGE + 0.5)) as sub-pixel offset inside VIGNET.
    x_int = np.round(exp.x_px[idx])
    y_int = np.round(exp.y_px[idx])
    cat["XWIN_IMAGE"] = x_int + np.asarray(obs["dx_px"], dtype=np.float64)
    cat["YWIN_IMAGE"] = y_int + np.asarray(obs["dy_px"], dtype=np.float64)
    cat["X_IMAGE"] = cat["XWIN_IMAGE"].astype(np.float32)
    cat["Y_IMAGE"] = cat["YWIN_IMAGE"].astype(np.float32)
    cat["FLUX_AUTO"] = f_auto
    cat["FLUXERR_AUTO"] = ferr
    cat["FLUX_RADIUS"] = 0.55 * fwhm_px
    cat["SNR_WIN"] = snr_obs.astype(np.float32)
    cat["ELONGATION"] = np.float32(1.05)
    cat["VIGNET"] = vignets

    # Construct LDAC_IMHEAD card array with exact SEXBKDEV = sky_rms.
    cards = [
        "SIMPLE  =                    T / Standard FITS",
        "BITPIX  =                  -32 / Float",
        "NAXIS   =                    2 / 2D",
        f"NAXIS1  =                 {MEGACAM_CCD_NX:4d} / Width",
        f"NAXIS2  =                 {MEGACAM_CCD_NY:4d} / Height",
        f"SEXBKDEV= {sky_rms:20.6f} / Background RMS",
        f"SEXGAIN = {exp.config.gain_e_per_adu:20.6f} / Gain",
        "END" + " " * 77,
    ]
    imhead_bytes = "".join(c.ljust(80)[:80] for c in cards).encode("ascii")
    imhead_arr = np.zeros(1, dtype=[("Field Header Card", f"S{len(imhead_bytes)}")])
    imhead_arr["Field Header Card"][0] = imhead_bytes

    with tempfile.TemporaryDirectory(prefix="narcissus_psfex_") as tmpdir:
        tmp = Path(tmpdir)
        ldac_path = tmp / f"stars-{ccd_id}.ldac"
        cfg_path = tmp / "psfex.conf"
        psf_path = tmp / f"stars-{ccd_id}.psf"
        with fitsio.FITS(str(ldac_path), "rw", clobber=True) as f:
            f.write(imhead_arr, extname="LDAC_IMHEAD")
            f.write(cat, extname="LDAC_OBJECTS")

        cfg_path.write_text(
            f"BASIS_TYPE PIXEL\n"
            f"PSF_SAMPLING {psf_sampling}\n"
            f"PSF_PIXELSIZE 1.0\n"
            f"PSF_ACCURACY 0.01\n"
            f"PSF_SIZE {psf_size},{psf_size}\n"
            f"PSF_RECENTER N\n"
            f"MEF_TYPE INDEPENDENT\n"
            f"CENTER_KEYS XWIN_IMAGE,YWIN_IMAGE\n"
            f"PHOTFLUX_KEY FLUX_AUTO\n"
            f"PHOTFLUXERR_KEY FLUXERR_AUTO\n"
            f"PSFVAR_KEYS XWIN_IMAGE,YWIN_IMAGE\n"
            f"PSFVAR_GROUPS 1,1\n"
            f"PSFVAR_DEGREES 2\n"
            f"SAMPLE_AUTOSELECT N\n"
            f"SAMPLE_FWHMRANGE 1.5,10.0\n"
            f"SAMPLE_VARIABILITY 0.3\n"
            f"SAMPLE_MINSN 15\n"
            f"SAMPLE_MAXELLIP 0.4\n"
            f"BADPIXEL_FILTER N\n"
            f"OUTCAT_TYPE NONE\n"
            f"CHECKPLOT_TYPE NONE\n"
            f"CHECKIMAGE_TYPE NONE\n"
            f"WRITE_XML N\n"
            f"VERBOSE_TYPE QUIET\n"
            f"NTHREADS 1\n"
        )
        cmd = (
            f"module load apptainer/1.4.5 2>/dev/null || true; "
            f"apptainer exec --bind {tmpdir}:{tmpdir} {sif_path} "
            f"psfex {ldac_path} -c {cfg_path} -PSF_DIR {tmpdir}"
        )
        proc = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not psf_path.exists():
            raise RuntimeError(f"PSFEx failed (rc={proc.returncode}): {proc.stderr[-500:]}")
        from astropy.io import fits

        with fits.open(psf_path) as hdul:
            model = PsfExModel.from_hdul(hdul, trim_offset_x=0.0)  # these chips have no overscan
            hdr_dict = dict(hdul[1].header)
        raw_st = np.asarray(model.evaluate(target_x_px - 1.0, target_y_px - 1.0), dtype=np.float64)
        # Crop or zero-pad PSFEx native stamp to match target stamp size st_n.
        m_ny, m_nx = raw_st.shape[1:]
        if m_ny == st_n and m_nx == st_n:
            stamps = raw_st
        else:
            stamps = np.zeros((len(target_x_px), st_n, st_n), dtype=np.float64)
            cy_s, cx_s = st_n // 2, st_n // 2
            cy_m, cx_m = m_ny // 2, m_nx // 2
            ry = min(cy_s, cy_m)
            rx = min(cx_s, cx_m)
            stamps[:, cy_s - ry : cy_s + ry + 1, cx_s - rx : cx_s + rx + 1] = raw_st[
                :, cy_m - ry : cy_m + ry + 1, cx_m - rx : cx_m + rx + 1
            ]
        stamps = stamp_shift_fft(stamps, target_dx_px, target_dy_px)
        sums = stamps.sum(axis=(1, 2), keepdims=True)
        stamps = stamps / np.where(np.abs(sums) > 1e-12, sums, 1.0)
        return {"stamps": stamps, "psf_header": hdr_dict}


# ---------------------------------------------------------------------------
# 2. jax-pixel-psf Rung 1: Fisher-optimal pixel-level linear-Gaussian layer in JAX
# ---------------------------------------------------------------------------


def fit_predict_jax_rung1(
    exp: PixelExposure,
    target_ccd: np.ndarray,
    target_x_px: np.ndarray,
    target_y_px: np.ndarray,
    target_dx_px: np.ndarray,
    target_dy_px: np.ndarray,
    *,
    train_mask: np.ndarray | None = None,
    target_flux_for_bf: np.ndarray | None = None,
    n_pca_modes: int = 3,
    include_bf_mode: bool = True,
    marginalize_sky: bool = True,
    irls_iters: int = 2,
    huber_k: float = 2.5,
    gp_length_arcmin: float = 2.77,
    gp_amp_shape: float = 0.0035,
    gp_amp_size: float = 0.0062,
    ccd_rms_shape: tuple[float, float, float] = (0.00048, 0.00019, 0.00007),
    ccd_rms_size: tuple[float, float, float] = (0.0050, 0.0020, 0.0008),
    star_floor_shape: float = 0.0019,
    star_floor_size: float = 0.0100,
) -> dict[str, Any]:
    """``jax-pixel-psf`` Rung 1: Fisher-optimal 40-CCD pixel-level linear-Gaussian PSF layer in JAX.

    Replaces ``star_field.py``'s HSM ``FindAdaptiveMom`` with exact pixel-level sufficient
    statistics over total ``(g1, g2, ln T)`` + top-``n_pca_modes`` PCA residual wing modes +
    a flux-linear brighter-fatter mode, analytically marginalizing per-star
    ``(flux, dx, dy, sky)`` via Schur complement using observed per-pixel inverse variance and
    bad-pixel masks, with Huber/IRLS outlier downweighting for unflagged binaries.

    Forms total-field sufficient statistics ``y_total = mod_tr + psi_mle`` on ``(g1, g2, ln T)``
    so Stage-B polynomial fit noise cancels identically, and outputs predicted stamps, exact
    closed-form LOO residuals, and calibrated per-target posterior covariance ``post_var_tgt``.
    """
    import jax
    import jax.numpy as jnp

    t0 = time.perf_counter()
    tr_mask = (~exp.is_reserve) if train_mask is None else np.asarray(train_mask, dtype=bool)
    tr_idx = np.flatnonzero(tr_mask)
    n_tr = len(tr_idx)
    n_tgt = len(target_ccd)
    scale = float(exp.config.pixel_scale_arcsec)

    # Measure SExtractor-equivalent noisy observables strictly from stamps_noisy + badpix.
    obs = _measure_observed_star_inputs(exp, tr_idx)
    st_tr_obs = np.asarray(obs["st_bgsub"], dtype=np.float64)
    dx_obs = np.asarray(obs["dx_px"], dtype=np.float64)
    dy_obs = np.asarray(obs["dy_px"], dtype=np.float64)
    pvar_obs = np.asarray(obs["pixel_var"], dtype=np.float64)
    snr_obs = np.asarray(obs["snr"], dtype=np.float64)
    bad_tr = exp.badpix[tr_idx]

    # Stage 0: smooth Stage-B pixel base (40-CCD joint focal-plane + CCD shrinkage).
    ccd_raw, ccd_stars, _ = _fit_pixel_deg2_per_ccd(exp, tr_mask, obs=obs)
    ccd_base = _fit_exposure_jointly_rc2(ccd_raw, ccd_stars, exp)
    mean_stamp = np.mean([m[0] for m in ccd_base.values()], axis=0)
    ny, nx = mean_stamp.shape
    n_pix = ny * nx

    # Evaluate Stage-B base stamps and HSM moments at training stars & targets so Stage-B fit noise cancels.
    st_base_tr = _eval_legendre_stamps(
        ccd_base, exp.ccd[tr_idx], exp.x_px[tr_idx], exp.y_px[tr_idx], dx_obs, dy_obs, exp.layout.ccd_shape_px
    )
    st_base_tgt = _eval_legendre_stamps(
        ccd_base, target_ccd, target_x_px, target_y_px, target_dx_px, target_dy_px, exp.layout.ccd_shape_px
    )
    mean_hm = measure_higher_moments_batch(mean_stamp[None, :, :], scale)
    ref_g1, ref_g2, ref_T = float(mean_hm["g1"][0]), float(mean_hm["g2"][0]), float(mean_hm["T"][0])
    hm_base_tr = measure_higher_moments_batch(st_base_tr, scale)
    hm_base_tgt = measure_higher_moments_batch(st_base_tgt, scale)
    mod_tr_rel = np.column_stack(
        [
            np.nan_to_num(hm_base_tr["g1"] - ref_g1, nan=0.0),
            np.nan_to_num(hm_base_tr["g2"] - ref_g2, nan=0.0),
            np.nan_to_num(np.log(np.maximum(hm_base_tr["T"], 1e-12) / max(ref_T, 1e-12)), nan=0.0),
        ]
    )
    mod_tgt_rel = np.column_stack(
        [
            np.nan_to_num(hm_base_tgt["g1"] - ref_g1, nan=0.0),
            np.nan_to_num(hm_base_tgt["g2"] - ref_g2, nan=0.0),
            np.nan_to_num(np.log(np.maximum(hm_base_tgt["T"], 1e-12) / max(ref_T, 1e-12)), nan=0.0),
        ]
    )

    yy_g, xx_g = np.mgrid[:ny, :nx]
    xc_g = (xx_g - 0.5 * (nx - 1)) / float(nx)
    yc_g = (yy_g - 0.5 * (ny - 1)) / float(ny)

    # Per-CCD derivatives (matching each CCD's optical shape) + exposure-mean fallback.
    d_mean = _spectral_stamp_derivatives(mean_stamp, scale)
    base_shape_templates = np.stack([d_mean["g1"], d_mean["g2"], d_mean["ln_T"]], axis=0)
    base_nuis_templates = np.stack([d_mean["flux"], d_mean["dx"], d_mean["dy"]], axis=0)
    ccd_shape_derivs: dict[int, np.ndarray] = {}
    for c, modes_c in ccd_base.items():
        dc = _spectral_stamp_derivatives(modes_c[0], scale)
        ccd_shape_derivs[c] = np.stack([dc["g1"], dc["g2"], dc["ln_T"]], axis=0)

    # Helper to compute exact Schur-complement per-star sufficient statistics (score, info).
    def _extract_star_sufficient_stats(
        modes_centered: np.ndarray,
        st_ref_tr: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        m_dim = modes_centered.shape[0]
        dx_t, dy_t = dx_obs, dy_obs
        j_psi = np.empty((n_tr, n_pix, m_dim), dtype=np.float64)
        # First 3 modes (g1, g2, ln_T) use per-CCD local derivatives; higher PCA modes use shared templates.
        for c in np.unique(exp.ccd[tr_idx]):
            ci = int(c)
            mc = np.flatnonzero(exp.ccd[tr_idx] == ci)
            d_loc = ccd_shape_derivs.get(ci, base_shape_templates)
            for m_i in range(min(3, m_dim)):
                sh = stamp_shift_fft(np.broadcast_to(d_loc[m_i], (mc.size, ny, nx)), dx_t[mc], dy_t[mc])
                j_psi[mc, :, m_i] = sh.reshape(mc.size, n_pix)
        for m_i in range(3, m_dim):
            sh = stamp_shift_fft(np.broadcast_to(modes_centered[m_i], (n_tr, ny, nx)), dx_t, dy_t)
            j_psi[:, :, m_i] = sh.reshape(n_tr, n_pix)

        n_nuis = 6 if marginalize_sky else 3
        j_eta = np.empty((n_tr, n_pix, n_nuis), dtype=np.float64)
        j_eta[:, :, 0] = st_ref_tr.reshape(n_tr, n_pix)
        for k_i, tmpl in enumerate((base_nuis_templates[1], base_nuis_templates[2]), start=1):
            sh = stamp_shift_fft(np.broadcast_to(tmpl, (n_tr, ny, nx)), dx_t, dy_t)
            j_eta[:, :, k_i] = sh.reshape(n_tr, n_pix)
        if marginalize_sky:
            # Marginalize local sky pedestal + linear gradient (b0, bx, by) cleanly.
            j_eta[:, :, 3] = 1.0 / float(n_pix)
            j_eta[:, :, 4] = (xc_g.ravel() / float(n_pix))[None, :]
            j_eta[:, :, 5] = (yc_g.ravel() / float(n_pix))[None, :]

        y_obs = st_tr_obs.reshape(n_tr, n_pix)
        v_pix = np.maximum(pvar_obs.reshape(n_tr, n_pix), 1e-12)
        mask_ok = (~bad_tr).reshape(n_tr, n_pix)
        inv_v = np.where(mask_ok, 1.0 / v_pix, 0.0)

        s0 = st_ref_tr.reshape(n_tr, n_pix)
        f_hat = np.maximum(
            np.sum(inv_v * s0 * y_obs, axis=1) / np.maximum(np.sum(inv_v * s0 * s0, axis=1), 1e-30),
            1.0,
        )
        r_pix = y_obs / f_hat[:, None] - s0
        w_pix = (f_hat[:, None] ** 2) * inv_v

        wj_psi = w_pix[:, :, None] * j_psi
        wj_eta = w_pix[:, :, None] * j_eta
        f_pp = np.einsum("npa,npb->nab", j_psi, wj_psi)
        f_pe = np.einsum("npa,npb->nab", j_psi, wj_eta)
        f_ee = np.einsum("npa,npb->nab", j_eta, wj_eta) + 1e-12 * np.eye(n_nuis)[None, :, :]
        b_p = np.einsum("npa,np->na", wj_psi, r_pix)
        b_e = np.einsum("npa,np->na", wj_eta, r_pix)

        f_ep = np.swapaxes(f_pe, 1, 2)
        sol_ep = np.linalg.solve(f_ee, f_ep)
        sol_be = np.linalg.solve(f_ee, b_e[:, :, None])[:, :, 0]
        info_marg = f_pp - np.einsum("nab,nbc->nac", f_pe, sol_ep)
        score_marg = b_p - np.einsum("nab,nb->na", f_pe, sol_be)
        info_marg = 0.5 * (info_marg + np.swapaxes(info_marg, 1, 2))
        psi_mle = np.linalg.solve(info_marg + 1e-10 * np.eye(m_dim)[None, :, :], score_marg[:, :, None])[:, :, 0]

        eta_mle = sol_be - np.einsum("nab,nb->na", sol_ep, psi_mle)
        res_after = r_pix - np.einsum("npa,na->np", j_psi, psi_mle) - np.einsum("npa,na->np", j_eta, eta_mle)
        dof = np.maximum(np.sum(mask_ok, axis=1) - m_dim - n_nuis, 1)
        chi2_red = np.sum(w_pix * (res_after**2), axis=1) / dof
        return psi_mle, info_marg, chi2_red, f_hat, res_after.reshape(n_tr, ny, nx)

    # Pass 1: extract 2nd-moment MLE & learn top-K PCA wing residual modes from clean training stars.
    psi3, info3, chi2_3, f_hat_tr, res_pix_tr = _extract_star_sufficient_stats(base_shape_templates, st_base_tr)

    # Learn PCA pixel wing modes from high-S/N non-outlier stars (orthogonalized to S0, dx, dy, g1, g2, lnT).
    pca_modes = np.zeros((0, ny, nx), dtype=np.float64)
    if int(n_pca_modes) > 0:
        med_c2 = float(np.median(chi2_3))
        mad_c2 = max(1.4826 * float(np.median(np.abs(chi2_3 - med_c2))), 0.15)
        good_pca = (chi2_3 < med_c2 + 3.0 * mad_c2) & (snr_obs > np.quantile(snr_obs, 0.35))
        if int(good_pca.sum()) >= max(20, int(n_pca_modes) + 5):
            # Shift residual stamps back to common center (0, 0) and apply radial window r <= 12 px.
            r_cent = stamp_shift_fft(res_pix_tr[good_pca], -dx_obs[good_pca], -dy_obs[good_pca])
            yy, xx = np.mgrid[:ny, :nx]
            rr = np.hypot(xx - 0.5 * (nx - 1), yy - 0.5 * (ny - 1))
            win = np.exp(-0.5 * (rr / 6.0) ** 4)
            r_mat = (r_cent * win[None, :, :]).reshape(int(good_pca.sum()), n_pix)
            # Project out the 6 existing basis templates so PCA captures pure higher-order/wing modes.
            basis6 = np.vstack(
                [base_nuis_templates.reshape(3, n_pix), base_shape_templates.reshape(3, n_pix)]
            )  # (6, n_pix)
            q_orth, _ = np.linalg.qr(basis6.T)  # (n_pix, 6)
            r_orth = r_mat - (r_mat @ q_orth) @ q_orth.T
            # S/N-weighted SVD.
            sw = np.minimum(snr_obs[good_pca], 250.0)
            _, _, vt = np.linalg.svd(r_orth * sw[:, None], full_matrices=False)
            k_use = min(int(n_pca_modes), vt.shape[0])
            modes_raw = vt[:k_use]
            # Re-orthogonalize & normalize to unit L2 norm matching dS/d(ln T) scale.
            ref_norm = float(np.linalg.norm(base_shape_templates[2]))
            modes_clean = []
            for ki in range(k_use):
                v_i = modes_raw[ki]
                v_i = v_i - q_orth @ (q_orth.T @ v_i)
                nrm = float(np.linalg.norm(v_i))
                if nrm > 1e-12:
                    modes_clean.append((v_i / nrm * ref_norm).reshape(ny, nx))
            if modes_clean:
                pca_modes = np.stack(modes_clean, axis=0)

    all_modes = np.concatenate([base_shape_templates, pca_modes], axis=0)  # (3 + K, ny, nx)
    m_tot = all_modes.shape[0]
    psi_mle, info_marg, chi2_red, f_hat_tr, _ = _extract_star_sufficient_stats(all_modes, st_base_tr)

    # Geometry & GP prior covariances in JAX.
    u_tr, v_tr, c_tr = exp.u_arcmin[tr_idx], exp.v_arcmin[tr_idx], exp.ccd[tr_idx]
    ul_tr, vl_tr = _ccd_norm_uv(exp.x_px[tr_idx], exp.y_px[tr_idx], exp.layout.ccd_shape_px)
    uv_tgt = exp.layout.pixel_to_uv(target_ccd, target_x_px, target_y_px)
    u_tg, v_tg = uv_tgt[:, 0], uv_tgt[:, 1]
    ul_tg, vl_tg = _ccd_norm_uv(target_x_px, target_y_px, exp.layout.ccd_shape_px)

    # Normalized star flux for brighter-fatter regression (0 for faint galaxies!).
    f_ref = float(np.quantile(f_hat_tr, 0.85))
    f_norm_tr = f_hat_tr / max(f_ref, 1.0)
    if target_flux_for_bf is None:
        f_norm_tgt = np.zeros(n_tgt, dtype=np.float64)
    else:
        f_norm_tgt = np.asarray(target_flux_for_bf, dtype=np.float64) / max(f_ref, 1.0)

    # Initial IRLS weights from pixel chi2 (downweights unresolved binaries cleanly).
    med_c2 = float(np.median(chi2_red))
    mad_c2 = max(1.4826 * float(np.median(np.abs(chi2_red - med_c2))), 0.12)
    z_pix = np.maximum((chi2_red - med_c2) / mad_c2, 0.0)
    w_irls = np.where(z_pix <= huber_k, 1.0, (huber_k / np.maximum(z_pix, 1e-6)) ** 2)

    # Diagonal noise variances from exact pixel Fisher inverse (marginalized over all other modes!).
    cov_mle = np.linalg.inv(info_marg + 1e-10 * np.eye(m_tot)[None, :, :])
    var_pix_diag = np.diagonal(cov_mle, axis1=1, axis2=2)  # (n_tr, m_tot)

    # Mode-by-mode prior scales: (g1, g2) use shape scales, ln_T uses size scales, PCA modes use EB scales.
    pred_modes_tgt = np.zeros((n_tgt, m_tot), dtype=np.float64)
    pred_modes_loo = np.zeros((n_tr, m_tot), dtype=np.float64)
    post_var_tgt = np.zeros((n_tgt, m_tot), dtype=np.float64)
    bf_slopes = np.zeros(m_tot, dtype=np.float64)

    # Precompute spatial GP kernels (Matérn-3/2 matches wind/atmosphere smoothness).
    sc_shape = {"ccd": ccd_rms_shape, "atmosphere": (gp_amp_shape, gp_length_arcmin)}
    sc_size = {"ccd": ccd_rms_size, "atmosphere": (gp_amp_size, gp_length_arcmin)}
    k_tt_shape = _rc2_prior_covariance(
        u_tr, v_tr, c_tr, ul_tr, vl_tr, u_tr, v_tr, c_tr, ul_tr, vl_tr, sc_shape, kernel_kind="matern32"
    )
    k_gt_shape = _rc2_prior_covariance(
        u_tg, v_tg, target_ccd, ul_tg, vl_tg, u_tr, v_tr, c_tr, ul_tr, vl_tr, sc_shape, kernel_kind="matern32"
    )
    k_gg_shape_diag = np.diag(
        _rc2_prior_covariance(
            u_tg, v_tg, target_ccd, ul_tg, vl_tg, u_tg, v_tg, target_ccd, ul_tg, vl_tg, sc_shape, kernel_kind="matern32"
        )
    )

    k_tt_size = _rc2_prior_covariance(
        u_tr, v_tr, c_tr, ul_tr, vl_tr, u_tr, v_tr, c_tr, ul_tr, vl_tr, sc_size, kernel_kind="matern32"
    )
    k_gt_size = _rc2_prior_covariance(
        u_tg, v_tg, target_ccd, ul_tg, vl_tg, u_tr, v_tr, c_tr, ul_tr, vl_tr, sc_size, kernel_kind="matern32"
    )
    k_gg_size_diag = np.diag(
        _rc2_prior_covariance(
            u_tg, v_tg, target_ccd, ul_tg, vl_tg, u_tg, v_tg, target_ccd, ul_tg, vl_tg, sc_size, kernel_kind="matern32"
        )
    )

    # Build a unit-amplitude smooth kernel for PCA modes (scaled by EB excess variance).
    sc_pca_unit = {"ccd": (0.3, 0.15, 0.08), "atmosphere": (1.0, gp_length_arcmin)}
    k_tt_pca_u = _rc2_prior_covariance(
        u_tr, v_tr, c_tr, ul_tr, vl_tr, u_tr, v_tr, c_tr, ul_tr, vl_tr, sc_pca_unit, fp_rms=0.2, kernel_kind="matern32"
    )
    k_gt_pca_u = _rc2_prior_covariance(
        u_tg, v_tg, target_ccd, ul_tg, vl_tg, u_tr, v_tr, c_tr, ul_tr, vl_tr, sc_pca_unit, fp_rms=0.2, kernel_kind="matern32"
    )
    k_gg_pca_u_diag = np.diag(
        _rc2_prior_covariance(
            u_tg, v_tg, target_ccd, ul_tg, vl_tg, u_tg, v_tg, target_ccd, ul_tg, vl_tg, sc_pca_unit, fp_rms=0.2, kernel_kind="matern32"
        )
    )

    # JAX-accelerated Cholesky GP solver with exact closed-form LOO and posterior variance.
    @jax.jit
    def _solve_gp_jax(k_tt, k_gt, k_gg_diag, y_vec, noise_var, f_tr, f_tg, use_bf):
        # Jointly marginalize/estimate a flux-linear brighter-fatter slope + constant mean via GLS!
        n_s = y_vec.shape[0]
        c_mat = k_tt + jnp.diag(noise_var)
        L = jax.scipy.linalg.cho_factor(c_mat, lower=True)
        # Design matrix H = [1, f_tr] for constant offset + flux-linear BF slope.
        H = jnp.stack([jnp.ones(n_s), f_tr], axis=1)
        cinv_y = jax.scipy.linalg.cho_solve(L, y_vec)
        cinv_H = jax.scipy.linalg.cho_solve(L, H)
        gram_h = H.T @ cinv_H + jnp.diag(jnp.array([1e-8, jnp.where(use_bf, 1e-4, 1e8)]))
        beta_h = jnp.linalg.solve(gram_h, H.T @ cinv_y)
        # Subtract mean + BF slope from observations before GP interpolation.
        y_res = y_vec - H @ beta_h
        alpha = jax.scipy.linalg.cho_solve(L, y_res)
        # Target prediction at target flux f_tg (= 0 for faint galaxies!).
        pred_tg = beta_h[0] + beta_h[1] * f_tg + k_gt @ alpha
        # Exact closed-form LOO residuals: y_loo = y - alpha / diag(C^{-1}).
        c_inv_diag = jnp.sum(jax.scipy.linalg.solve_triangular(L[0], jnp.eye(n_s), lower=True) ** 2, axis=0)
        loo_pred = y_vec - alpha / jnp.maximum(c_inv_diag, 1e-30)
        # Exact posterior variance at targets: diag(K_gg - K_gt C^{-1} K_tg) + GLS uncertainty on beta_h.
        v_gt = jax.scipy.linalg.solve_triangular(L[0], k_gt.T, lower=True)
        var_gp = jnp.maximum(k_gg_diag - jnp.sum(v_gt * v_gt, axis=0), 0.0)
        H_tg = jnp.stack([jnp.ones(f_tg.shape[0]), f_tg], axis=1)
        R_tg = H_tg - k_gt @ cinv_H
        var_h = jnp.sum((R_tg @ jnp.linalg.inv(gram_h)) * R_tg, axis=1)
        return pred_tg, loo_pred, var_gp + var_h, beta_h[1]

    # Run IRLS refinement across modes.
    # For (g1, g2, ln_T), interpolate TOTAL PSF field y_total = mod_tr_rel + psi_mle so Stage-B fit noise
    # cancels identically (just like star_field.py), then subtract mod_tgt_rel before warping st_base_tgt!
    y_gp_mat = psi_mle.copy()
    y_gp_mat[:, :3] = mod_tr_rel + psi_mle[:, :3]

    w_curr = w_irls.copy()
    for it in range(max(int(irls_iters), 1)):
        loo_std_res = np.zeros(n_tr, dtype=np.float64)
        for j in range(m_tot):
            if j in (0, 1):
                k_tt, k_gt, k_gg_d = k_tt_shape, k_gt_shape, k_gg_shape_diag
                fl2 = star_floor_shape**2
                use_bf = bool(include_bf_mode and j == 0)  # BF has e1 anisotropy along CCD pixel axis
            elif j == 2:
                k_tt, k_gt, k_gg_d = k_tt_size, k_gt_size, k_gg_size_diag
                fl2 = star_floor_size**2
                use_bf = bool(include_bf_mode)
            else:
                # Empirical Bayes signal variance for PCA wing mode j.
                raw_v = float(np.median((psi_mle[:, j] - np.median(psi_mle[:, j])) ** 2) * 2.198)
                med_nv = float(np.median(var_pix_diag[:, j]))
                sig_v = max(raw_v - med_nv, 1e-7)
                k_tt = sig_v * k_tt_pca_u
                k_gt = sig_v * k_gt_pca_u
                k_gg_d = sig_v * k_gg_pca_u_diag
                fl2 = 0.05 * sig_v
                use_bf = bool(include_bf_mode)

            # Effective noise variance = (pixel CRB variance + irreducible floor) / IRLS weight.
            n_var = (var_pix_diag[:, j] + fl2) / np.maximum(w_curr, 1e-4)
            p_tg, p_loo, v_tg_j, bf_j = _solve_gp_jax(
                jnp.asarray(k_tt),
                jnp.asarray(k_gt),
                jnp.asarray(k_gg_d),
                jnp.asarray(y_gp_mat[:, j]),
                jnp.asarray(n_var),
                jnp.asarray(f_norm_tr),
                jnp.asarray(f_norm_tgt),
                use_bf,
            )
            pred_modes_tgt[:, j] = np.asarray(p_tg, dtype=np.float64)
            pred_modes_loo[:, j] = np.asarray(p_loo, dtype=np.float64)
            post_var_tgt[:, j] = np.asarray(v_tg_j, dtype=np.float64)
            bf_slopes[j] = float(bf_j)
            if j < 3:
                sig_j = np.sqrt(np.maximum(var_pix_diag[:, j] + fl2, 1e-12))
                loo_std_res = np.maximum(loo_std_res, np.abs(y_gp_mat[:, j] - pred_modes_loo[:, j]) / sig_j)

        if it + 1 < int(irls_iters):
            z_comb = np.maximum(z_pix, loo_std_res)
            w_curr = np.where(z_comb <= huber_k, 1.0, (huber_k / np.maximum(z_comb, 1e-6)) ** 2)

    # Convert total-field predictions for (g1, g2, ln_T) to residual deltas against st_base_tgt.
    delta_modes_tgt = pred_modes_tgt.copy()
    delta_modes_tgt[:, :3] = pred_modes_tgt[:, :3] - mod_tgt_rel

    # Reconstruct predicted target stamps at exact sub-pixel phases using per-CCD local derivatives!
    st_out = st_base_tgt.copy()
    for c in np.unique(target_ccd):
        ci = int(c)
        mc = np.flatnonzero(target_ccd == ci)
        d_loc = ccd_shape_derivs.get(ci, base_shape_templates)
        for j in range(3):
            tmpl_sh = stamp_shift_fft(
                np.broadcast_to(d_loc[j], (mc.size, ny, nx)), target_dx_px[mc], target_dy_px[mc]
            )
            st_out[mc] += delta_modes_tgt[mc, j, None, None] * tmpl_sh
    for j in range(3, m_tot):
        tmpl_sh = stamp_shift_fft(
            np.broadcast_to(all_modes[j], (n_tgt, ny, nx)), target_dx_px, target_dy_px
        )
        st_out += delta_modes_tgt[:, j, None, None] * tmpl_sh
    sums = st_out.sum(axis=(1, 2), keepdims=True)
    st_out = st_out / np.where(np.abs(sums) > 1e-12, sums, 1.0)

    return {
        "stamps": st_out,
        "pred_modes_tgt": pred_modes_tgt,
        "pred_modes_loo": pred_modes_loo,
        "psi_mle_train": psi_mle,
        "post_var_tgt": post_var_tgt,  # (n_tgt, 3+K) calibrated posterior variances!
        "bf_slopes": bf_slopes,
        "irls_weights": w_curr,
        "n_pca_modes": pca_modes.shape[0],
        "elapsed_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# 3. jax-pixel-psf Rung 2: Standalone differentiable optical+Moffat+pixel JAX model
# ---------------------------------------------------------------------------


def fit_predict_jax_rung2(
    exp: PixelExposure,
    target_ccd: np.ndarray,
    target_x_px: np.ndarray,
    target_y_px: np.ndarray,
    target_dx_px: np.ndarray,
    target_dy_px: np.ndarray,
    *,
    train_mask: np.ndarray | None = None,
    target_gi_color: np.ndarray | None = None,
    target_flux_for_bf: np.ndarray | None = None,
    n_pca_modes: int = 4,
    include_chromatic: bool = True,
    include_bf_mode: bool = True,
) -> dict[str, Any]:
    """``jax-pixel-psf`` Rung 2: Standalone pixel-level Moffat + Zernike-basis + PCA GP model (no PSFEx).

    Builds the base PSF directly from an exposure-wide fitted Moffat profile (optimizing
    ``FWHM, beta, g1_0, g2_0`` directly on training star pixels in Fourier space with exact
    sub-pixel phase and pixel integration — zero PSFEx dependency!), then jointly fits a
    40-CCD Fisher-optimal pixel-level linear-Gaussian GP over:
    - ``(g1, g2, ln T)`` and Moffat wing kurtosis ``d(1/beta)``,
    - top-``n_pca_modes`` orthogonal residual pixel modes (capturing optical Zernikes &
      core-vs-wing spin-2 4th moments),
    - flux-linear brighter-fatter mode,
    - optional colour ``(g - i)`` chromatic size slope (removing star-to-galaxy colour bias!).
    """
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize

    t0 = time.perf_counter()
    tr_mask = (~exp.is_reserve) if train_mask is None else np.asarray(train_mask, dtype=bool)
    tr_idx = np.flatnonzero(tr_mask)
    n_tr = len(tr_idx)
    n_tgt = len(target_ccd)
    scale = float(exp.config.pixel_scale_arcsec)
    ny, nx = exp.stamps_noisy.shape[1:]
    n_pix = ny * nx

    # Step 1: Fit global exposure-mean Moffat(fwhm, beta, g1, g2) directly to bright training star pixels!
    pad = max(ny + 16, 48)
    if pad % 2 != 0:
        pad += 1
    k1 = 2.0 * np.pi * np.fft.fftfreq(pad, d=scale)
    kx, ky = np.meshgrid(k1, k1, indexing="xy")
    pix_otf = np.sinc(kx * scale / (2.0 * np.pi)) * np.sinc(ky * scale / (2.0 * np.pi))
    c0, half = pad // 2, ny // 2
    sl = slice(c0 - half, c0 - half + ny)

    def _render_moffat_base(fwhm: float, beta: float, g1: float, g2: float) -> np.ndarray:
        inv_d = 1.0 / np.sqrt(max(1.0 - g1 * g1 - g2 * g2, 1e-4))
        kxp = inv_d * ((1.0 + g1) * kx + g2 * ky)
        kyp = inv_d * (g2 * kx + (1.0 - g1) * ky)
        km = np.hypot(kxp, kyp)[None, :, :]
        r_s = _moffat_scale_radius(np.array([[[fwhm]]]), np.array([[[beta]]]))
        otf = _moffat_otf_from_kr(km * r_s, np.array([[[beta]]]))[0] * pix_otf
        im = np.fft.fftshift(np.fft.ifft2(otf).real)[sl, sl]
        im = np.maximum(im, 0.0)
        return im / max(float(im.sum()), 1e-30)

    # Measure SExtractor-equivalent noisy observables strictly from stamps_noisy + badpix.
    obs_r2 = _measure_observed_star_inputs(exp, tr_idx)
    st_tr_obs_r2 = np.asarray(obs_r2["st_bgsub"], dtype=np.float64)
    dx_obs_r2 = np.asarray(obs_r2["dx_px"], dtype=np.float64)
    dy_obs_r2 = np.asarray(obs_r2["dy_px"], dtype=np.float64)
    pvar_obs_r2 = np.asarray(obs_r2["pixel_var"], dtype=np.float64)
    snr_obs_r2 = np.asarray(obs_r2["snr"], dtype=np.float64)
    bad_tr_r2 = exp.badpix[tr_idx]

    yy_r2, xx_r2 = np.mgrid[:ny, :nx]
    xc_r2 = (xx_r2 - 0.5 * (nx - 1)) / float(nx)
    yc_r2 = (yy_r2 - 0.5 * (ny - 1)) / float(ny)

    # Helper to render a batch of sheared/dilated Moffat stamps at exact sub-pixel phases (for relinearization!).
    def _render_moffat_batch(
        fwhm_v: np.ndarray, beta_val: float, g1_v: np.ndarray, g2_v: np.ndarray, dx_v: np.ndarray, dy_v: np.ndarray
    ) -> np.ndarray:
        n_b = len(fwhm_v)
        out_b = np.empty((n_b, ny, nx), dtype=np.float64)
        b_arr = np.full((1, 1, 1), float(beta_val), dtype=np.float64)
        for i0 in range(0, n_b, 128):
            i1 = min(i0 + 128, n_b)
            g1_c = np.clip(g1_v[i0:i1], -0.25, 0.25)
            g2_c = np.clip(g2_v[i0:i1], -0.25, 0.25)
            inv_d = 1.0 / np.sqrt(np.maximum(1.0 - g1_c * g1_c - g2_c * g2_c, 1e-4))
            kxp = (inv_d * (1.0 + g1_c))[:, None, None] * kx[None, :, :] + (inv_d * g2_c)[:, None, None] * ky[None, :, :]
            kyp = (inv_d * g2_c)[:, None, None] * kx[None, :, :] + (inv_d * (1.0 - g1_c))[:, None, None] * ky[None, :, :]
            km = np.hypot(kxp, kyp)
            r_s = _moffat_scale_radius(fwhm_v[i0:i1, None, None], b_arr)
            ph = np.exp(
                -1j * ((dx_v[i0:i1] * scale)[:, None, None] * kx[None, :, :] + (dy_v[i0:i1] * scale)[:, None, None] * ky[None, :, :])
            )
            otf = _moffat_otf_from_kr(km * r_s, b_arr) * pix_otf[None, :, :] * ph
            im = np.fft.fftshift(np.fft.ifft2(otf, axes=(-2, -1)).real, axes=(-2, -1))[:, sl, sl]
            s = im.sum(axis=(1, 2), keepdims=True)
            out_b[i0:i1] = im / np.where(np.abs(s) > 1e-12, s, 1.0)
        return out_b

    # Stack centered median bright training star stamp to fit global Moffat parameters rapidly.
    bright_sel = snr_obs_r2 >= np.quantile(snr_obs_r2, 0.5)
    b_local = np.flatnonzero(bright_sel)
    st_b_cent = stamp_shift_fft(st_tr_obs_r2[b_local], -dx_obs_r2[b_local], -dy_obs_r2[b_local])
    mid = ny // 2
    f_b = np.maximum(np.sum(st_b_cent[:, mid - 6 : mid + 7, mid - 6 : mid + 7], axis=(1, 2)), 1.0)
    stack_med = np.median(st_b_cent / f_b[:, None, None], axis=0)
    stack_med /= max(float(stack_med.sum()), 1e-30)

    def _loss_moffat(theta: np.ndarray) -> float:
        fw = float(np.exp(np.clip(theta[0], np.log(0.35), np.log(1.6))))
        bt = float(1.5 + np.exp(np.clip(theta[1], -2.0, 2.5)))
        g1 = float(np.clip(theta[2], -0.2, 0.2))
        g2 = float(np.clip(theta[3], -0.2, 0.2))
        m = _render_moffat_base(fw, bt, g1, g2)
        return float(np.sum((m - stack_med) ** 2))

    opt = minimize(_loss_moffat, np.array([np.log(0.72), np.log(2.0), 0.0, 0.0]), method="Nelder-Mead")
    fwhm_fit = float(np.exp(np.clip(opt.x[0], np.log(0.35), np.log(1.6))))
    beta_fit = float(1.5 + np.exp(np.clip(opt.x[1], -2.0, 2.5)))
    g1_fit = float(np.clip(opt.x[2], -0.2, 0.2))
    g2_fit = float(np.clip(opt.x[3], -0.2, 0.2))
    base_centered = _render_moffat_base(fwhm_fit, beta_fit, g1_fit, g2_fit)

    # Exact derivatives of base Moffat: (g1, g2, ln_T, d_beta_wing) + (flux, dx, dy).
    d_base = _spectral_stamp_derivatives(base_centered, scale)
    eps_b = 0.05
    d_beta = (_render_moffat_base(fwhm_fit, beta_fit + eps_b, g1_fit, g2_fit) - _render_moffat_base(fwhm_fit, max(beta_fit - eps_b, 1.8), g1_fit, g2_fit)) / (
        2.0 * eps_b
    )
    # Orthogonalize d_beta against (S0, dS/dlnT) so it is pure radial kurtosis!
    v_s0 = base_centered.ravel()
    v_dt = d_base["ln_T"].ravel()
    q_rad, _ = np.linalg.qr(np.column_stack([v_s0, v_dt]))
    db_orth = d_beta.ravel() - q_rad @ (q_rad.T @ d_beta.ravel())
    db_orth = db_orth / max(float(np.linalg.norm(db_orth)), 1e-12) * float(np.linalg.norm(v_dt))
    d_beta_tmpl = db_orth.reshape(ny, nx)

    shape4 = np.stack([d_base["g1"], d_base["g2"], d_base["ln_T"], d_beta_tmpl], axis=0)
    nuis3 = np.stack([d_base["flux"], d_base["dx"], d_base["dy"]], axis=0)

    # 1-pass focal-plane Gauss-Newton relinearization: fit smooth deg-4 focal-plane (g1, g2, ln_T)
    # from the training stars and render a locally sheared/dilated Moffat base at every star & target
    # (eliminating O(|g|^2) Taylor linearization bias at focal-plane corners while keeping 0 PSFEx dependency!).
    u_tr, v_tr, c_tr = exp.u_arcmin[tr_idx], exp.v_arcmin[tr_idx], exp.ccd[tr_idx]
    uv_tgt = exp.layout.pixel_to_uv(target_ccd, target_x_px, target_y_px)
    u_tg, v_tg = uv_tgt[:, 0], uv_tgt[:, 1]
    a_fp4_tr = _fp_poly_basis(u_tr, v_tr, degree=4)
    a_fp4_tg = _fp_poly_basis(u_tg, v_tg, degree=4)

    # Quick initial HSM moments on background-subtracted stars for smooth deg-4 relinearization only.
    hm_tr0 = exp.star_noisy_hsm if (exp.star_noisy_hsm and "g1" in exp.star_noisy_hsm) else measure_higher_moments_batch(st_tr_obs_r2, scale, badpix=bad_tr_r2)
    g1_tr0 = hm_tr0["g1"][tr_idx] if (exp.star_noisy_hsm and "g1" in exp.star_noisy_hsm) else hm_tr0["g1"]
    g2_tr0 = hm_tr0["g2"][tr_idx] if (exp.star_noisy_hsm and "g1" in exp.star_noisy_hsm) else hm_tr0["g2"]
    t_tr0 = hm_tr0["T"][tr_idx] if (exp.star_noisy_hsm and "g1" in exp.star_noisy_hsm) else hm_tr0["T"]
    ok_init = np.isfinite(g1_tr0) & np.isfinite(g2_tr0) & np.isfinite(t_tr0) & (t_tr0 > 0.0)
    if int(ok_init.sum()) >= 30:
        t_med0 = float(np.median(t_tr0[ok_init]))
        w_init = np.minimum(snr_obs_r2[ok_init], 200.0) ** 2
        y_init = np.column_stack([g1_tr0[ok_init], g2_tr0[ok_init], np.log(np.clip(t_tr0[ok_init] / t_med0, 0.5, 2.0))])
        # Weighted deg-4 ridge regression.
        aw = a_fp4_tr[ok_init] * np.sqrt(w_init)[:, None]
        yw = y_init * np.sqrt(w_init)[:, None]
        coef4 = np.linalg.solve(aw.T @ aw + 1e-2 * np.eye(aw.shape[1]), aw.T @ yw)
        fp_tr = a_fp4_tr @ coef4
        fp_tg = a_fp4_tg @ coef4
    else:
        fp_tr = np.zeros((n_tr, 3), dtype=np.float64)
        fp_tg = np.zeros((n_tgt, 3), dtype=np.float64)

    st_base_tr = _render_moffat_batch(
        fwhm_fit * np.exp(0.5 * np.clip(fp_tr[:, 2], -0.4, 0.4)),
        beta_fit,
        np.clip(fp_tr[:, 0], -0.18, 0.18),
        np.clip(fp_tr[:, 1], -0.18, 0.18),
        dx_obs_r2,
        dy_obs_r2,
    )
    st_base_tgt = _render_moffat_batch(
        fwhm_fit * np.exp(0.5 * np.clip(fp_tg[:, 2], -0.4, 0.4)),
        beta_fit,
        np.clip(fp_tg[:, 0], -0.18, 0.18),
        np.clip(fp_tg[:, 1], -0.18, 0.18),
        target_dx_px,
        target_dy_px,
    )

    def _schur_stats(modes_c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        m_dim = modes_c.shape[0]
        dx_t, dy_t = dx_obs_r2, dy_obs_r2
        j_psi = np.empty((n_tr, n_pix, m_dim), dtype=np.float64)
        for mi in range(m_dim):
            j_psi[:, :, mi] = stamp_shift_fft(np.broadcast_to(modes_c[mi], (n_tr, ny, nx)), dx_t, dy_t).reshape(n_tr, n_pix)
        # Marginalize (flux, dx, dy, sky_b0, sky_bx, sky_by).
        j_eta = np.empty((n_tr, n_pix, 6), dtype=np.float64)
        j_eta[:, :, 0] = st_base_tr.reshape(n_tr, n_pix)
        for ki in (1, 2):
            j_eta[:, :, ki] = stamp_shift_fft(np.broadcast_to(nuis3[ki], (n_tr, ny, nx)), dx_t, dy_t).reshape(n_tr, n_pix)
        j_eta[:, :, 3] = 1.0 / float(n_pix)
        j_eta[:, :, 4] = (xc_r2.ravel() / float(n_pix))[None, :]
        j_eta[:, :, 5] = (yc_r2.ravel() / float(n_pix))[None, :]

        y_obs = st_tr_obs_r2.reshape(n_tr, n_pix)
        v_pix = np.maximum(pvar_obs_r2.reshape(n_tr, n_pix), 1e-12)
        mask_ok = (~bad_tr_r2).reshape(n_tr, n_pix)
        inv_v = np.where(mask_ok, 1.0 / v_pix, 0.0)
        s0 = st_base_tr.reshape(n_tr, n_pix)
        f_hat = np.maximum(np.sum(inv_v * s0 * y_obs, axis=1) / np.maximum(np.sum(inv_v * s0 * s0, axis=1), 1e-30), 1.0)
        r_pix = y_obs / f_hat[:, None] - s0
        w_pix = (f_hat[:, None] ** 2) * inv_v

        wj_p = w_pix[:, :, None] * j_psi
        wj_e = w_pix[:, :, None] * j_eta
        f_pp = np.einsum("npa,npb->nab", j_psi, wj_p)
        f_pe = np.einsum("npa,npb->nab", j_psi, wj_e)
        f_ee = np.einsum("npa,npb->nab", j_eta, wj_e) + 1e-12 * np.eye(6)[None, :, :]
        b_p = np.einsum("npa,np->na", wj_p, r_pix)
        b_e = np.einsum("npa,np->na", wj_e, r_pix)
        sol_ep = np.linalg.solve(f_ee, np.swapaxes(f_pe, 1, 2))
        sol_be = np.linalg.solve(f_ee, b_e[:, :, None])[:, :, 0]
        info_m = 0.5 * (f_pp - np.einsum("nab,nbc->nac", f_pe, sol_ep))
        info_m = info_m + np.swapaxes(info_m, 1, 2)
        score_m = b_p - np.einsum("nab,nb->na", f_pe, sol_be)
        psi_hat = np.linalg.solve(info_m + 1e-10 * np.eye(m_dim)[None, :, :], score_m[:, :, None])[:, :, 0]
        eta_hat = sol_be - np.einsum("nab,nb->na", sol_ep, psi_hat)
        res_a = r_pix - np.einsum("npa,na->np", j_psi, psi_hat) - np.einsum("npa,na->np", j_eta, eta_hat)
        chi2_r = np.sum(w_pix * (res_a**2), axis=1) / np.maximum(np.sum(mask_ok, axis=1) - m_dim - 6, 1)
        return psi_hat, info_m, chi2_r, f_hat, res_a.reshape(n_tr, ny, nx)

    # Pass 1: extract (g1, g2, ln_T, beta_wing) and learn top-K PCA residual modes.
    _, _, chi2_1, f_hat_tr, res_pix = _schur_stats(shape4)
    pca_modes = np.zeros((0, ny, nx), dtype=np.float64)
    if int(n_pca_modes) > 0:
        med_c = float(np.median(chi2_1))
        mad_c = max(1.4826 * float(np.median(np.abs(chi2_1 - med_c))), 0.15)
        ok_p = (chi2_1 < med_c + 3.0 * mad_c) & (snr_obs_r2 > np.quantile(snr_obs_r2, 0.35))
        if int(ok_p.sum()) >= max(20, int(n_pca_modes) + 5):
            rc = stamp_shift_fft(res_pix[ok_p], -dx_obs_r2[ok_p], -dy_obs_r2[ok_p])
            yy, xx = np.mgrid[:ny, :nx]
            win = np.exp(-0.5 * (np.hypot(xx - 0.5 * (nx - 1), yy - 0.5 * (ny - 1)) / 6.0) ** 4)
            rm = (rc * win[None, :, :]).reshape(int(ok_p.sum()), n_pix)
            basis7 = np.vstack([nuis3.reshape(3, n_pix), shape4.reshape(4, n_pix)])
            q7, _ = np.linalg.qr(basis7.T)
            rm_o = rm - (rm @ q7) @ q7.T
            sw = np.minimum(snr_obs_r2[ok_p], 250.0)
            _, _, vt = np.linalg.svd(rm_o * sw[:, None], full_matrices=False)
            ref_nrm = float(np.linalg.norm(d_base["ln_T"]))
            mc_list = []
            for ki in range(min(int(n_pca_modes), vt.shape[0])):
                vi = vt[ki] - q7 @ (q7.T @ vt[ki])
                nrm = float(np.linalg.norm(vi))
                if nrm > 1e-12:
                    mc_list.append((vi / nrm * ref_nrm).reshape(ny, nx))
            if mc_list:
                pca_modes = np.stack(mc_list, axis=0)

    all_modes = np.concatenate([shape4, pca_modes], axis=0)
    m_tot = all_modes.shape[0]
    psi_mle, info_m, chi2_r, f_hat_tr, _ = _schur_stats(all_modes)
    cov_mle = np.linalg.inv(info_m + 1e-10 * np.eye(m_tot)[None, :, :])
    var_pix = np.diagonal(cov_mle, axis1=1, axis2=2)

    # Spatial GP + GLS for flux-linear BF + colour (g-i) chromatic slope!
    u_tr, v_tr, c_tr = exp.u_arcmin[tr_idx], exp.v_arcmin[tr_idx], exp.ccd[tr_idx]
    ul_tr, vl_tr = _ccd_norm_uv(exp.x_px[tr_idx], exp.y_px[tr_idx], exp.layout.ccd_shape_px)
    uv_tgt = exp.layout.pixel_to_uv(target_ccd, target_x_px, target_y_px)
    u_tg, v_tg = uv_tgt[:, 0], uv_tgt[:, 1]
    ul_tg, vl_tg = _ccd_norm_uv(target_x_px, target_y_px, exp.layout.ccd_shape_px)

    f_ref = float(np.quantile(f_hat_tr, 0.85))
    f_tr = f_hat_tr / max(f_ref, 1.0)
    f_tg = np.zeros(n_tgt) if target_flux_for_bf is None else np.asarray(target_flux_for_bf, dtype=np.float64) / max(f_ref, 1.0)
    gi_mean = float(np.mean(exp.gi_color[tr_idx]))
    gi_tr = exp.gi_color[tr_idx] - gi_mean
    gi_tg = np.zeros(n_tgt) if target_gi_color is None else (np.asarray(target_gi_color, dtype=np.float64) - gi_mean)

    med_c = float(np.median(chi2_r))
    mad_c = max(1.4826 * float(np.median(np.abs(chi2_r - med_c))), 0.12)
    z_p = np.maximum((chi2_r - med_c) / mad_c, 0.0)
    w_irls = np.where(z_p <= 2.5, 1.0, (2.5 / np.maximum(z_p, 1e-6)) ** 2)

    # Use calibrated sky-prior scales and total-field GP (adding fp_tr back so deg-4 relinearization cancels!).
    sc_sh = {"ccd": (0.00048, 0.00019, 0.00007), "atmosphere": (0.0035, 2.77)}
    sc_sz = {"ccd": (0.0050, 0.0020, 0.0008), "atmosphere": (0.0062, 2.77)}
    k_tt_sh = _rc2_prior_covariance(u_tr, v_tr, c_tr, ul_tr, vl_tr, u_tr, v_tr, c_tr, ul_tr, vl_tr, sc_sh, kernel_kind="matern32")
    k_gt_sh = _rc2_prior_covariance(u_tg, v_tg, target_ccd, ul_tg, vl_tg, u_tr, v_tr, c_tr, ul_tr, vl_tr, sc_sh, kernel_kind="matern32")
    k_gg_sh = np.diag(_rc2_prior_covariance(u_tg, v_tg, target_ccd, ul_tg, vl_tg, u_tg, v_tg, target_ccd, ul_tg, vl_tg, sc_sh, kernel_kind="matern32"))

    k_tt_sz = _rc2_prior_covariance(u_tr, v_tr, c_tr, ul_tr, vl_tr, u_tr, v_tr, c_tr, ul_tr, vl_tr, sc_sz, kernel_kind="matern32")
    k_gt_sz = _rc2_prior_covariance(u_tg, v_tg, target_ccd, ul_tg, vl_tg, u_tr, v_tr, c_tr, ul_tr, vl_tr, sc_sz, kernel_kind="matern32")
    k_gg_sz = np.diag(_rc2_prior_covariance(u_tg, v_tg, target_ccd, ul_tg, vl_tg, u_tg, v_tg, target_ccd, ul_tg, vl_tg, sc_sz, kernel_kind="matern32"))

    sc_u = {"ccd": (0.3, 0.15, 0.08), "atmosphere": (1.0, 6.0)}
    k_tt_u = _rc2_prior_covariance(u_tr, v_tr, c_tr, ul_tr, vl_tr, u_tr, v_tr, c_tr, ul_tr, vl_tr, sc_u, fp_rms=0.2, kernel_kind="matern32")
    k_gt_u = _rc2_prior_covariance(u_tg, v_tg, target_ccd, ul_tg, vl_tg, u_tr, v_tr, c_tr, ul_tr, vl_tr, sc_u, fp_rms=0.2, kernel_kind="matern32")
    k_gg_u = np.diag(_rc2_prior_covariance(u_tg, v_tg, target_ccd, ul_tg, vl_tg, u_tg, v_tg, target_ccd, ul_tg, vl_tg, sc_u, fp_rms=0.2, kernel_kind="matern32"))

    @jax.jit
    def _solve_r2(k_tt, k_gt, k_gg_d, y_v, n_v, f_x, f_t, g_x, g_t, u_x, v_x, u_t, v_t, use_bf, use_chr):
        n_s = y_v.shape[0]
        c_m = k_tt + jnp.diag(n_v)
        L = jax.scipy.linalg.cho_factor(c_m, lower=True)
        # Design H = [1, flux (BF), gi, gi*u, gi*v (chromatic size + focal-plane wedge)]
        H = jnp.stack([jnp.ones(n_s), f_x, g_x, g_x * u_x, g_x * v_x], axis=1)
        H_tg = jnp.stack([jnp.ones(f_t.shape[0]), f_t, g_t, g_t * u_t, g_t * v_t], axis=1)
        cinv_y = jax.scipy.linalg.cho_solve(L, y_v)
        cinv_H = jax.scipy.linalg.cho_solve(L, H)
        reg = jnp.array(
            [
                1e-8,
                jnp.where(use_bf, 1e-4, 1e8),
                jnp.where(use_chr, 1e-4, 1e8),
                jnp.where(use_chr, 1e-2, 1e8),
                jnp.where(use_chr, 1e-2, 1e8),
            ]
        )
        gram = H.T @ cinv_H + jnp.diag(reg)
        beta = jnp.linalg.solve(gram, H.T @ cinv_y)
        alpha = jax.scipy.linalg.cho_solve(L, y_v - H @ beta)
        pred = H_tg @ beta + k_gt @ alpha
        v_gt = jax.scipy.linalg.solve_triangular(L[0], k_gt.T, lower=True)
        var_gp = jnp.maximum(k_gg_d - jnp.sum(v_gt * v_gt, axis=0), 0.0)
        R_tg = H_tg - k_gt @ cinv_H
        var_h = jnp.sum((R_tg @ jnp.linalg.inv(gram)) * R_tg, axis=1)
        return pred, var_gp + var_h, beta

    u_tr_s, v_tr_s = u_tr / 36.0, v_tr / 36.0
    u_tg_s, v_tg_s = u_tg / 36.0, v_tg / 36.0

    y_r2_tot = psi_mle.copy()
    y_r2_tot[:, :3] = fp_tr + psi_mle[:, :3]

    pred_m = np.zeros((n_tgt, m_tot), dtype=np.float64)
    post_v = np.zeros((n_tgt, m_tot), dtype=np.float64)
    chrom_beta_size = np.zeros(5, dtype=np.float64)
    for j in range(m_tot):
        if j in (0, 1):
            kt, kg, kd = k_tt_sh, k_gt_sh, k_gg_sh
            fl2 = 0.0019**2
            ubf, uchr = bool(include_bf_mode and j == 0), False
        elif j == 2:
            kt, kg, kd = k_tt_sz, k_gt_sz, k_gg_sz
            fl2 = 0.0100**2
            ubf, uchr = bool(include_bf_mode), bool(include_chromatic)
        else:
            rv = float(np.median((psi_mle[:, j] - np.median(psi_mle[:, j])) ** 2) * 2.198)
            sv = max(rv - float(np.median(var_pix[:, j])), 1e-7)
            kt, kg, kd = sv * k_tt_u, sv * k_gt_u, sv * k_gg_u
            fl2 = 0.05 * sv
            ubf, uchr = bool(include_bf_mode), False

        nv = (var_pix[:, j] + fl2) / np.maximum(w_irls, 1e-4)
        pm, pv, bt = _solve_r2(
            jnp.asarray(kt),
            jnp.asarray(kg),
            jnp.asarray(kd),
            jnp.asarray(y_r2_tot[:, j]),
            jnp.asarray(nv),
            jnp.asarray(f_tr),
            jnp.asarray(f_tg),
            jnp.asarray(gi_tr),
            jnp.asarray(gi_tg),
            jnp.asarray(u_tr_s),
            jnp.asarray(v_tr_s),
            jnp.asarray(u_tg_s),
            jnp.asarray(v_tg_s),
            ubf,
            uchr,
        )
        pred_m[:, j] = np.asarray(pm, dtype=np.float64)
        post_v[:, j] = np.asarray(pv, dtype=np.float64)
        if j == 2:
            chrom_beta_size = np.asarray(bt, dtype=np.float64)

    delta_r2 = pred_m.copy()
    delta_r2[:, :3] = pred_m[:, :3] - fp_tg

    st_out = st_base_tgt.copy()
    for j in range(m_tot):
        tmpl_sh = stamp_shift_fft(np.broadcast_to(all_modes[j], (n_tgt, ny, nx)), target_dx_px, target_dy_px)
        st_out += delta_r2[:, j, None, None] * tmpl_sh
    sums = st_out.sum(axis=(1, 2), keepdims=True)
    st_out = st_out / np.where(np.abs(sums) > 1e-12, sums, 1.0)

    return {
        "stamps": st_out,
        "global_moffat": {"fwhm": fwhm_fit, "beta": beta_fit, "g1": g1_fit, "g2": g2_fit},
        "pred_modes_tgt": pred_m,
        "post_var_tgt": post_v,
        "size_gls_beta": chrom_beta_size,
        "elapsed_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# 4. External Oracles: real Piff (PixelGrid + BasisPoly) & WaveDiff-style optical oracle
# ---------------------------------------------------------------------------


def fit_predict_piff_oracle(
    exp: PixelExposure,
    target_ccd: np.ndarray,
    target_x_px: np.ndarray,
    target_y_px: np.ndarray,
    target_dx_px: np.ndarray,
    target_dy_px: np.ndarray,
    *,
    train_mask: np.ndarray | None = None,
    model_scale_factor: float = 1.0,
    model_size: int = 21,
    poly_order: int = 2,
    max_iter: int = 8,
    centered: bool = False,
) -> dict[str, Any]:
    """Fit real ``piff.SimplePSF(PixelGrid, BasisPolynomial)`` per CCD on simulated star stamps."""
    import galsim
    import piff

    t0 = time.perf_counter()
    tr_mask = (~exp.is_reserve) if train_mask is None else np.asarray(train_mask, dtype=bool)
    tr_idx = np.flatnonzero(tr_mask)
    scale = float(exp.config.pixel_scale_arcsec)
    ny, nx = exp.stamps_noisy.shape[1:]
    n_tgt = len(target_ccd)
    wcs = galsim.PixelScale(scale)

    # Measure SExtractor-equivalent noisy observables strictly from stamps_noisy + badpix (zero truth access).
    obs_p = _measure_observed_star_inputs(exp, tr_idx)
    st_obs_p = np.asarray(obs_p["st_bgsub"], dtype=np.float64)
    dx_obs_p = np.asarray(obs_p["dx_px"], dtype=np.float64)
    dy_obs_p = np.asarray(obs_p["dy_px"], dtype=np.float64)
    pvar_obs_p = np.asarray(obs_p["pixel_var"], dtype=np.float64)
    fallback_stamp = np.asarray(obs_p["median_template"], dtype=np.float64)

    st_out = np.zeros((n_tgt, ny, nx), dtype=np.float64)
    n_ok_ccds = 0
    n_failed_ccds = 0

    for c in np.unique(target_ccd):
        ci = int(c)
        mt = np.flatnonzero(target_ccd == ci)
        mc_loc = np.flatnonzero(exp.ccd[tr_idx] == ci)
        if mc_loc.size < 8:
            st_out[mt] = stamp_shift_fft(
                np.broadcast_to(fallback_stamp, (mt.size, ny, nx)), target_dx_px[mt], target_dy_px[mt]
            )
            continue

        # Build Piff stars with outer-annulus sky subtraction & smooth observed per-pixel inverse variance.
        stars = []
        for loc_i in mc_loc:
            idx_s = int(tr_idx[loc_i])
            arr = np.ascontiguousarray(st_obs_p[loc_i], dtype=np.float64)
            w_arr = np.where(exp.badpix[idx_s], 0.0, 1.0 / np.maximum(pvar_obs_p[loc_i], 1e-12))
            x_star = float(exp.x_px[idx_s])
            y_star = float(exp.y_px[idx_s])
            x0 = int(np.floor(x_star)) - nx // 2
            y0 = int(np.floor(y_star)) - ny // 2
            im = galsim.Image(arr, xmin=x0, ymin=y0, wcs=wcs)
            w_im = galsim.Image(w_arr, xmin=x0, ymin=y0, wcs=wcs)
            pos = galsim.PositionD(im.true_center.x + float(dx_obs_p[loc_i]), im.true_center.y + float(dy_obs_p[loc_i]))
            stars.append(piff.Star(piff.StarData(im, pos, weight=w_im), None))

        try:
            psf = piff.SimplePSF(
                piff.PixelGrid(
                    scale * float(model_scale_factor),
                    int(model_size),
                    interp=piff.Lanczos(7),
                    centered=bool(centered),
                ),
                piff.BasisPolynomial(int(poly_order)),
                outliers=[piff.ChisqOutliers(nsigma=3.5, max_remove=max(1, mc_loc.size // 10))],
                max_iter=int(max_iter),
            )
            psf.fit(stars, {0: wcs}, None)
            n_ok_ccds += 1
            for ti in mt:
                im_buf = galsim.Image(nx, ny, wcs=wcs)
                ctr = (im_buf.true_center.x + float(target_dx_px[ti]), im_buf.true_center.y + float(target_dy_px[ti]))
                im_d = psf.draw(
                    float(target_x_px[ti]),
                    float(target_y_px[ti]),
                    chipnum=0,
                    image=im_buf,
                    center=ctr,
                ).array.astype(np.float64)
                s_tot = float(im_d.sum())
                st_out[ti] = im_d / s_tot if abs(s_tot) > 1e-12 else fallback_stamp
        except Exception:
            n_failed_ccds += 1
            st_out[mt] = stamp_shift_fft(
                np.broadcast_to(fallback_stamp, (mt.size, ny, nx)), target_dx_px[mt], target_dy_px[mt]
            )

    return {
        "stamps": st_out,
        "n_ok_ccds": n_ok_ccds,
        "n_failed_ccds": n_failed_ccds,
        "elapsed_s": time.perf_counter() - t0,
    }


def fit_predict_wavediff_oracle(
    exp: PixelExposure,
    target_ccd: np.ndarray,
    target_x_px: np.ndarray,
    target_y_px: np.ndarray,
    target_dx_px: np.ndarray,
    target_dy_px: np.ndarray,
    *,
    train_mask: np.ndarray | None = None,
    n_pupil: int = 64,
    include_nonparam_residual: bool = True,
) -> dict[str, Any]:
    """WaveDiff-inspired pupil-plane Zernike wavefront + atmospheric Moffat (+ pixel residual) oracle.

    Pools 14 global focal-plane optical Zernike wavefront + Moffat parameters ($Z_4$–$Z_{11}$,
    focal-plane degree-2 polynomial) jointly across all 40 CCDs of the exposure via
    pupil-plane Fourier optics convolved with an atmospheric Moffat kernel, optionally
    followed by a cross-CCD nonparametric pixel residual GP (testing whether wavefront
    pooling beats direct pixel models on 0.7" ground-based sky).
    """
    from scipy.optimize import least_squares

    t0 = time.perf_counter()
    tr_mask = (~exp.is_reserve) if train_mask is None else np.asarray(train_mask, dtype=bool)
    tr_idx = np.flatnonzero(tr_mask)
    n_tr = len(tr_idx)
    n_tgt = len(target_ccd)
    scale = float(exp.config.pixel_scale_arcsec)
    ny, nx = exp.stamps_noisy.shape[1:]
    pad = max(ny + 16, 48)
    if pad % 2 != 0:
        pad += 1
    k1 = 2.0 * np.pi * np.fft.fftfreq(pad, d=scale)
    kx, ky = np.meshgrid(k1, k1, indexing="xy")
    pix_otf = np.sinc(kx * scale / (2.0 * np.pi)) * np.sinc(ky * scale / (2.0 * np.pi))
    c0, half = pad // 2, ny // 2
    sl = slice(c0 - half, c0 - half + ny)
    rf = float(exp.config.site.fov_deg * 0.5 * 3600.0)

    # Measure SExtractor-equivalent noisy observables strictly from stamps_noisy + badpix.
    obs_w = _measure_observed_star_inputs(exp, tr_idx)
    st_tr_obs_w = np.asarray(obs_w["st_bgsub"], dtype=np.float64)
    dx_obs_w = np.asarray(obs_w["dx_px"], dtype=np.float64)
    dy_obs_w = np.asarray(obs_w["dy_px"], dtype=np.float64)
    pvar_obs_w = np.asarray(obs_w["pixel_var"], dtype=np.float64)
    snr_obs_w = np.asarray(obs_w["snr"], dtype=np.float64)
    bad_tr_w = exp.badpix[tr_idx]

    yy_w, xx_w = np.mgrid[:ny, :nx]
    xc_w = (xx_w - 0.5 * (nx - 1)) / float(nx)
    yc_w = (yy_w - 0.5 * (ny - 1)) / float(ny)

    order = np.argsort(-snr_obs_w)
    sub_local = order[: min(80, n_tr)]
    s_idx = tr_idx[sub_local]
    u_s = exp.u_arcmin[s_idx] * 60.0 / rf
    v_s = exp.v_arcmin[s_idx] * 60.0 / rf
    st_s = stamp_shift_fft(st_tr_obs_w[sub_local], -dx_obs_w[sub_local], -dy_obs_w[sub_local])
    mid = ny // 2
    f_s = np.maximum(np.sum(st_s[:, mid - 6 : mid + 7, mid - 6 : mid + 7], axis=(1, 2)), 1.0)
    y_s = st_s / f_s[:, None, None]
    sw_s = np.minimum(snr_obs_w[sub_local], 200.0) / 100.0

    # Parameter vector (14 params):
    # [log_fwhm, log_beta_m15, g1_atm, g2_atm, z4_0, z4_x, z4_y, z4_r2, z5_0, z6_0, z_astig_f, z_coma_f, z11_0, z11_r2]
    def _zern_from_theta(th: np.ndarray, ux: np.ndarray, vy: np.ndarray) -> np.ndarray:
        r2 = ux * ux + vy * vy
        z = np.zeros((len(ux), 14), dtype=np.float64)
        z[:, 4] = th[4] + th[5] * ux + th[6] * vy + th[7] * r2
        z[:, 5] = th[8] + th[10] * 2.0 * ux * vy
        z[:, 6] = th[9] + th[10] * (ux * ux - vy * vy)
        z[:, 7] = th[11] * vy
        z[:, 8] = th[11] * ux
        z[:, 11] = th[12] + th[13] * r2
        return z

    def _render_wd(th: np.ndarray, ux: np.ndarray, vy: np.ndarray) -> np.ndarray:
        fw = float(np.exp(np.clip(th[0], np.log(0.4), np.log(1.4))))
        bt = float(1.5 + np.exp(np.clip(th[1], -1.5, 2.2)))
        g1 = float(np.clip(th[2], -0.2, 0.2))
        g2 = float(np.clip(th[3], -0.2, 0.2))
        z = _zern_from_theta(th, ux, vy)
        otf_o = pupil_optical_otf(z, kx, ky, site=exp.config.site, n_pupil=int(n_pupil))
        inv_d = 1.0 / np.sqrt(max(1.0 - g1 * g1 - g2 * g2, 1e-4))
        kxp = inv_d * ((1.0 + g1) * kx + g2 * ky)
        kyp = inv_d * (g2 * kx + (1.0 - g1) * ky)
        km = np.hypot(kxp, kyp)[None, :, :]
        r_s = _moffat_scale_radius(np.array([[[fw]]]), np.array([[[bt]]]))
        otf_a = _moffat_otf_from_kr(km * r_s, np.array([[[bt]]]))[0] * pix_otf
        im = np.fft.fftshift(np.fft.ifft2(otf_o * otf_a[None, :, :], axes=(-2, -1)).real, axes=(-2, -1))[:, sl, sl]
        im = np.maximum(im, 0.0)
        s = im.sum(axis=(1, 2), keepdims=True)
        return im / np.where(s > 0.0, s, 1.0)

    # Evaluate residual on central 17x17 core for fast converged WaveDiff wavefront optimization.
    c_sl = slice(mid - 8, mid + 9)

    def _res_wd(th: np.ndarray) -> np.ndarray:
        pred = _render_wd(th, u_s, v_s)
        diff = (pred[:, c_sl, c_sl] - y_s[:, c_sl, c_sl]) * sw_s[:, None, None]
        # Weak physical regularization matched to unit-sum pixel residual scale (~1e-3).
        prior = th[4:] * 1e-3
        return np.concatenate([diff.ravel(), prior])

    th0 = np.array([np.log(0.70), np.log(2.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.08, 0.02, 0.02, 0.20, 0.10, 0.05, 0.02])
    lsq = least_squares(_res_wd, th0, method="trf", max_nfev=260, xtol=1e-4, ftol=1e-4)
    th_fit = lsq.x

    # Render parametric WaveDiff optical+Moffat base at targets.
    uv_tgt = exp.layout.pixel_to_uv(target_ccd, target_x_px, target_y_px)
    st_wd_tgt = stamp_shift_fft(
        _render_wd(th_fit, uv_tgt[:, 0] * 60.0 / rf, uv_tgt[:, 1] * 60.0 / rf), target_dx_px, target_dy_px
    )
    if not include_nonparam_residual:
        return {"stamps": st_wd_tgt, "theta": th_fit, "elapsed_s": time.perf_counter() - t0}

    # Add WaveDiff-style nonparametric cross-CCD pixel residual layer with local sky marginalization.
    st_wd_tr = stamp_shift_fft(
        _render_wd(th_fit, exp.u_arcmin[tr_idx] * 60.0 / rf, exp.v_arcmin[tr_idx] * 60.0 / rf),
        dx_obs_w,
        dy_obs_w,
    )
    mean_wd = np.mean(st_wd_tr, axis=0)
    d_wd = _spectral_stamp_derivatives(mean_wd, scale)
    modes3 = np.stack([d_wd["g1"], d_wd["g2"], d_wd["ln_T"]], axis=0)
    nuis3 = np.stack([d_wd["flux"], d_wd["dx"], d_wd["dy"]], axis=0)
    n_pix = ny * nx

    j_psi = np.empty((n_tr, n_pix, 3), dtype=np.float64)
    j_eta = np.empty((n_tr, n_pix, 6), dtype=np.float64)
    for k in range(3):
        j_psi[:, :, k] = stamp_shift_fft(np.broadcast_to(modes3[k], (n_tr, ny, nx)), dx_obs_w, dy_obs_w).reshape(n_tr, n_pix)
    j_eta[:, :, 0] = st_wd_tr.reshape(n_tr, n_pix)
    for k in (1, 2):
        j_eta[:, :, k] = stamp_shift_fft(np.broadcast_to(nuis3[k], (n_tr, ny, nx)), dx_obs_w, dy_obs_w).reshape(n_tr, n_pix)
    j_eta[:, :, 3] = 1.0 / float(n_pix)
    j_eta[:, :, 4] = (xc_w.ravel() / float(n_pix))[None, :]
    j_eta[:, :, 5] = (yc_w.ravel() / float(n_pix))[None, :]

    y_obs = st_tr_obs_w.reshape(n_tr, n_pix)
    inv_v = np.where(~bad_tr_w.reshape(n_tr, n_pix), 1.0 / np.maximum(pvar_obs_w.reshape(n_tr, n_pix), 1e-12), 0.0)
    s0 = st_wd_tr.reshape(n_tr, n_pix)
    f_hat = np.maximum(np.sum(inv_v * s0 * y_obs, axis=1) / np.maximum(np.sum(inv_v * s0 * s0, axis=1), 1e-30), 1.0)
    r_pix = y_obs / f_hat[:, None] - s0
    w_pix = (f_hat[:, None] ** 2) * inv_v

    wj_p = w_pix[:, :, None] * j_psi
    wj_e = w_pix[:, :, None] * j_eta
    f_pp = np.einsum("npa,npb->nab", j_psi, wj_p)
    f_pe = np.einsum("npa,npb->nab", j_psi, wj_e)
    f_ee = np.einsum("npa,npb->nab", j_eta, wj_e) + 1e-12 * np.eye(6)[None, :, :]
    b_p = np.einsum("npa,np->na", wj_p, r_pix)
    b_e = np.einsum("npa,np->na", wj_e, r_pix)
    sol_ep = np.linalg.solve(f_ee, np.swapaxes(f_pe, 1, 2))
    sol_be = np.linalg.solve(f_ee, b_e[:, :, None])[:, :, 0]
    info_m = 0.5 * (f_pp - np.einsum("nab,nbc->nac", f_pe, sol_ep))
    info_m = info_m + np.swapaxes(info_m, 1, 2)
    score_m = b_p - np.einsum("nab,nb->na", f_pe, sol_be)
    psi_hat = np.linalg.solve(info_m + 1e-10 * np.eye(3)[None, :, :], score_m[:, :, None])[:, :, 0]
    var_p = np.diagonal(np.linalg.inv(info_m + 1e-10 * np.eye(3)[None, :, :]), axis1=1, axis2=2)
    eta_hat = sol_be - np.einsum("nab,nb->na", sol_ep, psi_hat)
    res_a = r_pix - np.einsum("npa,na->np", j_psi, psi_hat) - np.einsum("npa,na->np", j_eta, eta_hat)
    chi2_w = np.sum(w_pix * (res_a**2), axis=1) / np.maximum(np.sum(~bad_tr_w.reshape(n_tr, n_pix), axis=1) - 9, 1)
    med_cw = float(np.median(chi2_w))
    mad_cw = max(1.4826 * float(np.median(np.abs(chi2_w - med_cw))), 0.12)
    z_cw = np.maximum((chi2_w - med_cw) / mad_cw, 0.0)
    w_irls_w = np.where(z_cw <= 2.5, 1.0, (2.5 / np.maximum(z_cw, 1e-6)) ** 2)

    u_tr, v_tr, c_tr = exp.u_arcmin[tr_idx], exp.v_arcmin[tr_idx], exp.ccd[tr_idx]
    ul_tr, vl_tr = _ccd_norm_uv(exp.x_px[tr_idx], exp.y_px[tr_idx], exp.layout.ccd_shape_px)
    ul_tg, vl_tg = _ccd_norm_uv(target_x_px, target_y_px, exp.layout.ccd_shape_px)
    sc_sh = {"ccd": (0.00048, 0.00019, 0.00007), "atmosphere": (0.0035, 2.77)}
    sc_sz = {"ccd": (0.0050, 0.0020, 0.0008), "atmosphere": (0.0062, 2.77)}
    st_out = st_wd_tgt.copy()
    for j, sc, fl2 in ((0, sc_sh, 0.0019**2), (1, sc_sh, 0.0019**2), (2, sc_sz, 0.0100**2)):
        kt = _rc2_prior_covariance(u_tr, v_tr, c_tr, ul_tr, vl_tr, u_tr, v_tr, c_tr, ul_tr, vl_tr, sc, kernel_kind="matern32")
        kt[np.diag_indices(n_tr)] += (var_p[:, j] + fl2) / np.maximum(w_irls_w, 1e-4)
        al = cho_solve(cho_factor(kt, lower=True), psi_hat[:, j])
        kg = _rc2_prior_covariance(uv_tgt[:, 0], uv_tgt[:, 1], target_ccd, ul_tg, vl_tg, u_tr, v_tr, c_tr, ul_tr, vl_tr, sc, kernel_kind="matern32")
        dj = kg @ al
        t_sh = stamp_shift_fft(np.broadcast_to(modes3[j], (n_tgt, ny, nx)), target_dx_px, target_dy_px)
        st_out += dj[:, None, None] * t_sh

    sums = st_out.sum(axis=(1, 2), keepdims=True)
    st_out = st_out / np.where(np.abs(sums) > 1e-12, sums, 1.0)
    return {
        "stamps": st_out,
        "theta": th_fit,
        "elapsed_s": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# 5. Scoring on Reserve Stars & Ground-Truth Galaxy Positions
# ---------------------------------------------------------------------------


def score_pixel_model_on_exposure(
    exp: PixelExposure,
    pred_stamps: np.ndarray,
    target_idx: np.ndarray | None = None,
    *,
    true_stamps_override: np.ndarray | None = None,
    u_arcmin_override: np.ndarray | None = None,
    v_arcmin_override: np.ndarray | None = None,
    ccd_override: np.ndarray | None = None,
    noisy_stamps_override: np.ndarray | None = None,
    badpix_override: np.ndarray | None = None,
    post_var_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score predicted 2D PSF stamps against both exact ground truth and noisy reserve stars.

    Returns exact UNIONS ``rc.2`` calibration metrics:
    - Same-CCD and cross-CCD ``rho1`` (``0.5–5'``) and continuity ratio (``1–4'``),
    - Per-star model-error variance (exact against truth AND noise-subtracted on noisy stars),
    - Size residual ``mean(dT/T)``, ``rms(dT/T)``, same-CCD size-residual correlation,
    - 4th-moment residuals: ``M4_0`` (radial kurtosis) and ``M4_21, M4_22`` (spin-2 4th moments),
    - Pixel L2 error and optional posterior ``Sigma_PSF`` calibration z-score chi2/dof.
    """
    scale = float(exp.config.pixel_scale_arcsec)
    if true_stamps_override is not None:
        true_st = true_stamps_override
        u_am = np.asarray(u_arcmin_override, dtype=np.float64)
        v_am = np.asarray(v_arcmin_override, dtype=np.float64)
        ccd = np.asarray(ccd_override, dtype=np.int64)
        hm_true = measure_higher_moments_batch(true_st, scale)
        hm_noisy = (
            measure_higher_moments_batch(noisy_stamps_override, scale, badpix=badpix_override)
            if noisy_stamps_override is not None
            else None
        )
    else:
        idx = np.flatnonzero(exp.is_reserve) if target_idx is None else np.asarray(target_idx, dtype=np.int64)
        true_st = exp.stamps_true_psf[idx]
        u_am = exp.u_arcmin[idx]
        v_am = exp.v_arcmin[idx]
        ccd = exp.ccd[idx]
        hm_true = {k: v[idx] for k, v in exp.true_hsm.items()} if exp.true_hsm else measure_higher_moments_batch(true_st, scale)
        hm_noisy = (
            {k: v[idx] for k, v in exp.star_noisy_hsm.items()}
            if exp.star_noisy_hsm
            else measure_higher_moments_batch(exp.stamps_noisy[idx], scale, badpix=exp.badpix[idx])
        )

    hm_pred = measure_higher_moments_batch(pred_stamps, scale)
    ok = (hm_true["status"] == 0) & (hm_pred["status"] == 0)
    dg1 = hm_true["g1"][ok] - hm_pred["g1"][ok]
    dg2 = hm_true["g2"][ok] - hm_pred["g2"][ok]
    dt_rel = (hm_true["T"][ok] - hm_pred["T"][ok]) / np.maximum(hm_true["T"][ok], 1e-12)
    dm4_0 = hm_true["M4_0"][ok] - hm_pred["M4_0"][ok]
    dm4_21 = hm_true["M4_21"][ok] - hm_pred["M4_21"][ok]
    dm4_22 = hm_true["M4_22"][ok] - hm_pred["M4_22"][ok]
    u_ok, v_ok, c_ok = u_am[ok], v_am[ok], ccd[ok]

    # Exact pair correlations (same-CCD and cross-CCD rho1, size correlation, and edge continuity).
    def _pair_corrs(u_p, v_p, c_p, f1, f2, ft):
        n_p = len(u_p)
        if n_p < 2:
            return {"rho1_same_0p5_5": np.nan, "rho1_cross_1_4": np.nan, "rho1_same_1_4": np.nan, "cont_1_4": np.nan, "size_same_0p5_5": np.nan}
        ii, jj = np.triu_indices(n_p, k=1)
        sep = np.hypot(u_p[jj] - u_p[ii], v_p[jj] - v_p[ii])
        same = c_p[ii] == c_p[jj]
        prod_e = f1[ii] * f1[jj] + f2[ii] * f2[jj]
        prod_t = ft[ii] * ft[jj]

        m_s05 = same & (sep >= 0.5) & (sep <= 5.0)
        m_s14 = same & (sep >= 1.0) & (sep <= 4.0)
        m_c14 = (~same) & (sep >= 1.0) & (sep <= 4.0)
        r_s05 = float(np.mean(prod_e[m_s05])) if np.any(m_s05) else np.nan
        r_s14 = float(np.mean(prod_e[m_s14])) if np.any(m_s14) else np.nan
        r_c14 = float(np.mean(prod_e[m_c14])) if np.any(m_c14) else np.nan
        t_s05 = float(np.mean(prod_t[m_s05])) if np.any(m_s05) else np.nan
        cont = float(r_c14 / r_s14) if (np.isfinite(r_s14) and abs(r_s14) > 1e-12) else np.nan
        return {
            "rho1_same_0p5_5": r_s05,
            "rho1_same_1_4": r_s14,
            "rho1_cross_1_4": r_c14,
            "cont_1_4": cont,
            "size_same_0p5_5": t_s05,
        }

    pc_true = _pair_corrs(u_ok, v_ok, c_ok, dg1, dg2, dt_rel)
    # Also compute observable reserve-star correlation (using noisy reserve stars, directly comparable to UNIONS rc.2!).
    obs_metrics: dict[str, float] = {}
    if hm_noisy is not None:
        ok_n = ok & (hm_noisy["status"] == 0)
        dg1_n = hm_noisy["g1"][ok_n] - hm_pred["g1"][ok_n]
        dg2_n = hm_noisy["g2"][ok_n] - hm_pred["g2"][ok_n]
        dt_n = (hm_noisy["T"][ok_n] - hm_pred["T"][ok_n]) / np.maximum(hm_pred["T"][ok_n], 1e-12)
        # Clip extreme noisy outliers (>0.08 in g, >0.3 in dT/T) matching rc.2 reserve-star scoring.
        keep_n = (np.abs(dg1_n) < 0.08) & (np.abs(dg2_n) < 0.08) & (np.abs(dt_n) < 0.30)
        pc_obs = _pair_corrs(
            u_am[ok_n][keep_n], v_am[ok_n][keep_n], ccd[ok_n][keep_n], dg1_n[keep_n], dg2_n[keep_n], dt_n[keep_n]
        )
        obs_metrics = {
            "obs_rho1_same_0p5_5": pc_obs["rho1_same_0p5_5"],
            "obs_rho1_cross_1_4": pc_obs["rho1_cross_1_4"],
            "obs_cont_1_4": pc_obs["cont_1_4"],
            "obs_size_same_0p5_5": pc_obs["size_same_0p5_5"],
            "obs_var_e_per_comp": float(0.5 * np.mean(dg1_n[keep_n] ** 2 + dg2_n[keep_n] ** 2)),
            "obs_mean_dT_over_T": float(np.mean(dt_n[keep_n])),
        }

    # Pixel-level L2 error against clean truth.
    pix_l2 = float(np.sqrt(np.mean(np.sum((true_st[ok] - pred_stamps[ok]) ** 2, axis=(1, 2)))))
    pix_norm = float(np.sqrt(np.mean(np.sum(true_st[ok] ** 2, axis=(1, 2)))))

    out: dict[str, Any] = {
        "n_scored": int(ok.sum()),
        "true_var_e_per_comp": float(0.5 * np.mean(dg1**2 + dg2**2)),
        "true_rms_e": float(np.sqrt(0.5 * np.mean(dg1**2 + dg2**2))),
        "true_mean_dT_over_T": float(np.mean(dt_rel)),
        "true_rms_dT_over_T": float(np.sqrt(np.mean(dt_rel**2))),
        "true_rho1_same_0p5_5": pc_true["rho1_same_0p5_5"],
        "true_rho1_same_1_4": pc_true["rho1_same_1_4"],
        "true_rho1_cross_1_4": pc_true["rho1_cross_1_4"],
        "true_cont_1_4": pc_true["cont_1_4"],
        "true_size_same_0p5_5": pc_true["size_same_0p5_5"],
        "true_mean_dM4_0": float(np.mean(dm4_0)),
        "true_rms_dM4_0": float(np.sqrt(np.mean(dm4_0**2))),
        "true_rms_dM4_2": float(np.sqrt(0.5 * np.mean(dm4_21**2 + dm4_22**2))),
        "pixel_rel_l2": pix_l2 / max(pix_norm, 1e-30),
        **obs_metrics,
    }

    if post_var_override is not None:
        pv = np.asarray(post_var_override, dtype=np.float64)[ok]
        z1 = (dg1**2) / np.maximum(pv[:, 0], 1e-12)
        z2 = (dg2**2) / np.maximum(pv[:, 1], 1e-12)
        zt = (dt_rel**2) / np.maximum(pv[:, 2], 1e-12)
        out["posterior_chi2_e"] = float(0.5 * (np.mean(z1) + np.mean(z2)))
        out["posterior_chi2_T"] = float(np.mean(zt))
    return out


# ---------------------------------------------------------------------------
# 6. Star-Split Multi-Epoch Metacalibration Validation (e_A x e_B)
# ---------------------------------------------------------------------------


def _kdtree_pair_partition(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic recursive 2D KD-tree pairing partition matching ``star-split-bmodes``.

    Recursively splits along the longer bounding axis with even left-child size so every
    leaf is a local pair (plus at most one singleton when ``N`` is odd), then assigns each
    pair 50/50 via a fair coin flip -> ``|len(A) - len(B)| <= 1``, exact 50/50 marginal
    symmetry, and strictly disjoint local coverage ``A ∩ B = ∅``.
    """
    n = len(x)
    idx_all = np.arange(n, dtype=np.int64)
    in_a = np.zeros(n, dtype=bool)
    in_b = np.zeros(n, dtype=bool)
    singletons: list[int] = []

    def _recurse(sub: np.ndarray) -> None:
        m = len(sub)
        if m == 0:
            return
        if m == 1:
            singletons.append(int(sub[0]))
            return
        if m == 2:
            if rng.random() < 0.5:
                in_a[sub[0]] = True
                in_b[sub[1]] = True
            else:
                in_a[sub[1]] = True
                in_b[sub[0]] = True
            return
        sx = float(np.ptp(x[sub]))
        sy = float(np.ptp(y[sub]))
        order = np.argsort(x[sub] if sx >= sy else y[sub], kind="mergesort")
        s_sorted = sub[order]
        # Even left split so left child contains exact pairs.
        left_n = (m // 2) & ~1
        if left_n == 0:
            left_n = 2
        _recurse(s_sorted[:left_n])
        _recurse(s_sorted[left_n:])

    _recurse(idx_all)
    if singletons:
        # Assign odd singleton fairly (at most 1 per CCD).
        for s_i in singletons:
            if int(in_a.sum()) < int(in_b.sum()):
                in_a[s_i] = True
            elif int(in_b.sum()) < int(in_a.sum()):
                in_b[s_i] = True
            elif rng.random() < 0.5:
                in_a[s_i] = True
            else:
                in_b[s_i] = True
    return in_a, in_b


def stratified_star_split(
    exp: PixelExposure,
    *,
    train_mask: np.ndarray | None = None,
    seed_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic recursive 2D KD-tree 50/50 split of each CCD's training stars into disjoint halves A and B.

    Matches ``unions/v2-1-0-run/star-split-bmodes`` (commit ``39101ef7``): seeded by
    ``(exp.exp_id, ccd)``, even left splits to local pairs + at most 1 singleton per CCD,
    fair coin flip per pair giving ``|len(S_A) - len(S_B)| <= 1`` and ``S_A ∩ S_B = ∅``.
    """
    tr_mask = (~exp.is_reserve) if train_mask is None else np.asarray(train_mask, dtype=bool)
    n_tot = len(exp.ccd)
    mask_a = np.zeros(n_tot, dtype=bool)
    mask_b = np.zeros(n_tot, dtype=bool)

    for c in range(exp.layout.n_ccd):
        idx = np.flatnonzero(tr_mask & (exp.ccd == c))
        if idx.size == 0:
            continue
        rng = np.random.default_rng(int(exp.exp_id) * 1009 + int(c) * 37 + int(seed_offset) + 17)
        loc_a, loc_b = _kdtree_pair_partition(exp.x_px[idx], exp.y_px[idx], rng)
        mask_a[idx[loc_a]] = True
        mask_b[idx[loc_b]] = True

    assert not np.any(mask_a & mask_b), "Star halves A and B must be strictly disjoint!"
    assert np.array_equal(mask_a | mask_b, tr_mask), "Halves A and B must partition train_mask!"
    return mask_a, mask_b


def measure_multiepoch_metacal(
    gal_stamps: np.ndarray,
    psf_stamps: np.ndarray,
    sky_var: np.ndarray,
    *,
    pixel_scale: float = MEGACAM_PIXEL_SCALE,
    step: float = 0.01,
    fixnoise_seed: int = 12345,
) -> dict[str, np.ndarray]:
    """Run exact multi-epoch GalSim metacalibration shear measurement on noisy galaxy stamps.

    For each galaxy across its ``n_exp`` exposures:
    1. Deconvolves the assumed PSF stamp ``psf_stamps[i, e]`` in Fourier space,
    2. Applies exact ``(0, +g1, -g1, +g2, -g2)`` shears of step ``step``,
    3. Reconvolves with a common isotropic Gaussian target PSF (``sigma_target = 1.20 * max_e sigma_PSF``),
    4. Adds an exact 90-degree-rotated correlated fix-noise image (Sheldon & Huff 2017) using
       identical noise seeds so noise correlations are symmetrized across PSF arms,
    5. Coadds inverse-variance-weighted reconvolved epochs (preserving multi-epoch fitting!)
       and measures HSM adaptive reduced shear ``(e1, e2)`` and 2x2 shear response ``R``.
    """
    import galsim

    st_g = np.asarray(gal_stamps, dtype=np.float64)
    st_p = np.asarray(psf_stamps, dtype=np.float64)
    svar = np.asarray(sky_var, dtype=np.float64)
    n_gal, n_exp, ny, nx = st_g.shape
    scale = float(pixel_scale)
    rng = np.random.default_rng(int(fixnoise_seed))

    # Pre-draw identical base white-noise maps per (gal, exp) so paired PSF arms share exact fix-noise!
    base_noise = rng.normal(0.0, 1.0, size=(n_gal, n_exp, ny, nx)) * np.sqrt(svar[:, :, None, None])

    shears = [
        ("noshear", 0.0, 0.0),
        ("1p", step, 0.0),
        ("1m", -step, 0.0),
        ("2p", 0.0, step),
        ("2m", 0.0, -step),
    ]
    e_meas = {name: np.full((n_gal, 2), np.nan, dtype=np.float64) for name, _, _ in shears}
    t_ratio = {name: np.full(n_gal, np.nan, dtype=np.float64) for name, _, _ in shears}
    snr_meas = {name: np.full(n_gal, np.nan, dtype=np.float64) for name, _, _ in shears}
    ok_gal = np.ones(n_gal, dtype=bool)

    for i in range(n_gal):
        # Determine common isotropic reconvolution target PSF across this galaxy's epochs.
        psf_objs = []
        sig_max = 0.0
        for e in range(n_exp):
            p_im = galsim.Image(np.ascontiguousarray(st_p[i, e], dtype=np.float64), scale=scale)
            hm = galsim.hsm.FindAdaptiveMom(p_im, strict=False)
            if hm.moments_status != 0:
                ok_gal[i] = False
                break
            sig_max = max(sig_max, float(hm.moments_sigma) * scale)
            psf_objs.append(galsim.InterpolatedImage(p_im, x_interpolant="lanczos5", normalization="flux"))
        if not ok_gal[i]:
            continue

        # Target PSF slightly larger than dilated/sheared PSF to keep deconvolution bounded.
        target_psf = galsim.Gaussian(sigma=1.22 * sig_max)
        w_e = 1.0 / np.maximum(svar[i], 1e-12)
        w_e /= float(np.sum(w_e))

        gal_objs = [
            galsim.InterpolatedImage(
                galsim.Image(np.ascontiguousarray(st_g[i, e], dtype=np.float64), scale=scale),
                x_interpolant="lanczos5",
                normalization="sb",
            )
            for e in range(n_exp)
        ]
        # 90-degree rotated fix-noise image (Sheldon & Huff 2017 Eq. 20).
        noise_objs = [
            galsim.InterpolatedImage(
                galsim.Image(np.ascontiguousarray(np.rot90(base_noise[i, e], 1), dtype=np.float64), scale=scale),
                x_interpolant="lanczos5",
                normalization="sb",
            )
            for e in range(n_exp)
        ]

        # Effective sky RMS of the coadded image (drawImage method="no_pixel" scales sb by scale^2!).
        coadd_var = float(np.sum((w_e**2) * svar[i])) * 2.0 * (scale**4)  # factor 2 for fix-noise
        t_target = 2.0 * (1.22 * sig_max) ** 2

        for name, sg1, sg2 in shears:
            coadd = np.zeros((ny, nx), dtype=np.float64)
            for e in range(n_exp):
                deconv = galsim.Convolve(gal_objs[e], galsim.Deconvolve(psf_objs[e]))
                n_deconv = galsim.Convolve(noise_objs[e], galsim.Deconvolve(psf_objs[e]))
                if sg1 != 0.0 or sg2 != 0.0:
                    deconv = deconv.shear(g1=sg1, g2=sg2)
                    n_deconv = n_deconv.shear(g1=sg1, g2=sg2)
                reconv = galsim.Convolve(deconv, target_psf).drawImage(
                    nx=nx, ny=ny, scale=scale, method="no_pixel"
                ).array
                # Rotate reconvolved noise back by -90 deg (undoing initial +90 deg) before adding.
                n_reconv = galsim.Convolve(n_deconv, target_psf).drawImage(
                    nx=nx, ny=ny, scale=scale, method="no_pixel"
                ).array
                coadd += w_e[e] * (reconv + np.rot90(n_reconv, -1))
            hm_c = galsim.hsm.FindAdaptiveMom(galsim.Image(coadd, scale=scale), strict=False)
            if hm_c.moments_status != 0:
                ok_gal[i] = False
                break
            e_meas[name][i] = [float(hm_c.observed_shape.g1), float(hm_c.observed_shape.g2)]
            t_c = 2.0 * (float(hm_c.moments_sigma) * scale) ** 2
            t_ratio[name][i] = max(t_c - t_target, 0.0) / max(t_target, 1e-12)
            # Matched-filter-like aperture S/N from HSM amplitude & sigma.
            snr_meas[name][i] = float(hm_c.moments_amp) / max(
                float(np.sqrt(4.0 * np.pi * (float(hm_c.moments_sigma) ** 2) * coadd_var)), 1e-12
            )

    r11 = (e_meas["1p"][:, 0] - e_meas["1m"][:, 0]) / (2.0 * step)
    r22 = (e_meas["2p"][:, 1] - e_meas["2m"][:, 1]) / (2.0 * step)
    r12 = (e_meas["2p"][:, 0] - e_meas["2m"][:, 0]) / (2.0 * step)
    r21 = (e_meas["1p"][:, 1] - e_meas["1m"][:, 1]) / (2.0 * step)
    return {
        "e": e_meas["noshear"],
        "e_all": e_meas,
        "t_ratio": t_ratio,
        "snr": snr_meas,
        "R11": r11,
        "R22": r22,
        "R12": r12,
        "R21": r21,
        "step": float(step),
        "ok": ok_gal,
    }


def run_star_split_metacal(
    exposures: Sequence[PixelExposure],
    gal_data: Mapping[str, Any],
    *,
    psf_fitter: Callable[..., dict[str, Any]] = fit_predict_rc2_pixels,
    fitter_kwargs: Mapping[str, Any] | None = None,
    fixnoise_seed: int = 12345,
) -> dict[str, Any]:
    """End-to-end ``star-split-bmodes`` truth validation on multi-epoch noisy galaxy stamps.

    Splits every exposure's training stars into strictly disjoint spatially-stratified
    halves A and B, fits ``PSF_A``, ``PSF_B``, and ``PSF_full``, runs full multi-epoch
    metacalibration on the exact same galaxy stamps & noise seeds, and checks:
    1. Multiplicative shear bias ``m`` of ``<e_A e_B> / (R_A R_B)`` and ``<e_full> / R_full``,
    2. Exact cancellation of PSF-fit-noise variance in the cross-product ``<(e_A - e_true)(e_B - e_true)>``,
    3. Fit-noise transfer diagnostic ``(e_A - e_B) / 2`` vs ``e_full - e_true``.
    """
    kw = dict(fitter_kwargs) if fitter_kwargs is not None else {}
    n_gal = int(gal_data["n_galaxies"])
    n_exp = len(exposures)
    st_p_n = exposures[0].config.stamp_size

    psf_A = np.empty((n_gal, n_exp, st_p_n, st_p_n), dtype=np.float64)
    psf_B = np.empty((n_gal, n_exp, st_p_n, st_p_n), dtype=np.float64)
    psf_full = np.empty((n_gal, n_exp, st_p_n, st_p_n), dtype=np.float64)

    for e, exp in enumerate(exposures):
        mask_a, mask_b = stratified_star_split(exp)
        c_e = gal_data["ccd"][:, e]
        x_e = gal_data["x_px"][:, e]
        y_e = gal_data["y_px"][:, e]
        dx_e = gal_data["dx_px"][:, e]
        dy_e = gal_data["dy_px"][:, e]

        psf_A[:, e] = psf_fitter(exp, c_e, x_e, y_e, dx_e, dy_e, train_mask=mask_a, **kw)["stamps"]
        psf_B[:, e] = psf_fitter(exp, c_e, x_e, y_e, dx_e, dy_e, train_mask=mask_b, **kw)["stamps"]
        psf_full[:, e] = psf_fitter(exp, c_e, x_e, y_e, dx_e, dy_e, train_mask=(mask_a | mask_b), **kw)["stamps"]

    scale = float(gal_data["pixel_scale"])
    mc_true = measure_multiepoch_metacal(
        gal_data["stamps_noisy"], gal_data["true_psf_stamps"], gal_data["sky_var"], pixel_scale=scale, fixnoise_seed=fixnoise_seed
    )
    mc_full = measure_multiepoch_metacal(
        gal_data["stamps_noisy"], psf_full, gal_data["sky_var"], pixel_scale=scale, fixnoise_seed=fixnoise_seed
    )
    mc_A = measure_multiepoch_metacal(
        gal_data["stamps_noisy"], psf_A, gal_data["sky_var"], pixel_scale=scale, fixnoise_seed=fixnoise_seed
    )
    mc_B = measure_multiepoch_metacal(
        gal_data["stamps_noisy"], psf_B, gal_data["sky_var"], pixel_scale=scale, fixnoise_seed=fixnoise_seed
    )

    ok = mc_true["ok"] & mc_full["ok"] & mc_A["ok"] & mc_B["ok"]
    g_true = np.asarray(gal_data["shear"], dtype=np.float64)
    g_norm2 = float(np.sum(g_true**2))

    def _shear_est(mc):
        R1 = float(np.mean(mc["R11"][ok]))
        R2 = float(np.mean(mc["R22"][ok]))
        g1_hat = float(np.mean(mc["e"][ok, 0])) / R1
        g2_hat = float(np.mean(mc["e"][ok, 1])) / R2
        return np.array([g1_hat, g2_hat]), np.array([R1, R2])

    gh_true, R_true = _shear_est(mc_true)
    gh_full, R_full = _shear_est(mc_full)
    gh_A, R_A = _shear_est(mc_A)
    gh_B, R_B = _shear_est(mc_B)

    # Calibrated shear per galaxy: gamma_hat_i = e_i / <R>.
    gam_true = mc_true["e"][ok] / R_true[None, :]
    gam_full = mc_full["e"][ok] / R_full[None, :]
    gam_A = mc_A["e"][ok] / R_A[None, :]
    gam_B = mc_B["e"][ok] / R_B[None, :]

    # PSF-induced galaxy shear errors (exact difference against true-PSF metacal on identical noise!).
    dgam_full = gam_full - gam_true
    dgam_A = gam_A - gam_true
    dgam_B = gam_B - gam_true
    dgam_diff_half = 0.5 * (gam_A - gam_B)  # pure fit-noise transfer diagnostic!

    # Multiplicative bias on 1-point mean shear and on 2-point cross-estimator <e_A e_B> / (R_A R_B).
    # If galaxies were generated in 90-degree shape-noise-cancelled pairs (2k, 2k+1), exclude the
    # rotated twin (j == i ^ 1) from distinct-pair averages (or pair-average first) so the
    # -sigma_int^2 anti-correlation of the 90-degree twin does not bias the 2-point pair sum!
    n_ok = int(ok.sum())
    cross_mean_2pt = float(np.dot(gh_A, gh_B))
    is_snc = (
        "e1_intrinsic" in gal_data
        and len(gal_data["e1_intrinsic"]) % 2 == 0
        and np.allclose(gal_data["e1_intrinsic"][0::2], -gal_data["e1_intrinsic"][1::2])
    )
    if is_snc:
        pair_ok = ok[0::2] & ok[1::2]
        idx_p = np.flatnonzero(pair_ok)
        k_ok = len(idx_p)
        pA = 0.5 * (mc_A["e"][2 * idx_p] + mc_A["e"][2 * idx_p + 1]) / R_A[None, :]
        pB = 0.5 * (mc_B["e"][2 * idx_p] + mc_B["e"][2 * idx_p + 1]) / R_B[None, :]
        pT = 0.5 * (mc_true["e"][2 * idx_p] + mc_true["e"][2 * idx_p + 1]) / R_true[None, :]
        pF = 0.5 * (mc_full["e"][2 * idx_p] + mc_full["e"][2 * idx_p + 1]) / R_full[None, :]
        pair_AB = float((np.dot(pA.sum(0), pB.sum(0)) - np.sum(pA * pB)) / max(k_ok * (k_ok - 1), 1))
        pair_true = float((np.dot(pT.sum(0), pT.sum(0)) - np.sum(pT * pT)) / max(k_ok * (k_ok - 1), 1))
        pair_full = float((np.dot(pF.sum(0), pF.sum(0)) - np.sum(pF * pF)) / max(k_ok * (k_ok - 1), 1))
    else:
        sA = np.sum(gam_A, axis=0)
        sB = np.sum(gam_B, axis=0)
        pair_AB = float((np.dot(sA, sB) - np.sum(gam_A * gam_B)) / max(n_ok * (n_ok - 1), 1))
        sT = np.sum(gam_true, axis=0)
        pair_true = float((np.dot(sT, sT) - np.sum(gam_true * gam_true)) / max(n_ok * (n_ok - 1), 1))
        sF = np.sum(gam_full, axis=0)
        pair_full = float((np.dot(sF, sF) - np.sum(gam_full * gam_full)) / max(n_ok * (n_ok - 1), 1))

    m_true_1pt = float(np.dot(gh_true - g_true, g_true) / g_norm2) if g_norm2 > 0 else float("nan")
    m_full_1pt = float(np.dot(gh_full - g_true, g_true) / g_norm2) if g_norm2 > 0 else float("nan")
    m_A_1pt = float(np.dot(gh_A - g_true, g_true) / g_norm2) if g_norm2 > 0 else float("nan")
    m_B_1pt = float(np.dot(gh_B - g_true, g_true) / g_norm2) if g_norm2 > 0 else float("nan")
    # 2-point multiplicative bias: (1 + m_AB)^2 = pair_AB / g_norm2 -> m_AB = sqrt(pair_AB / g_norm2) - 1.
    m_AB_2pt = float(np.sqrt(max(pair_AB, 0.0) / g_norm2) - 1.0) if g_norm2 > 0 else float("nan")
    m_AB_vs_true = float(0.5 * (pair_AB - pair_true) / g_norm2) if g_norm2 > 0 else float("nan")

    # Zero-lag PSF-error variance (full auto, A/B auto, A x B cross = unresolved structure only!, and (A-B)/2 fit noise!).
    var_err_full = float(0.5 * np.mean(np.sum(dgam_full**2, axis=1)))
    var_err_AA = float(0.5 * np.mean(np.sum(dgam_A**2, axis=1)))
    var_err_BB = float(0.5 * np.mean(np.sum(dgam_B**2, axis=1)))
    cov_err_AB = float(0.5 * np.mean(np.sum(dgam_A * dgam_B, axis=1)))
    var_fit_diff_half = float(0.5 * np.mean(np.sum(dgam_diff_half**2, axis=1)))

    # Selection-cut calibration audit matching star-split-bmodes spec options (a) and (b):
    # Option (a): independent selections sel_A (with R_A = R_g,A + R_S,A) crossed with sel_B (with R_B = R_g,B + R_S,B).
    # Option (b): intersection sel_A & sel_B with joint selection response R_{A∩B}.
    step = float(mc_A["step"])

    def _sel_mask(mc, state: str, snr_cut: float = 10.0, tr_cut: float = 0.25) -> np.ndarray:
        return mc["ok"] & (mc["snr"][state] > snr_cut) & (mc["t_ratio"][state] > tr_cut)

    sel_A_0 = _sel_mask(mc_A, "noshear")
    sel_B_0 = _sel_mask(mc_B, "noshear")
    sel_int_0 = sel_A_0 & sel_B_0

    def _total_response(mc, sel0, sel1p, sel1m, sel2p, sel2m):
        rg1 = float(np.mean(mc["R11"][sel0])) if np.any(sel0) else float("nan")
        rg2 = float(np.mean(mc["R22"][sel0])) if np.any(sel0) else float("nan")
        rs1 = (
            (float(np.mean(mc["e"][sel1p, 0])) - float(np.mean(mc["e"][sel1m, 0]))) / (2.0 * step)
            if (np.any(sel1p) and np.any(sel1m))
            else 0.0
        )
        rs2 = (
            (float(np.mean(mc["e"][sel2p, 1])) - float(np.mean(mc["e"][sel2m, 1]))) / (2.0 * step)
            if (np.any(sel2p) and np.any(sel2m))
            else 0.0
        )
        return np.array([rg1 + rs1, rg2 + rs2]), np.array([rs1, rs2])

    R_A_ind, RS_A_ind = _total_response(
        mc_A, sel_A_0, _sel_mask(mc_A, "1p"), _sel_mask(mc_A, "1m"), _sel_mask(mc_A, "2p"), _sel_mask(mc_A, "2m")
    )
    R_B_ind, RS_B_ind = _total_response(
        mc_B, sel_B_0, _sel_mask(mc_B, "1p"), _sel_mask(mc_B, "1m"), _sel_mask(mc_B, "2p"), _sel_mask(mc_B, "2m")
    )
    R_A_int, RS_A_int = _total_response(
        mc_A,
        sel_int_0,
        _sel_mask(mc_A, "1p") & _sel_mask(mc_B, "1p"),
        _sel_mask(mc_A, "1m") & _sel_mask(mc_B, "1m"),
        _sel_mask(mc_A, "2p") & _sel_mask(mc_B, "2p"),
        _sel_mask(mc_A, "2m") & _sel_mask(mc_B, "2m"),
    )
    R_B_int, RS_B_int = _total_response(
        mc_B,
        sel_int_0,
        _sel_mask(mc_A, "1p") & _sel_mask(mc_B, "1p"),
        _sel_mask(mc_A, "1m") & _sel_mask(mc_B, "1m"),
        _sel_mask(mc_A, "2p") & _sel_mask(mc_B, "2p"),
        _sel_mask(mc_A, "2m") & _sel_mask(mc_B, "2m"),
    )

    # Distinct-position pair cross-estimator for Option (a) independent selections and Option (b) intersection.
    # When 90-degree SNC twins (2k, 2k+1) are present, exclude both self-pairs (i==j) and twin-pairs (i==j^1)
    # while keeping individual-galaxy selection masks exact (so R_S is tested realistically!).
    def _pair_cross_masks(mask_a_sel: np.ndarray, mask_b_sel: np.ndarray, r_a_vec: np.ndarray, r_b_vec: np.ndarray) -> float:
        idx_a = np.flatnonzero(mask_a_sel)
        idx_b = np.flatnonzero(mask_b_sel)
        if len(idx_a) < 2 or len(idx_b) < 2:
            return float("nan")
        ga = np.zeros((n_gal, 2), dtype=np.float64)
        gb = np.zeros((n_gal, 2), dtype=np.float64)
        ga[idx_a] = mc_A["e"][idx_a] / r_a_vec[None, :]
        gb[idx_b] = mc_B["e"][idx_b] / r_b_vec[None, :]
        tot_dot = float(np.dot(ga.sum(axis=0), gb.sum(axis=0)))
        if is_snc:
            # Group by SNC pair k = i // 2: subtract sum_k (sum_{i in pair k} ga_i) . (sum_{j in pair k} gb_j).
            pa = ga[0::2] + ga[1::2]
            pb = gb[0::2] + gb[1::2]
            ca = mask_a_sel[0::2].astype(np.int64) + mask_a_sel[1::2].astype(np.int64)
            cb = mask_b_sel[0::2].astype(np.int64) + mask_b_sel[1::2].astype(np.int64)
            excl_dot = float(np.sum(pa * pb))
            n_pairs = int(len(idx_a) * len(idx_b) - np.sum(ca * cb))
        else:
            both = mask_a_sel & mask_b_sel
            excl_dot = float(np.sum(ga[both] * gb[both]))
            n_pairs = int(len(idx_a) * len(idx_b) - np.sum(both))
        if n_pairs <= 0:
            return float("nan")
        return float((tot_dot - excl_dot) / float(n_pairs))

    pair_AB_opt_a = _pair_cross_masks(sel_A_0, sel_B_0, R_A_ind, R_B_ind)
    pair_AB_opt_b = _pair_cross_masks(sel_int_0, sel_int_0, R_A_int, R_B_int)
    m_AB_opt_a = float(np.sqrt(max(pair_AB_opt_a, 0.0) / g_norm2) - 1.0) if (g_norm2 > 0 and np.isfinite(pair_AB_opt_a)) else float("nan")
    m_AB_opt_b = float(np.sqrt(max(pair_AB_opt_b, 0.0) / g_norm2) - 1.0) if (g_norm2 > 0 and np.isfinite(pair_AB_opt_b)) else float("nan")

    return {
        "n_ok": n_ok,
        "n_sel_A": int(sel_A_0.sum()),
        "n_sel_B": int(sel_B_0.sum()),
        "n_sel_int": int(sel_int_0.sum()),
        "shear_true": g_true.tolist(),
        "shear_hat_true_psf": gh_true.tolist(),
        "shear_hat_full": gh_full.tolist(),
        "shear_hat_A": gh_A.tolist(),
        "shear_hat_B": gh_B.tolist(),
        "R_true": R_true.tolist(),
        "R_full": R_full.tolist(),
        "R_A": R_A.tolist(),
        "R_B": R_B.tolist(),
        "R_A_opt_a": R_A_ind.tolist(),
        "R_B_opt_a": R_B_ind.tolist(),
        "RS_A_opt_a": RS_A_ind.tolist(),
        "R_A_opt_b": R_A_int.tolist(),
        "R_B_opt_b": R_B_int.tolist(),
        "RS_A_opt_b": RS_A_int.tolist(),
        "m_true_1pt": m_true_1pt,
        "m_full_1pt": m_full_1pt,
        "m_A_1pt": m_A_1pt,
        "m_B_1pt": m_B_1pt,
        "m_AB_2pt": m_AB_2pt,
        "m_AB_vs_true_2pt": m_AB_vs_true,
        "m_AB_opt_a_ind_sel": m_AB_opt_a,
        "m_AB_opt_b_int_sel": m_AB_opt_b,
        "pair_AB": pair_AB,
        "pair_AB_opt_a": pair_AB_opt_a,
        "pair_AB_opt_b": pair_AB_opt_b,
        "pair_true": pair_true,
        "pair_full": pair_full,
        "cross_mean_2pt": cross_mean_2pt,
        "psf_err_var_full": var_err_full,
        "psf_err_var_AA": var_err_AA,
        "psf_err_var_BB": var_err_BB,
        "psf_err_cov_AB_unresolved": cov_err_AB,
        "psf_fit_noise_var_half_diff": var_fit_diff_half,
        "fit_noise_cancellation_frac": float(1.0 - cov_err_AB / max(var_err_full, 1e-30)),
        "dgam_full": dgam_full,
        "dgam_A": dgam_A,
        "dgam_B": dgam_B,
        "dgam_diff_half": dgam_diff_half,
    }
