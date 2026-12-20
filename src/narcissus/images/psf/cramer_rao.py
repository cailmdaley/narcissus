"""Exact pixel-level Cramér–Rao bounds, 40-CCD spatial Wiener floors, and multi-epoch E/B propagation.

Provides three linked theoretical-floor components for ground-based weak-lensing PSF modeling
in the reduced-shear ellipticity convention ``g = (g1, g2)`` (matching HSM ``observed_shape.g1/g2``
and ``M_k / T = g / (1 + |g|^2)``):

1. **Single-star pixel-level Fisher matrix & CRB**
   (:func:`star_pixel_derivatives`, :func:`star_pixel_fisher`, :func:`compare_pixel_crb_vs_hsm`):
   exact pixel-space partial derivatives with respect to reduced shear ``(g1, g2)``,
   flux-preserving size ``ln_T``, flux ``ln_F``, centroid ``(dx, dy)``, optional local sky
   background ``(b0, bx, by)``, and optional orthogonalized fourth-moment modes
   ``(m4_0, m4_21, m4_22)``; exact Schur-complement marginalization of nuisance parameters;
   and direct Monte Carlo efficiency comparison against GalSim HSM adaptive moments.

2. **40-CCD exposure-level spatial Wiener / Cramér–Rao floor**
   (:class:`SpatialPriorConfig`, :func:`build_spatial_prior_covariance`,
   :func:`exposure_spatial_crb`):
   exact Bayesian CRB posterior covariance ``K_post = K_fit + K_struct`` at arbitrary test
   positions across the MegaCam focal plane (focal-plane polynomial + per-CCD Legendre
   degree-0/1/2 jumps + cross-CCD anisotropic atmospheric GP, or per-CCD-only degree-2),
   exact algebraic decomposition into fit-noise ``K_fit = W N W^T`` and unresolved structure
   ``K_struct``, and exact deterministic 50/50 star-split cross-covariance ``K_cross_AB``.

3. **Multi-epoch propagation to irreducible angular power spectra**
   (:func:`flat_sky_eb_power_from_maps`, :func:`flat_sky_eb_power_from_cov`,
   :func:`generate_unions_dither_pointings`, :func:`multi_epoch_eb_floor`):
   propagates single-exposure PSF error covariances across dithered MegaCam exposures with
   optional camera rotation and cross-exposure persistence ``r_persist``, galaxy shear
   response ``beta_eff`` and joint-fit weight factor ``f_joint``, into exact noise-free
   analytic expectations ``E[C_ell^EE]`` and ``E[C_ell^BB]`` [sr] via the 2D flat-sky
   spin-2 Fourier trace (plus optional Cholesky Monte Carlo cross-check), binned into UNIONS
   multipole bands ``[300, 1000]``, ``[1000, 2048]``, ``[2048, 2700]`` and a fine log-spaced
   ``ell`` profile.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import cho_factor, cho_solve

from .atmosphere_gp import matern_5_6
from .focal_plane import FocalPlaneLayout

__all__ = [
    "MEGACAM_CCD_NX",
    "MEGACAM_CCD_NY",
    "MEGACAM_PIXEL_SCALE",
    "UNIONS_ELL_BANDS",
    "SpatialPriorConfig",
    "assign_megacam_ccd",
    "build_spatial_prior_covariance",
    "compare_pixel_crb_vs_hsm",
    "exposure_spatial_crb",
    "flat_sky_eb_power_from_cov",
    "flat_sky_eb_power_from_maps",
    "generate_unions_dither_pointings",
    "megacam_40_focal_plane",
    "multi_epoch_eb_floor",
    "star_pixel_derivatives",
    "star_pixel_fisher",
]

# CFHT MegaCam 40-CCD detector geometry matching ShapePipe psfex_reg.py.
MEGACAM_CCD_NX: int = 2048
MEGACAM_CCD_NY: int = 4612
MEGACAM_PIXEL_SCALE: float = 0.187
_MEGACAM_X_GAP_PX: float = 70.0
_MEGACAM_Y_GAP_PX: float = 425.0
_FP_POLY_SCALE_ARCMIN: float = 10000.0 * MEGACAM_PIXEL_SCALE / 60.0

# Standard UNIONS cosmic-shear multipole bands for B-mode floor evaluation.
UNIONS_ELL_BANDS: tuple[tuple[float, float], ...] = (
    (300.0, 1000.0),
    (1000.0, 2048.0),
    (2048.0, 2700.0),
)


# ---------------------------------------------------------------------------
# MegaCam 40-CCD geometry helpers
# ---------------------------------------------------------------------------


def megacam_40_focal_plane(
    *,
    pixel_scale_arcsec: float = MEGACAM_PIXEL_SCALE,
) -> tuple[FocalPlaneLayout, np.ndarray]:
    """Build the 40-CCD CFHT MegaCam layout and per-CCD bounding boxes in arcminutes.

    Returns ``(layout, ccd_boxes)`` where ``ccd_boxes`` has shape ``(40, 4)`` storing
    ``[u_min, u_max, v_min, v_max]`` [arcmin] for each chip (36 main 9x4 + 4 ear CCDs 36–39).
    """
    nx, ny = MEGACAM_CCD_NX, MEGACAM_CCD_NY
    dx_step = _MEGACAM_X_GAP_PX + nx
    dy_step = _MEGACAM_Y_GAP_PX + ny
    xc = 0.5 * nx
    yc = 0.5 * ny
    am_per_px = float(pixel_scale_arcsec) / 60.0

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

    centers_px -= centers_px[:36].mean(axis=0, keepdims=True)
    hu = xc * am_per_px
    hv = yc * am_per_px
    scale_1k = 1000.0 * am_per_px

    coef = np.zeros((40, 2, 3), dtype=np.float64)
    boxes = np.zeros((40, 4), dtype=np.float64)
    for c in range(40):
        cu = centers_px[c, 0] * am_per_px
        cv = centers_px[c, 1] * am_per_px
        coef[c, 0] = [cu - hu, scale_1k, 0.0]
        coef[c, 1] = [cv - hv, 0.0, scale_1k]
        boxes[c] = [cu - hu, cu + hu, cv - hv, cv + hv]

    return FocalPlaneLayout(coef=coef, ccd_shape_px=(nx, ny)), boxes


def assign_megacam_ccd(
    u_arcmin: ArrayLike,
    v_arcmin: ArrayLike,
    *,
    ccd_boxes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign focal-plane coordinates ``(u, v)`` [arcmin] to MegaCam CCD index ``0..39``.

    Points falling outside all 40 chips (or inside inter-chip gaps) receive ``ccd = -1``
    and ``(u_loc, v_loc) = (0, 0)``. Inside a chip, ``(u_loc, v_loc)`` lie in ``[-1, 1]^2``.
    """
    if ccd_boxes is None:
        _, ccd_boxes = megacam_40_focal_plane()
    u = np.asarray(u_arcmin, dtype=np.float64)
    v = np.asarray(v_arcmin, dtype=np.float64)
    in_u = (u[:, None] >= ccd_boxes[None, :, 0]) & (u[:, None] <= ccd_boxes[None, :, 1])
    in_v = (v[:, None] >= ccd_boxes[None, :, 2]) & (v[:, None] <= ccd_boxes[None, :, 3])
    hit = in_u & in_v
    any_hit = np.any(hit, axis=1)
    ccd = np.where(any_hit, np.argmax(hit, axis=1), -1).astype(np.int64)

    u_loc = np.zeros_like(u)
    v_loc = np.zeros_like(v)
    if np.any(any_hit):
        c_ok = ccd[any_hit]
        b = ccd_boxes[c_ok]
        u_mid = 0.5 * (b[:, 0] + b[:, 1])
        v_mid = 0.5 * (b[:, 2] + b[:, 3])
        u_half = np.maximum(0.5 * (b[:, 1] - b[:, 0]), 1e-12)
        v_half = np.maximum(0.5 * (b[:, 3] - b[:, 2]), 1e-12)
        u_loc[any_hit] = (u[any_hit] - u_mid) / u_half
        v_loc[any_hit] = (v[any_hit] - v_mid) / v_half
    return ccd, u_loc, v_loc


# ---------------------------------------------------------------------------
# 1. Exact Single-Star Pixel-Level Derivatives, Fisher Matrix & CRB
# ---------------------------------------------------------------------------


def _orthogonalize_against(vec: np.ndarray, basis_cols: Sequence[np.ndarray]) -> np.ndarray:
    """Gram-Schmidt project ``vec`` orthogonal to ``basis_cols`` in the Euclidean inner product."""
    out = np.asarray(vec, dtype=np.float64).ravel().copy()
    if not basis_cols:
        return out.reshape(vec.shape)
    q_mat, _ = np.linalg.qr(
        np.column_stack([np.asarray(b, dtype=np.float64).ravel() for b in basis_cols]),
        mode="reduced",
    )
    out = out - q_mat @ (q_mat.T @ out)
    # Second pass guarantees full orthogonality to machine precision.
    out = out - q_mat @ (q_mat.T @ out)
    return out.reshape(vec.shape)


def _galsim_fd_derivatives(
    s_norm: np.ndarray,
    pixel_scale: float,
    xc_px: float,
    yc_px: float,
    *,
    fd_step: float = 1e-4,
    deconvolve_pixel: bool = False,
) -> dict[str, np.ndarray]:
    """Central finite-difference pixel derivatives using ``galsim.InterpolatedImage``."""
    import galsim

    ny, nx = s_norm.shape
    scale = float(pixel_scale)
    eps = float(fd_step)
    im = galsim.ImageD(np.ascontiguousarray(s_norm, dtype=np.float64), scale=scale)
    dx_c = (xc_px - 0.5 * (nx - 1)) * scale
    dy_c = (yc_px - 0.5 * (ny - 1)) * scale

    if deconvolve_pixel:
        interp = galsim.InterpolatedImage(
            im, x_interpolant="quintic", use_true_center=True, pad_factor=4.0
        )
        base = galsim.Convolve(interp, galsim.Deconvolve(galsim.Pixel(scale)))
        draw_method = "auto"
    else:
        base = galsim.InterpolatedImage(
            im,
            x_interpolant=galsim.Lanczos(max(nx, ny)),
            use_true_center=True,
            calculate_stepk=False,
            calculate_maxk=False,
        )
        draw_method = "no_pixel"

    centered = base.shift(-dx_c, -dy_c)

    def _draw(obj: Any) -> np.ndarray:
        return obj.shift(dx_c, dy_c).drawImage(
            nx=nx, ny=ny, scale=scale, method=draw_method, dtype=np.float64
        ).array

    d_g1 = (_draw(centered.shear(g1=eps)) - _draw(centered.shear(g1=-eps))) / (2.0 * eps)
    d_g2 = (_draw(centered.shear(g2=eps)) - _draw(centered.shear(g2=-eps))) / (2.0 * eps)
    d_lnt = (
        _draw(centered.dilate(float(np.exp(0.5 * eps))))
        - _draw(centered.dilate(float(np.exp(-0.5 * eps))))
    ) / (2.0 * eps)
    d_dx = (_draw(centered.shift(eps, 0.0)) - _draw(centered.shift(-eps, 0.0))) / (2.0 * eps)
    d_dy = (_draw(centered.shift(0.0, eps)) - _draw(centered.shift(0.0, -eps))) / (2.0 * eps)
    return {
        "g1": d_g1,
        "g2": d_g2,
        "ln_T": d_lnt,
        "dx": d_dx,
        "dy": d_dy,
    }


def star_pixel_derivatives(
    stamp: ArrayLike,
    pixel_scale: float,
    *,
    include_higher_modes: bool = False,
    include_sky: bool = False,
    method: Literal["spectral", "galsim"] = "spectral",
    fd_step: float = 1e-4,
    fft_pad: int = 8,
    deconvolve_pixel: bool = False,
) -> dict[str, Any]:
    """Compute exact pixel-space partial derivatives of a unit-sum 2D PSF stamp ``S``.

    For coordinates ``(x, y)`` [arcsec] relative to the stamp's light centroid:
    - Centroid shift ``(dx, dy)`` [arcsec]: ``dS/d(dx) = -dS/dx``, ``dS/d(dy) = -dS/dy``.
    - Area-preserving reduced shear ``(g1, g2)``:
      ``dS/dg1 = -x (dS/dx) + y (dS/dy)``, ``dS/dg2 = -y (dS/dx) - x (dS/dy)``.
    - Flux-preserving size dilation ``ln_T`` (``sigma -> sigma * exp(d(ln T)/2)``):
      ``dS/d(ln T) = -S - 0.5 * (x dS/dx + y dS/dy)``.
    - Log-flux ``ln_F``: ``d(F S)/d(ln F) = F S`` (returned at unit flux as ``S``).
    - Optional sky nuisance ``(b0, bx, by)`` [in units of ``F``]: ``[1, x, y]``.
    - Optional orthogonalized 4th-moment modes (``include_higher_modes=True``):
      radial-kurtosis ``m4_0`` (``(r^2 / T_0)^2 S`` orthogonalized to ``S`` and ``dS/d(ln T)``)
      and spin-2 core-vs-wing twist modes ``m4_21, m4_22``
      (``(r^2 / T_0 - 1) * dS/dg{1,2}`` orthogonalized to all 2nd-moment, flux, and centroid modes).

    Parameters
    ----------
    stamp : ArrayLike
        Clean 2D PSF stamp of shape ``(ny, nx)`` with positive total flux (normalized to unit sum).
    pixel_scale : float
        Pixel scale [arcsec/px].
    include_higher_modes : bool, optional
        Include orthogonalized 4th-moment shape modes ``(m4_0, m4_21, m4_22)``.
    include_sky : bool, optional
        Include local linear sky-background nuisance modes ``(b0, bx, by)``.
    method : {"spectral", "galsim"}, optional
        ``"spectral"`` uses zero-padded FFT spectral derivatives (fast, vectorized);
        ``"galsim"`` uses central finite differences on ``galsim.InterpolatedImage``.
    fd_step : float, optional
        Central finite-difference step for ``method="galsim"``.
    fft_pad : int, optional
        Zero-padding margin [px] on each side for ``method="spectral"``.
    deconvolve_pixel : bool, optional
        For ``method="galsim"``, deconvolve ``galsim.Pixel(pixel_scale)`` before applying
        shear/dilation and re-integrate over the fixed detector pixel.
    """
    arr = np.asarray(stamp, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"stamp must be 2D, got shape {arr.shape}")
    s_sum = float(np.sum(arr))
    if not np.isfinite(s_sum) or s_sum <= 0.0:
        raise ValueError(f"stamp must have positive finite sum, got {s_sum}")
    scale = float(pixel_scale)
    if scale <= 0.0:
        raise ValueError(f"pixel_scale must be positive, got {scale}")

    s_norm = arr / s_sum
    ny, nx = s_norm.shape
    yy, xx = np.mgrid[:ny, :nx]
    xc_px = float(np.sum(xx * s_norm))
    yc_px = float(np.sum(yy * s_norm))
    x_arcsec = (xx.astype(np.float64) - xc_px) * scale
    y_arcsec = (yy.astype(np.float64) - yc_px) * scale

    if method == "spectral":
        p = max(int(fft_pad), 0)
        padded = np.pad(s_norm, ((p, p), (p, p)), mode="constant") if p > 0 else s_norm
        py, px = padded.shape
        kx = 2.0 * np.pi * np.fft.fftfreq(px, d=scale)
        ky = 2.0 * np.pi * np.fft.fftfreq(py, d=scale)
        if px % 2 == 0:
            kx[px // 2] = 0.0
        if py % 2 == 0:
            ky[py // 2] = 0.0
        ft = np.fft.fft2(padded)
        ds_dx = np.fft.ifft2(1j * kx[None, :] * ft).real[p : p + ny, p : p + nx]
        ds_dy = np.fft.ifft2(1j * ky[:, None] * ft).real[p : p + ny, p : p + nx]

        derivs: dict[str, np.ndarray] = {
            "g1": -x_arcsec * ds_dx + y_arcsec * ds_dy,
            "g2": -y_arcsec * ds_dx - x_arcsec * ds_dy,
            "ln_T": -s_norm - 0.5 * (x_arcsec * ds_dx + y_arcsec * ds_dy),
            "ln_F": s_norm.copy(),
            "dx": -ds_dx,
            "dy": -ds_dy,
        }
    elif method == "galsim":
        gs_d = _galsim_fd_derivatives(
            s_norm,
            scale,
            xc_px,
            yc_px,
            fd_step=fd_step,
            deconvolve_pixel=deconvolve_pixel,
        )
        derivs = {
            "g1": gs_d["g1"],
            "g2": gs_d["g2"],
            "ln_T": gs_d["ln_T"],
            "ln_F": s_norm.copy(),
            "dx": gs_d["dx"],
            "dy": gs_d["dy"],
        }
    else:
        raise ValueError(f"Unknown method {method!r}; expected 'spectral' or 'galsim'.")

    shape_params: list[str] = ["g1", "g2", "ln_T"]
    nuisance_params: list[str] = ["ln_F", "dx", "dy"]

    if include_higher_modes:
        r2 = x_arcsec * x_arcsec + y_arcsec * y_arcsec
        t0 = max(float(np.sum(np.maximum(s_norm, 0.0) * r2)), 1e-12)
        u2 = r2 / t0
        # Radial kurtosis mode orthogonalized to flux (S) and size (dS/d(ln T)).
        m4_0_raw = (u2 * u2) * s_norm
        m4_0 = _orthogonalize_against(m4_0_raw, [s_norm, derivs["ln_T"]])
        # Spin-2 core-vs-wing twist modes orthogonalized to all 2nd-moment, flux, and centroid modes.
        lower_basis = [
            s_norm,
            derivs["dx"],
            derivs["dy"],
            derivs["g1"],
            derivs["g2"],
            derivs["ln_T"],
            m4_0,
        ]
        m4_21_raw = (u2 - 1.0) * derivs["g1"]
        m4_21 = _orthogonalize_against(m4_21_raw, lower_basis)
        m4_22_raw = (u2 - 1.0) * derivs["g2"]
        m4_22 = _orthogonalize_against(m4_22_raw, lower_basis + [m4_21])

        derivs["m4_0"] = m4_0
        derivs["m4_21"] = m4_21
        derivs["m4_22"] = m4_22
        shape_params.extend(["m4_0", "m4_21", "m4_22"])

    if include_sky:
        derivs["b0"] = np.ones_like(s_norm)
        derivs["bx"] = x_arcsec.copy()
        derivs["by"] = y_arcsec.copy()
        nuisance_params.extend(["b0", "bx", "by"])

    param_names = tuple(shape_params + nuisance_params)
    jacobian = np.stack([derivs[k] for k in param_names], axis=-1)

    return {
        "stamp": s_norm,
        "pixel_scale": scale,
        "x_arcsec": x_arcsec,
        "y_arcsec": y_arcsec,
        "centroid_px": (xc_px, yc_px),
        "derivatives": derivs,
        "shape_params": tuple(shape_params),
        "nuisance_params": tuple(nuisance_params),
        "param_names": param_names,
        "jacobian": jacobian,
        "method": method,
    }


def _scaled_solve(mat: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Diagonally equilibrated symmetric linear solve ``mat @ x = rhs``."""
    d = np.sqrt(np.maximum(np.diag(mat), 1e-300))
    inv_d = 1.0 / d
    mat_s = (mat * inv_d[:, None]) * inv_d[None, :]
    rhs_s = rhs * inv_d[:, None] if rhs.ndim == 2 else rhs * inv_d
    sol_s = np.linalg.solve(mat_s, rhs_s)
    return sol_s * inv_d[:, None] if rhs.ndim == 2 else sol_s * inv_d


def _scaled_inv(mat: np.ndarray) -> np.ndarray:
    """Diagonally equilibrated matrix inverse returning a symmetrized array."""
    n = mat.shape[0]
    inv = _scaled_solve(mat, np.eye(n, dtype=np.float64))
    return 0.5 * (inv + inv.T)


def star_pixel_fisher(
    stamp: ArrayLike,
    flux: float,
    pixel_var: float | ArrayLike,
    pixel_scale: float,
    *,
    badpix: ArrayLike | None = None,
    marginalize_flux: bool = True,
    marginalize_centroid: bool = True,
    marginalize_sky: bool = False,
    include_higher_modes: bool = False,
    method: Literal["spectral", "galsim"] = "spectral",
    fd_step: float = 1e-4,
    fft_pad: int = 8,
    deconvolve_pixel: bool = False,
) -> dict[str, Any]:
    """Compute the exact single-star pixel-level Fisher matrix and Cramér–Rao bound.

    Forms ``F_full = J^T W J`` where ``W = diag((~badpix) / pixel_var)`` and ``J = flux * dS/dtheta``,
    then marginalizes the requested nuisance parameters via the exact Schur complement:
    ``F_marg = F_pp - F_pn @ inv(F_nn) @ F_np``.

    Parameters
    ----------
    stamp : ArrayLike
        Clean 2D PSF stamp ``(ny, nx)`` (normalized to unit sum internally).
    flux : float
        Total star flux ``F`` [ADU or e-].
    pixel_var : float or ArrayLike
        Scalar sky variance or 2D per-pixel variance map ``(ny, nx)`` (e.g. sky + Poisson).
    pixel_scale : float
        Pixel scale [arcsec/px].
    badpix : ArrayLike, optional
        Boolean or integer mask ``(ny, nx)`` where non-zero/True entries are masked out.
    marginalize_flux : bool, optional
        Marginalize unknown total flux ``ln_F`` (default True).
    marginalize_centroid : bool, optional
        Marginalize unknown centroid ``(dx, dy)`` (default True).
    marginalize_sky : bool, optional
        Marginalize local linear sky nuisance ``(b0, bx, by)`` (default False).
    include_higher_modes : bool, optional
        Include orthogonalized 4th-moment shape modes ``(m4_0, m4_21, m4_22)`` in the shape block.
    method : {"spectral", "galsim"}, optional
        Derivative evaluation method passed to :func:`star_pixel_derivatives`.
    """
    f_val = float(flux)
    if not np.isfinite(f_val) or f_val <= 0.0:
        raise ValueError(f"flux must be positive and finite, got {f_val}")

    d_info = star_pixel_derivatives(
        stamp,
        pixel_scale,
        include_higher_modes=include_higher_modes,
        include_sky=marginalize_sky,
        method=method,
        fd_step=fd_step,
        fft_pad=fft_pad,
        deconvolve_pixel=deconvolve_pixel,
    )
    s_norm = d_info["stamp"]
    ny, nx = s_norm.shape

    pvar = np.broadcast_to(np.asarray(pixel_var, dtype=np.float64), (ny, nx))
    if np.any(pvar <= 0.0) or not np.all(np.isfinite(pvar)):
        raise ValueError("pixel_var must be strictly positive and finite everywhere.")

    if badpix is None:
        valid = np.ones((ny, nx), dtype=bool)
    else:
        bp = np.asarray(badpix)
        if bp.shape != (ny, nx):
            raise ValueError(f"badpix shape {bp.shape} does not match stamp shape {(ny, nx)}")
        valid = ~bp.astype(bool)

    w_flat = (valid.astype(np.float64) / pvar).ravel()
    snr_opt = float(np.sqrt(np.sum(w_flat * (f_val * s_norm.ravel()) ** 2)))

    param_names: tuple[str, ...] = d_info["param_names"]
    j_flat = (f_val * d_info["jacobian"]).reshape(-1, len(param_names))
    fisher_full = j_flat.T @ (w_flat[:, None] * j_flat)
    fisher_full = 0.5 * (fisher_full + fisher_full.T)

    # Identify kept shape parameters vs marginalized nuisance parameters.
    shape_set = set(d_info["shape_params"])
    nuis_to_marg: set[str] = set()
    if marginalize_flux:
        nuis_to_marg.add("ln_F")
    if marginalize_centroid:
        nuis_to_marg.update({"dx", "dy"})
    if marginalize_sky:
        nuis_to_marg.update({"b0", "bx", "by"})

    shape_idx = [i for i, k in enumerate(param_names) if k in shape_set]
    nuis_idx = [i for i, k in enumerate(param_names) if k in nuis_to_marg]
    shape_names = tuple(param_names[i] for i in shape_idx)
    nuis_names = tuple(param_names[i] for i in nuis_idx)

    f_pp = fisher_full[np.ix_(shape_idx, shape_idx)]
    if nuis_idx:
        f_pn = fisher_full[np.ix_(shape_idx, nuis_idx)]
        f_nn = fisher_full[np.ix_(nuis_idx, nuis_idx)]
        f_marg = f_pp - f_pn @ _scaled_solve(f_nn, f_pn.T)
        f_marg = 0.5 * (f_marg + f_marg.T)
    else:
        f_marg = f_pp.copy()

    cov_crb = _scaled_inv(f_marg)
    cov_full = _scaled_inv(fisher_full)

    name_to_idx = {k: i for i, k in enumerate(param_names)}
    sigma_g1 = float(np.sqrt(max(cov_crb[0, 0], 0.0)))
    sigma_g2 = float(np.sqrt(max(cov_crb[1, 1], 0.0)))
    sigma_lnt = float(np.sqrt(max(cov_crb[2, 2], 0.0)))
    sigma_lnf = float(np.sqrt(max(cov_full[name_to_idx["ln_F"], name_to_idx["ln_F"]], 0.0)))
    sigma_dx = float(np.sqrt(max(cov_full[name_to_idx["dx"], name_to_idx["dx"]], 0.0)))
    sigma_dy = float(np.sqrt(max(cov_full[name_to_idx["dy"], name_to_idx["dy"]], 0.0)))

    return {
        "fisher_shape": f_marg,
        "cov_crb": cov_crb,
        "sigma_g1": sigma_g1,
        "sigma_g2": sigma_g2,
        "sigma_lnT": sigma_lnt,
        "sigma_lnF": sigma_lnf,
        "sigma_dx": sigma_dx,
        "sigma_dy": sigma_dy,
        "snr_opt": snr_opt,
        "fisher_full": fisher_full,
        "cov_full": cov_full,
        "param_names": param_names,
        "shape_param_names": shape_names,
        "nuisance_param_names": nuis_names,
        "n_valid_pixels": int(np.sum(valid)),
        "method": method,
    }


def _measure_hsm_shape_lnt(
    img: np.ndarray,
    pixel_scale: float,
    badpix_img: Any | None = None,
) -> tuple[float, float, float] | None:
    """Run GalSim HSM adaptive moments and return ``(g1, g2, ln_T)`` or ``None`` on failure."""
    import galsim

    im = galsim.Image(np.ascontiguousarray(img, dtype=np.float64), scale=1.0)
    res = galsim.hsm.FindAdaptiveMom(im, badpix=badpix_img, strict=False)
    if res.moments_status != 0 or not np.isfinite(res.moments_sigma) or res.moments_sigma <= 0.0:
        return None
    g1 = float(res.observed_shape.g1)
    g2 = float(res.observed_shape.g2)
    t_val = 2.0 * (float(res.moments_sigma) * float(pixel_scale)) ** 2
    if not (np.isfinite(g1) and np.isfinite(g2) and np.isfinite(t_val) and t_val > 0.0):
        return None
    return g1, g2, float(np.log(t_val))


def compare_pixel_crb_vs_hsm(
    stamp: ArrayLike,
    flux: float,
    pixel_var: float | ArrayLike,
    pixel_scale: float,
    *,
    badpix: ArrayLike | None = None,
    n_mc: int = 400,
    seed: int = 0,
    marginalize_sky: bool = False,
    method: Literal["spectral", "galsim"] = "spectral",
    n_bootstrap: int = 200,
) -> dict[str, Any]:
    """Compare exact single-star pixel CRB against empirical GalSim HSM adaptive-moment variance.

    Draws ``n_mc`` independent Gaussian noise realizations ``N(0, pixel_var)`` on ``flux * S``,
    measures ``(g1, g2, ln_T)`` with ``galsim.hsm.FindAdaptiveMom`` (respecting ``badpix``),
    and returns both empirical HSM covariance and variance efficiency ratios
    ``eta_g = var_hsm_g / var_crb_g`` and ``eta_lnT = var_hsm_lnT / var_crb_lnT`` with
    bootstrap standard errors.
    """
    import galsim

    crb = star_pixel_fisher(
        stamp,
        flux,
        pixel_var,
        pixel_scale,
        badpix=badpix,
        marginalize_sky=marginalize_sky,
        method=method,
    )
    d_info = star_pixel_derivatives(stamp, pixel_scale, method=method)
    s_norm = d_info["stamp"]
    ny, nx = s_norm.shape
    scale = float(pixel_scale)
    f_val = float(flux)

    pvar = np.broadcast_to(np.asarray(pixel_var, dtype=np.float64), (ny, nx))
    sigma_pix = np.sqrt(pvar)
    bp_img = None
    bp_bool = np.zeros((ny, nx), dtype=bool)
    if badpix is not None:
        bp_bool = np.asarray(badpix, dtype=bool)
        bp_img = galsim.Image(np.ascontiguousarray(bp_bool, dtype=np.int32), scale=1.0)

    # Outer-annulus linear sky-plane projector for sky-invariant HSM when marginalize_sky=True.
    sky_proj: tuple[np.ndarray, np.ndarray] | None = None
    if marginalize_sky:
        yy_s, xx_s = np.mgrid[:ny, :nx]
        r_px = np.hypot(xx_s - 0.5 * (nx - 1), yy_s - 0.5 * (ny - 1))
        ann = (r_px >= max(0.35 * min(ny, nx), 9.0)) & (~bp_bool)
        if int(np.sum(ann)) >= 12:
            x_full = d_info["x_arcsec"].ravel()
            y_full = d_info["y_arcsec"].ravel()
            b_full = np.column_stack([np.ones(ny * nx), x_full, y_full])
            b_ann = b_full[ann.ravel()]
            # OLS projector P = (B_ann^T B_ann)^{-1} B_ann^T
            pinv_ann = np.linalg.pinv(b_ann)
            sky_proj = (b_full, pinv_ann, ann.ravel())

    def _prep_for_hsm(img_in: np.ndarray) -> np.ndarray:
        if sky_proj is None:
            return img_in
        b_full, pinv_ann, ann_flat = sky_proj
        coef = pinv_ann @ img_in.ravel()[ann_flat]
        return img_in - (b_full @ coef).reshape(ny, nx)

    # Noiseless HSM baseline and local linear response R = d(HSM)/d(g1, g2, ln_T).
    base_hsm = _measure_hsm_shape_lnt(_prep_for_hsm(f_val * s_norm), scale, bp_img)
    response_hsm = np.full((3, 3), np.nan, dtype=np.float64)
    if base_hsm is not None:
        eps = 1e-4
        for j, pname in enumerate(("g1", "g2", "ln_T")):
            dp = d_info["derivatives"][pname]
            vp = _measure_hsm_shape_lnt(_prep_for_hsm(f_val * (s_norm + eps * dp)), scale, bp_img)
            vm = _measure_hsm_shape_lnt(_prep_for_hsm(f_val * (s_norm - eps * dp)), scale, bp_img)
            if vp is not None and vm is not None:
                response_hsm[:, j] = (np.asarray(vp) - np.asarray(vm)) / (2.0 * eps)

    rng = np.random.default_rng(int(seed))
    mean_img = f_val * s_norm
    samples: list[tuple[float, float, float]] = []
    for _ in range(int(n_mc)):
        noisy = mean_img + rng.normal(0.0, sigma_pix)
        meas = _measure_hsm_shape_lnt(_prep_for_hsm(noisy), scale, bp_img)
        if meas is not None:
            samples.append(meas)

    n_ok = len(samples)
    fail_rate = 1.0 - float(n_ok) / float(max(int(n_mc), 1))
    cov_crb = crb["cov_crb"][:3, :3]

    if n_ok < 3:
        nan3 = np.full((3, 3), np.nan, dtype=np.float64)
        return {
            "crb": crb,
            "cov_crb": cov_crb,
            "cov_hsm": nan3,
            "sigma_crb_g1": crb["sigma_g1"],
            "sigma_crb_g2": crb["sigma_g2"],
            "sigma_crb_lnT": crb["sigma_lnT"],
            "sigma_hsm_g1": float("nan"),
            "sigma_hsm_g2": float("nan"),
            "sigma_hsm_lnT": float("nan"),
            "fail_rate": fail_rate,
            "n_ok": n_ok,
            "n_mc": int(n_mc),
            "eta_g": float("nan"),
            "eta_g1": float("nan"),
            "eta_g2": float("nan"),
            "eta_lnT": float("nan"),
            "eta_g_se": float("nan"),
            "eta_g1_se": float("nan"),
            "eta_g2_se": float("nan"),
            "eta_lnT_se": float("nan"),
            "response_hsm": response_hsm,
        }

    arr_raw = np.asarray(samples, dtype=np.float64)
    cov_hsm_raw = np.cov(arr_raw, rowvar=False, ddof=1)
    # Apply response-debiased CRB comparison: R^{-1} Cov(theta_hat) R^{-T} >= F^{-1}.
    if np.all(np.isfinite(response_hsm)) and abs(float(np.linalg.det(response_hsm))) > 1e-4:
        r_inv = np.linalg.inv(response_hsm)
        arr = arr_raw @ r_inv.T
    else:
        arr = arr_raw
    cov_hsm = np.cov(arr, rowvar=False, ddof=1)
    var_crb_g = float(cov_crb[0, 0] + cov_crb[1, 1])
    var_hsm_g = float(cov_hsm[0, 0] + cov_hsm[1, 1])
    var_hsm_g_raw = float(cov_hsm_raw[0, 0] + cov_hsm_raw[1, 1])

    eta_g1 = float(cov_hsm[0, 0] / cov_crb[0, 0])
    eta_g2 = float(cov_hsm[1, 1] / cov_crb[1, 1])
    eta_g = float(var_hsm_g / var_crb_g)
    eta_lnt = float(cov_hsm[2, 2] / cov_crb[2, 2])
    eta_g_raw = float(var_hsm_g_raw / var_crb_g)
    eta_lnt_raw = float(cov_hsm_raw[2, 2] / cov_crb[2, 2])

    # Bootstrap standard errors on variance efficiency ratios.
    n_boot = max(int(n_bootstrap), 0)
    if n_boot >= 10:
        b_rng = np.random.default_rng(int(seed) + 100003)
        idx = b_rng.integers(0, n_ok, size=(n_boot, n_ok))
        b_arr = arr[idx]  # (n_boot, n_ok, 3)
        b_vars = np.var(b_arr, axis=1, ddof=1)  # (n_boot, 3)
        eta_g1_se = float(np.std(b_vars[:, 0] / cov_crb[0, 0], ddof=1))
        eta_g2_se = float(np.std(b_vars[:, 1] / cov_crb[1, 1], ddof=1))
        eta_g_se = float(np.std((b_vars[:, 0] + b_vars[:, 1]) / var_crb_g, ddof=1))
        eta_lnt_se = float(np.std(b_vars[:, 2] / cov_crb[2, 2], ddof=1))
    else:
        # Asymptotic Gaussian-sample variance-ratio SE: sqrt(2 / (n_ok - 1)).
        fac = float(np.sqrt(2.0 / max(n_ok - 1, 1)))
        eta_g1_se = eta_g1 * fac
        eta_g2_se = eta_g2 * fac
        eta_g_se = eta_g * float(np.sqrt(1.0 / max(n_ok - 1, 1)))
        eta_lnt_se = eta_lnt * fac

    return {
        "crb": crb,
        "cov_crb": cov_crb,
        "cov_hsm": cov_hsm,
        "cov_hsm_raw": cov_hsm_raw,
        "sigma_crb_g1": crb["sigma_g1"],
        "sigma_crb_g2": crb["sigma_g2"],
        "sigma_crb_lnT": crb["sigma_lnT"],
        "sigma_hsm_g1": float(np.sqrt(max(cov_hsm[0, 0], 0.0))),
        "sigma_hsm_g2": float(np.sqrt(max(cov_hsm[1, 1], 0.0))),
        "sigma_hsm_lnT": float(np.sqrt(max(cov_hsm[2, 2], 0.0))),
        "fail_rate": fail_rate,
        "n_ok": n_ok,
        "n_mc": int(n_mc),
        "eta_g": eta_g,
        "eta_g1": eta_g1,
        "eta_g2": eta_g2,
        "eta_lnT": eta_lnt,
        "eta_g_raw": eta_g_raw,
        "eta_lnT_raw": eta_lnt_raw,
        "eta_g_se": eta_g_se,
        "eta_g1_se": eta_g1_se,
        "eta_g2_se": eta_g2_se,
        "eta_lnT_se": eta_lnt_se,
        "response_hsm": response_hsm,
    }


# ---------------------------------------------------------------------------
# 2. Exact 40-CCD Exposure-Level Spatial Wiener / Cramér–Rao Floor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpatialPriorConfig:
    """Spatial prior covariance specification for a 40-CCD MegaCam exposure PSF field.

    Parameters
    ----------
    fp_deg : int
        Global focal-plane 2D polynomial degree (set ``< 0`` to disable).
    fp_rms : float
        Prior RMS per focal-plane monomial mode (``0.0`` disables; ``np.inf`` denotes an
        unregularized improper flat prior solved via universal kriging / GLS).
    fp_scale_arcmin : float
        Coordinate normalization scale [arcmin] for focal-plane monomials (default ``31.17'``
        matching ShapePipe ``10,000`` MegaCam pixels).
    ccd_jump_rms : tuple[float, float, float]
        Per-CCD independent orthonormal Legendre degree ``(0, 1, 2)`` mode RMS ``(c0, c1, c2)``.
        Each entry may be ``0.0`` (disabled), finite, or ``np.inf`` (unregularized per-CCD mode).
    gp_amp : float
        Cross-CCD atmospheric GP marginal RMS (``0.0`` disables).
    gp_corr_arcmin : float
        Atmospheric GP isotropic correlation length [arcmin].
    kernel_kind : {"exp", "matern32", "matern56"}
        Stationary correlation kernel family.
    aniso_ratio : float
        Along-wind to across-wind correlation-length ratio (area-preserving:
        ``l_along = l * sqrt(aniso_ratio)``, ``l_across = l / sqrt(aniso_ratio)``).
    wind_angle_rad : float
        Wind direction angle [rad] measured counterclockwise from ``+u``.
    per_ccd_only : bool
        When True, zeroes out focal-plane polynomial and cross-CCD GP terms so the prior
        is strictly block-diagonal per CCD (degree-2 Legendre per chip).
    """

    fp_deg: int = 8
    fp_rms: float = 0.1
    fp_scale_arcmin: float = _FP_POLY_SCALE_ARCMIN
    ccd_jump_rms: tuple[float, float, float] = (0.0023, 0.00093, 0.0002)
    gp_amp: float = 0.0095
    gp_corr_arcmin: float = 30.0
    kernel_kind: Literal["exp", "matern32", "matern56"] = "matern32"
    aniso_ratio: float = 1.0
    wind_angle_rad: float = 0.0
    per_ccd_only: bool = False


def _fp_poly_basis(
    u_arcmin: np.ndarray,
    v_arcmin: np.ndarray,
    degree: int,
    scale_arcmin: float = _FP_POLY_SCALE_ARCMIN,
) -> np.ndarray:
    """2D focal-plane monomial basis up to total degree ``degree``, shape ``(N, p)``."""
    deg = int(degree)
    n = len(u_arcmin)
    if deg < 0:
        return np.zeros((n, 0), dtype=np.float64)
    x = np.asarray(u_arcmin, dtype=np.float64) / float(scale_arcmin)
    y = np.asarray(v_arcmin, dtype=np.float64) / float(scale_arcmin)
    return np.column_stack(
        [(x**i) * (y ** (d - i)) for d in range(deg + 1) for i in range(d + 1)]
    )


def _legendre2_basis(u_loc: np.ndarray, v_loc: np.ndarray) -> np.ndarray:
    """Orthonormal Legendre degree-2 basis on ``[-1, 1]^2``, shape ``(N, 6)``."""
    s3 = np.sqrt(3.0)
    s5 = np.sqrt(5.0)
    return np.column_stack(
        [
            np.ones_like(u_loc),
            s3 * u_loc,
            s3 * v_loc,
            s5 * 0.5 * (3.0 * u_loc * u_loc - 1.0),
            3.0 * u_loc * v_loc,
            s5 * 0.5 * (3.0 * v_loc * v_loc - 1.0),
        ]
    )


def _resolve_ccd_local_coords(
    u_a: np.ndarray,
    v_a: np.ndarray,
    ccd_a: np.ndarray,
    u_b: np.ndarray | None = None,
    v_b: np.ndarray | None = None,
    ccd_b: np.ndarray | None = None,
    *,
    ccd_boxes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Compute per-CCD normalized chip coordinates ``(u_loc, v_loc) in [-1, 1]^2``."""
    if ccd_boxes is not None:
        boxes = np.asarray(ccd_boxes, dtype=np.float64)

        def _map(u: np.ndarray, v: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            c_clip = np.clip(c, 0, len(boxes) - 1)
            b = boxes[c_clip]
            u_mid = 0.5 * (b[:, 0] + b[:, 1])
            v_mid = 0.5 * (b[:, 2] + b[:, 3])
            u_half = np.maximum(0.5 * (b[:, 1] - b[:, 0]), 1e-9)
            v_half = np.maximum(0.5 * (b[:, 3] - b[:, 2]), 1e-9)
            return (u - u_mid) / u_half, (v - v_mid) / v_half

        ula, vla = _map(u_a, v_a, ccd_a)
        if u_b is None or v_b is None or ccd_b is None:
            return ula, vla, None, None
        ulb, vlb = _map(u_b, v_b, ccd_b)
        return ula, vla, ulb, vlb

    all_u = u_a if u_b is None else np.concatenate([u_a, u_b])
    all_v = v_a if v_b is None else np.concatenate([v_a, v_b])
    all_c = ccd_a if ccd_b is None else np.concatenate([ccd_a, ccd_b])
    max_c = int(all_c.max()) if all_c.size else -1
    boxes_inf = np.zeros((max(max_c + 1, 1), 4), dtype=np.float64)
    boxes_inf[:, 1] = 1.0
    boxes_inf[:, 3] = 1.0
    for cid in np.unique(all_c):
        if cid < 0:
            continue
        m = all_c == cid
        u0, u1 = float(all_u[m].min()), float(all_u[m].max())
        v0, v1 = float(all_v[m].min()), float(all_v[m].max())
        if u1 - u0 < 1e-9:
            u0, u1 = u0 - 1.0, u1 + 1.0
        if v1 - v0 < 1e-9:
            v0, v1 = v0 - 1.0, v1 + 1.0
        boxes_inf[int(cid)] = [u0, u1, v0, v1]
    return _resolve_ccd_local_coords(u_a, v_a, ccd_a, u_b, v_b, ccd_b, ccd_boxes=boxes_inf)


def _gp_kernel_eval(
    u_a: np.ndarray,
    v_a: np.ndarray,
    u_b: np.ndarray,
    v_b: np.ndarray,
    *,
    amp: float,
    corr_arcmin: float,
    kernel_kind: Literal["exp", "matern32", "matern56"],
    aniso_ratio: float = 1.0,
    wind_angle_rad: float = 0.0,
) -> np.ndarray:
    """Evaluate the anisotropic stationary 2D atmospheric GP covariance matrix."""
    if amp <= 0.0 or corr_arcmin <= 0.0:
        return np.zeros((len(u_a), len(u_b)), dtype=np.float64)
    du = u_a[:, None] - u_b[None, :]
    dv = v_a[:, None] - v_b[None, :]
    if abs(float(aniso_ratio) - 1.0) > 1e-12:
        cw = float(np.cos(wind_angle_rad))
        sw = float(np.sin(wind_angle_rad))
        d_along = cw * du + sw * dv
        d_across = -sw * du + cw * dv
        s = float(np.sqrt(max(float(aniso_ratio), 1e-6)))
        r_scaled = np.hypot(d_along / (float(corr_arcmin) * s), d_across / (float(corr_arcmin) / s))
    else:
        r_scaled = np.hypot(du, dv) / float(corr_arcmin)

    if kernel_kind == "exp":
        corr = np.exp(-r_scaled)
    elif kernel_kind == "matern32":
        z = np.sqrt(3.0) * r_scaled
        corr = (1.0 + z) * np.exp(-z)
    elif kernel_kind == "matern56":
        corr = matern_5_6(r_scaled)
    else:
        raise ValueError(
            f"Unknown kernel_kind {kernel_kind!r}; expected 'exp', 'matern32', or 'matern56'."
        )
    return (float(amp) ** 2) * corr


def _split_finite_and_unregularized(
    u: np.ndarray,
    v: np.ndarray,
    ccd: np.ndarray,
    u_loc: np.ndarray,
    v_loc: np.ndarray,
    prior: SpatialPriorConfig,
    ccd_ids: np.ndarray,
) -> np.ndarray:
    """Build the unregularized (improper flat-prior) design matrix ``H`` for infinite-RMS terms."""
    cols: list[np.ndarray] = []
    if not prior.per_ccd_only and prior.fp_deg >= 0 and np.isinf(prior.fp_rms):
        cols.append(_fp_poly_basis(u, v, prior.fp_deg, prior.fp_scale_arcmin))

    c0, c1, c2 = prior.ccd_jump_rms
    inf_flags = [np.isinf(c0), np.isinf(c1), np.isinf(c1), np.isinf(c2), np.isinf(c2), np.isinf(c2)]
    if any(inf_flags):
        psi = _legendre2_basis(u_loc, v_loc)
        inf_cols = [j for j, flg in enumerate(inf_flags) if flg]
        for cid in ccd_ids:
            m = (ccd == cid).astype(np.float64)[:, None]
            cols.append(m * psi[:, inf_cols])

    if not cols:
        return np.zeros((len(u), 0), dtype=np.float64)
    return np.hstack(cols)


def build_spatial_prior_covariance(
    u_a: ArrayLike,
    v_a: ArrayLike,
    ccd_a: ArrayLike,
    u_b: ArrayLike,
    v_b: ArrayLike,
    ccd_b: ArrayLike,
    prior: SpatialPriorConfig,
    *,
    u_loc_a: ArrayLike | None = None,
    v_loc_a: ArrayLike | None = None,
    u_loc_b: ArrayLike | None = None,
    v_loc_b: ArrayLike | None = None,
    ccd_boxes: np.ndarray | None = None,
) -> np.ndarray:
    """Build the finite-variance prior covariance block ``C(a, b)`` for ``SpatialPriorConfig``.

    Terms with infinite RMS (unregularized flat prior) are excluded from the finite covariance
    block and handled analytically via universal kriging / GLS in :func:`exposure_spatial_crb`.
    """
    ua = np.asarray(u_a, dtype=np.float64)
    va = np.asarray(v_a, dtype=np.float64)
    ca = np.asarray(ccd_a, dtype=np.int64)
    ub = np.asarray(u_b, dtype=np.float64)
    vb = np.asarray(v_b, dtype=np.float64)
    cb = np.asarray(ccd_b, dtype=np.int64)

    cov = np.zeros((len(ua), len(ub)), dtype=np.float64)

    # 1. Smooth global focal-plane polynomial.
    if (
        not prior.per_ccd_only
        and prior.fp_deg >= 0
        and np.isfinite(prior.fp_rms)
        and prior.fp_rms > 0.0
    ):
        pa = _fp_poly_basis(ua, va, prior.fp_deg, prior.fp_scale_arcmin)
        pb = _fp_poly_basis(ub, vb, prior.fp_deg, prior.fp_scale_arcmin)
        cov = cov + (float(prior.fp_rms) ** 2) * (pa @ pb.T)

    # 2. Per-CCD independent Legendre deg-0/1/2 jumps.
    c0, c1, c2 = prior.ccd_jump_rms
    finite_rms = np.array(
        [
            c0 if np.isfinite(c0) else 0.0,
            c1 if np.isfinite(c1) else 0.0,
            c1 if np.isfinite(c1) else 0.0,
            c2 if np.isfinite(c2) else 0.0,
            c2 if np.isfinite(c2) else 0.0,
            c2 if np.isfinite(c2) else 0.0,
        ],
        dtype=np.float64,
    )
    if np.any(finite_rms > 0.0):
        if u_loc_a is None or v_loc_a is None or u_loc_b is None or v_loc_b is None:
            ula, vla, ulb, vlb = _resolve_ccd_local_coords(
                ua, va, ca, ub, vb, cb, ccd_boxes=ccd_boxes
            )
        else:
            ula = np.asarray(u_loc_a, dtype=np.float64)
            vla = np.asarray(v_loc_a, dtype=np.float64)
            ulb = np.asarray(u_loc_b, dtype=np.float64)
            vlb = np.asarray(v_loc_b, dtype=np.float64)
        psi_a = _legendre2_basis(ula, vla)
        psi_b = _legendre2_basis(ulb, vlb)
        same_ccd = ((ca[:, None] == cb[None, :]) & (ca[:, None] >= 0)).astype(np.float64)
        cov = cov + same_ccd * ((psi_a * (finite_rms**2)) @ psi_b.T)

    # 3. Cross-CCD atmospheric GP kernel.
    if not prior.per_ccd_only and prior.gp_amp > 0.0 and prior.gp_corr_arcmin > 0.0:
        cov = cov + _gp_kernel_eval(
            ua,
            va,
            ub,
            vb,
            amp=prior.gp_amp,
            corr_arcmin=prior.gp_corr_arcmin,
            kernel_kind=prior.kernel_kind,
            aniso_ratio=prior.aniso_ratio,
            wind_angle_rad=prior.wind_angle_rad,
        )

    return cov


def _deterministic_ccd_split(ccd: np.ndarray, seed: int = 0) -> np.ndarray:
    """Deterministic per-CCD stratified 50/50 boolean split mask ``split_mask_A``."""
    c_arr = np.asarray(ccd, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    mask_a = np.zeros(len(c_arr), dtype=bool)
    for cid in np.unique(c_arr):
        idx = np.flatnonzero(c_arr == cid)
        perm = rng.permutation(idx)
        n_a = len(perm) // 2
        if len(perm) % 2 == 1 and int(cid) % 2 == 0:
            n_a += 1
        mask_a[perm[:n_a]] = True
    return mask_a


def _solve_linear_weights(
    c_tt: np.ndarray,
    c_gt: np.ndarray,
    star_var: np.ndarray,
    h_t: np.ndarray,
    h_g: np.ndarray,
) -> np.ndarray:
    """Compute exact Wiener / Universal Kriging linear estimator weights ``W`` of shape ``(n_g, n_t)``."""
    n_t = len(star_var)
    n_g = c_gt.shape[0]
    p_inf = h_t.shape[1]
    if n_t == 0:
        return np.zeros((n_g, 0), dtype=np.float64)

    has_c = bool(np.any(c_tt != 0.0))
    if not has_c and p_inf == 0:
        return np.zeros((n_g, n_t), dtype=np.float64)

    if not has_c:
        # Pure unregularized GLS: W = H_g (H_t^T N^{-1} H_t)^+ H_t^T N^{-1}.
        inv_var = 1.0 / star_var
        h_invn = h_t.T * inv_var[None, :]
        gram = h_invn @ h_t
        gram = 0.5 * (gram + gram.T)
        # Pseudo-inverse cleanly handles CCDs with fewer stars than polynomial terms.
        gram_pinv = np.linalg.pinv(gram, rcond=1e-12)
        return (h_g @ gram_pinv) @ h_invn

    a_mat = c_tt.copy()
    a_mat[np.diag_indices(n_t)] += star_var
    # Tiny relative jitter only if needed for numerical Cholesky stability.
    try:
        cf = cho_factor(a_mat, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        diag_scale = max(float(np.mean(np.diag(a_mat))), 1e-30)
        a_mat[np.diag_indices(n_t)] += 1e-12 * diag_scale
        cf = cho_factor(a_mat, lower=True, check_finite=False)

    w_gp = cho_solve(cf, c_gt.T, check_finite=False).T  # C_gt @ A^{-1}
    if p_inf == 0:
        return w_gp

    # Universal Kriging: W = W_gp + (H_g - W_gp H_t) (H_t^T A^{-1} H_t)^+ H_t^T A^{-1}.
    a_inv_h = cho_solve(cf, h_t, check_finite=False)  # A^{-1} H_t
    gram = h_t.T @ a_inv_h
    gram = 0.5 * (gram + gram.T)
    gram_pinv = np.linalg.pinv(gram, rcond=1e-12)
    resid_h = h_g - w_gp @ h_t
    return w_gp + (resid_h @ gram_pinv) @ a_inv_h.T


def _bin_covariance_by_separation(
    u: np.ndarray,
    v: np.ndarray,
    cov_mats: Mapping[str, np.ndarray],
    sep_edges_arcmin: np.ndarray,
    *,
    scale_factor: float = 1.0,
) -> dict[str, Any]:
    """Azimuthally bin pairwise covariance matrices ``K[i, j]`` on angular separation bins."""
    n = len(u)
    n_bins = len(sep_edges_arcmin) - 1
    out: dict[str, Any] = {
        "sep_edges_arcmin": sep_edges_arcmin.copy(),
        "theta_arcmin": np.full(n_bins, np.nan, dtype=np.float64),
        "n_pairs": np.zeros(n_bins, dtype=np.int64),
    }
    for name in cov_mats:
        out[name] = np.full(n_bins, np.nan, dtype=np.float64)

    if n < 2:
        return out

    ii, jj = np.triu_indices(n, k=1)
    sep = np.hypot(u[jj] - u[ii], v[jj] - v[ii])
    in_range = (sep >= sep_edges_arcmin[0]) & (sep < sep_edges_arcmin[-1])
    if not np.any(in_range):
        return out

    sel_i = ii[in_range]
    sel_j = jj[in_range]
    sep_in = sep[in_range]
    bins = np.clip(np.digitize(sep_in, sep_edges_arcmin) - 1, 0, n_bins - 1)
    cnt = np.bincount(bins, minlength=n_bins)
    out["n_pairs"] = cnt
    valid = cnt > 0
    safe_cnt = np.where(valid, cnt, 1)
    out["theta_arcmin"] = np.where(
        valid, np.bincount(bins, weights=sep_in, minlength=n_bins) / safe_cnt, np.nan
    )
    for name, mat in cov_mats.items():
        # Symmetrized pair value averages (i, j) and (j, i) cleanly for non-symmetric K_cross_AB.
        pair_val = 0.5 * (mat[sel_i, sel_j] + mat[sel_j, sel_i])
        out[name] = np.where(
            valid,
            float(scale_factor)
            * np.bincount(bins, weights=pair_val, minlength=n_bins)
            / safe_cnt,
            np.nan,
        )
    return out


def exposure_spatial_crb(
    u_train: ArrayLike,
    v_train: ArrayLike,
    ccd_train: ArrayLike,
    star_var: float | ArrayLike,
    u_test: ArrayLike,
    v_test: ArrayLike,
    ccd_test: ArrayLike,
    prior: SpatialPriorConfig | None = None,
    *,
    sep_edges_arcmin: ArrayLike | None = None,
    split_mask_A: ArrayLike | None = None,
    split_seed: int = 0,
    n_components: int = 2,
    ccd_boxes: np.ndarray | None = None,
    estimator_prior: SpatialPriorConfig | None = None,
    estimator_mode: Literal["wiener", "per_ccd_poly_ols"] = "wiener",
    return_matrices: bool = False,
) -> dict[str, Any]:
    """Compute the exact 40-CCD exposure-level spatial Wiener / Cramér–Rao floor.

    Given training-star positions ``(u_train, v_train, ccd_train)`` with per-star per-component
    measurement variance ``star_var`` and test/galaxy positions ``(u_test, v_test, ccd_test)``,
    builds exact prior covariance blocks ``C_tt``, ``C_gt``, ``C_gg`` under ``prior`` and computes:

    - Exact Wiener posterior covariance: ``K_post = C_gg - C_gt @ inv(C_tt + N) @ C_tg``
      (or generalized risk under an explicit mismatched ``estimator_prior`` / ``per_ccd_poly_ols``).
    - Exact algebraic decomposition ``K_post == K_fit + K_struct`` with both matrices PSD:
      ``K_fit = W N W^T`` (propagated star measurement noise) and
      ``K_struct = K_post - K_fit = Cov(W f_t - f_g)`` (unresolved spatial structure + shrinkage).
    - Exact deterministic 50/50 star-split cross-covariance between disjoint halves ``A`` and ``B``:
      ``K_cross_AB = C_gg - W_A C_Ag - C_gB W_B^T + W_A C_AB W_B^T``,
      in which star measurement noise cancels identically.

    Scalar variance summaries (``mean_var_*``) are per-component; angular correlation profiles
    (``rho1_*``) multiply binned pair covariance by ``n_components`` (default ``2`` for spin-2
    Rowe ``rho1 = <de1 de1' + de2 de2'>``).
    """
    cfg = SpatialPriorConfig() if prior is None else prior
    ut = np.asarray(u_train, dtype=np.float64)
    vt = np.asarray(v_train, dtype=np.float64)
    ct = np.asarray(ccd_train, dtype=np.int64)
    ug = np.asarray(u_test, dtype=np.float64)
    vg = np.asarray(v_test, dtype=np.float64)
    cg = np.asarray(ccd_test, dtype=np.int64)
    n_t = len(ut)
    n_g = len(ug)

    svar = np.broadcast_to(np.asarray(star_var, dtype=np.float64), (n_t,)).copy()
    if np.any(svar <= 0.0) or not np.all(np.isfinite(svar)):
        raise ValueError("star_var must be strictly positive and finite.")

    ult, vlt, ulg, vlg = _resolve_ccd_local_coords(
        ut, vt, ct, ug, vg, cg, ccd_boxes=ccd_boxes
    )
    assert ulg is not None and vlg is not None

    # True prior covariance blocks (finite part) and any unregularized flat-prior basis.
    all_ccds = np.unique(np.concatenate([ct[ct >= 0], cg[cg >= 0]]))
    c_tt = build_spatial_prior_covariance(
        ut, vt, ct, ut, vt, ct, cfg, u_loc_a=ult, v_loc_a=vlt, u_loc_b=ult, v_loc_b=vlt
    )
    c_gt = build_spatial_prior_covariance(
        ug, vg, cg, ut, vt, ct, cfg, u_loc_a=ulg, v_loc_a=vlg, u_loc_b=ult, v_loc_b=vlt
    )
    c_gg = build_spatial_prior_covariance(
        ug, vg, cg, ug, vg, cg, cfg, u_loc_a=ulg, v_loc_a=vlg, u_loc_b=ulg, v_loc_b=vlg
    )
    h_t_true = _split_finite_and_unregularized(ut, vt, ct, ult, vlt, cfg, all_ccds)
    h_g_true = _split_finite_and_unregularized(ug, vg, cg, ulg, vlg, cfg, all_ccds)

    # Determine estimator configuration (matched Wiener CRB by default).
    if estimator_mode == "per_ccd_poly_ols":
        est_cfg = SpatialPriorConfig(
            fp_deg=-1,
            fp_rms=0.0,
            ccd_jump_rms=(np.inf, np.inf, np.inf),
            gp_amp=0.0,
            per_ccd_only=True,
        )
        matched = False
    elif estimator_mode == "wiener":
        if estimator_prior is None or estimator_prior == cfg:
            est_cfg = cfg
            matched = True
        else:
            est_cfg = estimator_prior
            matched = False
    else:
        raise ValueError(
            f"Unknown estimator_mode {estimator_mode!r}; expected 'wiener' or 'per_ccd_poly_ols'."
        )

    if matched:
        c_tt_est, c_gt_est = c_tt, c_gt
        h_t_est, h_g_est = h_t_true, h_g_true
    else:
        c_tt_est = build_spatial_prior_covariance(
            ut, vt, ct, ut, vt, ct, est_cfg, u_loc_a=ult, v_loc_a=vlt, u_loc_b=ult, v_loc_b=vlt
        )
        c_gt_est = build_spatial_prior_covariance(
            ug, vg, cg, ut, vt, ct, est_cfg, u_loc_a=ulg, v_loc_a=vlg, u_loc_b=ult, v_loc_b=vlt
        )
        h_t_est = _split_finite_and_unregularized(ut, vt, ct, ult, vlt, est_cfg, all_ccds)
        h_g_est = _split_finite_and_unregularized(ug, vg, cg, ulg, vlg, est_cfg, all_ccds)

    # Full training-set estimator weights W and exact posterior decomposition.
    w_full = _solve_linear_weights(c_tt_est, c_gt_est, svar, h_t_est, h_g_est)
    k_fit = (w_full * svar[None, :]) @ w_full.T
    k_fit = 0.5 * (k_fit + k_fit.T)

    if matched and h_t_true.shape[1] == 0:
        # Exact Wiener closed form K_post = C_gg - W C_tg, then K_struct = K_post - K_fit.
        k_post = c_gg - w_full @ c_gt.T
        k_post = 0.5 * (k_post + k_post.T)
        k_struct = k_post - k_fit
        k_struct = 0.5 * (k_struct + k_struct.T)
    else:
        k_struct = c_gg - w_full @ c_gt.T - c_gt @ w_full.T + w_full @ (c_tt @ w_full.T)
        k_struct = 0.5 * (k_struct + k_struct.T)
        k_post = k_struct + k_fit
        k_post = 0.5 * (k_post + k_post.T)

    # Deterministic 50/50 split into disjoint halves A and B.
    if split_mask_A is None:
        mask_a = _deterministic_ccd_split(ct, seed=split_seed)
    else:
        mask_a = np.asarray(split_mask_A, dtype=bool)
        if mask_a.shape != (n_t,):
            raise ValueError(f"split_mask_A shape {mask_a.shape} does not match n_train {n_t}")
    idx_a = np.flatnonzero(mask_a)
    idx_b = np.flatnonzero(~mask_a)

    w_a = _solve_linear_weights(
        c_tt_est[np.ix_(idx_a, idx_a)],
        c_gt_est[:, idx_a],
        svar[idx_a],
        h_t_est[idx_a],
        h_g_est,
    )
    w_b = _solve_linear_weights(
        c_tt_est[np.ix_(idx_b, idx_b)],
        c_gt_est[:, idx_b],
        svar[idx_b],
        h_t_est[idx_b],
        h_g_est,
    )

    c_ag = c_gt[:, idx_a].T
    c_gb = c_gt[:, idx_b]
    c_ab = c_tt[np.ix_(idx_a, idx_b)]
    k_cross_ab = c_gg - w_a @ c_ag - c_gb @ w_b.T + w_a @ (c_ab @ w_b.T)
    k_cross_sym = 0.5 * (k_cross_ab + k_cross_ab.T)

    mean_var_post = float(np.mean(np.diag(k_post))) if n_g > 0 else float("nan")
    mean_var_fit = float(np.mean(np.diag(k_fit))) if n_g > 0 else float("nan")
    mean_var_struct = float(np.mean(np.diag(k_struct))) if n_g > 0 else float("nan")
    mean_var_cross = float(np.mean(np.diag(k_cross_ab))) if n_g > 0 else float("nan")

    if sep_edges_arcmin is None:
        sep_edges = np.geomspace(0.5, 45.0, 11)
    else:
        sep_edges = np.asarray(sep_edges_arcmin, dtype=np.float64)

    binned = _bin_covariance_by_separation(
        ug,
        vg,
        {
            "rho1_post": k_post,
            "rho1_fit": k_fit,
            "rho1_struct": k_struct,
            "rho1_cross_AB": k_cross_sym,
        },
        sep_edges,
        scale_factor=float(n_components),
    )

    result: dict[str, Any] = {
        "n_train": n_t,
        "n_train_A": int(len(idx_a)),
        "n_train_B": int(len(idx_b)),
        "n_test": n_g,
        "n_components": int(n_components),
        "mean_var_post": mean_var_post,
        "mean_var_fit": mean_var_fit,
        "mean_var_struct": mean_var_struct,
        "mean_var_cross_AB": mean_var_cross,
        "rms_post": float(np.sqrt(max(mean_var_post, 0.0))),
        "rms_fit": float(np.sqrt(max(mean_var_fit, 0.0))),
        "rms_struct": float(np.sqrt(max(mean_var_struct, 0.0))),
        "rms_cross_AB": float(np.sqrt(max(mean_var_cross, 0.0))),
        "sep_edges_arcmin": binned["sep_edges_arcmin"],
        "theta_arcmin": binned["theta_arcmin"],
        "n_pairs": binned["n_pairs"],
        "rho1_post": binned["rho1_post"],
        "rho1_fit": binned["rho1_fit"],
        "rho1_struct": binned["rho1_struct"],
        "rho1_cross_AB": binned["rho1_cross_AB"],
    }
    if return_matrices:
        result.update(
            {
                "K_post": k_post,
                "K_fit": k_fit,
                "K_struct": k_struct,
                "K_cross_AB": k_cross_ab,
                "K_cross_AB_sym": k_cross_sym,
                "W": w_full,
                "W_A": w_a,
                "W_B": w_b,
                "split_mask_A": mask_a,
            }
        )
    return result


# ---------------------------------------------------------------------------
# 3. Exact Multi-Epoch Propagation to Irreducible C_ell^BB and C_ell^EE
# ---------------------------------------------------------------------------


def _flat_sky_fourier_grid(
    ny: int,
    nx: int,
    pixel_scale_rad: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(ell, cos2phi, sin2phi)`` 2D grids of shape ``(ny, nx)`` for flat-sky spin-2 FFT."""
    dtheta = float(pixel_scale_rad)
    lx = 2.0 * np.pi * np.fft.fftfreq(int(nx), d=dtheta)
    ly = 2.0 * np.pi * np.fft.fftfreq(int(ny), d=dtheta)
    lx_g, ly_g = np.meshgrid(lx, ly, indexing="xy")
    l2 = lx_g * lx_g + ly_g * ly_g
    safe_l2 = np.where(l2 > 0.0, l2, 1.0)
    cos2phi = np.where(l2 > 0.0, (lx_g * lx_g - ly_g * ly_g) / safe_l2, 0.0)
    sin2phi = np.where(l2 > 0.0, (2.0 * lx_g * ly_g) / safe_l2, 0.0)
    return np.sqrt(l2), cos2phi, sin2phi


def _bin_2d_spectra(
    ell_2d: np.ndarray,
    cee_2d: np.ndarray,
    cbb_2d: np.ndarray,
    *,
    ell_bands: Sequence[tuple[float, float]] = UNIONS_ELL_BANDS,
    ell_edges: ArrayLike | None = None,
) -> dict[str, Any]:
    """Azimuthally bin 2D flat-sky ``(CEE, CBB)`` into named bands and a fine log-spaced profile."""
    ell_flat = ell_2d.ravel()
    ee_flat = cee_2d.ravel()
    bb_flat = cbb_2d.ravel()
    nonzero = ell_flat > 0.0
    ell_nz = ell_flat[nonzero]
    ee_nz = ee_flat[nonzero]
    bb_nz = bb_flat[nonzero]

    bands_out: dict[str, dict[str, float | int]] = {}
    for lo, hi in ell_bands:
        m = (ell_nz >= float(lo)) & (ell_nz < float(hi))
        n_m = int(np.sum(m))
        key = f"{int(round(lo))}_{int(round(hi))}"
        bands_out[key] = {
            "ell_min": float(lo),
            "ell_max": float(hi),
            "ell_mean": float(np.mean(ell_nz[m])) if n_m > 0 else float("nan"),
            "n_modes": n_m,
            "C_EE": float(np.mean(ee_nz[m])) if n_m > 0 else float("nan"),
            "C_BB": float(np.mean(bb_nz[m])) if n_m > 0 else float("nan"),
        }

    if ell_edges is None:
        ell_min_pos = float(np.min(ell_nz)) * 0.99 if ell_nz.size else 200.0
        ell_max_pos = float(np.max(ell_nz)) * 1.001 if ell_nz.size else 4000.0
        edges = np.geomspace(max(ell_min_pos, 100.0), min(ell_max_pos, 4500.0), 13)
    else:
        edges = np.asarray(ell_edges, dtype=np.float64)

    n_prof = len(edges) - 1
    in_r = (ell_nz >= edges[0]) & (ell_nz < edges[-1])
    b_idx = np.clip(np.digitize(ell_nz[in_r], edges) - 1, 0, n_prof - 1)
    cnt = np.bincount(b_idx, minlength=n_prof)
    valid = cnt > 0
    safe_cnt = np.where(valid, cnt, 1)
    ell_prof = np.where(
        valid, np.bincount(b_idx, weights=ell_nz[in_r], minlength=n_prof) / safe_cnt, np.nan
    )
    ee_prof = np.where(
        valid, np.bincount(b_idx, weights=ee_nz[in_r], minlength=n_prof) / safe_cnt, np.nan
    )
    bb_prof = np.where(
        valid, np.bincount(b_idx, weights=bb_nz[in_r], minlength=n_prof) / safe_cnt, np.nan
    )

    return {
        "bands": bands_out,
        "ell_edges": edges,
        "ell_profile": ell_prof,
        "n_modes_profile": cnt,
        "C_EE_profile": ee_prof,
        "C_BB_profile": bb_prof,
    }


def flat_sky_eb_power_from_maps(
    g1: ArrayLike,
    g2: ArrayLike,
    pixel_scale_rad: float,
    *,
    mask: ArrayLike | None = None,
    ell_bands: Sequence[tuple[float, float]] = UNIONS_ELL_BANDS,
    ell_edges: ArrayLike | None = None,
) -> dict[str, Any]:
    """Compute dimensionless flat-sky spin-2 angular power spectra ``C_ell^EE`` and ``C_ell^BB`` [sr].

    Accepts either single maps of shape ``(ny, nx)`` or a batch of realizations ``(n_mc, ny, nx)``
    (averaging the 2D power spectrum over the batch axis). Uses:
    ``E(l) = cos(2 phi) g1(l) + sin(2 phi) g2(l)``,
    ``B(l) = -sin(2 phi) g1(l) + cos(2 phi) g2(l)``,
    normalized by ``pixel_area_sr / sum(mask^2)`` so isotropic white noise of per-component
    variance ``sigma_g^2`` yields ``E[C_ell^EE] = E[C_ell^BB] = sigma_g^2 * pixel_area_sr``.
    """
    a1 = np.asarray(g1, dtype=np.float64)
    a2 = np.asarray(g2, dtype=np.float64)
    if a1.shape != a2.shape or a1.ndim not in (2, 3):
        raise ValueError(f"g1 and g2 must match and be 2D or 3D, got {a1.shape} and {a2.shape}")

    ny, nx = a1.shape[-2], a1.shape[-1]
    pix_area = float(pixel_scale_rad) ** 2
    if mask is None:
        m_arr = np.ones((ny, nx), dtype=np.float64)
    else:
        m_arr = np.asarray(mask, dtype=np.float64)
        if m_arr.shape != (ny, nx):
            raise ValueError(f"mask shape {m_arr.shape} does not match map shape {(ny, nx)}")
    n_eff = float(np.sum(m_arr * m_arr))
    if n_eff <= 0.0:
        raise ValueError("mask must have positive squared sum.")

    f1 = np.fft.fft2(a1 * m_arr, axes=(-2, -1))
    f2 = np.fft.fft2(a2 * m_arr, axes=(-2, -1))
    ell_2d, cos2p, sin2p = _flat_sky_fourier_grid(ny, nx, pixel_scale_rad)

    e_fft = cos2p * f1 + sin2p * f2
    b_fft = -sin2p * f1 + cos2p * f2
    norm = pix_area / n_eff
    if a1.ndim == 3:
        cee_2d = norm * np.mean(np.abs(e_fft) ** 2, axis=0)
        cbb_2d = norm * np.mean(np.abs(b_fft) ** 2, axis=0)
    else:
        cee_2d = norm * (np.abs(e_fft) ** 2)
        cbb_2d = norm * (np.abs(b_fft) ** 2)

    binned = _bin_2d_spectra(ell_2d, cee_2d, cbb_2d, ell_bands=ell_bands, ell_edges=ell_edges)
    binned.update(
        {
            "pixel_area_sr": pix_area,
            "f_cov": n_eff / float(ny * nx),
            "ell_2d": ell_2d,
            "C_EE_2d": cee_2d,
            "C_BB_2d": cbb_2d,
        }
    )
    return binned


def _exact_fourier_cov_diag(
    cov_mat: np.ndarray,
    ny: int,
    nx: int,
    lag_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact ``Re(E[FFT2(g_a)(l) FFT2(g_b)^*(l)])`` for all 2D modes via lag accumulation.

    For flattened grid pixels ``p = (i_y, i_x)`` and ``q = (j_y, j_x)``, groups entries by
    periodic lag ``((i_y - j_y) mod ny, (i_x - j_x) mod nx)`` and applies a single 2D FFT.
    Exact to floating-point precision for any matrix (PSD or indefinite).
    """
    npix = ny * nx
    if lag_idx is None:
        yy, xx = np.mgrid[:ny, :nx]
        iy = yy.ravel()
        ix = xx.ravel()
        lag_idx = (((iy[:, None] - iy[None, :]) % ny) * nx + ((ix[:, None] - ix[None, :]) % nx)).ravel()
    acc = np.bincount(lag_idx, weights=cov_mat.ravel(), minlength=npix).reshape(ny, nx)
    return np.fft.fft2(acc).real


def flat_sky_eb_power_from_cov(
    cov_11: ArrayLike,
    cov_22: ArrayLike | None = None,
    cov_12: ArrayLike | None = None,
    *,
    grid_shape: tuple[int, int],
    pixel_scale_rad: float,
    mask: ArrayLike | None = None,
    ell_bands: Sequence[tuple[float, float]] = UNIONS_ELL_BANDS,
    ell_edges: ArrayLike | None = None,
) -> dict[str, Any]:
    """Compute exact analytic ``E[C_ell^EE]`` and ``E[C_ell^BB]`` [sr] from sky-grid covariances.

    Uses the exact lag-accumulation 2D Fourier trace identity (zero Monte Carlo noise) on
    flattened ``(ny * nx, ny * nx)`` covariances ``cov_11 = Cov(g1, g1)``,
    ``cov_22 = Cov(g2, g2)`` (defaults to ``cov_11``), and ``cov_12 = Cov(g1, g2)`` (defaults to 0).
    Works identically for PSD error covariances and non-PSD symmetric cross-covariances such as
    ``0.5 * (K_cross_AB + K_cross_AB^T)``.
    """
    ny, nx = int(grid_shape[0]), int(grid_shape[1])
    npix = ny * nx
    c11 = np.asarray(cov_11, dtype=np.float64)
    if c11.shape != (npix, npix):
        raise ValueError(f"cov_11 must have shape {(npix, npix)}, got {c11.shape}")

    if mask is None:
        m_flat = np.ones(npix, dtype=np.float64)
    else:
        m_arr = np.asarray(mask, dtype=np.float64)
        if m_arr.shape != (ny, nx):
            raise ValueError(f"mask shape {m_arr.shape} does not match grid_shape {(ny, nx)}")
        m_flat = m_arr.ravel()
    n_eff = float(np.sum(m_flat * m_flat))
    if n_eff <= 0.0:
        raise ValueError("mask must have positive squared sum.")

    # Precompute periodic lag map once for all components.
    yy, xx = np.mgrid[:ny, :nx]
    iy, ix = yy.ravel(), xx.ravel()
    lag_idx = (((iy[:, None] - iy[None, :]) % ny) * nx + ((ix[:, None] - ix[None, :]) % nx)).ravel()

    masked = not np.all(m_flat == 1.0)
    m_c11 = (m_flat[:, None] * c11) * m_flat[None, :] if masked else c11
    p11 = _exact_fourier_cov_diag(m_c11, ny, nx, lag_idx=lag_idx)

    if cov_22 is None:
        p22 = p11
    else:
        c22 = np.asarray(cov_22, dtype=np.float64)
        if c22.shape != (npix, npix):
            raise ValueError(f"cov_22 must have shape {(npix, npix)}, got {c22.shape}")
        m_c22 = (m_flat[:, None] * c22) * m_flat[None, :] if masked else c22
        p22 = _exact_fourier_cov_diag(m_c22, ny, nx, lag_idx=lag_idx)

    if cov_12 is None:
        p12 = np.zeros((ny, nx), dtype=np.float64)
    else:
        c12 = np.asarray(cov_12, dtype=np.float64)
        if c12.shape != (npix, npix):
            raise ValueError(f"cov_12 must have shape {(npix, npix)}, got {c12.shape}")
        c12_sym = 0.5 * (c12 + c12.T)
        m_c12 = (m_flat[:, None] * c12_sym) * m_flat[None, :] if masked else c12_sym
        p12 = _exact_fourier_cov_diag(m_c12, ny, nx, lag_idx=lag_idx)

    ell_2d, cos2p, sin2p = _flat_sky_fourier_grid(ny, nx, pixel_scale_rad)
    pix_area = float(pixel_scale_rad) ** 2
    norm = pix_area / n_eff
    cee_2d = norm * (cos2p * cos2p * p11 + sin2p * sin2p * p22 + 2.0 * cos2p * sin2p * p12)
    cbb_2d = norm * (sin2p * sin2p * p11 + cos2p * cos2p * p22 - 2.0 * cos2p * sin2p * p12)

    binned = _bin_2d_spectra(ell_2d, cee_2d, cbb_2d, ell_bands=ell_bands, ell_edges=ell_edges)
    binned.update(
        {
            "pixel_area_sr": pix_area,
            "f_cov": n_eff / float(npix),
            "ell_2d": ell_2d,
            "C_EE_2d": cee_2d,
            "C_BB_2d": cbb_2d,
        }
    )
    return binned


def generate_unions_dither_pointings(
    patch_deg: float = 1.5,
    n_exp_per_tile: int = 4,
    *,
    seed: int = 0,
    dither_jitter_arcmin: float = 1.5,
    rotation_rms_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate UNIONS-like multi-pass dithered MegaCam pointings covering a square sky patch.

    Constructs ``n_exp_per_tile`` overlapping mosaic passes with pitch ``(57', 60')`` shifted
    by low-discrepancy UNIONS-like large dithers plus Gaussian pointing jitter, retaining every
    exposure whose 40-CCD MegaCam footprint overlaps ``[-patch_deg/2, +patch_deg/2]^2``.

    Returns ``(centers_arcmin, rotations_rad)`` of shapes ``(n_exp, 2)`` and ``(n_exp,)``.
    """
    rng = np.random.default_rng(int(seed))
    half_am = 0.5 * float(patch_deg) * 60.0
    step_u = 57.0
    step_v = 60.0
    fp_half_u = 37.0
    fp_half_v = 32.0

    # Grid indices wide enough that every shifted pass covers the full patch boundary.
    k_u = int(np.ceil((half_am + fp_half_u) / step_u)) + 1
    k_v = int(np.ceil((half_am + fp_half_v) / step_v)) + 1
    golden = 0.6180339887498949

    centers: list[tuple[float, float]] = []
    n_pass = max(int(n_exp_per_tile), 1)
    for p in range(n_pass):
        du_pass = ((p / float(n_pass)) - 0.5) * step_u
        dv_pass = (((p * golden) % 1.0) - 0.5) * step_v
        for iu in range(-k_u, k_u + 1):
            for iv in range(-k_v, k_v + 1):
                cu = iu * step_u + du_pass + float(rng.normal(0.0, dither_jitter_arcmin))
                cv = iv * step_v + dv_pass + float(rng.normal(0.0, dither_jitter_arcmin))
                if abs(cu) <= half_am + fp_half_u and abs(cv) <= half_am + fp_half_v:
                    centers.append((cu, cv))

    centers_arr = np.asarray(centers, dtype=np.float64)
    if float(rotation_rms_deg) > 0.0:
        rotations = np.deg2rad(rng.normal(0.0, float(rotation_rms_deg), size=len(centers_arr)))
    else:
        rotations = np.zeros(len(centers_arr), dtype=np.float64)
    return centers_arr, rotations


def _sample_megacam_stars(
    n_stars_per_ccd: int,
    ccd_boxes: np.ndarray,
    *,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw uniform training-star positions across all 40 MegaCam CCDs."""
    rng = np.random.default_rng(int(seed))
    n_per = max(int(n_stars_per_ccd), 1)
    n_ccd = len(ccd_boxes)
    u_list, v_list, c_list = [], [], []
    for cid in range(n_ccd):
        u0, u1, v0, v1 = ccd_boxes[cid]
        u_list.append(rng.uniform(u0, u1, size=n_per))
        v_list.append(rng.uniform(v0, v1, size=n_per))
        c_list.append(np.full(n_per, cid, dtype=np.int64))
    return np.concatenate(u_list), np.concatenate(v_list), np.concatenate(c_list)


def _precompute_exposure_prior_cache(
    exp_footprints: Sequence[dict[str, Any]],
    *,
    prior: SpatialPriorConfig,
    u_train: np.ndarray,
    v_train: np.ndarray,
    ccd_train: np.ndarray,
    u_loc_train: np.ndarray,
    v_loc_train: np.ndarray,
    ccd_boxes: np.ndarray,
    estimator_mode: Literal["wiener", "per_ccd_poly_ols"],
) -> dict[str, Any]:
    """Precompute prior covariance blocks shared across pixel-CRB and HSM-CRB noise levels."""
    all_ccds = np.arange(len(ccd_boxes), dtype=np.int64)
    c_tt = build_spatial_prior_covariance(
        u_train,
        v_train,
        ccd_train,
        u_train,
        v_train,
        ccd_train,
        prior,
        u_loc_a=u_loc_train,
        v_loc_a=v_loc_train,
        u_loc_b=u_loc_train,
        v_loc_b=v_loc_train,
    )
    h_t_true = _split_finite_and_unregularized(
        u_train, v_train, ccd_train, u_loc_train, v_loc_train, prior, all_ccds
    )
    if estimator_mode == "per_ccd_poly_ols":
        est_cfg = SpatialPriorConfig(
            fp_deg=-1,
            fp_rms=0.0,
            ccd_jump_rms=(np.inf, np.inf, np.inf),
            gp_amp=0.0,
            per_ccd_only=True,
        )
        matched = False
        c_tt_est = np.zeros_like(c_tt)
        h_t_est = _split_finite_and_unregularized(
            u_train, v_train, ccd_train, u_loc_train, v_loc_train, est_cfg, all_ccds
        )
    else:
        est_cfg = prior
        matched = True
        c_tt_est = c_tt
        h_t_est = h_t_true

    exp_blocks: list[dict[str, Any]] = []
    for fp in exp_footprints:
        pix = fp["pix_idx"]
        if len(pix) == 0:
            continue
        uf, vf, cf_ccd = fp["u_fp"], fp["v_fp"], fp["ccd_fp"]
        ulf, vlf = fp["u_loc"], fp["v_loc"]
        c_gt_e = build_spatial_prior_covariance(
            uf, vf, cf_ccd, u_train, v_train, ccd_train, prior,
            u_loc_a=ulf, v_loc_a=vlf, u_loc_b=u_loc_train, v_loc_b=v_loc_train,
        )
        c_gg_e = build_spatial_prior_covariance(
            uf, vf, cf_ccd, uf, vf, cf_ccd, prior,
            u_loc_a=ulf, v_loc_a=vlf, u_loc_b=ulf, v_loc_b=vlf,
        )
        h_g_est_e = _split_finite_and_unregularized(uf, vf, cf_ccd, ulf, vlf, est_cfg, all_ccds)
        c_gt_est_e = c_gt_e if matched else build_spatial_prior_covariance(
            uf, vf, cf_ccd, u_train, v_train, ccd_train, est_cfg,
            u_loc_a=ulf, v_loc_a=vlf, u_loc_b=u_loc_train, v_loc_b=v_loc_train,
        )
        exp_blocks.append(
            {
                "pix": pix,
                "alpha": float(fp["rotation_rad"]),
                "u_fp": uf,
                "v_fp": vf,
                "ccd_fp": cf_ccd,
                "u_loc": ulf,
                "v_loc": vlf,
                "c_gt": c_gt_e,
                "c_gg": c_gg_e,
                "c_gt_est": c_gt_est_e,
                "h_g_est": h_g_est_e,
            }
        )

    return {
        "matched": matched,
        "c_tt": c_tt,
        "h_t_true": h_t_true,
        "c_tt_est": c_tt_est,
        "h_t_est": h_t_est,
        "exp_blocks": exp_blocks,
    }


def _project_exposures_to_sky_cov(
    prior_cache: Mapping[str, Any],
    n_pix: int,
    n_hit: np.ndarray,
    *,
    prior: SpatialPriorConfig,
    star_var: np.ndarray,
    split_mask_a: np.ndarray,
    prefactor_amp: float,
    r_persist: float,
    persistence_frame: Literal["focal_plane", "sky"],
    persist_struct_only: bool,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Project single-exposure `(post, fit, struct, cross_AB)` covariances onto the multi-epoch sky grid.

    Returns a mapping ``kind -> (Sigma_11, Sigma_22, Sigma_12)`` of shape ``(n_pix, n_pix)`` each.
    """
    w_pix = np.where(n_hit > 0, float(prefactor_amp) / np.maximum(n_hit, 1), 0.0)
    matched: bool = prior_cache["matched"]
    c_tt: np.ndarray = prior_cache["c_tt"]
    h_t_true: np.ndarray = prior_cache["h_t_true"]
    c_tt_est: np.ndarray = prior_cache["c_tt_est"]
    h_t_est: np.ndarray = prior_cache["h_t_est"]
    exp_blocks: list[dict[str, Any]] = prior_cache["exp_blocks"]

    idx_a = np.flatnonzero(split_mask_a)
    idx_b = np.flatnonzero(~split_mask_a)

    # Pre-factorize training covariance blocks once across all exposures.
    def _build_solver(idx_sel: np.ndarray) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
        sub_c = c_tt_est[np.ix_(idx_sel, idx_sel)]
        sub_v = star_var[idx_sel]
        sub_h = h_t_est[idx_sel]
        has_c = bool(np.any(sub_c != 0.0))
        if not has_c:
            inv_v = 1.0 / sub_v
            h_invn = sub_h.T * inv_v[None, :]
            gram = 0.5 * (h_invn @ sub_h + (h_invn @ sub_h).T)
            return None, np.linalg.pinv(gram, rcond=1e-12), h_invn, sub_h
        a_mat = sub_c.copy()
        a_mat[np.diag_indices(len(idx_sel))] += sub_v
        try:
            cf = cho_factor(a_mat, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            a_mat[np.diag_indices(len(idx_sel))] += 1e-12 * max(float(np.mean(np.diag(a_mat))), 1e-30)
            cf = cho_factor(a_mat, lower=True, check_finite=False)
        if sub_h.shape[1] == 0:
            return cf, np.zeros((0, 0)), np.zeros((0, len(idx_sel))), sub_h
        a_inv_h = cho_solve(cf, sub_h, check_finite=False)
        gram = 0.5 * (sub_h.T @ a_inv_h + (sub_h.T @ a_inv_h).T)
        return cf, np.linalg.pinv(gram, rcond=1e-12), a_inv_h.T, sub_h

    def _apply_solver(
        solver: tuple[Any, np.ndarray, np.ndarray, np.ndarray],
        c_gt_sub: np.ndarray,
        h_g: np.ndarray,
    ) -> np.ndarray:
        cf, gram_pinv, h_left, sub_h = solver
        if cf is None:
            if sub_h.shape[1] == 0:
                return np.zeros_like(c_gt_sub)
            return (h_g @ gram_pinv) @ h_left
        w_gp = cho_solve(cf, c_gt_sub.T, check_finite=False).T
        if sub_h.shape[1] == 0:
            return w_gp
        return w_gp + ((h_g - w_gp @ sub_h) @ gram_pinv) @ h_left

    all_idx = np.arange(len(star_var), dtype=np.int64)
    sol_full = _build_solver(all_idx)
    sol_a = _build_solver(idx_a)
    sol_b = _build_solver(idx_b)

    r_map = {
        "fit": 0.0 if persist_struct_only else float(r_persist),
        "struct": float(r_persist),
        "cross_AB": float(r_persist),
    }

    # Per-exposure posterior operators on each exposure's covered sky pixels.
    c_ab = c_tt[np.ix_(idx_a, idx_b)]
    exp_ops: list[dict[str, Any]] = []
    for blk in exp_blocks:
        c_gt_e = blk["c_gt"]
        c_gg_e = blk["c_gg"]
        c_gt_est_e = blk["c_gt_est"]
        h_g_est_e = blk["h_g_est"]

        w_e = _apply_solver(sol_full, c_gt_est_e, h_g_est_e)
        w_ae = _apply_solver(sol_a, c_gt_est_e[:, idx_a], h_g_est_e)
        w_be = _apply_solver(sol_b, c_gt_est_e[:, idx_b], h_g_est_e)

        k_fit_raw = (w_e * star_var[None, :]) @ w_e.T
        k_fit_e = 0.5 * (k_fit_raw + k_fit_raw.T)
        if matched and h_t_true.shape[1] == 0:
            k_post_raw = c_gg_e - w_e @ c_gt_e.T
            k_post_e = 0.5 * (k_post_raw + k_post_raw.T)
            k_struct_e = 0.5 * ((k_post_e - k_fit_e) + (k_post_e - k_fit_e).T)
        else:
            k_struct_raw = c_gg_e - w_e @ c_gt_e.T - c_gt_e @ w_e.T + w_e @ (c_tt @ w_e.T)
            k_struct_e = 0.5 * (k_struct_raw + k_struct_raw.T)
        k_cross_raw = c_gg_e - w_ae @ c_gt_e[:, idx_a].T - c_gt_e[:, idx_b] @ w_be.T + w_ae @ (c_ab @ w_be.T)
        k_cross_e = 0.5 * (k_cross_raw + k_cross_raw.T)

        exp_ops.append(
            {
                "pix": blk["pix"],
                "alpha": blk["alpha"],
                "u_fp": blk["u_fp"],
                "v_fp": blk["v_fp"],
                "ccd_fp": blk["ccd_fp"],
                "u_loc": blk["u_loc"],
                "v_loc": blk["v_loc"],
                "c_gt": c_gt_e,
                "W": w_e,
                "W_A": w_ae,
                "W_B": w_be,
                "fit": k_fit_e,
                "struct": k_struct_e,
                "cross_AB": k_cross_e,
            }
        )

    # Accumulate multi-epoch sky covariances (Sigma_11, Sigma_22, Sigma_12) for fit, struct, cross_AB.
    covs: dict[str, list[np.ndarray]] = {
        k: [
            np.zeros((n_pix, n_pix), dtype=np.float64),
            np.zeros((n_pix, n_pix), dtype=np.float64),
            np.zeros((n_pix, n_pix), dtype=np.float64),
        ]
        for k in ("fit", "struct", "cross_AB")
    }

    # Same-exposure contributions (spin-2 orthogonal rotation preserves isotropic I_2 \otimes K_e).
    # For persistence_frame="sky", write g_e = sqrt(r)*f_pers + sqrt(1-r)*f_fresh where f_pers has
    # exact PSD sky covariance sum_e (1/sqrt(n_hit)) K_e (1/sqrt(n_hit)), so diagonal variance is
    # (r + (1 - r)/n_hit) * K_mean with guaranteed PSD for all 0 <= r <= 1.
    w_sky_pers = np.where(n_hit > 0, float(prefactor_amp) / np.sqrt(np.maximum(n_hit, 1)), 0.0)
    for op in exp_ops:
        pix = op["pix"]
        wp = w_pix[pix]
        ws = w_sky_pers[pix]
        ix_grid = np.ix_(pix, pix)
        for k in ("fit", "struct", "cross_AB"):
            rk = r_map[k]
            if persistence_frame == "sky" and rk > 0.0:
                block = (1.0 - rk) * ((wp[:, None] * op[k]) * wp[None, :]) + rk * (
                    (ws[:, None] * op[k]) * ws[None, :]
                )
            else:
                block = (wp[:, None] * op[k]) * wp[None, :]
            covs[k][0][ix_grid] += block
            covs[k][1][ix_grid] += block

    # Cross-exposure persistent contributions (e != e') for focal-plane persistence.
    if float(r_persist) > 0.0 and len(exp_ops) > 1:
        if persistence_frame == "sky":
            pass
        elif persistence_frame == "focal_plane":
            # Exact focal-plane persistence: correlates exposure i at (u_fp_i, c_i) with exposure j
            # at (u_fp_j, c_j), including exact spin-2 camera rotation R_2(alpha_i) R_2(alpha_j)^T.
            c_ab = c_tt[np.ix_(idx_a, idx_b)]
            for i in range(len(exp_ops)):
                oi = exp_ops[i]
                pi = oi["pix"]
                wi = w_pix[pi]
                for j in range(i + 1, len(exp_ops)):
                    oj = exp_ops[j]
                    pj = oj["pix"]
                    wj = w_pix[pj]
                    # Spin-2 relative rotation R_2(alpha_i) R_2(alpha_j)^T = R_2(alpha_i - alpha_j).
                    d_ang = 2.0 * (oi["alpha"] - oj["alpha"])
                    c2 = float(np.cos(d_ang))
                    s2 = float(np.sin(d_ang))

                    c_ij = build_spatial_prior_covariance(
                        oi["u_fp"], oi["v_fp"], oi["ccd_fp"],
                        oj["u_fp"], oj["v_fp"], oj["ccd_fp"],
                        prior,
                        u_loc_a=oi["u_loc"], v_loc_a=oi["v_loc"],
                        u_loc_b=oj["u_loc"], v_loc_b=oj["v_loc"],
                    )
                    k_fit_ij = (oi["W"] * star_var[None, :]) @ oj["W"].T
                    k_struct_ij = (
                        c_ij
                        - oi["W"] @ oj["c_gt"].T
                        - oi["c_gt"] @ oj["W"].T
                        + oi["W"] @ (c_tt @ oj["W"].T)
                    )
                    k_cross_ij = (
                        c_ij
                        - oi["W_A"] @ oj["c_gt"][:, idx_a].T
                        - oi["c_gt"][:, idx_b] @ oj["W_B"].T
                        + oi["W_A"] @ (c_ab @ oj["W_B"].T)
                    )
                    pair_blocks = {
                        "fit": k_fit_ij,
                        "struct": k_struct_ij,
                        "cross_AB": k_cross_ij,
                    }
                    ix_ij = np.ix_(pi, pj)
                    ix_ji = np.ix_(pj, pi)
                    for k, kij in pair_blocks.items():
                        rk = r_map[k]
                        if rk <= 0.0:
                            continue
                        w_kij = rk * ((wi[:, None] * kij) * wj[None, :])
                        # R_2(d_ang) has diagonal c2 and off-diagonal (-s2, +s2).
                        covs[k][0][ix_ij] += c2 * w_kij
                        covs[k][0][ix_ji] += c2 * w_kij.T
                        covs[k][1][ix_ij] += c2 * w_kij
                        covs[k][1][ix_ji] += c2 * w_kij.T
                        if abs(s2) > 1e-15:
                            covs[k][2][ix_ij] += -s2 * w_kij
                            covs[k][2][ix_ji] += +s2 * w_kij.T
        else:
            raise ValueError(
                f"Unknown persistence_frame {persistence_frame!r}; expected 'focal_plane' or 'sky'."
            )

    # Assemble total post = fit + struct identically for every component.
    # Keep s12 = Cov(g1, g2) unsymmetrized so the full 2N x 2N block covariance is exact.
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k in ("fit", "struct", "cross_AB"):
        s11, s22, s12 = covs[k]
        out[k] = (0.5 * (s11 + s11.T), 0.5 * (s22 + s22.T), s12)
    out["post"] = (
        out["fit"][0] + out["struct"][0],
        out["fit"][1] + out["struct"][1],
        out["fit"][2] + out["struct"][2],
    )
    return out


def _mc_eb_verify(
    s11: np.ndarray,
    s22: np.ndarray,
    s12: np.ndarray,
    *,
    grid_shape: tuple[int, int],
    pixel_scale_rad: float,
    mask: np.ndarray,
    ell_bands: Sequence[tuple[float, float]],
    ell_edges: ArrayLike | None,
    n_mc: int,
    seed: int,
) -> dict[str, Any]:
    """Cholesky Monte Carlo cross-check of exact analytic ``E[C_ell^EE]`` and ``E[C_ell^BB]``."""
    ny, nx = grid_shape
    npix = ny * nx
    rng = np.random.default_rng(int(seed))
    same_iso = np.allclose(s11, s22, atol=1e-18, rtol=1e-12) and np.allclose(s12, 0.0, atol=1e-18)

    if same_iso:
        eigvals, eigvecs = np.linalg.eigh(s11)
        eigvals = np.maximum(eigvals, 0.0)
        sqrt_m = eigvecs * np.sqrt(eigvals)[None, :]
        z1 = rng.standard_normal((npix, int(n_mc)))
        z2 = rng.standard_normal((npix, int(n_mc)))
        g1 = (sqrt_m @ z1).T.reshape(int(n_mc), ny, nx)
        g2 = (sqrt_m @ z2).T.reshape(int(n_mc), ny, nx)
    else:
        full = np.block([[s11, s12], [s12.T, s22]])
        eigvals, eigvecs = np.linalg.eigh(0.5 * (full + full.T))
        eigvals = np.maximum(eigvals, 0.0)
        sqrt_m = eigvecs * np.sqrt(eigvals)[None, :]
        z = rng.standard_normal((2 * npix, int(n_mc)))
        draws = (sqrt_m @ z).T
        g1 = draws[:, :npix].reshape(int(n_mc), ny, nx)
        g2 = draws[:, npix:].reshape(int(n_mc), ny, nx)

    return flat_sky_eb_power_from_maps(
        g1, g2, pixel_scale_rad, mask=mask, ell_bands=ell_bands, ell_edges=ell_edges
    )


def multi_epoch_eb_floor(
    *,
    prior: SpatialPriorConfig | None = None,
    star_var_pixel: float | ArrayLike = (0.004) ** 2,
    star_var_hsm: float | ArrayLike | None = None,
    hsm_eta: float = 1.6,
    n_stars_per_ccd: int = 20,
    u_train: ArrayLike | None = None,
    v_train: ArrayLike | None = None,
    ccd_train: ArrayLike | None = None,
    patch_deg: float = 1.5,
    grid_n: int = 48,
    n_exp_per_tile: int = 4,
    pointings_arcmin: ArrayLike | None = None,
    rotations_rad: ArrayLike | None = None,
    dither_jitter_arcmin: float = 1.5,
    rotation_rms_deg: float = 0.0,
    r_persist: float = 0.0,
    persistence_frame: Literal["focal_plane", "sky"] = "focal_plane",
    persist_struct_only: bool = True,
    beta_eff: float = 1.05,
    f_joint: float = 0.90,
    ell_bands: Sequence[tuple[float, float]] = UNIONS_ELL_BANDS,
    ell_edges: ArrayLike | None = None,
    estimator_mode: Literal["wiener", "per_ccd_poly_ols"] = "wiener",
    n_mc: int = 0,
    seed: int = 0,
    split_seed: int = 0,
    return_covariances: bool = False,
) -> dict[str, Any]:
    """Propagate single-exposure PSF CRB floors through multi-epoch dithering to ``C_ell^EE`` and ``C_ell^BB``.

    Models a ``patch_deg x patch_deg`` sky patch on a ``grid_n x grid_n`` grid covered by
    dithered 40-CCD MegaCam exposures, propagating PSF ellipticity errors into cosmic-shear
    additive errors as ``delta_gamma = beta_eff * f_joint * mean_e(R_2(alpha_e) delta_g_e)``
    (power prefactor ``(beta_eff * f_joint)^2``).

    Computes exact analytic expectations ``E[C_ell^EE]`` and ``E[C_ell^BB]`` [sr] (zero Monte
    Carlo noise) for all four floor families:
    - ``"pixel"``, ``"pixel_fit"``, ``"pixel_struct"``, ``"pixel_cross_AB"``
      (single-pass pixel-level CRB, fit-noise / unresolved-structure split, and star-split cross-estimator),
    - ``"hsm"``, ``"hsm_fit"``, ``"hsm_struct"``, ``"hsm_cross_AB"``
      (single-pass HSM moment-space CRB, using ``star_var_hsm`` or ``hsm_eta * star_var_pixel``).

    Set ``n_mc > 0`` to additionally run Cholesky Monte Carlo realizations for direct parity
    verification against the analytic Fourier-space trace.
    """
    cfg = SpatialPriorConfig() if prior is None else prior
    _, ccd_boxes = megacam_40_focal_plane()

    if u_train is None or v_train is None or ccd_train is None:
        ut, vt, ct = _sample_megacam_stars(n_stars_per_ccd, ccd_boxes, seed=seed)
    else:
        ut = np.asarray(u_train, dtype=np.float64)
        vt = np.asarray(v_train, dtype=np.float64)
        ct = np.asarray(ccd_train, dtype=np.int64)
    n_tr = len(ut)
    ult, vlt, _, _ = _resolve_ccd_local_coords(ut, vt, ct, ccd_boxes=ccd_boxes)
    split_mask_a = _deterministic_ccd_split(ct, seed=split_seed)

    svar_pix = np.broadcast_to(np.asarray(star_var_pixel, dtype=np.float64), (n_tr,)).copy()
    if star_var_hsm is None:
        svar_hsm = float(hsm_eta) * svar_pix
    else:
        svar_hsm = np.broadcast_to(np.asarray(star_var_hsm, dtype=np.float64), (n_tr,)).copy()

    # Sky grid in arcminutes centered at (0, 0).
    ny = nx = int(grid_n)
    npix = ny * nx
    patch_am = float(patch_deg) * 60.0
    dtheta_am = patch_am / float(nx)
    dtheta_rad = float(np.deg2rad(float(patch_deg))) / float(nx)
    coords_1d = (np.arange(nx, dtype=np.float64) + 0.5 - 0.5 * nx) * dtheta_am
    ug_2d, vg_2d = np.meshgrid(coords_1d, coords_1d, indexing="xy")
    u_sky = ug_2d.ravel()
    v_sky = vg_2d.ravel()

    if pointings_arcmin is None:
        pt_centers, pt_rots = generate_unions_dither_pointings(
            patch_deg=patch_deg,
            n_exp_per_tile=n_exp_per_tile,
            seed=seed,
            dither_jitter_arcmin=dither_jitter_arcmin,
            rotation_rms_deg=rotation_rms_deg,
        )
    else:
        pt_centers = np.asarray(pointings_arcmin, dtype=np.float64)
        if pt_centers.ndim != 2 or pt_centers.shape[1] != 2:
            raise ValueError(f"pointings_arcmin must have shape (M, 2), got {pt_centers.shape}")
        if rotations_rad is None:
            pt_rots = np.zeros(len(pt_centers), dtype=np.float64)
        else:
            pt_rots = np.asarray(rotations_rad, dtype=np.float64)

    # Map every exposure's 40-CCD MegaCam footprint onto the sky grid.
    n_hit = np.zeros(npix, dtype=np.int64)
    exp_footprints: list[dict[str, Any]] = []
    for (cu, cv), alpha in zip(pt_centers, pt_rots):
        du = u_sky - float(cu)
        dv = v_sky - float(cv)
        if abs(float(alpha)) > 1e-15:
            ca, sa = float(np.cos(alpha)), float(np.sin(alpha))
            u_fp_all = ca * du + sa * dv
            v_fp_all = -sa * du + ca * dv
        else:
            u_fp_all, v_fp_all = du, dv
        ccd_all, ul_all, vl_all = assign_megacam_ccd(u_fp_all, v_fp_all, ccd_boxes=ccd_boxes)
        hit = ccd_all >= 0
        if not np.any(hit):
            continue
        pix_idx = np.flatnonzero(hit)
        n_hit[pix_idx] += 1
        exp_footprints.append(
            {
                "center_arcmin": (float(cu), float(cv)),
                "rotation_rad": float(alpha),
                "pix_idx": pix_idx,
                "u_fp": u_fp_all[hit],
                "v_fp": v_fp_all[hit],
                "ccd_fp": ccd_all[hit],
                "u_loc": ul_all[hit],
                "v_loc": vl_all[hit],
            }
        )

    mask_2d = (n_hit > 0).reshape(ny, nx).astype(np.float64)
    if float(np.sum(mask_2d)) == 0.0:
        raise ValueError("No exposure footprints overlap the requested sky patch.")

    prefactor_amp = float(beta_eff) * float(f_joint)
    prior_cache = _precompute_exposure_prior_cache(
        exp_footprints,
        prior=cfg,
        u_train=ut,
        v_train=vt,
        ccd_train=ct,
        u_loc_train=ult,
        v_loc_train=vlt,
        ccd_boxes=ccd_boxes,
        estimator_mode=estimator_mode,
    )

    pix_covs = _project_exposures_to_sky_cov(
        prior_cache,
        npix,
        n_hit,
        prior=cfg,
        star_var=svar_pix,
        split_mask_a=split_mask_a,
        prefactor_amp=prefactor_amp,
        r_persist=r_persist,
        persistence_frame=persistence_frame,
        persist_struct_only=persist_struct_only,
    )
    hsm_covs = _project_exposures_to_sky_cov(
        prior_cache,
        npix,
        n_hit,
        prior=cfg,
        star_var=svar_hsm,
        split_mask_a=split_mask_a,
        prefactor_amp=prefactor_amp,
        r_persist=r_persist,
        persistence_frame=persistence_frame,
        persist_struct_only=persist_struct_only,
    )

    floors: dict[str, dict[str, Any]] = {}
    cov_store: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for prefix, cov_dict in (("pixel", pix_covs), ("hsm", hsm_covs)):
        for sub_key, suffix in (
            ("post", ""),
            ("fit", "_fit"),
            ("struct", "_struct"),
            ("cross_AB", "_cross_AB"),
        ):
            name = f"{prefix}{suffix}"
            s11, s22, s12 = cov_dict[sub_key]
            spec = flat_sky_eb_power_from_cov(
                s11,
                s22,
                s12,
                grid_shape=(ny, nx),
                pixel_scale_rad=dtheta_rad,
                mask=mask_2d,
                ell_bands=ell_bands,
                ell_edges=ell_edges,
            )
            cov_pix_mask = n_hit > 0
            spec["mean_sky_var_g1"] = float(np.mean(np.diag(s11)[cov_pix_mask]))
            spec["mean_sky_var_g2"] = float(np.mean(np.diag(s22)[cov_pix_mask]))
            if int(n_mc) > 0 and sub_key != "cross_AB":
                mc_spec = _mc_eb_verify(
                    s11,
                    s22,
                    s12,
                    grid_shape=(ny, nx),
                    pixel_scale_rad=dtheta_rad,
                    mask=mask_2d,
                    ell_bands=ell_bands,
                    ell_edges=ell_edges,
                    n_mc=int(n_mc),
                    seed=int(seed) + 17 * (len(floors) + 1),
                )
                spec["mc_bands"] = mc_spec["bands"]
                spec["mc_C_EE_profile"] = mc_spec["C_EE_profile"]
                spec["mc_C_BB_profile"] = mc_spec["C_BB_profile"]
            floors[name] = spec
            if return_covariances:
                cov_store[name] = (s11, s22, s12)

    out: dict[str, Any] = {
        "patch_deg": float(patch_deg),
        "grid_shape": (ny, nx),
        "pixel_scale_rad": dtheta_rad,
        "pixel_area_sr": dtheta_rad**2,
        "n_exposures_overlapping": len(exp_footprints),
        "n_hit_map": n_hit.reshape(ny, nx),
        "mean_n_hit": float(np.mean(n_hit[n_hit > 0])),
        "min_n_hit": int(np.min(n_hit)),
        "f_cov": float(np.mean(mask_2d)),
        "beta_eff": float(beta_eff),
        "f_joint": float(f_joint),
        "power_prefactor": prefactor_amp**2,
        "r_persist": float(r_persist),
        "persistence_frame": persistence_frame,
        "floors": floors,
    }
    if return_covariances:
        out["covariances"] = cov_store
    return out
