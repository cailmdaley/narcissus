"""Focal-plane geometry and hierarchical moment-space PSF correction (`fp6`).

Implements:
- `FocalPlaneLayout`: per-CCD affine mapping from chip pixels `(x, y)` to sky-tangent
  focal-plane coordinates `(u, v)` [arcmin] and orthonormalized spin-2 ellipticity rotation.
- `fp6` hierarchical moment-space PSF model (`fp6_design_matrix`, `fit_fp6_exposure`,
  `predict_fp6_moments`, `learn_fp6_prior`): models exposure-level offset, size dilation,
  ellipticity scaling, optional eigenmodes, static fine-cell focal-plane pattern, and
  per-CCD offsets. Every size term is applied as a dilation so correcting `T` leaves the
  model ellipticity `e = (M1, M2) / T` unchanged and avoids leaking PSF ellipticity into
  `rho1`.
- `MomentPsfField`: `narcissus.contracts.PsfField` adapter rendering elliptical-Gaussian
  postage stamps (`PsfStamp`) from a moment-space `(e1, e2, T)` predictor.

Not differentiable (NumPy/linear-algebra fits).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from narcissus.contracts import PsfStamp, RenderMode, StampOrigin

__all__ = [
    "FocalPlaneLayout",
    "Fp6Fit",
    "Fp6Prior",
    "MomentPsfField",
    "coarse_cell_index",
    "fine_cell_index",
    "fit_focal_plane_layout",
    "fit_fp6_exposure",
    "fp6_design_matrix",
    "learn_fp6_prior",
    "predict_fp6_moments",
    "render_gaussian_psf_stamp",
]


def _orthonormal_jacobians(coef: np.ndarray) -> np.ndarray:
    """Polar-factorize per-CCD linear terms `(n_ccd, 2, 2)` into orthogonal rotations."""
    j_lin = np.asarray(coef[:, :, 1:], dtype=np.float64)
    u_mat, _, vt_mat = np.linalg.svd(j_lin)
    return u_mat @ vt_mat


@dataclass(frozen=True)
class FocalPlaneLayout:
    """Per-CCD affine mapping from chip pixels `(x, y)` to focal-plane `(u, v)` [arcmin].

    Parameters
    ----------
    coef : np.ndarray
        Affine coefficients of shape `(n_ccd, 2, 3)` mapping `[1, x/1000, y/1000]` to
        `(u, v)` in arcminutes.
    ccd_shape_px : tuple[int, int]
        Nominal `(nx, ny)` chip size in pixels (default `(2048, 4612)` for MegaCam).
    """

    coef: np.ndarray
    ccd_shape_px: tuple[int, int] = (2048, 4612)

    def __post_init__(self) -> None:
        arr = np.asarray(self.coef, dtype=np.float64)
        if arr.ndim != 3 or arr.shape[1:] != (2, 3):
            raise ValueError(f"coef must have shape (n_ccd, 2, 3), got {arr.shape}")
        object.__setattr__(self, "coef", arr)

    @property
    def n_ccd(self) -> int:
        return int(self.coef.shape[0])

    @property
    def rotation_matrices(self) -> np.ndarray:
        """Orthonormalized 2x2 chip-to-focal-plane rotation matrices `(n_ccd, 2, 2)`."""
        return _orthonormal_jacobians(self.coef)

    @property
    def ccd_centers_arcmin(self) -> np.ndarray:
        """Chip center coordinates `(n_ccd, 2)` in focal-plane arcminutes."""
        nx, ny = self.ccd_shape_px
        probe = np.array([1.0, 0.5 * nx / 1000.0, 0.5 * ny / 1000.0], dtype=np.float64)
        return np.einsum("cij,j->ci", self.coef, probe)

    def pixel_to_uv(
        self, ccd: np.ndarray, x: np.ndarray, y: np.ndarray
    ) -> np.ndarray:
        """Map chip pixel coordinates `(x, y)` to focal-plane `(u, v)` [arcmin], shape `(N, 2)`."""
        cc = np.asarray(ccd, dtype=np.int64)
        xf = np.asarray(x, dtype=np.float64)
        yf = np.asarray(y, dtype=np.float64)
        basis = np.stack([np.ones_like(xf), xf / 1000.0, yf / 1000.0], axis=1)
        u = np.sum(basis * self.coef[cc, 0], axis=1)
        v = np.sum(basis * self.coef[cc, 1], axis=1)
        return np.stack([u, v], axis=1)

    def rotate_ellipticity(
        self,
        e1: np.ndarray,
        e2: np.ndarray,
        ccd: np.ndarray,
        *,
        inverse: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rotate spin-2 ellipticity `(e1, e2)` between chip and focal-plane frames."""
        cc = np.asarray(ccd, dtype=np.int64)
        e1_arr = np.asarray(e1, dtype=np.float64)
        e2_arr = np.asarray(e2, dtype=np.float64)
        j_rot = self.rotation_matrices[cc]
        if inverse:
            j_rot = np.swapaxes(j_rot, -1, -2)
        q = np.empty((e1_arr.shape[0], 2, 2), dtype=np.float64)
        q[:, 0, 0] = 1.0 + e1_arr
        q[:, 1, 1] = 1.0 - e1_arr
        q[:, 0, 1] = e2_arr
        q[:, 1, 0] = e2_arr
        qp = np.einsum("nij,njk,nlk->nil", j_rot, q, j_rot)
        tr = qp[:, 0, 0] + qp[:, 1, 1]
        return (qp[:, 0, 0] - qp[:, 1, 1]) / tr, (2.0 * qp[:, 0, 1]) / tr


def fine_cell_index(
    ccd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    nx_sub: int = 4,
    ny_sub: int = 8,
    ccd_shape_px: tuple[int, int] = (2048, 4612),
) -> np.ndarray:
    """Assign each `(ccd, x, y)` position to a fine focal-plane sub-cell index."""
    cc = np.asarray(ccd, dtype=np.int64)
    dx = ccd_shape_px[0] / nx_sub
    dy = ccd_shape_px[1] / ny_sub
    ix = np.clip((np.asarray(x, dtype=np.float64) / dx).astype(np.int64), 0, nx_sub - 1)
    iy = np.clip((np.asarray(y, dtype=np.float64) / dy).astype(np.int64), 0, ny_sub - 1)
    return cc * (nx_sub * ny_sub) + ix * ny_sub + iy


def coarse_cell_index(
    ccd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    nx_sub: int = 2,
    ny_sub: int = 4,
    ccd_shape_px: tuple[int, int] = (2048, 4612),
) -> np.ndarray:
    """Assign each `(ccd, x, y)` position to a coarse focal-plane sub-cell index."""
    return fine_cell_index(
        ccd, x, y, nx_sub=nx_sub, ny_sub=ny_sub, ccd_shape_px=ccd_shape_px
    )


def fit_focal_plane_layout(
    exp_idx: np.ndarray,
    ccd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    *,
    n_ccd: int | None = None,
    n_iter: int = 4,
    ccd_shape_px: tuple[int, int] = (2048, 4612),
) -> tuple[FocalPlaneLayout, np.ndarray, np.ndarray]:
    """Iteratively learn per-CCD affine maps `(x, y) -> (u, v)` [arcmin] from star WCS positions.

    Returns `(layout, ra0_deg, dec0_deg)` where `(ra0_deg, dec0_deg)` are the refined
    per-exposure pointing centers.
    """
    exp = np.asarray(exp_idx, dtype=np.int64)
    cc = np.asarray(ccd, dtype=np.int64)
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))

    ne = int(exp.max()) + 1
    nc = int(cc.max()) + 1 if n_ccd is None else int(n_ccd)

    # Unit-vector per-exposure mean handles RA = 0/360 cleanly.
    vx = np.bincount(exp, np.cos(dec) * np.cos(ra), minlength=ne)
    vy = np.bincount(exp, np.cos(dec) * np.sin(ra), minlength=ne)
    vz = np.bincount(exp, np.sin(dec), minlength=ne)
    ra0 = np.arctan2(vy, vx) % (2.0 * np.pi)
    dec0 = np.arctan2(vz, np.hypot(vx, vy))

    cnt = np.zeros((ne, nc), dtype=np.int64)
    np.add.at(cnt, (exp, cc), 1)
    n_active_ccds = int(np.sum(cnt.sum(axis=0) > 0))
    full_exp = (cnt > 0).sum(axis=1) == n_active_ccds
    use_sel = full_exp[exp] if np.any(full_exp) else np.ones(len(exp), dtype=bool)
    basis = np.stack([np.ones_like(xf), xf / 1000.0, yf / 1000.0], axis=1)
    coef = np.zeros((nc, 2, 3), dtype=np.float64)

    for _ in range(n_iter):
        r0, d0 = ra0[exp], dec0[exp]
        cos_c = np.sin(dec) * np.sin(d0) + np.cos(dec) * np.cos(d0) * np.cos(ra - r0)
        xi = np.rad2deg(np.cos(dec) * np.sin(ra - r0) / cos_c) * 60.0
        eta = (
            np.rad2deg(
                (np.sin(dec) * np.cos(d0) - np.cos(dec) * np.sin(d0) * np.cos(ra - r0)) / cos_c
            )
            * 60.0
        )
        for c in range(nc):
            mask = use_sel & (cc == c)
            if int(mask.sum()) < 3:
                continue
            coef[c, 0] = np.linalg.lstsq(basis[mask], xi[mask], rcond=None)[0]
            coef[c, 1] = np.linalg.lstsq(basis[mask], eta[mask], rcond=None)[0]
        u = np.sum(basis * coef[cc, 0], axis=1)
        v = np.sum(basis * coef[cc, 1], axis=1)
        exp_counts = np.maximum(cnt.sum(axis=1), 1)
        dxi = np.bincount(exp, xi - u, minlength=ne) / exp_counts
        deta = np.bincount(exp, eta - v, minlength=ne) / exp_counts
        dec0 = dec0 + np.deg2rad(deta / 60.0)
        ra0 = (ra0 + np.deg2rad(dxi / 60.0) / np.maximum(np.cos(dec0), 1e-6)) % (2.0 * np.pi)

    return FocalPlaneLayout(coef=coef, ccd_shape_px=ccd_shape_px), np.rad2deg(ra0), np.rad2deg(dec0)


@dataclass(frozen=True)
class Fp6Prior:
    """Learned survey-level static map and ridge priors for the `fp6` moment model.

    Attributes
    ----------
    static_map : np.ndarray or None
        Static fine-cell moment residual `(n_fine, 3)` in `(T, e1*T, e2*T)`.
    modes : np.ndarray or None
        Optional coarse-cell spatial eigenmodes `(n_coarse * 3, n_modes)`.
    tau2 : dict[tuple[str, int], float]
        Prior variances keyed by `(param_group, component)`. For `("c", j)` the prior
        is fractional (multiplied by `T0**2` per exposure).
    mu : dict[tuple[str, int], float]
        Fractional survey-mean prior for `("c", j)` (multiplied by `T0` per exposure).
    sigma2 : np.ndarray
        Per-star moment measurement noise variance `(3,)` for `(T, M1, M2)`.
    n_ccd : int
        Number of CCDs in the focal plane.
    """

    static_map: np.ndarray | None
    modes: np.ndarray | None
    tau2: Mapping[tuple[str, int], float]
    mu: Mapping[tuple[str, int], float]
    sigma2: np.ndarray
    n_ccd: int = 40


@dataclass(frozen=True)
class Fp6Fit:
    """Per-exposure fitted `fp6` moment-space correction parameters."""

    theta: np.ndarray
    param_names: tuple[tuple[str, int], ...]
    parts: tuple[str, ...]
    center_moments: np.ndarray
    prior: Fp6Prior


# @sc [decision:images_and_psf.psf_model,label:coupling] fp6-dilation-preserving-moments
# Dilation-preserving design coupling (dM_i += dT * M_i / T) prevents pure PSF size corrections from leaking ellipticity into rho1.
def fp6_design_matrix(
    model_moments: np.ndarray,
    *,
    parts: Sequence[str] = ("c", "scale"),
    ccd: np.ndarray | None = None,
    coarse_cell: np.ndarray | None = None,
    modes: np.ndarray | None = None,
    center_moments: np.ndarray | None = None,
    n_ccd: int = 40,
) -> tuple[np.ndarray, tuple[tuple[str, int], ...]]:
    """Build the `fp6` dilation-preserving design matrix `(N, 3, P)` in moment space.

    Parameters
    ----------
    model_moments : np.ndarray
        Base PSF model moments `(N, 3)` ordered as `[T, e1 * T, e2 * T]`.
    parts : Sequence[str], optional
        Model terms to include from `{"c", "scale", "U", "g"}`.
    ccd : np.ndarray, optional
        0-based CCD index `(N,)`, required if `"g"` is in `parts`.
    coarse_cell : np.ndarray, optional
        Coarse focal-plane cell index `(N,)`, required if `"U"` is in `parts`.
    modes : np.ndarray, optional
        Eigenmode matrix `(n_coarse * 3, K)`, required if `"U"` is in `parts`.
    center_moments : np.ndarray, optional
        Mean model moments `(3,)` used to center `"scale"` columns so `c` and scale terms
        are nearly uncorrelated.
    n_ccd : int, optional
        Number of CCDs for `"g"` terms.

    Returns
    -------
    X : np.ndarray
        Design tensor of shape `(N, 3, P)`. Every size column (`X[:, 0, :]`) is coupled into
        `X[:, 1:, :]` as a dilation (`dM_i += dT * M_i / T`), keeping model ellipticity fixed.
    names : tuple[tuple[str, int], ...]
        Parameter `(group, index)` label for each column.
    """
    mm = np.asarray(model_moments, dtype=np.float64)
    if mm.ndim != 2 or mm.shape[1] != 3:
        raise ValueError(f"model_moments must have shape (N, 3), got {mm.shape}")
    n = mm.shape[0]
    cen = np.zeros(3, dtype=np.float64) if center_moments is None else np.asarray(
        center_moments, dtype=np.float64
    )

    cols: list[np.ndarray] = []
    names: list[tuple[str, int]] = []
    if "c" in parts:
        for j in range(3):
            col = np.zeros((n, 3), dtype=np.float64)
            col[:, j] = 1.0
            cols.append(col)
            names.append(("c", j))
    if "scale" in parts:
        col_t = np.zeros((n, 3), dtype=np.float64)
        col_t[:, 0] = mm[:, 0] - cen[0]
        cols.append(col_t)
        names.append(("gamma", 0))

        col_e = np.zeros((n, 3), dtype=np.float64)
        col_e[:, 1:] = mm[:, 1:] - cen[1:]
        cols.append(col_e)
        names.append(("beta", 0))
    if "U" in parts and modes is not None and modes.shape[1] > 0:
        if coarse_cell is None:
            raise ValueError("coarse_cell is required when 'U' is in parts.")
        cc_idx = np.asarray(coarse_cell, dtype=np.int64)
        for k in range(modes.shape[1]):
            cols.append(modes[cc_idx[:, None] * 3 + np.arange(3)[None, :], k])
            names.append(("U", k))
    if "g" in parts:
        if ccd is None:
            raise ValueError("ccd is required when 'g' is in parts.")
        ccd_arr = np.asarray(ccd, dtype=np.int64)
        for c_id in range(n_ccd):
            mask = ccd_arr == c_id
            for j in range(3):
                col = np.zeros((n, 3), dtype=np.float64)
                col[mask, j] = 1.0
                cols.append(col)
                names.append(("g", j))

    x_mat = np.stack(cols, axis=2) if cols else np.zeros((n, 3, 0), dtype=np.float64)
    # Dilation coupling: every size perturbation scales M1, M2 by (e1, e2) = M_{1,2} / T.
    e_model = mm[:, 1:] / np.where(np.abs(mm[:, :1]) > 0.0, mm[:, :1], 1.0)
    x_mat[:, 1:, :] += x_mat[:, :1, :] * e_model[:, :, None]
    return x_mat, tuple(names)


def fit_fp6_exposure(
    star_moments: np.ndarray,
    model_moments: np.ndarray,
    prior: Fp6Prior,
    *,
    parts: Sequence[str] = ("S", "c", "scale"),
    fine_cell: np.ndarray | None = None,
    coarse_cell: np.ndarray | None = None,
    ccd: np.ndarray | None = None,
    ridge: bool = True,
) -> Fp6Fit:
    """Fit per-exposure `fp6` moment corrections by ridge-regularized weighted least squares."""
    ms = np.asarray(star_moments, dtype=np.float64)
    mm = np.asarray(model_moments, dtype=np.float64)
    use_static = "S" in parts and prior.static_map is not None
    design_parts = tuple(p for p in parts if p != "S")
    cen = mm.mean(axis=0) if len(mm) > 0 else np.zeros(3, dtype=np.float64)

    x_mat, names = fp6_design_matrix(
        mm,
        parts=design_parts,
        ccd=ccd,
        coarse_cell=coarse_cell,
        modes=prior.modes,
        center_moments=cen,
        n_ccd=prior.n_ccd,
    )
    resid = ms - mm
    if use_static:
        if fine_cell is None:
            raise ValueError("fine_cell is required when 'S' is in parts.")
        resid = resid - prior.static_map[np.asarray(fine_cell, dtype=np.int64)]

    if x_mat.shape[2] == 0:
        return Fp6Fit(
            theta=np.zeros(0, dtype=np.float64),
            param_names=names,
            parts=tuple(parts),
            center_moments=cen,
            prior=prior,
        )

    weights = 1.0 / np.asarray(prior.sigma2, dtype=np.float64)
    a_mat = np.einsum("nja,j,njb->ab", x_mat, weights, x_mat)
    b_vec = np.einsum("nja,j,nj->a", x_mat, weights, resid)

    if ridge:
        t0 = float(cen[0])
        lam = np.array(
            [
                1.0 / (prior.tau2.get(nm, 1e30) * (t0 * t0 if nm[0] == "c" else 1.0))
                for nm in names
            ],
            dtype=np.float64,
        )
        prior_mean = np.array([prior.mu.get(nm, 0.0) * t0 for nm in names], dtype=np.float64)
        a_mat = a_mat + np.diag(lam)
        b_vec = b_vec + lam * prior_mean
    else:
        scale_jitter = 1e-9 * max(float(np.trace(a_mat)) / len(names), 1e-12)
        a_mat = a_mat + scale_jitter * np.eye(len(names), dtype=np.float64)

    theta = np.linalg.solve(a_mat, b_vec)
    return Fp6Fit(
        theta=theta,
        param_names=names,
        parts=tuple(parts),
        center_moments=cen,
        prior=prior,
    )


def predict_fp6_moments(
    fit: Fp6Fit,
    model_moments: np.ndarray,
    *,
    fine_cell: np.ndarray | None = None,
    coarse_cell: np.ndarray | None = None,
    ccd: np.ndarray | None = None,
) -> np.ndarray:
    """Predict corrected PSF moments `[T, e1*T, e2*T]` from a fitted `Fp6Fit`."""
    mm = np.asarray(model_moments, dtype=np.float64)
    design_parts = tuple(p for p in fit.parts if p != "S")
    x_mat, _ = fp6_design_matrix(
        mm,
        parts=design_parts,
        ccd=ccd,
        coarse_cell=coarse_cell,
        modes=fit.prior.modes,
        center_moments=fit.center_moments,
        n_ccd=fit.prior.n_ccd,
    )
    delta = np.einsum("nja,a->nj", x_mat, fit.theta)
    if "S" in fit.parts and fit.prior.static_map is not None:
        if fine_cell is None:
            raise ValueError("fine_cell is required when 'S' is in fit.parts.")
        delta = delta + fit.prior.static_map[np.asarray(fine_cell, dtype=np.int64)]
    return mm + delta


# @sc [decision:images_and_psf.psf_model]
def learn_fp6_prior(
    exp_idx: np.ndarray,
    star_moments: np.ndarray,
    model_moments: np.ndarray,
    fine_cell: np.ndarray,
    ccd: np.ndarray,
    *,
    n_fine: int = 1280,
    n_ccd: int = 40,
    static_shrinkage: float = 20.0,
    min_stars_per_half: int = 15,
    seed: int = 0,
) -> Fp6Prior:
    """Estimate the `fp6` static fine-cell map and cross-half empirical Bayes priors.

    Uses split-half cross-covariance across exposures so measurement noise cancels from
    the estimated prior variances `tau2`.
    """
    exp = np.asarray(exp_idx, dtype=np.int64)
    ms = np.asarray(star_moments, dtype=np.float64)
    mm = np.asarray(model_moments, dtype=np.float64)
    fc = np.asarray(fine_cell, dtype=np.int64)
    cc = np.asarray(ccd, dtype=np.int64)
    diff = ms - mm

    ne = int(exp.max()) + 1
    counts = np.bincount(exp, minlength=ne)
    exp_mean = np.stack(
        [np.bincount(exp, diff[:, j], minlength=ne) for j in range(3)], axis=1
    ) / np.maximum(counts, 1)[:, None]
    r0 = diff - exp_mean[exp]
    sigma2 = np.maximum(np.var(r0, axis=0), 1e-18)

    # Shrink fine-cell static map toward zero with pseudocount `static_shrinkage`.
    n_cell = np.bincount(fc, minlength=n_fine)
    static_map = (
        np.stack([np.bincount(fc, r0[:, j], minlength=n_fine) for j in range(3)], axis=1)
        / (n_cell + static_shrinkage)[:, None]
    )

    rng = np.random.default_rng(seed)
    half = rng.integers(0, 2, size=len(exp))
    base_prior = Fp6Prior(
        static_map=static_map,
        modes=None,
        tau2={},
        mu={},
        sigma2=sigma2,
        n_ccd=n_ccd,
    )

    th0: list[np.ndarray] = []
    th1: list[np.ndarray] = []
    t_means: list[float] = []
    param_names: tuple[tuple[str, int], ...] = ()
    for e in np.unique(exp):
        idx = np.flatnonzero(exp == e)
        i0 = idx[half[idx] == 0]
        i1 = idx[half[idx] == 1]
        if len(i0) < min_stars_per_half or len(i1) < min_stars_per_half:
            continue
        f0 = fit_fp6_exposure(
            ms[i0], mm[i0], base_prior, parts=("S", "c", "scale"), fine_cell=fc[i0], ridge=False
        )
        f1 = fit_fp6_exposure(
            ms[i1], mm[i1], base_prior, parts=("S", "c", "scale"), fine_cell=fc[i1], ridge=False
        )
        th0.append(f0.theta)
        th1.append(f1.theta)
        t_means.append(float(mm[idx, 0].mean()))
        param_names = f0.param_names

    tau2: dict[tuple[str, int], float] = {}
    mu: dict[tuple[str, int], float] = {}
    if len(th0) >= 2:
        a0 = np.asarray(th0, dtype=np.float64)
        a1 = np.asarray(th1, dtype=np.float64)
        tc = np.asarray(t_means, dtype=np.float64)
        for col_idx, nm in enumerate(param_names):
            scale = tc if nm[0] == "c" else 1.0
            v0, v1 = a0[:, col_idx] / scale, a1[:, col_idx] / scale
            cov = float(np.cov(v0, v1)[0, 1])
            tau2[nm] = max(cov, 1e-6 * float(np.var(v0)) + 1e-30)
            if nm[0] == "c":
                mu[nm] = 0.5 * float(np.mean(v0) + np.mean(v1))
    else:
        for j in range(3):
            tau2[("c", j)] = 1e-4
            mu[("c", j)] = 0.0
        tau2[("gamma", 0)] = 1e-2
        tau2[("beta", 0)] = 1e-2

    for j in range(3):
        tau2[("g", j)] = max(float(sigma2[j]) * 0.1, 1e-30)

    return Fp6Prior(
        static_map=static_map,
        modes=None,
        tau2=tau2,
        mu=mu,
        sigma2=sigma2,
        n_ccd=n_ccd,
    )


def render_gaussian_psf_stamp(
    e1: float,
    e2: float,
    T_arcsec2: float,
    *,
    pixel_scale: float,
    stamp_size: int = 33,
    offset: tuple[float, float] = (0.0, 0.0),
    includes_pixel: bool = True,
) -> PsfStamp:
    """Render a unit-sum 2D elliptical Gaussian `PsfStamp` with reduced shear `(e1, e2)` and `T`."""
    if T_arcsec2 <= 0.0:
        raise ValueError(f"T_arcsec2 must be > 0, got {T_arcsec2}")
    e_abs = float(np.hypot(e1, e2))
    if e_abs >= 1.0:
        raise ValueError(f"Reduced-shear ellipticity |e| must be < 1, got {e_abs}")

    # Convert reduced shear g = (e1, e2) to distortion chi = 2g / (1 + |g|^2) for 2nd moments.
    fac = 2.0 / (1.0 + e_abs * e_abs)
    chi1, chi2 = fac * float(e1), fac * float(e2)
    ixx = 0.5 * T_arcsec2 * (1.0 + chi1)
    iyy = 0.5 * T_arcsec2 * (1.0 - chi1)
    ixy = 0.5 * T_arcsec2 * chi2
    det = ixx * iyy - ixy * ixy
    if det <= 0.0:
        raise ValueError("Non-positive-definite moment matrix.")

    half = 0.5 * (stamp_size - 1)
    coords = (np.arange(stamp_size, dtype=np.float64) - half) * pixel_scale
    xx, yy = np.meshgrid(coords - offset[0] * pixel_scale, coords - offset[1] * pixel_scale)
    quad = (iyy * xx * xx - 2.0 * ixy * xx * yy + ixx * yy * yy) / det
    img = np.exp(-0.5 * quad)
    img /= float(img.sum())
    return PsfStamp(
        image=img.astype(np.float64),
        pixel_scale=float(pixel_scale),
        includes_pixel=includes_pixel,
        stamp_origin=StampOrigin.TRUE_CENTER,
        offset=(float(offset[0]), float(offset[1])),
    )


@dataclass(frozen=True)
class MomentPsfField:
    """`PsfField`-compliant wrapper around any moment predictor `(ra, dec, ...) -> (e1, e2, T)`."""

    predictor: Callable[..., tuple[float, float, float]]
    pixel_scale: float
    stamp_size: int = 33
    includes_pixel: bool = True
    stamp_origin: StampOrigin = StampOrigin.TRUE_CENTER
    interpolant: str = "lanczos15"
    color_bounds: Mapping[str, tuple[float, float]] | None = None
    apodize_params: tuple[float, float] | None = None
    calib_flux_radius: float | None = None

    def eval(
        self,
        ra: float,
        dec: float,
        *,
        exp_id: int,
        ccd_id: int,
        band: str,
        sed_id: int | None = None,
        flux: float | None = None,
        color: float | Mapping[str, float] | None = None,
        render_mode: RenderMode = RenderMode.POSITION,
    ) -> PsfStamp:
        del sed_id, flux, render_mode
        e1, e2, t_val = self.predictor(
            ra, dec, exp_id=exp_id, ccd_id=ccd_id, band=band, color=color
        )
        return render_gaussian_psf_stamp(
            e1,
            e2,
            t_val,
            pixel_scale=self.pixel_scale,
            stamp_size=self.stamp_size,
            includes_pixel=self.includes_pixel,
        )
