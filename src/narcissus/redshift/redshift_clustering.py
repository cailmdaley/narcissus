"""Clustering-redshift (WZ) estimator and DES Y6-style marginalised likelihood.

Measures fixed-physical-scale angular cross-correlations `w_ur(z)` between an
unknown photometric sample and narrow spectroscopic reference slices, plus the
reference auto-correlation `w_rr(z)` for bias correction, using TreeCorr with
spatial-patch jackknife covariance. Provides a pure-JAX forward model and
marginalised likelihood for a parametrised `n(z)` (shift-and-stretch of a
fiducial or linear mode amplitudes) that marginalises over smooth unknown-bias
evolution `b_u(z)` and lensing magnification, following DES Y6 (d'Assignies
et al. 2025, arXiv:2510.23565).
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import math
from typing import Literal

import jax
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np
from scipy.optimize import minimize
from scipy.special import j1

from ..cosmology import theory

ScaleUnit = Literal["cMpc", "cMpc/h", "pMpc", "arcmin", "deg"]
EstimatorType = Literal["LS", "DP"]
WeightMode = Literal["bin", "pair"]
BiasModelType = Literal["powerlaw", "poly", "exp_poly"]


@dataclass(frozen=True)
class ClusteringMeasurement:
    """Output of fixed-physical-scale clustering-redshift correlation measurements."""

    z_edges: np.ndarray
    z_mid: np.ndarray
    dz: np.ndarray
    w_ur: np.ndarray
    w_ur_err: np.ndarray
    w_ur_cov: np.ndarray
    w_ur_jk: np.ndarray
    w_rr: np.ndarray | None
    w_rr_err: np.ndarray | None
    w_rr_jk: np.ndarray | None
    w_mm: np.ndarray | None
    b_r: np.ndarray | None
    nz_bias: np.ndarray | None
    nz_bias_err: np.ndarray | None
    nz_bias_cov: np.ndarray | None
    nz_bias_jk: np.ndarray | None
    scale_range: tuple[float, float]
    scale_unit: ScaleUnit
    estimator: EstimatorType
    weight_mode: WeightMode
    r_power: float
    n_patch: int


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class WZForwardOperators:
    """Precomputed cosmology and projection matrices for the WZ forward model.

    Maps a candidate `n_u(z)` on `z_grid` (normalised so `trapezoid(n_u, z_grid) = 1`)
    and `b_u(z)` on `z_grid` to per-slice predictions for `w_ur(z_i)` or
    `y(z_i) = w_ur(z_i) / sqrt(w_rr(z_i) * dz_i * w_mm(z_i))`.
    """

    z_grid: jax.Array
    z_edges: jax.Array
    z_mid: jax.Array
    dz: jax.Array
    w_mm_slice: jax.Array
    w_mm_grid: jax.Array
    R_mat: jax.Array       # (Nz, Ng): slice-averaged n_u -> integral n_{r,i}(z) f(z) dz
    M_r_to_u: jax.Array    # (Nz, Ng): <delta_{r,i} kappa_u> = M_r_to_u @ n_u
    M_u_to_r: jax.Array    # (Nz, Ng): <kappa_{r,i} delta_{g,u}> = M_u_to_r @ (b_u * n_u)
    M_kk: jax.Array        # (Nz, Ng): <kappa_{r,i} kappa_u> = M_kk @ n_u

    def tree_flatten(self):
        return (
            self.z_grid,
            self.z_edges,
            self.z_mid,
            self.dz,
            self.w_mm_slice,
            self.w_mm_grid,
            self.R_mat,
            self.M_r_to_u,
            self.M_u_to_r,
            self.M_kk,
        ), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


@dataclass(frozen=True)
class ShiftStretchFit:
    """Posterior summary of a shift-and-stretch WZ fit."""

    dz_mean: float
    dz_std: float
    dz_map: float
    ln_stretch_mean: float
    ln_stretch_std: float
    ln_stretch_map: float
    z_mean_true_fid: float
    z_mean_post: float
    z_mean_std: float
    nz_map: np.ndarray
    dz_grid: np.ndarray
    ln_stretch_grid: np.ndarray
    log_post_grid: np.ndarray


@dataclass(frozen=True)
class ModeFit:
    """MAP and Laplace posterior summary for linear mode-amplitude WZ fit."""

    u_map: np.ndarray
    u_cov: np.ndarray
    z_mean_post: float
    z_mean_std: float
    nz_map: np.ndarray
    log_post_map: float


# ---------------------------------------------------------------------------
# Scale conversion and angular weighting helpers
# ---------------------------------------------------------------------------


def physical_to_angular_rad(
    cosmo: theory.Cosmology,
    z: np.ndarray | float,
    r_min: float,
    r_max: float,
    scale_unit: ScaleUnit = "cMpc",
) -> tuple[np.ndarray, np.ndarray]:
    """Convert `(r_min, r_max)` at redshift(s) `z` to angular limits in radians."""
    z_arr = np.atleast_1d(np.asarray(z, dtype=np.float64))
    if scale_unit == "deg":
        th_lo = np.full_like(z_arr, math.radians(r_min))
        th_hi = np.full_like(z_arr, math.radians(r_max))
    elif scale_unit == "arcmin":
        th_lo = np.full_like(z_arr, math.radians(r_min / 60.0))
        th_hi = np.full_like(z_arr, math.radians(r_max / 60.0))
    else:
        chi = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z_arr)), dtype=np.float64)
        if scale_unit == "cMpc":
            dist = chi
        elif scale_unit == "cMpc/h":
            dist = chi * float(cosmo.h)
        elif scale_unit == "pMpc":
            dist = chi / (1.0 + z_arr)
        else:
            raise ValueError(f"Unknown scale_unit={scale_unit!r}")
        th_lo = r_min / dist
        th_hi = r_max / dist
    return th_lo, th_hi


def _angular_bin_weights(
    edges_rad: np.ndarray,
    r_power: float,
    weight_mode: WeightMode,
) -> np.ndarray:
    """Compute normalised angular-bin weights matching DES Y6 (`bin`) or yaw (`pair`)."""
    mids = np.sqrt(edges_rad[:-1] * edges_rad[1:])
    if weight_mode == "pair":
        w = mids**r_power
    elif weight_mode == "bin":
        dth = np.diff(edges_rad)
        w = (mids**r_power) * dth
    else:
        raise ValueError(f"weight_mode must be 'bin' or 'pair', got {weight_mode!r}")
    return w / np.sum(w)


# ---------------------------------------------------------------------------
# TreeCorr pair counting + delete-one-patch jackknife
# ---------------------------------------------------------------------------


def _extract_patch_arrays(
    corr,
    n_patch: int,
    nbins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build full and delete-one-patch-out `(weight, tot)` from a TreeCorr NNCorrelation."""
    w_tot = np.asarray(corr.weight, dtype=np.float64).copy()
    tot_all = float(corr.tot)

    if n_patch <= 1 or not getattr(corr, "results", None):
        return w_tot, np.array([tot_all]), w_tot[None, :], np.array([tot_all])

    row_w = np.zeros((n_patch, nbins), dtype=np.float64)
    col_w = np.zeros((n_patch, nbins), dtype=np.float64)
    diag_w = np.zeros((n_patch, nbins), dtype=np.float64)

    row_tot = np.zeros(n_patch, dtype=np.float64)
    col_tot = np.zeros(n_patch, dtype=np.float64)
    diag_tot = np.zeros(n_patch, dtype=np.float64)

    for (i, j), sub in corr.results.items():
        sw = np.asarray(sub.weight, dtype=np.float64)
        st = float(sub.tot)
        row_w[i] += sw
        col_w[j] += sw
        row_tot[i] += st
        col_tot[j] += st
        if i == j:
            diag_w[i] += sw
            diag_tot[i] += st

    w_jk = w_tot[None, :] - row_w - col_w + diag_w
    tot_jk = tot_all - row_tot - col_tot + diag_tot
    return w_tot, np.array([tot_all]), w_jk, tot_jk


def _combine_counts_to_w(
    dd_w: np.ndarray,
    dd_tot: np.ndarray,
    dr_w: np.ndarray | None,
    dr_tot: np.ndarray | None,
    rd_w: np.ndarray | None,
    rd_tot: np.ndarray | None,
    rr_w: np.ndarray | None,
    rr_tot: np.ndarray | None,
    edges_rad: np.ndarray,
    estimator: EstimatorType,
    weight_mode: WeightMode,
    r_power: float,
) -> np.ndarray:
    """Evaluate integrated correlation amplitude from raw pair counts `(..., nbins)`."""
    dd_n = dd_w / np.where(dd_tot[..., None] > 0.0, dd_tot[..., None], np.nan)
    dr_n = (
        None
        if dr_w is None or dr_tot is None
        else dr_w / np.where(dr_tot[..., None] > 0.0, dr_tot[..., None], np.nan)
    )
    rd_n = (
        None
        if rd_w is None or rd_tot is None
        else rd_w / np.where(rd_tot[..., None] > 0.0, rd_tot[..., None], np.nan)
    )
    rr_n = (
        None
        if rr_w is None or rr_tot is None
        else rr_w / np.where(rr_tot[..., None] > 0.0, rr_tot[..., None], np.nan)
    )

    weights = _angular_bin_weights(edges_rad, r_power, weight_mode)

    if weight_mode == "pair":
        dd_s = np.sum(dd_n * weights, axis=-1)
        if estimator == "DP":
            mixed = dr_n if rd_n is None else rd_n
            assert mixed is not None
            mx_s = np.sum(mixed * weights, axis=-1)
            return (dd_s - mx_s) / mx_s
        assert rr_n is not None and dr_n is not None
        rd_use = dr_n if rd_n is None else rd_n
        dr_s = np.sum(dr_n * weights, axis=-1)
        rd_s = np.sum(rd_use * weights, axis=-1)
        rr_s = np.sum(rr_n * weights, axis=-1)
        return (dd_s - dr_s - rd_s + rr_s) / rr_s

    # weight_mode == "bin": compute xi(theta_b) per angular bin then integrate
    if estimator == "DP":
        mixed = dr_n if rd_n is None else rd_n
        assert mixed is not None
        xi_b = (dd_n - mixed) / mixed
    else:
        assert rr_n is not None and dr_n is not None
        rd_use = dr_n if rd_n is None else rd_n
        xi_b = (dd_n - dr_n - rd_use + rr_n) / rr_n
    return np.sum(xi_b * weights, axis=-1)


def jackknife_covariance(samples: np.ndarray) -> np.ndarray:
    """Standard delete-one-patch jackknife covariance for shape `(n_patch, n_dim)`."""
    s = np.asarray(samples, dtype=np.float64)
    n_p = s.shape[0]
    if n_p < 2:
        return np.zeros((s.shape[1], s.shape[1]), dtype=np.float64)
    mean = np.mean(s, axis=0, keepdims=True)
    diff = s - mean
    return ((n_p - 1.0) / n_p) * (diff.T @ diff)


def _measure_slice_pair(
    cat_a,
    cat_b,
    cat_ra,
    cat_rb,
    *,
    th_min_rad: float,
    th_max_rad: float,
    nbins: int,
    estimator: EstimatorType,
    weight_mode: WeightMode,
    r_power: float,
    bin_slop: float,
    n_patch: int,
    num_threads: int,
    is_auto: bool,
) -> tuple[float, np.ndarray]:
    """Run TreeCorr NNCorrelation for one redshift slice and return `(w, w_jk)`."""
    import treecorr

    nn_kw = dict(
        min_sep=th_min_rad,
        max_sep=th_max_rad,
        nbins=nbins,
        sep_units="rad",
        bin_slop=bin_slop,
        var_method="jackknife" if n_patch > 1 else "shot",
        num_threads=num_threads,
    )
    edges_rad = np.geomspace(th_min_rad, th_max_rad, nbins + 1)

    dd = treecorr.NNCorrelation(**nn_kw)
    if is_auto:
        dd.process(cat_a)
    else:
        dd.process(cat_a, cat_b)
    dd_w, dd_t, dd_w_jk, dd_t_jk = _extract_patch_arrays(dd, n_patch, nbins)

    dr_w = dr_t = dr_w_jk = dr_t_jk = None
    rd_w = rd_t = rd_w_jk = rd_t_jk = None
    rr_w = rr_t = rr_w_jk = rr_t_jk = None

    if estimator == "DP":
        if cat_ra is not None and not is_auto:
            rd = treecorr.NNCorrelation(**nn_kw)
            rd.process(cat_ra, cat_b)
            rd_w, rd_t, rd_w_jk, rd_t_jk = _extract_patch_arrays(rd, n_patch, nbins)
        else:
            dr = treecorr.NNCorrelation(**nn_kw)
            dr.process(cat_a, cat_rb if not is_auto else cat_ra)
            dr_w, dr_t, dr_w_jk, dr_t_jk = _extract_patch_arrays(dr, n_patch, nbins)
    else:
        dr = treecorr.NNCorrelation(**nn_kw)
        dr.process(cat_a, cat_rb if not is_auto else cat_ra)
        dr_w, dr_t, dr_w_jk, dr_t_jk = _extract_patch_arrays(dr, n_patch, nbins)

        if not is_auto:
            rd = treecorr.NNCorrelation(**nn_kw)
            rd.process(cat_ra, cat_b)
            rd_w, rd_t, rd_w_jk, rd_t_jk = _extract_patch_arrays(rd, n_patch, nbins)

        rr = treecorr.NNCorrelation(**nn_kw)
        if is_auto:
            rr.process(cat_ra)
        else:
            rr.process(cat_ra, cat_rb)
        rr_w, rr_t, rr_w_jk, rr_t_jk = _extract_patch_arrays(rr, n_patch, nbins)

    w_full = float(
        _combine_counts_to_w(
            dd_w[None, :],
            dd_t,
            None if dr_w is None else dr_w[None, :],
            dr_t,
            None if rd_w is None else rd_w[None, :],
            rd_t,
            None if rr_w is None else rr_w[None, :],
            rr_t,
            edges_rad,
            estimator,
            weight_mode,
            r_power,
        )[0]
    )
    w_jk = _combine_counts_to_w(
        dd_w_jk,
        dd_t_jk,
        dr_w_jk,
        dr_t_jk,
        rd_w_jk,
        rd_t_jk,
        rr_w_jk,
        rr_t_jk,
        edges_rad,
        estimator,
        weight_mode,
        r_power,
    )
    return w_full, w_jk


# @sc [decision:redshift_calibration.clustering_redshift_likelihood]
def measure_clustering_redshifts(
    ra_unk: np.ndarray,
    dec_unk: np.ndarray,
    ra_ref: np.ndarray,
    dec_ref: np.ndarray,
    z_ref: np.ndarray,
    ra_rand_ref: np.ndarray,
    dec_rand_ref: np.ndarray,
    z_edges: np.ndarray,
    *,
    cosmo: theory.Cosmology | None = None,
    z_rand_ref: np.ndarray | None = None,
    ra_rand_unk: np.ndarray | None = None,
    dec_rand_unk: np.ndarray | None = None,
    w_unk: np.ndarray | None = None,
    w_ref: np.ndarray | None = None,
    w_rand_ref: np.ndarray | None = None,
    w_rand_unk: np.ndarray | None = None,
    scale_range: tuple[float, float] = (1.5, 5.0),
    scale_unit: ScaleUnit = "cMpc",
    n_rad_bins: int = 10,
    estimator: EstimatorType = "LS",
    weight_mode: WeightMode = "bin",
    r_power: float = -1.0,
    compute_ref_auto: bool = True,
    n_patch: int = 32,
    patch_unk: np.ndarray | None = None,
    patch_ref: np.ndarray | None = None,
    patch_rand_ref: np.ndarray | None = None,
    patch_rand_unk: np.ndarray | None = None,
    bin_slop: float = 0.01,
    num_threads: int = 1,
    nonlinear_wmm: bool = True,
    seed: int = 0,
) -> ClusteringMeasurement:
    """Measure clustering-redshift cross- and reference auto-correlations with TreeCorr.

    Parameters
    ----------
    ra_unk, dec_unk
        Unknown photometric sample positions in degrees.
    ra_ref, dec_ref, z_ref
        Spectroscopic reference positions (degrees) and true redshifts.
    ra_rand_ref, dec_rand_ref
        Reference random positions (degrees). If `z_rand_ref` is supplied, randoms
        are sliced in redshift identically to `z_ref`; otherwise the full angular
        random catalogue is used in every slice.
    z_edges
        Monotonic 1D array of slice edges of length `N_z + 1`.
    cosmo
        `theory.Cosmology` used for physical-to-angular conversion and optional
        dark-matter kernel `w_mm(z)`. Defaults to `theory.Cosmology(sigma_8=0.811, A_s=None)`.
    ra_rand_unk, dec_rand_unk
        Optional unknown-sample random positions (degrees). Required for `"LS"`
        unless reusing reference randoms (not done silently; pass explicitly).
        For `"DP"`, only reference randoms are required.
    scale_range, scale_unit
        Transverse separation range `(r_min, r_max)` in `"cMpc"` (default, DES Y6),
        `"pMpc"`, `"arcmin"`, or `"deg"`.
    n_rad_bins
        Number of log-spaced angular bins across `scale_range`.
    estimator
        `"LS"` (Landy-Szalay) or `"DP"` (Davis-Peebles).
    weight_mode
        `"bin"` (DES Y6: integrate `w(theta)` weighted by `theta**r_power dtheta`)
        or `"pair"` (Schmidt+13 / `yet_another_wizz`: weight pair counts by
        `theta**r_power` before forming LS/DP).
    r_power
        Power-law exponent on separation (`-1.0` default).
    compute_ref_auto
        If `True`, also measure `w_rr(z_i)` per slice and compute the
        bias-corrected estimator `w_ur / sqrt(w_rr * dz * w_mm)`.
    n_patch
        Number of k-means spatial jackknife patches (ignored if explicit
        `patch_*` arrays are provided).
    bin_slop
        TreeCorr `bin_slop` (default `0.01`, matching DES Y6).
    """
    import treecorr

    if cosmo is None:
        cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)

    z_edges_arr = np.asarray(z_edges, dtype=np.float64)
    n_z = len(z_edges_arr) - 1
    z_mid = 0.5 * (z_edges_arr[:-1] + z_edges_arr[1:])
    dz = np.diff(z_edges_arr)

    ra_u = np.asarray(ra_unk, dtype=np.float64)
    dec_u = np.asarray(dec_unk, dtype=np.float64)
    ra_r = np.asarray(ra_ref, dtype=np.float64)
    dec_r = np.asarray(dec_ref, dtype=np.float64)
    z_r = np.asarray(z_ref, dtype=np.float64)
    ra_rr = np.asarray(ra_rand_ref, dtype=np.float64)
    dec_rr = np.asarray(dec_rand_ref, dtype=np.float64)
    z_rr = None if z_rand_ref is None else np.asarray(z_rand_ref, dtype=np.float64)

    if estimator == "LS" and (ra_rand_unk is None or dec_rand_unk is None):
        raise ValueError("estimator='LS' requires `ra_rand_unk` and `dec_rand_unk` (or use estimator='DP')")

    # Establish shared spatial patches across all catalogues
    explicit_patches = patch_unk is not None and patch_ref is not None and patch_rand_ref is not None
    if explicit_patches:
        p_u = np.asarray(patch_unk, dtype=np.int64)
        p_r = np.asarray(patch_ref, dtype=np.int64)
        p_rr = np.asarray(patch_rand_ref, dtype=np.int64)
        p_ru = None if patch_rand_unk is None else np.asarray(patch_rand_unk, dtype=np.int64)
        n_patch_eff = int(max(p_u.max(), p_r.max(), p_rr.max()) + 1)
        patch_centers = None
    else:
        n_patch_eff = int(n_patch)
        if n_patch_eff > 1:
            base_cat = treecorr.Catalog(
                ra=ra_rr,
                dec=dec_rr,
                w=w_rand_ref,
                ra_units="deg",
                dec_units="deg",
                npatch=n_patch_eff,
                rng=np.random.default_rng(seed),
            )
            patch_centers = base_cat.patch_centers
        else:
            patch_centers = None
        p_u = p_r = p_rr = p_ru = None

    cat_kw_u = dict(ra_units="deg", dec_units="deg")

    def _explicit_cat(ra_arr, dec_arr, w_arr, patch_arr):
        cat = treecorr.Catalog(
            ra=ra_arr, dec=dec_arr, w=w_arr, patch=patch_arr, **cat_kw_u
        )
        # TreeCorr's _set_npatch overwrites _npatch with max(patch)+1, which breaks
        # cross-correlations when a sparse redshift slice omits the highest patch ID.
        if n_patch_eff > 1:
            cat.load()
            cat._npatch = n_patch_eff
        return cat

    if explicit_patches:
        cat_u = _explicit_cat(ra_u, dec_u, w_unk, p_u)
        cat_ru = (
            None
            if ra_rand_unk is None
            else _explicit_cat(
                np.asarray(ra_rand_unk, dtype=np.float64),
                np.asarray(dec_rand_unk, dtype=np.float64),
                w_rand_unk,
                p_ru,
            )
        )
    else:
        cat_u = treecorr.Catalog(
            ra=ra_u, dec=dec_u, w=w_unk, patch_centers=patch_centers, **cat_kw_u
        )
        cat_ru = (
            None
            if ra_rand_unk is None
            else treecorr.Catalog(
                ra=np.asarray(ra_rand_unk, dtype=np.float64),
                dec=np.asarray(dec_rand_unk, dtype=np.float64),
                w=w_rand_unk,
                patch_centers=patch_centers,
                **cat_kw_u,
            )
        )

    # Pre-build full angular reference random catalogue if z_rand_ref is omitted
    cat_rr_full = None
    if z_rr is None:
        if explicit_patches:
            cat_rr_full = _explicit_cat(ra_rr, dec_rr, w_rand_ref, p_rr)
        else:
            cat_rr_full = treecorr.Catalog(
                ra=ra_rr, dec=dec_rr, w=w_rand_ref, patch_centers=patch_centers, **cat_kw_u
            )

    th_min_arr, th_max_arr = physical_to_angular_rad(
        cosmo, z_mid, scale_range[0], scale_range[1], scale_unit=scale_unit
    )

    w_ur = np.full(n_z, np.nan, dtype=np.float64)
    w_ur_jk = np.full((max(n_patch_eff, 1), n_z), np.nan, dtype=np.float64)
    w_rr = np.full(n_z, np.nan, dtype=np.float64) if compute_ref_auto else None
    w_rr_jk = (
        np.full((max(n_patch_eff, 1), n_z), np.nan, dtype=np.float64)
        if compute_ref_auto
        else None
    )

    for i in range(n_z):
        lo, hi = z_edges_arr[i], z_edges_arr[i + 1]
        sel_r = (z_r >= lo) & (z_r < hi) if i < n_z - 1 else (z_r >= lo) & (z_r <= hi)
        if np.count_nonzero(sel_r) < 2:
            continue

        w_r_i = None if w_ref is None else np.asarray(w_ref, dtype=np.float64)[sel_r]
        if explicit_patches:
            cat_r_i = _explicit_cat(ra_r[sel_r], dec_r[sel_r], w_r_i, p_r[sel_r])
        else:
            cat_r_i = treecorr.Catalog(
                ra=ra_r[sel_r],
                dec=dec_r[sel_r],
                w=w_r_i,
                patch_centers=patch_centers,
                **cat_kw_u,
            )

        if z_rr is None:
            cat_rr_i = cat_rr_full
        else:
            sel_rr = (z_rr >= lo) & (z_rr < hi) if i < n_z - 1 else (z_rr >= lo) & (z_rr <= hi)
            if np.count_nonzero(sel_rr) < 2:
                continue
            w_rr_i = (
                None if w_rand_ref is None else np.asarray(w_rand_ref, dtype=np.float64)[sel_rr]
            )
            if explicit_patches:
                cat_rr_i = _explicit_cat(ra_rr[sel_rr], dec_rr[sel_rr], w_rr_i, p_rr[sel_rr])
            else:
                cat_rr_i = treecorr.Catalog(
                    ra=ra_rr[sel_rr],
                    dec=dec_rr[sel_rr],
                    w=w_rr_i,
                    patch_centers=patch_centers,
                    **cat_kw_u,
                )

        w_i, jk_i = _measure_slice_pair(
            cat_r_i,
            cat_u,
            cat_rr_i,
            cat_ru,
            th_min_rad=float(th_min_arr[i]),
            th_max_rad=float(th_max_arr[i]),
            nbins=n_rad_bins,
            estimator=estimator,
            weight_mode=weight_mode,
            r_power=r_power,
            bin_slop=bin_slop,
            n_patch=n_patch_eff,
            num_threads=num_threads,
            is_auto=False,
        )
        w_ur[i] = w_i
        w_ur_jk[:, i] = jk_i

        if compute_ref_auto and w_rr is not None and w_rr_jk is not None:
            wa_i, jka_i = _measure_slice_pair(
                cat_r_i,
                cat_r_i,
                cat_rr_i,
                cat_rr_i,
                th_min_rad=float(th_min_arr[i]),
                th_max_rad=float(th_max_arr[i]),
                nbins=n_rad_bins,
                estimator="LS" if estimator == "LS" else "DP",
                weight_mode=weight_mode,
                r_power=r_power,
                bin_slop=bin_slop,
                n_patch=n_patch_eff,
                num_threads=num_threads,
                is_auto=True,
            )
            w_rr[i] = wa_i
            w_rr_jk[:, i] = jka_i

    w_ur_cov = jackknife_covariance(w_ur_jk)
    w_ur_err = np.sqrt(np.maximum(np.diag(w_ur_cov), 0.0))

    w_rr_err = None
    w_mm = None
    b_r = None
    nz_bias = None
    nz_bias_err = None
    nz_bias_cov = None
    nz_bias_jk = None

    if compute_ref_auto and w_rr is not None and w_rr_jk is not None:
        w_rr_cov = jackknife_covariance(w_rr_jk)
        w_rr_err = np.sqrt(np.maximum(np.diag(w_rr_cov), 0.0))

        w_mm = np.asarray(
            matter_correlation_kernel(
                cosmo,
                z_mid,
                scale_range=scale_range,
                scale_unit=scale_unit,
                n_rad_bins=n_rad_bins,
                weight_mode=weight_mode,
                r_power=r_power,
                nonlinear=nonlinear_wmm,
            ),
            dtype=np.float64,
        )
        b_r = np.sqrt(np.maximum(w_rr * dz / w_mm, 0.0))
        denom = np.sqrt(np.where(w_rr > 0.0, w_rr * dz * w_mm, np.nan))
        denom_jk = np.sqrt(np.where(w_rr_jk > 0.0, w_rr_jk * dz[None, :] * w_mm[None, :], np.nan))
        nz_bias = w_ur / denom
        nz_bias_jk = w_ur_jk / denom_jk
        nz_bias_cov = jackknife_covariance(nz_bias_jk)
        nz_bias_err = np.sqrt(np.maximum(np.diag(nz_bias_cov), 0.0))

    return ClusteringMeasurement(
        z_edges=z_edges_arr,
        z_mid=z_mid,
        dz=dz,
        w_ur=w_ur,
        w_ur_err=w_ur_err,
        w_ur_cov=w_ur_cov,
        w_ur_jk=w_ur_jk,
        w_rr=w_rr,
        w_rr_err=w_rr_err,
        w_rr_jk=w_rr_jk,
        w_mm=w_mm,
        b_r=b_r,
        nz_bias=nz_bias,
        nz_bias_err=nz_bias_err,
        nz_bias_cov=nz_bias_cov,
        nz_bias_jk=nz_bias_jk,
        scale_range=scale_range,
        scale_unit=scale_unit,
        estimator=estimator,
        weight_mode=weight_mode,
        r_power=r_power,
        n_patch=n_patch_eff,
    )


# ---------------------------------------------------------------------------
# Dark-matter clustering kernel w_mm(z) and magnification operators
# ---------------------------------------------------------------------------


def matter_correlation_kernel(
    cosmo: theory.Cosmology,
    z: np.ndarray | jax.Array,
    *,
    scale_range: tuple[float, float] = (1.5, 5.0),
    scale_unit: ScaleUnit = "cMpc",
    n_rad_bins: int = 10,
    weight_mode: WeightMode = "bin",
    r_power: float = -1.0,
    nonlinear: bool = True,
    matter_type: str = "cb",
    n_k: int = 1024,
    lmax: int | None = None,
    nside_pixwin: int | None = None,
) -> jax.Array:
    """Compute the scale-integrated dark-matter Limber kernel `w_mm(z)` per unit `z`.

    Under Limber, a narrow tophat slice of width `dz` and bias `b` has
    `w_rr(z) = b**2 * w_mm(z) / dz`, and a cross-correlation with an unknown
    sample `n_u(z)` has `w_ur_clust(z) = b_u(z) * b_r(z) * n_u(z) * w_mm(z)`.

    Uses the exact area-averaged Bessel kernel `J0_bar(k; r_lo, r_hi)` over
    each radial bin `[r_lo, r_hi]`. Optionally applies a finite harmonic band
    limit `lmax` and HEALPix pixel window `nside_pixwin` to match finite-`nside`
    lightcone mocks.
    """
    z_np = np.atleast_1d(np.asarray(z, dtype=np.float64))
    z_j = jnp.asarray(z_np, dtype=jnp.float64)
    chi_np = np.asarray(theory.comoving_distance(cosmo, z_j), dtype=np.float64)
    hz_over_c = (100.0 * float(cosmo.h) / theory.C_KMS) * np.asarray(
        theory.hubble_e(cosmo, z_j), dtype=np.float64
    )

    th_lo, th_hi = physical_to_angular_rad(
        cosmo, z_np, scale_range[0], scale_range[1], scale_unit=scale_unit
    )

    k_grid = np.geomspace(1e-4, 30.0, n_k)
    ln_k = np.log(k_grid)
    pk = np.asarray(
        theory.nonlinear_matter_power(
            cosmo, jnp.asarray(k_grid), z_j, nonlinear=nonlinear, matter_type=matter_type
        ),
        dtype=np.float64,
    )
    if pk.ndim == 1:
        pk = pk[None, :]

    pw_ell = None
    if nside_pixwin is not None:
        import healpy as hp

        l_pw = lmax if lmax is not None else 3 * nside_pixwin
        pw_ell = hp.pixwin(nside_pixwin, lmax=l_pw)

    w_out = np.empty(len(z_np), dtype=np.float64)
    for iz in range(len(z_np)):
        edges_th = np.geomspace(th_lo[iz], th_hi[iz], n_rad_bins + 1)
        weights = _angular_bin_weights(edges_th, r_power, weight_mode)
        r_edges = chi_np[iz] * edges_th  # comoving Mpc

        pk_iz = pk[iz].copy()
        if lmax is not None or pw_ell is not None:
            ell_k = k_grid * chi_np[iz] - 0.5
            if lmax is not None:
                pk_iz = np.where(ell_k <= lmax, pk_iz, 0.0)
            if pw_ell is not None:
                l_idx = np.clip(ell_k, 0.0, len(pw_ell) - 1)
                pw_k = np.interp(l_idx, np.arange(len(pw_ell)), pw_ell)
                pk_iz = pk_iz * (pw_k * pw_k)

        # Bin-averaged J0(k r) over each [r_lo, r_hi]: 2*(r_hi J1(k r_hi) - r_lo J1(k r_lo)) / (k (r_hi^2 - r_lo^2))
        r_lo = r_edges[:-1, None]
        r_hi = r_edges[1:, None]
        kr_lo = k_grid[None, :] * r_lo
        kr_hi = k_grid[None, :] * r_hi
        j0_bar = 2.0 * (r_hi * j1(kr_hi) - r_lo * j1(kr_lo)) / (
            k_grid[None, :] * (r_hi * r_hi - r_lo * r_lo)
        )
        # Integral (k dk / 2pi) P(k) J0_bar = integral d(ln k) (k^2 / 2pi) P(k) J0_bar
        integrand = (k_grid[None, :] ** 2 / (2.0 * math.pi)) * pk_iz[None, :] * j0_bar
        w_bins = hz_over_c[iz] * np.trapezoid(integrand, ln_k, axis=-1)
        w_out[iz] = float(np.sum(weights * w_bins))

    return jnp.asarray(w_out, dtype=jnp.float64)


def build_wz_operators(
    cosmo: theory.Cosmology,
    z_edges: np.ndarray,
    z_grid: np.ndarray,
    *,
    scale_range: tuple[float, float] = (1.5, 5.0),
    scale_unit: ScaleUnit = "cMpc",
    n_rad_bins: int = 10,
    weight_mode: WeightMode = "bin",
    r_power: float = -1.0,
    nonlinear: bool = True,
    matter_type: str = "cb",
    lmax: int | None = None,
    nside_pixwin: int | None = None,
) -> WZForwardOperators:
    """Precompute clustering and magnification projection matrices for the WZ likelihood."""
    z_e = np.asarray(z_edges, dtype=np.float64)
    z_g = np.asarray(z_grid, dtype=np.float64)
    n_z = len(z_e) - 1
    n_g = len(z_g)
    z_mid = 0.5 * (z_e[:-1] + z_e[1:])
    dz_slice = np.diff(z_e)

    # Trapezoidal quadrature weights on z_grid
    w_trap = np.zeros(n_g, dtype=np.float64)
    dz_g = np.diff(z_g)
    w_trap[:-1] += 0.5 * dz_g
    w_trap[1:] += 0.5 * dz_g

    # Slice tophat distributions n_{r,i}(z) on z_grid (normalised to integral 1)
    n_r = np.zeros((n_z, n_g), dtype=np.float64)
    for i in range(n_z):
        lo, hi = z_e[i], z_e[i + 1]
        # Exact overlap fraction for piecewise-linear grid points inside [lo, hi]
        inside = (z_g >= lo) & (z_g <= hi)
        if np.any(inside):
            n_r[i, inside] = 1.0
            norm = float(np.sum(n_r[i] * w_trap))
            if norm > 0.0:
                n_r[i] /= norm

    R_mat = n_r * w_trap[None, :]  # (Nz, Ng)

    # Matter correlation kernel at slice centres and smoothly interpolated onto z_grid
    z_g_safe = np.maximum(z_g, 1e-3)
    w_mm_slice = np.asarray(
        matter_correlation_kernel(
            cosmo,
            z_mid,
            scale_range=scale_range,
            scale_unit=scale_unit,
            n_rad_bins=n_rad_bins,
            weight_mode=weight_mode,
            r_power=r_power,
            nonlinear=nonlinear,
            matter_type=matter_type,
            lmax=lmax,
            nside_pixwin=nside_pixwin,
        ),
        dtype=np.float64,
    )
    z_knots = np.linspace(max(float(z_g_safe[0]), 0.01), float(z_g_safe[-1]), 48)
    w_mm_knots = np.asarray(
        matter_correlation_kernel(
            cosmo,
            z_knots,
            scale_range=scale_range,
            scale_unit=scale_unit,
            n_rad_bins=n_rad_bins,
            weight_mode=weight_mode,
            r_power=r_power,
            nonlinear=nonlinear,
            matter_type=matter_type,
            lmax=lmax,
            nside_pixwin=nside_pixwin,
        ),
        dtype=np.float64,
    )
    w_mm_grid = np.interp(z_g_safe, z_knots, w_mm_knots)
    w_mm_grid = np.where(z_g > 1e-4, w_mm_grid, 0.0)

    # Lensing kernel L(z_lens, z_src) on z_grid x z_grid:
    # q(z_l) = int dz_s L(z_l, z_s) n(z_s)
    chi_g = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z_g_safe)), dtype=np.float64)
    e_g = np.asarray(theory.hubble_e(cosmo, jnp.asarray(z_g_safe)), dtype=np.float64)
    pref = 1.5 * float(cosmo.omega_m) * (100.0 * float(cosmo.h) / theory.C_KMS)
    # L[l, s] for z_l < z_s
    geom = np.maximum((chi_g[None, :] - chi_g[:, None]) / chi_g[None, :], 0.0)
    L_mat = pref * ((1.0 + z_g_safe) * chi_g / e_g)[:, None] * geom
    L_mat = np.where(z_g[:, None] > 1e-4, L_mat, 0.0)

    # q_u(z_l) = (L_mat * w_trap[None, :]) @ n_u
    Q_op = L_mat * w_trap[None, :]  # (Ng_lens, Ng_src)

    # Ref lenses Unknown: K_{r_i -> u} = int dz_l n_{r,i}(z_l) w_mm(z_l) q_u(z_l)
    # = (R_mat * w_mm_grid[None, :]) @ Q_op @ n_u
    M_r_to_u = (R_mat * w_mm_grid[None, :]) @ Q_op  # (Nz, Ng)

    # Lensing efficiency of each reference slice: q_r[i, l] = Q_op[l, :] @ n_r[i, :]
    q_r = (Q_op @ n_r.T).T  # (Nz, Ng)

    # Unknown lenses Ref: K_{u -> r_i} = int dz_l (b_u n_u)(z_l) w_mm(z_l) q_r[i, z_l]
    M_u_to_r = q_r * (w_mm_grid * w_trap)[None, :]  # (Nz, Ng)

    # Magnification x Magnification: int dz_l q_r[i, z_l] w_mm(z_l) q_u(z_l)
    M_kk = (q_r * (w_mm_grid * w_trap)[None, :]) @ Q_op  # (Nz, Ng)

    return WZForwardOperators(
        z_grid=jnp.asarray(z_g, dtype=jnp.float64),
        z_edges=jnp.asarray(z_e, dtype=jnp.float64),
        z_mid=jnp.asarray(z_mid, dtype=jnp.float64),
        dz=jnp.asarray(dz_slice, dtype=jnp.float64),
        w_mm_slice=jnp.asarray(w_mm_slice, dtype=jnp.float64),
        w_mm_grid=jnp.asarray(w_mm_grid, dtype=jnp.float64),
        R_mat=jnp.asarray(R_mat, dtype=jnp.float64),
        M_r_to_u=jnp.asarray(M_r_to_u, dtype=jnp.float64),
        M_u_to_r=jnp.asarray(M_u_to_r, dtype=jnp.float64),
        M_kk=jnp.asarray(M_kk, dtype=jnp.float64),
    )


# ---------------------------------------------------------------------------
# n(z) parametrisations (pure JAX)
# ---------------------------------------------------------------------------


def shift_stretch_nz(
    z_grid: jax.Array,
    nz_fid: jax.Array,
    dz_shift: float | jax.Array,
    stretch: float | jax.Array,
    *,
    z_pivot: float | jax.Array | None = None,
) -> jax.Array:
    """Shift and stretch a fiducial `n(z)` and renormalise to unit integral.

    `n(z; dz, s) proportional to n_fid(z_piv + (z - z_piv - dz) / s)`.
    Positive `dz_shift` moves `<z>` to higher redshift; `stretch > 1` broadens.
    """
    z_g = jnp.asarray(z_grid, dtype=jnp.float64)
    n_f = jnp.asarray(nz_fid, dtype=jnp.float64)
    norm_f = jnp.trapezoid(n_f, z_g)
    n_f = n_f / jnp.maximum(norm_f, 1e-30)
    if z_pivot is None:
        z_pivot = jnp.trapezoid(z_g * n_f, z_g)
    z_eval = z_pivot + (z_g - z_pivot - dz_shift) / stretch
    n_out = jnp.interp(z_eval, z_g, n_f, left=0.0, right=0.0)
    n_out = jnp.maximum(n_out, 0.0)
    norm = jnp.trapezoid(n_out, z_g)
    return n_out / jnp.maximum(norm, 1e-30)


def mode_amplitude_nz(
    z_grid: jax.Array,
    nz_mean: jax.Array,
    modes: jax.Array,
    amplitudes: jax.Array,
) -> jax.Array:
    """Construct `n(z; u) = clip(n_mean + sum_k u_k * modes[k], 0)` normalised to 1.

    Parameters
    ----------
    z_grid
        1D redshift grid `(Ng,)`.
    nz_mean
        Mean/fiducial `n(z)` on `z_grid`, shape `(Ng,)`.
    modes
        Basis mode shapes (e.g. WL-modes / PCA / spline basis), shape `(K, Ng)`.
    amplitudes
        Mode amplitudes `u`, shape `(K,)`.
    """
    z_g = jnp.asarray(z_grid, dtype=jnp.float64)
    n_raw = jnp.asarray(nz_mean, dtype=jnp.float64) + jnp.asarray(amplitudes, dtype=jnp.float64) @ jnp.asarray(modes, dtype=jnp.float64)
    n_pos = jnp.maximum(n_raw, 0.0)
    norm = jnp.trapezoid(n_pos, z_g)
    return n_pos / jnp.maximum(norm, 1e-30)


# ---------------------------------------------------------------------------
# Marginalised DES Y6 WZ likelihood (pure JAX, differentiable)
# ---------------------------------------------------------------------------


def _legendre_basis(x: jax.Array, order: int) -> jax.Array:
    """Evaluate Legendre polynomials `P_0(x) .. P_order(x)`, shape `(order + 1, N)`."""
    polys = [jnp.ones_like(x)]
    if order >= 1:
        polys.append(x)
    for k in range(1, order):
        p_next = ((2 * k + 1) * x * polys[-1] - k * polys[-2]) / (k + 1)
        polys.append(p_next)
    return jnp.stack(polys, axis=0)


def _linear_gaussian_marginal_loglik(
    data: jax.Array,
    cov_inv: jax.Array,
    logdet_cov: jax.Array,
    design: jax.Array,
    prior_mean: jax.Array,
    prior_prec: jax.Array,
    logdet_prior_prec: jax.Array,
    offset: jax.Array | None = None,
    n_eff: float | jax.Array | None = None,
) -> jax.Array:
    """Exact log marginal likelihood integrating `eta ~ N(mu, prec^-1)` out of `d = offset + X eta + eps`.

    Uses closed-form Schur complement for 1x1 and 2x2 nuisance systems (zero
    LAPACK FFI overhead inside `vmap`/`hessian`) and Cholesky for P >= 3.
    """
    y = data if offset is None else data - offset
    XtCinv = design.T @ cov_inv
    post_prec = prior_prec + XtCinv @ design
    rhs = prior_prec @ prior_mean + XtCinv @ y

    n_p = design.shape[1]
    if n_p == 1:
        a = post_prec[0, 0]
        eta_hat = (rhs[0] / a)[None]
        logdet_post_prec = jnp.log(a)
    elif n_p == 2:
        a, b = post_prec[0, 0], post_prec[0, 1]
        d = post_prec[1, 1]
        det = a * d - b * b
        inv_det = 1.0 / det
        eta_hat = jnp.array(
            [(d * rhs[0] - b * rhs[1]) * inv_det, (-b * rhs[0] + a * rhs[1]) * inv_det],
            dtype=data.dtype,
        )
        logdet_post_prec = jnp.log(det)
    else:
        chol = jnp.linalg.cholesky(post_prec)
        eta_hat = jax.scipy.linalg.cho_solve((chol, True), rhs)
        logdet_post_prec = 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))

    resid = y - design @ eta_hat
    d_eta = eta_hat - prior_mean
    chi2 = resid @ (cov_inv @ resid) + d_eta @ (prior_prec @ d_eta)
    n_d = data.shape[0] if n_eff is None else n_eff
    return -0.5 * (
        chi2 + logdet_cov + logdet_post_prec - logdet_prior_prec + n_d * math.log(2.0 * math.pi)
    )


def _adaptive_1d_log_marginal(
    log_lik_fn,
    prior_mean: ArrayLike,
    prior_std: ArrayLike,
    n_quad: int = 21,
) -> jax.Array:
    """Integrate `exp(log_lik(x)) * N(x | prior_mean, prior_std^2)` over 1D `x`.

    Locates the posterior mode and width via coarse grid + 3-point quadratic
    refinement (zero nested autodiff), then evaluates `n_quad`-point
    mode-centered Gauss-Hermite quadrature.
    """
    mu = jnp.asarray(prior_mean, dtype=jnp.float64)
    sig = jnp.asarray(prior_std, dtype=jnp.float64)
    log_norm_p = -0.5 * math.log(2.0 * math.pi) - jnp.log(sig)

    def log_joint(x):
        return log_lik_fn(x) + log_norm_p - 0.5 * ((x - mu) / sig) ** 2

    # 1. Coarse scan on 17 points over [mu - 5*sig, mu + 5*sig]
    n_coarse = 17
    coarse = mu + sig * jnp.linspace(-5.0, 5.0, n_coarse)
    h0 = 10.0 * sig / (n_coarse - 1)
    vals = jax.vmap(log_joint)(coarse)
    k = jnp.clip(jnp.argmax(vals), 1, n_coarse - 2)
    g_m, g_0, g_p = vals[k - 1], vals[k], vals[k + 1]
    d2 = g_p - 2.0 * g_0 + g_m
    d1 = 0.5 * (g_p - g_m)
    neg_d2 = jnp.maximum(-d2, 1e-6)
    x1 = coarse[k] + h0 * jnp.clip(d1 / neg_d2, -1.0, 1.0)
    s1 = jnp.clip(h0 / jnp.sqrt(neg_d2), 1e-3 * sig, 2.0 * sig)

    # 2. One local 3-point quadratic refinement around (x1, s1)
    pts = jnp.array([x1 - s1, x1, x1 + s1])
    v2 = jax.vmap(log_joint)(pts)
    d2_loc = v2[2] - 2.0 * v2[1] + v2[0]
    d1_loc = 0.5 * (v2[2] - v2[0])
    neg_d2_loc = jnp.maximum(-d2_loc, 1e-6)
    x_hat = x1 + s1 * jnp.clip(d1_loc / neg_d2_loc, -1.0, 1.0)
    sig_post = jnp.clip(s1 / jnp.sqrt(neg_d2_loc), 1e-3 * sig, 2.0 * sig)

    x_c = jax.lax.stop_gradient(x_hat)
    s_c = jax.lax.stop_gradient(sig_post)

    # 3. Mode-centered Gauss-Hermite quadrature
    t_np, w_np = np.polynomial.hermite.hermgauss(n_quad)
    t_j = jnp.asarray(t_np, dtype=jnp.float64)
    log_w_j = jnp.asarray(np.log(w_np), dtype=jnp.float64)
    x_nodes = x_c + math.sqrt(2.0) * s_c * t_j
    g_nodes = jax.vmap(log_joint)(x_nodes)
    return jnp.log(math.sqrt(2.0) * s_c) + jax.scipy.special.logsumexp(
        log_w_j + t_j * t_j + g_nodes
    )


# @sc [decision:redshift_calibration.clustering_redshift_likelihood]
def wz_log_likelihood_nz(
    nz_u: ArrayLike,
    data: ArrayLike,
    cov: ArrayLike,
    ops: WZForwardOperators,
    *,
    b_r: ArrayLike | None = None,
    observable: Literal["nz_bias", "w_ur"] = "nz_bias",
    bias_model: BiasModelType = "powerlaw",
    z_pivot: ArrayLike | None = None,
    b0_prior: tuple[ArrayLike, ArrayLike] = (1.5, 5.0),
    alpha_prior: tuple[ArrayLike, ArrayLike] = (1.0, 1.0),
    poly_order: int = 2,
    poly_prior_stds: tuple[float, ...] | None = None,
    include_magnification: bool = True,
    c_mag_u_prior: tuple[ArrayLike, ArrayLike] = (0.0, 3.0),
    c_mag_r: ArrayLike = 0.0,
    n_quad: int = 15,
    _use_alpha_quad: bool | None = None,
    _use_c_mag_u_marg: bool | None = None,
    _precomputed_cov: tuple[jax.Array, jax.Array, jax.Array] | None = None,
) -> jax.Array:
    """Marginalised log-likelihood `ln P(data | n_u)` for a candidate `n_u(z)` on `ops.z_grid`.

    Marginalises over smooth unknown-sample bias evolution `b_u(z)` and
    (when `include_magnification=True`) lensing magnification `C_mag_u = 2(alpha_u - 1)`.

    Parameters
    ----------
    nz_u
        Candidate unknown redshift distribution evaluated on `ops.z_grid`,
        normalised to unit integral.
    data, cov
        Measured vector (`(Nz_used,)`) and its covariance matrix `(Nz_used, Nz_used)`:
        either `nz_bias = w_ur / sqrt(w_rr * dz * w_mm)` (`observable="nz_bias"`,
        default) or raw `w_ur` (`observable="w_ur"`, requires `b_r`).
    ops
        Precomputed `WZForwardOperators` matching the slices in `data`.
    b_r
        Reference bias per slice `(Nz,)`, used for the `u -> r` magnification term
        and for `observable="w_ur"`. Defaults to ones if omitted in `"nz_bias"` mode.
    bias_model
        - `"powerlaw"`: `b_u(z) = b0 * ((1 + z) / (1 + z_pivot))**alpha`,
          marginalising `b0` (and `c_mag_u`) analytically and `alpha` by exact
          `n_quad`-point Gauss-Hermite quadrature.
        - `"poly"`: `b_u(z) = sum_{k=0}^{poly_order} c_k P_k(x(z))`, exact
          closed-form Gaussian marginalisation over all `c_k` and `c_mag_u`.
        - `"exp_poly"`: `b_u(z) = b0 * exp(sum_{k=1}^{poly_order} s_k P_k(x(z)))`
          (DES Y6), marginalising `(b0, c_mag_u)` analytically and `s_k` by
          Gauss-Hermite quadrature (for `poly_order <= 2`) or Laplace.
    include_magnification
        If `True`, includes `g_r x kappa_u` (marginalised over `c_mag_u ~ N(*c_mag_u_prior)`)
        and `kappa_r x g_u` (at given `c_mag_r`). If `False`, sets magnification to zero.
    """
    n_u = jnp.asarray(nz_u, dtype=jnp.float64)
    y = jnp.asarray(data, dtype=jnp.float64)
    if _precomputed_cov is None:
        C = jnp.asarray(cov, dtype=jnp.float64)
        chol_c = jnp.linalg.cholesky(C)
        cov_inv = jax.scipy.linalg.cho_solve(
            (chol_c, True), jnp.eye(C.shape[0], dtype=jnp.float64)
        )
        logdet_cov = 2.0 * jnp.sum(jnp.log(jnp.diag(chol_c)))
        n_eff = float(C.shape[0])
    else:
        cov_inv, logdet_cov, n_eff = _precomputed_cov

    b_r_arr = jnp.ones_like(ops.z_mid) if b_r is None else jnp.asarray(b_r, dtype=jnp.float64)
    c_mr = jnp.broadcast_to(jnp.asarray(c_mag_r, dtype=jnp.float64), ops.z_mid.shape)

    # Scaling factor from w_ur to observable:
    # observable == "nz_bias": divide w_ur by (b_r * w_mm_slice)
    if observable == "nz_bias":
        obs_scale = 1.0 / jnp.maximum(b_r_arr * ops.w_mm_slice, 1e-30)
    elif observable == "w_ur":
        obs_scale = jnp.ones_like(ops.z_mid)
    else:
        raise ValueError(f"observable must be 'nz_bias' or 'w_ur', got {observable!r}")

    z_g = ops.z_grid
    z_lo = ops.z_edges[0]
    z_hi = ops.z_edges[-1]
    x_g = 2.0 * (z_g - 0.5 * (z_lo + z_hi)) / jnp.maximum(z_hi - z_lo, 1e-6)
    z_piv = (
        0.5 * (z_lo + z_hi) if z_pivot is None else jnp.asarray(z_pivot, dtype=jnp.float64)
    )

    # Magnification column for C_mag_u: (b_r * M_r_to_u @ n_u + c_mr * M_kk @ n_u) * obs_scale
    mag_u_col = (b_r_arr * (ops.M_r_to_u @ n_u) + c_mr * (ops.M_kk @ n_u)) * obs_scale

    def _clustering_col(shape_g: jax.Array) -> jax.Array:
        bn = shape_g * n_u
        w_clust = b_r_arr * ops.w_mm_slice * (ops.R_mat @ bn)
        if include_magnification:
            w_clust = w_clust + c_mr * (ops.M_u_to_r @ bn)
        return w_clust * obs_scale

    marg_c_mag_u = (
        (float(c_mag_u_prior[1]) > 0.0) if _use_c_mag_u_marg is None else bool(_use_c_mag_u_marg)
    )
    use_alpha_q = (
        (float(alpha_prior[1]) > 0.0) if _use_alpha_quad is None else bool(_use_alpha_quad)
    )

    if bias_model == "poly":
        L = _legendre_basis(x_g, poly_order)  # (M+1, Ng)
        cols = [_clustering_col(L[k]) for k in range(poly_order + 1)]
        if poly_prior_stds is None:
            stds_b = (b0_prior[1],) + tuple(1.0 for _ in range(poly_order))
        else:
            stds_b = tuple(float(s) for s in poly_prior_stds)
        means_b = (b0_prior[0],) + tuple(0.0 for _ in range(poly_order))

        if include_magnification and marg_c_mag_u:
            cols.append(mag_u_col)
            mu = jnp.asarray(means_b + (c_mag_u_prior[0],), dtype=jnp.float64)
            stds = jnp.asarray(stds_b + (c_mag_u_prior[1],), dtype=jnp.float64)
            offset = None
        else:
            mu = jnp.asarray(means_b, dtype=jnp.float64)
            stds = jnp.asarray(stds_b, dtype=jnp.float64)
            offset = (c_mag_u_prior[0] * mag_u_col) if include_magnification else None

        X = jnp.stack(cols, axis=-1)
        prec = jnp.diag(1.0 / (stds * stds))
        logdet_prec = jnp.sum(-2.0 * jnp.log(stds))
        return _linear_gaussian_marginal_loglik(
            y, cov_inv, logdet_cov, X, mu, prec, logdet_prec, offset=offset, n_eff=n_eff
        )

    def _marg_b0_and_mag(shape_g: jax.Array) -> jax.Array:
        c0 = _clustering_col(shape_g)
        if include_magnification and marg_c_mag_u:
            X = jnp.stack([c0, mag_u_col], axis=-1)
            mu = jnp.asarray([b0_prior[0], c_mag_u_prior[0]], dtype=jnp.float64)
            stds = jnp.asarray([b0_prior[1], c_mag_u_prior[1]], dtype=jnp.float64)
            offset = None
        else:
            X = c0[:, None]
            mu = jnp.asarray([b0_prior[0]], dtype=jnp.float64)
            stds = jnp.asarray([b0_prior[1]], dtype=jnp.float64)
            offset = (c_mag_u_prior[0] * mag_u_col) if include_magnification else None
        prec = jnp.diag(1.0 / (stds * stds))
        logdet_prec = jnp.sum(-2.0 * jnp.log(stds))
        return _linear_gaussian_marginal_loglik(
            y, cov_inv, logdet_cov, X, mu, prec, logdet_prec, offset=offset, n_eff=n_eff
        )

    if bias_model == "powerlaw":
        alpha_mu = jnp.asarray(alpha_prior[0], dtype=jnp.float64)
        alpha_sig = jnp.asarray(alpha_prior[1], dtype=jnp.float64)
        log_ratio = jnp.log((1.0 + z_g) / (1.0 + z_piv))
        if not use_alpha_q:
            return _marg_b0_and_mag(jnp.exp(alpha_mu * log_ratio))
        return _adaptive_1d_log_marginal(
            lambda a: _marg_b0_and_mag(jnp.exp(a * log_ratio)),
            alpha_mu,
            alpha_sig,
            n_quad=n_quad,
        )

    if bias_model == "exp_poly":
        L = _legendre_basis(x_g, poly_order)[1:]  # P_1 .. P_order, shape (M, Ng)
        m_ord = L.shape[0]
        if poly_prior_stds is None:
            s_stds = jnp.full(m_ord, 0.5, dtype=jnp.float64)
        else:
            s_stds = jnp.asarray(poly_prior_stds, dtype=jnp.float64)
        if m_ord == 1:
            return _adaptive_1d_log_marginal(
                lambda s: _marg_b0_and_mag(jnp.exp(s * L[0])),
                0.0,
                s_stds[0],
                n_quad=n_quad,
            )
        # Multi-D (order >= 2): Laplace approximation around MAP s* via damped Newton
        s_prec = jnp.diag(1.0 / (s_stds * s_stds))

        def neg_log_post(s):
            return -_marg_b0_and_mag(jnp.exp(s @ L)) + 0.5 * s @ (s_prec @ s)

        g_fn = jax.grad(neg_log_post)
        h_fn = jax.hessian(neg_log_post)
        s_cur = jnp.zeros(m_ord, dtype=jnp.float64)

        def step(carry, _):
            s = carry
            g = g_fn(s)
            H = h_fn(s) + 1e-4 * jnp.eye(m_ord)
            delta = jnp.linalg.solve(H, g)
            return s - jnp.clip(delta, -1.0, 1.0), None

        s_hat, _ = jax.lax.scan(step, s_cur, None, length=10)
        H_hat = h_fn(s_hat)
        _, logdet_H = jnp.linalg.slogdet(H_hat)
        logdet_prior_p = jnp.sum(-2.0 * jnp.log(s_stds))
        return -neg_log_post(s_hat) - 0.5 * (logdet_H - logdet_prior_p)

    raise ValueError(f"Unknown bias_model={bias_model!r}")


# ---------------------------------------------------------------------------
# High-level posterior fits: shift-and-stretch and mode amplitudes
# ---------------------------------------------------------------------------


def _slice_operators(ops: WZForwardOperators, mask: np.ndarray) -> WZForwardOperators:
    idx = jnp.asarray(np.flatnonzero(mask), dtype=jnp.int32)
    return WZForwardOperators(
        z_grid=ops.z_grid,
        z_edges=ops.z_edges,
        z_mid=ops.z_mid[idx],
        dz=ops.dz[idx],
        w_mm_slice=ops.w_mm_slice[idx],
        w_mm_grid=ops.w_mm_grid,
        R_mat=ops.R_mat[idx],
        M_r_to_u=ops.M_r_to_u[idx],
        M_u_to_r=ops.M_u_to_r[idx],
        M_kk=ops.M_kk[idx],
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "observable",
        "bias_model",
        "poly_order",
        "poly_prior_stds",
        "include_magnification",
        "n_quad",
        "use_alpha_quad",
        "use_c_mag_u_marg",
        "use_ls_prior",
    ),
)
def _eval_shift_stretch_grid_jit(
    dz_grid: jax.Array,
    ls_grid: jax.Array,
    n_f: jax.Array,
    z_mean_fid: jax.Array,
    d_full: jax.Array,
    cov_inv_full: jax.Array,
    logdet_cov: jax.Array,
    n_eff: jax.Array,
    ops_full: WZForwardOperators,
    b_r_full: jax.Array,
    z_piv: jax.Array,
    b0_mu: jax.Array,
    b0_sig: jax.Array,
    alpha_mu: jax.Array,
    alpha_sig: jax.Array,
    c_mag_u_mu: jax.Array,
    c_mag_u_sig: jax.Array,
    c_mag_r_arr: jax.Array,
    dz_pr_mu: jax.Array,
    dz_pr_sig: jax.Array,
    ls_pr_mu: jax.Array,
    ls_pr_sig: jax.Array,
    *,
    observable: str,
    bias_model: str,
    poly_order: int,
    poly_prior_stds: tuple[float, ...] | None,
    include_magnification: bool,
    n_quad: int,
    use_alpha_quad: bool,
    use_c_mag_u_marg: bool,
    use_ls_prior: bool,
):
    z_g = ops_full.z_grid
    pre_cov = (cov_inv_full, logdet_cov, n_eff)

    def eval_one(dz_val, ls_val):
        nz_c = shift_stretch_nz(z_g, n_f, dz_val, jnp.exp(ls_val), z_pivot=z_mean_fid)
        ll = wz_log_likelihood_nz(
            nz_c,
            d_full,
            cov_inv_full,
            ops_full,
            b_r=b_r_full,
            observable=observable,
            bias_model=bias_model,
            z_pivot=z_piv,
            b0_prior=(b0_mu, b0_sig),
            alpha_prior=(alpha_mu, alpha_sig),
            poly_order=poly_order,
            poly_prior_stds=poly_prior_stds,
            include_magnification=include_magnification,
            c_mag_u_prior=(c_mag_u_mu, c_mag_u_sig),
            c_mag_r=c_mag_r_arr,
            n_quad=n_quad,
            _use_alpha_quad=use_alpha_quad,
            _use_c_mag_u_marg=use_c_mag_u_marg,
            _precomputed_cov=pre_cov,
        )
        lp = -0.5 * ((dz_val - dz_pr_mu) / dz_pr_sig) ** 2
        if use_ls_prior:
            lp = lp - 0.5 * ((ls_val - ls_pr_mu) / ls_pr_sig) ** 2
        z_m = jnp.trapezoid(z_g * nz_c, z_g)
        return ll + lp, z_m

    # Use lax.map over outer dz_grid to keep intermediate working set inside L2/L3 cache
    return jax.lax.map(lambda d: jax.vmap(lambda s: eval_one(d, s))(ls_grid), dz_grid)


def _masked_precision(
    raw_d: np.ndarray,
    raw_c: np.ndarray,
    valid: np.ndarray,
    diagonal_cov: bool,
    *,
    n_patch: int | None = None,
    hartlap: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Embed `C_valid^{-1}` into a fixed-shape `(Nz, Nz)` precision matrix (zeros on masked slices)."""
    n_tot = len(raw_d)
    idx = np.flatnonzero(valid)
    n_d = len(idx)
    d_full = np.where(valid, raw_d, 0.0)
    c_sub = raw_c[np.ix_(idx, idx)].copy()
    if diagonal_cov:
        c_sub = np.diag(np.diag(c_sub))
    chol = np.linalg.cholesky(c_sub)
    c_sub_inv = np.linalg.inv(c_sub)
    logdet = float(2.0 * np.sum(np.log(np.diag(chol))))
    if not diagonal_cov and hartlap and n_patch is not None and n_patch > 1:
        if n_patch <= n_d + 2:
            raise ValueError(
                f"Full covariance for {n_d} slices cannot be inverted from {n_patch} "
                f"jackknife patches (need n_patch > n_d + 2); pass diagonal_cov=True "
                f"or increase n_patch."
            )
        f_h = float(n_patch - n_d - 2) / float(n_patch - 1)
        c_sub_inv = f_h * c_sub_inv
        logdet = logdet - n_d * math.log(f_h)
    cov_inv_full = np.zeros((n_tot, n_tot), dtype=np.float64)
    cov_inv_full[np.ix_(idx, idx)] = c_sub_inv
    return (
        jnp.asarray(d_full, dtype=jnp.float64),
        jnp.asarray(cov_inv_full, dtype=jnp.float64),
        jnp.asarray(logdet, dtype=jnp.float64),
        jnp.asarray(float(n_d), dtype=jnp.float64),
    )


def fit_nz_shift_stretch(
    measurement: ClusteringMeasurement,
    ops: WZForwardOperators,
    nz_fid: np.ndarray | jax.Array,
    *,
    observable: Literal["nz_bias", "w_ur"] = "nz_bias",
    slice_mask: np.ndarray | None = None,
    dz_prior: tuple[float, float] = (0.0, 0.15),
    ln_stretch_prior: tuple[float, float] = (0.0, 0.25),
    dz_bounds: tuple[float, float] = (-0.25, 0.25),
    ln_stretch_bounds: tuple[float, float] = (-0.5, 0.5),
    n_dz: int = 41,
    n_stretch: int = 21,
    diagonal_cov: bool = False,
    hartlap: bool = True,
    **lik_kwargs,
) -> ShiftStretchFit:
    """Compute exact 2D posterior over `(dz_shift, ln_stretch)` by grid quadrature in JAX."""
    if observable == "nz_bias":
        assert measurement.nz_bias is not None and measurement.nz_bias_cov is not None
        raw_d = measurement.nz_bias
        raw_c = measurement.nz_bias_cov
    else:
        raw_d = measurement.w_ur
        raw_c = measurement.w_ur_cov

    valid = np.isfinite(raw_d) & (np.diag(raw_c) > 0.0)
    if measurement.b_r is not None:
        valid &= np.isfinite(measurement.b_r) & (measurement.b_r > 0.0)
    if slice_mask is not None:
        valid &= np.asarray(slice_mask, dtype=bool)

    # Keep fixed full slice shape Nz so slice_mask variations never trigger XLA recompilation
    d_full, cov_inv_full, logdet_cov, n_eff = _masked_precision(
        raw_d, raw_c, valid, diagonal_cov, n_patch=measurement.n_patch, hartlap=hartlap
    )
    n_tot = len(raw_d)
    if measurement.b_r is None:
        b_r_full = jnp.ones(n_tot, dtype=jnp.float64)
    else:
        b_r_safe = np.where(valid, measurement.b_r, 1.0)
        b_r_full = jnp.asarray(b_r_safe, dtype=jnp.float64)

    z_g = ops.z_grid
    n_f = jnp.asarray(nz_fid, dtype=jnp.float64)
    n_f = n_f / jnp.trapezoid(n_f, z_g)
    z_mean_fid = float(jnp.trapezoid(z_g * n_f, z_g))

    dz_grid = jnp.linspace(dz_bounds[0], dz_bounds[1], n_dz)
    ls_grid = jnp.linspace(ln_stretch_bounds[0], ln_stretch_bounds[1], n_stretch)

    bias_model = lik_kwargs.get("bias_model", "powerlaw")
    z_piv_in = lik_kwargs.get("z_pivot", None)
    z_piv_val = float(0.5 * (ops.z_edges[0] + ops.z_edges[-1])) if z_piv_in is None else float(z_piv_in)
    b0_pr = lik_kwargs.get("b0_prior", (1.5, 5.0))
    alpha_pr = lik_kwargs.get("alpha_prior", (1.0, 1.0))
    poly_order = int(lik_kwargs.get("poly_order", 2))
    poly_stds = lik_kwargs.get("poly_prior_stds", None)
    if poly_stds is not None:
        poly_stds = tuple(float(x) for x in poly_stds)
    include_mag = bool(lik_kwargs.get("include_magnification", True))
    c_mag_u_pr = lik_kwargs.get("c_mag_u_prior", (0.0, 3.0))
    c_mag_r_in = lik_kwargs.get("c_mag_r", 0.0)
    if np.ndim(c_mag_r_in) == 1:
        c_mag_r_arr = jnp.asarray(np.where(valid, np.asarray(c_mag_r_in, dtype=np.float64), 0.0), dtype=jnp.float64)
    else:
        c_mag_r_arr = jnp.full(n_tot, float(c_mag_r_in), dtype=jnp.float64)
    n_quad = int(lik_kwargs.get("n_quad", 15))

    log_post, z_means = _eval_shift_stretch_grid_jit(
        dz_grid,
        ls_grid,
        n_f,
        jnp.asarray(z_mean_fid, dtype=jnp.float64),
        d_full,
        cov_inv_full,
        logdet_cov,
        n_eff,
        ops,
        b_r_full,
        jnp.asarray(z_piv_val, dtype=jnp.float64),
        jnp.asarray(b0_pr[0], dtype=jnp.float64),
        jnp.asarray(b0_pr[1], dtype=jnp.float64),
        jnp.asarray(alpha_pr[0], dtype=jnp.float64),
        jnp.asarray(alpha_pr[1], dtype=jnp.float64),
        jnp.asarray(c_mag_u_pr[0], dtype=jnp.float64),
        jnp.asarray(c_mag_u_pr[1], dtype=jnp.float64),
        c_mag_r_arr,
        jnp.asarray(dz_prior[0], dtype=jnp.float64),
        jnp.asarray(dz_prior[1], dtype=jnp.float64),
        jnp.asarray(ln_stretch_prior[0], dtype=jnp.float64),
        jnp.asarray(max(ln_stretch_prior[1], 1e-6), dtype=jnp.float64),
        observable=observable,
        bias_model=bias_model,
        poly_order=poly_order,
        poly_prior_stds=poly_stds,
        include_magnification=include_mag,
        n_quad=n_quad,
        use_alpha_quad=(float(alpha_pr[1]) > 0.0),
        use_c_mag_u_marg=(float(c_mag_u_pr[1]) > 0.0),
        use_ls_prior=(float(ln_stretch_prior[1]) > 0.0),
    )
    lp_np = np.asarray(log_post, dtype=np.float64)
    zm_np = np.asarray(z_means, dtype=np.float64)
    dz_np = np.asarray(dz_grid, dtype=np.float64)
    ls_np = np.asarray(ls_grid, dtype=np.float64)

    lp_shift = lp_np - np.max(lp_np)
    prob = np.exp(lp_shift)
    prob /= np.sum(prob)

    dz_mean = float(np.sum(prob * dz_np[:, None]))
    dz_std = float(np.sqrt(np.sum(prob * (dz_np[:, None] - dz_mean) ** 2)))
    ls_mean = float(np.sum(prob * ls_np[None, :]))
    ls_std = float(np.sqrt(np.sum(prob * (ls_np[None, :] - ls_mean) ** 2)))
    zm_mean = float(np.sum(prob * zm_np))
    zm_std = float(np.sqrt(np.sum(prob * (zm_np - zm_mean) ** 2)))

    i_max, j_max = np.unravel_index(int(np.argmax(lp_np)), lp_np.shape)
    dz_map = float(dz_np[i_max])
    ls_map = float(ls_np[j_max])
    nz_map = np.asarray(
        shift_stretch_nz(z_g, n_f, dz_map, math.exp(ls_map), z_pivot=z_mean_fid), dtype=np.float64
    )

    return ShiftStretchFit(
        dz_mean=dz_mean,
        dz_std=dz_std,
        dz_map=dz_map,
        ln_stretch_mean=ls_mean,
        ln_stretch_std=ls_std,
        ln_stretch_map=ls_map,
        z_mean_true_fid=z_mean_fid,
        z_mean_post=zm_mean,
        z_mean_std=zm_std,
        nz_map=nz_map,
        dz_grid=dz_np,
        ln_stretch_grid=ls_np,
        log_post_grid=lp_np,
    )


@functools.partial(
    jax.jit,
    static_argnames=(
        "observable",
        "bias_model",
        "poly_order",
        "poly_prior_stds",
        "include_magnification",
        "n_quad",
        "use_alpha_quad",
        "use_c_mag_u_marg",
    ),
)
def _mode_neg_log_post_val_grad(
    u: jax.Array,
    n_m: jax.Array,
    m_arr: jax.Array,
    u_sig: jax.Array,
    d_full: jax.Array,
    cov_inv_full: jax.Array,
    logdet_cov: jax.Array,
    n_eff: jax.Array,
    ops_full: WZForwardOperators,
    b_r_full: jax.Array,
    z_piv: jax.Array,
    b0_mu: jax.Array,
    b0_sig: jax.Array,
    alpha_mu: jax.Array,
    alpha_sig: jax.Array,
    c_mag_u_mu: jax.Array,
    c_mag_u_sig: jax.Array,
    c_mag_r_arr: jax.Array,
    *,
    observable: str,
    bias_model: str,
    poly_order: int,
    poly_prior_stds: tuple[float, ...] | None,
    include_magnification: bool,
    n_quad: int,
    use_alpha_quad: bool,
    use_c_mag_u_marg: bool,
):
    pre_cov = (cov_inv_full, logdet_cov, n_eff)

    def _nlp(u_in):
        nz_c = mode_amplitude_nz(ops_full.z_grid, n_m, m_arr, u_in)
        ll = wz_log_likelihood_nz(
            nz_c,
            d_full,
            cov_inv_full,
            ops_full,
            b_r=b_r_full,
            observable=observable,
            bias_model=bias_model,
            z_pivot=z_piv,
            b0_prior=(b0_mu, b0_sig),
            alpha_prior=(alpha_mu, alpha_sig),
            poly_order=poly_order,
            poly_prior_stds=poly_prior_stds,
            include_magnification=include_magnification,
            c_mag_u_prior=(c_mag_u_mu, c_mag_u_sig),
            c_mag_r=c_mag_r_arr,
            n_quad=n_quad,
            _use_alpha_quad=use_alpha_quad,
            _use_c_mag_u_marg=use_c_mag_u_marg,
            _precomputed_cov=pre_cov,
        )
        lp = -0.5 * jnp.sum((u_in / u_sig) ** 2)
        return -(ll + lp)

    return jax.value_and_grad(_nlp)(u)


def fit_nz_modes(
    measurement: ClusteringMeasurement,
    ops: WZForwardOperators,
    nz_mean: np.ndarray | jax.Array,
    modes: np.ndarray | jax.Array,
    *,
    observable: Literal["nz_bias", "w_ur"] = "nz_bias",
    slice_mask: np.ndarray | None = None,
    u_prior_std: float | np.ndarray = 1.0,
    diagonal_cov: bool = False,
    hartlap: bool = True,
    **lik_kwargs,
) -> ModeFit:
    """MAP and Laplace posterior over mode amplitudes `u` using exact JAX gradients."""
    if observable == "nz_bias":
        assert measurement.nz_bias is not None and measurement.nz_bias_cov is not None
        raw_d = measurement.nz_bias
        raw_c = measurement.nz_bias_cov
    else:
        raw_d = measurement.w_ur
        raw_c = measurement.w_ur_cov

    valid = np.isfinite(raw_d) & (np.diag(raw_c) > 0.0)
    if measurement.b_r is not None:
        valid &= np.isfinite(measurement.b_r) & (measurement.b_r > 0.0)
    if slice_mask is not None:
        valid &= np.asarray(slice_mask, dtype=bool)

    d_full, cov_inv_full, logdet_cov, n_eff = _masked_precision(
        raw_d, raw_c, valid, diagonal_cov, n_patch=measurement.n_patch, hartlap=hartlap
    )
    n_tot = len(raw_d)
    if measurement.b_r is None:
        b_r_full = jnp.ones(n_tot, dtype=jnp.float64)
    else:
        b_r_full = jnp.asarray(np.where(valid, measurement.b_r, 1.0), dtype=jnp.float64)

    z_g = ops.z_grid
    n_m = jnp.asarray(nz_mean, dtype=jnp.float64)
    m_arr = jnp.asarray(modes, dtype=jnp.float64)
    k_dim = m_arr.shape[0]
    u_sig = jnp.broadcast_to(jnp.asarray(u_prior_std, dtype=jnp.float64), (k_dim,))

    bias_model = lik_kwargs.get("bias_model", "powerlaw")
    z_piv_in = lik_kwargs.get("z_pivot", None)
    z_piv_val = float(0.5 * (ops.z_edges[0] + ops.z_edges[-1])) if z_piv_in is None else float(z_piv_in)
    b0_pr = lik_kwargs.get("b0_prior", (1.5, 5.0))
    alpha_pr = lik_kwargs.get("alpha_prior", (1.0, 1.0))
    poly_order = int(lik_kwargs.get("poly_order", 2))
    poly_stds = lik_kwargs.get("poly_prior_stds", None)
    if poly_stds is not None:
        poly_stds = tuple(float(x) for x in poly_stds)
    include_mag = bool(lik_kwargs.get("include_magnification", True))
    c_mag_u_pr = lik_kwargs.get("c_mag_u_prior", (0.0, 3.0))
    c_mag_r_in = lik_kwargs.get("c_mag_r", 0.0)
    if np.ndim(c_mag_r_in) == 1:
        c_mag_r_arr = jnp.asarray(np.where(valid, np.asarray(c_mag_r_in, dtype=np.float64), 0.0), dtype=jnp.float64)
    else:
        c_mag_r_arr = jnp.full(n_tot, float(c_mag_r_in), dtype=jnp.float64)
    n_quad = int(lik_kwargs.get("n_quad", 15))

    static_kw = dict(
        observable=observable,
        bias_model=bias_model,
        poly_order=poly_order,
        poly_prior_stds=poly_stds,
        include_magnification=include_mag,
        n_quad=n_quad,
        use_alpha_quad=(float(alpha_pr[1]) > 0.0),
        use_c_mag_u_marg=(float(c_mag_u_pr[1]) > 0.0),
    )
    arr_args = (
        n_m,
        m_arr,
        u_sig,
        d_full,
        cov_inv_full,
        logdet_cov,
        n_eff,
        ops,
        b_r_full,
        jnp.asarray(z_piv_val, dtype=jnp.float64),
        jnp.asarray(b0_pr[0], dtype=jnp.float64),
        jnp.asarray(b0_pr[1], dtype=jnp.float64),
        jnp.asarray(alpha_pr[0], dtype=jnp.float64),
        jnp.asarray(alpha_pr[1], dtype=jnp.float64),
        jnp.asarray(c_mag_u_pr[0], dtype=jnp.float64),
        jnp.asarray(c_mag_u_pr[1], dtype=jnp.float64),
        c_mag_r_arr,
    )

    def obj(u_np):
        val, grad = _mode_neg_log_post_val_grad(jnp.asarray(u_np, dtype=jnp.float64), *arr_args, **static_kw)
        return float(val), np.asarray(grad, dtype=np.float64)

    bounds = [(-4.0 * float(u_sig[k]), 4.0 * float(u_sig[k])) for k in range(k_dim)]
    res = minimize(
        obj,
        np.zeros(k_dim, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 40, "ftol": 1e-7},
    )
    u_map = np.asarray(res.x, dtype=np.float64)

    # Central finite-difference Hessian of exact JAX gradient (fast, zero 2nd-order recompile)
    eps = 1e-4
    H = np.zeros((k_dim, k_dim), dtype=np.float64)
    for k in range(k_dim):
        du = np.zeros(k_dim, dtype=np.float64)
        du[k] = eps
        _, gp = obj(u_map + du)
        _, gm = obj(u_map - du)
        H[:, k] = (gp - gm) / (2.0 * eps)
    H = 0.5 * (H + H.T)
    u_cov = np.linalg.inv(H)

    nz_map = np.asarray(mode_amplitude_nz(z_g, n_m, m_arr, jnp.asarray(u_map)), dtype=np.float64)
    zm_val = float(np.trapezoid(np.asarray(z_g) * nz_map, np.asarray(z_g)))
    dzm_du = np.zeros(k_dim, dtype=np.float64)
    for k in range(k_dim):
        du = np.zeros(k_dim, dtype=np.float64)
        du[k] = eps
        nz_p = np.asarray(mode_amplitude_nz(z_g, n_m, m_arr, jnp.asarray(u_map + du)), dtype=np.float64)
        nz_m = np.asarray(mode_amplitude_nz(z_g, n_m, m_arr, jnp.asarray(u_map - du)), dtype=np.float64)
        dzm_du[k] = (
            float(np.trapezoid(np.asarray(z_g) * nz_p, np.asarray(z_g)))
            - float(np.trapezoid(np.asarray(z_g) * nz_m, np.asarray(z_g)))
        ) / (2.0 * eps)
    zm_std = float(np.sqrt(max(float(dzm_du @ u_cov @ dzm_du), 0.0)))

    return ModeFit(
        u_map=u_map,
        u_cov=u_cov,
        z_mean_post=zm_val,
        z_mean_std=zm_std,
        nz_map=nz_map,
        log_post_map=float(-res.fun),
    )
