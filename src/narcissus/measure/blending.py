"""Joint calibration of multiplicative shear bias and effective redshift distribution.

Implements the redshift-sliced blending estimator of MacCrann et al. (2022,
arXiv:2012.08567) and Li et al. (2023, arXiv:2210.07163) on `narcissus`
`MatchedTable` contracts:

- `accumulate_arm`: per-(bin, tile) sufficient statistics from one simulation arm.
- `estimate_response`: integrated shear response `N_gamma(bin, alpha)`, constant-shear
  response `R_bar = 1 + m`, closure check, and joint delete-one-tile jackknife covariance.
- `photometric_nz`: response-weighted baseline `N_gamma^{alpha, mcal}` and `n_mcal(z)`.
- `fit_blending_kernel`: smooth perturbation model `n_gamma(z) = (1 + F(z)) n_mcal(z) + g_0 G(z)`
  yielding exact linear-Gaussian posteriors for `(m, Delta z_bar, n_eff(z), F(z))`.
- `apply_blending_kernel`: apply a blending kernel `(F(z), g_0 G(z))` to any external
  photometric `n(z)` curve or ensemble.
- `calibrate_blending`: one-call joint calibration from paired redshift-sliced arms.
- `tiles_required`: tile-count scaling forecast for target precision on `m` or `Delta z_bar`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize

from narcissus.contracts import MatchedTable

UNIONS_Z_SLICES: tuple[tuple[float, float], ...] = (
    (0.0, 0.38),
    (0.38, 0.55),
    (0.55, 0.75),
    (0.75, 1.05),
    (1.05, 3.0),
)


@dataclass(frozen=True)
class TileShearSums:
    """Additive per-(bin, tile) shear and response sums for one simulation arm."""

    bin_ids: np.ndarray
    tile_ids: np.ndarray
    count: np.ndarray
    weight_sum: np.ndarray
    e_sum: np.ndarray
    r_sum: np.ndarray
    r_sel_sum: np.ndarray | None = None


@dataclass(frozen=True)
class ResponseEstimate:
    """Integrated redshift-slice response `N_gamma`, `R_bar = 1 + m`, closure, and covariance."""

    bin_ids: np.ndarray
    z_slices: tuple[tuple[float, float], ...]
    components: tuple[int, ...]
    N_gamma: np.ndarray
    N_gamma_comp: np.ndarray
    N_gamma_sum: np.ndarray
    R_bar: np.ndarray | None
    R_bar_comp: np.ndarray | None
    m: np.ndarray
    closure: np.ndarray | None
    tile_ids: np.ndarray | None = None
    cov: np.ndarray | None = None
    full_cov: np.ndarray | None = None
    N_gamma_err: np.ndarray | None = None
    N_gamma_comp_err: np.ndarray | None = None
    N_gamma_sum_err: np.ndarray | None = None
    R_bar_err: np.ndarray | None = None
    R_bar_comp_err: np.ndarray | None = None
    closure_err: np.ndarray | None = None
    deleted_vectors: np.ndarray | None = None


@dataclass(frozen=True)
class BlendingModelFit:
    """MacCrann et al. (2022) smooth blending-kernel fit for one tomographic bin."""

    z_grid: np.ndarray
    nz_phot: np.ndarray
    nz_gamma: np.ndarray
    nz_eff: np.ndarray
    kernel: np.ndarray
    additive: np.ndarray
    phi_params: tuple[float, float, float]
    theta_map: np.ndarray
    theta_cov: np.ndarray
    pred_map: np.ndarray
    chi2: float
    dof: int
    m: float
    m_err: float
    dz: float
    dz_err: float
    zbar_phot: float
    zbar_eff: float
    mdz_cov: np.ndarray
    m_samples: np.ndarray
    dz_samples: np.ndarray
    nz_eff_samples: np.ndarray
    kernel_samples: np.ndarray
    theta_samples: np.ndarray


@dataclass(frozen=True)
class BlendingCalibration:
    """Full multi-bin joint `(m, n_eff(z))` calibration across paired arms."""

    response: ResponseEstimate
    N_gamma_phot: np.ndarray
    delta_N_gamma: np.ndarray
    slice_kernel: np.ndarray
    fits: tuple[BlendingModelFit, ...]
    m: np.ndarray
    m_err: np.ndarray
    dz: np.ndarray
    dz_err: np.ndarray
    nz_phot: np.ndarray
    nz_eff: np.ndarray
    kernel: np.ndarray


def _as_tile_mapping(
    matched: MatchedTable | Mapping[Any, MatchedTable],
    tile_id: str | Sequence | np.ndarray | None,
) -> tuple[np.ndarray, list[tuple[Any, MatchedTable, np.ndarray | None]]]:
    """Normalize a single `MatchedTable` or `{tile_id: MatchedTable}` into sorted tiles."""
    if isinstance(matched, Mapping):
        tile_ids = np.array(sorted(matched.keys()))
        items = [(tid, matched[tid], None) for tid in tile_ids]
        return tile_ids, items

    if tile_id is None:
        if "tile_id" in matched.column_names:
            tcol = matched["tile_id"]
        else:
            tcol = np.zeros(len(matched), dtype=np.int64)
    elif isinstance(tile_id, str):
        tcol = matched[tile_id]
    else:
        tcol = np.asarray(tile_id)
    tile_ids = np.unique(tcol)
    return tile_ids, [(None, matched, tcol)]


def _resolve_per_tile_array(
    value: str | np.ndarray | Mapping[Any, np.ndarray] | None,
    table: MatchedTable,
    tid: Any,
    default_col: str | None = None,
) -> np.ndarray | None:
    if value is None:
        if default_col is not None and default_col in table.column_names:
            return table[default_col]
        return None
    if isinstance(value, str):
        return table[value]
    if isinstance(value, Mapping):
        return np.asarray(value[tid])
    return np.asarray(value)


def _select_and_extract(
    table: MatchedTable,
    tid: Any,
    *,
    tomo_bin: str | np.ndarray | Mapping[Any, np.ndarray] | None,
    selection: np.ndarray | Mapping[Any, np.ndarray] | None,
    weight: str | np.ndarray | Mapping[Any, np.ndarray] | None,
    use_inj_weight: bool,
    weight_col: str,
    flags_col: str | None,
    r11_col: str | None,
    r22_col: str | None,
    r12_col: str | None = None,
    r21_col: str | None = None,
    extra_cols: Sequence[str] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Apply default detection/flag/finiteness selection and extract weights and responses."""
    n = len(table)
    mask = table["detected"].astype(np.bool_)
    if flags_col is not None and flags_col in table.column_names:
        mask = mask & (table[flags_col] == 0)
    sel = _resolve_per_tile_array(selection, table, tid)
    if sel is not None:
        mask = mask & sel.astype(np.bool_)

    bins = _resolve_per_tile_array(tomo_bin, table, tid, default_col="tomo_bin")
    if bins is None:
        bins = np.zeros(n, dtype=np.int32)
    else:
        bins = bins.astype(np.int64, copy=False)

    w_arr = _resolve_per_tile_array(weight, table, tid, default_col=weight_col)
    w = np.ones(n, dtype=np.float64) if w_arr is None else w_arr.astype(np.float64, copy=False)
    if use_inj_weight and "inj_weight" in table.column_names:
        w = w * table["inj_weight"].astype(np.float64)

    has_r = (
        r11_col is not None
        and r22_col is not None
        and r11_col in table.column_names
        and r22_col in table.column_names
    )
    if has_r:
        r11 = table[r11_col].astype(np.float64)
        r22 = table[r22_col].astype(np.float64)
        r12 = (
            table[r12_col].astype(np.float64)
            if r12_col is not None and r12_col in table.column_names
            else np.zeros(n, dtype=np.float64)
        )
        r21 = (
            table[r21_col].astype(np.float64)
            if r21_col is not None and r21_col in table.column_names
            else np.zeros(n, dtype=np.float64)
        )
        r_mat = np.empty((n, 2, 2), dtype=np.float64)
        r_mat[:, 0, 0] = r11
        r_mat[:, 0, 1] = r12
        r_mat[:, 1, 0] = r21
        r_mat[:, 1, 1] = r22
        mask = mask & np.isfinite(r11) & np.isfinite(r22) & np.isfinite(r12) & np.isfinite(r21)
    else:
        r_mat = np.broadcast_to(np.eye(2, dtype=np.float64), (n, 2, 2)).copy()

    mask = mask & np.isfinite(w) & (w > 0.0)
    extras: dict[str, np.ndarray] = {}
    for col in extra_cols:
        arr = table[col].astype(np.float64)
        mask = mask & np.isfinite(arr)
        extras[col] = arr
    return mask, bins, w, r_mat, extras


def accumulate_arm(
    matched: MatchedTable | Mapping[Any, MatchedTable],
    *,
    tile_id: str | Sequence | np.ndarray | None = None,
    tomo_bin: str | np.ndarray | Mapping[Any, np.ndarray] | None = None,
    bin_ids: Sequence[int] | np.ndarray | None = None,
    selection: np.ndarray | Mapping[Any, np.ndarray] | None = None,
    weight: str | np.ndarray | Mapping[Any, np.ndarray] | None = None,
    use_inj_weight: bool = False,
    e1_col: str = "e1",
    e2_col: str = "e2",
    r11_col: str | None = "r11",
    r22_col: str | None = "r22",
    r12_col: str | None = "r12",
    r21_col: str | None = "r21",
    weight_col: str = "weight",
    flags_col: str | None = "flags",
    r_sel: np.ndarray | None = None,
) -> TileShearSums:
    """Accumulate additive per-(bin, tile) shear and response sums for one simulation arm.

    Accepts either a single `MatchedTable` (with a `tile_id` column or array) or a mapping
    `{tile_id: MatchedTable}`. Rows with `tomo_bin < 0` are ignored when `bin_ids` is omitted.
    """
    tile_ids, items = _as_tile_mapping(matched, tile_id)
    n_tiles = len(tile_ids)

    extracted = []
    seen_bins = set()
    for tid, table, tcol in items:
        mask, bins, w, r_mat, extras = _select_and_extract(
            table,
            tid,
            tomo_bin=tomo_bin,
            selection=selection,
            weight=weight,
            use_inj_weight=use_inj_weight,
            weight_col=weight_col,
            flags_col=flags_col,
            r11_col=r11_col,
            r22_col=r22_col,
            r12_col=r12_col,
            r21_col=r21_col,
            extra_cols=(e1_col, e2_col),
        )
        extracted.append((tid, tcol, mask, bins, w, r_mat, extras[e1_col], extras[e2_col]))
        if bin_ids is None and np.any(mask):
            b_sel = bins[mask]
            seen_bins.update(int(b) for b in np.unique(b_sel[b_sel >= 0]))

    if bin_ids is not None:
        resolved_bins = np.asarray(bin_ids, dtype=np.int64)
    else:
        resolved_bins = np.array(sorted(seen_bins), dtype=np.int64)
    n_bins = len(resolved_bins)
    if n_bins == 0:
        raise ValueError("No tomographic bins found with selected rows.")

    count = np.zeros((n_bins, n_tiles), dtype=np.int64)
    weight_sum = np.zeros((n_bins, n_tiles), dtype=np.float64)
    e_sum = np.zeros((n_bins, n_tiles, 2), dtype=np.float64)
    r_sum = np.zeros((n_bins, n_tiles, 2, 2), dtype=np.float64)

    tile_to_idx = {tid: idx for idx, tid in enumerate(tile_ids)}
    bin_to_idx = {int(b): idx for idx, b in enumerate(resolved_bins)}

    for tid, tcol, mask, bins, w, r_mat, e1, e2 in extracted:
        if not np.any(mask):
            continue
        b_m = bins[mask]
        w_m = w[mask]
        r_m = r_mat[mask]
        e1_m = e1[mask]
        e2_m = e2[mask]

        if tcol is None:
            t_idx = np.full(len(w_m), tile_to_idx[tid], dtype=np.int64)
        else:
            t_idx = np.searchsorted(tile_ids, tcol[mask])

        for b_val, b_i in bin_to_idx.items():
            in_b = b_m == b_val
            if not np.any(in_b):
                continue
            tb = t_idx[in_b]
            wb = w_m[in_b]
            count[b_i] += np.bincount(tb, minlength=n_tiles)
            weight_sum[b_i] += np.bincount(tb, weights=wb, minlength=n_tiles)
            e_sum[b_i, :, 0] += np.bincount(tb, weights=wb * e1_m[in_b], minlength=n_tiles)
            e_sum[b_i, :, 1] += np.bincount(tb, weights=wb * e2_m[in_b], minlength=n_tiles)
            for p in range(2):
                for q in range(2):
                    r_sum[b_i, :, p, q] += np.bincount(
                        tb, weights=wb * r_m[in_b, p, q], minlength=n_tiles
                    )

    r_sel_sum = None
    if r_sel is not None:
        rs = np.asarray(r_sel, dtype=np.float64)
        if rs.shape == (2, 2):
            r_sel_sum = weight_sum[:, :, None, None] * rs[None, None, :, :]
        elif rs.shape == (n_bins, 2, 2):
            r_sel_sum = weight_sum[:, :, None, None] * rs[:, None, :, :]
        elif rs.shape == (n_bins, n_tiles, 2, 2):
            r_sel_sum = weight_sum[:, :, None, None] * rs
        else:
            raise ValueError(
                f"r_sel shape {rs.shape} incompatible with n_bins={n_bins}, n_tiles={n_tiles}."
            )

    return TileShearSums(
        bin_ids=resolved_bins,
        tile_ids=tile_ids,
        count=count,
        weight_sum=weight_sum,
        e_sum=e_sum,
        r_sum=r_sum,
        r_sel_sum=r_sel_sum,
    )


def calibrated_mean_shear(
    sums: TileShearSums,
    *,
    delete_tile: int | None = None,
) -> np.ndarray:
    """Calibrated mean shear `R_total^{-1} <e>` of shape `(B, 2)` across all or retained tiles."""
    e_tot = sums.e_sum.sum(axis=1)
    r_tot = sums.r_sum.sum(axis=1)
    if sums.r_sel_sum is not None:
        r_tot = r_tot + sums.r_sel_sum.sum(axis=1)
    if delete_tile is not None:
        e_tot = e_tot - sums.e_sum[:, delete_tile, :]
        r_tot = r_tot - sums.r_sum[:, delete_tile, :, :]
        if sums.r_sel_sum is not None:
            r_tot = r_tot - sums.r_sel_sum[:, delete_tile, :, :]
    return np.linalg.solve(r_tot, e_tot[..., None])[..., 0]


def _calibrated_mean_shear_deletions(sums: TileShearSums) -> np.ndarray:
    """Vectorized delete-one-tile calibrated mean shear of shape `(T, B, 2)`."""
    e_tot = sums.e_sum.sum(axis=1, keepdims=True) - sums.e_sum  # (B, T, 2)
    r_tot = sums.r_sum.sum(axis=1, keepdims=True) - sums.r_sum  # (B, T, 2, 2)
    if sums.r_sel_sum is not None:
        r_tot = r_tot + (sums.r_sel_sum.sum(axis=1, keepdims=True) - sums.r_sel_sum)
    g = np.linalg.solve(r_tot, e_tot[..., None])[..., 0]  # (B, T, 2)
    return np.swapaxes(g, 0, 1)  # (T, B, 2)


def _jackknife_cov(vectors: np.ndarray) -> np.ndarray:
    """Delete-one jackknife covariance `(T - 1) / T * sum_t (v_t - v_bar)(v_t - v_bar)^T`."""
    n = vectors.shape[0]
    delta = vectors - vectors.mean(axis=0, keepdims=True)
    return ((n - 1.0) / n) * (delta.T @ delta)


def estimate_response(
    slice_pairs: Mapping[int, Sequence[tuple[TileShearSums, TileShearSums]]],
    z_slices: Sequence[tuple[float, float]],
    dg: float,
    *,
    const_pairs: Mapping[int, tuple[TileShearSums, TileShearSums]] | None = None,
    dg_const: float | None = None,
    jackknife: bool = True,
) -> ResponseEstimate:
    """Measure `N_gamma(bin, alpha)`, `R_bar = 1 + m`, closure, and tile-jackknife covariance.

    Parameters
    ----------
    slice_pairs : dict[int, sequence of (TileShearSums, TileShearSums)]
        Maps shear component `c` (`1` for `g1`, `2` for `g2`) to `K` pairs `(hi, lo)`
        with differential shear `dg` inside slice `alpha` and zero outside.
    z_slices : sequence of (z_lo, z_hi)
        Redshift slice edges matching `slice_pairs`.
    dg : float
        Differential shear step applied inside each slice (`2 * g_in` for `±g_in` or
        `minus`-background mode; `g_in` for one-sided `+g_in` vs `noshear`).
    const_pairs : dict[int, (TileShearSums, TileShearSums)], optional
        Maps shear component `c` to constant-shear `(plus, minus)` sums with step
        `dg_const` (defaults to `dg`).
    jackknife : bool
        If true and at least two tiles are present, compute joint delete-one-tile
        jackknife covariances across all bins, slices, and `R_bar`.
    """
    slices = tuple((float(lo), float(hi)) for lo, hi in z_slices)
    components = tuple(sorted(slice_pairs))
    if not components or any(c not in (1, 2) for c in components):
        raise ValueError(f"Shear component keys must be a subset of (1, 2), got {components}.")
    if const_pairs is not None and tuple(sorted(const_pairs)) != components:
        raise ValueError("const_pairs and slice_pairs must have the same shear components.")
    n_slices = len(slices)
    if any(len(slice_pairs[c]) != n_slices for c in components):
        raise ValueError("Every component must provide one pair per redshift slice.")

    dg_s = float(dg)
    dg_c = dg_s if dg_const is None else float(dg_const)

    # Deduplicate arms by object identity so shared reference arms (e.g. minus or noshear) solve once.
    unique_arms: dict[int, TileShearSums] = {}
    for c in components:
        if const_pairs is not None:
            for s in const_pairs[c]:
                unique_arms.setdefault(id(s), s)
        for hi, lo in slice_pairs[c]:
            unique_arms.setdefault(id(hi), hi)
            unique_arms.setdefault(id(lo), lo)

    arm_list = list(unique_arms.values())
    bin_ids = arm_list[0].bin_ids
    tile_ids = arm_list[0].tile_ids
    n_bins = len(bin_ids)
    n_comp = len(components)

    for s in arm_list[1:]:
        if not np.array_equal(s.bin_ids, bin_ids):
            raise ValueError("All arms must share the same tomographic bin_ids.")
        if not np.array_equal(s.tile_ids, tile_ids):
            raise ValueError("All arms must share the same tile_ids.")

    g_full = {aid: calibrated_mean_shear(s) for aid, s in unique_arms.items()}

    n_gamma_comp = np.empty((n_bins, n_comp, n_slices), dtype=np.float64)
    r_bar_comp = np.empty((n_bins, n_comp), dtype=np.float64) if const_pairs is not None else None

    for c_idx, c in enumerate(components):
        j = c - 1
        if const_pairs is not None:
            sp, sm = const_pairs[c]
            r_bar_comp[:, c_idx] = (g_full[id(sp)][:, j] - g_full[id(sm)][:, j]) / dg_c
        for a, (hi, lo) in enumerate(slice_pairs[c]):
            n_gamma_comp[:, c_idx, a] = (g_full[id(hi)][:, j] - g_full[id(lo)][:, j]) / dg_s

    n_gamma = n_gamma_comp.mean(axis=1)  # (B, K)
    n_gamma_sum = n_gamma.sum(axis=1)  # (B,)
    r_bar = r_bar_comp.mean(axis=1) if r_bar_comp is not None else None
    m = (r_bar - 1.0) if r_bar is not None else (n_gamma_sum - 1.0)
    closure = (n_gamma_sum - r_bar) if r_bar is not None else None

    if not jackknife or len(tile_ids) < 2:
        return ResponseEstimate(
            bin_ids=bin_ids,
            z_slices=slices,
            components=components,
            N_gamma=n_gamma,
            N_gamma_comp=n_gamma_comp,
            N_gamma_sum=n_gamma_sum,
            R_bar=r_bar,
            R_bar_comp=r_bar_comp,
            m=m,
            closure=closure,
            tile_ids=tile_ids,
        )

    n_tiles = len(tile_ids)
    g_del = {aid: _calibrated_mean_shear_deletions(s) for aid, s in unique_arms.items()}

    ng_del_comp = np.empty((n_tiles, n_bins, n_comp, n_slices), dtype=np.float64)
    rb_del_comp = (
        np.empty((n_tiles, n_bins, n_comp), dtype=np.float64) if const_pairs is not None else None
    )
    for c_idx, c in enumerate(components):
        j = c - 1
        if const_pairs is not None:
            sp, sm = const_pairs[c]
            rb_del_comp[:, :, c_idx] = (g_del[id(sp)][:, :, j] - g_del[id(sm)][:, :, j]) / dg_c
        for a, (hi, lo) in enumerate(slice_pairs[c]):
            ng_del_comp[:, :, c_idx, a] = (g_del[id(hi)][:, :, j] - g_del[id(lo)][:, :, j]) / dg_s

    ng_del = ng_del_comp.mean(axis=2)  # (T, B, K)
    ng_sum_del = ng_del.sum(axis=2)  # (T, B)
    ng_sum_err = np.sqrt(np.diag(_jackknife_cov(ng_sum_del)))

    ng_comp_err = np.empty((n_bins, n_comp, n_slices), dtype=np.float64)
    for b in range(n_bins):
        for c_idx in range(n_comp):
            ng_comp_err[b, c_idx] = np.sqrt(np.diag(_jackknife_cov(ng_del_comp[:, b, c_idx, :])))

    if rb_del_comp is not None:
        rb_del = rb_del_comp.mean(axis=2)  # (T, B)
        deleted_vectors = np.concatenate((rb_del[:, :, None], ng_del), axis=2)  # (T, B, K+1)
        closure_del = ng_sum_del - rb_del
        closure_err = np.sqrt(np.diag(_jackknife_cov(closure_del)))
        rb_comp_err = np.empty((n_bins, n_comp), dtype=np.float64)
        for b in range(n_bins):
            rb_comp_err[b] = np.sqrt(np.diag(_jackknife_cov(rb_del_comp[:, b, :])))
    else:
        deleted_vectors = ng_del  # (T, B, K)
        closure_err = None
        rb_comp_err = None

    d_len = deleted_vectors.shape[2]
    full_cov = _jackknife_cov(deleted_vectors.reshape(n_tiles, n_bins * d_len))
    cov = np.empty((n_bins, d_len, d_len), dtype=np.float64)
    for b in range(n_bins):
        sl = slice(b * d_len, (b + 1) * d_len)
        cov[b] = full_cov[sl, sl]

    diag_err = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    if const_pairs is not None:
        r_bar_err = diag_err[:, 0]
        n_gamma_err = diag_err[:, 1:]
    else:
        r_bar_err = None
        n_gamma_err = diag_err

    return ResponseEstimate(
        bin_ids=bin_ids,
        z_slices=slices,
        components=components,
        N_gamma=n_gamma,
        N_gamma_comp=n_gamma_comp,
        N_gamma_sum=n_gamma_sum,
        R_bar=r_bar,
        R_bar_comp=r_bar_comp,
        m=m,
        closure=closure,
        tile_ids=tile_ids,
        cov=cov,
        full_cov=full_cov,
        N_gamma_err=n_gamma_err,
        N_gamma_comp_err=ng_comp_err,
        N_gamma_sum_err=ng_sum_err,
        R_bar_err=r_bar_err,
        R_bar_comp_err=rb_comp_err,
        closure_err=closure_err,
        deleted_vectors=deleted_vectors,
    )


def photometric_nz(
    matched: MatchedTable | Mapping[Any, MatchedTable],
    z_slices: Sequence[tuple[float, float]],
    z_grid: np.ndarray,
    *,
    tomo_bin: str | np.ndarray | Mapping[Any, np.ndarray] | None = None,
    bin_ids: Sequence[int] | np.ndarray | None = None,
    selection: np.ndarray | Mapping[Any, np.ndarray] | None = None,
    weight: str | np.ndarray | Mapping[Any, np.ndarray] | None = None,
    use_inj_weight: bool = False,
    z_col: str = "z_true",
    weight_col: str = "weight",
    r11_col: str | None = "r11",
    r22_col: str | None = "r22",
    flags_col: str | None = "flags",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute response-weighted `N_gamma^{alpha, mcal}` and normalized `n_mcal(z)` (MacCrann+22 Eq. 17).

    Returns `(N_gamma_phot, nz_phot)` with shapes `(B, K)` and `(B, len(z_grid))`.
    """
    z_grid = np.asarray(z_grid, dtype=np.float64)
    edges = np.empty(len(z_grid) + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (z_grid[:-1] + z_grid[1:])
    edges[0] = max(0.0, z_grid[0] - 0.5 * (z_grid[1] - z_grid[0]))
    edges[-1] = z_grid[-1] + 0.5 * (z_grid[-1] - z_grid[-2])

    _, items = _as_tile_mapping(matched, tile_id=None)

    z_chunks: list[np.ndarray] = []
    b_chunks: list[np.ndarray] = []
    wr_chunks: list[np.ndarray] = []
    for tid, table, _ in items:
        mask, bins, w, r_mat, extras = _select_and_extract(
            table,
            tid,
            tomo_bin=tomo_bin,
            selection=selection,
            weight=weight,
            use_inj_weight=use_inj_weight,
            weight_col=weight_col,
            flags_col=flags_col,
            r11_col=r11_col,
            r22_col=r22_col,
            extra_cols=(z_col,),
        )
        if np.any(mask):
            r_trace = 0.5 * (r_mat[mask, 0, 0] + r_mat[mask, 1, 1])
            z_chunks.append(extras[z_col][mask])
            b_chunks.append(bins[mask])
            wr_chunks.append(w[mask] * r_trace)

    z_all = np.concatenate(z_chunks) if z_chunks else np.empty(0, dtype=np.float64)
    b_all = np.concatenate(b_chunks) if b_chunks else np.empty(0, dtype=np.int64)
    wr_all = np.concatenate(wr_chunks) if wr_chunks else np.empty(0, dtype=np.float64)

    if bin_ids is not None:
        resolved_bins = np.asarray(bin_ids, dtype=np.int64)
    else:
        resolved_bins = np.unique(b_all[b_all >= 0])
    n_bins = len(resolved_bins)
    n_slices = len(z_slices)

    n_gamma_phot = np.zeros((n_bins, n_slices), dtype=np.float64)
    nz_phot = np.zeros((n_bins, len(z_grid)), dtype=np.float64)
    for b_idx, b_val in enumerate(resolved_bins):
        in_b = b_all == b_val
        zb = z_all[in_b]
        wrb = wr_all[in_b]
        total = float(wrb.sum())
        if total <= 0.0:
            raise ValueError(f"Non-positive total response weight in tomographic bin {b_val}.")
        for a, (lo, hi) in enumerate(z_slices):
            n_gamma_phot[b_idx, a] = float(wrb[(zb >= lo) & (zb < hi)].sum()) / total
        hist, _ = np.histogram(zb, bins=edges, weights=wrb)
        norm = float(np.trapezoid(hist, z_grid))
        nz_phot[b_idx] = hist / norm if norm > 0.0 else 0.0
    return n_gamma_phot, nz_phot


# --- Smooth MacCrann et al. (2022) blending-kernel model --------------------


def _fit_smooth_phi(z: np.ndarray, nz: np.ndarray) -> tuple[float, float, float]:
    """Fit `phi(z; a, b, c) ~ z^a exp(-(z/b)^c)` (MacCrann+22 Eq. 22)."""
    z = np.asarray(z, dtype=np.float64)
    nz = np.maximum(np.asarray(nz, dtype=np.float64), 0.0)
    norm = float(np.trapezoid(nz, z))
    if norm <= 0.0:
        raise ValueError("nz_phot has non-positive integral.")
    y = nz / norm
    z_mean = float(np.trapezoid(z * y, z))
    pos = z > 0.0

    def model(params: Sequence[float] | np.ndarray) -> np.ndarray:
        a, log_b, log_c = params
        b, c = np.exp(log_b), np.exp(log_c)
        f = np.zeros_like(z)
        zp = z[pos]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            log_f = a * np.log(zp) - (zp / b) ** c
            log_f -= np.nanmax(log_f)
            f[pos] = np.exp(log_f)
        area = float(np.trapezoid(f, z))
        return f / area if area > 0.0 else f

    def loss(params: Sequence[float] | np.ndarray) -> float:
        a, log_b, log_c = params
        if not (-0.5 < a < 20.0 and -4.0 < log_b < 2.0 and -1.5 < log_c < 2.5):
            return 1e30
        diff = model(params) - y
        return float(np.dot(diff, diff))

    x0 = [2.0, np.log(max(z_mean, 0.15)), np.log(1.5)]
    res = minimize(loss, x0, method="Nelder-Mead", options={"maxiter": 4000})
    a, log_b, log_c = res.x
    return float(a), float(np.exp(log_b)), float(np.exp(log_c))


def _dlog_phi_dz(z: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Analytic `(1 / phi) d(phi)/dz = a / z - (c / b) (z / b)^{c - 1}`."""
    z = np.asarray(z, dtype=np.float64)
    out = np.zeros_like(z)
    pos = z > 1e-4
    zp = z[pos]
    with np.errstate(over="ignore", invalid="ignore"):
        val = a / zp - (c / b) * (zp / b) ** (c - 1.0)
    out[pos] = np.clip(val, -50.0, 50.0)
    return out


def _integrate_slices(
    z: np.ndarray,
    f: np.ndarray,
    z_slices: Sequence[tuple[float, float]],
) -> np.ndarray:
    """Integrate `f(z)` over each slice `[z_lo, z_hi)` using exact piecewise-linear quadrature."""
    out = np.empty(len(z_slices), dtype=np.float64)
    for idx, (lo, hi) in enumerate(z_slices):
        hi_eff = min(float(hi), float(z[-1]))
        lo_eff = max(float(lo), float(z[0]))
        if hi_eff <= lo_eff:
            out[idx] = 0.0
            continue
        inner = z[(z > lo_eff) & (z < hi_eff)]
        zg = np.concatenate(([lo_eff], inner, [hi_eff]))
        fg = np.interp(zg, z, f)
        out[idx] = float(np.trapezoid(fg, zg))
    return out


# @sc [decision:images_and_psf.measurement_matching_and_response]
def fit_blending_kernel(
    z_grid: np.ndarray,
    nz_phot: np.ndarray,
    z_slices: Sequence[tuple[float, float]],
    n_gamma: np.ndarray,
    cov: np.ndarray,
    *,
    r_bar: float | None = None,
    g_template: np.ndarray | None = None,
    n_samples: int = 4000,
    seed: int | np.random.Generator = 42,
) -> BlendingModelFit:
    """Fit MacCrann et al. (2022) `n_gamma(z) = (1 + a_0 + a_1 phi'/phi) n_phot(z) + g_0 G(z)`.

    Because `n_gamma(z)` is linear in `theta = (a_0, a_1[, g_0])`, the posterior under the
    Gaussian likelihood with covariance `cov` is exact multivariate Gaussian. Independent
    posterior draws yield `(m, Delta z_bar, n_eff(z), F(z))` without MCMC burn-in.
    """
    z = np.asarray(z_grid, dtype=np.float64)
    nz = np.asarray(nz_phot, dtype=np.float64)
    nz = nz / float(np.trapezoid(nz, z))
    zbar_phot = float(np.trapezoid(z * nz, z))

    phi_params = _fit_smooth_phi(z, nz)
    dlog_phi = _dlog_phi_dz(z, *phi_params)

    basis_list = [nz, dlog_phi * nz]
    if g_template is not None:
        g_tpl = np.asarray(g_template, dtype=np.float64)
        g_tpl = g_tpl / float(np.trapezoid(g_tpl, z))
        basis_list.append(g_tpl)
    else:
        g_tpl = None
    basis = np.asarray(basis_list, dtype=np.float64)  # (P, M)
    n_par = basis.shape[0]

    slice_base = _integrate_slices(z, nz, z_slices)
    if r_bar is not None:
        obs = np.concatenate(([float(r_bar)], np.asarray(n_gamma, dtype=np.float64)))
        base_vec = np.concatenate(([1.0], slice_base))
        design = np.empty((len(z_slices) + 1, n_par), dtype=np.float64)
        for k in range(n_par):
            design[0, k] = float(np.trapezoid(basis[k], z))
            design[1:, k] = _integrate_slices(z, basis[k], z_slices)
    else:
        obs = np.asarray(n_gamma, dtype=np.float64)
        base_vec = slice_base
        design = np.empty((len(z_slices), n_par), dtype=np.float64)
        for k in range(n_par):
            design[:, k] = _integrate_slices(z, basis[k], z_slices)

    cov_arr = np.asarray(cov, dtype=np.float64)
    inv_cov = np.linalg.pinv(cov_arr, rcond=1e-10)

    residual_0 = obs - base_vec
    fisher = design.T @ inv_cov @ design
    theta_cov = np.linalg.pinv(fisher, rcond=1e-12)
    theta_cov = 0.5 * (theta_cov + theta_cov.T)
    theta_map = theta_cov @ (design.T @ inv_cov @ residual_0)

    pred_map = base_vec + design @ theta_map
    diff_map = obs - pred_map
    chi2 = float(diff_map @ inv_cov @ diff_map)
    dof = max(len(obs) - n_par, 1)

    kernel_map = theta_map[0] + theta_map[1] * dlog_phi
    additive_map = theta_map[2] * g_tpl if g_tpl is not None else np.zeros_like(z)
    nz_gamma_map = (1.0 + kernel_map) * nz + additive_map
    norm_map = float(np.trapezoid(nz_gamma_map, z))
    nz_eff_map = nz_gamma_map / norm_map

    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    theta_samples = rng.multivariate_normal(theta_map, theta_cov, size=n_samples)
    nz_gamma_samples = nz[None, :] + theta_samples @ basis
    norms = np.trapezoid(nz_gamma_samples, z, axis=1)
    m_samples = norms - 1.0
    nz_eff_samples = nz_gamma_samples / norms[:, None]
    zbar_samples = np.trapezoid(nz_eff_samples * z[None, :], z, axis=1)
    dz_samples = zbar_samples - zbar_phot
    kernel_samples = theta_samples[:, 0:1] + theta_samples[:, 1:2] * dlog_phi[None, :]

    m_mean = float(m_samples.mean())
    m_err = float(m_samples.std(ddof=1))
    dz_mean = float(dz_samples.mean())
    dz_err = float(dz_samples.std(ddof=1))
    mdz_cov = np.cov(np.vstack((m_samples, dz_samples)))

    return BlendingModelFit(
        z_grid=z,
        nz_phot=nz,
        nz_gamma=nz_gamma_map,
        nz_eff=nz_eff_map,
        kernel=kernel_map,
        additive=additive_map,
        phi_params=phi_params,
        theta_map=theta_map,
        theta_cov=theta_cov,
        pred_map=pred_map,
        chi2=chi2,
        dof=dof,
        m=m_mean,
        m_err=m_err,
        dz=dz_mean,
        dz_err=dz_err,
        zbar_phot=zbar_phot,
        zbar_eff=float(zbar_samples.mean()),
        mdz_cov=mdz_cov,
        m_samples=m_samples,
        dz_samples=dz_samples,
        nz_eff_samples=nz_eff_samples,
        kernel_samples=kernel_samples,
        theta_samples=theta_samples,
    )


def apply_blending_kernel(
    z_grid: np.ndarray,
    nz_phot: np.ndarray,
    kernel: np.ndarray,
    *,
    additive: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | np.floating, np.ndarray | np.floating]:
    """Apply blending kernel `(F(z), g_0 G(z))` to one or an ensemble of photometric `n(z)`.

    Returns `(nz_eff, m, dz)` where `nz_gamma = (1 + kernel) * nz_phot + additive`,
    `1 + m = integral(nz_gamma)`, `nz_eff = nz_gamma / (1 + m)`, and
    `dz = mean_z(nz_eff) - mean_z(nz_phot)`.
    """
    z = np.asarray(z_grid, dtype=np.float64)
    nz = np.asarray(nz_phot, dtype=np.float64)
    norm_phot = np.trapezoid(nz, z, axis=-1)[..., None]
    nz_norm = nz / norm_phot
    zbar_phot = np.trapezoid(nz_norm * z, z, axis=-1)

    nz_gamma = (1.0 + np.asarray(kernel, dtype=np.float64)) * nz_norm
    if additive is not None:
        nz_gamma = nz_gamma + np.asarray(additive, dtype=np.float64)
    norm_eff = np.trapezoid(nz_gamma, z, axis=-1)
    nz_eff = nz_gamma / norm_eff[..., None]
    m = norm_eff - 1.0
    dz = np.trapezoid(nz_eff * z, z, axis=-1) - zbar_phot
    return nz_eff, m, dz


def slice_mean_redshift_shift(
    z_slices: Sequence[tuple[float, float]],
    n_gamma: np.ndarray,
    n_gamma_phot: np.ndarray,
    *,
    z_slice_means: np.ndarray | None = None,
) -> np.ndarray:
    """Non-parametric slice-level mean-redshift shift `Delta z_bar` per bin."""
    if z_slice_means is None:
        z_bar = np.array([0.5 * (float(lo) + float(hi)) for lo, hi in z_slices], dtype=np.float64)
    else:
        z_bar = np.asarray(z_slice_means, dtype=np.float64)
    ng = np.asarray(n_gamma, dtype=np.float64)
    np_phot = np.asarray(n_gamma_phot, dtype=np.float64)
    z_eff = (ng @ z_bar) / ng.sum(axis=-1)
    z_phot = (np_phot @ z_bar) / np_phot.sum(axis=-1)
    return z_eff - z_phot


def tiles_required(
    sigma_ref: float | np.ndarray,
    n_tiles_ref: int | float,
    target_sigma: float | np.ndarray,
) -> float | np.ndarray:
    """Number of independent tiles needed to reach `target_sigma` from `sigma_ref` at `n_tiles_ref`."""
    n_req = float(n_tiles_ref) * (np.asarray(sigma_ref, dtype=np.float64) / np.asarray(target_sigma, dtype=np.float64)) ** 2
    return float(n_req) if n_req.ndim == 0 else n_req


def calibrate_blending(
    arms: Mapping[str, MatchedTable | Mapping[Any, MatchedTable]],
    z_slices: Sequence[tuple[float, float]],
    z_grid: np.ndarray,
    *,
    g_in: float,
    background: Literal["minus", "zero", "noshear"] = "minus",
    components: Sequence[int] = (1, 2),
    noshear_key: str = "noshear",
    bin_ids: Sequence[int] | np.ndarray | None = None,
    tomo_bin: str | np.ndarray | Mapping[Any, np.ndarray] | None = None,
    tile_id: str | Sequence | np.ndarray | None = None,
    selection: np.ndarray | Mapping[Any, np.ndarray] | None = None,
    use_inj_weight: bool = False,
    g_template: np.ndarray | Sequence[np.ndarray | None] | None = None,
    n_samples: int = 4000,
    seed: int = 42,
    **accumulate_kwargs: Any,
) -> BlendingCalibration:
    """Run joint `(m, n_eff(z))` blending calibration directly from paired `MatchedTable` arms.

    Expects arm keys matching `narcissus.images.sampling.make_zslice_arms`:
    - Constant shear (optional if absent): `"{c}p"`, `"{c}m"` for `c in components`.
    - Slice arms: `"{c}p_z{a}"` (and `"{c}m_z{a}"` in `background="zero"` mode).
    - Reference unsheared arm: `noshear_key` (used for baseline `n_mcal(z)` and `background="noshear"`).
    """
    slices = tuple((float(lo), float(hi)) for lo, hi in z_slices)
    comps = tuple(components)

    # Accumulate each needed arm once.
    needed_keys: set[str] = set()
    has_const = all(f"{c}p" in arms and f"{c}m" in arms for c in comps)
    if has_const:
        for c in comps:
            needed_keys.update((f"{c}p", f"{c}m"))
    for c in comps:
        for a in range(len(slices)):
            needed_keys.add(f"{c}p_z{a}")
            if background == "zero":
                needed_keys.add(f"{c}m_z{a}")
            elif background == "minus":
                needed_keys.add(f"{c}m")
            elif background == "noshear":
                needed_keys.add(noshear_key)
            else:
                raise ValueError(
                    f"Unsupported background={background!r}; expected 'minus', 'zero', or 'noshear'."
                )

    accumulated: dict[str, TileShearSums] = {}
    for key in sorted(needed_keys):
        accumulated[key] = accumulate_arm(
            arms[key],
            tile_id=tile_id,
            tomo_bin=tomo_bin,
            bin_ids=bin_ids,
            selection=selection,
            use_inj_weight=use_inj_weight,
            **accumulate_kwargs,
        )

    const_pairs = {c: (accumulated[f"{c}p"], accumulated[f"{c}m"]) for c in comps} if has_const else None
    slice_pairs: dict[int, list[tuple[TileShearSums, TileShearSums]]] = {}
    for c in comps:
        pairs = []
        for a in range(len(slices)):
            if background == "minus":
                pairs.append((accumulated[f"{c}p_z{a}"], accumulated[f"{c}m"]))
            elif background == "zero":
                pairs.append((accumulated[f"{c}p_z{a}"], accumulated[f"{c}m_z{a}"]))
            else:
                pairs.append((accumulated[f"{c}p_z{a}"], accumulated[noshear_key]))
        slice_pairs[c] = pairs

    dg_slice = float(g_in) if background == "noshear" else 2.0 * float(g_in)
    dg_const = 2.0 * float(g_in)
    resp = estimate_response(
        slice_pairs,
        slices,
        dg_slice,
        const_pairs=const_pairs,
        dg_const=dg_const,
        jackknife=True,
    )

    ref_key = noshear_key if noshear_key in arms else f"{comps[0]}m"
    nz_kwargs = {
        k: accumulate_kwargs[k]
        for k in ("weight", "weight_col", "r11_col", "r22_col", "flags_col")
        if k in accumulate_kwargs
    }
    n_gamma_phot, nz_phot = photometric_nz(
        arms[ref_key],
        slices,
        z_grid,
        tomo_bin=tomo_bin,
        bin_ids=resp.bin_ids,
        selection=selection,
        use_inj_weight=use_inj_weight,
        **nz_kwargs,
    )

    delta_n_gamma = resp.N_gamma - n_gamma_phot
    with np.errstate(divide="ignore", invalid="ignore"):
        slice_kernel = np.where(n_gamma_phot > 0.0, resp.N_gamma / n_gamma_phot - 1.0, np.nan)

    n_bins = len(resp.bin_ids)
    fits: list[BlendingModelFit] = []
    rng = np.random.default_rng(seed)
    for b in range(n_bins):
        g_tpl_b = None
        if g_template is not None:
            if isinstance(g_template, np.ndarray):
                g_tpl_b = g_template[b] if g_template.ndim == 2 else g_template
            else:
                g_tpl_b = g_template[b]
        cov_b = resp.cov[b] if resp.cov is not None else np.eye(len(slices) + (1 if resp.R_bar is not None else 0))
        fit_b = fit_blending_kernel(
            z_grid,
            nz_phot[b],
            slices,
            resp.N_gamma[b],
            cov_b,
            r_bar=float(resp.R_bar[b]) if resp.R_bar is not None else None,
            g_template=g_tpl_b,
            n_samples=n_samples,
            seed=rng,
        )
        fits.append(fit_b)

    return BlendingCalibration(
        response=resp,
        N_gamma_phot=n_gamma_phot,
        delta_N_gamma=delta_n_gamma,
        slice_kernel=slice_kernel,
        fits=tuple(fits),
        m=np.array([f.m for f in fits], dtype=np.float64),
        m_err=np.array([f.m_err for f in fits], dtype=np.float64),
        dz=np.array([f.dz for f in fits], dtype=np.float64),
        dz_err=np.array([f.dz_err for f in fits], dtype=np.float64),
        nz_phot=nz_phot,
        nz_eff=np.stack([f.nz_eff for f in fits], axis=0),
        kernel=np.stack([f.kernel for f in fits], axis=0),
    )
