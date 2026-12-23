"""Truth-to-measured catalogue matcher producing `MatchedTable`.

`match` pairs true and measured objects one to one with a Hungarian assignment inside each connected
component, minimizing `|Delta m|` within an angular match radius with an explicit `unmatched_cost`, and
labels Friends-of-Friends (FoF) blend groups.

It performs a DC2-style outer join retaining every row of `TruthCatalog` (detected, undetected, and
un-injected/skipped) and attaches Balrog two-radius baseline-real-neighbor flags (`has_real_within_1p5`,
`match_flag_1p5` with automatic NaN-aperture flagging) when `baseline_real_cat` is supplied.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum, IntFlag

import numpy as np
import pyarrow as pa
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from narcissus.contracts import (
    InjectionFlag,
    MatchedTable,
    MeasuredCatalog,
    TruthCatalog,
)


class BlendFlag(IntFlag):
    """FoF blend-group `uint8` bitmask produced by `measure.match`."""

    ISOLATED = 0
    BLENDED_INPUT = 1 << 0
    BLENDED_DETECTION = 1 << 1
    SHREDDED = 1 << 2
    MERGED = 1 << 3


class BaselineMatchFlag(IntEnum):
    """Balrog 1.5\" real-neighbor antecedent flag stored as `uint8`."""

    NO_REAL_NEIGHBOR = 0
    INJECTED_DOMINATES = 1
    REAL_DOMINATES = 2
    REAL_NAN_APERTURE = 3

_SKIP_INJECTION_MASK = int(
    InjectionFlag.FFT_SIZE_ERROR
    | InjectionFlag.WCS_FOLD_ERROR
    | InjectionFlag.OUT_OF_BOUNDS
    | InjectionFlag.EDGE_BUFFER
    | InjectionFlag.RENDER_ERROR
)
_BIG_COST = 1e6
_SEP_TIEBREAK = 1e-5


def _radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Project ICRS `(ra, dec)` degrees (`float64`) onto 3D unit-sphere vectors."""
    ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
    cos_dec = np.cos(dec)
    return np.column_stack((cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)))


def _arcsec_to_chord(arcsec: float) -> float:
    """Convert angular separation in arcsec to exact 3D unit-sphere chord length."""
    rad = np.deg2rad(float(arcsec) / 3600.0)
    return float(2.0 * np.sin(0.5 * rad))


def _chord_to_arcsec(chord: np.ndarray | float) -> np.ndarray | np.floating:
    """Convert 3D unit-sphere chord length to exact angular separation in arcsec."""
    half = np.clip(0.5 * np.asarray(chord, dtype=np.float64), 0.0, 1.0)
    return np.rad2deg(2.0 * np.arcsin(half)) * 3600.0


def _flux_to_ab_mag(flux_nmgy: np.ndarray) -> np.ndarray:
    """Convert linear AB flux in nanomaggies to AB magnitude (`NaN` where flux <= 0)."""
    f = np.asarray(flux_nmgy, dtype=np.float64)
    out = np.full(f.shape, np.nan, dtype=np.float64)
    pos = np.isfinite(f) & (f > 0.0)
    out[pos] = 22.5 - 2.5 * np.log10(f[pos])
    return out


def _select_band(truth: TruthCatalog, measured: MeasuredCatalog, band: str | None) -> str:
    """Resolve the primary matching bandpass from explicit argument or catalogue metadata."""
    if band is not None:
        return band
    for det_band in measured.metadata.detection_bands:
        if det_band in truth.metadata.bands and det_band in measured.metadata.bands:
            return det_band
    shared = [b for b in truth.metadata.bands if b in measured.metadata.bands]
    if shared:
        return shared[0]
    if truth.metadata.bands:
        return truth.metadata.bands[0]
    if measured.metadata.bands:
        return measured.metadata.bands[0]
    raise ValueError("Cannot infer matching band: both truth and measured have empty bands.")


def _extract_truth_flux(truth: TruthCatalog, band: str) -> np.ndarray:
    """Return magnified truth AB flux in nanomaggies (`flux_<band> * mu`)."""
    col = f"flux_{band}"
    if col not in truth.column_names:
        return np.full(len(truth), np.nan, dtype=np.float64)
    return truth[col].astype(np.float64) * truth.magnification().astype(np.float64)


def _extract_measured_flux(measured: MeasuredCatalog, band: str) -> np.ndarray:
    """Return measured AB flux in nanomaggies for `band`."""
    col = f"flux_{band}"
    if col not in measured.column_names:
        return np.full(len(measured), np.nan, dtype=np.float64)
    return measured[col].astype(np.float64)


def _extract_aperture_flux(cat: MeasuredCatalog, band: str) -> np.ndarray:
    """Return aperture flux in nanomaggies for Balrog real-neighbor checks.

    Prefers `flux_aper_<band>`, then `flux_aper`, then `flux_<band>`. Any row with
    non-finite or non-positive aperture flux uncertainty is set to `NaN` so failed
    apertures trigger `BaselineMatchFlag.REAL_NAN_APERTURE`.
    """
    n = len(cat)
    for flux_col, err_col in (
        (f"flux_aper_{band}", f"flux_err_aper_{band}"),
        ("flux_aper", "flux_err_aper"),
        (f"flux_{band}", f"flux_err_{band}"),
    ):
        if flux_col in cat.column_names:
            flux = cat[flux_col].astype(np.float64)
            if err_col in cat.column_names:
                err = cat[err_col].astype(np.float64)
                bad = (~np.isfinite(flux)) | (~np.isfinite(err)) | (err <= 0.0)
                flux = np.where(bad, np.nan, flux)
            return flux
    return np.full(n, np.nan, dtype=np.float64)


def _compute_blend_flags(n_input: np.ndarray, n_detec: np.ndarray) -> np.ndarray:
    """Encode `BlendFlag` bitmask from per-group input and detection counts."""
    flags = np.full(len(n_input), int(BlendFlag.ISOLATED), dtype=np.uint8)
    flags = np.where(n_input > 1, flags | int(BlendFlag.BLENDED_INPUT), flags)
    flags = np.where(n_detec > 1, flags | int(BlendFlag.BLENDED_DETECTION), flags)
    flags = np.where(n_detec > n_input, flags | int(BlendFlag.SHREDDED), flags)
    flags = np.where(
        (n_input > n_detec) & (n_detec >= 1), flags | int(BlendFlag.MERGED), flags
    )
    return flags.astype(np.uint8)


def _compute_fof_groups(
    truth_xyz_el: np.ndarray,
    meas_xyz: np.ndarray,
    fof_radius_arcsec: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute FoF connected components jointly over eligible truth and measured positions."""
    n_el = len(truth_xyz_el)
    n_m = len(meas_xyz)
    if n_el == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.uint8),
        )

    n_tot = n_el + n_m
    joint_xyz = np.vstack((truth_xyz_el, meas_xyz)) if n_m > 0 else truth_xyz_el
    tree = cKDTree(joint_xyz)
    pairs = tree.query_pairs(r=_arcsec_to_chord(fof_radius_arcsec), output_type="ndarray")
    if len(pairs) > 0:
        rows = np.concatenate((pairs[:, 0], pairs[:, 1]))
        cols = np.concatenate((pairs[:, 1], pairs[:, 0]))
        adj = csr_matrix(
            (np.ones(len(rows), dtype=np.int8), (rows, cols)),
            shape=(n_tot, n_tot),
        )
        n_comp, labels = connected_components(adj, directed=False)
    else:
        n_comp = n_tot
        labels = np.arange(n_tot, dtype=np.int64)

    truth_labels = labels[:n_el]
    meas_labels = labels[n_el:]

    in_counts = np.bincount(truth_labels, minlength=n_comp).astype(np.int32)
    det_counts = (
        np.bincount(meas_labels, minlength=n_comp).astype(np.int32)
        if n_m > 0
        else np.zeros(n_comp, dtype=np.int32)
    )

    n_in = in_counts[truth_labels]
    n_det = det_counts[truth_labels]

    # Assign consecutive group_id >= 0 only to multi-member components; -1 for isolated.
    is_group = (in_counts > 1) | (det_counts > 1)
    comp_to_gid = np.full(n_comp, -1, dtype=np.int64)
    comp_to_gid[is_group] = np.arange(int(np.sum(is_group)), dtype=np.int64)
    group_id = comp_to_gid[truth_labels]
    blend_flag = _compute_blend_flags(n_in, n_det)
    return group_id, n_in, n_det, blend_flag


def _assignment_match(
    truth_xyz_el: np.ndarray,
    meas_xyz: np.ndarray,
    truth_mag_el: np.ndarray,
    meas_mag: np.ndarray,
    truth_flux_el: np.ndarray,
    *,
    match_radius_arcsec: float,
    unmatched_cost: float,
    dmag_limit: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve connected-component Hungarian 1-to-1 assignment minimizing `|Delta m|`."""
    n_el = len(truth_xyz_el)
    n_m = len(meas_xyz)
    matched_m_idx = np.full(n_el, -1, dtype=np.int64)
    match_sep = np.full(n_el, np.nan, dtype=np.float32)
    is_good = np.zeros(n_el, dtype=np.bool_)
    is_nn = np.zeros(n_el, dtype=np.bool_)

    if n_el == 0 or n_m == 0:
        return matched_m_idx, match_sep, is_good, is_nn

    chord_max = _arcsec_to_chord(match_radius_arcsec)
    tree_t = cKDTree(truth_xyz_el)
    tree_m = cKDTree(meas_xyz)
    sdm = tree_t.sparse_distance_matrix(tree_m, max_distance=chord_max, output_type="coo_matrix")
    if sdm.nnz == 0:
        return matched_m_idx, match_sep, is_good, is_nn

    t_rows = sdm.row.astype(np.int64)
    m_cols = sdm.col.astype(np.int64)
    seps = _chord_to_arcsec(sdm.data)

    # Filter exact spherical separation <= match_radius_arcsec.
    within = seps <= float(match_radius_arcsec)
    t_rows = t_rows[within]
    m_cols = m_cols[within]
    seps = seps[within]
    if len(t_rows) == 0:
        return matched_m_idx, match_sep, is_good, is_nn

    # Track minimum angular separation from each eligible truth row to any detection.
    min_sep_per_t = np.full(n_el, np.inf, dtype=np.float64)
    np.minimum.at(min_sep_per_t, t_rows, seps)

    # Compute pair cost: |Delta m| with tiny separation tie-break.
    # Zero-flux truth objects cannot match positive detections (cost > 2 * unmatched_cost).
    mt = truth_mag_el[t_rows]
    mm = meas_mag[m_cols]
    ft = truth_flux_el[t_rows]
    both_finite = np.isfinite(mt) & np.isfinite(mm)
    abs_dmag = np.where(both_finite, np.abs(mt - mm), np.nan)

    max_allowed_cost = 2.0 * float(unmatched_cost)
    pair_cost = np.where(
        both_finite,
        abs_dmag + _SEP_TIEBREAK * (seps / max(float(match_radius_arcsec), 1e-12)),
        np.where(
            np.isfinite(ft) & (ft <= 0.0),
            _BIG_COST,
            float(unmatched_cost)
            + _SEP_TIEBREAK * (seps / max(float(match_radius_arcsec), 1e-12)),
        ),
    )

    # Connected components of the bipartite candidate graph (size n_el + n_m).
    bipartite = coo_matrix(
        (
            np.ones(2 * len(t_rows), dtype=np.int8),
            (
                np.concatenate((t_rows, n_el + m_cols)),
                np.concatenate((n_el + m_cols, t_rows)),
            ),
        ),
        shape=(n_el + n_m, n_el + n_m),
    ).tocsr()
    n_comp, comp_labels = connected_components(bipartite, directed=False)

    # Group candidate edges by connected component.
    edge_comp = comp_labels[t_rows]
    order = np.argsort(edge_comp, kind="mergesort")
    edge_comp_s = edge_comp[order]
    t_s = t_rows[order]
    m_s = m_cols[order]
    sep_s = seps[order]
    cost_s = pair_cost[order]
    dmag_s = abs_dmag[order]

    split_idx = np.flatnonzero(np.diff(edge_comp_s)) + 1
    starts = np.concatenate(([0], split_idx))
    stops = np.concatenate((split_idx, [len(edge_comp_s)]))

    for s, e in zip(starts, stops):
        ct = t_s[s:e]
        cm = m_s[s:e]
        cs = sep_s[s:e]
        cc = cost_s[s:e]
        cd = dmag_s[s:e]

        if e - s == 1:
            if cc[0] < max_allowed_cost:
                ti = int(ct[0])
                mi = int(cm[0])
                matched_m_idx[ti] = mi
                match_sep[ti] = np.float32(cs[0])
                is_nn[ti] = cs[0] <= min_sep_per_t[ti] + 1e-9
                is_good[ti] = (
                    (cs[0] < float(match_radius_arcsec))
                    and np.isfinite(cd[0])
                    and (cd[0] < float(dmag_limit))
                )
            continue

        uniq_t, inv_t = np.unique(ct, return_inverse=True)
        uniq_m, inv_m = np.unique(cm, return_inverse=True)
        nt = len(uniq_t)
        nm = len(uniq_m)
        dim = nt + nm

        # Augmented Hungarian matrix allowing any truth or detection to stay unmatched at `unmatched_cost`.
        mat = np.full((dim, dim), _BIG_COST, dtype=np.float64)
        mat[inv_t, inv_m] = cc
        mat[np.arange(nt), nm + np.arange(nt)] = float(unmatched_cost)
        mat[nt + np.arange(nm), np.arange(nm)] = float(unmatched_cost)
        mat[nt:, nm:] = 0.0

        sep_mat = np.full((nt, nm), np.nan, dtype=np.float64)
        dmag_mat = np.full((nt, nm), np.nan, dtype=np.float64)
        sep_mat[inv_t, inv_m] = cs
        dmag_mat[inv_t, inv_m] = cd

        row_ind, col_ind = linear_sum_assignment(mat)
        for r_i, c_j in zip(row_ind, col_ind):
            if r_i < nt and c_j < nm and mat[r_i, c_j] < max_allowed_cost:
                ti = int(uniq_t[r_i])
                mi = int(uniq_m[c_j])
                sep_ij = float(sep_mat[r_i, c_j])
                dmag_ij = float(dmag_mat[r_i, c_j])
                matched_m_idx[ti] = mi
                match_sep[ti] = np.float32(sep_ij)
                is_nn[ti] = sep_ij <= min_sep_per_t[ti] + 1e-9
                is_good[ti] = (
                    (sep_ij < float(match_radius_arcsec))
                    and np.isfinite(dmag_ij)
                    and (dmag_ij < float(dmag_limit))
                )

    return matched_m_idx, match_sep, is_good, is_nn


def _compute_baseline_real_flags(
    truth_xyz: np.ndarray,
    truth_eff_flux: np.ndarray,
    baseline_real_cat: MeasuredCatalog,
    *,
    band: str,
    radius_arcsec: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Balrog 1.5\" real-neighbor and NaN-safe aperture-flux antecedent flags."""
    n_t = len(truth_xyz)
    has_real = np.zeros(n_t, dtype=np.bool_)
    match_flag = np.full(n_t, int(BaselineMatchFlag.NO_REAL_NEIGHBOR), dtype=np.uint8)
    if n_t == 0 or len(baseline_real_cat) == 0:
        return has_real, match_flag

    real_xyz = _radec_to_xyz(baseline_real_cat["ra"], baseline_real_cat["dec"])
    real_aper_flux = _extract_aperture_flux(baseline_real_cat, band)
    real_total_flux = _extract_measured_flux(baseline_real_cat, band)
    # Compare total truth flux against total real flux (FLUX_AUTO), falling back to
    # aperture flux only when total flux is absent, while keeping aperture-flux
    # validity as the trigger for REAL_NAN_APERTURE.
    real_comp_flux = np.where(np.isfinite(real_total_flux), real_total_flux, real_aper_flux)
    real_tree = cKDTree(real_xyz)
    chord_r = _arcsec_to_chord(radius_arcsec)

    neighbors = real_tree.query_ball_point(truth_xyz, r=chord_r)
    for i, nbrs in enumerate(neighbors):
        if not nbrs:
            continue
        has_real[i] = True
        r_aper = real_aper_flux[nbrs]
        r_tot = real_comp_flux[nbrs]
        # Any NaN/non-finite aperture flux on a real neighbor within r2 is flagged automatically.
        if not np.all(np.isfinite(r_aper)):
            match_flag[i] = int(BaselineMatchFlag.REAL_NAN_APERTURE)
        elif np.isfinite(truth_eff_flux[i]) and truth_eff_flux[i] > float(np.max(r_tot)):
            match_flag[i] = int(BaselineMatchFlag.INJECTED_DOMINATES)
        else:
            match_flag[i] = int(BaselineMatchFlag.REAL_DOMINATES)
    return has_real, match_flag


# @sc [decision:images_and_psf.measurement_matching_and_response]
def match(
    truth: TruthCatalog,
    measured: MeasuredCatalog,
    *,
    baseline_real_cat: MeasuredCatalog | None = None,
    match_radius_arcsec: float = 0.5,
    unmatched_cost: float = 1.0,
    dmag_limit: float = 1.0,
    fof_radius_arcsec: float | None = None,
    real_neighbor_radius_arcsec: float = 1.5,
    band: str | None = None,
    injected: np.ndarray | None = None,
    injection_flag: np.ndarray | None = None,
    include_truth_columns: Sequence[str] = (),
    include_measured_columns: Sequence[str] = (),
) -> MatchedTable:
    """Match `TruthCatalog` to `MeasuredCatalog` and return an outer-joined `MatchedTable`.

    Parameters
    ----------
    truth : TruthCatalog
        Injected/simulated truth catalogue; every row is preserved in output order.
    measured : MeasuredCatalog
        Remeasured catalogue returned by a `measure.*` adapter.
    baseline_real_cat : MeasuredCatalog, optional
        Un-injected baseline real-sky catalogue for Balrog two-radius real-neighbor
        flags (`has_real_within_1p5`, `match_flag_1p5` with NaN-aperture safety).
    match_radius_arcsec : float
        Angular match radius in arcseconds (default `0.5"`, Balrog Stage 1).
    unmatched_cost : float
        Hungarian unmatched penalty in magnitudes (default `1.0` mag, so pairs with
        `|Delta m| >= 2.0` remain unmatched).
    dmag_limit : float
        Maximum `|Delta m|` for `is_good_match` (default `1.0` mag, DC2 convention).
    fof_radius_arcsec : float, optional
        Friends-of-Friends linking length in arcsec (defaults to `match_radius_arcsec`).
    real_neighbor_radius_arcsec : float
        Balrog Stage 2 real-neighbor radius in arcsec (default `1.5"`).
    band : str, optional
        Bandpass name used for magnitude comparison and aperture-flux antecedent test.
    injected : ndarray of bool, optional
        Per-truth-row flag indicating whether the object was injected into pixels.
        Defaults to `(injection_flag & skip_mask) == 0`.
    injection_flag : ndarray of uint32, optional
        Per-truth-row `InjectionFlag` bitmask recording non-crashing skips.
    include_truth_columns : Sequence[str], optional
        Extra columns from `truth` to join onto `MatchedTable`.
    include_measured_columns : Sequence[str], optional
        Extra columns from `measured` to join onto `MatchedTable` (prefixed `meas_`
        only when colliding with an existing column name).
    """
    if match_radius_arcsec <= 0.0:
        raise ValueError(f"match_radius_arcsec must be > 0, got {match_radius_arcsec!r}")
    if unmatched_cost <= 0.0:
        raise ValueError(f"unmatched_cost must be > 0, got {unmatched_cost!r}")

    n_truth = len(truth)
    n_meas = len(measured)
    match_band = _select_band(truth, measured, band)

    truth_eff_flux = _extract_truth_flux(truth, match_band)
    truth_mag = _flux_to_ab_mag(truth_eff_flux)
    meas_flux = _extract_measured_flux(measured, match_band)
    meas_mag = _flux_to_ab_mag(meas_flux)

    if injection_flag is None:
        inj_flag = np.zeros(n_truth, dtype=np.uint32)
        zero_f = np.isfinite(truth_eff_flux) & (truth_eff_flux <= 0.0)
        inj_flag[zero_f] |= np.uint32(InjectionFlag.ZERO_FLUX)
    else:
        inj_flag = np.asarray(injection_flag, dtype=np.uint32)
        if inj_flag.shape != (n_truth,):
            raise ValueError(f"injection_flag shape {inj_flag.shape} != ({n_truth},)")

    if injected is None:
        inj_mask = (inj_flag & np.uint32(_SKIP_INJECTION_MASK)) == 0
    else:
        inj_mask = np.asarray(injected, dtype=np.bool_)
        if inj_mask.shape != (n_truth,):
            raise ValueError(f"injected shape {inj_mask.shape} != ({n_truth},)")

    truth_xyz = _radec_to_xyz(truth["ra"], truth["dec"]) if n_truth > 0 else np.empty((0, 3))
    meas_xyz = (
        _radec_to_xyz(measured["ra"], measured["dec"]) if n_meas > 0 else np.empty((0, 3))
    )

    eligible_idx = np.flatnonzero(inj_mask)
    truth_xyz_el = truth_xyz[eligible_idx]
    truth_mag_el = truth_mag[eligible_idx]
    truth_flux_el = truth_eff_flux[eligible_idx]

    # Allocate outer-joined arrays retaining every truth row.
    matched_m_idx = np.full(n_truth, -1, dtype=np.int64)
    meas_id_out = np.full(n_truth, -1, dtype=np.int64)
    detected_out = np.zeros(n_truth, dtype=np.bool_)
    match_sep_out = np.full(n_truth, np.nan, dtype=np.float32)
    is_good_out = np.zeros(n_truth, dtype=np.bool_)
    is_nn_out = np.zeros(n_truth, dtype=np.bool_)
    group_id_out = np.full(n_truth, -1, dtype=np.int64)
    n_in_out = np.ones(n_truth, dtype=np.int32)
    n_det_out = np.zeros(n_truth, dtype=np.int32)
    blend_flag_out = np.full(n_truth, int(BlendFlag.ISOLATED), dtype=np.uint8)

    m_idx_el, sep_el, good_el, nn_el = _assignment_match(
        truth_xyz_el,
        meas_xyz,
        truth_mag_el,
        meas_mag,
        truth_flux_el,
        match_radius_arcsec=match_radius_arcsec,
        unmatched_cost=unmatched_cost,
        dmag_limit=dmag_limit,
    )
    fof_r = match_radius_arcsec if fof_radius_arcsec is None else float(fof_radius_arcsec)
    gid_el, nin_el, ndet_el, bf_el = _compute_fof_groups(truth_xyz_el, meas_xyz, fof_r)

    # Scatter eligible-subset results back into full outer-joined truth order.
    if len(eligible_idx) > 0:
        matched_m_idx[eligible_idx] = m_idx_el
        det_el = m_idx_el >= 0
        detected_out[eligible_idx] = det_el
        if np.any(det_el):
            meas_ids = measured["meas_id"]
            meas_id_out[eligible_idx[det_el]] = meas_ids[m_idx_el[det_el]]
        match_sep_out[eligible_idx] = sep_el
        is_good_out[eligible_idx] = good_el
        is_nn_out[eligible_idx] = nn_el
        group_id_out[eligible_idx] = gid_el
        n_in_out[eligible_idx] = nin_el
        n_det_out[eligible_idx] = ndet_el
        blend_flag_out[eligible_idx] = bf_el

    base_arrays: dict[str, pa.Array] = {
        "object_id": pa.array(truth["object_id"], type=pa.int64()),
        "meas_id": pa.array(meas_id_out, type=pa.int64()),
        "detected": pa.array(detected_out, type=pa.bool_()),
        "injected": pa.array(inj_mask, type=pa.bool_()),
        "injection_flag": pa.array(inj_flag, type=pa.uint32()),
        "match_sep": pa.array(match_sep_out, type=pa.float32()),
        "is_good_match": pa.array(is_good_out, type=pa.bool_()),
        "is_nearest_neighbor": pa.array(is_nn_out, type=pa.bool_()),
        "is_unique_truth_entry": pa.array(np.ones(n_truth, dtype=np.bool_)),
        "group_id": pa.array(group_id_out, type=pa.int64()),
        "n_input_group": pa.array(n_in_out, type=pa.int32()),
        "n_detec_group": pa.array(n_det_out, type=pa.int32()),
        "blend_flag": pa.array(blend_flag_out, type=pa.uint8()),
    }

    if baseline_real_cat is not None:
        has_real, match_flag_1p5 = _compute_baseline_real_flags(
            truth_xyz,
            truth_eff_flux,
            baseline_real_cat,
            band=match_band,
            radius_arcsec=real_neighbor_radius_arcsec,
        )
        base_arrays["has_real_within_1p5"] = pa.array(has_real, type=pa.bool_())
        base_arrays["match_flag_1p5"] = pa.array(match_flag_1p5, type=pa.uint8())

    # Optional joined truth and measured columns.
    extra_arrow_cols: dict[str, pa.Array] = {}
    used_names = set(base_arrays)
    for col in include_truth_columns:
        out_name = f"truth_{col}" if col in used_names else col
        extra_arrow_cols[out_name] = pa.array(truth[col])
        used_names.add(out_name)

    for col in include_measured_columns:
        out_name = f"meas_{col}" if col in used_names else col
        src = measured[col]
        if np.issubdtype(src.dtype, np.floating):
            joined = np.full(n_truth, np.nan, dtype=src.dtype)
        elif np.issubdtype(src.dtype, np.signedinteger):
            joined = np.full(n_truth, -1, dtype=src.dtype)
        elif np.issubdtype(src.dtype, np.unsignedinteger):
            joined = np.zeros(n_truth, dtype=src.dtype)
        elif src.dtype == np.bool_:
            joined = np.zeros(n_truth, dtype=np.bool_)
        else:
            joined = np.full(n_truth, "", dtype=object)
        det = matched_m_idx >= 0
        if np.any(det):
            joined[det] = src[matched_m_idx[det]]
        extra_arrow_cols[out_name] = pa.array(joined)
        used_names.add(out_name)

    fields = [pa.field(name, arr.type, nullable=False) for name, arr in base_arrays.items()] + [
        pa.field(name, arr.type, nullable=True) for name, arr in extra_arrow_cols.items()
    ]
    col_arrays = list(base_arrays.values()) + list(extra_arrow_cols.values())
    table = pa.Table.from_arrays(col_arrays, schema=pa.schema(fields))
    return MatchedTable(table=table, metadata=truth.metadata)
