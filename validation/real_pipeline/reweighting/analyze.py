"""Core reweighting analysis, Route A/B reproduction, simulation closure, and gap decomposition."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..schema import G_IN, H_MCAL
from .stats import (
    DARK_GRIDS_DIR,
    FWHM_SPLIT_EDGES,
    FWHM_SPLIT_LABELS,
    GAIN_NPZ_PATH,
    GRID_EDGES_JSON,
    REAL_OCC_DIR,
    TRACK_M_TRAIN_SIZE_EDGES,
    TRACK_M_TRAIN_SNR_EDGES,
    mean_form_m,
)

DECADE_RESULTS_DIR = Path(
    "/mnt/cail/unions-kit/08-paper-spine-summaries/fir-v210-decade-summaries/results"
)
ESCORE_SUMMARY_PATH = Path(
    "/mnt/cail/unions-kit/04-3x2pt-real-sys/products/dark_rc2_escore_summary.json"
)
TRACK_M_ITEM4_PATH = Path(
    "/mnt/cail/repos/narcissus.worktrees/feat-real-pipeline-transfer/"
    "validation/real_pipeline/transfer/results/item4_real_sky.json"
)
M_PRIOR = 0.009  # UNIONS 3x2pt +/-9 x 10^-3 prior


def _cell_centers_log(
    snr_edges: np.ndarray,
    size_edges: np.ndarray,
    snr_bounds: tuple[float, float] = (10.0, 500.0),
    size_bounds: tuple[float, float] = (0.4, 9.0),
) -> np.ndarray:
    """Representative (log10 S/N, log10 size) centers for each 2D cell, shape (nc, 2)."""
    se = np.concatenate(([snr_bounds[0]], snr_edges, [snr_bounds[1]]))
    ze = np.concatenate(([size_bounds[0]], size_edges, [size_bounds[1]]))
    ls = 0.5 * (np.log10(se[:-1]) + np.log10(se[1:]))
    lz = 0.5 * (np.log10(ze[:-1]) + np.log10(ze[1:]))
    # Normalize each axis to unit span so nearest-neighbor distance is balanced
    ls_n = (ls - ls.min()) / max(ls.max() - ls.min(), 1e-12)
    lz_n = (lz - lz.min()) / max(lz.max() - lz.min(), 1e-12)
    ss, zz = np.meshgrid(ls_n, lz_n, indexing="ij")
    return np.column_stack([ss.ravel(), zz.ravel()])


def compute_omega(
    target: np.ndarray,
    sim_denom: np.ndarray,
    n_sim: np.ndarray,
    *,
    sparse_policy: str = "drop_20",
    cell_coords: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute per-cell reweighting factor omega given target occupancy and sim denominator.

    ``sparse_policy`` options:
      - ``drop_0``:    keep cells with ``n_sim > 0`` and ``sim_denom > 0``
      - ``drop_20``:   keep cells with ``n_sim > 20`` (exact Route A policy)
      - ``drop_100``:  keep cells with ``n_sim > 100``
      - ``cap_10``:    keep ``n_sim > 0``, cap relative ratio (target_frac / sim_frac) at 10
      - ``cap_5``:     keep ``n_sim > 0``, cap relative ratio at 5
      - ``merge_20``:  transfer target mass from ``n_sim <= 20`` to nearest cell with ``n_sim > 20``
      - ``merge_100``: transfer target mass from ``n_sim <= 100`` to nearest cell with ``n_sim > 100``
    """
    tgt = np.maximum(np.asarray(target, dtype=np.float64), 0.0)
    den = np.maximum(np.asarray(sim_denom, dtype=np.float64), 0.0)
    ns = np.maximum(np.asarray(n_sim, dtype=np.float64), 0.0)
    tgt_sum = max(float(tgt.sum()), 1e-30)
    den_sum = max(float(den.sum()), 1e-30)

    diag = {
        "n_cells_total": len(tgt),
        "real_frac_empty": float(tgt[ns <= 0.0].sum() / tgt_sum),
        "real_frac_le_20": float(tgt[ns <= 20.0].sum() / tgt_sum),
        "real_frac_le_50": float(tgt[ns <= 50.0].sum() / tgt_sum),
        "real_frac_le_100": float(tgt[ns <= 100.0].sum() / tgt_sum),
    }

    if sparse_policy == "drop_0":
        ok = (ns > 0.0) & (den > 0.0)
        omega = np.where(ok, tgt / np.where(ok, den, 1.0), 0.0)
    elif sparse_policy == "drop_20":
        ok = (ns > 20.0) & (den > 0.0)
        omega = np.where(ok, tgt / np.where(ok, den, 1.0), 0.0)
    elif sparse_policy == "drop_100":
        ok = (ns > 100.0) & (den > 0.0)
        omega = np.where(ok, tgt / np.where(ok, den, 1.0), 0.0)
    elif sparse_policy in ("cap_5", "cap_10"):
        cap = 5.0 if sparse_policy == "cap_5" else 10.0
        ok = (ns > 0.0) & (den > 0.0)
        rel_ratio = np.where(
            ok, (tgt / tgt_sum) / np.where(ok, den / den_sum, 1.0), 0.0
        )
        omega = np.minimum(rel_ratio, cap) * (tgt_sum / den_sum)
    elif sparse_policy in ("merge_20", "merge_100"):
        thresh = 20.0 if sparse_policy == "merge_20" else 100.0
        ok = (ns > thresh) & (den > 0.0)
        eff_tgt = tgt.copy()
        if np.any(~ok) and np.any(ok):
            if cell_coords is None:
                raise ValueError("cell_coords required for merge_* sparse_policy")
            ok_idx = np.flatnonzero(ok)
            bad_idx = np.flatnonzero(~ok)
            d2 = (
                (cell_coords[bad_idx, None, :] - cell_coords[None, ok_idx, :]) ** 2
            ).sum(axis=-1)
            nearest = ok_idx[np.argmin(d2, axis=1)]
            for b_i, n_i in zip(bad_idx, nearest):
                eff_tgt[n_i] += eff_tgt[b_i]
                eff_tgt[b_i] = 0.0
        omega = np.where(ok, eff_tgt / np.where(ok, den, 1.0), 0.0)
    else:
        raise ValueError(f"Unknown sparse_policy: {sparse_policy!r}")

    # Normalize scale of omega so sum(omega * den) == sum(den) (invariant in mean-form, clean numbers)
    w_tot = float((omega * den).sum())
    if w_tot > 0.0:
        omega = omega * (den_sum / w_tot)

    active = (omega > 0.0) & (den > 0.0)
    rel_up = omega[active]
    diag["n_cells_kept"] = int(active.sum())
    diag["n_cells_dropped"] = int(len(tgt) - active.sum())
    diag["real_frac_dropped"] = float(
        tgt[~active].sum() / tgt_sum if sparse_policy.startswith("drop") else 0.0
    )
    diag["max_rel_upweight"] = float(rel_up.max()) if rel_up.size else 0.0
    diag["p95_rel_upweight"] = float(np.percentile(rel_up, 95)) if rel_up.size else 0.0
    # Kish effective sample size degradation from cell reweighting:
    # ESS_ratio = (sum(omega * w))^2 / (sum(w) * sum(omega^2 * w))
    w_eff_num = float((omega * den).sum()) ** 2
    w_eff_den = float(den.sum() * (omega * omega * den).sum())
    diag["kish_ess_ratio"] = float(w_eff_num / max(w_eff_den, 1e-30))
    return omega, diag


def _m_vec_from_tile_sums(
    W_t: np.ndarray,  # (nt, 4, 5)
    E_t: np.ndarray,  # (nt, 4, 5, 2)
    RG_t: np.ndarray,  # (nt, 4, 2)
) -> tuple[dict[str, float], np.ndarray]:
    """Vectorized exact mean-form m (full + all nt delete-one-tile jackknife folds)."""
    W_tot = W_t.sum(axis=0)
    E_tot = E_t.sum(axis=0)
    RG_tot = RG_t.sum(axis=0)
    full = mean_form_m(W_tot, E_tot, RG_tot)

    W_loo = W_tot[None] - W_t  # (nt, 4, 5)
    E_loo = E_tot[None] - E_t  # (nt, 4, 5, 2)
    RG_loo = RG_tot[None] - RG_t  # (nt, 4, 2)

    m_br = E_loo / W_loo[..., None]  # (nt, 4, 5, 2)
    rsh = RG_loo / W_loo[:, :, 0, None]  # (nt, 4, 2)
    rsel0 = (m_br[:, :, 1, 0] - m_br[:, :, 2, 0]) / (2.0 * H_MCAL)
    rsel1 = (m_br[:, :, 3, 1] - m_br[:, :, 4, 1]) / (2.0 * H_MCAL)
    rtot0 = rsh[:, :, 0] + rsel0
    rtot1 = rsh[:, :, 1] + rsel1
    g1 = m_br[:, :, 0, 0] / rtot0
    g2 = m_br[:, :, 0, 1] / rtot1
    m1 = (g1[:, 0] - g1[:, 1]) / (2.0 * G_IN) - 1.0
    m2 = (g2[:, 2] - g2[:, 3]) / (2.0 * G_IN) - 1.0
    m_jk = 0.5 * (m1 + m2)
    return full, m_jk


def reweight_m_with_jk(
    w_br: np.ndarray,  # (nt, 4, 5, nc)
    e_br: np.ndarray,  # (nt, 4, 5, 2, nc)
    rg: np.ndarray,  # (nt, 4, 2, nc)
    n_ns: np.ndarray,  # (nt, 4, nc)
    target: np.ndarray,  # (nc,)
    *,
    ratio_mode: str = "weight",  # "weight" or "count"
    sparse_policy: str = "drop_20",
    cell_coords: np.ndarray | None = None,
    compute_dynamic_jk: bool = True,
) -> dict[str, Any]:
    """Evaluate reweighted mean-form m with both fixed-omega and dynamic-omega tile jackknife."""
    nt = w_br.shape[0]
    n_sim_t = n_ns.mean(axis=1)  # (nt, nc)
    w_sim_t = w_br[:, :, 0, :].mean(axis=1)  # (nt, nc)
    n_sim = n_sim_t.sum(axis=0)
    w_sim = w_sim_t.sum(axis=0)
    sim_denom = w_sim if ratio_mode == "weight" else n_sim

    omega, diag = compute_omega(
        target,
        sim_denom,
        n_sim,
        sparse_policy=sparse_policy,
        cell_coords=cell_coords,
    )

    # Fixed-omega tile jackknife (exact match to score_dark_rc2_escore.py)
    W_t = np.einsum("tabc,c->tab", w_br, omega)
    E_t = np.einsum("tabjc,c->tabj", e_br, omega)
    RG_t = np.einsum("tajc,c->taj", rg, omega)
    full, m_jk_fixed = _m_vec_from_tile_sums(W_t, E_t, RG_t)
    m_err_fixed = float(
        np.sqrt((nt - 1.0) / nt * np.sum((m_jk_fixed - m_jk_fixed.mean()) ** 2))
    )

    # Dynamic-omega tile jackknife (recomputes omega per leave-one-tile-out fold)
    m_err_dyn = m_err_fixed
    m_jk_dyn = m_jk_fixed
    if compute_dynamic_jk:
        w_tot = w_br.sum(axis=0)  # (4, 5, nc)
        e_tot = e_br.sum(axis=0)  # (4, 5, 2, nc)
        rg_tot = rg.sum(axis=0)  # (4, 2, nc)
        sim_denom_t = w_sim_t if ratio_mode == "weight" else n_sim_t
        omega_loo = np.empty((nt, len(omega)), dtype=np.float64)
        for ti in range(nt):
            omega_loo[ti], _ = compute_omega(
                target,
                sim_denom - sim_denom_t[ti],
                n_sim - n_sim_t[ti],
                sparse_policy=sparse_policy,
                cell_coords=cell_coords,
            )
        W_loo = np.einsum("abc,tc->tab", w_tot, omega_loo) - np.einsum(
            "tabc,tc->tab", w_br, omega_loo
        )
        E_loo = np.einsum("abjc,tc->tabj", e_tot, omega_loo) - np.einsum(
            "tabjc,tc->tabj", e_br, omega_loo
        )
        RG_loo = np.einsum("ajc,tc->taj", rg_tot, omega_loo) - np.einsum(
            "tajc,tc->taj", rg, omega_loo
        )
        m_br = E_loo / W_loo[..., None]
        rsh = RG_loo / W_loo[:, :, 0, None]
        rsel0 = (m_br[:, :, 1, 0] - m_br[:, :, 2, 0]) / (2.0 * H_MCAL)
        rsel1 = (m_br[:, :, 3, 1] - m_br[:, :, 4, 1]) / (2.0 * H_MCAL)
        g1 = m_br[:, :, 0, 0] / (rsh[:, :, 0] + rsel0)
        g2 = m_br[:, :, 0, 1] / (rsh[:, :, 1] + rsel1)
        m_jk_dyn = 0.5 * (
            ((g1[:, 0] - g1[:, 1]) / (2.0 * G_IN) - 1.0)
            + ((g2[:, 2] - g2[:, 3]) / (2.0 * G_IN) - 1.0)
        )
        m_err_dyn = float(
            np.sqrt((nt - 1.0) / nt * np.sum((m_jk_dyn - m_jk_dyn.mean()) ** 2))
        )

    return {
        **full,
        "m_err": m_err_fixed,
        "m_err_dyn": m_err_dyn,
        "m_jk": m_jk_fixed,
        "m_jk_dyn": m_jk_dyn,
        "omega": omega,
        **diag,
    }


def _strip_arrays(d: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in d.items()
        if k not in ("m_jk", "m_jk_dyn", "omega")
    }


def paired_diff_jk(jk_a: np.ndarray, jk_b: np.ndarray, val_a: float, val_b: float) -> dict[str, float]:
    """Paired delete-one-tile jackknife difference val_a - val_b."""
    nt = len(jk_a)
    d_jk = jk_a - jk_b
    err = float(np.sqrt((nt - 1.0) / nt * np.sum((d_jk - d_jk.mean()) ** 2)))
    return {"dm": float(val_a - val_b), "dm_err": err}


def _ipf_2d(
    base_2d: np.ndarray,
    target_row: np.ndarray,
    target_col: np.ndarray,
    n_iter: int = 30,
) -> np.ndarray:
    mat = np.maximum(np.asarray(base_2d, dtype=np.float64), 0.0).copy()
    tr = np.asarray(target_row, dtype=np.float64)
    tc = np.asarray(target_col, dtype=np.float64)
    tr = tr / max(tr.sum(), 1e-30)
    tc = tc / max(tc.sum(), 1e-30)
    mat = mat / max(mat.sum(), 1e-30)
    for _ in range(n_iter):
        rs = mat.sum(axis=1, keepdims=True)
        mat = np.where(rs > 1e-30, mat * (tr[:, None] / np.where(rs > 1e-30, rs, 1.0)), 0.0)
        cs = mat.sum(axis=0, keepdims=True)
        mat = np.where(cs > 1e-30, mat * (tc[None, :] / np.where(cs > 1e-30, cs, 1.0)), 0.0)
    return mat


def _bin_1d_hist(x: np.ndarray, w: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    return np.bincount(idx, weights=w, minlength=len(edges) - 1).astype(np.float64)


def _map_grid_to_cells(
    src_snr_edges: np.ndarray,
    src_size_edges: np.ndarray,
    src_w2d: np.ndarray,
    dst_snr_edges: np.ndarray,
    dst_size_edges: np.ndarray,
) -> np.ndarray:
    s_ctr = np.sqrt(src_snr_edges[:-1] * src_snr_edges[1:])
    z_ctr = np.sqrt(src_size_edges[:-1] * src_size_edges[1:])
    n_s = len(dst_snr_edges) + 1
    n_z = len(dst_size_edges) + 1
    out = np.zeros(n_s * n_z, dtype=np.float64)
    for i, sc in enumerate(s_ctr):
        ci = int(np.searchsorted(dst_snr_edges, sc))
        for j, zc in enumerate(z_ctr):
            cj = int(np.searchsorted(dst_size_edges, zc))
            out[ci * n_z + cj] += float(src_w2d[i, j])
    return out


def build_route_b_targets() -> dict[str, np.ndarray]:
    """Reconstruct Track M's exact IPF 6x5 targets from weight_grid.npz + shear_vs_mcal.json."""
    svm = json.loads((DECADE_RESULTS_DIR / "shear_vs_mcal.json").read_text())
    wg = np.load(DECADE_RESULTS_DIR / "weight_grid.npz")
    wg_sn = wg["snr_edges"].astype(np.float64)
    wg_sz = wg["size_edges"].astype(np.float64)
    wg_w2d = (
        wg["release_line_new_cnt"].astype(np.float64)
        * wg["release_line_new_mean_w"].astype(np.float64)
    )
    out: dict[str, np.ndarray] = {}
    for b in range(1, 5):
        bkey = f"bin{b}"
        snr_s = svm["release_line"]["new"]["snr"][bkey]
        sz_s = svm["release_line"]["new"]["size_ratio"][bkey]
        rm = _bin_1d_hist(
            np.asarray(snr_s["x_mean"], dtype=np.float64),
            np.asarray(snr_s["sum_w"], dtype=np.float64),
            wg_sn,
        )
        cm = _bin_1d_hist(
            np.asarray(sz_s["x_mean"], dtype=np.float64),
            np.asarray(sz_s["sum_w"], dtype=np.float64),
            wg_sz,
        )
        w2d_b = _ipf_2d(wg_w2d, rm, cm)
        out[bkey] = _map_grid_to_cells(
            wg_sn, wg_sz, w2d_b, TRACK_M_TRAIN_SNR_EDGES, TRACK_M_TRAIN_SIZE_EDGES
        )
    return out


def run_simulation_closure_tests(
    meta: dict[str, np.ndarray],
    shared_grids: dict[str, dict[str, np.ndarray]],
    perbin_grids: dict[str, dict[str, np.ndarray]],
    edges_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Desired State #4: Simulation self-tests where exact truth is known on dark-rc2."""
    fwhms = meta["fwhms"]
    det_dens = meta["det_dens"]
    is_train = meta["is_train"]
    sharp = fwhms < 0.75
    broad = fwhms >= 0.75
    low_den = det_dens < np.median(det_dens)
    high_den = det_dens >= np.median(det_dens)
    half_a = is_train  # 200 tiles
    half_b = ~is_train  # 200 disjoint tiles

    out: dict[str, Any] = {}

    def _native_subset(mask: np.ndarray) -> dict[str, dict[str, Any]]:
        res = {}
        for si, sname in enumerate(["all", "bin1", "bin2", "bin3", "bin4"]):
            full, m_jk = _m_vec_from_tile_sums(
                meta["nat_w"][mask, si],
                meta["nat_e"][mask, si],
                meta["nat_rg"][mask, si],
            )
            nt = int(mask.sum())
            err = float(np.sqrt((nt - 1.0) / nt * np.sum((m_jk - m_jk.mean()) ** 2)))
            res[sname] = {**full, "m_err": err, "m_jk": m_jk}
        return res

    nat_broad = _native_subset(broad)
    nat_high_den = _native_subset(high_den)
    nat_half_b = _native_subset(half_b)
    nat_all = _native_subset(np.ones(len(fwhms), dtype=bool))
    nat_v201_half_b = {}
    for si, sname in enumerate(["all", "bin1", "bin2", "bin3", "bin4"]):
        full, m_jk = _m_vec_from_tile_sums(
            meta["v201_w"][half_b, si],
            meta["v201_e"][half_b, si],
            meta["v201_rg"][half_b, si],
        )
        nt = int(half_b.sum())
        err = float(np.sqrt((nt - 1.0) / nt * np.sum((m_jk - m_jk.mean()) ** 2)))
        nat_v201_half_b[sname] = {**full, "m_err": err, "m_jk": m_jk}

    out["truths"] = {
        "seeing_ge_075": {k: _strip_arrays(v) for k, v in nat_broad.items()},
        "density_high": {k: _strip_arrays(v) for k, v in nat_high_den.items()},
        "half_b_all": {k: _strip_arrays(v) for k, v in nat_half_b.items()},
        "half_b_size_gt_0707": {k: _strip_arrays(v) for k, v in nat_v201_half_b.items()},
        "all_400": {k: _strip_arrays(v) for k, v in nat_all.items()},
    }

    # Test 4a: Reweight seeing < 0.75" (306 tiles) -> seeing >= 0.75" (94 tiles), within-z and all-z
    t4a: dict[str, Any] = {}
    for gname in ("g6x5", "g10x10", "g20x20"):
        g = shared_grids[gname]
        coords = _cell_centers_log(g["snr_edges"], g["size_edges"])
        t4a[gname] = {}
        for pol in ("drop_0", "drop_20", "drop_100", "cap_10", "merge_20"):
            rows = {}
            for ratio_mode in ("weight", "count"):
                per_bin = {}
                for zi in range(4):
                    bkey = f"bin{zi + 1}"
                    tgt = (
                        g["w_br_z"][broad, zi, :, 0, :].sum(0).mean(0)
                        if ratio_mode == "weight"
                        else g["n_ns_z"][broad, zi].sum(0).mean(0)
                    )
                    r = reweight_m_with_jk(
                        g["w_br_z"][sharp, zi],
                        g["e_br_z"][sharp, zi],
                        g["rg_z"][sharp, zi],
                        g["n_ns_z"][sharp, zi],
                        tgt,
                        ratio_mode=ratio_mode,
                        sparse_policy=pol,
                        cell_coords=coords,
                        compute_dynamic_jk=True,
                    )
                    truth = nat_broad[bkey]
                    resid = r["m"] - truth["m"]
                    resid_err = float(np.hypot(r["m_err_dyn"], truth["m_err"]))
                    per_bin[bkey] = {
                        **_strip_arrays(r),
                        "truth_m": truth["m"],
                        "truth_m_err": truth["m_err"],
                        "resid": float(resid),
                        "resid_err": resid_err,
                        "z_score": float(resid / max(resid_err, 1e-12)),
                    }
                # Overall (all-z)
                tgt_all = (
                    g["w_br"][broad, :, 0, :].sum(0).mean(0)
                    if ratio_mode == "weight"
                    else g["n_ns"][broad].sum(0).mean(0)
                )
                r_all = reweight_m_with_jk(
                    g["w_br"][sharp],
                    g["e_br"][sharp],
                    g["rg"][sharp],
                    g["n_ns"][sharp],
                    tgt_all,
                    ratio_mode=ratio_mode,
                    sparse_policy=pol,
                    cell_coords=coords,
                    compute_dynamic_jk=True,
                )
                tr_a = nat_broad["all"]
                res_a = r_all["m"] - tr_a["m"]
                err_a = float(np.hypot(r_all["m_err_dyn"], tr_a["m_err"]))
                per_bin["all"] = {
                    **_strip_arrays(r_all),
                    "truth_m": tr_a["m"],
                    "truth_m_err": tr_a["m_err"],
                    "resid": float(res_a),
                    "resid_err": err_a,
                    "z_score": float(res_a / max(err_a, 1e-12)),
                }
                rows[ratio_mode] = per_bin
            t4a[gname][pol] = rows
    out["test4a_seeing_lt075_to_ge075"] = t4a

    # Test 4b: Predict each true-z bin of Half B (200 tiles) from all-z cells of Half A (200 disjoint tiles)
    t4b: dict[str, Any] = {}
    for gname in ("g6x5", "g10x10", "g20x20"):
        g = shared_grids[gname]
        coords = _cell_centers_log(g["snr_edges"], g["size_edges"])
        t4b[gname] = {}
        for pol in ("drop_0", "drop_20", "drop_100", "cap_10", "merge_20"):
            rows = {}
            for ratio_mode in ("weight", "count"):
                per_bin = {}
                for zi in range(4):
                    bkey = f"bin{zi + 1}"
                    tgt = (
                        g["w_br_z"][half_b, zi, :, 0, :].sum(0).mean(0)
                        if ratio_mode == "weight"
                        else g["n_ns_z"][half_b, zi].sum(0).mean(0)
                    )
                    r = reweight_m_with_jk(
                        g["w_br"][half_a],
                        g["e_br"][half_a],
                        g["rg"][half_a],
                        g["n_ns"][half_a],
                        tgt,
                        ratio_mode=ratio_mode,
                        sparse_policy=pol,
                        cell_coords=coords,
                        compute_dynamic_jk=True,
                    )
                    truth = nat_half_b[bkey]
                    resid = r["m"] - truth["m"]
                    resid_err = float(np.hypot(r["m_err_dyn"], truth["m_err"]))
                    per_bin[bkey] = {
                        **_strip_arrays(r),
                        "truth_m": truth["m"],
                        "truth_m_err": truth["m_err"],
                        "resid": float(resid),
                        "resid_err": resid_err,
                        "z_score": float(resid / max(resid_err, 1e-12)),
                    }
                rows[ratio_mode] = per_bin
            t4b[gname][pol] = rows
    out["test4b_allz_halfA_to_zbin_halfB"] = t4b

    # Test 4c: Extreme z-bin shift: reweight Bins 1-3 (all 400 tiles) -> Bin 4 occupancy
    t4c: dict[str, Any] = {}
    for gname in ("g6x5", "g10x10", "g20x20"):
        g = shared_grids[gname]
        coords = _cell_centers_log(g["snr_edges"], g["size_edges"])
        w13 = g["w_br_z"][:, :3].sum(axis=1)
        e13 = g["e_br_z"][:, :3].sum(axis=1)
        rg13 = g["rg_z"][:, :3].sum(axis=1)
        n13 = g["n_ns_z"][:, :3].sum(axis=1)
        t4c[gname] = {}
        for pol in ("drop_0", "drop_20", "drop_100", "cap_10", "merge_20"):
            rows = {}
            for ratio_mode in ("weight", "count"):
                tgt = (
                    g["w_br_z"][:, 3, :, 0, :].sum(0).mean(0)
                    if ratio_mode == "weight"
                    else g["n_ns_z"][:, 3].sum(0).mean(0)
                )
                r = reweight_m_with_jk(
                    w13,
                    e13,
                    rg13,
                    n13,
                    tgt,
                    ratio_mode=ratio_mode,
                    sparse_policy=pol,
                    cell_coords=coords,
                    compute_dynamic_jk=True,
                )
                truth = nat_all["bin4"]
                pd_jk = paired_diff_jk(r["m_jk_dyn"], truth["m_jk"], r["m"], truth["m"])
                rows[ratio_mode] = {
                    **_strip_arrays(r),
                    "truth_m": truth["m"],
                    "truth_m_err": truth["m_err"],
                    "resid": pd_jk["dm"],
                    "resid_err": pd_jk["dm_err"],
                    "z_score": float(pd_jk["dm"] / max(pd_jk["dm_err"], 1e-12)),
                }
            t4c[gname][pol] = rows
    out["test4c_bins123_to_bin4"] = t4c

    # Test 4d: Pure population shift with matched conditions: reweight low-density -> high-density
    t4d: dict[str, Any] = {}
    for gname in ("g6x5", "g10x10", "g20x20"):
        g = shared_grids[gname]
        coords = _cell_centers_log(g["snr_edges"], g["size_edges"])
        t4d[gname] = {}
        for pol in ("drop_20", "drop_100", "cap_10", "merge_20"):
            per_bin = {}
            for zi in range(4):
                bkey = f"bin{zi + 1}"
                tgt = g["w_br_z"][high_den, zi, :, 0, :].sum(0).mean(0)
                r = reweight_m_with_jk(
                    g["w_br_z"][low_den, zi],
                    g["e_br_z"][low_den, zi],
                    g["rg_z"][low_den, zi],
                    g["n_ns_z"][low_den, zi],
                    tgt,
                    ratio_mode="weight",
                    sparse_policy=pol,
                    cell_coords=coords,
                    compute_dynamic_jk=True,
                )
                truth = nat_high_den[bkey]
                resid = r["m"] - truth["m"]
                resid_err = float(np.hypot(r["m_err_dyn"], truth["m_err"]))
                per_bin[bkey] = {
                    **_strip_arrays(r),
                    "truth_m": truth["m"],
                    "truth_m_err": truth["m_err"],
                    "resid": float(resid),
                    "resid_err": resid_err,
                    "z_score": float(resid / max(resid_err, 1e-12)),
                }
            t4d[gname][pol] = per_bin
    out["test4d_density_low_to_high"] = t4d

    # Test 4e: Same-z cross-half null test (Half A -> Half B with identical population, checking bias/variance vs resolution)
    t4e: dict[str, Any] = {}
    for gname in ("g6x5", "g10x10", "g20x20"):
        g = shared_grids[gname]
        coords = _cell_centers_log(g["snr_edges"], g["size_edges"])
        t4e[gname] = {}
        for pol in ("drop_0", "drop_20", "drop_100", "cap_10", "merge_20"):
            per_bin = {}
            for zi in range(4):
                bkey = f"bin{zi + 1}"
                tgt = g["w_br_z"][half_b, zi, :, 0, :].sum(0).mean(0)
                r = reweight_m_with_jk(
                    g["w_br_z"][half_a, zi],
                    g["e_br_z"][half_a, zi],
                    g["rg_z"][half_a, zi],
                    g["n_ns_z"][half_a, zi],
                    tgt,
                    ratio_mode="weight",
                    sparse_policy=pol,
                    cell_coords=coords,
                    compute_dynamic_jk=True,
                )
                truth = nat_half_b[bkey]
                resid = r["m"] - truth["m"]
                resid_err = float(np.hypot(r["m_err_dyn"], truth["m_err"]))
                per_bin[bkey] = {
                    **_strip_arrays(r),
                    "truth_m": truth["m"],
                    "truth_m_err": truth["m_err"],
                    "resid": float(resid),
                    "resid_err": resid_err,
                    "z_score": float(resid / max(resid_err, 1e-12)),
                }
            t4e[gname][pol] = per_bin
    out["test4e_null_halfA_to_halfB"] = t4e

    # Also test per-bin quantile edges (g6x5_zbin, g10x10_zbin, g20x20_zbin) on Test 4a (seeing)
    t4a_pb: dict[str, Any] = {}
    for gname in ("g6x5_zbin", "g10x10_zbin", "g20x20_zbin"):
        g = perbin_grids[gname]
        t4a_pb[gname] = {}
        for zi in range(4):
            bkey = f"bin{zi + 1}"
            es = np.asarray(edges_cfg["per_bin"][gname][bkey]["snr"], dtype=np.float64)
            ez = np.asarray(edges_cfg["per_bin"][gname][bkey]["size"], dtype=np.float64)
            coords = _cell_centers_log(es, ez)
            tgt = g["w_br_z"][broad, zi, :, 0, :].sum(0).mean(0)
            r = reweight_m_with_jk(
                g["w_br_z"][sharp, zi],
                g["e_br_z"][sharp, zi],
                g["rg_z"][sharp, zi],
                g["n_ns_z"][sharp, zi],
                tgt,
                ratio_mode="weight",
                sparse_policy="drop_20",
                cell_coords=coords,
                compute_dynamic_jk=True,
            )
            truth = nat_broad[bkey]
            resid = r["m"] - truth["m"]
            resid_err = float(np.hypot(r["m_err_dyn"], truth["m_err"]))
            t4a_pb[gname][bkey] = {
                **_strip_arrays(r),
                "truth_m": truth["m"],
                "truth_m_err": truth["m_err"],
                "resid": float(resid),
                "resid_err": resid_err,
                "z_score": float(resid / max(resid_err, 1e-12)),
            }
    out["test4a_perbin_edges_seeing"] = t4a_pb

    return out


def run_full_analysis(
    real_exact_npz: Path,
    real_stack4_npz: Path | None = None,
    *,
    dark_grids_dir: Path = DARK_GRIDS_DIR,
    edges_json: Path = GRID_EDGES_JSON,
    gain_npz_path: Path = GAIN_NPZ_PATH,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Run Desired States #2, #3, #4, #5 and save structured JSON results."""
    t0 = time.perf_counter()
    edges_cfg = json.loads(edges_json.read_text())
    meta = dict(np.load(dark_grids_dir / "meta_and_native.npz"))
    g_gain = np.load(gain_npz_path)
    real_rl = np.load(real_exact_npz)
    real_s4 = np.load(real_stack4_npz) if (real_stack4_npz and real_stack4_npz.exists()) else None

    escore_ref = json.loads(ESCORE_SUMMARY_PATH.read_text())
    track_m_ref = json.loads(TRACK_M_ITEM4_PATH.read_text())

    shared_grids = {
        gn: dict(np.load(dark_grids_dir / f"{gn}.npz"))
        for gn in ("g6x5", "g10x10", "g20x20", "g6x5_train")
    }
    perbin_grids = {
        gn: dict(np.load(dark_grids_dir / f"{gn}.npz"))
        for gn in ("g6x5_zbin", "g10x10_zbin", "g20x20_zbin", "gain_8x6")
    }

    is_train = meta["is_train"]
    fwhms = meta["fwhms"]
    nt = len(fwhms)

    # 1. Native dark-rc2 (400 tiles, release size > 0.4, and size > 0.707 cut check)
    native: dict[str, Any] = {}
    native_v201_cut: dict[str, Any] = {}
    for si, sname in enumerate(["all", "bin1", "bin2", "bin3", "bin4"]):
        full, m_jk = _m_vec_from_tile_sums(
            meta["nat_w"][:, si], meta["nat_e"][:, si], meta["nat_rg"][:, si]
        )
        err = float(np.sqrt((nt - 1.0) / nt * np.sum((m_jk - m_jk.mean()) ** 2)))
        native[sname] = {
            **full,
            "m_err": err,
            "n_gal": float(meta["nat_n"][:, si].sum(0).mean()),
            "m_jk": m_jk,
        }
        full7, m_jk7 = _m_vec_from_tile_sums(
            meta["v201_w"][:, si], meta["v201_e"][:, si], meta["v201_rg"][:, si]
        )
        err7 = float(np.sqrt((nt - 1.0) / nt * np.sum((m_jk7 - m_jk7.mean()) ** 2)))
        native_v201_cut[sname] = {
            **full7,
            "m_err": err7,
            "n_gal": float(meta["v201_n"][:, si].sum(0).mean()),
        }

    # 2. Desired State #2: Exact Route A reproduction from gain.npz
    route_a_repro: dict[str, Any] = {}
    g86 = perbin_grids["gain_8x6"]
    for zi in range(4):
        bkey = f"bin{zi + 1}"
        es = np.asarray(edges_cfg["per_bin"]["gain_8x6"][bkey]["snr"], dtype=np.float64)
        ez = np.asarray(edges_cfg["per_bin"]["gain_8x6"][bkey]["size"], dtype=np.float64)
        coords = _cell_centers_log(es, ez)
        r = reweight_m_with_jk(
            g86["w_br_z"][:, zi],
            g86["e_br_z"][:, zi],
            g86["rg_z"][:, zi],
            g86["n_ns_z"][:, zi],
            g_gain[f"{bkey}_n"].astype(np.float64),
            ratio_mode="count",
            sparse_policy="drop_20",
            cell_coords=coords,
            compute_dynamic_jk=True,
        )
        ref = escore_ref["all_data_reweighted_mean"][bkey]["estimators"]["release"]
        # Diagnose exact occupancy in the lowest size column (size < size_edges[0])
        ns_grid = g86["n_ns_z"][:, zi].sum(0).mean(0).reshape(len(es) + 1, len(ez) + 1)
        ng_grid = g_gain[f"{bkey}_n"].astype(np.float64).reshape(len(es) + 1, len(ez) + 1)
        nv210_grid = (
            real_rl["perbin_gain_8x6_cnt"][zi, 0]
            .astype(np.float64)
            .reshape(len(es) + 1, len(ez) + 1)
        )
        route_a_repro[bkey] = {
            **_strip_arrays(r),
            "ref_m": float(ref["m"]),
            "ref_m_err": float(ref["m_err"]),
            "diff_m": float(r["m"] - ref["m"]),
            "diff_m_err": float(r["m_err"] - ref["m_err"]),
            "size_edge_0": float(ez[0]),
            "low_size_col_frac_dark_rc2": float(ns_grid[:, 0].sum() / ns_grid.sum()),
            "low_size_col_frac_gain_v201": float(ng_grid[:, 0].sum() / ng_grid.sum()),
            "low_size_col_frac_real_v210": float(nv210_grid[:, 0].sum() / nv210_grid.sum()),
            "high_size_col_frac_dark_rc2": float(ns_grid[:, -1].sum() / ns_grid.sum()),
            "high_size_col_frac_gain_v201": float(ng_grid[:, -1].sum() / ng_grid.sum()),
            "high_size_col_frac_real_v210": float(nv210_grid[:, -1].sum() / nv210_grid.sum()),
        }

    # 3. Desired State #3: Full matrix of reweighting variants on all 400 dark-rc2 tiles -> real v2.1.0
    # Sample index in real_exact_npz for shared grids: 0=all, 1=tomo, 2=bin0, 3=bin1, 4=bin2, 5=bin3, 6=bin4
    variants: dict[str, Any] = {}

    # 3A. Shared-edge grids: g6x5, g10x10, g20x20 x (within_z, all_z) x (weight, count) x sparse_policy
    for gname in ("g6x5", "g10x10", "g20x20"):
        g = shared_grids[gname]
        coords = _cell_centers_log(g["snr_edges"], g["size_edges"])
        for cell_source in ("within_z", "all_z"):
            for ratio_mode in ("weight", "count"):
                real_arr = (
                    real_rl[f"shared_{gname}_sum_w"]
                    if ratio_mode == "weight"
                    else real_rl[f"shared_{gname}_cnt"].astype(np.float64)
                )
                for pol in ("drop_0", "drop_20", "drop_100", "cap_10", "merge_20", "merge_100"):
                    vkey = f"{gname}__{cell_source}__{ratio_mode}__{pol}"
                    per_bin = {}
                    for zi in range(4):
                        bkey = f"bin{zi + 1}"
                        tgt = real_arr[3 + zi, 0]  # index 3..6 = bin1..4, fwhm 0 = all
                        if cell_source == "within_z":
                            wb, eb, rg_a, nn = (
                                g["w_br_z"][:, zi],
                                g["e_br_z"][:, zi],
                                g["rg_z"][:, zi],
                                g["n_ns_z"][:, zi],
                            )
                        else:
                            wb, eb, rg_a, nn = g["w_br"], g["e_br"], g["rg"], g["n_ns"]
                        r = reweight_m_with_jk(
                            wb,
                            eb,
                            rg_a,
                            nn,
                            tgt,
                            ratio_mode=ratio_mode,
                            sparse_policy=pol,
                            cell_coords=coords,
                            compute_dynamic_jk=True,
                        )
                        pdiff = paired_diff_jk(
                            r["m_jk_dyn"],
                            native[bkey]["m_jk"],
                            r["m"],
                            native[bkey]["m"],
                        )
                        per_bin[bkey] = {
                            **_strip_arrays(r),
                            "shift_vs_native": pdiff["dm"],
                            "shift_vs_native_err": pdiff["dm_err"],
                            "shift_in_prior": float(pdiff["dm"] / M_PRIOR),
                        }
                    # Also all-galaxies (sample index 0) when cell_source == all_z
                    if cell_source == "all_z":
                        r_all = reweight_m_with_jk(
                            g["w_br"],
                            g["e_br"],
                            g["rg"],
                            g["n_ns"],
                            real_arr[0, 0],
                            ratio_mode=ratio_mode,
                            sparse_policy=pol,
                            cell_coords=coords,
                            compute_dynamic_jk=True,
                        )
                        pdiff_a = paired_diff_jk(
                            r_all["m_jk_dyn"],
                            native["all"]["m_jk"],
                            r_all["m"],
                            native["all"]["m"],
                        )
                        per_bin["all"] = {
                            **_strip_arrays(r_all),
                            "shift_vs_native": pdiff_a["dm"],
                            "shift_vs_native_err": pdiff_a["dm_err"],
                            "shift_in_prior": float(pdiff_a["dm"] / M_PRIOR),
                        }
                    variants[vkey] = per_bin

    # 3B. Per-bin quantile grids: g6x5_zbin, g10x10_zbin, g20x20_zbin, gain_8x6 (on v2.1.0!)
    for gname in ("g6x5_zbin", "g10x10_zbin", "g20x20_zbin", "gain_8x6"):
        g = perbin_grids[gname]
        for ratio_mode in ("weight", "count"):
            real_arr = (
                real_rl[f"perbin_{gname}_sum_w"]
                if ratio_mode == "weight"
                else real_rl[f"perbin_{gname}_cnt"].astype(np.float64)
            )
            for pol in ("drop_0", "drop_20", "drop_100", "cap_10", "merge_20"):
                vkey = f"{gname}__within_z__{ratio_mode}__{pol}"
                per_bin = {}
                for zi in range(4):
                    bkey = f"bin{zi + 1}"
                    es = np.asarray(edges_cfg["per_bin"][gname][bkey]["snr"], dtype=np.float64)
                    ez = np.asarray(edges_cfg["per_bin"][gname][bkey]["size"], dtype=np.float64)
                    coords = _cell_centers_log(es, ez)
                    r = reweight_m_with_jk(
                        g["w_br_z"][:, zi],
                        g["e_br_z"][:, zi],
                        g["rg_z"][:, zi],
                        g["n_ns_z"][:, zi],
                        real_arr[zi, 0],
                        ratio_mode=ratio_mode,
                        sparse_policy=pol,
                        cell_coords=coords,
                        compute_dynamic_jk=True,
                    )
                    pdiff = paired_diff_jk(
                        r["m_jk_dyn"],
                        native[bkey]["m_jk"],
                        r["m"],
                        native[bkey]["m"],
                    )
                    per_bin[bkey] = {
                        **_strip_arrays(r),
                        "shift_vs_native": pdiff["dm"],
                        "shift_vs_native_err": pdiff["dm_err"],
                        "shift_in_prior": float(pdiff["dm"] / M_PRIOR),
                    }
                variants[vkey] = per_bin

    # 3C. Pure stack_4 (42 v2.1.0-rc.2 patches) vs full release_line (98 patches) check
    stack4_check: dict[str, Any] = {}
    if real_s4 is not None:
        for gname in ("g6x5", "g10x10"):
            g = shared_grids[gname]
            coords = _cell_centers_log(g["snr_edges"], g["size_edges"])
            per_bin = {}
            for zi in range(4):
                bkey = f"bin{zi + 1}"
                r = reweight_m_with_jk(
                    g["w_br_z"][:, zi],
                    g["e_br_z"][:, zi],
                    g["rg_z"][:, zi],
                    g["n_ns_z"][:, zi],
                    real_s4[f"shared_{gname}_sum_w"][3 + zi, 0],
                    ratio_mode="weight",
                    sparse_policy="drop_20",
                    cell_coords=coords,
                    compute_dynamic_jk=True,
                )
                per_bin[bkey] = _strip_arrays(r)
            stack4_check[gname] = per_bin

    # 3D. Direct non-parametric 3D (PSF FWHM x S/N x size) reweighting across the 4 FWHM strata!
    # Compares directly against 2D (S/N, size) + Track M's linear seeing slope!
    fwhm_stratified: dict[str, Any] = {}
    tile_fwhm_bin = np.clip(
        np.searchsorted(FWHM_SPLIT_EDGES, fwhms, side="right") - 1,
        0,
        len(FWHM_SPLIT_LABELS) - 1,
    )
    for gname in ("g6x5", "g10x10"):
        g = shared_grids[gname]
        coords = _cell_centers_log(g["snr_edges"], g["size_edges"])
        real_sw = real_rl[f"shared_{gname}_sum_w"]
        per_bin_3d = {}
        for zi in range(4):
            bkey = f"bin{zi + 1}"
            # Real weight fraction in each FWHM stratum
            stratum_w_real = np.array(
                [float(real_sw[3 + zi, fi + 1].sum()) for fi in range(4)],
                dtype=np.float64,
            )
            stratum_frac = stratum_w_real / max(stratum_w_real.sum(), 1e-30)
            # Accumulate tile-level (W_t, E_t, RG_t) across all 400 tiles, scaling each stratum's
            # cells so that stratum matches the real (FWHM stratum, S/N, size) release weight!
            W_t_all = np.zeros((nt, 4, 5), dtype=np.float64)
            E_t_all = np.zeros((nt, 4, 5, 2), dtype=np.float64)
            RG_t_all = np.zeros((nt, 4, 2), dtype=np.float64)
            per_stratum = {}
            for fi, flab in enumerate(FWHM_SPLIT_LABELS):
                tmask = tile_fwhm_bin == fi
                tgt_f = real_sw[3 + zi, fi + 1]
                n_sim_f = g["n_ns_z"][tmask, zi].sum(0).mean(0)
                w_sim_f = g["w_br_z"][tmask, zi, :, 0, :].sum(0).mean(0)
                om_f, diag_f = compute_omega(
                    tgt_f,
                    w_sim_f,
                    n_sim_f,
                    sparse_policy="drop_20",
                    cell_coords=coords,
                )
                # Rescale om_f so total weight in this FWHM stratum equals stratum_w_real[fi]
                sim_post = float((om_f * w_sim_f).sum())
                scale_f = stratum_w_real[fi] / max(sim_post, 1e-30)
                om_scaled = om_f * scale_f
                W_t_all[tmask] = np.einsum("tabc,c->tab", g["w_br_z"][tmask, zi], om_scaled)
                E_t_all[tmask] = np.einsum("tabjc,c->tabj", g["e_br_z"][tmask, zi], om_scaled)
                RG_t_all[tmask] = np.einsum("tajc,c->taj", g["rg_z"][tmask, zi], om_scaled)

                r_f = reweight_m_with_jk(
                    g["w_br_z"][tmask, zi],
                    g["e_br_z"][tmask, zi],
                    g["rg_z"][tmask, zi],
                    g["n_ns_z"][tmask, zi],
                    tgt_f,
                    ratio_mode="weight",
                    sparse_policy="drop_20",
                    cell_coords=coords,
                    compute_dynamic_jk=False,
                )
                per_stratum[flab] = {
                    "n_sim_tiles": int(tmask.sum()),
                    "real_weight_frac": float(stratum_frac[fi]),
                    "m": r_f["m"],
                    "m_err": r_f["m_err"],
                    "real_frac_le_20": diag_f["real_frac_le_20"],
                }
            full_3d, m_jk_3d = _m_vec_from_tile_sums(W_t_all, E_t_all, RG_t_all)
            err_3d = float(np.sqrt((nt - 1.0) / nt * np.sum((m_jk_3d - m_jk_3d.mean()) ** 2)))
            pdiff_3d = paired_diff_jk(
                m_jk_3d, native[bkey]["m_jk"], full_3d["m"], native[bkey]["m"]
            )
            per_bin_3d[bkey] = {
                **full_3d,
                "m_err": err_3d,
                "shift_vs_native": pdiff_3d["dm"],
                "shift_vs_native_err": pdiff_3d["dm_err"],
                "per_stratum": per_stratum,
            }
        fwhm_stratified[gname] = per_bin_3d

    # 4. Desired State #4: Simulation closure self-tests
    sim_closure = run_simulation_closure_tests(meta, shared_grids, perbin_grids, edges_cfg)

    # 5. Desired State #5: Exact additive telescoping decomposition from Route B -> Route A
    route_b_targets = build_route_b_targets()
    g65_tr = shared_grids["g6x5_train"]
    coords_tr = _cell_centers_log(g65_tr["snr_edges"], g65_tr["size_edges"])
    # Also compute exact real v2.1.0 weights on g6x5_train truncated to S/N < 200 to separate
    # S/N < 200 truncation from IPF vs true 2D copula!
    real_fine = np.load(real_exact_npz.with_name(real_exact_npz.name.replace("_exact_grids.npz", "_fine.npz")))
    fine_sn = real_fine["snr_edges"]
    fine_sz = real_fine["size_edges"]
    fine_sw = real_fine["sum_w"]
    # Map fine grid restricted to S/N < 200 onto g6x5_train (geom center of each fine bin)
    sn_in = np.sqrt(np.maximum(fine_sn[:-1], 1.0) * np.minimum(fine_sn[1:], 2000.0))
    sz_in = np.sqrt(np.maximum(fine_sz[:-1], 0.1) * np.minimum(fine_sz[1:], 20.0))
    mask_sn200 = fine_sn[1:] <= 205.0  # fine bins up to ~200
    real_v210_sn200_g65tr: dict[str, np.ndarray] = {}
    for zi in range(4):
        bkey = f"bin{zi + 1}"
        w_f = fine_sw[3 + zi, 0].copy()
        w_f[~mask_sn200, :] = 0.0
        n_s = len(TRACK_M_TRAIN_SNR_EDGES) + 1
        n_z = len(TRACK_M_TRAIN_SIZE_EDGES) + 1
        out_c = np.zeros(n_s * n_z, dtype=np.float64)
        for i in range(len(sn_in)):
            if not mask_sn200[i]:
                continue
            ci = int(np.searchsorted(TRACK_M_TRAIN_SNR_EDGES, sn_in[i]))
            for j in range(len(sz_in)):
                cj = int(np.searchsorted(TRACK_M_TRAIN_SIZE_EDGES, sz_in[j]))
                out_c[ci * n_z + cj] += float(w_f[i, j])
        real_v210_sn200_g65tr[bkey] = out_c

    gap_chain_names = [
        "step0_route_b",
        "step1_400_tiles",
        "step2_within_z_cells",
        "step3a_true_2d_sn200",
        "step3b_full_snr_500",
        "step4_grid_gain_8x6_weights",
        "step5_v210_counts_ratio",
        "step6_route_a_gain_v201_counts",
    ]
    gap_steps: dict[str, dict[str, Any]] = {name: {} for name in gap_chain_names}
    gap_deltas: dict[str, dict[str, Any]] = {}

    for zi in range(4):
        bkey = f"bin{zi + 1}"
        es86 = np.asarray(edges_cfg["per_bin"]["gain_8x6"][bkey]["snr"], dtype=np.float64)
        ez86 = np.asarray(edges_cfg["per_bin"]["gain_8x6"][bkey]["size"], dtype=np.float64)
        coords86 = _cell_centers_log(es86, ez86)

        # Step 0: Exact Route B (200 train tiles, all-z 6x5_train cells, weight ratio, IPF target)
        s0 = reweight_m_with_jk(
            g65_tr["w_br"][is_train],
            g65_tr["e_br"][is_train],
            g65_tr["rg"][is_train],
            g65_tr["n_ns"][is_train],
            route_b_targets[bkey],
            ratio_mode="weight",
            sparse_policy="drop_0",
            cell_coords=coords_tr,
            compute_dynamic_jk=False,
        )
        # Step 1: 200 train -> all 400 tiles (still all-z 6x5_train, weight ratio, IPF target)
        s1 = reweight_m_with_jk(
            g65_tr["w_br"],
            g65_tr["e_br"],
            g65_tr["rg"],
            g65_tr["n_ns"],
            route_b_targets[bkey],
            ratio_mode="weight",
            sparse_policy="drop_0",
            cell_coords=coords_tr,
            compute_dynamic_jk=False,
        )
        # Step 2: all-z cells -> within-z-bin cells (400 tiles, 6x5_train, weight ratio, IPF target)
        s2 = reweight_m_with_jk(
            g65_tr["w_br_z"][:, zi],
            g65_tr["e_br_z"][:, zi],
            g65_tr["rg_z"][:, zi],
            g65_tr["n_ns_z"][:, zi],
            route_b_targets[bkey],
            ratio_mode="weight",
            sparse_policy="drop_0",
            cell_coords=coords_tr,
            compute_dynamic_jk=False,
        )
        # Step 3a: IPF target -> true real v2.1.0 2D joint weights truncated at S/N < 200
        s3a = reweight_m_with_jk(
            g65_tr["w_br_z"][:, zi],
            g65_tr["e_br_z"][:, zi],
            g65_tr["rg_z"][:, zi],
            g65_tr["n_ns_z"][:, zi],
            real_v210_sn200_g65tr[bkey],
            ratio_mode="weight",
            sparse_policy="drop_20",
            cell_coords=coords_tr,
            compute_dynamic_jk=False,
        )
        # Step 3b: S/N < 200 -> full S/N < 500 true real v2.1.0 2D joint weights on 6x5_train
        s3b = reweight_m_with_jk(
            g65_tr["w_br_z"][:, zi],
            g65_tr["e_br_z"][:, zi],
            g65_tr["rg_z"][:, zi],
            g65_tr["n_ns_z"][:, zi],
            real_rl["shared_g6x5_train_sum_w"][3 + zi, 0],
            ratio_mode="weight",
            sparse_policy="drop_20",
            cell_coords=coords_tr,
            compute_dynamic_jk=False,
        )
        # Step 4: 6x5_train -> gain_8x6 per-bin grid (still real v2.1.0 weights, drop_20)
        s4 = reweight_m_with_jk(
            g86["w_br_z"][:, zi],
            g86["e_br_z"][:, zi],
            g86["rg_z"][:, zi],
            g86["n_ns_z"][:, zi],
            real_rl["perbin_gain_8x6_sum_w"][zi, 0],
            ratio_mode="weight",
            sparse_policy="drop_20",
            cell_coords=coords86,
            compute_dynamic_jk=False,
        )
        # Step 5: weight ratio -> count ratio on gain_8x6 (still real v2.1.0!)
        s5 = reweight_m_with_jk(
            g86["w_br_z"][:, zi],
            g86["e_br_z"][:, zi],
            g86["rg_z"][:, zi],
            g86["n_ns_z"][:, zi],
            real_rl["perbin_gain_8x6_cnt"][zi, 0].astype(np.float64),
            ratio_mode="count",
            sparse_policy="drop_20",
            cell_coords=coords86,
            compute_dynamic_jk=False,
        )
        # Step 6: real v2.1.0 counts -> gain.npz v2.0.1 counts (size > 0.707) = Exact Route A!
        s6 = reweight_m_with_jk(
            g86["w_br_z"][:, zi],
            g86["e_br_z"][:, zi],
            g86["rg_z"][:, zi],
            g86["n_ns_z"][:, zi],
            g_gain[f"{bkey}_n"].astype(np.float64),
            ratio_mode="count",
            sparse_policy="drop_20",
            cell_coords=coords86,
            compute_dynamic_jk=False,
        )

        chain = [s0, s1, s2, s3a, s3b, s4, s5, s6]
        for name, item in zip(gap_chain_names, chain):
            gap_steps[name][bkey] = _strip_arrays(item)
        gap_steps["step0_route_b"][bkey]["track_m_ref_b_ipf"] = float(
            track_m_ref["real_unions_m_per_bin"][bkey]["b_cell_ipf_m"]
        )

        # Pairwise consecutive deltas (paired 400-tile JK where both are 400-tile)
        delta_labels = [
            "1_tiles_200_to_400",
            "2_allz_to_within_z",
            "3a_ipf_to_true2d_sn200",
            "3b_sn200_to_full_snr",
            "4_grid_6x5_to_8x6",
            "5_weight_to_count_ratio",
            "6_v210_to_v201_gain_npz",
        ]
        for idx, dlab in enumerate(delta_labels):
            prev_i, curr_i = chain[idx], chain[idx + 1]
            if len(prev_i["m_jk"]) == len(curr_i["m_jk"]):
                pd_d = paired_diff_jk(
                    curr_i["m_jk"], prev_i["m_jk"], curr_i["m"], prev_i["m"]
                )
            else:
                pd_d = {
                    "dm": float(curr_i["m"] - prev_i["m"]),
                    "dm_err": float(np.hypot(curr_i["m_err"], prev_i["m_err"])),
                }
            gap_deltas.setdefault(dlab, {})[bkey] = pd_d
        gap_deltas.setdefault("total_route_a_minus_route_b", {})[bkey] = {
            "dm": float(s6["m"] - s0["m"]),
            "sum_of_steps": float(
                sum(gap_deltas[dl][bkey]["dm"] for dl in delta_labels)
            ),
        }

    # 6. Per-cell m map + dark-rc2 vs real v2.1.0 occupancy on 6x5 (and 10x10) for plotting & diagnosis
    cell_maps: dict[str, Any] = {}
    for gname in ("g6x5", "g10x10"):
        g = shared_grids[gname]
        es = g["snr_edges"]
        ez = g["size_edges"]
        ns_c, nz_c = len(es) + 1, len(ez) + 1
        real_sw = real_rl[f"shared_{gname}_sum_w"]
        real_ct = real_rl[f"shared_{gname}_cnt"]
        g_map: dict[str, Any] = {
            "snr_edges": es.tolist(),
            "size_edges": ez.tolist(),
            "shape": [ns_c, nz_c],
            "bins": {},
        }
        for zi in range(4):
            bkey = f"bin{zi + 1}"
            wb = g["w_br_z"][:, zi]  # (nt, 4, 5, nc)
            eb = g["e_br_z"][:, zi]
            rg_a = g["rg_z"][:, zi]
            nn = g["n_ns_z"][:, zi]
            nc = ns_c * nz_c
            m_cell = np.full(nc, np.nan, dtype=np.float64)
            m_cell_err = np.full(nc, np.nan, dtype=np.float64)
            n_sim_c = nn.sum(0).mean(0)
            w_sim_c = wb[:, :, 0, :].sum(0).mean(0)
            for c in range(nc):
                if n_sim_c[c] < 10:
                    continue
                full_c, jk_c = _m_vec_from_tile_sums(wb[..., c], eb[..., c], rg_a[..., c])
                m_cell[c] = full_c["m"]
                if np.all(np.isfinite(jk_c)):
                    m_cell_err[c] = float(
                        np.sqrt((nt - 1.0) / nt * np.sum((jk_c - jk_c.mean()) ** 2))
                    )
            w_real_c = real_sw[3 + zi, 0]
            n_real_c = real_ct[3 + zi, 0].astype(np.float64)
            g_map["bins"][bkey] = {
                "m_cell": m_cell.reshape(ns_c, nz_c).tolist(),
                "m_cell_err": m_cell_err.reshape(ns_c, nz_c).tolist(),
                "sim_n": n_sim_c.reshape(ns_c, nz_c).tolist(),
                "sim_w_frac": (w_sim_c / max(w_sim_c.sum(), 1e-30)).reshape(ns_c, nz_c).tolist(),
                "real_n": n_real_c.reshape(ns_c, nz_c).tolist(),
                "real_w_frac": (w_real_c / max(w_real_c.sum(), 1e-30)).reshape(ns_c, nz_c).tolist(),
                "real_n_frac": (n_real_c / max(n_real_c.sum(), 1e-30)).reshape(ns_c, nz_c).tolist(),
                "sim_n_frac": (n_sim_c / max(n_sim_c.sum(), 1e-30)).reshape(ns_c, nz_c).tolist(),
            }
        # All-z cells too
        wb, eb, rg_a, nn = g["w_br"], g["e_br"], g["rg"], g["n_ns"]
        nc = ns_c * nz_c
        m_cell = np.full(nc, np.nan, dtype=np.float64)
        m_cell_err = np.full(nc, np.nan, dtype=np.float64)
        n_sim_c = nn.sum(0).mean(0)
        w_sim_c = wb[:, :, 0, :].sum(0).mean(0)
        for c in range(nc):
            if n_sim_c[c] < 10:
                continue
            full_c, jk_c = _m_vec_from_tile_sums(wb[..., c], eb[..., c], rg_a[..., c])
            m_cell[c] = full_c["m"]
            if np.all(np.isfinite(jk_c)):
                m_cell_err[c] = float(
                    np.sqrt((nt - 1.0) / nt * np.sum((jk_c - jk_c.mean()) ** 2))
                )
        w_real_c = real_sw[0, 0]
        g_map["bins"]["all"] = {
            "m_cell": m_cell.reshape(ns_c, nz_c).tolist(),
            "m_cell_err": m_cell_err.reshape(ns_c, nz_c).tolist(),
            "sim_n": n_sim_c.reshape(ns_c, nz_c).tolist(),
            "sim_w_frac": (w_sim_c / max(w_sim_c.sum(), 1e-30)).reshape(ns_c, nz_c).tolist(),
            "real_w_frac": (w_real_c / max(w_real_c.sum(), 1e-30)).reshape(ns_c, nz_c).tolist(),
        }
        cell_maps[gname] = g_map

    # Track M seeing slope (for optional final line)
    track_m_seeing = {
        "c_lin_seeing_slope_residual_per_arcsec": float(
            track_m_ref["c_lin_seeing_slope_residual_per_arcsec"]
        ),
        "c_lin_seeing_slope_residual_se": float(
            track_m_ref["c_lin_seeing_slope_residual_se"]
        ),
        "per_bin_shift_from_400tile": {
            f"bin{b}": float(
                track_m_ref["real_unions_m_per_bin"][f"bin{b}"][
                    "c_lin_seeing_shift_from_400tile"
                ]
            )
            for b in range(1, 5)
        },
    }

    result = {
        "native_dark_rc2_400": {k: _strip_arrays(v) for k, v in native.items()},
        "native_dark_rc2_size_gt_0707": native_v201_cut,
        "route_a_reproduction": route_a_repro,
        "variants_400tile_real_v210": variants,
        "stack4_subset_check": stack4_check,
        "fwhm_stratified_3d_reweighting": fwhm_stratified,
        "simulation_closure": sim_closure,
        "gap_decomposition_route_b_to_a": {
            "steps": gap_steps,
            "deltas": gap_deltas,
        },
        "cell_maps": cell_maps,
        "track_m_seeing": track_m_seeing,
        "elapsed_sec": float(time.perf_counter() - t0),
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    res_dir = Path(__file__).with_name("results")
    res = run_full_analysis(
        REAL_OCC_DIR / "unions_v210_release_line_exact_grids.npz",
        REAL_OCC_DIR / "unions_v210_stack4_exact_grids.npz",
        out_path=res_dir / "reweighting_audit.json",
    )
    print(f"[analyze] Done in {res['elapsed_sec']:.1f}s")
