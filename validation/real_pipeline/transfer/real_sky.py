"""Item 4: Real UNIONS v2.1.0 shear-bias transfer, footprint coverage, tile targeting, and spatial m.

Uses strictly non-shear observable summary distributions from the staged UNIONS v2.1.0
summaries (``fir-v210-decade-summaries/results/``, ``dark_rc2_escore_summary.json``,
and ``exposure_meta_716.parquet``) together with the frozen dark-rc2 train-fitted models
and official test-block closure residuals. Never opens ``unions.blind.json`` or real shear.
"""

from __future__ import annotations

import itertools
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from ..cache import load_tile_metadata
from ..s8_map import S8ResponseMap
from ..schema import CACHE_DIR
from .models import (
    LinearConditionModel,
    TileCellStats,
    _make_ensemble_folds,
)

DECADE_RESULTS_DIR = Path(
    "/mnt/cail/unions-kit/08-paper-spine-summaries/fir-v210-decade-summaries/results"
)
ESCORE_SUMMARY_PATH = Path(
    "/mnt/cail/unions-kit/04-3x2pt-real-sys/products/dark_rc2_escore_summary.json"
)
EXPOSURE_META_PATH = Path(
    "/mnt/cail/unions-kit/07-reserve-stars-716/nibi-jax-psf-pack-meta/exposure_meta_716.parquet"
)
M_PRIOR_3X2PT = 0.009  # UNIONS 3x2pt +/-9 x10^-3 m prior


def _map_grid_to_cells(
    src_snr_edges: np.ndarray,
    src_size_edges: np.ndarray,
    src_weights_2d: np.ndarray,
    dst_snr_edges: np.ndarray,
    dst_size_edges: np.ndarray,
) -> np.ndarray:
    """Rebin a 2D (snr, size) weight grid onto a target quantile cell grid via geometric centers."""
    s_ctr = np.sqrt(src_snr_edges[:-1] * src_snr_edges[1:])
    z_ctr = np.sqrt(src_size_edges[:-1] * src_size_edges[1:])
    n_s = len(dst_snr_edges) + 1
    n_z = len(dst_size_edges) + 1
    out = np.zeros(n_s * n_z, dtype=np.float64)
    for i, sc in enumerate(s_ctr):
        ci = int(np.searchsorted(dst_snr_edges, sc))
        for j, zc in enumerate(z_ctr):
            cj = int(np.searchsorted(dst_size_edges, zc))
            out[ci * n_z + cj] += float(src_weights_2d[i, j])
    return out


def _ipf_2d(
    base_2d: np.ndarray,
    target_row: np.ndarray,
    target_col: np.ndarray,
    n_iter: int = 30,
) -> np.ndarray:
    """Iterative proportional fitting matching row and column marginals while preserving 2D copula."""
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


def _bin_1d_histogram(x_vals: np.ndarray, w_vals: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.clip(np.searchsorted(edges, x_vals, side="right") - 1, 0, len(edges) - 2)
    return np.bincount(idx, weights=w_vals, minlength=len(edges) - 1).astype(np.float64)


def fit_c_lin_seeing_ensemble(
    train_stats: TileCellStats, *, n_members: int = 5
) -> list[LinearConditionModel]:
    """Fit a 5-member block-fold ensemble of Rung (c) conditioned on tile_seeing."""
    folds = _make_ensemble_folds(train_stats.blocks, train_stats.tiles, n_members=n_members)
    return [
        LinearConditionModel.fit(
            train_stats, tile_mask=fm, cond_names=("tile_seeing",), ridge_alpha=0.5
        )
        for fm in folds
    ]


def _cfis_tile_id(ra_deg: float, dec_deg: float) -> str:
    """Standard CFIS/UNIONS 0.5-deg tile naming convention (xxx.yyy)."""
    ra_wrap = ra_deg % 360.0
    t_ra = int(np.floor(ra_wrap * 2.0))
    t_dec = int(np.floor((dec_deg + 90.0) * 2.0))
    return f"{t_ra:03d}.{t_dec:03d}"


def run_item4_real_sky_analysis(
    closure_test_path: Path,
    item1_all400_path: Path,
    work_cache_dir: Path,
    out_path: Path,
    *,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, Any]:
    """Execute all three parts of Item 4 and save structured JSON results."""
    closure_test = json.loads(closure_test_path.read_text())
    item1_all = json.loads(item1_all400_path.read_text())
    escore_sum = json.loads(ESCORE_SUMMARY_PATH.read_text())
    svm = json.loads((DECADE_RESULTS_DIR / "shear_vs_mcal.json").read_text())
    wg = np.load(DECADE_RESULTS_DIR / "weight_grid.npz")
    sky_map = np.load(DECADE_RESULTS_DIR / "sky_density_maps.npz")

    with (work_cache_dir / "train_stats_pairs_v2.pkl").open("rb") as fh:
        train_stats, _train_pairs = pickle.load(fh)
    with (work_cache_dir / "main_models_v2.pkl").open("rb") as fh:
        main_models = pickle.load(fh)

    # Fit 5-member block-fold ensemble of winning Rung (c) on seeing (the real-UNIONS observable)
    # and also full-train seeing-only Rung (c) + portable 3-cond Rung (c).
    c_see_full = LinearConditionModel.fit(
        train_stats, cond_names=("tile_seeing",), ridge_alpha=0.5
    )
    c_see_ens = fit_c_lin_seeing_ensemble(train_stats, n_members=5)
    c_port_ens = [
        LinearConditionModel.fit(
            train_stats,
            tile_mask=fm,
            cond_names=("tile_seeing", "tile_depth", "tile_epoch_mean"),
            ridge_alpha=1.0,
        )
        for fm in _make_ensemble_folds(train_stats.blocks, train_stats.tiles, n_members=5)
    ]

    # Closure residual floor from official TEST evaluation of winning Rung (c):
    # - held-out blocks 4 z-bins RMSE (tile-JK)
    # - held-out conditions 8 z-bins RMSE (tile-JK)
    closure_rmse_blocks = float(
        closure_test["heldout_blocks"]["z_bins_tile_jk"]["c_lin"]["rmse"]
    )
    see_resids = [
        v["resid"]
        for v in closure_test["heldout_conditions"]["seeing_lt075_to_ge075"][
            "z_bins_tile_jk"
        ]["c_lin"]["per_point"].values()
    ]
    den_resids = [
        v["resid"]
        for v in closure_test["heldout_conditions"]["density_low_to_high"][
            "z_bins_tile_jk"
        ]["c_lin"]["per_point"].values()
    ]
    closure_rmse_conds = float(np.sqrt(np.mean(np.square(see_resids + den_resids))))
    # Conservative closure floor = held-out condition RMSE
    closure_floor = max(closure_rmse_blocks, closure_rmse_conds)

    # Real UNIONS v2.1.0 2D (snr, size) weighted occupancy (20x20 grid from weight_grid.npz)
    wg_snr_edges = wg["snr_edges"].astype(np.float64)
    wg_sz_edges = wg["size_edges"].astype(np.float64)
    wg_w2d = (
        wg["release_line_new_cnt"].astype(np.float64)
        * wg["release_line_new_mean_w"].astype(np.float64)
    )

    # ---- Part 4A: Real UNIONS predicted m per redshift bin ----
    # Also compute per-bin seeing slopes on all 400 dark-rc2 tiles for cross-check
    bin_names_map = [
        ("all", None, "all"),
        ("bin1", "0.1<z<0.38", "bin1"),
        ("bin2", "0.38<z<0.55", "bin2"),
        ("bin3", "0.55<z<0.75", "bin3"),
        ("bin4", "0.75<z<1.2", "bin4"),
    ]

    train_seeing_std = float(c_see_full.x_std[0])
    # Slope per arcsec (from full c_lin seeing-only)
    slope_per_arcsec = float(c_see_full.beta[1] / train_seeing_std)
    slope_per_arcsec_se = float(
        np.sqrt(c_see_full.cov_beta[1, 1]) / train_seeing_std
    )

    real_m_by_bin: dict[str, Any] = {}
    for svm_key, zname, es_key in bin_names_map:
        tpsf_s = svm["release_line"]["new"]["T_psf"][svm_key]
        x_t = np.asarray(tpsf_s["x_mean"], dtype=np.float64)
        w_t = np.asarray(tpsf_s["sum_w"], dtype=np.float64)
        c_t = np.asarray(tpsf_s["counts"], dtype=np.float64)
        fwhm_bins = 2.354820045 * np.sqrt(np.maximum(x_t, 0.0) / 2.0)
        wn = w_t / max(w_t.sum(), 1e-30)
        real_fwhm_mean = float(np.sum(wn * fwhm_bins))
        real_fwhm_std = float(np.sqrt(np.sum(wn * (fwhm_bins - real_fwhm_mean) ** 2)))

        # Build 2D (snr, size) target weight occupancy for this bin via IPF on weight_grid.npz
        if svm_key == "all":
            w2d_bin = wg_w2d
        else:
            snr_s = svm["release_line"]["new"]["snr"][svm_key]
            sz_s = svm["release_line"]["new"]["size_ratio"][svm_key]
            row_marg = _bin_1d_histogram(
                np.asarray(snr_s["x_mean"], dtype=np.float64),
                np.asarray(snr_s["sum_w"], dtype=np.float64),
                wg_snr_edges,
            )
            col_marg = _bin_1d_histogram(
                np.asarray(sz_s["x_mean"], dtype=np.float64),
                np.asarray(sz_s["sum_w"], dtype=np.float64),
                wg_sz_edges,
            )
            w2d_bin = _ipf_2d(wg_w2d, row_marg, col_marg)

        target_cells = _map_grid_to_cells(
            wg_snr_edges,
            wg_sz_edges,
            w2d_bin,
            train_stats.snr_edges,
            train_stats.size_edges,
        )

        # Evaluate 5-member Rung (c) ensemble (both cell reweighting + seeing shift)
        m_members_c = []
        m_members_b = []
        dm_see_members = []
        for mem in c_see_ens:
            mb = mem.cell_model.predict_from_cell_weights(target_cells)["m"]
            cs = (real_fwhm_mean - mem.x_mean[0]) / mem.x_std[0]
            dm_s = float(mem.beta[0] + mem.beta[1] * cs)
            m_members_b.append(mb)
            dm_see_members.append(dm_s)
            m_members_c.append(mb + dm_s)

        # Full-train Rung (c) point estimate
        mb_full = c_see_full.cell_model.predict_from_cell_weights(target_cells)["m"]
        cs_full = (real_fwhm_mean - c_see_full.x_mean[0]) / c_see_full.x_std[0]
        a_vec = np.array([1.0, cs_full])
        dm_see_full = float(a_vec @ c_see_full.beta)
        dm_see_wls_se = float(np.sqrt(max(a_vec @ c_see_full.cov_beta @ a_vec, 0.0)))
        mc_ipf_full = mb_full + dm_see_full

        # Also combine with exact 400-tile per-bin (S/N, size) data-reweighted anchor from dark_rc2_escore_summary.json
        es_nat = escore_sum["all_native_mean"][es_key]["estimators"]["release"]
        es_rew = (
            escore_sum["all_data_reweighted_mean"][es_key]["estimators"]["release"]
            if es_key in escore_sum["all_data_reweighted_mean"]
            else None
        )
        # Note: es_rew already shifts from dark-rc2 400-tile mean seeing (0.700") via (S/N, size) only,
        # so adding Rung (c)'s seeing residual shift from 0.700" -> real_fwhm_mean gives the
        # 400-tile-anchored Rung (c) transfer!
        dm_see_from_400 = float(slope_per_arcsec * (real_fwhm_mean - 0.700))
        mc_400_anchored = (
            float(es_rew["m"] + dm_see_from_400) if es_rew is not None else float(mc_ipf_full)
        )

        # Ensemble std (jackknife-scaled for 5 leave-2-blocks-out folds: sqrt((K-1)^2/K) * std(ddof=1)
        # AND bare ensemble std reported explicitly)
        ens_std_bare = float(np.std(m_members_c, ddof=1))
        ens_std_jk = float(np.sqrt((5 - 1) / 5.0 * np.sum((np.array(m_members_c) - np.mean(m_members_c)) ** 2)))
        model_unc = float(np.hypot(ens_std_jk, dm_see_wls_se))
        total_unc = float(np.hypot(model_unc, closure_floor))

        real_m_by_bin[svm_key] = {
            "z_bin": zname or "all",
            "real_n_gal": float(c_t.sum()),
            "real_fwhm_mean_arcsec": real_fwhm_mean,
            "real_fwhm_std_arcsec": real_fwhm_std,
            "dark_rc2_native_m": float(es_nat["m"]),
            "dark_rc2_native_m_err": float(es_nat["m_err"]),
            "b_cell_ipf_m": float(mb_full),
            "b_cell_exact_400tile_m": float(es_rew["m"]) if es_rew is not None else float("nan"),
            "c_lin_seeing_shift_from_train": float(dm_see_full),
            "c_lin_seeing_shift_from_400tile": float(dm_see_from_400),
            "c_lin_ipf_m": float(mc_ipf_full),
            "c_lin_400tile_anchored_m": float(mc_400_anchored),
            "ens_std_bare": ens_std_bare,
            "ens_std_jk": ens_std_jk,
            "wls_param_se": dm_see_wls_se,
            "closure_floor": closure_floor,
            "total_unc_with_floor": total_unc,
            "shift_vs_native_400": float(mc_400_anchored - es_nat["m"]),
            "shift_in_prior_units": float(abs(mc_400_anchored - es_nat["m"]) / M_PRIOR_3X2PT),
            "members_c_lin_ipf": [float(v) for v in m_members_c],
        }

    # S8 impact of the real-UNIONS transfer shift (per bin) via referee s8_map.py
    s8_map = S8ResponseMap()
    dm_vec_400 = [
        real_m_by_bin[f"bin{i}"]["shift_vs_native_400"] for i in (1, 2, 3, 4)
    ]
    dm_vec_ipf = [
        real_m_by_bin[f"bin{i}"]["c_lin_ipf_m"] - real_m_by_bin[f"bin{i}"]["dark_rc2_native_m"]
        for i in (1, 2, 3, 4)
    ]
    fid_ne = s8_map.fiducial_survey["n_eff_arcmin2"]
    fid_sg = s8_map.fiducial_survey["sigma_gamma"]
    s8_shift_400 = s8_map.predict(
        fid_ne, fid_sg, m_prior=M_PRIOR_3X2PT, delta_m=dm_vec_400, mode="3x2pt"
    )
    s8_shift_ipf = s8_map.predict(
        fid_ne, fid_sg, m_prior=M_PRIOR_3X2PT, delta_m=dm_vec_ipf, mode="3x2pt"
    )

    # ---- Part 4B: Footprint coverage gap & 20-60 tile targeting for 5 Jan run ----
    sim_meta = load_tile_metadata("dark_rc2", cache_dir=cache_dir)
    sim_fwhm = np.array([r["seeing_fwhm"] for r in sim_meta], dtype=np.float64)
    sim_depth = np.array([r["depth_mag"] for r in sim_meta], dtype=np.float64)
    sim_det_dens = np.array([r["det_density"] for r in sim_meta], dtype=np.float64)
    # Selected galaxy density per arcmin^2 on 400 dark-rc2 tiles (tile area ~ 0.25 deg^2 = 900 arcmin^2)
    sim_sel_ngal = np.array(
        [r["overall"]["n_gal"] for r in item1_all["dark_rc2"]["tiles"]], dtype=np.float64
    )
    sim_sel_dens_arcmin2 = sim_sel_ngal / 900.0

    # Real UNIONS FWHM distribution (all galaxies)
    tpsf_all = svm["release_line"]["new"]["T_psf"]["all"]
    real_fwhm_bins = 2.354820045 * np.sqrt(
        np.maximum(np.asarray(tpsf_all["x_mean"], dtype=np.float64), 0.0) / 2.0
    )
    real_fwhm_cnt = np.asarray(tpsf_all["counts"], dtype=np.float64)
    real_fwhm_frac = real_fwhm_cnt / real_fwhm_cnt.sum()

    # Real UNIONS selected-galaxy density across 86,661 HEALPix pixels (NSIDE=256)
    nside = int(sky_map["nside"])
    pix_area_deg2 = 41252.96125 / (12 * nside * nside)
    fsky = sky_map["f_sky"].astype(np.float64)
    ng_pix = sky_map["n_gal_new"].astype(np.float64)
    ok_pix = fsky > 0.2
    real_dens_arcmin2 = ng_pix[ok_pix] / (fsky[ok_pix] * pix_area_deg2 * 3600.0)

    # Evaluate coverage and ensemble disagreement across seeing strata
    fwhm_strata_edges = [0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 1.00]
    strata_rows = []
    # Also evaluate portable Rung (d) MLP ensemble disagreement vs seeing using representative real sample
    d_port = main_models["d_pair_portable"]
    # Build a synthetic condition sweep around median galaxy features just to measure epistemic slope spread
    fwhm_strata_scores = []
    for lo, hi in itertools.pairwise(fwhm_strata_edges):
        mid = 0.5 * (lo + hi)
        in_real = (real_fwhm_bins >= lo) & (real_fwhm_bins < hi)
        f_real = float(real_fwhm_frac[in_real].sum())
        n_sim = int(((sim_fwhm >= lo) & (sim_fwhm < hi)).sum())
        f_sim = n_sim / len(sim_fwhm)

        # Rung (c) 5-member ensemble disagreement + WLS SE at this seeing
        c_preds = [
            float(mem.beta[0] + mem.beta[1] * (mid - mem.x_mean[0]) / mem.x_std[0])
            for mem in c_see_ens
        ]
        c_ens_std = float(np.std(c_preds, ddof=1))
        cs_m = (mid - c_see_full.x_mean[0]) / c_see_full.x_std[0]
        c_wls_se = float(
            np.sqrt(max(np.array([1.0, cs_m]) @ c_see_full.cov_beta @ np.array([1.0, cs_m]), 0.0))
        )

        # Priority score = real_footprint_fraction * ensemble_disagreement / sqrt(n_sim + 1)
        priority = f_real * max(c_ens_std, c_wls_se) / np.sqrt(n_sim + 1.0)
        strata_rows.append(
            {
                "fwhm_range": f"[{lo:.2f}, {hi:.2f})",
                "fwhm_mid": mid,
                "real_footprint_frac": f_real,
                "real_area_deg2": f_real * 4294.6,
                "dark_rc2_n_tiles": n_sim,
                "dark_rc2_frac": f_sim,
                "coverage_ratio_real_over_sim": float(f_real / max(f_sim, 1e-6)) if f_sim > 0 else float("inf"),
                "c_lin_ens_std_x1e3": c_ens_std * 1e3,
                "c_lin_wls_se_x1e3": c_wls_se * 1e3,
                "priority_score": float(priority * 1e3),
            }
        )
        fwhm_strata_scores.append(priority)

    # Allocate 40 new tiles (and 20 / 60 options) proportionally to priority in under-covered strata
    # (restricted to strata where real_frac > sim_frac or fwhm >= 0.80")
    prio_arr = np.array(
        [
            r["priority_score"] if (r["real_footprint_frac"] > r["dark_rc2_frac"] or r["fwhm_mid"] >= 0.80) else 0.0
            for r in strata_rows
        ],
        dtype=np.float64,
    )
    prio_norm = prio_arr / max(prio_arr.sum(), 1e-30)
    for n_budget in (20, 40, 60):
        alloc = np.floor(prio_norm * n_budget).astype(int)
        rem = n_budget - int(alloc.sum())
        if rem > 0:
            order = np.argsort(-(prio_norm * n_budget - alloc))
            for idx in order[:rem]:
                alloc[idx] += 1
        for r, cnt in zip(strata_rows, alloc):
            r[f"alloc_{n_budget}_tiles"] = int(cnt)

    # Concrete real UNIONS sky targets from exposure_meta_716.parquet (real CFIS exposures in fp-p113/p168/p170
    # with measured FWHM >= 0.80", mapped to CFIS 0.5-deg tiles and ranked by ensemble disagreement!)
    exp_tbl = pq.read_table(EXPOSURE_META_PATH).to_pylist()
    tile_exp_map: dict[str, dict[str, Any]] = {}
    dark_tile_set = {r["tile"] for r in sim_meta}
    for row in exp_tbl:
        if row["fwhm_arcsec"] is None or row["ra_deg"] is None or row["dec_deg"] is None:
            continue
        tid = _cfis_tile_id(float(row["ra_deg"]), float(row["dec_deg"]))
        if tid in dark_tile_set:
            continue
        if tid not in tile_exp_map:
            tile_exp_map[tid] = {
                "tile": tid,
                "patch": row["patch"],
                "ra_list": [],
                "dec_list": [],
                "fwhm_list": [],
            }
        tile_exp_map[tid]["ra_list"].append(float(row["ra_deg"]))
        tile_exp_map[tid]["dec_list"].append(float(row["dec_deg"]))
        tile_exp_map[tid]["fwhm_list"].append(float(row["fwhm_arcsec"]))

    candidate_tiles = []
    for tid, info in tile_exp_map.items():
        f_med = float(np.median(info["fwhm_list"]))
        if f_med < 0.78 or f_med > 1.05:
            continue
        c_preds = [
            float(mem.beta[0] + mem.beta[1] * (f_med - mem.x_mean[0]) / mem.x_std[0])
            for mem in c_see_ens
        ]
        c_std = float(np.std(c_preds, ddof=1))
        cs_m = (f_med - c_see_full.x_mean[0]) / c_see_full.x_std[0]
        c_se = float(
            np.sqrt(max(np.array([1.0, cs_m]) @ c_see_full.cov_beta @ np.array([1.0, cs_m]), 0.0))
        )
        candidate_tiles.append(
            {
                "cfis_tile": tid,
                "patch": info["patch"],
                "ra_deg": float(np.mean(info["ra_list"])),
                "dec_deg": float(np.mean(info["dec_list"])),
                "fwhm_med_arcsec": f_med,
                "n_exposures": len(info["fwhm_list"]),
                "c_lin_ens_std_x1e3": c_std * 1e3,
                "c_lin_wls_se_x1e3": c_se * 1e3,
                "predicted_dm_vs_dark_x1e3": float(slope_per_arcsec * (f_med - 0.700) * 1e3),
            }
        )
    candidate_tiles.sort(key=lambda r: (-r["c_lin_ens_std_x1e3"], -r["fwhm_med_arcsec"]))
    _ = (d_port, c_port_ens)

    # ---- Part 4C: Spatial variation of m across the real footprint in units of +/-9 prior ----
    # Net total seeing slope (all 400 dark-rc2 tiles, from Item 1: includes both (S/N, size) shift and seeing residual!)
    reg_all_ov = item1_all["dark_rc2"]["condition_regressions_overall"]["univariate"]["seeing_fwhm"]
    reg_all_b4 = item1_all["dark_rc2"]["condition_regressions_bins"]["0.75<z<1.2"]["univariate"]["seeing_fwhm"]
    net_slope_all_per_arcsec = float(reg_all_ov["beta"][1])
    net_slope_all_se = float(reg_all_ov["beta_se"][1])
    net_slope_b4_per_arcsec = float(reg_all_b4["beta"][1])
    net_slope_b4_se = float(reg_all_b4["beta_se"][1])

    real_fwhm_std_all = real_m_by_bin["all"]["real_fwhm_std_arcsec"]
    real_fwhm_std_b4 = real_m_by_bin["bin4"]["real_fwhm_std_arcsec"]
    # p10 and p90 of real UNIONS FWHM
    cdf_real = np.cumsum(real_fwhm_frac)
    fwhm_p10 = float(np.interp(0.10, cdf_real, real_fwhm_bins))
    fwhm_p90 = float(np.interp(0.90, cdf_real, real_fwhm_bins))
    fwhm_p90_m_p10 = fwhm_p90 - fwhm_p10

    sig_spatial_seeing_all = abs(net_slope_all_per_arcsec) * real_fwhm_std_all
    sig_spatial_seeing_b4 = abs(net_slope_b4_per_arcsec) * real_fwhm_std_b4
    ptp_seeing_all = abs(net_slope_all_per_arcsec) * fwhm_p90_m_p10
    ptp_seeing_b4 = abs(net_slope_b4_per_arcsec) * fwhm_p90_m_p10

    # Also tile-to-tile excess scatter from Item 1 (all 400 dark-rc2 and Balrog 40)
    dark_sig_ex_all = float(item1_all["dark_rc2"]["tile_scatter"]["overall"]["sigma_excess_mle"])
    dark_sig_ex_b4 = float(item1_all["dark_rc2"]["tile_scatter"]["bins"]["0.75<z<1.2"]["sigma_excess_mle"])
    dark_blk_ex_all = float(item1_all["dark_rc2"]["block_scatter"]["overall_tile_jk_err"]["sigma_excess_mle"])
    brg_sig_ex_all = float(item1_all["balrog_combined40"]["tile_scatter"]["overall"]["sigma_excess_mle"])

    spatial_m_summary = {
        "prior_width": M_PRIOR_3X2PT,
        "real_fwhm_std_all": real_fwhm_std_all,
        "real_fwhm_p10_p90_arcsec": [fwhm_p10, fwhm_p90],
        "net_seeing_slope_all_per_arcsec": net_slope_all_per_arcsec,
        "net_seeing_slope_all_se": net_slope_all_se,
        "net_seeing_slope_b4_per_arcsec": net_slope_b4_per_arcsec,
        "net_seeing_slope_b4_se": net_slope_b4_se,
        "seeing_spatial_rms_all": sig_spatial_seeing_all,
        "seeing_spatial_rms_all_in_prior": sig_spatial_seeing_all / M_PRIOR_3X2PT,
        "seeing_spatial_p90_p10_all": ptp_seeing_all,
        "seeing_spatial_p90_p10_all_in_prior": ptp_seeing_all / M_PRIOR_3X2PT,
        "seeing_spatial_rms_b4": sig_spatial_seeing_b4,
        "seeing_spatial_rms_b4_in_prior": sig_spatial_seeing_b4 / M_PRIOR_3X2PT,
        "seeing_spatial_p90_p10_b4": ptp_seeing_b4,
        "seeing_spatial_p90_p10_b4_in_prior": ptp_seeing_b4 / M_PRIOR_3X2PT,
        "dark_rc2_tile_excess_all": dark_sig_ex_all,
        "dark_rc2_tile_excess_all_in_prior": dark_sig_ex_all / M_PRIOR_3X2PT,
        "dark_rc2_tile_excess_b4": dark_sig_ex_b4,
        "dark_rc2_tile_excess_b4_in_prior": dark_sig_ex_b4 / M_PRIOR_3X2PT,
        "dark_rc2_block_excess_all": dark_blk_ex_all,
        "dark_rc2_block_excess_all_in_prior": dark_blk_ex_all / M_PRIOR_3X2PT,
        "balrog_tile_excess_all": brg_sig_ex_all,
        "balrog_tile_excess_all_in_prior": brg_sig_ex_all / M_PRIOR_3X2PT,
        "second_order_cl_bias_all": float(sig_spatial_seeing_all**2),
        "second_order_cl_bias_b4": float(sig_spatial_seeing_b4**2),
    }

    result = {
        "winning_rung": "c_lin",
        "c_lin_seeing_slope_residual_per_arcsec": slope_per_arcsec,
        "c_lin_seeing_slope_residual_se": slope_per_arcsec_se,
        "closure_rmse_blocks": closure_rmse_blocks,
        "closure_rmse_conditions": closure_rmse_conds,
        "closure_floor": closure_floor,
        "real_unions_m_per_bin": real_m_by_bin,
        "s8_shift_from_transfer_400anchored": s8_shift_400,
        "s8_shift_from_transfer_ipf": s8_shift_ipf,
        "footprint_coverage": {
            "dark_rc2_400_fwhm": {
                "mean": float(sim_fwhm.mean()),
                "std": float(sim_fwhm.std()),
                "min": float(sim_fwhm.min()),
                "max": float(sim_fwhm.max()),
                "frac_ge_075": float(np.mean(sim_fwhm >= 0.75)),
                "frac_ge_080": float(np.mean(sim_fwhm >= 0.80)),
                "frac_ge_085": float(np.mean(sim_fwhm >= 0.85)),
            },
            "real_v210_fwhm": {
                "mean": real_m_by_bin["all"]["real_fwhm_mean_arcsec"],
                "std": real_fwhm_std_all,
                "min": float(real_fwhm_bins.min()),
                "max": float(real_fwhm_bins.max()),
                "frac_ge_075": float(real_fwhm_frac[real_fwhm_bins >= 0.75].sum()),
                "frac_ge_080": float(real_fwhm_frac[real_fwhm_bins >= 0.80].sum()),
                "frac_ge_085": float(real_fwhm_frac[real_fwhm_bins >= 0.85].sum()),
                "frac_above_sim_max": float(real_fwhm_frac[real_fwhm_bins > sim_fwhm.max()].sum()),
            },
            "dark_rc2_sel_dens_arcmin2": {
                "median": float(np.median(sim_sel_dens_arcmin2)),
                "p10": float(np.percentile(sim_sel_dens_arcmin2, 10)),
                "p90": float(np.percentile(sim_sel_dens_arcmin2, 90)),
                "rel_std": float(sim_sel_dens_arcmin2.std() / sim_sel_dens_arcmin2.mean()),
            },
            "real_v210_sel_dens_arcmin2": {
                "median": float(np.median(real_dens_arcmin2)),
                "p10": float(np.percentile(real_dens_arcmin2, 10)),
                "p90": float(np.percentile(real_dens_arcmin2, 90)),
                "rel_std": float(real_dens_arcmin2.std() / real_dens_arcmin2.mean()),
                "frac_below_sim_p10": float(np.mean(real_dens_arcmin2 < np.percentile(sim_sel_dens_arcmin2, 10))),
                "frac_above_sim_p90": float(np.mean(real_dens_arcmin2 > np.percentile(sim_sel_dens_arcmin2, 90))),
            },
            "dark_rc2_depth_range": [float(sim_depth.min()), float(sim_depth.max())],
            "dark_rc2_det_density_range": [float(sim_det_dens.min()), float(sim_det_dens.max())],
            "seeing_strata_allocation": strata_rows,
            "top_60_real_cfis_target_tiles": candidate_tiles[:60],
        },
        "spatial_m_in_mocks": spatial_m_summary,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    return result
