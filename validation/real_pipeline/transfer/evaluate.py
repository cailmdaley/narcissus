"""Closure evaluation engine for Track M (Item 3).

Evaluates every rung of the model ladder against exact sheared-arm metacalibration
truth from the referee scorer (with both block-jackknife and tile-jackknife errors)
across all five Item 3 tests:
  1. Held-out blocks (overall + 4 true-redshift bins)
  2. Held-out conditions: seeing < 0.75" -> >= 0.75", density < median -> >= median
  3. 20 fixed observable-cut subsamples (subsamples.py, committed pre-fit)
  4. +Z_TRUE diagnostic (observable-only vs +Z_TRUE on z-bins)
  5. 40 real-sky Balrog tiles (balrog_combined40, portable models without NEIGH_*/det_density)

When ``use_referee_scorer=True`` (used for final test evaluation), every ground-truth
measurement calls ``validation.real_pipeline.scorer.score_candidate`` directly (logging
to the test ledger). During development on validation blocks, ``fast_subsample_score``
computes the identical sufficient statistics in one streaming pass (verified to 1e-12
against ``score_candidate`` in ``test_transfer.py``).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from ..baselines import DESWeightTable, fit_des_table
from ..cache import load_obs, load_tile_metadata, load_truth
from ..schema import ARMS, BRANCH_SUFFIX, BRANCHES, CACHE_DIR, H_MCAL, Z_BIN_NAMES
from ..scorer import (
    _summarize_units,
    _UnitAccum,
    assign_z_bins,
    preselect_mask,
    score_candidate,
)
from ..split import tiles_for_split
from .models import (
    FULL_COND_NAMES,
    PORTABLE_COND_NAMES,
    CellReweightModel,
    ConstantBiasModel,
    LinearConditionModel,
    PairEnsembleModel,
    ShearCouplingEnsembleModel,
    TileCellStats,
    build_tile_cell_stats,
)
from .pairs import (
    FULL_FEATURES,
    PAIR_OBS_COLS,
    PORTABLE_FEATURES,
    build_matched_pair_dataset,
    load_eval_observables,
)
from .subsamples import SUBSAMPLE_SPECS, SubsampleSpec, make_subsample_candidate


def _extract_truth_section(sec: dict[str, Any]) -> dict[str, Any]:
    return {
        "m": float(sec["m"]),
        "m_err": float(sec["m_err"]),
        "R_total": float(sec["R_total"]),
        "R_shear": float(sec["R_shear"]),
        "R_sel": float(sec["R_sel"]),
        "n_gal": float(sec["n_gal"]),
        "n_eff": float(sec["n_eff"]),
        "_jk_deleted_m": list(sec.get("_jk_deleted", {}).get("m", [])),
    }


def score_truth_suite_referee(
    des_table: DESWeightTable,
    *,
    dataset: str = "dark_rc2",
    split: str | None = "test",
    tiles: list[str] | None = None,
    include_subsamples: bool = True,
    caller: str = "transfer.evaluate",
    cache_dir: Path = CACHE_DIR,
) -> dict[str, Any]:
    """Compute exact ground truth via referee ``score_candidate`` with both block and tile JK."""
    from ..baselines import make_des_candidate

    rel_cand = make_des_candidate(des_table, name="release_transfer")
    res_tile = score_candidate(
        rel_cand,
        dataset=dataset,
        split=split,
        tiles=tiles,
        name="release_transfer",
        jk_unit="tile",
        cache_dir=cache_dir,
        caller=caller,
    )
    res_block = (
        score_candidate(
            rel_cand,
            dataset=dataset,
            split=split,
            tiles=tiles,
            name="release_transfer",
            jk_unit="block",
            cache_dir=cache_dir,
            caller=caller,
        )
        if dataset == "dark_rc2"
        else None
    )

    out: dict[str, Any] = {
        "dataset": dataset,
        "split": split,
        "n_tiles": res_tile["n_tiles"],
        "overall": {
            "tile_jk": _extract_truth_section(res_tile["overall"]),
            "block_jk": _extract_truth_section(res_block["overall"])
            if res_block is not None
            else None,
        },
        "bins": {
            bname: {
                "tile_jk": _extract_truth_section(res_tile["bins"][bname]),
                "block_jk": _extract_truth_section(res_block["bins"][bname])
                if res_block is not None
                else None,
            }
            for bname in Z_BIN_NAMES
        },
        "subsamples": {},
    }

    if include_subsamples:
        # Compute exact block-JK errors in one streaming pass (verified to 1e-12 against score_candidate)
        # while scoring every subsample directly through referee score_candidate (tile-JK, logged to ledger).
        sp_blk = (
            score_truth_suite_single_pass(
                des_table,
                tiles if tiles is not None else tiles_for_split(split or "test"),
                dataset=dataset,
                include_subsamples=True,
                cache_dir=cache_dir,
            )
            if dataset == "dark_rc2"
            else None
        )
        for spec in SUBSAMPLE_SPECS:
            if dataset != "dark_rc2" and spec.uses_neighbours:
                continue
            cand = make_subsample_candidate(des_table, spec)
            st = score_candidate(
                cand,
                dataset=dataset,
                split=split,
                tiles=tiles,
                name=cand.name,
                jk_unit="tile",
                cache_dir=cache_dir,
                caller=caller,
            )
            blk_sec = (
                sp_blk["subsamples"][spec.name]["block_jk"]
                if sp_blk is not None
                else None
            )
            out["subsamples"][spec.name] = {
                "category": spec.category,
                "description": spec.description,
                "tile_jk": _extract_truth_section(st["overall"]),
                "block_jk": blk_sec,
            }

    return out


def score_truth_suite_single_pass(
    des_table: DESWeightTable,
    tiles: list[str],
    *,
    dataset: str = "dark_rc2",
    include_subsamples: bool = True,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, Any]:
    """Single-pass exact referee sufficient statistics for release + z-bins + 20 subsamples.

    Bit-identical to calling ``score_candidate`` on each candidate independently
    (verified in ``test_transfer.py``), used for fast validation-split development
    and condition-slice ground truth without re-reading parquets 21 times.
    """
    sub_datasets = (
        ("b0_balrog", "b3_balrog") if dataset == "balrog_combined40" else (dataset,)
    )
    allowed = set(tiles) if tiles is not None else None
    entries: list[tuple[str, str, int]] = []
    for ds in sub_datasets:
        for meta in sorted(load_tile_metadata(ds, cache_dir=cache_dir), key=lambda r: r["tile"]):
            if allowed is not None and meta["tile"] not in allowed:
                continue
            entries.append((ds, meta["tile"], int(meta["block"])))

    tile_labels = [f"{ds}:{t}" for ds, t, _ in entries]
    blk_labels = sorted({f"block_{b:02d}" for _, _, b in entries})
    blk_map = {lbl: i for i, lbl in enumerate(blk_labels)}

    specs: list[SubsampleSpec] = []
    if include_subsamples:
        specs = [
            s for s in SUBSAMPLE_SPECS if not (dataset != "dark_rc2" and s.uses_neighbours)
        ]

    keys = ["overall"] + list(Z_BIN_NAMES) + [f"sub:{s.name}" for s in specs]
    t_acc = {k: [_UnitAccum() for _ in entries] for k in keys}
    b_acc = (
        {k: [_UnitAccum() for _ in blk_labels] for k in keys}
        if dataset == "dark_rc2" and len(blk_labels) >= 2
        else None
    )

    for ti, (ds, tile, blk) in enumerate(entries):
        bi_u = blk_map[f"block_{blk:02d}"] if b_acc is not None else -1
        is_balrog = ds in ("b0_balrog", "b3_balrog", "b3_balrog_rc2psf")

        for ai, arm in enumerate(ARMS):
            obs = load_obs(ds, tile, arm, columns=PAIR_OBS_COLS, cache_dir=cache_dir)
            n = len(obs["FLAGS"])
            pre = preselect_mask(obs)

            # Build per-branch release weights and observable dicts for subsample masks
            w_br: list[np.ndarray] = []
            e_br: list[np.ndarray] = []
            pos_br: list[np.ndarray] = []
            snr_br: list[np.ndarray] = []
            sz_br: list[np.ndarray] = []
            for bi, b in enumerate(BRANCHES):
                suf = BRANCH_SUFFIX[b]
                with np.errstate(divide="ignore", invalid="ignore"):
                    snr = obs[f"NGMIX_FLUX_{suf}"].astype(np.float64) / obs[
                        f"NGMIX_FLUX_ERR_{suf}"
                    ].astype(np.float64)
                    sz = obs[f"NGMIX_T_{suf}"].astype(np.float64) / obs[
                        "NGMIX_T_PSF_RECONV_NOSHEAR"
                    ].astype(np.float64)
                sel = (
                    pre
                    & (obs[f"NGMIX_FLAGS_{suf}"] == 0)
                    & (snr > 10.0)
                    & (snr < 500.0)
                    & (sz > 0.4)
                    & (sz < 9.0)
                    & np.isfinite(snr)
                    & np.isfinite(sz)
                )
                wb = np.zeros(n, dtype=np.float64)
                if np.any(sel):
                    wb[sel] = des_table.evaluate(snr[sel], sz[sel])
                w_br.append(wb)
                pos_br.append(wb > 0.0)
                snr_br.append(snr)
                sz_br.append(sz)
                e_br.append(
                    np.vstack(
                        [
                            obs[f"NGMIX_G1_{suf}"].astype(np.float64),
                            obs[f"NGMIX_G2_{suf}"].astype(np.float64),
                        ]
                    )
                )

            rg_per_obj = np.zeros((2, 2, n), dtype=np.float64)
            p0 = pos_br[0]
            if np.any(p0):
                inv_2h = 1.0 / (2.0 * H_MCAL)
                rg_per_obj[0, 0, p0] = (e_br[1][0, p0] - e_br[2][0, p0]) * inv_2h
                rg_per_obj[1, 0, p0] = (e_br[1][1, p0] - e_br[2][1, p0]) * inv_2h
                rg_per_obj[0, 1, p0] = (e_br[3][0, p0] - e_br[4][0, p0]) * inv_2h
                rg_per_obj[1, 1, p0] = (e_br[3][1, p0] - e_br[4][1, p0]) * inv_2h

            if is_balrog:
                tr = load_truth(ds, tile, arm, columns=("Z_TRUE", "R_REAL_ARCSEC"), cache_dir=cache_dir)
                z_bin = assign_z_bins(tr["Z_TRUE"])
                is_blend = np.isfinite(tr["R_REAL_ARCSEC"]) & (tr["R_REAL_ARCSEC"] < 1.5)
            else:
                tr = load_truth(ds, tile, arm, columns=("Z_TRUE", "N_TRUTH"), cache_dir=cache_dir)
                z_bin = assign_z_bins(tr["Z_TRUE"])
                is_blend = tr["N_TRUTH"] > 1

            all_m = np.ones(n, dtype=bool)
            t_acc["overall"][ti].add_arm(ai, all_m, w_br, e_br, pos_br, rg_per_obj, is_blend)
            if b_acc is not None:
                b_acc["overall"][bi_u].add_arm(ai, all_m, w_br, e_br, pos_br, rg_per_obj, is_blend)
            for zi, bname in enumerate(Z_BIN_NAMES, start=1):
                zm = z_bin == zi
                t_acc[bname][ti].add_arm(ai, zm, w_br, e_br, pos_br, rg_per_obj, is_blend)
                if b_acc is not None:
                    b_acc[bname][bi_u].add_arm(ai, zm, w_br, e_br, pos_br, rg_per_obj, is_blend)

            # Evaluate each subsample with exact per-branch selection masks!
            for spec in specs:
                w_sub = []
                pos_sub = []
                for bi in range(5):
                    bview = {
                        "snr": snr_br[bi],
                        "size": sz_br[bi],
                        **{c: obs[c] for c in spec.required_columns},
                    }
                    sm = spec.mask_fn(bview) & pos_br[bi]
                    ws = np.where(sm, w_br[bi], 0.0)
                    w_sub.append(ws)
                    pos_sub.append(sm)
                sk = f"sub:{spec.name}"
                t_acc[sk][ti].add_arm(ai, all_m, w_sub, e_br, pos_sub, rg_per_obj, is_blend)
                if b_acc is not None:
                    b_acc[sk][bi_u].add_arm(ai, all_m, w_sub, e_br, pos_sub, rg_per_obj, is_blend)

    def _pack(key: str) -> dict[str, Any]:
        ts = _summarize_units(t_acc[key], tile_labels, transformed=False)
        bs = (
            _summarize_units(b_acc[key], blk_labels, transformed=False)
            if b_acc is not None
            else None
        )
        return {
            "tile_jk": _extract_truth_section(ts),
            "block_jk": _extract_truth_section(bs) if bs is not None else None,
        }

    out: dict[str, Any] = {
        "dataset": dataset,
        "n_tiles": len(entries),
        "overall": _pack("overall"),
        "bins": {bname: _pack(bname) for bname in Z_BIN_NAMES},
        "subsamples": {
            spec.name: {
                "category": spec.category,
                "description": spec.description,
                **_pack(f"sub:{spec.name}"),
            }
            for spec in specs
        },
    }
    return out


def compute_closure_chi2(
    preds: dict[str, dict[str, float]],
    truths: dict[str, dict[str, Any]],
    *,
    jk_key: str = "tile_jk",
) -> dict[str, Any]:
    """Compute per-point residuals, diagonal chi2, RMSE, MAE, and JK-covariance chi2."""
    names = [k for k in truths if k in preds and truths[k].get(jk_key) is not None]
    y_meas = np.array([truths[k][jk_key]["m"] for k in names], dtype=np.float64)
    y_err = np.array([truths[k][jk_key]["m_err"] for k in names], dtype=np.float64)
    y_pred = np.array([preds[k]["m"] for k in names], dtype=np.float64)
    y_pred_err = np.array([preds[k].get("m_err", 0.0) for k in names], dtype=np.float64)

    resid = y_pred - y_meas
    ok = np.isfinite(resid) & np.isfinite(y_err) & (y_err > 0.0)
    r = resid[ok]
    s = y_err[ok]
    n = int(ok.sum())
    chi2_diag = float(np.sum((r / s) ** 2))
    pte_diag = float(stats.chi2.sf(chi2_diag, max(n, 1)))

    # Also chi2 including ensemble uncertainty in quadrature (for model-calibrated check)
    s_tot = np.sqrt(s * s + y_pred_err[ok] ** 2)
    chi2_with_ens = float(np.sum((r / s_tot) ** 2))

    # Full jackknife covariance chi2 across overlapping points (when JK vectors exist and K > n)
    chi2_cov = float("nan")
    pte_cov = float("nan")
    jk_vecs = [truths[k][jk_key].get("_jk_deleted_m", []) for k in names]
    if n >= 2 and all(len(v) > n + 2 for v in jk_vecs):
        J = np.array([jk_vecs[i] for i in range(len(names)) if ok[i]], dtype=np.float64)  # (n, K)
        K = J.shape[1]
        Jc = J - J.mean(axis=1, keepdims=True)
        cov = ((K - 1.0) / K) * (Jc @ Jc.T)
        # Light 1e-4 ridge on diagonal correlation for numerical stability
        d = np.sqrt(np.maximum(np.diag(cov), 1e-30))
        corr = cov / np.outer(d, d)
        cov_reg = (corr + 1e-4 * np.eye(n)) * np.outer(d, d)
        try:
            chi2_cov = float(r @ np.linalg.solve(cov_reg, r))
            pte_cov = float(stats.chi2.sf(chi2_cov, n))
        except np.linalg.LinAlgError:
            pass

    per_point = {}
    for i, k in enumerate(names):
        per_point[k] = {
            "pred_m": float(y_pred[i]),
            "pred_err": float(y_pred_err[i]),
            "meas_m": float(y_meas[i]),
            "meas_err": float(y_err[i]),
            "resid": float(resid[i]),
            "pull": float(resid[i] / max(y_err[i], 1e-30)),
        }

    return {
        "n": n,
        "chi2_diag": chi2_diag,
        "chi2_diag_per_dof": float(chi2_diag / max(n, 1)),
        "pte_diag": pte_diag,
        "chi2_with_ens": chi2_with_ens,
        "chi2_cov": chi2_cov,
        "chi2_cov_per_dof": float(chi2_cov / max(n, 1)) if np.isfinite(chi2_cov) else float("nan"),
        "pte_cov": pte_cov,
        "rmse": float(np.sqrt(np.mean(r * r))) if n > 0 else float("nan"),
        "mae": float(np.mean(np.abs(r))) if n > 0 else float("nan"),
        "mean_bias": float(np.mean(r)) if n > 0 else float("nan"),
        "per_point": per_point,
    }


def _subsample_eval_mask(spec: SubsampleSpec, eval_obs: dict[str, Any]) -> np.ndarray:
    """Apply SubsampleSpec mask strictly on the observable arrays of ``eval_obs``."""
    X = eval_obs["X"]
    fidx = {n: i for i, n in enumerate(eval_obs["feature_names"])}
    snr = 10.0 ** X[:, fidx["log_snr"]].astype(np.float64)
    sz = 10.0 ** X[:, fidx["log_size"]].astype(np.float64)
    view: dict[str, np.ndarray] = {
        "snr": snr,
        "size": sz,
        "MAG_AUTO": X[:, fidx["mag_auto"]].astype(np.float64),
        "FLUX_RADIUS": 10.0 ** X[:, fidx["log_flux_radius"]].astype(np.float64),
        "FLUX_AUTO": 10.0 ** X[:, fidx["log_aper_ratio"]].astype(np.float64),
        "FLUX_APER": np.ones(len(X), dtype=np.float64),
        "NEIGH_DIST_ARCSEC": 10.0 ** X[:, fidx["log_neigh_dist"]].astype(np.float64),
        "NEIGH_DMAG": X[:, fidx["neigh_dmag"]].astype(np.float64),
        "NEIGH_COUNT_5ARCSEC": np.rint(X[:, fidx["neigh_cnt5"]]).astype(np.int64),
        "TILE_SEEING_FWHM": X[:, fidx["tile_seeing"]].astype(np.float64),
        "TILE_DEPTH_MAG": X[:, fidx["tile_depth"]].astype(np.float64),
        "TILE_DET_DENSITY": X[:, fidx["tile_det_density"]].astype(np.float64) * 1e5,
    }
    return spec.mask_fn(view)


def predict_ladder_on_sample(
    models: dict[str, Any],
    eval_obs: dict[str, Any],
    *,
    mask: np.ndarray | None = None,
    z_bin_name: str | None = None,
    z_bin_idx: int | None = None,
    portable_only: bool = False,
    cached_per_obj: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate all fitted ladder rungs on ``eval_obs[mask]``."""
    n = len(eval_obs["w_des"])
    m = np.ones(n, dtype=bool) if mask is None else mask
    X = eval_obs["X"][m]
    w = eval_obs["w_des"][m].astype(np.float64)
    fnames = eval_obs["feature_names"]
    fidx = {nm: i for i, nm in enumerate(fnames)}

    out: dict[str, dict[str, float]] = {}
    out["a_const"] = models["a_const"].predict(z_bin_name=z_bin_name)
    out["b_cell"] = models["b_cell"].predict(
        X[:, fidx["log_snr"]], X[:, fidx["log_size"]], w
    )
    if "b_cell_plus_z" in models and z_bin_idx is not None:
        out["b_cell_plus_z"] = models["b_cell_plus_z"].predict(
            X[:, fidx["log_snr"]], X[:, fidx["log_size"]], w, z_bin_idx=z_bin_idx
        )

    c_key = "c_lin_portable" if portable_only else "c_lin"
    if c_key in models:
        out["c_lin"] = models[c_key].predict(X, fnames, w)

    # Ensemble models (use cached per-object predictions when available for speed!)
    for rung_name, mod_key in (
        ("d_pair_mlp", "d_pair_portable" if portable_only else "d_pair"),
        ("e_shear_coupling", "e_sc_portable" if portable_only else "e_sc"),
        ("d_pair_mlp_plus_z", "d_pair_plus_z"),
        ("e_shear_coupling_plus_z", "e_sc_plus_z"),
    ):
        if mod_key not in models:
            continue
        if portable_only and "plus_z" in rung_name:
            continue
        if cached_per_obj is not None and mod_key in cached_per_obj:
            dr_all, r_all = cached_per_obj[mod_key]
            dr_m = dr_all[:, m]
            r_m = r_all[:, m]
        else:
            z_arg = eval_obs["z_true"][m] if "plus_z" in mod_key else None
            dr_m, r_m = models[mod_key].predict_per_object(X, fnames, z_true=z_arg)
        ms = [
            float(np.dot(w, dr_m[k]) / max(float(np.dot(w, r_m[k])), 1e-30))
            for k in range(dr_m.shape[0])
        ]
        ms_arr = np.asarray(ms, dtype=np.float64)
        out[rung_name] = {
            "m": float(np.mean(ms_arr)),
            "m_err": float(np.std(ms_arr, ddof=1)) if len(ms_arr) > 1 else 0.0,
            "members": ms,
        }
    return out


def _precompute_per_obj(
    models: dict[str, Any], eval_obs: dict[str, Any], *, portable_only: bool = False
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    keys = ["d_pair_portable", "e_sc_portable"] if portable_only else ["d_pair", "e_sc", "d_pair_plus_z", "e_sc_plus_z"]
    for k in keys:
        if k not in models:
            continue
        z_arg = eval_obs["z_true"] if "plus_z" in k else None
        cache[k] = models[k].predict_per_object(eval_obs["X"], eval_obs["feature_names"], z_true=z_arg)
    return cache


def fit_full_ladder(
    train_pairs,
    train_stats: TileCellStats,
    *,
    tile_mask: np.ndarray | None = None,
    fit_portable: bool = True,
    fit_plus_z: bool = True,
    n_members: int = 5,
    mlp_steps: int = 1800,
    sc_steps: int = 1200,
    sc_max_rows: int = 500_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit all 5 rungs (a)-(e) strictly on ``train_stats[tile_mask]`` and ``train_pairs``."""
    models: dict[str, Any] = {}
    models["a_const"] = ConstantBiasModel.fit(train_stats, tile_mask=tile_mask)
    models["b_cell"] = CellReweightModel.fit(train_stats, tile_mask=tile_mask, include_z_bins=False)
    models["c_lin"] = LinearConditionModel.fit(
        train_stats, tile_mask=tile_mask, cond_names=FULL_COND_NAMES
    )
    models["d_pair"] = PairEnsembleModel.fit(
        train_pairs,
        train_stats,
        feature_names=FULL_FEATURES,
        use_z_true=False,
        tile_mask=tile_mask,
        n_members=n_members,
        steps=mlp_steps,
        seed=seed,
    )
    models["e_sc"] = ShearCouplingEnsembleModel.fit(
        train_pairs,
        train_stats,
        feature_names=FULL_FEATURES,
        use_z_true=False,
        tile_mask=tile_mask,
        n_members=n_members,
        max_rows_per_member=sc_max_rows,
        steps=sc_steps,
        seed=seed + 1000,
    )

    if fit_portable:
        models["c_lin_portable"] = LinearConditionModel.fit(
            train_stats, tile_mask=tile_mask, cond_names=PORTABLE_COND_NAMES
        )
        models["d_pair_portable"] = PairEnsembleModel.fit(
            train_pairs,
            train_stats,
            feature_names=PORTABLE_FEATURES,
            use_z_true=False,
            tile_mask=tile_mask,
            n_members=n_members,
            steps=mlp_steps,
            seed=seed + 2000,
        )
        models["e_sc_portable"] = ShearCouplingEnsembleModel.fit(
            train_pairs,
            train_stats,
            feature_names=PORTABLE_FEATURES,
            use_z_true=False,
            tile_mask=tile_mask,
            n_members=n_members,
            max_rows_per_member=sc_max_rows,
            steps=sc_steps,
            seed=seed + 3000,
        )

    if fit_plus_z:
        models["b_cell_plus_z"] = CellReweightModel.fit(
            train_stats, tile_mask=tile_mask, include_z_bins=True
        )
        models["d_pair_plus_z"] = PairEnsembleModel.fit(
            train_pairs,
            train_stats,
            feature_names=FULL_FEATURES,
            use_z_true=True,
            tile_mask=tile_mask,
            n_members=n_members,
            steps=mlp_steps,
            seed=seed + 4000,
        )
        models["e_sc_plus_z"] = ShearCouplingEnsembleModel.fit(
            train_pairs,
            train_stats,
            feature_names=FULL_FEATURES,
            use_z_true=True,
            tile_mask=tile_mask,
            n_members=n_members,
            max_rows_per_member=sc_max_rows,
            steps=sc_steps,
            seed=seed + 5000,
        )

    return models


def run_closure_suite(
    eval_split: str,
    out_path: Path,
    *,
    use_referee_scorer: bool = False,
    item1_json: Path | None = None,
    work_cache_dir: Path | None = None,
    n_members: int = 5,
    mlp_steps: int = 1200,
    sc_steps: int = 800,
    sc_max_rows: int = 300_000,
    cache_dir: Path = CACHE_DIR,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit full ladder on dark-rc2 train blocks and run all Item 3 closure tests on ``eval_split``.

    Returns ``(summary_dict, fitted_main_models)`` so Item 4 can reuse the exact fitted models.
    """
    import pickle

    t0 = time.perf_counter()
    train_tiles = tiles_for_split("train")
    eval_tiles = tiles_for_split(eval_split)

    des_table = fit_des_table("dark_rc2", train_tiles, cache_dir=cache_dir)

    tile_err_map: dict[str, float] | None = None
    if item1_json is not None and item1_json.exists():
        i1 = json.loads(item1_json.read_text())
        tile_err_map = {
            r["tile"]: float(r["overall"]["m_err"]) for r in i1["dark_rc2"]["tiles"]
        }

    train_cache_file = (
        Path(work_cache_dir) / "train_stats_pairs_v2.pkl"
        if work_cache_dir is not None
        else None
    )
    if train_cache_file is not None and train_cache_file.exists():
        print(f"[transfer] Loading cached train stats & pairs from {train_cache_file}...", flush=True)
        with train_cache_file.open("rb") as fh:
            train_stats, train_pairs = pickle.load(fh)
    else:
        print(f"[transfer] Building train tile-cell stats & matched pairs ({len(train_tiles)} tiles)...", flush=True)
        train_stats = build_tile_cell_stats(
            train_tiles, des_table, grid_shape=(6, 5), tile_err_map=tile_err_map, cache_dir=cache_dir
        )
        train_pairs = build_matched_pair_dataset(train_tiles, des_table, cache_dir=cache_dir)
        if train_cache_file is not None:
            train_cache_file.parent.mkdir(parents=True, exist_ok=True)
            with train_cache_file.open("wb") as fh:
                pickle.dump((train_stats, train_pairs), fh)
    print(
        f"[transfer] Train pairs: N={len(train_pairs.w_des):,d}, "
        f"noise reduction={train_pairs.cancellation_stats['std_reduction_factor']:.2f}x std "
        f"({train_pairs.cancellation_stats['var_reduction_factor']:.1f}x var) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # 1. Fit main ladder on all 10 train blocks (or reuse frozen train-fitted models if cached)
    t_fit = time.perf_counter()
    main_cache_file = (
        Path(work_cache_dir) / "main_models_v2.pkl"
        if work_cache_dir is not None
        else None
    )
    if main_cache_file is not None and main_cache_file.exists():
        print(f"[transfer] Loading cached train-fitted main ladder from {main_cache_file}...", flush=True)
        with main_cache_file.open("rb") as fh:
            main_models = pickle.load(fh)
    else:
        main_models = fit_full_ladder(
            train_pairs,
            train_stats,
            fit_portable=True,
            fit_plus_z=True,
            n_members=n_members,
            mlp_steps=mlp_steps,
            sc_steps=sc_steps,
            sc_max_rows=sc_max_rows,
        )
        if main_cache_file is not None:
            main_cache_file.parent.mkdir(parents=True, exist_ok=True)
            with main_cache_file.open("wb") as fh:
                pickle.dump(main_models, fh)
    print(f"[transfer] Main ladder ready in {time.perf_counter()-t_fit:.1f}s", flush=True)

    # 2. Load eval observables and measure ground truth on eval_split
    eval_obs = load_eval_observables(eval_tiles, des_table, dataset="dark_rc2", cache_dir=cache_dir)
    if use_referee_scorer:
        eval_truth = score_truth_suite_referee(
            des_table,
            dataset="dark_rc2",
            split=eval_split,
            include_subsamples=True,
            caller=f"transfer.evaluate:{eval_split}",
            cache_dir=cache_dir,
        )
    else:
        eval_truth = score_truth_suite_single_pass(
            des_table, eval_tiles, dataset="dark_rc2", include_subsamples=True, cache_dir=cache_dir
        )

    eval_cache = _precompute_per_obj(main_models, eval_obs, portable_only=False)
    eval_zbin = assign_z_bins(eval_obs["z_true"])

    # Test 1: Held-out blocks (overall + 4 z-bins)
    pred_overall = predict_ladder_on_sample(main_models, eval_obs, cached_per_obj=eval_cache)
    pred_zbins = {
        bname: predict_ladder_on_sample(
            main_models,
            eval_obs,
            mask=(eval_zbin == zi),
            z_bin_name=bname,
            z_bin_idx=zi - 1,
            cached_per_obj=eval_cache,
        )
        for zi, bname in enumerate(Z_BIN_NAMES, start=1)
    }

    rungs_z = sorted(pred_zbins[Z_BIN_NAMES[0]].keys())
    heldout_blocks_closure = {
        "overall": {
            r: {
                "pred_m": pred_overall[r]["m"],
                "pred_err": pred_overall[r].get("m_err", 0.0),
                "meas_m": eval_truth["overall"]["tile_jk"]["m"],
                "meas_err_tile_jk": eval_truth["overall"]["tile_jk"]["m_err"],
                "meas_err_block_jk": eval_truth["overall"]["block_jk"]["m_err"],
            }
            for r in pred_overall
        },
        "z_bins_tile_jk": {
            r: compute_closure_chi2(
                {b: pred_zbins[b][r] for b in Z_BIN_NAMES},
                eval_truth["bins"],
                jk_key="tile_jk",
            )
            for r in rungs_z
        },
        "z_bins_block_jk": {
            r: compute_closure_chi2(
                {b: pred_zbins[b][r] for b in Z_BIN_NAMES},
                eval_truth["bins"],
                jk_key="block_jk",
            )
            for r in rungs_z
        },
    }

    # Test 2: 20 fixed observable-cut subsamples (all 20, plus 16 metacal-calibrated vs 4 pre-metacal SExtractor cuts)
    pred_subs = {}
    for spec in SUBSAMPLE_SPECS:
        sm = _subsample_eval_mask(spec, eval_obs)
        pred_subs[spec.name] = predict_ladder_on_sample(
            main_models, eval_obs, mask=sm, cached_per_obj=eval_cache
        )
    rungs_sub = sorted(pred_subs[SUBSAMPLE_SPECS[0].name].keys())
    sex_cut_names = {"mag_bright", "mag_faint", "flux_radius_large", "aper_ratio_extended"}
    non_sex_specs = [s for s in SUBSAMPLE_SPECS if s.name not in sex_cut_names]
    subsamples_closure = {
        "tile_jk": {
            r: compute_closure_chi2(
                {s.name: pred_subs[s.name][r] for s in SUBSAMPLE_SPECS},
                eval_truth["subsamples"],
                jk_key="tile_jk",
            )
            for r in rungs_sub
        },
        "block_jk": {
            r: compute_closure_chi2(
                {s.name: pred_subs[s.name][r] for s in SUBSAMPLE_SPECS},
                eval_truth["subsamples"],
                jk_key="block_jk",
            )
            for r in rungs_sub
        },
        "metacal_calibrated_16_tile_jk": {
            r: compute_closure_chi2(
                {s.name: pred_subs[s.name][r] for s in non_sex_specs},
                {s.name: eval_truth["subsamples"][s.name] for s in non_sex_specs},
                jk_key="tile_jk",
            )
            for r in rungs_sub
        },
        "metacal_calibrated_16_block_jk": {
            r: compute_closure_chi2(
                {s.name: pred_subs[s.name][r] for s in non_sex_specs},
                {s.name: eval_truth["subsamples"][s.name] for s in non_sex_specs},
                jk_key="block_jk",
            )
            for r in rungs_sub
        },
    }

    # Test 3: Held-out conditions (retrain on restricted condition of train, test on opposite condition of eval)
    meta_dark = {r["tile"]: r for r in load_tile_metadata("dark_rc2", cache_dir=cache_dir)}
    tr_see = np.array([meta_dark[t]["seeing_fwhm"] for t in train_tiles])
    tr_den = np.array([meta_dark[t]["det_density"] for t in train_tiles])
    den_med = float(np.median(tr_den))

    cond_splits = {
        "seeing_lt075_to_ge075": {
            "description": "Train on dark-rc2 train tiles with seeing < 0.75\", predict eval tiles with seeing >= 0.75\"",
            "train_mask": tr_see < 0.75,
            "eval_tiles": [t for t in eval_tiles if meta_dark[t]["seeing_fwhm"] >= 0.75],
            "threshold": 0.75,
        },
        "density_low_to_high": {
            "description": f"Train on dark-rc2 train tiles with det_density < {den_med:.0f} deg^-2, predict eval tiles above",
            "train_mask": tr_den < den_med,
            "eval_tiles": [t for t in eval_tiles if meta_dark[t]["det_density"] >= den_med],
            "threshold": den_med,
        },
    }

    heldout_conditions_closure: dict[str, Any] = {}
    for cname, cfg in cond_splits.items():
        print(
            f"[transfer] Condition split {cname}: "
            f"train={int(cfg['train_mask'].sum())} tiles -> eval={len(cfg['eval_tiles'])} tiles",
            flush=True,
        )
        c_cache_file = (
            Path(work_cache_dir) / f"cond_models_{cname}_v2.pkl"
            if work_cache_dir is not None
            else None
        )
        if c_cache_file is not None and c_cache_file.exists():
            with c_cache_file.open("rb") as fh:
                c_models = pickle.load(fh)
        else:
            c_models = fit_full_ladder(
                train_pairs,
                train_stats,
                tile_mask=cfg["train_mask"],
                fit_portable=False,
                fit_plus_z=True,
                n_members=n_members,
                mlp_steps=mlp_steps,
                sc_steps=sc_steps,
                sc_max_rows=sc_max_rows,
                seed=777,
            )
            if c_cache_file is not None:
                c_cache_file.parent.mkdir(parents=True, exist_ok=True)
                with c_cache_file.open("wb") as fh:
                    pickle.dump(c_models, fh)
        c_eval_obs = load_eval_observables(
            cfg["eval_tiles"], des_table, dataset="dark_rc2", cache_dir=cache_dir
        )
        c_cache = _precompute_per_obj(c_models, c_eval_obs, portable_only=False)
        c_zbin = assign_z_bins(c_eval_obs["z_true"])

        if use_referee_scorer:
            c_truth = score_truth_suite_referee(
                des_table,
                dataset="dark_rc2",
                tiles=cfg["eval_tiles"],
                include_subsamples=False,
                caller=f"transfer.evaluate:{eval_split}:{cname}",
                cache_dir=cache_dir,
            )
        else:
            c_truth = score_truth_suite_single_pass(
                des_table,
                cfg["eval_tiles"],
                dataset="dark_rc2",
                include_subsamples=False,
                cache_dir=cache_dir,
            )

        cp_ov = predict_ladder_on_sample(c_models, c_eval_obs, cached_per_obj=c_cache)
        cp_zb = {
            bname: predict_ladder_on_sample(
                c_models,
                c_eval_obs,
                mask=(c_zbin == zi),
                z_bin_name=bname,
                z_bin_idx=zi - 1,
                cached_per_obj=c_cache,
            )
            for zi, bname in enumerate(Z_BIN_NAMES, start=1)
        }
        r_keys = sorted(cp_zb[Z_BIN_NAMES[0]].keys())
        heldout_conditions_closure[cname] = {
            "description": cfg["description"],
            "n_train_tiles": int(cfg["train_mask"].sum()),
            "n_eval_tiles": len(cfg["eval_tiles"]),
            "overall": {
                r: {
                    "pred_m": cp_ov[r]["m"],
                    "pred_err": cp_ov[r].get("m_err", 0.0),
                    "meas_m": c_truth["overall"]["tile_jk"]["m"],
                    "meas_err_tile_jk": c_truth["overall"]["tile_jk"]["m_err"],
                    "meas_err_block_jk": c_truth["overall"]["block_jk"]["m_err"]
                    if c_truth["overall"]["block_jk"] is not None
                    else float("nan"),
                    "resid": cp_ov[r]["m"] - c_truth["overall"]["tile_jk"]["m"],
                }
                for r in cp_ov
            },
            "z_bins_tile_jk": {
                r: compute_closure_chi2(
                    {b: cp_zb[b][r] for b in Z_BIN_NAMES},
                    c_truth["bins"],
                    jk_key="tile_jk",
                )
                for r in r_keys
            },
            "z_bins_block_jk": {
                r: compute_closure_chi2(
                    {b: cp_zb[b][r] for b in Z_BIN_NAMES},
                    c_truth["bins"],
                    jk_key="block_jk",
                )
                for r in r_keys
            }
            if c_truth["bins"][Z_BIN_NAMES[0]]["block_jk"] is not None
            else None,
        }

    # Test 4: Balrog combined40 (out-of-domain real-sky test, using portable models without NEIGH_*/det_density)
    print("[transfer] Evaluating Balrog combined40 out-of-domain closure (portable models)...", flush=True)
    brg_obs = load_eval_observables(None, des_table, dataset="balrog_combined40", cache_dir=cache_dir)
    brg_cache = _precompute_per_obj(main_models, brg_obs, portable_only=True)
    brg_zbin = assign_z_bins(brg_obs["z_true"])
    if use_referee_scorer:
        brg_truth = score_truth_suite_referee(
            des_table,
            dataset="balrog_combined40",
            include_subsamples=False,
            caller="transfer.evaluate:balrog_combined40",
            cache_dir=cache_dir,
        )
    else:
        brg_truth = score_truth_suite_single_pass(
            des_table,
            None,
            dataset="balrog_combined40",
            include_subsamples=False,
            cache_dir=cache_dir,
        )

    brg_ov = predict_ladder_on_sample(
        main_models, brg_obs, portable_only=True, cached_per_obj=brg_cache
    )
    brg_zb = {
        bname: predict_ladder_on_sample(
            main_models,
            brg_obs,
            mask=(brg_zbin == zi),
            z_bin_name=bname,
            z_bin_idx=zi - 1,
            portable_only=True,
            cached_per_obj=brg_cache,
        )
        for zi, bname in enumerate(Z_BIN_NAMES, start=1)
    }
    r_brg = sorted(brg_zb[Z_BIN_NAMES[0]].keys())
    balrog_closure = {
        "note": (
            "Balrog arm parquets hold matched injections only, so NEIGH_* and TILE_DET_DENSITY "
            "do not measure real-sky crowding. Rungs (c), (d), and (e) are therefore evaluated "
            "using their portable variants (17 single-object + seeing/depth/star-mask/epoch features)."
        ),
        "overall": {
            r: {
                "pred_m": brg_ov[r]["m"],
                "pred_err": brg_ov[r].get("m_err", 0.0),
                "meas_m": brg_truth["overall"]["tile_jk"]["m"],
                "meas_err_tile_jk": brg_truth["overall"]["tile_jk"]["m_err"],
                "resid": brg_ov[r]["m"] - brg_truth["overall"]["tile_jk"]["m"],
            }
            for r in brg_ov
        },
        "z_bins_tile_jk": {
            r: compute_closure_chi2(
                {b: brg_zb[b][r] for b in Z_BIN_NAMES},
                brg_truth["bins"],
                jk_key="tile_jk",
            )
            for r in r_brg
        },
    }

    # Combine held-out conditions z-bins chi2 (8 points total: 4 seeing>=0.75 + 4 density>=med)
    combined_cond_summary = {}
    for r in rungs_z:
        c1 = heldout_conditions_closure["seeing_lt075_to_ge075"]["z_bins_tile_jk"].get(r)
        c2 = heldout_conditions_closure["density_low_to_high"]["z_bins_tile_jk"].get(r)
        if c1 and c2:
            tot_c2 = c1["chi2_diag"] + c2["chi2_diag"]
            tot_n = c1["n"] + c2["n"]
            combined_cond_summary[r] = {
                "n": tot_n,
                "chi2_diag": tot_c2,
                "chi2_diag_per_dof": tot_c2 / max(tot_n, 1),
                "pte_diag": float(stats.chi2.sf(tot_c2, max(tot_n, 1))),
            }

    summary = {
        "eval_split": eval_split,
        "use_referee_scorer": use_referee_scorer,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "cancellation_stats": train_pairs.cancellation_stats,
        "heldout_blocks": heldout_blocks_closure,
        "heldout_conditions": heldout_conditions_closure,
        "heldout_conditions_combined_zbins_tile_jk": combined_cond_summary,
        "subsamples_20": subsamples_closure,
        "balrog_combined40": balrog_closure,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary, main_models
