"""Rung 6: Full-scale blend identification and |m|-vs-information frontier.

Trains HistGradientBoostingClassifier models on all 200 dark-rc2 train tiles
(strictly allowlisted observable features, never truth or redshift) to predict
unrecognised blends (N_TRUTH > 1), evaluates ROC AUC and blend-removal curves
across feature ablations on held-out val (and optionally test) blocks, and
measures the exact sheared-arm (|m|, I/I_release) frontier of blend-score cuts
and smooth down-weights against raised S/N and size cuts.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from ..baselines import DESWeightTable, fit_des_table, make_des_candidate
from ..cache import load_obs, load_truth
from ..schema import ARMS, CACHE_DIR, H_MCAL
from ..scorer import (
    compare_candidates,
    metacal_select,
    preselect_mask,
    score_candidate,
    strip_jk,
)
from ..split import tiles_for_split
from .features import (
    FEATURE_SETS,
    build_branch_view,
    extract_features,
    required_columns_for,
)

# Columns needed from obs/ to build ALL_OBS on NOSHEAR plus metacal R_g.
_LOAD_OBS_COLS: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            "FLAGS",
            "PRIMARY",
            "MASK_4_Stars",
            "N_EPOCH",
            "MAG_AUTO",
            "MAGERR_AUTO",
            "MAG_WIN",
            "FLUX_AUTO",
            "FLUX_APER",
            "FLUX_RADIUS",
            "SNR_WIN",
            "FWHM_IMAGE",
            "NGMIX_MCAL_TYPES_FAIL",
            "NGMIX_N_EPOCH",
            "NGMIX_N_EPOCH_FAILED",
            "NGMIX_N_EPOCH_INTERP",
            "NGMIX_NEIGHBOUR_FLAG",
            "NGMIX_MIN_DIST_INTERP",
            "NGMIX_MIN_DIST_NOISEFILL",
            "NGMIX_G1_PSF_ORIG_NOSHEAR",
            "NGMIX_G2_PSF_ORIG_NOSHEAR",
            "NGMIX_T_PSF_ORIG_NOSHEAR",
            "NGMIX_T_PSF_RECONV_NOSHEAR",
            "NGMIX_G1_NOSHEAR",
            "NGMIX_G2_NOSHEAR",
            "NGMIX_G1_1P",
            "NGMIX_G1_1M",
            "NGMIX_G2_2P",
            "NGMIX_G2_2M",
            "NGMIX_G1_ERR_NOSHEAR",
            "NGMIX_G2_ERR_NOSHEAR",
            "NGMIX_FLAGS_NOSHEAR",
            "NGMIX_T_NOSHEAR",
            "NGMIX_T_ERR_NOSHEAR",
            "NGMIX_FLUX_NOSHEAR",
            "NGMIX_FLUX_ERR_NOSHEAR",
            "NEIGH_DIST_ARCSEC",
            "NEIGH_DMAG",
            "NEIGH_COUNT_2ARCSEC",
            "NEIGH_COUNT_5ARCSEC",
            "TILE_SEEING_FWHM",
            "TILE_DEPTH_MAG",
            "TILE_DET_DENSITY",
        )
    )
)


def load_tabular_split(
    split: str,
    *,
    cache_dir: Path = CACHE_DIR,
    balance_arms: bool = True,
) -> dict[str, np.ndarray]:
    """Load selected NOSHEAR galaxies for ``split`` with all_obs features + truth targets.

    When ``balance_arms=True``, streams all 4 arms and keeps rows with
    ``row_idx % 4 == arm_idx`` so every unique galaxy enters roughly once with
    exact shear-sign symmetry across ``1p2z, 1m2z, 1z2p, 1z2m``.
    """
    tiles = tiles_for_split(split)
    x_chunks: list[np.ndarray] = []
    blend_chunks: list[np.ndarray] = []
    bright_blend_chunks: list[np.ndarray] = []
    rg_chunks: list[np.ndarray] = []
    e2_chunks: list[np.ndarray] = []
    z_chunks: list[np.ndarray] = []

    arms_to_read = ARMS if balance_arms else ("1p2z",)
    for tile in tiles:
        for ai, arm in enumerate(arms_to_read):
            obs = load_obs("dark_rc2", tile, arm, columns=_LOAD_OBS_COLS, cache_dir=cache_dir)
            bview = build_branch_view(obs, "NOSHEAR")
            sel = preselect_mask(bview) & metacal_select(bview)
            if balance_arms:
                idx_mod = (np.arange(len(sel)) & 3) == ai
                sel = sel & idx_mod
            if not np.any(sel):
                continue

            tru = load_truth(
                "dark_rc2",
                tile,
                arm,
                columns=("N_TRUTH", "FLUX_FRAC", "Z_TRUE"),
                cache_dir=cache_dir,
            )
            x_mat = extract_features(bview, "all_obs", mask=sel)
            n_tr = tru["N_TRUTH"][sel]
            ff = tru["FLUX_FRAC"][sel]
            is_bl = (n_tr > 1).astype(np.uint8)
            is_br = ((n_tr > 1) & np.isfinite(ff) & (ff < 0.8)).astype(np.uint8)

            g1 = obs["NGMIX_G1_NOSHEAR"][sel].astype(np.float64)
            g2 = obs["NGMIX_G2_NOSHEAR"][sel].astype(np.float64)
            r11 = (
                obs["NGMIX_G1_1P"][sel].astype(np.float64)
                - obs["NGMIX_G1_1M"][sel].astype(np.float64)
            ) / (2.0 * H_MCAL)
            r22 = (
                obs["NGMIX_G2_2P"][sel].astype(np.float64)
                - obs["NGMIX_G2_2M"][sel].astype(np.float64)
            ) / (2.0 * H_MCAL)
            rg = (0.5 * (r11 + r22)).astype(np.float32)
            e2 = (0.5 * (g1 * g1 + g2 * g2)).astype(np.float32)

            x_chunks.append(x_mat)
            blend_chunks.append(is_bl)
            bright_blend_chunks.append(is_br)
            rg_chunks.append(rg)
            e2_chunks.append(e2)
            z_chunks.append(tru["Z_TRUE"][sel].astype(np.float32))

    return {
        "X_all_obs": np.vstack(x_chunks),
        "is_blend": np.concatenate(blend_chunks),
        "is_bright_blend": np.concatenate(bright_blend_chunks),
        "Rg": np.concatenate(rg_chunks),
        "e2": np.concatenate(e2_chunks),
        "z_true": np.concatenate(z_chunks),
    }


def _col_indices(feature_set: str) -> np.ndarray:
    all_names = FEATURE_SETS["all_obs"]
    return np.array([all_names.index(n) for n in FEATURE_SETS[feature_set]], dtype=np.int64)


def fit_blend_classifiers(
    train_data: Mapping[str, np.ndarray],
    val_data: Mapping[str, np.ndarray],
    *,
    feature_sets: tuple[str, ...] = (
        "all_obs",
        "all_obs_noneigh",
        "ngmix_branch",
        "snr_size",
        "neigh_flags",
    ),
    max_iter: int = 200,
    max_leaf_nodes: int = 63,
    min_samples_leaf: int = 200,
    seed: int = 42,
) -> tuple[dict[str, HistGradientBoostingClassifier], dict[str, Any]]:
    """Fit blend classifiers across feature ablations on train and evaluate AUC on val."""
    y_tr = train_data["is_blend"]
    y_va = val_data["is_blend"]
    y_va_br = val_data["is_bright_blend"]

    models: dict[str, HistGradientBoostingClassifier] = {}
    metrics: dict[str, Any] = {
        "n_train": len(y_tr),
        "n_val": len(y_va),
        "train_blend_frac": float(y_tr.mean()),
        "val_blend_frac": float(y_va.mean()),
        "val_bright_blend_frac": float(y_va_br.mean()),
        "ablations": {},
    }

    cut_fracs = (0.05, 0.10, 0.20, 0.30, 0.40)

    for fs in feature_sets:
        idx = _col_indices(fs)
        clf = HistGradientBoostingClassifier(
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            learning_rate=0.05,
            l2_regularization=1.0,
            random_state=seed,
        )
        clf.fit(train_data["X_all_obs"][:, idx], y_tr)
        p_va = clf.predict_proba(val_data["X_all_obs"][:, idx])[:, 1]
        auc_all = float(roc_auc_score(y_va, p_va))
        auc_bright = float(roc_auc_score(y_va_br, p_va))

        # Removal curve: cutting the top f fraction of scores removes what fraction of blends?
        order = np.argsort(p_va)[::-1]
        y_ord = y_va[order]
        yb_ord = y_va_br[order]
        tot_b = max(float(y_va.sum()), 1.0)
        tot_br = max(float(y_va_br.sum()), 1.0)
        removal: dict[str, dict[str, float]] = {}
        thresholds: dict[str, float] = {}
        for f in cut_fracs:
            k = round(f * len(p_va))
            thr = float(p_va[order[k]]) if k < len(p_va) else 1.0
            thresholds[f"{round(f * 100)}pct"] = thr
            removal[f"{round(f * 100)}pct"] = {
                "cut_frac": f,
                "score_threshold": thr,
                "blends_removed_frac": float(y_ord[:k].sum() / tot_b),
                "bright_blends_removed_frac": float(yb_ord[:k].sum() / tot_br),
                "remaining_blend_frac": float(y_ord[k:].mean()),
            }

        models[fs] = clf
        metrics["ablations"][fs] = {
            "n_features": len(idx),
            "features": list(FEATURE_SETS[fs]),
            "val_auc": auc_all,
            "val_auc_bright_blend": auc_bright,
            "removal_curve": removal,
            "score_thresholds_train_quantiles": {
                f"{round(f * 100)}pct": float(
                    np.quantile(
                        clf.predict_proba(train_data["X_all_obs"][::5, idx])[:, 1], 1.0 - f
                    )
                )
                for f in cut_fracs
            },
        }
        print(
            f"[blend] {fs:16s} ({len(idx):2d} cols): val AUC={auc_all:.4f} "
            f"(bright={auc_bright:.4f}), cut10%->{removal['10pct']['blends_removed_frac']:.3f} "
            f"cut20%->{removal['20pct']['blends_removed_frac']:.3f}",
            flush=True,
        )

    # Single-feature AUCs on val for diagnostics.
    single_aucs: dict[str, float] = {}
    for j, name in enumerate(FEATURE_SETS["all_obs"]):
        raw = roc_auc_score(y_va, val_data["X_all_obs"][:, j])
        single_aucs[name] = float(max(raw, 1.0 - raw))
    metrics["top_single_feature_aucs"] = dict(
        sorted(single_aucs.items(), key=lambda kv: kv[1], reverse=True)[:10]
    )
    return models, metrics


def make_blend_cut_candidate(
    clf: HistGradientBoostingClassifier,
    des_table: DESWeightTable,
    *,
    feature_set: str,
    threshold: float,
    name: str,
    sky_mask: str = "mask4",
):
    """Candidate cutting galaxies with predicted blend probability >= threshold."""

    def candidate(obs: Mapping[str, np.ndarray]) -> np.ndarray:
        sel = preselect_mask(obs, sky_mask=sky_mask) & metacal_select(obs)
        w = np.zeros(len(sel), dtype=np.float64)
        if np.any(sel):
            x = extract_features(obs, feature_set, mask=sel)
            p = clf.predict_proba(x)[:, 1]
            keep = p < threshold
            w_sub = np.zeros(len(p), dtype=np.float64)
            if np.any(keep):
                w_sub[keep] = des_table.evaluate(obs["snr"][sel][keep], obs["size"][sel][keep])
            w[sel] = w_sub
        return w

    candidate.name = name  # type: ignore[attr-defined]
    candidate.required_columns = required_columns_for(feature_set)  # type: ignore[attr-defined]
    candidate.params = {"feature_set": feature_set, "threshold": float(threshold)}  # type: ignore[attr-defined]
    return candidate


def make_blend_downweight_candidate(
    clf: HistGradientBoostingClassifier,
    des_table: DESWeightTable,
    *,
    feature_set: str,
    power: float,
    name: str,
    sky_mask: str = "mask4",
):
    """Smooth blend down-weighting ``w = w_release * (1 - p_blend)^power``."""

    def candidate(obs: Mapping[str, np.ndarray]) -> np.ndarray:
        sel = preselect_mask(obs, sky_mask=sky_mask) & metacal_select(obs)
        w = np.zeros(len(sel), dtype=np.float64)
        if np.any(sel):
            x = extract_features(obs, feature_set, mask=sel)
            p = np.clip(clf.predict_proba(x)[:, 1], 0.0, 0.999)
            w_rel = des_table.evaluate(obs["snr"][sel], obs["size"][sel])
            w[sel] = w_rel * np.power(1.0 - p, power)
        return w

    candidate.name = name  # type: ignore[attr-defined]
    candidate.required_columns = required_columns_for(feature_set)  # type: ignore[attr-defined]
    candidate.params = {"feature_set": feature_set, "power": float(power)}  # type: ignore[attr-defined]
    return candidate


def run_blend_study(
    out_dir: Path,
    *,
    cache_dir: Path = CACHE_DIR,
    score_split: str = "val",
    jk_unit: str = "tile",
) -> dict[str, Any]:
    """Run full Rung 6 blend study on train blocks and score frontier on ``score_split``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[blend] Loading 200 train tiles (4-arm balanced)...", flush=True)
    train_data = load_tabular_split("train", cache_dir=cache_dir, balance_arms=True)
    print(f"[blend] Loaded train N={len(train_data['is_blend']):,}", flush=True)

    print("[blend] Loading 100 val tiles (4-arm balanced)...", flush=True)
    val_data = load_tabular_split("val", cache_dir=cache_dir, balance_arms=True)
    print(f"[blend] Loaded val N={len(val_data['is_blend']):,}", flush=True)

    # Save compact tabular cache for reuse by Rung 2 without re-reading parquets.
    np.savez(out_dir / "tabular_train.npz", **train_data)
    np.savez(out_dir / "tabular_val.npz", **val_data)

    models, auc_metrics = fit_blend_classifiers(train_data, val_data)
    with (out_dir / "blend_models.pkl").open("wb") as fh:
        pickle.dump(models, fh)

    des_table = fit_des_table("dark_rc2", tiles_for_split("train"), cache_dir=cache_dir)
    with (out_dir / "des_table.pkl").open("wb") as fh:
        pickle.dump(des_table, fh)

    # Frontier comparison on score_split (val during development!).
    rel_cand = make_des_candidate(des_table, name="release")
    frontier_cands: dict[str, Any] = {
        "release": rel_cand,
        "snr_gt_12": make_des_candidate(des_table, name="snr_gt_12", snr_min=12.0),
        "snr_gt_15": make_des_candidate(des_table, name="snr_gt_15", snr_min=15.0),
        "snr_gt_20": make_des_candidate(des_table, name="snr_gt_20", snr_min=20.0),
        "snr_gt_25": make_des_candidate(des_table, name="snr_gt_25", snr_min=25.0),
        "snr_gt_30": make_des_candidate(des_table, name="snr_gt_30", snr_min=30.0),
        "size_gt_07": make_des_candidate(des_table, name="size_gt_07", size_min=0.7),
        "size_gt_10": make_des_candidate(des_table, name="size_gt_10", size_min=1.0),
    }

    # Blend-classifier cuts (all_obs and ngmix_branch) using train quantiles
    for fs in ("all_obs", "ngmix_branch"):
        thrs = auc_metrics["ablations"][fs]["score_thresholds_train_quantiles"]
        for pct in ("10pct", "20pct", "30pct", "40pct"):
            cname = f"blend_cut_{fs}_{pct}"
            frontier_cands[cname] = make_blend_cut_candidate(
                models[fs], des_table, feature_set=fs, threshold=thrs[pct], name=cname
            )
    # Smooth blend down-weights on all_obs and ngmix_branch
    for fs in ("all_obs", "ngmix_branch"):
        for pw in (2.0, 4.0, 8.0):
            cname = f"blend_dw_{fs}_p{int(pw)}"
            frontier_cands[cname] = make_blend_downweight_candidate(
                models[fs], des_table, feature_set=fs, power=pw, name=cname
            )

    scored: dict[str, Any] = {}
    for cname, cand in frontier_cands.items():
        print(f"[blend] Scoring {cname} on dark_rc2 {score_split} ({jk_unit}-JK)...", flush=True)
        scored[cname] = score_candidate(
            cand,
            dataset="dark_rc2",
            split=score_split,
            name=cname,
            jk_unit=jk_unit,
            cache_dir=cache_dir,
            caller="blend_study.py:run_blend_study",
        )

    paired = {
        cname: compare_candidates(res, scored["release"])
        for cname, res in scored.items()
        if cname != "release"
    }

    summary = {
        "auc_metrics": auc_metrics,
        "frontier_split": score_split,
        "frontier_jk_unit": jk_unit,
        "frontier": strip_jk(scored),
        "frontier_paired_vs_release": paired,
    }
    (out_dir / f"blend_study_{score_split}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    out = Path("/mnt/cail/scratch/track-a-weights")
    res = run_blend_study(out, score_split="val", jk_unit="tile")
    print("\n=== Blend Frontier Summary on dark_rc2 val (tile-JK) ===")
    rel_info = res["frontier"]["release"]["overall"]["shear_info"]
    for cname, r in res["frontier"].items():
        ov = r["overall"]
        p = res["frontier_paired_vs_release"].get(cname, {}).get("overall", {})
        dm = p.get("delta_m", 0.0) * 1e3
        dme = p.get("delta_m_err", 0.0) * 1e3
        ir = ov["shear_info"] / rel_info
        ire = p.get("info_gain_ratio_err", 0.0)
        print(
            f"  {cname:28s}: m={ov['m']*1e3:+7.2f}±{ov['m_err']*1e3:4.2f} "
            f"(dm={dm:+6.2f}±{dme:4.2f}), I/I_rel={ir:.4f}±{ire:.4f}, "
            f"f_blend={ov['weighted_blend_fraction']:.4f}"
        )
