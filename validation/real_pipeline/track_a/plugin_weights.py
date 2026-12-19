"""Rung 2: Plug-in optimal weights without differentiation.

Regresses per-object shear response ``R_g = 0.5 * (R_11 + R_22)`` and per-object
shape variance ``V = 0.5 * (g1^2 + g2^2)`` on allowlisted observable columns
using ``HistGradientBoostingRegressor``, and weights each selected galaxy by
the Cauchy-Schwarz optimal ratio ``max(R_hat(x), 0) / max(V_hat(x), V_min)``.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

from ..baselines import fit_des_table, make_des_candidate
from ..schema import CACHE_DIR
from ..scorer import (
    compare_candidates,
    metacal_select,
    preselect_mask,
    score_candidate,
    strip_jk,
)
from ..split import tiles_for_split
from .blend_study import load_tabular_split
from .features import FEATURE_SETS, extract_features, required_columns_for


@dataclass
class PlugInWeightModel:
    """Non-differentiable plug-in optimal weight model ``R_hat(x) / V_hat(x)``."""

    feature_set: str
    r_model: HistGradientBoostingRegressor
    v_model: HistGradientBoostingRegressor
    v_min: float = 0.01
    w_max: float = 100.0

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        r_hat = np.maximum(self.r_model.predict(x), 0.0)
        v_hat = np.maximum(self.v_model.predict(x), self.v_min)
        return np.clip(r_hat / v_hat, 0.0, self.w_max)


def _col_indices(feature_set: str) -> np.ndarray:
    all_names = FEATURE_SETS["all_obs"]
    return np.array([all_names.index(n) for n in FEATURE_SETS[feature_set]], dtype=np.int64)


def fit_plugin_models(
    train_data: Mapping[str, np.ndarray],
    val_data: Mapping[str, np.ndarray],
    *,
    feature_sets: tuple[str, ...] = (
        "snr_size",
        "ngmix_3d",
        "ngmix_branch",
        "all_obs_noneigh",
        "all_obs",
    ),
    max_iter: int = 200,
    max_leaf_nodes: int = 63,
    min_samples_leaf: int = 300,
    seed: int = 42,
) -> tuple[dict[str, PlugInWeightModel], dict[str, Any]]:
    """Fit plug-in (R_hat, V_hat) HGB regressors on train blocks."""
    rg_tr = train_data["Rg"].astype(np.float64)
    v_tr = train_data["e2"].astype(np.float64)
    ok_tr = np.isfinite(rg_tr) & np.isfinite(v_tr) & (np.abs(rg_tr) < 50.0)

    rg_va = val_data["Rg"].astype(np.float64)
    v_va = val_data["e2"].astype(np.float64)
    ok_va = np.isfinite(rg_va) & np.isfinite(v_va) & (np.abs(rg_va) < 50.0)

    models: dict[str, PlugInWeightModel] = {}
    metrics: dict[str, Any] = {
        "n_train": int(ok_tr.sum()),
        "n_val": int(ok_va.sum()),
        "feature_sets": {},
    }

    for fs in feature_sets:
        idx = _col_indices(fs)
        x_tr = train_data["X_all_obs"][ok_tr][:, idx]
        x_va = val_data["X_all_obs"][ok_va][:, idx]

        r_reg = HistGradientBoostingRegressor(
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            learning_rate=0.05,
            l2_regularization=1.0,
            random_state=seed,
        )
        v_reg = HistGradientBoostingRegressor(
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            learning_rate=0.05,
            l2_regularization=1.0,
            random_state=seed + 1,
        )
        r_reg.fit(x_tr, rg_tr[ok_tr])
        v_reg.fit(x_tr, v_tr[ok_tr])

        r_pred_va = r_reg.predict(x_va)
        v_pred_va = v_reg.predict(x_va)
        r2_r = float(r2_score(rg_va[ok_va], r_pred_va))
        r2_v = float(r2_score(v_va[ok_va], v_pred_va))
        w_va = np.clip(
            np.maximum(r_pred_va, 0.0) / np.maximum(v_pred_va, 0.01), 0.0, 100.0
        )

        models[fs] = PlugInWeightModel(feature_set=fs, r_model=r_reg, v_model=v_reg)
        metrics["feature_sets"][fs] = {
            "n_features": len(idx),
            "val_r2_Rg": r2_r,
            "val_r2_e2": r2_v,
            "val_w_quantiles": [float(q) for q in np.quantile(w_va, [0.01, 0.1, 0.5, 0.9, 0.99])],
        }
        print(
            f"[plugin] {fs:16s} ({len(idx):2d} cols): val R2(Rg)={r2_r:.5f}, R2(e2)={r2_v:.5f}",
            flush=True,
        )

    return models, metrics


def make_plugin_candidate(
    model: PlugInWeightModel,
    *,
    name: str | None = None,
    sky_mask: str = "mask4",
):
    """Build a referee-compatible observable-only candidate from a ``PlugInWeightModel``."""
    cname = name or f"plugin_{model.feature_set}"

    def candidate(obs: Mapping[str, np.ndarray]) -> np.ndarray:
        sel = preselect_mask(obs, sky_mask=sky_mask) & metacal_select(obs)
        w = np.zeros(len(sel), dtype=np.float64)
        if np.any(sel):
            x = extract_features(obs, model.feature_set, mask=sel)
            w[sel] = model.evaluate(x)
        return w

    candidate.name = cname  # type: ignore[attr-defined]
    candidate.required_columns = required_columns_for(model.feature_set)  # type: ignore[attr-defined]
    candidate.params = {  # type: ignore[attr-defined]
        "feature_set": model.feature_set,
        "v_min": model.v_min,
        "w_max": model.w_max,
    }
    return candidate


def run_plugin_val(
    out_dir: Path,
    *,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, Any]:
    """Fit Rung 2 plug-in models on train blocks and validate on dark-rc2 val."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_path = out_dir / "tabular_train.npz"
    va_path = out_dir / "tabular_val.npz"
    if tr_path.exists() and va_path.exists():
        train_data = dict(np.load(tr_path))
        val_data = dict(np.load(va_path))
    else:
        train_data = load_tabular_split("train", cache_dir=cache_dir, balance_arms=True)
        val_data = load_tabular_split("val", cache_dir=cache_dir, balance_arms=True)

    models, fit_metrics = fit_plugin_models(train_data, val_data)
    with (out_dir / "plugin_models.pkl").open("wb") as fh:
        pickle.dump(models, fh)

    des_path = out_dir / "des_table.pkl"
    if des_path.exists():
        with des_path.open("rb") as fh:
            des_table = pickle.load(fh)
    else:
        des_table = fit_des_table("dark_rc2", tiles_for_split("train"), cache_dir=cache_dir)

    rel_res = score_candidate(
        make_des_candidate(des_table, name="release"),
        dataset="dark_rc2",
        split="val",
        name="release",
        jk_unit="tile",
        cache_dir=cache_dir,
        caller="plugin_weights.py:run_plugin_val",
    )

    scored: dict[str, Any] = {"release": rel_res}
    paired: dict[str, Any] = {}
    for fs, mdl in models.items():
        cname = f"plugin_{fs}"
        print(f"[plugin] Scoring {cname} on dark_rc2 val (tile-JK)...", flush=True)
        res = score_candidate(
            make_plugin_candidate(mdl, name=cname),
            dataset="dark_rc2",
            split="val",
            name=cname,
            jk_unit="tile",
            cache_dir=cache_dir,
            caller="plugin_weights.py:run_plugin_val",
        )
        scored[cname] = res
        paired[cname] = compare_candidates(res, rel_res)

    payload = {
        "fit_metrics": fit_metrics,
        "val_results": strip_jk(scored),
        "val_paired_vs_release": paired,
    }
    (out_dir / "plugin_val.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


if __name__ == "__main__":
    out = Path("/mnt/cail/scratch/track-a-weights")
    res = run_plugin_val(out)
    print("\n=== Rung 2 Plug-in Weights on dark_rc2 val (tile-JK) ===")
    rel_info = res["val_results"]["release"]["overall"]["shear_info"]
    for cname, r in res["val_results"].items():
        ov = r["overall"]
        p = res["val_paired_vs_release"].get(cname, {}).get("overall", {})
        dm = p.get("delta_m", 0.0) * 1e3
        dme = p.get("delta_m_err", 0.0) * 1e3
        ir = ov["shear_info"] / rel_info
        ire = p.get("info_gain_ratio_err", 0.0)
        print(
            f"  {cname:24s}: m={ov['m']*1e3:+7.2f}±{ov['m_err']*1e3:4.2f} "
            f"(dm={dm:+6.2f}±{dme:4.2f}), I/I_rel={ir:.4f}±{ire:.4f}, "
            f"R_sh={ov['R_shear']:.4f}, R_sel={ov['R_sel']:+.4f}"
        )
