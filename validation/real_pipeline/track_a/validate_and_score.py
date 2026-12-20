"""Validation, frozen test+Balrog scoring, and verdict engine for Track A.

Run ``--mode val`` during development to evaluate all trained candidates on
``dark_rc2 val`` (never touching test blocks). Once operating points are frozen,
run ``--mode test`` once to score every finished rung on ``dark_rc2 test``
(with both ``jk_unit="block"`` and ``jk_unit="tile"``) and on
``balrog_combined40``, verify every candidate against ``assert_candidate_observable_only``,
compute fixed and scaled reconciled ``sigma(S8)`` values, and emit verdicts.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

from sklearn.metrics import roc_auc_score

from ..baselines import build_train_baselines
from ..s8_map import S8ResponseMap
from ..schema import CACHE_DIR, Z_BIN_NAMES
from ..scorer import (
    assert_candidate_observable_only,
    compare_candidates,
    score_candidate,
    strip_jk,
)
from .blend_study import (
    _col_indices,
    load_tabular_split,
    make_blend_cut_candidate,
)
from .direct_weights import DirectWeightModel, make_direct_candidate
from .plugin_weights import PlugInWeightModel, make_plugin_candidate
from .s8_eval import evaluate_s8_pair
from .score_estimator import ConditionalScoreModel, make_conditional_score_candidate


class _TrackAUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module == "__main__" and name == "PlugInWeightModel":
            return PlugInWeightModel
        return super().find_class(module, name)

SCRATCH_DIR = Path("/mnt/cail/scratch/track-a-weights")


def _load_candidates(
    artifact_dir: Path,
    *,
    mode: str,
    selected_mpen_ngmix: str = "direct_ngmix_branch_mlp_mpen500",
    selected_mpen_all: str = "direct_all_obs_mlp_mpen500",
    skip_plugin: bool = False,
    skip_cuts: bool = False,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, tuple[str, Any]]:
    """Return ordered ``{name: (rung_label, candidate_callable)}`` dict."""
    cands: dict[str, tuple[str, Any]] = {}

    # Rung 1: existing baselines (rerun, not retyped)
    base = build_train_baselines(cache_dir=cache_dir)
    base_keys = (
        ("release", "cell_iv", "escore")
        if (mode == "val" and skip_cuts)
        else (
            "release",
            "snr_gt_12",
            "snr_gt_15",
            "snr_gt_20",
            "size_gt_07",
            "size_gt_10",
            "cell_iv",
            "escore",
        )
    )
    for k in base_keys:
        cands[k] = ("rung1_baseline", base[k])

    # Rung 2: plug-in optimal weights without differentiation
    plugin_pkl = artifact_dir / "plugin_models.pkl"
    if plugin_pkl.exists() and not (mode == "val" and skip_plugin):
        with plugin_pkl.open("rb") as fh:
            pmodels = _TrackAUnpickler(fh).load()
        p_keys = (
            list(pmodels.keys())
            if mode == "val"
            else ["snr_size", "ngmix_branch", "all_obs_noneigh", "all_obs"]
        )
        for fs in p_keys:
            if fs in pmodels:
                cname = f"plugin_{fs}"
                cands[cname] = ("rung2_plugin", make_plugin_candidate(pmodels[fs], name=cname))

    gpu_dir = artifact_dir / "out"

    # Rung 3: direct differentiable weights
    if mode == "val":
        direct_names = sorted(p.stem for p in gpu_dir.glob("direct_*.npz"))
    else:
        direct_names = [
            "direct_snr_size_quad",
            "direct_ngmix_3d_quad",
            "direct_ngmix_no_err_mlp",
            "direct_ngmix_branch_mlp",
            selected_mpen_ngmix,
            "direct_all_obs_noneigh_mlp",
            "direct_all_obs_noneigh_mlp_mpen500",
            selected_mpen_all,
        ]
    for dname in direct_names:
        p = gpu_dir / f"{dname}.npz"
        if p.exists():
            mdl = DirectWeightModel.load(p)
            cands[dname] = ("rung3_direct", make_direct_candidate(mdl, name=dname))

    # Rung 4: emulator in the loop (exact matched 2D and 3D quadratic families)
    for ename in ("emu_snr_size_quad", "emu_ngmix_3d_quad"):
        emu_p = gpu_dir / f"{ename}.npz"
        if emu_p.exists():
            emdl = DirectWeightModel.load(emu_p)
            cands[ename] = ("rung4_emulator", make_direct_candidate(emdl, name=ename))

    # Rung 5: learned conditional radial score estimator
    if mode == "val":
        score_names = sorted(p.stem for p in gpu_dir.glob("score_*.npz"))
    else:
        score_names = [
            "score_snr_size",
            "score_ngmix_no_err",
            "score_ngmix_branch",
            "score_ngmix_branch_mpen500",
            "score_all_obs_noneigh_mpen500",
        ]
    for sname in score_names:
        p = gpu_dir / f"{sname}.npz"
        if p.exists():
            smdl = ConditionalScoreModel.load(p)
            cands[sname] = ("rung5_score", make_conditional_score_candidate(smdl, name=sname))

    # Rung 6: blend-classifier cuts (selected frontier points on test)
    blend_pkl = artifact_dir / "blend_models.pkl"
    des_pkl = artifact_dir / "des_table.pkl"
    blend_json = artifact_dir / "blend_study_val.json"
    if mode == "test" and blend_pkl.exists() and des_pkl.exists() and blend_json.exists():
        with blend_pkl.open("rb") as fh:
            bmodels = pickle.load(fh)
        with des_pkl.open("rb") as fh:
            des_table = pickle.load(fh)
        binfo = json.loads(blend_json.read_text())["auc_metrics"]["ablations"]
        for fs, pct in (
            ("ngmix_branch", "10pct"),
            ("ngmix_branch", "20pct"),
            ("all_obs", "10pct"),
        ):
            thr = binfo[fs]["score_thresholds_train_quantiles"][pct]
            cname = f"blend_cut_{fs}_{pct}"
            cands[cname] = (
                "rung6_blend",
                make_blend_cut_candidate(
                    bmodels[fs], des_table, feature_set=fs, threshold=thr, name=cname
                ),
            )

    return cands


def _compute_verdict(
    cand_name: str,
    rung: str,
    simpler_ref: str,
    paired_block: dict[str, Any],
    paired_tile: dict[str, Any],
    s8_cand: dict[str, Any],
    s8_ref: dict[str, Any],
) -> dict[str, Any]:
    """Apply the Desired State verdict rule against ``simpler_ref``."""
    ir_b = paired_block["overall"]["info_gain_ratio"]
    ire_b = paired_block["overall"]["info_gain_ratio_err"]
    ir_t = paired_tile["overall"]["info_gain_ratio"]
    ire_t = paired_tile["overall"]["info_gain_ratio_err"]

    info_gain_pct = (ir_t - 1.0) * 100.0
    z_info_block = (ir_b - 1.0) / max(ire_b, 1e-12)
    z_info_tile = (ir_t - 1.0) / max(ire_t, 1e-12)

    ds8_fixed_pct = (
        s8_cand["fixed"]["sigma_s8"] / s8_ref["fixed"]["sigma_s8"] - 1.0
    ) * 100.0
    ds8_scaled_pct = (
        s8_cand["scaled"]["sigma_s8"] / s8_ref["scaled"]["sigma_s8"] - 1.0
    ) * 100.0

    # Win criteria: beats best simpler rung by > 2x paired error (in both block and tile JK)
    # AND by at least +2% in information OR -1% in sigma(S8) (fixed prior).
    stat_sig = (z_info_block > 2.0) and (z_info_tile > 2.0)
    material = (info_gain_pct >= 2.0) or (ds8_fixed_pct <= -1.0)
    worse_sig = (z_info_block < -2.0) and (z_info_tile < -2.0) and (
        (info_gain_pct <= -2.0) or (ds8_fixed_pct >= 1.0)
    )

    if stat_sig and material:
        verdict = "wins"
    elif worse_sig:
        verdict = "loses"
    else:
        verdict = "ties"

    return {
        "candidate": cand_name,
        "rung": rung,
        "compared_against": simpler_ref,
        "verdict": verdict,
        "info_gain_vs_ref_pct": float(info_gain_pct),
        "z_info_block_jk": float(z_info_block),
        "z_info_tile_jk": float(z_info_tile),
        "delta_sigma_s8_fixed_vs_ref_pct": float(ds8_fixed_pct),
        "delta_sigma_s8_scaled_vs_ref_pct": float(ds8_scaled_pct),
    }


def _print_val_table(scored: dict[str, dict], paired_rel: dict[str, dict], rungs: dict[str, str]):
    rel_info = scored["release"]["overall"]["shear_info"]
    esc_info = scored["escore"]["overall"]["shear_info"]
    print("\n=== Track A Validation Scorecard (dark_rc2 val, tile-JK) ===")
    print(
        f"{'candidate':34s} {'rung':14s} {'m (e-3)':>14s} {'dm_rel':>13s} "
        f"{'I/I_rel':>14s} {'I/I_esc':>8s} {'R_sh':>6s} {'R_sel':>7s} {'f_bl':>6s}"
    )
    print("-" * 124)
    for cname, res in scored.items():
        ov = res["overall"]
        pr = paired_rel.get(cname, {}).get("overall", {})
        dm = pr.get("delta_m", 0.0) * 1e3
        dme = pr.get("delta_m_err", 0.0) * 1e3
        ir = ov["shear_info"] / rel_info
        ire = pr.get("info_gain_ratio_err", 0.0)
        ie = ov["shear_info"] / esc_info
        print(
            f"{cname:34s} {rungs[cname]:14s} "
            f"{ov['m']*1e3:+7.2f}±{ov['m_err']*1e3:5.2f} "
            f"{dm:+6.2f}±{dme:5.2f} "
            f"{ir:7.4f}±{ire:6.4f} {ie:8.4f} "
            f"{ov['R_shear']:6.3f} {ov['R_sel']:+7.3f} {ov['weighted_blend_fraction']:6.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("val", "test"), required=True)
    parser.add_argument("--artifact-dir", type=Path, default=SCRATCH_DIR)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--mpen-ngmix", default="direct_ngmix_branch_mlp_mpen500")
    parser.add_argument("--mpen-all", default="direct_all_obs_mlp_mpen500")
    parser.add_argument("--skip-plugin", action="store_true")
    parser.add_argument("--skip-cuts", action="store_true")
    args = parser.parse_args()

    cands = _load_candidates(
        args.artifact_dir,
        mode=args.mode,
        selected_mpen_ngmix=args.mpen_ngmix,
        selected_mpen_all=args.mpen_all,
        skip_plugin=args.skip_plugin,
        skip_cuts=args.skip_cuts,
    )
    rungs = {k: v[0] for k, v in cands.items()}

    # Gate 2: verify every single candidate passes the referee's strict observable-only allowlist!
    print(f"[score] Auditing allowlist compliance on {len(cands)} candidates...", flush=True)
    for cname, (_, fn) in cands.items():
        assert_candidate_observable_only(fn)
    print("[score] All candidates passed assert_candidate_observable_only.", flush=True)

    s8_map = S8ResponseMap()

    if args.mode == "val":
        scored: dict[str, dict] = {}
        for cname, (_, fn) in cands.items():
            print(f"[val] Scoring {cname} on dark_rc2 val (tile-JK)...", flush=True)
            scored[cname] = score_candidate(
                fn,
                dataset="dark_rc2",
                split="val",
                name=cname,
                jk_unit="tile",
                caller="validate_and_score.py:val",
            )
        paired_rel = {
            k: compare_candidates(r, scored["release"])
            for k, r in scored.items()
            if k != "release"
        }
        paired_esc = {
            k: compare_candidates(r, scored["escore"])
            for k, r in scored.items()
            if k != "escore"
        }
        _print_val_table(scored, paired_rel, rungs)
        out_p = args.out_json or (args.artifact_dir / "track_a_val.json")
        payload = {
            "rungs": rungs,
            "val_tile": strip_jk(scored),
            "val_paired_vs_release": paired_rel,
            "val_paired_vs_escore": paired_esc,
        }
        out_p.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"[val] Wrote {out_p}", flush=True)
        return

    # ---- Frozen test + Balrog evaluation ----
    dark_block: dict[str, dict] = {}
    dark_tile: dict[str, dict] = {}
    balrog_tile: dict[str, dict] = {}

    for cname, (_, fn) in cands.items():
        print(f"[test] Scoring {cname} on dark_rc2 test (block-JK)...", flush=True)
        dark_block[cname] = score_candidate(
            fn,
            dataset="dark_rc2",
            split="test",
            name=cname,
            jk_unit="block",
            caller="validate_and_score.py:test_block",
        )
        print(f"[test] Scoring {cname} on dark_rc2 test (tile-JK)...", flush=True)
        dark_tile[cname] = score_candidate(
            fn,
            dataset="dark_rc2",
            split="test",
            name=cname,
            jk_unit="tile",
            caller="validate_and_score.py:test_tile",
        )
        print(f"[test] Scoring {cname} on balrog_combined40 (tile-JK)...", flush=True)
        balrog_tile[cname] = score_candidate(
            fn,
            dataset="balrog_combined40",
            name=cname,
            jk_unit="tile",
            caller="validate_and_score.py:balrog",
        )

    paired_rel_block = {
        k: compare_candidates(r, dark_block["release"])
        for k, r in dark_block.items()
        if k != "release"
    }
    paired_rel_tile = {
        k: compare_candidates(r, dark_tile["release"])
        for k, r in dark_tile.items()
        if k != "release"
    }
    paired_esc_block = {
        k: compare_candidates(r, dark_block["escore"])
        for k, r in dark_block.items()
        if k != "escore"
    }
    paired_esc_tile = {
        k: compare_candidates(r, dark_tile["escore"])
        for k, r in dark_tile.items()
        if k != "escore"
    }
    paired_brg_rel = {
        k: compare_candidates(r, balrog_tile["release"])
        for k, r in balrog_tile.items()
        if k != "release"
    }

    # Special paired comparisons required by Desired State:
    # Rung 4 (emu_ngmix_3d_quad) vs Rung 3 matched (direct_ngmix_3d_quad)
    # Rung 3 (direct_ngmix_branch_mlp) vs Rung 2 (plugin_ngmix_branch) and cell_iv
    extra_pairs_block: dict[str, Any] = {}
    extra_pairs_tile: dict[str, Any] = {}
    pair_specs = [
        ("emu_vs_direct_2d", "emu_snr_size_quad", "direct_snr_size_quad"),
        ("emu_vs_direct_3d", "emu_ngmix_3d_quad", "direct_ngmix_3d_quad"),
        ("direct_ngmix_vs_plugin_ngmix", "direct_ngmix_branch_mlp", "plugin_ngmix_branch"),
        ("direct_ngmix_vs_cell_iv", "direct_ngmix_branch_mlp", "cell_iv"),
        ("direct_ngmix_no_err_vs_cell_iv", "direct_ngmix_no_err_mlp", "cell_iv"),
        ("plugin_snr_size_vs_cell_iv", "plugin_snr_size", "cell_iv"),
        ("plugin_ngmix_vs_cell_iv", "plugin_ngmix_branch", "cell_iv"),
        ("score_snr_size_vs_escore", "score_snr_size", "escore"),
        ("score_ngmix_no_err_vs_escore", "score_ngmix_no_err", "escore"),
        ("score_ngmix_vs_escore", "score_ngmix_branch", "escore"),
        ("score_ngmix_mpen_vs_escore", "score_ngmix_branch_mpen500", "escore"),
        ("score_all_noneigh_mpen_vs_escore", "score_all_obs_noneigh_mpen500", "escore"),
    ]
    for label, a_k, b_k in pair_specs:
        if a_k in dark_block and b_k in dark_block:
            extra_pairs_block[label] = compare_candidates(dark_block[a_k], dark_block[b_k])
            extra_pairs_tile[label] = compare_candidates(dark_tile[a_k], dark_tile[b_k])

    # Reconciled sigma(S8) (both fixed and scaled prior widths, 3x2pt and shear)
    s8_3x2: dict[str, Any] = {}
    s8_shear: dict[str, Any] = {}
    for cname in cands:
        s8_3x2[cname] = evaluate_s8_pair(
            s8_map,
            dark_tile[cname],
            dark_tile["release"],
            balrog_tile[cname],
            balrog_tile["release"],
            mode="3x2pt",
        )
        s8_shear[cname] = evaluate_s8_pair(
            s8_map,
            dark_tile[cname],
            dark_tile["release"],
            balrog_tile[cname],
            balrog_tile["release"],
            mode="shear",
        )

    # Compute verdicts against best simpler rung
    verdicts: dict[str, Any] = {}
    simpler_map = {
        "cell_iv": "release",
        "escore": "cell_iv",
        "plugin_snr_size": "cell_iv",
        "plugin_ngmix_branch": "cell_iv",
        "plugin_all_obs_noneigh": "cell_iv",
        "plugin_all_obs": "cell_iv",
        "direct_snr_size_quad": "cell_iv",
        "direct_ngmix_3d_quad": "cell_iv",
        "direct_ngmix_no_err_mlp": "cell_iv",
        "direct_ngmix_branch_mlp": "cell_iv",
        args.mpen_ngmix: "cell_iv",
        "direct_all_obs_noneigh_mlp": "cell_iv",
        "direct_all_obs_noneigh_mlp_mpen500": "cell_iv",
        args.mpen_all: "cell_iv",
        "emu_snr_size_quad": "direct_snr_size_quad",
        "emu_ngmix_3d_quad": "direct_ngmix_3d_quad",
        "score_snr_size": "escore",
        "score_ngmix_no_err": "escore",
        "score_ngmix_branch": "escore",
        "score_ngmix_branch_mpen500": "escore",
        "score_all_obs_noneigh_mpen500": "escore",
    }
    for cname, ref_name in simpler_map.items():
        if cname in dark_block and ref_name in dark_block:
            pb = compare_candidates(dark_block[cname], dark_block[ref_name])
            pt = compare_candidates(dark_tile[cname], dark_tile[ref_name])
            verdicts[cname] = _compute_verdict(
                cname, rungs[cname], ref_name, pb, pt, s8_3x2[cname], s8_3x2[ref_name]
            )

    # Also compute test-set blend AUC once cleanly (no training, purely reporting)
    blend_test_auc: dict[str, Any] = {}
    blend_pkl = args.artifact_dir / "blend_models.pkl"
    if blend_pkl.exists():
        print("[test] Evaluating frozen blend classifiers' AUC on dark_rc2 test...", flush=True)
        with blend_pkl.open("rb") as fh:
            bmodels = pickle.load(fh)
        test_tab = load_tabular_split("test", balance_arms=True)
        y_te = test_tab["is_blend"]
        y_te_br = test_tab["is_bright_blend"]
        for fs, clf in bmodels.items():
            idx = _col_indices(fs)
            p_te = clf.predict_proba(test_tab["X_all_obs"][:, idx])[:, 1]
            blend_test_auc[fs] = {
                "test_auc": float(roc_auc_score(y_te, p_te)),
                "test_auc_bright_blend": float(roc_auc_score(y_te_br, p_te)),
            }

    emu_preds_path = args.artifact_dir / "out" / "emu_predictions.json"
    emu_preds = json.loads(emu_preds_path.read_text()) if emu_preds_path.exists() else {}
    emu_preds_2d_path = args.artifact_dir / "out" / "emu_predictions_2d.json"
    emu_preds_2d = json.loads(emu_preds_2d_path.read_text()) if emu_preds_2d_path.exists() else {}

    out_p = args.out_json or (
        Path(__file__).with_name("results_track_a.json")
    )
    payload = {
        "rungs": rungs,
        "z_bins": list(Z_BIN_NAMES),
        "dark_rc2_test_block_jk": strip_jk(dark_block),
        "dark_rc2_test_tile_jk": strip_jk(dark_tile),
        "dark_rc2_test_paired_vs_release_block_jk": paired_rel_block,
        "dark_rc2_test_paired_vs_release_tile_jk": paired_rel_tile,
        "dark_rc2_test_paired_vs_escore_block_jk": paired_esc_block,
        "dark_rc2_test_paired_vs_escore_tile_jk": paired_esc_tile,
        "dark_rc2_test_extra_pairs_block_jk": extra_pairs_block,
        "dark_rc2_test_extra_pairs_tile_jk": extra_pairs_tile,
        "balrog_combined40": strip_jk(balrog_tile),
        "balrog_combined40_paired_vs_release": paired_brg_rel,
        "s8_3x2pt": s8_3x2,
        "s8_shear": s8_shear,
        "verdicts": verdicts,
        "emulator_predictions": emu_preds,
        "emulator_predictions_2d": emu_preds_2d,
        "blend_test_auc": blend_test_auc,
    }
    out_p.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[test] Wrote complete frozen scorecard to {out_p}", flush=True)


if __name__ == "__main__":
    main()
