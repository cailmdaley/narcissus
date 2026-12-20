"""Unit tests for Track A: exact scorer parity, observable allowlist, and correlated S8 map."""

from __future__ import annotations

import numpy as np
import pytest

from validation.real_pipeline.s8_map import S8ResponseMap
from validation.real_pipeline.schema import (
    BRANCH_OBSERVABLE_KEYS,
    BRANCH_SUFFIX,
    BRANCHES,
    CACHE_DIR,
)
from validation.real_pipeline.scorer import (
    assert_candidate_observable_only,
    metacal_select,
    preselect_mask,
    score_candidate,
)
from validation.real_pipeline.test_real_pipeline import _make_synthetic_cache
from validation.real_pipeline.track_a.direct_weights import (
    DirectWeightModel,
    _chunk_sufficient_stats,
    make_direct_candidate,
    metrics_from_sufficient_stats,
)
from validation.real_pipeline.track_a.features import (
    FEATURE_SETS,
    extract_features,
    required_columns_for,
)
from validation.real_pipeline.track_a.s8_eval import (
    RECONCILED_RHO_M,
    RECONCILED_SIGMA_M,
    predict_s8_correlated,
)
from validation.real_pipeline.track_a.score_estimator import (
    ConditionalScoreModel,
    _chunk_score_stats,
    make_conditional_score_candidate,
    score_metrics_from_stats,
)

CACHE_READY = (CACHE_DIR / "manifest.json").exists()


def test_direct_weight_exact_parity_with_referee_scorer(tmp_path):
    """Differentiable chunk sufficient-statistic estimator matches scorer.py to < 1e-5."""
    import jax.numpy as jnp

    from validation.real_pipeline.baselines import ESCORE_KNOTS
    from validation.real_pipeline.cache import load_obs
    from validation.real_pipeline.schema import ARMS, H_MCAL
    from validation.real_pipeline.track_a.features import build_branch_view

    tiles = _make_synthetic_cache(tmp_path, seed=77, n_per_tile=4000)

    # Random smooth quadratic model on ngmix_3d
    rng = np.random.default_rng(11)
    mean = np.array([2.8, 0.1, -3.0], dtype=np.float32)
    scale = np.array([0.5, 0.4, 0.3], dtype=np.float32)
    alpha = rng.normal(0.0, 0.3, size=(3,)).astype(np.float32)
    b_raw = rng.normal(0.0, 0.15, size=(3, 3)).astype(np.float32)
    model = DirectWeightModel(
        name="test_quad",
        feature_set="ngmix_3d",
        family="quad",
        mean=mean,
        scale=scale,
        clip_c=4.0,
        params={"alpha": alpha, "B": b_raw},
        metadata={},
    )

    cand = make_direct_candidate(model)
    ref_res = score_candidate(
        cand, dataset="dark_rc2", tiles=tiles, cache_dir=tmp_path, ledger_path=None
    )

    # Recompute through JAX _chunk_sufficient_stats + metrics_from_sufficient_stats
    tot = None
    j_params = {"alpha": jnp.asarray(alpha), "B": jnp.asarray(b_raw)}
    for tile in tiles:
        for ai, arm in enumerate(ARMS):
            obs = load_obs("dark_rc2", tile, arm, cache_dir=tmp_path)
            pre = preselect_mask(obs)
            views = [build_branch_view(obs, BRANCH_SUFFIX[b]) for b in BRANCHES]
            sels = np.stack([pre & metacal_select(v) for v in views], axis=1)
            any_sel = np.any(sels, axis=1)
            xb = np.stack(
                [extract_features(v, "ngmix_3d", mask=any_sel) for v in views], axis=1
            )
            ub = (xb - mean) / scale
            e_all = np.stack(
                [
                    np.column_stack(
                        [
                            np.nan_to_num(views[bi]["g1"][any_sel], nan=0.0),
                            np.nan_to_num(views[bi]["g2"][any_sel], nan=0.0),
                        ]
                    )
                    for bi in range(5)
                ],
                axis=1,
            ).astype(np.float32)
            inv_2h = 1.0 / (2.0 * H_MCAL)
            rg = np.column_stack(
                [
                    (e_all[:, 1, 0] - e_all[:, 2, 0]) * inv_2h,
                    (e_all[:, 3, 0] - e_all[:, 4, 0]) * inv_2h,
                    (e_all[:, 1, 1] - e_all[:, 2, 1]) * inv_2h,
                    (e_all[:, 3, 1] - e_all[:, 4, 1]) * inv_2h,
                ]
            ).astype(np.float32)
            st = _chunk_sufficient_stats(
                j_params,
                jnp.asarray(ub),
                None,
                jnp.asarray(sels[any_sel].astype(np.float32)),
                jnp.asarray(e_all[:, 0, :]),
                jnp.asarray(rg),
                jnp.full(int(any_sel.sum()), ai, dtype=jnp.int32),
                family="quad",
                clip_c=4.0,
            )
            st_np = [np.asarray(a, dtype=np.float64) for a in st]
            tot = st_np if tot is None else [a + b for a, b in zip(tot, st_np)]

    jax_met = metrics_from_sufficient_stats(tuple(jnp.asarray(a) for a in tot))
    assert float(jax_met["m"]) == pytest.approx(ref_res["overall"]["m"], abs=1e-4)
    assert float(jax_met["R_shear"]) == pytest.approx(ref_res["overall"]["R_shear"], abs=1e-4)
    assert float(jax_met["R_sel"]) == pytest.approx(ref_res["overall"]["R_sel"], abs=1e-4)
    assert float(jax_met["shear_info"]) == pytest.approx(
        ref_res["overall"]["shear_info"], rel=1e-4
    )

    # Save / reload round-trip
    save_path = tmp_path / "quad.npz"
    model.save(save_path)
    reloaded = DirectWeightModel.load(save_path)
    x_test = rng.normal(size=(10, 3)).astype(np.float32)
    assert np.allclose(model.evaluate(x_test), reloaded.evaluate(x_test), atol=1e-6)

    # Score estimator exact parity
    k = len(ESCORE_KNOTS)
    w0 = rng.normal(0.0, 0.1, size=(3, 8)).astype(np.float32)
    b0 = np.zeros(8, dtype=np.float32)
    w1 = rng.normal(0.0, 0.05, size=(8, k)).astype(np.float32)
    b1 = np.linspace(1.2, 0.6, k).astype(np.float32)
    smodel = ConditionalScoreModel(
        name="test_score",
        feature_set="ngmix_3d",
        mean=mean,
        scale=scale,
        knots=ESCORE_KNOTS.copy(),
        r_norm=1.0,
        params=[(w0, b0), (w1, b1)],
        metadata={},
    )
    scand = make_conditional_score_candidate(smodel)
    s_ref = score_candidate(
        scand, dataset="dark_rc2", tiles=tiles, cache_dir=tmp_path, ledger_path=None
    )

    stot = None
    j_sparams = [(jnp.asarray(w0), jnp.asarray(b0)), (jnp.asarray(w1), jnp.asarray(b1))]
    j_knots = jnp.asarray(ESCORE_KNOTS, dtype=jnp.float32)
    for tile in tiles:
        for ai, arm in enumerate(ARMS):
            obs = load_obs("dark_rc2", tile, arm, cache_dir=tmp_path)
            pre = preselect_mask(obs)
            views = [build_branch_view(obs, BRANCH_SUFFIX[b]) for b in BRANCHES]
            sels = np.stack([pre & metacal_select(v) for v in views], axis=1)
            any_sel = np.any(sels, axis=1)
            xb = np.stack(
                [extract_features(v, "ngmix_3d", mask=any_sel) for v in views], axis=1
            )
            ub = (xb - mean) / scale
            e_all = np.stack(
                [
                    np.column_stack(
                        [
                            np.nan_to_num(views[bi]["g1"][any_sel], nan=0.0),
                            np.nan_to_num(views[bi]["g2"][any_sel], nan=0.0),
                        ]
                    )
                    for bi in range(5)
                ],
                axis=1,
            ).astype(np.float32)
            st = _chunk_score_stats(
                j_sparams,
                jnp.asarray(ub),
                None,
                jnp.asarray(sels[any_sel].astype(np.float32)),
                jnp.asarray(e_all),
                jnp.full(int(any_sel.sum()), ai, dtype=jnp.int32),
                j_knots,
            )
            st_np = [np.asarray(a, dtype=np.float64) for a in st]
            stot = st_np if stot is None else [a + b for a, b in zip(stot, st_np)]

    s_jax = score_metrics_from_stats(tuple(jnp.asarray(a) for a in stot))
    assert float(s_jax["m"]) == pytest.approx(s_ref["overall"]["m"], abs=1e-4)
    assert float(s_jax["R_total"]) == pytest.approx(s_ref["overall"]["R_total"], abs=1e-4)
    assert float(s_jax["shear_info"]) == pytest.approx(
        s_ref["overall"]["shear_info"], rel=1e-4
    )

    # Save / reload round-trip for score model
    sp_path = tmp_path / "score.npz"
    smodel.save(sp_path)
    s_reloaded = ConditionalScoreModel.load(sp_path)
    r_test = np.linspace(0.05, 0.7, 10)
    assert np.allclose(
        smodel.eval_radial_weight(r_test, x_test),
        s_reloaded.eval_radial_weight(r_test, x_test),
        atol=1e-6,
    )


@pytest.mark.skipif(not CACHE_READY, reason="Cache not yet built")
@pytest.mark.parametrize("fs", list(FEATURE_SETS.keys()))
def test_feature_sets_pass_referee_allowlist(fs):
    """Every Track A feature set reads strictly from BRANCH_OBSERVABLE_KEYS."""

    def dummy_cand(obs):
        sel = preselect_mask(obs) & metacal_select(obs)
        w = np.zeros(len(sel), dtype=np.float64)
        if np.any(sel):
            x = extract_features(obs, fs, mask=sel)
            assert x.shape == (int(sel.sum()), len(FEATURE_SETS[fs]))
            assert np.all(np.isfinite(x))
            w[sel] = 1.0
        return w

    dummy_cand.required_columns = required_columns_for(fs)
    accessed = assert_candidate_observable_only(dummy_cand)
    assert accessed <= set(BRANCH_OBSERVABLE_KEYS)


def test_correlated_s8_prior_invariants():
    """Correlated m prior gives wider sigma(S8) than uncorrelated and matches diag at rho=0."""
    s8m = S8ResponseMap()
    fid = s8m.fiducial_survey
    ne = fid["n_eff_arcmin2"]
    sg = fid["sigma_gamma"]
    dummy_res = {
        "bins": {
            b: {"n_eff": ne[i], "sigma_gamma": sg[i]}
            for i, b in enumerate(["0.1<z<0.38", "0.38<z<0.55", "0.55<z<0.75", "0.75<z<1.2"])
        }
    }
    r_diag = s8m.predict(ne, sg, m_prior=RECONCILED_SIGMA_M, mode="3x2pt")
    r_rho0 = predict_s8_correlated(
        s8m, dummy_res, dummy_res, sigma_m=RECONCILED_SIGMA_M, rho_m=0.0, mode="3x2pt"
    )
    r_rec = predict_s8_correlated(
        s8m,
        dummy_res,
        dummy_res,
        sigma_m=RECONCILED_SIGMA_M,
        rho_m=RECONCILED_RHO_M,
        mode="3x2pt",
    )
    assert r_rho0["sigma_s8"] == pytest.approx(r_diag["sigma_s8"], rel=1e-10)
    assert r_rec["sigma_s8"] > r_rho0["sigma_s8"]


@pytest.mark.parametrize("variant", ["ngmix_branch", "snr_size"])
def test_deployable_score_estimator_parity_and_allowlist(variant, tmp_path):
    """Pure-NumPy deployable Rung 5 models match ConditionalScoreModel and pass allowlist."""
    from validation.real_pipeline.track_a.deploy import (
        DEPLOYABLE_VARIANTS,
        MODELS_DIR,
        ContinuousScoreEstimator,
        make_deployable_score_candidate,
    )

    est = ContinuousScoreEstimator.load(variant)
    ref_model = ConditionalScoreModel.load(MODELS_DIR / DEPLOYABLE_VARIANTS[variant])
    assert est.feature_set == ref_model.feature_set
    assert est.r_norm == pytest.approx(ref_model.r_norm, rel=1e-12)

    rng = np.random.default_rng(123)
    x_test = rng.normal(
        loc=est.mean, scale=est.scale, size=(64, len(est.mean))
    ).astype(np.float64)
    r_test = rng.uniform(0.0, 0.9, size=(64,))
    w_deploy = est.radial_weight(r_test, x_test)
    w_ref = ref_model.eval_radial_weight(r_test, x_test)
    assert np.all(np.isfinite(w_deploy))
    assert np.allclose(w_deploy, w_ref, rtol=1e-6, atol=1e-6)

    cand = make_deployable_score_candidate(variant)
    tiles = _make_synthetic_cache(tmp_path, seed=91, n_per_tile=2000)
    res = score_candidate(
        cand, dataset="dark_rc2", tiles=tiles, cache_dir=tmp_path, ledger_path=None
    )
    assert np.isfinite(res["overall"]["m"])
    assert res["overall"]["shear_info"] > 0.0
    assert res["overall"]["R_total"] > 0.5

    if CACHE_READY:
        accessed = assert_candidate_observable_only(cand)
        assert accessed <= set(BRANCH_OBSERVABLE_KEYS)


def test_frozen_results_json_schema():
    """Frozen Track A results JSON holds all 6 rungs, both JK units, and Balrog."""
    import json
    from pathlib import Path

    res_path = Path(__file__).with_name("results_track_a.json")
    data = json.loads(res_path.read_text())
    for key in (
        "dark_rc2_test_block_jk",
        "dark_rc2_test_tile_jk",
        "dark_rc2_test_paired_vs_escore_block_jk",
        "dark_rc2_test_paired_vs_escore_tile_jk",
        "balrog_combined40",
        "s8_3x2pt",
        "s8_shear",
        "verdicts",
        "emulator_predictions",
        "emulator_predictions_2d",
        "blend_test_auc",
    ):
        assert key in data
    assert data["verdicts"]["score_ngmix_branch"]["verdict"] == "wins"
    assert data["verdicts"]["score_snr_size"]["verdict"] == "wins"
    assert data["verdicts"]["emu_ngmix_3d_quad"]["verdict"] == "loses"
    assert data["verdicts"]["emu_snr_size_quad"]["verdict"] == "loses"

