"""Tests for Track M calibration-transfer package (allowlist, scorer parity, ladder smoke)."""

from __future__ import annotations

import numpy as np

from validation.real_pipeline import (
    OBSERVABLES,
    TRUTH_COLUMNS,
    assert_candidate_observable_only,
    score_candidate,
    tiles_for_split,
)
from validation.real_pipeline.baselines import fit_des_table, make_des_candidate
from validation.real_pipeline.transfer.diagnostics import DIAG_COLS
from validation.real_pipeline.transfer.evaluate import score_truth_suite_single_pass
from validation.real_pipeline.transfer.models import (
    CellReweightModel,
    ConstantBiasModel,
    LinearConditionModel,
    PairEnsembleModel,
    ShearCouplingEnsembleModel,
    build_tile_cell_stats,
)
from validation.real_pipeline.transfer.pairs import (
    FULL_FEATURES,
    PAIR_OBS_COLS,
    PORTABLE_FEATURES,
    build_matched_pair_dataset,
    load_eval_observables,
)
from validation.real_pipeline.transfer.subsamples import (
    SUBSAMPLE_SPECS,
    make_subsample_candidate,
)


def test_observable_allowlist_and_disjoint_truth() -> None:
    obs_set = set(OBSERVABLES)
    truth_set = set(TRUTH_COLUMNS)
    assert set(PAIR_OBS_COLS).issubset(obs_set)
    assert set(DIAG_COLS).issubset(obs_set)
    assert set(PAIR_OBS_COLS).isdisjoint(truth_set)
    assert set(DIAG_COLS).isdisjoint(truth_set)
    assert set(PORTABLE_FEATURES).issubset(set(FULL_FEATURES))
    assert "z_true" not in FULL_FEATURES


def test_all_20_subsamples_observable_only() -> None:
    assert len(SUBSAMPLE_SPECS) == 20
    t0 = tiles_for_split("train")[0]
    des = fit_des_table("dark_rc2", [t0])
    for spec in SUBSAMPLE_SPECS:
        cand = make_subsample_candidate(des, spec)
        accessed = assert_candidate_observable_only(cand, dataset="dark_rc2", tile=t0)
        assert set(accessed).isdisjoint(set(TRUTH_COLUMNS))


def test_single_pass_scorer_matches_referee_exact() -> None:
    tiles = tiles_for_split("train")[:2]
    des = fit_des_table("dark_rc2", tiles)

    sp = score_truth_suite_single_pass(
        des, tiles, dataset="dark_rc2", include_subsamples=True
    )
    rel_ref = score_candidate(
        make_des_candidate(des, name="rel_check"),
        dataset="dark_rc2",
        tiles=tiles,
        jk_unit="tile",
        ledger_path=None,
    )
    assert np.isclose(sp["overall"]["tile_jk"]["m"], rel_ref["overall"]["m"], atol=1e-12)
    assert np.isclose(
        sp["overall"]["tile_jk"]["m_err"], rel_ref["overall"]["m_err"], atol=1e-12
    )
    for bname, bref in rel_ref["bins"].items():
        assert np.isclose(sp["bins"][bname]["tile_jk"]["m"], bref["m"], atol=1e-12)

    # Check two distinct subsamples (one branch-varying snr cut, one static morphology cut)
    for spec_name in ("snr_10_15", "aper_ratio_extended"):
        spec = next(s for s in SUBSAMPLE_SPECS if s.name == spec_name)
        s_ref = score_candidate(
            make_subsample_candidate(des, spec),
            dataset="dark_rc2",
            tiles=tiles,
            jk_unit="tile",
            ledger_path=None,
        )
        assert np.isclose(
            sp["subsamples"][spec_name]["tile_jk"]["m"],
            s_ref["overall"]["m"],
            atol=1e-12,
        )
        assert np.isclose(
            sp["subsamples"][spec_name]["tile_jk"]["R_total"],
            s_ref["overall"]["R_total"],
            atol=1e-12,
        )


def test_pair_cancellation_and_five_rung_smoke() -> None:
    # Draw 10 tiles across all 10 train blocks so tile conditions are well-conditioned.
    tiles = tiles_for_split("train")[::20][:10]
    des = fit_des_table("dark_rc2", tiles)
    stats = build_tile_cell_stats(tiles, des, grid_shape=(3, 2))
    pairs = build_matched_pair_dataset(tiles, des, subsample_stride=8)

    # Verify matched-pair noise cancellation (>10x std reduction, >100x variance reduction)
    cs = pairs.cancellation_stats
    assert cs["std_reduction_factor"] > 10.0
    assert cs["var_reduction_factor"] > 100.0
    assert cs["match_rate_pair1"] > 0.90

    eval_obs = load_eval_observables(tiles[:2], des, dataset="dark_rc2")
    X = eval_obs["X"]
    w = eval_obs["w_des"]
    fnames = eval_obs["feature_names"]
    fidx = {n: i for i, n in enumerate(fnames)}

    ma = ConstantBiasModel.fit(stats)
    mb = CellReweightModel.fit(stats)
    mc = LinearConditionModel.fit(stats)
    md = PairEnsembleModel.fit(
        pairs, stats, n_members=2, hidden=(16,), steps=60, batch_size=512
    )
    me = ShearCouplingEnsembleModel.fit(
        pairs, stats, n_members=2, max_rows_per_member=4000, steps=60, batch_size=512
    )

    for pred in (
        ma.predict(),
        mb.predict(X[:, fidx["log_snr"]], X[:, fidx["log_size"]], w),
        mc.predict(X, fnames, w),
        md.predict(X, fnames, w),
        me.predict(X, fnames, w),
    ):
        assert np.isfinite(pred["m"])
        assert abs(pred["m"]) < 0.2
        assert np.isfinite(pred["m_err"])
        assert pred["m_err"] >= 0.0
