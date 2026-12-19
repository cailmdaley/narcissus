"""Tests for the UNIONS real-pipeline referee: allowlist, split, cache, scorer, and S8 map."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from validation.real_pipeline.cache import (
    load_balrog_truth_match,
    load_obs,
    load_truth,
)
from validation.real_pipeline.s8_map import S8ResponseMap, predict_s8
from validation.real_pipeline.schema import (
    ARMS,
    BRANCH_OBSERVABLE_KEYS,
    CACHE_DIR,
    G_IN,
    H_MCAL,
    OBSERVABLES,
    TRUTH_COLUMNS,
    Z_BIN_NAMES,
)
from validation.real_pipeline.scorer import (
    TruthAccessError,
    assert_candidate_observable_only,
    compare_candidates,
    metacal_select,
    preselect_mask,
    score_candidate,
)
from validation.real_pipeline.split import (
    TEST_BLOCKS,
    TRAIN_BLOCKS,
    VAL_BLOCKS,
    load_split,
    tiles_for_split,
)

CACHE_READY = (CACHE_DIR / "manifest.json").exists()


# ---- 1. Allowlist and schema separation ----


def test_observables_allowlist_disjoint_from_truth():
    assert isinstance(OBSERVABLES, tuple)
    assert len(OBSERVABLES) == len(set(OBSERVABLES)), "Duplicate names in OBSERVABLES"
    assert len(TRUTH_COLUMNS) == len(set(TRUTH_COLUMNS)), (
        "Duplicate names in TRUTH_COLUMNS"
    )
    overlap = set(OBSERVABLES) & set(TRUTH_COLUMNS)
    assert not overlap, f"Observable/truth overlap: {overlap}"

    branch_overlap = set(BRANCH_OBSERVABLE_KEYS) & set(TRUTH_COLUMNS)
    assert not branch_overlap, f"Branch observable/truth overlap: {branch_overlap}"

    # Branch view must not expose sheared-branch columns directly (prevents cross-branch leakage).
    for suf in ("1P", "1M", "2P", "2M"):
        leaked = [k for k in BRANCH_OBSERVABLE_KEYS if k.endswith(f"_{suf}")]
        assert not leaked, f"Branch view exposes branch-specific keys: {leaked}"


@pytest.mark.skipif(not CACHE_READY, reason="Cache not yet built")
def test_cache_physical_separation_size_and_joinability():
    manifest = json.loads((CACHE_DIR / "manifest.json").read_text())
    assert manifest["total_gb"] <= 15.0, (
        f"Cache exceeded 15 GB cap: {manifest['total_gb']} GB"
    )

    # Spot-check dark_rc2 and Balrog obs/truth schemas and row alignment.
    for ds, id_col in (("dark_rc2", "TRUTH_ID"), ("b0_balrog", "INJ_OBJECT_ID")):
        tile = min((CACHE_DIR / "obs" / ds).iterdir()).name
        for arm in ARMS:
            obs_path = CACHE_DIR / "obs" / ds / tile / f"{arm}.parquet"
            disk_cols = set(pq.read_schema(obs_path).names)
            assert disk_cols <= set(OBSERVABLES), (
                f"Unexpected obs cols: {disk_cols - set(OBSERVABLES)}"
            )
            assert not (disk_cols & set(TRUTH_COLUMNS)), (
                f"Truth leak on disk: {disk_cols & set(TRUTH_COLUMNS)}"
            )

        # Loader rejects every truth column and any unknown column.
        for tcol in TRUTH_COLUMNS:
            with pytest.raises(ValueError, match="OBSERVABLES allowlist"):
                load_obs(ds, tile, "1p2z", columns=[tcol])
        with pytest.raises(ValueError, match="OBSERVABLES allowlist"):
            load_obs(ds, tile, "1p2z", columns=["NON_EXISTENT_COL"])

        # Obs and truth align 1-to-1 via TILE_UNIQUE_ID.
        obs_p = load_obs(
            ds,
            tile,
            "1p2z",
            columns=[
                "TILE_UNIQUE_ID",
                "NEIGH_DIST_ARCSEC",
                "NEIGH_COUNT_2ARCSEC",
                "NEIGH_COUNT_5ARCSEC",
                "TILE_SEEING_FWHM",
                "TILE_DEPTH_MAG",
                "TILE_DET_DENSITY",
            ],
        )
        tr_p = load_truth(ds, tile, "1p2z", columns=["TILE_UNIQUE_ID", id_col])
        tr_m = load_truth(ds, tile, "1m2z", columns=["TILE_UNIQUE_ID", id_col])
        assert np.array_equal(obs_p["TILE_UNIQUE_ID"], tr_p["TILE_UNIQUE_ID"])

        # Same galaxy is joinable across 1p2z and 1m2z via TRUTH_ID / INJ_OBJECT_ID.
        ids_p = tr_p[id_col][tr_p[id_col] >= 0]
        ids_m = tr_m[id_col][tr_m[id_col] >= 0]
        overlap_frac = len(np.intersect1d(ids_p, ids_m)) / max(len(np.unique(ids_p)), 1)
        assert overlap_frac > 0.95

        # Derived observables are physically sensible.
        assert np.all(
            obs_p["NEIGH_DIST_ARCSEC"][np.isfinite(obs_p["NEIGH_DIST_ARCSEC"])] > 0
        )
        assert np.all(obs_p["NEIGH_COUNT_5ARCSEC"] >= obs_p["NEIGH_COUNT_2ARCSEC"])
        assert np.all(obs_p["NEIGH_COUNT_2ARCSEC"] >= 0)
        assert 0.3 < float(obs_p["TILE_SEEING_FWHM"][0]) < 1.5
        assert 20.0 < float(obs_p["TILE_DEPTH_MAG"][0]) < 28.0
        assert float(obs_p["TILE_DET_DENSITY"][0]) > 0.0

    # Balrog truth_match includes undetected injections too.
    b_tile = min((CACHE_DIR / "obs" / "b0_balrog").iterdir()).name
    tm = load_balrog_truth_match(
        "b0_balrog", b_tile, "1p2z", columns=["DETECTED", "INJ_OBJECT_ID"]
    )
    assert tm["DETECTED"].any() and (~tm["DETECTED"]).any()


@pytest.mark.skipif(not CACHE_READY, reason="Cache not yet built")
def test_candidate_truth_leak_detection():
    # Valid observable-only candidate passes.
    def good_candidate(obs):
        sel = preselect_mask(obs) & metacal_select(obs)
        return np.where(sel, 1.0, 0.0)

    accessed = assert_candidate_observable_only(good_candidate)
    assert accessed <= set(BRANCH_OBSERVABLE_KEYS)

    # Candidates probing truth columns via [], .get(), or `in` must fail.
    for tcol in ("Z_TRUE", "N_TRUTH", "G1_TRUE", "R_REAL_ARCSEC", "MAG_TRUE"):

        def sneaky_getitem(obs, col=tcol):
            _ = obs[col]
            return np.ones(obs.n_rows)

        def sneaky_get(obs, col=tcol):
            _ = obs.get(col)
            return np.ones(obs.n_rows)

        def sneaky_in(obs, col=tcol):
            _ = col in obs
            return np.ones(obs.n_rows)

        for fn in (sneaky_getitem, sneaky_get, sneaky_in):
            with pytest.raises(TruthAccessError):
                assert_candidate_observable_only(fn)

    # Candidate trying to peek at another metacal branch directly must fail.
    def cross_branch(obs):
        _ = obs["NGMIX_G1_1P"]
        return np.ones(obs.n_rows)

    with pytest.raises(KeyError):
        assert_candidate_observable_only(cross_branch)


# ---- 2. Frozen block split ----


def test_frozen_block_split():
    sp = load_split()
    assert tuple(sp["blocks"]["test"]) == TEST_BLOCKS == (0, 4, 8, 12, 16)
    assert tuple(sp["blocks"]["val"]) == VAL_BLOCKS == (1, 5, 9, 13, 17)
    assert (
        tuple(sp["blocks"]["train"])
        == TRAIN_BLOCKS
        == (2, 3, 6, 7, 10, 11, 14, 15, 18, 19)
    )

    tr = set(tiles_for_split("train"))
    va = set(tiles_for_split("val"))
    te = set(tiles_for_split("test"))
    assert len(tr) == 200
    assert len(va) == 100
    assert len(te) == 100
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
    assert len(tr | va | te) == 400


# ---- 3. Synthetic sheared-arm scorer invariants & mutation checks ----


def _make_synthetic_cache(tmp_path: Path, *, seed: int = 123, n_per_tile: int = 8000):
    """Build a tiny 2-block, 2-tile synthetic cache with known R_g and R_sel."""
    rng = np.random.default_rng(seed)
    tiles = [("000.001", 0), ("004.001", 4)]  # both in TEST_BLOCKS to test ledger too
    meta_rows = []

    arm_shears = {
        "1p2z": (+G_IN, 0.0),
        "1m2z": (-G_IN, 0.0),
        "1z2p": (0.0, +G_IN),
        "1z2m": (0.0, -G_IN),
    }
    branch_shears = {
        "NOSHEAR": (0.0, 0.0),
        "1P": (+H_MCAL, 0.0),
        "1M": (-H_MCAL, 0.0),
        "2P": (0.0, +H_MCAL),
        "2M": (0.0, -H_MCAL),
    }

    r_true = 0.80
    snr_shear_coupling = (
        25.0  # makes S/N depend strongly on sheared ellipticity -> nonzero R_sel!
    )

    for tile, block in tiles:
        meta_rows.append(
            {
                "dataset": "dark_rc2",
                "tile": tile,
                "block": block,
                "split": "test",
                "seeing_fwhm": 0.68 if block == 0 else 0.80,
                "depth_mag": 24.5,
                "det_density": 1e5,
                "mean_arm_rows": float(n_per_tile),
            }
        )
        # Intrinsic 90-degree shape-noise-cancelled pairs shared across arms.
        half = n_per_tile // 2
        e1_h = rng.normal(0.0, 0.25, half)
        e2_h = rng.normal(0.0, 0.25, half)
        e1_0 = np.concatenate([e1_h, -e1_h])
        e2_0 = np.concatenate([e2_h, -e2_h])
        snr_h = rng.uniform(8.0, 35.0, half)
        size_h = rng.uniform(0.5, 2.0, half)
        snr_0 = np.concatenate([snr_h, snr_h])
        size_0 = np.concatenate([size_h, size_h])
        z_true = rng.uniform(0.12, 1.15, n_per_tile).astype(np.float32)
        n_truth = np.where(rng.random(n_per_tile) < 0.15, 2, 1).astype(np.int32)
        tuid = np.arange(n_per_tile, dtype=np.int64)

        for arm in ARMS:
            g1_in, g2_in = arm_shears[arm]
            obs_cols: dict[str, np.ndarray] = {
                "XWIN_WORLD": np.full(n_per_tile, 150.0, dtype=np.float64),
                "YWIN_WORLD": np.full(n_per_tile, 50.0, dtype=np.float64),
                "TILE_ID": np.full(n_per_tile, float(block), dtype=np.float64),
                "TILE_UNIQUE_ID": tuid,
                "NUMBER": tuid.astype(np.int32),
                "FLAGS": np.zeros(n_per_tile, dtype=np.int16),
                "PRIMARY": np.ones(n_per_tile, dtype=bool),
                "MASK_4_Stars": np.zeros(n_per_tile, dtype=bool),
                "MASK_8_Manual": np.zeros(n_per_tile, dtype=bool),
                "MASK_64_r": np.zeros(n_per_tile, dtype=bool),
                "MASK_1024_Maximask": np.zeros(n_per_tile, dtype=bool),
                "N_EPOCH": np.full(n_per_tile, 4, dtype=np.int32),
                "NGMIX_N_EPOCH": np.full(n_per_tile, 4, dtype=np.int32),
                "NGMIX_N_EPOCH_FAILED": np.zeros(n_per_tile, dtype=np.int32),
                "NGMIX_MCAL_FLAGS": np.zeros(n_per_tile, dtype=np.int32),
                "NGMIX_MCAL_TYPES_FAIL": np.zeros(n_per_tile, dtype=np.int32),
                "NGMIX_NEIGHBOUR_FLAG": np.zeros(n_per_tile, dtype=np.int32),
                "NGMIX_N_EPOCH_INTERP": np.zeros(n_per_tile, dtype=np.int32),
                "NGMIX_IMAFLAGS_ISO": np.zeros(n_per_tile, dtype=np.int64),
                "NGMIX_N_EPOCH_INTERP_ISO": np.zeros(n_per_tile, dtype=np.int64),
                "NGMIX_MIN_DIST_INTERP": np.full(n_per_tile, 10.0, dtype=np.float32),
                "NGMIX_MIN_DIST_NOISEFILL": np.full(n_per_tile, 10.0, dtype=np.float32),
                "NGMIX_G1_PSF_ORIG_NOSHEAR": np.zeros(n_per_tile, dtype=np.float32),
                "NGMIX_G2_PSF_ORIG_NOSHEAR": np.zeros(n_per_tile, dtype=np.float32),
                "NGMIX_T_PSF_ORIG_NOSHEAR": np.full(n_per_tile, 0.2, dtype=np.float32),
                "MAG_AUTO": np.full(n_per_tile, 22.0, dtype=np.float32),
                "MAGERR_AUTO": np.full(n_per_tile, 0.05, dtype=np.float32),
                "MAG_WIN": np.full(n_per_tile, 22.0, dtype=np.float32),
                "MAGERR_WIN": np.full(n_per_tile, 0.05, dtype=np.float32),
                "FLUX_AUTO": np.full(n_per_tile, 100.0, dtype=np.float32),
                "FLUXERR_AUTO": np.full(n_per_tile, 5.0, dtype=np.float32),
                "FLUX_APER": np.full(n_per_tile, 100.0, dtype=np.float32),
                "FLUXERR_APER": np.full(n_per_tile, 5.0, dtype=np.float32),
                "FLUX_RADIUS": np.full(n_per_tile, 2.0, dtype=np.float32),
                "SNR_WIN": snr_0.astype(np.float32),
                "FWHM_IMAGE": np.full(n_per_tile, 4.0, dtype=np.float32),
                "FWHM_WORLD": np.full(n_per_tile, 0.0002, dtype=np.float32),
                "NEIGH_DIST_ARCSEC": np.full(n_per_tile, 5.0, dtype=np.float32),
                "NEIGH_DMAG": np.zeros(n_per_tile, dtype=np.float32),
                "NEIGH_COUNT_2ARCSEC": np.zeros(n_per_tile, dtype=np.int16),
                "NEIGH_COUNT_5ARCSEC": np.ones(n_per_tile, dtype=np.int16),
                "TILE_SEEING_FWHM": np.full(
                    n_per_tile, 0.68 if block == 0 else 0.80, dtype=np.float32
                ),
                "TILE_DEPTH_MAG": np.full(n_per_tile, 24.5, dtype=np.float32),
                "TILE_DET_DENSITY": np.full(n_per_tile, 1e5, dtype=np.float32),
            }
            for suf, (dg1, dg2) in branch_shears.items():
                g1_tot = g1_in + dg1
                g2_tot = g2_in + dg2
                e1_b = e1_0 + r_true * g1_tot
                e2_b = e2_0 + r_true * g2_tot
                # Shear-coupled S/N induces genuine selection response when cut on snr > 12!
                snr_b = snr_0 + snr_shear_coupling * (e1_0 * g1_tot + e2_0 * g2_tot)
                obs_cols[f"NGMIX_G1_{suf}"] = e1_b.astype(np.float32)
                obs_cols[f"NGMIX_G2_{suf}"] = e2_b.astype(np.float32)
                obs_cols[f"NGMIX_FLAGS_{suf}"] = np.zeros(n_per_tile, dtype=np.int32)
                # Inject NaN shapes on flagged/unselected rows (0 * NaN regression test).
                obs_cols[f"NGMIX_FLAGS_{suf}"][:2] = 1
                if suf != "NOSHEAR":
                    obs_cols[f"NGMIX_G1_{suf}"][:2] = np.nan
                obs_cols[f"NGMIX_G1_ERR_{suf}"] = np.full(
                    n_per_tile, 0.05, dtype=np.float32
                )
                obs_cols[f"NGMIX_G2_ERR_{suf}"] = np.full(
                    n_per_tile, 0.05, dtype=np.float32
                )
                obs_cols[f"NGMIX_T_{suf}"] = size_0.astype(np.float32)
                obs_cols[f"NGMIX_T_ERR_{suf}"] = np.full(
                    n_per_tile, 0.05, dtype=np.float32
                )
                obs_cols[f"NGMIX_T_PSF_RECONV_{suf}"] = np.ones(
                    n_per_tile, dtype=np.float32
                )
                obs_cols[f"NGMIX_FLUX_{suf}"] = snr_b.astype(np.float32)
                obs_cols[f"NGMIX_FLUX_ERR_{suf}"] = np.ones(
                    n_per_tile, dtype=np.float32
                )

            obs_path = tmp_path / "obs" / "dark_rc2" / tile / f"{arm}.parquet"
            obs_path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table(obs_cols), obs_path)

            tr_path = tmp_path / "truth" / "dark_rc2" / tile / f"{arm}.parquet"
            tr_path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(
                pa.table(
                    {
                        "TILE_UNIQUE_ID": tuid,
                        "G1_TRUE": np.full(n_per_tile, g1_in, dtype=np.float32),
                        "G2_TRUE": np.full(n_per_tile, g2_in, dtype=np.float32),
                        "TRUTH_ID": tuid,
                        "Z_TRUE": z_true,
                        "N_TRUTH": n_truth,
                    }
                ),
                tr_path,
            )

    pq.write_table(pa.Table.from_pylist(meta_rows), tmp_path / "tiles_dark_rc2.parquet")
    return [t for t, _ in tiles]


def test_scorer_recovers_zero_bias_with_selection_response_and_ledger(tmp_path):
    tiles = _make_synthetic_cache(tmp_path)
    ledger = tmp_path / "ledger.jsonl"

    # 1. Branch-dependent weight + cut (nonzero R_sel): must recover m ≈ 0!
    def branch_aware_weight(obs):
        sel = preselect_mask(obs) & metacal_select(obs, snr_min=15.0, size_min=0.4)
        return np.where(sel, np.clip(obs["snr"] / 20.0, 0.2, 2.0), 0.0)

    res = score_candidate(
        branch_aware_weight,
        dataset="dark_rc2",
        tiles=tiles,
        name="branch_aware",
        cache_dir=tmp_path,
        ledger_path=ledger,
        caller="test",
    )
    assert abs(res["overall"]["R_shear"] - 0.80) < 1e-3
    assert (
        abs(res["overall"]["R_sel"]) > 0.05
    )  # strong genuine selection response present
    assert abs(res["overall"]["m"]) < 1e-2  # completely calibrated!
    assert abs(res["overall"]["c1"]) < 1e-3
    assert abs(res["overall"]["c2"]) < 1e-3

    # Mutation check: a candidate that selects on static SNR_WIN (ignoring branch
    # shear response) leaves R_sel == 0 and incurs a clear multiplicative bias if
    # the selection couples to the arm's sheared photometry.
    def static_cut_candidate(obs):
        return np.where(obs["SNR_WIN"] > 15.0, 1.0, 0.0)

    res_static = score_candidate(
        static_cut_candidate,
        dataset="dark_rc2",
        tiles=tiles,
        name="static_cut",
        cache_dir=tmp_path,
        ledger_path=None,
    )
    assert abs(res_static["overall"]["R_sel"]) < 1e-12

    # Test ledger received exactly one line (both tiles are in TEST_BLOCKS).
    lines = ledger.read_text().strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["candidate_name"] == "branch_aware"
    assert entry["n_test_tiles"] == 2

    # 2. Transformed-ellipticity candidate (e_score-style radial weighting): recovers m ≈ 0!
    def transformed_candidate(obs):
        sel = preselect_mask(obs) & metacal_select(obs, snr_min=15.0, size_min=0.4)
        g1 = obs["g1"].astype(np.float64)
        g2 = obs["g2"].astype(np.float64)
        r = np.hypot(g1, g2)
        rad_w = 1.0 / (1.0 + 0.5 * r * r)
        w = np.where(sel, 1.0, 0.0)
        e_hat = np.vstack([g1 * rad_w, g2 * rad_w])
        return w, e_hat

    res_t = score_candidate(
        transformed_candidate,
        dataset="dark_rc2",
        tiles=tiles,
        name="transformed",
        cache_dir=tmp_path,
        ledger_path=None,
    )
    assert res_t["transformed_ellipticity"] is True
    assert abs(res_t["overall"]["m"]) < 1e-2

    # 3. Paired self-difference is identically zero.
    diff_self = compare_candidates(res, res)
    assert diff_self["overall"]["delta_m"] == 0.0
    assert diff_self["overall"]["delta_m_err"] == 0.0
    assert diff_self["overall"]["info_gain_ratio"] == pytest.approx(1.0)
    assert diff_self["overall"]["info_gain_ratio_err"] == 0.0

    # 4. Negative weights are rejected.
    def neg_weight(obs):
        return np.full(obs.n_rows, -1.0)

    with pytest.raises(ValueError, match="negative weights"):
        score_candidate(
            neg_weight,
            dataset="dark_rc2",
            tiles=tiles,
            cache_dir=tmp_path,
            ledger_path=None,
        )


# ---- 4. S8 linear-response map ----


def test_s8_response_map_invariants():
    s8m = S8ResponseMap()
    fid = s8m.fiducial_survey
    ne = np.array(fid["n_eff_arcmin2"])
    sg = np.array(fid["sigma_gamma"])

    for mode in ("3x2pt", "shear"):
        base = s8m.predict(ne, sg, m_prior=0.01, delta_m=None, mode=mode)
        assert base["in_validity_range"] is True
        assert base["delta_s8"] == 0.0
        assert base["sigma_s8"] == pytest.approx(base["sigma_s8_fiducial"], rel=1e-12)

        # More effective galaxies -> strictly tighter sigma(S8).
        more = s8m.predict(1.25 * ne, sg, m_prior=0.01, mode=mode)
        assert more["sigma_s8"] < base["sigma_s8"]

        # Higher shape dispersion -> strictly looser sigma(S8).
        noisier = s8m.predict(ne, 1.15 * sg, m_prior=0.01, mode=mode)
        assert noisier["sigma_s8"] > base["sigma_s8"]

        # Wider m prior -> strictly looser sigma(S8).
        wider_m = s8m.predict(ne, sg, m_prior=0.02, mode=mode)
        assert wider_m["sigma_s8"] > base["sigma_s8"]

        # Exact linearity in delta_m.
        dm = np.array([-0.01, -0.015, -0.02, -0.025])
        r1 = s8m.predict(ne, sg, m_prior=0.01, delta_m=dm, mode=mode)
        r2 = s8m.predict(ne, sg, m_prior=0.01, delta_m=2.0 * dm, mode=mode)
        assert r2["delta_s8"] == pytest.approx(2.0 * r1["delta_s8"], rel=1e-12)
        assert r1["delta_s8"] < 0.0  # negative m reduces measured S8

    # Out-of-range warning triggers cleanly.
    oob = predict_s8(0.2 * ne, sg, m_prior=0.10, delta_m=[0.1, 0, 0, 0])
    assert oob["in_validity_range"] is False
    assert len(oob["validity_warnings"]) == 3


def test_committed_baselines_artifact():
    bpath = Path(__file__).with_name("baselines.json")
    data = json.loads(bpath.read_text())
    expected_rungs = {
        "release",
        "snr_gt_12",
        "snr_gt_15",
        "snr_gt_20",
        "size_gt_07",
        "size_gt_10",
        "cell_iv",
        "escore",
    }
    assert set(data["dark_rc2_test"]) == expected_rungs
    assert set(data["balrog_combined40"]) == expected_rungs
    assert set(data["dark_rc2_test_s8_map"]) == expected_rungs
    for rung in expected_rungs:
        ov = data["dark_rc2_test"][rung]["overall"]
        assert (
            np.isfinite(ov["m"]) and np.isfinite(ov["m_err"]) and ov["shear_info"] > 0
        )
        assert set(data["dark_rc2_test"][rung]["bins"]) == set(Z_BIN_NAMES)
        assert np.isfinite(data["balrog_combined40"][rung]["overall"]["m"])
