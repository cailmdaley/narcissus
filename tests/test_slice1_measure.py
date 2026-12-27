"""Tests for reading ShapePipe's catalogues and for matching them to the truth."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from narcissus.contracts import (
    CatalogMetadata,
    EllipticityType,
    InjectionFlag,
    MatchedTable,
    MeasuredCatalog,
    MorphType,
    ObjectType,
    Reddening,
    Spin2Convention,
    TruthCatalog,
)
from narcissus.measure.match import BlendFlag, match
from narcissus.measure.shapepipe import read_final_cat, run_shapepipe

pytestmark = pytest.mark.decision("images_and_psf.measurement_matching_and_response")

BAND_R = "cfis_megacam_r"


def _mag_to_nmgy(mag: np.ndarray | float) -> np.ndarray:
    return 10.0 ** (-0.4 * (np.asarray(mag, dtype=np.float64) - 22.5))


def _make_truth(
    ra: list[float] | np.ndarray,
    dec: list[float] | np.ndarray,
    flux_r: list[float] | np.ndarray,
    *,
    object_ids: list[int] | np.ndarray | None = None,
    kappa: list[float] | np.ndarray | None = None,
) -> TruthCatalog:
    ra_a = np.asarray(ra, dtype=np.float64)
    dec_a = np.asarray(dec, dtype=np.float64)
    n = len(ra_a)
    cols: dict[str, Any] = {
        "object_id": (
            np.arange(100, 100 + n, dtype=np.int64)
            if object_ids is None
            else np.asarray(object_ids, dtype=np.int64)
        ),
        "object_type": np.full(n, int(ObjectType.GALAXY), dtype=np.uint8),
        "ra": ra_a,
        "dec": dec_a,
        "z_true": np.full(n, 0.5, dtype=np.float32),
        "e1_int": np.zeros(n, dtype=np.float32),
        "e2_int": np.zeros(n, dtype=np.float32),
        "gamma1": np.zeros(n, dtype=np.float32),
        "gamma2": np.zeros(n, dtype=np.float32),
        "kappa": (
            np.zeros(n, dtype=np.float32)
            if kappa is None
            else np.asarray(kappa, dtype=np.float32)
        ),
        "weight": np.ones(n, dtype=np.float32),
        "sed_id": np.full(n, -1, dtype=np.int32),
        "morph_type": np.full(n, int(MorphType.SERSIC), dtype=np.uint8),
        "hlr": np.full(n, 0.4, dtype=np.float32),
        "sersic_n": np.ones(n, dtype=np.float32),
        "bulge_frac": np.zeros(n, dtype=np.float32),
        "bulge_hlr": np.full(n, np.nan, dtype=np.float32),
        "tomo_bin": np.zeros(n, dtype=np.int16),
        "inj_tier": np.zeros(n, dtype=np.uint8),
        "inj_weight": np.ones(n, dtype=np.float32),
        "pair_id": np.full(n, -1, dtype=np.int64),
        "rot_angle": np.zeros(n, dtype=np.float32),
        f"flux_{BAND_R}": np.asarray(flux_r, dtype=np.float32),
    }
    meta = CatalogMetadata(
        spin2=Spin2Convention.IAU,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=Reddening.EXTINCTED,
        bands=(BAND_R,),
    )
    return TruthCatalog.from_arrays(cols, metadata=meta)


def _make_measured(
    ra: list[float] | np.ndarray,
    dec: list[float] | np.ndarray,
    flux_r: list[float] | np.ndarray,
    *,
    meas_ids: list[int] | np.ndarray | None = None,
    flux_aper_r: list[float] | np.ndarray | None = None,
    flux_err_aper_r: list[float] | np.ndarray | None = None,
) -> MeasuredCatalog:
    ra_a = np.asarray(ra, dtype=np.float64)
    dec_a = np.asarray(dec, dtype=np.float64)
    n = len(ra_a)
    f_r = np.asarray(flux_r, dtype=np.float32)
    cols: dict[str, Any] = {
        "meas_id": (
            np.arange(1, n + 1, dtype=np.int64)
            if meas_ids is None
            else np.asarray(meas_ids, dtype=np.int64)
        ),
        "ra": ra_a,
        "dec": dec_a,
        "e1": np.zeros(n, dtype=np.float32),
        "e2": np.zeros(n, dtype=np.float32),
        "weight": np.ones(n, dtype=np.float32),
        "hlr_obs": np.full(n, 0.45, dtype=np.float32),
        "snr": np.full(n, 20.0, dtype=np.float32),
        "flags": np.zeros(n, dtype=np.int32),
        f"flux_{BAND_R}": f_r,
        f"flux_err_{BAND_R}": np.full(n, 0.05, dtype=np.float32),
    }
    if flux_aper_r is not None:
        cols[f"flux_aper_{BAND_R}"] = np.asarray(flux_aper_r, dtype=np.float32)
    if flux_err_aper_r is not None:
        cols[f"flux_err_aper_{BAND_R}"] = np.asarray(flux_err_aper_r, dtype=np.float32)
    meta = CatalogMetadata(
        spin2=Spin2Convention.IAU,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=Reddening.EXTINCTED,
        bands=(BAND_R,),
        detection_bands=(BAND_R,),
        adapter_version="test-adapter-1.0",
    )
    return MeasuredCatalog.from_arrays(cols, metadata=meta)


def test_hungarian_assignment_minimizes_dmag_and_respects_unmatched_cost() -> None:
    dec0 = 33.0
    arcsec = 1.0 / 3600.0
    # Crowded swap:
    #   truth 0 (m=20.0) at dec0
    #   truth 1 (m=23.0) at dec0 + 0.30"
    #   det   1 (m=20.1) at dec0 + 0.20" (closer to truth 1 than truth 0!)
    #   det   2 (m=22.9) at dec0 + 0.05" (closer to truth 0 than truth 1!)
    # Hungarian minimizing |Delta m| must pair (0 -> 1) and (1 -> 2), even though neither is nearest!
    # Plus truth 2 (m=21.0) paired with det 3 (m=23.6, |dm|=2.6 >= 2*unmatched_cost) -> stays unmatched.
    # Plus truth 3 (m=21.0) paired with det 4 (m=22.4, |dm|=1.4 < 2.0) -> matched, but is_good_match=False.
    # Plus truth 4 (m=21.0) paired with det 5 (m=21.2, |dm|=0.2 < 1.0) -> matched, is_good_match=True.
    truth = _make_truth(
        ra=[150.0, 150.0, 150.01, 150.02, 150.03],
        dec=[dec0, dec0 + 0.30 * arcsec, dec0, dec0, dec0],
        flux_r=_mag_to_nmgy([20.0, 23.0, 21.0, 21.0, 21.0]),
        object_ids=[10, 11, 12, 13, 14],
    )
    meas = _make_measured(
        ra=[150.0, 150.0, 150.01, 150.02, 150.03],
        dec=[dec0 + 0.20 * arcsec, dec0 + 0.05 * arcsec, dec0, dec0, dec0],
        flux_r=_mag_to_nmgy([20.1, 22.9, 23.6, 22.4, 21.2]),
        meas_ids=[101, 102, 103, 104, 105],
    )

    matched = match(
        truth,
        meas,
        match_radius_arcsec=0.5,
        unmatched_cost=1.0,
        dmag_limit=1.0,
    )
    assert isinstance(matched, MatchedTable)
    assert len(matched) == 5
    np.testing.assert_array_equal(matched["object_id"], [10, 11, 12, 13, 14])
    np.testing.assert_array_equal(matched["meas_id"], [101, 102, -1, 104, 105])
    np.testing.assert_array_equal(matched["detected"], [True, True, False, True, True])
    np.testing.assert_array_equal(matched["is_good_match"], [True, True, False, False, True])
    # In the crowded swap, neither 0->101 nor 1->102 was the spatially nearest detection.
    np.testing.assert_array_equal(matched["is_nearest_neighbor"], [False, False, False, True, True])
    np.testing.assert_array_equal(matched["is_unique_truth_entry"], [True, True, True, True, True])
    np.testing.assert_allclose(matched["match_sep"][0], 0.20, atol=1e-3)
    np.testing.assert_allclose(matched["match_sep"][1], 0.25, atol=1e-3)
    assert np.isnan(matched["match_sep"][2])


def test_assignment_ra_wraparound() -> None:
    # Truth at RA=359.99995, detection at RA=0.00005 at Dec=0 -> separation = 0.36 arcsec.
    truth = _make_truth(ra=[359.99995], dec=[0.0], flux_r=_mag_to_nmgy([21.0]))
    meas = _make_measured(ra=[0.00005], dec=[0.0], flux_r=_mag_to_nmgy([21.05]), meas_ids=[7])

    matched = match(truth, meas, match_radius_arcsec=0.5)
    assert bool(matched["detected"][0]) is True
    assert int(matched["meas_id"][0]) == 7
    np.testing.assert_allclose(matched["match_sep"][0], 0.36, atol=1e-3)


def test_fof_blend_groups_isolated_merged_shredded_resolved() -> None:
    arcsec = 1.0 / 3600.0
    dec0 = 33.0
    # Group A (ra=150.00): isolated (1 truth, 1 det)
    # Group B (ra=150.01): merged (2 truth, 1 det)
    # Group C (ra=150.02): shredded (1 truth, 2 det)
    # Group D (ra=150.03): resolved blend (2 truth, 2 det)
    truth = _make_truth(
        ra=[150.00, 150.01, 150.01, 150.02, 150.03, 150.03],
        dec=[
            dec0,
            dec0,
            dec0 + 0.3 * arcsec,
            dec0,
            dec0,
            dec0 + 0.3 * arcsec,
        ],
        flux_r=_mag_to_nmgy([21.0, 21.0, 22.0, 20.5, 21.0, 21.5]),
        object_ids=[1, 2, 3, 4, 5, 6],
    )
    meas = _make_measured(
        ra=[150.00, 150.01, 150.02, 150.02, 150.03, 150.03],
        dec=[
            dec0,
            dec0 + 0.1 * arcsec,
            dec0 - 0.1 * arcsec,
            dec0 + 0.2 * arcsec,
            dec0,
            dec0 + 0.3 * arcsec,
        ],
        flux_r=_mag_to_nmgy([21.0, 20.9, 20.6, 22.0, 21.0, 21.5]),
        meas_ids=[11, 21, 31, 32, 41, 42],
    )

    matched = match(truth, meas, match_radius_arcsec=0.5, fof_radius_arcsec=0.5)

    # Isolated
    assert matched["group_id"][0] == -1
    assert matched["n_input_group"][0] == 1
    assert matched["n_detec_group"][0] == 1
    assert matched["blend_flag"][0] == int(BlendFlag.ISOLATED)

    # Merged: truth 1 & 2 share group_id >= 0
    assert matched["group_id"][1] >= 0
    assert matched["group_id"][1] == matched["group_id"][2]
    assert matched["n_input_group"][1] == 2
    assert matched["n_detec_group"][1] == 1
    assert matched["blend_flag"][1] == int(BlendFlag.BLENDED_INPUT | BlendFlag.MERGED)

    # Shredded: truth 3 has 1 input, 2 detections
    assert matched["group_id"][3] >= 0
    assert matched["n_input_group"][3] == 1
    assert matched["n_detec_group"][3] == 2
    assert matched["blend_flag"][3] == int(BlendFlag.BLENDED_DETECTION | BlendFlag.SHREDDED)

    # Resolved blend: truth 4 & 5 share group_id >= 0, 2 inputs & 2 detections
    assert matched["group_id"][4] >= 0
    assert matched["group_id"][4] == matched["group_id"][5]
    assert matched["n_input_group"][4] == 2
    assert matched["n_detec_group"][4] == 2
    assert matched["blend_flag"][4] == int(BlendFlag.BLENDED_INPUT | BlendFlag.BLENDED_DETECTION)


def test_dc2_outer_join_retains_unmatched_and_skipped_truth_rows(tmp_path: Path) -> None:
    truth = _make_truth(
        ra=[150.00, 150.01, 150.02, 150.03, 150.04],
        dec=[33.0, 33.0, 33.0, 33.0, 33.0],
        flux_r=[float(_mag_to_nmgy(21.0)), float(_mag_to_nmgy(21.0)), float(_mag_to_nmgy(21.0)), 0.0, float(_mag_to_nmgy(22.0))],
        object_ids=[10, 20, 30, 40, 50],
    )
    # Place detections at ALL 5 truth positions — skipped rows (idx 1, 2) and dark row (idx 3)
    # must NOT falsely claim detections, and all 5 truth rows must survive in exact order.
    meas = _make_measured(
        ra=[150.00, 150.01, 150.02, 150.03],
        dec=[33.0, 33.0, 33.0, 33.0],
        flux_r=_mag_to_nmgy([21.0, 21.0, 21.0, 20.5]),
        meas_ids=[1, 2, 3, 4],
    )
    inj_flag = np.array(
        [
            InjectionFlag.NONE,
            InjectionFlag.FFT_SIZE_ERROR,
            InjectionFlag.WCS_FOLD_ERROR | InjectionFlag.EDGE_BUFFER,
            InjectionFlag.ZERO_FLUX,
            InjectionFlag.NONE,
        ],
        dtype=np.uint32,
    )

    matched = match(
        truth,
        meas,
        injection_flag=inj_flag,
        include_truth_columns=("inj_weight",),
        include_measured_columns=("snr",),
    )

    assert len(matched) == 5
    np.testing.assert_array_equal(matched["object_id"], [10, 20, 30, 40, 50])
    np.testing.assert_array_equal(matched["injected"], [True, False, False, True, True])
    np.testing.assert_array_equal(matched["detected"], [True, False, False, False, False])
    np.testing.assert_array_equal(matched["meas_id"], [1, -1, -1, -1, -1])
    np.testing.assert_array_equal(matched["injection_flag"], inj_flag)
    assert np.all(np.isnan(matched["match_sep"][1:]))
    assert np.isfinite(matched["snr"][0]) and np.all(np.isnan(matched["snr"][1:]))

    out_path = tmp_path / "matched_outer.parquet"
    matched.write_parquet(out_path)
    reloaded = MatchedTable.read_parquet(out_path)
    assert reloaded.metadata == matched.metadata
    assert reloaded.column_names == matched.column_names
    for col in matched.column_names:
        np.testing.assert_array_equal(reloaded[col], matched[col])


IMAGES = ("NOSHEAR", "1P", "1M", "2P", "2M")


def _write_final_cat(path: Path, per_image: bool) -> None:
    """A made-up `final_cat`: two tile rows, the first with two galaxies on some of its images.

    Each image's shapes are its own galaxies' intrinsic shapes plus 0.8 times its shear. With per-image
    detection, slot 0 of row 1 is galaxy A on three images and galaxy B on `1P` and `2M`.
    """
    h5py = pytest.importorskip("h5py")
    shape = {"A": (0.30, 0.10), "B": (-0.30, -0.10), "C": (0.05, -0.20)}
    shear = {"NOSHEAR": (0, 0), "1P": (0.01, 0), "1M": (-0.01, 0), "2P": (0, 0.01), "2M": (0, -0.01)}
    # Galaxy in each (row, slot), and None where an image has nothing there.
    slots = {im: ["A", "B", "C"] for im in IMAGES}
    slots["1P"] = slots["2M"] = ["B", "A", "C"]
    slots["1M"] = ["A", "B", None]
    if not per_image:
        slots = {im: ["A", "B", "C"] for im in IMAGES}
    cols: dict[str, np.ndarray] = {
        "NUMBER": np.array([1, 1, 2] if per_image else [1, 2, 3]),
        "TILE_UNIQUE_ID": 253246000000 + np.array([1, 1, 2] if per_image else [1, 2, 3]),
        "XWIN_WORLD": np.array([150.81, 150.81, 150.83] if per_image else [150.81, 150.82, 150.83]),
        "YWIN_WORLD": np.array([33.01, 33.01, 33.03]),
        "FLAGS": np.array([3, 3, 0]),
        "MASK_4_Stars": np.array([False, False, True]),
        "NGMIX_MCAL_FLAGS": np.array([0, 0, 0]),
    }
    if per_image:
        cols["NGMIX_SLOT"] = np.array([0, 1, 0])
    for im, found in slots.items():
        there = np.array([g is not None for g in found])
        for i in (1, 2):
            cols[f"NGMIX_G{i}_{im}"] = np.array(
                [-10.0 if g is None else shape[g][i - 1] + 0.8 * shear[im][i - 1] for g in found]
            )
            cols[f"NGMIX_G{i}_ERR_{im}"] = np.where(there, 0.05, -10.0)
            cols[f"NGMIX_G{i}_PSF_ORIG_{im}"] = np.where(there, 0.01, -10.0)
        cols[f"NGMIX_FLAGS_{im}"] = np.where(there, 0, 1)
        cols[f"NGMIX_T_{im}"] = np.where(there, 0.36, 0.0)
        cols[f"NGMIX_T_PSF_ORIG_{im}"] = np.where(there, 0.22, 0.0)
        cols[f"NGMIX_SNR_{im}"] = np.where(there, 20.0, 0.0)
        cols[f"NGMIX_FLUX_{im}"] = np.where(there, 1000.0, 0.0)
        cols[f"NGMIX_FLUX_ERR_{im}"] = np.where(there, 50.0, -1.0)
        if per_image:
            cols[f"NGMIX_DETECTED_{im}"] = there.astype(int)
            offset = np.array([{"A": 0.0, "B": 2.0, "C": 0.0, None: np.nan}[g] for g in found]) / 3600.0
            cols[f"NGMIX_RA_{im}"], cols[f"NGMIX_DEC_{im}"] = cols["XWIN_WORLD"], cols["YWIN_WORLD"] + offset
    with h5py.File(path, "w") as f:
        for name, col in cols.items():
            f[name] = col


def test_final_cat_per_image_detection_is_five_catalogues(tmp_path: Path) -> None:
    """A row's images hold different galaxies, so the response comes from mean shapes, not from rows."""
    path = tmp_path / "final_cat-253.246.hdf5"
    _write_final_cat(path, per_image=True)
    cat = read_final_cat(path)
    step = cat["mdet_step"]
    assert {s: int((step == s).sum()) for s in set(step)} == {"noshear": 3, "1p": 3, "1m": 2, "2p": 3, "2m": 3}
    assert len(np.unique(cat["meas_id"])) == len(cat)
    # Positions are each galaxy's own, and a missing detection never leaves its sentinel shape behind.
    first = (step == "1p") & (cat["ngmix_slot"] == 0) & (cat["number"] == 1)
    np.testing.assert_allclose(cat["dec"][first], 33.01 + 2.0 / 3600.0, rtol=0, atol=1e-9)
    assert cat["e1"].min() > -1.0
    np.testing.assert_array_equal(cat["sex_flags"][step == "2p"], [3, 3, 0])

    # Galaxies A and B only: each image holds both, in whichever slots.
    pair = cat["number"] == 1
    mean = {s: np.average([cat["e1"], cat["e2"]], axis=1, weights=cat["weight"] * pair * (step == s)) for s in set(step)}
    response = np.stack([(mean[f"{j}p"] - mean[f"{j}m"]) / 0.02 for j in (1, 2)], axis=1)
    np.testing.assert_allclose(response, 0.8 * np.eye(2), atol=1e-5)
    np.testing.assert_allclose(mean["noshear"], 0.0, atol=1e-6)

    # The same numbers differenced along each row, as is right for one detection, give nonsense here.
    h5py = pytest.importorskip("h5py")
    with h5py.File(path) as f:
        by_row = (f["NGMIX_G1_1P"][:1] - f["NGMIX_G1_1M"][:1]) / 0.02
    assert abs(by_row[0] - 0.8) > 10.0


def test_final_cat_detected_once(tmp_path: Path) -> None:
    path = tmp_path / "final_cat-253.246.hdf5"
    _write_final_cat(path, per_image=False)
    cat = read_final_cat(path)
    galaxies = cat["mdet_step"] == "noshear"
    assert len(cat) == 15 and galaxies.sum() == 3
    np.testing.assert_allclose(cat["ra"][galaxies], [150.81, 150.82, 150.83])
    np.testing.assert_allclose(cat["hlr_obs"][galaxies], np.sqrt(0.36 * np.log(2.0)), rtol=1e-6)
    np.testing.assert_allclose(cat[f"flux_{BAND_R}"][galaxies], 1.0, rtol=1e-6)

    cat.write_parquet(tmp_path / "cat.parquet")
    again = MeasuredCatalog.read_parquet(tmp_path / "cat.parquet")
    assert again.metadata == cat.metadata and again.column_names == cat.column_names


def test_run_shapepipe_passes_the_config_through(tmp_path: Path) -> None:
    """Unknown settings reach ShapePipe unchanged; only this run's paths are added."""
    yaml = pytest.importorskip("yaml")
    sp = tmp_path / "shapepipe/workflow/bin/sp"
    sp.parent.mkdir(parents=True)
    sp.write_text('#!/bin/sh\necho "$*" > "$(dirname "$3")/called"\n[ -e "$(dirname "$3")/finish" ] && touch "$(dirname "$3")/COMPLETE.json"\nexit 0\n')
    sp.chmod(0o755)
    config = {"machine": "candide", "new_option": {"a": [1, 2]}, "inputs": {"masks": "/masks"}}
    out = tmp_path / "run_a"
    args = (tmp_path / "tiles", tmp_path / "exp", ["253.246"], config, out)
    with pytest.raises(RuntimeError, match="did not finish"):
        run_shapepipe(*args, shapepipe=tmp_path / "shapepipe")
    (out / "finish").touch()
    cats = run_shapepipe(*args, shapepipe=tmp_path / "shapepipe")
    assert cats == {"253.246": out / "products/tiles/25/253.246/final_cat-253.246.hdf5"}
    assert (out / "called").read_text().split() == ["run", "-c", str(out / "run.yaml")]
    written = yaml.safe_load((out / "run.yaml").read_text())
    assert written["new_option"] == {"a": [1, 2]} and written["inputs"]["masks"] == "/masks"
    assert written["inputs"]["tiles"] == str(tmp_path / "tiles") and written["input_type"] == "image_sims"
    assert "retrieve" not in written


def test_match_empty_catalogs() -> None:
    empty_truth = _make_truth([], [], [])
    empty_meas = _make_measured([], [], [])
    m_both = match(empty_truth, empty_meas)
    assert len(m_both) == 0

    truth = _make_truth([150.0], [33.0], [10.0])
    m_no_det = match(truth, empty_meas)
    assert len(m_no_det) == 1
    assert bool(m_no_det["detected"][0]) is False
    assert int(m_no_det["meas_id"][0]) == -1


def test_match_refuses_spin2_mismatch_and_read_final_cat_flips_healpix(tmp_path: Path) -> None:
    truth_iau = _make_truth([150.0], [33.0], [10.0])
    meas_iau = _make_measured([150.0], [33.0], [10.0])
    hp_meta = CatalogMetadata(
        spin2=Spin2Convention.HEALPIX,
        ellipticity_type=meas_iau.metadata.ellipticity_type,
        reddening=meas_iau.metadata.reddening,
        bands=meas_iau.metadata.bands,
        detection_bands=meas_iau.metadata.detection_bands,
        adapter_version=meas_iau.metadata.adapter_version,
    )
    meas_hp = MeasuredCatalog(table=meas_iau.table, metadata=hp_meta)
    with pytest.raises(ValueError, match="Spin-2 convention mismatch"):
        match(truth_iau, meas_hp)

    path = tmp_path / "final_cat-253.246.hdf5"
    _write_final_cat(path, per_image=False)
    cat_iau = read_final_cat(path, spin2=Spin2Convention.IAU)
    cat_hp = read_final_cat(path, spin2=Spin2Convention.HEALPIX)
    assert cat_hp.metadata.spin2 is Spin2Convention.HEALPIX
    np.testing.assert_array_equal(cat_hp["e1"], cat_iau["e1"])
    np.testing.assert_array_equal(cat_hp["e2"], -cat_iau["e2"])
    np.testing.assert_array_equal(cat_hp["psf_e2"], -cat_iau["psf_e2"])
    step_iau = cat_iau["mdet_step"]
    step_hp = cat_hp["mdet_step"]
    expected_steps = np.where(step_iau == "2p", "2m", np.where(step_iau == "2m", "2p", step_iau))
    np.testing.assert_array_equal(step_hp, expected_steps)
    # Flipping e2 and swapping 2p/2m preserves positive metacalibration responses R11 and R22.
    for cat in (cat_iau, cat_hp):
        s = cat["mdet_step"]
        r11 = float(cat["e1"][s == "1p"].mean() - cat["e1"][s == "1m"].mean()) / 0.02
        r22 = float(cat["e2"][s == "2p"].mean() - cat["e2"][s == "2m"].mean()) / 0.02
        assert np.isclose(r11, 0.8)
        assert np.isclose(r22, 0.8)



def test_sep_does_not_select_on_measured_shape():
    """Noise takes some small galaxies past the unit disc; `run_sep` keeps their direction at its edge."""
    galsim = pytest.importorskip("galsim")
    pytest.importorskip("sep")
    from narcissus.measure import sep as quick

    scale, n, half = 0.187, 60, 16
    psf = galsim.Moffat(beta=3.5, fwhm=0.8)
    stamp = galsim.Convolve(psf, galsim.Pixel(scale)).drawImage(nx=33, ny=33, scale=scale, method="no_pixel").array
    galaxy = galsim.Convolve(galsim.Exponential(half_light_radius=0.15).shear(g1=0.5), psf)
    noise = np.random.default_rng(3).normal(0.0, 1.0, (n, 33, 33))
    data = np.concatenate(galaxy.withFlux(120.0).drawImage(nx=33, ny=33, scale=scale).array + noise, axis=1)
    e1, e2 = quick._measure_hsm_shapes(data, half + 33 * np.arange(n), np.full(n, half), stamp,
                                       pixel_scale=scale, flip_e2=False, stamp_size=33)
    raw = [galsim.hsm.EstimateShear(galsim.Image(np.ascontiguousarray(data[:, 33 * i:33 * (i + 1)]), scale=scale),
                                    galsim.Image(np.ascontiguousarray(stamp, dtype=float), scale=scale), strict=False)
           for i in range(n)]
    ran = np.array([r.error_message == "" for r in raw])
    distortion = np.array([[r.corrected_e1, r.corrected_e2] for r in raw])
    beyond = ran & (np.hypot(*distortion.T) > 1.0)
    assert beyond.any()
    np.testing.assert_array_equal(np.isfinite(e1), ran)
    g = np.stack([e1, e2], axis=-1)[beyond]
    assert np.all(np.hypot(*g.T) < 1.0)
    np.testing.assert_allclose(np.arctan2(*g.T), np.arctan2(*distortion[beyond].T), atol=1e-5)
