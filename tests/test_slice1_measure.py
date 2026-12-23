"""Unit tests for Slice 1 measurement adapters and baseline-aware truth matching."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from astropy.io import fits
from astropy.wcs import WCS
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
from narcissus.measure import (
    sextractor_fits_to_measured_catalog,
)
from narcissus.measure.match import BaselineMatchFlag, BlendFlag, match
from narcissus.measure.shapepipe import read_final_cat, run_shapepipe

pytestmark = pytest.mark.decision("images_and_psf.measurement_matching_and_response")

BAND_R = "cfis_megacam_r"
BAND_G = "hsc_g"


def _mag_to_nmgy(mag: np.ndarray | float) -> np.ndarray:
    return 10.0 ** (-0.4 * (np.asarray(mag, dtype=np.float64) - 22.5))


def _make_truth(
    ra: list[float] | np.ndarray,
    dec: list[float] | np.ndarray,
    flux_r: list[float] | np.ndarray,
    *,
    object_ids: list[int] | np.ndarray | None = None,
    flux_g: list[float] | np.ndarray | None = None,
    kappa: list[float] | np.ndarray | None = None,
) -> TruthCatalog:
    ra_a = np.asarray(ra, dtype=np.float64)
    dec_a = np.asarray(dec, dtype=np.float64)
    n = len(ra_a)
    bands = (BAND_R,) if flux_g is None else (BAND_R, BAND_G)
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
    if flux_g is not None:
        cols[f"flux_{BAND_G}"] = np.asarray(flux_g, dtype=np.float32)
    meta = CatalogMetadata(
        spin2=Spin2Convention.IAU,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=Reddening.EXTINCTED,
        bands=bands,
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
    flux_g: list[float] | np.ndarray | None = None,
) -> MeasuredCatalog:
    ra_a = np.asarray(ra, dtype=np.float64)
    dec_a = np.asarray(dec, dtype=np.float64)
    n = len(ra_a)
    f_r = np.asarray(flux_r, dtype=np.float32)
    bands = (BAND_R,) if flux_g is None else (BAND_R, BAND_G)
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
    if flux_g is not None:
        cols[f"flux_{BAND_G}"] = np.asarray(flux_g, dtype=np.float32)
        cols[f"flux_err_{BAND_G}"] = np.full(n, 0.05, dtype=np.float32)
    if flux_aper_r is not None:
        cols[f"flux_aper_{BAND_R}"] = np.asarray(flux_aper_r, dtype=np.float32)
    if flux_err_aper_r is not None:
        cols[f"flux_err_aper_{BAND_R}"] = np.asarray(flux_err_aper_r, dtype=np.float32)
    meta = CatalogMetadata(
        spin2=Spin2Convention.IAU,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=Reddening.EXTINCTED,
        bands=bands,
        detection_bands=(BAND_R,),
        adapter_version="test-adapter-1.0",
    )
    return MeasuredCatalog.from_arrays(cols, metadata=meta)


def _tan_wcs(ra0: float = 150.834, dec0: float = 33.0, scale_arcsec: float = 0.2) -> WCS:
    w = WCS(naxis=2)
    w.wcs.crpix = [50.0, 50.0]
    w.wcs.cdelt = np.array([-scale_arcsec / 3600.0, scale_arcsec / 3600.0])
    w.wcs.crval = [ra0, dec0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w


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
        mode="assignment",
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

    matched = match(truth, meas, mode="assignment", match_radius_arcsec=0.5)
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

    matched = match(truth, meas, mode="assignment", match_radius_arcsec=0.5, fof_radius_arcsec=0.5)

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
        mode="assignment",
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


def test_balrog_two_radius_and_nan_aperture_flags() -> None:
    arcsec = 1.0 / 3600.0
    dec0 = 33.0
    # 4 truth objects:
    #   0: no real neighbor within 1.5" (real source is 2.0" away)
    #   1: injected (m=20.0) brighter than real neighbor (m=22.0) at 1.0"
    #   2: injected (m=23.0) fainter than real neighbor (m=20.0) at 0.8"
    #   3: injected (m=19.0) near a real neighbor at 1.2" whose aperture flux is NaN
    #      (and also a finite fainter real neighbor at 1.0") -> must still be REAL_NAN_APERTURE!
    #   4: injected (m=19.0) near a real neighbor with flux_err_aper <= 0 -> REAL_NAN_APERTURE!
    truth = _make_truth(
        ra=[150.00, 150.01, 150.02, 150.03, 150.04],
        dec=[dec0, dec0, dec0, dec0, dec0],
        flux_r=_mag_to_nmgy([21.0, 20.0, 23.0, 19.0, 19.0]),
    )
    meas = _make_measured(
        ra=[150.00, 150.01, 150.02, 150.03, 150.04],
        dec=[dec0, dec0, dec0, dec0, dec0],
        flux_r=_mag_to_nmgy([21.0, 20.0, 20.0, 19.0, 19.0]),
    )
    baseline_real = _make_measured(
        ra=[150.00, 150.01, 150.02, 150.03, 150.03, 150.04],
        dec=[
            dec0 + 2.0 * arcsec,
            dec0 + 1.0 * arcsec,
            dec0 + 0.8 * arcsec,
            dec0 + 1.0 * arcsec,
            dec0 + 1.2 * arcsec,
            dec0 + 0.9 * arcsec,
        ],
        flux_r=_mag_to_nmgy([19.0, 22.0, 20.0, 22.0, 15.0, 15.0]),
        flux_aper_r=[
            float(_mag_to_nmgy(19.0)),
            float(_mag_to_nmgy(22.0)),
            float(_mag_to_nmgy(20.0)),
            float(_mag_to_nmgy(22.0)),
            np.nan,
            float(_mag_to_nmgy(15.0)),
        ],
        flux_err_aper_r=[0.1, 0.1, 0.1, 0.1, np.nan, 0.0],
    )

    matched = match(
        truth,
        meas,
        mode="assignment",
        baseline_real_cat=baseline_real,
        real_neighbor_radius_arcsec=1.5,
    )
    np.testing.assert_array_equal(
        matched["has_real_within_1p5"], [False, True, True, True, True]
    )
    np.testing.assert_array_equal(
        matched["match_flag_1p5"],
        [
            int(BaselineMatchFlag.NO_REAL_NEIGHBOR),
            int(BaselineMatchFlag.INJECTED_DOMINATES),
            int(BaselineMatchFlag.REAL_DOMINATES),
            int(BaselineMatchFlag.REAL_NAN_APERTURE),
            int(BaselineMatchFlag.REAL_NAN_APERTURE),
        ],
    )


def test_segmap_multiband_matching_and_companion_indices(tmp_path: Path) -> None:
    wcs = _tan_wcs(ra0=150.834, dec0=33.0, scale_arcsec=0.2)
    ny, nx = 100, 100
    seg_r = np.zeros((ny, nx), dtype=np.int32)
    seg_g = np.zeros((ny, nx), dtype=np.int32)

    # Object 0 (isolated): pixel (20, 20) -> label 10 in both r and g.
    seg_r[18:23, 18:23] = 10
    seg_g[18:23, 18:23] = 10

    # Objects 1 & 2 (unresolved blend on shared label 20): pixels (50, 50) and (51, 50).
    seg_r[48:53, 48:54] = 20
    seg_g[48:53, 48:54] = 20

    # Object 3 (shredded): pixel (75, 75) on label 30, companion shred label 31 at (76, 75).
    seg_r[74:77, 74:76] = 30
    seg_r[74:77, 76:78] = 31

    # Object 4 (r-dropout): sky in r (0), label 40 in g at (30, 75).
    seg_g[73:78, 28:33] = 40

    pix_x = np.array([20.0, 50.0, 51.0, 75.0, 30.0])
    pix_y = np.array([20.0, 50.0, 50.0, 75.0, 75.0])
    ra_t, dec_t = wcs.pixel_to_world_values(pix_x, pix_y)

    # Measured centroids for labels [10, 20, 30, 31, 40].
    m_x = np.array([20.0, 50.2, 75.0, 76.5, 30.0])
    m_y = np.array([20.0, 50.0, 75.0, 75.0, 75.0])
    ra_m, dec_m = wcs.pixel_to_world_values(m_x, m_y)

    truth = _make_truth(
        ra=ra_t,
        dec=dec_t,
        flux_r=_mag_to_nmgy([21.0, 20.5, 22.5, 21.0, 25.0]),
        flux_g=_mag_to_nmgy([21.5, 21.0, 23.0, 21.5, 22.0]),
        object_ids=[1000, 1001, 1002, 1003, 1004],
    )
    meas = _make_measured(
        ra=ra_m,
        dec=dec_m,
        flux_r=_mag_to_nmgy([21.0, 20.6, 21.1, 23.0, 24.8]),
        flux_g=_mag_to_nmgy([21.5, 21.0, 21.5, 23.5, 22.1]),
        meas_ids=[10, 20, 30, 31, 40],
    )

    matched = match(
        truth,
        meas,
        mode="segmap",
        segmap={BAND_R: seg_r, BAND_G: seg_g},
        wcs={BAND_R: wcs, BAND_G: wcs},
        match_radius_arcsec=0.5,
    )

    np.testing.assert_array_equal(matched["meas_id"], [10, 20, 20, 30, 40])
    np.testing.assert_array_equal(matched["detected"], [True, True, True, True, True])
    np.testing.assert_array_equal(matched["segmap_n_bands_matched"], [2, 2, 2, 1, 1])

    # Shared label 20: truth 1 (m=20.5 vs 20.6) is primary unique entry; truth 2 is companion.
    np.testing.assert_array_equal(
        matched["is_unique_truth_entry"], [True, True, False, True, True]
    )
    assert list(matched["companion_truth_ids"][0]) == []
    assert list(matched["companion_truth_ids"][1]) == [1002]
    assert list(matched["companion_truth_ids"][2]) == [1001]
    assert matched["blend_flag"][1] == int(BlendFlag.BLENDED_INPUT | BlendFlag.MERGED)

    # Shredded object 3 sees companion detection 31 within 0.5".
    assert list(matched["companion_meas_ids"][3]) == [31]
    assert matched["blend_flag"][3] == int(BlendFlag.BLENDED_DETECTION | BlendFlag.SHREDDED)

    # Parquet round-trip with Arrow list<int64> companion columns.
    out_path = tmp_path / "segmap_matched.parquet"
    matched.write_parquet(out_path)
    reloaded = MatchedTable.read_parquet(out_path)
    assert reloaded.table.equals(matched.table)


def test_sextractor_fits_to_measured_catalog_contract(tmp_path: Path) -> None:
    # Build synthetic FITS_LDAC table matching SExtractor output schema.
    n = 4
    cols = fits.ColDefs(
        [
            fits.Column(name="NUMBER", format="J", array=np.array([1, 2, 3, 4], dtype=np.int32)),
            fits.Column(name="XWIN_WORLD", format="D", array=np.array([150.81, 150.82, 150.83, 150.84], dtype=np.float64)),
            fits.Column(name="YWIN_WORLD", format="D", array=np.array([33.01, 33.02, 33.03, 33.04], dtype=np.float64)),
            # At ZP=30.0, 1000 ADU = 1.0 nanomaggy (m_AB = 22.5).
            fits.Column(name="FLUX_AUTO", format="E", array=np.array([1000.0, 2500.0, 500.0, 100.0], dtype=np.float32)),
            fits.Column(name="FLUXERR_AUTO", format="E", array=np.array([50.0, 80.0, 25.0, 20.0], dtype=np.float32)),
            fits.Column(name="FLUX_APER", format="E", array=np.array([800.0, 2000.0, 400.0, 90.0], dtype=np.float32)),
            fits.Column(name="FLUXERR_APER", format="E", array=np.array([40.0, 60.0, 0.0, 15.0], dtype=np.float32)),
            fits.Column(name="FLUX_RADIUS", format="E", array=np.array([2.5, 3.0, 2.0, 1.5], dtype=np.float32)),
            fits.Column(name="SNR_WIN", format="E", array=np.array([25.0, 40.0, 18.0, 5.5], dtype=np.float32)),
            fits.Column(name="FLAGS", format="I", array=np.array([0, 0, 2, 16], dtype=np.int16)),
            fits.Column(name="MAG_AUTO", format="E", array=np.array([22.5, 21.5, 23.25, 25.0], dtype=np.float32)),
            fits.Column(name="FWHM_IMAGE", format="E", array=np.array([3.5, 4.0, 3.2, 3.0], dtype=np.float32)),
            fits.Column(name="FWHM_WORLD", format="E", array=np.array([3.5, 4.0, 3.2, 3.0], dtype=np.float32) * 0.1857 / 3600.0),
        ]
    )
    hdu = fits.BinTableHDU.from_columns(cols, name="LDAC_OBJECTS")
    cat_path = tmp_path / "sexcat.fits"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(cat_path)

    meas = sextractor_fits_to_measured_catalog(
        cat_path,
        band=BAND_R,
        zeropoint=30.0,
        pixel_scale_arcsec=0.185768,
    )
    assert isinstance(meas, MeasuredCatalog)
    assert meas.metadata.spin2 is Spin2Convention.IAU
    assert meas.metadata.ellipticity_type is EllipticityType.SHEAR
    assert meas.metadata.detection_bands == (BAND_R,)
    assert meas["ra"].dtype == np.float64
    assert meas["dec"].dtype == np.float64
    np.testing.assert_allclose(meas[f"flux_{BAND_R}"], [1.0, 2.5, 0.5, 0.1], rtol=1e-6)
    np.testing.assert_allclose(meas[f"flux_err_{BAND_R}"], [0.05, 0.08, 0.025, 0.02], rtol=1e-6)
    np.testing.assert_allclose(meas["hlr_obs"], np.array([2.5, 3.0, 2.0, 1.5]) * 0.185768, rtol=1e-5)
    # Row 2 had FLUXERR_APER == 0 -> flux_aper must be NaN for Balrog safety.
    assert np.isnan(meas[f"flux_aper_{BAND_R}"][2])
    assert np.isclose(meas[f"flux_aper_{BAND_R}"][0], 0.8)
    assert "mag_auto" in meas.extra_columns

    out_pq = tmp_path / "sex_measured.parquet"
    meas.write_parquet(out_pq)
    reloaded = MeasuredCatalog.read_parquet(out_pq)
    assert reloaded.metadata == meas.metadata
    assert reloaded.column_names == meas.column_names
    for col in meas.column_names:
        np.testing.assert_array_equal(reloaded[col], meas[col])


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
    assert "r11" not in cat.column_names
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
    np.testing.assert_allclose(cat["r11"][galaxies], 0.8, atol=1e-5)
    assert np.all(np.isnan(cat["r11"][~galaxies]))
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
    sp.write_text('#!/bin/sh\necho "$SP_PROFILE $*" > "$(dirname "$4")/called"\n[ -e "$(dirname "$4")/finish" ] && touch "$(dirname "$4")/COMPLETE.json"\nexit 0\n')
    sp.chmod(0o755)
    config = {"machine": "candide", "new_option": {"a": [1, 2]}, "inputs": {"masks": "/masks"}}
    out = tmp_path / "run_a"
    args = (tmp_path / "tiles", tmp_path / "exp", ["253.246"], config, out)
    with pytest.raises(RuntimeError, match="did not finish"):
        run_shapepipe(*args, shapepipe=tmp_path / "shapepipe")
    (out / "finish").touch()
    cats = run_shapepipe(*args, shapepipe=tmp_path / "shapepipe")
    assert cats == {"253.246": out / "products/tiles/25/253.246/final_cat-253.246.hdf5"}
    assert (out / "called").read_text().split() == ["candide", "run", "--in-allocation", "-c", str(out / "run.yaml")]
    written = yaml.safe_load((out / "run.yaml").read_text())
    assert written["new_option"] == {"a": [1, 2]} and written["inputs"]["masks"] == "/masks"
    assert written["inputs"]["tiles"] == str(tmp_path / "tiles") and written["input_type"] == "image_sims"


def test_match_empty_catalogs() -> None:
    empty_truth = _make_truth([], [], [])
    empty_meas = _make_measured([], [], [])
    m_both = match(empty_truth, empty_meas, baseline_real_cat=empty_meas)
    assert len(m_both) == 0
    assert "has_real_within_1p5" in m_both.column_names

    truth = _make_truth([150.0], [33.0], [10.0])
    m_no_det = match(truth, empty_meas)
    assert len(m_no_det) == 1
    assert bool(m_no_det["detected"][0]) is False
    assert int(m_no_det["meas_id"][0]) == -1


def test_balrog_dominance_compares_total_flux_not_small_aperture() -> None:
    """REAL_DOMINATES compares total truth flux against total real flux (FLUX_AUTO), not small FLUX_APER."""
    arcsec = 1.0 / 3600.0
    truth = _make_truth([150.0], [33.0], [6.0])
    meas = _make_measured([150.0], [33.0], [16.0])
    # Real neighbor has total flux 10.0 > truth 6.0, but small fixed aperture flux 3.7 < 6.0
    baseline_real = _make_measured(
        [150.0], [33.0 + 0.6 * arcsec], flux_r=[10.0], flux_aper_r=[3.7]
    )
    matched = match(truth, meas, baseline_real_cat=baseline_real)
    assert bool(matched["has_real_within_1p5"][0]) is True
    assert int(matched["match_flag_1p5"][0]) == int(BaselineMatchFlag.REAL_DOMINATES)
