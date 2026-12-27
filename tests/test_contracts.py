"""Round-trip, invariant, and differentiability tests for `narcissus.contracts`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pyarrow.parquet as pq
import pytest

jax.config.update("jax_enable_x64", True)
from narcissus.contracts import (
    CONVENTIONS_META_KEY,
    BackgroundMode,
    CatalogMetadata,
    EllipticityType,
    ExposureTable,
    InjectionFlag,
    MatchedTable,
    MeasuredCatalog,
    MorphType,
    ObjectType,
    PsfField,
    PsfStamp,
    Reddening,
    RenderMode,
    Spin2Convention,
    StampOrigin,
    SurveyConditions,
    TruthCatalog,
    ab_magnitude,
    nanomaggies,
)
from narcissus.images.injection import (
    InjectionMask,
    NoiseCancellation,
    NoiseMetadata,
    NoiseOrder,
)
from narcissus.measure.match import BlendFlag
from narcissus.measure.shapepipe import MdetStep
from narcissus.survey.surveys.unions_conditions import (
    GAIN,
    InstrumentConfig,
    SkyConditions,
)
from narcissus.survey.surveys.unions_sky import HealpixSkyConditions

pytestmark = [pytest.mark.decision("spin2_convention"), pytest.mark.decision("images_and_psf.psf_model")]

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "one_tile"
BAND_R = "cfis_megacam_r"


def _make_measured_catalog(
    truth: TruthCatalog, *, with_metadetect: bool = False
) -> MeasuredCatalog:
    n = len(truth)
    rng = np.random.default_rng(7)
    flux_r = truth[f"flux_{BAND_R}"]
    flux_err = np.maximum(0.05 * flux_r, 0.2).astype(np.float32)
    cols: dict[str, Any] = {
        "meas_id": np.arange(10_000, 10_000 + n, dtype=np.int64),
        "ra": truth["ra"],
        "dec": truth["dec"],
        "e1": (truth["e1_int"] + truth["gamma1"]).astype(np.float32),
        "e2": (truth["e2_int"] + truth["gamma2"]).astype(np.float32),
        "weight": truth["weight"],
        "hlr_obs": np.where(np.isfinite(truth["hlr"]), truth["hlr"] * 1.1, 0.35).astype(np.float32),
        "snr": (flux_r / flux_err).astype(np.float32),
        "flags": np.zeros(n, dtype=np.int32),
        f"flux_{BAND_R}": flux_r,
        f"flux_err_{BAND_R}": flux_err,
        "psf_e1": rng.normal(0.0, 0.01, size=n).astype(np.float32),
        "psf_e2": rng.normal(0.0, 0.01, size=n).astype(np.float32),
        "psf_T": np.full(n, 0.22, dtype=np.float32),
        "sp_tile_id": np.full(n, 253246, dtype=np.int32),
    }
    if with_metadetect:
        cols["ra_noshear"] = truth["ra"]
        cols["dec_noshear"] = truth["dec"]
        cols["mdet_step"] = [MdetStep.NOSHEAR.value] * n
        cols["mfrac"] = np.full(n, 0.02, dtype=np.float32)
    meta = CatalogMetadata(
        spin2=truth.metadata.spin2,
        ellipticity_type=truth.metadata.ellipticity_type,
        reddening=truth.metadata.reddening,
        bands=truth.metadata.bands,
        detection_bands=(BAND_R,),
        adapter_version="shapepipe-v2.0",
        seed_manifest=truth.metadata.seed_manifest,
    )
    return MeasuredCatalog.from_arrays(cols, metadata=meta)


def test_one_tile_truth_fixture_roundtrip(tmp_path: Path) -> None:
    fixture_path = FIXTURE_DIR / "truth_catalog.parquet"
    cat = TruthCatalog.read_parquet(fixture_path)

    assert len(cat) == 500
    assert cat.metadata.spin2 is Spin2Convention.IAU
    assert cat.metadata.ellipticity_type is EllipticityType.SHEAR
    assert cat.metadata.reddening is Reddening.EXTINCTED
    assert cat.metadata.bands == (BAND_R,)
    assert cat.metadata.seed_manifest is not None
    assert cat.metadata.seed_manifest["population"] == 42

    assert cat["ra"].dtype == np.float64
    assert cat["dec"].dtype == np.float64
    assert set(cat["object_type"].tolist()) == {
        int(ObjectType.GALAXY),
        int(ObjectType.STAR),
        int(ObjectType.QUASAR),
    }
    assert set(cat["morph_type"].tolist()) == {
        int(MorphType.POINT),
        int(MorphType.SERSIC),
        int(MorphType.BDF),
    }
    assert np.any(cat["inj_tier"] == 0)
    assert np.any(cat["inj_tier"] > 0)
    assert np.any(cat["inj_weight"] == 1.0)
    assert np.any(cat["inj_weight"] < 1.0)
    assert np.any(cat["pair_id"] >= 0)
    assert np.any(np.isclose(cat["rot_angle"], 0.5 * np.pi))

    out_path = tmp_path / "truth_roundtrip.parquet"
    cat.write_parquet(out_path)
    reloaded = TruthCatalog.read_parquet(out_path)
    assert reloaded.metadata == cat.metadata
    assert reloaded.column_names == cat.column_names
    for col in cat.column_names:
        np.testing.assert_array_equal(reloaded[col], cat[col])


def test_truth_catalog_column_projection_and_dict_roundtrip() -> None:
    fixture_path = FIXTURE_DIR / "truth_catalog.parquet"
    subset = TruthCatalog.read_parquet(
        fixture_path, columns=["object_id", "ra", "dec", "gamma1", "gamma2"]
    )
    assert subset.column_names == ("object_id", "ra", "dec", "gamma1", "gamma2")
    assert subset.metadata.spin2 is Spin2Convention.IAU

    # TruthCatalog is Arrow/NumPy columnar first, not a registered JAX pytree.
    leaves, _ = jax.tree_util.tree_flatten(subset)
    assert leaves == [subset]

    sub_dict = subset.to_dict()
    assert sub_dict["gamma"].shape == (500, 2)
    np.testing.assert_array_equal(sub_dict["gamma"][:, 0], subset["gamma1"])

    full = TruthCatalog.read_parquet(fixture_path)
    as_dict = full.to_dict(band=BAND_R)
    rebuilt = TruthCatalog.from_dict(as_dict, band=BAND_R, metadata=full.metadata)
    np.testing.assert_array_equal(rebuilt["ra"], full["ra"])
    np.testing.assert_array_equal(rebuilt["dec"], full["dec"])
    np.testing.assert_array_equal(rebuilt["e1_int"], full["e1_int"])
    np.testing.assert_array_equal(rebuilt["gamma2"], full["gamma2"])
    pos = full[f"flux_{BAND_R}"] > 0.0
    np.testing.assert_allclose(rebuilt[f"flux_{BAND_R}"][pos], full[f"flux_{BAND_R}"][pos], rtol=1e-6)


def test_truth_catalog_with_added_shear_and_position_shearing(tmp_path: Path) -> None:
    cat = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")
    extragal = cat["object_type"] != int(ObjectType.STAR)
    stars = ~extragal
    center = (253.25, 24.85)

    # Without position shearing: only extragalactic gamma changes, stars stay fixed.
    arm_1p = cat.with_added_shear(+0.025, 0.0)
    arm_1m = cat.with_added_shear(-0.025, 0.0)
    np.testing.assert_allclose(arm_1p["gamma1"][extragal] - arm_1m["gamma1"][extragal], 0.05, atol=1e-6)
    np.testing.assert_array_equal(arm_1p["gamma1"][stars], cat["gamma1"][stars])
    np.testing.assert_array_equal(arm_1p["ra"], cat["ra"])
    assert "prelensed_ra" not in arm_1p.column_names

    # Missing tangent_center must fail when shear_positions=True.
    with pytest.raises(ValueError, match="tangent_center"):
        cat.with_added_shear(+0.025, 0.0, shear_positions=True)

    # With position shearing: extragalactic positions move, stars remain fixed, prelensed saved.
    pos_1p = cat.with_added_shear(+0.025, 0.0, shear_positions=True, tangent_center=center)
    assert "prelensed_ra" in pos_1p.column_names
    assert "prelensed_dec" in pos_1p.column_names
    assert pos_1p["prelensed_ra"].dtype == np.float64
    np.testing.assert_array_equal(pos_1p["prelensed_ra"], cat["ra"])
    np.testing.assert_array_equal(pos_1p["prelensed_dec"], cat["dec"])
    np.testing.assert_array_equal(pos_1p["ra"][stars], cat["ra"][stars])
    np.testing.assert_array_equal(pos_1p["dec"][stars], cat["dec"][stars])

    # +g1 stretches East-West (larger |ra - ra0|) and compresses North-South (smaller |dec - dec0|).
    dra_before = np.abs(cat["ra"][extragal] - center[0])
    dra_after = np.abs(pos_1p["ra"][extragal] - center[0])
    ddec_before = np.abs(cat["dec"][extragal] - center[1])
    ddec_after = np.abs(pos_1p["dec"][extragal] - center[1])
    assert np.median(dra_after / np.maximum(dra_before, 1e-6)) > 1.02
    assert np.median(ddec_after / np.maximum(ddec_before, 1e-6)) < 0.98

    # Check g2 sign flip between IAU (NW-SE stretch) and HEALPix (NE-SW stretch).
    # Place a single test galaxy due North of center (u_west=0, v_north>0):
    # under IAU g2 > 0, u_west' > 0 => West => RA decreases; under HEALPix g2 > 0, RA increases.
    cols = {name: cat[name][:1].copy() for name in cat.column_names}
    cols["object_type"][0] = int(ObjectType.GALAXY)
    cols["ra"][0] = 253.25
    cols["dec"][0] = 24.95  # +0.1 deg North of center
    cat_iau = TruthCatalog.from_arrays(cols, metadata=cat.metadata)
    cat_hp = TruthCatalog.from_arrays(
        cols,
        metadata=CatalogMetadata(
            spin2=Spin2Convention.HEALPIX,
            ellipticity_type=cat.metadata.ellipticity_type,
            reddening=cat.metadata.reddening,
            bands=cat.metadata.bands,
        ),
    )
    sheared_iau = cat_iau.with_added_shear(0.0, +0.05, shear_positions=True, tangent_center=center)
    sheared_hp = cat_hp.with_added_shear(0.0, +0.05, shear_positions=True, tangent_center=center)
    assert sheared_iau["ra"][0] < 253.25  # displaced West (NW-SE stretch)
    assert sheared_hp["ra"][0] > 253.25   # displaced East (NE-SW stretch)
    np.testing.assert_allclose(
        sheared_iau["ra"][0] - 253.25, -(sheared_hp["ra"][0] - 253.25), rtol=1e-6
    )

    # Parquet roundtrip preserves optional prelensed coordinates.
    out_path = tmp_path / "sheared.parquet"
    pos_1p.write_parquet(out_path)
    reloaded = TruthCatalog.read_parquet(out_path)
    np.testing.assert_array_equal(reloaded["prelensed_ra"], cat["ra"])
    np.testing.assert_array_equal(reloaded["prelensed_dec"], cat["dec"])


def test_position_shearing_matches_galsim_exact() -> None:
    galsim = pytest.importorskip("galsim")
    cat = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")
    center = (253.25, 24.85)
    dg1, dg2 = 0.025, -0.018
    sheared = cat.with_added_shear(dg1, dg2, shear_positions=True, tangent_center=center)

    c0 = galsim.CelestialCoord(center[0] * galsim.degrees, center[1] * galsim.degrees)
    mat = galsim.Shear(g1=dg1, g2=dg2).getMatrix()
    extragal_idx = np.flatnonzero(cat["object_type"] != int(ObjectType.STAR))[:25]
    for idx in extragal_idx:
        c = galsim.CelestialCoord(float(cat["ra"][idx]) * galsim.degrees, float(cat["dec"][idx]) * galsim.degrees)
        u, v = c0.project(c, projection="gnomonic")
        u_s, v_s = mat @ np.array([u.rad, v.rad])
        c_s = c0.deproject(u_s * galsim.radians, v_s * galsim.radians, projection="gnomonic")
        np.testing.assert_allclose(sheared["ra"][idx], c_s.ra.deg % 360.0, atol=1e-11)
        np.testing.assert_allclose(sheared["dec"][idx], c_s.dec.deg, atol=1e-11)


def test_per_row_centres_shear_companions_about_their_primary() -> None:
    galsim = pytest.importorskip("galsim")
    cat = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")
    primary = np.flatnonzero(cat["object_type"] == int(ObjectType.GALAXY))[:40]
    cols = {name: np.repeat(cat[name][primary], 2) for name in cat.column_names}
    is_companion = np.arange(80) % 2 == 1
    sky = galsim.CelestialCoord
    rng = np.random.default_rng(3)
    offsets = rng.uniform(-3.0, 3.0, (40, 2))  # (West, North) arcsec
    for i, (u, v) in enumerate(offsets):
        centre = sky(cols["ra"][2 * i] * galsim.degrees, cols["dec"][2 * i] * galsim.degrees)
        moved = centre.deproject(u * galsim.arcsec, v * galsim.arcsec)
        cols["ra"][2 * i + 1], cols["dec"][2 * i + 1] = moved.ra.deg, moved.dec.deg
    pairs = TruthCatalog.from_arrays(cols, metadata=cat.metadata)
    centres = (np.repeat(cols["ra"][::2], 2), np.repeat(cols["dec"][::2], 2))

    g = dict(g1=0.03, g2=-0.02)
    out = pairs.with_added_shear(g["g1"], g["g2"], shear_positions=True, tangent_center=centres)
    np.testing.assert_allclose(out["ra"][~is_companion], cols["ra"][::2], atol=1e-12, rtol=0)
    np.testing.assert_allclose(out["dec"][~is_companion], cols["dec"][::2], atol=1e-12, rtol=0)
    expected = offsets @ galsim.Shear(**g).getMatrix().T
    for i in range(40):
        centre = sky(out["ra"][2 * i] * galsim.degrees, out["dec"][2 * i] * galsim.degrees)
        u, v = centre.project(sky(out["ra"][2 * i + 1] * galsim.degrees, out["dec"][2 * i + 1] * galsim.degrees))
        np.testing.assert_allclose([u / galsim.arcsec, v / galsim.arcsec], expected[i], atol=1e-6)

    # A companion outside the mask (another redshift) keeps its place and shape.
    out = pairs.with_added_shear(
        g["g1"], g["g2"], shear_positions=True, tangent_center=centres, mask=~is_companion
    )
    np.testing.assert_array_equal(out["ra"][is_companion], cols["ra"][1::2])
    np.testing.assert_array_equal(out["gamma1"][is_companion], cols["gamma1"][1::2])


def test_truth_catalog_with_magnification() -> None:
    cat = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")
    extragal = cat["object_type"] != int(ObjectType.STAR)
    stars = ~extragal
    center = (253.25, 24.85)

    mag_p = cat.with_magnification(+0.01)
    np.testing.assert_allclose(mag_p["kappa"][extragal] - cat["kappa"][extragal], 0.01, atol=1e-6)
    np.testing.assert_array_equal(mag_p["kappa"][stars], cat["kappa"][stars])
    # Pre-magnification fluxes and HLR stay untouched so images.injection applies mu once.
    np.testing.assert_array_equal(mag_p[f"flux_{BAND_R}"], cat[f"flux_{BAND_R}"])
    np.testing.assert_array_equal(mag_p["hlr"], cat["hlr"])

    # Derived magnification ratio ~ 1 + 2 * dkappa = 1.02 for small kappa/gamma.
    mu_ratio = mag_p.magnification()[extragal] / cat.magnification()[extragal]
    assert np.all((mu_ratio > 1.015) & (mu_ratio < 1.026))
    np.testing.assert_array_equal(mag_p.magnification()[stars], cat.magnification()[stars])

    # Optional radial position dilation leaves stars fixed and records prelensed coords.
    mag_pos = cat.with_magnification(+0.01, magnify_positions=True, tangent_center=center)
    np.testing.assert_array_equal(mag_pos["prelensed_ra"], cat["ra"])
    np.testing.assert_array_equal(mag_pos["ra"][stars], cat["ra"][stars])
    dist_before = np.hypot(cat["ra"][extragal] - center[0], cat["dec"][extragal] - center[1])
    dist_after = np.hypot(mag_pos["ra"][extragal] - center[0], mag_pos["dec"][extragal] - center[1])
    np.testing.assert_allclose(dist_after / dist_before, 1.0 / 0.99, rtol=2e-3)


def test_truth_catalog_refuses_missing_or_bad_metadata(tmp_path: Path) -> None:
    cat = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")

    bare_path = tmp_path / "bare.parquet"
    pq.write_table(cat.table.replace_schema_metadata({}), bare_path)
    with pytest.raises(ValueError, match="Missing required Parquet convention metadata"):
        TruthCatalog.read_parquet(bare_path)

    bad_meta = {
        CONVENTIONS_META_KEY: (
            b'{"schema_version": 1, "catalog_type": "truth", "spin2": "BAD", '
            b'"ellipticity_type": "shear", "reddening": "extincted", "bands": ["cfis_megacam_r"]}'
        )
    }
    bad_path = tmp_path / "bad_enum.parquet"
    pq.write_table(cat.table.replace_schema_metadata(bad_meta), bad_path)
    with pytest.raises(ValueError, match="Invalid convention enum value"):
        TruthCatalog.read_parquet(bad_path)

    with pytest.raises(ValueError, match="Expected catalog_type='measured'"):
        MeasuredCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")


def test_truth_catalog_refuses_float32_coordinates_and_unpaired_prelensed() -> None:
    cat = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")
    cols = {name: cat[name] for name in cat.column_names}
    cols["ra"] = cols["ra"].astype(np.float32)
    with pytest.raises(ValueError, match="must be float64"):
        TruthCatalog.from_arrays(cols, metadata=cat.metadata)

    cols_unpaired = {name: cat[name] for name in cat.column_names}
    cols_unpaired["prelensed_ra"] = cat["ra"]
    with pytest.raises(ValueError, match="must be present together"):
        TruthCatalog.from_arrays(cols_unpaired, metadata=cat.metadata)


def test_measured_catalog_roundtrip_metadetect_and_missing_metadata(tmp_path: Path) -> None:
    truth = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")
    meas = _make_measured_catalog(truth, with_metadetect=True)
    assert "sp_tile_id" in meas.extra_columns
    assert meas.metadata.detection_bands == (BAND_R,)
    assert meas.metadata.adapter_version == "shapepipe-v2.0"

    out_path = tmp_path / "measured.parquet"
    meas.write_parquet(out_path)
    reloaded = MeasuredCatalog.read_parquet(out_path)
    assert reloaded.metadata == meas.metadata
    assert reloaded.table.equals(meas.table)

    meas_dict = reloaded.to_dict(["e1", "e2", "hlr_obs", "snr"])
    assert meas_dict["hlr_obs"].shape == (500,)

    # Invalid mdet_step value is refused.
    bad_cols = {name: meas[name] for name in meas.column_names}
    bad_cols["mdet_step"] = ["bad_step"] * len(meas)
    with pytest.raises(ValueError, match="Invalid mdet_step"):
        MeasuredCatalog.from_arrays(bad_cols, metadata=meas.metadata)

    # float32 ra_noshear is refused.
    bad_ra = {name: meas[name] for name in meas.column_names}
    bad_ra["ra_noshear"] = bad_ra["ra_noshear"].astype(np.float32)
    with pytest.raises(ValueError, match="must be float64"):
        MeasuredCatalog.from_arrays(bad_ra, metadata=meas.metadata)

    bare_path = tmp_path / "measured_bare.parquet"
    pq.write_table(meas.table.replace_schema_metadata({}), bare_path)
    with pytest.raises(ValueError, match="Missing required Parquet convention metadata"):
        MeasuredCatalog.read_parquet(bare_path)


def test_matched_table_outer_join_flags_and_roundtrip(tmp_path: Path) -> None:
    truth = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")
    n = 10
    detected = np.array([True, True, False, True, False, True, False, True, True, False])
    injected = np.array([True, True, True, True, False, True, False, True, True, True])
    inj_flag = np.array(
        [
            InjectionFlag.NONE,
            InjectionFlag.NONE,
            InjectionFlag.NONE,
            InjectionFlag.SATURATED,
            InjectionFlag.FFT_SIZE_ERROR,
            InjectionFlag.NONE,
            InjectionFlag.WCS_FOLD_ERROR | InjectionFlag.EDGE_BUFFER,
            InjectionFlag.NONE,
            InjectionFlag.NONE,
            InjectionFlag.ZERO_FLUX,
        ],
        dtype=np.uint32,
    )
    matched = MatchedTable.from_arrays(
        {
            "object_id": truth["object_id"][:n],
            "meas_id": np.where(detected, np.arange(100, 100 + n, dtype=np.int64), -1),
            "detected": detected,
            "injected": injected,
            "injection_flag": inj_flag,
            "match_sep": np.where(detected, 0.08, np.nan).astype(np.float32),
            "is_good_match": detected,
            "is_nearest_neighbor": detected,
            "is_unique_truth_entry": np.ones(n, dtype=np.bool_),
            "group_id": np.array([-1, 0, 0, -1, -1, 1, -1, 1, -1, -1], dtype=np.int64),
            "n_input_group": np.array([1, 2, 2, 1, 1, 2, 1, 2, 1, 1], dtype=np.int32),
            "n_detec_group": np.array([1, 1, 1, 1, 0, 2, 0, 2, 1, 0], dtype=np.int32),
            "blend_flag": np.array(
                [
                    BlendFlag.ISOLATED,
                    BlendFlag.BLENDED_INPUT | BlendFlag.MERGED,
                    BlendFlag.BLENDED_INPUT | BlendFlag.MERGED,
                    BlendFlag.ISOLATED,
                    BlendFlag.ISOLATED,
                    BlendFlag.BLENDED_INPUT | BlendFlag.BLENDED_DETECTION,
                    BlendFlag.ISOLATED,
                    BlendFlag.BLENDED_INPUT | BlendFlag.BLENDED_DETECTION,
                    BlendFlag.ISOLATED,
                    BlendFlag.ISOLATED,
                ],
                dtype=np.uint8,
            ),
            "inj_weight": truth["inj_weight"][:n],
        },
        metadata=truth.metadata,
    )
    assert len(matched) == n
    assert "inj_weight" in matched.extra_columns
    assert int(matched["injection_flag"][4]) == int(InjectionFlag.FFT_SIZE_ERROR)

    out_path = tmp_path / "matched.parquet"
    matched.write_parquet(out_path)
    reloaded = MatchedTable.read_parquet(out_path)
    assert reloaded.metadata == matched.metadata
    assert reloaded.column_names == matched.column_names
    for col in matched.column_names:
        np.testing.assert_array_equal(reloaded[col], matched[col])

    bare_path = tmp_path / "matched_bare.parquet"
    pq.write_table(matched.table.replace_schema_metadata({}), bare_path)
    with pytest.raises(ValueError, match="Missing required Parquet convention metadata"):
        MatchedTable.read_parquet(bare_path)


def test_one_tile_exposure_fixture_roundtrip_query_and_metadata(tmp_path: Path) -> None:
    exp = ExposureTable.read_parquet(FIXTURE_DIR / "exposure_table.parquet")
    assert len(exp) == 3
    assert exp.metadata.spin2 is Spin2Convention.IAU
    assert exp.metadata.survey == "unions_cfis"
    assert exp.metadata.seed_manifest is not None
    assert exp["ra_min"].dtype == np.float64
    assert np.all(exp["saturation_adu"] == 32600.0)
    assert np.all(exp["trim_offset_x"] == -32.0)
    assert np.all(exp["gain"] == np.float32(GAIN))
    assert np.all(exp["blank_sky_var_ratio"] == 1.0)

    out_path = tmp_path / "exposures_roundtrip.parquet"
    exp.write_parquet(out_path)
    reloaded = ExposureTable.read_parquet(out_path)
    assert reloaded.metadata == exp.metadata
    assert reloaded.table.equals(exp.table)

    hits = reloaded.query(253.25, 24.85, band=BAND_R)
    assert len(hits) == 3
    assert hits.metadata == exp.metadata
    assert len(reloaded.query(253.25, 24.85, band="hsc_z")) == 0
    assert len(reloaded.query(10.0, -30.0, band=BAND_R)) == 0

    # Refuses exposure Parquet file whose convention metadata is stripped.
    bare_path = tmp_path / "exposures_bare.parquet"
    pq.write_table(exp.table.replace_schema_metadata({}), bare_path)
    with pytest.raises(ValueError, match="Missing required Parquet convention metadata"):
        ExposureTable.read_parquet(bare_path)


def test_exposure_table_ra_wraparound_query() -> None:
    exp = ExposureTable.read_parquet(FIXTURE_DIR / "exposure_table.parquet")
    cols = {name: exp[name][:1] for name in exp.column_names}
    cols["ra_min"] = np.array([359.8], dtype=np.float64)
    cols["ra_max"] = np.array([0.2], dtype=np.float64)
    wrapped = ExposureTable.from_columns(cols, metadata=exp.metadata)
    assert len(wrapped.query(359.95, 24.8, band=BAND_R)) == 1
    assert len(wrapped.query(0.05, 24.8, band=BAND_R)) == 1
    assert len(wrapped.query(180.0, 24.8, band=BAND_R)) == 0


def test_psf_noise_masks_and_survey_conditions_protocols() -> None:
    # Noise ordering & injection mask invariants.
    real_noise = NoiseMetadata(
        background_mode=BackgroundMode.REAL,
        noise_order=NoiseOrder.RENDER_POISSON_THEN_ADD_BACKGROUND,
        noise_cancellation=NoiseCancellation.COMMON,
        update_variance_plane=True,
    )
    assert real_noise.update_variance_plane is True
    with pytest.raises(ValueError, match="RENDER_POISSON_THEN_ADD_BACKGROUND"):
        NoiseMetadata(
            background_mode=BackgroundMode.REAL,
            noise_order=NoiseOrder.RENDER_THEN_ADD_SYNTHETIC_NOISE,
        )
    with pytest.raises(ValueError, match="synthetic-background"):
        NoiseMetadata(
            background_mode=BackgroundMode.REAL,
            noise_order=NoiseOrder.RENDER_POISSON_THEN_ADD_BACKGROUND,
            noise_cancellation=NoiseCancellation.INVERT,
        )
    synth_noise = NoiseMetadata(
        background_mode=BackgroundMode.SYNTHETIC,
        noise_order=NoiseOrder.RENDER_THEN_ADD_SYNTHETIC_NOISE,
        noise_cancellation=NoiseCancellation.INVERT,
        blank_sky_var_ratio=1.08,
    )
    assert synth_noise.noise_cancellation is NoiseCancellation.INVERT
    assert int(InjectionMask.INJECTED | InjectionMask.INJECTED_CORE) == 3

    # PsfStamp enforces includes_pixel draw_method and TRUE_CENTER stamp origin.
    emp_stamp = PsfStamp(image=np.ones((5, 5), dtype=np.float32) / 25.0, pixel_scale=0.187)
    assert emp_stamp.includes_pixel is True
    assert emp_stamp.stamp_origin is StampOrigin.TRUE_CENTER
    assert emp_stamp.interpolant == "lanczos15"
    assert emp_stamp.draw_method == "no_pixel"

    phys_stamp = PsfStamp(
        image=np.ones((5, 5), dtype=np.float32) / 25.0,
        pixel_scale=0.187,
        includes_pixel=False,
    )
    assert phys_stamp.draw_method == "auto"

    with pytest.raises((ValueError, TypeError)):
        PsfStamp(
            image=np.ones((5, 5), dtype=np.float32),
            pixel_scale=0.187,
            stamp_origin="pixel_center",  # type: ignore[arg-type]
        )

    @dataclass(frozen=True)
    class ConstantPsf:
        includes_pixel: bool
        stamp_origin: StampOrigin = StampOrigin.TRUE_CENTER
        interpolant: str = "lanczos15"

        def eval(
            self,
            ra: float,
            dec: float,
            *,
            exp_id: int,
            ccd_id: int,
            band: str,
            sed_id: int | None = None,
            flux: float | None = None,
            color: float | Mapping[str, float] | None = None,
            render_mode: RenderMode = RenderMode.POSITION,
        ) -> PsfStamp:
            return PsfStamp(
                image=np.ones((5, 5), dtype=np.float32) / 25.0,
                pixel_scale=0.187,
                includes_pixel=self.includes_pixel,
                stamp_origin=self.stamp_origin,
                interpolant=self.interpolant,
                offset=(0.1, -0.2) if render_mode is RenderMode.POSITION else (0.0, 0.0),
            )

    @dataclass(frozen=True)
    class MockSky:
        spin2: Spin2Convention
        footprint_mask: np.ndarray

        def query(
            self,
            ra: np.ndarray | jax.Array,
            dec: np.ndarray | jax.Array,
            fields: Sequence[str],
        ) -> dict[str, np.ndarray | jax.Array]:
            n = np.asarray(ra).shape[0]
            return {f: np.ones(n, dtype=np.float32) for f in fields}

    @dataclass(frozen=True)
    class MockConditions:
        spin2: Spin2Convention
        instrument: InstrumentConfig | None
        sky: SkyConditions | None
        exposures: ExposureTable | None
        psf_true: PsfField | None
        psf_model: PsfField | None

        def query_sky(
            self,
            ra: np.ndarray | jax.Array,
            dec: np.ndarray | jax.Array,
            fields: Sequence[str],
        ) -> dict[str, np.ndarray | jax.Array]:
            assert self.sky is not None
            return self.sky.query(ra, dec, fields)

        def query_exposures(
            self,
            ra: np.ndarray,
            dec: np.ndarray,
            *,
            band: str | None = None,
        ) -> ExposureTable:
            assert self.exposures is not None
            return self.exposures.query(ra, dec, band=band)

    psf_true = ConstantPsf(includes_pixel=False)
    psf_model = ConstantPsf(
        includes_pixel=True,
    )
    assert isinstance(psf_true, PsfField)
    assert isinstance(psf_model, PsfField)

    exp = ExposureTable.read_parquet(FIXTURE_DIR / "exposure_table.parquet")
    inst = InstrumentConfig(
        name="megacam",
        pixel_scale=0.187,
        bands=(BAND_R,),
        detection_bands=(BAND_R,),
        edge_buffer_px=250,
        saturation_adu=32600.0,
        gain_default=GAIN,
    )
    sky = MockSky(spin2=Spin2Convention.IAU, footprint_mask=np.ones(12, dtype=np.float32))
    assert isinstance(sky, SkyConditions)

    cond = MockConditions(
        spin2=Spin2Convention.IAU,
        instrument=inst,
        sky=sky,
        exposures=exp,
        psf_true=psf_true,
        psf_model=psf_model,
    )
    assert isinstance(cond, SurveyConditions)
    assert cond.psf_true is not cond.psf_model

    stamp_pos = cond.psf_true.eval(
        253.25, 24.85, exp_id=2410001, ccd_id=12, band=BAND_R, render_mode=RenderMode.POSITION
    )
    stamp_cen = cond.psf_model.eval(
        253.25,
        24.85,
        exp_id=2410001,
        ccd_id=12,
        band=BAND_R,
        color={"gi": 1.2},
        render_mode=RenderMode.CENTRED,
    )
    assert stamp_pos.draw_method == "auto"
    assert stamp_cen.draw_method == "no_pixel"
    assert stamp_pos.offset == (0.1, -0.2)
    assert stamp_cen.offset == (0.0, 0.0)
    assert len(cond.query_exposures(np.array([253.25]), np.array([24.85]), band=BAND_R)) == 3


def test_healpix_sky_conditions_query_ring_and_nest_vs_healpy() -> None:
    import healpy as hp

    nside = 32
    npix = hp.nside2npix(nside)
    rng = np.random.default_rng(123)
    ra = np.concatenate([rng.uniform(0.0, 360.0, 2000), [0.0, 360.0, -15.0, 180.0, 45.0]])
    dec = np.concatenate([np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, 2000))), [90.0, -90.0, 0.0, 89.999, -89.999]])

    for nest in (False, True):
        pix_values = np.arange(npix, dtype=np.float64)
        mask = (pix_values % 3 == 0).astype(np.float32)
        sky = HealpixSkyConditions(
            nside=nside,
            footprint_mask=mask,
            maps={"pix_id": pix_values, "ebv_dust": rng.uniform(0.0, 0.2, npix).astype(np.float32)},
            spin2=Spin2Convention.IAU,
            nest=nest,
        )
        assert isinstance(sky, SkyConditions)
        assert sky.npix == npix
        assert np.isclose(sky.pixel_area_deg2, hp.nside2pixarea(nside, degrees=True), rtol=1e-14)
        assert np.isclose(
            sky.area_deg2, np.sum(mask > 0) * hp.nside2pixarea(nside, degrees=True), rtol=1e-14
        )
        assert sky.available_fields == ("footprint_mask", "ebv_dust", "pix_id")

        got = sky.query(ra, dec, ("footprint_mask", "pix_id", "ebv_dust"))
        expected_pix = hp.ang2pix(nside, np.mod(ra, 360.0), dec, nest=nest, lonlat=True)
        assert np.array_equal(got["pix_id"].astype(np.int64), expected_pix)
        assert np.array_equal(got["footprint_mask"], mask[expected_pix])

        # Scalar and empty queries preserve shape
        sc = sky.query(120.0, 35.0, ("pix_id",))
        assert sc["pix_id"].shape == ()
        assert int(sc["pix_id"]) == int(hp.ang2pix(nside, 120.0, 35.0, nest=nest, lonlat=True))
        empty = sky.query(np.array([]), np.array([]), ("pix_id",))
        assert empty["pix_id"].shape == (0,)

    with pytest.raises(KeyError, match="Unknown sky condition"):
        sky.query(ra[:5], dec[:5], ("missing_field",))
    with pytest.raises(ValueError, match="power of two"):
        HealpixSkyConditions(nside=30, footprint_mask=np.zeros(12 * 900), maps={})
    with pytest.raises(ValueError, match="shape"):
        HealpixSkyConditions(nside=16, footprint_mask=np.zeros(10), maps={})
    with pytest.raises(ValueError, match="Map 'bad'"):
        HealpixSkyConditions(nside=16, footprint_mask=np.zeros(12 * 256), maps={"bad": np.zeros(10)})


def test_healpix_sky_conditions_jax_maps_and_from_sparse() -> None:
    nside = 16
    pix = np.array([5, 100, 1000], dtype=np.int64)
    vals = np.array([24.1, np.nan, 23.7], dtype=np.float64)
    sky = HealpixSkyConditions.from_sparse(
        nside=nside,
        pixels=pix,
        maps={"depth_r": vals},
        fill_value=-1.0,
        spin2=Spin2Convention.HEALPIX,
    )
    assert np.array_equal(sky.footprint_pixels, pix)
    assert np.isclose(sky.maps["depth_r"][5], 24.1, atol=1e-5)
    assert np.isclose(sky.maps["depth_r"][100], -1.0)
    assert np.isclose(sky.maps["depth_r"][0], -1.0)

    # JAX arrays inside maps stay differentiable through query
    def loss(depth_map: jax.Array) -> jax.Array:
        s = HealpixSkyConditions(
            nside=nside,
            footprint_mask=jnp.ones(12 * nside * nside),
            maps={"depth": depth_map},
        )
        q = s.query(np.array([10.0, 120.0, 250.0]), np.array([-20.0, 15.0, 40.0]), ("depth",))
        return jnp.sum(q["depth"] ** 2)

    d0 = jnp.full(12 * nside * nside, 24.0)
    g = jax.grad(loss)(d0)
    assert np.isclose(float(jnp.sum(g)), 2.0 * 3.0 * 24.0, rtol=1e-12)


def test_unions_sky_loaders_roundtrip(tmp_path: Path) -> None:
    import pyarrow as pa

    from narcissus.survey.surveys import load_unions_maps_npz, load_unions_sky_parquet

    nside = 32
    pix = np.array([10, 25, 100, 200], dtype=np.int64)
    w = np.array([2.0, 4.0, 5.0, 1.0], dtype=np.float64)
    t_psf = np.array([0.18, 0.25, 0.0, -99.0], dtype=np.float64)

    npz_path = tmp_path / "maps_bundle.npz"
    np.savez(
        npz_path,
        nside=nside,
        pix=pix,
        N=np.array([10, 20, 25, 5], dtype=np.float64),
        w=w,
        w2=np.array([0.4, 0.8, 1.0, 0.2], dtype=np.float64),
        w2e1e1=np.array([0.04, 0.16, 0.25, 0.01], dtype=np.float64),
        w2e2e2=np.array([0.04, 0.16, 0.25, 0.01], dtype=np.float64),
        w_psf_g1=w * np.array([0.01, -0.02, 0.03, 0.0]),
        w_psf_g2=w * np.array([-0.01, 0.02, -0.01, 0.01]),
        S_star_T_psf=t_psf,
        S_star_g1_psf=np.array([0.01, 0.02, 0.01, 0.0]),
        S_star_g2_psf=np.array([-0.01, 0.01, 0.0, 0.01]),
        S_star_dg1=np.array([0.002, -0.001, 0.0, 0.0]),
        S_star_dg2=np.array([-0.001, 0.002, 0.0, 0.0]),
        S_star_dT=np.array([0.005, -0.004, 0.0, 0.0]),
        S_dust_sfd98=np.array([0.02, 0.05, -1.6375e30, 0.03]),
    )

    sky = load_unions_maps_npz(npz_path)
    assert isinstance(sky, SkyConditions)
    assert np.array_equal(sky.footprint_pixels, pix)
    # sig1 = sqrt(0.04) / 2.0 = 0.10 at pix 10
    assert np.isclose(sky.maps["sigma_shape_pix"][10], 0.10, rtol=1e-6)
    assert np.isclose(sky.maps["psf_e1"][25], -0.02, rtol=1e-6)
    # FWHM = 2 sqrt(ln 2 * T) where T > 0, NaN where T <= 0 or missing
    assert np.isclose(sky.maps["seeing_fwhm"][10], 2.0 * np.sqrt(np.log(2.0) * 0.18), rtol=1e-6)
    assert np.isnan(sky.maps["seeing_fwhm"][100])
    assert np.isnan(sky.maps["seeing_fwhm"][200])
    # HEALPix UNSEEN sentinel in dust map becomes fill (0.0)
    assert sky.maps["ebv_dust"][100] == 0.0
    assert np.isclose(sky.maps["ebv_dust"][25], 0.05, rtol=1e-6)
    # psf_q1 = (star_g1_psf + star_dg1) * star_dT
    assert np.isclose(sky.maps["psf_q1"][10], (0.01 + 0.002) * 0.005, rtol=1e-6)

    # Parquet loader round-trip
    pq_path = tmp_path / "sky_props.parquet"
    tbl = pa.table(
        {
            "pix": pa.array(pix, type=pa.int64()),
            "depth_r": pa.array([24.2, 23.8, 24.5, 24.0], type=pa.float32()),
            "ebv_dust": pa.array([0.02, 0.04, 0.01, 0.03], type=pa.float32()),
        }
    )
    pq.write_table(tbl, pq_path)
    sky_pq = load_unions_sky_parquet(pq_path, nside=nside, columns=["depth_r"])
    assert sky_pq.available_fields == ("footprint_mask", "depth_r")
    assert np.isclose(sky_pq.maps["depth_r"][100], 24.5, rtol=1e-6)


def test_spin2_parsing_and_to_from_dict_conventions() -> None:
    from narcissus.contracts import ExposureMetadata

    # Spin2Convention.parse normalizes exact strings to enum instances and rejects invalid values.
    assert Spin2Convention.parse("IAU") is Spin2Convention.IAU
    assert Spin2Convention.parse("HEALPix") is Spin2Convention.HEALPIX
    assert Spin2Convention.parse(np.str_("IAU")) is Spin2Convention.IAU
    assert Spin2Convention.parse(Spin2Convention.IAU) is Spin2Convention.IAU

    # Non-beartype callers passing raw strings into __post_init__ still normalize to enum instances.
    meta_raw = object.__new__(CatalogMetadata)
    object.__setattr__(meta_raw, "spin2", "IAU")
    object.__setattr__(meta_raw, "ellipticity_type", "shear")
    object.__setattr__(meta_raw, "reddening", "extincted")
    object.__setattr__(meta_raw, "bands", (BAND_R,))
    object.__setattr__(meta_raw, "detection_bands", ())
    object.__setattr__(meta_raw, "adapter_version", None)
    object.__setattr__(meta_raw, "seed_manifest", None)
    meta_raw.__post_init__()
    assert meta_raw.spin2 is Spin2Convention.IAU
    assert meta_raw.ellipticity_type is EllipticityType.SHEAR
    assert meta_raw.reddening is Reddening.EXTINCTED

    exp_raw = object.__new__(ExposureMetadata)
    object.__setattr__(exp_raw, "spin2", "HEALPix")
    object.__setattr__(exp_raw, "seed_manifest", None)
    object.__setattr__(exp_raw, "survey", None)
    exp_raw.__post_init__()
    assert exp_raw.spin2 is Spin2Convention.HEALPIX

    for bad_str in ("iau", "healpix", "COSMO"):
        with pytest.raises(ValueError, match="spin2"):
            Spin2Convention.parse(bad_str)
    for bad_non_str in (1, -1, True, False):
        with pytest.raises((ValueError, TypeError), match="spin2|value"):
            Spin2Convention.parse(bad_non_str)  # type: ignore[arg-type]

    full = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")
    # to_dict preserves object_type, morph_type, and Sersic morphology across round-trip.
    as_dict = full.to_dict(band=BAND_R)
    rebuilt = TruthCatalog.from_dict(as_dict, band=BAND_R)
    np.testing.assert_array_equal(rebuilt["object_type"], full["object_type"])
    np.testing.assert_array_equal(rebuilt["morph_type"], full["morph_type"])
    np.testing.assert_array_equal(rebuilt["sersic_n"], full["sersic_n"])

    # HEALPix TruthCatalog refuses silent stripping in to_dict(), and converts explicitly when asked.
    hp_meta = CatalogMetadata(
        spin2=Spin2Convention.HEALPIX,
        ellipticity_type=full.metadata.ellipticity_type,
        reddening=full.metadata.reddening,
        bands=full.metadata.bands,
    )
    hp_cat = TruthCatalog.from_arrays({c: full[c] for c in full.column_names}, metadata=hp_meta)
    with pytest.raises(ValueError, match="HEALPix"):
        hp_cat.to_dict(band=BAND_R)
    d_iau = hp_cat.to_dict(band=BAND_R, spin2="IAU")
    np.testing.assert_array_equal(d_iau["gamma"][:, 0], hp_cat["gamma1"])
    np.testing.assert_array_equal(d_iau["gamma"][:, 1], -hp_cat["gamma2"])
    np.testing.assert_array_equal(d_iau["e_int"][:, 1], -hp_cat["e2_int"])
    d_hp = hp_cat.to_dict(band=BAND_R, spin2=Spin2Convention.HEALPIX)
    np.testing.assert_array_equal(d_hp["gamma"][:, 1], hp_cat["gamma2"])

    # from_dict honors spin2 in dict or kwarg and refuses conflicting declarations.
    rebuilt_hp = TruthCatalog.from_dict({**d_hp, "spin2": "HEALPix"}, band=BAND_R)
    assert rebuilt_hp.metadata.spin2 is Spin2Convention.HEALPIX
    np.testing.assert_array_equal(rebuilt_hp["gamma2"], hp_cat["gamma2"])
    with pytest.raises(ValueError, match="Conflicting spin2"):
        TruthCatalog.from_dict({**d_hp, "spin2": "HEALPix"}, band=BAND_R, spin2="IAU")
    with pytest.raises(ValueError, match="Conflicting spin2"):
        TruthCatalog.from_dict(d_hp, band=BAND_R, metadata=full.metadata, spin2="HEALPix")


def test_truth_catalog_refuses_swapped_object_type_and_bad_enum_codes(tmp_path: Path) -> None:
    base_gal = dict(
        ra=np.array([150.0, 150.01]),
        dec=np.array([2.0, 2.01]),
        mag=np.array([21.5, 22.0]),
        hlr=np.array([0.45, 0.35]),
        e_int=np.array([[0.2, -0.1], [-0.15, 0.25]]),
        gamma=np.array([[0.02, -0.01], [0.01, 0.02]]),
        kappa=np.array([0.01, -0.01]),
    )

    # Swapping galaxy -> star code fails loudly instead of drawing unlensed point sources.
    with pytest.raises(ValueError, match="object_type=STAR"):
        TruthCatalog.from_dict({**base_gal, "object_type": np.full(2, ObjectType.STAR, np.uint8)}, band=BAND_R)

    # Even with zero shear/e_int, a star with hlr > 0 or SERSIC morph_type fails loudly.
    with pytest.raises(ValueError, match="nonzero hlr"):
        TruthCatalog.from_dict(
            dict(ra=[150.0], dec=[2.0], mag=[19.0], hlr=[0.4], object_type=[int(ObjectType.STAR)]),
            band=BAND_R,
        )
    with pytest.raises(ValueError, match="morph_type != POINT"):
        TruthCatalog.from_dict(
            dict(
                ra=[150.0], dec=[2.0], mag=[19.0], hlr=[0.0],
                object_type=[int(ObjectType.STAR)], morph_type=[int(MorphType.SERSIC)],
            ),
            band=BAND_R,
        )

    # Reverse swap: stars labeled as GALAXY (default SERSIC) with hlr=0 or NaN fail loudly.
    for bad_hlr in (0.0, np.nan):
        with pytest.raises(ValueError, match="finite hlr > 0"):
            TruthCatalog.from_dict(
                dict(ra=[150.0], dec=[2.0], mag=[19.0], hlr=[bad_hlr], object_type=[int(ObjectType.GALAXY)]),
                band=BAND_R,
            )

    # Negative hlr fails loudly.
    with pytest.raises(ValueError, match="negative hlr"):
        TruthCatalog.from_dict(dict(ra=[150.0], dec=[2.0], mag=[21.0], hlr=[-0.2]), band=BAND_R)

    # Boolean masks and out-of-range / negative / uint8-wrapping integers fail loudly before coercion.
    for bad_ot in (
        np.array([True, False]),
        np.array([0, 3]),
        np.array([-1, 0]),
        np.array([256, 0]),
        np.array([0.0, 1.0]),
    ):
        with pytest.raises(ValueError, match="object_type"):
            TruthCatalog.from_dict({**base_gal, "object_type": bad_ot}, band=BAND_R)
    for bad_mt in (np.array([True, False]), np.array([1, 99]), np.array([-1, 1]), np.array([257, 1])):
        with pytest.raises(ValueError, match="morph_type"):
            TruthCatalog.from_dict({**base_gal, "morph_type": bad_mt}, band=BAND_R)

    # Empty from_dict succeeds cleanly.
    empty = TruthCatalog.from_dict(
        dict(ra=np.array([]), dec=np.array([]), mag=np.array([]), hlr=np.array([])),
        band=BAND_R,
    )
    assert len(empty) == 0

    # Partial read_parquet(columns=...) still validates object_type / morph_type codes.
    import pyarrow as pa

    good_cat = TruthCatalog.from_dict(base_gal, band=BAND_R)
    bad_pq = tmp_path / "bad_enum.parquet"
    tbl = good_cat.table
    idx_ot = tbl.schema.get_field_index("object_type")
    bad_tbl = tbl.set_column(idx_ot, "object_type", pa.array([0, 99], type=pa.uint8()))
    pq.write_table(bad_tbl, bad_pq)
    with pytest.raises(ValueError, match="object_type"):
        TruthCatalog.read_parquet(bad_pq, columns=["object_type"])

    # Valid stars (with morph_type omitted -> POINT), quasars (lensed POINT), and galaxies all succeed.
    mixed = TruthCatalog.from_dict(
        dict(
            ra=np.array([150.0, 150.01, 150.02]),
            dec=np.array([2.0, 2.01, 2.02]),
            mag=np.array([22.0, 19.0, 21.0]),
            hlr=np.array([0.4, 0.0, np.nan]),
            e_int=np.array([[0.2, -0.1], [0.0, 0.0], [0.0, 0.0]]),
            gamma=np.array([[0.02, -0.01], [0.0, 0.0], [0.01, 0.02]]),
            kappa=np.array([0.01, 0.0, 0.02]),
            object_type=np.array([ObjectType.GALAXY, ObjectType.STAR, ObjectType.QUASAR], dtype=np.uint8),
        ),
        band=BAND_R,
    )
    np.testing.assert_array_equal(
        mixed["morph_type"], [int(MorphType.SERSIC), int(MorphType.POINT), int(MorphType.POINT)]
    )
    assert mixed["z_true"][1] == 0.0


def test_magnitudes_and_fluxes_are_inverse():
    mag = np.linspace(5.0, 35.0, 61)
    np.testing.assert_allclose(ab_magnitude(nanomaggies(mag)), mag, rtol=1e-14)
    np.testing.assert_allclose(nanomaggies(mag - 2.5), 10.0 * nanomaggies(mag), rtol=1e-13)
    assert nanomaggies(22.5) == 1.0 and np.all(np.isnan(ab_magnitude([0.0, -1.0, np.nan])))
