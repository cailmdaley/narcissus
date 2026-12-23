"""Tests for UNIONS tile WCS/parent loaders and the Balrog paired-arm TruthCatalog sampler."""

from __future__ import annotations

import json
import os
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.feather as feather
import pytest

from narcissus.contracts import (
    EllipticityType,
    MorphType,
    ObjectType,
    Reddening,
    Spin2Convention,
    TruthCatalog,
)
from narcissus.images.sampling import (
    DEFAULT_BALROG_TIERS,
    ab_mag_to_nanomaggies,
    assign_shear_slices,
    make_paired_arms,
    make_zslice_arms,
    sample_tile_balrog,
    with_slice_shear,
    with_zero_flux,
)
from narcissus.survey.surveys.unions_tiles import (
    Q_MAX,
    Q_MIN,
    SERSIC_N_MAX,
    SERSIC_N_MIN,
    UNIONS_BAND_R,
    GalaxyParentPool,
    StarParentPool,
    TanWcs,
    TileGeometry,
    load_skills_galaxies,
    load_tile_geometry,
    load_trilegal_stars,
    select_clean_interior_tile,
)

pytestmark = pytest.mark.decision("images_and_psf.balrog_sampling_scheme")

# Staged UNIONS image-simulation data and the real-tile truth artefacts; the real-tile test skips without them.
IMAGE_SIMS_ROOT = Path(os.environ.get("UNIONS_IMAGE_SIMS_ROOT", "/nonexistent"))
REAL_TRUTH_DIR = Path(os.environ.get("NARCISSUS_SLICE1_TRUTH_DIR", "/nonexistent"))
HAS_NIBI_DATA = (IMAGE_SIMS_ROOT / "fields/g2-253-246/tiles/CFIS.253.246.r.fits").exists()


def _assert_catalogs_equal(a: TruthCatalog, b: TruthCatalog) -> None:
    """Assert schema, metadata, and every column are bit-identical (treating NaN == NaN)."""
    assert a.metadata == b.metadata
    assert a.table.schema.equals(b.table.schema, check_metadata=True)
    for col in a.column_names:
        np.testing.assert_array_equal(a[col], b[col])


def _make_synthetic_tile(naxis: int = 4000, tile_id: str = "253.246") -> TileGeometry:
    scale_deg = 0.185768447408928 / 3600.0
    wcs = TanWcs(
        crval1=150.83395654,
        crval2=33.0,
        crpix1=0.5 * naxis,
        crpix2=0.5 * naxis,
        cd1_1=-scale_deg,
        cd1_2=0.0,
        cd2_1=0.0,
        cd2_2=scale_deg,
    )
    cx = 0.5 * (naxis - 1)
    cy = 0.5 * (naxis - 1)
    ra_c, dec_c = wcs.pixel_to_sky(cx, cy)
    corners_ra, corners_dec = wcs.pixel_to_sky(
        np.array([0.0, naxis - 1.0, naxis - 1.0, 0.0]),
        np.array([0.0, 0.0, naxis - 1.0, naxis - 1.0]),
    )
    return TileGeometry(
        tile_id=tile_id,
        naxis1=naxis,
        naxis2=naxis,
        wcs=wcs,
        pixel_scale=wcs.pixel_scale_arcsec,
        tangent_center=(float(ra_c), float(dec_c)),
        ra_bounds=(float(np.min(corners_ra)), float(np.max(corners_ra))),
        dec_bounds=(float(np.min(corners_dec)), float(np.max(corners_dec))),
    )


def _make_synthetic_pools(n_gal: int = 20_000, n_star: int = 4_000, seed: int = 7):
    rng = np.random.default_rng(seed)
    # Realistic faint-dominated magnitude distribution with bright tail.
    u = rng.random(n_gal)
    mag_g = 26.5 - 2.5 * np.log10(1.0 + 999.0 * u**3)
    mag_g = np.clip(mag_g, 17.5, 26.49).astype(np.float32)
    z_g = np.clip(rng.gamma(shape=2.4, scale=0.35, size=n_gal), 0.02, 2.5).astype(np.float32)
    q_g = np.clip(rng.uniform(0.1, 1.0, size=n_gal), Q_MIN, Q_MAX).astype(np.float32)
    re_major = rng.lognormal(mean=np.log(0.42), sigma=0.45, size=n_gal)
    hlr_circ = (re_major * np.sqrt(q_g)).astype(np.float32)
    n_sersic = np.clip(rng.uniform(0.5, 5.0, size=n_gal), SERSIC_N_MIN, SERSIC_N_MAX).astype(
        np.float32
    )
    pa = rng.uniform(0.0, 180.0, size=n_gal).astype(np.float32)

    galaxies = GalaxyParentPool(
        parent_id=np.arange(1, n_gal + 1, dtype=np.int64),
        z_true=z_g,
        mag_r=mag_g,
        hlr=hlr_circ,
        sersic_n=n_sersic,
        q=q_g,
        pa_deg=pa,
    )
    stars = StarParentPool(
        parent_id=np.arange(1, n_star + 1, dtype=np.int64),
        mag_r=rng.uniform(16.5, 25.0, size=n_star).astype(np.float32),
        pointing_ra=-25.0,
        pointing_dec=-31.0,
        source_file="synthetic_trilegal.feather",
    )
    return galaxies, stars


def test_tan_wcs_roundtrip_and_astropy_parity() -> None:
    tile = _make_synthetic_tile(naxis=10000)
    xs = np.array([0.0, 250.0, 4999.5, 9749.0, 9999.0, 1234.5, 8765.25])
    ys = np.array([0.0, 250.0, 4999.5, 9749.0, 9999.0, 7654.25, 2345.75])

    ra, dec = tile.wcs.pixel_to_sky(xs, ys)
    assert ra.dtype == np.float64
    assert dec.dtype == np.float64

    x_rt, y_rt = tile.wcs.sky_to_pixel(ra, dec)
    np.testing.assert_allclose(x_rt, xs, atol=1e-9)
    np.testing.assert_allclose(y_rt, ys, atol=1e-9)

    astropy_wcs = pytest.importorskip("astropy.wcs")
    w = astropy_wcs.WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [tile.wcs.crval1, tile.wcs.crval2]
    w.wcs.crpix = [tile.wcs.crpix1, tile.wcs.crpix2]
    w.wcs.cd = tile.wcs.cd
    ra_a, dec_a = w.pixel_to_world_values(xs, ys)
    np.testing.assert_allclose(ra, ra_a, atol=1e-12)
    np.testing.assert_allclose(dec, dec_a, atol=1e-12)


def test_skills_loader_circularizes_hlr_and_clips_bounds(tmp_path: Path) -> None:
    tbl = pa.table(
        {
            "index": pa.array([10, 11, 12, 13, 14], type=pa.int64()),
            "zobs": pa.array([0.5, 0.8, 1.2, 0.4, 0.9], type=pa.float64()),
            "r_SDSS_apparent_corr": pa.array([21.0, 22.5, 24.0, 28.0, np.nan], type=pa.float64()),
            "Re_arcsec": pa.array([1.0, 2.0, 0.8, 0.5, 0.5], type=pa.float64()),
            "BA": pa.array([0.25, 1.8, 0.01, 0.5, 0.5], type=pa.float64()),
            "shape/sersic_n": pa.array([1.0, 8.0, 0.1, 1.0, 1.0], type=pa.float64()),
            "PA_random": pa.array([15.0, 45.0, 90.0, 120.0, 30.0], type=pa.float64()),
        }
    )
    feather.write_feather(tbl, tmp_path / "skills_v07Ds_input_part0.feather")

    pool = load_skills_galaxies(tmp_path, parts=(0,), mag_range=(17.0, 26.5))
    assert len(pool) == 3
    np.testing.assert_array_equal(pool.parent_id, np.array([10, 11, 12], dtype=np.int64))
    np.testing.assert_allclose(pool.q, [0.25, Q_MAX, Q_MIN], rtol=1e-6)
    np.testing.assert_allclose(pool.sersic_n, [1.0, SERSIC_N_MAX, SERSIC_N_MIN], rtol=1e-6)
    # Circularized hlr = Re_arcsec * sqrt(q), never raw major-axis Re_arcsec.
    expected_hlr = np.array([1.0 * math.sqrt(0.25), 2.0 * math.sqrt(Q_MAX), 0.8 * math.sqrt(Q_MIN)])
    np.testing.assert_allclose(pool.hlr, expected_hlr, rtol=1e-6)


def test_trilegal_loader_selects_closest_galactic_latitude(tmp_path: Path) -> None:
    stars_dir = tmp_path / "stars"
    stars_dir.mkdir()
    low_b = pa.table({"index": [1, 2], "r": [19.0, 22.0]})
    high_b = pa.table({"index": [10, 11, 12], "r": [18.5, 21.5, 27.0]})
    # (135, 0) has |b| ~ 28 deg; (180, 0) has |b| ~ 60 deg; tile (150.83, 33.0) has |b| ~ 53.6 deg.
    feather.write_feather(low_b, stars_dir / "trilegal_9band_135.0_0.0_10deg2_default.feather")
    feather.write_feather(high_b, stars_dir / "trilegal_9band_180.0_0.0_10deg2_default.feather")

    pool = load_trilegal_stars(tmp_path, tangent_center=(150.834, 33.0), mag_range=(16.0, 25.5))
    assert pool.source_file == "trilegal_9band_180.0_0.0_10deg2_default.feather"
    assert len(pool) == 2
    np.testing.assert_array_equal(pool.parent_id, np.array([10, 11], dtype=np.int64))


def test_balrog_sampler_contract_layout_buffer_tiers_and_stars(tmp_path: Path) -> None:
    tile = _make_synthetic_tile(naxis=6000)
    galaxies, stars = _make_synthetic_pools()

    truth = sample_tile_balrog(
        tile,
        galaxies,
        stars,
        seed=253246,
        grid_spacing_arcsec=20.0,
        edge_buffer_px=250,
        star_fraction=0.10,
    )

    # Contract metadata and Parquet round-trip.
    assert truth.metadata.spin2 is Spin2Convention.IAU
    assert truth.metadata.ellipticity_type is EllipticityType.SHEAR
    assert truth.metadata.reddening is Reddening.EXTINCTED
    assert truth.metadata.bands == (UNIONS_BAND_R,)
    assert truth.metadata.seed_manifest is not None
    assert truth.metadata.seed_manifest["master"] == 253246

    out_path = tmp_path / "truth_noshear.parquet"
    truth.write_parquet(out_path)
    reloaded = TruthCatalog.read_parquet(out_path)
    _assert_catalogs_equal(reloaded, truth)

    # Strict float64 coordinates and prelensed tracking.
    for col in ("ra", "dec", "prelensed_ra", "prelensed_dec"):
        assert reloaded[col].dtype == np.float64
    np.testing.assert_array_equal(reloaded["prelensed_ra"], reloaded["ra"])
    np.testing.assert_array_equal(reloaded["prelensed_dec"], reloaded["dec"])

    # 250-px tile-edge buffer exclusion on all four edges.
    x, y = tile.wcs.sky_to_pixel(reloaded["ra"], reloaded["dec"])
    assert np.all(x >= 250.0)
    assert np.all(x <= tile.naxis1 - 1 - 250.0)
    assert np.all(y >= 250.0)
    assert np.all(y <= tile.naxis2 - 1 - 250.0)

    # 20" hexagonal grid prevents injected-injected self-blending.
    from scipy.spatial import cKDTree

    pts = np.column_stack([x, y])
    dists_px, _ = cKDTree(pts).query(pts, k=2)
    min_sep_arcsec = float(np.min(dists_px[:, 1]) * tile.pixel_scale)
    assert min_sep_arcsec == pytest.approx(20.0, rel=1e-4)

    # ~10% pure delta-stars with POINT morphology, zero ellipticity, NaN hlr.
    is_star = reloaded["object_type"] == int(ObjectType.STAR)
    is_gal = reloaded["object_type"] == int(ObjectType.GALAXY)
    assert np.mean(is_star) == pytest.approx(0.10, abs=0.005)
    assert np.all(reloaded["morph_type"][is_star] == int(MorphType.POINT))
    assert np.all(reloaded["e1_int"][is_star] == 0.0)
    assert np.all(reloaded["e2_int"][is_star] == 0.0)
    assert np.all(reloaded["z_true"][is_star] == 0.0)
    assert np.all(np.isnan(reloaded["hlr"][is_star]))

    # Galaxies have SERSIC morphology, finite positive circularized hlr, positive nanomaggy flux.
    assert np.all(reloaded["morph_type"][is_gal] == int(MorphType.SERSIC))
    assert np.all(np.isfinite(reloaded["hlr"][is_gal]) & (reloaded["hlr"][is_gal] > 0.0))
    assert np.all(reloaded[f"flux_{UNIONS_BAND_R}"] > 0.0)
    # Check AB nanomaggy inverse matches mag_range.
    mags_rec = 22.5 - 2.5 * np.log10(reloaded[f"flux_{UNIONS_BAND_R}"][is_gal])
    assert np.all((mags_rec >= 17.0) & (mags_rec <= 26.6))

    # 5-tier Balance-Heuristic MIS importance weights with exact 1/3 unweighted anchor (tier 0).
    gal_tiers = reloaded["inj_tier"][is_gal]
    gal_weights = reloaded["inj_weight"][is_gal]
    assert set(gal_tiers.tolist()) == {t.tier_id for t in DEFAULT_BALROG_TIERS}
    assert np.mean(gal_tiers == 0) == pytest.approx(1.0 / 3.0, abs=0.005)
    assert np.all((gal_weights > 0.0) & (gal_weights <= 3.01))
    assert np.median(gal_weights[gal_tiers == 1]) < 1.0
    assert float(np.mean(gal_weights)) == pytest.approx(1.0, abs=0.05)

    # Both the tier-0 unweighted anchor and the full 5-tier MIS estimator recover parent mean mag.
    parent_mean_mag = float(np.mean(galaxies.mag_r))
    anchor_mean_mag = float(np.mean(mags_rec[gal_tiers == 0]))
    weighted_mean_mag = float(np.sum(gal_weights * mags_rec) / np.sum(gal_weights))
    assert anchor_mean_mag == pytest.approx(parent_mean_mag, abs=0.15)
    assert weighted_mean_mag == pytest.approx(parent_mean_mag, abs=0.08)


def test_paired_arms_position_shear_magnification_dark_and_crn() -> None:
    tile = _make_synthetic_tile(naxis=6000)
    galaxies, stars = _make_synthetic_pools(n_gal=10_000, n_star=2_000)

    base = sample_tile_balrog(tile, galaxies, stars, seed=99)
    # Promote 10 galaxies to QUASAR to verify extragalactic quasars move under shear_positions.
    cols = {name: base[name].copy() for name in base.column_names}
    gal_indices = np.flatnonzero(cols["object_type"] == int(ObjectType.GALAXY))[:10]
    cols["object_type"][gal_indices] = int(ObjectType.QUASAR)
    base = TruthCatalog.from_arrays(cols, metadata=base.metadata)

    arms = make_paired_arms(base, tangent_center=tile.tangent_center, dg1=0.025, dkappa=0.01)
    assert set(arms.keys()) == {"noshear", "1p", "1m", "mag_p", "dark"}

    is_star = base["object_type"] == int(ObjectType.STAR)
    is_gal = base["object_type"] == int(ObjectType.GALAXY)
    is_qso = base["object_type"] == int(ObjectType.QUASAR)
    is_extragal = ~is_star

    # Exact zero shift and zero shear for stars across 1p and 1m.
    for arm_name, expected_g1 in (("1p", +0.025), ("1m", -0.025)):
        arm = arms[arm_name]
        np.testing.assert_array_equal(arm["ra"][is_star], base["ra"][is_star])
        np.testing.assert_array_equal(arm["dec"][is_star], base["dec"][is_star])
        np.testing.assert_array_equal(arm["gamma1"][is_star], 0.0)
        np.testing.assert_array_equal(arm["gamma2"][is_star], 0.0)

        # Prelensed coordinates preserved bit-identically for every object.
        np.testing.assert_array_equal(arm["prelensed_ra"], base["ra"])
        np.testing.assert_array_equal(arm["prelensed_dec"], base["dec"])

        # Galaxies AND quasars receive added shear and gnomonic position displacement.
        np.testing.assert_allclose(arm["gamma1"][is_extragal], expected_g1, atol=1e-7)
        assert np.all(
            (arm["ra"][is_qso] != base["ra"][is_qso]) | (arm["dec"][is_qso] != base["dec"][is_qso])
        )
        assert np.any(arm["ra"][is_gal] != base["ra"][is_gal])

        # Sheared positions stay strictly inside the tile canvas.
        xs, ys = tile.wcs.sky_to_pixel(arm["ra"], arm["dec"])
        assert np.all((xs >= 0.0) & (xs <= tile.naxis1 - 1))
        assert np.all((ys >= 0.0) & (ys <= tile.naxis2 - 1))

    # Exact gnomonic displacement check against analytic area-preserving shear matrix.
    g1 = 0.025
    inv_norm = 1.0 / math.sqrt(1.0 - g1 * g1)
    ra0, dec0 = tile.tangent_center
    # In TAN coordinates centered on CRVAL, (1p - center) scales East-West by (1+g1)/sqrt(1-g1^2).
    x0, y0 = tile.wcs.sky_to_pixel(base["ra"][is_extragal], base["dec"][is_extragal])
    x1, y1 = tile.wcs.sky_to_pixel(arms["1p"]["ra"][is_extragal], arms["1p"]["dec"][is_extragal])
    cx, cy = tile.wcs.sky_to_pixel(ra0, dec0)
    dx0, dy0 = x0 - cx, y0 - cy
    dx1, dy1 = x1 - cx, y1 - cy
    far_x = np.abs(dx0) > 200.0
    far_y = np.abs(dy0) > 200.0
    np.testing.assert_allclose(dx1[far_x] / dx0[far_x], (1.0 + g1) * inv_norm, rtol=1e-4)
    np.testing.assert_allclose(dy1[far_y] / dy0[far_y], (1.0 - g1) * inv_norm, rtol=1e-4)

    # Exact GalSim CelestialCoord parity when galsim is available.
    galsim = pytest.importorskip("galsim")
    c0 = galsim.CelestialCoord(ra0 * galsim.degrees, dec0 * galsim.degrees)
    mat = galsim.Shear(g1=g1, g2=0.0).getMatrix()
    for idx in np.flatnonzero(is_extragal)[:20]:
        c = galsim.CelestialCoord(
            float(base["ra"][idx]) * galsim.degrees, float(base["dec"][idx]) * galsim.degrees
        )
        u, v = c0.project(c, projection="gnomonic")
        u_s, v_s = mat @ np.array([u.rad, v.rad])
        c_s = c0.deproject(u_s * galsim.radians, v_s * galsim.radians, projection="gnomonic")
        np.testing.assert_allclose(arms["1p"]["ra"][idx], c_s.ra.deg % 360.0, atol=1e-11)
        np.testing.assert_allclose(arms["1p"]["dec"][idx], c_s.dec.deg, atol=1e-11)

    # Magnification arm: kappa = +0.01 for extragalactic, 0 for stars; flux and hlr unmutated.
    mag_p = arms["mag_p"]
    np.testing.assert_allclose(mag_p["kappa"][is_extragal], 0.01, atol=1e-7)
    np.testing.assert_array_equal(mag_p["kappa"][is_star], 0.0)
    np.testing.assert_array_equal(mag_p[f"flux_{UNIONS_BAND_R}"], base[f"flux_{UNIONS_BAND_R}"])
    np.testing.assert_array_equal(mag_p["hlr"], base["hlr"])
    expected_mu = 1.0 / ((1.0 - 0.01) ** 2)
    np.testing.assert_allclose(mag_p.magnification()[is_extragal], expected_mu, rtol=1e-6)
    np.testing.assert_array_equal(mag_p.magnification()[is_star], 1.0)

    # Dark arm: zero flux everywhere, every other column and seed_manifest locked.
    dark = arms["dark"]
    np.testing.assert_array_equal(dark[f"flux_{UNIONS_BAND_R}"], 0.0)
    dark_direct = with_zero_flux(base)
    _assert_catalogs_equal(dark, dark_direct)
    for col in base.column_names:
        if col != f"flux_{UNIONS_BAND_R}":
            np.testing.assert_array_equal(dark[col], base[col])

    # Locked object_id, intrinsic draws, and CRN seed_manifest across all 5 arms.
    for arm in arms.values():
        assert arm.metadata.seed_manifest == base.metadata.seed_manifest
        np.testing.assert_array_equal(arm["object_id"], base["object_id"])
        np.testing.assert_array_equal(arm["parent_id"], base["parent_id"])
        np.testing.assert_array_equal(arm["e1_int"], base["e1_int"])
        np.testing.assert_array_equal(arm["e2_int"], base["e2_int"])
        np.testing.assert_array_equal(arm["inj_tier"], base["inj_tier"])
        np.testing.assert_array_equal(arm["inj_weight"], base["inj_weight"])


def test_crn_determinism_bit_identical() -> None:
    tile = _make_synthetic_tile(naxis=4000)
    galaxies, stars = _make_synthetic_pools(n_gal=5_000, n_star=1_000)

    arms_a = make_paired_arms(
        sample_tile_balrog(tile, galaxies, stars, seed=12345),
        tangent_center=tile.tangent_center,
    )
    arms_b = make_paired_arms(
        sample_tile_balrog(tile, galaxies, stars, seed=12345),
        tangent_center=tile.tangent_center,
    )
    for name in ("noshear", "1p", "1m", "mag_p", "dark"):
        _assert_catalogs_equal(arms_a[name], arms_b[name])


def test_ab_mag_to_nanomaggies() -> None:
    flux = ab_mag_to_nanomaggies(np.array([22.5, 20.0, 25.0]))
    np.testing.assert_allclose(flux, [1.0, 10.0, 0.1], rtol=1e-6)


@pytest.mark.skipif(not HAS_NIBI_DATA, reason="Nibi UNIONS g2-253-246 dataset not mounted")
def test_real_nibi_tile_253_246_loader_and_artifacts() -> None:
    cov = select_clean_interior_tile(IMAGE_SIMS_ROOT, preferred_tile="253.246")
    assert cov.tile_id == "253.246"
    assert cov.is_interior is True
    assert cov.has_full_exposure_coverage is True
    assert cov.n_exposures == 8
    assert cov.zero_weight_frac_interior < 0.001

    tile = load_tile_geometry("253.246", root=IMAGE_SIMS_ROOT)
    assert tile.naxis1 == 10000
    assert tile.naxis2 == 10000
    assert tile.pixel_scale == pytest.approx(0.1857684474, rel=1e-6)

    # Verify real FITS WCS parity against astropy.wcs.WCS.
    from astropy.io import fits
    from astropy.wcs import WCS

    w_astro = WCS(fits.getheader(tile.fits_path))
    xs = np.array([0.0, 250.0, 4999.5, 9749.0, 9999.0])
    ys = np.array([0.0, 250.0, 4999.5, 9749.0, 9999.0])
    ra_a, dec_a = w_astro.pixel_to_world_values(xs, ys)
    ra_t, dec_t = tile.wcs.pixel_to_sky(xs, ys)
    np.testing.assert_allclose(ra_t, ra_a, atol=1e-12)
    np.testing.assert_allclose(dec_t, dec_a, atol=1e-12)

    # Verify generated Parquet artifacts and QA summary in REAL_TRUTH_DIR.
    if not (REAL_TRUTH_DIR / "qa_summary.json").exists():
        pytest.skip("Real-tile truth artifacts not yet generated in scratch.")

    qa = json.loads((REAL_TRUTH_DIR / "qa_summary.json").read_text())
    assert qa["tile_id"] == "253.246"
    assert qa["arm_verification"]["star_max_shift_1p_deg"] == 0.0
    assert qa["arm_verification"]["star_max_shift_1m_deg"] == 0.0
    assert qa["arm_verification"]["dark_max_abs_flux"] == 0.0
    assert qa["arm_verification"]["mag_p_flux_hlr_unmutated"] is True

    arms = {
        name: TruthCatalog.read_parquet(REAL_TRUTH_DIR / f"tile_truth_{name}.parquet")
        for name in ("noshear", "1p", "1m", "mag_p", "dark")
    }
    base = arms["noshear"]
    assert len(base) == qa["population_summary"]["n_total"]
    assert len(base) > 8500
    is_star = base["object_type"] == int(ObjectType.STAR)
    is_gal = base["object_type"] == int(ObjectType.GALAXY)
    assert np.mean(is_star) == pytest.approx(0.10, abs=0.002)
    assert np.mean(base["inj_tier"][is_gal] == 0) == pytest.approx(1.0 / 3.0, abs=0.002)
    np.testing.assert_array_equal(arms["1p"]["ra"][is_star], base["ra"][is_star])
    np.testing.assert_array_equal(arms["1m"]["dec"][is_star], base["dec"][is_star])
    np.testing.assert_array_equal(arms["dark"][f"flux_{UNIONS_BAND_R}"], 0.0)
    np.testing.assert_array_equal(
        arms["mag_p"][f"flux_{UNIONS_BAND_R}"], base[f"flux_{UNIONS_BAND_R}"]
    )
    np.testing.assert_array_equal(arms["mag_p"]["hlr"], base["hlr"])
    np.testing.assert_allclose(arms["mag_p"].magnification()[is_gal], 1.0 / (0.99**2), rtol=1e-6)


def test_paired_arms_fixed_positions_and_g2_arms() -> None:
    """Verify shear_positions=False locks coordinates for CRN Balrog and include_g2_arms adds 2p/2m."""
    tile = _make_synthetic_tile(naxis=4000)
    galaxies, stars = _make_synthetic_pools(n_gal=4_000, n_star=500)
    base = sample_tile_balrog(tile, galaxies, stars, seed=101)
    is_gal = base["object_type"] == int(ObjectType.GALAXY)

    arms = make_paired_arms(
        base,
        tangent_center=tile.tangent_center,
        dg1=0.025,
        shear_positions=False,
        include_g2_arms=True,
    )
    assert set(arms.keys()) == {"noshear", "1p", "1m", "2p", "2m", "mag_p", "dark"}
    for name, (eg1, eg2) in (("1p", (0.025, 0.0)), ("1m", (-0.025, 0.0)), ("2p", (0.0, 0.025)), ("2m", (0.0, -0.025))):
        np.testing.assert_array_equal(arms[name]["ra"], base["ra"])
        np.testing.assert_array_equal(arms[name]["dec"], base["dec"])
        np.testing.assert_allclose(arms[name]["gamma1"][is_gal], eg1, atol=1e-7)
        np.testing.assert_allclose(arms[name]["gamma2"][is_gal], eg2, atol=1e-7)

    # Also works together with z_slice.
    sliced = make_paired_arms(
        base,
        tangent_center=tile.tangent_center,
        dg1=0.025,
        z_slice=(0.4, 0.8),
        shear_positions=False,
        include_g2_arms=True,
    )
    assert set(sliced.keys()) == {"noshear", "1p", "1m", "2p", "2m", "mag_p", "dark"}
    in_slice = is_gal & (base["z_true"] >= 0.4) & (base["z_true"] < 0.8)
    np.testing.assert_array_equal(sliced["2p"]["ra"], base["ra"])
    np.testing.assert_allclose(sliced["2p"]["gamma2"][in_slice], 0.025, atol=1e-7)
    np.testing.assert_allclose(sliced["2p"]["gamma2"][~in_slice], 0.0, atol=1e-7)


def test_zslice_arms_shear_only_their_slice(tmp_path: Path) -> None:
    """`make_paired_arms(..., z_slice=)` and `make_zslice_arms` shear only the target slice."""
    tile = _make_synthetic_tile(naxis=4000)
    galaxies, stars = _make_synthetic_pools(n_gal=6000, n_star=1200)
    base = sample_tile_balrog(tile, galaxies, stars, seed=101)

    is_star = base["object_type"] == int(ObjectType.STAR)
    is_gal = ~is_star
    z = base["z_true"]
    z_range = (0.38, 0.75)
    in_slice = is_gal & (z >= z_range[0]) & (z < z_range[1])
    out_gal = is_gal & ~in_slice
    assert np.any(in_slice) and np.any(out_gal)

    # Single-slice paired arms via make_paired_arms
    single = make_paired_arms(base, tangent_center=tile.tangent_center, dg1=0.025, z_slice=z_range)
    assert set(single.keys()) == {"noshear", "1p", "1m", "mag_p", "dark"}
    assert "shear_slice" in single["1p"].column_names
    np.testing.assert_array_equal(single["1p"]["shear_slice"][in_slice], 0)
    np.testing.assert_array_equal(single["1p"]["shear_slice"][out_gal], -1)
    np.testing.assert_array_equal(single["1p"]["shear_slice"][is_star], -1)

    for arm_name, expected in (("1p", +0.025), ("1m", -0.025)):
        arm = single[arm_name]
        np.testing.assert_allclose(arm["gamma1"][in_slice], expected, atol=1e-7)
        np.testing.assert_array_equal(arm["gamma1"][out_gal], 0.0)
        np.testing.assert_array_equal(arm["gamma1"][is_star], 0.0)
        np.testing.assert_array_equal(arm["ra"][out_gal], base["ra"][out_gal])
        np.testing.assert_array_equal(arm["dec"][out_gal], base["dec"][out_gal])
        np.testing.assert_array_equal(arm["ra"][is_star], base["ra"][is_star])
        np.testing.assert_array_equal(arm["prelensed_ra"], base["ra"])
        assert np.any(arm["ra"][in_slice] != base["ra"][in_slice])

    # Parquet round-trip with shear_slice column
    p = tmp_path / "zslice_1p.parquet"
    single["1p"].write_parquet(p)
    rt = TruthCatalog.read_parquet(p)
    np.testing.assert_array_equal(rt["shear_slice"], single["1p"]["shear_slice"])

    # Full multi-slice campaign in DES Y3 minus-background mode
    z_slices = ((0.0, 0.38), (0.38, 0.55), (0.55, 0.75), (0.75, 1.05), (1.05, 3.0))
    arms_minus = make_zslice_arms(
        base, z_slices, tangent_center=tile.tangent_center, g_in=0.025, background="minus"
    )
    assert len(arms_minus) == 1 + 4 + 10  # noshear + 4 const + 10 slice
    expected_slices = assign_shear_slices(base, z_slices)
    np.testing.assert_array_equal(arms_minus["noshear"]["shear_slice"], expected_slices)

    for a, (lo, hi) in enumerate(z_slices):
        in_a = is_gal & (z >= lo) & (z < hi)
        out_a = is_gal & ~in_a
        arm1 = arms_minus[f"1p_z{a}"]
        arm2 = arms_minus[f"2p_z{a}"]
        np.testing.assert_allclose(arm1["gamma1"][in_a], +0.025, atol=1e-7)
        np.testing.assert_allclose(arm1["gamma1"][out_a], -0.025, atol=1e-7)
        np.testing.assert_array_equal(arm1["gamma1"][is_star], 0.0)
        np.testing.assert_array_equal(arm1["ra"][is_star], base["ra"][is_star])
        np.testing.assert_allclose(arm2["gamma2"][in_a], +0.025, atol=1e-7)
        np.testing.assert_allclose(arm2["gamma2"][out_a], -0.025, atol=1e-7)

    # Zero-background and noshear-background modes
    arms_zero = make_zslice_arms(
        base, z_slices, tangent_center=tile.tangent_center, g_in=0.025, components=(1,), background="zero"
    )
    assert set(arms_zero.keys()) == {"noshear", "1p", "1m"} | {
        f"1{s}_z{a}" for s in ("p", "m") for a in range(len(z_slices))
    }
    in_0 = is_gal & (z >= z_slices[0][0]) & (z < z_slices[0][1])
    np.testing.assert_allclose(arms_zero["1p_z0"]["gamma1"][in_0], +0.025, atol=1e-7)
    np.testing.assert_array_equal(arms_zero["1p_z0"]["gamma1"][is_gal & ~in_0], 0.0)
    np.testing.assert_allclose(arms_zero["1m_z0"]["gamma1"][in_0], -0.025, atol=1e-7)

    # Direct with_slice_shear helper
    sl = with_slice_shear(base, z_range, dg1=0.02, dg2=-0.01, shear_positions=False)
    np.testing.assert_allclose(sl["gamma1"][in_slice], 0.02, atol=1e-7)
    np.testing.assert_allclose(sl["gamma2"][in_slice], -0.01, atol=1e-7)
    np.testing.assert_array_equal(sl["gamma1"][out_gal], 0.0)

    # Displaced positions against GalSim, for galaxies inside slice 2 and in slice 0.
    galsim = pytest.importorskip("galsim")
    ra0, dec0 = tile.tangent_center
    c0 = galsim.CelestialCoord(ra0 * galsim.degrees, dec0 * galsim.degrees)
    arm = arms_minus["1p_z2"]
    for a, g1 in ((2, +0.025), (0, -0.025)):
        mat = galsim.Shear(g1=g1, g2=0.0).getMatrix()
        for idx in np.flatnonzero(expected_slices == a)[:20]:
            c = galsim.CelestialCoord(
                float(base["ra"][idx]) * galsim.degrees, float(base["dec"][idx]) * galsim.degrees
            )
            u, v = c0.project(c, projection="gnomonic")
            u_s, v_s = mat @ np.array([u.rad, v.rad])
            c_s = c0.deproject(u_s * galsim.radians, v_s * galsim.radians, projection="gnomonic")
            np.testing.assert_allclose(arm["ra"][idx], c_s.ra.deg % 360.0, rtol=0, atol=1e-11)
            np.testing.assert_allclose(arm["dec"][idx], c_s.dec.deg, rtol=0, atol=1e-11)
