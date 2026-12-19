"""Unit tests for redshift-sliced sampling and `narcissus.measure.blending`."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.measure import blending
from narcissus.contracts import (
    CatalogMetadata,
    EllipticityType,
    MatchedTable,
    MeasuredCatalog,
    ObjectType,
    Reddening,
    Spin2Convention,
    TruthCatalog,
)
from narcissus.measure.match import match
from narcissus.images.sampling import (
    assign_shear_slices,
    make_paired_arms,
    make_zslice_arms,
    sample_tile_balrog,
    with_slice_shear,
)
from narcissus.survey.surveys.unions_tiles import (
    Q_MAX,
    Q_MIN,
    SERSIC_N_MAX,
    SERSIC_N_MIN,
    GalaxyParentPool,
    StarParentPool,
    TanWcs,
    TileGeometry,
)

pytestmark = pytest.mark.decision("images_and_psf.measurement_matching_and_response")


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


def _make_synthetic_pools(n_gal: int = 6000, n_star: int = 1200, seed: int = 7):
    rng = np.random.default_rng(seed)
    u = rng.random(n_gal)
    mag_g = np.clip(26.5 - 2.5 * np.log10(1.0 + 999.0 * u**3), 17.5, 26.49).astype(np.float32)
    z_g = np.clip(rng.gamma(shape=2.4, scale=0.35, size=n_gal), 0.02, 2.5).astype(np.float32)
    q_g = np.clip(rng.uniform(0.1, 1.0, size=n_gal), Q_MIN, Q_MAX).astype(np.float32)
    hlr_circ = (rng.lognormal(mean=np.log(0.42), sigma=0.45, size=n_gal) * np.sqrt(q_g)).astype(
        np.float32
    )
    n_sersic = np.clip(rng.uniform(0.5, 5.0, size=n_gal), SERSIC_N_MIN, SERSIC_N_MAX).astype(
        np.float32
    )
    galaxies = GalaxyParentPool(
        parent_id=np.arange(1, n_gal + 1, dtype=np.int64),
        z_true=z_g,
        mag_r=mag_g,
        hlr=hlr_circ,
        sersic_n=n_sersic,
        q=q_g,
        pa_deg=rng.uniform(0.0, 180.0, size=n_gal).astype(np.float32),
    )
    stars = StarParentPool(
        parent_id=np.arange(1, n_star + 1, dtype=np.int64),
        mag_r=rng.uniform(16.5, 25.0, size=n_star).astype(np.float32),
        pointing_ra=-25.0,
        pointing_dec=-31.0,
        source_file="synthetic_trilegal.feather",
    )
    return galaxies, stars


def _make_matched_arm(
    n_tiles: int,
    n_per_tile: int,
    bin_ids: np.ndarray,
    z_slices: list[tuple[float, float]],
    n_gamma_true: np.ndarray,
    slice_shears: tuple[np.ndarray, np.ndarray],
    *,
    rng_shared: np.random.Generator,
    rng_arm: np.random.Generator,
    r_true: float = 0.85,
    sigma_e_shared: float = 0.25,
    sigma_e_arm: float = 0.015,
    use_dict: bool = False,
) -> MatchedTable | dict[int, MatchedTable]:
    """Build a synthetic multi-tile `MatchedTable` with known cross-slice shear response."""
    n_bins = len(bin_ids)
    meta = CatalogMetadata(
        spin2=Spin2Convention.IAU,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=Reddening.EXTINCTED,
        bands=("cfis_megacam_r",),
    )

    # Pre-draw shared object properties per tile so CRN cancellation mimics real paired sims.
    s1, s2 = np.asarray(slice_shears[0], float), np.asarray(slice_shears[1], float)
    g_eff_1 = n_gamma_true @ s1  # (B,)
    g_eff_2 = n_gamma_true @ s2  # (B,)

    tile_tables: dict[int, MatchedTable] = {}
    all_cols: dict[str, list[np.ndarray]] = {}
    obj_cursor = 1

    # Photometric true-z distribution per bin: normalized positive weights across slices.
    nz_slice_probs = np.maximum(n_gamma_true, 0.0)
    nz_slice_probs = nz_slice_probs / nz_slice_probs.sum(axis=1, keepdims=True)

    for t in range(n_tiles):
        bins = rng_shared.choice(bin_ids, size=n_per_tile)
        bin_idx = np.searchsorted(bin_ids, bins)

        z_true = np.empty(n_per_tile, dtype=np.float32)
        for b_i in range(n_bins):
            in_b = bin_idx == b_i
            nb = int(np.sum(in_b))
            if nb == 0:
                continue
            chosen_slices = rng_shared.choice(len(z_slices), size=nb, p=nz_slice_probs[b_i])
            zb = np.empty(nb, dtype=np.float32)
            for a, (lo, hi) in enumerate(z_slices):
                in_a = chosen_slices == a
                if np.any(in_a):
                    zb[in_a] = rng_shared.uniform(lo, hi, size=int(np.sum(in_a)))
            z_true[in_b] = zb

        e1_int = rng_shared.normal(0.0, sigma_e_shared, size=n_per_tile)
        e2_int = rng_shared.normal(0.0, sigma_e_shared, size=n_per_tile)
        e1_meas = (
            e1_int
            + r_true * g_eff_1[bin_idx]
            + rng_arm.normal(0.0, sigma_e_arm, size=n_per_tile)
        )
        e2_meas = (
            e2_int
            + r_true * g_eff_2[bin_idx]
            + rng_arm.normal(0.0, sigma_e_arm, size=n_per_tile)
        )
        r11 = np.full(n_per_tile, r_true, dtype=np.float64)
        r22 = np.full(n_per_tile, r_true, dtype=np.float64)
        weight = rng_shared.uniform(0.5, 1.5, size=n_per_tile)

        oids = np.arange(obj_cursor, obj_cursor + n_per_tile, dtype=np.int64)
        obj_cursor += n_per_tile

        cols = {
            "object_id": oids,
            "meas_id": oids,
            "detected": np.ones(n_per_tile, dtype=np.bool_),
            "injected": np.ones(n_per_tile, dtype=np.bool_),
            "injection_flag": np.zeros(n_per_tile, dtype=np.uint32),
            "match_sep": np.zeros(n_per_tile, dtype=np.float32),
            "is_good_match": np.ones(n_per_tile, dtype=np.bool_),
            "is_nearest_neighbor": np.ones(n_per_tile, dtype=np.bool_),
            "is_unique_truth_entry": np.ones(n_per_tile, dtype=np.bool_),
            "group_id": np.full(n_per_tile, -1, dtype=np.int64),
            "n_input_group": np.ones(n_per_tile, dtype=np.int32),
            "n_detec_group": np.ones(n_per_tile, dtype=np.int32),
            "blend_flag": np.zeros(n_per_tile, dtype=np.uint8),
            "tile_id": np.full(n_per_tile, t, dtype=np.int64),
            "tomo_bin": bins.astype(np.int16),
            "z_true": z_true,
            "e1": e1_meas,
            "e2": e2_meas,
            "weight": weight,
            "r11": r11,
            "r22": r22,
            "flags": np.zeros(n_per_tile, dtype=np.int32),
        }
        if use_dict:
            tile_tables[t] = MatchedTable.from_arrays(cols, metadata=meta)
        else:
            for k, v in cols.items():
                all_cols.setdefault(k, []).append(v)

    if use_dict:
        return tile_tables
    return MatchedTable.from_arrays(
        {k: np.concatenate(v) for k, v in all_cols.items()},
        metadata=meta,
    )


def test_sampling_zslice_single_and_multi_arms(tmp_path) -> None:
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
    z_slices = blending.UNIONS_Z_SLICES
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


@pytest.mark.parametrize("background", ["minus", "zero", "noshear"])
@pytest.mark.parametrize("use_dict", [False, True])
def test_response_exact_recovery_all_modes(background: str, use_dict: bool) -> None:
    """Noiseless CRN tables recover injected N_gamma, 1 + m, and zero closure exactly."""
    z_slices = list(blending.UNIONS_Z_SLICES)
    bin_ids = np.array([0, 1, 2, 3])
    g_in = 0.025
    # Realistic 4-bin x 5-slice injected response with cross-redshift blending & negative m.
    n_gamma_true = np.array(
        [
            [0.820, 0.115, 0.042, 0.008, 0.017],  # sum = 1.002 (m = +2e-3, high-z tail)
            [0.195, 0.635, 0.150, 0.007, 0.002],  # sum = 0.989 (m = -11e-3)
            [0.072, 0.190, 0.630, 0.078, 0.009],  # sum = 0.979 (m = -21e-3)
            [0.004, 0.006, 0.155, 0.610, 0.213],  # sum = 0.988 (m = -12e-3)
        ],
        dtype=np.float64,
    )
    r_bar_true = n_gamma_true.sum(axis=1)
    ones = np.ones(len(z_slices))
    zeros = np.zeros(len(z_slices))

    def build(s1, s2):
        return _make_matched_arm(
            n_tiles=8,
            n_per_tile=400,
            bin_ids=bin_ids,
            z_slices=z_slices,
            n_gamma_true=n_gamma_true,
            slice_shears=(s1, s2),
            rng_shared=np.random.default_rng(777),
            rng_arm=np.random.default_rng(1),
            sigma_e_arm=0.0,
            use_dict=use_dict,
        )

    arms = {
        "noshear": build(zeros, zeros),
        "1p": build(+g_in * ones, zeros),
        "1m": build(-g_in * ones, zeros),
        "2p": build(zeros, +g_in * ones),
        "2m": build(zeros, -g_in * ones),
    }
    for a in range(len(z_slices)):
        if background == "minus":
            sh = -g_in * ones
            sh[a] = +g_in
            arms[f"1p_z{a}"] = build(sh, zeros)
            arms[f"2p_z{a}"] = build(zeros, sh)
        elif background == "zero":
            shp = zeros.copy()
            shp[a] = +g_in
            shm = zeros.copy()
            shm[a] = -g_in
            arms[f"1p_z{a}"] = build(shp, zeros)
            arms[f"1m_z{a}"] = build(shm, zeros)
            arms[f"2p_z{a}"] = build(zeros, shp)
            arms[f"2m_z{a}"] = build(zeros, shm)
        else:
            shp = zeros.copy()
            shp[a] = +g_in
            arms[f"1p_z{a}"] = build(shp, zeros)
            arms[f"2p_z{a}"] = build(zeros, shp)

    z_grid = np.linspace(0.0, 3.0, 301)
    cal = blending.calibrate_blending(
        arms,
        z_slices,
        z_grid,
        g_in=g_in,
        background=background,
        components=(1, 2),
        n_samples=1000,
        seed=13,
    )
    resp = cal.response
    np.testing.assert_allclose(resp.N_gamma, n_gamma_true, atol=1e-12)
    np.testing.assert_allclose(resp.R_bar, r_bar_true, atol=1e-12)
    np.testing.assert_allclose(resp.N_gamma_sum, r_bar_true, atol=1e-12)
    np.testing.assert_allclose(resp.m, r_bar_true - 1.0, atol=1e-12)
    np.testing.assert_allclose(resp.closure, 0.0, atol=1e-12)
    assert resp.cov.shape == (4, 6, 6)
    assert resp.full_cov.shape == (24, 24)


def test_end_to_end_contracts_and_noisy_recovery() -> None:
    """End-to-end `sampling -> measure.match -> blending.calibrate_blending` recovers injected bias."""
    tile = _make_synthetic_tile(naxis=3000)
    galaxies, stars = _make_synthetic_pools(n_gal=4000, n_star=400, seed=19)
    z_slices = [(0.0, 0.5), (0.5, 1.0), (1.0, 3.0)]
    g_in = 0.025
    n_tiles = 16

    # Known physical response for a single bin: perturb around the sampled population's
    # true slice fractions so the smooth blending model stays in its perturbative regime.
    m_inj = -0.020
    r_true = 0.85

    # Pre-sample tiles once so we know the exact parent slice fractions of the sampled galaxies.
    tile_bases = [
        sample_tile_balrog(tile, galaxies, stars, seed=200 + t, star_fraction=0.05)
        for t in range(n_tiles)
    ]
    z_all = np.concatenate(
        [b["z_true"][b["object_type"] != int(ObjectType.STAR)] for b in tile_bases]
    )
    n_phot_actual = np.array(
        [np.mean((z_all >= lo) & (z_all < hi)) for lo, hi in z_slices], dtype=np.float64
    )
    n_true_weights = (1.0 + m_inj) * n_phot_actual + np.array([-0.010, +0.002, +0.008])

    arm_tables: dict[str, dict[int, MatchedTable]] = {}
    arm_names = ["noshear", "1p", "1m", "2p", "2m"] + [
        f"{c}p_z{a}" for c in (1, 2) for a in range(len(z_slices))
    ]
    for name in arm_names:
        arm_tables[name] = {}

    for t, base in enumerate(tile_bases):
        truth_arms = make_zslice_arms(
            base,
            z_slices,
            tangent_center=tile.tangent_center,
            g_in=g_in,
            components=(1, 2),
            background="minus",
            shear_positions=False,
        )
        rng_tile = np.random.default_rng(500 + t)
        n_obj = len(base)
        is_gal = base["object_type"] != int(ObjectType.STAR)
        e1_int = rng_tile.normal(0.0, 0.25, size=n_obj)
        e2_int = rng_tile.normal(0.0, 0.25, size=n_obj)
        band = base.metadata.bands[0]

        for arm_idx, name in enumerate(arm_names):
            truth = truth_arms[name]
            # Extract mean applied shear per true-z slice from the TruthCatalog itself!
            s1 = np.zeros(len(z_slices))
            s2 = np.zeros(len(z_slices))
            ss = truth["shear_slice"]
            for a in range(len(z_slices)):
                in_a = ss == a
                if np.any(in_a):
                    s1[a] = float(np.mean(truth["gamma1"][in_a]))
                    s2[a] = float(np.mean(truth["gamma2"][in_a]))

            g1_eff = float(n_true_weights @ s1)
            g2_eff = float(n_true_weights @ s2)
            rng_arm = np.random.default_rng(10_000 * t + arm_idx)

            meas_meta = CatalogMetadata(
                spin2=Spin2Convention.IAU,
                ellipticity_type=EllipticityType.SHEAR,
                reddening=Reddening.EXTINCTED,
                bands=(band,),
                detection_bands=(band,),
            )
            gal_idx = np.flatnonzero(is_gal)
            n_det = len(gal_idx)
            measured = MeasuredCatalog.from_arrays(
                {
                    "meas_id": np.arange(1, n_det + 1, dtype=np.int64),
                    "ra": truth["ra"][gal_idx],
                    "dec": truth["dec"][gal_idx],
                    "e1": (e1_int[gal_idx] + r_true * g1_eff + rng_arm.normal(0.0, 0.008, n_det)).astype(
                        np.float32
                    ),
                    "e2": (e2_int[gal_idx] + r_true * g2_eff + rng_arm.normal(0.0, 0.008, n_det)).astype(
                        np.float32
                    ),
                    "weight": np.ones(n_det, dtype=np.float32),
                    "hlr_obs": truth["hlr"][gal_idx],
                    "snr": np.full(n_det, 30.0, dtype=np.float32),
                    "flags": np.zeros(n_det, dtype=np.int32),
                    f"flux_{band}": truth[f"flux_{band}"][gal_idx],
                    f"flux_err_{band}": np.full(n_det, 0.05, dtype=np.float32),
                    "r11": np.full(n_det, r_true, dtype=np.float32),
                    "r22": np.full(n_det, r_true, dtype=np.float32),
                },
                metadata=meas_meta,
            )
            matched = match(
                truth,
                measured,
                include_truth_columns=("z_true", "shear_slice", "inj_weight"),
                include_measured_columns=("e1", "e2", "weight", "r11", "r22", "flags"),
            )
            arm_tables[name][t] = matched

    z_grid = np.linspace(0.0, 3.0, 301)
    cal = blending.calibrate_blending(
        arm_tables,
        z_slices,
        z_grid,
        g_in=g_in,
        background="minus",
        tomo_bin=None,
        bin_ids=(0,),
        n_samples=2000,
        seed=42,
    )
    resp = cal.response
    assert resp.N_gamma.shape == (1, 3)
    assert resp.cov.shape == (1, 4, 4)

    # Injected response and m recovered within 3 sigma; closure passes within 3 sigma.
    z_scores = np.abs(resp.N_gamma[0] - n_true_weights) / resp.N_gamma_err[0]
    assert np.all(z_scores < 3.0), f"N_gamma z-scores too large: {z_scores}"
    assert abs(resp.m[0] - m_inj) < 3.0 * resp.R_bar_err[0]
    assert abs(resp.closure[0]) < 3.0 * resp.closure_err[0]
    assert abs(cal.m[0] - m_inj) < 3.0 * cal.m_err[0]

    # apply_blending_kernel round-trips the fitted MAP (m, dz, nz_eff)
    fit0 = cal.fits[0]
    nz_eff_rt, m_rt, dz_rt = blending.apply_blending_kernel(
        z_grid, fit0.nz_phot, fit0.kernel, additive=fit0.additive
    )
    np.testing.assert_allclose(nz_eff_rt, fit0.nz_eff, atol=1e-12)
    np.testing.assert_allclose(m_rt, float(np.trapezoid(fit0.nz_gamma, z_grid) - 1.0), atol=1e-12)
    np.testing.assert_allclose(
        dz_rt,
        float(np.trapezoid(fit0.nz_eff * z_grid, z_grid) - fit0.zbar_phot),
        atol=1e-12,
    )


def test_fit_blending_kernel_recovers_shift_and_additive_tail() -> None:
    """Smooth MacCrann+22 fitter recovers injected (m, dz) both with and without G(z)."""
    z = np.linspace(0.0, 2.5, 251)
    nz_phot = (z**4.0) * np.exp(-((z / 0.55) ** 2.2))
    nz_phot /= np.trapezoid(nz_phot, z)
    z_slices = [(0.0, 0.38), (0.38, 0.55), (0.55, 0.75), (0.75, 1.05), (1.05, 2.5)]

    # 2-parameter test: pure multiplicative bias + shift
    m_inj = -0.022
    dz_inj = -0.015
    nz_true = (1.0 + m_inj) * np.interp(z - dz_inj, z, nz_phot, left=0.0, right=0.0)
    r_bar_obs = float(np.trapezoid(nz_true, z))
    n_gamma_obs = blending._integrate_slices(z, nz_true, z_slices)
    cov = np.diag([0.002**2] + [0.0025**2] * len(z_slices))

    fit = blending.fit_blending_kernel(
        z, nz_phot, z_slices, n_gamma_obs, cov, r_bar=r_bar_obs, n_samples=8000, seed=11
    )
    assert abs(fit.m - m_inj) < 0.0015
    assert abs(fit.dz - dz_inj) < 0.0025
    assert fit.mdz_cov.shape == (2, 2)
    assert fit.chi2 < 2.0
    assert fit.dof == 4

    # 3-parameter test with additive high-z blending template G(z)
    g_tpl = np.exp(-0.5 * ((z - 1.5) / 0.25) ** 2)
    g_tpl /= np.trapezoid(g_tpl, z)
    g0_true = 0.015
    nz_true_g = (1.0 - 0.010) * nz_phot + g0_true * g_tpl
    m_true_g = float(np.trapezoid(nz_true_g, z) - 1.0)
    dz_true_g = float(
        np.trapezoid(z * nz_true_g, z) / np.trapezoid(nz_true_g, z) - np.trapezoid(z * nz_phot, z)
    )
    r_bar_g = 1.0 + m_true_g
    ng_g = blending._integrate_slices(z, nz_true_g, z_slices)
    fit_g = blending.fit_blending_kernel(
        z, nz_phot, z_slices, ng_g, cov, r_bar=r_bar_g, g_template=g_tpl, n_samples=8000, seed=17
    )
    assert abs(fit_g.theta_map[2] - g0_true) < 1e-6
    assert abs(fit_g.m - m_true_g) < 0.001
    assert abs(fit_g.dz - dz_true_g) < 0.001
    assert fit_g.dof == 3

    # Without constant-shear r_bar (slice-only fit)
    fit_no_r = blending.fit_blending_kernel(
        z, nz_phot, z_slices, n_gamma_obs, cov[1:, 1:], r_bar=None, n_samples=4000, seed=5
    )
    assert abs(fit_no_r.m - m_inj) < 0.002
    assert abs(fit_no_r.dz - dz_inj) < 0.003


def test_apply_blending_kernel_ensemble_and_helpers() -> None:
    """`apply_blending_kernel` broadcasts across ensembles; `tiles_required` and slice shift work."""
    z = np.linspace(0.0, 2.0, 201)
    centers = np.array([0.35, 0.55, 0.80])
    nz_ens = np.exp(-0.5 * ((z[None, :] - centers[:, None]) / 0.12) ** 2)
    nz_ens /= np.trapezoid(nz_ens, z, axis=-1)[:, None]

    # Constant multiplicative kernel F(z) = -0.015 gives exact m = -0.015, dz = 0.
    nz_eff, m, dz = blending.apply_blending_kernel(z, nz_ens, np.full_like(z, -0.015))
    np.testing.assert_allclose(m, -0.015, atol=1e-12)
    np.testing.assert_allclose(dz, 0.0, atol=1e-12)
    np.testing.assert_allclose(nz_eff, nz_ens, atol=1e-12)

    # Non-parametric slice shift
    z_slices = [(0.0, 0.5), (0.5, 1.0), (1.0, 2.0)]
    n_phot = np.array([[0.8, 0.15, 0.05]])
    n_gamma = np.array([[0.78, 0.15, 0.07]])  # weight moved from slice 0 to slice 2 -> positive dz
    dz_sl = blending.slice_mean_redshift_shift(z_slices, n_gamma, n_phot)
    assert dz_sl[0] > 0.02

    # Tile-count scaling
    assert blending.tiles_required(0.0075, 25, 0.005) == pytest.approx(56.25)
    arr = blending.tiles_required(np.array([0.0075, 0.0050]), 25, 0.0025)
    np.testing.assert_allclose(arr, [225.0, 100.0])


def test_accumulate_arm_use_inj_weight_and_r_sel() -> None:
    """Importance weights (`use_inj_weight=True`) and selection response `r_sel` enter cleanly."""
    meta = CatalogMetadata(
        spin2=Spin2Convention.IAU,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=Reddening.EXTINCTED,
        bands=("cfis_megacam_r",),
    )
    n = 4
    tbl = MatchedTable.from_arrays(
        {
            "object_id": np.arange(n, dtype=np.int64),
            "meas_id": np.arange(n, dtype=np.int64),
            "detected": np.ones(n, dtype=np.bool_),
            "injected": np.ones(n, dtype=np.bool_),
            "injection_flag": np.zeros(n, dtype=np.uint32),
            "match_sep": np.zeros(n, dtype=np.float32),
            "is_good_match": np.ones(n, dtype=np.bool_),
            "is_nearest_neighbor": np.ones(n, dtype=np.bool_),
            "is_unique_truth_entry": np.ones(n, dtype=np.bool_),
            "group_id": np.full(n, -1, dtype=np.int64),
            "n_input_group": np.ones(n, dtype=np.int32),
            "n_detec_group": np.ones(n, dtype=np.int32),
            "blend_flag": np.zeros(n, dtype=np.uint8),
            "tomo_bin": np.zeros(n, dtype=np.int16),
            "e1": np.array([0.1, 0.1, 0.3, 0.3], dtype=np.float32),
            "e2": np.zeros(n, dtype=np.float32),
            "weight": np.ones(n, dtype=np.float32),
            "inj_weight": np.array([3.0, 3.0, 1.0, 1.0], dtype=np.float32),
            "r11": np.full(n, 0.8, dtype=np.float32),
            "r22": np.full(n, 0.8, dtype=np.float32),
        },
        metadata=meta,
    )
    s_unw = blending.accumulate_arm(tbl, use_inj_weight=False)
    s_w = blending.accumulate_arm(tbl, use_inj_weight=True)
    # Unweighted mean e1 = 0.2, g1 = 0.2 / 0.8 = 0.25
    np.testing.assert_allclose(blending.calibrated_mean_shear(s_unw)[0, 0], 0.25, atol=1e-6)
    # Weighted mean e1 = (6*0.1 + 2*0.3)/8 = 0.15, g1 = 0.15 / 0.8 = 0.1875
    np.testing.assert_allclose(blending.calibrated_mean_shear(s_w)[0, 0], 0.1875, atol=1e-6)

    # With selection response R_sel = 0.2 * I -> R_tot = 1.0 * I -> g1 = 0.2
    s_sel = blending.accumulate_arm(tbl, use_inj_weight=False, r_sel=0.2 * np.eye(2))
    np.testing.assert_allclose(blending.calibrated_mean_shear(s_sel)[0, 0], 0.2, atol=1e-6)
