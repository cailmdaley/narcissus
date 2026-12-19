"""Unit & regression tests for River 1 Wave 24:
GalSim 2.6.1 even-stamp centroid bug forensics and ShapePipe v2.2+ PSF Route 1a vs 1b.

Includes a live SWarp 2.41.5 + Source Extractor 2.25.0 smoke test when binaries are present.
"""

from __future__ import annotations

import math
from pathlib import Path
import shutil

import galsim
import numpy as np
import pytest

from narcissus.observe.unions_galsim_and_psf_routes import (
    PIXEL_SCALE_NOMINAL,
    UPSTREAM_GALSIM_BUG_NOTE,
    apply_route1a_affine_moment_correction,
    build_des_noise_replaced_uberseg_cutout,
    compute_d2_recommendation,
    compute_exact_coadd_psf_stamp,
    compute_psf_rho_stats,
    draw_image_centroid_safe,
    eval_ortho_psf_basis,
    fit_exposure_psfex_ortho_from_stars,
    fit_predict_route1b_pixel_gp,
    install_galsim_even_stamp_guard,
    local_to_global,
    measure_even_stamp_shear_bias_matrix,
    measure_psf_leakage_alpha,
    measure_stamp_moments,
    probe_galsim_even_stamp_bug,
    psfex_to_ortho_matrix,
    regularize_psfex_basis_route1b_static,
)


def test_galsim_even_stamp_bug_reproducer_and_mitigation() -> None:
    """Verify exact GalSim 2.6.1 even-stamp centroid bug isolation and exact mitigations."""
    report = probe_galsim_even_stamp_bug(stamp_sizes=(32, 48, 51, 64, 75), n_phase_grid=10)
    assert "Upstream Reproducer Note" in UPSTREAM_GALSIM_BUG_NOTE

    # Both mitigations must achieve < 1e-5 px error across ALL even and odd stamp sizes
    for n_str, entry in report["by_stamp_size"].items():
        assert entry["max_abs_err_bounds_px"] < 1e-5, f"bounds mitigation failed at N={n_str}"
        assert entry["max_abs_err_odd_pad_px"] < 1e-5, f"odd_pad mitigation failed at N={n_str}"
        if entry["parity"] == "odd":
            assert entry["max_abs_err_raw_px"] < 1e-5

    # On GalSim 2.6.1 specifically, confirm the bug is reproduced at exact +1.0 px on even stamps
    if report["galsim_version"].startswith("2.6."):
        assert report["bug_present"] is True
        for even_n in ("32", "48", "64"):
            assert report["by_stamp_size"][even_n]["max_abs_err_raw_px"] == pytest.approx(1.0, abs=1e-4)
        for api_safe in ("nx_ny_odd_center", "bounds_even_center", "image_even_center", "auto_center", "nx_ny_even_offset"):
            assert report["api_paths_n32_max_err_px"][api_safe] < 1e-5

    # Context-manager guard restores exact centroiding for even stamps and cleans up on exit
    obj = galsim.Gaussian(sigma=0.45)
    pos = galsim.PositionD(100.25, 200.25)
    wcs = galsim.PixelScale(PIXEL_SCALE_NOMINAL)
    with install_galsim_even_stamp_guard(strategy="bounds"):
        im = obj.drawImage(nx=32, ny=32, wcs=wcs, center=pos, dtype=np.float64)
        assert im.array.shape == (32, 32)
        yy, xx = np.mgrid[im.ymin : im.ymax + 1, im.xmin : im.xmax + 1]
        cx = float(np.sum(xx * im.array) / np.sum(im.array))
        cy = float(np.sum(yy * im.array) / np.sum(im.array))
        assert abs(cx - pos.x) < 1e-5
        assert abs(cy - pos.y) < 1e-5


def test_even_stamp_coadd_shear_closure_under_0p1pct() -> None:
    """Verify multi-exposure coadd shear bias drops below |m| < 0.001 across even & odd stamps."""
    res = measure_even_stamp_shear_bias_matrix(
        stamp_sizes=(32, 48, 51, 64, 75),
        n_pairs=24,
        n_exp=4,
        include_mcal=False,
        seed=2401,
    )
    for n_str, entry in res["by_stamp_size"].items():
        m_bounds = entry["strategies"]["bounds"]["gs_m"]
        m_odd = entry["strategies"]["odd_pad"]["gs_m"]
        assert abs(m_bounds) < 0.001, f"bounds m={m_bounds:+.5f} exceeded 0.1% at N={n_str}"
        assert abs(m_odd) < 0.001, f"odd_pad m={m_odd:+.5f} exceeded 0.1% at N={n_str}"
        if entry["parity"] == "odd":
            assert abs(entry["strategies"]["unmitigated"]["gs_m"]) < 0.001
        elif res["galsim_version"].startswith("2.6."):
            # Unmitigated even stamps must show a large negative multiplicative shear bias
            assert entry["strategies"]["unmitigated"]["gs_m"] < -0.03


def test_route1a_affine_moment_correction_identity_and_closure() -> None:
    """Route 1a affine correction is exact identity at zero delta and closes target (T, e1, e2)."""
    psf_obj = galsim.Moffat(beta=3.5, fwhm=0.70).shear(g1=0.02, g2=-0.015)
    st = np.asarray(psf_obj.drawImage(nx=51, ny=51, scale=PIXEL_SCALE_NOMINAL, dtype=np.float64).array)
    st /= float(np.sum(st))
    m0 = measure_stamp_moments(st)

    # Exact identity when target == source
    st_id = apply_route1a_affine_moment_correction(st, m0["T"], m0["e1"], m0["e2"])
    np.testing.assert_allclose(st_id, st, atol=1e-12)

    # Target shift: +6% in T, +0.025 in e1, -0.020 in e2
    t_tgt = m0["T"] * 1.06
    e1_tgt = m0["e1"] + 0.025
    e2_tgt = m0["e2"] - 0.020
    st_corr = apply_route1a_affine_moment_correction(st, t_tgt, e1_tgt, e2_tgt)
    m1 = measure_stamp_moments(st_corr)
    assert abs(m1["T"] - t_tgt) / t_tgt < 2e-3
    assert abs(m1["e1"] - e1_tgt) < 1.5e-3
    assert abs(m1["e2"] - e2_tgt) < 1.5e-3


def test_route1b_static_prior_regularization_and_pixel_gp() -> None:
    """Verify Route 1b Legendre basis, Gram-matrix Ridge limits, and pixel-GP recovery."""
    M = psfex_to_ortho_matrix(1024.5, 1024.0, 2306.5, 2306.0)
    assert M.shape == (6, 6)
    assert np.all(np.isfinite(M))

    # Build a synthetic 2-CCD field with spatially varying Moffat beta (M40) and ellipticity
    rng = np.random.default_rng(77)
    ny = nx = 31
    n_tr = 36
    ccds_tr = np.concatenate([np.zeros(n_tr // 2, dtype=np.int32), np.ones(n_tr // 2, dtype=np.int32)])
    x_tr = rng.uniform(100.0, 1950.0, size=n_tr)
    y_tr = rng.uniform(200.0, 4400.0, size=n_tr)
    snr_tr = rng.uniform(60.0, 150.0, size=n_tr)

    def _make_true_stamp(x: float, y: float) -> np.ndarray:
        u = (x - 1024.5) / 1024.0
        v = (y - 2306.5) / 2306.0
        fwhm = 0.68 + 0.03 * u - 0.02 * v
        g1 = 0.02 + 0.015 * u
        g2 = -0.01 + 0.012 * v
        obj = galsim.Moffat(beta=3.5, fwhm=fwhm).shear(g1=g1, g2=g2)
        arr = np.asarray(obj.drawImage(nx=nx, ny=ny, scale=PIXEL_SCALE_NOMINAL, dtype=np.float64).array)
        return arr / float(np.sum(arr))

    stamps_tr = np.stack([_make_true_stamp(x_tr[i], y_tr[i]) for i in range(n_tr)], axis=0)
    # Test Gram-matrix Ridge limits on CCD 0
    m0 = ccds_tr == 0
    L_raw, G = fit_exposure_psfex_ortho_from_stars(stamps_tr[m0], x_tr[m0], y_tr[m0], ccd=0)
    L_prior = L_raw * 0.5
    L_zero = regularize_psfex_basis_route1b_static(L_raw, G, L_prior, lambda_lin=0.0, lambda_quad=0.0)
    np.testing.assert_allclose(L_zero, L_raw, atol=1e-8)

    L_strong = regularize_psfex_basis_route1b_static(L_raw, G, L_prior, lambda_lin=1e7, lambda_quad=1e7)
    # Linear and quadratic modes shrink to L_prior while piston (mode 0) remains unpenalized
    np.testing.assert_allclose(L_strong[1:], L_prior[1:], atol=1e-4)

    # Test top-CCD 180-deg rotation parity
    L_glob = local_to_global(L_raw, ccd=0)  # ccd=0 is top half
    np.testing.assert_allclose(L_glob[0], L_raw[0, ::-1, ::-1])
    np.testing.assert_allclose(L_glob[1], -L_raw[1, ::-1, ::-1])

    # Test Route 1b pixel-GP interpolation on held-out stars
    prior_map = {0: L_raw.copy(), 1: L_raw.copy()}
    x_ev = np.array([500.0, 1500.0, 1000.0, 1200.0])
    y_ev = np.array([1000.0, 3500.0, 2200.0, 1400.0])
    c_ev = np.array([0, 0, 1, 1], dtype=np.int32)
    pred = fit_predict_route1b_pixel_gp(
        stamps_tr, ccds_tr, x_tr, y_tr, snr_tr, c_ev, x_ev, y_ev, prior_map, n_pca_modes=4
    )
    assert pred.shape == (4, ny, nx)
    np.testing.assert_allclose(np.sum(pred, axis=(1, 2)), 1.0, atol=1e-6)
    for i in range(4):
        mt = measure_stamp_moments(_make_true_stamp(x_ev[i], y_ev[i]))
        mp = measure_stamp_moments(pred[i])
        assert abs(mp["e1"] - mt["e1"]) < 0.015
        assert abs(mp["e2"] - mt["e2"]) < 0.015


def test_rho_stats_alpha_leakage_and_d2_recommendation() -> None:
    """Verify Rowe rho_1..rho_5, alpha_PSF recovery, and D2 scorecard decision logic."""
    rng = np.random.default_rng(99)
    n = 200
    x = rng.uniform(0.0, 30.0, size=n)
    y = rng.uniform(0.0, 30.0, size=n)
    e1_p = 0.03 * np.cos(x / 10.0)
    e2_p = 0.02 * np.sin(y / 10.0)
    de1 = 0.005 * np.cos(x / 10.0) + rng.normal(0.0, 0.001, size=n)
    de2 = 0.005 * np.sin(y / 10.0) + rng.normal(0.0, 0.001, size=n)
    dT = 0.01 + rng.normal(0.0, 0.002, size=n)

    rho = compute_psf_rho_stats(x, y, e1_p, e2_p, de1, de2, dT)
    assert rho["rho1_core_mean"] > 0.0
    assert np.isfinite(rho["rho5_core_mean"])

    # Exact linear PSF leakage alpha = +0.025
    e1_gal = 0.025 * e1_p * 0.8 + rng.normal(0.0, 1e-4, size=n)
    r11 = np.full(n, 0.8)
    alpha_res = measure_psf_leakage_alpha(e1_gal, r11, e1_p, group_ids=np.arange(n) % 5)
    assert alpha_res["alpha"] == pytest.approx(0.025, abs=2e-3)

    # Exact coadd PSF and uberseg cutout sanity
    st = np.zeros((15, 15), dtype=np.float64)
    st[7, 7] = 1.0
    coadd = compute_exact_coadd_psf_stamp([st, st], [1.0, 3.0])
    assert float(np.sum(coadd)) == pytest.approx(1.0)
    seg = np.zeros((31, 31), dtype=np.int32)
    seg[14:17, 14:17] = 1
    seg[24:28, 24:28] = 2
    img = np.zeros((31, 31), dtype=np.float64)
    img[15, 15] = 100.0
    img[26, 26] = 500.0
    cut, mask, frac = build_des_noise_replaced_uberseg_cutout(img, seg, 1, 15.0, 15.0, 21, 1.0, rng)
    assert cut.shape == (21, 21)
    assert mask.shape == (21, 21)
    assert 0.0 < frac < 1.0
    assert cut[10, 10] == pytest.approx(100.0)

    # D2 recommendation
    card = {
        "route_1a_gp8_affine": {"m": -0.001, "c": 5e-5, "alpha_psf": 0.004, "rho1_core_mean": 1.2e-5, "rms_dM40": 0.04},
        "route_1b_static_prior": {"m": -0.0015, "c": 8e-5, "alpha_psf": 0.005, "rho1_core_mean": 1.6e-5, "rms_dM40": 0.025},
        "route_1b_pixel_gp": {"m": -0.0008, "c": 4e-5, "alpha_psf": 0.003, "rho1_core_mean": 1.0e-5, "rms_dM40": 0.015},
    }
    rec = compute_d2_recommendation(card)
    assert rec["recommended_route"] == "route_1b_pixel_gp"
    assert rec["route_1b_pixel_gp_passes_all_budgets"] is True


def test_real_swarp_and_sextractor_live_smoke(tmp_path: Path) -> None:
    """Live smoke test verifying real SWarp 2.41.5 + Source Extractor 2.25.0 execution
    via ``narcissus.images.injection`` + ``coaddition.coadd`` + ``sextractor.run_sextractor``
    under ``install_galsim_even_stamp_guard(strategy='bounds')``.
    """
    import os
    import tempfile

    swarp_bin = Path("/scratch/cdaley/blending-joint-m-nz/env/swarp/bin/swarp")
    sex_sif = Path("/project/6001537/cdaley/sp/containers/shapepipe-develop-240b37e4.sif")
    if not swarp_bin.exists() or not sex_sif.exists() or (shutil.which("apptainer") is None and shutil.which("singularity") is None):
        pytest.skip("Real SWarp / Source Extractor binaries not available in this environment.")

    from astropy.io import fits
    from astropy.wcs import WCS
    from narcissus.contracts import (
        BackgroundMode,
        ExposureMetadata,
        ExposureTable,
        Spin2Convention,
        TruthCatalog,
    )
    from narcissus.images import coaddition, injection
    from narcissus.measure import sextractor
    from narcissus.survey.surveys.unions_conditions import (
        BAND_R,
        InstrumentConfig,
        PsfExField,
        PsfExModel,
        UnionsTileConditions,
    )

    ny = nx = 256
    ra0, dec0 = 253.246, 33.5
    hdr = fits.Header()
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = nx
    hdr["NAXIS2"] = ny
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CRVAL1"] = ra0
    hdr["CRVAL2"] = dec0
    hdr["CRPIX1"] = 128.5
    hdr["CRPIX2"] = 128.5
    hdr["CD1_1"] = -PIXEL_SCALE_NOMINAL / 3600.0
    hdr["CD1_2"] = 0.0
    hdr["CD2_1"] = 0.0
    hdr["CD2_2"] = PIXEL_SCALE_NOMINAL / 3600.0
    thdr = hdr.tostring(sep="\n", endcard=True)
    wcs = WCS(hdr)
    cc = wcs.calc_footprint()

    psf_arr = np.asarray(
        galsim.Moffat(beta=3.5, fwhm=0.70).drawImage(nx=31, ny=31, scale=PIXEL_SCALE_NOMINAL, dtype=np.float64).array,
        dtype=np.float64,
    )
    psf_arr /= float(np.sum(psf_arr))
    pm = PsfExModel(
        basis=psf_arr[None, :, :],
        poldeg1=0,
        polzero1=128.5,
        polscal1=128.0,
        polzero2=128.5,
        polscal2=128.0,
        psf_samp=1.0,
        trim_offset_x=0.0,
        trim_offset_y=0.0,
    )
    exps = ExposureTable.from_columns(
        {
            "exp_id": np.array([101, 102], dtype=np.int64),
            "ccd_id": np.array([0, 0], dtype=np.int32),
            "band": [BAND_R, BAND_R],
            "ra_min": np.full(2, float(cc[:, 0].min())),
            "ra_max": np.full(2, float(cc[:, 0].max())),
            "dec_min": np.full(2, float(cc[:, 1].min())),
            "dec_max": np.full(2, float(cc[:, 1].max())),
            "wcs_header": [thdr, thdr],
            "naxis1": np.full(2, nx, dtype=np.int32),
            "naxis2": np.full(2, ny, dtype=np.int32),
            "pixel_scale": np.full(2, PIXEL_SCALE_NOMINAL, dtype=np.float32),
            "trim_offset_x": np.zeros(2, dtype=np.float32),
            "trim_offset_y": np.zeros(2, dtype=np.float32),
            "zeropoint": np.full(2, 30.0, dtype=np.float32),
            "exptime": np.full(2, 300.0, dtype=np.float32),
            "sky_bg": np.full(2, 200.0, dtype=np.float32),
            "noise_var": np.full(2, 100.0, dtype=np.float32),
            "gain": np.full(2, 1.6, dtype=np.float32),
            "blank_sky_var_ratio": np.ones(2, dtype=np.float32),
            "saturation_adu": np.full(2, 50000.0, dtype=np.float32),
            "airmass": np.full(2, 1.1, dtype=np.float32),
            "zenith_pa": np.zeros(2, dtype=np.float32),
            "mjd": np.full(2, 59000.0),
            "mask_flags": np.zeros(2, dtype=np.int32),
            "image_path": ["", ""],
            "weight_path": ["", ""],
            "mask_path": ["", ""],
            "noise_corr_path": ["", ""],
            "amp_gains": [[1.6, 1.6], [1.6, 1.6]],
            "gain_is_empirical": np.zeros(2, dtype=bool),
            "amp_split_x": np.full(2, nx // 2, dtype=np.int32),
        },
        metadata=ExposureMetadata(spin2=Spin2Convention.IAU, seed_manifest={"shot_noise": 1, "background": 2}),
    )
    pf = PsfExField(exposures=exps, models={(101, 0): pm, (102, 0): pm})
    inst = InstrumentConfig(name="megacam", pixel_scale=PIXEL_SCALE_NOMINAL, bands=(BAND_R,), detection_bands=(BAND_R,), edge_buffer_px=0)
    survey = UnionsTileConditions(
        tile_id="smoke_r1w24", tile_header=thdr, tile_naxis1=nx, tile_naxis2=ny, tile_center=(ra0, dec0),
        exposure_ids=(101, 102), spin2=Spin2Convention.IAU, instrument=inst, exposures=exps,
        psf_true=pf, psf_model=pf,
    )

    xs = np.array([80.25, 128.25, 176.75])
    ys = np.array([80.25, 128.75, 176.25])
    ras, decs = wcs.all_pix2world(xs, ys, 0)
    truth = TruthCatalog.from_dict(
        {
            "ra": ras, "dec": decs, "mag": np.array([21.0, 21.5, 22.0]),
            "hlr": np.array([0.4, 0.5, 0.45]), "e_int": np.zeros((3, 2)), "gamma": np.zeros((3, 2)),
        },
        band=BAND_R,
        seed_manifest={"shot_noise": 1, "background": 2},
    )

    tmp_base = os.environ.get("SLURM_TMPDIR") or str(tmp_path)
    with tempfile.TemporaryDirectory(prefix="r1w24_smoke_", dir=tmp_base) as tmp:
        tmp_p = Path(tmp)
        with install_galsim_even_stamp_guard(strategy="bounds"):
            img_set = injection.inject(truth, survey, bg=BackgroundMode.SYNTHETIC, band=BAND_R)
        cset = coaddition.coadd(
            img_set, survey, backend="swarp", band=BAND_R, workdir=tmp_p, outdir=tmp_p,
            swarp_bin=str(swarp_bin), nthreads=1, subtract_back=False,
        )
        assert cset.backend == "swarp"
        assert cset.science_path.is_file() and cset.weight_path.is_file()

        cfg = sextractor.SExtractorConfig(
            band=BAND_R, zeropoint=30.0, container=sex_sif,
            sex_params={"BACK_TYPE": "AUTO", "BACK_SIZE": "64", "BACK_FILTERSIZE": "3"},
            workdir=tmp_p / "sex_work",
        )
        meas, paths = sextractor.run_sextractor(
            cset.science_path, cset.weight_path, config=cfg,
            segmap_path=tmp_p / "seg.fits", background_path=tmp_p / "bkg.fits",
            measure_shapes=False, return_paths=True,
        )
        assert len(meas) >= 3
        assert paths["segmap"].is_file() and paths["background"].is_file()
