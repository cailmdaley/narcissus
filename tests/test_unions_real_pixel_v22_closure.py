"""Unit tests for River 1 Wave 23 real SWarp + SExtractor UNIONS v2.2+ closure."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pytest

from narcissus.observe.unions_real_pixel_v22_closure import (
    ARMS_ORDERED,
    TOMO_BINS,
    UNIONS_AREA_DEG2,
    build_des_noise_replaced_uberseg_cutout,
    compute_exact_coadd_psf_stamp,
    compute_paired_crn_real_pixel_metrics,
    decompose_pipeline_residuals,
    ensure_galsim_compat,
    propagate_real_pixel_to_unions_fisher,
)

SWARP_BIN = Path("/scratch/cdaley/blending-joint-m-nz/env/swarp/bin/swarp")
SEX_CONTAINER = Path("/project/6001537/cdaley/sp/containers/shapepipe-develop-240b37e4.sif")
HAS_REAL_SWARP = SWARP_BIN.is_file() or (shutil.which("swarp") is not None)
HAS_REAL_SEX = SEX_CONTAINER.is_file() and (
    (shutil.which("apptainer") is not None) or (shutil.which("singularity") is not None)
)


def test_exact_coadd_psf_stamp_inverse_variance_weights() -> None:
    """Exact inverse-variance stacking reproduces analytical weighted combination."""
    yy, xx = np.mgrid[-10:11, -10:11]
    r2 = xx**2 + yy**2
    p1 = np.exp(-0.5 * r2 / 1.5**2)
    p2 = np.exp(-0.5 * r2 / 3.0**2)
    w = np.array([3.0, 1.0])

    coadd = compute_exact_coadd_psf_stamp([p1 * 10.0, p2 * 5.0], w)
    expected = (3.0 * (p1 / p1.sum()) + 1.0 * (p2 / p2.sum())) / 4.0
    expected /= expected.sum()

    assert np.isclose(coadd.sum(), 1.0, atol=1e-12)
    assert np.allclose(coadd, expected, atol=1e-12)

    with pytest.raises(ValueError):
        compute_exact_coadd_psf_stamp([], [])
    with pytest.raises(ValueError):
        compute_exact_coadd_psf_stamp([p1], [0.0])


def test_des_noise_replaced_uberseg_masks_neighbor_and_preserves_target() -> None:
    """Uberseg replaces neighbor pixels with Gaussian noise while preserving target core."""
    img = np.zeros((101, 101), dtype=np.float64)
    seg = np.zeros((101, 101), dtype=np.int32)

    # Target object (id=1) at (50, 50)
    img[48:53, 48:53] = 100.0
    seg[48:53, 48:53] = 1

    # Bright neighbor (id=2) at (50, 62) -> 12 px away, inside 51x51 cutout
    img[48:53, 60:65] = 5000.0
    seg[48:53, 60:65] = 2

    rng = np.random.default_rng(42)
    cutout, replaced, frac = build_des_noise_replaced_uberseg_cutout(
        img, seg, target_seg_id=1, cx=50.0, cy=50.0, stamp_size=31, sigma_sky=1.0, rng=rng
    )
    assert cutout.shape == (31, 31)
    assert replaced.shape == (31, 31)
    assert 0.1 < frac < 0.8

    # Target core (centered at 15, 15) must be 100% preserved
    assert not np.any(replaced[13:18, 13:18])
    assert np.allclose(cutout[13:18, 13:18], 100.0)

    # Neighbor core (at x = 15 + 12 = 27) must be 100% noise-replaced (no 5000.0 flux!)
    assert np.all(replaced[13:18, 25:30])
    assert np.max(np.abs(cutout[13:18, 25:30])) < 10.0


def test_paired_crn_metrics_exact_recovery_and_waterfall_identity() -> None:
    """Paired CRN estimator recovers exact (m, c, R_gamma, R_sel) and waterfall sums exactly."""
    rng = np.random.default_rng(123)
    n = 400
    g_true = 0.02
    patch_ids = np.repeat(np.arange(10), n // 10)
    e_int = np.concatenate([rng.normal(0.0, 0.25, n // 2), -rng.normal(0.0, 0.25, n // 2)])
    # Make exact 90-deg pairs
    e_half = rng.normal(0.0, 0.25, n // 2)
    e_int = np.concatenate([e_half, -e_half])

    r11 = np.full(n, 0.85)
    w = np.ones(n)
    det = np.ones(n, dtype=bool)

    # Inject m_true = +0.012, c_true = -2.5e-4
    m_inj = 0.012
    c_inj = -2.5e-4
    e1_p = e_int + r11 * ((1.0 + m_inj) * g_true + c_inj)
    e1_m = e_int + r11 * (-(1.0 + m_inj) * g_true + c_inj)

    res = compute_paired_crn_real_pixel_metrics(
        e1_p, r11, w, det, e1_m, r11, w, det, g_true=g_true, patch_ids=patch_ids
    )
    assert np.isclose(res["m"], m_inj, atol=1e-12)
    assert np.isclose(res["c"], c_inj, atol=1e-12)
    assert np.isclose(res["R_gamma"], 0.85, atol=1e-12)
    assert np.isclose(res["R_sel_det"], 0.0, atol=1e-12)
    assert res["n_jk_patches"] == 10

    # Check waterfall decomposition additivity identity
    arm_metrics = {}
    offsets = {
        "ideal_stamp_analytic": 0.0005,
        "real_swarp_oracle": 0.0012,
        "real_swarp_sex_uberseg_manual": 0.0019,
        "real_swarp_sex_back64": 0.0025,
        "real_swarp_sex_back128": 0.0021,
        "real_swarp_sex_back256": 0.0020,
    }
    for arm in ARMS_ORDERED:
        dm = offsets[arm]
        ep_a = e_int + r11 * ((1.0 + dm) * g_true + c_inj)
        em_a = e_int + r11 * (-(1.0 + dm) * g_true + c_inj)
        arm_metrics[arm] = compute_paired_crn_real_pixel_metrics(
            ep_a, r11, w, det, em_a, r11, w, det, g_true=g_true, patch_ids=patch_ids
        )
    wf = decompose_pipeline_residuals(arm_metrics)
    sum_steps = (
        wf["delta_swarp"]["delta_m"]
        + wf["delta_det_uberseg"]["delta_m"]
        + wf["delta_bg_128"]["delta_m"]
    )
    assert np.isclose(sum_steps, wf["delta_realpix_back128_total"]["delta_m"], atol=1e-12)


def test_mock_unions_fisher_cs_and_3x2pt_propagation() -> None:
    """Mock UNIONS 4,582.4 deg^2 CS and 5-bin frostz 3x2pt Fisher propagation behaves physically."""
    zero = propagate_real_pixel_to_unions_fisher(
        [0.0] * len(TOMO_BINS), [0.0] * len(TOMO_BINS), area_deg2=UNIONS_AREA_DEG2, n_ell=8
    )
    assert abs(zero["cosmic_shear"]["delta_S8_over_sigma"]) < 1e-12
    assert abs(zero["three_by_two_pt"]["delta_S8_over_sigma"]) < 1e-12
    # 3x2pt must be strictly more constraining on S8 than CS alone
    assert zero["three_by_two_pt"]["sigma_S8"] < zero["cosmic_shear"]["sigma_S8"]

    # +0.30% multiplicative shift should produce a finite positive S8 shift
    shifted = propagate_real_pixel_to_unions_fisher(
        [0.003] * len(TOMO_BINS), [0.0] * len(TOMO_BINS), area_deg2=UNIONS_AREA_DEG2, n_ell=8
    )
    assert shifted["cosmic_shear"]["delta_S8"] > 0.0
    assert shifted["three_by_two_pt"]["delta_S8"] > 0.0
    assert shifted["cosmic_shear"]["chi2_sys"] > 0.0


@pytest.mark.skipif(
    not (HAS_REAL_SWARP and HAS_REAL_SEX),
    reason="Requires real SWarp binary and Apptainer SExtractor container on Nibi",
)
def test_real_swarp_and_sextractor_live_smoke() -> None:
    """Verify real SWarp 2.41.5 + real Source Extractor 2.25.0 execute end-to-end in SLURM_TMPDIR."""
    ensure_galsim_compat()
    from astropy.io import fits
    from astropy.wcs import WCS
    import galsim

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

    nx, ny = 256, 256
    scale = 0.18577
    scale_deg = scale / 3600.0
    ra0, dec0 = 150.834, 33.0
    cards = [
        ("NAXIS", 2), ("NAXIS1", nx), ("NAXIS2", ny), ("EQUINOX", 2000.0), ("RADESYS", "ICRS"),
        ("CTYPE1", "RA---TAN"), ("CUNIT1", "deg"), ("CRVAL1", ra0), ("CRPIX1", 0.5 * (nx + 1)),
        ("CD1_1", -scale_deg), ("CD1_2", 0.0),
        ("CTYPE2", "DEC--TAN"), ("CUNIT2", "deg"), ("CRVAL2", dec0), ("CRPIX2", 0.5 * (ny + 1)),
        ("CD2_1", 0.0), ("CD2_2", scale_deg), ("PHOTZP", 30.0), ("FSCALE", 1.0), ("GAIN", 1.6),
        ("SATURATE", 50000.0),
    ]
    thdr = fits.Header(cards).tostring(sep="\n", endcard=False, padding=False)
    wcs = WCS(fits.Header.fromstring(thdr, sep="\n"))
    psf_arr = galsim.Convolve([galsim.Moffat(beta=3.5, fwhm=0.7, flux=1.0), galsim.Pixel(scale)]).drawImage(
        nx=31, ny=31, scale=scale, method="no_pixel", dtype=np.float64
    ).array
    psf_arr /= psf_arr.sum()
    pm = PsfExModel(
        basis=psf_arr[None, :, :], poldeg1=0, polzero1=0.0, polscal1=1.0,
        polzero2=0.0, polscal2=1.0, psf_samp=1.0, accepted=50, chi2=1.0,
    )

    cc = wcs.all_pix2world([[0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1]], 0)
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
            "pixel_scale": np.full(2, scale, dtype=np.float32),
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
    inst = InstrumentConfig(name="megacam", pixel_scale=scale, bands=(BAND_R,), detection_bands=(BAND_R,), edge_buffer_px=0)
    survey = UnionsTileConditions(
        tile_id="smoke", tile_header=thdr, tile_naxis1=nx, tile_naxis2=ny, tile_center=(ra0, dec0),
        exposure_ids=(101, 102), spin2=Spin2Convention.IAU, instrument=inst, exposures=exps,
        psf_true=pf, psf_model=pf,
    )

    xs = np.array([80.0, 128.0, 176.0])
    ys = np.array([80.0, 128.0, 176.0])
    ras, decs = wcs.all_pix2world(xs, ys, 0)
    truth = TruthCatalog.from_dict(
        {
            "ra": ras, "dec": decs, "mag": np.array([21.0, 21.5, 22.0]),
            "hlr": np.array([0.4, 0.5, 0.45]), "e_int": np.zeros((3, 2)), "gamma": np.zeros((3, 2)),
        },
        band=BAND_R,
        seed_manifest={"shot_noise": 1, "background": 2},
    )

    tmp_base = os.environ.get("SLURM_TMPDIR") or tempfile.gettempdir()
    with tempfile.TemporaryDirectory(prefix="r1w23_smoke_", dir=tmp_base) as tmp:
        tmp_p = Path(tmp)
        img_set = injection.inject(truth, survey, bg=BackgroundMode.SYNTHETIC, band=BAND_R)
        swarp_path = str(SWARP_BIN) if SWARP_BIN.is_file() else None
        cset = coaddition.coadd(
            img_set, survey, backend="swarp", band=BAND_R, workdir=tmp_p, outdir=tmp_p,
            swarp_bin=swarp_path, nthreads=1, subtract_back=False,
        )
        assert cset.backend == "swarp"
        assert cset.science_path.is_file() and cset.weight_path.is_file()

        seg_path = tmp_p / "seg.fits"
        bkg_path = tmp_p / "bkg.fits"
        cfg = sextractor.SExtractorConfig(
            band=BAND_R, zeropoint=30.0, container=SEX_CONTAINER,
            sex_params={"BACK_TYPE": "AUTO", "BACK_SIZE": "64", "BACK_FILTERSIZE": "3"},
            workdir=tmp_p / "sex_work",
        )
        meas, paths = sextractor.run_sextractor(
            cset.science_path, cset.weight_path, config=cfg,
            segmap_path=seg_path, background_path=bkg_path,
            measure_shapes=False, return_paths=True,
        )
        assert len(meas) >= 3
        assert paths["segmap"].is_file() and paths["background"].is_file()
