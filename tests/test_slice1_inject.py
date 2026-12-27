"""Unit tests and Rung 2 verification gates for UNIONS Slice 1 injection and SWarp coadd."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
import shutil

from astropy.io import fits
from astropy.wcs import WCS
import galsim
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from narcissus.contracts import (
    BackgroundMode,
    CatalogMetadata,
    EllipticityType,
    ExposureMetadata,
    ExposureTable,
    InjectionFlag,
    MorphType,
    ObjectType,
    PsfField,
    Reddening,
    Spin2Convention,
    StampOrigin,
    SurveyConditions,
    TruthCatalog,
)
from narcissus.images import coaddition
from narcissus.images import (
    coadd,
    default_gsparams,
    inject,
    inject_arms,
)
from narcissus.images.bright_stars import FULL_WELL
from narcissus.images.delivered import pixel_noise, sky_level
from narcissus.images.fast_jax import _lanczos_transform, galaxy_psf
from narcissus.images.injection import InjectedExposure, InjectionMask
from narcissus.images.swarp import run_swarp
from narcissus.survey.surveys.stars import gaia_r_mag
from narcissus.survey.surveys.unions_conditions import (
    BAND_R,
    GAIN,
    OVERSCAN_X,
    InstrumentConfig,
    PsfExField,
    PsfExModel,
    UnionsTileConditions,
    load_tile_conditions,
    psfex_terms,
    unwrap_ra,
    usable_chips,
)

pytestmark = pytest.mark.decision("images_and_psf.injection_domain_and_noise")

# Root of the staged UNIONS image-simulation data (fields/g2-253-246/, exp_psf/); real-tile tests skip without it.
IMAGE_SIMS_ROOT = Path(os.environ.get("UNIONS_IMAGE_SIMS_ROOT", "/nonexistent"))
HAS_NIBI_DATA = (IMAGE_SIMS_ROOT / "fields" / "g2-253-246" / "tiles" / "CFIS.253.246.r.fits").exists()
HAS_SWARP = (shutil.which("swarp") is not None) or (shutil.which("SWarp") is not None)


def _tan_wcs_header(
    nx: int,
    ny: int,
    ra0: float = 150.834,
    dec0: float = 33.0,
    scale_arcsec: float = 0.187,
    zp: float = 31.5,
    gain: float = 1.6,
) -> str:
    scale_deg = scale_arcsec / 3600.0
    fscale = 10.0 ** (-0.4 * (zp - 30.0))
    cards = [
        ("NAXIS", 2),
        ("NAXIS1", nx),
        ("NAXIS2", ny),
        ("EQUINOX", 2000.0),
        ("RADESYS", "ICRS"),
        ("CTYPE1", "RA---TAN"),
        ("CUNIT1", "deg"),
        ("CRVAL1", ra0),
        ("CRPIX1", (nx + 1) / 2.0),
        ("CD1_1", -scale_deg),
        ("CD1_2", 0.0),
        ("CTYPE2", "DEC--TAN"),
        ("CUNIT2", "deg"),
        ("CRVAL2", dec0),
        ("CRPIX2", (ny + 1) / 2.0),
        ("CD2_1", 0.0),
        ("CD2_2", scale_deg),
        ("PHOTZP", zp),
        ("FSCALE", fscale),
        ("GAIN", gain),
        ("OBJECT", "TEST_TILE"),
        ("FILTER", "r.MP9602"),
    ]
    return fits.Header(cards).tostring(sep="\n", endcard=False, padding=False)


def _make_synthetic_psfex_model(
    fwhm_arcsec: float = 0.70,
    scale_arcsec: float = 0.187,
    g1: float = 0.02,
    g2: float = -0.015,
    stamp_size: int = 51,
) -> tuple[PsfExModel, galsim.GSObject]:
    """Build a pixel-convolved Moffat PSFEx model and its exact analytic continuous truth."""
    analytic_sky = galsim.Moffat(beta=3.5, fwhm=fwhm_arcsec, flux=1.0).shear(g1=g1, g2=g2)
    pix = galsim.Pixel(scale_arcsec)
    eff = galsim.Convolve([analytic_sky, pix])
    stamp = eff.drawImage(
        nx=stamp_size,
        ny=stamp_size,
        scale=scale_arcsec,
        method="no_pixel",
        dtype=np.float64,
    ).array
    stamp /= stamp.sum()
    model = PsfExModel(
        basis=stamp[None, :, :],
        poldeg1=0,
        polzero1=0.0,
        polscal1=1.0,
        polzero2=0.0,
        polscal2=1.0,
        psf_samp=1.0,
    )
    return model, analytic_sky


def _make_synthetic_conditions(
    *,
    nx: int = 256,
    ny: int = 256,
    n_exp: int = 1,
    noise_var: float = 100.0,
    gain: float = 1.6,
    saturation_adu: float = 32600.0,
    zp: float = 31.5,
    psf_model: PsfExModel | None = None,
    seed_manifest: dict[str, int] | None = None,
) -> tuple[UnionsTileConditions, WCS]:
    scale = 0.187
    hdr_str = _tan_wcs_header(nx, ny, scale_arcsec=scale, zp=zp, gain=gain)
    wcs = WCS(fits.Header.fromstring(hdr_str, sep="\n"))
    corners = wcs.all_pix2world([[0.5, 0.5], [nx + 0.5, 0.5], [0.5, ny + 0.5], [nx + 0.5, ny + 0.5]], 1)
    ra_min, ra_max = float(corners[:, 0].min()), float(corners[:, 0].max())
    dec_min, dec_max = float(corners[:, 1].min()), float(corners[:, 1].max())
    ra0, dec0 = wcs.all_pix2world([[nx / 2.0, ny / 2.0]], 1)[0]

    if psf_model is None:
        psf_model, _ = _make_synthetic_psfex_model(scale_arcsec=scale)

    seeds = {"shot_noise": 1001, "background": 2002} if seed_manifest is None else seed_manifest
    exp_ids = [9000001 + i for i in range(n_exp)]

    exposures = ExposureTable.from_columns(
        {
            "exp_id": np.array(exp_ids, dtype=np.int64),
            "ccd_id": np.zeros(n_exp, dtype=np.int32),
            "band": [BAND_R] * n_exp,
            "ra_min": np.full(n_exp, ra_min, dtype=np.float64),
            "ra_max": np.full(n_exp, ra_max, dtype=np.float64),
            "dec_min": np.full(n_exp, dec_min, dtype=np.float64),
            "dec_max": np.full(n_exp, dec_max, dtype=np.float64),
            "wcs_header": [hdr_str] * n_exp,
            "naxis1": np.full(n_exp, nx, dtype=np.int32),
            "naxis2": np.full(n_exp, ny, dtype=np.int32),
            "pixel_scale": np.full(n_exp, scale, dtype=np.float32),
            "trim_offset_x": np.full(n_exp, -float(OVERSCAN_X), dtype=np.float32),
            "trim_offset_y": np.zeros(n_exp, dtype=np.float32),
            "zeropoint": np.full(n_exp, zp, dtype=np.float32),
            "exptime": np.full(n_exp, 150.0, dtype=np.float32),
            "sky_bg": np.full(n_exp, 300.0, dtype=np.float32),
            "noise_var": np.full(n_exp, noise_var, dtype=np.float32),
            "gain": np.full(n_exp, gain, dtype=np.float32),
            "blank_sky_var_ratio": np.ones(n_exp, dtype=np.float32),
            "saturation_adu": np.full(n_exp, saturation_adu, dtype=np.float32),
            "airmass": np.full(n_exp, 1.05, dtype=np.float32),
            "mjd": np.full(n_exp, 59000.0, dtype=np.float64),
            "mask_flags": np.zeros(n_exp, dtype=np.int32),
            "image_path": [""] * n_exp,
            "weight_path": [""] * n_exp,
            "mask_path": [""] * n_exp,
        },
        metadata=ExposureMetadata(
            spin2=Spin2Convention.IAU,
            seed_manifest=seeds,
            survey="unions_test",
        ),
    )

    models = {(eid, 0): psf_model for eid in exp_ids}
    psf_field = PsfExField(exposures=exposures, models=models)
    instrument = InstrumentConfig(
        name="cfis_megacam_test",
        pixel_scale=scale,
        bands=(BAND_R,),
        detection_bands=(BAND_R,),
        edge_buffer_px=0,
        saturation_adu=saturation_adu,
        gain_default=gain,
    )
    cond = UnionsTileConditions(
        tile_id="999.999",
        instrument=instrument,
        exposures=exposures,
        psf_true=psf_field,
        psf_model=psf_field,
        tile_header=hdr_str,
        tile_naxis1=nx,
        tile_naxis2=ny,
        tile_center=(float(ra0), float(dec0)),
        exposure_ids=tuple(exp_ids),
    )
    return cond, wcs


def _make_truth(
    ra: np.ndarray,
    dec: np.ndarray,
    flux_nmgy: np.ndarray,
    *,
    object_type: np.ndarray | None = None,
    morph_type: np.ndarray | None = None,
    hlr: np.ndarray | None = None,
    sersic_n: np.ndarray | None = None,
    bulge_frac: np.ndarray | None = None,
    bulge_hlr: np.ndarray | None = None,
    e1_int: np.ndarray | None = None,
    e2_int: np.ndarray | None = None,
    gamma1: np.ndarray | None = None,
    gamma2: np.ndarray | None = None,
    kappa: np.ndarray | None = None,
) -> TruthCatalog:
    n = len(ra)
    meta = CatalogMetadata(
        spin2=Spin2Convention.IAU,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=Reddening.EXTINCTED,
        bands=(BAND_R,),
        seed_manifest={"population": 42, "shot_noise": 1001},
    )
    return TruthCatalog.from_arrays(
        {
            "object_id": np.arange(1, n + 1, dtype=np.int64),
            "object_type": (
                np.full(n, ObjectType.GALAXY, dtype=np.uint8)
                if object_type is None
                else np.asarray(object_type, dtype=np.uint8)
            ),
            "ra": np.asarray(ra, dtype=np.float64),
            "dec": np.asarray(dec, dtype=np.float64),
            "z_true": np.full(n, 0.5, dtype=np.float32),
            "e1_int": np.zeros(n, dtype=np.float32) if e1_int is None else np.asarray(e1_int, dtype=np.float32),
            "e2_int": np.zeros(n, dtype=np.float32) if e2_int is None else np.asarray(e2_int, dtype=np.float32),
            "gamma1": np.zeros(n, dtype=np.float32) if gamma1 is None else np.asarray(gamma1, dtype=np.float32),
            "gamma2": np.zeros(n, dtype=np.float32) if gamma2 is None else np.asarray(gamma2, dtype=np.float32),
            "kappa": np.zeros(n, dtype=np.float32) if kappa is None else np.asarray(kappa, dtype=np.float32),
            "weight": np.ones(n, dtype=np.float32),
            "sed_id": np.full(n, -1, dtype=np.int32),
            "morph_type": (
                np.full(n, MorphType.SERSIC, dtype=np.uint8)
                if morph_type is None
                else np.asarray(morph_type, dtype=np.uint8)
            ),
            "hlr": np.full(n, 0.45, dtype=np.float32) if hlr is None else np.asarray(hlr, dtype=np.float32),
            "sersic_n": np.ones(n, dtype=np.float32) if sersic_n is None else np.asarray(sersic_n, dtype=np.float32),
            "bulge_frac": np.zeros(n, dtype=np.float32) if bulge_frac is None else np.asarray(bulge_frac, dtype=np.float32),
            "bulge_hlr": np.full(n, np.nan, dtype=np.float32) if bulge_hlr is None else np.asarray(bulge_hlr, dtype=np.float32),
            "tomo_bin": np.zeros(n, dtype=np.int16),
            "inj_tier": np.zeros(n, dtype=np.uint8),
            "inj_weight": np.ones(n, dtype=np.float32),
            "pair_id": np.full(n, -1, dtype=np.int64),
            "rot_angle": np.zeros(n, dtype=np.float32),
            f"flux_{BAND_R}": np.asarray(flux_nmgy, dtype=np.float32),
        },
        metadata=meta,
    )


def test_protocols() -> None:
    cond, _ = _make_synthetic_conditions()
    assert isinstance(cond, SurveyConditions)
    assert isinstance(cond.psf_true, PsfField)
    assert cond.psf_true.includes_pixel is True
    assert cond.psf_true.stamp_origin is StampOrigin.TRUE_CENTER
    assert cond.psf_true.interpolant == "lanczos3"


def test_rung2_gate1_injection_off_and_dark_mode_bit_identical() -> None:
    """Rung 2 Gate 1: zero injections and dark mode reproduce real exposures bit-identically."""
    cond, wcs = _make_synthetic_conditions(nx=128, ny=128)
    rng = np.random.default_rng(7)
    # Include a real saturated pixel (>32600) to confirm untouched pixels are never modified.
    real_sci = rng.integers(280, 420, size=(128, 128), dtype=np.int16)
    real_sci[10, 10] = 32760
    real_wht = np.ones((128, 128), dtype=np.int16)
    real_wht[0:4, :] = 0
    real_flg = np.zeros((128, 128), dtype=np.uint8)
    real_flg[0:4, :] = 1
    bg_imgs = {(9000001, 0): (real_sci, real_wht, real_flg)}

    # Zero-row truth catalog -> bit-identical science, weight, flag, and dtypes.
    empty_truth = _make_truth(np.empty(0), np.empty(0), np.empty(0))
    imset = inject(empty_truth, cond, bg="real", background_images=bg_imgs)
    ccd = imset.get_ccd(9000001, 0, BAND_R)
    assert ccd.science.dtype == real_sci.dtype
    assert ccd.weight.dtype == real_wht.dtype
    np.testing.assert_array_equal(ccd.science, real_sci)
    np.testing.assert_array_equal(ccd.weight, real_wht)
    np.testing.assert_array_equal(ccd.flag, real_flg)
    assert np.all(ccd.injection_mask == 0)

    # Zero-flux dark mode -> bit-identical real image, ZERO_FLUX recorded for all rows.
    ra, dec = wcs.all_pix2world([40.0, 80.0], [50.0, 90.0], 1)
    dark_truth = _make_truth(ra, dec, np.array([10.0, 20.0]))
    dark_set = inject(dark_truth, cond, bg="real", dark=True, background_images=bg_imgs)
    dark_ccd = dark_set.get_ccd(9000001, 0, BAND_R)
    np.testing.assert_array_equal(dark_ccd.science, real_sci)
    np.testing.assert_array_equal(dark_ccd.weight, real_wht)
    assert np.all(~dark_set.injected)
    assert np.all((dark_set.injection_flags & int(InjectionFlag.ZERO_FLUX)) != 0)


def test_strict_noise_order_and_saturation() -> None:
    """Verify the noise of `pixel_noise`, untouched real sky, variance update, and 32600 ADU clip."""
    cond, wcs = _make_synthetic_conditions(
        nx=256, ny=128, noise_var=100.0, gain=GAIN, saturation_adu=32600.0
    )
    real_sci = np.full((128, 256), 300.0, dtype=np.float32)
    real_wht = np.ones((128, 256), dtype=np.float32)
    bg_imgs = {(9000001, 0): (real_sci, real_wht, None)}

    # Two bright galaxies and one saturating star.
    ra, dec = wcs.all_pix2world([64.0, 192.0, 128.0], [64.0, 64.0, 96.0], 1)
    truth = _make_truth(
        ra,
        dec,
        np.array([2.0, 2.0, 500.0]),  # 500 nmgy at ZP=31.5 => ~2e6 ADU, saturates 32600
        object_type=np.array([ObjectType.GALAXY, ObjectType.GALAXY, ObjectType.STAR]),
        morph_type=np.array([MorphType.SERSIC, MorphType.SERSIC, MorphType.POINT]),
        hlr=np.array([0.8, 0.8, np.nan]),
    )
    # Default keeps the survey variance/weight plane untouched.
    imset_default = inject(truth, cond, bg="real", background_images=bg_imgs)
    ccd_default = imset_default.get_ccd(9000001, 0, BAND_R)
    assert float(ccd_default.variance[63, 63]) == 100.0

    imset = inject(truth, cond, bg="real", background_images=bg_imgs, update_variance_plane=True)
    ccd = imset.get_ccd(9000001, 0, BAND_R)

    # Untouched sky corner has exact real_sci=300.0 and untouched variance=100.0.
    assert np.all(ccd.science[:10, :10] == 300.0)
    assert np.all(ccd.variance[:10, :10] == 100.0)
    assert np.all(ccd.injection_mask[:10, :10] == 0)

    # The variance is that of the noise `images.delivered` draws, and so is the scatter around the light.
    light = inject(truth, cond, bg="synthetic", add_noise=False, clip_saturation=False).get_ccd(9000001, 0, BAND_R).science
    good = np.isfinite(ccd.variance)
    np.testing.assert_allclose(ccd.variance[good], pixel_noise(light, 10.0)[good] ** 2, rtol=1e-5)
    noisy = inject(truth, cond, bg="synthetic", clip_saturation=False).get_ccd(9000001, 0, BAND_R).science
    assert np.isclose(np.std((noisy - light) / pixel_noise(light, 10.0)), 1.0, atol=0.02)

    # Weight plane strictly decreases where flux was injected.
    assert float(ccd.weight[63, 63]) < float(ccd.weight[5, 5])

    # Saturating star clipped at 32600, SATURATED mask & flag set, weight=0, variance=inf.
    assert float(ccd.science.max()) == pytest.approx(32600.0)
    sat_mask = (ccd.injection_mask & int(InjectionMask.SATURATED)) != 0
    assert np.any(sat_mask)
    assert np.all(ccd.weight[sat_mask] == 0.0)
    assert np.all(np.isinf(ccd.variance[sat_mask]))
    assert bool(imset.injection_flags[2] & int(InjectionFlag.SATURATED))
    assert not bool(imset.injection_flags[0] & int(InjectionFlag.SATURATED))
    # Core mask bits are a non-empty subset of INJECTED mask bits.
    inj_bits = (ccd.injection_mask & int(InjectionMask.INJECTED)) != 0
    core_bits = (ccd.injection_mask & int(InjectionMask.INJECTED_CORE)) != 0
    assert np.any(core_bits)
    assert np.all(inj_bits[core_bits])


def test_noise_cancellation_modes_and_paired_arms() -> None:
    """Verify synthetic common/invert/none noise modes, and that an arm drawn beside others is the arm drawn alone."""
    cond, wcs = _make_synthetic_conditions(nx=128, ny=128, noise_var=64.0)
    ra, dec = wcs.all_pix2world([40.0, 90.0], [64.0, 64.0], 1)
    truth_0 = _make_truth(
        ra,
        dec,
        np.array([5.0, 8.0]),
        object_type=np.array([ObjectType.GALAXY, ObjectType.STAR]),
        morph_type=np.array([MorphType.SERSIC, MorphType.POINT]),
        hlr=np.array([0.45, np.nan]),
    )

    # bg="real" forbids noise_cancellation="invert".
    with pytest.raises(ValueError, match="INVERT"):
        inject(truth_0, cond, bg="real", noise_cancellation="invert")

    # Synthetic common vs invert: exact +/- noise cancellation around noiseless signal.
    im_clean = inject(truth_0, cond, bg="synthetic", add_noise=False)
    im_common = inject(truth_0, cond, bg="synthetic", noise_cancellation="common")
    im_invert = inject(truth_0, cond, bg="synthetic", noise_cancellation="invert")
    im_none = inject(truth_0, cond, bg="synthetic", noise_cancellation="none", arm_name="arm_x")

    s_clean = im_clean.get_ccd(9000001, 0, BAND_R).science
    s_pos = im_common.get_ccd(9000001, 0, BAND_R).science
    s_neg = im_invert.get_ccd(9000001, 0, BAND_R).science
    s_none = im_none.get_ccd(9000001, 0, BAND_R).science
    np.testing.assert_allclose(0.5 * (s_pos + s_neg), s_clean, atol=1e-4)
    assert not np.allclose(s_pos, s_none)

    arms = {
        "noshear": truth_0,
        "1p": truth_0.with_added_shear(+0.025, 0.0),
        "1m": truth_0.with_added_shear(-0.025, 0.0),
    }
    bundled = inject_arms(arms, cond, bg="synthetic", noise_cancellation="common")
    standalone_1p = inject(arms["1p"], cond, bg="synthetic", noise_cancellation="common")
    np.testing.assert_array_equal(
        bundled["1p"].get_ccd(9000001, 0, BAND_R).science,
        standalone_1p.get_ccd(9000001, 0, BAND_R).science,
    )

    # CRN source shot noise cancels across sheared arms (noise_var=0 isolates source shot noise).
    cond_shot, wcs_shot = _make_synthetic_conditions(nx=128, ny=128, noise_var=0.0)
    ra_s, dec_s = wcs_shot.all_pix2world([64.0], [64.0], 1)
    t_s = _make_truth(ra_s, dec_s, np.array([50.0]), hlr=np.array([0.45]))
    arms_s = {"1p": t_s.with_added_shear(+0.03, 0.0), "1m": t_s.with_added_shear(-0.03, 0.0)}
    clean_s = inject_arms(arms_s, cond_shot, bg="synthetic", add_noise=False)
    crn_s = inject_arms(arms_s, cond_shot, bg="synthetic", add_noise=True, noise_cancellation="common")
    indep_s = inject_arms(arms_s, cond_shot, bg="synthetic", add_noise=True, noise_cancellation="none")
    diff_clean = clean_s["1p"].get_ccd(9000001, 0, BAND_R).science - clean_s["1m"].get_ccd(9000001, 0, BAND_R).science
    diff_crn = crn_s["1p"].get_ccd(9000001, 0, BAND_R).science - crn_s["1m"].get_ccd(9000001, 0, BAND_R).science
    diff_indep = indep_s["1p"].get_ccd(9000001, 0, BAND_R).science - indep_s["1m"].get_ccd(9000001, 0, BAND_R).science
    err_crn = float(np.std(diff_crn - diff_clean))
    err_indep = float(np.std(diff_indep - diff_clean))
    assert err_crn < 0.05 * err_indep


def test_non_crashing_skip_bookkeeping_zero_silent_skips() -> None:
    """Verify OUT_OF_BOUNDS, FFT_SIZE_ERROR, WCS_FOLD_ERROR, and MASKED flags without crashing."""
    cond, wcs = _make_synthetic_conditions(nx=128, ny=128, noise_var=10.0)
    real_sci = np.zeros((128, 128), dtype=np.float32)
    real_wht = np.ones((128, 128), dtype=np.float32)
    real_wht[60:68, 60:68] = 0.0  # masked patch around (64, 64)
    bg_imgs = {(9000001, 0): (real_sci, real_wht, None)}

    ra_in, dec_in = wcs.all_pix2world([64.0, 30.0], [64.0, 30.0], 1)
    # 0: masked good galaxy, 1: normal galaxy, 2: off-chip, 3: NaN sky coord (WCS_FOLD_ERROR)
    ra = np.array([ra_in[0], ra_in[1], ra_in[0] + 5.0, np.nan], dtype=np.float64)
    dec = np.array([dec_in[0], dec_in[1], dec_in[0] + 5.0, np.nan], dtype=np.float64)
    truth = _make_truth(ra, dec, np.array([5.0, 5.0, 5.0, 5.0]))

    imset = inject(truth, cond, bg="real", background_images=bg_imgs)
    assert imset.injected.tolist() == [True, True, False, False]
    assert bool(imset.injection_flags[0] & int(InjectionFlag.MASKED))
    assert int(imset.injection_flags[1]) == 0
    assert bool(imset.injection_flags[2] & int(InjectionFlag.OUT_OF_BOUNDS))
    assert bool(imset.injection_flags[3] & int(InjectionFlag.WCS_FOLD_ERROR))

    # Force FFT_SIZE_ERROR on a high-n Sersic galaxy with tiny maximum_fft_size=32.
    tiny_gs = default_gsparams(folding_threshold=1e-4, maximum_fft_size=32)
    fft_truth = _make_truth(
        np.array([ra_in[1]]),
        np.array([dec_in[1]]),
        np.array([10.0]),
        hlr=np.array([2.5]),
        sersic_n=np.array([4.0]),
    )
    fft_set = inject(fft_truth, cond, bg="synthetic", gsparams=tiny_gs, add_noise=False)
    assert fft_set.injected.tolist() == [False]
    assert bool(fft_set.injection_flags[0] & int(InjectionFlag.FFT_SIZE_ERROR))


def _lensed_scene():
    """Isolated galaxies, half of them small and faint, one large, one cut by the edge, a star, and a quasar, on two chips that are
    not square and whose PSF varies. Three arms: as cataloged, sheared, and turned by 90 degrees."""
    base, _ = _make_synthetic_psfex_model()
    wide, _ = _make_synthetic_psfex_model(fwhm_arcsec=0.9, g1=-0.05, g2=0.04)
    slope = 0.2 * (wide.basis - base.basis)
    # Size and ellipticity change along x, along y, and with x y.
    model = dataclasses.replace(
        base, basis=np.concatenate([base.basis, slope, 0 * slope, 0.5 * slope, -0.5 * slope, 0 * slope]),
        poldeg1=2, polzero1=256.0, polscal1=256.0, polzero2=256.0, polscal2=256.0,
    )
    cond, wcs = _make_synthetic_conditions(nx=640, ny=384, n_exp=2, psf_model=model)
    rng = np.random.default_rng(4)
    gx, gy = np.meshgrid(np.arange(64, 640, 128.0), np.arange(64, 384, 128.0))
    x, y = (g.ravel() + rng.uniform(-8, 8, 15) for g in (gx, gy))
    x[10] = 1.7
    faint = np.arange(15) % 2 == 1
    n, star, quasar = 15, np.arange(15) == 12, np.arange(15) == 13
    point = star | quasar
    ra, dec = wcs.all_pix2world(x, y, 1)
    hlr = np.where(star, 0.0, np.where(faint, rng.uniform(0.1, 0.4, n), rng.uniform(0.3, 0.8, n)))
    hlr[7] = 1.5
    flux = np.where(faint, rng.uniform(0.5, 3, n), rng.uniform(5, 200, n))
    flux[7] = 20.0
    noshear = _make_truth(
        ra,
        dec,
        flux,
        object_type=np.where(star, ObjectType.STAR, np.where(quasar, ObjectType.QUASAR, ObjectType.GALAXY)),
        morph_type=np.where(point, MorphType.POINT, MorphType.SERSIC),
        hlr=hlr,
        sersic_n=rng.uniform(0.6, 2.5, n),
        e1_int=np.where(star, 0.0, rng.uniform(-0.3, 0.3, n)),
        e2_int=np.where(star, 0.0, rng.uniform(-0.3, 0.3, n)),
        kappa=np.where(star, 0.0, 0.03),
    )
    turned = noshear.to_dict(band=BAND_R)
    turned = TruthCatalog.from_dict(turned | {"e_int": -turned["e_int"]}, band=BAND_R, metadata=noshear.metadata)
    return cond, {"noshear": noshear, "2p": noshear.with_added_shear(0.01, 0.03), "turned": turned}, (x, y, point)


def test_psfex_polynomial_counts_pixels_from_one() -> None:
    """`PsfExModel.evaluate` at 0-based pixels and `PsfExField.eval_at_pixels` at 1-based ones are PSFEx's polynomial at 1-based pixels."""
    cond, _, (x, y, _) = _lensed_scene()
    model = cond.psf_true.get_model(9000001, 0)
    want = np.tensordot(psfex_terms(model.frame, x, y, 6), model.basis, 1)
    want /= want.sum((1, 2), keepdims=True)
    np.testing.assert_allclose(model.evaluate(x - 1, y - 1), want, atol=1e-14)
    np.testing.assert_allclose(cond.psf_true.eval_at_pixels(x, y, exp_id=9000001, ccd_id=0), want, atol=1e-14)


def test_batched_renderer_draws_what_galsim_draws() -> None:
    """Shear, magnification, varying PSFs, point sources and chip edges agree between the renderers, and stars agree between arms."""
    cond, arms, (x, y, point) = _lensed_scene()
    gs, batched = (inject_arms(arms, cond, bg="synthetic", add_noise=False, renderer=r) for r in ("galsim", "batched"))
    for arm in arms:
        assert batched[arm].stats == gs[arm].stats
        np.testing.assert_array_equal(batched[arm].n_exposures_hit, gs[arm].n_exposures_hit)
        np.testing.assert_array_equal(batched[arm].injection_flags, gs[arm].injection_flags)
        a, b = (s[arm].get_ccd(9000001, 0, BAND_R).science for s in (gs, batched))
        for i in range(len(x)):
            row, col = round(y[i]) - 1, round(x[i]) - 1
            cut = np.s_[row - 24 : row + 25, max(col - 24, 0) : col + 25]
            assert np.abs(b[cut] - a[cut]).max() < 2e-4 * a[cut].max(), (arm, i)
            if i == 7:  # the large one, out to where the next stamp size would cut it
                wide = np.s_[row - 55 : row + 56, col - 55 : col + 56]
                assert np.abs(b[wide] - a[wide]).max() < 2e-4 * a[cut].max(), arm
            if col > 24:
                ma, mb = (galsim.hsm.FindAdaptiveMom(galsim.Image(im[cut].astype(float))) for im in (a, b))
                assert abs(mb.observed_shape.g1 - ma.observed_shape.g1) < 4e-5 and abs(mb.observed_shape.g2 - ma.observed_shape.g2) < 4e-5
                assert abs(mb.moments_sigma / ma.moments_sigma - 1) < 1e-4
    row, col = round(y[12]) - 1, round(x[12]) - 1
    star = np.s_[row - 24 : row + 25, col - 24 : col + 25]
    plus, zero = (batched[arm].get_ccd(9000001, 0, BAND_R).science[star] for arm in ("2p", "noshear"))
    np.testing.assert_allclose(plus, zero, atol=1e-3 * zero.max())

    with pytest.raises(ValueError, match="renderer='galsim'"):
        inject(arms["noshear"], cond, bg="synthetic", trunc_hlr=4.0, renderer="batched")


@pytest.mark.parametrize("renderer", ["galsim", "batched"])
def test_ccds_drawn_in_parallel_are_identical(renderer: str) -> None:
    """Drawing one CCD per process gives the same pixels, flags and counts as one process."""
    cond, wcs = _make_synthetic_conditions(nx=128, ny=128, n_exp=3)
    ra_in, dec_in = wcs.all_pix2world([64.0, 30.0], [64.0, 30.0], 1)
    # A bright galaxy that saturates, a faint one, one off every chip, and one without a position.
    truth = _make_truth(
        np.array([*ra_in, ra_in[0] + 5.0, np.nan]), np.array([*dec_in, dec_in[0] + 5.0, np.nan]), np.array([1e4, 5.0, 5.0, 5.0])
    )
    one, three = (inject(truth, cond, bg="synthetic", nproc=n, renderer=renderer) for n in (1, 3))
    assert one.stats["n_saturated_objects"] > 0 and one.stats["n_out_of_bounds"] == 1
    assert list(three.exposures) == list(one.exposures) and three.stats == one.stats
    np.testing.assert_array_equal(three.injection_flags, one.injection_flags)
    np.testing.assert_array_equal(three.n_exposures_hit, one.n_exposures_hit)
    for key, exp in one.exposures.items():
        # JAX rounds differently on one thread than on several, by 1e-6 of the peak. Shot noise goes as the
        # square root of the light, so in an empty pixel the rounding moves it by up to the root of that.
        np.testing.assert_allclose(three.exposures[key].science, exp.science, rtol=0, atol=0 if renderer == "galsim" else np.sqrt(1e-6 * exp.science.max()))
        np.testing.assert_array_equal(three.exposures[key].weight, exp.weight)


def test_rung2_gate2_noiseless_blank_centroid_flux_and_shear() -> None:
    """Rung 2 Gate 2: noiseless blank canvas recovers centroid <0.02 px, flux <1%, PSF shear <1e-4."""
    scale = 0.187
    psf_model, analytic_psf = _make_synthetic_psfex_model(
        fwhm_arcsec=0.70, scale_arcsec=scale, g1=0.025, g2=-0.015, stamp_size=51
    )
    # PSFEx fits samples whose interpolation is the star, so they are the star divided by the kernel's transform.
    seen = psf_model.basis[0]
    k = _lanczos_transform(2 * np.pi * np.fft.fftfreq(102))
    psf_model = dataclasses.replace(psf_model, basis=np.fft.ifft2(np.fft.fft2(seen, (102, 102)) / (k[:, None] * k)).real[None, :51, :51])
    np.testing.assert_allclose(galaxy_psf(psf_model.basis[0]), seen, atol=1e-5 * seen.max())
    cond, wcs = _make_synthetic_conditions(
        nx=512, ny=512, noise_var=0.0, saturation_adu=float("inf"), psf_model=psf_model
    )

    # 9 bright isolated galaxies (r ~ 19.5..20.8 < 21) on a 3x3 well-spaced grid.
    xs = np.array([110.3, 256.7, 402.2, 110.8, 256.1, 402.6, 110.4, 256.5, 402.9])
    ys = np.array([110.6, 110.2, 110.9, 256.4, 256.8, 256.1, 402.7, 402.3, 402.5])
    ra, dec = wcs.all_pix2world(xs, ys, 1)
    mags = np.linspace(19.5, 20.8, 9)
    flux_nmgy = (10.0 ** ((22.5 - mags) / 2.5)).astype(np.float32)
    sersic_n = np.array([1.0, 1.5, 2.0, 2.5, 1.0, 3.0, 0.8, 1.2, 2.2], dtype=np.float32)
    hlr = np.array([0.35, 0.45, 0.50, 0.40, 0.55, 0.38, 0.48, 0.42, 0.52], dtype=np.float32)
    e1 = np.array([0.10, -0.12, 0.05, -0.08, 0.15, -0.04, 0.07, -0.10, 0.03], dtype=np.float32)
    e2 = np.array([-0.06, 0.09, -0.11, 0.04, -0.07, 0.12, -0.05, 0.08, -0.09], dtype=np.float32)

    truth = _make_truth(ra, dec, flux_nmgy, hlr=hlr, sersic_n=sersic_n, e1_int=e1, e2_int=e2)
    imset = inject(truth, cond, bg="synthetic", add_noise=False)
    img = imset.get_ccd(9000001, 0, BAND_R).science.astype(np.float64)

    flux_scale = 10.0 ** (0.4 * (31.5 - 22.5))
    dx_err, dy_err, flux_rel_err = [], [], []
    half = 48
    for i in range(len(xs)):
        cx = int(round(xs[i])) - 1
        cy = int(round(ys[i])) - 1
        cut = img[cy - half : cy + half + 1, cx - half : cx + half + 1]
        res = galsim.hsm.FindAdaptiveMom(galsim.ImageD(cut, scale=scale))
        # Cutout pixel (1,1) corresponds to image pixel (cx - half + 1, cy - half + 1).
        x_meas = res.moments_centroid.x + (cx - half)
        y_meas = res.moments_centroid.y + (cy - half)
        dx_err.append(x_meas - xs[i])
        dy_err.append(y_meas - ys[i])
        expected_flux = float(flux_nmgy[i]) * flux_scale
        flux_rel_err.append(abs(float(cut.sum()) - expected_flux) / expected_flux)

    centroid_rms = float(np.sqrt(np.mean(np.square(dx_err) + np.square(dy_err))))
    max_flux_rel = float(np.max(flux_rel_err))
    assert centroid_rms < 0.02, f"Centroid RMS {centroid_rms:.5f} px >= 0.02 px"
    assert max_flux_rel < 0.01, f"Max flux rel error {max_flux_rel:.5f} >= 1%"

    # PSF-convolved shear accuracy: compare PsfExField render vs exact analytic PSF.
    gs_params = default_gsparams()
    hdr = fits.Header.fromstring(cond.exposures["wcs_header"][0], sep="\n")
    gwcs = galsim.GSFitsWCS(header=hdr)
    lw = gwcs.local(galsim.PositionD(256.3, 256.7))

    ra_c, dec_c = wcs.all_pix2world([256.3], [256.7], 1)
    t_base = _make_truth(
        ra_c, dec_c, np.array([100.0]), hlr=np.array([0.45]), sersic_n=np.array([1.0])
    )
    arms = {
        "1p": t_base.with_added_shear(+0.02, 0.0),
        "1m": t_base.with_added_shear(-0.02, 0.0),
        "2p": t_base.with_added_shear(0.0, +0.02),
        "2m": t_base.with_added_shear(0.0, -0.02),
    }
    arm_imgs = inject_arms(arms, cond, bg="synthetic", add_noise=False)

    def _measure_hsm_g(cut_arr: np.ndarray, psf_arr: np.ndarray) -> tuple[float, float]:
        res = galsim.hsm.EstimateShear(
            galsim.ImageD(np.ascontiguousarray(cut_arr, dtype=np.float64), scale=scale),
            galsim.ImageD(np.ascontiguousarray(psf_arr, dtype=np.float64), scale=scale),
            shear_est="REGAUSS",
        )
        return float(res.corrected_e1), float(res.corrected_e2)

    psf_cut = seen
    g_inj = {}
    g_exact = {}
    for label, (dg1, dg2) in [("1p", (0.02, 0.0)), ("1m", (-0.02, 0.0)), ("2p", (0.0, 0.02)), ("2m", (0.0, -0.02))]:
        full = arm_imgs[label].get_ccd(9000001, 0, BAND_R).science.astype(np.float64)
        cut_inj = full[256 - 48 : 256 + 49, 256 - 48 : 256 + 49]
        gal_exact = galsim.Exponential(half_light_radius=0.45, flux=100.0 * flux_scale, gsparams=gs_params)
        gal_exact = gal_exact.lens(g1=dg1, g2=dg2, mu=1.0 / (1.0 - dg1 * dg1 - dg2 * dg2))
        conv_exact = galsim.Convolve([gal_exact, analytic_psf], gsparams=gs_params)
        im_exact = conv_exact.drawImage(
            nx=97,
            ny=97,
            wcs=lw,
            center=galsim.PositionD(256.3 - (256 - 48), 256.7 - (256 - 48)),
            method="auto",
            dtype=np.float64,
        ).array
        # Direct pixel-level & HSM shear comparison between PSFEx and exact analytic PSF.
        g_inj[label] = _measure_hsm_g(cut_inj, psf_cut)
        g_exact[label] = _measure_hsm_g(im_exact, psf_cut)

    # Compare multiplicative response ratio (PSFEx vs exact analytic PSF): bias must be < 1e-4.
    r1_inj = (g_inj["1p"][0] - g_inj["1m"][0]) / (2.0 * 0.04)
    r1_exact = (g_exact["1p"][0] - g_exact["1m"][0]) / (2.0 * 0.04)
    r2_inj = (g_inj["2p"][1] - g_inj["2m"][1]) / (2.0 * 0.04)
    r2_exact = (g_exact["2p"][1] - g_exact["2m"][1]) / (2.0 * 0.04)
    dm1 = abs(r1_inj / r1_exact - 1.0)
    dm2 = abs(r2_inj / r2_exact - 1.0)
    assert dm1 < 1e-4, f"PSFEx shear bias |dm1|={dm1:.2e} >= 1e-4"
    assert dm2 < 1e-4, f"PSFEx shear bias |dm2|={dm2:.2e} >= 1e-4"


@pytest.mark.skipif(not HAS_SWARP, reason="SWarp binary not available on PATH")
def test_swarp_agrees_with_the_numpy_stack(tmp_path: Path) -> None:
    """On exposures that share the tile's pixels Lanczos-3 changes nothing, and each exposure's sky level comes out."""
    cond, wcs = _make_synthetic_conditions(n_exp=2, saturation_adu=float("inf"))
    ra, dec = wcs.all_pix2world([128.4], [128.6], 1)
    truth = _make_truth(ra, dec, np.array([25.0]), hlr=np.array([0.45]), sersic_n=np.array([1.0]))
    imset = inject(truth, cond, bg="synthetic")
    stack = coadd(imset, cond, backend="python", workdir=tmp_path / "numpy")
    swarped = coadd(imset, cond, workdir=tmp_path / "swarp", exp_outdir=tmp_path / "exposures", nthreads=2)

    levels, images = (300.0, 170.0), sorted((tmp_path / "exposures").glob("*image*"))
    for path, level in zip(images, levels):
        with fits.open(path, mode="update") as f:
            f[1].data += np.float32(level)
    with_sky, weight = tmp_path / "sky.fits", tmp_path / "sky-weight.fits"
    run_swarp(images, sorted((tmp_path / "exposures").glob("*weight*")), with_sky, weight, swarped.read_header(), sky=levels)

    for science, wht in ((swarped.read_science(), swarped.read_weight()), (fits.getdata(with_sky), fits.getdata(weight))):
        np.testing.assert_allclose(science[4:-4, 4:-4], stack.read_science()[4:-4, 4:-4], atol=0.05)  # noise 7
        np.testing.assert_allclose(wht[4:-4, 4:-4], stack.read_weight()[4:-4, 4:-4], rtol=0.05)  # SWarp scales weights to the noise it measures


@pytest.mark.skipif(not HAS_NIBI_DATA, reason="Nibi g2-253-246 real data not available")
def test_real_nibi_tile_conditions_and_psfex_parity(tmp_path: Path) -> None:
    """Verify load_tile_conditions on real g2-253-246 tile 253.246 and PSFEx parity with ShapePipe."""
    cond = load_tile_conditions("253.246", root=IMAGE_SIMS_ROOT, compute_sky_stats=False)
    assert isinstance(cond, SurveyConditions)
    assert isinstance(cond.psf_true, PsfField)
    assert cond.tile_id == "253.246"
    assert cond.tile_naxis1 == 10000 and cond.tile_naxis2 == 10000
    assert len(cond.exposure_ids) == 8
    assert len(cond.exposures) == 58  # exact overlapping CCD count for tile 253.246

    # Production TAN+PV WCS preserved verbatim (never downgraded) & overscan trim tracked.
    hdr0 = fits.Header.fromstring(str(cond.exposures["wcs_header"][0]), sep="\n")
    assert "PV1_0" in hdr0 and "PV1_1" in hdr0 and "PV2_0" in hdr0
    assert np.all(cond.exposures["trim_offset_x"] == -32.0)
    assert np.all(cond.exposures["saturation_adu"] == 32600.0)
    assert np.all(cond.exposures["naxis1"] == 2048)
    assert np.all(cond.exposures["naxis2"] == 4612)

    # ExposureTable Parquet round-trip.
    pq_path = tmp_path / "exposures_253_246.parquet"
    cond.exposures.write_parquet(pq_path)
    reloaded = ExposureTable.read_parquet(pq_path)
    assert len(reloaded) == len(cond.exposures)

    # Real PSFEx model loads with POLZERO1 shifted by -32 and matches ShapePipe interpsfex.
    eid = int(cond.exposures["exp_id"][0])
    cid = int(cond.exposures["ccd_id"][0])
    model = cond.psf_true.get_model(eid, cid)
    assert np.isclose(model.polzero1, model.raw_polzero1 - 32.0, atol=1e-6)
    stamp = cond.psf_true.eval_at_pixels([1024.5], [2306.5], exp_id=eid, ccd_id=cid)[0]
    assert stamp.shape == (51, 51)
    assert np.isclose(stamp.sum(), 1.0, atol=1e-6)

    # Compare directly against ShapePipe's PSFExInterpolator when available.
    try:
        import tarfile
        from types import SimpleNamespace
        from shapepipe.modules.psfex_interp_package.psfex_interp import PSFExInterpolator

        tar_path = IMAGE_SIMS_ROOT / "exp_psf" / f"{eid}.tar"
        psf_tmp = tmp_path / f"star_split_ratio_80-{eid}-{cid}.psf"
        with tarfile.open(tar_path) as tf:
            hdul = fits.HDUList.fromstring(tf.extractfile(psf_tmp.name).read())
            hdul[1].header["POLZERO1"] -= 32.0
            hdul.writeto(psf_tmp, overwrite=True)
        gate = SimpleNamespace(_star_thresh=0, _chi2_thresh=np.inf, _w_log=None)
        ref_stamp = PSFExInterpolator.interpsfex(gate, str(psf_tmp), np.array([[1024.5, 2306.5]]))[0]
        ref_stamp = ref_stamp / ref_stamp.sum()
        np.testing.assert_allclose(stamp, ref_stamp, rtol=1e-6, atol=1e-7)
    except ImportError:
        pass


@pytest.mark.skipif(
    not (HAS_NIBI_DATA and HAS_SWARP),
    reason="Requires real Nibi g2-253-246 data and SWarp",
)
def test_real_nibi_gate1_injection_off_real_ccd() -> None:
    """Rung 2 Gate 1 on real g2-253-246 exposure: 0 injections reproduce trimmed CCD bit-identically."""
    cond = load_tile_conditions("253.246", root=IMAGE_SIMS_ROOT, compute_sky_stats=False)
    # Slice to first overlapping CCD for a fast real-FITS bit-identity check.
    sub_exp = ExposureTable(table=cond.exposures.table.slice(0, 1), metadata=cond.exposures.metadata)
    sub_cond = UnionsTileConditions(
        tile_id=cond.tile_id,
        instrument=cond.instrument,
        exposures=sub_exp,
        psf_true=cond.psf_true,
        psf_model=cond.psf_model,
        tile_header=cond.tile_header,
        tile_naxis1=cond.tile_naxis1,
        tile_naxis2=cond.tile_naxis2,
        tile_center=cond.tile_center,
        exposure_ids=(int(sub_exp["exp_id"][0]),),
    )
    empty = _make_truth(np.empty(0), np.empty(0), np.empty(0))
    imset = inject(empty, sub_cond, bg="real")
    eid = int(sub_exp["exp_id"][0])
    cid = int(sub_exp["ccd_id"][0])
    ccd = imset.get_ccd(eid, cid, BAND_R)

    raw_sci = fits.getdata(str(sub_exp["image_path"][0]), cid + 1)[:4612, 32:2080]
    raw_wht = fits.getdata(str(sub_exp["weight_path"][0]), cid + 1)[:4612, 32:2080]
    raw_flg = fits.getdata(str(sub_exp["mask_path"][0]), cid + 1)[:4612, 32:2080]
    np.testing.assert_array_equal(ccd.science, raw_sci)
    np.testing.assert_array_equal(ccd.weight, raw_wht)
    np.testing.assert_array_equal(ccd.flag, raw_flg)
    assert ccd.science.dtype == raw_sci.dtype

    # Far-away sky object (+10 deg) on a real TAN+PV WCS must be OUT_OF_BOUNDS, never WCS_FOLD_ERROR.
    oob = _make_truth(np.array([160.834]), np.array([43.0]), np.array([10.0]))
    oob_set = inject(oob, sub_cond, bg="real")
    assert oob_set.injected.tolist() == [False]
    assert int(oob_set.injection_flags[0]) == int(InjectionFlag.OUT_OF_BOUNDS)


def test_synthetic_real_masks_and_physics_switches() -> None:
    """Verify use_real_masks, shot-noise/variance/saturation/lensing-mu toggles, and multi-chunk streaming."""
    from narcissus.images.coaddition import _write_exposure_mefs
    from narcissus.images.injection import PSF_EVAL_CHUNK

    cond, wcs = _make_synthetic_conditions(
        nx=128, ny=128, noise_var=100.0, gain=2.0, saturation_adu=500.0
    )
    real_wht = np.full((128, 128), 0.75, dtype=np.float32)
    real_wht[10:20, 10:20] = 0.0
    real_flg = np.zeros((128, 128), dtype=np.int16)
    real_flg[10:20, 10:20] = 4
    bg_imgs = {(9000001, 0): (np.zeros((128, 128), dtype=np.float32), real_wht, real_flg)}

    # Bright sheared galaxy (triggers saturation at 500 ADU when clip_saturation=True)
    ra, dec = wcs.all_pix2world([64.0], [64.0], 1)
    truth = _make_truth(ra, dec, np.array([20.0]), hlr=np.array([0.4]))
    truth_sheared = truth.with_added_shear(0.05, 0.0, shear_positions=False)

    # 1. Matched-physics toggles: no shot noise, static real weight/flag, no saturation clip, pure shear (mu=1)
    im_matched = inject(
        truth_sheared,
        cond,
        bg="synthetic",
        add_noise=False,
        background_images=bg_imgs,
        use_real_masks=True,
        include_shot_noise=False,
        update_variance_plane=False,
        clip_saturation=False,
        apply_lensing_mu=False,
    )
    ccd_m = im_matched.get_ccd(9000001, 0, BAND_R)
    assert ccd_m.science.max() > 500.0
    assert ccd_m.n_saturated_pixels == 0
    np.testing.assert_array_equal(ccd_m.weight, real_wht)
    np.testing.assert_array_equal(ccd_m.flag, real_flg)
    assert im_matched.noise_metadata.update_variance_plane is False

    # 2. Lensing mu=1/(1-g^2) vs pure shear (mu=1) scales total galaxy flux by 1/(1 - 0.05^2)
    im_mu = inject(
        truth_sheared,
        cond,
        bg="synthetic",
        add_noise=False,
        clip_saturation=False,
        apply_lensing_mu=True,
    )
    flux_ratio = float(im_mu.get_ccd(9000001, 0, BAND_R).science.sum()) / float(ccd_m.science.sum())
    assert flux_ratio == pytest.approx(1.0 / (1.0 - 0.05**2), rel=1e-4)

    # 3. With update_variance_plane=True + include_shot_noise=True + use_real_masks=True,
    #    real weight is preserved on sky, dilated down on bright pixels, and zero on real masked patch.
    im_nat = inject(
        truth_sheared,
        cond,
        bg="synthetic",
        add_noise=True,
        background_images=bg_imgs,
        use_real_masks=True,
        include_shot_noise=True,
        update_variance_plane=True,
        clip_saturation=True,
    )
    ccd_n = im_nat.get_ccd(9000001, 0, BAND_R)
    assert ccd_n.science.max() == pytest.approx(500.0)
    assert np.all(ccd_n.weight[10:20, 10:20] == 0.0)
    assert float(ccd_n.weight[5, 5]) == pytest.approx(0.75)

    # 4. Streaming across > PSF_EVAL_CHUNK objects renders all without error.
    n_many = PSF_EVAL_CHUNK + 20
    xs = np.linspace(20.0, 108.0, n_many)
    ys = np.full(n_many, 64.0)
    ra_m, dec_m = wcs.all_pix2world(xs, ys, 1)
    many_truth = _make_truth(ra_m, dec_m, np.full(n_many, 0.1), hlr=np.full(n_many, 0.3))
    im_many = inject(many_truth, cond, bg="synthetic", add_noise=False)
    assert int(im_many.injected.sum()) == n_many

    # 5. _write_exposure_mefs with shapepipe prefix + flag FITS
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        exps, scis, whts = _write_exposure_mefs(
            im_matched, cond, Path(td), band=BAND_R, prefix="simu", write_flags=True
        )
        assert exps == [9000001]
        assert scis[0].name == "simu_image-9000001.fits"
        assert whts[0].name == "simu_weight-9000001.fits"
        flg_path = Path(td) / "simu_flag-9000001.fits"
        assert flg_path.exists()
        np.testing.assert_array_equal(fits.getdata(flg_path, 1), real_flg)


def test_psfex_field_vary_false_and_build_exposure_table(tmp_path: Path) -> None:
    """PsfExField(vary=False) matches center_stamp everywhere; build_exposure_table reads MEFs."""
    import dataclasses

    from narcissus.survey.surveys.unions_conditions import (
        PsfExField,
        PsfExModel,
        build_exposure_table,
    )

    # Spatially varying PSFEx basis (linear gradient in x)
    ny, nx = 21, 21
    yy, xx = np.mgrid[:ny, :nx] - (ny // 2)
    b0 = np.exp(-0.5 * (xx**2 + yy**2) / 2.0**2)
    b0 /= b0.sum()
    b1 = 0.05 * xx * b0
    b2 = 0.05 * yy * b0
    model = PsfExModel(
        basis=np.stack([b0, b1, b2], axis=0),
        poldeg1=1,
        polzero1=63.5,
        polscal1=64.0,
        polzero2=63.5,
        polscal2=64.0,
        psf_samp=1.0,
    )
    cond, wcs = _make_synthetic_conditions(nx=128, ny=128)
    psf_var = PsfExField(exposures=cond.exposures, models={(9000001, 0): model}, vary=True)
    psf_const = PsfExField(exposures=cond.exposures, models={(9000001, 0): model}, vary=False)

    centre = psf_const.center_stamp(9000001, 0)
    st_const = psf_const.eval_at_pixels([10.0, 120.0], [15.0, 110.0], exp_id=9000001, ccd_id=0)
    st_var = psf_var.eval_at_pixels([10.0, 120.0], [15.0, 110.0], exp_id=9000001, ccd_id=0)
    np.testing.assert_allclose(st_const[0], centre, atol=1e-12)
    np.testing.assert_allclose(st_const[1], centre, atol=1e-12)
    assert not np.allclose(st_var[0], st_var[1])

    # Injection with vary=False matches vary=True when galaxy sits at CCD centre.
    ra_c, dec_c = wcs.all_pix2world([64.5], [64.5], 1)
    truth_c = _make_truth(ra_c, dec_c, np.array([2.0]), hlr=np.array([0.4]))
    cond_var = dataclasses.replace(cond, psf_true=psf_var, psf_model=psf_var)
    cond_const = dataclasses.replace(cond, psf_true=psf_const, psf_model=psf_const)
    im_v = inject(truth_c, cond_var, bg="synthetic", add_noise=False)
    im_c = inject(truth_c, cond_const, bg="synthetic", add_noise=False)
    np.testing.assert_allclose(
        im_v.get_ccd(9000001, 0, BAND_R).science,
        im_c.get_ccd(9000001, 0, BAND_R).science,
        atol=1e-5,
    )

    # build_exposure_table reads a single-CCD exposure MEF + weight + flag, and finds the white noise
    # under galaxies too faint to detect and beside masked pixels.
    exp_dir = tmp_path / "exposures"
    exp_dir.mkdir()
    hdr = wcs.to_header()
    hdr["PHOTZP"] = 30.0
    hdr["FSCALE"] = 1.0
    hdr["GAIN"] = 1.6
    rng = np.random.default_rng(123)
    faint = 120.0 * gaussian_filter(rng.poisson(0.01, size=(128, 128)).astype(float), 2.0)
    sci = (rng.normal(100.0, 5.0, size=(128, 128)) + faint).astype(np.float32)
    sci[:, 60:63] = 0.0
    wht = np.ones((128, 128), dtype=np.float32)
    flg = np.zeros((128, 128), dtype=np.int16)
    flg[:, 60:63] = 1
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(sci, header=hdr)]).writeto(
        exp_dir / "9000001p.fits.fz"
    )
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(wht, header=hdr)]).writeto(
        exp_dir / "9000001p.weight.fits.fz"
    )
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(flg, header=hdr)]).writeto(
        exp_dir / "9000001p.flag.fits.fz"
    )
    etbl = build_exposure_table([9000001], exposures_dir=exp_dir, compute_sky_stats=True)
    assert len(etbl) == 1
    assert int(etbl["exp_id"][0]) == 9000001
    assert int(etbl["ccd_id"][0]) == 0
    assert np.isclose(np.sqrt(float(etbl["noise_var"][0])), 5.0, rtol=0.03)
    assert float(etbl["gain"][0]) == np.float32(GAIN)


def test_psfex_field_borrows_a_usable_model():
    """A chip whose PSF model is far wider than its exposure's, in the middle or toward an edge, takes the nearest usable one."""
    from narcissus.contracts import ExposureMetadata, ExposureTable
    import pyarrow as pa

    def _make_hdr(ra0: float, dec0: float) -> str:
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crpix = [64.0, 64.0]
        w.wcs.crval = [ra0, dec0]
        w.wcs.cd = [[-0.1857 / 3600.0, 0.0], [0.0, 0.1857 / 3600.0]]
        return w.to_header().tostring(sep="\n")

    # Three CCDs: CCD 0 at (180.0, 30.0) has a broken model; CCD 1 at (180.1, 30.0) and CCD 2 at (180.4, 30.0) are usable
    tbl = pa.table(
        {
            "exp_id": pa.array([9000010, 9000010, 9000010], type=pa.int64()),
            "ccd_id": pa.array([0, 1, 2], type=pa.int32()),
            "band": pa.array([BAND_R, BAND_R, BAND_R], type=pa.string()),
            "ra_min": pa.array([179.9, 180.0, 180.3], type=pa.float64()),
            "ra_max": pa.array([180.1, 180.2, 180.5], type=pa.float64()),
            "dec_min": pa.array([29.9, 29.9, 29.9], type=pa.float64()),
            "dec_max": pa.array([30.1, 30.1, 30.1], type=pa.float64()),
            "wcs_header": [_make_hdr(180.0, 30.0), _make_hdr(180.1, 30.0), _make_hdr(180.4, 30.0)],
            "pixel_scale": pa.array([0.1857, 0.1857, 0.1857], type=pa.float32()),
            "trim_offset_x": pa.array([0.0, 0.0, 0.0], type=pa.float32()),
            "trim_offset_y": pa.array([0.0, 0.0, 0.0], type=pa.float32()),
            "naxis1": pa.array([128, 128, 128], type=pa.int32()),
            "naxis2": pa.array([128, 128, 128], type=pa.int32()),
            "zeropoint": pa.array([31.0, 31.0, 31.0], type=pa.float32()),
            "exptime": pa.array([300.0, 300.0, 300.0], type=pa.float32()),
            "sky_bg": pa.array([0.0, 0.0, 0.0], type=pa.float32()),
            "noise_var": pa.array([100.0, 100.0, 100.0], type=pa.float32()),
            "gain": pa.array([1.6, 1.6, 1.6], type=pa.float32()),
            "blank_sky_var_ratio": pa.array([1.0, 1.0, 1.0], type=pa.float32()),
            "saturation_adu": pa.array([32600.0, 32600.0, 32600.0], type=pa.float32()),
            "airmass": pa.array([1.1, 1.1, 1.1], type=pa.float32()),
            "mjd": pa.array([60000.0, 60000.0, 60000.0], type=pa.float64()),
            "mask_flags": pa.array([0, 0, 0], type=pa.int32()),
            "image_path": pa.array(["", "", ""], type=pa.string()),
            "weight_path": pa.array(["", "", ""], type=pa.string()),
            "mask_path": pa.array(["", "", ""], type=pa.string()),
        }
    )
    exposures = ExposureTable(table=tbl, metadata=ExposureMetadata(seed_manifest={}))

    m_near, m_far, wide = (_make_synthetic_psfex_model(fwhm_arcsec=w)[0] for w in (0.70, 0.75, 2.0))
    # the same middle as `m_near`, but a term along x that takes the center's light away toward one edge
    ramp = dataclasses.replace(m_near, basis=np.stack([m_near.basis[0], 0.8 * (wide.basis[0] - m_near.basis[0]), 0 * wide.basis[0]]), poldeg1=1, polzero1=1024.0, polscal1=1024.0, polzero2=2306.0, polscal2=2306.0)
    for broken in (wide, ramp):
        models = {0: broken, 1: m_near, 2: m_far}
        assert usable_chips(models) == [1, 2]
        by_key = {(9000010, c): m for c, m in models.items()}
        field = PsfExField(exposures=exposures, models=by_key, nearest_usable=True)
        assert [field.source_ccd(9000010, c) for c in range(3)] == [1, 1, 2]
        assert field.get_model(9000010, 0) is m_near
        assert PsfExField(exposures=exposures, models=by_key).get_model(9000010, 0) is broken


def test_inject_bright_stars_draws_wings_and_bleeds():
    """`inject(..., bright_stars=...)` draws extended bright-star wings and bleeds saturated cores."""
    model, _ = _make_synthetic_psfex_model(fwhm_arcsec=0.70, stamp_size=65)
    cond, wcs = _make_synthetic_conditions(nx=256, ny=256, n_exp=1, noise_var=16.0, saturation_adu=32760.0, zp=30.0, psf_model=model)
    ra0, dec0 = wcs.all_pix2world(128.0, 128.0, 1)

    # Mode 1: bright star supplied in truth with bright_stars=True
    truth_bright = TruthCatalog.from_dict(
        dict(
            ra=[float(ra0)], dec=[float(dec0)], mag=[10.0], z_true=[0.0],
            hlr=[0.0], sersic_n=[1.0], e_int=[[0.0, 0.0]], gamma=[[0.0, 0.0]],
            object_type=[int(ObjectType.STAR)], morph_type=[int(MorphType.POINT)],
        ),
        band=BAND_R,
    )
    img_plain = inject(truth_bright, cond, bg=BackgroundMode.SYNTHETIC, band=BAND_R, add_noise=False, renderer="batched", bright_stars=False).get_ccd(9000001, 0, BAND_R).science
    img_true = inject(truth_bright, cond, bg=BackgroundMode.SYNTHETIC, band=BAND_R, add_noise=False, renderer="batched", bright_stars=True).get_ccd(9000001, 0, BAND_R).science
    # Plain batched rendering stops at the 65x65 stamp edge (r ~ 32 px); bright_stars extends wings beyond 50 px
    assert float(img_plain[127, 190]) == 0.0
    assert float(img_true[127, 190]) > 5.0
    # Saturated core bleeds vertically along column 127 and clips at saturation_adu
    assert float(img_true.max()) <= 32760.0
    assert int(np.sum(img_true[:, 127] >= 32759.0)) > 20

    # Mode 2: external bright_stars mapping with a faint galaxy truth
    truth_faint = TruthCatalog.from_dict(
        dict(
            ra=[float(ra0) + 0.01], dec=[float(dec0)], mag=[22.0], z_true=[0.5],
            hlr=[0.3], sersic_n=[1.0], e_int=[[0.0, 0.0]], gamma=[[0.0, 0.0]],
            object_type=[int(ObjectType.GALAXY)], morph_type=[int(MorphType.SERSIC)],
        ),
        band=BAND_R,
    )
    ext = dict(star_ra=np.array([float(ra0)]), star_dec=np.array([float(dec0)]), star_r=np.array([10.0]), exposure=np.array(["9000001"]), light=np.array([[120.0, 15.0]]))
    img_ext = inject(truth_faint, cond, bg=BackgroundMode.SYNTHETIC, band=BAND_R, add_noise=False, renderer="batched", bright_stars=ext).get_ccd(9000001, 0, BAND_R).science
    assert float(img_ext[127, 190]) > 5.0
    assert int(np.sum(img_ext[:, 127] >= 32759.0)) > 20


@pytest.mark.parametrize("mag, saturates", [(10.0, True), (16.0, False)])
def test_bright_star_of_the_truth_is_recorded_like_any_other(mag, saturates):
    """Drawn with its wide light or as a plain stamp, a star has the same flags and core mask."""
    model, _ = _make_synthetic_psfex_model(fwhm_arcsec=0.70, stamp_size=65)
    cond, wcs = _make_synthetic_conditions(nx=256, ny=256, noise_var=16.0, zp=30.0, psf_model=model)
    ra, dec = wcs.all_pix2world([128.0], [128.0], 1)
    star = TruthCatalog.from_dict(
        dict(ra=ra, dec=dec, mag=[mag], z_true=[0.0], hlr=[0.0], sersic_n=[1.0], e_int=[[0.0, 0.0]], gamma=[[0.0, 0.0]],
             object_type=[int(ObjectType.STAR)], morph_type=[int(MorphType.POINT)]),
        band=BAND_R,
    )
    wide, plain = (inject(star, cond, bg="synthetic", band=BAND_R, add_noise=False, renderer="batched", bright_stars=b) for b in (True, False))
    assert wide.injected[0] and wide.injection_flags[0] == plain.injection_flags[0] == (InjectionFlag.SATURATED if saturates else 0)
    core = lambda s: (s.get_ccd(9000001, 0, BAND_R).injection_mask & InjectionMask.INJECTED_CORE) > 0
    assert core(plain).any()
    np.testing.assert_array_equal(core(wide), core(plain))


def test_bled_charge_follows_the_exposures_gain():
    """The sky that fills the pixels under a star is `gain * variance`, so a higher gain leaves less room and a longer trail."""
    model, _ = _make_synthetic_psfex_model(fwhm_arcsec=0.70, stamp_size=65)
    trail = []
    for gain in (1.0, 8.0):
        cond, wcs = _make_synthetic_conditions(nx=128, ny=512, noise_var=1e4, gain=gain, saturation_adu=np.inf, zp=30.0, psf_model=model)
        ra, dec = wcs.all_pix2world([64.0], [256.0], 1)
        faint = _make_truth(ra, dec, np.array([1e-6]), hlr=np.array([0.3]))
        image = inject(faint, cond, bg="synthetic", add_noise=False, renderer="batched",
                       bright_stars=dict(ra=ra, dec=dec, star_r=np.array([12.0]))).get_ccd(9000001, 0, BAND_R).science
        assert image.max() == pytest.approx(FULL_WELL - sky_level(100.0, gain), rel=1e-6)
        trail.append(int(np.sum(image[:, 63] > 0.999 * image.max())))
    assert trail[1] > 1.5 * trail[0]


def _shifted_in_ra(header: str, ra0: float) -> str:
    hdr = fits.Header.fromstring(header, sep="\n")
    hdr["CRVAL1"] = ra0
    return hdr.tostring(sep="\n", endcard=False, padding=False)


@pytest.mark.parametrize("ra0", [0.0, 359.999, 180.0])
def test_coadd_header_covers_chips_on_either_side_of_ra_zero(ra0):
    """Two chips 0.01 deg apart give a coadd as large, and centred as well, at RA = 0 as anywhere else."""
    def union(centre):
        plane = np.zeros((64, 64), dtype=np.float32)
        items = [InjectedExposure(1, 0, BAND_R, plane, plane, plane, plane.astype(np.int32), _shifted_in_ra(_tan_wcs_header(64, 64), (centre + d) % 360))
                 for d in (-0.005, 0.005)]
        return coaddition._union_tan_header(items, 30.0)

    here, reference = union(ra0), union(150.0)
    assert abs(here["NAXIS1"] - reference["NAXIS1"]) <= 1 and here["NAXIS2"] == reference["NAXIS2"]
    assert 0.0 <= here["CRVAL1"] < 360.0
    assert abs((here["CRVAL1"] - ra0 + 180.0) % 360.0 - 180.0) < 1e-4


def test_unwrapped_right_ascensions_are_contiguous():
    rng = np.random.default_rng(2)
    for centre in rng.uniform(0.0, 360.0, 50).tolist() + [0.0, 359.9, 0.1, 180.0]:
        ra = (centre + rng.uniform(-1.0, 1.0, 20)) % 360.0
        out = unwrap_ra(ra)
        assert np.ptp(out) <= 2.0
        np.testing.assert_allclose(out % 360.0, ra, atol=1e-12)


def test_opposite_noise_cancels_between_a_common_and_an_inverted_call():
    """Each arm's noise depends on the mode, never on its neighbours: the mean of the two calls is the noiseless arm."""
    cond, wcs = _make_synthetic_conditions(nx=96, ny=96, noise_var=64.0)
    ra, dec = wcs.all_pix2world([48.0], [48.0], 1)
    truth = _make_truth(ra, dec, np.array([20.0]), hlr=np.array([0.45]))
    arms = {"1p": truth.with_added_shear(0.02, 0.0), "1m": truth.with_added_shear(-0.02, 0.0)}
    draw = lambda **kw: {k: v.get_ccd(9000001, 0, BAND_R).science for k, v in inject_arms(arms, cond, bg="synthetic", **kw).items()}
    clean, plus, minus = draw(add_noise=False), draw(noise_cancellation="common"), draw(noise_cancellation="invert")
    for arm in arms:
        np.testing.assert_allclose(0.5 * (plus[arm] + minus[arm]), clean[arm], atol=1e-4)


def test_bright_stars_from_a_gaia_table_are_drawn_at_their_r_magnitude():
    cond, wcs = _make_synthetic_conditions(nx=128, ny=128, noise_var=0.0)
    ra, dec = wcs.all_pix2world([64.0], [64.0], 1)
    empty = _make_truth(*wcs.all_pix2world([20.0], [20.0], 1), np.array([1e-6]), hlr=np.array([0.3]))
    g, bp_rp = np.array([15.0]), np.array([2.5])
    draw = lambda stars: inject(empty, cond, bg="synthetic", add_noise=False, renderer="batched",
                                bright_stars=dict(ra=ra, dec=dec, **stars)).get_ccd(9000001, 0, BAND_R).science
    np.testing.assert_allclose(draw(dict(phot_g_mean_mag=g, bp_rp=bp_rp)), draw(dict(star_r=gaia_r_mag(g, bp_rp))))
