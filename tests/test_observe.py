"""Tests for `narcissus.observe`: `emulated`, `pixels`, and `closure`."""

from __future__ import annotations

import dataclasses
import math

from astropy.io import fits
from astropy.wcs import WCS
import galsim
import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import pytest

from narcissus.contracts import (
    ExposureMetadata,
    ExposureTable,
    ObjectType,
    Spin2Convention,
)
from narcissus.observe import closure, emulated, pixels, transfer
from narcissus.survey.surveys.unions_conditions import (
    BAND_R,
    OVERSCAN_X,
    InstrumentConfig,
    PsfExField,
    PsfExModel,
    UnionsTileConditions,
)

pytestmark = pytest.mark.decision("observe_and_transfer.observation_layer")

jax.config.update("jax_enable_x64", True)


def _synthetic_transfer_model(seed: int = 0) -> transfer.TransferModel:
    """Build a small deterministic TransferModel with detection, measurement, shapes, and response."""
    k = jax.random.split(jax.random.key(seed), 6)
    in_names = ("mag", "hlr", "depth")
    out_names = ("mag", "hlr", "snr")
    d = len(in_names)
    k_out = len(out_names)
    n_comp = 2
    n_head = n_comp * (1 + k_out + k_out * (k_out + 1) // 2)

    det = transfer.Detection(
        params=transfer._init_mlp(k[0], (d, 16, 1)),
        mean=jnp.array([22.5, 0.5, 24.5], dtype=jnp.float64),
        scale=jnp.array([1.5, 0.25, 0.5], dtype=jnp.float64),
        calibration=jnp.array([1.2, 0.3], dtype=jnp.float64),
        input_names=in_names,
    )
    meas = transfer.Measurement(
        params=transfer._init_mlp(k[1], (d, 16, n_head)),
        mean=jnp.array([22.5, 0.5, 24.5], dtype=jnp.float64),
        scale=jnp.array([1.5, 0.25, 0.5], dtype=jnp.float64),
        out_mean=jnp.array([22.5, 0.6, 20.0], dtype=jnp.float64),
        out_scale=jnp.array([1.5, 0.3, 15.0], dtype=jnp.float64),
        out_min=jnp.array([15.0, 0.05, 0.5], dtype=jnp.float64),
        out_max=jnp.array([30.0, 5.0, 5000.0], dtype=jnp.float64),
        n_components=n_comp,
        input_names=in_names,
        output_names=out_names,
    )
    shapes = transfer.Shapes(
        params=transfer._init_mlp(k[2], (d, 16, 3)),
        mean=jnp.array([22.5, 0.5, 24.5], dtype=jnp.float64),
        scale=jnp.array([1.5, 0.25, 0.5], dtype=jnp.float64),
        additive=jnp.array([1e-3, -1e-3], dtype=jnp.float64),
        input_names=in_names,
    )
    resp = transfer.ShearResponse(
        params=transfer._init_mlp(k[3], (d, 16, 1)),
        mean=jnp.array([22.5, 0.5, 24.5], dtype=jnp.float64),
        scale=jnp.array([1.5, 0.25, 0.5], dtype=jnp.float64),
        input_names=in_names,
    )
    return transfer.TransferModel(detection=det, measurement=meas, shapes=shapes, response=resp)


def _synthetic_tile_survey(
    *,
    nx: int = 256,
    ny: int = 256,
    ra0: float = 150.0,
    dec0: float = 2.0,
    scale_arcsec: float = 0.187,
    noise_var: float = 25.0,
    zp: float = 30.0,
    fwhm_arcsec: float = 0.65,
) -> tuple[UnionsTileConditions, WCS]:
    scale_deg = scale_arcsec / 3600.0
    cards = [
        ("NAXIS", 2),
        ("NAXIS1", nx),
        ("NAXIS2", ny),
        ("EQUINOX", 2000.0),
        ("RADESYS", "ICRS"),
        ("CTYPE1", "RA---TAN"),
        ("CUNIT1", "deg"),
        ("CRVAL1", ra0),
        ("CRPIX1", 0.5 * (nx + 1)),
        ("CD1_1", -scale_deg),
        ("CD1_2", 0.0),
        ("CTYPE2", "DEC--TAN"),
        ("CUNIT2", "deg"),
        ("CRVAL2", dec0),
        ("CRPIX2", 0.5 * (ny + 1)),
        ("CD2_1", 0.0),
        ("CD2_2", scale_deg),
        ("PHOTZP", zp),
        ("FSCALE", 10.0 ** (-0.4 * (zp - 30.0))),
        ("GAIN", 1.6),
    ]
    hdr_str = fits.Header(cards).tostring(sep="\n", endcard=False, padding=False)
    wcs = WCS(fits.Header.fromstring(hdr_str, sep="\n"))
    corners = wcs.all_pix2world([[0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1]], 0)
    ra_min, ra_max = float(corners[:, 0].min()), float(corners[:, 0].max())
    dec_min, dec_max = float(corners[:, 1].min()), float(corners[:, 1].max())

    psf_sky = galsim.Moffat(beta=3.5, fwhm=fwhm_arcsec, flux=1.0).shear(g1=0.01, g2=-0.01)
    eff = galsim.Convolve([psf_sky, galsim.Pixel(scale_arcsec)])
    stamp = eff.drawImage(nx=41, ny=41, scale=scale_arcsec, method="no_pixel", dtype=np.float64).array
    stamp /= stamp.sum()
    psf_model = PsfExModel(
        basis=stamp[None, :, :],
        poldeg1=0,
        polzero1=0.0,
        polscal1=1.0,
        polzero2=0.0,
        polscal2=1.0,
        psf_samp=1.0,
    )
    exposures = ExposureTable.from_columns(
        {
            "exp_id": np.array([9100001], dtype=np.int64),
            "ccd_id": np.array([0], dtype=np.int32),
            "band": [BAND_R],
            "ra_min": np.array([ra_min], dtype=np.float64),
            "ra_max": np.array([ra_max], dtype=np.float64),
            "dec_min": np.array([dec_min], dtype=np.float64),
            "dec_max": np.array([dec_max], dtype=np.float64),
            "wcs_header": [hdr_str],
            "naxis1": np.array([nx], dtype=np.int32),
            "naxis2": np.array([ny], dtype=np.int32),
            "pixel_scale": np.array([scale_arcsec], dtype=np.float32),
            "trim_offset_x": np.array([-float(OVERSCAN_X)], dtype=np.float32),
            "trim_offset_y": np.array([0.0], dtype=np.float32),
            "zeropoint": np.array([zp], dtype=np.float32),
            "exptime": np.array([300.0], dtype=np.float32),
            "sky_bg": np.array([200.0], dtype=np.float32),
            "noise_var": np.array([noise_var], dtype=np.float32),
            "gain": np.array([1.6], dtype=np.float32),
            "blank_sky_var_ratio": np.array([1.0], dtype=np.float32),
            "saturation_adu": np.array([50000.0], dtype=np.float32),
            "airmass": np.array([1.1], dtype=np.float32),
            "mjd": np.array([59000.0], dtype=np.float64),
            "mask_flags": np.array([0], dtype=np.int32),
            "image_path": [""],
            "weight_path": [""],
            "mask_path": [""],
        },
        metadata=ExposureMetadata(spin2=Spin2Convention.IAU, seed_manifest={"shot_noise": 1, "background": 2}, survey="test"),
    )
    psf_field = PsfExField(exposures=exposures, models={(9100001, 0): psf_model})
    inst = InstrumentConfig(
        name="test_cam", pixel_scale=scale_arcsec, bands=(BAND_R,), detection_bands=(BAND_R,), edge_buffer_px=0
    )
    survey = UnionsTileConditions(
        tile_id="test_tile",
        tile_header=hdr_str,
        tile_naxis1=nx,
        tile_naxis2=ny,
        tile_center=(ra0, dec0),
        exposure_ids=(9100001,),
        spin2=Spin2Convention.IAU,
        instrument=inst,
        exposures=exposures,
        psf_true=psf_field,
        psf_model=psf_field,
    )
    return survey, wcs


def test_eval_shape_equality_emulated_and_pixels():
    """Both `emulated.observe`, `emulated.observe_sampled`, and `pixels.observe` agree on output keys, shapes, and dtypes."""
    survey, wcs = _synthetic_tile_survey(nx=192, ny=192)
    rng = np.random.default_rng(7)
    n = 16
    xs = rng.uniform(30, 162, n)
    ys = rng.uniform(30, 162, n)
    ra, dec = wcs.all_pix2world(xs, ys, 0)
    c = {
        "ra": jnp.asarray(ra, dtype=jnp.float64),
        "dec": jnp.asarray(dec, dtype=jnp.float64),
        "mag": jnp.asarray(rng.uniform(20.0, 23.0, n), dtype=jnp.float64),
        "hlr": jnp.asarray(rng.uniform(0.3, 0.7, n), dtype=jnp.float64),
        "kappa": jnp.asarray(rng.normal(0.0, 0.02, n), dtype=jnp.float64),
        "gamma": jnp.asarray(rng.normal(0.0, 0.03, (n, 2)), dtype=jnp.float64),
        "e_int": jnp.asarray(rng.normal(0.0, 0.2, (n, 2)), dtype=jnp.float64),
    }
    model = _synthetic_transfer_model(seed=1)
    cond_emu = {
        "transfer": model,
        "depth": jnp.asarray(24.5, dtype=jnp.float64),
        "e_psf": jnp.asarray([0.01, -0.01], dtype=jnp.float64),
        "selection": {"mag": (None, jnp.asarray(23.5, dtype=jnp.float64))},
    }
    latents = emulated.draw_latents(jax.random.key(0), cond_emu, n, dtype=jnp.float64)

    shape_expected = jax.eval_shape(emulated.observe, c, cond_emu, latents)
    shape_sampled = jax.eval_shape(emulated.observe_sampled, c, cond_emu, latents)
    assert shape_expected == shape_sampled

    c_hat_pix = pixels.observe(
        c,
        {"survey": survey, "band": BAND_R, "coadd": "python", "measure": "sep", "selection": {"mag": (None, 23.5)}},
        seed=11,
    )
    shape_pixels = {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in c_hat_pix.items()}
    assert shape_expected == shape_pixels


def test_required_schema_keys_are_enforced():
    """`emulated.observe` and `pixels.observe` fail loudly on missing required inputs."""
    model = _synthetic_transfer_model(seed=1)
    n = 8
    c_no_e = {"mag": jnp.full(n, 22.0), "hlr": jnp.full(n, 0.5), "gamma": jnp.zeros((n, 2))}
    cond = {"transfer": model, "depth": jnp.asarray(24.5), "e_psf": jnp.zeros(2)}
    latents = emulated.draw_latents(jax.random.key(0), cond, n)
    with pytest.raises(KeyError, match="e_int"):
        emulated.observe(c_no_e, cond, latents)

    c_full = {**c_no_e, "e_int": jnp.zeros((n, 2))}
    with pytest.raises(KeyError, match="e_psf"):
        emulated.observe(c_full, {"transfer": model, "depth": jnp.asarray(24.5)}, latents)

    survey, _ = _synthetic_tile_survey(nx=64, ny=64)
    c_pix = {**c_full, "ra": np.full(n, 150.0), "dec": np.full(n, 2.0)}
    with pytest.raises(KeyError, match="coadd"):
        pixels.observe(c_pix, {"survey": survey, "band": BAND_R, "measure": "sep"}, seed=0)


def test_check_grads_cut_convergence_and_depth():
    """Gradients of summed `weight` pass `check_grads` wrt 1D cut, 2D cut, convergence, and depth."""
    model = _synthetic_transfer_model(seed=2)
    rng = np.random.default_rng(12)
    n = 48
    c_base = {
        "mag": jnp.asarray(rng.uniform(21.0, 24.5, n), dtype=jnp.float64),
        "hlr": jnp.asarray(rng.uniform(0.3, 0.8, n), dtype=jnp.float64),
        "kappa": jnp.asarray(rng.normal(0.0, 0.02, n), dtype=jnp.float64),
        "gamma": jnp.asarray(rng.normal(0.0, 0.02, (n, 2)), dtype=jnp.float64),
        "e_int": jnp.asarray(rng.normal(0.0, 0.2, (n, 2)), dtype=jnp.float64),
    }
    cond_base = {
        "transfer": model,
        "depth": jnp.asarray(24.5, dtype=jnp.float64),
        "e_psf": jnp.asarray([0.01, -0.01], dtype=jnp.float64),
    }
    latents = emulated.draw_latents(jax.random.key(3), cond_base, n, dtype=jnp.float64)

    # 1. Exact analytic marginal-CDF 1D cut wrt cut parameter, convergence, and depth.
    def sum_weight_1d(m_cut, kappa, depth):
        c = {**c_base, "kappa": kappa}
        cond = {**cond_base, "depth": depth, "selection": {"mag": (None, m_cut)}}
        return jnp.sum(emulated.observe(c, cond, latents)["weight"])

    check_grads(
        sum_weight_1d,
        (jnp.asarray(23.2, dtype=jnp.float64), c_base["kappa"], jnp.asarray(24.5, dtype=jnp.float64)),
        order=1,
        modes=("fwd", "rev"),
        eps=1e-5,
        rtol=1e-4,
    )

    # 2. Multi-dimensional soft-edge cut wrt both cut parameters, convergence, and depth.
    def sum_weight_2d(m_cut, snr_cut, kappa, depth):
        c = {**c_base, "kappa": kappa}
        cond = {
            **cond_base,
            "depth": depth,
            "selection": {"mag": (None, m_cut, 0.2), "snr": (snr_cut, None, 2.0)},
        }
        return jnp.sum(emulated.observe(c, cond, latents)["weight"])

    check_grads(
        sum_weight_2d,
        (
            jnp.asarray(23.2, dtype=jnp.float64),
            jnp.asarray(12.0, dtype=jnp.float64),
            c_base["kappa"],
            jnp.asarray(24.5, dtype=jnp.float64),
        ),
        order=1,
        modes=("fwd", "rev"),
        eps=1e-5,
        rtol=1e-4,
    )


def test_expected_count_gradient_matches_hard_cut_resampling():
    """Analytic d E[N] / d m_cut from `emulated.observe` matches finite-difference hard-cut resampling."""
    model = _synthetic_transfer_model(seed=4)
    rng = np.random.default_rng(19)
    n = 1500
    c = {
        "mag": jnp.asarray(rng.uniform(20.5, 24.5, n), dtype=jnp.float64),
        "hlr": jnp.asarray(rng.uniform(0.3, 0.8, n), dtype=jnp.float64),
        "kappa": jnp.zeros(n, dtype=jnp.float64),
        "gamma": jnp.zeros((n, 2), dtype=jnp.float64),
        "e_int": jnp.zeros((n, 2), dtype=jnp.float64),
    }
    cond_base = {
        "transfer": model,
        "depth": jnp.asarray(24.5, dtype=jnp.float64),
        "e_psf": jnp.zeros(2, dtype=jnp.float64),
    }
    lat0 = emulated.draw_latents(jax.random.key(0), cond_base, n, dtype=jnp.float64)

    def expected_count(m_cut):
        cond = {**cond_base, "selection": {"mag": (None, m_cut)}}
        return jnp.sum(emulated.observe(c, cond, lat0)["weight"])

    m0 = jnp.asarray(22.5, dtype=jnp.float64)
    grad_analytic = float(jax.grad(expected_count)(m0))

    # Average hard-cut resampling over 256 independent latent draws with common random numbers across +/- dm.
    dm = 0.05
    keys = jax.random.split(jax.random.key(55), 256)
    lat_batch = jax.vmap(lambda k: emulated.draw_latents(k, cond_base, n, dtype=jnp.float64))(keys)

    @jax.jit
    def mean_hard_count(m_cut):
        cond = {**cond_base, "selection": {"mag": (None, m_cut)}}
        counts = jax.vmap(lambda lat: jnp.sum(emulated.observe_sampled(c, cond, lat)["weight"]))(lat_batch)
        return jnp.mean(counts), jnp.std(counts) / math.sqrt(len(keys))

    n_plus, se_plus = mean_hard_count(m0 + dm)
    n_minus, se_minus = mean_hard_count(m0 - dm)
    n_mid, _ = mean_hard_count(m0)
    grad_fd = float((n_plus - n_minus) / (2.0 * dm))

    # Expected count agrees with hard-cut mean and analytic gradient agrees with FD resampling.
    assert abs(float(expected_count(m0)) - float(n_mid)) < 3.0 * float(se_plus) + 2.0
    assert np.isclose(grad_analytic, grad_fd, rtol=0.05)


def test_pixels_observe_recovers_flux_and_shape_sign():
    """Pixel oracle detects bright galaxies, recovers magnitudes, and preserves shear/shape sign."""
    survey, wcs = _synthetic_tile_survey(nx=320, ny=320, noise_var=16.0)
    rng = np.random.default_rng(101)
    # Place 36 well-separated galaxies on a 6x6 jittered grid inside the tile.
    gx, gy = np.meshgrid(np.linspace(40, 280, 6), np.linspace(40, 280, 6))
    xs = gx.ravel() + rng.uniform(-5, 5, 36)
    ys = gy.ravel() + rng.uniform(-5, 5, 36)
    ra, dec = wcs.all_pix2world(xs, ys, 0)
    mag_true = rng.uniform(19.5, 22.0, 36)
    c = {
        "ra": ra,
        "dec": dec,
        "mag": mag_true,
        "hlr": rng.uniform(0.35, 0.70, 36),
        "e_int": rng.uniform(-0.35, 0.35, (36, 2)),
        "gamma": np.tile([0.02, -0.02], (36, 1)),
        "kappa": np.zeros(36),
    }

    c_hat = pixels.observe(c, {"survey": survey, "band": BAND_R, "coadd": "python", "measure": "sep"}, seed=42)
    det = c_hat["p_det"] > 0.5
    assert det.sum() >= 30
    dmag = c_hat["mag"][det] - mag_true[det]
    assert abs(float(np.nanmedian(dmag))) < 0.15
    ok_e = det & np.isfinite(c_hat["e"][:, 0]) & np.isfinite(c_hat["e"][:, 1])
    assert ok_e.sum() >= 25
    assert float(np.corrcoef(c["e_int"][ok_e, 0], c_hat["e"][ok_e, 0])[0, 1]) > 0.85
    assert float(np.corrcoef(c["e_int"][ok_e, 1], c_hat["e"][ok_e, 1])[0, 1]) > 0.85

    # Input catalogue weights propagate cleanly through pixels.observe (with and without selection cuts).
    in_w = rng.uniform(0.2, 2.5, 36)
    c_w = {**c, "weight": in_w}
    c_hat_w = pixels.observe(
        c_w,
        {"survey": survey, "band": BAND_R, "coadd": "python", "measure": "sep", "selection": {"mag": (None, 22.0)}},
        seed=42,
    )
    keep_w = (c_hat_w["p_det"] > 0.5) & np.isfinite(c_hat_w["mag"]) & (c_hat_w["mag"] <= 22.0)
    assert np.allclose(c_hat_w["weight"], np.where(keep_w, in_w, 0.0))


def test_closure_metrics_and_clustered_power_spectrum():
    """`closure` recovers completeness, calibration, residuals, shear response, trends, and HEALPix C_ell ratio."""
    import ducc0
    from narcissus.fields import sht

    rng = np.random.default_rng(2026)
    nside = 32
    lmax = 64
    base = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = 12 * nside * nside

    # Generate a curved-sky lognormal clustered field on a 40 deg x 40 deg footprint.
    ells = np.arange(lmax + 1, dtype=np.float64)
    cl_in = np.where(ells >= 2, 1e-2 * (np.maximum(ells, 1.0) / 10.0) ** (-1.2) * np.exp(-0.5 * (ells / 35.0) ** 2), 0.0)
    ell_idx, m_idx = sht.alm_ell_m(lmax)
    z = np.where(m_idx == 0, rng.normal(size=len(ell_idx)), (rng.normal(size=len(ell_idx)) + 1j * rng.normal(size=len(ell_idx))) / np.sqrt(2.0))
    alm = jnp.asarray(z * np.sqrt(cl_in[ell_idx]))
    gfield = np.asarray(sht.alm2map(alm, nside=nside, lmax=lmax), dtype=np.float64)
    gfield = gfield / gfield.std()

    ang = base.pix2ang(np.arange(npix, dtype=np.int64))
    pix_ra = np.degrees(ang[:, 1])
    pix_dec = 90.0 - np.degrees(ang[:, 0])
    fp = (pix_ra >= 140.0) & (pix_ra <= 180.0) & (pix_dec >= -10.0) & (pix_dec <= 30.0)
    fp_pix = np.flatnonzero(fp)
    dens = np.exp(0.7 * gfield[fp_pix] - 0.5 * 0.7**2)
    n = 12000
    chosen = rng.choice(fp_pix, size=n, p=dens / dens.sum())
    ra = pix_ra[chosen] + rng.uniform(-0.3, 0.3, n)
    dec = pix_dec[chosen] + rng.uniform(-0.3, 0.3, n)

    mag = rng.uniform(20.0, 25.0, n)
    depth = 24.0 + 0.02 * (ra - 160.0)
    gamma = rng.normal(0.0, 0.04, (n, 2))
    p_true = 1.0 / (1.0 + np.exp(3.0 * (mag - depth + 0.5)))

    det_ora = (rng.random(n) < p_true).astype(np.float64)
    r_true = 0.85
    oracle = {
        "ra": ra,
        "dec": dec,
        "p_det": det_ora,
        "weight": det_ora,
        "mag": np.where(det_ora > 0, mag + rng.normal(0.02, 0.12, n), np.nan),
        "e": np.where(det_ora[:, None] > 0, r_true * gamma + rng.normal(0.0, 0.25, (n, 2)), np.nan),
    }
    emulated_cat = {
        "ra": ra,
        "dec": dec,
        "p_det": p_true,
        "weight": p_true,
        "mag": mag + rng.normal(0.02, 0.12, n),
        "e": r_true * gamma + rng.normal(0.0, 0.25, (n, 2)),
    }
    truth = {"ra": ra, "dec": dec, "mag": mag, "gamma": gamma}

    rep = closure.closure(oracle, emulated_cat, bins=8, truth=truth, conditions={"depth": depth}, nside=nside)
    assert rep["completeness"]["max_abs_diff"] < 0.05
    assert rep["calibration"]["ece"] < 0.03
    assert rep["calibration"]["auc"] > 0.85
    assert abs(rep["residuals"]["mag"]["median_diff"]) < 0.02
    assert abs(rep["residuals"]["mag"]["width_rel_diff"]) < 0.10
    assert abs(rep["shear_response"]["oracle_R"] - r_true) < 0.10
    assert abs(rep["shear_response"]["emulated_R"] - r_true) < 0.10
    assert rep["condition_density"]["depth"]["max_abs_diff"] < 0.06
    aps = rep["angular_power_spectrum"]
    assert aps["nside"] == nside
    assert aps["clustered"] is True
    assert 0.80 < aps["mean_ratio"] < 1.20

    # Paired sheared-arm response mode recovers exact R_gamma and R_sel.
    step = 0.02
    e_int = rng.normal(0.0, 0.25, (n, 2))
    noise = rng.normal(0.0, 0.02, (n, 2))
    arms_o, arms_e = {}, {}
    for key, gvec in (("1p", [step, 0.0]), ("1m", [-step, 0.0]), ("2p", [0.0, step]), ("2m", [0.0, -step])):
        g = np.asarray(gvec)[None, :]
        arms_o[key] = {"e": np.where(det_ora[:, None] > 0, e_int + r_true * g + noise, np.nan), "weight": det_ora}
        arms_e[key] = {"e": e_int + r_true * g + noise, "weight": p_true}
    rep_arms = closure.closure(
        oracle, emulated_cat, bins=6, truth=truth, oracle_arms=arms_o, emulated_arms=arms_e, shear_step=step, nside=nside
    )
    sr = rep_arms["shear_response"]
    assert sr["mode"] == "paired_arms"
    assert abs(sr["oracle_R"] - r_true) < 1e-6
    assert abs(sr["emulated_R"] - r_true) < 1e-6
    assert sr["oracle_R_err"] < 1e-6
    assert sr["oracle_R_total_err"] < 1e-6
    assert sr["oracle_R_sel_err"] < 1e-6
    assert sr["oracle_pair_scatter"] < 1e-6


def test_autodiff_shear_and_selection_response_moves_with_cut():
    """Autodiff d<weight*e>/d gamma / <weight> agrees with paired arms and moves with `cond["selection"]`."""
    base = _synthetic_transfer_model(seed=5)
    # Detection falls with the squared lensed ellipticity, and the response is positive (R ~ 0.9).
    det_sel = transfer.Detection(
        params=[(jnp.array([[-0.8], [0.3], [0.2], [-4.0]], dtype=jnp.float64), jnp.zeros(1, dtype=jnp.float64))],
        mean=jnp.array([22.5, 0.5, 24.5, 0.15], dtype=jnp.float64),
        scale=jnp.array([1.5, 0.25, 0.5, 1.0], dtype=jnp.float64),
        calibration=jnp.array([1.0, 0.0], dtype=jnp.float64),
        input_names=("mag", "hlr", "depth", "e_sq"),
    )
    w_last, b_last = base.response.params[-1]
    resp_pos = transfer.ShearResponse(
        params=[*base.response.params[:-1], (w_last * 0.1, b_last + 0.9)],
        mean=base.response.mean,
        scale=base.response.scale,
        input_names=base.response.input_names,
    )
    w_last, b_last = base.shapes.params[-1]
    shapes_pos = dataclasses.replace(  # the measured shape follows the intrinsic one (A ~ 0.9), so its selection responds
        base.shapes, params=[*base.shapes.params[:-1], (w_last * 0.1, b_last + jnp.array([0.9, 0.0, -1.5]))])
    model = transfer.TransferModel(det_sel, base.measurement, shapes_pos, resp_pos)
    rng = np.random.default_rng(31)
    n = 400
    # 90-degree-rotated intrinsic shape pairs for low-variance comparison.
    e_half = rng.normal(0.0, 0.25, (n // 2, 2))
    c_base = {
        "mag": jnp.asarray(np.tile(rng.uniform(20.0, 24.5, n // 2), 2), dtype=jnp.float64),
        "hlr": jnp.asarray(np.tile(rng.uniform(0.3, 0.8, n // 2), 2), dtype=jnp.float64),
        "kappa": jnp.zeros(n, dtype=jnp.float64),
        "gamma": jnp.zeros((n, 2), dtype=jnp.float64),
        "e_int": jnp.asarray(np.concatenate([e_half, -e_half], axis=0), dtype=jnp.float64),
    }
    cond_base = {
        "transfer": model,
        "depth": jnp.asarray(24.5, dtype=jnp.float64),
        "e_psf": jnp.asarray([0.01, -0.01], dtype=jnp.float64),
    }
    latents = emulated.draw_latents(jax.random.key(9), cond_base, n, dtype=jnp.float64)

    r_sels = []
    step = 0.01
    for selection in (None, {"mag": (None, 23.0)}, {"mag": (None, 21.5)}):
        cond = cond_base if selection is None else {**cond_base, "selection": selection}

        def mean_e(g_vec):
            c = {**c_base, "gamma": jnp.broadcast_to(g_vec, (n, 2))}
            out = emulated.observe(c, cond, latents)
            w = out["weight"]
            return jnp.sum(w[:, None] * out["e"], axis=0) / jnp.sum(w)

        check_grads(mean_e, (jnp.zeros(2, dtype=jnp.float64),), order=1, modes=("fwd", "rev"), eps=1e-5, rtol=1e-4)
        J = np.asarray(jax.jacfwd(mean_e)(jnp.zeros(2, dtype=jnp.float64)))
        rt_ad = 0.5 * (J[0, 0] + J[1, 1])

        arms = {}
        for name, gvec in (("1p", [step, 0.0]), ("1m", [-step, 0.0]), ("2p", [0.0, step]), ("2m", [0.0, -step])):
            c_a = {**c_base, "gamma": jnp.broadcast_to(jnp.asarray(gvec, dtype=jnp.float64), (n, 2))}
            arms[name] = {k: np.asarray(v) for k, v in emulated.observe(c_a, cond, latents).items()}
        sr = closure._paired_arm_response(arms, step)
        assert abs(rt_ad - sr["R_total"]) < 2e-3
        assert sr["R_sel"] < -0.01
        r_sels.append(sr["R_sel"])

    # Selection response moves across cuts without refitting.
    assert r_sels[0] != r_sels[1] and r_sels[1] != r_sels[2]


def test_emulated_observe_preserves_input_weight_and_prelensed_e():
    """`emulated.observe` and `observe_sampled` multiply by `c['weight']` and use `c['e']` without double-(1-kappa)."""
    model = _synthetic_transfer_model(seed=11)
    n = 12
    rng = np.random.default_rng(77)
    w_in = jnp.asarray([0.0, 0.25, 0.5, 1.0, 2.0, 0.0, 1.5, 0.75, 0.0, 3.0, 0.1, 1.0], dtype=jnp.float64)
    c_base = {
        "mag": jnp.asarray(rng.uniform(21.0, 23.5, n), dtype=jnp.float64),
        "hlr": jnp.asarray(rng.uniform(0.3, 0.8, n), dtype=jnp.float64),
        "kappa": jnp.full(n, 0.2, dtype=jnp.float64),
        "gamma": jnp.tile(jnp.array([0.05, -0.03], dtype=jnp.float64), (n, 1)),
        "e_int": jnp.asarray(rng.normal(0.0, 0.2, (n, 2)), dtype=jnp.float64),
    }
    cond = {
        "transfer": model,
        "depth": jnp.asarray(24.5, dtype=jnp.float64),
        "e_psf": jnp.asarray([0.02, -0.01], dtype=jnp.float64),
        "selection": {"mag": (None, jnp.asarray(23.5, dtype=jnp.float64))},
    }
    latents = emulated.draw_latents(jax.random.key(11), cond, n, dtype=jnp.float64)

    for fn in (emulated.observe, emulated.observe_sampled):
        out_unit = fn(c_base, cond, latents)
        out_weighted = fn({**c_base, "weight": w_in}, cond, latents)
        np.testing.assert_allclose(np.asarray(out_weighted["weight"]), np.asarray(w_in * out_unit["weight"]), rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(np.asarray(out_weighted["weight"])[np.asarray(w_in) == 0.0], 0.0)

    # When `c` already carries the lensed shape `c['e']`, `_build_inputs` uses it as it is.
    det_e = transfer.Detection(
        params=transfer._init_mlp(jax.random.key(12), (4, 8, 1)),
        mean=jnp.array([22.5, 0.5, 0.1, 0.0], dtype=jnp.float64),
        scale=jnp.array([1.5, 0.25, 0.1, 0.05], dtype=jnp.float64),
        calibration=jnp.array([1.0, 0.0], dtype=jnp.float64),
        input_names=("mag", "hlr", "e_sq", "e_dot_psf"),
    )
    m_e = transfer.TransferModel(detection=det_e)
    e_prelensed = transfer.lensed_ellipticity(c_base["e_int"], c_base["gamma"], kappa=None)
    c_painted = {**c_base, "e": e_prelensed}
    inp = emulated._build_inputs(m_e, c_painted, cond, n)
    np.testing.assert_allclose(np.asarray(inp["e_sq"]), np.asarray(jnp.sum(e_prelensed**2, axis=-1)), rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(inp["e_dot_psf"]),
        np.asarray(jnp.sum(e_prelensed * cond["e_psf"][None, :], axis=-1)),
        rtol=1e-12,
    )


def test_closure_calibration_auc_ties_and_empty_arm():
    """ROC-AUC in `closure` uses average ranks on ties (invariant to row order) and empty arms return NaN."""
    p_const = np.full(40, 0.5, dtype=np.float64)
    y_pos_first = np.concatenate([np.ones(20), np.zeros(20)])
    y_neg_first = np.concatenate([np.zeros(20), np.ones(20)])

    auc1 = closure._calibration(y_pos_first, p_const, 5)["auc"]
    auc2 = closure._calibration(y_neg_first, p_const, 5)["auc"]
    assert np.isclose(auc1, 0.5, atol=1e-12)
    assert np.isclose(auc2, 0.5, atol=1e-12)

    # Binary scores (e.g. from `observe_sampled`) must be invariant under row permutation.
    p_bin = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    y_bin = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    perm = np.array([3, 0, 5, 1, 4, 2])
    auc_a = closure._calibration(y_bin, p_bin, 5)["auc"]
    auc_b = closure._calibration(y_bin[perm], p_bin[perm], 5)["auc"]
    assert np.isclose(auc_a, auc_b, atol=1e-12)
    assert np.isclose(auc_a, 2.0 / 3.0, atol=1e-12)

    # Empty arm weights return NaN cleanly instead of raising ZeroDivisionError.
    empty = {k: {"e": np.zeros((4, 2)), "weight": np.zeros(4)} for k in ("1p", "1m", "2p", "2m")}
    res = closure._paired_arm_response(empty, 0.01)
    assert math.isnan(res["R_gamma"]) and math.isnan(res["R_total"])


def test_pixels_observe_lens_galaxies_gamma2_sign_and_object_type_guards():
    """`lens_galaxies` -> `pixels.observe` preserves gamma2 sign in both IAU and HEALPix, and refuses swapped codes."""
    from narcissus.cosmology import theory
    from narcissus.fields import sht
    from narcissus.galaxies import clustering

    survey, wcs = _synthetic_tile_survey(nx=256, ny=256, dec0=35.0, noise_var=4.0)
    gx, gy = np.meshgrid(np.linspace(48, 208, 4), np.linspace(48, 208, 4))
    ra, dec = wcs.all_pix2world(gx.ravel(), gy.ravel(), 0)
    n = len(ra)
    z = np.full(n, 0.5)

    # Pure l=2, m=1 harmonic mode producing strong, coherent gamma2 across the small tile.
    lmax = 8
    ell, m = sht.alm_ell_m(lmax)
    kappa_alm = np.zeros(sht.nalm(lmax), dtype=np.complex128)
    kappa_alm[(ell == 2) & (m == 1)] = 0.15 - 0.15j
    shells = theory.linear_windows(np.array([0.0, 0.5, 1.0]))

    lensed_iau = clustering.lens_galaxies(ra, dec, z, kappa_alm[None], shells)
    lensed_hp = clustering.lens_galaxies(ra, dec, z, kappa_alm[None], shells, spin2=Spin2Convention.HEALPIX)
    assert lensed_iau.spin2 is Spin2Convention.IAU
    assert abs(float(np.mean(lensed_iau.gamma2))) > 0.02

    # Round galaxies sheared by lens_galaxies: measured e2 must match gamma2 sign in BOTH conventions.
    c_iau = dict(
        ra=ra,
        dec=dec,
        mag=np.full(n, 20.5),
        hlr=np.full(n, 0.55),
        e_int=np.zeros((n, 2)),
        gamma=np.column_stack([lensed_iau.gamma1, lensed_iau.gamma2]),
        kappa=lensed_iau.kappa,
        object_type=np.full(n, ObjectType.GALAXY, dtype=np.uint8),
    )
    c_hp = {
        **c_iau,
        "gamma": np.column_stack([lensed_hp.gamma1, lensed_hp.gamma2]),
        "spin2": lensed_hp.spin2,
    }
    cond = {"survey": survey, "band": BAND_R, "coadd": "python", "measure": "sep"}
    hat_iau = pixels.observe(c_iau, cond, seed=7)
    hat_hp = pixels.observe(c_hp, cond, seed=7)

    ok = (hat_iau["p_det"] > 0.5) & np.isfinite(hat_iau["e"][:, 1]) & np.isfinite(hat_hp["e"][:, 1])
    assert ok.sum() >= 12
    # Both conventions recover the exact same sky shapes, with opposite e2 sign matching their own gamma2.
    np.testing.assert_allclose(hat_iau["e"][ok, 0], hat_hp["e"][ok, 0], atol=1e-5)
    np.testing.assert_allclose(hat_iau["e"][ok, 1], -hat_hp["e"][ok, 1], atol=1e-5)
    assert float(np.mean(hat_iau["e"][ok, 1]) * np.mean(lensed_iau.gamma2[ok])) > 0.0
    assert float(np.mean(hat_hp["e"][ok, 1]) * np.mean(lensed_hp.gamma2[ok])) > 0.0

    # Conflicting cond["spin2"] vs catalog spin2 fails loudly.
    with pytest.raises(ValueError, match="Conflicting spin2"):
        pixels.observe(c_hp, {**cond, "spin2": "IAU"}, seed=7)

    # Swapping galaxy/star codes fails loudly before any pixels are drawn.
    with pytest.raises(ValueError, match="object_type=STAR"):
        pixels.observe({**c_iau, "object_type": np.full(n, ObjectType.STAR, dtype=np.uint8)}, cond, seed=7)
    with pytest.raises(ValueError, match="finite hlr > 0"):
        pixels.observe(
            {**c_iau, "hlr": np.zeros(n), "object_type": np.full(n, ObjectType.GALAXY, dtype=np.uint8)},
            cond,
            seed=7,
        )
    with pytest.raises(ValueError, match="object_type"):
        pixels.observe({**c_iau, "object_type": np.ones(n, dtype=bool)}, cond, seed=7)

