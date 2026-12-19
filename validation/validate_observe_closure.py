"""End-to-end synthetic closure test of `narcissus.observe` (`pixels` oracle vs `emulated`).

Renders clustered galaxies across synthetic tiles with varying depth and seeing
using `observe.pixels.observe` (`coadd="python"`, `measure="sep"`), fits a
`TransferModel` (detection, photometry/size/SNR, shapes, and paired-arm shear
response), evaluates `observe.emulated.observe` on held-out tiles, runs
noise-cancelling 90-degree-rotated sheared pairs for high-precision shear
response closure (`SE <= 0.02`), and checks curved-sky HEALPix `C_ell` closure
via `fields.sht`.

Run with:
    OMP_NUM_THREADS=2 python validation/validate_observe_closure.py
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import ducc0
import galsim
import jax
import jax.numpy as jnp
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from narcissus.contracts import ExposureMetadata, ExposureTable, Spin2Convention
from narcissus.fields import sht
from narcissus.images import injection
from narcissus.observe import closure, emulated, pixels, transfer
from narcissus.survey.surveys.unions_conditions import (
    BAND_R,
    OVERSCAN_X,
    InstrumentConfig,
    PsfExField,
    PsfExModel,
    UnionsTileConditions,
)

jax.config.update("jax_enable_x64", True)

SCALE_ARCSEC = 0.187
ZP = 30.0
SHEAR_STEP = 0.03
E_PSF = np.array([0.015, -0.010], dtype=np.float64)
RESULTS_PATH = Path("validation/results/observe_closure_synthetic.json")


def _point_source_depth_5sig(noise_var: float, psf_fwhm: float) -> float:
    sigma_px = (psf_fwhm / 2.35482) / SCALE_ARCSEC
    f_5sig_adu = 5.0 * np.sqrt(noise_var * 4.0 * np.pi * sigma_px**2)
    return float(ZP - 2.5 * np.log10(f_5sig_adu))


def _make_tile_survey(
    tile_id: str, *, nx: int, ny: int, ra0: float, dec0: float, noise_var: float, psf_fwhm: float
) -> tuple[UnionsTileConditions, WCS]:
    scale_deg = SCALE_ARCSEC / 3600.0
    cards = [
        ("NAXIS", 2), ("NAXIS1", nx), ("NAXIS2", ny), ("EQUINOX", 2000.0), ("RADESYS", "ICRS"),
        ("CTYPE1", "RA---TAN"), ("CUNIT1", "deg"), ("CRVAL1", ra0), ("CRPIX1", 0.5 * (nx + 1)),
        ("CD1_1", -scale_deg), ("CD1_2", 0.0),
        ("CTYPE2", "DEC--TAN"), ("CUNIT2", "deg"), ("CRVAL2", dec0), ("CRPIX2", 0.5 * (ny + 1)),
        ("CD2_1", 0.0), ("CD2_2", scale_deg),
        ("PHOTZP", ZP), ("FSCALE", 1.0), ("GAIN", 1.6),
    ]
    hdr_str = fits.Header(cards).tostring(sep="\n", endcard=False, padding=False)
    wcs = WCS(fits.Header.fromstring(hdr_str, sep="\n"))
    corners = wcs.all_pix2world([[0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1]], 0)
    ra_min, ra_max = float(corners[:, 0].min()), float(corners[:, 0].max())
    dec_min, dec_max = float(corners[:, 1].min()), float(corners[:, 1].max())

    psf_sky = galsim.Moffat(beta=3.5, fwhm=psf_fwhm, flux=1.0).shear(g1=float(E_PSF[0]), g2=float(E_PSF[1]))
    eff = galsim.Convolve([psf_sky, galsim.Pixel(SCALE_ARCSEC)])
    stamp = eff.drawImage(nx=41, ny=41, scale=SCALE_ARCSEC, method="no_pixel", dtype=np.float64).array
    stamp /= stamp.sum()
    psf_model = PsfExModel(
        basis=stamp[None, :, :], poldeg1=0, polzero1=0.0, polscal1=1.0,
        polzero2=0.0, polscal2=1.0, psf_samp=1.0, accepted=50, chi2=1.0,
    )
    exposures = ExposureTable.from_columns(
        {
            "exp_id": np.array([1], dtype=np.int64), "ccd_id": np.array([0], dtype=np.int32), "band": [BAND_R],
            "ra_min": np.array([ra_min]), "ra_max": np.array([ra_max]),
            "dec_min": np.array([dec_min]), "dec_max": np.array([dec_max]),
            "wcs_header": [hdr_str], "naxis1": np.array([nx], dtype=np.int32), "naxis2": np.array([ny], dtype=np.int32),
            "pixel_scale": np.array([SCALE_ARCSEC], dtype=np.float32),
            "trim_offset_x": np.array([-float(OVERSCAN_X)], dtype=np.float32),
            "trim_offset_y": np.array([0.0], dtype=np.float32),
            "zeropoint": np.array([ZP], dtype=np.float32), "exptime": np.array([300.0], dtype=np.float32),
            "sky_bg": np.array([200.0], dtype=np.float32), "noise_var": np.array([noise_var], dtype=np.float32),
            "gain": np.array([1.6], dtype=np.float32), "blank_sky_var_ratio": np.array([1.0], dtype=np.float32),
            "saturation_adu": np.array([50000.0], dtype=np.float32), "airmass": np.array([1.1], dtype=np.float32),
            "zenith_pa": np.array([0.0], dtype=np.float32), "mjd": np.array([59000.0]),
            "mask_flags": np.array([0], dtype=np.int32),
            "image_path": [""], "weight_path": [""], "mask_path": [""], "noise_corr_path": [""],
            "amp_gains": [[1.6, 1.6]], "gain_is_empirical": np.array([False]),
            "amp_split_x": np.array([nx // 2], dtype=np.int32),
        },
        metadata=ExposureMetadata(spin2=Spin2Convention.IAU, seed_manifest={"shot_noise": 1, "background": 2}, survey="synthetic"),
    )
    psf_field = PsfExField(exposures=exposures, models={(1, 0): psf_model})
    inst = InstrumentConfig(
        name="synthetic_cam", pixel_scale=SCALE_ARCSEC, bands=(BAND_R,), detection_bands=(BAND_R,), edge_buffer_px=0
    )
    return (
        UnionsTileConditions(
            tile_id=tile_id, tile_header=hdr_str, tile_naxis1=nx, tile_naxis2=ny, tile_center=(ra0, dec0),
            exposure_ids=(1,), spin2=Spin2Convention.IAU, instrument=inst, exposures=exposures,
            psf_true=psf_field, psf_model=psf_field,
        ),
        wcs,
    )


def _sample_tile_catalog(
    wcs: WCS, nx: int, ny: int, n_gal: int, rng: np.random.Generator, *, margin: int = 24, clustered: bool = True
) -> dict[str, np.ndarray]:
    if clustered:
        ng = 32
        kk = np.hypot(np.fft.fftfreq(ng)[:, None] * ng, np.fft.rfftfreq(ng)[None, :] * ng)
        pk = np.where(kk > 0, (np.maximum(kk, 1.0) / 2.5) ** (-1.5) * np.exp(-0.5 * (kk / 8.0) ** 2), 0.0)
        field = np.fft.irfft2((rng.normal(size=kk.shape) + 1j * rng.normal(size=kk.shape)) * np.sqrt(pk), s=(ng, ng))
        field = field / max(float(field.std()), 1e-6)
        dens = np.exp(0.75 * field - 0.5 * 0.75**2)
        cells = rng.choice(ng * ng, size=n_gal, p=(dens / dens.sum()).ravel())
        cy, cx = np.divmod(cells, ng)
        xs = margin + (cx + rng.random(n_gal)) * ((nx - 2 * margin) / ng)
        ys = margin + (cy + rng.random(n_gal)) * ((ny - 2 * margin) / ng)
    else:
        xs = rng.uniform(margin, nx - margin, n_gal)
        ys = rng.uniform(margin, ny - margin, n_gal)
    ra, dec = wcs.all_pix2world(xs, ys, 0)
    mag = rng.uniform(19.5, 25.0, n_gal)
    hlr = np.clip(rng.lognormal(np.log(0.45), 0.35, n_gal), 0.18, 1.3)
    e_int = np.clip(rng.normal(0.0, 0.22, (n_gal, 2)), -0.65, 0.65)
    gamma = rng.normal(0.0, 0.04, (n_gal, 2))
    cat = {
        "ra": ra.astype(np.float64), "dec": dec.astype(np.float64), "mag": mag.astype(np.float64),
        "hlr": hlr.astype(np.float64), "e_int": e_int.astype(np.float64), "gamma": gamma.astype(np.float64),
        "kappa": np.zeros(n_gal, dtype=np.float64),
    }
    nb = transfer.neighbour_features(ra, dec, mag, ra, dec, mag, radius_arcsec=5.0, exclude_arcsec=1e-4)
    cat.update({k: v.astype(np.float64) for k, v in nb.items()})
    return cat


def _concat_dicts(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}


def _run_tiles(
    n_tiles: int, n_per_tile: int, *, nx: int, seed_offset: int, rng: np.random.Generator
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    truth_parts, cond_parts, ora_parts = [], [], []
    for i in range(n_tiles):
        noise_var = float(rng.uniform(15.0, 75.0))
        psf_fwhm = float(rng.uniform(0.55, 0.90))
        depth = _point_source_depth_5sig(noise_var, psf_fwhm)
        survey, wcs = _make_tile_survey(
            f"tile_{seed_offset}_{i}", nx=nx, ny=nx, ra0=150.0 + 0.1 * i, dec0=2.0, noise_var=noise_var, psf_fwhm=psf_fwhm
        )
        cat = _sample_tile_catalog(wcs, nx, nx, n_per_tile, rng)
        c_hat = pixels.observe(cat, {"survey": survey, "band": BAND_R, "coadd": "python", "measure": "sep"}, seed=seed_offset + i)
        truth_parts.append(cat)
        cond_parts.append({"depth": np.full(n_per_tile, depth), "psf_fwhm": np.full(n_per_tile, psf_fwhm)})
        ora_parts.append(c_hat)
    return _concat_dicts(truth_parts), _concat_dicts(cond_parts), _concat_dicts(ora_parts)


def _run_ring_pair_arms(
    n_tiles: int, n_per_tile: int, *, seed_offset: int, rng: np.random.Generator
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Run noise-cancelling 90-degree-rotated sheared pairs (`1p`, `1m`, `2p`, `2m`) with shared noise seeds."""
    arm_shears = {
        "1p": np.array([SHEAR_STEP, 0.0]), "1m": np.array([-SHEAR_STEP, 0.0]),
        "2p": np.array([0.0, SHEAR_STEP]), "2m": np.array([0.0, -SHEAR_STEP]),
    }
    truth_parts, cond_parts = [], []
    arm_parts: dict[str, list[dict[str, np.ndarray]]] = {k: [] for k in arm_shears}

    for i in range(n_tiles):
        noise_var = float(rng.uniform(15.0, 75.0))
        psf_fwhm = float(rng.uniform(0.55, 0.90))
        depth = _point_source_depth_5sig(noise_var, psf_fwhm)
        survey, wcs = _make_tile_survey(
            f"arm_{seed_offset}_{i}", nx=512, ny=512, ra0=160.0 + 0.1 * i, dec0=2.0, noise_var=noise_var, psf_fwhm=psf_fwhm
        )
        base = _sample_tile_catalog(wcs, 512, 512, n_per_tile, rng)
        for rot, sign in enumerate((1.0, -1.0)):
            c_rot = {**base, "e_int": sign * base["e_int"]}
            truth_parts.append(c_rot)
            cond_parts.append({"depth": np.full(n_per_tile, depth), "psf_fwhm": np.full(n_per_tile, psf_fwhm)})
            tile_seed = seed_offset + 2 * i + rot
            for name, gvec in arm_shears.items():
                c_arm = {**c_rot, "gamma": np.broadcast_to(gvec, (n_per_tile, 2)).copy()}
                arm_parts[name].append(
                    pixels.observe(c_arm, {"survey": survey, "band": BAND_R, "coadd": "python", "measure": "sep"}, seed=tile_seed)
                )

    return _concat_dicts(truth_parts), _concat_dicts(cond_parts), {k: _concat_dicts(v) for k, v in arm_parts.items()}


def _run_healpix_clustered_holdout(
    rng: np.random.Generator, *, nside: int = 32, lmax: int = 64, n_pix: int = 100, mean_per_tile: float = 40.0
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Render synthetic tiles centered on `n_pix` curved-sky HEALPix pixels modulated by a lognormal density field."""
    base = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = 12 * nside * nside
    ells = np.arange(lmax + 1, dtype=np.float64)
    cl_in = np.where(ells >= 2, 1.2e-2 * (np.maximum(ells, 1.0) / 10.0) ** (-1.1) * np.exp(-0.5 * (ells / 40.0) ** 2), 0.0)
    ell_idx, m_idx = sht.alm_ell_m(lmax)
    z = np.where(m_idx == 0, rng.normal(size=len(ell_idx)), (rng.normal(size=len(ell_idx)) + 1j * rng.normal(size=len(ell_idx))) / np.sqrt(2.0))
    alm = jnp.asarray(z * np.sqrt(cl_in[ell_idx]))
    gfield = np.asarray(sht.alm2map(alm, nside=nside, lmax=lmax), dtype=np.float64)
    gfield = gfield / max(float(gfield.std()), 1e-6)

    ang = base.pix2ang(np.arange(npix, dtype=np.int64))
    pix_ra, pix_dec = np.degrees(ang[:, 1]), 90.0 - np.degrees(ang[:, 0])
    fp = np.flatnonzero((pix_ra >= 145.0) & (pix_ra <= 165.0) & (pix_dec >= -10.0) & (pix_dec <= 10.0))[:n_pix]
    dens = np.exp(0.75 * gfield[fp] - 0.5 * 0.75**2)
    counts = np.maximum(rng.poisson(mean_per_tile * dens / dens.mean()), 5)

    noise_var, psf_fwhm = 35.0, 0.70
    depth = _point_source_depth_5sig(noise_var, psf_fwhm)
    truth_parts, cond_parts, ora_parts = [], [], []
    for i, (pix_id, n_gal) in enumerate(zip(fp, counts)):
        survey, wcs = _make_tile_survey(
            f"hp_{pix_id}", nx=256, ny=256, ra0=float(pix_ra[pix_id]), dec0=float(pix_dec[pix_id]),
            noise_var=noise_var, psf_fwhm=psf_fwhm,
        )
        cat = _sample_tile_catalog(wcs, 256, 256, int(n_gal), rng, margin=20, clustered=False)
        c_hat = pixels.observe(
            cat, {"survey": survey, "band": BAND_R, "coadd": "python", "measure": "sep", "selection": {"mag": (None, 23.5)}},
            seed=7000 + i,
        )
        truth_parts.append(cat)
        cond_parts.append({"depth": np.full(int(n_gal), depth), "psf_fwhm": np.full(int(n_gal), psf_fwhm)})
        ora_parts.append(c_hat)
    return _concat_dicts(truth_parts), _concat_dicts(cond_parts), _concat_dicts(ora_parts)


def _legacy_poisson_residual(lam: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Uncoupled per-pixel Poisson draw for before/after CRN scatter comparison."""
    out = np.zeros(lam.shape, dtype=np.float64)
    pos = lam > 0.0
    if not np.any(pos):
        return out
    lam_pos = lam[pos]
    large = lam_pos > 1e8
    draws = np.empty_like(lam_pos)
    if np.any(~large):
        draws[~large] = rng.poisson(lam_pos[~large]).astype(np.float64)
    if np.any(large):
        draws[large] = lam_pos[large] + rng.normal(0.0, np.sqrt(lam_pos[large]))
    out[pos] = draws - lam_pos
    return out


def _apply_oracle_cut(
    arms: dict[str, dict[str, np.ndarray]], selection: dict[str, tuple[float | None, float | None]] | None
) -> dict[str, dict[str, np.ndarray]]:
    if not selection:
        return arms
    out = {}
    for name, a in arms.items():
        w = a["weight"].copy()
        for col, spec in selection.items():
            v = a[col]
            keep = np.isfinite(v)
            if spec[0] is not None:
                keep &= v >= float(spec[0])
            if spec[1] is not None:
                keep &= v <= float(spec[1])
            w = np.where(keep, w, 0.0)
        out[name] = {**a, "weight": w}
    return out


def _autodiff_total_response(
    c: dict[str, np.ndarray], cond: dict[str, object], latents: dict[str, jnp.ndarray]
) -> float:
    n = len(c["mag"])
    c_j = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in c.items()}

    def mean_e(g_vec: jnp.ndarray) -> jnp.ndarray:
        c_g = {**c_j, "gamma": jnp.broadcast_to(g_vec, (n, 2))}
        out = emulated.observe(c_g, cond, latents)
        w = out["weight"]
        return jnp.sum(w[:, None] * out["e"], axis=0) / jnp.sum(w)

    jac = np.asarray(jax.jacfwd(mean_e)(jnp.zeros(2, dtype=jnp.float64)))
    return float(0.5 * (jac[0, 0] + jac[1, 1]))


def main() -> None:
    t0 = time.time()

    # 0. Controlled before/after shot-noise CRN comparison on 4 ring-pair tiles (2,000 galaxies).
    orig_shot = injection._draw_poisson_residual
    injection._draw_poisson_residual = _legacy_poisson_residual
    _, _, ora_before = _run_ring_pair_arms(4, 250, seed_offset=2000, rng=np.random.default_rng(909))
    injection._draw_poisson_residual = orig_shot
    _, _, ora_after = _run_ring_pair_arms(4, 250, seed_offset=2000, rng=np.random.default_rng(909))
    sr_before = closure._paired_arm_response(ora_before, SHEAR_STEP)
    sr_after = closure._paired_arm_response(ora_after, SHEAR_STEP)

    def _pair_mad(arms: dict[str, dict[str, np.ndarray]]) -> float:
        ris = []
        for comp, (kp, km) in enumerate((("1p", "1m"), ("2p", "2m"))):
            ep, em = arms[kp]["e"][:, comp], arms[km]["e"][:, comp]
            both = np.isfinite(ep) & np.isfinite(em) & (arms[kp]["weight"] > 0) & (arms[km]["weight"] > 0)
            ris.append((ep[both] - em[both]) / (2.0 * SHEAR_STEP))
        ri = np.concatenate(ris)
        return float(1.4826 * np.median(np.abs(ri - np.median(ri))))

    mad_before, mad_after = _pair_mad(ora_before), _pair_mad(ora_after)
    print(
        f"Shot-noise CRN check (4 tiles): pair std {sr_before['pair_scatter']:.4f} -> {sr_after['pair_scatter']:.4f}, "
        f"pair MAD {mad_before:.4f} -> {mad_after:.4f}, R_gamma SE {sr_before['R_gamma_err']:.4f} -> {sr_after['R_gamma_err']:.4f}",
        flush=True,
    )

    # 1. Training tiles (32 x 250 = 8,000 galaxies) + 96 ring-pair shear-arm tiles (96 x 2 x 250 = 48,000 galaxies).
    n_arm_train, n_arm_test, n_arm_per_tile = 96, 60, 250
    c_tr, cond_tr, ora_tr = _run_tiles(32, 250, nx=512, seed_offset=100, rng=np.random.default_rng(2026))
    c_arm_tr, cond_arm_tr, ora_arm_tr = _run_ring_pair_arms(
        n_arm_train, n_arm_per_tile, seed_offset=5000, rng=np.random.default_rng(2027)
    )
    t_render = time.time() - t0
    sr_arm_tr = closure._paired_arm_response(ora_arm_tr, SHEAR_STEP)

    ok_pair_1 = (
        (ora_arm_tr["1p"]["p_det"] > 0.5) & (ora_arm_tr["1m"]["p_det"] > 0.5)
        & np.isfinite(ora_arm_tr["1p"]["e"][:, 0]) & np.isfinite(ora_arm_tr["1m"]["e"][:, 0])
    )
    ok_pair_2 = (
        (ora_arm_tr["2p"]["p_det"] > 0.5) & (ora_arm_tr["2m"]["p_det"] > 0.5)
        & np.isfinite(ora_arm_tr["2p"]["e"][:, 1]) & np.isfinite(ora_arm_tr["2m"]["e"][:, 1])
    )
    ok_arm_tr = ok_pair_1 | ok_pair_2
    print(
        f"Rendered {len(c_tr['mag'])} train galaxies ({int((ora_tr['p_det'] > 0.5).sum())} det) "
        f"and {int(ok_arm_tr.sum())} paired train shear-arm galaxies in {t_render:.1f} s "
        f"(train oracle R_g={sr_arm_tr['R_gamma']:.4f}+-{sr_arm_tr['R_gamma_err']:.4f}, "
        f"R_s={sr_arm_tr['R_sel']:+.4f}+-{sr_arm_tr['R_sel_err']:.4f})",
        flush=True,
    )

    # 2. Fit TransferModel layers on pixel-oracle outputs.
    t_fit0 = time.time()
    in_names = ("mag", "hlr", "depth", "psf_fwhm", "blend_flux", "blend_dmag", "blend_dist")
    inp_tr = {k: jnp.asarray(c_tr[k] if k in c_tr else cond_tr[k], dtype=jnp.float32) for k in in_names}
    inp_arm_all = {k: jnp.asarray(c_arm_tr[k] if k in c_arm_tr else cond_arm_tr[k], dtype=jnp.float32) for k in in_names}

    # Combine regular training tiles + 1p arm (one arm per galaxy keeps calibration rows independent).
    inp_comb = {k: jnp.concatenate([inp_tr[k], inp_arm_all[k]]) for k in in_names}
    det_tr = ora_tr["p_det"] > 0.5
    ok_sh_tr = det_tr & np.isfinite(ora_tr["e"][:, 0]) & np.isfinite(ora_tr["e"][:, 1])
    det_1p = ora_arm_tr["1p"]["p_det"] > 0.5
    ok_sh_1p = det_1p & np.isfinite(ora_arm_tr["1p"]["e"][:, 0]) & np.isfinite(ora_arm_tr["1p"]["e"][:, 1])
    det_comb = np.concatenate([det_tr, det_1p])
    sh_comb = np.concatenate([ok_sh_tr, ok_sh_1p])

    keys = jax.random.split(jax.random.key(0), 7)
    det_phot = transfer.fit_detection(inp_comb, jnp.asarray(det_comb), key=keys[0], hidden=(64, 64), steps=2500, batch_size=1024)
    det_shape_base = transfer.fit_detection(inp_comb, jnp.asarray(sh_comb), key=keys[1], hidden=(64, 64), steps=2500, batch_size=1024)

    # Include lensed ellipticity squared in measurement so photometric/SNR cuts follow shear.
    el_tr = transfer.lensed_ellipticity(c_tr["e_int"], c_tr["gamma"])
    el_1p = transfer.lensed_ellipticity(
        c_arm_tr["e_int"], np.broadcast_to(np.array([SHEAR_STEP, 0.0]), (len(c_arm_tr["mag"]), 2))
    )
    inp_meas_comb = {
        **inp_comb,
        "e_sq": jnp.concatenate([jnp.sum(el_tr ** 2, axis=-1), jnp.sum(el_1p ** 2, axis=-1)]).astype(jnp.float32),
    }
    out_comb = {k: np.concatenate([ora_tr[k], ora_arm_tr["1p"][k]]) for k in ("mag", "hlr", "snr")}
    ok_meas = det_comb & np.isfinite(out_comb["mag"]) & np.isfinite(out_comb["hlr"]) & np.isfinite(out_comb["snr"])
    meas_layer = transfer.fit_measurement(
        {k: v[ok_meas] for k, v in inp_meas_comb.items()},
        {k: jnp.asarray(out_comb[k][ok_meas], dtype=jnp.float32) for k in ("mag", "hlr", "snr")},
        key=keys[2], n_components=4, hidden=(64, 64), steps=3000, batch_size=1024,
    )

    shapes_layer = transfer.fit_shapes(
        {k: v[ok_sh_tr] for k, v in inp_tr.items()},
        jnp.asarray(c_tr["e_int"][ok_sh_tr], dtype=jnp.float32),
        jnp.broadcast_to(jnp.asarray(E_PSF, dtype=jnp.float32), (int(ok_sh_tr.sum()), 2)),
        jnp.asarray(ora_tr["e"][ok_sh_tr], dtype=jnp.float32),
        key=keys[3], hidden=(32, 32), steps=2000, batch_size=1024,
    )

    arm_inp_tr = {k: inp_arm_all[k][ok_arm_tr] for k in in_names}
    ep1 = np.where(ok_pair_1, ora_arm_tr["1p"]["e"][:, 0], np.nan)
    em1 = np.where(ok_pair_1, ora_arm_tr["1m"]["e"][:, 0], np.nan)
    ep2 = np.where(ok_pair_2, ora_arm_tr["2p"]["e"][:, 1], np.nan)
    em2 = np.where(ok_pair_2, ora_arm_tr["2m"]["e"][:, 1], np.nan)
    arm_ep_tr = jnp.asarray(np.column_stack([ep1[ok_arm_tr], ep2[ok_arm_tr]]), dtype=jnp.float32)
    arm_em_tr = jnp.asarray(np.column_stack([em1[ok_arm_tr], em2[ok_arm_tr]]), dtype=jnp.float32)
    resp_layer = transfer.fit_shear_response(
        arm_inp_tr, arm_ep_tr, arm_em_tr, step=SHEAR_STEP, key=keys[4],
        hidden=(16,), steps=1200, batch_size=512, weight_decay=3e-3,
    )

    # Calibrate ellipticity_slope of det_shape on the paired sheared arms so R_sel emerges by autodiff.
    sel_p_tr = np.column_stack([
        (ora_arm_tr["1p"]["p_det"] > 0.5) & np.isfinite(ora_arm_tr["1p"]["e"][:, 0]) & np.isfinite(ora_arm_tr["1p"]["e"][:, 1]),
        (ora_arm_tr["2p"]["p_det"] > 0.5) & np.isfinite(ora_arm_tr["2p"]["e"][:, 0]) & np.isfinite(ora_arm_tr["2p"]["e"][:, 1]),
    ])
    sel_m_tr = np.column_stack([
        (ora_arm_tr["1m"]["p_det"] > 0.5) & np.isfinite(ora_arm_tr["1m"]["e"][:, 0]) & np.isfinite(ora_arm_tr["1m"]["e"][:, 1]),
        (ora_arm_tr["2m"]["p_det"] > 0.5) & np.isfinite(ora_arm_tr["2m"]["e"][:, 0]) & np.isfinite(ora_arm_tr["2m"]["e"][:, 1]),
    ])
    ep_all_tr = np.column_stack([ora_arm_tr["1p"]["e"][:, 0], ora_arm_tr["2p"]["e"][:, 1]])
    em_all_tr = np.column_stack([ora_arm_tr["1m"]["e"][:, 0], ora_arm_tr["2m"]["e"][:, 1]])
    det_shape = transfer.fit_shear_selection(
        det_shape_base, shapes_layer, resp_layer, inp_arm_all,
        jnp.asarray(c_arm_tr["e_int"], dtype=jnp.float32),
        jnp.broadcast_to(jnp.asarray(E_PSF, dtype=jnp.float32), (len(c_arm_tr["mag"]), 2)),
        sel_p_tr, sel_m_tr, ep_all_tr, em_all_tr,
        step=SHEAR_STEP, key=keys[5], n_mc=32,
    )

    phot_model = transfer.TransferModel(det_phot, meas_layer)
    shear_model = transfer.TransferModel(det_shape, meas_layer, shapes_layer, resp_layer)
    t_fit = time.time() - t_fit0
    print(
        f"Fitted TransferModels in {t_fit:.1f} s "
        f"(ellipticity_slope={[round(float(x), 4) for x in det_shape.ellipticity_slope]})",
        flush=True,
    )

    # 3. Held-out multi-tile test (6 x 250 = 1,500 galaxies) for completeness, calibration, residuals, trends.
    c_te, cond_te, ora_te = _run_tiles(6, 250, nx=512, seed_offset=900, rng=np.random.default_rng(2028))
    cond_emu_te = {"transfer": phot_model, "e_psf": E_PSF, **cond_te}
    lat_te = emulated.draw_latents(jax.random.key(77), cond_emu_te, len(c_te["mag"]), dtype=jnp.float64)
    emu_te = {k: np.asarray(v) for k, v in emulated.observe(c_te, cond_emu_te, lat_te).items()}

    mag_edges = np.linspace(19.5, 25.0, 12)
    rep_multi = closure.closure(
        ora_te, emu_te,
        bins={"mag": mag_edges, "calibration": 10, "conditions": 6, "ell": 6},
        truth=c_te,
        conditions={"depth": cond_te["depth"], "psf_fwhm": cond_te["psf_fwhm"], "blend_flux": c_te["blend_flux"]},
    )

    # 4. Held-out noise-cancelling 90-degree-rotated shear pairs (60 x 2 x 250 = 30,000 galaxies; SE <= 0.01).
    c_arm_te, cond_arm_te, ora_arm_te = _run_ring_pair_arms(
        n_arm_test, n_arm_per_tile, seed_offset=8000, rng=np.random.default_rng(2029)
    )
    cond_emu_arm_base = {"transfer": shear_model, "e_psf": E_PSF, **cond_arm_te}
    lat_arm = emulated.draw_latents(jax.random.key(88), cond_emu_arm_base, len(c_arm_te["mag"]), dtype=jnp.float64)

    cut_specs: list[tuple[str, dict[str, tuple[float | None, float | None]] | None]] = [
        ("no_cut", None),
        ("mag_lt_23p5", {"mag": (None, 23.5)}),
        ("mag_lt_22p5", {"mag": (None, 22.5)}),
        ("snr_gt_15", {"snr": (15.0, None)}),
    ]
    shear_cuts: dict[str, dict[str, float | int]] = {}
    for cut_name, selection in cut_specs:
        ora_cut = _apply_oracle_cut(ora_arm_te, selection)
        cond_cut = cond_emu_arm_base if selection is None else {**cond_emu_arm_base, "selection": selection}
        emu_cut = {}
        for name, gvec in (("1p", [SHEAR_STEP, 0.0]), ("1m", [-SHEAR_STEP, 0.0]), ("2p", [0.0, SHEAR_STEP]), ("2m", [0.0, -SHEAR_STEP])):
            c_a = {**c_arm_te, "gamma": np.broadcast_to(np.asarray(gvec), (len(c_arm_te["mag"]), 2))}
            emu_cut[name] = {k: np.asarray(v) for k, v in emulated.observe(c_a, cond_cut, lat_arm).items()}
        sr_c = closure.closure(
            ora_cut["1p"], emu_cut["1p"], bins=6, truth=c_arm_te,
            oracle_arms=ora_cut, emulated_arms=emu_cut, shear_step=SHEAR_STEP,
        )["shear_response"]
        rt_ad = _autodiff_total_response(c_arm_te, cond_cut, lat_arm)
        ora_frac = float(np.mean([(ora_cut[k]["weight"] > 0) & np.isfinite(ora_cut[k]["e"][:, 0]) for k in ora_cut]))
        emu_frac = float(np.mean([emu_cut[k]["weight"].mean() for k in emu_cut]))
        se_t = math.hypot(sr_c["oracle_R_total_err"], sr_c["emulated_R_total_err"])
        se_g = math.hypot(sr_c["oracle_R_err"], sr_c["emulated_R_err"])
        se_s = math.hypot(sr_c["oracle_R_sel_err"], sr_c["emulated_R_sel_err"])
        se_t_all = math.hypot(se_t, sr_arm_tr["R_total_err"])
        se_g_all = math.hypot(se_g, sr_arm_tr["R_gamma_err"])
        se_s_all = math.hypot(se_s, sr_arm_tr["R_sel_err"])
        shear_cuts[cut_name] = {
            "n_both_oracle": int(sr_c["n_both_oracle"]),
            "oracle_selected_fraction": round(ora_frac, 4),
            "emulated_selected_fraction": round(emu_frac, 4),
            "oracle_pair_scatter": round(sr_c["oracle_pair_scatter"], 4),
            "oracle_R_total": round(sr_c["oracle_R_total"], 4),
            "oracle_R_total_err": round(sr_c["oracle_R_total_err"], 4),
            "emulated_R_total": round(sr_c["emulated_R_total"], 4),
            "emulated_R_total_err": round(sr_c["emulated_R_total_err"], 4),
            "emulated_R_total_autodiff": round(rt_ad, 4),
            "z_R_total": round((sr_c["emulated_R_total"] - sr_c["oracle_R_total"]) / se_t, 2),
            "z_R_total_with_train_err": round((sr_c["emulated_R_total"] - sr_c["oracle_R_total"]) / se_t_all, 2),
            "oracle_R_gamma": round(sr_c["oracle_R"], 4),
            "oracle_R_gamma_err": round(sr_c["oracle_R_err"], 4),
            "emulated_R_gamma": round(sr_c["emulated_R"], 4),
            "emulated_R_gamma_err": round(sr_c["emulated_R_err"], 4),
            "z_R_gamma": round((sr_c["emulated_R"] - sr_c["oracle_R"]) / se_g, 2),
            "z_R_gamma_with_train_err": round((sr_c["emulated_R"] - sr_c["oracle_R"]) / se_g_all, 2),
            "oracle_R_sel": round(sr_c["oracle_R_sel"], 4),
            "oracle_R_sel_err": round(sr_c["oracle_R_sel_err"], 4),
            "emulated_R_sel": round(sr_c["emulated_R_sel"], 4),
            "emulated_R_sel_err": round(sr_c["emulated_R_sel_err"], 4),
            "z_R_sel": round((sr_c["emulated_R_sel"] - sr_c["oracle_R_sel"]) / se_s, 2),
            "z_R_sel_with_train_err": round((sr_c["emulated_R_sel"] - sr_c["oracle_R_sel"]) / se_s_all, 2),
        }

    # 5. Held-out curved-sky HEALPix clustered footprint (100 tiles on nside=32, mag < 23.5).
    c_hp, cond_hp, ora_hp = _run_healpix_clustered_holdout(
        np.random.default_rng(2030), nside=32, lmax=64, n_pix=100, mean_per_tile=40.0
    )
    cond_emu_hp = {"transfer": phot_model, "e_psf": E_PSF, "selection": {"mag": (None, 23.5)}, **cond_hp}
    lat_hp = emulated.draw_latents(jax.random.key(99), cond_emu_hp, len(c_hp["mag"]), dtype=jnp.float64)
    emu_hp = {k: np.asarray(v) for k, v in emulated.observe(c_hp, cond_emu_hp, lat_hp).items()}
    rep_hp = closure.closure(ora_hp, emu_hp, bins={"mag": mag_edges, "calibration": 10, "ell": 5}, truth=c_hp, nside=32, lmax=64)

    aps = rep_hp["angular_power_spectrum"]
    summary = {
        "counts": {
            "train_galaxies": int(len(c_tr["mag"])),
            "train_detected": int(det_tr.sum()),
            "train_hsm_measured": int(ok_sh_tr.sum()),
            "train_shear_arm_galaxies": int(len(c_arm_tr["mag"])),
            "train_shear_arm_matched": int(ok_arm_tr.sum()),
            "test_multi_tile": int(len(c_te["mag"])),
            "test_shear_arm_galaxies": int(len(c_arm_te["mag"])),
            "test_shear_arm_matched": int(shear_cuts["no_cut"]["n_both_oracle"]),
            "test_healpix_clustered": int(len(c_hp["mag"])),
        },
        "timing_s": {
            "render_train": round(t_render, 2), "fit": round(t_fit, 2), "total": round(time.time() - t0, 2)
        },
        "crn_shot_noise_ablation": {
            "n_tiles": 4,
            "pair_scatter_before": round(sr_before["pair_scatter"], 4),
            "pair_scatter_after": round(sr_after["pair_scatter"], 4),
            "pair_mad_before": round(mad_before, 4),
            "pair_mad_after": round(mad_after, 4),
            "R_gamma_err_before": round(sr_before["R_gamma_err"], 4),
            "R_gamma_err_after": round(sr_after["R_gamma_err"], 4),
        },
        "completeness": {
            "oracle_fraction": round(rep_multi["completeness"]["oracle_fraction"], 4),
            "emulated_fraction": round(rep_multi["completeness"]["emulated_fraction"], 4),
            "max_abs_diff": round(rep_multi["completeness"]["max_abs_diff"], 4),
        },
        "calibration": {
            "auc": round(rep_multi["calibration"]["auc"], 4),
            "ece": round(rep_multi["calibration"]["ece"], 4),
            "brier": round(rep_multi["calibration"]["brier"], 4),
        },
        "residuals": {
            col: {
                "oracle_median": round(r["oracle_median"], 4),
                "emulated_median": round(r["emulated_median"], 4),
                "median_diff": round(r["median_diff"], 4),
                "oracle_width": round(r["oracle_width"], 4),
                "emulated_width": round(r["emulated_width"], 4),
                "width_rel_diff": round(r["width_rel_diff"], 4),
            }
            for col, r in rep_multi["residuals"].items()
        },
        "shear_response": {
            "shear_step": SHEAR_STEP,
            "train_oracle_R_total": round(sr_arm_tr["R_total"], 4),
            "train_oracle_R_total_err": round(sr_arm_tr["R_total_err"], 4),
            "train_oracle_R_gamma": round(sr_arm_tr["R_gamma"], 4),
            "train_oracle_R_gamma_err": round(sr_arm_tr["R_gamma_err"], 4),
            "train_oracle_R_sel": round(sr_arm_tr["R_sel"], 4),
            "train_oracle_R_sel_err": round(sr_arm_tr["R_sel_err"], 4),
            "ellipticity_slope": [round(float(x), 4) for x in det_shape.ellipticity_slope],
            "cuts": shear_cuts,
        },
        "condition_density_max_abs_diff": {
            k: round(v["max_abs_diff"], 4) for k, v in rep_multi["condition_density"].items()
        },
        "healpix_clustered_mag_lt_23p5": {
            "nside": aps["nside"],
            "oracle_selected_fraction": round(rep_hp["completeness"]["oracle_fraction"], 4),
            "emulated_selected_fraction": round(rep_hp["completeness"]["emulated_fraction"], 4),
            "clustered": aps["clustered"],
            "mean_cl_ratio": round(aps["mean_ratio"], 4),
            "r_corr_min": round(float(np.nanmin(aps["r_corr"])), 4),
            "r_corr_max": round(float(np.nanmax(aps["r_corr"])), 4),
        },
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
