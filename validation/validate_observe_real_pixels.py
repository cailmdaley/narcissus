"""Real-pixel oracle closure test: real SWarp + SExtractor vs `observe.emulated` and `python+sep`.

Runs `narcissus.observe.pixels.observe` with real external astronomy binaries
(`coadd="swarp"`, `measure="sextractor"` + GalSim HSM shapes):

1. Direct head-to-head comparison on `tests/fixtures/one_tile` (500 objects,
   3 overlapping MegaCam-like exposures with distinct zeropoints) across
   `python+sep`, `swarp+sep`, and `swarp+sextractor`.
2. Multi-exposure dithered synthetic tiles (3 dithered exposures per tile with
   distinct zeropoints, varying depth and seeing): trains a `TransferModel` on
   real `SWarp + SExtractor` outputs (including noise-cancelling 90-degree
   sheared ring-pairs with CRN shot noise), evaluates `observe.emulated` on
   held-out tiles and held-out sheared ring-pairs, and directly compares
   `swarp+sextractor` against `python+sep` on identical tiles and seeds.

Run inside the SWarp + SExtractor container on Nibi:
    python validation/validate_observe_real_pixels.py --workers 16
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import galsim
import jax
import jax.numpy as jnp
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from narcissus.contracts import (
    ExposureMetadata,
    ExposureTable,
    Spin2Convention,
    TruthCatalog,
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

jax.config.update("jax_enable_x64", True)

SCALE_ARCSEC = 0.187
ZP = 30.0
SHEAR_STEP = 0.03
E_PSF = np.array([0.015, -0.010], dtype=np.float64)
DITHERS_PX = ((0.0, 0.0), (5.3, -4.7), (-6.2, 5.8))
EXP_ZPS = (30.00, 29.95, 30.05)


def _point_source_depth_5sig(noise_var: float, psf_fwhm: float) -> float:
    sigma_px = (psf_fwhm / 2.35482) / SCALE_ARCSEC
    f_5sig_adu = 5.0 * np.sqrt(noise_var * 4.0 * np.pi * sigma_px**2)
    return float(ZP - 2.5 * np.log10(f_5sig_adu))


def _make_dithered_tile_survey(
    tile_id: str,
    *,
    nx: int,
    ny: int,
    ra0: float,
    dec0: float,
    noise_var: float,
    psf_fwhm: float,
    n_exp: int = 3,
) -> tuple[UnionsTileConditions, WCS]:
    """Build a multi-exposure dithered tile with distinct exposure zeropoints."""
    scale_deg = SCALE_ARCSEC / 3600.0
    tile_cards = [
        ("NAXIS", 2), ("NAXIS1", nx), ("NAXIS2", ny), ("EQUINOX", 2000.0), ("RADESYS", "ICRS"),
        ("CTYPE1", "RA---TAN"), ("CUNIT1", "deg"), ("CRVAL1", ra0), ("CRPIX1", 0.5 * (nx + 1)),
        ("CD1_1", -scale_deg), ("CD1_2", 0.0),
        ("CTYPE2", "DEC--TAN"), ("CUNIT2", "deg"), ("CRVAL2", dec0), ("CRPIX2", 0.5 * (ny + 1)),
        ("CD2_1", 0.0), ("CD2_2", scale_deg), ("PHOTZP", ZP),
    ]
    tile_hdr = fits.Header(tile_cards).tostring(sep="\n", endcard=False, padding=False)
    tile_wcs = WCS(fits.Header.fromstring(tile_hdr, sep="\n"))

    psf_sky = galsim.Moffat(beta=3.5, fwhm=psf_fwhm, flux=1.0).shear(g1=float(E_PSF[0]), g2=float(E_PSF[1]))
    eff = galsim.Convolve([psf_sky, galsim.Pixel(SCALE_ARCSEC)])
    stamp = eff.drawImage(nx=41, ny=41, scale=SCALE_ARCSEC, method="no_pixel", dtype=np.float64).array
    stamp /= stamp.sum()
    psf_model = PsfExModel(
        basis=stamp[None, :, :], poldeg1=0, polzero1=0.0, polscal1=1.0,
        polzero2=0.0, polscal2=1.0, psf_samp=1.0, accepted=50, chi2=1.0,
    )

    dithers = DITHERS_PX[:n_exp]
    zps = EXP_ZPS[:n_exp]
    hdrs, ra_mins, ra_maxs, dec_mins, dec_maxs = [], [], [], [], []
    models: dict[tuple[int, int], PsfExModel] = {}
    exp_ids = [1000 + k for k in range(n_exp)]

    for eid, (dx, dy), zp in zip(exp_ids, dithers, zps):
        c_ra, c_dec = tile_wcs.all_pix2world([[0.5 * (nx - 1) + dx, 0.5 * (ny - 1) + dy]], 0)[0]
        fscale = float(10.0 ** (-0.4 * (zp - ZP)))
        ecards = [
            ("NAXIS", 2), ("NAXIS1", nx), ("NAXIS2", ny), ("EQUINOX", 2000.0), ("RADESYS", "ICRS"),
            ("CTYPE1", "RA---TAN"), ("CUNIT1", "deg"), ("CRVAL1", float(c_ra)), ("CRPIX1", 0.5 * (nx + 1)),
            ("CD1_1", -scale_deg), ("CD1_2", 0.0),
            ("CTYPE2", "DEC--TAN"), ("CUNIT2", "deg"), ("CRVAL2", float(c_dec)), ("CRPIX2", 0.5 * (ny + 1)),
            ("CD2_1", 0.0), ("CD2_2", scale_deg),
            ("PHOTZP", zp), ("FSCALE", fscale), ("GAIN", 1.6), ("SATURATE", 50000.0),
        ]
        eh = fits.Header(ecards).tostring(sep="\n", endcard=False, padding=False)
        ew = WCS(fits.Header.fromstring(eh, sep="\n"))
        cc = ew.all_pix2world([[0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1]], 0)
        hdrs.append(eh)
        ra_mins.append(float(cc[:, 0].min()))
        ra_maxs.append(float(cc[:, 0].max()))
        dec_mins.append(float(cc[:, 1].min()))
        dec_maxs.append(float(cc[:, 1].max()))
        models[(eid, 0)] = psf_model

    exposures = ExposureTable.from_columns(
        {
            "exp_id": np.array(exp_ids, dtype=np.int64),
            "ccd_id": np.zeros(n_exp, dtype=np.int32),
            "band": [BAND_R] * n_exp,
            "ra_min": np.array(ra_mins), "ra_max": np.array(ra_maxs),
            "dec_min": np.array(dec_mins), "dec_max": np.array(dec_maxs),
            "wcs_header": hdrs,
            "naxis1": np.full(n_exp, nx, dtype=np.int32), "naxis2": np.full(n_exp, ny, dtype=np.int32),
            "pixel_scale": np.full(n_exp, SCALE_ARCSEC, dtype=np.float32),
            "trim_offset_x": np.full(n_exp, -float(OVERSCAN_X), dtype=np.float32),
            "trim_offset_y": np.zeros(n_exp, dtype=np.float32),
            "zeropoint": np.array(zps, dtype=np.float32),
            "exptime": np.full(n_exp, 300.0, dtype=np.float32),
            "sky_bg": np.full(n_exp, 200.0, dtype=np.float32),
            "noise_var": np.full(n_exp, noise_var * n_exp, dtype=np.float32),
            "gain": np.full(n_exp, 1.6, dtype=np.float32),
            "blank_sky_var_ratio": np.ones(n_exp, dtype=np.float32),
            "saturation_adu": np.full(n_exp, 50000.0, dtype=np.float32),
            "airmass": np.full(n_exp, 1.1, dtype=np.float32),
            "zenith_pa": np.zeros(n_exp, dtype=np.float32),
            "mjd": np.full(n_exp, 59000.0),
            "mask_flags": np.zeros(n_exp, dtype=np.int32),
            "image_path": [""] * n_exp, "weight_path": [""] * n_exp, "mask_path": [""] * n_exp, "noise_corr_path": [""] * n_exp,
            "amp_gains": [[1.6, 1.6]] * n_exp, "gain_is_empirical": np.zeros(n_exp, dtype=bool),
            "amp_split_x": np.full(n_exp, nx // 2, dtype=np.int32),
        },
        metadata=ExposureMetadata(spin2=Spin2Convention.IAU, seed_manifest={"shot_noise": 1, "background": 2}, survey="synthetic_dithered"),
    )
    psf_field = PsfExField(exposures=exposures, models=models)
    inst = InstrumentConfig(
        name="synthetic_cam", pixel_scale=SCALE_ARCSEC, bands=(BAND_R,), detection_bands=(BAND_R,), edge_buffer_px=0
    )
    return (
        UnionsTileConditions(
            tile_id=tile_id, tile_header=tile_hdr, tile_naxis1=nx, tile_naxis2=ny, tile_center=(ra0, dec0),
            exposure_ids=tuple(exp_ids), spin2=Spin2Convention.IAU, instrument=inst, exposures=exposures,
            psf_true=psf_field, psf_model=psf_field,
        ),
        tile_wcs,
    )


def _sample_tile_catalog(
    wcs: WCS, nx: int, ny: int, n_gal: int, rng: np.random.Generator, *, margin: int = 32
) -> dict[str, np.ndarray]:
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


def _worker_single_tile(task: tuple[int, int, int, int, str, str, bool]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    idx, n_per_tile, nx, seed_base, coadd_be, meas_be, also_py_sep = task
    rng = np.random.default_rng(seed_base + idx)
    noise_var = float(rng.uniform(15.0, 75.0))
    psf_fwhm = float(rng.uniform(0.55, 0.90))
    depth = _point_source_depth_5sig(noise_var, psf_fwhm)
    survey, wcs = _make_dithered_tile_survey(
        f"tile_{seed_base}_{idx}", nx=nx, ny=nx, ra0=150.0 + 0.1 * idx, dec0=2.0, noise_var=noise_var, psf_fwhm=psf_fwhm
    )
    cat = _sample_tile_catalog(wcs, nx, nx, n_per_tile, rng)
    cond_p = {"survey": survey, "band": BAND_R, "coadd": coadd_be, "measure": meas_be, "nthreads": 1}
    c_hat = pixels.observe(cat, cond_p, seed=seed_base + idx)
    c_hat_alt = (
        pixels.observe(cat, {"survey": survey, "band": BAND_R, "coadd": "python", "measure": "sep"}, seed=seed_base + idx)
        if also_py_sep
        else None
    )
    cond_row = {"depth": np.full(n_per_tile, depth), "psf_fwhm": np.full(n_per_tile, psf_fwhm)}
    return cat, cond_row, c_hat, c_hat_alt


def _worker_ring_pair_tile(task: tuple[int, int, int, str, str, bool]) -> tuple[list[dict[str, np.ndarray]], list[dict[str, np.ndarray]], dict[str, list[dict[str, np.ndarray]]], dict[str, list[dict[str, np.ndarray]]] | None]:
    idx, n_per_tile, seed_base, coadd_be, meas_be, also_py_sep = task
    rng = np.random.default_rng(seed_base + idx)
    noise_var = float(rng.uniform(15.0, 75.0))
    psf_fwhm = float(rng.uniform(0.55, 0.90))
    depth = _point_source_depth_5sig(noise_var, psf_fwhm)
    survey, wcs = _make_dithered_tile_survey(
        f"arm_{seed_base}_{idx}", nx=512, ny=512, ra0=160.0 + 0.1 * idx, dec0=2.0, noise_var=noise_var, psf_fwhm=psf_fwhm
    )
    base = _sample_tile_catalog(wcs, 512, 512, n_per_tile, rng)
    arm_shears = {
        "1p": np.array([SHEAR_STEP, 0.0]), "1m": np.array([-SHEAR_STEP, 0.0]),
        "2p": np.array([0.0, SHEAR_STEP]), "2m": np.array([0.0, -SHEAR_STEP]),
    }
    t_parts, c_parts = [], []
    arms: dict[str, list[dict[str, np.ndarray]]] = {k: [] for k in arm_shears}
    arms_alt: dict[str, list[dict[str, np.ndarray]]] | None = {k: [] for k in arm_shears} if also_py_sep else None

    for rot, sign in enumerate((1.0, -1.0)):
        c_rot = {**base, "e_int": sign * base["e_int"]}
        t_parts.append(c_rot)
        c_parts.append({"depth": np.full(n_per_tile, depth), "psf_fwhm": np.full(n_per_tile, psf_fwhm)})
        tile_seed = seed_base + 2 * idx + rot
        for name, gvec in arm_shears.items():
            c_arm = {**c_rot, "gamma": np.broadcast_to(gvec, (n_per_tile, 2)).copy()}
            arms[name].append(
                pixels.observe(c_arm, {"survey": survey, "band": BAND_R, "coadd": coadd_be, "measure": meas_be, "nthreads": 1}, seed=tile_seed)
            )
            if arms_alt is not None:
                arms_alt[name].append(
                    pixels.observe(c_arm, {"survey": survey, "band": BAND_R, "coadd": "python", "measure": "sep"}, seed=tile_seed)
                )
    return t_parts, c_parts, arms, arms_alt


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


def run_one_tile_fixture() -> dict[str, Any]:
    """Compare `python+sep`, `swarp+sep`, and `swarp+sextractor` on `tests/fixtures/one_tile`."""
    fix_dir = Path("tests/fixtures/one_tile")
    truth = TruthCatalog.read_parquet(fix_dir / "truth_catalog.parquet")
    exps = ExposureTable.read_parquet(fix_dir / "exposure_table.parquet")
    psf_sky = galsim.Moffat(beta=3.5, fwhm=0.70, flux=1.0)
    stamp = galsim.Convolve([psf_sky, galsim.Pixel(SCALE_ARCSEC)]).drawImage(
        nx=41, ny=41, scale=SCALE_ARCSEC, method="no_pixel", dtype=np.float64
    ).array
    stamp /= stamp.sum()
    pm = PsfExModel(
        basis=stamp[None, :, :], poldeg1=0, polzero1=0.0, polscal1=1.0,
        polzero2=0.0, polscal2=1.0, psf_samp=1.0, accepted=50, chi2=1.0,
    )
    models = {
        (int(exps.table["exp_id"][i].as_py()), int(exps.table["ccd_id"][i].as_py())): pm
        for i in range(len(exps))
    }
    psf_f = PsfExField(exposures=exps, models=models)
    inst = InstrumentConfig(name="megacam", pixel_scale=SCALE_ARCSEC, bands=(BAND_R,), detection_bands=(BAND_R,), edge_buffer_px=0)
    survey = UnionsTileConditions(
        tile_id="one_tile", tile_header=None, tile_naxis1=0, tile_naxis2=0, tile_center=(253.25, 24.85),
        exposure_ids=tuple(int(exps.table["exp_id"][i].as_py()) for i in range(len(exps))),
        spin2=Spin2Convention.IAU, instrument=inst, exposures=exps, psf_true=psf_f, psf_model=psf_f,
    )
    mag_true = 22.5 - 2.5 * np.log10(np.asarray(truth[f"flux_{BAND_R}"], dtype=np.float64))
    hlr_true = np.asarray(truth["hlr"], dtype=np.float64)
    is_gal = np.asarray(truth["object_type"]) == 0

    runs: dict[str, dict[str, Any]] = {}
    dets: dict[str, np.ndarray] = {}
    for label, extra in (
        ("python_sep", {"coadd": "python", "measure": "sep"}),
        ("swarp_sep", {"coadd": "swarp", "measure": "sep", "nthreads": 4}),
        ("swarp_sextractor", {"coadd": "swarp", "measure": "sextractor", "nthreads": 4}),
        ("swarp_sextractor_back_auto", {"coadd": "swarp", "measure": "sextractor", "nthreads": 4, "sex_params": {"BACK_TYPE": "AUTO"}}),
    ):
        t0 = time.perf_counter()
        out = pixels.observe(truth, {"survey": survey, "band": BAND_R, **extra}, seed=42)
        dt = time.perf_counter() - t0
        det = out["p_det"] > 0.5
        dets[label] = det
        dmag = out["mag"][det] - mag_true[det]
        med_dm = float(np.nanmedian(dmag))
        mad_dm = float(1.4826 * np.nanmedian(np.abs(dmag - med_dm)))
        gal_det = det & is_gal & np.isfinite(out["hlr"]) & np.isfinite(hlr_true)
        dhlr = out["hlr"][gal_det] - hlr_true[gal_det]
        ok_e = det & is_gal & np.isfinite(out["e"][:, 0]) & np.isfinite(out["e"][:, 1])
        r1 = float(np.corrcoef(np.asarray(truth["e1_int"])[ok_e], out["e"][ok_e, 0])[0, 1])
        r2 = float(np.corrcoef(np.asarray(truth["e2_int"])[ok_e], out["e"][ok_e, 1])[0, 1])
        runs[label] = {
            "wall_s": round(dt, 2),
            "n_detected": int(det.sum()),
            "n_hsm_galaxies": int(ok_e.sum()),
            "mag_median_resid": round(med_dm, 4),
            "mag_mad": round(mad_dm, 4),
            "hlr_median_resid": round(float(np.nanmedian(dhlr)), 4),
            "snr_median": round(float(np.nanmedian(out["snr"][det])), 2),
            "r_e1": round(r1, 4),
            "r_e2": round(r2, 4),
        }
        print(
            f"one_tile {label:26s} ({dt:5.2f}s) | det={det.sum():3d}/500 hsm={ok_e.sum():3d} | "
            f"dmag={med_dm:+.4f} (MAD={mad_dm:.4f}) | r(e1)={r1:.4f} r(e2)={r2:.4f}",
            flush=True,
        )

    both = dets["python_sep"] & dets["swarp_sextractor"]
    union = dets["python_sep"] | dets["swarp_sextractor"]
    runs["overlap_swarp_sex_vs_python_sep"] = {
        "n_both": int(both.sum()),
        "n_union": int(union.sum()),
        "jaccard": round(float(both.sum() / max(int(union.sum()), 1)), 4),
    }
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--n-train-tiles", type=int, default=24)
    parser.add_argument("--n-test-tiles", type=int, default=12)
    parser.add_argument("--n-arm-train-tiles", type=int, default=48)
    parser.add_argument("--n-arm-test-tiles", type=int, default=32)
    parser.add_argument("--n-per-tile", type=int, default=250)
    parser.add_argument("--out-json", type=Path, default=Path("validation/results/observe_real_pixels.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()

    # 1. Fixture one_tile benchmark (real SWarp + SExtractor vs python + sep)
    one_tile_res = run_one_tile_fixture()

    # 2. Multi-exposure dithered training tiles + ring-pair shear arms using REAL SWarp + SExtractor
    t_r0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        train_res = list(
            pool.map(
                _worker_single_tile,
                [(i, args.n_per_tile, 512, 1000, "swarp", "sextractor", False) for i in range(args.n_train_tiles)],
            )
        )
        arm_train_res = list(
            pool.map(
                _worker_ring_pair_tile,
                [(i, args.n_per_tile, 5000, "swarp", "sextractor", False) for i in range(args.n_arm_train_tiles)],
            )
        )
        test_res = list(
            pool.map(
                _worker_single_tile,
                [(i, args.n_per_tile, 512, 9000, "swarp", "sextractor", True) for i in range(args.n_test_tiles)],
            )
        )
        arm_test_res = list(
            pool.map(
                _worker_ring_pair_tile,
                [(i, args.n_per_tile, 15000, "swarp", "sextractor", True) for i in range(args.n_arm_test_tiles)],
            )
        )
    t_render = time.perf_counter() - t_r0

    c_tr = _concat_dicts([r[0] for r in train_res])
    cond_tr = _concat_dicts([r[1] for r in train_res])
    ora_tr = _concat_dicts([r[2] for r in train_res])

    c_arm_tr = _concat_dicts([p for r in arm_train_res for p in r[0]])
    cond_arm_tr = _concat_dicts([p for r in arm_train_res for p in r[1]])
    ora_arm_tr = {k: _concat_dicts([p for r in arm_train_res for p in r[2][k]]) for k in ("1p", "1m", "2p", "2m")}

    c_te = _concat_dicts([r[0] for r in test_res])
    cond_te = _concat_dicts([r[1] for r in test_res])
    ora_te = _concat_dicts([r[2] for r in test_res])
    pysep_te = _concat_dicts([r[3] for r in test_res if r[3] is not None])

    c_arm_te = _concat_dicts([p for r in arm_test_res for p in r[0]])
    cond_arm_te = _concat_dicts([p for r in arm_test_res for p in r[1]])
    ora_arm_te = {k: _concat_dicts([p for r in arm_test_res for p in r[2][k]]) for k in ("1p", "1m", "2p", "2m")}
    pysep_arm_te = {k: _concat_dicts([p for r in arm_test_res for p in r[3][k]]) for k in ("1p", "1m", "2p", "2m")}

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
        f"Rendered real SWarp+SExtractor tiles in {t_render:.1f}s | "
        f"train={len(c_tr['mag'])} ({int((ora_tr['p_det']>0.5).sum())} det), "
        f"train_arms={len(c_arm_tr['mag'])} ({int(ok_arm_tr.sum())} matched) | "
        f"train R_g={sr_arm_tr['R_gamma']:.4f}+/-{sr_arm_tr['R_gamma_err']:.4f}, "
        f"R_s={sr_arm_tr['R_sel']:+.4f}+/-{sr_arm_tr['R_sel_err']:.4f}",
        flush=True,
    )

    # 3. Fit TransferModel to REAL SWarp + SExtractor outputs
    t_fit0 = time.perf_counter()
    in_names = ("mag", "hlr", "depth", "psf_fwhm", "blend_flux", "blend_dmag", "blend_dist")
    inp_tr = {k: jnp.asarray(c_tr[k] if k in c_tr else cond_tr[k], dtype=jnp.float32) for k in in_names}
    inp_arm_all = {k: jnp.asarray(c_arm_tr[k] if k in c_arm_tr else cond_arm_tr[k], dtype=jnp.float32) for k in in_names}
    inp_comb = {k: jnp.concatenate([inp_tr[k], inp_arm_all[k]]) for k in in_names}

    det_tr = ora_tr["p_det"] > 0.5
    ok_sh_tr = det_tr & np.isfinite(ora_tr["e"][:, 0]) & np.isfinite(ora_tr["e"][:, 1])
    det_1p = ora_arm_tr["1p"]["p_det"] > 0.5
    ok_sh_1p = det_1p & np.isfinite(ora_arm_tr["1p"]["e"][:, 0]) & np.isfinite(ora_arm_tr["1p"]["e"][:, 1])
    det_comb = np.concatenate([det_tr, det_1p])
    sh_comb = np.concatenate([ok_sh_tr, ok_sh_1p])

    keys = jax.random.split(jax.random.key(0), 6)
    det_phot = transfer.fit_detection(inp_comb, jnp.asarray(det_comb), key=keys[0], hidden=(64, 64), steps=2500, batch_size=1024)
    det_shape_base = transfer.fit_detection(inp_comb, jnp.asarray(sh_comb), key=keys[1], hidden=(64, 64), steps=2500, batch_size=1024)

    el_tr = transfer.lensed_ellipticity(c_tr["e_int"], c_tr["gamma"])
    el_1p = transfer.lensed_ellipticity(
        c_arm_tr["e_int"], np.broadcast_to(np.array([SHEAR_STEP, 0.0]), (len(c_arm_tr["mag"]), 2))
    )
    inp_meas_comb = {
        **inp_comb,
        "e_sq": jnp.concatenate([jnp.sum(el_tr**2, axis=-1), jnp.sum(el_1p**2, axis=-1)]).astype(jnp.float32),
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
    t_fit = time.perf_counter() - t_fit0
    print(f"Fitted TransferModels on real SWarp+SExtractor in {t_fit:.1f}s", flush=True)

    # 4. Held-out multi-tile closure (real SWarp+SExtractor vs emulated, and vs python+sep)
    cond_emu_te = {"transfer": phot_model, "e_psf": E_PSF, **cond_te}
    lat_te = emulated.draw_latents(jax.random.key(77), cond_emu_te, len(c_te["mag"]), dtype=jnp.float64)
    emu_te = {k: np.asarray(v) for k, v in emulated.observe(c_te, cond_emu_te, lat_te).items()}

    mag_edges = np.linspace(19.5, 25.0, 12)
    rep_swarp_emu = closure.closure(
        ora_te, emu_te,
        bins={"mag": mag_edges, "calibration": 10, "conditions": 6, "ell": 6},
        truth=c_te,
        conditions={"depth": cond_te["depth"], "psf_fwhm": cond_te["psf_fwhm"], "blend_flux": c_te["blend_flux"]},
    )
    rep_swarp_vs_pysep = closure.closure(
        ora_te, pysep_te,
        bins={"mag": mag_edges, "calibration": 10, "conditions": 6, "ell": 6},
        truth=c_te,
        conditions={"depth": cond_te["depth"], "psf_fwhm": cond_te["psf_fwhm"], "blend_flux": c_te["blend_flux"]},
    )

    # 5. Held-out shear response across cuts (SWarp+SExtractor vs Emulated vs Python+SEP)
    cond_emu_arm_base = {"transfer": shear_model, "e_psf": E_PSF, **cond_arm_te}
    lat_arm = emulated.draw_latents(jax.random.key(88), cond_emu_arm_base, len(c_arm_te["mag"]), dtype=jnp.float64)

    cut_specs: list[tuple[str, dict[str, tuple[float | None, float | None]] | None]] = [
        ("no_cut", None),
        ("mag_lt_23p5", {"mag": (None, 23.5)}),
        ("mag_lt_22p5", {"mag": (None, 22.5)}),
        ("snr_gt_15", {"snr": (15.0, None)}),
    ]
    shear_cuts: dict[str, Any] = {}
    for cut_name, selection in cut_specs:
        ora_cut = _apply_oracle_cut(ora_arm_te, selection)
        pysep_cut = _apply_oracle_cut(pysep_arm_te, selection)
        cond_cut = cond_emu_arm_base if selection is None else {**cond_emu_arm_base, "selection": selection}
        emu_cut = {}
        for name, gvec in (("1p", [SHEAR_STEP, 0.0]), ("1m", [-SHEAR_STEP, 0.0]), ("2p", [0.0, SHEAR_STEP]), ("2m", [0.0, -SHEAR_STEP])):
            c_a = {**c_arm_te, "gamma": np.broadcast_to(np.asarray(gvec), (len(c_arm_te["mag"]), 2))}
            emu_cut[name] = {k: np.asarray(v) for k, v in emulated.observe(c_a, cond_cut, lat_arm).items()}
        sr_c = closure.closure(
            ora_cut["1p"], emu_cut["1p"], bins=6, truth=c_arm_te,
            oracle_arms=ora_cut, emulated_arms=emu_cut, shear_step=SHEAR_STEP,
        )["shear_response"]
        sr_py = closure._paired_arm_response(pysep_cut, SHEAR_STEP)
        rt_ad = _autodiff_total_response(c_arm_te, cond_cut, lat_arm)
        se_t = math.hypot(sr_c["oracle_R_total_err"], sr_c["emulated_R_total_err"])
        se_g = math.hypot(sr_c["oracle_R_err"], sr_c["emulated_R_err"])
        se_s = math.hypot(sr_c["oracle_R_sel_err"], sr_c["emulated_R_sel_err"])
        shear_cuts[cut_name] = {
            "n_both_swarp_sex": int(sr_c["n_both_oracle"]),
            "n_both_python_sep": int(sr_py["n_both"]),
            "swarp_sex_R_total": round(sr_c["oracle_R_total"], 4),
            "swarp_sex_R_total_err": round(sr_c["oracle_R_total_err"], 4),
            "emulated_R_total": round(sr_c["emulated_R_total"], 4),
            "emulated_R_total_err": round(sr_c["emulated_R_total_err"], 4),
            "emulated_R_total_autodiff": round(rt_ad, 4),
            "python_sep_R_total": round(sr_py["R_total"], 4),
            "python_sep_R_total_err": round(sr_py["R_total_err"], 4),
            "z_R_total": round((sr_c["emulated_R_total"] - sr_c["oracle_R_total"]) / se_t, 2),
            "swarp_sex_R_gamma": round(sr_c["oracle_R"], 4),
            "swarp_sex_R_gamma_err": round(sr_c["oracle_R_err"], 4),
            "emulated_R_gamma": round(sr_c["emulated_R"], 4),
            "emulated_R_gamma_err": round(sr_c["emulated_R_err"], 4),
            "python_sep_R_gamma": round(sr_py["R_gamma"], 4),
            "python_sep_R_gamma_err": round(sr_py["R_gamma_err"], 4),
            "z_R_gamma": round((sr_c["emulated_R"] - sr_c["oracle_R"]) / se_g, 2),
            "swarp_sex_R_sel": round(sr_c["oracle_R_sel"], 4),
            "swarp_sex_R_sel_err": round(sr_c["oracle_R_sel_err"], 4),
            "emulated_R_sel": round(sr_c["emulated_R_sel"], 4),
            "emulated_R_sel_err": round(sr_c["emulated_R_sel_err"], 4),
            "python_sep_R_sel": round(sr_py["R_sel"], 4),
            "python_sep_R_sel_err": round(sr_py["R_sel_err"], 4),
            "z_R_sel": round((sr_c["emulated_R_sel"] - sr_c["oracle_R_sel"]) / se_s, 2),
        }

    summary = {
        "one_tile_fixture": one_tile_res,
        "counts": {
            "n_exposures_per_tile": 3,
            "train_galaxies": int(len(c_tr["mag"])),
            "train_detected": int(det_tr.sum()),
            "train_hsm_measured": int(ok_sh_tr.sum()),
            "train_shear_arm_galaxies": int(len(c_arm_tr["mag"])),
            "train_shear_arm_matched": int(ok_arm_tr.sum()),
            "test_multi_tile": int(len(c_te["mag"])),
            "test_shear_arm_galaxies": int(len(c_arm_te["mag"])),
            "test_shear_arm_matched": int(shear_cuts["no_cut"]["n_both_swarp_sex"]),
        },
        "timing_s": {
            "render_all": round(t_render, 2),
            "fit": round(t_fit, 2),
            "total": round(time.perf_counter() - t0, 2),
        },
        "swarp_sex_vs_emulated": {
            "completeness": rep_swarp_emu["completeness"],
            "calibration": rep_swarp_emu["calibration"],
            "residuals": rep_swarp_emu["residuals"],
            "condition_density": rep_swarp_emu["condition_density"],
        },
        "swarp_sex_vs_python_sep": {
            "completeness": rep_swarp_vs_pysep["completeness"],
            "residuals": rep_swarp_vs_pysep["residuals"],
            "condition_density": rep_swarp_vs_pysep["condition_density"],
        },
        "shear_response": {
            "shear_step": SHEAR_STEP,
            "train_swarp_sex_R_total": round(sr_arm_tr["R_total"], 4),
            "train_swarp_sex_R_total_err": round(sr_arm_tr["R_total_err"], 4),
            "train_swarp_sex_R_gamma": round(sr_arm_tr["R_gamma"], 4),
            "train_swarp_sex_R_gamma_err": round(sr_arm_tr["R_gamma_err"], 4),
            "train_swarp_sex_R_sel": round(sr_arm_tr["R_sel"], 4),
            "train_swarp_sex_R_sel_err": round(sr_arm_tr["R_sel_err"], 4),
            "ellipticity_slope": [round(float(x), 4) for x in det_shape.ellipticity_slope],
            "cuts": shear_cuts,
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== Real-Pixel Closure Summary ===")
    print(json.dumps({
        "one_tile_fixture": one_tile_res,
        "counts": summary["counts"],
        "timing_s": summary["timing_s"],
        "completeness_swarp_vs_emu": {
            k: rep_swarp_emu["completeness"][k] for k in ("oracle_fraction", "emulated_fraction", "max_abs_diff")
        },
        "completeness_swarp_vs_pysep": {
            k: rep_swarp_vs_pysep["completeness"][k] for k in ("oracle_fraction", "emulated_fraction", "max_abs_diff")
        },
        "calibration": {k: rep_swarp_emu["calibration"][k] for k in ("auc", "ece", "brier")},
        "residuals_swarp_vs_emu": rep_swarp_emu["residuals"],
        "residuals_swarp_vs_pysep": rep_swarp_vs_pysep["residuals"],
        "shear_response": summary["shear_response"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
