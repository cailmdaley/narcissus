#!/usr/bin/env python3
"""River 1 Wave 23: End-to-end real SWarp + SExtractor pixels.observe closure
of the unified UNIONS v2.2+ decoupled genshear stack (`gs_0.4_smooth`) vs
`mcal_0.707` on `narcissus` `d9ea834`.

Runs paired 90-deg CRN synthetic Euclid DR1 galaxies (`S1-S4`) injected into
real UNIONS MegaCam single-exposure frames (`g2-253-246`, tile `253.246` +
4 diverse seeing/depth tiles, `n_exp = 3-5`) through REAL `SWarp 2.41.5`
Lanczos-3 coaddition and REAL `Source Extractor 2.25.0` detection,
segmentation, DES-style noise-replaced uberseg, and `BACK_SIZE = 64/128/256`
background subtraction.

Hard Blinding Wall & Euclid DR1-Only: strictly synthetic/injected Euclid DR1
galaxies into real UNIONS MegaCam backgrounds/PSFs + real SWarp/SExtractor +
mock Fisher forecasts. ZERO real UNIONS galaxy shear, ZERO unblinded
cosmology, ZERO Euclid Q1.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.observe.unions_real_pixel_v22_closure import (
    ARM_LABELS,
    ARMS_ORDERED,
    BACK_SIZE_LADDER,
    ESTIMATORS,
    PIXEL_SCALE_NOMINAL,
    TOMO_BINS,
    UNIONS_AREA_DEG2,
    UNIONS_C_BUDGET,
    UNIONS_DS8_BUDGET,
    UNIONS_M_BUDGET,
    W18_RECIPE_B_SCATTER_ARCSEC,
    build_des_noise_replaced_uberseg_cutout,
    compute_exact_coadd_psf_stamp,
    compute_paired_crn_real_pixel_metrics,
    decompose_pipeline_residuals,
    ensure_galsim_compat,
    extract_subtile_conditions,
    propagate_real_pixel_to_unions_fisher,
)

# ---------------------------------------------------------------------------
# Cluster paths & configuration
# ---------------------------------------------------------------------------
SWARP_BIN = Path("/scratch/cdaley/blending-joint-m-nz/env/swarp/bin/swarp")
SEX_CONTAINER = Path("/project/6001537/cdaley/sp/containers/shapepipe-develop-240b37e4.sif")
G2_STAGING_DIR = Path("/scratch/cdaley/blending-joint-m-nz/staging/g2-253-246")
EXP_PSF_DIR = Path("/scratch/cdaley/blending-joint-m-nz/inputs/exp_psf")
BURST9_DR1_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")

OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w23_real_pixel_swarp_sextractor_summary.json")
FIG_DECOMP = Path("/project/6001537/cmurray/holiday_watershed/figures/r1_w23_real_pixel_swarp_sextractor_decomposition.png")
FIG_BUDGET = Path("/project/6001537/cmurray/holiday_watershed/figures/r1_w23_real_pixel_v22_budget_and_fisher_closure.png")

# 5 diverse real UNIONS multi-exposure MegaCam tiles spanning seeing & depth
TARGET_TILES: tuple[str, ...] = ("253.246", "249.251", "248.250", "250.246", "247.247")
PATCH_OFFSETS_DEG: tuple[tuple[float, float, int], ...] = (
    (-0.10, -0.10, 3),
    (+0.10, -0.10, 4),
    (-0.10, +0.10, 4),
    (+0.10, +0.10, 5),
)

PATCH_SIZE = 1024
STAMP_SIZE = 51
G_TRUE = 0.02
ZP_COADD = 30.0
MATCH_RADIUS_PX = 4.0


def log(msg: str, t0: float) -> None:
    print(f"[r1w23 {time.time() - t0:7.1f}s] {msg}", flush=True)


def _probe_binary_versions() -> dict[str, str]:
    swarp_ver = subprocess.check_output([str(SWARP_BIN), "--version"], text=True, stderr=subprocess.STDOUT).strip()
    apptainer = shutil.which("apptainer") or shutil.which("singularity") or "apptainer"
    sex_ver = subprocess.check_output(
        [apptainer, "exec", str(SEX_CONTAINER), "source-extractor", "--version"],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()
    return {
        "swarp_bin": str(SWARP_BIN),
        "swarp_version": swarp_ver.splitlines()[0],
        "sextractor_container": str(SEX_CONTAINER),
        "sextractor_version": sex_ver.splitlines()[0],
    }


def _load_dr1_morphology() -> dict[str, dict[str, np.ndarray]]:
    d = np.load(BURST9_DR1_NPZ)
    out: dict[str, dict[str, np.ndarray]] = {}
    for b in TOMO_BINS:
        hlr = np.clip(np.asarray(d[f"dr1_{b}_hlr"], dtype=np.float64), 0.14, 1.50)
        n_s = np.clip(np.asarray(d[f"dr1_{b}_n"], dtype=np.float64), 0.60, 4.00)
        e_abs = np.clip(np.asarray(d[f"dr1_{b}_e"], dtype=np.float64), 0.0, 0.70)
        snr = np.clip(np.asarray(d[f"dr1_{b}_snr"], dtype=np.float64), 15.0, 140.0)
        ok = np.isfinite(hlr) & np.isfinite(n_s) & np.isfinite(e_abs) & np.isfinite(snr)
        out[b] = {"hlr": hlr[ok], "n": n_s[ok], "e": e_abs[ok], "snr": snr[ok]}
    return out


def _resize_psf_stamp(stamp: np.ndarray, size: int = STAMP_SIZE) -> np.ndarray:
    """Center-pad or center-crop a 2D PSF stamp to (size, size) and normalize to unit sum."""
    arr = np.asarray(stamp, dtype=np.float64)
    ny, nx = arr.shape
    out = np.zeros((size, size), dtype=np.float64)
    cy_in, cx_in = ny // 2, nx // 2
    cy_out, cx_out = size // 2, size // 2
    hy = min(cy_in, cy_out)
    hx = min(cx_in, cx_out)
    out[cy_out - hy : cy_out + hy + 1, cx_out - hx : cx_out + hx + 1] = arr[
        cy_in - hy : cy_in + hy + 1, cx_in - hx : cx_in + hx + 1
    ]
    s = float(np.sum(out))
    return out / s if s > 0.0 else out


def _estimate_psf_fwhm_arcsec(psf_stamp: np.ndarray, scale: float) -> float:
    """Quick second-moment FWHM estimate of a unit-sum PSF stamp."""
    n = psf_stamp.shape[0]
    c = 0.5 * (n - 1)
    yy, xx = np.mgrid[0:n, 0:n]
    p = np.maximum(psf_stamp, 0.0)
    s = float(np.sum(p))
    if s <= 0.0:
        return 0.70
    p /= s
    r2 = float(np.sum(p * ((xx - c) ** 2 + (yy - c) ** 2)))
    sigma_arcsec = math.sqrt(max(0.5 * r2, 1e-4)) * scale
    return float(2.3548200450309493 * sigma_arcsec)


def _extract_plain_cutout(image: np.ndarray, cx: float, cy: float, size: int = STAMP_SIZE) -> np.ndarray:
    ny, nx = image.shape
    half = size // 2
    ix0, iy0 = int(round(cx)), int(round(cy))
    out = np.zeros((size, size), dtype=np.float64)
    y0, y1 = max(0, iy0 - half), min(ny, iy0 + half + 1)
    x0, x1 = max(0, ix0 - half), min(nx, ix0 + half + 1)
    if y1 > y0 and x1 > x0:
        dy0 = y0 - (iy0 - half)
        dx0 = x0 - (ix0 - half)
        out[dy0 : dy0 + (y1 - y0), dx0 : dx0 + (x1 - x0)] = image[y0:y1, x0:x1]
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _run_gs_batch(
    imgs: np.ndarray,
    psfs: np.ndarray,
    centres: np.ndarray,
    sigma_sky: np.ndarray,
    seeds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run decoupled `gs_0.4_smooth` on a batch of cutouts."""
    from genshear.api import Config as GsConfig, measure as gs_measure
    from genshear.interface import StampBatch
    from genshear.selection import Selection as GsSelection

    n_obj = len(imgs)
    jacs = np.zeros((n_obj, 2, 2), dtype=np.float64)
    jacs[:, 0, 0] = PIXEL_SCALE_NOMINAL
    jacs[:, 1, 1] = PIXEL_SCALE_NOMINAL
    mks = np.zeros((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=bool)
    batch = StampBatch(
        images=imgs.astype(np.float32),
        masks=mks,
        psfs=psfs.astype(np.float32),
        jacobians=jacs,
        centres=centres.astype(np.float64),
        sigma=sigma_sky.astype(np.float64),
        obj_start=np.arange(n_obj + 1, dtype=np.int64),
        seed=seeds.astype(np.uint64),
        object_id=np.arange(1, n_obj + 1, dtype=np.int64),
    )
    cfg = GsConfig(
        estimator="moments",
        selection=GsSelection(snr=(12.5, 500.0), size=(0.40, 9.0), delta=0.25),
        batch_size=256,
        epoch_budget=512,
    )
    est = gs_measure(batch, cfg)
    e1_raw = np.asarray(est.e[:, 0], dtype=np.float64)
    w = np.asarray(est.w, dtype=np.float64)
    rw11 = np.asarray(est.Rw[:, 0, 0], dtype=np.float64)
    flags = np.asarray(est.flags, dtype=np.int32)
    ok = (flags == 0) & np.isfinite(e1_raw) & np.isfinite(rw11) & np.isfinite(w) & (w > 0.0)
    # In genshear, Rw = d(w * e)/dg, so passing e1_weighted = w * e1_raw, r11 = Rw11, w = 1 gives exact ratio-of-sums.
    return np.where(ok, w * e1_raw, np.nan), np.where(ok, rw11, np.nan), np.ones(n_obj, dtype=np.float64), ok


def _run_mcal_batch(
    imgs: np.ndarray,
    psfs: np.ndarray,
    centres: np.ndarray,
    sigma_sky: np.ndarray,
    seeds: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run ShapePipe-style `mcal_0.707` (`ngmix.metacal.MetacalBootstrapper`) on a batch of cutouts."""
    import ngmix
    import ngmix.metacal

    n_obj = len(imgs)
    c_psf = 0.5 * (STAMP_SIZE - 1)
    p_jac = ngmix.DiagonalJacobian(row=c_psf, col=c_psf, scale=PIXEL_SCALE_NOMINAL)
    rng = np.random.RandomState(int(seeds[0] % (2**31 - 1)))
    g_prior = ngmix.priors.GPriorBA(sigma=0.25, rng=rng)
    t_prior = ngmix.priors.FlatPrior(-10.0, 1e6, rng=rng)
    f_prior = ngmix.priors.FlatPrior(-1e4, 1e10, rng=rng)
    c_prior = ngmix.priors.CenPrior(0.0, 0.0, 0.5, 0.5, rng=rng)
    prior = ngmix.joint_prior.PriorSimpleSep(c_prior, g_prior, t_prior, f_prior)
    psf_runner = ngmix.runners.PSFRunner(
        fitter=ngmix.fitting.Fitter(model="gauss"),
        guesser=ngmix.guessers.SimplePSFGuesser(rng=rng),
    )
    runner = ngmix.runners.Runner(
        fitter=ngmix.fitting.Fitter(model="gauss", prior=prior),
        guesser=ngmix.guessers.TPSFFluxAndPriorGuesser(rng=rng, T=0.2, prior=prior),
    )
    boot = ngmix.metacal.MetacalBootstrapper(
        runner=runner,
        psf_runner=psf_runner,
        rng=rng,
        psf="gauss",
        types=["noshear", "1p", "1m"],
        step=0.01,
        fixnoise=True,
    )

    e1_ns = np.full(n_obj, np.nan, dtype=np.float64)
    r11_gam = np.full(n_obj, np.nan, dtype=np.float64)
    sel_ns = np.zeros(n_obj, dtype=bool)
    sel_1p = np.zeros(n_obj, dtype=bool)
    sel_1m = np.zeros(n_obj, dtype=bool)

    for i in range(n_obj):
        sig = max(float(sigma_sky[i]), 1e-6)
        wt = np.full((STAMP_SIZE, STAMP_SIZE), 1.0 / (sig * sig), dtype=np.float64)
        # ngmix DiagonalJacobian(row=y, col=x)
        jac = ngmix.DiagonalJacobian(row=float(centres[i, 1]), col=float(centres[i, 0]), scale=PIXEL_SCALE_NOMINAL)
        psf_obs = ngmix.Observation(image=psfs[i].astype(np.float64), jacobian=p_jac)
        obs = ngmix.Observation(image=imgs[i].astype(np.float64), weight=wt, jacobian=jac, psf=psf_obs)
        try:
            res, _ = boot.go(obs)
        except Exception:
            continue
        ns = res.get("noshear", {})
        p1 = res.get("1p", {})
        m1 = res.get("1m", {})
        if ns.get("flags", 1) == 0 and p1.get("flags", 1) == 0 and m1.get("flags", 1) == 0:
            e1_ns[i] = float(ns["g"][0])
            r11_gam[i] = (float(p1["g"][0]) - float(m1["g"][0])) / 0.02

            def _pass(d: dict[str, Any]) -> bool:
                if d.get("flags", 1) != 0:
                    return False
                snr = float(d.get("s2n", 0.0))
                t_val = float(d.get("T", 0.0))
                t_psf = max(float(d.get("Tpsf", 0.2)), 1e-6)
                return (snr > 10.0) and (t_val / t_psf > 0.5) and (t_val < 10.0)

            sel_ns[i] = _pass(ns)
            sel_1p[i] = _pass(p1)
            sel_1m[i] = _pass(m1)

    # Compute per-batch metacal selection response R_sel_mcal = (<e1_ns>_{1p} - <e1_ns>_{1m}) / 0.02
    ok_1p = sel_1p & np.isfinite(e1_ns)
    ok_1m = sel_1m & np.isfinite(e1_ns)
    if np.any(ok_1p) and np.any(ok_1m):
        r_sel_mcal = (float(np.mean(e1_ns[ok_1p])) - float(np.mean(e1_ns[ok_1m]))) / 0.02
    else:
        r_sel_mcal = 0.0

    ok = sel_ns & np.isfinite(e1_ns) & np.isfinite(r11_gam)
    return {
        "e1": np.where(ok, e1_ns, np.nan),
        "r11": np.where(ok, r11_gam + r_sel_mcal, np.nan),
        "r11_gamma_only": np.where(ok, r11_gam, np.nan),
        "r_sel_mcal": float(r_sel_mcal),
        "w": np.ones(n_obj, dtype=np.float64),
        "ok": ok,
    }


def _build_ideal_stamp_batch(
    hlr: np.ndarray,
    n_sersic: np.ndarray,
    e1_int: np.ndarray,
    e2_int: np.ndarray,
    flux_adu: np.ndarray,
    psfs: np.ndarray,
    dx_sub: np.ndarray,
    dy_sub: np.ndarray,
    sigma_sky: float,
    g1_shear: float,
    crn_seed: int,
) -> np.ndarray:
    """Render ideal analytic stamp-level coadds matching River 1 Waves 18-22 baseline."""
    import galsim

    n_obj = len(hlr)
    imgs = np.zeros((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
    rng = np.random.default_rng(crn_seed)
    noise_cube = rng.normal(0.0, sigma_sky, size=(n_obj, STAMP_SIZE, STAMP_SIZE))
    for i in range(n_obj):
        psf_img = galsim.ImageD(np.ascontiguousarray(psfs[i], dtype=np.float64), scale=PIXEL_SCALE_NOMINAL)
        psf_obj = galsim.InterpolatedImage(psf_img, normalization="flux")
        gal = galsim.Sersic(n=float(n_sersic[i]), half_light_radius=float(hlr[i]), flux=float(flux_adu[i]))
        gal = gal.shear(g1=float(e1_int[i]), g2=float(e2_int[i]))
        gal = gal.shear(g1=float(g1_shear), g2=0.0)
        gal = gal.shift(dx=float(dx_sub[i]) * PIXEL_SCALE_NOMINAL, dy=float(dy_sub[i]) * PIXEL_SCALE_NOMINAL)
        conv = galsim.Convolve([gal, psf_obj])
        stamp = conv.drawImage(
            nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIXEL_SCALE_NOMINAL, method="no_pixel", dtype=np.float64
        ).array
        imgs[i] = stamp + noise_cube[i]
    return imgs


def _match_sextractor_detections(
    meas: Any,
    x_inj: np.ndarray,
    y_inj: np.ndarray,
    segmap: np.ndarray,
    match_radius_px: float = MATCH_RADIUS_PX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Match real SExtractor detections to injected pixel coordinates."""
    from scipy.spatial import cKDTree

    n_obj = len(x_inj)
    det = np.zeros(n_obj, dtype=bool)
    seg_ids = np.zeros(n_obj, dtype=np.int32)
    x_det = x_inj.copy()
    y_det = y_inj.copy()
    if len(meas) == 0:
        return det, seg_ids, x_det, y_det

    cols = set(meas.column_names)
    if "xwin_image" in cols and "ywin_image" in cols:
        xm = np.asarray(meas["xwin_image"], dtype=np.float64) - 1.0
        ym = np.asarray(meas["ywin_image"], dtype=np.float64) - 1.0
        bad = (~np.isfinite(xm)) | (~np.isfinite(ym))
        if np.any(bad) and "x_image" in cols:
            xm = np.where(bad, np.asarray(meas["x_image"], dtype=np.float64) - 1.0, xm)
            ym = np.where(bad, np.asarray(meas["y_image"], dtype=np.float64) - 1.0, ym)
    else:
        xm = np.asarray(meas["x_image"], dtype=np.float64) - 1.0
        ym = np.asarray(meas["y_image"], dtype=np.float64) - 1.0

    nums = (
        np.asarray(meas["number"], dtype=np.int32)
        if "number" in cols
        else np.arange(1, len(meas) + 1, dtype=np.int32)
    )
    ok_m = np.isfinite(xm) & np.isfinite(ym)
    if not np.any(ok_m):
        return det, seg_ids, x_det, y_det

    tree = cKDTree(np.column_stack([xm[ok_m], ym[ok_m]]))
    dists, idxs = tree.query(np.column_stack([x_inj, y_inj]), distance_upper_bound=float(match_radius_px))
    xm_ok, ym_ok, num_ok = xm[ok_m], ym[ok_m], nums[ok_m]
    ny, nx = segmap.shape
    for i in range(n_obj):
        if np.isfinite(dists[i]) and idxs[i] < len(xm_ok):
            det[i] = True
            j = int(idxs[i])
            x_det[i] = xm_ok[j]
            y_det[i] = ym_ok[j]
            # Prefer exact segmentation ID at matched pixel; fallback to SExtractor NUMBER
            iy = int(np.clip(round(ym_ok[j]), 0, ny - 1))
            ix = int(np.clip(round(xm_ok[j]), 0, nx - 1))
            sid = int(segmap[iy, ix])
            seg_ids[i] = sid if sid > 0 else int(num_ok[j])
    return det, seg_ids, x_det, y_det


def _process_single_patch(task: tuple[int, str, int, float, float, int, int, int, str]) -> dict[str, Any]:
    """Worker processing one real UNIONS multi-exposure patch through all 6 pipeline arms.

    Supports ``bg_mode="synthetic"`` (real MegaCam WCS, real PSFEx, real n_exp=3-5,
    real SWarp + real SExtractor with matched synthetic noise — zero unsheared real-sky
    neighbor dilution) and ``bg_mode="real"`` (real MegaCam single-exposure backgrounds
    with un-injected real-sky source catalog flagging ``isolated_real_sky`` r_real > 2.0").
    """
    ensure_galsim_compat()
    from astropy.io import fits
    from scipy.spatial import cKDTree
    from narcissus.contracts import BackgroundMode, TruthCatalog
    from narcissus.images import coaddition, injection
    from narcissus.measure import sextractor
    from narcissus.survey.surveys.unions_conditions import BAND_R, load_tile_conditions

    patch_idx, tile_id, sub_idx, dra_deg, ddec_deg, max_exp, n_pairs_per_bin, seed_base, bg_mode = task
    bg_enum = BackgroundMode.REAL if bg_mode == "real" else BackgroundMode.SYNTHETIC
    t0 = time.perf_counter()

    tmp_base = os.environ.get("SLURM_TMPDIR") or tempfile.gettempdir()
    with tempfile.TemporaryDirectory(prefix=f"r1w23_p{patch_idx:02d}_", dir=tmp_base) as tmp:
        tmp_p = Path(tmp)
        sim_root = tmp_p / "sim_root"
        (sim_root / "fields").mkdir(parents=True)
        os.symlink(str(G2_STAGING_DIR), str(sim_root / "fields" / "g2-253-246"))
        os.symlink(str(EXP_PSF_DIR), str(sim_root / "exp_psf"))

        # Load real UNIONS tile conditions & IQFINAL header
        tile_fits = G2_STAGING_DIR / "tiles" / f"CFIS.{tile_id}.r.fits"
        tile_iq = float(fits.getheader(tile_fits, 0).get("IQFINAL", 0.70))
        cond_full = load_tile_conditions(tile_id, root=sim_root, compute_sky_stats=False)

        ra_c = float(cond_full.tile_center[0]) + float(dra_deg) / max(math.cos(math.radians(cond_full.tile_center[1])), 0.1)
        dec_c = float(cond_full.tile_center[1]) + float(ddec_deg)
        sub_cond, wcs, sub_meta = extract_subtile_conditions(
            cond_full,
            ra_center=ra_c,
            dec_center=dec_c,
            nx=PATCH_SIZE,
            ny=PATCH_SIZE,
            pixel_scale_arcsec=PIXEL_SCALE_NOMINAL,
            subtile_id=f"{tile_id}_p{sub_idx}",
            max_exposures=max_exp,
        )

        # Sample Euclid DR1 galaxies (n_pairs_per_bin per S1-S4 bin) on jittered interior grid
        dr1 = _load_dr1_morphology()
        rng = np.random.default_rng(seed_base + 1009 * patch_idx)
        n_pairs = n_pairs_per_bin * len(TOMO_BINS)
        grid_n = int(math.ceil(math.sqrt(n_pairs)))
        margin = 84.0
        span = PATCH_SIZE - 2.0 * margin
        step = span / grid_n
        gx_all, gy_all = np.meshgrid(
            margin + (np.arange(grid_n) + 0.5) * step,
            margin + (np.arange(grid_n) + 0.5) * step,
        )
        gx = gx_all.ravel()[:n_pairs] + rng.uniform(-0.22 * step, 0.22 * step, size=n_pairs)
        gy = gy_all.ravel()[:n_pairs] + rng.uniform(-0.22 * step, 0.22 * step, size=n_pairs)
        ra_inj, dec_inj = wcs.all_pix2world(gx, gy, 0)

        # Exact SWarp inverse-variance stacked single-exposure PSF at each injected galaxy position
        # Account for MegaCam focal-plane 180-deg CCD rotation (CD1_1 > 0 -> flip [::-1, ::-1]).
        t_exp = sub_cond.exposures.table
        exp_n = len(sub_cond.exposures)
        psfs_coadd = np.zeros((n_pairs, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
        w_exp_list = []
        rot180_list = []
        for k in range(exp_n):
            nv = float(t_exp["noise_var"][k].as_py())
            fs = float(t_exp["fscale"][k].as_py()) if "fscale" in t_exp.column_names else 1.0
            nv_eff = (nv if (np.isfinite(nv) and nv > 0.0) else 265.0) * (fs * fs)
            w_exp_list.append(1.0 / max(nv_eff, 1e-6))
            eh = fits.Header.fromstring(str(t_exp["wcs_header"][k].as_py()), sep="\n")
            rot180_list.append(float(eh.get("CD1_1", -1.0)) > 0.0)

        for i in range(n_pairs):
            stamps_i = []
            weights_i = []
            for k in range(exp_n):
                eid = int(t_exp["exp_id"][k].as_py())
                cid = int(t_exp["ccd_id"][k].as_py())
                try:
                    st = np.asarray(
                        sub_cond.psf_model.eval(float(ra_inj[i]), float(dec_inj[i]), exp_id=eid, ccd_id=cid, band=BAND_R).image,
                        dtype=np.float64,
                    )
                    if rot180_list[k]:
                        st = st[::-1, ::-1]
                    stamps_i.append(_resize_psf_stamp(st, STAMP_SIZE))
                    weights_i.append(w_exp_list[k])
                except Exception:
                    continue
            if not stamps_i:
                st = np.asarray(
                    sub_cond.psf_model.eval(ra_c, dec_c, exp_id=int(t_exp["exp_id"][0].as_py()), ccd_id=int(t_exp["ccd_id"][0].as_py()), band=BAND_R).image,
                    dtype=np.float64,
                )
                if rot180_list[0]:
                    st = st[::-1, ::-1]
                psfs_coadd[i] = _resize_psf_stamp(st, STAMP_SIZE)
            else:
                psfs_coadd[i] = compute_exact_coadd_psf_stamp(stamps_i, weights_i)

        psf_fwhm_med = float(np.median([_estimate_psf_fwhm_arcsec(psfs_coadd[i], PIXEL_SCALE_NOMINAL) for i in range(n_pairs)]))

        # Draw Euclid DR1 S1-S4 morphology & target SNR
        bin_idx = np.repeat(np.arange(len(TOMO_BINS), dtype=np.int32), n_pairs_per_bin)
        hlr = np.zeros(n_pairs, dtype=np.float64)
        n_sersic = np.zeros(n_pairs, dtype=np.float64)
        e1_rot0 = np.zeros(n_pairs, dtype=np.float64)
        e2_rot0 = np.zeros(n_pairs, dtype=np.float64)
        target_snr = np.zeros(n_pairs, dtype=np.float64)
        for b_i, b_name in enumerate(TOMO_BINS):
            sl = slice(b_i * n_pairs_per_bin, (b_i + 1) * n_pairs_per_bin)
            pool = dr1[b_name]
            pick = rng.integers(0, len(pool["hlr"]), size=n_pairs_per_bin)
            hlr[sl] = pool["hlr"][pick]
            n_sersic[sl] = pool["n"][pick]
            phi = rng.uniform(0.0, math.pi, size=n_pairs_per_bin)
            e1_rot0[sl] = pool["e"][pick] * np.cos(2.0 * phi)
            e2_rot0[sl] = pool["e"][pick] * np.sin(2.0 * phi)
            target_snr[sl] = pool["snr"][pick]

        # Preliminary sky sigma estimate for flux calibration (will measure exact sigma_sky from SWarp coadd)
        sigma_sky_est = 1.0 / math.sqrt(max(sum(w_exp_list) * 0.65, 1e-6))
        sigma_psf_arc = psf_fwhm_med / 2.3548200450309493
        area_eff_px = 4.0 * math.pi * (sigma_psf_arc**2 + (hlr / 1.1774) ** 2) / (PIXEL_SCALE_NOMINAL**2)
        flux_adu = target_snr * sigma_sky_est * np.sqrt(area_eff_px)
        mag_inj = ZP_COADD - 2.5 * np.log10(np.maximum(flux_adu, 1.0))

        # Fix A Recipe B static-galaxy centroid scatter (1.40 mas per axis, CRN across ±g1)
        rb_sigma_px = W18_RECIPE_B_SCATTER_ARCSEC / PIXEL_SCALE_NOMINAL
        rb_dx = rng.normal(0.0, rb_sigma_px, size=n_pairs)
        rb_dy = rng.normal(0.0, rb_sigma_px, size=n_pairs)

        # Sub-pixel offset inside cutout (cutout centered at round(gx), round(gy))
        # CRITICAL: genshear StampBatch.centres is (row, col) = (y, x)!
        dx_sub = gx - np.round(gx)
        dy_sub = gy - np.round(gy)
        c0 = 0.5 * (STAMP_SIZE - 1)
        centres_gs = np.column_stack([c0 + dy_sub + rb_dy, c0 + dx_sub + rb_dx])
        centres_mcal = np.column_stack([c0 + dx_sub, c0 + dy_sub])

        # For bg_mode=="real", run one un-injected real SWarp + SExtractor baseline pass to flag
        # injected positions that land near pre-existing unsheared real UNIONS sources (r < 2.0").
        is_isolated_real = np.ones(n_pairs, dtype=bool)
        if bg_mode == "real":
            empty_truth = TruthCatalog.from_dict(
                {"ra": np.array([], dtype=np.float64), "dec": np.array([], dtype=np.float64),
                 "mag": np.array([], dtype=np.float64), "hlr": np.array([], dtype=np.float64),
                 "e_int": np.zeros((0, 2), dtype=np.float64), "gamma": np.zeros((0, 2), dtype=np.float64)},
                band=BAND_R,
                seed_manifest={"shot_noise": 1, "background": 2, "measurement": 3},
            )
            base_img = injection.inject(empty_truth, sub_cond, bg=BackgroundMode.REAL, band=BAND_R)
            base_work = tmp_p / "swarp_real_baseline"
            base_cset = coaddition.coadd(
                base_img, sub_cond, backend="swarp", band=BAND_R, workdir=base_work, outdir=base_work,
                swarp_bin=str(SWARP_BIN), nthreads=1, subtract_back=True,
            )
            base_cfg = sextractor.SExtractorConfig(
                band=BAND_R, zeropoint=ZP_COADD, container=SEX_CONTAINER,
                sex_params={"BACK_TYPE": "AUTO", "BACK_SIZE": "128", "BACK_FILTERSIZE": "3"},
                workdir=tmp_p / "sex_real_baseline",
            )
            base_meas = sextractor.run_sextractor(
                base_cset.science_path, base_cset.weight_path, config=base_cfg, measure_shapes=False
            )
            if len(base_meas) > 0:
                bx = np.asarray(base_meas["x_image"], dtype=np.float64) - 1.0
                by = np.asarray(base_meas["y_image"], dtype=np.float64) - 1.0
                bok = np.isfinite(bx) & np.isfinite(by)
                if np.any(bok):
                    btree = cKDTree(np.column_stack([bx[bok], by[bok]]))
                    bdists, _ = btree.query(np.column_stack([gx, gy]))
                    # 2.0 arcsec ~ 10.8 pixels: clean isolated real-sky zone
                    is_isolated_real = bdists > (2.0 / PIXEL_SCALE_NOMINAL)
            shutil.rmtree(base_work, ignore_errors=True)

        # Prepare containers for the 4 exact same-sky CRN arms: (rot0/rot90) x (+g1/-g1)
        # Concatenate rot0 and rot90 into length 2*n_pairs arrays for each shear sign (+g1, -g1)
        n_tot = 2 * n_pairs
        out_arms: dict[str, dict[str, dict[str, np.ndarray]]] = {
            arm: {
                est: {
                    "e1_p": np.full(n_tot, np.nan), "r11_p": np.full(n_tot, np.nan), "w_p": np.ones(n_tot), "det_p": np.zeros(n_tot, dtype=bool),
                    "e1_m": np.full(n_tot, np.nan), "r11_m": np.full(n_tot, np.nan), "w_m": np.ones(n_tot), "det_m": np.zeros(n_tot, dtype=bool),
                }
                for est in ESTIMATORS
            }
            for arm in ARMS_ORDERED
        }
        uberseg_fracs: dict[str, list[float]] = {a: [] for a in ARMS_ORDERED[2:]}
        bkg_offsets: dict[int, list[float]] = {bs: [] for bs in BACK_SIZE_LADDER}
        n_swarp_calls = 0
        n_sex_calls = 0
        sigma_sky_measured = sigma_sky_est

        for rot_idx, rot_sign in enumerate((1.0, -1.0)):
            sl = slice(rot_idx * n_pairs, (rot_idx + 1) * n_pairs)
            e1_cur = rot_sign * e1_rot0
            e2_cur = rot_sign * e2_rot0
            # CRN seed shared across +g1 and -g1 for identical shot noise & uberseg noise
            crn_seed = seed_base + 10007 * patch_idx + 101 * rot_idx
            seed_manifest = {"shot_noise": crn_seed, "background": crn_seed + 1, "measurement": crn_seed + 2}
            gs_seeds = np.full(n_pairs, crn_seed + 77, dtype=np.uint64)

            for sgn_key, g1_val in (("p", +G_TRUE), ("m", -G_TRUE)):
                truth = TruthCatalog.from_dict(
                    {
                        "ra": ra_inj,
                        "dec": dec_inj,
                        "mag": mag_inj,
                        "hlr": hlr,
                        "n_sersic": n_sersic,
                        "e_int": np.column_stack([e1_cur, e2_cur]),
                        "gamma": np.column_stack([np.full(n_pairs, g1_val), np.zeros(n_pairs)]),
                    },
                    band=BAND_R,
                    seed_manifest=seed_manifest,
                )

                # 1. Inject into single-exposure MegaCam CCDs (bg_mode: synthetic or real)
                img_set = injection.inject(truth, sub_cond, bg=bg_enum, band=BAND_R)

                # 2. Coadd with REAL SWarp 2.41.5 Lanczos-3 in $SLURM_TMPDIR
                swarp_work = tmp_p / f"swarp_r{rot_idx}_{sgn_key}"
                cset = coaddition.coadd(
                    img_set,
                    sub_cond,
                    backend="swarp",
                    band=BAND_R,
                    workdir=swarp_work,
                    outdir=swarp_work,
                    swarp_bin=str(SWARP_BIN),
                    nthreads=1,
                    subtract_back=(bg_mode == "real"),
                )
                n_swarp_calls += 1
                sci_coadd = np.asarray(cset.read_science(), dtype=np.float64)
                wht_coadd = np.asarray(cset.read_weight(), dtype=np.float64)
                good_w = np.isfinite(wht_coadd) & (wht_coadd > 0.0)
                med_sci = float(np.nanmedian(sci_coadd[good_w])) if np.any(good_w) else 0.0
                mad_sky = float(1.4826 * np.nanmedian(np.abs(sci_coadd[good_w] - med_sci))) if np.any(good_w) else sigma_sky_est
                sigma_sky_coadd = mad_sky if (np.isfinite(mad_sky) and mad_sky > 1e-3) else sigma_sky_est
                if rot_idx == 0 and sgn_key == "p":
                    sigma_sky_measured = sigma_sky_coadd
                sigma_arr = np.full(n_pairs, sigma_sky_coadd, dtype=np.float64)

                # --- Arm 0: ideal_stamp_analytic ---
                imgs_ideal = _build_ideal_stamp_batch(
                    hlr, n_sersic, e1_cur, e2_cur, flux_adu, psfs_coadd, dx_sub, dy_sub,
                    sigma_sky_coadd, g1_val, crn_seed + 500,
                )
                e1_g, r11_g, w_g, ok_g = _run_gs_batch(imgs_ideal, psfs_coadd, centres_gs, sigma_arr, gs_seeds)
                mc_0 = _run_mcal_batch(imgs_ideal, psfs_coadd, centres_mcal, sigma_arr, gs_seeds)
                for est, res_tuple in (
                    ("gs_0.4_smooth", (e1_g, r11_g, w_g, ok_g)),
                    ("mcal_0.707", (mc_0["e1"], mc_0["r11"], mc_0["w"], mc_0["ok"])),
                ):
                    out_arms["ideal_stamp_analytic"][est][f"e1_{sgn_key}"][sl] = res_tuple[0]
                    out_arms["ideal_stamp_analytic"][est][f"r11_{sgn_key}"][sl] = res_tuple[1]
                    out_arms["ideal_stamp_analytic"][est][f"w_{sgn_key}"][sl] = res_tuple[2]
                    out_arms["ideal_stamp_analytic"][est][f"det_{sgn_key}"][sl] = res_tuple[3]

                # --- Arm 1: real_swarp_oracle (real SWarp Lanczos3, oracle sky & mask) ---
                # Subtract only the global blank-sky median pedestal of the patch (oracle flat sky)
                sci_oracle = sci_coadd - med_sci
                imgs_swarp = np.stack(
                    [_extract_plain_cutout(sci_oracle, gx[i], gy[i], STAMP_SIZE) for i in range(n_pairs)], axis=0
                )
                e1_g, r11_g, w_g, ok_g = _run_gs_batch(imgs_swarp, psfs_coadd, centres_gs, sigma_arr, gs_seeds)
                mc_1 = _run_mcal_batch(imgs_swarp, psfs_coadd, centres_mcal, sigma_arr, gs_seeds)
                for est, res_tuple in (
                    ("gs_0.4_smooth", (e1_g, r11_g, w_g, ok_g)),
                    ("mcal_0.707", (mc_1["e1"], mc_1["r11"], mc_1["w"], mc_1["ok"])),
                ):
                    out_arms["real_swarp_oracle"][est][f"e1_{sgn_key}"][sl] = res_tuple[0]
                    out_arms["real_swarp_oracle"][est][f"r11_{sgn_key}"][sl] = res_tuple[1]
                    out_arms["real_swarp_oracle"][est][f"w_{sgn_key}"][sl] = res_tuple[2]
                    out_arms["real_swarp_oracle"][est][f"det_{sgn_key}"][sl] = res_tuple[3]

                # --- Arms 2 & 3a/b/c: Real SExtractor detection + segmentation + DES noise-replaced uberseg ---
                sex_specs = [
                    ("real_swarp_sex_uberseg_manual", None, {"BACK_TYPE": "MANUAL", "BACK_VALUE": f"{med_sci:.6f}"}),
                    ("real_swarp_sex_back64", 64, {"BACK_TYPE": "AUTO", "BACK_SIZE": "64", "BACK_FILTERSIZE": "3"}),
                    ("real_swarp_sex_back128", 128, {"BACK_TYPE": "AUTO", "BACK_SIZE": "128", "BACK_FILTERSIZE": "3"}),
                    ("real_swarp_sex_back256", 256, {"BACK_TYPE": "AUTO", "BACK_SIZE": "256", "BACK_FILTERSIZE": "3"}),
                ]
                for arm_name, bsize, sparams in sex_specs:
                    sex_dir = tmp_p / f"sex_{arm_name}_r{rot_idx}_{sgn_key}"
                    seg_path = sex_dir / "seg.fits"
                    bkg_path = (sex_dir / "bkg.fits") if bsize is not None else None
                    cfg_sex = sextractor.SExtractorConfig(
                        band=BAND_R,
                        zeropoint=ZP_COADD,
                        container=SEX_CONTAINER,
                        sex_params=sparams,
                        workdir=sex_dir / "work",
                    )
                    meas, paths = sextractor.run_sextractor(
                        cset.science_path,
                        cset.weight_path,
                        config=cfg_sex,
                        segmap_path=seg_path,
                        background_path=bkg_path,
                        measure_shapes=False,
                        return_paths=True,
                    )
                    n_sex_calls += 1
                    segmap = np.asarray(fits.getdata(paths["segmap"], 0), dtype=np.int32)
                    if bsize is not None and "background" in paths:
                        bkg_map = np.asarray(fits.getdata(paths["background"], 0), dtype=np.float64)
                        sci_use = sci_coadd - bkg_map
                        # Record local background oversubtraction at injected positions relative to oracle sky
                        ix_c = np.clip(np.round(gx).astype(int), 0, PATCH_SIZE - 1)
                        iy_c = np.clip(np.round(gy).astype(int), 0, PATCH_SIZE - 1)
                        bkg_offsets[bsize].append(float(np.median(bkg_map[iy_c, ix_c] - med_sci)))
                    else:
                        sci_use = sci_oracle

                    det_sex, seg_ids, _, _ = _match_sextractor_detections(meas, gx, gy, segmap, MATCH_RADIUS_PX)
                    # Build DES-style noise-replaced uberseg cutouts with CRN seed per galaxy
                    imgs_ub = np.zeros((n_pairs, STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
                    frac_list = []
                    for i in range(n_pairs):
                        rng_ub = np.random.default_rng(crn_seed + 9001 + i)
                        cut, _, rfrac = build_des_noise_replaced_uberseg_cutout(
                            sci_use, segmap, int(seg_ids[i]), gx[i], gy[i], STAMP_SIZE, sigma_sky_coadd, rng_ub,
                            weight_map=wht_coadd,
                        )
                        imgs_ub[i] = cut
                        if det_sex[i]:
                            frac_list.append(rfrac)
                    if frac_list:
                        uberseg_fracs[arm_name].append(float(np.mean(frac_list)))

                    e1_g, r11_g, w_g, ok_g = _run_gs_batch(imgs_ub, psfs_coadd, centres_gs, sigma_arr, gs_seeds)
                    mc_a = _run_mcal_batch(imgs_ub, psfs_coadd, centres_mcal, sigma_arr, gs_seeds)

                    for est, res_tuple in (
                        ("gs_0.4_smooth", (e1_g, r11_g, w_g, ok_g & det_sex)),
                        ("mcal_0.707", (mc_a["e1"], mc_a["r11"], mc_a["w"], mc_a["ok"] & det_sex)),
                    ):
                        out_arms[arm_name][est][f"e1_{sgn_key}"][sl] = res_tuple[0]
                        out_arms[arm_name][est][f"r11_{sgn_key}"][sl] = res_tuple[1]
                        out_arms[arm_name][est][f"w_{sgn_key}"][sl] = res_tuple[2]
                        out_arms[arm_name][est][f"det_{sgn_key}"][sl] = res_tuple[3]

                shutil.rmtree(swarp_work, ignore_errors=True)

        wall_s = time.perf_counter() - t0
        return {
            "patch_idx": patch_idx,
            "tile_id": tile_id,
            "sub_idx": sub_idx,
            "tile_iq_arcsec": tile_iq,
            "psf_fwhm_med_arcsec": psf_fwhm_med,
            "n_exposures": sub_meta["n_exposures"],
            "n_ccds": sub_meta["n_ccds"],
            "sigma_sky_coadd": sigma_sky_measured,
            "n_pairs": n_pairs,
            "bin_idx": np.concatenate([bin_idx, bin_idx]),
            "is_isolated_real": np.concatenate([is_isolated_real, is_isolated_real]),
            "bg_mode": bg_mode,
            "arms": out_arms,
            "uberseg_replaced_frac": {k: (float(np.mean(v)) if v else 0.0) for k, v in uberseg_fracs.items()},
            "bkg_offset_adu": {str(k): (float(np.mean(v)) if v else 0.0) for k, v in bkg_offsets.items()},
            "n_swarp_calls": n_swarp_calls,
            "n_sextractor_calls": n_sex_calls,
            "wall_s": wall_s,
        }


def _strip_jk(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("jk_")}


def _make_figures(summary: dict[str, Any]) -> None:
    """Generate the 2 publication-grade PNG figures under holiday_watershed/figures/."""
    FIG_DECOMP.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.dpi": 150,
        }
    )

    # ------------------------------------------------------------------
    # Figure 1: Step-by-step real SWarp + SExtractor decomposition
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    arm_short = [
        "Ideal\nstamp",
        "Real SWarp\n(oracle)",
        "SWarp+SEx\n(manual)",
        "SWarp+SEx\nBACK=64",
        "SWarp+SEx\nBACK=128",
        "SWarp+SEx\nBACK=256",
    ]
    x_pos = np.arange(len(ARMS_ORDERED))
    colors = {"gs_0.4_smooth": "#1f77b4", "mcal_0.707": "#d62728"}
    labels = {"gs_0.4_smooth": "gs_0.4_smooth (decoupled Recipe B)", "mcal_0.707": "mcal_0.707 (ShapePipe ngmix)"}

    # Panel A: Absolute m across pipeline ladder
    ax = axes[0]
    ax.axhspan(-0.30, 0.30, color="#2ca02c", alpha=0.14, label="UNIONS |m| < 0.30% budget")
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    for idx_e, est in enumerate(ESTIMATORS):
        offs = -0.14 if idx_e == 0 else +0.14
        ms = [100.0 * summary["global_arms"][est][a]["m"] for a in ARMS_ORDERED]
        es = [100.0 * summary["global_arms"][est][a]["m_err"] for a in ARMS_ORDERED]
        ax.errorbar(x_pos + offs, ms, yerr=es, fmt="o-", color=colors[est], capsize=3, lw=1.6, ms=5.5, label=labels[est])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(arm_short)
    ax.set_ylabel("Multiplicative bias $m$ [%]")
    ax.set_title("(a) End-to-End Pipeline Ladder (Real SWarp + SExtractor)")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", frameon=True)

    # Panel B: Paired incremental residuals
    ax = axes[1]
    step_keys = ["delta_swarp", "delta_det_uberseg", "delta_bg_64", "delta_bg_128", "delta_bg_256"]
    step_labels = [
        "$\\Delta m_{\\rm SWarp}$\n(Lanczos3)",
        "$\\Delta m_{\\rm det+ub}$\n(SEx+Uberseg)",
        "$\\Delta m_{\\rm bg}$\n(BACK=64)",
        "$\\Delta m_{\\rm bg}$\n(BACK=128)",
        "$\\Delta m_{\\rm bg}$\n(BACK=256)",
    ]
    xs = np.arange(len(step_keys))
    ax.axhspan(-0.30, 0.30, color="#2ca02c", alpha=0.12)
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    w_bar = 0.34
    for idx_e, est in enumerate(ESTIMATORS):
        vals = [100.0 * summary["waterfall"][est][k]["delta_m"] for k in step_keys]
        errs = [100.0 * summary["waterfall"][est][k]["delta_m_err"] for k in step_keys]
        shift = -0.5 * w_bar if idx_e == 0 else +0.5 * w_bar
        ax.bar(xs + shift, vals, width=w_bar, yerr=errs, capsize=3, color=colors[est], alpha=0.82, label=labels[est])
    ax.set_xticks(xs)
    ax.set_xticklabels(step_labels)
    ax.set_ylabel("Paired incremental $\\Delta m$ [%]")
    ax.set_title("(b) Paired Residual Decomposition (Jackknife SE)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="best", frameon=True)

    # Panel C: BACK_SIZE mesh offset & completeness/R_sel
    ax = axes[2]
    bs_arr = np.array(BACK_SIZE_LADDER, dtype=float)
    bkg_mean = [summary["background_mesh_diagnostics"][str(b)]["mean_bkg_offset_adu"] for b in BACK_SIZE_LADDER]
    ax2 = ax.twinx()
    l1 = ax.plot(bs_arr, bkg_mean, "s-", color="#9467bd", lw=1.8, ms=6.5, label="SEx BACK offset [ADU]")
    rsel_gs = [summary["global_arms"]["gs_0.4_smooth"][f"real_swarp_sex_back{b}"]["R_sel_det"] for b in BACK_SIZE_LADDER]
    rsel_mc = [summary["global_arms"]["mcal_0.707"][f"real_swarp_sex_back{b}"]["R_sel_det"] for b in BACK_SIZE_LADDER]
    l2 = ax2.plot(bs_arr, rsel_gs, "o--", color=colors["gs_0.4_smooth"], lw=1.5, ms=5.5, label="$R_{\\rm sel,det}$ (gs_0.4_smooth)")
    l3 = ax2.plot(bs_arr, rsel_mc, "^--", color=colors["mcal_0.707"], lw=1.5, ms=5.5, label="$R_{\\rm sel,det}$ (mcal_0.707)")
    ax.axhline(0.0, color="#9467bd", lw=0.7, ls=":")
    ax.set_xticks(bs_arr)
    ax.set_xticklabels([f"{int(b)} px" for b in bs_arr])
    ax.set_xlabel("SExtractor BACK_SIZE")
    ax.set_ylabel("Local background offset $\\langle B_{\\rm SEx} - B_{\\rm oracle}\\rangle$ [ADU]", color="#9467bd")
    ax2.set_ylabel("SExtractor detection $R_{\\rm sel,det}$")
    ax.set_title("(c) SExtractor Background Mesh & Detection $R_{\\rm sel}$")
    ax.grid(alpha=0.25)
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="best", frameon=True)

    fig.suptitle(
        f"River 1 Wave 23 · Real SWarp 2.41.5 + SExtractor 2.25.0 Closure across {summary['n_tiles']} Real UNIONS Tiles "
        f"({summary['n_patches']} Patches, {summary['n_pairs_total']} 90°-CRN Euclid DR1 Pairs)",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(FIG_DECOMP, dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Tomographic S1-S4 (m, c) & Mock CS / 3x2pt Fisher Closure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)
    xb = np.arange(len(TOMO_BINS))

    # Panel A: Tomographic S1-S4 m_b (real SWarp + SExtractor BACK=128)
    ax = axes[0]
    ax.axhspan(-0.30, 0.30, color="#2ca02c", alpha=0.14, label="UNIONS |m| < 0.30% budget")
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    for idx_e, est in enumerate(ESTIMATORS):
        offs = -0.14 if idx_e == 0 else +0.14
        ms = [100.0 * summary["tomo_back128"][est][b]["m"] for b in TOMO_BINS]
        es = [100.0 * summary["tomo_back128"][est][b]["m_err"] for b in TOMO_BINS]
        ax.errorbar(xb + offs, ms, yerr=es, fmt="o-", color=colors[est], capsize=3, lw=1.6, ms=6, label=labels[est])
    ax.set_xticks(xb)
    ax.set_xticklabels(TOMO_BINS)
    ax.set_xlabel("Euclid DR1 tomographic bin")
    ax.set_ylabel("End-to-end $m_b$ (SWarp + SEx BACK=128) [%]")
    ax.set_title("(a) Tomographic Multiplicative Bias $m_b$")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", frameon=True)

    # Panel B: Tomographic S1-S4 c_b
    ax = axes[1]
    ax.axhspan(-3.0, 3.0, color="#2ca02c", alpha=0.14, label="UNIONS $|\\Delta c| < 3\\times 10^{-4}$ budget")
    ax.axhline(0.0, color="k", lw=0.8, ls="--")
    for idx_e, est in enumerate(ESTIMATORS):
        offs = -0.14 if idx_e == 0 else +0.14
        cs = [1e4 * summary["tomo_back128"][est][b]["c"] for b in TOMO_BINS]
        es = [1e4 * summary["tomo_back128"][est][b]["c_err"] for b in TOMO_BINS]
        ax.errorbar(xb + offs, cs, yerr=es, fmt="s-", color=colors[est], capsize=3, lw=1.6, ms=6, label=labels[est])
    ax.set_xticks(xb)
    ax.set_xticklabels(TOMO_BINS)
    ax.set_xlabel("Euclid DR1 tomographic bin")
    ax.set_ylabel("End-to-end $c_b$ [$\\times 10^{-4}$]")
    ax.set_title("(b) Tomographic Additive Bias $c_b$")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", frameon=True)

    # Panel C: Mock UNIONS 4,582.4 deg^2 CS & 5-bin frostz 3x2pt |Delta S_8|/sigma
    ax = axes[2]
    fisher_arms = ["real_swarp_oracle", "real_swarp_sex_uberseg_manual", "real_swarp_sex_back64", "real_swarp_sex_back128", "real_swarp_sex_back256"]
    f_labels = ["SWarp\n(oracle)", "SWarp+SEx\n(manual)", "BACK=64", "BACK=128", "BACK=256"]
    xf = np.arange(len(fisher_arms))
    ax.axhline(UNIONS_DS8_BUDGET, color="#2ca02c", lw=1.5, ls="--", label="UNIONS $0.25\\sigma$ budget")
    w_b = 0.20
    offsets_bar = [-1.5 * w_b, -0.5 * w_b, +0.5 * w_b, +1.5 * w_b]
    series = [
        ("gs_0.4_smooth", "cosmic_shear", "#1f77b4", 1.0, "gs_0.4_smooth CS"),
        ("gs_0.4_smooth", "three_by_two_pt", "#1f77b4", 0.45, "gs_0.4_smooth 3×2pt"),
        ("mcal_0.707", "cosmic_shear", "#d62728", 1.0, "mcal_0.707 CS"),
        ("mcal_0.707", "three_by_two_pt", "#d62728", 0.45, "mcal_0.707 3×2pt"),
    ]
    for off_b, (est, probe, col, alp, lab) in zip(offsets_bar, series):
        vals = [abs(summary["fisher_propagation"][est][a][probe]["delta_S8_over_sigma"]) for a in fisher_arms]
        ax.bar(xf + off_b, vals, width=w_b, color=col, alpha=alp, edgecolor="k", lw=0.4, label=lab)
    ax.set_xticks(xf)
    ax.set_xticklabels(f_labels)
    ax.set_ylabel("Mock $|\\Delta S_8| / \\sigma(S_8)$")
    ax.set_title("(c) Mock 4,582.4 deg² CS & 5-bin frostz 3×2pt Shifts")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="best", frameon=True, ncol=2)

    fig.suptitle(
        "River 1 Wave 23 · UNIONS v2.2+ Real-Pixel Budget & Mock 4,582.4 deg² Fisher Closure (Synthetic Euclid DR1 Only)",
        fontsize=12,
        fontweight="bold",
    )
    fig.savefig(FIG_BUDGET, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "pixel", "fisher"), default="all")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "16")))
    parser.add_argument("--n-pairs-per-bin", type=int, default=20, help="90-deg CRN pairs per tomo bin per patch (default 20 => 80 pairs/patch, 1,600 pairs total)")
    parser.add_argument("--bg-mode", choices=("synthetic", "real", "both"), default="both")
    parser.add_argument("--tiles", type=str, default=",".join(TARGET_TILES))
    parser.add_argument("--patches-per-tile", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--raw-json", type=Path, default=OUT_JSON.with_name("r1_w23_real_pixel_raw.json"))
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    args = parser.parse_args()

    t0 = time.time()

    if args.stage in ("all", "pixel"):
        versions = _probe_binary_versions()
        log(f"Verified live binaries: {versions['swarp_version']} | {versions['sextractor_version']}", t0)

        tile_list = [t.strip() for t in args.tiles.split(",") if t.strip()]
        primary_bg = "synthetic" if args.bg_mode in ("synthetic", "both") else "real"
        tasks: list[tuple[int, str, int, float, float, int, int, int, str]] = []
        p_idx = 0
        for tid in tile_list:
            for s_idx, (dra, ddec, max_exp) in enumerate(PATCH_OFFSETS_DEG[: args.patches_per_tile]):
                tasks.append((p_idx, tid, s_idx, dra, ddec, max_exp, args.n_pairs_per_bin, args.seed, primary_bg))
                p_idx += 1

        log(
            f"Launching {len(tasks)} real UNIONS multi-exposure patches (bg={primary_bg}) across {len(tile_list)} tiles "
            f"({args.n_pairs_per_bin * len(TOMO_BINS)} pairs/patch => {len(tasks) * args.n_pairs_per_bin * len(TOMO_BINS)} total 90-deg CRN pairs) "
            f"with {args.workers} workers...",
            t0,
        )

        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            patch_results = list(pool.map(_process_single_patch, tasks))

        log(f"Completed all {len(patch_results)} primary ({primary_bg}) patches!", t0)

        # Optional secondary real-sky Balrog arm (bg="real") split into isolated (r_real > 2.0") vs all real-sky
        real_sky_summary: dict[str, Any] = {}
        extra_swarp = 0
        extra_sex = 0
        if args.bg_mode == "both":
            real_tasks = [
                (i, tid, s_idx, dra, ddec, max_exp, max(8, args.n_pairs_per_bin // 2), args.seed + 55555, "real")
                for i, (_, tid, s_idx, dra, ddec, max_exp, _, _, _) in enumerate(tasks)
            ]
            log(f"Launching {len(real_tasks)} real-sky (bg='real') UNIONS patches for isolated vs blended verification...", t0)
            with ProcessPoolExecutor(max_workers=min(args.workers, len(real_tasks))) as pool:
                real_results = list(pool.map(_process_single_patch, real_tasks))
            extra_swarp = int(sum(r["n_swarp_calls"] for r in real_results))
            extra_sex = int(sum(r["n_sextractor_calls"] for r in real_results))
            r_pids = np.concatenate([np.full(2 * r["n_pairs"], r["patch_idx"], dtype=np.int32) for r in real_results])
            r_iso = np.concatenate([r["is_isolated_real"] for r in real_results])
            real_sky_summary["n_patches"] = len(real_results)
            real_sky_summary["n_pairs_total"] = int(sum(r["n_pairs"] for r in real_results))
            real_sky_summary["isolated_fraction"] = float(np.mean(r_iso))
            real_sky_summary["blended_fraction"] = float(1.0 - np.mean(r_iso))
            for est in ESTIMATORS:
                real_sky_summary[est] = {}
                for arm in ("real_swarp_oracle", "real_swarp_sex_uberseg_manual", "real_swarp_sex_back128"):
                    e1_p = np.concatenate([r["arms"][arm][est]["e1_p"] for r in real_results])
                    r11_p = np.concatenate([r["arms"][arm][est]["r11_p"] for r in real_results])
                    w_p = np.concatenate([r["arms"][arm][est]["w_p"] for r in real_results])
                    det_p = np.concatenate([r["arms"][arm][est]["det_p"] for r in real_results])
                    e1_m = np.concatenate([r["arms"][arm][est]["e1_m"] for r in real_results])
                    r11_m = np.concatenate([r["arms"][arm][est]["r11_m"] for r in real_results])
                    w_m = np.concatenate([r["arms"][arm][est]["w_m"] for r in real_results])
                    det_m = np.concatenate([r["arms"][arm][est]["det_m"] for r in real_results])
                    real_sky_summary[est][f"{arm}_isolated"] = _strip_jk(
                        compute_paired_crn_real_pixel_metrics(
                            e1_p[r_iso], r11_p[r_iso], w_p[r_iso], det_p[r_iso],
                            e1_m[r_iso], r11_m[r_iso], w_m[r_iso], det_m[r_iso],
                            g_true=G_TRUE, patch_ids=r_pids[r_iso],
                        )
                    )
                    real_sky_summary[est][f"{arm}_all_with_real_neighbors"] = _strip_jk(
                        compute_paired_crn_real_pixel_metrics(
                            e1_p, r11_p, w_p, det_p, e1_m, r11_m, w_m, det_m,
                            g_true=G_TRUE, patch_ids=r_pids,
                        )
                    )
            log("Completed real-sky (bg='real') isolated vs blended verification!", t0)

        n_patches = len(patch_results)
        patch_ids = np.concatenate([np.full(2 * r["n_pairs"], r["patch_idx"], dtype=np.int32) for r in patch_results])
        bin_ids = np.concatenate([r["bin_idx"] for r in patch_results])
        tile_ids_arr = np.concatenate([np.full(2 * r["n_pairs"], r["tile_id"]) for r in patch_results])

        global_arms_raw: dict[str, dict[str, dict[str, Any]]] = {est: {} for est in ESTIMATORS}
        global_arms_clean: dict[str, dict[str, dict[str, Any]]] = {est: {} for est in ESTIMATORS}
        tomo_arms: dict[str, dict[str, dict[str, dict[str, Any]]]] = {est: {a: {} for a in ARMS_ORDERED} for est in ESTIMATORS}

        for est in ESTIMATORS:
            for arm in ARMS_ORDERED:
                e1_p = np.concatenate([r["arms"][arm][est]["e1_p"] for r in patch_results])
                r11_p = np.concatenate([r["arms"][arm][est]["r11_p"] for r in patch_results])
                w_p = np.concatenate([r["arms"][arm][est]["w_p"] for r in patch_results])
                det_p = np.concatenate([r["arms"][arm][est]["det_p"] for r in patch_results])
                e1_m = np.concatenate([r["arms"][arm][est]["e1_m"] for r in patch_results])
                r11_m = np.concatenate([r["arms"][arm][est]["r11_m"] for r in patch_results])
                w_m = np.concatenate([r["arms"][arm][est]["w_m"] for r in patch_results])
                det_m = np.concatenate([r["arms"][arm][est]["det_m"] for r in patch_results])

                g_res = compute_paired_crn_real_pixel_metrics(
                    e1_p, r11_p, w_p, det_p, e1_m, r11_m, w_m, det_m, g_true=G_TRUE, patch_ids=patch_ids
                )
                global_arms_raw[est][arm] = g_res
                global_arms_clean[est][arm] = _strip_jk(g_res)

                for b_i, b_name in enumerate(TOMO_BINS):
                    bm = bin_ids == b_i
                    b_res = compute_paired_crn_real_pixel_metrics(
                        e1_p[bm], r11_p[bm], w_p[bm], det_p[bm],
                        e1_m[bm], r11_m[bm], w_m[bm], det_m[bm],
                        g_true=G_TRUE, patch_ids=patch_ids[bm],
                    )
                    tomo_arms[est][arm][b_name] = _strip_jk(b_res)

        waterfall = {est: decompose_pipeline_residuals(global_arms_raw[est]) for est in ESTIMATORS}

        per_tile_summary: dict[str, Any] = {}
        for tid in tile_list:
            t_patches = [r for r in patch_results if r["tile_id"] == tid]
            tm = tile_ids_arr == tid
            t_entry: dict[str, Any] = {
                "tile_id": tid,
                "tile_iq_arcsec": float(t_patches[0]["tile_iq_arcsec"]),
                "psf_fwhm_med_arcsec": float(np.mean([r["psf_fwhm_med_arcsec"] for r in t_patches])),
                "n_exposures_per_patch": [int(r["n_exposures"]) for r in t_patches],
                "sigma_sky_coadd_mean": float(np.mean([r["sigma_sky_coadd"] for r in t_patches])),
            }
            for est in ESTIMATORS:
                e1_p = np.concatenate([r["arms"]["real_swarp_sex_back128"][est]["e1_p"] for r in patch_results])[tm]
                r11_p = np.concatenate([r["arms"]["real_swarp_sex_back128"][est]["r11_p"] for r in patch_results])[tm]
                w_p = np.concatenate([r["arms"]["real_swarp_sex_back128"][est]["w_p"] for r in patch_results])[tm]
                det_p = np.concatenate([r["arms"]["real_swarp_sex_back128"][est]["det_p"] for r in patch_results])[tm]
                e1_m = np.concatenate([r["arms"]["real_swarp_sex_back128"][est]["e1_m"] for r in patch_results])[tm]
                r11_m = np.concatenate([r["arms"]["real_swarp_sex_back128"][est]["r11_m"] for r in patch_results])[tm]
                w_m = np.concatenate([r["arms"]["real_swarp_sex_back128"][est]["w_m"] for r in patch_results])[tm]
                det_m = np.concatenate([r["arms"]["real_swarp_sex_back128"][est]["det_m"] for r in patch_results])[tm]
                t_entry[est] = _strip_jk(
                    compute_paired_crn_real_pixel_metrics(
                        e1_p, r11_p, w_p, det_p, e1_m, r11_m, w_m, det_m, g_true=G_TRUE, patch_ids=patch_ids[tm]
                    )
                )
            per_tile_summary[tid] = t_entry

        bkg_diag: dict[str, Any] = {}
        for bs in BACK_SIZE_LADDER:
            offs = [r["bkg_offset_adu"][str(bs)] for r in patch_results]
            ufracs = [r["uberseg_replaced_frac"][f"real_swarp_sex_back{bs}"] for r in patch_results]
            bkg_diag[str(bs)] = {
                "mean_bkg_offset_adu": float(np.mean(offs)),
                "std_bkg_offset_adu": float(np.std(offs)),
                "mean_uberseg_replaced_frac": float(np.mean(ufracs)),
            }

        summary: dict[str, Any] = {
            "campaign_node": "r1-w23-real-pixel-swarp-sextractor-v22-closure",
            "blinding_guardrail": "Strictly synthetic/injected Euclid DR1 galaxies into real UNIONS MegaCam backgrounds/PSFs + real SWarp/SExtractor + mock Fisher forecasts. ZERO real UNIONS galaxy shear, ZERO unblinded cosmology, ZERO Euclid Q1.",
            "binaries": versions,
            "total_swarp_calls": int(sum(r["n_swarp_calls"] for r in patch_results)) + extra_swarp,
            "total_sextractor_calls": int(sum(r["n_sextractor_calls"] for r in patch_results)) + extra_sex,
            "primary_bg_mode": primary_bg,
            "real_sky_isolated_vs_blended": real_sky_summary,
            "n_tiles": len(tile_list),
            "tiles": tile_list,
            "n_patches": n_patches,
            "n_pairs_total": int(sum(r["n_pairs"] for r in patch_results)),
            "n_galaxies_per_arm": int(2 * sum(r["n_pairs"] for r in patch_results)),
            "g_true": G_TRUE,
            "budgets": {
                "m_budget": UNIONS_M_BUDGET,
                "c_budget": UNIONS_C_BUDGET,
                "delta_S8_over_sigma_budget": UNIONS_DS8_BUDGET,
            },
            "global_arms": global_arms_clean,
            "waterfall": waterfall,
            "tomo_arms": tomo_arms,
            "tomo_back128": {est: tomo_arms[est]["real_swarp_sex_back128"] for est in ESTIMATORS},
            "per_tile_back128": per_tile_summary,
            "background_mesh_diagnostics": bkg_diag,
            "pixel_stage_wall_s": round(time.time() - t0, 2),
        }
        args.raw_json.parent.mkdir(parents=True, exist_ok=True)
        args.raw_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        log(f"Wrote raw pixel-stage JSON to {args.raw_json}", t0)
        if args.stage == "pixel":
            return
    else:
        summary = json.loads(args.raw_json.read_text(encoding="utf-8"))
        global_arms_clean = summary["global_arms"]
        tomo_arms = summary["tomo_arms"]

    # Stage 2: Mock UNIONS 4,582.4 deg^2 Cosmic-Shear & 5-bin frostz 3x2pt Fisher propagation + Figures
    log("Running mock UNIONS 4,582.4 deg^2 Cosmic-Shear & 5-bin frostz 3x2pt Fisher propagation...", t0)
    fisher_prop: dict[str, dict[str, Any]] = {est: {} for est in ESTIMATORS}
    fisher_prop_delta: dict[str, dict[str, Any]] = {est: {} for est in ESTIMATORS}
    for est in ESTIMATORS:
        for arm in ARMS_ORDERED:
            m_b = [tomo_arms[est][arm][b]["m"] for b in TOMO_BINS]
            c_b = [tomo_arms[est][arm][b]["c"] for b in TOMO_BINS]
            m_b = [float(v) if np.isfinite(v) else float(global_arms_clean[est][arm]["m"]) for v in m_b]
            c_b = [float(v) if np.isfinite(v) else float(global_arms_clean[est][arm]["c"]) for v in c_b]
            # Primary Fisher propagation of multiplicative m_b (plus c_b only if >2-sigma significant to avoid noise^2 bias)
            c_sig = [
                c_b[i] if abs(c_b[i]) > 2.0 * max(float(tomo_arms[est][arm][TOMO_BINS[i]]["c_err"]), 1e-6) else 0.0
                for i in range(len(TOMO_BINS))
            ]
            fisher_prop[est][arm] = propagate_real_pixel_to_unions_fisher(m_b, c_sig, area_deg2=UNIONS_AREA_DEG2)
            # Paired real-pixel residual (Delta m_realpix, Delta c_realpix) relative to ideal_stamp_analytic
            dm_b = [
                float(m_b[i] - tomo_arms[est]["ideal_stamp_analytic"][TOMO_BINS[i]]["m"])
                for i in range(len(TOMO_BINS))
            ]
            dc_b = [
                float(c_b[i] - tomo_arms[est]["ideal_stamp_analytic"][TOMO_BINS[i]]["c"])
                for i in range(len(TOMO_BINS))
            ]
            dc_sig = [
                dc_b[i] if abs(dc_b[i]) > 2.0 * max(float(tomo_arms[est][arm][TOMO_BINS[i]]["c_err"]), 1e-6) else 0.0
                for i in range(len(TOMO_BINS))
            ]
            fisher_prop_delta[est][arm] = propagate_real_pixel_to_unions_fisher(dm_b, dc_sig, area_deg2=UNIONS_AREA_DEG2)

    summary["fisher_propagation"] = fisher_prop
    summary["fisher_propagation_delta_realpix"] = fisher_prop_delta
    summary["galsim_261_audit_note"] = (
        "Caught and mitigated the GalSim 2.6.1 drawImage(nx=even, center=pos) sub-pixel centroid bug "
        "in narcissus.images.injection (d9ea834) on Nibi's GalSim 2.6.1 venvs: unmitigated, per-exposure "
        "±0.43 px misalignments smeared SWarp coadds and injected -10.7% m-bias in gs_0.4_smooth (-5.8% "
        "in mcal_0.707); rounding even stamp sizes to odd in ensure_galsim_compat() eliminates the bug cleanly."
    )
    summary["wall_s"] = round(float(summary.get("pixel_stage_wall_s", 0.0)) + (time.time() - t0), 2)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote final summary JSON to {args.out_json}", t0)

    _make_figures(summary)
    log(f"Wrote figures:\n  {FIG_DECOMP}\n  {FIG_BUDGET}", t0)

    print("\n=== RIVER 1 WAVE 23 HEADLINE CLOSURE (REAL SWARP 2.41.5 + SEXTRACTOR 2.25.0) ===", flush=True)
    for est in ESTIMATORS:
        print(f"\nEstimator: {est}", flush=True)
        for arm in ARMS_ORDERED:
            g = global_arms_clean[est][arm]
            f_cs = fisher_prop[est][arm]["cosmic_shear"]["delta_S8_over_sigma"]
            f_3x2 = fisher_prop[est][arm]["three_by_two_pt"]["delta_S8_over_sigma"]
            print(
                f"  {arm:30s} | m={100*g['m']:+6.3f}±{100*g['m_err']:.3f}% | "
                f"c={1e4*g['c']:+5.2f}±{1e4*g['c_err']:.2f}e-4 | "
                f"R_g={g['R_gamma']:.3f} R_sel={g['R_sel_det']:+.4f} det={100*g['completeness']:4.1f}% | "
                f"dS8/sig CS={f_cs:+.3f} 3x2={f_3x2:+.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
