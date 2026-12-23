#!/usr/bin/env python3
"""River 1 Wave 25 (Part 2): MegaCam `images.bright_stars` halo & diffraction-spike
shear-leakage closure for UNIONS v2.2+ decoupled `gs_0.4_smooth` (with noise-replaced
uberseg) vs `mcal_0.707` on real UNIONS CFIS MegaCam tile backgrounds.

Injects paired 90-deg CRN +-g synthetic Euclid DR1 Wide North galaxies around realistic
`narcissus.images.bright_stars` stars (`r = 10-18` mag, spikes + extended halos +
reflection disc + `FULL_WELL = 1.3e5` ADU charge bleeding) on 10 diverse real UNIONS
CFIS MegaCam r-band tiles.

HARD BLINDING WALL: Strictly synthetic/injected Euclid DR1 galaxies + real UNIONS sky
backgrounds + `narcissus.images.bright_stars`. ZERO real UNIONS galaxy shear, ZERO Q1!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import time
from typing import Any

from astropy.io import fits
import galsim
from genshear.api import Config as GsConfig, measure as gs_measure
from genshear.interface import StampBatch
from genshear.selection import Selection as GsSelection
import ngmix
import ngmix.metacal
import numpy as np
from scipy.ndimage import binary_dilation, label

from narcissus.images import bright_stars

TILE_DIR = Path("/project/def-mjhudson/unions-wl/tiles")
BURST9_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst9_dr1_empirical_samples.npz")
OUT_PATH = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w25_bright_stars_part2.json")

STAMP_SIZE = 65
MCAL_STAMP_SIZE = 51
PSF_SIZE = 51
PSF_BETA = 3.5
PIXEL_SCALE_NOMINAL = 0.18577
ZP_CFIS = 30.0
G_STEP = 0.02
ASTROM_DECOUPLED_ARCSEC = 0.02

MAG_BINS = (
    ("10-12", 10.0, 12.0),
    ("12-14", 12.0, 14.0),
    ("14-16", 14.0, 16.0),
    ("16-18", 16.0, 18.0),
)
# Radial separation bins [arcsec] spanning 6" to 240"
R_EDGES_ARCSEC = np.array([6.0, 10.0, 16.0, 24.0, 36.0, 52.0, 75.0, 110.0, 160.0, 240.0], dtype=np.float64)


def log(*args: object) -> None:
    print(f"[r1w25-p2 {time.strftime('%H:%M:%S')}]", *args, flush=True)


def select_diverse_unions_tiles(n_tiles: int = 10) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for p in sorted(TILE_DIR.glob("CFIS.*.r.fits")):
        parts = p.name.split(".")
        if len(parts) < 4:
            continue
        try:
            with fits.open(p, memmap=True) as hdul:
                hdr = hdul[0].header
                iq = float(hdr.get("IQFINAL", np.nan))
                sat = float(hdr.get("SATURATE", 9000.0))
                cd11 = abs(float(hdr.get("CD1_1", -PIXEL_SCALE_NOMINAL / 3600.0)))
                cd22 = abs(float(hdr.get("CD2_2", PIXEL_SCALE_NOMINAL / 3600.0)))
                px_scale = float(np.sqrt(cd11 * cd22) * 3600.0)
                n1, n2 = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
        except Exception:
            continue
        if not (np.isfinite(iq) and 0.48 <= iq <= 0.95 and n1 >= 9000 and n2 >= 9000):
            continue
        candidates.append(
            {
                "tile_id": f"{parts[1]}.{parts[2]}",
                "path": str(p),
                "iqfinal": iq,
                "saturate": sat,
                "pixel_scale": px_scale,
                "naxis1": n1,
                "naxis2": n2,
            }
        )
    candidates.sort(key=lambda d: (d["iqfinal"], d["tile_id"]))
    idx = np.linspace(0, len(candidates) - 1, min(n_tiles, len(candidates)), dtype=int)
    selected = [candidates[i] for i in idx]
    for info in selected:
        with fits.open(info["path"], memmap=True) as hdul:
            sub = np.asarray(hdul[0].data[3500:6500:4, 3500:6500:4], dtype=np.float64)
        ok = np.isfinite(sub) & (sub != 0.0) & (sub < info["saturate"])
        med = float(np.median(sub[ok]))
        mad = float(1.4826 * np.median(np.abs(sub[ok] - med)))
        info["sky_med_adu"] = med
        info["sigma_sky_adu"] = max(mad, 0.5)
    return selected


def extract_real_sky_stamps(tile_info: dict[str, Any], n_stamps: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n1, n2 = int(tile_info["naxis1"]), int(tile_info["naxis2"])
    med = float(tile_info["sky_med_adu"])
    sig = float(tile_info["sigma_sky_adu"])
    sat = float(tile_info["saturate"])
    half = STAMP_SIZE // 2
    margin = 400
    out = np.empty((n_stamps, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)

    with fits.open(tile_info["path"], memmap=True) as hdul:
        data = hdul[0].data
        got, tries = 0, 0
        while got < n_stamps and tries < n_stamps * 25:
            tries += 1
            x0 = int(rng.integers(margin, n1 - margin))
            y0 = int(rng.integers(margin, n2 - margin))
            cut = np.asarray(data[y0 - half : y0 + half + 1, x0 - half : x0 + half + 1], dtype=np.float64)
            if cut.shape != (STAMP_SIZE, STAMP_SIZE):
                continue
            if np.mean((~np.isfinite(cut)) | (cut == 0.0) | (cut >= sat)) > 0.05:
                continue
            cut_sub = cut - med
            if np.mean(np.abs(cut_sub) > 15.0 * sig) > 0.15:
                continue
            out[got] = cut_sub.astype(np.float32)
            got += 1
        while got < n_stamps:
            out[got] = rng.normal(0.0, sig, size=(STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
            got += 1
    return out


def apply_local_sky_and_uberseg(
    stamp: np.ndarray,
    sigma_sky: float,
    rng: np.random.Generator,
    detect_sigma: float = 3.5,
) -> tuple[np.ndarray, float]:
    """Border-median local background subtraction + noise-replaced uberseg (UNIONS v2.2+)."""
    h, w = stamp.shape
    cy, cx = h // 2, w // 2
    # Local sky pedestal from outer 5-pixel perimeter (mimicking SExtractor local mesh)
    border = np.concatenate([stamp[:5, :].ravel(), stamp[-5:, :].ravel(), stamp[5:-5, :5].ravel(), stamp[5:-5, -5:].ravel()])
    ok_b = np.isfinite(border)
    pedestal = float(np.median(border[ok_b])) if np.any(ok_b) else 0.0
    sub = stamp.astype(np.float64) - pedestal

    bad = ~np.isfinite(sub) | (stamp >= bright_stars.FULL_WELL * 0.98)
    det = (~bad) & (sub > detect_sigma * sigma_sky)
    lbl, n_comp = label(det)
    keep = np.zeros_like(det, dtype=bool)
    if n_comp > 0:
        center_labels = set(np.unique(lbl[cy - 2 : cy + 3, cx - 2 : cx + 3])) - {0}
        neighbor = (lbl > 0) & (~np.isin(lbl, list(center_labels)))
        if np.any(neighbor):
            keep = binary_dilation(neighbor, iterations=1)
    mask_replace = bad | keep
    out = sub.copy()
    if np.any(mask_replace):
        out[mask_replace] = rng.normal(0.0, sigma_sky, size=int(np.sum(mask_replace)))
    return out.astype(np.float32), float(np.mean(mask_replace))


def star_light_on_stamp(
    dx0_px: float,
    dy0_px: float,
    *,
    r_mag: float,
    halo_val: float,
    psf_fwhm_px: float,
    field_center_px: tuple[float, float],
) -> np.ndarray:
    """Evaluate `narcissus.images.bright_stars` light [ADU] on a 65x65 stamp centered at `(dx0_px, dy0_px)` from star."""
    half = STAMP_SIZE // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float64)
    dx = dx0_px + xx
    dy = dy0_px + yy
    r = np.hypot(dx, dy)
    flux = 10.0 ** (-0.4 * (r_mag - ZP_CFIS))

    beta = PSF_BETA
    alpha = max(psf_fwhm_px, 1.0) / (2.0 * math.sqrt(2.0 ** (1.0 / beta) - 1.0))
    core_norm = (beta - 1.0) / (math.pi * alpha * alpha)
    core = core_norm * (1.0 + (r / alpha) ** 2) ** (-beta)
    psf_30 = core_norm * (1.0 + (30.0 / alpha) ** 2) ** (-beta) / bright_stars.UNIT
    wing_val = bright_stars.wing_of(psf_30, halo_val)

    w_join = bright_stars._step(r, *bright_stars.JOIN)
    outer = bright_stars.star_light(dx, dy, wing_val, halo_val, field_center_px)
    patch = flux * (core * (1.0 - w_join) + outer)

    # Apply FULL_WELL=1.3e5 ADU bleed along columns when any pixel exceeds full well
    if np.any(patch > bright_stars.FULL_WELL):
        patch = bright_stars.bleed(patch, full_well=bright_stars.FULL_WELL)
    return patch.astype(np.float32)


def measure_genshear_batch(
    imgs: np.ndarray,
    psfs: np.ndarray,
    sigma_sky: np.ndarray,
    px_scale: np.ndarray,
    dx_cen_px: np.ndarray,
    dy_cen_px: np.ndarray,
    seed_base: int = 12345,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run exact decoupled Fourier-space `genshear` (`gs_0.4_smooth`) on a batch of stamps."""
    n_obj = len(imgs)
    half = (STAMP_SIZE - 1) / 2.0
    jacs = np.zeros((n_obj, 2, 2), dtype=np.float64)
    jacs[:, 0, 0] = px_scale
    jacs[:, 1, 1] = px_scale
    cens = np.column_stack([half + dy_cen_px, half + dx_cen_px])
    obj_seeds = np.arange(seed_base, seed_base + n_obj, dtype=np.uint64)
    batch = StampBatch(
        images=imgs.astype(np.float32),
        masks=np.zeros_like(imgs, dtype=bool),
        psfs=psfs.astype(np.float32),
        jacobians=jacs,
        centres=cens,
        sigma=sigma_sky.astype(np.float64),
        obj_start=np.arange(n_obj + 1, dtype=np.int64),
        seed=obj_seeds,
        object_id=np.arange(1, n_obj + 1, dtype=np.int64),
    )
    cfg = GsConfig(
        estimator="moments",
        selection=GsSelection(snr=(10.0, 5000.0), size=(0.40, 15.0), delta=0.05),
        batch_size=256,
        epoch_budget=512,
    )
    est = gs_measure(batch, cfg)
    extra = est.extra
    lnsnr = np.asarray(extra["lnsnr"], dtype=np.float64)
    ln_rho = np.asarray(extra["ln_rho"], dtype=np.float64)
    t_psf = np.asarray(extra["T_psf"], dtype=np.float64)
    r_naive_raw = np.asarray(extra["R_naive"], dtype=np.float64)
    r_naive = 0.5 * (r_naive_raw[:, 0, 0] + r_naive_raw[:, 1, 1]) if r_naive_raw.ndim == 3 else r_naive_raw
    e = np.asarray(est.e, dtype=np.float64)
    flags = np.asarray(est.flags, dtype=np.int32)
    w_sel = np.asarray(est.weight, dtype=np.float64) if hasattr(est, "weight") and est.weight is not None else np.ones(n_obj)

    s2n = np.exp(np.clip(lnsnr, -5.0, 10.0))
    sig2_g = 0.5 * (1.25**2) * np.maximum(t_psf, 0.04)
    sig2_w = sig2_g + 0.09
    rho = np.exp(np.clip(ln_rho, -8.0, 2.0))
    denom = np.maximum(2.0 * sig2_w - rho, 1e-6)
    s2_tot = rho * sig2_w / denom
    t_ratio = 2.0 * (s2_tot - sig2_g) / np.maximum(t_psf, 0.04)

    e1 = e[:, 0]
    e2 = e[:, 1]
    ok = (
        (flags == 0)
        & (w_sel > 0.0)
        & np.isfinite(e1)
        & np.isfinite(e2)
        & np.isfinite(r_naive)
        & (s2n >= 10.0)
        & (t_ratio >= 0.40)
        & (t_ratio <= 15.0)
        & (np.abs(e1) < 1.5)
        & (np.abs(e2) < 1.5)
    )
    return ok, e1, e2, r_naive


def measure_metacal_batch(
    imgs: np.ndarray,
    psfs: np.ndarray,
    sigma_sky: np.ndarray,
    px_scale: np.ndarray,
    seed_base: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run 5-branch `ngmix.metacal.MetacalBootstrapper` GaussFit (`mcal_0.707`, T/T_PSF >= 0.707, S/N >= 10)."""
    n_c = len(imgs)
    rng = np.random.RandomState(seed_base & 0x7FFFFFFF)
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
        types=["noshear", "1p", "1m", "2p", "2m"],
        step=0.01,
        fixnoise=True,
    )

    det = np.zeros(n_c, dtype=bool)
    e1 = np.full(n_c, np.nan, dtype=np.float64)
    e2 = np.full(n_c, np.nan, dtype=np.float64)
    rg = np.full(n_c, np.nan, dtype=np.float64)
    pad = (STAMP_SIZE - MCAL_STAMP_SIZE) // 2
    cen_m = (MCAL_STAMP_SIZE - 1) / 2.0
    cen_p = (PSF_SIZE - 1) / 2.0

    for i in range(n_c):
        rng.seed((seed_base + i) & 0x7FFFFFFF)
        sig = float(sigma_sky[i])
        sc = float(px_scale[i])
        im = imgs[i, pad : pad + MCAL_STAMP_SIZE, pad : pad + MCAL_STAMP_SIZE].astype(np.float64)
        wgt = np.full_like(im, 1.0 / max(sig * sig, 1e-6))
        jac = ngmix.DiagonalJacobian(row=cen_m, col=cen_m, scale=sc)
        p_jac = ngmix.DiagonalJacobian(row=cen_p, col=cen_p, scale=sc)
        psf_obs = ngmix.Observation(image=psfs[i].astype(np.float64), jacobian=p_jac)
        obs = ngmix.Observation(image=im, weight=wgt, jacobian=jac, psf=psf_obs)
        try:
            res, obs_dict = boot.go(obs)
            r0 = res["noshear"]
            tpsf0 = float(obs_dict["noshear"].psf.meta["result"]["T"])
            if r0["flags"] != 0 or tpsf0 <= 0.0:
                continue
            snr = float(r0["s2n"])
            t_rat = float(r0["T"] / tpsf0)
            if not (snr >= 10.0 and 0.707 <= t_rat <= 15.0):
                continue
            if any(res[k]["flags"] != 0 for k in ("1p", "1m", "2p", "2m")):
                continue
            r11 = (float(res["1p"]["g"][0]) - float(res["1m"]["g"][0])) / 0.02
            r22 = (float(res["2p"]["g"][1]) - float(res["2m"]["g"][1])) / 0.02
            r_val = 0.5 * (r11 + r22)
            g1_v, g2_v = float(r0["g"][0]), float(r0["g"][1])
            if np.isfinite(r_val) and 0.05 < r_val < 3.0 and abs(g1_v) < 1.5 and abs(g2_v) < 1.5:
                det[i] = True
                e1[i] = g1_v
                e2[i] = g2_v
                rg[i] = r_val
        except Exception:
            continue
    return det, e1, e2, rg


def _worker_mag_tile(args: tuple) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    tile_info, mag_key, mag_lo, mag_hi, n_pairs, dr1_pool, seed = args
    rng = np.random.default_rng(seed)
    px_scale = float(tile_info["pixel_scale"])
    sig_sky = float(tile_info["sigma_sky_adu"])
    iq = float(tile_info["iqfinal"])
    psf_fwhm_px = iq / px_scale
    gsp = galsim.GSParams(maximum_fft_size=8192)

    # Extract real UNIONS sky stamps (1 per pair, shared between 0/90 and +g/-g for exact CRN!)
    sky_stamps = extract_real_sky_stamps(tile_info, n_pairs, seed + 17)

    # Total objects = 2 * n_pairs (90-deg rotated CRN pairs!)
    n_obj = 2 * n_pairs
    r_arcsec = np.empty(n_obj, dtype=np.float64)
    dx_arcsec = np.empty(n_obj, dtype=np.float64)
    dy_arcsec = np.empty(n_obj, dtype=np.float64)
    on_spike = np.zeros(n_obj, dtype=bool)
    imgs_p = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    imgs_m = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    imgs_p_ctrl = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    imgs_m_ctrl = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    psfs = np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32)
    dx_cen_px = np.empty(n_obj, dtype=np.float64)
    dy_cen_px = np.empty(n_obj, dtype=np.float64)

    # Draw PSF once per tile with slight realistic ellipticity
    psf = galsim.Moffat(beta=PSF_BETA, fwhm=iq * 0.92, gsparams=gsp).shear(g1=0.015, g2=-0.010)
    p_arr = np.asarray(psf.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=px_scale, method="auto").array, dtype=np.float64)
    p_arr = (p_arr / max(float(np.sum(p_arr)), 1e-12)).astype(np.float32)

    # Log-uniform radial sampling across R_EDGES_ARCSEC so every radial bin has rich statistics
    log_r_lo, log_r_hi = math.log(R_EDGES_ARCSEC[0]), math.log(R_EDGES_ARCSEC[-1])
    pool_n = len(dr1_pool["hlr"])

    for p_idx in range(n_pairs):
        r_a = math.exp(float(rng.uniform(log_r_lo, log_r_hi)))
        # Uniform azimuth around the bright star (captures both N-S/E-W spikes and inter-spike halo!)
        theta = float(rng.uniform(0.0, 2.0 * math.pi))
        dx_a = r_a * math.cos(theta)
        dy_a = r_a * math.sin(theta)
        # Check if within 10 deg of N-S or E-W diffraction spike axes
        ang_mod = min(abs((theta % (math.pi / 2.0))), abs((math.pi / 2.0) - (theta % (math.pi / 2.0))))
        is_sp = ang_mod < math.radians(10.0)

        r_mag_star = float(rng.uniform(mag_lo, mag_hi))
        halo_val = float(rng.choice(bright_stars.HALOS))
        fc = (float(rng.uniform(-4000, 4000)), float(rng.uniform(-4000, 4000)))
        star_patch = star_light_on_stamp(
            dx_a / px_scale,
            dy_a / px_scale,
            r_mag=r_mag_star,
            halo_val=halo_val,
            psf_fwhm_px=psf_fwhm_px,
            field_center_px=fc,
        )
        # Combined real UNIONS background + bright star light (same for +g/-g and 90-deg pair!)
        bg_raw = sky_stamps[p_idx].astype(np.float64) + star_patch.astype(np.float64)

        # Draw Euclid DR1 galaxy morphology
        gi = int(rng.integers(0, pool_n))
        hlr_g = float(np.clip(dr1_pool["hlr"][gi], 0.18, 1.4))
        n_ser = float(np.clip(dr1_pool["n"][gi], 0.5, 4.0))
        e_abs = float(np.clip(dr1_pool["e"][gi], 0.0, 0.72))
        phi_g = float(rng.uniform(0.0, math.pi))
        e1_0 = e_abs * math.cos(2.0 * phi_g)
        e2_0 = e_abs * math.sin(2.0 * phi_g)
        # Realistic UNIONS r-band galaxy mag (20.5 - 24.0)
        mag_g = float(rng.uniform(21.0, 23.8))
        flux_g = 10.0 ** (-0.4 * (mag_g - ZP_CFIS))
        dx_sub = float(rng.uniform(-0.5, 0.5)) * px_scale
        dy_sub = float(rng.uniform(-0.5, 0.5)) * px_scale
        ast_dx = float(rng.normal(0.0, ASTROM_DECOUPLED_ARCSEC)) / px_scale
        ast_dy = float(rng.normal(0.0, ASTROM_DECOUPLED_ARCSEC)) / px_scale

        for rot_i, sgn_rot in enumerate((1.0, -1.0)):
            idx = 2 * p_idx + rot_i
            r_arcsec[idx] = r_a
            dx_arcsec[idx] = dx_a
            dy_arcsec[idx] = dy_a
            on_spike[idx] = is_sp
            psfs[idx] = p_arr
            dx_cen_px[idx] = dx_sub / px_scale + ast_dx
            dy_cen_px[idx] = dy_sub / px_scale + ast_dy

            gal0 = galsim.Sersic(n=n_ser, half_light_radius=hlr_g, flux=flux_g, gsparams=gsp).shear(
                g1=sgn_rot * e1_0, g2=sgn_rot * e2_0
            )
            off = galsim.PositionD(dx_sub, dy_sub)
            g_p = galsim.Convolve(gal0.shear(g1=+G_STEP, g2=0.0), psf).drawImage(
                nx=STAMP_SIZE, ny=STAMP_SIZE, scale=px_scale, offset=off, method="auto"
            ).array
            g_m = galsim.Convolve(gal0.shear(g1=-G_STEP, g2=0.0), psf).drawImage(
                nx=STAMP_SIZE, ny=STAMP_SIZE, scale=px_scale, offset=off, method="auto"
            ).array

            # Apply border-median sky subtraction + noise-replaced uberseg identically to +g/-g AND star-OFF control!
            bg_ctrl = sky_stamps[p_idx].astype(np.float64)
            im_p, _ = apply_local_sky_and_uberseg(bg_raw + g_p, sig_sky, np.random.default_rng(seed + 100000 + idx))
            im_m, _ = apply_local_sky_and_uberseg(bg_raw + g_m, sig_sky, np.random.default_rng(seed + 100000 + idx))
            im_p_c, _ = apply_local_sky_and_uberseg(bg_ctrl + g_p, sig_sky, np.random.default_rng(seed + 100000 + idx))
            im_m_c, _ = apply_local_sky_and_uberseg(bg_ctrl + g_m, sig_sky, np.random.default_rng(seed + 100000 + idx))
            imgs_p[idx] = im_p
            imgs_m[idx] = im_m
            imgs_p_ctrl[idx] = im_p_c
            imgs_m_ctrl[idx] = im_m_c

    sig_arr = np.full(n_obj, sig_sky, dtype=np.float64)
    sc_arr = np.full(n_obj, px_scale, dtype=np.float64)

    # Measure decoupled gs_0.4_smooth (star-ON and paired CRN star-OFF control)
    gs_det_p, gs_e1_p, gs_e2_p, gs_rg_p = measure_genshear_batch(
        imgs_p, psfs, sig_arr, sc_arr, dx_cen_px, dy_cen_px, seed_base=seed + 300000
    )
    gs_det_m, gs_e1_m, gs_e2_m, gs_rg_m = measure_genshear_batch(
        imgs_m, psfs, sig_arr, sc_arr, dx_cen_px, dy_cen_px, seed_base=seed + 300000
    )
    gs_det_pc, gs_e1_pc, gs_e2_pc, gs_rg_pc = measure_genshear_batch(
        imgs_p_ctrl, psfs, sig_arr, sc_arr, dx_cen_px, dy_cen_px, seed_base=seed + 300000
    )
    gs_det_mc, gs_e1_mc, gs_e2_mc, gs_rg_mc = measure_genshear_batch(
        imgs_m_ctrl, psfs, sig_arr, sc_arr, dx_cen_px, dy_cen_px, seed_base=seed + 300000
    )

    # Measure mcal_0.707 on the exact same stamps (star-ON and paired CRN star-OFF control)
    mc_det_p, mc_e1_p, mc_e2_p, mc_rg_p = measure_metacal_batch(
        imgs_p, psfs, sig_arr, sc_arr, seed_base=seed + 500000
    )
    mc_det_m, mc_e1_m, mc_e2_m, mc_rg_m = measure_metacal_batch(
        imgs_m, psfs, sig_arr, sc_arr, seed_base=seed + 500000
    )
    mc_det_pc, mc_e1_pc, mc_e2_pc, mc_rg_pc = measure_metacal_batch(
        imgs_p_ctrl, psfs, sig_arr, sc_arr, seed_base=seed + 500000
    )
    mc_det_mc, mc_e1_mc, mc_e2_mc, mc_rg_mc = measure_metacal_batch(
        imgs_m_ctrl, psfs, sig_arr, sc_arr, seed_base=seed + 500000
    )

    return {
        "mag_key": mag_key,
        "tile_id": tile_info["tile_id"],
        "r_arcsec": r_arcsec,
        "dx_arcsec": dx_arcsec,
        "dy_arcsec": dy_arcsec,
        "on_spike": on_spike,
        "gs_det_p": gs_det_p, "gs_e1_p": gs_e1_p, "gs_e2_p": gs_e2_p, "gs_rg_p": gs_rg_p,
        "gs_det_m": gs_det_m, "gs_e1_m": gs_e1_m, "gs_e2_m": gs_e2_m, "gs_rg_m": gs_rg_m,
        "gs_det_pc": gs_det_pc, "gs_e1_pc": gs_e1_pc, "gs_e2_pc": gs_e2_pc, "gs_rg_pc": gs_rg_pc,
        "gs_det_mc": gs_det_mc, "gs_e1_mc": gs_e1_mc, "gs_e2_mc": gs_e2_mc, "gs_rg_mc": gs_rg_mc,
        "mc_det_p": mc_det_p, "mc_e1_p": mc_e1_p, "mc_e2_p": mc_e2_p, "mc_rg_p": mc_rg_p,
        "mc_det_m": mc_det_m, "mc_e1_m": mc_e1_m, "mc_e2_m": mc_e2_m, "mc_rg_m": mc_rg_m,
        "mc_det_pc": mc_det_pc, "mc_e1_pc": mc_e1_pc, "mc_e2_pc": mc_e2_pc, "mc_rg_pc": mc_rg_pc,
        "mc_det_mc": mc_det_mc, "mc_e1_mc": mc_e1_mc, "mc_e2_mc": mc_e2_mc, "mc_rg_mc": mc_rg_mc,
    }


def _profile_from_arrays(
    r: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    e1_p: np.ndarray,
    e2_p: np.ndarray,
    e1_m: np.ndarray,
    e2_m: np.ndarray,
    rg_p: np.ndarray,
    rg_m: np.ndarray,
    det_p: np.ndarray,
    det_m: np.ndarray,
    e1_pc: np.ndarray,
    e2_pc: np.ndarray,
    e1_mc: np.ndarray,
    e2_mc: np.ndarray,
    rg_pc: np.ndarray,
    rg_mc: np.ndarray,
    det_pc: np.ndarray,
    det_mc: np.ndarray,
) -> dict[str, Any]:
    """Paired CRN star-ON minus star-OFF radial Δc_t(r), Δc_x(r), Δm(r), and relative completeness."""
    phi = np.arctan2(dy, dx)
    c2, s2 = np.cos(2.0 * phi), np.sin(2.0 * phi)
    et_p, ex_p = -e1_p * c2 - e2_p * s2, e1_p * s2 - e2_p * c2
    et_m, ex_m = -e1_m * c2 - e2_m * s2, e1_m * s2 - e2_m * c2
    et_pc, ex_pc = -e1_pc * c2 - e2_pc * s2, e1_pc * s2 - e2_pc * c2
    et_mc, ex_mc = -e1_mc * c2 - e2_mc * s2, e1_mc * s2 - e2_mc * c2

    ok_star = det_p & det_m & np.isfinite(e1_p) & np.isfinite(e1_m) & np.isfinite(rg_p) & np.isfinite(rg_m)
    ok_ctrl = det_pc & det_mc & np.isfinite(e1_pc) & np.isfinite(e1_mc) & np.isfinite(rg_pc) & np.isfinite(rg_mc)
    ok_pair = ok_star & ok_ctrl

    bins = []
    for r_lo, r_hi in zip(R_EDGES_ARCSEC[:-1], R_EDGES_ARCSEC[1:]):
        in_b = (r >= r_lo) & (r < r_hi)
        n_tot = int(np.sum(in_b))
        n_star = int(np.sum(in_b & ok_star))
        n_ctrl = int(np.sum(in_b & ok_ctrl))
        mb = in_b & ok_pair
        n_det = int(np.sum(mb))
        rel_comp = float(n_star / max(n_ctrl, 1))
        if n_det < 4:
            bins.append(
                {
                    "r_lo_arcsec": float(r_lo), "r_hi_arcsec": float(r_hi),
                    "r_mid_arcsec": float(math.sqrt(r_lo * r_hi)),
                    "n_total": n_tot, "n_detected": n_det, "completeness": rel_comp,
                    "delta_c_t": float("nan"), "delta_c_t_err": float("nan"),
                    "delta_c_x": float("nan"), "delta_c_x_err": float("nan"),
                    "m": float("nan"), "m_err": float("nan"), "mean_R": float("nan"),
                }
            )
            continue
        r_bar = float(np.mean(0.5 * (rg_p[mb] + rg_m[mb])))
        r_bar_c = float(np.mean(0.5 * (rg_pc[mb] + rg_mc[mb])))
        r_safe = r_bar if abs(r_bar) > 1e-3 else 1e-3
        r_safe_c = r_bar_c if abs(r_bar_c) > 1e-3 else 1e-3

        # Paired CRN star-ON minus star-OFF cancels intrinsic shape noise & real-sky background!
        ct = 0.5 * (et_p[mb] + et_m[mb]) / r_safe - 0.5 * (et_pc[mb] + et_mc[mb]) / r_safe_c
        cx = 0.5 * (ex_p[mb] + ex_m[mb]) / r_safe - 0.5 * (ex_pc[mb] + ex_mc[mb]) / r_safe_c
        m_obj = (e1_p[mb] - e1_m[mb]) / (2.0 * G_STEP * r_safe) - (e1_pc[mb] - e1_mc[mb]) / (2.0 * G_STEP * r_safe_c)

        bins.append(
            {
                "r_lo_arcsec": float(r_lo), "r_hi_arcsec": float(r_hi),
                "r_mid_arcsec": float(math.sqrt(r_lo * r_hi)),
                "n_total": n_tot, "n_detected": n_det, "completeness": rel_comp,
                "delta_c_t": float(np.mean(ct)), "delta_c_t_err": float(np.std(ct, ddof=1) / math.sqrt(n_det)),
                "delta_c_x": float(np.mean(cx)), "delta_c_x_err": float(np.std(cx, ddof=1) / math.sqrt(n_det)),
                "m": float(np.mean(m_obj)), "m_err": float(np.std(m_obj, ddof=1) / math.sqrt(n_det)),
                "mean_R": r_bar,
            }
        )
    return {"bins": bins}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tiles", type=int, default=10)
    ap.add_argument("--pairs-per-tile-mag", type=int, default=180)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    tiles = select_diverse_unions_tiles(args.n_tiles)
    log(f"Selected {len(tiles)} diverse real UNIONS CFIS tiles (IQFINAL: {tiles[0]['iqfinal']:.3f}..{tiles[-1]['iqfinal']:.3f}\")")

    b9 = np.load(BURST9_NPZ, allow_pickle=True)
    dr1_pool = {
        "hlr": np.concatenate([b9[f"dr1_S{i}_hlr"] for i in (1, 2, 3, 4)]),
        "n": np.concatenate([b9[f"dr1_S{i}_n"] for i in (1, 2, 3, 4)]),
        "e": np.concatenate([b9[f"dr1_S{i}_e"] for i in (1, 2, 3, 4)]),
    }

    tasks = []
    for mi, (m_key, m_lo, m_hi) in enumerate(MAG_BINS):
        for ti, tinfo in enumerate(tiles):
            tasks.append((tinfo, m_key, m_lo, m_hi, args.pairs_per_tile_mag, dr1_pool, 202612230 + 1000 * mi + ti))

    log(f"Dispatching {len(tasks)} tile x mag tasks ({len(tasks) * 2 * args.pairs_per_tile_mag} paired galaxies) on {args.workers} workers...")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        chunk_outs = list(ex.map(_worker_mag_tile, tasks))

    out: dict[str, Any] = {
        "schema_version": "r1_w25_bright_stars_part2_v1",
        "blinding_guardrail": "Strictly synthetic/injected Euclid DR1 galaxies + real UNIONS backgrounds + narcissus.images.bright_stars; ZERO real UNIONS galaxy shear, ZERO Q1.",
        "n_tiles": len(tiles),
        "tile_ids": [t["tile_id"] for t in tiles],
        "pairs_per_tile_mag": int(args.pairs_per_tile_mag),
        "r_edges_arcsec": R_EDGES_ARCSEC.tolist(),
        "full_well_adu": float(bright_stars.FULL_WELL),
        "estimators": {"gs_0.4_smooth": {}, "mcal_0.707": {}},
    }

    for m_key, _, _ in MAG_BINS:
        sub = [c for c in chunk_outs if c["mag_key"] == m_key]
        r = np.concatenate([c["r_arcsec"] for c in sub])
        dx = np.concatenate([c["dx_arcsec"] for c in sub])
        dy = np.concatenate([c["dy_arcsec"] for c in sub])
        sp = np.concatenate([c["on_spike"] for c in sub])

        for est, pref in (("gs_0.4_smooth", "gs"), ("mcal_0.707", "mc")):
            dp = np.concatenate([c[f"{pref}_det_p"] for c in sub])
            dm = np.concatenate([c[f"{pref}_det_m"] for c in sub])
            e1p = np.concatenate([c[f"{pref}_e1_p"] for c in sub])
            e2p = np.concatenate([c[f"{pref}_e2_p"] for c in sub])
            e1m = np.concatenate([c[f"{pref}_e1_m"] for c in sub])
            e2m = np.concatenate([c[f"{pref}_e2_m"] for c in sub])
            rgp = np.concatenate([c[f"{pref}_rg_p"] for c in sub])
            rgm = np.concatenate([c[f"{pref}_rg_m"] for c in sub])

            dpc = np.concatenate([c[f"{pref}_det_pc"] for c in sub])
            dmc = np.concatenate([c[f"{pref}_det_mc"] for c in sub])
            e1pc = np.concatenate([c[f"{pref}_e1_pc"] for c in sub])
            e2pc = np.concatenate([c[f"{pref}_e2_pc"] for c in sub])
            e1mc = np.concatenate([c[f"{pref}_e1_mc"] for c in sub])
            e2mc = np.concatenate([c[f"{pref}_e2_mc"] for c in sub])
            rgpc = np.concatenate([c[f"{pref}_rg_pc"] for c in sub])
            rgmc = np.concatenate([c[f"{pref}_rg_mc"] for c in sub])

            full_prof = _profile_from_arrays(
                r, dx, dy, e1p, e2p, e1m, e2m, rgp, rgm, dp, dm, e1pc, e2pc, e1mc, e2mc, rgpc, rgmc, dpc, dmc
            )
            spike_prof = _profile_from_arrays(
                r[sp], dx[sp], dy[sp], e1p[sp], e2p[sp], e1m[sp], e2m[sp], rgp[sp], rgm[sp], dp[sp], dm[sp],
                e1pc[sp], e2pc[sp], e1mc[sp], e2mc[sp], rgpc[sp], rgmc[sp], dpc[sp], dmc[sp],
            )
            off_prof = _profile_from_arrays(
                r[~sp], dx[~sp], dy[~sp], e1p[~sp], e2p[~sp], e1m[~sp], e2m[~sp], rgp[~sp], rgm[~sp], dp[~sp], dm[~sp],
                e1pc[~sp], e2pc[~sp], e1mc[~sp], e2mc[~sp], rgpc[~sp], rgmc[~sp], dpc[~sp], dmc[~sp],
            )
            out["estimators"][est][m_key] = {
                "all_azimuth": full_prof,
                "on_spike": spike_prof,
                "inter_spike": off_prof,
            }
            b0 = full_prof["bins"][0]
            b4 = full_prof["bins"][4]
            log(
                f"{est:13s} r={m_key}: r~{b0['r_mid_arcsec']:4.1f}\" dc_t={b0['delta_c_t']:+.4f}, m={b0['m']:+.4f} | "
                f"r~{b4['r_mid_arcsec']:4.1f}\" dc_t={b4['delta_c_t']:+.4f}, m={b4['m']:+.4f}"
            )

    out["total_runtime_sec"] = float(time.time() - t0)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    log(f"Wrote {OUT_PATH} in {out['total_runtime_sec']:.1f}s")


if __name__ == "__main__":
    main()
