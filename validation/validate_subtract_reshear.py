"""Validation and real-sky proof-of-concept for Tractor + frostz subtract-and-reshear.

Runs two reproducible studies:
  1. ``--mode synthetic``: Controlled multi-redshift blended scenes (4 UNIONS
     tomographic shells with distinct shears ``gamma(z)``, close physical and
     projected blends, C++ GalSim ground-truth rendering across Sersic,
     misaligned Bulge+Disc, and Clumpy/Spiral morphologies, frostz photo-z
     scatter, and faint undetected r=24.5-27 background). Compares Ground Truth,
     Coherent Shear, Standard Balrog Injection, and Tractor + frostz
     Subtract-and-Reshear head-to-head with the exact same MetaCalibration
     estimator, and decomposes the full error budget across a 7-rung ablation
     ladder plus the 4x4 MacCrann et al. (2022) tomographic response matrix.
  2. ``--mode real``: Real-sky UNIONS proof-of-concept on benchmark tiles
     (187.257 and 261.285 on Nibi) using calibrated CFIS r-band coadds,
     empirical 5x5 tile PSFs, Stage 3 Tractor + Stage 4 frostz products, and
     ShapePipe's JAX FusionFilter MetaCalibration. Strictly blind-free: only
     paired (+gamma, -gamma) difference responses and residual/cutout QA are
     measured (never unsheared real E-modes).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import galsim
import jax
import numpy as np
from narcissus.images.reshear import (
    DEFAULT_PRIOR_SIG,
    compose_reduced_shear,
    fit_scenes_jax,
    measure_paired_shear_bias,
    polish_global_fluxes,
    render_sersic_stamps,
    subtract_and_reshear_image,
)
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.spatial import cKDTree

jax.config.update("jax_enable_x64", True)

# UNIONS CFIS r-band constants
PIX_SCALE = 0.1857  # arcsec / pixel
STAMP_N = 51
MCAL_STEP = 0.01
GAMMA_TEST = 0.02
TOMO_EDGES = (0.10, 0.38, 0.55, 0.75, 1.20)
SHELL_GAMMAS = (0.015, 0.025, 0.035, 0.045)  # 3x gradient across bins 1..4
FAINT_BG_GAMMA = 0.050


def _gpu_peak_vram_gb() -> float:
    try:
        dev = jax.devices("gpu")[0]
        stats = dev.memory_stats()
        if stats and "peak_bytes_in_use" in stats:
            return float(stats["peak_bytes_in_use"]) / (1024.0**3)
    except (RuntimeError, IndexError, KeyError, AttributeError):
        return float("nan")
    return float("nan")


def _pad_psf_odd(psf: np.ndarray, target_n: int = STAMP_N) -> np.ndarray:
    """Zero-pad or crop an odd centred PSF stamp to ``(target_n, target_n)``."""
    p = np.asarray(psf, dtype=np.float64)
    cur = p.shape[-1]
    if cur == target_n:
        out = p.copy()
    elif cur < target_n:
        pad = (target_n - cur) // 2
        pad_w = [(0, 0)] * (p.ndim - 2) + [(pad, pad), (pad, pad)]
        out = np.pad(p, pad_w)
    else:
        crop = (cur - target_n) // 2
        out = p[..., crop : crop + target_n, crop : crop + target_n].copy()
    s = np.sum(out, axis=(-2, -1), keepdims=True)
    return out / np.maximum(s, 1e-30)


def _try_build_jax_engine(batch_size: int = 512, *, require: bool = False):
    """Return ShapePipe's exact JAX FusionFilter MetaCal engine if available."""
    try:
        from shapepipe.modules.ngmix_package.jax_backend import JaxEngine

        return JaxEngine(
            metacal_noise="fusion",
            metacal_psf="fitgauss",
            batch_size=batch_size,
            fp32_metacal=False,
        )
    except (ImportError, ModuleNotFoundError, RuntimeError) as exc:
        if require:
            raise RuntimeError(f"Required ShapePipe JaxEngine unavailable: {exc}") from exc
        print(f"[warn] ShapePipe JaxEngine unavailable ({exc}); using GalSim HSM fallback.")
        return None


def _measure_stamps_hsm_fallback(
    stamps: np.ndarray,
    psfs: np.ndarray,
    offsets: np.ndarray,
    sigma_pix: np.ndarray,
) -> dict[str, np.ndarray]:
    """Fast GalSim HSM metacal fallback when ShapePipe JaxEngine is not installed."""
    n = len(stamps)
    e1_ns = np.full(n, np.nan)
    e2_ns = np.full(n, np.nan)
    r11 = np.full(n, np.nan)
    r22 = np.full(n, np.nan)
    s2n = np.full(n, np.nan)
    t_ratio = np.full(n, np.nan)
    flags = np.ones(n, dtype=np.int32)
    sel_1p = np.zeros(n, dtype=bool)
    sel_1m = np.zeros(n, dtype=bool)
    sel_2p = np.zeros(n, dtype=bool)
    sel_2m = np.zeros(n, dtype=bool)

    cen = (stamps.shape[-1] - 1) / 2.0 + 1.0  # 1-based for GalSim
    gsp = galsim.GSParams(folding_threshold=1e-3, maxk_threshold=1e-3)
    for i in range(n):
        im = galsim.Image(stamps[i].astype(np.float64), scale=PIX_SCALE)
        psf_im = galsim.Image(psfs[i].astype(np.float64), scale=PIX_SCALE)
        try:
            psf_mom = galsim.hsm.FindAdaptiveMom(psf_im, strict=False)
            if psf_mom.moments_status != 0:
                continue
            psf_obj = galsim.InterpolatedImage(psf_im, normalization="flux", gsparams=gsp)
            gal_obj = galsim.InterpolatedImage(im, gsparams=gsp)
            reconv = galsim.Gaussian(sigma=psf_mom.moments_sigma * PIX_SCALE * 1.05, gsparams=gsp)
            deconv = galsim.Convolve(gal_obj, galsim.Deconvolve(psf_obj, gsparams=gsp), gsparams=gsp)
            gcen = galsim.PositionD(cen + offsets[i, 1], cen + offsets[i, 0])
            views = {}
            for name, g1s, g2s in (
                ("ns", 0.0, 0.0),
                ("1p", MCAL_STEP, 0.0),
                ("1m", -MCAL_STEP, 0.0),
                ("2p", 0.0, MCAL_STEP),
                ("2m", 0.0, -MCAL_STEP),
            ):
                obj = deconv.shear(g1=g1s, g2=g2s) if (g1s or g2s) else deconv
                sh_im = galsim.Convolve(obj, reconv, gsparams=gsp).drawImage(
                    nx=stamps.shape[-1], ny=stamps.shape[-1], scale=PIX_SCALE, method="no_pixel"
                )
                mom = galsim.hsm.FindAdaptiveMom(sh_im, guess_centroid=gcen, strict=False)
                if mom.moments_status != 0:
                    raise RuntimeError("HSM fail")
                views[name] = mom
            e1_ns[i] = views["ns"].observed_shape.g1
            e2_ns[i] = views["ns"].observed_shape.g2
            r11[i] = (views["1p"].observed_shape.g1 - views["1m"].observed_shape.g1) / (2.0 * MCAL_STEP)
            r22[i] = (views["2p"].observed_shape.g2 - views["2m"].observed_shape.g2) / (2.0 * MCAL_STEP)
            sig_g = views["ns"].moments_sigma
            sig_p = psf_mom.moments_sigma
            t_ratio[i] = max(sig_g * sig_g - sig_p * sig_p, 0.0) / max(sig_p * sig_p, 1e-6)
            s2n[i] = views["ns"].moments_amp / max(sigma_pix[i] * np.sqrt(4.0 * np.pi) * sig_g, 1e-12)
            flags[i] = 0
            for key, arr in (("1p", sel_1p), ("1m", sel_1m), ("2p", sel_2p), ("2m", sel_2m)):
                sg = views[key].moments_sigma
                tr = max(sg * sg - sig_p * sig_p, 0.0) / max(sig_p * sig_p, 1e-6)
                sn = views[key].moments_amp / max(sigma_pix[i] * np.sqrt(4.0 * np.pi) * sg, 1e-12)
                arr[i] = (sn > 10.0) and (tr > 0.4)
        except (RuntimeError, ValueError, galsim.GalSimError):
            continue

    sel_ns = (flags == 0) & (s2n > 10.0) & (t_ratio > 0.4)
    return {
        "e1": e1_ns, "e2": e2_ns, "R11": r11, "R22": r22,
        "s2n": s2n, "t_ratio": t_ratio, "flags": flags,
        "sel_ns": sel_ns, "sel_1p": sel_1p, "sel_1m": sel_1m,
        "sel_2p": sel_2p, "sel_2m": sel_2m,
    }


def measure_stamps_metacal(
    engine: Any,
    stamps: np.ndarray,
    weights: np.ndarray,
    noises: np.ndarray,
    psfs: np.ndarray,
    offsets: np.ndarray,
    *,
    snr_min: float = 10.0,
    tratio_min: float = 0.4,
) -> dict[str, np.ndarray]:
    """Run UNIONS v2.1.0-rc.2 FusionFilter MetaCalibration on ``(N, S, S)`` stamps."""
    n_obj = len(stamps)
    if engine is None:
        sigma_pix = 1.0 / np.sqrt(np.maximum(np.median(weights, axis=(1, 2)), 1e-12))
        return _measure_stamps_hsm_fallback(stamps, psfs, offsets, sigma_pix)

    jac = np.array([[[PIX_SCALE, 0.0], [0.0, PIX_SCALE]]], dtype=np.float64)
    psf_off = np.zeros((1, 2), dtype=np.float64)
    objs = [
        {
            "image": stamps[i : i + 1].astype(np.float64),
            "weight": weights[i : i + 1].astype(np.float64),
            "noise": noises[i : i + 1].astype(np.float64),
            "psf": psfs[i : i + 1].astype(np.float64),
            "jac": jac,
            "offset": offsets[i : i + 1].astype(np.float64),
            "psf_offset": psf_off,
        }
        for i in range(n_obj)
    ]
    cen_sigmas = np.full(n_obj, PIX_SCALE, dtype=np.float64)
    raw = engine.run(objs, cen_sigmas)

    e1 = np.full(n_obj, np.nan)
    e2 = np.full(n_obj, np.nan)
    r11 = np.full(n_obj, np.nan)
    r22 = np.full(n_obj, np.nan)
    s2n = np.full(n_obj, np.nan)
    t_ratio = np.full(n_obj, np.nan)
    flags = np.ones(n_obj, dtype=np.int32)
    sel_ns = np.zeros(n_obj, dtype=bool)
    sel_1p = np.zeros(n_obj, dtype=bool)
    sel_1m = np.zeros(n_obj, dtype=bool)
    sel_2p = np.zeros(n_obj, dtype=bool)
    sel_2m = np.zeros(n_obj, dtype=bool)

    for i, r in enumerate(raw):
        rd = r["resdict"]
        t_psf = float(r["orig"]["T_psf"])
        if not np.isfinite(t_psf) or t_psf <= 0.0:
            continue
        ns = rd["noshear"]
        f_all = max(rd[k]["flags"] for k in ("noshear", "1p", "1m", "2p", "2m"))
        flags[i] = int(f_all)
        if f_all != 0:
            continue
        g_ns = ns["g"]
        e1[i] = float(g_ns[0])
        e2[i] = float(g_ns[1])
        r11[i] = float(rd["1p"]["g"][0] - rd["1m"]["g"][0]) / (2.0 * MCAL_STEP)
        r22[i] = float(rd["2p"]["g"][1] - rd["2m"]["g"][1]) / (2.0 * MCAL_STEP)
        s2n[i] = float(ns["s2n"])
        t_ratio[i] = float(ns["T"]) / t_psf

        def _passes(d: dict[str, Any], tp: float = t_psf) -> bool:
            g = d["g"]
            return (
                d["flags"] == 0
                and np.isfinite(d["s2n"])
                and np.isfinite(d["T"])
                and d["s2n"] > snr_min
                and (d["T"] / tp) > tratio_min
                and d["T"] < 10.0
                and np.hypot(g[0], g[1]) < 0.99
            )

        sel_ns[i] = _passes(ns)
        sel_1p[i] = _passes(rd["1p"])
        sel_1m[i] = _passes(rd["1m"])
        sel_2p[i] = _passes(rd["2p"])
        sel_2m[i] = _passes(rd["2m"])

    return {
        "e1": e1, "e2": e2, "R11": r11, "R22": r22,
        "s2n": s2n, "t_ratio": t_ratio, "flags": flags,
        "sel_ns": sel_ns, "sel_1p": sel_1p, "sel_1m": sel_1m,
        "sel_2p": sel_2p, "sel_2m": sel_2m,
    }


def _verify_metacal_sign_and_null(engine: Any, psf_51: np.ndarray) -> dict[str, float]:
    """Startup null test: isolated noiseless sheared galaxies must give m1=m2=0."""
    n = 16
    rng = np.random.default_rng(2026)
    g_int_1 = rng.uniform(-0.3, 0.3, n)
    g_int_2 = rng.uniform(-0.3, 0.3, n)
    # Exact 90-deg twin pairs for exact cancellation
    g_int_1[n // 2 :] = -g_int_1[: n // 2]
    g_int_2[n // 2 :] = -g_int_2[: n // 2]
    re = np.full(n, 2.2)
    sn = np.full(n, 1.0)
    fl = np.full(n, 500.0)
    ox = np.full(n, 0.31)
    oy = np.full(n, -0.27)
    cen = (STAMP_N - 1) / 2.0
    psfs = np.broadcast_to(psf_51[None], (n, STAMP_N, STAMP_N)).copy()
    wts = np.full((n, STAMP_N, STAMP_N), 1e4, dtype=np.float64)
    nois = np.zeros((n, STAMP_N, STAMP_N), dtype=np.float64)
    offs = np.c_[oy, ox]

    out = {}
    for comp, (dg1, dg2) in (("g1", (GAMMA_TEST, 0.0)), ("g2", (0.0, GAMMA_TEST))):
        g1p, g2p = compose_reduced_shear(g_int_1, g_int_2, dg1, dg2)
        g1m, g2m = compose_reduced_shear(g_int_1, g_int_2, -dg1, -dg2)
        sp = render_sersic_stamps(cen + ox, cen + oy, re, sn, g1p, g2p, fl, psf_51, stamp_s=STAMP_N)
        sm = render_sersic_stamps(cen + ox, cen + oy, re, sn, g1m, g2m, fl, psf_51, stamp_s=STAMP_N)
        mp = measure_stamps_metacal(engine, sp, wts, nois, psfs, offs)
        mm = measure_stamps_metacal(engine, sm, wts, nois, psfs, offs)
        ek = "e1" if comp == "g1" else "e2"
        rk = "R11" if comp == "g1" else "R22"
        res = measure_paired_shear_bias(
            mp[ek], mm[ek], mp[rk], mm[rk], GAMMA_TEST,
            sel_plus=mp["sel_ns"], sel_minus=mm["sel_ns"],
            patch=np.arange(n) % (n // 2),
        )
        out[f"m_{comp}"] = res["m"]
        out[f"R_{comp}"] = res["R_gamma"]
    print(f"[null-check] isolated noiseless m_g1={out['m_g1']*1e3:+.2f}e-3, m_g2={out['m_g2']*1e3:+.2f}e-3, R={out['R_g1']:.4f}")
    assert abs(out["m_g1"]) < 0.015 and abs(out["m_g2"]) < 0.015, f"Sign/null test failed: {out}"
    return out


# ==============================================================================
# PART 1: CONTROLLED SYNTHETIC MULTI-REDSHIFT BLENDED SCENES BENCHMARK
# ==============================================================================

def _build_synthetic_catalog(n_pairs: int, seed: int = 12345) -> dict[str, Any]:
    """Generate ``2 * n_pairs`` 90-deg twin-paired 4-galaxy multi-z blended scenes.

    Scene size is 96 x 96 px (17.8" x 17.8"). Object 0 is the central target;
    objects 1..3 are detected neighbours (object 1 has 45% close blends within
    0.55"-1.50" with 35% same-shell physical pairs and 65% cross-shell projections).
    Also stores morphology parameters for BDF (bulge+disc) and Clumpy (5 knots)
    plus 10 faint undetected r=24.5-27 background galaxies per scene.
    """
    rng = np.random.default_rng(seed)
    n_scenes = 2 * n_pairs
    k_det = 4
    k_bg = 10
    scene_s = 96
    cen = 48.0

    # Allocate per-scene arrays
    x = np.zeros((n_scenes, k_det), dtype=np.float64)
    y = np.zeros((n_scenes, k_det), dtype=np.float64)
    shell = np.zeros((n_scenes, k_det), dtype=np.int32)
    z_true = np.zeros((n_scenes, k_det), dtype=np.float64)
    flux = np.zeros((n_scenes, k_det), dtype=np.float64)
    re_pix = np.zeros((n_scenes, k_det), dtype=np.float64)
    sersic_n = np.zeros((n_scenes, k_det), dtype=np.float64)
    g1_int = np.zeros((n_scenes, k_det), dtype=np.float64)
    g2_int = np.zeros((n_scenes, k_det), dtype=np.float64)
    # Non-Sersic BDF & clump parameters
    bulge_frac = np.zeros((n_scenes, k_det), dtype=np.float64)
    bulge_re_ratio = np.zeros((n_scenes, k_det), dtype=np.float64)
    bulge_g1 = np.zeros((n_scenes, k_det), dtype=np.float64)
    bulge_g2 = np.zeros((n_scenes, k_det), dtype=np.float64)
    n_clumps = 5
    clump_dx = np.zeros((n_scenes, k_det, n_clumps), dtype=np.float64)
    clump_dy = np.zeros((n_scenes, k_det, n_clumps), dtype=np.float64)
    clump_f = np.zeros((n_scenes, k_det, n_clumps), dtype=np.float64)
    # Faint undetected background (r=24.5-27)
    bg_x = np.zeros((n_scenes, k_bg), dtype=np.float64)
    bg_y = np.zeros((n_scenes, k_bg), dtype=np.float64)
    bg_flux = np.zeros((n_scenes, k_bg), dtype=np.float64)
    bg_re = np.zeros((n_scenes, k_bg), dtype=np.float64)
    bg_g1 = np.zeros((n_scenes, k_bg), dtype=np.float64)
    bg_g2 = np.zeros((n_scenes, k_bg), dtype=np.float64)

    is_close_blend = np.zeros(n_scenes, dtype=bool)
    is_same_shell_nbr = np.zeros(n_scenes, dtype=bool)
    r_nbr_arcsec = np.zeros(n_scenes, dtype=np.float64)

    def _draw_mag_flux(n_draw: int, z_arr: np.ndarray) -> np.ndarray:
        # Realistic UNIONS r-band mag distribution (brighter at low z, fainter at high z)
        m_lo = 20.8 + 0.7 * z_arr
        m_hi = np.minimum(24.0 + 0.35 * z_arr, 24.3)
        u = rng.uniform(0.0, 1.0, n_draw)
        # Power-law counts dN/dm ~ 10^(0.35 m)
        alpha = 0.35 * np.log(10.0)
        mag = np.log(np.exp(alpha * m_lo) + u * (np.exp(alpha * m_hi) - np.exp(alpha * m_lo))) / alpha
        # Flux scale: r=24.0 -> 180 ADU with sky_sigma=1.0 (S/N~16 at r=24, S/N~10 at r=24.5)
        return 180.0 * 10.0 ** (-0.4 * (mag - 24.0))

    for p in range(n_pairs):
        i0 = 2 * p
        i1 = 2 * p + 1

        # Central target shell cycles uniformly across 0, 1, 2, 3
        sh0 = p % 4
        shells = np.empty(k_det, dtype=np.int32)
        shells[0] = sh0

        close = (p % 100) < 45  # 45% close blends (<1.5") for sharp close-blend S/N
        if close:
            # 35% physically associated same-shell pair, 65% cross-shell projection
            if rng.uniform() < 0.35:
                shells[1] = sh0
            else:
                others = [s for s in range(4) if s != sh0]
                shells[1] = int(rng.choice(others))
            r1_as = rng.uniform(0.60, 1.48)
        else:
            shells[1] = int(rng.integers(0, 4))
            r1_as = rng.uniform(1.65, 4.50)

        shells[2] = int(rng.integers(0, 4))
        shells[3] = int(rng.integers(0, 4))

        zt = np.array([rng.uniform(TOMO_EDGES[s], TOMO_EDGES[s + 1]) for s in shells])
        fl = _draw_mag_flux(k_det, zt)
        # Size correlates gently with flux/redshift: 1.0 to 3.2 px (0.19" to 0.59")
        re = np.clip(rng.lognormal(np.log(1.85), 0.32, k_det) * (fl / 300.0) ** 0.12, 0.9, 4.0)
        sn = np.clip(rng.lognormal(np.log(1.15), 0.40, k_det), 0.6, 3.8)

        # Intrinsic reduced shears (Rayleigh sigma=0.24, capped at 0.65)
        g_amp = np.minimum(rng.rayleigh(0.22, k_det), 0.65)
        g_phi = rng.uniform(0.0, np.pi, k_det)
        g1 = g_amp * np.cos(2.0 * g_phi)
        g2 = g_amp * np.sin(2.0 * g_phi)

        # Positions relative to center (48, 48)
        dx_rel = np.zeros(k_det)
        dy_rel = np.zeros(k_det)
        dx_rel[0] = rng.uniform(-0.45, 0.45)
        dy_rel[0] = rng.uniform(-0.45, 0.45)
        ang1 = rng.uniform(0.0, 2.0 * np.pi)
        dx_rel[1] = dx_rel[0] + (r1_as / PIX_SCALE) * np.cos(ang1)
        dy_rel[1] = dy_rel[0] + (r1_as / PIX_SCALE) * np.sin(ang1)
        for j in (2, 3):
            rj_px = rng.uniform(2.0, 6.2) / PIX_SCALE
            angj = rng.uniform(0.0, 2.0 * np.pi)
            dx_rel[j] = dx_rel[0] + rj_px * np.cos(angj)
            dy_rel[j] = dy_rel[0] + rj_px * np.sin(angj)

        # BDF bulge parameters (rounder, more compact, misaligned PA)
        bf = rng.uniform(0.15, 0.65, k_det)
        b_ratio = rng.uniform(0.35, 0.60, k_det)
        b_dphi = rng.normal(0.0, np.deg2rad(25.0), k_det)
        b_amp = np.minimum(0.45 * g_amp + rng.rayleigh(0.06, k_det), 0.55)
        bg1_c = b_amp * np.cos(2.0 * (g_phi + b_dphi))
        bg2_c = b_amp * np.sin(2.0 * (g_phi + b_dphi))

        # Clumpy knots: 5 clumps carrying 20% of galaxy flux total
        c_rad = rng.uniform(0.45, 1.55, (k_det, n_clumps)) * re[:, None]
        c_ang = rng.uniform(0.0, 2.0 * np.pi, (k_det, n_clumps))
        cdx = c_rad * np.cos(c_ang)
        cdy = c_rad * np.sin(c_ang)
        cf = rng.uniform(0.025, 0.055, (k_det, n_clumps))
        cf = 0.20 * cf / np.sum(cf, axis=1, keepdims=True)

        # Faint undetected background r=24.5-27.0 within [-28, +28] px of center
        bx_rel = rng.uniform(-28.0, 28.0, k_bg)
        by_rel = rng.uniform(-28.0, 28.0, k_bg)
        bmag = rng.uniform(24.5, 27.0, k_bg)
        bfl = 180.0 * 10.0 ** (-0.4 * (bmag - 24.0))
        bre = rng.uniform(0.65, 1.8, k_bg)
        bga = np.minimum(rng.rayleigh(0.22, k_bg), 0.60)
        bgp = rng.uniform(0.0, np.pi, k_bg)
        bg1_b = bga * np.cos(2.0 * bgp)
        bg2_b = bga * np.sin(2.0 * bgp)

        # Store rot=0 (i0) and exact 90-deg rotated twin (i1: (dx,dy)->(-dy,dx), g->-g)
        for idx_s, rot in ((i0, False), (i1, True)):
            sgn = -1.0 if rot else 1.0
            if not rot:
                x[idx_s] = cen + dx_rel
                y[idx_s] = cen + dy_rel
                clump_dx[idx_s] = cdx
                clump_dy[idx_s] = cdy
                bg_x[idx_s] = cen + bx_rel
                bg_y[idx_s] = cen + by_rel
            else:
                x[idx_s] = cen - dy_rel
                y[idx_s] = cen + dx_rel
                clump_dx[idx_s] = -cdy
                clump_dy[idx_s] = cdx
                bg_x[idx_s] = cen - by_rel
                bg_y[idx_s] = cen + bx_rel
            shell[idx_s] = shells
            z_true[idx_s] = zt
            flux[idx_s] = fl
            re_pix[idx_s] = re
            sersic_n[idx_s] = sn
            g1_int[idx_s] = sgn * g1
            g2_int[idx_s] = sgn * g2
            bulge_frac[idx_s] = bf
            bulge_re_ratio[idx_s] = b_ratio
            bulge_g1[idx_s] = sgn * bg1_c
            bulge_g2[idx_s] = sgn * bg2_c
            clump_f[idx_s] = cf
            bg_flux[idx_s] = bfl
            bg_re[idx_s] = bre
            bg_g1[idx_s] = sgn * bg1_b
            bg_g2[idx_s] = sgn * bg2_b
            is_close_blend[idx_s] = close
            is_same_shell_nbr[idx_s] = (shells[1] == shells[0])
            r_nbr_arcsec[idx_s] = r1_as

    # frostz-like photo-z scatter: sigma_NMAD = 0.024*(1+z) + 2% catastrophic outliers
    z_phot = z_true + rng.normal(0.0, 0.024 * (1.0 + z_true))
    outlier = rng.uniform(0.0, 1.0, z_true.shape) < 0.02
    z_phot[outlier] = rng.uniform(0.12, 1.18, int(np.sum(outlier)))
    z_phot = np.clip(z_phot, 0.10, 1.199)
    shell_phot = np.clip(np.digitize(z_phot, TOMO_EDGES) - 1, 0, 3).astype(np.int32)

    return {
        "n_pairs": n_pairs,
        "n_scenes": n_scenes,
        "scene_s": scene_s,
        "x": x, "y": y, "shell": shell, "z_true": z_true,
        "z_phot": z_phot, "shell_phot": shell_phot,
        "flux": flux, "re_pix": re_pix, "sersic_n": sersic_n,
        "g1_int": g1_int, "g2_int": g2_int,
        "bulge_frac": bulge_frac, "bulge_re_ratio": bulge_re_ratio,
        "bulge_g1": bulge_g1, "bulge_g2": bulge_g2,
        "clump_dx": clump_dx, "clump_dy": clump_dy, "clump_f": clump_f,
        "bg_x": bg_x, "bg_y": bg_y, "bg_flux": bg_flux,
        "bg_re": bg_re, "bg_g1": bg_g1, "bg_g2": bg_g2,
        "is_close_blend": is_close_blend,
        "is_same_shell_nbr": is_same_shell_nbr,
        "r_nbr_arcsec": r_nbr_arcsec,
        "pair_id": np.arange(n_scenes, dtype=np.int64) // 2,
    }


def _render_galsim_chunk(args: tuple[Any, ...]) -> np.ndarray:
    """Worker rendering a slice of synthetic scenes with C++ GalSim (zero inverse crime)."""
    (
        sl_start, sl_end, cat_sub, psf_arr, morph, gammas_det, gamma_bg,
        add_faint_bg, only_target_idx, shear_pos,
    ) = args
    scene_s = int(cat_sub["scene_s"])
    cen = (scene_s - 1) / 2.0
    gsp = galsim.GSParams(folding_threshold=2e-3, maxk_threshold=2e-3)
    psf_gs = galsim.InterpolatedImage(
        galsim.Image(psf_arr.astype(np.float64), scale=1.0),
        normalization="flux",
        gsparams=gsp,
    )

    n_sub = sl_end - sl_start
    imgs = np.zeros((n_sub, scene_s, scene_s), dtype=np.float32)

    for loc_i in range(n_sub):
        objs: list[galsim.GSObject] = []
        k_iter = [only_target_idx] if only_target_idx is not None else range(cat_sub["x"].shape[1])
        for j in k_iter:
            fl = float(cat_sub["flux"][loc_i, j])
            re = float(cat_sub["re_pix"][loc_i, j])
            sn = float(cat_sub["sersic_n"][loc_i, j])
            g1 = float(cat_sub["g1_int"][loc_i, j])
            g2 = float(cat_sub["g2_int"][loc_i, j])
            gam = float(gammas_det[loc_i, j])
            dx = float(cat_sub["x"][loc_i, j]) - cen
            dy = float(cat_sub["y"][loc_i, j]) - cen
            if shear_pos and gam != 0.0:
                fac = 1.0 / np.sqrt(max(1.0 - gam * gam, 1e-6))
                dx = fac * (1.0 + gam) * dx
                dy = fac * (1.0 - gam) * dy

            if morph == "sersic":
                if abs(sn - 1.0) < 1e-3:
                    gal: galsim.GSObject = galsim.Exponential(half_light_radius=re, flux=fl, gsparams=gsp)
                else:
                    gal = galsim.Sersic(n=sn, half_light_radius=re, flux=fl, gsparams=gsp)
                gal = gal.shear(g1=g1, g2=g2)
            else:
                bf = float(cat_sub["bulge_frac"][loc_i, j])
                re_b = re * float(cat_sub["bulge_re_ratio"][loc_i, j])
                f_base = fl * (0.80 if morph == "clumpy" else 1.0)
                disc = galsim.Exponential(half_light_radius=re, flux=f_base * (1.0 - bf), gsparams=gsp).shear(g1=g1, g2=g2)
                bulge = galsim.DeVaucouleurs(half_light_radius=re_b, flux=f_base * bf, gsparams=gsp).shear(
                    g1=float(cat_sub["bulge_g1"][loc_i, j]),
                    g2=float(cat_sub["bulge_g2"][loc_i, j]),
                )
                comps: list[galsim.GSObject] = [disc, bulge]
                if morph == "clumpy":
                    sig_c = max(0.25 * re, 0.35)
                    for c in range(cat_sub["clump_f"].shape[2]):
                        cf = fl * float(cat_sub["clump_f"][loc_i, j, c])
                        cdx = float(cat_sub["clump_dx"][loc_i, j, c])
                        cdy = float(cat_sub["clump_dy"][loc_i, j, c])
                        comps.append(
                            galsim.Gaussian(sigma=sig_c, flux=cf, gsparams=gsp).shift(cdx, cdy)
                        )
                gal = galsim.Add(comps, gsparams=gsp)

            if gam != 0.0:
                gal = gal.shear(g1=gam, g2=0.0)
            objs.append(gal.shift(dx, dy))

        if add_faint_bg and only_target_idx is None:
            for b in range(cat_sub["bg_x"].shape[1]):
                bgal = galsim.Exponential(
                    half_light_radius=float(cat_sub["bg_re"][loc_i, b]),
                    flux=float(cat_sub["bg_flux"][loc_i, b]),
                    gsparams=gsp,
                ).shear(
                    g1=float(cat_sub["bg_g1"][loc_i, b]),
                    g2=float(cat_sub["bg_g2"][loc_i, b]),
                )
                if gamma_bg != 0.0:
                    bgal = bgal.shear(g1=gamma_bg, g2=0.0)
                bgal = bgal.shift(
                    float(cat_sub["bg_x"][loc_i, b]) - cen,
                    float(cat_sub["bg_y"][loc_i, b]) - cen,
                )
                objs.append(bgal)

        scene_obj = galsim.Convolve(galsim.Add(objs, gsparams=gsp), psf_gs, gsparams=gsp)
        im = scene_obj.drawImage(
            nx=scene_s, ny=scene_s, scale=1.0, method="no_pixel", dtype=np.float32
        )
        imgs[loc_i] = im.array
    return imgs


def _render_scenes_galsim(
    cat: dict[str, Any],
    psf_arr: np.ndarray,
    morph: str,
    gammas_det: np.ndarray,
    *,
    gamma_bg: float = 0.0,
    add_faint_bg: bool = False,
    only_target_idx: int | None = None,
    shear_pos: bool = False,
    n_workers: int = 1,
) -> np.ndarray:
    """Render all scenes with C++ GalSim (optionally parallelized on cluster nodes)."""
    n_sc = cat["n_scenes"]
    sub_keys = [
        "x", "y", "flux", "re_pix", "sersic_n", "g1_int", "g2_int",
        "bulge_frac", "bulge_re_ratio", "bulge_g1", "bulge_g2",
        "clump_dx", "clump_dy", "clump_f",
        "bg_x", "bg_y", "bg_flux", "bg_re", "bg_g1", "bg_g2",
    ]
    if n_workers <= 1 or n_sc < 32:
        sub = {k: cat[k] for k in sub_keys}
        sub["scene_s"] = cat["scene_s"]
        return _render_galsim_chunk(
            (0, n_sc, sub, psf_arr, morph, gammas_det, gamma_bg, add_faint_bg, only_target_idx, shear_pos)
        )

    chunks = np.array_split(np.arange(n_sc), n_workers)
    tasks = []
    for ch in chunks:
        if len(ch) == 0:
            continue
        s0, s1 = int(ch[0]), int(ch[-1]) + 1
        sub = {k: cat[k][s0:s1] for k in sub_keys}
        sub["scene_s"] = cat["scene_s"]
        tasks.append(
            (s0, s1, sub, psf_arr, morph, gammas_det[s0:s1], gamma_bg, add_faint_bg, only_target_idx, shear_pos)
        )
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        parts = list(pool.map(_render_galsim_chunk, tasks))
    return np.concatenate(parts, axis=0)


def _build_noisefill_masks(
    stamp_n: int,
    x0_st: np.ndarray,
    y0_st: np.ndarray,
    nbr_xy_st: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    min_deblend_pix: float = 8.1,
    r_keep_pix: float = 6.5,
) -> np.ndarray:
    """Build ``(N, S, S)`` ShapePipe-style foreign-island noisefill masks.

    Masks compact circular footprints around distant detected neighbours at
    separation ``>= min_deblend_pix`` (default 8.1 px = 1.50", matching UNIONS
    v2.1.0-rc.2's blend cliff), while keeping the target's core and wings out to
    ``r_keep_pix`` (6.5 px = 1.21") and all close blends (< 1.50") completely
    unchopped so MetaCalibration has zero aperture-truncation bias on isolated
    galaxies and sees the full close-blend response.
    """
    n_obj = len(x0_st)
    yy, xx = np.mgrid[:stamp_n, :stamp_n].astype(np.float32)
    masks = np.zeros((n_obj, stamp_n, stamp_n), dtype=bool)
    min_d2 = float(min_deblend_pix) ** 2
    for i in range(n_obj):
        nx, ny, nre = nbr_xy_st[i]
        if len(nx) == 0:
            continue
        x0, y0 = float(x0_st[i]), float(y0_st[i])
        sep2 = (nx - x0) ** 2 + (ny - y0) ** 2
        keep = sep2 >= min_d2
        if not np.any(keep):
            continue
        nx_k = nx[keep].astype(np.float32)
        ny_k = ny[keep].astype(np.float32)
        re_k = nre[keep].astype(np.float32)
        sep_k = np.sqrt(sep2[keep]).astype(np.float32)
        m_i = np.zeros((stamp_n, stamp_n), dtype=bool)
        for j in range(len(nx_k)):
            r_mask = min(float(sep_k[j]) - r_keep_pix, max(4.5, 2.5 * float(re_k[j])))
            if r_mask > 0.5:
                m_i |= ((xx - nx_k[j]) ** 2 + (yy - ny_k[j]) ** 2) <= (r_mask * r_mask)
        masks[i] = m_i
    return masks


def _extract_target_stamps(
    scenes_img: np.ndarray,
    x_tgt: np.ndarray,
    y_tgt: np.ndarray,
    stamp_n: int = STAMP_N,
    *,
    uberseg_mask: np.ndarray | None = None,
    fill_noise: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(N, stamp_n, stamp_n)`` stamps around target 0 + subpixel ``(dy, dx)`` offsets."""
    n_sc = len(scenes_img)
    half = stamp_n // 2
    ix = np.round(x_tgt).astype(np.int64)
    iy = np.round(y_tgt).astype(np.int64)
    stamps = np.empty((n_sc, stamp_n, stamp_n), dtype=np.float32)
    for i in range(n_sc):
        stamps[i] = scenes_img[i, iy[i] - half : iy[i] + half + 1, ix[i] - half : ix[i] + half + 1]
    if uberseg_mask is not None and fill_noise is not None:
        stamps = np.where(uberseg_mask, fill_noise, stamps).astype(np.float32)
    offsets = np.c_[y_tgt - iy, x_tgt - ix]
    return stamps, offsets


def _fit_scenes_batch_tractor(
    scenes_img: np.ndarray,
    sky_sigma: float,
    cat: dict[str, Any],
    psf_arr: np.ndarray,
    *,
    prior_sig: tuple[float, ...] = DEFAULT_PRIOR_SIG,
    n_iter: int = 12,
    polish_flux: bool = False,
) -> dict[str, np.ndarray]:
    """Run batched JAX Tractor fitting across all ``N`` 4-galaxy synthetic scenes.

    Fits all 4 galaxies simultaneously inside each 96x96 scene using a single
    batched kernel (exact K=4 joint deblending) so 2,000 scenes run in ~1s on H100.
    """
    from narcissus.images.reshear import _make_fit_kernel, precompute_psf_k

    n_sc, s_val, _ = scenes_img.shape
    k_det = cat["x"].shape[1]
    # Fit inside the central 64x64 cutout where all 4 galaxies sit cleanly.
    fit_s = 64
    lo = (s_val - fit_s) // 2
    data_cut = scenes_img[:, lo : lo + fit_s, lo : lo + fit_s].astype(np.float32)
    iv_val = 1.0 / max(sky_sigma * sky_sigma, 1e-8)
    ivar_cut = np.full_like(data_cut, iv_val, dtype=np.float32)

    psf_k = precompute_psf_k(psf_arr, 2 * fit_s)
    psf_k_b = np.broadcast_to(np.asarray(psf_k)[None], (n_sc,) + psf_k.shape)

    x_all = cat["x"] - lo
    y_all = cat["y"] - lo
    re_init = np.clip(cat["re_pix"] * 0.9 + 0.2, 0.5, 10.0)

    # Fit each object as target 0 (with the other 3 as joint neighbours) OR extract all K
    # from a single K=4 joint fit per scene! Extracting all K jointly from one K=4 fit
    # guarantees exact global flux consistency within each scene!
    fit_fn = _make_fit_kernel(fit_s, k_det, n_iter, False)
    psig_jax = jax.numpy.asarray(prior_sig, dtype=jax.numpy.float32)

    x_fit = np.zeros((n_sc, k_det), dtype=np.float64)
    y_fit = np.zeros((n_sc, k_det), dtype=np.float64)
    re_fit = np.zeros((n_sc, k_det), dtype=np.float64)
    n_fit = np.zeros((n_sc, k_det), dtype=np.float64)
    g1_fit = np.zeros((n_sc, k_det), dtype=np.float64)
    g2_fit = np.zeros((n_sc, k_det), dtype=np.float64)
    fl_fit = np.zeros((n_sc, k_det), dtype=np.float64)
    rchisq_fit = np.zeros((n_sc, k_det), dtype=np.float64)
    fracflux_fit = np.zeros((n_sc, k_det), dtype=np.float64)

    # Rotate each source j into slot 0 so we test the exact per-target Stage 3 Tractor
    # architecture (where each object is fitted as target 0 with its K-1 neighbours!).
    chunk = 256
    for j in range(k_det):
        order = [j] + [m for m in range(k_det) if m != j]
        x0_j = x_all[:, order].astype(np.float32)
        y0_j = y_all[:, order].astype(np.float32)
        th0_j = np.zeros((n_sc, k_det, 6), dtype=np.float32)
        th0_j[..., 2] = np.log(re_init[:, order]).astype(np.float32)
        th0_j[..., 3] = np.float32(1.2)
        pt_j = np.zeros((n_sc, k_det), dtype=bool)
        act_j = np.ones((n_sc, k_det), dtype=bool)
        free_j = np.ones((n_sc, k_det), dtype=bool)

        for st in range(0, n_sc, chunk):
            sl = slice(st, min(st + chunk, n_sc))
            th_o, fl_o, _fe_o, rc_o, ff_o = fit_fn(
                jax.numpy.asarray(data_cut[sl]),
                jax.numpy.asarray(ivar_cut[sl]),
                jax.numpy.asarray(psf_k_b[sl]),
                jax.numpy.asarray(x0_j[sl]),
                jax.numpy.asarray(y0_j[sl]),
                jax.numpy.asarray(th0_j[sl]),
                jax.numpy.asarray(pt_j[sl]),
                jax.numpy.asarray(act_j[sl]),
                jax.numpy.asarray(free_j[sl]),
                psig_jax,
            )
            th_np = np.asarray(th_o)
            x_fit[sl, j] = x0_j[sl, 0] + lo + th_np[:, 0]
            y_fit[sl, j] = y0_j[sl, 0] + lo + th_np[:, 1]
            re_fit[sl, j] = np.exp(th_np[:, 2])
            n_fit[sl, j] = th_np[:, 3]
            g1_fit[sl, j] = th_np[:, 4]
            g2_fit[sl, j] = th_np[:, 5]
            fl_fit[sl, j] = np.asarray(fl_o)
            rchisq_fit[sl, j] = np.asarray(rc_o)
            fracflux_fit[sl, j] = np.asarray(ff_o)

    if polish_flux:
        iv_full = np.full((s_val, s_val), iv_val, dtype=np.float32)
        for i in range(n_sc):
            fl_fit[i] = polish_global_fluxes(
                scenes_img[i], iv_full, x_fit[i], y_fit[i],
                re_fit[i], n_fit[i], g1_fit[i], g2_fit[i],
                fl_fit[i], psf_arr, n_sweeps=8,
            )

    return {
        "x": x_fit, "y": y_fit, "re_pix": re_fit, "sersic_n": n_fit,
        "g1": g1_fit, "g2": g2_fit, "flux": np.maximum(fl_fit, 0.0),
        "rchisq": rchisq_fit, "fracflux": fracflux_fit,
    }


def _reshear_scenes_batch(
    base_scenes: np.ndarray,
    fit: dict[str, np.ndarray],
    psf_arr: np.ndarray,
    gammas_det: np.ndarray,
    *,
    return_model: bool = False,
    shear_positions: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Batched JAX subtract-and-reshear across ``(N, S, S)`` synthetic scenes."""
    from narcissus.images.reshear import _make_delta_kernel, precompute_psf_k

    n_sc, s_val, _ = base_scenes.shape
    k_det = fit["x"].shape[1]
    psf_k = precompute_psf_k(psf_arr, 2 * s_val)
    kern = _make_delta_kernel(s_val, return_model)

    g1_0 = fit["g1"].reshape(-1).astype(np.float32)
    g2_0 = fit["g2"].reshape(-1).astype(np.float32)
    gam_f = gammas_det.reshape(-1).astype(np.float32)
    g1_1, g2_1 = compose_reduced_shear(g1_0, g2_0, gam_f, np.zeros_like(gam_f))

    sx0 = fit["x"].reshape(-1).astype(np.float32)
    sy0 = fit["y"].reshape(-1).astype(np.float32)
    if shear_positions:
        cen = np.float32(0.5 * (s_val - 1.0))
        fac = 1.0 / np.sqrt(np.maximum(1.0 - gam_f * gam_f, 1e-6))
        sx1 = (cen + fac * (1.0 + gam_f) * (sx0 - cen)).astype(np.float32)
        sy1 = (cen + fac * (1.0 - gam_f) * (sy0 - cen)).astype(np.float32)
    else:
        sx1, sy1 = sx0, sy0
    lr = np.log(np.clip(fit["re_pix"].reshape(-1), 0.02, 120.0)).astype(np.float32)
    ns = np.clip(fit["sersic_n"].reshape(-1), 0.5, 6.0).astype(np.float32)
    fl = fit["flux"].reshape(-1).astype(np.float32)
    pt = np.zeros(len(sx0), dtype=bool)

    delta_all = np.zeros((n_sc, s_val, s_val), dtype=np.float32)
    model_all = np.zeros((n_sc, s_val, s_val), dtype=np.float32) if return_model else None
    n_tot = len(sx0)
    chunk = 512
    psf_k_ch = np.broadcast_to(np.asarray(psf_k)[None], (chunk,) + psf_k.shape)

    for st in range(0, n_tot, chunk):
        en = min(st + chunk, n_tot)
        m = en - st
        out = kern(
            jax.numpy.asarray(sx0[st:en]),
            jax.numpy.asarray(sy0[st:en]),
            jax.numpy.asarray(sx1[st:en]),
            jax.numpy.asarray(sy1[st:en]),
            jax.numpy.asarray(lr[st:en]),
            jax.numpy.asarray(ns[st:en]),
            jax.numpy.asarray(g1_0[st:en]),
            jax.numpy.asarray(g2_0[st:en]),
            jax.numpy.asarray(g1_1[st:en]),
            jax.numpy.asarray(g2_1[st:en]),
            jax.numpy.asarray(pt[st:en]),
            jax.numpy.asarray(fl[st:en]),
            jax.numpy.asarray(psf_k_ch[:m]),
        )
        if return_model:
            m1_np = np.asarray(out[0], dtype=np.float32)
            m0_np = np.asarray(out[1], dtype=np.float32)
            d_np = m1_np - m0_np
            for loc_k in range(m):
                sc_i = (st + loc_k) // k_det
                delta_all[sc_i] += d_np[loc_k]
                assert model_all is not None
                model_all[sc_i] += m0_np[loc_k]
        else:
            d_np = np.asarray(out, dtype=np.float32)
            for loc_k in range(m):
                sc_i = (st + loc_k) // k_det
                delta_all[sc_i] += d_np[loc_k]

    return (base_scenes + delta_all).astype(np.float32), model_all


def _summarize_bias_splits(
    mp: dict[str, np.ndarray],
    mm: dict[str, np.ndarray],
    gamma_eff_per_obj: np.ndarray,
    cat: dict[str, Any],
    *,
    shell_col: str = "shell",
    extra_sel_p: np.ndarray | None = None,
    extra_sel_m: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute per-bin, all, close-blend (<1.5"), isolated (>=1.5"), and UNIONS-weighted m."""
    # Stratify jackknife patches over groups of 4 pairs so every patch holds all 4 redshift shells equally!
    patch = (cat["pair_id"] // 4) % 20
    sh = cat[shell_col][:, 0]
    close = cat["is_close_blend"]
    sp_base = mp["sel_ns"] if extra_sel_p is None else (mp["sel_ns"] & extra_sel_p)
    sm_base = mm["sel_ns"] if extra_sel_m is None else (mm["sel_ns"] & extra_sel_m)

    def _calc(mask: np.ndarray) -> dict[str, float]:
        sp = sp_base & mask
        sm = sm_base & mask
        if np.sum(sp) < 4 or np.sum(sm) < 4:
            return {"m": float("nan"), "m_err": float("nan"), "g_hat": float("nan"), "n": 0}
        # Effective true shear averaged over selected galaxies
        g_bar = 0.5 * (float(np.mean(gamma_eff_per_obj[sp])) + float(np.mean(gamma_eff_per_obj[sm])))
        res = measure_paired_shear_bias(
            mp["e1"], mm["e1"], mp["R11"], mm["R11"], g_bar,
            sel_plus=sp, sel_minus=sm,
            sel_plus_1p=mp["sel_1p"] & mask, sel_plus_1m=mp["sel_1m"] & mask,
            sel_minus_1p=mm["sel_1p"] & mask, sel_minus_1m=mm["sel_1m"] & mask,
            mcal_step=MCAL_STEP, patch=patch,
        )
        res["gamma_bar"] = g_bar
        return res

    out: dict[str, Any] = {
        "all": _calc(np.ones(len(sh), dtype=bool)),
        "close_lt_1p5": _calc(close),
        "isolated_ge_1p5": _calc(~close),
        "bins": [_calc(sh == b) for b in range(4)],
    }
    # UNIONS-weighted combination matching 7.9% close-blend (<1.5") fraction
    mc = out["close_lt_1p5"]["m"]
    mi = out["isolated_ge_1p5"]["m"]
    ec = out["close_lt_1p5"]["m_err"]
    ei = out["isolated_ge_1p5"]["m_err"]
    w_close = 0.079
    out["unions_weighted"] = {
        "m": float(w_close * mc + (1.0 - w_close) * mi),
        "m_err": float(np.hypot(w_close * ec, (1.0 - w_close) * ei)),
        "m_shear": float(w_close * out["close_lt_1p5"]["m_shear"] + (1.0 - w_close) * out["isolated_ge_1p5"]["m_shear"]),
        "m_shear_err": float(np.hypot(w_close * out["close_lt_1p5"]["m_shear_err"], (1.0 - w_close) * out["isolated_ge_1p5"]["m_shear_err"])),
    }
    return out


def _detect_near_center(scenes_img: np.ndarray, x0: np.ndarray, y0: np.ndarray, sky_sigma: float) -> np.ndarray:
    """PSF-matched peak re-detection check (mimics SExtractor detection response)."""
    n_sc = len(scenes_img)
    det = np.zeros(n_sc, dtype=bool)
    for i in range(n_sc):
        sm = uniform_filter(scenes_img[i], size=3)
        peaks = (sm == maximum_filter(sm, size=5)) & (sm > 1.8 * sky_sigma)
        ix, iy = round(x0[i]), round(y0[i])
        det[i] = bool(np.any(peaks[iy - 2 : iy + 3, ix - 2 : ix + 3]))
    return det


def run_synthetic_benchmark(
    out_dir: Path,
    *,
    n_pairs: int = 800,
    n_workers: int = 4,
    batch_size: int = 512,
    require_jax_engine: bool = False,
) -> dict[str, Any]:
    """Run the full 4-estimator synthetic multi-z benchmark and 7-rung ablation ladder."""
    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    psf_31 = galsim.Moffat(beta=3.5, fwhm=0.72 / PIX_SCALE).drawImage(
        nx=31, ny=31, scale=1.0, method="auto"
    ).array
    psf_31 = (psf_31 / psf_31.sum()).astype(np.float32)
    psf_51 = _pad_psf_odd(psf_31, STAMP_N)

    engine = _try_build_jax_engine(batch_size=batch_size, require=require_jax_engine)
    null_res = _verify_metacal_sign_and_null(engine, psf_51)

    cat = _build_synthetic_catalog(n_pairs=n_pairs, seed=20261219)
    n_sc = cat["n_scenes"]
    sky_sigma = 1.0
    rng_noise = np.random.default_rng(77777)
    # Fixed CRN sky noise per scene, CRN metacal fixnoise, and foreign-island noisefill masks
    sky_noise = rng_noise.normal(0.0, sky_sigma, size=(n_sc, cat["scene_s"], cat["scene_s"])).astype(np.float32)
    sky_noise_indep = rng_noise.normal(0.0, sky_sigma, size=(n_sc, cat["scene_s"], cat["scene_s"])).astype(np.float32)
    mcal_noise = rng_noise.normal(0.0, sky_sigma, size=(n_sc, STAMP_N, STAMP_N)).astype(np.float64)
    fill_noise = rng_noise.normal(0.0, sky_sigma, size=(n_sc, STAMP_N, STAMP_N)).astype(np.float32)

    half = STAMP_N // 2
    ix0 = np.round(cat["x"][:, 0]).astype(np.int64)
    iy0 = np.round(cat["y"][:, 0]).astype(np.int64)
    x0_st = cat["x"][:, 0] - (ix0 - half)
    y0_st = cat["y"][:, 0] - (iy0 - half)
    nbr_xy_st = [
        (cat["x"][i, 1:] - (ix0[i] - half), cat["y"][i, 1:] - (iy0[i] - half), cat["re_pix"][i, 1:])
        for i in range(n_sc)
    ]
    ub_mask = _build_noisefill_masks(STAMP_N, x0_st, y0_st, nbr_xy_st, min_deblend_pix=8.1, r_keep_pix=6.5)
    wts = np.where(ub_mask, 0.0, 1.0 / (sky_sigma * sky_sigma)).astype(np.float64)
    psfs_b = np.broadcast_to(psf_51[None], (n_sc, STAMP_N, STAMP_N)).copy()

    gam_true_z = np.asarray(SHELL_GAMMAS, dtype=np.float64)[cat["shell"]]
    gam_phot_z = np.asarray(SHELL_GAMMAS, dtype=np.float64)[cat["shell_phot"]]
    gam_coh = np.full_like(gam_true_z, GAMMA_TEST)
    gam_zero = np.zeros_like(gam_true_z)

    def _measure_pair(img_p: np.ndarray, img_m: np.ndarray):
        sp, off = _extract_target_stamps(
            img_p, cat["x"][:, 0], cat["y"][:, 0], uberseg_mask=ub_mask, fill_noise=fill_noise
        )
        sm, _ = _extract_target_stamps(
            img_m, cat["x"][:, 0], cat["y"][:, 0], uberseg_mask=ub_mask, fill_noise=fill_noise
        )
        mp = measure_stamps_metacal(engine, sp, wts, mcal_noise, psfs_b, off)
        mm = measure_stamps_metacal(engine, sm, wts, mcal_noise, psfs_b, off)
        return mp, mm

    results: dict[str, Any] = {
        "config": {
            "n_pairs": n_pairs,
            "n_scenes": n_sc,
            "pix_scale": PIX_SCALE,
            "psf_fwhm_arcsec": 0.72,
            "sky_sigma": sky_sigma,
            "tomo_edges": list(TOMO_EDGES),
            "shell_gammas": list(SHELL_GAMMAS),
            "faint_bg_gamma": FAINT_BG_GAMMA,
            "engine": "shapepipe_jax_fusion" if engine is not None else "galsim_hsm",
        },
        "null_check": null_res,
        "ablations": {},
    }

    # --- Rung 0 & 1: Pure Sersic truth (oracle noiseless vs noisy Tractor default vs weak prior) ---
    print("[syn] Rendering pure Sersic truth scenes (GalSim)...")
    s0_clean = _render_scenes_galsim(cat, psf_31, "sersic", gam_zero, n_workers=n_workers)
    s0_gt_p = _render_scenes_galsim(cat, psf_31, "sersic", gam_true_z, n_workers=n_workers)
    s0_gt_m = _render_scenes_galsim(cat, psf_31, "sersic", -gam_true_z, n_workers=n_workers)
    s0_noisy = s0_clean + sky_noise

    # Ground truth on pure Sersic noisy scenes
    mp_gt_ser, mm_gt_ser = _measure_pair(s0_gt_p + sky_noise, s0_gt_m + sky_noise)
    results["ablations"]["sersic_ground_truth"] = _summarize_bias_splits(
        mp_gt_ser, mm_gt_ser, gam_true_z[:, 0], cat
    )

    # Rung 0: Oracle-model subtract-and-reshear (noiseless Tractor fit on pure Sersic)
    fit_ser_oracle = _fit_scenes_batch_tractor(
        s0_clean, 0.05, cat, psf_31, prior_sig=(2.0, 2.0, 3.0, 3.0, 2.0, 2.0), n_iter=15
    )
    sr0_p, _ = _reshear_scenes_batch(s0_noisy, fit_ser_oracle, psf_31, gam_true_z)
    sr0_m, _ = _reshear_scenes_batch(s0_noisy, fit_ser_oracle, psf_31, -gam_true_z)
    mp_sr0, mm_sr0 = _measure_pair(sr0_p, sr0_m)
    results["ablations"]["rung0_sersic_oracle"] = _summarize_bias_splits(
        mp_sr0, mm_sr0, gam_true_z[:, 0], cat
    )

    # Rung 1a: Noisy Tractor fit (default PRIOR_SIG with sigma_g = 0.25)
    fit_ser_def = _fit_scenes_batch_tractor(s0_noisy, sky_sigma, cat, psf_31, prior_sig=DEFAULT_PRIOR_SIG)
    sr1a_p, _ = _reshear_scenes_batch(s0_noisy, fit_ser_def, psf_31, gam_true_z)
    sr1a_m, _ = _reshear_scenes_batch(s0_noisy, fit_ser_def, psf_31, -gam_true_z)
    mp_sr1a, mm_sr1a = _measure_pair(sr1a_p, sr1a_m)
    results["ablations"]["rung1a_sersic_noisy_default_prior"] = _summarize_bias_splits(
        mp_sr1a, mm_sr1a, gam_true_z[:, 0], cat
    )

    # Rung 1b: Noisy Tractor fit (weak ellipticity prior sigma_g = 1.0)
    fit_ser_wk = _fit_scenes_batch_tractor(
        s0_noisy, sky_sigma, cat, psf_31, prior_sig=(1.0, 1.0, 1.5, 1.5, 1.0, 1.0)
    )
    sr1b_p, _ = _reshear_scenes_batch(s0_noisy, fit_ser_wk, psf_31, gam_true_z)
    sr1b_m, _ = _reshear_scenes_batch(s0_noisy, fit_ser_wk, psf_31, -gam_true_z)
    mp_sr1b, mm_sr1b = _measure_pair(sr1b_p, sr1b_m)
    results["ablations"]["rung1b_sersic_noisy_weak_prior"] = _summarize_bias_splits(
        mp_sr1b, mm_sr1b, gam_true_z[:, 0], cat
    )

    # Rung 1c: Independent-noise Tractor fit (isolates same-image noise-correlation overfitting!)
    fit_ser_indep = _fit_scenes_batch_tractor(
        s0_clean + sky_noise_indep, sky_sigma, cat, psf_31, prior_sig=(1.0, 1.0, 1.5, 1.5, 1.0, 1.0)
    )
    sr1c_p, _ = _reshear_scenes_batch(s0_noisy, fit_ser_indep, psf_31, gam_true_z)
    sr1c_m, _ = _reshear_scenes_batch(s0_noisy, fit_ser_indep, psf_31, -gam_true_z)
    mp_sr1c, mm_sr1c = _measure_pair(sr1c_p, sr1c_m)
    results["ablations"]["rung1c_sersic_indep_noise_weak_prior"] = _summarize_bias_splits(
        mp_sr1c, mm_sr1c, gam_true_z[:, 0], cat
    )

    # --- Rung 2: Non-Sersic Bulge + Disc (BDF) truth ---
    print("[syn] Rendering BDF (bulge+disc) truth scenes (GalSim)...")
    bdf_clean = _render_scenes_galsim(cat, psf_31, "bdf", gam_zero, n_workers=n_workers)
    bdf_gt_p = _render_scenes_galsim(cat, psf_31, "bdf", gam_true_z, n_workers=n_workers)
    bdf_gt_m = _render_scenes_galsim(cat, psf_31, "bdf", -gam_true_z, n_workers=n_workers)
    bdf_noisy = bdf_clean + sky_noise

    mp_gt_bdf, mm_gt_bdf = _measure_pair(bdf_gt_p + sky_noise, bdf_gt_m + sky_noise)
    results["ablations"]["bdf_ground_truth"] = _summarize_bias_splits(
        mp_gt_bdf, mm_gt_bdf, gam_true_z[:, 0], cat
    )
    fit_bdf = _fit_scenes_batch_tractor(bdf_noisy, sky_sigma, cat, psf_31, prior_sig=DEFAULT_PRIOR_SIG)
    sr2_p, mod_bdf = _reshear_scenes_batch(bdf_noisy, fit_bdf, psf_31, gam_true_z, return_model=True)
    sr2_m, _ = _reshear_scenes_batch(bdf_noisy, fit_bdf, psf_31, -gam_true_z)
    mp_sr2, mm_sr2 = _measure_pair(sr2_p, sr2_m)
    res_bdf = _summarize_bias_splits(mp_sr2, mm_sr2, gam_true_z[:, 0], cat)
    assert mod_bdf is not None
    # Quantify noiseless BDF model-residual amplitude (relative L2 inside central 21x21)
    c0, c1 = 48 - 10, 48 + 11
    res_bdf["residual_l2_frac"] = float(
        np.median(
            np.linalg.norm((bdf_clean - mod_bdf)[:, c0:c1, c0:c1], axis=(1, 2))
            / np.maximum(np.linalg.norm(bdf_clean[:, c0:c1, c0:c1], axis=(1, 2)), 1e-6)
        )
    )
    results["ablations"]["rung2_bdf_noisy_tractor"] = res_bdf

    # --- Rung 3, 4, 5, 6: Clumpy BDF + photo-z + faint undetected background (FULL REALISM) ---
    print("[syn] Rendering Clumpy BDF (with and without faint r=24.5-27 bg) scenes (GalSim)...")
    clp_clean = _render_scenes_galsim(cat, psf_31, "clumpy", gam_zero, add_faint_bg=False, n_workers=n_workers)
    clp_gt_p = _render_scenes_galsim(cat, psf_31, "clumpy", gam_true_z, add_faint_bg=False, n_workers=n_workers)
    clp_gt_m = _render_scenes_galsim(cat, psf_31, "clumpy", -gam_true_z, add_faint_bg=False, n_workers=n_workers)
    clp_noisy = clp_clean + sky_noise

    mp_gt_clp, mm_gt_clp = _measure_pair(clp_gt_p + sky_noise, clp_gt_m + sky_noise)
    results["ablations"]["clumpy_ground_truth"] = _summarize_bias_splits(
        mp_gt_clp, mm_gt_clp, gam_true_z[:, 0], cat
    )
    fit_clp = _fit_scenes_batch_tractor(clp_noisy, sky_sigma, cat, psf_31, prior_sig=DEFAULT_PRIOR_SIG)
    sr3_p, mod_clp = _reshear_scenes_batch(clp_noisy, fit_clp, psf_31, gam_true_z, return_model=True)
    sr3_m, _ = _reshear_scenes_batch(clp_noisy, fit_clp, psf_31, -gam_true_z)
    mp_sr3, mm_sr3 = _measure_pair(sr3_p, sr3_m)
    res_clp = _summarize_bias_splits(mp_sr3, mm_sr3, gam_true_z[:, 0], cat)
    assert mod_clp is not None
    res_clp["residual_l2_frac"] = float(
        np.median(
            np.linalg.norm((clp_clean - mod_clp)[:, c0:c1, c0:c1], axis=(1, 2))
            / np.maximum(np.linalg.norm(clp_clean[:, c0:c1, c0:c1], axis=(1, 2)), 1e-6)
        )
    )
    results["ablations"]["rung3_clumpy_noisy_tractor"] = res_clp

    # Rung 4: Clumpy + frostz photo-z scatter (no faint bg)
    sr4_p, _ = _reshear_scenes_batch(clp_noisy, fit_clp, psf_31, gam_phot_z)
    sr4_m, _ = _reshear_scenes_batch(clp_noisy, fit_clp, psf_31, -gam_phot_z)
    mp_sr4, mm_sr4 = _measure_pair(sr4_p, sr4_m)
    results["ablations"]["rung4_clumpy_photoz"] = _summarize_bias_splits(
        mp_sr4, mm_sr4, gam_true_z[:, 0], cat
    )

    # Rung 5 & 6: Full realism = Clumpy BDF + faint undetected r=24.5-27 background + 4 estimators!
    print("[syn] Running full-realism 4-estimator head-to-head + 4x4 response matrix...")
    full_clean = _render_scenes_galsim(cat, psf_31, "clumpy", gam_zero, add_faint_bg=True, n_workers=n_workers)
    full_gt_p = _render_scenes_galsim(
        cat, psf_31, "clumpy", gam_true_z, gamma_bg=FAINT_BG_GAMMA, add_faint_bg=True, n_workers=n_workers
    )
    full_gt_m = _render_scenes_galsim(
        cat, psf_31, "clumpy", -gam_true_z, gamma_bg=-FAINT_BG_GAMMA, add_faint_bg=True, n_workers=n_workers
    )
    full_coh_p = _render_scenes_galsim(
        cat, psf_31, "clumpy", gam_coh, gamma_bg=GAMMA_TEST, add_faint_bg=True, n_workers=n_workers
    )
    full_coh_m = _render_scenes_galsim(
        cat, psf_31, "clumpy", -gam_coh, gamma_bg=-GAMMA_TEST, add_faint_bg=True, n_workers=n_workers
    )
    # Standard Balrog: inject sheared central target (obj 0) onto UNSHEARED scene (neighbours + bg unsheared)
    tgt_0 = _render_scenes_galsim(cat, psf_31, "clumpy", gam_zero, only_target_idx=0, n_workers=n_workers)
    tgt_p = _render_scenes_galsim(cat, psf_31, "clumpy", gam_coh, only_target_idx=0, n_workers=n_workers)
    tgt_m = _render_scenes_galsim(cat, psf_31, "clumpy", -gam_coh, only_target_idx=0, n_workers=n_workers)
    nbr_only = full_clean - tgt_0
    full_bal_p = nbr_only + tgt_p + sky_noise
    full_bal_m = nbr_only + tgt_m + sky_noise
    full_noisy = full_clean + sky_noise

    # 1. Ground Truth gamma(z)
    mp_f_gt, mm_f_gt = _measure_pair(full_gt_p + sky_noise, full_gt_m + sky_noise)
    # 2. Coherent Shear
    mp_f_coh, mm_f_coh = _measure_pair(full_coh_p + sky_noise, full_coh_m + sky_noise)
    # 3. Standard Balrog Injection
    mp_f_bal, mm_f_bal = _measure_pair(full_bal_p, full_bal_m)
    # 4. Tractor + frostz Subtract-and-Reshear
    fit_full = _fit_scenes_batch_tractor(full_noisy, sky_sigma, cat, psf_31, prior_sig=DEFAULT_PRIOR_SIG)
    # 5. Hybrid Estimator: Resheared-Sky Balrog (clean GalSim targets injected onto Tractor+frostz resheared sky!)
    cat_nbr = {"x": cat["x"][:, 1:], "y": cat["y"][:, 1:], "re_pix": cat["re_pix"][:, 1:]}
    nbr_noisy = nbr_only + sky_noise
    fit_nbr = _fit_scenes_batch_tractor(nbr_noisy, sky_sigma, cat_nbr, psf_31, prior_sig=DEFAULT_PRIOR_SIG)
    tgt_gz_p = _render_scenes_galsim(cat, psf_31, "clumpy", gam_true_z, only_target_idx=0, n_workers=n_workers)
    tgt_gz_m = _render_scenes_galsim(cat, psf_31, "clumpy", -gam_true_z, only_target_idx=0, n_workers=n_workers)
    rs_nbr_gz_p, _ = _reshear_scenes_batch(nbr_noisy, fit_nbr, psf_31, gam_phot_z[:, 1:])
    rs_nbr_gz_m, _ = _reshear_scenes_batch(nbr_noisy, fit_nbr, psf_31, -gam_phot_z[:, 1:])
    mp_rsbal_gz, mm_rsbal_gz = _measure_pair(rs_nbr_gz_p + tgt_gz_p, rs_nbr_gz_m + tgt_gz_m)
    rs_nbr_coh_p, _ = _reshear_scenes_batch(nbr_noisy, fit_nbr, psf_31, gam_coh[:, 1:])
    rs_nbr_coh_m, _ = _reshear_scenes_batch(nbr_noisy, fit_nbr, psf_31, -gam_coh[:, 1:])
    mp_rsbal_coh, mm_rsbal_coh = _measure_pair(rs_nbr_coh_p + tgt_p, rs_nbr_coh_m + tgt_m)
    # Also Resheared-Sky Balrog WITHOUT faint undetected bg (proves zero BDF/noise/prior self-bias!)
    nbr_clp_noisy = (clp_clean - tgt_0) + sky_noise
    fit_nbr_clp = _fit_scenes_batch_tractor(nbr_clp_noisy, sky_sigma, cat_nbr, psf_31, prior_sig=DEFAULT_PRIOR_SIG)
    rs_nbr_clp_p, _ = _reshear_scenes_batch(nbr_clp_noisy, fit_nbr_clp, psf_31, gam_phot_z[:, 1:])
    rs_nbr_clp_m, _ = _reshear_scenes_batch(nbr_clp_noisy, fit_nbr_clp, psf_31, -gam_phot_z[:, 1:])
    mp_rsbal_nofbg, mm_rsbal_nofbg = _measure_pair(rs_nbr_clp_p + tgt_gz_p, rs_nbr_clp_m + tgt_gz_m)
    results["ablations"]["rung4b_resheared_sky_balrog_clumpy_photoz"] = _summarize_bias_splits(
        mp_rsbal_nofbg, mm_rsbal_nofbg, gam_true_z[:, 0], cat
    )
    # Rung 5: true z + faint bg (isolating undetected bg floor)
    sr5_p, _ = _reshear_scenes_batch(full_noisy, fit_full, psf_31, gam_true_z)
    sr5_m, _ = _reshear_scenes_batch(full_noisy, fit_full, psf_31, -gam_true_z)
    mp_sr5, mm_sr5 = _measure_pair(sr5_p, sr5_m)
    results["ablations"]["rung5_clumpy_faintbg_truez"] = _summarize_bias_splits(
        mp_sr5, mm_sr5, gam_true_z[:, 0], cat
    )
    # Rung 6: full realism (Clumpy + noisy Tractor + frostz photo-z + faint undetected bg)
    sr6_p, _ = _reshear_scenes_batch(full_noisy, fit_full, psf_31, gam_phot_z)
    sr6_m, _ = _reshear_scenes_batch(full_noisy, fit_full, psf_31, -gam_phot_z)
    mp_sr6, mm_sr6 = _measure_pair(sr6_p, sr6_m)
    # Also coherent Subtract-and-Reshear on full_noisy for apples-to-apples comparison vs coherent sims
    sr6_coh_p, _ = _reshear_scenes_batch(full_noisy, fit_full, psf_31, gam_coh)
    sr6_coh_m, _ = _reshear_scenes_batch(full_noisy, fit_full, psf_31, -gam_coh)
    mp_sr6_coh, mm_sr6_coh = _measure_pair(sr6_coh_p, sr6_coh_m)

    # Re-detection sensitivity check on full realism
    det_gt_p = _detect_near_center(full_gt_p + sky_noise, cat["x"][:, 0], cat["y"][:, 0], sky_sigma)
    det_gt_m = _detect_near_center(full_gt_m + sky_noise, cat["x"][:, 0], cat["y"][:, 0], sky_sigma)
    det_sr_p = _detect_near_center(sr6_p, cat["x"][:, 0], cat["y"][:, 0], sky_sigma)
    det_sr_m = _detect_near_center(sr6_m, cat["x"][:, 0], cat["y"][:, 0], sky_sigma)

    results["four_estimators_full_realism"] = {
        "ground_truth_gz": _summarize_bias_splits(mp_f_gt, mm_f_gt, gam_true_z[:, 0], cat),
        "coherent_shear": _summarize_bias_splits(mp_f_coh, mm_f_coh, np.full(n_sc, GAMMA_TEST), cat),
        "standard_balrog": _summarize_bias_splits(mp_f_bal, mm_f_bal, np.full(n_sc, GAMMA_TEST), cat),
        "subtract_reshear_gz": _summarize_bias_splits(mp_sr6, mm_sr6, gam_true_z[:, 0], cat),
        "subtract_reshear_coherent": _summarize_bias_splits(mp_sr6_coh, mm_sr6_coh, np.full(n_sc, GAMMA_TEST), cat),
        "resheared_sky_balrog_gz": _summarize_bias_splits(mp_rsbal_gz, mm_rsbal_gz, gam_true_z[:, 0], cat),
        "resheared_sky_balrog_coherent": _summarize_bias_splits(
            mp_rsbal_coh, mm_rsbal_coh, np.full(n_sc, GAMMA_TEST), cat
        ),
        "ground_truth_gz_redetected": _summarize_bias_splits(
            mp_f_gt, mm_f_gt, gam_true_z[:, 0], cat, extra_sel_p=det_gt_p, extra_sel_m=det_gt_m
        ),
        "subtract_reshear_gz_redetected": _summarize_bias_splits(
            mp_sr6, mm_sr6, gam_true_z[:, 0], cat, extra_sel_p=det_sr_p, extra_sel_m=det_sr_m
        ),
    }

    # Rung 7: Position-shear ablation (shearing positions AND shapes vs shapes only on full realism)
    full_gtpos_p = _render_scenes_galsim(
        cat, psf_31, "clumpy", gam_true_z, gamma_bg=FAINT_BG_GAMMA,
        add_faint_bg=True, shear_pos=True, n_workers=n_workers,
    )
    full_gtpos_m = _render_scenes_galsim(
        cat, psf_31, "clumpy", -gam_true_z, gamma_bg=-FAINT_BG_GAMMA,
        add_faint_bg=True, shear_pos=True, n_workers=n_workers,
    )
    mp_pos_gt, mm_pos_gt = _measure_pair(full_gtpos_p + sky_noise, full_gtpos_m + sky_noise)
    sr_pos_p, _ = _reshear_scenes_batch(full_noisy, fit_full, psf_31, gam_phot_z, shear_positions=True)
    sr_pos_m, _ = _reshear_scenes_batch(full_noisy, fit_full, psf_31, -gam_phot_z, shear_positions=True)
    mp_pos_sr, mm_pos_sr = _measure_pair(sr_pos_p, sr_pos_m)
    tgt_gz_pos_p = _render_scenes_galsim(
        cat, psf_31, "clumpy", gam_true_z, only_target_idx=0, shear_pos=True, n_workers=n_workers
    )
    tgt_gz_pos_m = _render_scenes_galsim(
        cat, psf_31, "clumpy", -gam_true_z, only_target_idx=0, shear_pos=True, n_workers=n_workers
    )
    rs_nbr_pos_p, _ = _reshear_scenes_batch(nbr_noisy, fit_nbr, psf_31, gam_phot_z[:, 1:], shear_positions=True)
    rs_nbr_pos_m, _ = _reshear_scenes_batch(nbr_noisy, fit_nbr, psf_31, -gam_phot_z[:, 1:], shear_positions=True)
    mp_pos_rsbal, mm_pos_rsbal = _measure_pair(rs_nbr_pos_p + tgt_gz_pos_p, rs_nbr_pos_m + tgt_gz_pos_m)
    results["position_shear_ablation"] = {
        "ground_truth_shape_and_pos": _summarize_bias_splits(mp_pos_gt, mm_pos_gt, gam_true_z[:, 0], cat),
        "subtract_reshear_shape_and_pos": _summarize_bias_splits(mp_pos_sr, mm_pos_sr, gam_true_z[:, 0], cat),
        "resheared_sky_balrog_shape_and_pos": _summarize_bias_splits(
            mp_pos_rsbal, mm_pos_rsbal, gam_true_z[:, 0], cat
        ),
    }

    # --- Full 4x4 Tomographic Response Matrix M_{alpha, beta} (Truth vs Subtract-and-Reshear) ---
    print("[syn] Measuring 4x4 tomographic response matrix M_{alpha,beta} (Truth vs Reshear)...")
    mat_gt = np.zeros((4, 4), dtype=np.float64)
    mat_gt_err = np.zeros((4, 4), dtype=np.float64)
    mat_sr = np.zeros((4, 4), dtype=np.float64)
    mat_sr_err = np.zeros((4, 4), dtype=np.float64)
    mat_sr_zphot = np.zeros((4, 4), dtype=np.float64)
    mat_sr_zphot_err = np.zeros((4, 4), dtype=np.float64)
    patch = (cat["pair_id"] // 4) % 20
    for beta in range(4):
        g_sh_true = np.where(cat["shell"] == beta, GAMMA_TEST, 0.0)
        g_sh_phot = np.where(cat["shell_phot"] == beta, GAMMA_TEST, 0.0)
        gt_bp = _render_scenes_galsim(cat, psf_31, "clumpy", g_sh_true, add_faint_bg=True, n_workers=n_workers)
        gt_bm = _render_scenes_galsim(cat, psf_31, "clumpy", -g_sh_true, add_faint_bg=True, n_workers=n_workers)
        mp_gb, mm_gb = _measure_pair(gt_bp + sky_noise, gt_bm + sky_noise)

        sr_bp, _ = _reshear_scenes_batch(full_noisy, fit_full, psf_31, g_sh_phot)
        sr_bm, _ = _reshear_scenes_batch(full_noisy, fit_full, psf_31, -g_sh_phot)
        mp_sb, mm_sb = _measure_pair(sr_bp, sr_bm)

        for alpha in range(4):
            m_a = cat["shell"][:, 0] == alpha
            m_ap = cat["shell_phot"][:, 0] == alpha
            rg = measure_paired_shear_bias(
                mp_gb["e1"], mm_gb["e1"], mp_gb["R11"], mm_gb["R11"], GAMMA_TEST,
                sel_plus=mp_gb["sel_ns"] & m_a, sel_minus=mm_gb["sel_ns"] & m_a,
                sel_plus_1p=mp_gb["sel_1p"] & m_a, sel_plus_1m=mp_gb["sel_1m"] & m_a,
                sel_minus_1p=mm_gb["sel_1p"] & m_a, sel_minus_1m=mm_gb["sel_1m"] & m_a,
                mcal_step=MCAL_STEP, patch=patch,
            )
            rs = measure_paired_shear_bias(
                mp_sb["e1"], mm_sb["e1"], mp_sb["R11"], mm_sb["R11"], GAMMA_TEST,
                sel_plus=mp_sb["sel_ns"] & m_a, sel_minus=mm_sb["sel_ns"] & m_a,
                sel_plus_1p=mp_sb["sel_1p"] & m_a, sel_plus_1m=mp_sb["sel_1m"] & m_a,
                sel_minus_1p=mm_sb["sel_1p"] & m_a, sel_minus_1m=mm_sb["sel_1m"] & m_a,
                mcal_step=MCAL_STEP, patch=patch,
            )
            rs_p = measure_paired_shear_bias(
                mp_sb["e1"], mm_sb["e1"], mp_sb["R11"], mm_sb["R11"], GAMMA_TEST,
                sel_plus=mp_sb["sel_ns"] & m_ap, sel_minus=mm_sb["sel_ns"] & m_ap,
                sel_plus_1p=mp_sb["sel_1p"] & m_ap, sel_plus_1m=mp_sb["sel_1m"] & m_ap,
                sel_minus_1p=mm_sb["sel_1p"] & m_ap, sel_minus_1m=mm_sb["sel_1m"] & m_ap,
                mcal_step=MCAL_STEP, patch=patch,
            )
            # M_{alpha, beta} = 1 + m_shear (exact CRN paired response)
            mat_gt[alpha, beta] = 1.0 + rg["m_shear"]
            mat_gt_err[alpha, beta] = rg["m_shear_err"]
            mat_sr[alpha, beta] = 1.0 + rs["m_shear"]
            mat_sr_err[alpha, beta] = rs["m_shear_err"]
            mat_sr_zphot[alpha, beta] = 1.0 + rs_p["m_shear"]
            mat_sr_zphot_err[alpha, beta] = rs_p["m_shear_err"]

    results["response_matrix_4x4"] = {
        "M_ground_truth": mat_gt.tolist(),
        "M_ground_truth_err": mat_gt_err.tolist(),
        "M_subtract_reshear": mat_sr.tolist(),
        "M_subtract_reshear_err": mat_sr_err.tolist(),
        "M_subtract_reshear_zphot_binned": mat_sr_zphot.tolist(),
        "M_subtract_reshear_zphot_binned_err": mat_sr_zphot_err.tolist(),
        "M_diff": (mat_sr - mat_gt).tolist(),
    }

    # Save 3 synthetic example cutouts (pure Sersic, BDF, Clumpy close blend) for figures
    close_idx = int(np.flatnonzero(cat["is_close_blend"] & (~cat["is_same_shell_nbr"]))[0])
    _, mod_s0 = _reshear_scenes_batch(s0_noisy[close_idx : close_idx + 1], {k: v[close_idx : close_idx + 1] for k, v in fit_ser_def.items()}, psf_31, gam_true_z[close_idx : close_idx + 1], return_model=True)
    np.savez_compressed(
        out_dir / "synthetic_example_cutouts.npz",
        sersic_obs=s0_noisy[close_idx],
        sersic_mod=mod_s0[0],
        bdf_obs=bdf_noisy[close_idx],
        bdf_mod=mod_bdf[close_idx],
        clumpy_obs=clp_noisy[close_idx],
        clumpy_mod=mod_clp[close_idx],
        clumpy_reshear_p=sr3_p[close_idx],
        clumpy_reshear_m=sr3_m[close_idx],
    )

    results["wall_sec"] = float(time.perf_counter() - t_start)
    results["peak_vram_gb"] = _gpu_peak_vram_gb()
    out_json = out_dir / "synthetic_benchmark.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"[syn] Done in {results['wall_sec']:.1f}s (VRAM {results['peak_vram_gb']:.2f} GB) -> {out_json}")
    return results


# ==============================================================================
# PART 2: REAL-SKY UNIONS PROOF-OF-CONCEPT (NIBI TILES 187.257 & 261.285)
# ==============================================================================

def _extract_tile_stamps(
    img: np.ndarray,
    ivar_pix: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    psf_cells_51: np.ndarray,
    cells: np.ndarray,
    noise_seed: int,
    stamp_n: int = STAMP_N,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract ``(N, 51, 51)`` stamps, weights, CRN noises, PSFs, and offsets from a tile."""
    n = len(x)
    half = stamp_n // 2
    ix = np.round(x).astype(np.int64)
    iy = np.round(y).astype(np.int64)
    stamps = np.empty((n, stamp_n, stamp_n), dtype=np.float32)
    wts = np.empty((n, stamp_n, stamp_n), dtype=np.float32)
    for i in range(n):
        sy = slice(iy[i] - half, iy[i] + half + 1)
        sx = slice(ix[i] - half, ix[i] + half + 1)
        stamps[i] = img[sy, sx]
        wts[i] = ivar_pix[sy, sx]

    # Deterministic per-object CRN noise matching local pixel RMS 1/sqrt(ivar_pix)
    rng = np.random.default_rng(noise_seed)
    z_std = rng.standard_normal(size=(n, stamp_n, stamp_n))
    med_iv = np.maximum(np.median(wts, axis=(1, 2)), 1e-12)
    sig_local = np.where(wts > 0.0, 1.0 / np.sqrt(np.maximum(wts, 1e-12)), 1.0 / np.sqrt(med_iv[:, None, None]))
    noises = (z_std * sig_local).astype(np.float64)
    psfs = psf_cells_51[cells]
    offsets = np.c_[y - iy, x - ix]
    return stamps, wts, noises, psfs, offsets


def _run_one_real_tile(
    tile_name: str,
    stage34_npz: Path,
    out_dir: Path,
    engine: Any,
    *,
    n_balrog_pairs: int = 2500,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Run full-tile subtract-and-reshear + tomographic matrix + Balrog control on one UNIONS tile."""
    from shapepipe.modules.tractor_package import tile as sp_tile

    t0 = time.perf_counter()
    utp_root = Path("/project/6001537/cmurray/unions_tractor_photometry")
    rtiles_dir = Path("/project/6001537/unions-wl/tiles")
    cat_p = utp_root / f"data/cat/cat_{tile_name}.npz"

    print(f"[real:{tile_name}] Loading CFIS r-band coadd, weight, cat, and Stage 3/4 Tractor+frostz...")
    loaded = sp_tile.load_band_image(tile_name, "r", [utp_root / "data/tiles", rtiles_dir])
    if loaded is None:
        raise FileNotFoundError(f"Could not find CFIS.{tile_name}.r.fits")
    img_raw, iv_raw, hdr, good = loaded
    img_cal, iv_cal, cal_info = sp_tile.calibrate_band(img_raw, iv_raw, good)
    # Single-pixel inverse variance (without 5x5 noise_corr^2 division) for metacal weights
    nc = float(cal_info.get("noise_corr", 1.0))
    iv_pix = (iv_cal * (nc * nc)).astype(np.float32)
    sky_sig = float(cal_info["sky_sigma"])

    cat_d = np.load(cat_p, allow_pickle=False)
    s34 = np.load(stage34_npz, allow_pickle=False)
    ra = np.asarray(cat_d["XWIN_WORLD"], dtype=np.float64)
    dec = np.asarray(cat_d["YWIN_WORLD"], dtype=np.float64)
    x_pix, y_pix = sp_tile.pixel_xy(hdr, ra, dec)
    mag_auto = np.asarray(cat_d["MAG_AUTO"], dtype=np.float64)
    flux_rad = np.asarray(cat_d["FLUX_RADIUS"], dtype=np.float64)
    flags_sex = np.asarray(cat_d["FLAGS"], dtype=np.int32)
    star_score = np.asarray(cat_d["star_score"], dtype=np.float64)
    m4 = np.asarray(cat_d["MASK_4_Stars"], dtype=np.int32)
    m8 = np.asarray(cat_d["MASK_8_Manual"], dtype=np.int32)
    m64 = np.asarray(cat_d["MASK_64_r"], dtype=np.int32)
    m1024 = np.asarray(cat_d["MASK_1024_Maximask"], dtype=np.int32)

    n_obj = len(x_pix)
    assert len(s34["OBJECT_ID"]) == n_obj, "Stage 3/4 row mismatch with det_cat"

    # Build empirical 5x5 tile PSF (41x41) from clean bright tile stars
    psf_stars_sel, fr_star = sp_tile.select_stars(mag_auto, flux_rad, flags_sex)
    psf_41, _n_stars_cell, fwhm_cells = sp_tile.build_empirical_psf(
        img_cal, iv_cal, x_pix[psf_stars_sel], y_pix[psf_stars_sel], ncell=5
    )
    psf_51 = _pad_psf_odd(psf_41, STAMP_N)
    height, width = img_cal.shape
    cx = np.clip((x_pix / width * 5).astype(np.int32), 0, 4)
    cy = np.clip((y_pix / height * 5).astype(np.int32), 0, 4)
    cells = cy * 5 + cx

    # Clean star mask (stars are NEVER sheared -> zero star-core ringing!)
    is_star = (
        (np.isfinite(star_score) & (star_score > 0.5))
        | (m4 != 0)
        | (
            (flags_sex == 0)
            & (mag_auto < 21.5)
            & np.isfinite(flux_rad)
            & (np.abs(flux_rad - fr_star) < 0.25)
        )
    )
    interior = (
        np.isfinite(x_pix) & np.isfinite(y_pix)
        & (x_pix > 40.0) & (x_pix < width - 40.0)
        & (y_pix > 40.0) & (y_pix < height - 40.0)
        & np.isfinite(mag_auto)
    )

    # Convert Stage 3 multi-band Tractor parameters to pixel units for warm-starting.
    # Stage 3 FLUX_r is dereddened uJy: F_uJy = counts * 10**(-0.4*(30-23.9)) * 10**(0.4*A_r).
    ext_r = np.nan_to_num(s34["EXTINCTION_r"].astype(np.float64), nan=0.0)
    ujy_to_adu = (10.0 ** (0.4 * (30.0 - 23.9))) * (10.0 ** (-0.4 * ext_r))
    s3_flux_adu = np.nan_to_num(s34["FLUX_r"].astype(np.float64), nan=0.0) * ujy_to_adu
    s3_re_pix = np.clip(np.nan_to_num(s34["TRACTOR_RE"].astype(np.float64), nan=0.25) / PIX_SCALE, 0.2, 40.0)
    s3_n = np.clip(np.nan_to_num(s34["TRACTOR_N"].astype(np.float64), nan=1.2), 0.5, 6.0)
    s3_g1 = np.clip(np.nan_to_num(s34["TRACTOR_G1"].astype(np.float64), nan=0.0), -0.85, 0.85)
    s3_g2 = np.clip(np.nan_to_num(s34["TRACTOR_G2"].astype(np.float64), nan=0.0), -0.85, 0.85)
    z_phot = np.asarray(s34["Z_PHOT"], dtype=np.float64)

    # Full-tile r-band JAX Tractor fit warm-started from Stage 3 multi-band shapes
    # (recovers exact subpixel (dx, dy) and exact r-band flux_r!)
    t_fit0 = time.perf_counter()
    fit = fit_scenes_jax(
        img_cal, iv_cal, x_pix, y_pix, psf_41,
        re_guess_pix=s3_re_pix,
        n_guess=s3_n,
        g1_guess=s3_g1,
        g2_guess=s3_g2,
        flux_guess=np.maximum(s3_flux_adu, 1.0),
        is_star=is_star,
        psf_idx=cells,
        n_iter=12,
        prior_sig=DEFAULT_PRIOR_SIG,
        chunk=1024,
    )
    t_fit = time.perf_counter() - t_fit0
    print(
        f"[real:{tile_name}] Tractor fit ({n_obj} obj) in {t_fit:.1f}s: "
        f"med |dx|={np.nanmedian(np.abs(fit.dx[interior])):.3f} px, "
        f"med rchisq={np.nanmedian(fit.rchisq[interior & (~is_star)]):.3f}"
    )

    # Audit residual RMS: Stage 3 (dx=dy=0) vs centroid-refined fit (with dx, dy)
    t_res0 = time.perf_counter()
    res_s3_nodx = subtract_and_reshear_image(
        img_cal, x_pix, y_pix, s3_re_pix, s3_n, s3_g1, s3_g2,
        np.maximum(s3_flux_adu, 0.0), psf_41, 0.0, 0.0,
        is_star=is_star, psf_idx=cells, return_model_and_residual=True,
    )
    res_ref_0 = subtract_and_reshear_image(
        img_cal, fit.x_fit, fit.y_fit, fit.re_pix, fit.sersic_n,
        fit.g1, fit.g2, np.maximum(fit.flux, 0.0), psf_41, 0.0, 0.0,
        is_star=is_star, psf_idx=cells, return_model_and_residual=True,
    )
    t_render_base = time.perf_counter() - t_res0
    assert res_s3_nodx.residual is not None and res_ref_0.residual is not None and res_ref_0.model is not None

    # Measure residual L2 fraction inside 1.5" (8 px radius) of WL candidate galaxies
    clean_mask = interior & (~is_star) & (m4 == 0) & (m8 == 0) & (m64 == 0) & (m1024 == 0) & fit.ok & (fit.flux > 0)
    wl_cand = np.flatnonzero(clean_mask & (mag_auto < 24.8))
    print(f"[real:{tile_name}] Clean WL candidates: {len(wl_cand)} (stars preserved: {int(np.sum(is_star & interior))})")

    def _aperture_resid_stats(resid_img: np.ndarray, sample_idx: np.ndarray) -> dict[str, float]:
        l2_fracs, rms_norm = [], []
        for idx in sample_idx[:2000]:
            ix, iy = round(fit.x_fit[idx]), round(fit.y_fit[idx])
            sl = (slice(iy - 8, iy + 9), slice(ix - 8, ix + 9))
            d_ap = img_cal[sl]
            r_ap = resid_img[sl]
            dn = float(np.linalg.norm(d_ap))
            if dn > 10.0 * sky_sig:
                l2_fracs.append(float(np.linalg.norm(r_ap)) / dn)
                rms_norm.append(float(np.sqrt(np.mean(r_ap * r_ap))) / sky_sig)
        return {
            "median_l2_resid_frac": float(np.median(l2_fracs)) if l2_fracs else float("nan"),
            "p90_l2_resid_frac": float(np.percentile(l2_fracs, 90)) if l2_fracs else float("nan"),
            "median_resid_rms_over_sky": float(np.median(rms_norm)) if rms_norm else float("nan"),
        }

    resid_audit = {
        "stage3_no_dxdy": _aperture_resid_stats(res_s3_nodx.residual, wl_cand),
        "refined_with_dxdy": _aperture_resid_stats(res_ref_0.residual, wl_cand),
        "median_abs_dx_pix": float(np.nanmedian(np.abs(fit.dx[wl_cand]))),
        "median_abs_dy_pix": float(np.nanmedian(np.abs(fit.dy[wl_cand]))),
        "p90_shift_pix": float(np.nanpercentile(np.hypot(fit.dx[wl_cand], fit.dy[wl_cand]), 90)),
        "median_rchisq": float(np.nanmedian(fit.rchisq[wl_cand])),
    }
    print(f"[real:{tile_name}] Residual audit: {resid_audit}")

    # Nearest-neighbour distances (detected real objects) for blend splits
    tree_all = cKDTree(np.c_[x_pix, y_pix])
    d_nn, _ = tree_all.query(np.c_[x_pix[wl_cand], y_pix[wl_cand]], k=2)
    r_nbr_as = d_nn[:, 1] * PIX_SCALE
    ff_wl = np.nan_to_num(fit.fracflux[wl_cand], nan=0.0)
    z_wl = z_phot[wl_cand]
    # Spatial jackknife patches: 4x5 = 20 patches across the 10k x 10k tile
    px_bin = np.clip((x_pix[wl_cand] / width * 5).astype(np.int64), 0, 4)
    py_bin = np.clip((y_pix[wl_cand] / height * 4).astype(np.int64), 0, 3)
    patch_wl = py_bin * 5 + px_bin

    # Common random noise, Voronoi uberseg masks, & PSF arrays for all real-tile metacal measurements
    _, wts_wl_raw, nois_wl, psfs_wl, offs_wl = _extract_tile_stamps(
        img_cal, iv_pix, x_pix[wl_cand], y_pix[wl_cand], psf_51, cells[wl_cand],
        noise_seed=10000 + int(tile_name.replace(".", "")),
    )
    half_st = STAMP_N // 2
    ix_wl = np.round(x_pix[wl_cand]).astype(np.int64)
    iy_wl = np.round(y_pix[wl_cand]).astype(np.int64)
    x0_wl_st = x_pix[wl_cand] - (ix_wl - half_st)
    y0_wl_st = y_pix[wl_cand] - (iy_wl - half_st)
    nbr_lists_wl = tree_all.query_ball_point(np.c_[x_pix[wl_cand], y_pix[wl_cand]], r=36.0)
    fr_clean = np.clip(np.nan_to_num(flux_rad, nan=2.0), 1.0, 15.0)
    nbr_xy_wl = [
        (
            x_pix[[j for j in nlist if j != wl_cand[i]]] - (ix_wl[i] - half_st),
            y_pix[[j for j in nlist if j != wl_cand[i]]] - (iy_wl[i] - half_st),
            fr_clean[[j for j in nlist if j != wl_cand[i]]],
        )
        for i, nlist in enumerate(nbr_lists_wl)
    ]
    ub_wl = _build_noisefill_masks(STAMP_N, x0_wl_st, y0_wl_st, nbr_xy_wl, min_deblend_pix=8.1, r_keep_pix=6.5)
    rng_fill_wl = np.random.default_rng(20000 + int(tile_name.replace(".", "")))
    med_iv_wl = np.maximum(np.median(wts_wl_raw, axis=(1, 2)), 1e-12)
    sig_wl_loc = np.where(
        wts_wl_raw > 0.0,
        1.0 / np.sqrt(np.maximum(wts_wl_raw, 1e-12)),
        1.0 / np.sqrt(med_iv_wl[:, None, None]),
    )
    fill_wl = (rng_fill_wl.standard_normal(wts_wl_raw.shape) * sig_wl_loc).astype(np.float32)
    wts_wl = np.where(ub_wl, 0.0, wts_wl_raw).astype(np.float32)

    def _measure_tile_image(im_tile: np.ndarray) -> dict[str, np.ndarray]:
        half = STAMP_N // 2
        st = np.empty((len(wl_cand), STAMP_N, STAMP_N), dtype=np.float32)
        for i in range(len(wl_cand)):
            st[i] = im_tile[iy_wl[i] - half : iy_wl[i] + half + 1, ix_wl[i] - half : ix_wl[i] + half + 1]
        st = np.where(ub_wl, fill_wl, st).astype(np.float32)
        return measure_stamps_metacal(engine, st, wts_wl, nois_wl, psfs_wl, offs_wl)

    def _reshear_tile(g1_arr: np.ndarray | float, g2_arr: np.ndarray | float) -> np.ndarray:
        return subtract_and_reshear_image(
            img_cal, fit.x_fit, fit.y_fit, fit.re_pix, fit.sersic_n,
            fit.g1, fit.g2, np.maximum(fit.flux, 0.0), psf_41,
            g1_arr, g2_arr, is_star=is_star, psf_idx=cells,
        ).resheared

    # --- 1. Coherent Subtract-and-Reshear (g1 = +-0.02 and g2 = +-0.02) ---
    t_coh0 = time.perf_counter()
    im_c1p = _reshear_tile(+GAMMA_TEST, 0.0)
    im_c1m = _reshear_tile(-GAMMA_TEST, 0.0)
    t_reshear_pair = time.perf_counter() - t_coh0

    # Verify bright-star pixels are bit-for-bit untouched!
    star_idx = np.flatnonzero(is_star & interior & (mag_auto < 18.5))
    max_star_core_diff = 0.0
    if len(star_idx) > 0:
        for si in star_idx[:50]:
            ix, iy = round(x_pix[si]), round(y_pix[si])
            # Core 5x5 right on bright star
            diff = float(np.max(np.abs(im_c1p[iy - 2 : iy + 3, ix - 2 : ix + 3] - img_cal[iy - 2 : iy + 3, ix - 2 : ix + 3])))
            max_star_core_diff = max(max_star_core_diff, diff)

    t_mcal0 = time.perf_counter()
    mp_c1 = _measure_tile_image(im_c1p)
    mm_c1 = _measure_tile_image(im_c1m)
    t_mcal_pair = time.perf_counter() - t_mcal0

    im_c2p = _reshear_tile(0.0, +GAMMA_TEST)
    im_c2m = _reshear_tile(0.0, -GAMMA_TEST)
    mp_c2 = _measure_tile_image(im_c2p)
    mm_c2 = _measure_tile_image(im_c2m)

    def _bias_dict_from_pair(mp, mm, comp: str = "g1", mask: np.ndarray | None = None) -> dict[str, float]:
        ek = "e1" if comp == "g1" else "e2"
        rk = "R11" if comp == "g1" else "R22"
        s1p_k = "sel_1p" if comp == "g1" else "sel_2p"
        s1m_k = "sel_1m" if comp == "g1" else "sel_2m"
        msk = np.ones(len(wl_cand), dtype=bool) if mask is None else mask
        return measure_paired_shear_bias(
            mp[ek], mm[ek], mp[rk], mm[rk], GAMMA_TEST,
            sel_plus=mp["sel_ns"] & msk, sel_minus=mm["sel_ns"] & msk,
            sel_plus_1p=mp[s1p_k] & msk, sel_plus_1m=mp[s1m_k] & msk,
            sel_minus_1p=mm[s1p_k] & msk, sel_minus_1m=mm[s1m_k] & msk,
            mcal_step=MCAL_STEP, patch=patch_wl,
        )

    def _split_summary(mp, mm, comp: str = "g1") -> dict[str, Any]:
        close = r_nbr_as < 1.5
        ff_bins = [(0.0, 0.05), (0.05, 0.20), (0.20, 0.50), (0.50, 1.01)]
        snr_avg = 0.5 * (np.nan_to_num(mp["s2n"], nan=0.0) + np.nan_to_num(mm["s2n"], nan=0.0))
        snr_bins = [(10.0, 20.0), (20.0, 40.0), (40.0, 80.0), (80.0, 1e6)]
        return {
            "all": _bias_dict_from_pair(mp, mm, comp),
            "close_lt_1p5": _bias_dict_from_pair(mp, mm, comp, close),
            "isolated_ge_1p5": _bias_dict_from_pair(mp, mm, comp, ~close),
            "fracflux_bins": {
                f"{a:.2f}-{b:.2f}": _bias_dict_from_pair(mp, mm, comp, (ff_wl >= a) & (ff_wl < b))
                for a, b in ff_bins
            },
            "snr_bins_iso": {
                f"{int(a)}-{int(b) if b < 1e5 else 'inf'}": _bias_dict_from_pair(
                    mp, mm, comp, (~close) & (ff_wl < 0.05) & (snr_avg >= a) & (snr_avg < b)
                )
                for a, b in snr_bins
            },
            "tomo_bins": [
                _bias_dict_from_pair(mp, mm, comp, (z_wl >= TOMO_EDGES[b]) & (z_wl < TOMO_EDGES[b + 1]))
                for b in range(4)
            ],
        }

    coh_g1 = _split_summary(mp_c1, mm_c1, "g1")
    coh_g2 = _split_summary(mp_c2, mm_c2, "g2")

    # Stage 3 Parquet direct reshear (dx=dy=0, no r-band refit) to test whether Stage 3 needs to save dx/dy
    im_s3p = subtract_and_reshear_image(
        img_cal, x_pix, y_pix, s3_re_pix, s3_n, s3_g1, s3_g2,
        np.maximum(s3_flux_adu, 0.0), psf_41, +GAMMA_TEST, 0.0,
        is_star=is_star, psf_idx=cells,
    ).resheared
    im_s3m = subtract_and_reshear_image(
        img_cal, x_pix, y_pix, s3_re_pix, s3_n, s3_g1, s3_g2,
        np.maximum(s3_flux_adu, 0.0), psf_41, -GAMMA_TEST, 0.0,
        is_star=is_star, psf_idx=cells,
    ).resheared
    mp_s3 = _measure_tile_image(im_s3p)
    mm_s3 = _measure_tile_image(im_s3m)
    coh_s3_nodx = _split_summary(mp_s3, mm_s3, "g1")
    del im_s3p, im_s3m

    print(
        f"[real:{tile_name}] Coherent reshear: "
        f"m1={coh_g1['all']['m']*1e3:+.1f}+/-{coh_g1['all']['m_err']*1e3:.1f}e-3 "
        f"(close={coh_g1['close_lt_1p5']['m']*1e3:+.1f}, iso={coh_g1['isolated_ge_1p5']['m']*1e3:+.1f}), "
        f"m2={coh_g2['all']['m']*1e3:+.1f}+/-{coh_g2['all']['m_err']*1e3:.1f}e-3, "
        f"stage3_nodx={coh_s3_nodx['all']['m']*1e3:+.1f}e-3"
    )

    # --- 2. Visual Cutout Gallery (4 rich scenes: isolated, close multi-z blend, cluster group, bright star + gal) ---
    cutouts = {}
    cut_half = 40  # 80x80 px = 14.9" x 14.9"
    # Find 4 representative targets
    sel_wl = mp_c1["sel_ns"] & mm_c1["sel_ns"]
    cand_iso = wl_cand[sel_wl & (r_nbr_as > 4.0) & (ff_wl < 0.01) & (mag_auto[wl_cand] > 20.8) & (mag_auto[wl_cand] < 22.3)]
    # Close multi-z blend: neighbour within 0.6"-1.3", both bright, |dz| > 0.25
    best_blend = None
    best_blend_score = -1.0
    for loc_i in np.flatnonzero(sel_wl & (r_nbr_as > 0.65) & (r_nbr_as < 1.35) & (ff_wl > 0.20)):
        gi = wl_cand[loc_i]
        _dists, nbrs = tree_all.query([x_pix[gi], y_pix[gi]], k=3)
        nb = int(nbrs[1])
        if (~is_star[nb]) and np.isfinite(z_phot[gi]) and np.isfinite(z_phot[nb]):
            dz = abs(z_phot[gi] - z_phot[nb])
            if dz > 0.25 and mag_auto[gi] < 23.0 and mag_auto[nb] < 23.0:
                sc = dz * min(fit.flux[gi], fit.flux[nb])
                if sc > best_blend_score:
                    best_blend_score = sc
                    best_blend = int(gi)
    # Dense group (most neighbours within 6")
    counts_6as = np.array([len(tree_all.query_ball_point([x_pix[g], y_pix[g]], r=6.0 / PIX_SCALE)) for g in wl_cand[sel_wl]])
    cand_group = int(wl_cand[sel_wl][int(np.argmax(counts_6as))]) if len(counts_6as) > 0 else int(wl_cand[0])
    # Bright star with a galaxy within 1.8"-3.8" (center cutout on midpoint!)
    cand_star_gal_xy: tuple[float, float] | None = None
    if len(star_idx) > 0:
        for si in star_idx:
            if mag_auto[si] < 16.8 or mag_auto[si] > 19.2:
                continue
            near = tree_all.query_ball_point([x_pix[si], y_pix[si]], r=3.8 / PIX_SCALE)
            gals = [
                j for j in near
                if (not is_star[j])
                and mag_auto[j] < 22.3
                and np.hypot(x_pix[j] - x_pix[si], y_pix[j] - y_pix[si]) > 1.6 / PIX_SCALE
            ]
            if gals:
                gj = gals[0]
                cand_star_gal_xy = (0.5 * (x_pix[si] + x_pix[gj]), 0.5 * (y_pix[si] + y_pix[gj]))
                break

    picks: dict[str, tuple[float, float]] = {
        "isolated": (
            (float(x_pix[cand_iso[0]]), float(y_pix[cand_iso[0]]))
            if len(cand_iso) > 0
            else (float(x_pix[wl_cand[0]]), float(y_pix[wl_cand[0]]))
        ),
        "close_multiz_blend": (
            (float(x_pix[best_blend]), float(y_pix[best_blend]))
            if best_blend is not None
            else (
                float(x_pix[wl_cand[np.argmin(np.abs(r_nbr_as - 1.0))]]),
                float(y_pix[wl_cand[np.argmin(np.abs(r_nbr_as - 1.0))]]),
            )
        ),
        "dense_group": (float(x_pix[cand_group]), float(y_pix[cand_group])),
        "bright_star_plus_galaxy": (
            cand_star_gal_xy
            if cand_star_gal_xy is not None
            else (float(x_pix[star_idx[0]]), float(y_pix[star_idx[0]]))
        ),
    }
    for label, (px_c, py_c) in picks.items():
        cx0 = int(np.clip(round(px_c), cut_half, width - cut_half))
        cy0 = int(np.clip(round(py_c), cut_half, height - cut_half))
        sl = (slice(cy0 - cut_half, cy0 + cut_half), slice(cx0 - cut_half, cx0 + cut_half))
        in_box = np.flatnonzero(
            (x_pix >= cx0 - cut_half) & (x_pix < cx0 + cut_half)
            & (y_pix >= cy0 - cut_half) & (y_pix < cy0 + cut_half)
        )
        cutouts[f"{label}_orig"] = img_cal[sl].astype(np.float32)
        cutouts[f"{label}_model"] = res_ref_0.model[sl].astype(np.float32)
        cutouts[f"{label}_resid"] = res_ref_0.residual[sl].astype(np.float32)
        cutouts[f"{label}_reshear_p"] = im_c1p[sl].astype(np.float32)
        cutouts[f"{label}_delta_pm"] = (im_c1p[sl] - im_c1m[sl]).astype(np.float32)
        cutouts[f"{label}_obj_x"] = (fit.x_fit[in_box] - (cx0 - cut_half)).astype(np.float32)
        cutouts[f"{label}_obj_y"] = (fit.y_fit[in_box] - (cy0 - cut_half)).astype(np.float32)
        cutouts[f"{label}_obj_z"] = z_phot[in_box].astype(np.float32)
        cutouts[f"{label}_obj_star"] = is_star[in_box]
        cutouts[f"{label}_obj_mag"] = mag_auto[in_box].astype(np.float32)
    np.savez_compressed(out_dir / f"real_cutouts_{tile_name.replace('.', '-')}.npz", **cutouts)

    # Free coherent images before tomographic sweep
    del im_c1p, im_c1m, im_c2p, im_c2m

    # --- 3. Real-Sky 5x5 (4 UNIONS bins + z>=1.2) Tomographic Response Matrix M_{alpha,beta} ---
    print(f"[real:{tile_name}] Measuring real-sky frostz 5x5 tomographic response matrix...")
    shell_bounds = [(0.10, 0.38), (0.38, 0.55), (0.55, 0.75), (0.75, 1.20), (1.20, 9.99)]
    n_sh = len(shell_bounds)
    mat_m = np.zeros((n_sh, n_sh), dtype=np.float64)
    mat_err = np.zeros((n_sh, n_sh), dtype=np.float64)
    for beta, (zlo, zhi) in enumerate(shell_bounds):
        in_beta = (~is_star) & np.isfinite(z_phot) & (z_phot >= zlo) & (z_phot < zhi)
        g_beta = np.where(in_beta, GAMMA_TEST, 0.0)
        im_bp = _reshear_tile(+g_beta, 0.0)
        im_bm = _reshear_tile(-g_beta, 0.0)
        mp_b = _measure_tile_image(im_bp)
        mm_b = _measure_tile_image(im_bm)
        del im_bp, im_bm
        for alpha, (alo, ahi) in enumerate(shell_bounds):
            m_a = np.isfinite(z_wl) & (z_wl >= alo) & (z_wl < ahi)
            res_ab = _bias_dict_from_pair(mp_b, mm_b, "g1", m_a)
            mat_m[alpha, beta] = res_ab["g_hat"] / GAMMA_TEST
            mat_err[alpha, beta] = res_ab["m_err"]

    # Also smooth gamma(z) on real sky (same SHELL_GAMMAS as synthetic!)
    g_smooth = np.zeros(n_obj, dtype=np.float64)
    for beta, (zlo, zhi) in enumerate(shell_bounds[:4]):
        in_b = (~is_star) & np.isfinite(z_phot) & (z_phot >= zlo) & (z_phot < zhi)
        g_smooth[in_b] = SHELL_GAMMAS[beta]
    g_smooth[(~is_star) & np.isfinite(z_phot) & (z_phot >= 1.20)] = FAINT_BG_GAMMA
    im_gz_p = _reshear_tile(+g_smooth, 0.0)
    im_gz_m = _reshear_tile(-g_smooth, 0.0)
    mp_gz = _measure_tile_image(im_gz_p)
    mm_gz = _measure_tile_image(im_gz_m)
    del im_gz_p, im_gz_m
    smooth_gz_bins = []
    for alpha, (alo, ahi) in enumerate(shell_bounds[:4]):
        m_a = np.isfinite(z_wl) & (z_wl >= alo) & (z_wl < ahi)
        res_a = measure_paired_shear_bias(
            mp_gz["e1"], mm_gz["e1"], mp_gz["R11"], mm_gz["R11"], SHELL_GAMMAS[alpha],
            sel_plus=mp_gz["sel_ns"] & m_a, sel_minus=mm_gz["sel_ns"] & m_a,
            sel_plus_1p=mp_gz["sel_1p"] & m_a, sel_plus_1m=mp_gz["sel_1m"] & m_a,
            sel_minus_1p=mm_gz["sel_1p"] & m_a, sel_minus_1m=mm_gz["sel_1m"] & m_a,
            mcal_step=MCAL_STEP, patch=patch_wl,
        )
        smooth_gz_bins.append(res_a)

    # --- 4. Self-Only Reshear Control (only target galaxy sheared, real neighbours UNSHEARED!) ---
    print(f"[real:{tile_name}] Running self-only reshear control (unsheared real neighbours)...")
    half = STAMP_N // 2
    ix_w = np.round(x_pix[wl_cand]).astype(np.int64)
    iy_w = np.round(y_pix[wl_cand]).astype(np.int64)
    sx_w = (fit.x_fit[wl_cand] - (ix_w - half)).astype(np.float32)
    sy_w = (fit.y_fit[wl_cand] - (iy_w - half)).astype(np.float32)
    re_w = np.clip(fit.re_pix[wl_cand], 0.05, 40.0)
    n_w = np.clip(fit.sersic_n[wl_cand], 0.5, 6.0)
    g1_w = fit.g1[wl_cand]
    g2_w = fit.g2[wl_cand]
    fl_w = np.maximum(fit.flux[wl_cand], 0.0)
    g1_wp, g2_wp = compose_reduced_shear(g1_w, g2_w, +GAMMA_TEST, 0.0)
    g1_wm, g2_wm = compose_reduced_shear(g1_w, g2_w, -GAMMA_TEST, 0.0)

    # Render M_target(0), M_target(+g), M_target(-g) per stamp and add to real stamp!
    st_orig = np.empty((len(wl_cand), STAMP_N, STAMP_N), dtype=np.float32)
    for i in range(len(wl_cand)):
        st_orig[i] = img_cal[iy_w[i] - half : iy_w[i] + half + 1, ix_w[i] - half : ix_w[i] + half + 1]
    m0_w = render_sersic_stamps(sx_w, sy_w, re_w, n_w, g1_w, g2_w, fl_w, psf_41, stamp_s=STAMP_N, psf_idx=cells[wl_cand])
    mp_w = render_sersic_stamps(sx_w, sy_w, re_w, n_w, g1_wp, g2_wp, fl_w, psf_41, stamp_s=STAMP_N, psf_idx=cells[wl_cand])
    mm_w = render_sersic_stamps(sx_w, sy_w, re_w, n_w, g1_wm, g2_wm, fl_w, psf_41, stamp_s=STAMP_N, psf_idx=cells[wl_cand])
    mp_self = measure_stamps_metacal(
        engine, np.where(ub_wl, fill_wl, st_orig + (mp_w - m0_w)).astype(np.float32), wts_wl, nois_wl, psfs_wl, offs_wl
    )
    mm_self = measure_stamps_metacal(
        engine, np.where(ub_wl, fill_wl, st_orig + (mm_w - m0_w)).astype(np.float32), wts_wl, nois_wl, psfs_wl, offs_wl
    )
    self_only_res = _split_summary(mp_self, mm_self, "g1")
    print(
        f"[real:{tile_name}] Self-only reshear: "
        f"m={self_only_res['all']['m']*1e3:+.1f}+/-{self_only_res['all']['m_err']*1e3:.1f}e-3 "
        f"(close={self_only_res['close_lt_1p5']['m']*1e3:+.1f}, iso={self_only_res['isolated_ge_1p5']['m']*1e3:+.1f})"
    )

    # --- 5. Same-Tile Real-Sky Balrog Injection Control ---
    print(f"[real:{tile_name}] Running same-tile real-sky Balrog control ({2*n_balrog_pairs} injections)...")
    rng_b = np.random.default_rng(50000 + int(tile_name.replace(".", "")))
    # Draw empirical galaxy templates from passing WL galaxies on this tile
    pool_idx = wl_cand[sel_wl]
    draw_i = rng_b.choice(pool_idx, size=n_balrog_pairs, replace=True)
    # Random valid interior unmasked positions (keep same pos for 90-deg twin pair!)
    bx_p = rng_b.uniform(100.0, width - 100.0, n_balrog_pairs)
    by_p = rng_b.uniform(100.0, height - 100.0, n_balrog_pairs)
    # Reject positions falling directly on masked pixels (iv_pix == 0)
    ok_pos = iv_pix[np.round(by_p).astype(int), np.round(bx_p).astype(int)] > 0
    # Also reject positions on masked star halos (closest object has MASK_4 != 0 within 2")
    d_b, nb_b = tree_all.query(np.c_[bx_p, by_p], k=1)
    ok_pos &= ~((d_b * PIX_SCALE < 2.0) & (m4[nb_b] != 0))
    bx_p, by_p, draw_i = bx_p[ok_pos], by_p[ok_pos], draw_i[ok_pos]
    d_b = d_b[ok_pos] * PIX_SCALE
    nb_b = nb_b[ok_pos]
    n_bp = len(bx_p)

    # Duplicate into 90-deg rotated twin pairs
    bx = np.repeat(bx_p, 2)
    by = np.repeat(by_p, 2)
    b_re = np.repeat(np.clip(fit.re_pix[draw_i], 0.2, 12.0), 2)
    b_n = np.repeat(np.clip(fit.sersic_n[draw_i], 0.5, 4.5), 2)
    b_fl = np.repeat(np.maximum(fit.flux[draw_i], 1.0), 2)
    b_g1 = np.empty(2 * n_bp)
    b_g2 = np.empty(2 * n_bp)
    b_g1[0::2] = fit.g1[draw_i]
    b_g2[0::2] = fit.g2[draw_i]
    b_g1[1::2] = -fit.g1[draw_i]
    b_g2[1::2] = -fit.g2[draw_i]
    b_cells = np.clip((by / height * 5).astype(np.int32), 0, 4) * 5 + np.clip((bx / width * 5).astype(np.int32), 0, 4)
    b_rnbr = np.repeat(d_b, 2)
    b_patch = np.repeat(np.arange(n_bp) % 20, 2)

    st_bg, wts_b_raw, nois_b, psfs_b, offs_b = _extract_tile_stamps(
        img_cal, iv_pix, bx, by, psf_51, b_cells,
        noise_seed=90000 + int(tile_name.replace(".", "")),
    )
    # Voronoi uberseg on real neighbours >= 3.8 px (0.70") for exact parity with real-tile targets & Calum Wave 9
    b_ix = np.round(bx).astype(np.int64)
    b_iy = np.round(by).astype(np.int64)
    sx_b = (bx - (b_ix - half)).astype(np.float32)
    sy_b = (by - (b_iy - half)).astype(np.float32)
    nbr_lists_b = tree_all.query_ball_point(np.c_[bx, by], r=36.0)
    nbr_xy_b = [
        (x_pix[nlist] - (b_ix[i] - half), y_pix[nlist] - (b_iy[i] - half), fr_clean[nlist])
        for i, nlist in enumerate(nbr_lists_b)
    ]
    ub_b = _build_noisefill_masks(STAMP_N, sx_b, sy_b, nbr_xy_b, min_deblend_pix=8.1, r_keep_pix=6.5)
    rng_fill_b = np.random.default_rng(95000 + int(tile_name.replace(".", "")))
    med_iv_b = np.maximum(np.median(wts_b_raw, axis=(1, 2)), 1e-12)
    sig_b_loc = np.where(
        wts_b_raw > 0.0,
        1.0 / np.sqrt(np.maximum(wts_b_raw, 1e-12)),
        1.0 / np.sqrt(med_iv_b[:, None, None]),
    )
    fill_b = (rng_fill_b.standard_normal(wts_b_raw.shape) * sig_b_loc).astype(np.float32)
    wts_b = np.where(ub_b, 0.0, wts_b_raw).astype(np.float32)

    bg1_p, bg2_p = compose_reduced_shear(b_g1, b_g2, +GAMMA_TEST, 0.0)
    bg1_m, bg2_m = compose_reduced_shear(b_g1, b_g2, -GAMMA_TEST, 0.0)
    inj_p = render_sersic_stamps(sx_b, sy_b, b_re, b_n, bg1_p, bg2_p, b_fl, psf_41, stamp_s=STAMP_N, psf_idx=b_cells)
    inj_m = render_sersic_stamps(sx_b, sy_b, b_re, b_n, bg1_m, bg2_m, b_fl, psf_41, stamp_s=STAMP_N, psf_idx=b_cells)
    # Flux-weighted real-sky fraction inside injected template
    t0_b = 0.5 * (inj_p + inj_m)
    w_t0 = np.maximum(t0_b, 0.0)
    self_f = np.sum(w_t0 * w_t0, axis=(1, 2))
    real_f = np.sum(w_t0 * np.maximum(st_bg, 0.0), axis=(1, 2))
    b_freal = real_f / np.maximum(self_f + real_f, 1e-30)

    mp_bal = measure_stamps_metacal(
        engine, np.where(ub_b, fill_b, st_bg + inj_p).astype(np.float32), wts_b, nois_b, psfs_b, offs_b
    )
    mm_bal = measure_stamps_metacal(
        engine, np.where(ub_b, fill_b, st_bg + inj_m).astype(np.float32), wts_b, nois_b, psfs_b, offs_b
    )

    def _bal_calc(mask: np.ndarray) -> dict[str, float]:
        return measure_paired_shear_bias(
            mp_bal["e1"], mm_bal["e1"], mp_bal["R11"], mm_bal["R11"], GAMMA_TEST,
            sel_plus=mp_bal["sel_ns"] & mask, sel_minus=mm_bal["sel_ns"] & mask,
            sel_plus_1p=mp_bal["sel_1p"] & mask, sel_plus_1m=mp_bal["sel_1m"] & mask,
            sel_minus_1p=mm_bal["sel_1p"] & mask, sel_minus_1m=mm_bal["sel_1m"] & mask,
            mcal_step=MCAL_STEP, patch=b_patch,
        )

    bal_snr = 0.5 * (np.nan_to_num(mp_bal["s2n"], nan=0.0) + np.nan_to_num(mm_bal["s2n"], nan=0.0))
    balrog_res = {
        "all": _bal_calc(np.ones(len(bx), dtype=bool)),
        "close_lt_1p5": _bal_calc(b_rnbr < 1.5),
        "isolated_ge_1p5": _bal_calc(b_rnbr >= 1.5),
        "freal_bins": {
            f"{a:.2f}-{b:.2f}": _bal_calc((b_freal >= a) & (b_freal < b))
            for a, b in ((0.0, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.01))
        },
        "fracflux_bins": {
            f"{a:.2f}-{b:.2f}": _bal_calc((b_freal >= a) & (b_freal < b))
            for a, b in ((0.0, 0.05), (0.05, 0.20), (0.20, 0.50), (0.50, 1.01))
        },
        "snr_bins_iso": {
            f"{int(a)}-{int(b) if b < 1e5 else 'inf'}": _bal_calc(
                (b_rnbr >= 1.5) & (b_freal < 0.05) & (bal_snr >= a) & (bal_snr < b)
            )
            for a, b in ((10.0, 20.0), (20.0, 40.0), (40.0, 80.0), (80.0, 1e6))
        },
        "close_frac": float(np.mean(b_rnbr < 1.5)),
    }
    print(
        f"[real:{tile_name}] Same-tile Balrog: "
        f"m={balrog_res['all']['m']*1e3:+.1f}+/-{balrog_res['all']['m_err']*1e3:.1f}e-3 "
        f"(close={balrog_res['close_lt_1p5']['m']*1e3:+.1f}, iso={balrog_res['isolated_ge_1p5']['m']*1e3:+.1f})"
    )

    return {
        "tile": tile_name,
        "n_objects": int(n_obj),
        "n_wl_candidates": len(wl_cand),
        "n_stars_preserved": int(np.sum(is_star & interior)),
        "psf_fwhm_arcsec_median": float(np.nanmedian(fwhm_cells)),
        "sky_sigma_adu": sky_sig,
        "noise_corr_5x5": nc,
        "max_bright_star_core_delta": max_star_core_diff,
        "residual_audit": resid_audit,
        "close_blend_frac_wl": float(np.mean(r_nbr_as[sel_wl] < 1.5)),
        "coherent_reshear_g1": coh_g1,
        "coherent_reshear_g2": coh_g2,
        "coherent_reshear_stage3_nodx_g1": coh_s3_nodx,
        "self_only_reshear_g1": self_only_res,
        "same_tile_balrog_g1": balrog_res,
        "tomo_response_matrix_5x5": {
            "shell_bounds": shell_bounds,
            "M": mat_m.tolist(),
            "M_err": mat_err.tolist(),
        },
        "smooth_gz_reshear_bins": smooth_gz_bins,
        "timing_sec": {
            "tractor_fit": float(t_fit),
            "render_base_pair": float(t_render_base),
            "reshear_1_pair": float(t_reshear_pair),
            "metacal_1_pair": float(t_mcal_pair),
            "total_tile": float(time.perf_counter() - t0),
        },
    }


def run_real_tiles(
    out_dir: Path,
    stage34_dir: Path,
    tiles: tuple[str, ...] = ("187.257", "261.285"),
    *,
    n_balrog_pairs: int = 2500,
    batch_size: int = 512,
    require_jax_engine: bool = True,
) -> dict[str, Any]:
    """Run real-sky UNIONS subtract-and-reshear proof-of-concept across tiles."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = _try_build_jax_engine(batch_size=batch_size, require=require_jax_engine)
    psf_test = _pad_psf_odd(
        galsim.Moffat(beta=3.5, fwhm=0.72 / PIX_SCALE).drawImage(nx=31, ny=31, scale=1.0, method="auto").array
    )
    null_res = _verify_metacal_sign_and_null(engine, psf_test)

    per_tile = {}
    for tname in tiles:
        tdash = tname.replace(".", "-")
        per_tile[tname] = _run_one_real_tile(
            tname, stage34_dir / f"stage34_{tdash}.npz", out_dir, engine,
            n_balrog_pairs=n_balrog_pairs, batch_size=batch_size,
        )

    # Combine inverse-variance weighted summary across tiles
    def _ivw(key_path: list[str]) -> dict[str, float]:
        vals, errs, svals, serrs = [], [], [], []
        for t in per_tile.values():
            cur: Any = t
            for k in key_path:
                cur = cur[k]
            if np.isfinite(cur["m"]) and np.isfinite(cur["m_err"]) and cur["m_err"] > 0:
                vals.append(cur["m"])
                errs.append(cur["m_err"])
            if np.isfinite(cur.get("m_shear", np.nan)) and np.isfinite(cur.get("m_shear_err", np.nan)) and cur["m_shear_err"] > 0:
                svals.append(cur["m_shear"])
                serrs.append(cur["m_shear_err"])
        out_d: dict[str, float] = {"m": float("nan"), "m_err": float("nan"), "m_shear": float("nan"), "m_shear_err": float("nan")}
        if vals:
            w = 1.0 / (np.asarray(errs) ** 2)
            out_d["m"] = float(np.sum(w * vals) / np.sum(w))
            out_d["m_err"] = float(1.0 / np.sqrt(np.sum(w)))
        if svals:
            ws = 1.0 / (np.asarray(serrs) ** 2)
            out_d["m_shear"] = float(np.sum(ws * svals) / np.sum(ws))
            out_d["m_shear_err"] = float(1.0 / np.sqrt(np.sum(ws)))
        return out_d

    combined = {
        "coherent_reshear_g1_all": _ivw(["coherent_reshear_g1", "all"]),
        "coherent_reshear_g2_all": _ivw(["coherent_reshear_g2", "all"]),
        "coherent_reshear_stage3_nodx_all": _ivw(["coherent_reshear_stage3_nodx_g1", "all"]),
        "coherent_reshear_g1_close": _ivw(["coherent_reshear_g1", "close_lt_1p5"]),
        "coherent_reshear_g1_iso": _ivw(["coherent_reshear_g1", "isolated_ge_1p5"]),
        "self_only_reshear_all": _ivw(["self_only_reshear_g1", "all"]),
        "self_only_reshear_close": _ivw(["self_only_reshear_g1", "close_lt_1p5"]),
        "self_only_reshear_iso": _ivw(["self_only_reshear_g1", "isolated_ge_1p5"]),
        "same_tile_balrog_all": _ivw(["same_tile_balrog_g1", "all"]),
        "same_tile_balrog_close": _ivw(["same_tile_balrog_g1", "close_lt_1p5"]),
        "same_tile_balrog_iso": _ivw(["same_tile_balrog_g1", "isolated_ge_1p5"]),
    }
    # Combined 5x5 response matrix
    m_list = [np.asarray(t["tomo_response_matrix_5x5"]["M"]) for t in per_tile.values()]
    e_list = [np.asarray(t["tomo_response_matrix_5x5"]["M_err"]) for t in per_tile.values()]
    w_m = np.sum([1.0 / np.maximum(e * e, 1e-12) for e in e_list], axis=0)
    m_comb = np.sum([m / np.maximum(e * e, 1e-12) for m, e in zip(m_list, e_list)], axis=0) / w_m
    e_comb = 1.0 / np.sqrt(w_m)

    summary = {
        "tiles": list(tiles),
        "null_check": null_res,
        "per_tile": per_tile,
        "combined": combined,
        "combined_tomo_matrix_5x5": {
            "shell_bounds": [(0.10, 0.38), (0.38, 0.55), (0.55, 0.75), (0.75, 1.20), (1.20, 9.99)],
            "M": m_comb.tolist(),
            "M_err": e_comb.tolist(),
        },
        "wall_sec": float(time.perf_counter() - t0),
        "peak_vram_gb": _gpu_peak_vram_gb(),
    }
    out_json = out_dir / "real_sky_benchmark.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"[real] Done in {summary['wall_sec']:.1f}s (VRAM {summary['peak_vram_gb']:.2f} GB) -> {out_json}")
    return summary


def _paired_diff_jackknife(
    mp_a: dict[str, np.ndarray],
    mm_a: dict[str, np.ndarray],
    mp_b: dict[str, np.ndarray],
    mm_b: dict[str, np.ndarray],
    gamma_val: float,
    patch: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Paired CRN jackknife difference ``Delta m_shear = m_shear(A) - m_shear(B)``."""
    msk = np.ones(len(patch), dtype=bool) if mask is None else mask
    sa = mp_a["sel_ns"] & mm_a["sel_ns"] & msk
    sb = mp_b["sel_ns"] & mm_b["sel_ns"] & msk
    if np.sum(sa) < 8 or np.sum(sb) < 8:
        return {"dm_shear": float("nan"), "dm_shear_err": float("nan")}

    def _m_on(sel: np.ndarray, mp: dict[str, np.ndarray], mm: dict[str, np.ndarray]) -> float:
        num = float(np.mean(mp["e1"][sel] - mm["e1"][sel]))
        den = float(np.mean(mp["R11"][sel] + mm["R11"][sel]))
        return (num / (den * gamma_val)) - 1.0

    full = _m_on(sa, mp_a, mm_a) - _m_on(sb, mp_b, mm_b)
    uniq = np.unique(patch[sa | sb])
    jk = []
    for u in uniq:
        keep = patch != u
        if np.sum(sa & keep) >= 4 and np.sum(sb & keep) >= 4:
            jk.append(_m_on(sa & keep, mp_a, mm_a) - _m_on(sb & keep, mp_b, mm_b))
    if len(jk) >= 2:
        arr = np.asarray(jk)
        n_jk = len(arr)
        err = float(np.sqrt((n_jk - 1.0) / n_jk * np.sum((arr - np.mean(arr)) ** 2)))
    else:
        err = float("nan")
    return {"dm_shear": float(full), "dm_shear_err": err}


def _run_one_real_balrog_tile(
    tile_name: str,
    stage34_npz: Path,
    engine: Any,
    *,
    n_balrog_pairs: int = 5000,
) -> dict[str, Any]:
    """Head-to-head real-sky Standard Balrog vs Resheared-Sky Balrog on one UNIONS tile.

    Tests the exact same ``2 * n_balrog_pairs`` injected templates & clean unmasked sky
    sites across four regimes:
      1. Standard Balrog (unsheared real sky),
      2. Coherent Resheared-Sky Balrog — shape-only (real galaxies resheared in shape),
      3. Coherent Resheared-Sky Balrog — shape + local position (real galaxies within
         24 px resheared in shape AND relative separation around each Balrog target),
      4. Tomographic gamma(z) Resheared-Sky Balrog (real galaxies resheared at their
         own frostz redshift, injected templates sheared at their frostz redshift).
    """
    from shapepipe.modules.tractor_package import tile as sp_tile

    t0 = time.perf_counter()
    utp_root = Path("/project/6001537/cmurray/unions_tractor_photometry")
    rtiles_dir = Path("/project/6001537/unions-wl/tiles")
    cat_p = utp_root / f"data/cat/cat_{tile_name}.npz"

    print(f"[real-balrog:{tile_name}] Loading tile, Stage 3/4, and fitting Tractor...")
    loaded = sp_tile.load_band_image(tile_name, "r", [utp_root / "data/tiles", rtiles_dir])
    if loaded is None:
        raise FileNotFoundError(f"Could not find CFIS.{tile_name}.r.fits")
    img_raw, iv_raw, hdr, good = loaded
    img_cal, iv_cal, cal_info = sp_tile.calibrate_band(img_raw, iv_raw, good)
    nc = float(cal_info.get("noise_corr", 1.0))
    iv_pix = (iv_cal * (nc * nc)).astype(np.float32)

    cat_d = np.load(cat_p, allow_pickle=False)
    s34 = np.load(stage34_npz, allow_pickle=False)
    ra = np.asarray(cat_d["XWIN_WORLD"], dtype=np.float64)
    dec = np.asarray(cat_d["YWIN_WORLD"], dtype=np.float64)
    x_pix, y_pix = sp_tile.pixel_xy(hdr, ra, dec)
    mag_auto = np.asarray(cat_d["MAG_AUTO"], dtype=np.float64)
    flux_rad = np.asarray(cat_d["FLUX_RADIUS"], dtype=np.float64)
    flags_sex = np.asarray(cat_d["FLAGS"], dtype=np.int32)
    star_score = np.asarray(cat_d["star_score"], dtype=np.float64)
    m4 = np.asarray(cat_d["MASK_4_Stars"], dtype=np.int32)
    m8 = np.asarray(cat_d["MASK_8_Manual"], dtype=np.int32)
    m64 = np.asarray(cat_d["MASK_64_r"], dtype=np.int32)
    m1024 = np.asarray(cat_d["MASK_1024_Maximask"], dtype=np.int32)

    psf_stars_sel, fr_star = sp_tile.select_stars(mag_auto, flux_rad, flags_sex)
    psf_41, _, _ = sp_tile.build_empirical_psf(
        img_cal, iv_cal, x_pix[psf_stars_sel], y_pix[psf_stars_sel], ncell=5
    )
    psf_51 = _pad_psf_odd(psf_41, STAMP_N)
    height, width = img_cal.shape
    cx = np.clip((x_pix / width * 5).astype(np.int32), 0, 4)
    cy = np.clip((y_pix / height * 5).astype(np.int32), 0, 4)
    cells = cy * 5 + cx

    is_star = (
        (np.isfinite(star_score) & (star_score > 0.5))
        | (m4 != 0)
        | (
            (flags_sex == 0)
            & (mag_auto < 21.5)
            & np.isfinite(flux_rad)
            & (np.abs(flux_rad - fr_star) < 0.25)
        )
    )
    interior = (
        np.isfinite(x_pix) & np.isfinite(y_pix)
        & (x_pix > 40.0) & (x_pix < width - 40.0)
        & (y_pix > 40.0) & (y_pix < height - 40.0)
        & np.isfinite(mag_auto)
    )
    ext_r = np.nan_to_num(s34["EXTINCTION_r"].astype(np.float64), nan=0.0)
    ujy_to_adu = (10.0 ** (0.4 * (30.0 - 23.9))) * (10.0 ** (-0.4 * ext_r))
    s3_flux_adu = np.nan_to_num(s34["FLUX_r"].astype(np.float64), nan=0.0) * ujy_to_adu
    s3_re_pix = np.clip(np.nan_to_num(s34["TRACTOR_RE"].astype(np.float64), nan=0.25) / PIX_SCALE, 0.2, 40.0)
    s3_n = np.clip(np.nan_to_num(s34["TRACTOR_N"].astype(np.float64), nan=1.2), 0.5, 6.0)
    s3_g1 = np.clip(np.nan_to_num(s34["TRACTOR_G1"].astype(np.float64), nan=0.0), -0.85, 0.85)
    s3_g2 = np.clip(np.nan_to_num(s34["TRACTOR_G2"].astype(np.float64), nan=0.0), -0.85, 0.85)
    z_phot = np.asarray(s34["Z_PHOT"], dtype=np.float64)

    fit = fit_scenes_jax(
        img_cal, iv_cal, x_pix, y_pix, psf_41,
        re_guess_pix=s3_re_pix, n_guess=s3_n, g1_guess=s3_g1, g2_guess=s3_g2,
        flux_guess=np.maximum(s3_flux_adu, 1.0), is_star=is_star, psf_idx=cells,
        n_iter=12, prior_sig=DEFAULT_PRIOR_SIG, chunk=1024,
    )
    res0 = subtract_and_reshear_image(
        img_cal, fit.x_fit, fit.y_fit, fit.re_pix, fit.sersic_n,
        fit.g1, fit.g2, np.maximum(fit.flux, 0.0), psf_41, 0.0, 0.0,
        is_star=is_star, psf_idx=cells, return_model_and_residual=True,
    )
    assert res0.model is not None
    im_c1p = subtract_and_reshear_image(
        img_cal, fit.x_fit, fit.y_fit, fit.re_pix, fit.sersic_n,
        fit.g1, fit.g2, np.maximum(fit.flux, 0.0), psf_41, +GAMMA_TEST, 0.0,
        is_star=is_star, psf_idx=cells,
    ).resheared
    im_c1m = subtract_and_reshear_image(
        img_cal, fit.x_fit, fit.y_fit, fit.re_pix, fit.sersic_n,
        fit.g1, fit.g2, np.maximum(fit.flux, 0.0), psf_41, -GAMMA_TEST, 0.0,
        is_star=is_star, psf_idx=cells,
    ).resheared

    shell_bounds = [(0.10, 0.38), (0.38, 0.55), (0.55, 0.75), (0.75, 1.20), (1.20, 9.99)]
    g_smooth = np.zeros(len(x_pix), dtype=np.float64)
    for beta, (zlo, zhi) in enumerate(shell_bounds[:4]):
        in_b = (~is_star) & np.isfinite(z_phot) & (z_phot >= zlo) & (z_phot < zhi)
        g_smooth[in_b] = SHELL_GAMMAS[beta]
    g_smooth[(~is_star) & np.isfinite(z_phot) & (z_phot >= 1.20)] = FAINT_BG_GAMMA
    im_gzp = subtract_and_reshear_image(
        img_cal, fit.x_fit, fit.y_fit, fit.re_pix, fit.sersic_n,
        fit.g1, fit.g2, np.maximum(fit.flux, 0.0), psf_41, +g_smooth, 0.0,
        is_star=is_star, psf_idx=cells,
    ).resheared
    im_gzm = subtract_and_reshear_image(
        img_cal, fit.x_fit, fit.y_fit, fit.re_pix, fit.sersic_n,
        fit.g1, fit.g2, np.maximum(fit.flux, 0.0), psf_41, -g_smooth, 0.0,
        is_star=is_star, psf_idx=cells,
    ).resheared

    # Clean WL template pool & clean footprint-masked random injection sites
    clean_gal = (
        interior & (~is_star) & (m4 == 0) & (m8 == 0) & (m64 == 0) & (m1024 == 0)
        & fit.ok & (fit.flux > 0) & (mag_auto > 19.5) & (mag_auto < 24.3)
        & (fit.re_pix > 0.4) & (fit.re_pix < 8.0) & np.isfinite(z_phot) & (z_phot >= 0.10) & (z_phot < 1.20)
    )
    pool_idx = np.flatnonzero(clean_gal)
    tree_all = cKDTree(np.c_[x_pix, y_pix])
    bad_obj = (m4 != 0) | (m8 != 0) | (m64 != 0) | (m1024 != 0)
    tree_bad = cKDTree(np.c_[x_pix[bad_obj], y_pix[bad_obj]]) if np.any(bad_obj) else None
    bright_star = is_star & (mag_auto < 17.0)
    tree_bs = cKDTree(np.c_[x_pix[bright_star], y_pix[bright_star]]) if np.any(bright_star) else None

    rng_b = np.random.default_rng(77000 + int(tile_name.replace(".", "")))
    n_cand = int(n_balrog_pairs * 1.45)
    bx_p = rng_b.uniform(120.0, width - 120.0, n_cand)
    by_p = rng_b.uniform(120.0, height - 120.0, n_cand)
    ok_pos = np.ones(n_cand, dtype=bool)
    ix_c = np.round(bx_p).astype(int)
    iy_c = np.round(by_p).astype(int)
    for k in range(n_cand):
        if np.any(iv_pix[iy_c[k] - 7 : iy_c[k] + 8, ix_c[k] - 7 : ix_c[k] + 8] <= 0.0):
            ok_pos[k] = False
    if tree_bad is not None:
        d_bad, _ = tree_bad.query(np.c_[bx_p, by_p], k=1)
        ok_pos &= (d_bad * PIX_SCALE) > 5.0
    if tree_bs is not None:
        d_bs, _ = tree_bs.query(np.c_[bx_p, by_p], k=1)
        ok_pos &= (d_bs * PIX_SCALE) > 15.0

    bx_p = bx_p[ok_pos][:n_balrog_pairs]
    by_p = by_p[ok_pos][:n_balrog_pairs]
    n_bp = len(bx_p)
    draw_i = rng_b.choice(pool_idx, size=n_bp, replace=True)
    d_b, _ = tree_all.query(np.c_[bx_p, by_p], k=1)
    d_b = d_b * PIX_SCALE

    bx = np.repeat(bx_p, 2)
    by = np.repeat(by_p, 2)
    b_re = np.repeat(np.clip(fit.re_pix[draw_i], 0.3, 10.0), 2)
    b_n = np.repeat(np.clip(fit.sersic_n[draw_i], 0.5, 4.5), 2)
    b_fl = np.repeat(np.maximum(fit.flux[draw_i], 1.0), 2)
    b_z = np.repeat(z_phot[draw_i], 2)
    b_sh = np.clip(np.digitize(b_z, TOMO_EDGES) - 1, 0, 3)
    b_gz = np.asarray(SHELL_GAMMAS, dtype=np.float64)[b_sh]
    b_g1 = np.empty(2 * n_bp)
    b_g2 = np.empty(2 * n_bp)
    b_g1[0::2] = fit.g1[draw_i]
    b_g2[0::2] = fit.g2[draw_i]
    b_g1[1::2] = -fit.g1[draw_i]
    b_g2[1::2] = -fit.g2[draw_i]
    b_cells = np.clip((by / height * 5).astype(np.int32), 0, 4) * 5 + np.clip((bx / width * 5).astype(np.int32), 0, 4)
    b_rnbr = np.repeat(d_b, 2)
    b_patch = np.repeat(np.arange(n_bp) % 20, 2)

    half = STAMP_N // 2
    b_ix = np.round(bx).astype(np.int64)
    b_iy = np.round(by).astype(np.int64)
    sx_b = (bx - (b_ix - half)).astype(np.float32)
    sy_b = (by - (b_iy - half)).astype(np.float32)

    st_bg, wts_b_raw, nois_b, psfs_b, offs_b = _extract_tile_stamps(
        img_cal, iv_pix, bx, by, psf_51, b_cells,
        noise_seed=91000 + int(tile_name.replace(".", "")),
    )

    def _cut_stamps(im_src: np.ndarray) -> np.ndarray:
        out = np.empty((2 * n_bp, STAMP_N, STAMP_N), dtype=np.float32)
        for i in range(2 * n_bp):
            out[i] = im_src[b_iy[i] - half : b_iy[i] + half + 1, b_ix[i] - half : b_ix[i] + half + 1]
        return out

    st_mod = _cut_stamps(res0.model)
    st_c1p = _cut_stamps(im_c1p)
    st_c1m = _cut_stamps(im_c1m)
    st_gzp = _cut_stamps(im_gzp)
    st_gzm = _cut_stamps(im_gzm)

    # Local coherent shape + position reshear of real neighbours around each unique Balrog target
    nbr_lists_u = tree_all.query_ball_point(np.c_[bx_p, by_p], r=24.0)
    u_idx_list, j_idx_list = [], []
    sx0_l, sy0_l, sxp_l, syp_l, sxm_l, sym_l = [], [], [], [], [], []
    fac = 1.0 / np.sqrt(1.0 - GAMMA_TEST * GAMMA_TEST)
    for u, nlist in enumerate(nbr_lists_u):
        ix_u = int(b_ix[2 * u])
        iy_u = int(b_iy[2 * u])
        bx_st = float(bx_p[u] - (ix_u - half))
        by_st = float(by_p[u] - (iy_u - half))
        for j in nlist:
            if is_star[j] or (not fit.ok[j]) or (fit.flux[j] <= 0.0):
                continue
            sx0 = float(fit.x_fit[j] - (ix_u - half))
            sy0 = float(fit.y_fit[j] - (iy_u - half))
            dx = sx0 - bx_st
            dy = sy0 - by_st
            u_idx_list.append(u)
            j_idx_list.append(j)
            sx0_l.append(sx0)
            sy0_l.append(sy0)
            sxp_l.append(bx_st + fac * (1.0 + GAMMA_TEST) * dx)
            syp_l.append(by_st + fac * (1.0 - GAMMA_TEST) * dy)
            sxm_l.append(bx_st + fac * (1.0 - GAMMA_TEST) * dx)
            sym_l.append(by_st + fac * (1.0 + GAMMA_TEST) * dy)

    st_pos_p = st_bg.copy()
    st_pos_m = st_bg.copy()
    if len(j_idx_list) > 0:
        j_arr = np.asarray(j_idx_list, dtype=np.int64)
        u_arr = np.asarray(u_idx_list, dtype=np.int64)
        ng1_p, ng2_p = compose_reduced_shear(fit.g1[j_arr], fit.g2[j_arr], +GAMMA_TEST, 0.0)
        ng1_m, ng2_m = compose_reduced_shear(fit.g1[j_arr], fit.g2[j_arr], -GAMMA_TEST, 0.0)
        re_n = np.clip(fit.re_pix[j_arr], 0.05, 40.0)
        sn_n = np.clip(fit.sersic_n[j_arr], 0.5, 6.0)
        fl_n = np.maximum(fit.flux[j_arr], 0.0)
        c_n = cells[j_arr]
        m0_n = render_sersic_stamps(
            np.asarray(sx0_l), np.asarray(sy0_l), re_n, sn_n, fit.g1[j_arr], fit.g2[j_arr], fl_n, psf_41,
            stamp_s=STAMP_N, psf_idx=c_n,
        )
        mp_n = render_sersic_stamps(
            np.asarray(sxp_l), np.asarray(syp_l), re_n, sn_n, ng1_p, ng2_p, fl_n, psf_41,
            stamp_s=STAMP_N, psf_idx=c_n,
        )
        mm_n = render_sersic_stamps(
            np.asarray(sxm_l), np.asarray(sym_l), re_n, sn_n, ng1_m, ng2_m, fl_n, psf_41,
            stamp_s=STAMP_N, psf_idx=c_n,
        )
        dp_n = (mp_n - m0_n).astype(np.float32)
        dm_n = (mm_n - m0_n).astype(np.float32)
        for k in range(len(u_arr)):
            u = int(u_arr[k])
            st_pos_p[2 * u] += dp_n[k]
            st_pos_p[2 * u + 1] += dp_n[k]
            st_pos_m[2 * u] += dm_n[k]
            st_pos_m[2 * u + 1] += dm_n[k]

    # Foreign-island noisefill masking matching real-tile targets
    fr_clean = np.clip(np.nan_to_num(flux_rad, nan=2.0), 1.0, 15.0)
    nbr_lists_b = tree_all.query_ball_point(np.c_[bx, by], r=36.0)
    nbr_xy_b = [
        (x_pix[nlist] - (b_ix[i] - half), y_pix[nlist] - (b_iy[i] - half), fr_clean[nlist])
        for i, nlist in enumerate(nbr_lists_b)
    ]
    ub_b = _build_noisefill_masks(STAMP_N, sx_b, sy_b, nbr_xy_b, min_deblend_pix=8.1, r_keep_pix=6.5)
    rng_fill = np.random.default_rng(96000 + int(tile_name.replace(".", "")))
    med_iv_b = np.maximum(np.median(wts_b_raw, axis=(1, 2)), 1e-12)
    sig_b_loc = np.where(
        wts_b_raw > 0.0,
        1.0 / np.sqrt(np.maximum(wts_b_raw, 1e-12)),
        1.0 / np.sqrt(med_iv_b[:, None, None]),
    )
    fill_b = (rng_fill.standard_normal(wts_b_raw.shape) * sig_b_loc).astype(np.float32)
    wts_b = np.where(ub_b, 0.0, wts_b_raw).astype(np.float32)

    # Render clean sheared Balrog targets (coherent and tomographic)
    bg1_p, bg2_p = compose_reduced_shear(b_g1, b_g2, +GAMMA_TEST, 0.0)
    bg1_m, bg2_m = compose_reduced_shear(b_g1, b_g2, -GAMMA_TEST, 0.0)
    inj_p = render_sersic_stamps(sx_b, sy_b, b_re, b_n, bg1_p, bg2_p, b_fl, psf_41, stamp_s=STAMP_N, psf_idx=b_cells)
    inj_m = render_sersic_stamps(sx_b, sy_b, b_re, b_n, bg1_m, bg2_m, b_fl, psf_41, stamp_s=STAMP_N, psf_idx=b_cells)

    bg1_gzp, bg2_gzp = compose_reduced_shear(b_g1, b_g2, +b_gz, 0.0)
    bg1_gzm, bg2_gzm = compose_reduced_shear(b_g1, b_g2, -b_gz, 0.0)
    inj_gzp = render_sersic_stamps(sx_b, sy_b, b_re, b_n, bg1_gzp, bg2_gzp, b_fl, psf_41, stamp_s=STAMP_N, psf_idx=b_cells)
    inj_gzm = render_sersic_stamps(sx_b, sy_b, b_re, b_n, bg1_gzm, bg2_gzm, b_fl, psf_41, stamp_s=STAMP_N, psf_idx=b_cells)

    # Noise-free FRACFLUX_r from Tractor model
    t0_b = 0.5 * (inj_p + inj_m)
    w_t0 = np.maximum(t0_b, 0.0)
    self_f = np.sum(w_t0 * w_t0, axis=(1, 2))
    mod_f = np.sum(w_t0 * np.maximum(st_mod, 0.0), axis=(1, 2))
    b_ff = mod_f / np.maximum(self_f + mod_f, 1e-30)

    def _run_pair(bg_p: np.ndarray, bg_m: np.ndarray, tg_p: np.ndarray, tg_m: np.ndarray):
        mp = measure_stamps_metacal(
            engine, np.where(ub_b, fill_b, bg_p + tg_p).astype(np.float32), wts_b, nois_b, psfs_b, offs_b
        )
        mm = measure_stamps_metacal(
            engine, np.where(ub_b, fill_b, bg_m + tg_m).astype(np.float32), wts_b, nois_b, psfs_b, offs_b
        )
        return mp, mm

    mp_std, mm_std = _run_pair(st_bg, st_bg, inj_p, inj_m)
    mp_shp, mm_shp = _run_pair(st_c1p, st_c1m, inj_p, inj_m)
    mp_pos, mm_pos = _run_pair(st_pos_p, st_pos_m, inj_p, inj_m)
    mp_gz, mm_gz = _run_pair(st_gzp, st_gzm, inj_gzp, inj_gzm)

    def _summ(mp, mm, g_arr: np.ndarray | float) -> dict[str, Any]:
        def _c(mask: np.ndarray) -> dict[str, float]:
            sp = mp["sel_ns"] & mask
            sm = mm["sel_ns"] & mask
            if np.sum(sp) < 4 or np.sum(sm) < 4:
                return {"m": float("nan"), "m_err": float("nan"), "m_shear": float("nan"), "m_shear_err": float("nan")}
            gv = float(g_arr) if np.ndim(g_arr) == 0 else 0.5 * (float(np.mean(g_arr[sp])) + float(np.mean(g_arr[sm])))
            return measure_paired_shear_bias(
                mp["e1"], mm["e1"], mp["R11"], mm["R11"], gv,
                sel_plus=sp, sel_minus=sm,
                sel_plus_1p=mp["sel_1p"] & mask, sel_plus_1m=mp["sel_1m"] & mask,
                sel_minus_1p=mm["sel_1p"] & mask, sel_minus_1m=mm["sel_1m"] & mask,
                mcal_step=MCAL_STEP, patch=b_patch,
            )

        return {
            "all": _c(np.ones(2 * n_bp, dtype=bool)),
            "close_lt_1p5": _c(b_rnbr < 1.5),
            "isolated_ge_1p5": _c(b_rnbr >= 1.5),
            "fracflux_bins": {
                f"{a:.2f}-{b:.2f}": _c((b_ff >= a) & (b_ff < b))
                for a, b in ((0.0, 0.05), (0.05, 0.20), (0.20, 0.50), (0.50, 1.01))
            },
            "tomo_bins": [_c(b_sh == k) for k in range(4)],
        }

    res_std = _summ(mp_std, mm_std, GAMMA_TEST)
    res_shp = _summ(mp_shp, mm_shp, GAMMA_TEST)
    res_pos = _summ(mp_pos, mm_pos, GAMMA_TEST)
    res_gz = _summ(mp_gz, mm_gz, b_gz)

    diffs = {
        "shape_minus_std_all": _paired_diff_jackknife(mp_shp, mm_shp, mp_std, mm_std, GAMMA_TEST, b_patch),
        "shape_minus_std_close": _paired_diff_jackknife(mp_shp, mm_shp, mp_std, mm_std, GAMMA_TEST, b_patch, b_rnbr < 1.5),
        "shape_minus_std_iso": _paired_diff_jackknife(mp_shp, mm_shp, mp_std, mm_std, GAMMA_TEST, b_patch, b_rnbr >= 1.5),
        "shapepos_minus_std_all": _paired_diff_jackknife(mp_pos, mm_pos, mp_std, mm_std, GAMMA_TEST, b_patch),
        "shapepos_minus_std_close": _paired_diff_jackknife(mp_pos, mm_pos, mp_std, mm_std, GAMMA_TEST, b_patch, b_rnbr < 1.5),
        "shapepos_minus_std_iso": _paired_diff_jackknife(mp_pos, mm_pos, mp_std, mm_std, GAMMA_TEST, b_patch, b_rnbr >= 1.5),
    }

    print(
        f"[real-balrog:{tile_name}] ({2*n_bp} inj, close={np.mean(b_rnbr < 1.5)*100:.1f}%): "
        f"Std={res_std['all']['m_shear']*1e3:+.1f}±{res_std['all']['m_shear_err']*1e3:.1f}, "
        f"RS-Shape={res_shp['all']['m_shear']*1e3:+.1f} (d={diffs['shape_minus_std_all']['dm_shear']*1e3:+.1f}±{diffs['shape_minus_std_all']['dm_shear_err']*1e3:.1f}), "
        f"RS-Shape+Pos={res_pos['all']['m_shear']*1e3:+.1f} (d={diffs['shapepos_minus_std_all']['dm_shear']*1e3:+.1f}±{diffs['shapepos_minus_std_all']['dm_shear_err']*1e3:.1f}), "
        f"RS-gamma(z)={res_gz['all']['m_shear']*1e3:+.1f}e-3"
    )
    return {
        "tile": tile_name,
        "n_injections": int(2 * n_bp),
        "close_frac": float(np.mean(b_rnbr < 1.5)),
        "standard_balrog": res_std,
        "resheared_balrog_shape": res_shp,
        "resheared_balrog_shape_and_pos": res_pos,
        "resheared_balrog_tomo_gz": res_gz,
        "paired_diffs": diffs,
        "wall_sec": float(time.perf_counter() - t0),
    }


def run_real_balrog_tiles(
    out_dir: Path,
    stage34_dir: Path,
    tiles: tuple[str, ...] = ("187.257", "261.285"),
    *,
    n_balrog_pairs: int = 5000,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Run head-to-head real-sky Standard Balrog vs Resheared-Sky Balrog across UNIONS tiles."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = _try_build_jax_engine(batch_size=batch_size, require=True)
    per_tile = {}
    for tname in tiles:
        tdash = tname.replace(".", "-")
        per_tile[tname] = _run_one_real_balrog_tile(
            tname, stage34_dir / f"stage34_{tdash}.npz", engine, n_balrog_pairs=n_balrog_pairs
        )

    def _ivw_pair(key_path: list[str], val_k: str = "m_shear", err_k: str = "m_shear_err") -> dict[str, float]:
        vs, es = [], []
        for t in per_tile.values():
            cur: Any = t
            for k in key_path:
                cur = cur[k]
            v, e = cur.get(val_k, float("nan")), cur.get(err_k, float("nan"))
            if np.isfinite(v) and np.isfinite(e) and e > 0:
                vs.append(v)
                es.append(e)
        if not vs:
            return {val_k: float("nan"), err_k: float("nan")}
        w = 1.0 / (np.asarray(es) ** 2)
        return {val_k: float(np.sum(w * vs) / np.sum(w)), err_k: float(1.0 / np.sqrt(np.sum(w)))}

    combined = {}
    for est in ("standard_balrog", "resheared_balrog_shape", "resheared_balrog_shape_and_pos", "resheared_balrog_tomo_gz"):
        combined[est] = {
            sp: {**_ivw_pair([est, sp], "m", "m_err"), **_ivw_pair([est, sp], "m_shear", "m_shear_err")}
            for sp in ("all", "close_lt_1p5", "isolated_ge_1p5")
        }
        combined[est]["fracflux_bins"] = {
            fk: {**_ivw_pair([est, "fracflux_bins", fk], "m", "m_err"), **_ivw_pair([est, "fracflux_bins", fk], "m_shear", "m_shear_err")}
            for fk in ("0.00-0.05", "0.05-0.20", "0.20-0.50", "0.50-1.01")
        }
    combined["paired_diffs"] = {
        dk: _ivw_pair(["paired_diffs", dk], "dm_shear", "dm_shear_err")
        for dk in (
            "shape_minus_std_all", "shape_minus_std_close", "shape_minus_std_iso",
            "shapepos_minus_std_all", "shapepos_minus_std_close", "shapepos_minus_std_iso",
        )
    }

    out = {
        "tiles": list(tiles),
        "per_tile": per_tile,
        "combined": combined,
        "wall_sec": float(time.perf_counter() - t0),
        "peak_vram_gb": _gpu_peak_vram_gb(),
    }
    out_json = out_dir / "real_sky_balrog_comparison.json"
    out_json.write_text(json.dumps(out, indent=2))
    print(f"[real-balrog] Done in {out['wall_sec']:.1f}s (VRAM {out['peak_vram_gb']:.2f} GB) -> {out_json}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Tractor + frostz subtract-and-reshear.")
    parser.add_argument("--mode", choices=("synthetic", "real", "real-balrog", "all"), default="synthetic")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stage34-dir", type=Path, default=Path("."))
    parser.add_argument("--n-pairs", type=int, default=800)
    parser.add_argument("--n-workers", type=int, default=4)
    parser.add_argument("--n-balrog-pairs", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--require-jax-engine", action="store_true")
    parser.add_argument("--tiles", nargs="+", default=["187.257", "261.285"])
    args = parser.parse_args()

    if args.mode in ("synthetic", "all"):
        run_synthetic_benchmark(
            args.out_dir,
            n_pairs=args.n_pairs,
            n_workers=args.n_workers,
            batch_size=args.batch_size,
            require_jax_engine=args.require_jax_engine,
        )
    if args.mode in ("real", "all"):
        run_real_tiles(
            args.out_dir,
            args.stage34_dir,
            tiles=tuple(args.tiles),
            n_balrog_pairs=args.n_balrog_pairs,
            batch_size=args.batch_size,
            require_jax_engine=True,
        )
    if args.mode == "real-balrog":
        run_real_balrog_tiles(
            args.out_dir,
            args.stage34_dir,
            tiles=tuple(args.tiles),
            n_balrog_pairs=args.n_balrog_pairs,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
