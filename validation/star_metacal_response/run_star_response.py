"""Point-source and star-galaxy blend metacalibration response validation.

Quantifies why point sources that pass a weak-lensing size cut (T/T_PSF > 0.2
or 0.3) can acquire a nonzero metacalibration shear response R = R_gamma + R_S,
and measures their true cosmic-shear response dg/dgamma and resulting
multiplicative shear bias Delta m across four controlled experiments:

1. Isolated point sources with an exact PSF (noise-only baseline).
2. Isolated point sources with PSF model mismatches (PSF area underestimation,
   inter-exposure astrometric jitter, and extended power-law aureole wings).
3. Unresolved binary stars across separation d = 0.05"-0.50" and flux ratio q.
4. Real Euclid Q1 EDF-N stars (point_like_prob > 0.5, 18 <= r < 24.5) rendered
   in their actual 0-3.5" Euclid Q1 sky environments, with paired-shear lensing
   applied strictly to background galaxies (both with and without uberseg),
   plus a matched sample of Euclid Q1 galaxies for the reference response R_gal.

Usage:
    python validation/star_metacal_response/run_star_response.py \
        --euclid-morph ~/data/public/euclid/q1/edfn_mer_morph.parquet \
        --out-json validation/results/star_metacal_response.json \
        --n-workers 2
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import galsim
import ngmix
import numpy as np
import pyarrow.parquet as pq
from scipy import ndimage
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

PIX_SCALE = 0.187  # arcsec/pixel (CFHT MegaCam r-band)
STAMP_SIZE = 51
STEP = 0.01
GAMMA_TRUE = 0.02
NOISE_SIGMA = 0.0077  # uJy/pix -> S/N ~ 10 for r=24.5 galaxies, ~12.5 for stars
ZP_UJY = 23.9  # AB mag = 23.9 - 2.5 log10(flux_uJy)


def mag_to_flux_ujy(mag: np.ndarray | float) -> np.ndarray | float:
    return 10.0 ** ((ZP_UJY - mag) / 2.5)


def make_moffat_psf(fwhm: float = 0.70, beta: float = 2.5) -> galsim.GSObject:
    return galsim.Moffat(beta=beta, fwhm=fwhm)


def make_aureole_psf(
    fwhm: float = 0.70,
    beta: float = 2.5,
    aureole_frac: float = 0.035,
    aureole_r0: float = 3.0,
) -> galsim.GSObject:
    """Core Moffat PSF plus an extended power-law-like aureole wing."""
    core = galsim.Moffat(beta=beta, fwhm=fwhm)
    # Approximate a theta^-2.3 extended wing over 1"-15" with a truncated broad Moffat.
    wing = galsim.Moffat(beta=1.15, scale_radius=aureole_r0, trunc=15.0)
    return (1.0 - aureole_frac) * core + aureole_frac * wing


def make_uberseg_weight(
    img: np.ndarray,
    noise_sigma: float,
    psf_fwhm_pix: float,
    detect_thresh: float = 1.5,
    min_peak_sep_pix: float = 4.0,
) -> tuple[np.ndarray, int]:
    """Simple matched-filter peak deblender + Voronoi uberseg weight map.

    Detects significant local peaks on a PSF-smoothed image, assigns each pixel
    to its nearest detected peak, and zeroes weights for pixels belonging to any
    neighbour peak (keeping the central peak within 3.5 pix of stamp center).
    """
    ny, nx = img.shape
    cy, cx = ny // 2, nx // 2
    sigma_pix = psf_fwhm_pix / 2.3548
    smooth = ndimage.gaussian_filter(img, sigma=sigma_pix)
    # Effective noise after Gaussian smoothing
    smooth_sigma = noise_sigma / (2.0 * np.sqrt(np.pi) * sigma_pix)
    thresh = detect_thresh * smooth_sigma

    # Local maxima in a 5x5 neighbourhood
    max_filt = ndimage.maximum_filter(smooth, size=5)
    peaks_mask = (smooth == max_filt) & (smooth > thresh)
    py, px = np.where(peaks_mask)

    base_wt = np.full_like(img, 1.0 / (noise_sigma ** 2))
    if len(py) <= 1:
        return base_wt, 0

    # Sort peaks by flux descending and prune peaks closer than min_peak_sep_pix
    pvals = smooth[py, px]
    order = np.argsort(pvals)[::-1]
    kept_y, kept_x = [], []
    for idx in order:
        y, x = int(py[idx]), int(px[idx])
        if all((y - ky) ** 2 + (x - kx) ** 2 >= min_peak_sep_pix ** 2 for ky, kx in zip(kept_y, kept_x)):
            kept_y.append(y)
            kept_x.append(x)

    if len(kept_y) <= 1:
        return base_wt, 0

    # Identify central peak (closest to stamp center within 3.5 pix)
    dists_c = np.hypot(np.array(kept_y) - cy, np.array(kept_x) - cx)
    c_idx = int(np.argmin(dists_c))
    if dists_c[c_idx] > 3.5:
        return base_wt, 0

    # Voronoi uberseg: mask pixels closer to any other kept peak than central peak
    yy, xx = np.mgrid[0:ny, 0:nx]
    d2_c = (yy - kept_y[c_idx]) ** 2 + (xx - kept_x[c_idx]) ** 2
    mask = np.ones((ny, nx), dtype=bool)
    n_masked_nb = 0
    for j in range(len(kept_y)):
        if j == c_idx:
            continue
        d2_j = (yy - kept_y[j]) ** 2 + (xx - kept_x[j]) ** 2
        closer = d2_j < d2_c
        if np.any(closer):
            mask[closer] = False
            n_masked_nb += 1

    wt = base_wt * mask
    return wt, n_masked_nb


def fit_metacal_stamp(
    img: np.ndarray,
    psf_im: np.ndarray,
    weight: np.ndarray,
    rng: np.random.RandomState,
    pix_scale: float = PIX_SCALE,
) -> dict | None:
    """Run ngmix Gaussian metacalibration on a single stamp."""
    ny, nx = img.shape
    jac = ngmix.DiagonalJacobian(row=ny / 2.0 - 0.5, col=nx / 2.0 - 0.5, scale=pix_scale)
    psf_obs = ngmix.Observation(psf_im, jacobian=jac)
    obs = ngmix.Observation(img, weight=weight, jacobian=jac, psf=psf_obs)

    prior = ngmix.joint_prior.PriorSimpleSep(
        ngmix.priors.CenPrior(0.0, 0.0, pix_scale, pix_scale, rng=rng),
        ngmix.priors.GPriorBA(0.3, rng=rng),
        ngmix.priors.FlatPrior(-10.0, 1e6, rng=rng),
        ngmix.priors.FlatPrior(-1e4, 1e9, rng=rng),
    )

    try:
        boot = ngmix.bootstrap.MaxMetacalBootstrapper(obs)
        boot.fit_metacal(
            "gauss",
            "gauss",
            {"lm_pars": {"maxfev": 2000}},
            0.25,
            prior=prior,
            metacal_pars={
                "step": STEP,
                "psf": "gauss",
                "fixnoise": True,
                "types": ["noshear", "1p", "1m", "2p", "2m"],
            },
        )
        res = boot.get_metacal_result()
    except Exception:
        return None

    out = {}
    for k in ("noshear", "1p", "1m", "2p", "2m"):
        r = res[k]
        out[k] = (
            int(r["flags"]),
            float(r["g"][0]),
            float(r["g"][1]),
            float(r["T"]),
            float(r["Tpsf"]),
            float(r["s2n_r"]),
        )
    return out


def summarize_mcal(
    records: list[dict],
    t_ratio_min: float = 0.2,
    t_ratio_max: float = 9.0,
    snr_min: float = 7.0,
    n_boot: int = 200,
    seed: int = 123,
) -> dict:
    """Compute pass fraction, R_gamma, R_S, R_tot with bootstrap errors."""
    n_tot = len(records)
    if n_tot == 0:
        return {"n_tot": 0, "n_pass": 0}

    # Unpack arrays for fast selection + bootstrap
    keys = ("noshear", "1p", "1m", "2p", "2m")
    arr = {}
    for k in keys:
        vals = np.array([r[k] for r in records], dtype=np.float64)
        arr[k] = {
            "flags": vals[:, 0].astype(int),
            "g1": vals[:, 1],
            "g2": vals[:, 2],
            "T": vals[:, 3],
            "Tpsf": vals[:, 4],
            "snr": vals[:, 5],
        }

    def sel_mask(k: str) -> np.ndarray:
        a = arr[k]
        tr = a["T"] / np.maximum(a["Tpsf"], 1e-6)
        return (
            (a["flags"] == 0)
            & (a["snr"] > snr_min)
            & (tr > t_ratio_min)
            & (tr < t_ratio_max)
            & np.isfinite(a["g1"])
            & np.isfinite(a["g2"])
        )

    m0 = sel_mask("noshear")
    m1p = sel_mask("1p")
    m1m = sel_mask("1m")
    m2p = sel_mask("2p")
    m2m = sel_mask("2m")

    # Also require 1p/1m/2p/2m flags == 0 for R_gamma on noshear-selected rows
    m0_rg = m0 & (arr["1p"]["flags"] == 0) & (arr["1m"]["flags"] == 0) & (arr["2p"]["flags"] == 0) & (arr["2m"]["flags"] == 0)

    n_pass = int(m0.sum())
    if n_pass < 5:
        return {
            "n_tot": n_tot,
            "n_pass": n_pass,
            "pass_frac": float(n_pass / n_tot),
            "R_gamma": float("nan"),
            "R_gamma_err": float("nan"),
            "R_S": float("nan"),
            "R_S_err": float("nan"),
            "R_tot": float("nan"),
            "R_tot_err": float("nan"),
        }

    def compute_stats(idx: np.ndarray) -> tuple[float, float, float]:
        s0 = m0_rg[idx]
        if s0.sum() < 2:
            return np.nan, np.nan, np.nan
        r11 = np.mean(arr["1p"]["g1"][idx][s0] - arr["1m"]["g1"][idx][s0]) / (2.0 * STEP)
        r22 = np.mean(arr["2p"]["g2"][idx][s0] - arr["2m"]["g2"][idx][s0]) / (2.0 * STEP)
        rg = 0.5 * (r11 + r22)

        # Selection response uses noshear g on objects selected in 1p vs 1m (and 2p vs 2m)
        s1p = m1p[idx] & (arr["noshear"]["flags"][idx] == 0)
        s1m = m1m[idx] & (arr["noshear"]["flags"][idx] == 0)
        s2p = m2p[idx] & (arr["noshear"]["flags"][idx] == 0)
        s2m = m2m[idx] & (arr["noshear"]["flags"][idx] == 0)
        if s1p.sum() < 2 or s1m.sum() < 2 or s2p.sum() < 2 or s2m.sum() < 2:
            rs = np.nan
        else:
            rs11 = (np.mean(arr["noshear"]["g1"][idx][s1p]) - np.mean(arr["noshear"]["g1"][idx][s1m])) / (2.0 * STEP)
            rs22 = (np.mean(arr["noshear"]["g2"][idx][s2p]) - np.mean(arr["noshear"]["g2"][idx][s2m])) / (2.0 * STEP)
            rs = 0.5 * (rs11 + rs22)
        return rg, rs, rg + rs

    all_idx = np.arange(n_tot)
    rg, rs, rtot = compute_stats(all_idx)

    rng = np.random.RandomState(seed)
    b_rg, b_rs, b_rt = [], [], []
    for _ in range(n_boot):
        bidx = rng.randint(0, n_tot, size=n_tot)
        g_, s_, t_ = compute_stats(bidx)
        if np.isfinite(t_):
            b_rg.append(g_)
            b_rs.append(s_)
            b_rt.append(t_)

    return {
        "n_tot": n_tot,
        "n_pass": n_pass,
        "pass_frac": float(n_pass / n_tot),
        "mean_snr": float(np.mean(arr["noshear"]["snr"][m0])),
        "mean_t_ratio": float(np.mean(arr["noshear"]["T"][m0] / arr["noshear"]["Tpsf"][m0])),
        "R_gamma": float(rg),
        "R_gamma_err": float(np.std(b_rg, ddof=1)) if len(b_rg) > 5 else float("nan"),
        "R_S": float(rs),
        "R_S_err": float(np.std(b_rs, ddof=1)) if len(b_rs) > 5 else float("nan"),
        "R_tot": float(rtot),
        "R_tot_err": float(np.std(b_rt, ddof=1)) if len(b_rt) > 5 else float("nan"),
    }


# ---------------------------------------------------------------------------
# Worker functions for Experiments 1, 2, 3
# ---------------------------------------------------------------------------

def _worker_exp12(task: tuple) -> list[dict]:
    """Worker for isolated star experiments (Exp 1 exact PSF & Exp 2 mismatch)."""
    seed, mags, true_psf_spec, model_fwhm, jitter_arcsec = task
    rng = np.random.RandomState(seed)

    model_psf = make_moffat_psf(fwhm=model_fwhm, beta=2.5)
    psf_im = model_psf.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array

    kind = true_psf_spec["kind"]
    if kind == "moffat":
        true_psf = make_moffat_psf(fwhm=true_psf_spec["fwhm"], beta=2.5)
    elif kind == "aureole":
        true_psf = make_aureole_psf(
            fwhm=true_psf_spec["fwhm"],
            beta=2.5,
            aureole_frac=true_psf_spec["aureole_frac"],
        )
    else:
        raise ValueError(f"Unknown psf kind: {kind}")

    if jitter_arcsec > 0.0:
        true_psf = galsim.Convolve(true_psf, galsim.Gaussian(sigma=jitter_arcsec))

    # Pre-draw noiseless unit-flux star image at subpixel-random offset per star
    wt = np.full((STAMP_SIZE, STAMP_SIZE), 1.0 / (NOISE_SIGMA ** 2))
    out = []
    for mag in mags:
        flux = float(mag_to_flux_ujy(mag))
        dx = rng.uniform(-0.5, 0.5) * PIX_SCALE
        dy = rng.uniform(-0.5, 0.5) * PIX_SCALE
        obj = true_psf.withFlux(flux).shift(dx, dy)
        im = obj.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array
        im = im + rng.normal(0.0, NOISE_SIGMA, size=im.shape)
        res = fit_metacal_stamp(im, psf_im, wt, rng)
        if res is not None:
            out.append(res)
    return out


def _worker_exp3_binary(task: tuple) -> list[dict]:
    """Worker for unresolved binary star experiment."""
    seed, mags, sep_arcsec, flux_ratio, fwhm = task
    rng = np.random.RandomState(seed)

    psf = make_moffat_psf(fwhm=fwhm, beta=2.5)
    psf_im = psf.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array
    wt = np.full((STAMP_SIZE, STAMP_SIZE), 1.0 / (NOISE_SIGMA ** 2))

    f1_frac = 1.0 / (1.0 + flux_ratio)
    f2_frac = flux_ratio / (1.0 + flux_ratio)
    out = []
    for mag in mags:
        flux = float(mag_to_flux_ujy(mag))
        phi = rng.uniform(0.0, 2.0 * np.pi)
        # Center of light at origin (plus random sub-pixel dither)
        dx0 = rng.uniform(-0.5, 0.5) * PIX_SCALE
        dy0 = rng.uniform(-0.5, 0.5) * PIX_SCALE
        # Star 1 at -f2_frac * sep, Star 2 at +f1_frac * sep
        s1 = psf.withFlux(flux * f1_frac).shift(
            dx0 - f2_frac * sep_arcsec * np.cos(phi),
            dy0 - f2_frac * sep_arcsec * np.sin(phi),
        )
        s2 = psf.withFlux(flux * f2_frac).shift(
            dx0 + f1_frac * sep_arcsec * np.cos(phi),
            dy0 + f1_frac * sep_arcsec * np.sin(phi),
        )
        im = (s1 + s2).drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array
        im = im + rng.normal(0.0, NOISE_SIGMA, size=im.shape)
        res = fit_metacal_stamp(im, psf_im, wt, rng)
        if res is not None:
            out.append(res)
    return out


# ---------------------------------------------------------------------------
# Worker for Experiment 4: Real Euclid Q1 EDF-N stars + environments
# ---------------------------------------------------------------------------

def _make_galaxy_profile(row: dict) -> galsim.GSObject:
    """Build a GalSim Sérsic profile from Euclid Q1 MER morphology."""
    flux = max(float(row["flux_r"]), 1e-4)
    re = float(np.clip(row["re"], 0.04, 3.0))
    n = float(np.clip(row["n"], 0.5, 4.0))
    q = float(np.clip(row["q"], 0.15, 1.0))
    pa = float(row["pa"])  # degrees
    gal = galsim.Sersic(n=n, half_light_radius=re, flux=flux)
    e = (1.0 - q) / (1.0 + q)
    if e > 1e-4:
        gal = gal.shear(g=e, beta=pa * galsim.degrees)
    return gal


def _worker_exp4_euclid_stars(task: tuple) -> list[dict]:
    """Render real Euclid Q1 stars with their actual 0-3.5" neighbours.

    For each star, renders paired cosmic-shear scenes (+gamma1, -gamma1) where
    ONLY background galaxies are sheared (never foreground stars). Evaluates
    both:
      - phys_shear: background galaxies get shape + relative-position shear
      - shape_only: background galaxies get shape shear at fixed positions
      - no_uberseg vs uberseg
      - isolated_null: same star + same noise seed with neighbours removed
    """
    seed, star_scenes, fwhm, run_uberseg, shear_positions = task
    rng = np.random.RandomState(seed)
    psf = make_moffat_psf(fwhm=fwhm, beta=2.5)
    psf_im = psf.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array
    psf_fwhm_pix = fwhm / PIX_SCALE
    base_wt = np.full((STAMP_SIZE, STAMP_SIZE), 1.0 / (NOISE_SIGMA ** 2))

    results = []
    for scene in star_scenes:
        flux_s = float(scene["flux_r"])
        nbs = scene["neighbours"]
        # Sub-pixel dither
        dx0 = rng.uniform(-0.5, 0.5) * PIX_SCALE
        dy0 = rng.uniform(-0.5, 0.5) * PIX_SCALE
        noise = rng.normal(0.0, NOISE_SIGMA, size=(STAMP_SIZE, STAMP_SIZE))

        star_obj = psf.withFlux(flux_s).shift(dx0, dy0)
        star_im = star_obj.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array

        # Build neighbour images for +gamma1 and -gamma1 (only galaxies sheared!)
        nb_im_p = np.zeros_like(star_im)
        nb_im_m = np.zeros_like(star_im)
        has_gal_nb = False
        min_gal_dist = 99.0
        min_any_dist = 99.0

        for nb in nbs:
            dx = float(nb["dx"])
            dy = float(nb["dy"])
            dist = float(np.hypot(dx, dy))
            if dist < min_any_dist:
                min_any_dist = dist
            if nb["is_star"]:
                obj = psf.withFlux(float(nb["flux_r"])).shift(dx0 + dx, dy0 + dy)
                im_nb = obj.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array
                nb_im_p += im_nb
                nb_im_m += im_nb
            else:
                has_gal_nb = True
                if dist < min_gal_dist:
                    min_gal_dist = dist
                gal0 = _make_galaxy_profile(nb)
                for sign, target in ((+1.0, nb_im_p), (-1.0, nb_im_m)):
                    g1 = sign * GAMMA_TRUE
                    g_sheared = gal0.shear(g1=g1, g2=0.0)
                    if shear_positions:
                        sdx = dx * (1.0 + g1)
                        sdy = dy * (1.0 - g1)
                    else:
                        sdx, sdy = dx, dy
                    conv = galsim.Convolve(g_sheared, psf).shift(dx0 + sdx, dy0 + sdy)
                    target += conv.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array

        im_p = star_im + nb_im_p + noise
        im_m = star_im + nb_im_m + noise

        if run_uberseg:
            wt_p, n_mask_p = make_uberseg_weight(im_p, NOISE_SIGMA, psf_fwhm_pix)
            wt_m, n_mask_m = make_uberseg_weight(im_m, NOISE_SIGMA, psf_fwhm_pix)
        else:
            wt_p, wt_m = base_wt, base_wt
            n_mask_p, n_mask_m = 0, 0

        # Use identical metacal fixnoise seed for +g and -g to cancel noise!
        mcal_seed = int(rng.randint(1, 2**31 - 1))
        res_p = fit_metacal_stamp(im_p, psf_im, wt_p, np.random.RandomState(mcal_seed))
        res_m = fit_metacal_stamp(im_m, psf_im, wt_m, np.random.RandomState(mcal_seed))

        if res_p is None or res_m is None:
            continue

        results.append({
            "mag_r": float(scene["mag_r"]),
            "has_gal_nb": has_gal_nb,
            "min_gal_dist": min_gal_dist,
            "min_any_dist": min_any_dist,
            "n_mask": int(n_mask_p),
            "p": res_p,
            "m": res_m,
        })
    return results


def _worker_exp4_euclid_galaxies(task: tuple) -> list[dict]:
    """Reference Euclid Q1 galaxies (point_like_prob <= 0.5) for R_gal & f_star."""
    seed, gal_scenes, fwhm = task
    rng = np.random.RandomState(seed)
    psf = make_moffat_psf(fwhm=fwhm, beta=2.5)
    psf_im = psf.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array
    base_wt = np.full((STAMP_SIZE, STAMP_SIZE), 1.0 / (NOISE_SIGMA ** 2))

    out = []
    for g in gal_scenes:
        dx0 = rng.uniform(-0.5, 0.5) * PIX_SCALE
        dy0 = rng.uniform(-0.5, 0.5) * PIX_SCALE
        gal = _make_galaxy_profile(g)
        conv = galsim.Convolve(gal, psf).shift(dx0, dy0)
        im = conv.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array
        im = im + rng.normal(0.0, NOISE_SIGMA, size=im.shape)
        res = fit_metacal_stamp(im, psf_im, base_wt, rng)
        if res is not None:
            out.append(res)
    return out


def summarize_paired_euclid_stars(
    rows: list[dict],
    t_ratio_min: float = 0.2,
    t_ratio_max: float = 9.0,
    snr_min: float = 7.0,
    n_boot: int = 200,
) -> dict:
    """Compute R_gamma, R_S, R_tot AND true cosmic-shear response dg/dgamma."""
    if not rows:
        return {"n_tot": 0, "n_pass": 0}

    # Combine +g and -g noshear measurements for R_mcal, and difference for dg/dgamma
    recs_p = [r["p"] for r in rows]
    recs_m = [r["m"] for r in rows]
    mcal_p = summarize_mcal(recs_p, t_ratio_min, t_ratio_max, snr_min, n_boot=n_boot, seed=11)
    mcal_m = summarize_mcal(recs_m, t_ratio_min, t_ratio_max, snr_min, n_boot=n_boot, seed=12)

    # Extract noshear arrays for paired dg/dgamma and blend breakdown
    def extract(recs: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        vals = np.array([r["noshear"] for r in recs], dtype=np.float64)
        fl = vals[:, 0].astype(int)
        g1 = vals[:, 1]
        tr = vals[:, 3] / np.maximum(vals[:, 4], 1e-6)
        snr = vals[:, 5]
        sel = (fl == 0) & (snr > snr_min) & (tr > t_ratio_min) & (tr < t_ratio_max) & np.isfinite(g1)
        return sel, g1, tr

    sel_p, g1_p, tr_p = extract(recs_p)
    sel_m, g1_m, tr_m = extract(recs_m)

    min_gal_d = np.array([r["min_gal_dist"] for r in rows])
    min_any_d = np.array([r["min_any_dist"] for r in rows])

    n_pass_p = int(sel_p.sum())
    n_pass_m = int(sel_m.sum())
    if n_pass_p < 5 or n_pass_m < 5:
        return {"n_tot": len(rows), "n_pass": n_pass_p}

    # Total true shear response (including selection on +g vs -g!)
    dg_tot = (np.mean(g1_p[sel_p]) - np.mean(g1_m[sel_m])) / (2.0 * GAMMA_TRUE)
    # Fixed-selection (shared) true shear response
    both = sel_p & sel_m
    dg_shared = np.mean(g1_p[both] - g1_m[both]) / (2.0 * GAMMA_TRUE) if both.sum() >= 5 else np.nan

    # Bootstrap errors for dg_tot and dg_shared
    rng = np.random.RandomState(99)
    n = len(rows)
    b_tot, b_sh = [], []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        sp, sm = sel_p[idx], sel_m[idx]
        if sp.sum() >= 2 and sm.sum() >= 2:
            b_tot.append((np.mean(g1_p[idx][sp]) - np.mean(g1_m[idx][sm])) / (2.0 * GAMMA_TRUE))
        sb = both[idx]
        if sb.sum() >= 2:
            b_sh.append(np.mean(g1_p[idx][sb] - g1_m[idx][sb]) / (2.0 * GAMMA_TRUE))

    # Blend breakdown among passing stars (in +g)
    frac_gal_1p0 = float(np.mean(min_gal_d[sel_p] < 1.0))
    frac_gal_1p5 = float(np.mean(min_gal_d[sel_p] < 1.5))
    frac_gal_2p0 = float(np.mean(min_gal_d[sel_p] < 2.0))
    frac_any_2p0 = float(np.mean(min_any_d[sel_p] < 2.0))
    frac_iso_gt2 = float(np.mean(min_any_d[sel_p] >= 2.0))

    # Split R_mcal and dg/dgamma into blended (<2" gal) vs isolated (>=2" any)
    sub = {}
    for label, mask_sub in (
        ("gal_lt_2", min_gal_d < 2.0),
        ("gal_lt_1p5", min_gal_d < 1.5),
        ("isolated_ge_2", min_any_d >= 2.0),
    ):
        sub_rows = [r for r, ok in zip(rows, mask_sub) if ok]
        if len(sub_rows) >= 10:
            sp_s = summarize_mcal([r["p"] for r in sub_rows], t_ratio_min, t_ratio_max, snr_min, n_boot=100, seed=7)
            s_p, gp_s, _ = extract([r["p"] for r in sub_rows])
            s_m, gm_s, _ = extract([r["m"] for r in sub_rows])
            dg_s = (
                float((np.mean(gp_s[s_p]) - np.mean(gm_s[s_m])) / (2.0 * GAMMA_TRUE))
                if (s_p.sum() >= 5 and s_m.sum() >= 5)
                else float("nan")
            )
            sub[label] = {
                "n_tot": len(sub_rows),
                "n_pass": sp_s["n_pass"],
                "pass_frac": sp_s.get("pass_frac", 0.0),
                "R_gamma": sp_s.get("R_gamma", float("nan")),
                "R_S": sp_s.get("R_S", float("nan")),
                "R_tot": sp_s.get("R_tot", float("nan")),
                "R_tot_err": sp_s.get("R_tot_err", float("nan")),
                "dg_dgamma": dg_s,
            }

    r_tot = 0.5 * (mcal_p["R_tot"] + mcal_m["R_tot"])
    r_tot_err = 0.5 * np.hypot(mcal_p["R_tot_err"], mcal_m["R_tot_err"])
    r_gam = 0.5 * (mcal_p["R_gamma"] + mcal_m["R_gamma"])
    r_sel = 0.5 * (mcal_p["R_S"] + mcal_m["R_S"])

    return {
        "n_tot": n,
        "n_pass": n_pass_p,
        "pass_frac": float(n_pass_p / n),
        "R_gamma": float(r_gam),
        "R_S": float(r_sel),
        "R_tot": float(r_tot),
        "R_tot_err": float(r_tot_err),
        "dg_dgamma": float(dg_tot),
        "dg_dgamma_err": float(np.std(b_tot, ddof=1)) if len(b_tot) > 5 else float("nan"),
        "dg_dgamma_shared": float(dg_shared),
        "dg_dgamma_shared_err": float(np.std(b_sh, ddof=1)) if len(b_sh) > 5 else float("nan"),
        "frac_gal_lt_1p0": frac_gal_1p0,
        "frac_gal_lt_1p5": frac_gal_1p5,
        "frac_gal_lt_2p0": frac_gal_2p0,
        "frac_any_lt_2p0": frac_any_2p0,
        "frac_iso_ge_2p0": frac_iso_gt2,
        "subgroups": sub,
    }


def load_euclid_scenes(morph_path: Path, max_nb_arcsec: float = 3.5) -> tuple[list[dict], list[dict], np.ndarray]:
    """Load real Euclid Q1 EDF-N stars (with 0-3.5" neighbours) and reference galaxies."""
    df = pq.read_table(morph_path).to_pandas()
    fr = df["flux_r_ext_megacam_templfit"].to_numpy(dtype=np.float64)
    mag_r = np.where(fr > 0, ZP_UJY - 2.5 * np.log10(np.maximum(fr, 1e-12)), 99.0)
    plp = df["point_like_prob"].to_numpy(dtype=np.float64)
    is_star = np.isfinite(plp) & (plp > 0.5)

    ra = df["ra"].to_numpy(dtype=np.float64)
    dec = df["dec"].to_numpy(dtype=np.float64)
    cosd = np.cos(np.deg2rad(np.median(dec)))
    xy = np.column_stack([ra * cosd * 3600.0, dec * 3600.0])
    tree = cKDTree(xy)

    sersic_re = df["sersic_re"].to_numpy(dtype=np.float64)
    sersic_n = df["sersic_n"].to_numpy(dtype=np.float64)
    sersic_q = df["sersic_q"].to_numpy(dtype=np.float64)
    sersic_pa = df["sersic_angle"].to_numpy(dtype=np.float64)

    # Replace NaN morphology with median galaxy defaults
    med_re = float(np.nanmedian(sersic_re[~is_star]))
    med_n = float(np.nanmedian(sersic_n[~is_star]))
    med_q = float(np.nanmedian(sersic_q[~is_star]))
    sersic_re = np.where(np.isfinite(sersic_re) & (sersic_re > 0), sersic_re, med_re)
    sersic_n = np.where(np.isfinite(sersic_n) & (sersic_n > 0), sersic_n, med_n)
    sersic_q = np.where(np.isfinite(sersic_q) & (sersic_q > 0), sersic_q, med_q)
    sersic_pa = np.where(np.isfinite(sersic_pa), sersic_pa, 0.0)

    star_idx = np.where(is_star & (mag_r >= 18.0) & (mag_r < 24.5))[0]
    star_scenes = []
    for i in star_idx:
        nbs_idx = tree.query_ball_point(xy[i], r=max_nb_arcsec)
        nbs = []
        for j in nbs_idx:
            if j == i or fr[j] <= 0 or mag_r[j] > 27.0:
                continue
            nbs.append({
                "dx": float(xy[j, 0] - xy[i, 0]),
                "dy": float(xy[j, 1] - xy[i, 1]),
                "flux_r": float(fr[j]),
                "mag_r": float(mag_r[j]),
                "is_star": bool(is_star[j]),
                "re": float(sersic_re[j]),
                "n": float(sersic_n[j]),
                "q": float(sersic_q[j]),
                "pa": float(sersic_pa[j]),
            })
        star_scenes.append({
            "flux_r": float(fr[i]),
            "mag_r": float(mag_r[i]),
            "neighbours": nbs,
        })

    # Reference galaxy sample (18 <= r < 24.5, random 3000)
    gal_idx = np.where((~is_star) & np.isfinite(plp) & (mag_r >= 18.0) & (mag_r < 24.5))[0]
    rng = np.random.RandomState(2026)
    gal_sel = rng.choice(gal_idx, size=min(3000, len(gal_idx)), replace=False)
    gal_scenes = [
        {
            "flux_r": float(fr[j]),
            "mag_r": float(mag_r[j]),
            "re": float(sersic_re[j]),
            "n": float(sersic_n[j]),
            "q": float(sersic_q[j]),
            "pa": float(sersic_pa[j]),
        }
        for j in gal_sel
    ]
    return star_scenes, gal_scenes, mag_r[star_idx]


def run_chunks(pool: Pool, worker_fn, tasks: list) -> list:
    out = []
    for part in pool.map(worker_fn, tasks):
        out.extend(part)
    return out


def run_noiseless_diagnostics() -> dict:
    """Exact high-S/N (noiseless) R_gamma and T/T_PSF for Exp 1, 2, 3."""
    model_psf = make_moffat_psf(fwhm=0.70, beta=2.5)
    psf_im = model_psf.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array
    tiny_sigma = 1e-2
    wt = np.full((STAMP_SIZE, STAMP_SIZE), 1.0 / (tiny_sigma ** 2))
    rng = np.random.RandomState(101)

    def measure_obj(obj: galsim.GSObject) -> dict:
        im = obj.withFlux(100.0).drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIX_SCALE).array
        ny, nx = im.shape
        jac = ngmix.DiagonalJacobian(row=ny / 2.0 - 0.5, col=nx / 2.0 - 0.5, scale=PIX_SCALE)
        obs = ngmix.Observation(im, weight=wt, jacobian=jac, psf=ngmix.Observation(psf_im, jacobian=jac))
        prior = ngmix.joint_prior.PriorSimpleSep(
            ngmix.priors.CenPrior(0.0, 0.0, PIX_SCALE, PIX_SCALE, rng=rng),
            ngmix.priors.GPriorBA(0.3, rng=rng),
            ngmix.priors.FlatPrior(-10.0, 1e6, rng=rng),
            ngmix.priors.FlatPrior(-1e4, 1e9, rng=rng),
        )
        try:
            boot = ngmix.bootstrap.MaxMetacalBootstrapper(obs)
            boot.fit_metacal(
                "gauss",
                "gauss",
                {"lm_pars": {"maxfev": 4000}},
                0.25,
                prior=prior,
                metacal_pars={"step": STEP, "psf": "gauss", "fixnoise": False, "types": ["noshear", "1p", "1m", "2p", "2m"]},
            )
            res = boot.get_metacal_result()
            r11 = (res["1p"]["g"][0] - res["1m"]["g"][0]) / (2.0 * STEP)
            r22 = (res["2p"]["g"][1] - res["2m"]["g"][1]) / (2.0 * STEP)
            return {
                "T_ratio": float(res["noshear"]["T"] / res["noshear"]["Tpsf"]),
                "R_gamma": float(0.5 * (r11 + r22)),
                "g_abs": float(np.hypot(res["noshear"]["g"][0], res["noshear"]["g"][1])),
            }
        except Exception:
            return {"T_ratio": float("nan"), "R_gamma": float("nan"), "g_abs": float("nan")}

    out = {"psf_mismatch": {}, "binaries": {}}
    for label, obj in (
        ("exact", make_moffat_psf(0.70)),
        ("dT_plus_0p5pct", make_moffat_psf(0.70 * np.sqrt(1.005))),
        ("dT_plus_1p0pct", make_moffat_psf(0.70 * np.sqrt(1.010))),
        ("dT_plus_2p0pct", make_moffat_psf(0.70 * np.sqrt(1.020))),
        ("dT_plus_5p0pct", make_moffat_psf(0.70 * np.sqrt(1.050))),
        ("dT_plus_10pct", make_moffat_psf(0.70 * np.sqrt(1.100))),
        ("jitter_9mas", galsim.Convolve(make_moffat_psf(0.70), galsim.Gaussian(sigma=0.009))),
        ("aureole_3p5pct", make_aureole_psf(0.70, 2.5, 0.035)),
    ):
        out["psf_mismatch"][label] = measure_obj(obj)

    for sep in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
        for q in (1.0, 0.3):
            f1 = 1.0 / (1.0 + q)
            f2 = q / (1.0 + q)
            # Average over 4 orientation angles (0, 22.5, 45, 67.5 deg)
            trs, rgs, gs = [], [], []
            for ang in (0.0, 22.5, 45.0, 67.5):
                rad = np.deg2rad(ang)
                bobj = (
                    model_psf.withFlux(f1).shift(-f2 * sep * np.cos(rad), -f2 * sep * np.sin(rad))
                    + model_psf.withFlux(f2).shift(f1 * sep * np.cos(rad), f1 * sep * np.sin(rad))
                )
                m = measure_obj(bobj)
                trs.append(m["T_ratio"])
                rgs.append(m["R_gamma"])
                gs.append(m["g_abs"])
            out["binaries"][f"d{sep:.2f}_q{q:.1f}"] = {
                "sep_arcsec": sep,
                "flux_ratio": q,
                "T_ratio": float(np.mean(trs)),
                "R_gamma": float(np.mean(rgs)),
                "g_abs": float(np.mean(gs)),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--euclid-morph",
        type=Path,
        default=Path.home() / "data/public/euclid/q1/edfn_mer_morph.parquet",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("validation/results/star_metacal_response.json"),
    )
    parser.add_argument("--n-workers", type=int, default=2)
    args = parser.parse_args()

    t0 = time.time()
    star_scenes, gal_scenes, star_mags_euclid = load_euclid_scenes(args.euclid_morph)
    print(f"Loaded {len(star_scenes)} Euclid Q1 stars (18<=r<24.5) and {len(gal_scenes)} reference galaxies.")

    results = {
        "config": {
            "pix_scale": PIX_SCALE,
            "stamp_size": STAMP_SIZE,
            "noise_sigma_ujy": NOISE_SIGMA,
            "metacal_step": STEP,
            "gamma_true": GAMMA_TRUE,
            "n_euclid_stars": len(star_scenes),
            "n_euclid_galaxies_ref": len(gal_scenes),
        }
    }

    print("Running noiseless exact diagnostics (PSF mismatch & binaries)...")
    results["noiseless_diagnostics"] = run_noiseless_diagnostics()
    for k, v in results["noiseless_diagnostics"]["psf_mismatch"].items():
        print(f"  Noiseless PSF [{k}]: T/Tpsf={v['T_ratio']:+.4f}, R_g={v['R_gamma']:+.4f}")
    for k, v in results["noiseless_diagnostics"]["binaries"].items():
        print(f"  Noiseless Binary [{k}]: T/Tpsf={v['T_ratio']:+.4f}, |g|={v['g_abs']:.3f}, R_g={v['R_gamma']:+.4f}")

    rng = np.random.RandomState(777)
    mags_iso = rng.choice(star_mags_euclid, size=4000, replace=True)
    mags_faint = rng.uniform(22.5, 24.8, size=3000)

    n_chunks = max(4, args.n_workers * 4)

    with Pool(processes=args.n_workers) as pool:
        # ------------------------------------------------------------------
        # Exp 1: Isolated stars with exact PSF (Euclid mag dist + faint stress test)
        # ------------------------------------------------------------------
        print("Running Exp 1: isolated stars with exact PSF...")
        exp1 = {}
        for label, mag_arr in (("euclid_mag_dist", mags_iso), ("faint_22p5_24p8", mags_faint)):
            chunks = np.array_split(mag_arr, n_chunks)
            tasks = [(100 + i, c, {"kind": "moffat", "fwhm": 0.70}, 0.70, 0.0) for i, c in enumerate(chunks)]
            recs = run_chunks(pool, _worker_exp12, tasks)
            exp1[label] = {
                "cut_0p2": summarize_mcal(recs, t_ratio_min=0.2, snr_min=7.0),
                "cut_0p3": summarize_mcal(recs, t_ratio_min=0.3, snr_min=7.0),
            }
            c02 = exp1[label]["cut_0p2"]
            print(f"  Exp 1 [{label}] cut>0.2: pass={c02['n_pass']}/{len(recs)} ({100*c02['pass_frac']:.2f}%), "
                  f"R_g={c02['R_gamma']:.3f}, R_S={c02['R_S']:.3f}, R_tot={c02['R_tot']:.3f} +- {c02['R_tot_err']:.3f}")
        results["exp1_isolated_exact_psf"] = exp1

        # ------------------------------------------------------------------
        # Exp 2: PSF-model mismatch on faint isolated stars (r=22.5-24.8)
        # ------------------------------------------------------------------
        print("Running Exp 2: PSF-model mismatch on faint isolated stars...")
        exp2 = {}
        mismatch_cases = [
            ("dT_plus_1p0pct", {"kind": "moffat", "fwhm": 0.70 * np.sqrt(1.010)}, 0.70, 0.0),
            ("dT_plus_2p0pct", {"kind": "moffat", "fwhm": 0.70 * np.sqrt(1.020)}, 0.70, 0.0),
            ("dT_plus_5p0pct", {"kind": "moffat", "fwhm": 0.70 * np.sqrt(1.050)}, 0.70, 0.0),
            ("jitter_9mas", {"kind": "moffat", "fwhm": 0.70}, 0.70, 0.009),
            ("aureole_3p5pct", {"kind": "aureole", "fwhm": 0.70, "aureole_frac": 0.035}, 0.70, 0.0),
        ]
        for ci, (label, spec, mfwhm, jit) in enumerate(mismatch_cases):
            chunks = np.array_split(mags_faint, n_chunks)
            tasks = [(200 + 20 * ci + i, c, spec, mfwhm, jit) for i, c in enumerate(chunks)]
            recs = run_chunks(pool, _worker_exp12, tasks)
            exp2[label] = {
                "cut_0p2": summarize_mcal(recs, t_ratio_min=0.2, snr_min=7.0),
                "cut_0p3": summarize_mcal(recs, t_ratio_min=0.3, snr_min=7.0),
            }
            c02 = exp2[label]["cut_0p2"]
            print(f"  Exp 2 [{label}] cut>0.2: pass={c02['n_pass']}/{len(recs)} ({100*c02['pass_frac']:.2f}%), "
                  f"R_g={c02['R_gamma']:.3f}, R_S={c02['R_S']:.3f}, R_tot={c02['R_tot']:.3f} +- {c02['R_tot_err']:.3f}")
        results["exp2_psf_mismatch"] = exp2

        # ------------------------------------------------------------------
        # Exp 3: Unresolved binary stars (d = 0.10" to 0.40")
        # ------------------------------------------------------------------
        print("Running Exp 3: unresolved binary stars...")
        exp3 = {}
        binary_cases = [
            ("d0p15_q1p0", 0.15, 1.0),
            ("d0p20_q1p0", 0.20, 1.0),
            ("d0p30_q1p0", 0.30, 1.0),
            ("d0p40_q1p0", 0.40, 1.0),
            ("d0p30_q0p3", 0.30, 0.3),
            ("d0p40_q0p3", 0.40, 0.3),
        ]
        for ci, (label, sep, q) in enumerate(binary_cases):
            chunks = np.array_split(mags_iso[:1000], n_chunks)
            tasks = [(400 + 20 * ci + i, c, sep, q, 0.70) for i, c in enumerate(chunks)]
            recs = run_chunks(pool, _worker_exp3_binary, tasks)
            exp3[label] = {
                "sep_arcsec": sep,
                "flux_ratio": q,
                "cut_0p2": summarize_mcal(recs, t_ratio_min=0.2, snr_min=7.0),
                "cut_0p3": summarize_mcal(recs, t_ratio_min=0.3, snr_min=7.0),
            }
            c02 = exp3[label]["cut_0p2"]
            print(f"  Exp 3 [{label}] cut>0.2: pass={c02['n_pass']}/{len(recs)} ({100*c02['pass_frac']:.1f}%), "
                  f"R_g={c02['R_gamma']:.3f}, R_S={c02['R_S']:.3f}, R_tot={c02['R_tot']:.3f} +- {c02['R_tot_err']:.3f}")
        results["exp3_unresolved_binaries"] = exp3

        # ------------------------------------------------------------------
        # Exp 4: Real Euclid Q1 EDF-N stars in their actual 0-3.5" environments
        # ------------------------------------------------------------------
        print("Running Exp 4: real Euclid Q1 EDF-N stars + environments...")
        exp4 = {}
        star_chunks = [star_scenes[i::n_chunks] for i in range(n_chunks)]

        for label, fwhm, use_ub, sh_pos in (
            ("fwhm0p70_uberseg_phys", 0.70, True, True),
            ("fwhm0p70_uberseg_shapeonly", 0.70, True, False),
            ("fwhm0p70_nouberseg_phys", 0.70, False, True),
            ("fwhm0p55_uberseg_phys", 0.55, True, True),
            ("fwhm0p90_uberseg_phys", 0.90, True, True),
        ):
            tasks = [(600 + i, c, fwhm, use_ub, sh_pos) for i, c in enumerate(star_chunks)]
            rows = run_chunks(pool, _worker_exp4_euclid_stars, tasks)
            exp4[label] = {
                "cut_0p2": summarize_paired_euclid_stars(rows, t_ratio_min=0.2, snr_min=7.0),
                "cut_0p3": summarize_paired_euclid_stars(rows, t_ratio_min=0.3, snr_min=7.0),
            }
            c02 = exp4[label]["cut_0p2"]
            c03 = exp4[label]["cut_0p3"]
            print(f"  Exp 4 [{label}]")
            print(f"    cut>0.2: pass={c02['n_pass']}/{c02['n_tot']} ({100*c02['pass_frac']:.2f}%), "
                  f"gal<2\"={100*c02.get('frac_gal_lt_2p0',0):.1f}%, "
                  f"R_tot={c02.get('R_tot',np.nan):.3f}+-{c02.get('R_tot_err',np.nan):.3f} "
                  f"(Rg={c02.get('R_gamma',np.nan):.3f}, RS={c02.get('R_S',np.nan):.3f}), "
                  f"dg/dgamma={c02.get('dg_dgamma',np.nan):.3f}+-{c02.get('dg_dgamma_err',np.nan):.3f}")
            print(f"    cut>0.3: pass={c03['n_pass']}/{c03['n_tot']} ({100*c03['pass_frac']:.2f}%), "
                  f"gal<2\"={100*c03.get('frac_gal_lt_2p0',0):.1f}%, "
                  f"R_tot={c03.get('R_tot',np.nan):.3f}+-{c03.get('R_tot_err',np.nan):.3f}, "
                  f"dg/dgamma={c03.get('dg_dgamma',np.nan):.3f}+-{c03.get('dg_dgamma_err',np.nan):.3f}")
        results["exp4_euclid_star_environments"] = exp4

        # Reference Euclid Q1 galaxies at 0.70"
        print("Running reference Euclid Q1 galaxies (0.70\" seeing)...")
        gal_chunks = [gal_scenes[i::n_chunks] for i in range(n_chunks)]
        gal_tasks = [(900 + i, c, 0.70) for i, c in enumerate(gal_chunks)]
        gal_recs = run_chunks(pool, _worker_exp4_euclid_galaxies, gal_tasks)
        results["exp4_euclid_galaxies_ref"] = {
            "cut_0p2": summarize_mcal(gal_recs, t_ratio_min=0.2, snr_min=7.0),
            "cut_0p3": summarize_mcal(gal_recs, t_ratio_min=0.3, snr_min=7.0),
        }
        g02 = results["exp4_euclid_galaxies_ref"]["cut_0p2"]
        print(f"  Ref galaxies cut>0.2: pass={g02['n_pass']}/{g02['n_tot']}, "
              f"R_tot={g02['R_tot']:.3f} +- {g02['R_tot_err']:.3f} (Rg={g02['R_gamma']:.3f}, RS={g02['R_S']:.3f})")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {args.out_json} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
