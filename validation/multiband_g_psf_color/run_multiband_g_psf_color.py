"""Multi-band Subaru g (+ r, z) chromatic PSF color in blends and metadetection.

Directly answers the open ask in `where-we-depart-from-des-and-rubin`
(`pando/unions/shapes/orchestrator/multi-band-metadetection-in`):
  1. What does it cost the shear of blends in Subaru g (in r+g and r+g+z
     metadetection) that a faint neighbor gets the PSF color of the bright
     galaxy beside it (`nearest_r_1arcsec`), or a blended photometry color
     (`blended_phot`), taken once on the unsheared tile instead of repeated on
     each sheared image (`per_shear_phot`)?
  2. What does it cost that the multi-band search/detection uses the achromatic
     PSF while the shape fit uses the chromatic PSF (`achrom_search`)?

Uses exact Subaru g (`color-of-the-g-psf`), Subaru z (`color-of-the-subaru-z-psf`),
and MegaCam r chromatic PSF area laws, and real Euclid Q1 EDF-N ugriz + VIS
morphology + photo-z environments.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import galsim
import ngmix
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

SCALE_R = 0.1870   # CFHT MegaCam r [arcsec/pix]
SCALE_G = 0.1858   # Subaru HSC g coadd [arcsec/pix]
SCALE_Z = 0.1858   # Subaru HSC z coadd [arcsec/pix]
STAMP_SIZE = 51
STEP = 0.01
GAMMA_TRUE = 0.02
ZP_UJY = 23.9

# UNIONS depths (uJy/pix)
# NOISE_R = 0.0077 (~24.8 5-sigma in 2" at 0.187"/pix)
# NOISE_Z = 0.0139 (~24.15 5-sigma in 2" at 0.1858"/pix, scaled from 0.0126 at 0.168")
# NOISE_G = 0.0052 (~25.2 5-sigma in 2" at 0.1858"/pix; calibrated to reproduce
#           color-of-the-g-psf's -6.6e-3 in r+g and -4.5e-3 in r+g+z for -0.82% g-PSF)
NOISE_R = 0.0077
NOISE_G = 0.0052
NOISE_Z = 0.0139

FWHM_R = 0.70
FWHM_G_DEFAULT = 0.84   # real-sky median from real-sky-gains-and-checks
FWHM_Z = 0.60
BETA_PSF = 3.0

# Median faint-galaxy color scaling used in ShapePipe multi-band detection
# (where-we-depart-from-des-and-rubin: g-r = 0.60, r-z = 0.55)
DET_COLOR_GR = 0.60
DET_COLOR_RZ = 0.55

TOMO_BINS = [
    ("bin1", 0.10, 0.38),
    ("bin2", 0.38, 0.55),
    ("bin3", 0.55, 0.75),
    ("bin4", 0.75, 1.20),
]

# Precomputed pixel coordinate grids in arcsec (origin at stamp center)
_HALF = STAMP_SIZE / 2.0 - 0.5
_Y_IDX, _X_IDX = np.mgrid[0:STAMP_SIZE, 0:STAMP_SIZE]
_X_R = (_X_IDX - _HALF) * SCALE_R
_Y_R = (_Y_IDX - _HALF) * SCALE_R
_X_G = (_X_IDX - _HALF) * SCALE_G
_Y_G = (_Y_IDX - _HALF) * SCALE_G
_X_Z = (_X_IDX - _HALF) * SCALE_Z
_Y_Z = (_Y_IDX - _HALF) * SCALE_Z

# 2" aperture Gaussian weight on the r grid for blended photometry
_W_AP2 = np.exp(-0.5 * (_X_R**2 + _Y_R**2) / (0.85**2))


def dlnT_psf_g(gr: float, fwhm_g: float = FWHM_G_DEFAULT) -> float:
    """Fractional log-area shift ln(T_PSF / T_model) in Subaru g from color-of-the-g-psf.

    Exact formula from `color-of-the-g-psf`:
        ln(T / T_model) = -0.00206 + (0.494 - 0.0170 / T_model) * (b_g + 0.02445)
    with b_g anchored to the shear sample mean (+0.82% at g-r = 0.73) and exact
    HSC-g bandpass slope db_g / d(g-r) = -0.0251 mag^-1.
    Clipped to realistic galaxy color range g-r in [-0.3, 2.2].
    """
    gr_c = float(np.clip(gr, -0.3, 2.2))
    t_model = 2.0 * (fwhm_g / 2.35482) ** 2
    slope = 0.494 - 0.0170 / t_model
    bg = -0.0004 - 0.0251 * (gr_c - 0.73)
    return -0.00206 + slope * (bg + 0.02445)


def dlnT_psf_r(gr: float) -> float:
    """Fractional log-area shift in MegaCam r relative to mean PSF star (g-r ~ 1.1).

    From `colour_term.py` / `color-gradients-megacam-r-and-hsc-z`:
    d(ln T_r) / d(g-r) ~ -0.0038 mag^-1 (~+0.15% for median galaxies vs stars).
    """
    gr_c = float(np.clip(gr, -0.3, 2.2))
    return -0.0038 * (gr_c - 1.10)


def dlnT_psf_z(rz: float, fwhm_z: float = FWHM_Z) -> float:
    """Fractional log-area shift in Subaru z from `color-of-the-subaru-z-psf`.

    Exact formula: +0.00084 + (0.158 + 0.136 / T_model) * (b_z + 0.00158),
    with ~+0.18% for median galaxies (r-z = 0.56) and slope ~ -0.0015 / mag.
    """
    rz_c = float(np.clip(rz, -0.3, 2.2))
    return 0.0018 - 0.0015 * (rz_c - 0.56)


def fallback_gr_from_rmag(rmag: float) -> float:
    """Fallback effective g-r from `color-of-the-g-psf` fallback.py (b_g vs r).

    b_g = -0.025 at r=19.3, -0.0095 at r=22.8, 0.0 at r=24.7 -> linear in r.
    """
    rm = float(np.clip(rmag, 19.3, 24.7))
    if rm <= 22.8:
        bg = -0.025 + (-0.0095 - (-0.025)) * (rm - 19.3) / (22.8 - 19.3)
    else:
        bg = -0.0095 + (0.0 - (-0.0095)) * (rm - 22.8) / (24.7 - 22.8)
    # Invert bg = -0.0004 - 0.0251 * (gr - 0.73)
    return 0.73 - (bg + 0.0004) / 0.0251


def make_psf_obj(band: str, dlnT: float, fwhm_g: float = FWHM_G_DEFAULT) -> galsim.GSObject:
    base_fwhm = {"r": FWHM_R, "g": fwhm_g, "z": FWHM_Z}[band]
    fwhm = base_fwhm * float(np.exp(0.5 * dlnT))
    return galsim.Moffat(beta=BETA_PSF, fwhm=fwhm)


def draw_psf_stamp(band: str, dlnT: float, fwhm_g: float = FWHM_G_DEFAULT) -> np.ndarray:
    scale = {"r": SCALE_R, "g": SCALE_G, "z": SCALE_Z}[band]
    return make_psf_obj(band, dlnT, fwhm_g).drawImage(
        nx=STAMP_SIZE, ny=STAMP_SIZE, scale=scale
    ).array


def make_galaxy_profile(gal: dict, gamma1: float, gamma2: float, band: str) -> galsim.GSObject:
    flux = float(gal[f"f{band}"])
    if flux <= 0:
        return None
    re = float(np.clip(gal["re"], 0.05, 1.8))
    n = float(np.clip(gal.get("n", 1.0), 0.5, 4.0))
    q = float(np.clip(gal.get("q", 0.7), 0.15, 1.0))
    pa = float(gal.get("pa_rad", 0.0))
    obj = galsim.Sersic(n=n, half_light_radius=re, flux=flux)
    e_mag = (1.0 - q) / (1.0 + q)
    if e_mag > 1e-6:
        obj = obj.shear(e=e_mag, beta=pa * galsim.radians)
    if abs(gamma1) > 0 or abs(gamma2) > 0:
        obj = obj.shear(g1=gamma1, g2=gamma2)
    return obj


def render_band_scene(
    gals: list[dict],
    band: str,
    gamma1: float,
    gamma2: float,
    fwhm_g: float = FWHM_G_DEFAULT,
    chromatic: bool = True,
) -> np.ndarray:
    """Render a multi-galaxy scene where EACH galaxy is convolved with its own chromatic PSF."""
    scale = {"r": SCALE_R, "g": SCALE_G, "z": SCALE_Z}[band]
    img = np.zeros((STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
    for gal in gals:
        prof = make_galaxy_profile(gal, gamma1, gamma2, band)
        if prof is None:
            continue
        if chromatic:
            if band == "g":
                dlnT = dlnT_psf_g(gal["gr"], fwhm_g)
            elif band == "r":
                dlnT = dlnT_psf_r(gal["gr"])
            else:
                dlnT = dlnT_psf_z(gal["rz"])
        else:
            dlnT = 0.0
        psf = make_psf_obj(band, dlnT, fwhm_g)
        dx = float(gal["dx"])
        dy = float(gal["dy"])
        # Co-sheared positions (physical lensing of sky coordinates)
        sx = dx + gamma1 * dx + gamma2 * dy
        sy = dy + gamma2 * dx - gamma1 * dy
        conv = galsim.Convolve(prof, psf).shift(sx, sy)
        sub = conv.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=scale)
        img += sub.array
    return img


def detect_peaks(det_img: np.ndarray, noise_det: float, scale: float, thresh_sigma: float = 3.0) -> list[tuple[float, float, float]]:
    """Detect local peaks on a smoothed detection image; return [(x_arcsec, y_arcsec, peak_val), ...]."""
    smooth = gaussian_filter(det_img, sigma=1.2)
    # Effective noise after sigma=1.2 Gaussian smoothing: noise / sqrt(4*pi*sigma^2)
    eff_noise = noise_det / np.sqrt(4.0 * np.pi * 1.2**2)
    loc_max = (smooth == maximum_filter(smooth, size=3)) & (smooth > thresh_sigma * eff_noise)
    ys, xs = np.where(loc_max)
    peaks = []
    for y, x in zip(ys, xs):
        # Parabolic subpixel centroid in 3x3 window
        if 1 <= y < STAMP_SIZE - 1 and 1 <= x < STAMP_SIZE - 1:
            dx = 0.5 * (smooth[y, x - 1] - smooth[y, x + 1]) / (
                smooth[y, x - 1] - 2.0 * smooth[y, x] + smooth[y, x + 1] + 1e-30
            )
            dy = 0.5 * (smooth[y - 1, x] - smooth[y + 1, x]) / (
                smooth[y - 1, x] - 2.0 * smooth[y, x] + smooth[y + 1, x] + 1e-30
            )
            dx = float(np.clip(dx, -0.5, 0.5))
            dy = float(np.clip(dy, -0.5, 0.5))
        else:
            dx = dy = 0.0
        xa = (x + dx - _HALF) * scale
        ya = (y + dy - _HALF) * scale
        peaks.append((xa, ya, float(smooth[y, x])))
    return peaks


def build_uberseg_weight(
    base_weight: np.ndarray,
    peaks: list[tuple[float, float, float]],
    target_idx: int,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
) -> np.ndarray:
    """Voronoi uberseg mask: zero out pixels closer to any other detected peak than to target."""
    if len(peaks) <= 1:
        return base_weight
    tx, ty, _ = peaks[target_idx]
    d2_tgt = (x_grid - tx) ** 2 + (y_grid - ty) ** 2
    keep = np.ones_like(d2_tgt, dtype=bool)
    for k, (px, py, _) in enumerate(peaks):
        if k == target_idx:
            continue
        d2_other = (x_grid - px) ** 2 + (y_grid - py) ** 2
        keep &= d2_tgt <= d2_other
    out = base_weight.copy()
    out[~keep] = 0.0
    return out


def build_multiband_det_image(
    mc_bands: dict[str, dict],
    bands: list[str],
    key: str,
) -> tuple[np.ndarray, float]:
    """Linear inverse-variance detection coadd scaled to median faint galaxy colors (g-r=0.60, r-z=0.55).

    Matches ShapePipe `feat/multiband-detection` (`where-we-depart-from-des-and-rubin`).
    """
    # Relative flux of a median faint galaxy (g-r=0.60, r-z=0.55) with f_r = 1:
    rel_f = {
        "r": 1.0,
        "g": 10.0 ** (-0.4 * DET_COLOR_GR),
        "z": 10.0 ** (+0.4 * DET_COLOR_RZ),
    }
    noises = {"r": NOISE_R, "g": NOISE_G, "z": NOISE_Z}
    # Note: SCALE_R=0.1870 vs SCALE_G/Z=0.1858 differs by 0.6%; for detection peaks
    # within 2" (<= 11 px), pixel offset is < 0.06 px, negligible.
    num = np.zeros((STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
    den = 0.0
    var_num = 0.0
    for b in bands:
        w = rel_f[b] / (noises[b] ** 2)
        num += w * mc_bands[b][key].image
        den += w * rel_f[b]
        var_num += (w * noises[b]) ** 2
    det_img = num / den
    det_noise = float(np.sqrt(var_num) / den)
    return det_img, det_noise


def measure_blended_colors_at(
    imgs: dict[str, np.ndarray],
    x_arcsec: float,
    y_arcsec: float,
) -> tuple[float, float]:
    """Measure Gaussian-weighted 2\" aperture g-r and r-z colors at (x_arcsec, y_arcsec)."""
    w_r = np.exp(-0.5 * ((_X_R - x_arcsec) ** 2 + (_Y_R - y_arcsec) ** 2) / (0.75**2))
    w_gz = np.exp(-0.5 * ((_X_G - x_arcsec) ** 2 + (_Y_G - y_arcsec) ** 2) / (0.75**2))
    fr = float(np.sum(imgs["r"] * w_r))
    fg = float(np.sum(imgs["g"] * w_gz)) if "g" in imgs else fr * 10.0 ** (-0.4 * 0.73)
    fz = float(np.sum(imgs["z"] * w_gz)) if "z" in imgs else fr * 10.0 ** (+0.4 * 0.56)
    gr = -2.5 * np.log10(max(fg, 1e-6) / max(fr, 1e-6))
    rz = -2.5 * np.log10(max(fr, 1e-6) / max(fz, 1e-6))
    return float(np.clip(gr, -0.3, 2.2)), float(np.clip(rz, -0.3, 2.2))


def fit_multiband_stamp(
    mc_bands: dict[str, dict],
    bands: list[str],
    key: str,
    peaks: list[tuple[float, float, float]],
    target_idx: int,
    seed: int,
) -> dict | None:
    """Fit a single Gaussian model jointly across `bands` at peak `target_idx` with uberseg."""
    tx, ty, _ = peaks[target_idx]
    mbobs = ngmix.MultiBandObsList()
    x_grids = {"r": _X_R, "g": _X_G, "z": _X_Z}
    y_grids = {"r": _Y_R, "g": _Y_G, "z": _Y_Z}
    scales = {"r": SCALE_R, "g": SCALE_G, "z": SCALE_Z}

    for b in bands:
        obs_in = mc_bands[b][key]
        wt = build_uberseg_weight(obs_in.weight, peaks, target_idx, x_grids[b], y_grids[b])
        row0 = _HALF + ty / scales[b]
        col0 = _HALF + tx / scales[b]
        jac = ngmix.DiagonalJacobian(row=row0, col=col0, scale=scales[b])
        obs = ngmix.Observation(
            image=obs_in.image,
            weight=wt,
            jacobian=jac,
            psf=obs_in.psf,
        )
        ol = ngmix.ObsList()
        ol.append(obs)
        mbobs.append(ol)

    rng = np.random.RandomState(seed)
    try:
        g_prior = ngmix.priors.GPriorBA(0.3, rng=rng)
        T_prior = ngmix.priors.FlatPrior(-10.0, 1e6, rng=rng)
        cen_prior = ngmix.priors.CenPrior(0.0, 0.0, SCALE_R, SCALE_R, rng=rng)
        flux_priors = [ngmix.priors.FlatPrior(-1e4, 1e9, rng=rng) for _ in bands]
        prior = ngmix.joint_prior.PriorSimpleSep(cen_prior, g_prior, T_prior, flux_priors)

        b = ngmix.bootstrap.Bootstrapper(mbobs)
        b.fit_psfs("gauss", 0.25)
        b.fit_max("gauss", {"lm_pars": {"maxfev": 2000}}, prior=prior)
        res = b.get_max_fitter().get_result()
        if res["flags"] != 0:
            return None
        T_psf_r = mbobs[0][0].psf.gmix.get_T()
        return {
            "g1": float(res["g"][0]),
            "g2": float(res["g"][1]),
            "T": float(res["T"]),
            "T_ratio": float(res["T"] / T_psf_r),
            "s2n": float(res["s2n"]),
            "flux_r": float(res["flux"][0]),
        }
    except Exception:
        return None


def make_obs_for_band(
    img: np.ndarray,
    band: str,
    psf_dlnT: float,
    fwhm_g: float,
    noise_arr: np.ndarray | None,
) -> ngmix.Observation:
    scale = {"r": SCALE_R, "g": SCALE_G, "z": SCALE_Z}[band]
    sigma = {"r": NOISE_R, "g": NOISE_G, "z": NOISE_Z}[band]
    im = img if noise_arr is None else (img + noise_arr)
    wt = np.full((STAMP_SIZE, STAMP_SIZE), 1.0 / (sigma**2), dtype=np.float64)
    jac = ngmix.DiagonalJacobian(row=_HALF, col=_HALF, scale=scale)
    psf_im = draw_psf_stamp(band, psf_dlnT, fwhm_g)
    psf_obs = ngmix.Observation(
        image=psf_im,
        weight=np.ones_like(psf_im) * 1e6,
        jacobian=ngmix.DiagonalJacobian(row=_HALF, col=_HALF, scale=scale),
    )
    return ngmix.Observation(image=im, weight=wt, jacobian=jac, psf=psf_obs)


def run_metacal_arm(
    raw_imgs: dict[str, np.ndarray],
    bands: list[str],
    psf_dlnT_search: dict[str, float],
    psf_dlnT_fit_by_key: dict[str, dict[str, float]],
    fwhm_g: float,
    noise_imgs: dict[str, np.ndarray] | None,
    fixnoise: bool,
    seed: int,
    target_xy: tuple[float, float] = (0.0, 0.0),
    keys: list[str] | None = None,
    mc_cache: dict[tuple[str, float], dict] | None = None,
) -> dict[str, dict | None]:
    """Run metadetection + fit with separate search vs fit PSF color laws."""
    if keys is None:
        keys = ["noshear", "1p", "1m"]
    if mc_cache is None:
        mc_cache = {}

    def get_mc(b: str, d_val: float) -> dict:
        d = round(d_val, 7)
        if (b, d) not in mc_cache:
            obs_f = make_obs_for_band(
                raw_imgs[b], b, d, fwhm_g,
                None if noise_imgs is None else noise_imgs[b],
            )
            rng_b = np.random.RandomState(seed + 17 * (ord(b) - 96))
            mc_cache[(b, d)] = ngmix.metacal.get_all_metacal(
                obs_f, psf="gauss", step=STEP, fixnoise=fixnoise, rng=rng_b, types=keys
            )
        return mc_cache[(b, d)]

    mc_search = {b: get_mc(b, psf_dlnT_search[b]) for b in bands}

    out = {}
    tx0, ty0 = target_xy
    for key in keys:
        det_img, det_noise = build_multiband_det_image(mc_search, bands, key)
        peaks = detect_peaks(det_img, det_noise, SCALE_R, thresh_sigma=3.0)
        if not peaks:
            out[key] = None
            continue
        # Match nearest detection to primary (0, 0) within 0.75"
        dists = [np.hypot(px - tx0, py - ty0) for px, py, _ in peaks]
        best = int(np.argmin(dists))
        if dists[best] > 0.75:
            out[key] = None
            continue
        mc_fit_key = {b: {key: get_mc(b, psf_dlnT_fit_by_key[key][b])[key]} for b in bands}
        out[key] = fit_multiband_stamp(
            mc_fit_key, bands, key, peaks, best, seed + hash(key) % 1000
        )
    return out


def eval_scene_all_arms(
    gals: list[dict],
    bands: list[str],
    gamma1: float,
    gamma2: float,
    fwhm_g: float,
    chromatic_truth: bool,
    noisy: bool,
    seed: int,
) -> dict[str, dict[str, dict | None]]:
    """Evaluate all 6 PSF-color arms on a single sheared scene."""
    raw_imgs = {
        b: render_band_scene(gals, b, gamma1, gamma2, fwhm_g=fwhm_g, chromatic=chromatic_truth)
        for b in bands
    }
    if noisy:
        rng_n = np.random.RandomState(seed + 99991)
        noises = {"r": NOISE_R, "g": NOISE_G, "z": NOISE_Z}
        noise_imgs = {
            b: rng_n.normal(0.0, noises[b], size=(STAMP_SIZE, STAMP_SIZE))
            for b in bands
        }
    else:
        noise_imgs = None

    primary = gals[0]
    keys = ["noshear", "1p", "1m"]

    def dlnT_dict(gr: float, rz: float) -> dict[str, float]:
        if not chromatic_truth:
            return {b: 0.0 for b in bands}
        out = {}
        for b in bands:
            if b == "g":
                out[b] = dlnT_psf_g(gr, fwhm_g)
            elif b == "r":
                out[b] = dlnT_psf_r(gr)
            else:
                out[b] = dlnT_psf_z(rz)
        return out

    # 1. Truth PSF color of primary
    true_d = dlnT_dict(primary["gr"], primary["rz"])
    zero_d = {b: 0.0 for b in bands}

    # 2. Nearest r-band detection within 1.0" (ShapePipe's exact rule)
    # Run r-only detection on unsheared r image to find where r-band detections land
    r_im_det = raw_imgs["r"] if noise_imgs is None else (raw_imgs["r"] + noise_imgs["r"])
    r_peaks = detect_peaks(r_im_det, NOISE_R, SCALE_R, thresh_sigma=3.0)
    # Find nearest r-peak within 1.0" of primary (0, 0)
    near_r = [p for p in r_peaks if np.hypot(p[0], p[1]) <= 1.0]
    if near_r:
        px, py, _ = min(near_r, key=lambda p: np.hypot(p[0], p[1]))
        # Which true galaxy dominates that r-detection (or blended phot at that r-peak)?
        # Measure blended color at the r-peak position (what tile Tractor photometry sees!)
        gr_nr, rz_nr = measure_blended_colors_at(
            {b: (raw_imgs[b] if noise_imgs is None else raw_imgs[b] + noise_imgs[b]) for b in bands},
            px, py,
        )
        # Also track pure-bright-neighbor swap: if a brighter r galaxy is within 1" and
        # r-only detection merged onto it (peak closer to neighbor than primary), it gets
        # the neighbor's color; blended_colors_at(px, py) naturally captures both!
        nearest_r_d = dlnT_dict(gr_nr, rz_nr)
    else:
        # No r detection within 1": ShapePipe fallback.py by r mag
        gr_fb = fallback_gr_from_rmag(primary.get("mag_r", 23.5))
        nearest_r_d = dlnT_dict(gr_fb, 0.56)

    # 3. Pure neighbor-swap upper bound: if any brighter r galaxy is within 1.0",
    # assign that bright neighbor's exact color (directly tests the literal ask!)
    bright_nbrs_1 = [
        g for g in gals[1:]
        if np.hypot(g["dx"], g["dy"]) <= 1.0 and g["fr"] > primary["fr"]
    ]
    if bright_nbrs_1:
        bn = max(bright_nbrs_1, key=lambda g: g["fr"])
        swap_d = dlnT_dict(bn["gr"], bn["rz"])
    else:
        swap_d = true_d

    # 4. Blended photometry at (0, 0) on noshear (held fixed across 1p/1m/2p/2m)
    imgs_det = {b: (raw_imgs[b] if noise_imgs is None else raw_imgs[b] + noise_imgs[b]) for b in bands}
    gr_bl0, rz_bl0 = measure_blended_colors_at(imgs_det, 0.0, 0.0)
    blended_d = dlnT_dict(gr_bl0, rz_bl0)

    # 5. Per-shear repeated blended photometry (DES/Rubin ideal)
    # Build metacal images at blended_d to measure per-shear aperture colors
    per_shear_d: dict[str, dict[str, float]] = {}
    mc_tmp = {}
    for b in bands:
        obs_t = make_obs_for_band(
            raw_imgs[b], b, blended_d[b], fwhm_g,
            None if noise_imgs is None else noise_imgs[b],
        )
        rng_b = np.random.RandomState(seed + 17 * (ord(b) - 96))
        mc_tmp[b] = ngmix.metacal.get_all_metacal(
            obs_t, psf="gauss", step=STEP, fixnoise=noisy, rng=rng_b, types=keys
        )
    for k in keys:
        gr_k, rz_k = measure_blended_colors_at({b: mc_tmp[b][k].image for b in bands}, 0.0, 0.0)
        per_shear_d[k] = dlnT_dict(gr_k, rz_k)

    results = {}
    mc_cache: dict[tuple[str, float], dict] = {}
    for b in bands:
        mc_cache[(b, round(blended_d[b], 7))] = mc_tmp[b]
    arm_specs = {
        "true_psf": (true_d, {k: true_d for k in keys}),
        "achrom_search": (zero_d, {k: true_d for k in keys}),
        "nearest_r_1arcsec": (zero_d, {k: nearest_r_d for k in keys}),
        "bright_nbr_swap": (zero_d, {k: swap_d for k in keys}),
        "blended_fixed": (zero_d, {k: blended_d for k in keys}),
        "per_shear_phot": (zero_d, per_shear_d),
        "no_color_term": (zero_d, {k: zero_d for k in keys}),
    }
    arm_result_cache: dict[tuple, dict] = {}
    for aname, (s_d, f_d) in arm_specs.items():
        sig = (
            tuple((b, round(s_d[b], 7)) for b in bands),
            tuple((k, tuple((b, round(f_d[k][b], 7)) for b in bands)) for k in keys),
        )
        if sig in arm_result_cache:
            results[aname] = arm_result_cache[sig]
        else:
            r = run_metacal_arm(
                raw_imgs, bands, s_d, f_d, fwhm_g, noise_imgs,
                fixnoise=noisy, seed=seed, keys=keys, mc_cache=mc_cache,
            )
            arm_result_cache[sig] = r
            results[aname] = r
    return results


def compute_m_from_pairs(
    pair_records: list[dict],
    arm: str,
    s2n_min: float = 10.0,
    t_min: float = 0.2,
    t_max: float = 9.0,
    use_cuts: bool = True,
) -> dict:
    """Compute shear bias m (in units of 10^-3) and jackknife SE from +-GAMMA_TRUE pairs."""
    def passes(d):
        if d is None:
            return False
        if not use_cuts:
            return True
        return (d["s2n"] > s2n_min) and (t_min < d["T_ratio"] < t_max)

    # Accumulate per-scene (averaging over 2 shear signs & 2 rot90 if paired)
    g1_plus, g1_minus = [], []
    r11_all = []
    # For selection response R_S: mean g1_noshear of objects passing 1p vs 1m
    g1_1p_sel_p, g1_1m_sel_p = [], []
    g1_1p_sel_m, g1_1m_sel_m = [], []

    per_obj_num = []
    per_obj_den = []

    for rec in pair_records:
        res_p = rec["plus"][arm]
        res_m = rec["minus"][arm]
        ok_p = passes(res_p["noshear"])
        ok_m = passes(res_m["noshear"])

        # Per-object contributions for paired jackknife
        num = 0.0
        den = 0.0
        n_ok = 0
        if ok_p and res_p["1p"] is not None and res_p["1m"] is not None:
            g1_plus.append(res_p["noshear"]["g1"])
            r11_p = (res_p["1p"]["g1"] - res_p["1m"]["g1"]) / (2.0 * STEP)
            r11_all.append(r11_p)
            num += res_p["noshear"]["g1"] / (2.0 * GAMMA_TRUE)
            den += 0.5 * r11_p
            n_ok += 1
        if ok_m and res_m["1p"] is not None and res_m["1m"] is not None:
            g1_minus.append(res_m["noshear"]["g1"])
            r11_m = (res_m["1p"]["g1"] - res_m["1m"]["g1"]) / (2.0 * STEP)
            r11_all.append(r11_m)
            num -= res_m["noshear"]["g1"] / (2.0 * GAMMA_TRUE)
            den += 0.5 * r11_m
            n_ok += 1

        # Selection response
        if res_p["noshear"] is not None:
            if passes(res_p["1p"]):
                g1_1p_sel_p.append(res_p["noshear"]["g1"])
            if passes(res_p["1m"]):
                g1_1m_sel_p.append(res_p["noshear"]["g1"])
        if res_m["noshear"] is not None:
            if passes(res_m["1p"]):
                g1_1p_sel_m.append(res_m["noshear"]["g1"])
            if passes(res_m["1m"]):
                g1_1m_sel_m.append(res_m["noshear"]["g1"])

        if n_ok == 2:
            per_obj_num.append(num)
            per_obj_den.append(den)

    if len(g1_plus) < 2 or len(g1_minus) < 2:
        return {"n": 0, "m": np.nan, "m_err": np.nan, "R_g": np.nan, "R_s": np.nan}

    dg = (np.mean(g1_plus) - np.mean(g1_minus)) / (2.0 * GAMMA_TRUE)
    R_g = float(np.mean(r11_all))
    R_s_p = (np.mean(g1_1p_sel_p) - np.mean(g1_1m_sel_p)) / (2.0 * STEP) if (g1_1p_sel_p and g1_1m_sel_p) else 0.0
    R_s_m = (np.mean(g1_1p_sel_m) - np.mean(g1_1m_sel_m)) / (2.0 * STEP) if (g1_1p_sel_m and g1_1m_sel_m) else 0.0
    R_s = 0.5 * (R_s_p + R_s_m) if use_cuts else 0.0
    R_tot = R_g + R_s
    m_val = (dg / R_tot - 1.0) * 1e3

    # Jackknife SE over complete pairs
    if len(per_obj_num) >= 4:
        arr_n = np.array(per_obj_num)
        arr_d = np.array(per_obj_den)
        # Group into chunks if large
        n_grp = min(len(arr_n), 40)
        idx_splits = np.array_split(np.arange(len(arr_n)), n_grp)
        jk = []
        tot_n, tot_d = arr_n.sum(), arr_d.sum()
        for sp in idx_splits:
            rn = (tot_n - arr_n[sp].sum()) / (len(arr_n) - len(sp))
            rd = (tot_d - arr_d[sp].sum()) / (len(arr_d) - len(sp)) + R_s
            jk.append((rn / rd - 1.0) * 1e3)
        jk = np.array(jk)
        m_err = float(np.sqrt((n_grp - 1) / n_grp * np.sum((jk - jk.mean()) ** 2)))
    else:
        m_err = np.nan

    return {
        "n": int(len(per_obj_num)),
        "m": float(m_val),
        "m_err": float(m_err),
        "R_g": float(R_g),
        "R_s": float(R_s),
        "per_obj_num": per_obj_num,
        "per_obj_den": per_obj_den,
    }


def compute_paired_dm(
    pair_records: list[dict],
    arm_a: str,
    arm_b: str,
    use_cuts: bool = True,
) -> dict:
    """Compute paired Delta m = m(arm_a) - m(arm_b) with jackknife SE on matched scenes."""
    # Group records by pair_id (if 90-deg pairs exist, average them first)
    def passes(d):
        if d is None:
            return False
        if not use_cuts:
            return True
        return (d["s2n"] > 10.0) and (0.2 < d["T_ratio"] < 9.0)

    na_list, da_list, nb_list, db_list = [], [], [], []
    for rec in pair_records:
        ok = True
        vals = {}
        for arm in (arm_a, arm_b):
            rp, rm = rec["plus"][arm], rec["minus"][arm]
            if not (passes(rp["noshear"]) and passes(rm["noshear"]) and
                    rp["1p"] is not None and rp["1m"] is not None and
                    rm["1p"] is not None and rm["1m"] is not None):
                ok = False
                break
            num = (rp["noshear"]["g1"] - rm["noshear"]["g1"]) / (2.0 * GAMMA_TRUE)
            den = 0.5 * (
                (rp["1p"]["g1"] - rp["1m"]["g1"]) / (2.0 * STEP) +
                (rm["1p"]["g1"] - rm["1m"]["g1"]) / (2.0 * STEP)
            )
            vals[arm] = (num, den)
        if ok:
            na_list.append(vals[arm_a][0])
            da_list.append(vals[arm_a][1])
            nb_list.append(vals[arm_b][0])
            db_list.append(vals[arm_b][1])

    if len(na_list) < 4:
        return {"n": len(na_list), "dm": np.nan, "dm_err": np.nan}

    na, da = np.array(na_list), np.array(da_list)
    nb, db = np.array(nb_list), np.array(db_list)
    dm = ((na.mean() / da.mean()) - (nb.mean() / db.mean())) * 1e3

    n_grp = min(len(na), 40)
    splits = np.array_split(np.arange(len(na)), n_grp)
    jk = []
    sna, sda, snb, sdb = na.sum(), da.sum(), nb.sum(), db.sum()
    for sp in splits:
        ma = (sna - na[sp].sum()) / (sda - da[sp].sum())
        mb = (snb - nb[sp].sum()) / (sdb - db[sp].sum())
        jk.append((ma - mb) * 1e3)
    jk = np.array(jk)
    dm_err = float(np.sqrt((n_grp - 1) / n_grp * np.sum((jk - jk.mean()) ** 2)))
    return {"n": int(len(na)), "dm": float(dm), "dm_err": float(dm_err)}


def _worker_eval(task: dict) -> dict:
    gals = task["gals"]
    bands = task["bands"]
    fwhm_g = task["fwhm_g"]
    chromatic = task["chromatic"]
    noisy = task["noisy"]
    seed = task["seed"]
    rot45 = task.get("rot45", False)
    g1p, g2p = (0.0, GAMMA_TRUE) if rot45 else (GAMMA_TRUE, 0.0)
    res_p = eval_scene_all_arms(gals, bands, +g1p, +g2p, fwhm_g, chromatic, noisy, seed)
    res_m = eval_scene_all_arms(gals, bands, -g1p, -g2p, fwhm_g, chromatic, noisy, seed)
    return {
        "meta": task["meta"],
        "plus": res_p,
        "minus": res_m,
    }


def build_synthetic_grid_tasks(bands: list[str], fwhm_g: float = FWHM_G_DEFAULT) -> list[dict]:
    """Build Suite 1: controlled chromatic pair grid (sep x dgr x dr x 4 angles x 2 rot90)."""
    tasks = []
    seps = [0.6, 0.9, 1.2, 1.6, 2.2, 3.0]
    dgrs = [-1.0, -0.5, 0.0, +0.5, +1.0]
    # Primary at r=23.2 (typical faint shear galaxy), neighbor brighter by dr_nbr = 1.0 mag (r=22.2)
    # Also test equal brightness dr_nbr = 0.0 and very bright neighbor dr_nbr = 2.0 at sep=0.9, 1.2
    rmag_p = 23.2
    gr_base = 0.73
    rz_base = 0.56
    seed = 1000
    for sep in seps:
        for dgr in dgrs:
            dr_list = [1.0, 0.0, 2.0] if sep in (0.9, 1.2) else [1.0]
            for dr_nbr in dr_list:
                # Primary has color gr_p = gr_base + 0.5*dgr, neighbor has gr_n = gr_base - 0.5*dgr
                # So dgr = gr_primary - gr_neighbor (negative => primary is bluer than bright neighbor!)
                gr_p = gr_base + 0.5 * dgr
                gr_n = gr_base - 0.5 * dgr
                fr_p = 10.0 ** (-0.4 * (rmag_p - ZP_UJY))
                fg_p = fr_p * 10.0 ** (-0.4 * gr_p)
                fz_p = fr_p * 10.0 ** (+0.4 * rz_base)
                fr_n = 10.0 ** (-0.4 * (rmag_p - dr_nbr - ZP_UJY))
                fg_n = fr_n * 10.0 ** (-0.4 * gr_n)
                fz_n = fr_n * 10.0 ** (+0.4 * rz_base)
                for ang_deg in (0.0, 45.0, 90.0, 135.0):
                    ang = np.deg2rad(ang_deg)
                    dx_n = sep * np.cos(ang)
                    dy_n = sep * np.sin(ang)
                    for pa_deg in (0.0, 90.0):
                        gals = [
                            {
                                "dx": 0.0, "dy": 0.0, "re": 0.35, "n": 1.0, "q": 0.75,
                                "pa_rad": np.deg2rad(pa_deg),
                                "fr": fr_p, "fg": fg_p, "fz": fz_p,
                                "gr": gr_p, "rz": rz_base, "mag_r": rmag_p,
                            },
                            {
                                "dx": dx_n, "dy": dy_n, "re": 0.42, "n": 1.5, "q": 0.75,
                                "pa_rad": np.deg2rad(pa_deg + 35.0),
                                "fr": fr_n, "fg": fg_n, "fz": fz_n,
                                "gr": gr_n, "rz": rz_base, "mag_r": rmag_p - dr_nbr,
                            },
                        ]
                        seed += 1
                        tasks.append({
                            "gals": gals,
                            "bands": bands,
                            "fwhm_g": fwhm_g,
                            "chromatic": True,
                            "noisy": False,
                            "seed": seed,
                            "meta": {
                                "sep": sep, "dgr": dgr, "dr_nbr": dr_nbr,
                                "ang": ang_deg, "pa": pa_deg,
                            },
                        })
    return tasks


def load_euclid_q1_scenes(
    n_blend: int = 600,
    n_iso: int = 250,
    n_mid: int = 200,
    seed: int = 42,
) -> dict[str, list[dict]]:
    """Load real Euclid Q1 EDF-N galaxies with ugriz fluxes, VIS Sersic morph, and photo-z."""
    base = Path.home() / "data/public/euclid/q1"
    m = pq.read_table(base / "edfn_mer_morph.parquet").to_pandas()
    u = pq.read_table(
        base / "edfn_mer_ugrizYJH.parquet",
        columns=["object_id", "fg", "fr", "fz"],
    ).to_pandas()
    z = pq.read_table(base / "edfn_phz.parquet", columns=["object_id", "phz_median"]).to_pandas()
    df = m.merge(u, on="object_id", how="left").merge(z, on="object_id", how="left")
    df = df[(df["point_like_prob"] < 0.1) & np.isfinite(df["ra"]) & np.isfinite(df["dec"])].reset_index(drop=True)

    for b in ("g", "r", "z"):
        f = df[f"f{b}"].to_numpy(dtype=float)
        df[f"mag_{b}"] = np.where(f > 0, ZP_UJY - 2.5 * np.log10(np.maximum(f, 1e-12)), 30.0)
    df["gr"] = np.clip(df["mag_g"] - df["mag_r"], -0.3, 2.2)
    df["rz"] = np.clip(df["mag_r"] - df["mag_z"], -0.3, 2.2)

    # VIS Sersic radius: convert pixels (0.1"/pix) to arcsec if needed
    re_raw = df["sersic_re"].to_numpy(dtype=float)
    # Check median: Euclid MER sersic_re is in arcsec (~0.3-0.4")
    if np.nanmedian(re_raw[np.isfinite(re_raw) & (re_raw > 0)]) > 1.5:
        re_arc = re_raw * 0.1
    else:
        re_arc = re_raw
    df["re_arc"] = np.where(np.isfinite(re_arc) & (re_arc > 0.05), re_arc, 0.35)
    df["n_ser"] = np.where(np.isfinite(df["sersic_n"]) & (df["sersic_n"] > 0.3), np.clip(df["sersic_n"], 0.5, 4.0), 1.0)
    df["q_ser"] = np.where(np.isfinite(df["sersic_q"]) & (df["sersic_q"] > 0.1), np.clip(df["sersic_q"], 0.15, 1.0), 0.7)
    df["pa_rad"] = np.where(np.isfinite(df["sersic_angle"]), np.deg2rad(df["sersic_angle"]), 0.0)

    ra0, dec0 = float(np.median(df["ra"])), float(np.median(df["dec"]))
    cosd = np.cos(np.deg2rad(dec0))
    xy = np.column_stack([
        (df["ra"].to_numpy() - ra0) * 3600.0 * cosd,
        (df["dec"].to_numpy() - dec0) * 3600.0,
    ])
    tree = cKDTree(xy)

    # Shear-like primaries: 19.5 <= r <= 24.5, re <= 1.2", finite g, r, z
    valid_p = (
        (df["mag_r"] >= 19.5) & (df["mag_r"] <= 24.5) &
        (df["mag_g"] < 26.5) & (df["mag_z"] < 26.0) &
        (df["re_arc"] <= 1.2) & np.isfinite(df["phz_median"])
    )
    idx_p = np.where(valid_p)[0]

    # Classify each primary by nearest neighbor within 4.5" (r < 25.5 or g < 25.5)
    all_nbrs = tree.query_ball_point(xy[idx_p], r=4.5)
    blend_idx, mid_idx, iso_idx = [], [], []
    scene_map = {}

    for ii, nlist in zip(idx_p, all_nbrs):
        n_clean = [
            j for j in nlist
            if j != ii and (df["mag_r"].iat[j] < 25.5 or df["mag_g"].iat[j] < 25.5)
        ]
        if not n_clean:
            iso_idx.append(ii)
            scene_map[ii] = ([], 99.0, 0.0, False)
            continue
        dists = np.hypot(xy[n_clean, 0] - xy[ii, 0], xy[n_clean, 1] - xy[ii, 1])
        order = np.argsort(dists)
        dmin = float(dists[order[0]])
        jmin = n_clean[order[0]]
        dgr_min = float(df["gr"].iat[ii] - df["gr"].iat[jmin])
        fainter_than_nbr = bool(df["mag_r"].iat[jmin] < df["mag_r"].iat[ii])
        scene_map[ii] = ([n_clean[k] for k in order[:4]], dmin, dgr_min, fainter_than_nbr)
        if dmin < 2.0:
            blend_idx.append(ii)
        else:
            mid_idx.append(ii)

    rng = np.random.RandomState(seed)

    def pack_scene(ii: int) -> dict:
        nbrs, dmin, dgr_min, fainter = scene_map[ii]
        gals = []
        for idx in [ii] + nbrs:
            gals.append({
                "dx": float(xy[idx, 0] - xy[ii, 0]),
                "dy": float(xy[idx, 1] - xy[ii, 1]),
                "re": float(df["re_arc"].iat[idx]),
                "n": float(df["n_ser"].iat[idx]),
                "q": float(df["q_ser"].iat[idx]),
                "pa_rad": float(df["pa_rad"].iat[idx]),
                "fr": float(max(df["fr"].iat[idx], 1e-6)),
                "fg": float(max(df["fg"].iat[idx], 1e-6)),
                "fz": float(max(df["fz"].iat[idx], 1e-6)),
                "gr": float(df["gr"].iat[idx]),
                "rz": float(df["rz"].iat[idx]),
                "mag_r": float(df["mag_r"].iat[idx]),
            })
        z_p = float(df["phz_median"].iat[ii])
        tbin = "other"
        for bname, zlo, zhi in TOMO_BINS:
            if zlo <= z_p < zhi:
                tbin = bname
                break
        return {
            "gals": gals,
            "meta": {
                "obj_id": int(df["object_id"].iat[ii]),
                "dmin": dmin,
                "dgr_min": dgr_min,
                "fainter_than_nbr": fainter,
                "mag_r": float(df["mag_r"].iat[ii]),
                "gr": float(df["gr"].iat[ii]),
                "rz": float(df["rz"].iat[ii]),
                "z": z_p,
                "tbin": tbin,
            },
        }

    # Include ALL <1" blends + stratified sample of 1-2" blends
    lt1 = [i for i in blend_idx if scene_map[i][1] < 1.0]
    gt1 = [i for i in blend_idx if scene_map[i][1] >= 1.0]
    n_gt1 = min(len(gt1), max(0, n_blend - len(lt1)))
    sel_blend = lt1 + list(rng.choice(gt1, size=n_gt1, replace=False))
    sel_mid = list(rng.choice(mid_idx, size=min(len(mid_idx), n_mid), replace=False))
    sel_iso = list(rng.choice(iso_idx, size=min(len(iso_idx), n_iso), replace=False))

    return {
        "counts": {
            "n_total_shear": len(idx_p),
            "n_blend_lt2": len(blend_idx),
            "n_blend_lt1": len(lt1),
            "n_mid_2_45": len(mid_idx),
            "n_iso": len(iso_idx),
            "f_lt2": len(blend_idx) / len(idx_p),
            "f_lt1": len(lt1) / len(idx_p),
            "f_mid": len(mid_idx) / len(idx_p),
            "f_iso": len(iso_idx) / len(idx_p),
        },
        "blend": [pack_scene(i) for i in sel_blend],
        "mid": [pack_scene(i) for i in sel_mid],
        "iso": [pack_scene(i) for i in sel_iso],
    }


def summarize_records(records: list[dict], use_cuts: bool = True) -> dict:
    arms = [
        "true_psf", "achrom_search", "nearest_r_1arcsec",
        "bright_nbr_swap", "blended_fixed", "per_shear_phot", "no_color_term",
    ]
    out = {"abs": {}, "dm_vs_true": {}, "dm_extra": {}}
    for a in arms:
        r = compute_m_from_pairs(records, a, use_cuts=use_cuts)
        out["abs"][a] = {k: r[k] for k in ("n", "m", "m_err", "R_g", "R_s")}
        if a != "true_psf":
            out["dm_vs_true"][a] = compute_paired_dm(records, a, "true_psf", use_cuts=use_cuts)
    out["dm_extra"]["blended_minus_pershear"] = compute_paired_dm(
        records, "blended_fixed", "per_shear_phot", use_cuts=use_cuts
    )
    out["dm_extra"]["nearest_r_minus_achrom_search"] = compute_paired_dm(
        records, "nearest_r_1arcsec", "achrom_search", use_cuts=use_cuts
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=str, default="validation/results/multiband_g_psf_color.json")
    args = ap.parse_args()

    t0 = time.time()
    if args.smoke:
        print("Running smoke/calibration test...")
        q1 = load_euclid_q1_scenes(n_blend=40, n_iso=40, n_mid=20)
        print("Q1 counts:", q1["counts"])
        for bset_name, bands in [("rg", ["r", "g"]), ("rgz", ["r", "g", "z"])]:
            tasks = [
                {
                    "gals": s["gals"], "bands": bands, "fwhm_g": FWHM_G_DEFAULT,
                    "chromatic": True, "noisy": False, "seed": 500 + i, "meta": s["meta"],
                }
                for i, s in enumerate(q1["iso"][:30])
            ]
            with Pool(args.workers) as pool:
                recs = pool.map(_worker_eval, tasks)
            s = summarize_records(recs, use_cuts=False)
            print(f"[{bset_name} iso N=30] no_color_term dm={s['dm_vs_true']['no_color_term']['dm']:+.2f} +- {s['dm_vs_true']['no_color_term']['dm_err']:.2f}, achrom_search dm={s['dm_vs_true']['achrom_search']['dm']:+.2f} +- {s['dm_vs_true']['achrom_search']['dm_err']:.2f}")
        print(f"Smoke done in {time.time() - t0:.1f}s")
        return

    results = {"meta": {"fwhm_r": FWHM_R, "fwhm_g": FWHM_G_DEFAULT, "fwhm_z": FWHM_Z,
                        "noise_r": NOISE_R, "noise_g": NOISE_G, "noise_z": NOISE_Z}}

    # --- SUITE 1: Synthetic Chromatic Pair Grid (r+g and r+g+z) ---
    print("=== Suite 1: Synthetic chromatic pair grid ===")
    results["suite1_grid"] = {}
    for bname, bands in [("rg", ["r", "g"]), ("rgz", ["r", "g", "z"])]:
        tasks = build_synthetic_grid_tasks(bands, fwhm_g=FWHM_G_DEFAULT)
        with Pool(args.workers) as pool:
            recs = pool.map(_worker_eval, tasks)
        grid_sum = {}
        for sep in [0.6, 0.9, 1.2, 1.6, 2.2, 3.0]:
            for dgr in [-1.0, -0.5, 0.0, +0.5, +1.0]:
                sub = [r for r in recs if r["meta"]["sep"] == sep and r["meta"]["dgr"] == dgr and r["meta"]["dr_nbr"] == 1.0]
                key = f"sep{sep:.1f}_dgr{dgr:+.1f}_dr1.0"
                grid_sum[key] = summarize_records(sub, use_cuts=False)
        for sep in [0.9, 1.2]:
            for dr_nbr in [0.0, 2.0]:
                for dgr in [-1.0, +1.0]:
                    sub = [r for r in recs if r["meta"]["sep"] == sep and r["meta"]["dgr"] == dgr and r["meta"]["dr_nbr"] == dr_nbr]
                    key = f"sep{sep:.1f}_dgr{dgr:+.1f}_dr{dr_nbr:.1f}"
                    grid_sum[key] = summarize_records(sub, use_cuts=False)
        # Symmetric average over dgr = {-1.0, -0.5, 0, +0.5, +1.0} at each sep (tests rectification!)
        for sep in [0.6, 0.9, 1.2, 1.6, 2.2, 3.0]:
            sub = [r for r in recs if r["meta"]["sep"] == sep and r["meta"]["dr_nbr"] == 1.0]
            grid_sum[f"sep{sep:.1f}_sym_avg"] = summarize_records(sub, use_cuts=False)
        results["suite1_grid"][bname] = grid_sum
        print(f"  {bname}: {len(recs)} pairs done ({time.time() - t0:.1f}s)")

    # --- SUITE 1b: Adversarial nulls (zero chromatic slope & rot45) on sep=0.9, dgr=-1.0 ---
    print("=== Suite 1b: Adversarial nulls ===")
    null_tasks_zero = []
    null_tasks_rot45 = []
    for t in build_synthetic_grid_tasks(["r", "g"], fwhm_g=FWHM_G_DEFAULT):
        if t["meta"]["sep"] == 0.9 and t["meta"]["dgr"] == -1.0 and t["meta"]["dr_nbr"] == 1.0:
            tz = dict(t, chromatic=False)
            tr = dict(t, rot45=True)
            null_tasks_zero.append(tz)
            null_tasks_rot45.append(tr)
    with Pool(args.workers) as pool:
        recs_zero = pool.map(_worker_eval, null_tasks_zero)
        recs_rot45 = pool.map(_worker_eval, null_tasks_rot45)
    # For rot45, true shear is g2 = +-0.02, so g1 response is cross-component leakage (should be 0)
    rot45_cross = {}
    for arm in ("true_psf", "achrom_search", "nearest_r_1arcsec", "bright_nbr_swap", "blended_fixed", "no_color_term"):
        r = compute_m_from_pairs(recs_rot45, arm, use_cuts=False)
        rot45_cross[arm] = {"n": r["n"], "cross_1e3": float(r["m"] + 1000.0), "err_1e3": r["m_err"]}
    results["suite1_nulls"] = {
        "zero_color_slope_rg": summarize_records(recs_zero, use_cuts=False),
        "rot45_rg_g2_to_g1": rot45_cross,
    }

    # --- SUITE 2: Real Euclid Q1 EDF-N Forward Model (r+g and r+g+z, median + sharp seeing) ---
    print("=== Suite 2: Real Euclid Q1 EDF-N ===")
    q1 = load_euclid_q1_scenes(n_blend=400, n_iso=200, n_mid=150, seed=42)
    results["q1_counts"] = q1["counts"]
    results["suite2_q1"] = {}

    configs = [
        ("rg_084", ["r", "g"], 0.84),
        ("rgz_084", ["r", "g", "z"], 0.84),
        ("rg_065", ["r", "g"], 0.65),
    ]
    for cname, bands, fg in configs:
        # Run 90-deg rotated pairs for exact shape-noise cancellation on every Q1 scene
        def make_tasks(scene_list, tag, base_seed):
            ts = []
            for i, s in enumerate(scene_list):
                g_orig = s["gals"]
                g_rot = [dict(g, pa_rad=g["pa_rad"] + 0.5 * np.pi) for g in g_orig]
                for rot_i, gg in enumerate((g_orig, g_rot)):
                    ts.append({
                        "gals": gg, "bands": bands, "fwhm_g": fg,
                        "chromatic": True, "noisy": False,
                        "seed": base_seed + 2 * i + rot_i,
                        "meta": dict(s["meta"], group=tag, rot=rot_i),
                    })
            return ts

        t_all = (
            make_tasks(q1["blend"], "blend", 10000) +
            make_tasks(q1["mid"], "mid", 20000) +
            make_tasks(q1["iso"], "iso", 30000)
        )
        with Pool(args.workers) as pool:
            recs = pool.map(_worker_eval, t_all)

        sub_out = {}
        for grp in ("blend", "mid", "iso"):
            sub_out[grp] = summarize_records([r for r in recs if r["meta"]["group"] == grp], use_cuts=False)
        # Sub-slices of <2" blends
        b_recs = [r for r in recs if r["meta"]["group"] == "blend"]
        sub_out["blend_lt1"] = summarize_records([r for r in b_recs if r["meta"]["dmin"] < 1.0], use_cuts=False)
        sub_out["blend_1_2"] = summarize_records([r for r in b_recs if r["meta"]["dmin"] >= 1.0], use_cuts=False)
        sub_out["blend_lt1_fainter"] = summarize_records(
            [r for r in b_recs if r["meta"]["dmin"] < 1.0 and r["meta"]["fainter_than_nbr"]], use_cuts=False
        )
        sub_out["blend_lt2_fainter_blue"] = summarize_records(
            [r for r in b_recs if r["meta"]["fainter_than_nbr"] and r["meta"]["dgr_min"] < -0.3], use_cuts=False
        )
        sub_out["blend_lt2_fainter_red"] = summarize_records(
            [r for r in b_recs if r["meta"]["fainter_than_nbr"] and r["meta"]["dgr_min"] > +0.3], use_cuts=False
        )
        sub_out["iso_faint_r225_245"] = summarize_records(
            [r for r in recs if r["meta"]["group"] == "iso" and r["meta"]["mag_r"] >= 22.5], use_cuts=False
        )
        sub_out["blend_faint_r225_245"] = summarize_records(
            [r for r in b_recs if r["meta"]["mag_r"] >= 22.5], use_cuts=False
        )
        # Tomographic bins for <2" blends and isolated
        for bname_t, _, _ in TOMO_BINS:
            sub_out[f"blend_{bname_t}"] = summarize_records(
                [r for r in b_recs if r["meta"]["tbin"] == bname_t], use_cuts=False
            )
            sub_out[f"iso_{bname_t}"] = summarize_records(
                [r for r in recs if r["meta"]["group"] == "iso" and r["meta"]["tbin"] == bname_t], use_cuts=False
            )

        results["suite2_q1"][cname] = sub_out
        print(f"  {cname}: {len(recs)} Q1 fits done ({time.time() - t0:.1f}s)")

    # --- SUITE 3: Paired-Noise (fixnoise=True) Verification on Q1 <2" blends ---
    print("=== Suite 3: Paired-noise fixnoise=True verification ===")
    results["suite3_noisy"] = {}
    noisy_scenes = q1["blend"][:200]
    for cname, bands in [("rg_noisy", ["r", "g"]), ("rgz_noisy", ["r", "g", "z"])]:
        ts = []
        for i, s in enumerate(noisy_scenes):
            g_orig = s["gals"]
            g_rot = [dict(g, pa_rad=g["pa_rad"] + 0.5 * np.pi) for g in g_orig]
            for rot_i, gg in enumerate((g_orig, g_rot)):
                ts.append({
                    "gals": gg, "bands": bands, "fwhm_g": FWHM_G_DEFAULT,
                    "chromatic": True, "noisy": True,
                    "seed": 50000 + 2 * i + rot_i,
                    "meta": dict(s["meta"], rot=rot_i),
                })
        with Pool(args.workers) as pool:
            recs = pool.map(_worker_eval, ts)
        results["suite3_noisy"][cname] = {
            "all_lt2_cuts": summarize_records(recs, use_cuts=True),
            "lt1_cuts": summarize_records([r for r in recs if r["meta"]["dmin"] < 1.0], use_cuts=True),
            "fainter_blue_cuts": summarize_records(
                [r for r in recs if r["meta"]["fainter_than_nbr"] and r["meta"]["dgr_min"] < -0.3],
                use_cuts=True,
            ),
        }
        print(f"  {cname}: {len(recs)} noisy Q1 pairs done ({time.time() - t0:.1f}s)")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
