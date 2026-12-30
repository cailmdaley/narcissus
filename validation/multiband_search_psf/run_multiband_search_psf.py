"""Multi-band metadetection search-PSF error study (Rows 2 & 3 of where-we-depart-from-des-and-rubin).

Uses the exact-matched gamma_true = step = 0.01 estimator (matching Cail's
`isolated-pairs-of-different-color`), comparing true sheared skies at +-0.01
(reconvolution only) directly against metacalibration 1p/1m on the unsheared sky.
This cancels discrete deblending/uberseg flips to ~1e-3 precision on noiseless
ensembles while preserving the full physical response to a wrong search PSF
S(gamma)[P_search^-1 P_true] vs unsheared P_search^-1 P_true.

Covers:
  - Row 3: Subaru z REJECTED (5-10% ordinary, 30-57% NEP) and CLIPPED (1-3%)
    missing-visit pixels (and WHIGS g's 13% unflagged missing visits), where the
    search uses the unrepaired stock coadd PSF (dT/T up to +-20%, de up to 0.08)
    while the fit repairs the PSF or drops the Subaru band.
  - Row 2: Achromatic search PSF in Subaru g (`r+g` and `r+g+z`), tightened ~26x
    over Run 17 on all 713 Euclid Q1 EDF-N 1-2" pairs x 8 rotations (5,704 scenes).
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
import pyarrow.parquet as pq
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

SCALE_R = 0.1870   # CFHT MegaCam r [arcsec/pix]
SCALE_G = 0.1858   # Subaru HSC g coadd [arcsec/pix]
SCALE_Z = 0.1858   # Subaru HSC z coadd [arcsec/pix]
STAMP_SIZE = 51
STEP = 0.01        # Exact-matched gamma_true = step = 0.01
ZP_UJY = 23.9

NOISE_R = 0.0077
NOISE_G = 0.0052
NOISE_Z = 0.0139

FWHM_R = 0.70
FWHM_G = 0.84
FWHM_Z = 0.60
BETA_PSF = 3.0

DET_COLOR_GR = 0.60
DET_COLOR_RZ = 0.55

_HALF = STAMP_SIZE / 2.0 - 0.5
_Y_IDX, _X_IDX = np.mgrid[0:STAMP_SIZE, 0:STAMP_SIZE]
_X_R = (_X_IDX - _HALF) * SCALE_R
_Y_R = (_Y_IDX - _HALF) * SCALE_R
_X_G = (_X_IDX - _HALF) * SCALE_G
_Y_G = (_Y_IDX - _HALF) * SCALE_G
_X_Z = (_X_IDX - _HALF) * SCALE_Z
_Y_Z = (_Y_IDX - _HALF) * SCALE_Z

_SCALES = {"r": SCALE_R, "g": SCALE_G, "z": SCALE_Z}
_NOISES = {"r": NOISE_R, "g": NOISE_G, "z": NOISE_Z}
_X_GRIDS = {"r": _X_R, "g": _X_G, "z": _X_Z}
_Y_GRIDS = {"r": _Y_R, "g": _Y_G, "z": _Y_Z}
_REL_F = {
    "r": 1.0,
    "g": 10.0 ** (-0.4 * DET_COLOR_GR),
    "z": 10.0 ** (+0.4 * DET_COLOR_RZ),
}


def dlnT_psf_g(gr: float, fwhm_g: float = FWHM_G) -> float:
    gr_c = float(np.clip(gr, -0.3, 2.2))
    t_model = 2.0 * (fwhm_g / 2.35482) ** 2
    slope = 0.494 - 0.0170 / t_model
    bg = -0.0004 - 0.0251 * (gr_c - 0.73)
    return -0.00206 + slope * (bg + 0.02445)


def dlnT_psf_r(gr: float) -> float:
    gr_c = float(np.clip(gr, -0.3, 2.2))
    return -0.0038 * (gr_c - 1.10)


def dlnT_psf_z(rz: float) -> float:
    rz_c = float(np.clip(rz, -0.3, 2.2))
    return 0.0018 - 0.0015 * (rz_c - 0.56)


def make_psf(
    band: str,
    dlnT: float = 0.0,
    e1: float = 0.0,
    e2: float = 0.0,
    fwhm_g: float = FWHM_G,
) -> galsim.GSObject:
    fwhm0 = {"r": FWHM_R, "g": fwhm_g, "z": FWHM_Z}[band]
    fwhm = fwhm0 * np.exp(0.5 * dlnT)
    psf = galsim.Moffat(beta=BETA_PSF, fwhm=fwhm)
    if e1 != 0.0 or e2 != 0.0:
        psf = psf.shear(g1=e1, g2=e2)
    return psf


_PSF_STAMP_CACHE: dict[tuple, np.ndarray] = {}


def draw_psf_stamp(
    band: str,
    dlnT: float = 0.0,
    e1: float = 0.0,
    e2: float = 0.0,
    fwhm_g: float = FWHM_G,
) -> np.ndarray:
    key = (band, round(dlnT, 6), round(e1, 6), round(e2, 6), round(fwhm_g, 4))
    if key not in _PSF_STAMP_CACHE:
        psf = make_psf(band, dlnT=dlnT, e1=e1, e2=e2, fwhm_g=fwhm_g)
        im = psf.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=_SCALES[band]).array.astype(np.float64)
        im /= im.sum()
        _PSF_STAMP_CACHE[key] = im
    return _PSF_STAMP_CACHE[key]


def render_band_scene(
    gals: list[dict],
    band: str,
    gamma1: float,
    gamma2: float,
    chromatic: bool = False,
    fwhm_g: float = FWHM_G,
) -> np.ndarray:
    scale = _SCALES[band]
    img = np.zeros((STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
    for g in gals:
        flux = g[f"f{band}"]
        if flux <= 0.0:
            continue
        prof = galsim.Sersic(n=g["n"], half_light_radius=g["re"], flux=flux)
        if g["q"] < 0.999:
            e_mag = (1.0 - g["q"]) / (1.0 + g["q"])
            prof = prof.shear(
                g1=e_mag * np.cos(2.0 * g["pa_rad"]),
                g2=e_mag * np.sin(2.0 * g["pa_rad"]),
            )
        if gamma1 != 0.0 or gamma2 != 0.0:
            prof = prof.shear(g1=gamma1, g2=gamma2)
        dx_s = g["dx"] * (1.0 + gamma1) + g["dy"] * gamma2
        dy_s = g["dx"] * gamma2 + g["dy"] * (1.0 - gamma1)
        prof = prof.shift(dx_s, dy_s)
        if chromatic:
            if band == "g":
                dlnT = dlnT_psf_g(g["gr"], fwhm_g)
            elif band == "r":
                dlnT = dlnT_psf_r(g["gr"])
            else:
                dlnT = dlnT_psf_z(g["rz"])
        else:
            dlnT = 0.0
        conv = galsim.Convolve(prof, make_psf(band, dlnT=dlnT, fwhm_g=fwhm_g))
        img += conv.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=scale).array
    return img


def detect_peaks(
    det_img: np.ndarray,
    det_noise: float,
    scale: float = SCALE_R,
    thresh_sigma: float = 3.0,
) -> list[tuple[float, float, float]]:
    smooth = gaussian_filter(det_img, sigma=1.4)
    noise_eff = det_noise / (2.0 * np.sqrt(np.pi) * 1.4)
    loc_max = (smooth == maximum_filter(smooth, size=3)) & (smooth > thresh_sigma * noise_eff)
    ys, xs = np.where(loc_max)
    peaks = []
    for y, x in zip(ys, xs):
        if y <= 1 or y >= STAMP_SIZE - 2 or x <= 1 or x >= STAMP_SIZE - 2:
            continue
        z_c = smooth[y, x]
        denom_x = smooth[y, x - 1] - 2.0 * z_c + smooth[y, x + 1]
        denom_y = smooth[y - 1, x] - 2.0 * z_c + smooth[y + 1, x]
        dx = 0.5 * (smooth[y, x - 1] - smooth[y, x + 1]) / denom_x if denom_x < -1e-12 else 0.0
        dy = 0.5 * (smooth[y - 1, x] - smooth[y + 1, x]) / denom_y if denom_y < -1e-12 else 0.0
        xa = (x + float(np.clip(dx, -0.5, 0.5)) - _HALF) * scale
        ya = (y + float(np.clip(dy, -0.5, 0.5)) - _HALF) * scale
        peaks.append((xa, ya, float(z_c)))
    return peaks


def build_uberseg_weight(
    base_weight: np.ndarray,
    peaks: list[tuple[float, float, float]],
    target_idx: int,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
) -> np.ndarray:
    if len(peaks) <= 1:
        return base_weight
    tx, ty, _ = peaks[target_idx]
    d2_tgt = (x_grid - tx) ** 2 + (y_grid - ty) ** 2
    keep = np.ones_like(d2_tgt, dtype=bool)
    for k, (px, py, _) in enumerate(peaks):
        if k == target_idx:
            continue
        keep &= d2_tgt <= ((x_grid - px) ** 2 + (y_grid - py) ** 2)
    out = base_weight.copy()
    out[~keep] = 0.0
    return out


def build_multiband_det_image(
    mc_search: dict[str, dict],
    bands: list[str],
    key: str,
) -> tuple[np.ndarray, float]:
    num = np.zeros((STAMP_SIZE, STAMP_SIZE), dtype=np.float64)
    den = 0.0
    var_num = 0.0
    for b in bands:
        w = _REL_F[b] / (_NOISES[b] ** 2)
        num += w * mc_search[b][key].image
        den += w * _REL_F[b]
        var_num += (w * _NOISES[b]) ** 2
    return num / den, float(np.sqrt(var_num) / den)


def get_mc_with_fitted_psf(
    raw_img: np.ndarray,
    band: str,
    dlnT: float,
    e1: float,
    e2: float,
    noise_arr: np.ndarray | None,
    fixnoise: bool,
    seed: int,
    keys: list[str],
    fit_psf_gmix: bool = True,
) -> dict:
    scale = _SCALES[band]
    sigma = _NOISES[band]
    im = raw_img if noise_arr is None else (raw_img + noise_arr)
    wt = np.full((STAMP_SIZE, STAMP_SIZE), 1.0 / (sigma**2), dtype=np.float64)
    jac = ngmix.DiagonalJacobian(row=_HALF, col=_HALF, scale=scale)
    psf_im = draw_psf_stamp(band, dlnT=dlnT, e1=e1, e2=e2)
    psf_obs = ngmix.Observation(
        image=psf_im,
        weight=np.ones_like(psf_im) * 1e6,
        jacobian=ngmix.DiagonalJacobian(row=_HALF, col=_HALF, scale=scale),
    )
    obs = ngmix.Observation(image=im, weight=wt, jacobian=jac, psf=psf_obs)
    rng_b = np.random.RandomState(seed + 17 * (ord(band) - 96))
    mc = ngmix.metacal.get_all_metacal(
        obs, psf="gauss", step=STEP, fixnoise=fixnoise, rng=rng_b, types=keys
    )
    if fit_psf_gmix:
        rng_p = np.random.RandomState(seed + 77)
        psf_fitter = ngmix.fitting.Fitter(model="gauss")
        psf_guesser = ngmix.guessers.SimplePSFGuesser(rng=rng_p)
        psf_runner = ngmix.runners.PSFRunner(fitter=psf_fitter, guesser=psf_guesser, ntry=2)
        for k in keys:
            psf_runner.go(mc[k].psf)
    return mc


def fit_multiband_stamp_fast(
    mc_fit: dict[str, dict],
    fit_bands: list[str],
    key: str,
    peaks: list[tuple[float, float, float]],
    target_idx: int,
    seed: int,
) -> dict | None:
    tx, ty, _ = peaks[target_idx]
    mbobs = ngmix.MultiBandObsList()
    for b in fit_bands:
        obs_in = mc_fit[b][key]
        wt = build_uberseg_weight(obs_in.weight, peaks, target_idx, _X_GRIDS[b], _Y_GRIDS[b])
        row0 = _HALF + ty / _SCALES[b]
        col0 = _HALF + tx / _SCALES[b]
        jac = ngmix.DiagonalJacobian(row=row0, col=col0, scale=_SCALES[b])
        ol = ngmix.ObsList()
        ol.append(ngmix.Observation(image=obs_in.image, weight=wt, jacobian=jac, psf=obs_in.psf))
        mbobs.append(ol)

    rng = np.random.RandomState(seed)
    try:
        g_prior = ngmix.priors.GPriorBA(0.3, rng=rng)
        T_prior = ngmix.priors.FlatPrior(-10.0, 1e6, rng=rng)
        cen_prior = ngmix.priors.CenPrior(0.0, 0.0, SCALE_R, SCALE_R, rng=rng)
        flux_priors = [ngmix.priors.FlatPrior(-1e4, 1e9, rng=rng) for _ in fit_bands]
        prior = ngmix.joint_prior.PriorSimpleSep(cen_prior, g_prior, T_prior, flux_priors)

        fitter = ngmix.fitting.Fitter(model="gauss", prior=prior, fit_pars={"maxfev": 2000})
        guesser = ngmix.guessers.TPSFFluxAndPriorGuesser(rng=rng, T=0.25, prior=prior)
        runner = ngmix.runners.Runner(fitter=fitter, guesser=guesser, ntry=2)
        res = runner.go(mbobs)
        if res["flags"] != 0:
            return None
        T_psf_r = mbobs[0][0].psf.gmix.get_T()
        return {
            "g1": float(res["g"][0]),
            "g2": float(res["g"][1]),
            "T": float(res["T"]),
            "T_ratio": float(res["T"] / T_psf_r),
            "s2n": float(res["s2n"]),
            "n_peaks": len(peaks),
        }
    except Exception:
        return None


def eval_matched_arm(
    mc0_s: dict[str, dict],
    mcp_s: dict[str, dict],
    mcm_s: dict[str, dict],
    mc0_f: dict[str, dict],
    mcp_f: dict[str, dict],
    mcm_f: dict[str, dict],
    search_bands: list[str],
    fit_bands: list[str],
    kp: str,
    km: str,
    seed: int,
) -> dict[str, dict | None]:
    """Detect on search stamps, match primary within 0.75\", fit on fit stamps."""
    def detect_and_fit(mc_s, mc_f, key, s_off):
        det_img, det_noise = build_multiband_det_image(mc_s, search_bands, key)
        peaks = detect_peaks(det_img, det_noise, SCALE_R, thresh_sigma=3.0)
        if not peaks:
            return None
        dists = [np.hypot(px, py) for px, py, _ in peaks]
        best = int(np.argmin(dists))
        if dists[best] > 0.75:
            return None
        return fit_multiband_stamp_fast(mc_f, fit_bands, key, peaks, best, seed + s_off)

    return {
        "0": detect_and_fit(mc0_s, mc0_f, "noshear", 1),
        "mp": detect_and_fit(mc0_s, mc0_f, kp, 2),
        "mm": detect_and_fit(mc0_s, mc0_f, km, 3),
        "tp": detect_and_fit(mcp_s, mcp_f, "noshear", 4),
        "tm": detect_and_fit(mcm_s, mcm_f, "noshear", 5),
    }


# ==============================================================================
# Worker evaluators (exact-matched gamma_true = STEP = 0.01)
# ==============================================================================

def _eval_row3_scene(task: dict) -> dict:
    gals = task["gals"]
    bands = task["bands"]
    err_band = task["err_band"]
    dlnT_grid = task["dlnT_grid"]
    de1_grid = task["de1_grid"]
    include_drop = task.get("include_drop", False)
    rot45 = task.get("rot45", False)
    noisy = task.get("noisy", False)
    seed = task["seed"]

    kp, km = ("2p", "2m") if rot45 else ("1p", "1m")
    keys0 = ["noshear", kp, km]
    fit_bands_drop = [b for b in bands if b != err_band]

    g1p, g2p = (0.0, +STEP) if rot45 else (+STEP, 0.0)
    g1m, g2m = (0.0, -STEP) if rot45 else (-STEP, 0.0)

    raw0 = {b: render_band_scene(gals, b, 0.0, 0.0, chromatic=False) for b in bands}
    rawp = {b: render_band_scene(gals, b, g1p, g2p, chromatic=False) for b in bands}
    rawm = {b: render_band_scene(gals, b, g1m, g2m, chromatic=False) for b in bands}

    if noisy:
        rng_n = np.random.RandomState(seed + 99991)
        # Paired noise across 0, +STEP, -STEP skies for clean variance reduction
        noise_imgs = {b: rng_n.normal(0.0, _NOISES[b], size=(STAMP_SIZE, STAMP_SIZE)) for b in bands}
    else:
        noise_imgs = {b: None for b in bands}

    mc0 = {
        b: get_mc_with_fitted_psf(raw0[b], b, 0, 0, 0, noise_imgs[b], noisy, seed, keys0, True)
        for b in bands
    }
    mcp = {
        b: get_mc_with_fitted_psf(rawp[b], b, 0, 0, 0, noise_imgs[b], noisy, seed, ["noshear"], True)
        for b in bands
    }
    mcm = {
        b: get_mc_with_fitted_psf(rawm[b], b, 0, 0, 0, noise_imgs[b], noisy, seed, ["noshear"], True)
        for b in bands
    }

    arms = {}
    arms["exact"] = eval_matched_arm(mc0, mcp, mcm, mc0, mcp, mcm, bands, bands, kp, km, seed)
    if include_drop:
        arms["drop_exact"] = eval_matched_arm(
            mc0, mcp, mcm, mc0, mcp, mcm, bands, fit_bands_drop, kp, km, seed
        )

    for dt in dlnT_grid:
        if abs(dt) < 1e-9:
            continue
        m0e = get_mc_with_fitted_psf(raw0[err_band], err_band, dt, 0, 0, noise_imgs[err_band], noisy, seed, keys0, False)
        mpe = get_mc_with_fitted_psf(rawp[err_band], err_band, dt, 0, 0, noise_imgs[err_band], noisy, seed, ["noshear"], False)
        mme = get_mc_with_fitted_psf(rawm[err_band], err_band, dt, 0, 0, noise_imgs[err_band], noisy, seed, ["noshear"], False)
        s0, sp, sm = dict(mc0), dict(mcp), dict(mcm)
        s0[err_band], sp[err_band], sm[err_band] = m0e, mpe, mme
        tag = f"dt_{dt:+.2f}"
        arms[tag] = eval_matched_arm(s0, sp, sm, mc0, mcp, mcm, bands, bands, kp, km, seed)
        if include_drop:
            arms[f"drop_{tag}"] = eval_matched_arm(
                s0, sp, sm, mc0, mcp, mcm, bands, fit_bands_drop, kp, km, seed
            )

    for de1 in de1_grid:
        if abs(de1) < 1e-9:
            continue
        m0e = get_mc_with_fitted_psf(raw0[err_band], err_band, 0, de1, 0, noise_imgs[err_band], noisy, seed, keys0, False)
        mpe = get_mc_with_fitted_psf(rawp[err_band], err_band, 0, de1, 0, noise_imgs[err_band], noisy, seed, ["noshear"], False)
        mme = get_mc_with_fitted_psf(rawm[err_band], err_band, 0, de1, 0, noise_imgs[err_band], noisy, seed, ["noshear"], False)
        s0, sp, sm = dict(mc0), dict(mcp), dict(mcm)
        s0[err_band], sp[err_band], sm[err_band] = m0e, mpe, mme
        tag = f"de1_{de1:+.2f}"
        arms[tag] = eval_matched_arm(s0, sp, sm, mc0, mcp, mcm, bands, bands, kp, km, seed)
        if include_drop:
            arms[f"drop_{tag}"] = eval_matched_arm(
                s0, sp, sm, mc0, mcp, mcm, bands, fit_bands_drop, kp, km, seed
            )

    return {"meta": task["meta"], "rot45": rot45, "arms": arms}


def _eval_row2_scene(task: dict) -> dict:
    gals = task["gals"]
    bands = task["bands"]
    noisy = task.get("noisy", False)
    seed = task["seed"]
    keys0 = ["noshear", "1p", "1m"]

    primary = gals[0]
    dlnT_true = {
        "r": dlnT_psf_r(primary["gr"]),
        "g": dlnT_psf_g(primary["gr"], FWHM_G),
        "z": dlnT_psf_z(primary["rz"]),
    }

    raw0 = {b: render_band_scene(gals, b, 0.0, 0.0, chromatic=True) for b in bands}
    rawp = {b: render_band_scene(gals, b, +STEP, 0.0, chromatic=True) for b in bands}
    rawm = {b: render_band_scene(gals, b, -STEP, 0.0, chromatic=True) for b in bands}

    if noisy:
        rng_n = np.random.RandomState(seed + 99991)
        noise_imgs = {b: rng_n.normal(0.0, _NOISES[b], size=(STAMP_SIZE, STAMP_SIZE)) for b in bands}
    else:
        noise_imgs = {b: None for b in bands}

    mc0_c = {b: get_mc_with_fitted_psf(raw0[b], b, dlnT_true[b], 0, 0, noise_imgs[b], noisy, seed, keys0, True) for b in bands}
    mcp_c = {b: get_mc_with_fitted_psf(rawp[b], b, dlnT_true[b], 0, 0, noise_imgs[b], noisy, seed, ["noshear"], True) for b in bands}
    mcm_c = {b: get_mc_with_fitted_psf(rawm[b], b, dlnT_true[b], 0, 0, noise_imgs[b], noisy, seed, ["noshear"], True) for b in bands}

    mc0_a = {b: get_mc_with_fitted_psf(raw0[b], b, 0.0, 0, 0, noise_imgs[b], noisy, seed, keys0, False) for b in bands}
    mcp_a = {b: get_mc_with_fitted_psf(rawp[b], b, 0.0, 0, 0, noise_imgs[b], noisy, seed, ["noshear"], False) for b in bands}
    mcm_a = {b: get_mc_with_fitted_psf(rawm[b], b, 0.0, 0, 0, noise_imgs[b], noisy, seed, ["noshear"], False) for b in bands}

    arms = {
        "exact": eval_matched_arm(mc0_c, mcp_c, mcm_c, mc0_c, mcp_c, mcm_c, bands, bands, "1p", "1m", seed),
        "achrom_search": eval_matched_arm(mc0_a, mcp_a, mcm_a, mc0_c, mcp_c, mcm_c, bands, bands, "1p", "1m", seed),
    }
    return {"meta": task["meta"], "rot45": False, "arms": arms}


# ==============================================================================
# Statistical summarization with jackknife over physical scene units
# ==============================================================================

def _passes(d: dict | None, use_cuts: bool) -> bool:
    if d is None:
        return False
    if not use_cuts:
        return True
    return (d["s2n"] > 10.0) and (0.2 < d["T_ratio"] < 9.0)


def _unit_vectors(records: list[dict], arm: str, use_cuts: bool) -> tuple[np.ndarray, float]:
    rot45 = records[0].get("rot45", False)
    gkey = "g2" if rot45 else "g1"
    units: dict[int, list[dict]] = {}
    for idx, r in enumerate(records):
        uid = r["meta"].get("scene_id", idx)
        units.setdefault(uid, []).append(r["arms"][arm])

    rows = []
    n_flip_tm = 0
    n_both = 0
    for uid in sorted(units.keys()):
        v = np.zeros(10, dtype=np.float64)
        for a in units[uid]:
            if _passes(a["tp"], use_cuts):
                v[0] += a["tp"][gkey]; v[1] += 1
            if _passes(a["tm"], use_cuts):
                v[2] += a["tm"][gkey]; v[3] += 1
            if _passes(a["mp"], use_cuts):
                v[4] += a["mp"][gkey]; v[5] += 1
            if _passes(a["mm"], use_cuts):
                v[6] += a["mm"][gkey]; v[7] += 1
            if _passes(a["0"], use_cuts):
                v[8] += a["0"]["g1"]; v[9] += 1
            if _passes(a["tp"], use_cuts) and _passes(a["mp"], use_cuts):
                n_both += 1
                if a["tp"]["n_peaks"] != a["mp"]["n_peaks"]:
                    n_flip_tm += 1
        rows.append(v)
    return np.array(rows, dtype=np.float64), float(n_flip_tm / max(n_both, 1))


def _stats_from_tot(tot: np.ndarray) -> tuple[float, float, float]:
    dg = (tot[0] / max(tot[1], 1.0) - tot[2] / max(tot[3], 1.0)) / (2.0 * STEP)
    R = (tot[4] / max(tot[5], 1.0) - tot[6] / max(tot[7], 1.0)) / (2.0 * STEP)
    m_val = (dg / R - 1.0) * 1e3 if abs(R) > 1e-6 else np.nan
    c1_e4 = (tot[8] / max(tot[9], 1.0)) * 1e4
    return m_val, R, c1_e4


def summarize_suite_arms(records: list[dict], baseline: str, use_cuts: bool = False) -> dict:
    if not records:
        return {}
    arm_names = list(records[0]["arms"].keys())
    vecs = {}
    flips = {}
    for arm in arm_names:
        vecs[arm], flips[arm] = _unit_vectors(records, arm, use_cuts)

    out = {}
    for arm in arm_names:
        A = vecs[arm]
        if len(A) < 4:
            out[arm] = {"n_units": int(len(A)), "m": np.nan, "m_err": np.nan}
            continue
        tot = A.sum(axis=0)
        m_full, R_full, c1_full = _stats_from_tot(tot)
        n_grp = min(len(A), 50)
        splits = np.array_split(np.arange(len(A)), n_grp)
        jk_m, jk_c = [], []
        for sp in splits:
            mi, _, ci = _stats_from_tot(tot - A[sp].sum(axis=0))
            jk_m.append(mi)
            jk_c.append(ci)
        jk_m, jk_c = np.array(jk_m), np.array(jk_c)
        entry = {
            "n_units": int(len(A)),
            "n_obs": int(tot[9]),
            "m": float(m_full),
            "m_err": float(np.sqrt((n_grp - 1) / n_grp * np.sum((jk_m - jk_m.mean()) ** 2))),
            "R_tot": float(R_full),
            "c1_e4": float(c1_full),
            "c1_err_e4": float(np.sqrt((n_grp - 1) / n_grp * np.sum((jk_c - jk_c.mean()) ** 2))),
            "flip_tm_vs_mp": float(flips[arm]),
        }
        if arm != baseline:
            base = "drop_exact" if (arm.startswith("drop_") and "drop_exact" in arm_names) else baseline
            B = vecs[base]
            tb = B.sum(axis=0)
            mb_full, _, cb_full = _stats_from_tot(tb)
            jk_dm, jk_dc = [], []
            for sp in splits:
                ma_i, _, ca_i = _stats_from_tot(tot - A[sp].sum(axis=0))
                mb_i, _, cb_i = _stats_from_tot(tb - B[sp].sum(axis=0))
                jk_dm.append(ma_i - mb_i)
                jk_dc.append(ca_i - cb_i)
            jk_dm, jk_dc = np.array(jk_dm), np.array(jk_dc)
            entry["dm_vs_base"] = float(m_full - mb_full)
            entry["dm_err_vs_base"] = float(np.sqrt((n_grp - 1) / n_grp * np.sum((jk_dm - jk_dm.mean()) ** 2)))
            entry["dc1_e4_vs_base"] = float(c1_full - cb_full)
            entry["dc1_err_e4_vs_base"] = float(np.sqrt((n_grp - 1) / n_grp * np.sum((jk_dc - jk_dc.mean()) ** 2)))
        out[arm] = entry
    return out


# ==============================================================================
# Scene builders
# ==============================================================================

def build_continuous_synthetic_tasks(
    bands: list[str],
    err_band: str,
    dlnT_grid: list[float],
    de1_grid: list[float],
    n_pairs: int = 200,
    n_iso: int = 40,
    include_drop: bool = True,
    rot45: bool = False,
    seed: int = 1000,
) -> list[dict]:
    """Continuous-separation synthetic pair ensemble (sep ~ U(0.8, 2.0)\", random phase & angle)."""
    rng = np.random.RandomState(seed)
    tasks = []
    gr_p, rz_p = 0.73, 0.56

    # Isolated controls (2 rot = 90 deg)
    for i in range(n_iso):
        rmag = rng.uniform(21.5, 24.0)
        fr = 10.0 ** (-0.4 * (rmag - ZP_UJY))
        fg = fr * 10.0 ** (-0.4 * gr_p)
        fz = fr * 10.0 ** (+0.4 * rz_p)
        re = rng.uniform(0.25, 0.55)
        q = rng.uniform(0.5, 0.95)
        pa0 = rng.uniform(0.0, np.pi)
        dx0, dy0 = rng.uniform(-0.09, 0.09, size=2)
        for ri, dpa in enumerate((0.0, 0.5 * np.pi)):
            gals = [{
                "dx": dx0, "dy": dy0, "re": re, "n": 1.0, "q": q, "pa_rad": pa0 + dpa,
                "fr": fr, "fg": fg, "fz": fz, "gr": gr_p, "rz": rz_p,
            }]
            tasks.append({
                "gals": gals, "bands": bands, "err_band": err_band,
                "dlnT_grid": dlnT_grid, "de1_grid": de1_grid,
                "include_drop": include_drop, "rot45": rot45, "noisy": False,
                "seed": seed + len(tasks),
                "meta": {"group": "iso", "sep": 99.0, "scene_id": i},
            })

    # Continuous-separation pairs in [0.8, 2.0]" (2 rot = 0, 90 deg)
    for i in range(n_pairs):
        sep = rng.uniform(0.8, 2.0)
        rmag_p = rng.uniform(22.0, 23.8)
        dr = rng.uniform(-0.5, 1.5)
        fr_p = 10.0 ** (-0.4 * (rmag_p - ZP_UJY))
        fg_p = fr_p * 10.0 ** (-0.4 * gr_p)
        fz_p = fr_p * 10.0 ** (+0.4 * rz_p)
        fr_n = 10.0 ** (-0.4 * (rmag_p - dr - ZP_UJY))
        fg_n = fr_n * 10.0 ** (-0.4 * gr_p)
        fz_n = fr_n * 10.0 ** (+0.4 * rz_p)
        re_p, re_n = rng.uniform(0.25, 0.50), rng.uniform(0.25, 0.55)
        q_p, q_n = rng.uniform(0.55, 0.95), rng.uniform(0.55, 0.95)
        pa_p, pa_n = rng.uniform(0.0, np.pi), rng.uniform(0.0, np.pi)
        ang0 = rng.uniform(0.0, 2.0 * np.pi)
        grp = "p_lt12" if sep < 1.2 else "p_12_20"
        base_gals = [
            {"dx": 0.0, "dy": 0.0, "re": re_p, "n": 1.0, "q": q_p, "pa_rad": pa_p,
             "fr": fr_p, "fg": fg_p, "fz": fz_p, "gr": gr_p, "rz": rz_p},
            {"dx": sep * np.cos(ang0), "dy": sep * np.sin(ang0), "re": re_n, "n": 1.5,
             "q": q_n, "pa_rad": pa_n, "fr": fr_n, "fg": fg_n, "fz": fz_n, "gr": gr_p, "rz": rz_p},
        ]
        for ri, ang_deg in enumerate((0.0, 90.0)):
            tasks.append({
                "gals": rotate_scene(base_gals, ang_deg),
                "bands": bands, "err_band": err_band,
                "dlnT_grid": dlnT_grid, "de1_grid": de1_grid,
                "include_drop": include_drop, "rot45": rot45, "noisy": False,
                "seed": seed + len(tasks),
                "meta": {"group": grp, "sep": float(sep), "scene_id": 1000 + i},
            })
    return tasks


def load_euclid_q1_catalog(seed: int = 42) -> dict[str, list[dict]]:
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

    re_raw = df["sersic_re"].to_numpy(dtype=float)
    re_arc = re_raw * 0.1 if np.nanmedian(re_raw[np.isfinite(re_raw) & (re_raw > 0)]) > 1.5 else re_raw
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

    valid_p = (
        (df["mag_r"] >= 19.5) & (df["mag_r"] <= 24.5) &
        (df["mag_g"] < 26.5) & (df["mag_z"] < 26.0) &
        (df["re_arc"] <= 1.2) & np.isfinite(df["phz_median"])
    )
    idx_p = np.where(valid_p)[0]
    all_nbrs = tree.query_ball_point(xy[idx_p], r=4.5)

    fr_a = df["fr"].to_numpy(float)
    fg_a = df["fg"].to_numpy(float)
    fz_a = df["fz"].to_numpy(float)
    gr_a = df["gr"].to_numpy(float)
    rz_a = df["rz"].to_numpy(float)
    mr_a = df["mag_r"].to_numpy(float)
    mg_a = df["mag_g"].to_numpy(float)
    mz_a = df["mag_z"].to_numpy(float)
    re_a = df["re_arc"].to_numpy(float)
    n_a = df["n_ser"].to_numpy(float)
    q_a = df["q_ser"].to_numpy(float)
    pa_a = df["pa_rad"].to_numpy(float)

    def make_scene(pi: int, nlist: list[int], dmin: float, sid: int) -> dict:
        x0, y0 = xy[pi]
        gals = [{
            "dx": 0.0, "dy": 0.0, "re": float(re_a[pi]), "n": float(n_a[pi]),
            "q": float(q_a[pi]), "pa_rad": float(pa_a[pi]),
            "fr": float(max(fr_a[pi], 0.0)), "fg": float(max(fg_a[pi], 0.0)),
            "fz": float(max(fz_a[pi], 0.0)), "gr": float(gr_a[pi]), "rz": float(rz_a[pi]),
        }]
        for ni in nlist:
            if ni == pi:
                continue
            if mr_a[ni] > 26.0 and mg_a[ni] > 26.0 and mz_a[ni] > 26.0:
                continue
            gals.append({
                "dx": float(xy[ni, 0] - x0), "dy": float(xy[ni, 1] - y0),
                "re": float(min(re_a[ni], 2.0)), "n": float(n_a[ni]),
                "q": float(q_a[ni]), "pa_rad": float(pa_a[ni]),
                "fr": float(max(fr_a[ni], 0.0)), "fg": float(max(fg_a[ni], 0.0)),
                "fz": float(max(fz_a[ni], 0.0)), "gr": float(gr_a[ni]), "rz": float(rz_a[ni]),
            })
        return {
            "gals": gals,
            "meta": {
                "scene_id": sid, "dmin": float(dmin),
                "mag_r": float(mr_a[pi]), "gr": float(gr_a[pi]), "rz": float(rz_a[pi]),
                "n_gals": len(gals),
            },
        }

    pair_lt1, pair_1_2, iso_all = [], [], []
    n_tot = len(idx_p)
    for k, (pi, nlist) in enumerate(zip(idx_p, all_nbrs)):
        dmin = 99.0
        for ni in nlist:
            if ni == pi:
                continue
            if mr_a[ni] < 25.5 or mg_a[ni] < 25.5 or mz_a[ni] < 25.0:
                d = float(np.hypot(xy[ni, 0] - xy[pi, 0], xy[ni, 1] - xy[pi, 1]))
                if d < dmin:
                    dmin = d
        if dmin < 1.0:
            pair_lt1.append(make_scene(pi, nlist, dmin, k))
        elif dmin < 2.0:
            pair_1_2.append(make_scene(pi, nlist, dmin, k))
        elif dmin >= 4.0:
            iso_all.append(make_scene(pi, nlist, dmin, k))

    rng = np.random.RandomState(seed)
    iso_idx = rng.choice(len(iso_all), size=min(200, len(iso_all)), replace=False)
    return {
        "lt1": pair_lt1,
        "p1_2": pair_1_2,
        "iso": [iso_all[i] for i in iso_idx],
        "counts": {
            "total_valid": int(n_tot),
            "n_lt1": int(len(pair_lt1)),
            "n_1_2": int(len(pair_1_2)),
            "f_lt1": float(len(pair_lt1) / n_tot),
            "f_1_2": float(len(pair_1_2) / n_tot),
        },
    }


def rotate_scene(gals: list[dict], ang_deg: float) -> list[dict]:
    if abs(ang_deg) < 1e-9:
        return gals
    th = np.deg2rad(ang_deg)
    c, s = np.cos(th), np.sin(th)
    out = []
    for g in gals:
        ng = dict(g)
        ng["dx"] = g["dx"] * c - g["dy"] * s
        ng["dy"] = g["dx"] * s + g["dy"] * c
        ng["pa_rad"] = g["pa_rad"] + th
        out.append(ng)
    return out


def save_results(out_path: Path, results: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=str, default="validation/results/multiband_search_psf_errors.json")
    parser.add_argument(
        "--suite", type=str, required=True,
        choices=["1a", "1b", "2a_rz", "2a_rgz", "2a_rg", "2b_rg", "2b_rgz", "3"],
    )
    args = parser.parse_args()

    t0 = time.time()
    out_path = Path(args.out)
    results = json.load(open(out_path)) if out_path.exists() else {}

    q1 = load_euclid_q1_catalog(seed=42)
    results["q1_counts"] = q1["counts"]

    # --- SUITE 1a / 1b: Controlled continuous-separation synthetic ensemble ---
    if args.suite in ("1a", "1b"):
        s1 = results.setdefault("suite1_synth", {})
        cfgs = (
            [("rz", ["r", "z"], "z", True, False), ("rz_rot45", ["r", "z"], "z", False, True)]
            if args.suite == "1a"
            else [("rgz", ["r", "g", "z"], "z", True, False), ("rg", ["r", "g"], "g", True, False)]
        )
        dlnT_grid = [-0.20, -0.10, +0.10, +0.20]
        de1_grid = [+0.05, +0.08]
        for cname, bands, err_b, inc_drop, r45 in cfgs:
            ts = build_continuous_synthetic_tasks(
                bands, err_b, dlnT_grid, de1_grid, n_pairs=200, n_iso=40,
                include_drop=inc_drop, rot45=r45, seed=1000,
            )
            t1 = time.time()
            with Pool(args.workers) as pool:
                recs = pool.map(_eval_row3_scene, ts)
            sub = {
                "all_pairs": summarize_suite_arms([r for r in recs if r["meta"]["group"] != "iso"], "exact"),
                "p_lt12": summarize_suite_arms([r for r in recs if r["meta"]["group"] == "p_lt12"], "exact"),
                "p_12_20": summarize_suite_arms([r for r in recs if r["meta"]["group"] == "p_12_20"], "exact"),
                "iso": summarize_suite_arms([r for r in recs if r["meta"]["group"] == "iso"], "exact"),
            }
            s1[cname] = sub
            print(f"Suite 1 {cname}: {len(recs)} scenes in {time.time() - t1:.1f}s")
            for k in ("exact", "dt_-0.20", "dt_+0.20", "de1_+0.08", "drop_exact", "drop_dt_-0.20"):
                if k in sub["all_pairs"]:
                    v = sub["all_pairs"][k]
                    print(f"  all_pairs {k:13s}: m={v['m']:+6.2f}+-{v['m_err']:5.2f} dm={v.get('dm_vs_base',0):+6.2f}+-{v.get('dm_err_vs_base',0):5.2f} dc1={v.get('dc1_e4_vs_base',0):+6.2f}e-4")
            vi = sub["iso"]["dt_-0.20"]
            print(f"  iso dt_-0.20: dm={vi['dm_vs_base']:+.3f}+-{vi['dm_err_vs_base']:.3f}")

    # --- SUITE 2a: Real Euclid Q1 EDF-N Row 3 (REJECTED & CLIPPED) ---
    elif args.suite in ("2a_rz", "2a_rgz", "2a_rg"):
        s2a = results.setdefault("suite2a_q1_row3", {})
        cfg_map = {
            "2a_rz": ("rz_zerr", ["r", "z"], "z", [-0.15, -0.07, +0.07, +0.15], [+0.06], True),
            "2a_rgz": ("rgz_zerr", ["r", "g", "z"], "z", [-0.15, -0.07, +0.07, +0.15], [+0.06], True),
            "2a_rg": ("rg_gerr", ["r", "g"], "g", [-0.15, -0.07, +0.07, +0.15], [+0.06], True),
        }
        cname, bands, err_b, dlnT_g, de1_g, inc_drop = cfg_map[args.suite]
        ts = []
        # ALL 713 Q1 1-2" pairs x 2 rot (1,426 scenes) + ALL 166 <1" x 2 (332) + 150 iso x 2 (300)
        for grp, slist in [("p1_2", q1["p1_2"]), ("lt1", q1["lt1"]), ("iso", q1["iso"][:150])]:
            for s in slist:
                for ang in (0.0, 90.0):
                    ts.append({
                        "gals": rotate_scene(s["gals"], ang),
                        "bands": bands, "err_band": err_b,
                        "dlnT_grid": dlnT_g, "de1_grid": de1_g,
                        "include_drop": inc_drop, "rot45": False, "noisy": False,
                        "seed": 20000 + len(ts),
                        "meta": dict(s["meta"], group=grp, rot=ang),
                    })
        t1 = time.time()
        with Pool(args.workers) as pool:
            recs = pool.map(_eval_row3_scene, ts)
        sub = {}
        for grp in ("p1_2", "lt1", "iso"):
            sub[grp] = summarize_suite_arms([r for r in recs if r["meta"]["group"] == grp], "exact")
        sub["lt2_all"] = summarize_suite_arms([r for r in recs if r["meta"]["group"] in ("p1_2", "lt1")], "exact")
        s2a[cname] = sub
        print(f"Suite 2a {cname}: {len(recs)} scenes in {time.time() - t1:.1f}s")
        for k in ("exact", "dt_-0.15", "dt_-0.07", "dt_+0.07", "dt_+0.15", "de1_+0.06", "drop_exact", "drop_dt_-0.15", "drop_dt_+0.15", "drop_de1_+0.06"):
            if k in sub["p1_2"]:
                v = sub["p1_2"][k]
                print(f"  p1_2 {k:14s}: m={v['m']:+6.2f}+-{v['m_err']:5.2f} dm={v.get('dm_vs_base',0):+6.2f}+-{v.get('dm_err_vs_base',0):5.2f} dc1={v.get('dc1_e4_vs_base',0):+6.2f}+-{v.get('dc1_err_e4_vs_base',0):5.2f}e-4")

    # --- SUITE 2b: Tightened Row 2 (achromatic search PSF in Subaru g, 5,704 1-2" scenes!) ---
    elif args.suite in ("2b_rg", "2b_rgz"):
        s2b = results.setdefault("suite2b_q1_row2", {})
        cname, bands = ("rg", ["r", "g"]) if args.suite == "2b_rg" else ("rgz", ["r", "g", "z"])
        ts = []
        # ALL 713 1-2" pairs x 8 rotations = 5,704 scenes (~26x Run 17!)
        for i, s in enumerate(q1["p1_2"]):
            for ri, ang in enumerate((0.0, 22.5, 45.0, 67.5, 90.0, 112.5, 135.0, 157.5)):
                ts.append({
                    "gals": rotate_scene(s["gals"], ang),
                    "bands": bands, "noisy": False,
                    "seed": 50000 + 8 * i + ri,
                    "meta": dict(s["meta"], group="p1_2", rot=ang),
                })
        t1 = time.time()
        with Pool(args.workers) as pool:
            recs = pool.map(_eval_row2_scene, ts)
        sub = {
            "p1_2_all": summarize_suite_arms(recs, "exact"),
            "p1_2_blue": summarize_suite_arms([r for r in recs if r["meta"]["gr"] < 0.6], "exact"),
            "p1_2_mid": summarize_suite_arms([r for r in recs if 0.6 <= r["meta"]["gr"] < 0.9], "exact"),
            "p1_2_red": summarize_suite_arms([r for r in recs if r["meta"]["gr"] >= 0.9], "exact"),
        }
        s2b[cname] = sub
        v = sub["p1_2_all"]["achrom_search"]
        ve = sub["p1_2_all"]["exact"]
        print(f"Suite 2b {cname}: {len(recs)} scenes in {time.time() - t1:.1f}s")
        print(f"  p1_2_all: exact m={ve['m']:+.2f}+-{ve['m_err']:.2f}, achrom dm={v['dm_vs_base']:+.2f}+-{v['dm_err_vs_base']:.2f} (R={v['R_tot']:.3f})")
        for col in ("p1_2_blue", "p1_2_mid", "p1_2_red"):
            vc = sub[col]["achrom_search"]
            print(f"  {col:10s}: achrom dm={vc['dm_vs_base']:+.2f}+-{vc['dm_err_vs_base']:.2f} (n={vc['n_units']})")

    # --- SUITE 3: Paired-noise (fixnoise=True) verification with UNIONS cuts ---
    elif args.suite == "3":
        s3 = results.setdefault("suite3_noisy", {})
        for cname, bands, err_b in [("rz_noisy", ["r", "z"], "z"), ("rgz_noisy", ["r", "g", "z"], "z")]:
            ts = []
            for grp, slist, nmax in [("p1_2", q1["p1_2"], 250), ("iso", q1["iso"], 100)]:
                for s in slist[:nmax]:
                    for ang in (0.0, 90.0):
                        ts.append({
                            "gals": rotate_scene(s["gals"], ang),
                            "bands": bands, "err_band": err_b,
                            "dlnT_grid": [-0.15, +0.15], "de1_grid": [+0.06],
                            "include_drop": True, "rot45": False, "noisy": True,
                            "seed": 80000 + len(ts),
                            "meta": dict(s["meta"], group=grp, rot=ang),
                        })
            t1 = time.time()
            with Pool(args.workers) as pool:
                recs = pool.map(_eval_row3_scene, ts)
            s3[cname] = {
                "p1_2_cuts": summarize_suite_arms([r for r in recs if r["meta"]["group"] == "p1_2"], "exact", use_cuts=True),
                "iso_cuts": summarize_suite_arms([r for r in recs if r["meta"]["group"] == "iso"], "exact", use_cuts=True),
            }
            print(f"Suite 3 {cname}: {len(recs)} scenes in {time.time() - t1:.1f}s")
            for grp_k in ("p1_2_cuts", "iso_cuts"):
                for ak in ("exact", "dt_-0.15", "dt_+0.15", "de1_+0.06", "drop_dt_-0.15"):
                    v = s3[cname][grp_k][ak]
                    print(f"  {grp_k} {ak:13s}: m={v['m']:+6.2f}+-{v['m_err']:5.2f} dm={v.get('dm_vs_base',0):+6.2f}+-{v.get('dm_err_vs_base',0):5.2f} dc1={v.get('dc1_e4_vs_base',0):+6.2f}e-4")

    save_results(out_path, results)
    print(f"Saved {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
