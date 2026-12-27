"""Why do galaxies with a 1-3" neighbor read positive m in r-alone metadetection?

Forward-models real Euclid Q1 EDF-N galaxy environments (19.0 <= r <= 23.8 primaries,
sersic_re <= 1.2" to exclude bright-object stray light, with real r < 26 neighbours
at 0.3-6.0") through CFIS MegaCam r-band imaging (0.187"/pix, 0.70" Moffat PSF) and
ngmix metacalibration with per-image matched-filter detection and Voronoi uberseg.

Tests six concrete mechanisms for the +21 / +10 / +7 x 10^-3 positive m at
1-1.5" / 1.5-2" / 2-3" (total +3.8 +/- 0.9 x 10^-3) reported in
pando/unions/narcissus/unsheared-faint-pairs-and-m, plus the <1" (-) -> 1-2" (+)
sign flip for unsheared pairs and signal-dependent Poisson photon noise under
fixnoise=True:

  Suite 1 (Noiseless, 0/90 deg paired):
    1a. unsheared_uberseg  : shapes sheared, positions fixed, per-image uberseg
    1b. unsheared_noseg    : shapes sheared, positions fixed, NO uberseg (causal control)
    1c. cosheared_big      : shapes+positions sheared, 101x101 patch, per-image uberseg
    1d. cosheared_big_g01  : same with gamma=0.010 (nonlinearity check vs gamma=0.025)
    1e. cosheared_51       : same on 51x51 tile-centered stamp (survey-1 geometry)
    1f. cosheared_fixeddet : fixed noshear uberseg reused on 1p/1m (per-image vs fixed)
    1g. cosheared_fof4     : 4" FoF group boundary with unlinked 4-6" third neighbors

  Suite 2 (Paired-noise fixnoise=True, 0/90 deg x +/-noise):
    2a. noisy_gauss_big    : Gaussian sky noise, 101x101 patch, per-image uberseg
    2b. noisy_gauss_51     : Gaussian sky noise, 51x51 stamp (survey-1)
    2c. noisy_poisson_big  : Gaussian sky + signal-dependent Poisson photon noise
                             (weight=1/sigma_sky^2, stationary sky fixnoise=True)
    2d. rot45 null check   : 45/135 deg rotation, g2 shear, cross-component null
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

SCALE_R = 0.187  # CFHT MegaCam r [arcsec/pix]
STAMP_FIT = 51   # 9.537" fit stamp (ShapePipe / survey-1)
PATCH_BIG = 101  # 18.887" whole-sky patch
STEP = 0.01
GAMMA_TRUE = 0.025
GAMMA_SMALL = 0.010
ZP_UJY = 23.9

# CFIS MegaCam r depth and 5-exposure coadd photon gain (~2200 e-/uJy)
NOISE_R = 0.0077
EFF_GAIN_E_PER_UJY = 2200.0
FWHM_R = 0.70
BETA_PSF = 3.0

SNR_MIN = 10.0
TRATIO_MIN = 0.2
TRATIO_MAX = 9.0
SIGMA_SN = 0.26

DIST_BINS = [
    ("lt1", 0.30, 1.00),
    ("1_1p5", 1.00, 1.50),
    ("1p5_2", 1.50, 2.00),
    ("2_3", 2.00, 3.00),
    ("3_4", 3.00, 4.00),
    ("iso_bright", 5.00, 999.0),  # 19.0 <= r < 21.5
    ("iso_faint", 5.00, 999.0),   # 21.5 <= r <= 23.8
]


def _make_grid(n: int) -> tuple[np.ndarray, np.ndarray, float]:
    half = n / 2.0 - 0.5
    yy, xx = np.mgrid[0:n, 0:n]
    return (xx - half) * SCALE_R, (yy - half) * SCALE_R, half


_X51, _Y51, _H51 = _make_grid(STAMP_FIT)
_CROP_LO = (PATCH_BIG - STAMP_FIT) // 2
_CROP_HI = _CROP_LO + STAMP_FIT

_PSF_R = None
_PSF_51 = None
_PSF_BIG = None
_SCENES = None


def _init_worker(scenes: list[dict]):
    global _PSF_R, _PSF_51, _PSF_BIG, _SCENES
    _SCENES = scenes
    _PSF_R = galsim.Moffat(beta=BETA_PSF, fwhm=FWHM_R)
    _PSF_51 = _PSF_R.drawImage(nx=STAMP_FIT, ny=STAMP_FIT, scale=SCALE_R).array
    _PSF_BIG = _PSF_R.drawImage(nx=PATCH_BIG, ny=PATCH_BIG, scale=SCALE_R).array


def load_euclid_scenes(n_per_bin: int = 100, seed: int = 20261227) -> dict:
    """Load real Euclid Q1 EDF-N galaxies stratified by nearest r < 26 neighbor distance."""
    base = Path.home() / "data/public/euclid/q1"
    m = pq.read_table(base / "edfn_mer_morph.parquet").to_pandas()
    u = pq.read_table(base / "edfn_mer_ugrizYJH.parquet", columns=["object_id", "fr"]).to_pandas()

    df = m.merge(u, on="object_id", how="left")
    is_gal = (df["point_like_prob"] < 0.1) & np.isfinite(df["ra"]) & np.isfinite(df["dec"])
    df = df[is_gal].reset_index(drop=True)

    has_u = np.isfinite(df["fr"]) & (df["fr"] > 0)
    fr_m = df["flux_r_ext_megacam_templfit"].to_numpy(dtype=np.float64)
    fr = np.where(has_u, df["fr"].to_numpy(dtype=np.float64), np.where(np.isfinite(fr_m) & (fr_m > 0), fr_m, np.nan))
    valid = np.isfinite(fr) & (fr > 1e-4)
    df = df[valid].reset_index(drop=True)
    fr = fr[valid]

    mag_r = ZP_UJY - 2.5 * np.log10(fr)
    hlr = np.clip(np.nan_to_num(df["sersic_re"].to_numpy(dtype=np.float64), nan=0.25), 0.08, 1.2)
    n_ser = np.clip(np.nan_to_num(df["sersic_n"].to_numpy(dtype=np.float64), nan=1.0), 0.5, 4.0)
    q = np.clip(np.nan_to_num(df["sersic_q"].to_numpy(dtype=np.float64), nan=0.6), 0.20, 1.0)
    pa = np.nan_to_num(df["sersic_angle"].to_numpy(dtype=np.float64), nan=0.0)

    ra0 = float(np.median(df["ra"]))
    dec0 = float(np.median(df["dec"]))
    cosd = np.cos(np.deg2rad(dec0))
    x_arc = (df["ra"].to_numpy(dtype=np.float64) - ra0) * cosd * 3600.0
    y_arc = (df["dec"].to_numpy(dtype=np.float64) - dec0) * 3600.0

    # All r < 26 galaxies as potential neighbors (matching unsheared-faint-pairs-and-m)
    keep26 = mag_r < 26.0
    df = df[keep26].reset_index(drop=True)
    fr, mag_r, hlr, n_ser, q, pa, x_arc, y_arc = (
        arr[keep26] for arr in (fr, mag_r, hlr, n_ser, q, pa, x_arc, y_arc)
    )

    coords = np.column_stack([x_arc, y_arc])
    tree = cKDTree(coords)

    # Clean UNIONS primary selection: 19.0 <= r <= 23.8 (cleanly above S/N=10), re <= 1.2"
    pri_mask = (
        (mag_r >= 19.0)
        & (mag_r <= 23.8)
        & np.isfinite(df["sersic_re"])
        & (df["sersic_re"] >= 0.08)
        & (df["sersic_re"] <= 1.2)
    )
    pri_idx = np.where(pri_mask)[0]
    dists, _ = tree.query(coords[pri_idx], k=2)
    d_nn = dists[:, 1]

    census = {
        "n_pri_total": int(len(pri_idx)),
        "frac_lt1": float(np.mean(d_nn < 1.0)),
        "frac_1_1p5": float(np.mean((d_nn >= 1.0) & (d_nn < 1.5))),
        "frac_1p5_2": float(np.mean((d_nn >= 1.5) & (d_nn < 2.0))),
        "frac_2_3": float(np.mean((d_nn >= 2.0) & (d_nn < 3.0))),
        "frac_3_4": float(np.mean((d_nn >= 3.0) & (d_nn < 4.0))),
        "frac_gt4": float(np.mean(d_nn >= 4.0)),
        "frac_1_3": float(np.mean((d_nn >= 1.0) & (d_nn < 3.0))),
    }

    rng = np.random.default_rng(seed)
    nbr_lists = tree.query_ball_point(coords[pri_idx], r=6.0)

    bin_pools: dict[str, list[int]] = {b[0]: [] for b in DIST_BINS}
    for k, i in enumerate(pri_idx):
        d = float(d_nn[k])
        mr = float(mag_r[i])
        if 0.30 <= d < 1.00:
            bin_pools["lt1"].append(k)
        elif 1.00 <= d < 1.50:
            bin_pools["1_1p5"].append(k)
        elif 1.50 <= d < 2.00:
            bin_pools["1p5_2"].append(k)
        elif 2.00 <= d < 3.00:
            bin_pools["2_3"].append(k)
        elif 3.00 <= d < 4.00:
            bin_pools["3_4"].append(k)
        elif d >= 5.00:
            if mr < 21.5:
                bin_pools["iso_bright"].append(k)
            else:
                bin_pools["iso_faint"].append(k)

    scenes: list[dict] = []
    for bname, _, _ in DIST_BINS:
        pool = bin_pools[bname]
        chosen = rng.choice(pool, size=min(n_per_bin, len(pool)), replace=False)
        for k in chosen:
            i = pri_idx[k]
            nbrs = []
            for j in nbr_lists[k]:
                if j == i:
                    continue
                dx = float(x_arc[j] - x_arc[i])
                dy = float(y_arc[j] - y_arc[i])
                dj = float(np.hypot(dx, dy))
                if dj < 0.08 or dj > 6.0:
                    continue
                nbrs.append({
                    "dx": dx, "dy": dy, "d": dj,
                    "fr": float(fr[j]), "mag_r": float(mag_r[j]),
                    "hlr": float(hlr[j]), "n": float(n_ser[j]),
                    "q": float(q[j]), "pa": float(pa[j]),
                })
            scenes.append({
                "bin": bname,
                "d_nn": float(d_nn[k]),
                "pri": {
                    "fr": float(fr[i]), "mag_r": float(mag_r[i]),
                    "hlr": float(hlr[i]), "n": float(n_ser[i]),
                    "q": float(q[i]), "pa": float(pa[i]),
                },
                "nbrs": nbrs,
            })

    return {"census": census, "scenes": scenes}


def make_galsim_obj(rec: dict, rot_deg: float = 0.0) -> galsim.GSObject:
    g = galsim.Sersic(n=rec["n"], half_light_radius=rec["hlr"], flux=rec["fr"])
    if rec["q"] < 0.999:
        g = g.shear(q=rec["q"], beta=np.deg2rad(rec["pa"] + rot_deg) * galsim.radians)
    return g


def draw_scene(
    scene: dict,
    rot_deg: float,
    g1: float,
    g2: float,
    pos_mode: str,  # "cosheared", "unsheared_pos", "fof4"
    stamp_n: int,
) -> np.ndarray:
    pri = scene["pri"]
    obj_p = make_galsim_obj(pri, rot_deg=rot_deg)
    if g1 != 0.0 or g2 != 0.0:
        obj_p = obj_p.shear(g1=g1, g2=g2)

    objs = [obj_p]
    ang = np.deg2rad(rot_deg)
    ca, sa = np.cos(ang), np.sin(ang)

    for nb in scene["nbrs"]:
        if pos_mode != "fof4" and nb["d"] > 4.0:
            continue
        dx = ca * nb["dx"] - sa * nb["dy"]
        dy = sa * nb["dx"] + ca * nb["dy"]

        shear_pos = (pos_mode == "cosheared") or (pos_mode == "fof4" and nb["d"] <= 4.0)
        if shear_pos and (g1 != 0.0 or g2 != 0.0):
            norm = 1.0 / np.sqrt(1.0 - g1 * g1 - g2 * g2)
            dx_s = norm * ((1.0 + g1) * dx + g2 * dy)
            dy_s = norm * (g2 * dx + (1.0 - g1) * dy)
        else:
            dx_s, dy_s = dx, dy

        obj_n = make_galsim_obj(nb, rot_deg=rot_deg)
        if g1 != 0.0 or g2 != 0.0:
            obj_n = obj_n.shear(g1=g1, g2=g2)
        objs.append(obj_n.shift(dx=dx_s, dy=dy_s))

    return galsim.Convolve(galsim.Add(objs), _PSF_R).drawImage(
        nx=stamp_n, ny=stamp_n, scale=SCALE_R
    ).array


def detect_voronoi_mask(
    img51: np.ndarray,
    use_uberseg: bool = True,
    noisy: bool = False,
) -> tuple[np.ndarray | None, int, float, float]:
    """Per-image matched-filter peak detection and sub-pixel Voronoi uberseg on 51x51.

    Uses sqrt(2) noise scaling when fixnoise=True so isolated stamps have <1% false peaks.
    Returns (mask_bool or None if primary undetected, n_nbr_peaks, pri_x_arc, pri_y_arc).
    """
    if not use_uberseg:
        return np.ones((STAMP_FIT, STAMP_FIT), dtype=bool), 0, 0.0, 0.0

    sigma_pix = 1.6
    noise_scale = np.sqrt(2.0) if noisy else 1.0
    sig_eff = (noise_scale * NOISE_R) / np.sqrt(4.0 * np.pi * sigma_pix ** 2)
    smooth = gaussian_filter(img51, sigma=sigma_pix, mode="constant")
    thresh = (6.0 if noisy else 5.0) * sig_eff
    loc_max = (smooth == maximum_filter(smooth, size=5)) & (smooth >= thresh)
    py_idx, px_idx = np.where(loc_max)

    if len(py_idx) == 0:
        return None, 0, 0.0, 0.0

    ny, nx = smooth.shape
    px_list, py_list = [], []
    for y0, x0 in zip(py_idx, px_idx):
        y_lo, y_hi = max(0, y0 - 1), min(ny, y0 + 2)
        x_lo, x_hi = max(0, x0 - 1), min(nx, x0 + 2)
        patch = np.maximum(smooth[y_lo:y_hi, x_lo:x_hi], 0.0)
        tot = float(patch.sum())
        if tot > 0:
            yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
            cx_pix = float((xx * patch).sum() / tot)
            cy_pix = float((yy * patch).sum() / tot)
        else:
            cx_pix, cy_pix = float(x0), float(y0)
        px_list.append((cx_pix - _H51) * SCALE_R)
        py_list.append((cy_pix - _H51) * SCALE_R)

    px_arc = np.array(px_list, dtype=np.float64)
    py_arc = np.array(py_list, dtype=np.float64)
    dists0 = np.hypot(px_arc, py_arc)

    nearest = int(np.argmin(dists0))
    if dists0[nearest] > 0.75:
        # Primary was swallowed or undetected within 0.75"
        return None, len(px_arc), 0.0, 0.0

    pri_x, pri_y = float(px_arc[nearest]), float(py_arc[nearest])
    nbr_sel = np.arange(len(px_arc)) != nearest
    nbr_x, nbr_y = px_arc[nbr_sel], py_arc[nbr_sel]

    n_nbr = len(nbr_x)
    if n_nbr == 0:
        return np.ones((STAMP_FIT, STAMP_FIT), dtype=bool), 0, pri_x, pri_y

    d_pri = (_X51 - pri_x) ** 2 + (_Y51 - pri_y) ** 2
    d_nbr = np.min(
        (_X51[None, :, :] - nbr_x[:, None, None]) ** 2
        + (_Y51[None, :, :] - nbr_y[:, None, None]) ** 2,
        axis=0,
    )
    return (d_pri <= d_nbr), n_nbr, pri_x, pri_y


def fit_ngmix_gauss(
    img51: np.ndarray,
    psf_obs: ngmix.Observation,
    mask51: np.ndarray | None,
    rng: np.random.RandomState,
    cen_x_arc: float = 0.0,
    cen_y_arc: float = 0.0,
    noisy: bool = True,
) -> dict | None:
    if mask51 is None or not np.any(mask51):
        return None
    sig_w = NOISE_R if noisy else 1e-4 * NOISE_R
    wt = np.where(mask51, 1.0 / (sig_w ** 2), 0.0)
    jac = ngmix.DiagonalJacobian(
        row=_H51 + cen_y_arc / SCALE_R,
        col=_H51 + cen_x_arc / SCALE_R,
        scale=SCALE_R,
    )
    obs = ngmix.Observation(image=img51, weight=wt, jacobian=jac, psf=psf_obs)

    prior = ngmix.joint_prior.PriorSimpleSep(
        ngmix.priors.CenPrior(0.0, 0.0, SCALE_R, SCALE_R, rng=rng),
        ngmix.priors.GPriorBA(0.3, rng=rng),
        ngmix.priors.FlatPrior(-10.0, 1e6, rng=rng),
        ngmix.priors.FlatPrior(-1e4, 1e9, rng=rng),
    )

    try:
        b = ngmix.bootstrap.Bootstrapper(obs)
        b.fit_psfs("gauss", 0.25)
        b.fit_max("gauss", {"lm_pars": {"maxfev": 2000}}, prior=prior)
        res = b.get_max_fitter().get_result()
        if res["flags"] != 0 or res.get("nfev", 0) >= 1950:
            return None

        T_psf = float(obs.psf.meta["result"]["T"]) if "result" in obs.psf.meta else 0.25
        e1, e2 = float(res["g"][0]), float(res["g"][1])
        T = float(res["T"])
        snr = float(res["s2n"]) * (sig_w / NOISE_R)
        gcov = res.get("g_cov", None)
        if gcov is not None:
            e_err2 = 0.5 * float(gcov[0, 0] + gcov[1, 1]) * ((NOISE_R / sig_w) ** 2)
        else:
            pcov = res.get("pars_cov", None)
            e_err2 = 0.5 * float(pcov[2, 2] + pcov[3, 3]) * ((NOISE_R / sig_w) ** 2) if pcov is not None else 0.0
        if not (np.isfinite(e1) and np.isfinite(e2) and np.isfinite(T) and np.isfinite(snr) and T_psf > 0):
            return None
        if abs(e1) > 0.95 or abs(e2) > 0.95:
            return None

        tratio = T / T_psf
        passed = (snr > SNR_MIN) and (tratio > TRATIO_MIN) and (tratio <= TRATIO_MAX)
        w_shape = 1.0 / (max(e_err2, 0.0) + SIGMA_SN ** 2)
        return {
            "e1": e1, "e2": e2, "T": T, "tratio": tratio,
            "snr": snr, "w": float(w_shape), "passed": bool(passed),
        }
    except Exception:
        return None


def _crop51(arr: np.ndarray) -> np.ndarray:
    ny, nx = arr.shape
    if ny == STAMP_FIT and nx == STAMP_FIT:
        return arr
    cy, cx = ny // 2, nx // 2
    h = STAMP_FIT // 2
    return arr[cy - h : cy + h + 1, cx - h : cx + h + 1]


def run_mcal_variants(
    img: np.ndarray,
    psf_im: np.ndarray,
    noise_im: np.ndarray | None,
    variants: list[tuple[str, bool, bool]],  # (label, use_uberseg, per_image_det)
    rng: np.random.RandomState,
    types: tuple[str, ...] = ("noshear", "1p", "1m"),
    fixnoise: bool = False,
) -> dict[str, dict[str, dict | None]]:
    """Run ngmix.metacal ONCE on img, then evaluate one or more (uberseg, per_det) variants."""
    n = img.shape[0]
    half = n / 2.0 - 0.5
    sig_w = NOISE_R if fixnoise else 1e-4 * NOISE_R
    jac = ngmix.DiagonalJacobian(row=half, col=half, scale=SCALE_R)
    psf_obs = ngmix.Observation(image=psf_im, jacobian=jac)
    obs = ngmix.Observation(
        image=img,
        weight=np.ones_like(img) / (sig_w ** 2),
        jacobian=jac,
        psf=psf_obs,
        noise=noise_im,
    )

    mcal = ngmix.metacal.get_all_metacal(
        obs, step=STEP, psf="gauss", fixnoise=fixnoise, rng=rng, types=list(types),
    )

    # Pre-crop images & detect per-image Voronoi masks once
    im_crop = {t: _crop51(mcal[t].image) for t in types}
    det_cache = {}
    need_ub = any(ub for _, ub, _ in variants)
    if need_ub:
        for t in types:
            det_cache[t] = detect_voronoi_mask(im_crop[t], use_uberseg=True, noisy=fixnoise)

    results: dict[str, dict[str, dict | None]] = {}
    for label, use_ub, per_det in variants:
        out_v: dict[str, dict | None] = {}
        for t in types:
            if not use_ub:
                mask_t, n_nbr, cx, cy = np.ones((STAMP_FIT, STAMP_FIT), dtype=bool), 0, 0.0, 0.0
            elif per_det:
                mask_t, n_nbr, cx, cy = det_cache[t]
            else:
                mask_t, n_nbr, cx, cy = det_cache["noshear"]
            res = fit_ngmix_gauss(
                im_crop[t], mcal[t].psf, mask_t, rng=rng, cen_x_arc=cx, cen_y_arc=cy, noisy=fixnoise
            )
            if res is not None:
                res["n_nbr_det"] = n_nbr
            out_v[t] = res
        results[label] = out_v
    return results


def _eval_scene_suite1(idx: int) -> dict:
    """Suite 1: Noiseless 0/90 deg paired runs (reusing drawn 101x101 images across variants!)."""
    scene = _SCENES[idx]
    rng = np.random.RandomState(20261227 + idx * 31)
    keys = [
        "unsheared_uberseg", "unsheared_noseg",
        "cosheared_big", "cosheared_noseg", "cosheared_51", "cosheared_fixeddet",
        "cosheared_big_g01", "cosheared_fof4",
    ]
    out = {"idx": idx, "bin": scene["bin"], "d_nn": scene["d_nn"], "mag_r": scene["pri"]["mag_r"],
           "res": {k: [] for k in keys}}

    for rot_deg in (0.0, 90.0):
        for sgn, g1 in ((+1, +GAMMA_TRUE), (-1, -GAMMA_TRUE)):
            # 1a + 1b: unsheared_pos (uberseg + no-uberseg from ONE drawn image & ONE metacal call!)
            im_u = draw_scene(scene, rot_deg=rot_deg, g1=g1, g2=0.0, pos_mode="unsheared_pos", stamp_n=PATCH_BIG)
            vu = run_mcal_variants(
                im_u, _PSF_BIG, None,
                [("unsheared_uberseg", True, True), ("unsheared_noseg", False, True)],
                rng=rng, fixnoise=False,
            )
            for k in ("unsheared_uberseg", "unsheared_noseg"):
                out["res"][k].append({"rot": rot_deg, "sgn": sgn, "mc": vu[k]})

            # 1c + 1f + cosheared_noseg from ONE drawn image & ONE metacal call!
            im_c = draw_scene(scene, rot_deg=rot_deg, g1=g1, g2=0.0, pos_mode="cosheared", stamp_n=PATCH_BIG)
            vc = run_mcal_variants(
                im_c, _PSF_BIG, None,
                [("cosheared_big", True, True), ("cosheared_noseg", False, True), ("cosheared_fixeddet", True, False)],
                rng=rng, fixnoise=False,
            )
            for k in ("cosheared_big", "cosheared_noseg", "cosheared_fixeddet"):
                out["res"][k].append({"rot": rot_deg, "sgn": sgn, "mc": vc[k]})

            # 1e: cosheared_51 (reuse exact 51x51 crop of im_c!)
            im_c51 = im_c[_CROP_LO:_CROP_HI, _CROP_LO:_CROP_HI]
            v51 = run_mcal_variants(
                im_c51, _PSF_51, None, [("cosheared_51", True, True)], rng=rng, fixnoise=False,
            )
            out["res"]["cosheared_51"].append({"rot": rot_deg, "sgn": sgn, "mc": v51["cosheared_51"]})

            # 1g: cosheared_fof4 (4" FoF group boundary)
            im_f = draw_scene(scene, rot_deg=rot_deg, g1=g1, g2=0.0, pos_mode="fof4", stamp_n=PATCH_BIG)
            vf = run_mcal_variants(
                im_f, _PSF_BIG, None, [("cosheared_fof4", True, True)], rng=rng, fixnoise=False,
            )
            out["res"]["cosheared_fof4"].append({"rot": rot_deg, "sgn": sgn, "mc": vf["cosheared_fof4"]})

        # 1d: small-shear nonlinearity check (gamma = +-0.01)
        for sgn, g1 in ((+1, +GAMMA_SMALL), (-1, -GAMMA_SMALL)):
            im_s = draw_scene(scene, rot_deg=rot_deg, g1=g1, g2=0.0, pos_mode="cosheared", stamp_n=PATCH_BIG)
            vs = run_mcal_variants(
                im_s, _PSF_BIG, None, [("cosheared_big_g01", True, True)], rng=rng, fixnoise=False,
            )
            out["res"]["cosheared_big_g01"].append({"rot": rot_deg, "sgn": sgn, "mc": vs["cosheared_big_g01"]})

    return out


def _eval_scene_suite2(args_tuple: tuple[int, int]) -> dict:
    """Suite 2: Paired-noise (0/90 deg x +/-noise) with fixnoise=True."""
    idx, seed_base = args_tuple
    scene = _SCENES[idx]
    rng = np.random.default_rng(seed_base + idx * 1009)
    out = {
        "idx": idx, "bin": scene["bin"], "d_nn": scene["d_nn"], "mag_r": scene["pri"]["mag_r"],
        "res": {"noisy_gauss_big": [], "noisy_gauss_51": [], "noisy_poisson_big": []},
    }

    for rot_deg in (0.0, 90.0):
        u_sky = rng.standard_normal((PATCH_BIG, PATCH_BIG))
        u_fix = rng.standard_normal((PATCH_BIG, PATCH_BIG))
        u_src = rng.standard_normal((PATCH_BIG, PATCH_BIG))

        im_clean = {
            +1: draw_scene(scene, rot_deg=rot_deg, g1=+GAMMA_TRUE, g2=0.0, pos_mode="cosheared", stamp_n=PATCH_BIG),
            -1: draw_scene(scene, rot_deg=rot_deg, g1=-GAMMA_TRUE, g2=0.0, pos_mode="cosheared", stamp_n=PATCH_BIG),
        }

        for n_sgn in (+1.0, -1.0):
            sky_big = (n_sgn * NOISE_R) * u_sky
            fix_big = (n_sgn * NOISE_R) * u_fix
            sky_51 = sky_big[_CROP_LO:_CROP_HI, _CROP_LO:_CROP_HI]
            fix_51 = fix_big[_CROP_LO:_CROP_HI, _CROP_LO:_CROP_HI]

            for sgn in (+1, -1):
                clean_b = im_clean[sgn]
                clean_51 = clean_b[_CROP_LO:_CROP_HI, _CROP_LO:_CROP_HI]
                seed_i = seed_base + idx * 1009 + int(rot_deg) * 7 + (0 if n_sgn > 0 else 3)

                v_gb = run_mcal_variants(
                    clean_b + sky_big, _PSF_BIG, fix_big, [("g", True, True)],
                    rng=np.random.RandomState(seed_i), fixnoise=True,
                )["g"]
                out["res"]["noisy_gauss_big"].append({"rot": rot_deg, "nsgn": n_sgn, "sgn": sgn, "mc": v_gb})

                v_51 = run_mcal_variants(
                    clean_51 + sky_51, _PSF_51, fix_51, [("g", True, True)],
                    rng=np.random.RandomState(seed_i), fixnoise=True,
                )["g"]
                out["res"]["noisy_gauss_51"].append({"rot": rot_deg, "nsgn": n_sgn, "sgn": sgn, "mc": v_51})

                sig_phot = np.sqrt(np.maximum(clean_b, 0.0) / EFF_GAIN_E_PER_UJY)
                src_big = (n_sgn * sig_phot) * u_src
                v_pb = run_mcal_variants(
                    clean_b + sky_big + src_big, _PSF_BIG, fix_big, [("g", True, True)],
                    rng=np.random.RandomState(seed_i), fixnoise=True,
                )["g"]
                out["res"]["noisy_poisson_big"].append({"rot": rot_deg, "nsgn": n_sgn, "sgn": sgn, "mc": v_pb})

    return out


def _eval_scene_rot45(idx: int) -> dict:
    scene = _SCENES[idx]
    rng = np.random.RandomState(20261227 + idx * 45)
    rows = []
    for rot_deg in (45.0, 135.0):
        for sgn, g2 in ((+1, +GAMMA_TRUE), (-1, -GAMMA_TRUE)):
            im = draw_scene(scene, rot_deg=rot_deg, g1=0.0, g2=g2, pos_mode="cosheared", stamp_n=PATCH_BIG)
            v = run_mcal_variants(
                im, _PSF_BIG, None, [("r", True, True)],
                rng=rng, types=("noshear", "2p", "2m"), fixnoise=False,
            )["r"]
            rows.append({"rot": rot_deg, "sgn": sgn, "mc": v})
    return {"idx": idx, "bin": scene["bin"], "d_nn": scene["d_nn"], "rows": rows}


def aggregate_m(
    records: list[dict],
    key: str,
    gamma: float,
    weighted: bool = False,
    apply_cuts: bool = True,
    matched_only: bool = False,
    comp: int = 1,
) -> dict:
    """Compute metadetection m = (dg / (2*gamma)) / R - 1 with per-scene delete-one jackknife SE.

    When matched_only=True, uses scenes where ALL rows (+g/-g, 0/90) passed noshear, 1p, 1m
    and computes R_gam (response without selection shot noise); when matched_only=False,
    computes the full per-image metadetection R_tot = R_gam + R_sel.
    """
    ek = f"e{comp}"
    kp = f"{comp}p"
    km = f"{comp}m"
    n_sc = len(records)

    we_ns_p = np.zeros(n_sc); w_ns_p = np.zeros(n_sc)
    we_ns_m = np.zeros(n_sc); w_ns_m = np.zeros(n_sc)
    we_1p = np.zeros(n_sc); w_1p = np.zeros(n_sc)
    we_1m = np.zeros(n_sc); w_1m = np.zeros(n_sc)
    r_gam_sum = np.zeros(n_sc); r_gam_w = np.zeros(n_sc)
    n_pass_ns = 0
    n_deblended = 0

    for i, rec in enumerate(records):
        rows = rec["res"][key] if "res" in rec else rec["rows"]
        if matched_only:
            # Require every row in the scene to have valid noshear, 1p, 1m passing cuts
            ok_all = True
            for row in rows:
                mc = row["mc"]
                for tk in ("noshear", kp, km):
                    obj = mc.get(tk)
                    if obj is None or (apply_cuts and not obj["passed"]):
                        ok_all = False
                        break
                if not ok_all:
                    break
            if not ok_all:
                continue

        for row in rows:
            mc = row["mc"]
            sgn = row["sgn"]
            ns, p, m = mc.get("noshear"), mc.get(kp), mc.get(km)

            if ns is not None and (ns["passed"] or not apply_cuts):
                w = ns["w"] if weighted else 1.0
                if sgn > 0:
                    we_ns_p[i] += w * ns[ek]; w_ns_p[i] += w
                else:
                    we_ns_m[i] += w * ns[ek]; w_ns_m[i] += w
                n_pass_ns += 1
                if ns.get("n_nbr_det", 0) > 0:
                    n_deblended += 1
                if p is not None and m is not None:
                    r_gam_sum[i] += w * (p[ek] - m[ek]) / (2.0 * STEP)
                    r_gam_w[i] += w

            if p is not None and (p["passed"] or not apply_cuts):
                w = p["w"] if weighted else 1.0
                we_1p[i] += w * p[ek]; w_1p[i] += w

            if m is not None and (m["passed"] or not apply_cuts):
                w = m["w"] if weighted else 1.0
                we_1m[i] += w * m[ek]; w_1m[i] += w

    def _calc(mask: np.ndarray) -> tuple[float, float, float, float]:
        wp, wm, w1p, w1m = w_ns_p[mask].sum(), w_ns_m[mask].sum(), w_1p[mask].sum(), w_1m[mask].sum()
        if wp <= 0 or wm <= 0 or w1p <= 0 or w1m <= 0:
            return np.nan, np.nan, np.nan, np.nan
        de = 0.5 * (we_ns_p[mask].sum() / wp - we_ns_m[mask].sum() / wm) / gamma
        rtot = (we_1p[mask].sum() / w1p - we_1m[mask].sum() / w1m) / (2.0 * STEP)
        rgam = r_gam_sum[mask].sum() / max(r_gam_w[mask].sum(), 1e-12)
        # Always divide by rtot so weight response R_w is included when weighted=True
        # (and for matched_only=True with weighted=False, rtot == rgam identically!)
        m_val = (de / rtot - 1.0) * 1e3 if abs(rtot) > 1e-6 else np.nan
        return m_val, rtot, rgam, de

    all_mask = np.ones(n_sc, dtype=bool)
    m_all, r_tot, r_gam, de_all = _calc(all_mask)

    active = (w_ns_p + w_ns_m + w_1p + w_1m) > 0
    act_idx = np.where(active)[0]
    n_act = len(act_idx)
    if n_act >= 5:
        jk_m = np.empty(n_act)
        for k, drop in enumerate(act_idx):
            mk = all_mask.copy(); mk[drop] = False
            jk_m[k], _, _, _ = _calc(mk)
        ok = np.isfinite(jk_m)
        se_m = float(np.sqrt((ok.sum() - 1) / max(ok.sum(), 1) * np.sum((jk_m[ok] - np.mean(jk_m[ok])) ** 2)))
    else:
        se_m = np.nan

    return {
        "m_1e3": float(m_all),
        "se_m_1e3": float(se_m),
        "R_tot": float(r_tot),
        "R_gam": float(r_gam),
        "R_sel": float(r_tot - r_gam),
        "dg_dgamma": float(de_all),
        "n_scenes_active": int(n_act),
        "f_deblended": float(n_deblended / max(n_pass_ns, 1)),
    }


def paired_diff_m(
    records: list[dict],
    key_a: str,
    key_b: str,
    gamma: float,
    weighted: bool = False,
    matched_only: bool = True,
) -> dict:
    """Paired delete-one jackknife difference m(key_a) - m(key_b) on identical scenes."""
    n_sc = len(records)

    def _vecs(key: str):
        we_p = np.zeros(n_sc); w_p = np.zeros(n_sc)
        we_m = np.zeros(n_sc); w_m = np.zeros(n_sc)
        we_1p = np.zeros(n_sc); w_1p = np.zeros(n_sc)
        we_1m = np.zeros(n_sc); w_1m = np.zeros(n_sc)
        rg_s = np.zeros(n_sc); rg_w = np.zeros(n_sc)
        for i, rec in enumerate(records):
            rows = rec["res"][key]
            if matched_only:
                if not all(
                    all(row["mc"].get(tk) is not None and row["mc"][tk]["passed"] for tk in ("noshear", "1p", "1m"))
                    for row in rows
                ):
                    continue
            for row in rows:
                mc, sgn = row["mc"], row["sgn"]
                ns, p, m = mc.get("noshear"), mc.get("1p"), mc.get("1m")
                if ns is not None and ns["passed"]:
                    w = ns["w"] if weighted else 1.0
                    if sgn > 0:
                        we_p[i] += w * ns["e1"]; w_p[i] += w
                    else:
                        we_m[i] += w * ns["e1"]; w_m[i] += w
                    if p is not None and m is not None:
                        rg_s[i] += w * (p["e1"] - m["e1"]) / (2.0 * STEP); rg_w[i] += w
                if p is not None and p["passed"]:
                    w = p["w"] if weighted else 1.0
                    we_1p[i] += w * p["e1"]; w_1p[i] += w
                if m is not None and m["passed"]:
                    w = m["w"] if weighted else 1.0
                    we_1m[i] += w * m["e1"]; w_1m[i] += w
        return we_p, w_p, we_m, w_m, we_1p, w_1p, we_1m, w_1m, rg_s, rg_w

    va, vb = _vecs(key_a), _vecs(key_b)

    def _m_from(v, mask):
        wp, wm, w1p, w1m = v[1][mask].sum(), v[3][mask].sum(), v[5][mask].sum(), v[7][mask].sum()
        if wp <= 0 or wm <= 0 or w1p <= 0 or w1m <= 0:
            return np.nan
        de = 0.5 * (v[0][mask].sum() / wp - v[2][mask].sum() / wm) / gamma
        rt = (v[4][mask].sum() / w1p - v[6][mask].sum() / w1m) / (2.0 * STEP)
        return (de / rt - 1.0) * 1e3 if abs(rt) > 1e-6 else np.nan

    all_m = np.ones(n_sc, dtype=bool)
    dm_all = _m_from(va, all_m) - _m_from(vb, all_m)
    active = (va[1] + va[3] + vb[1] + vb[3]) > 0
    act_idx = np.where(active)[0]
    jk = np.empty(len(act_idx))
    for k, drop in enumerate(act_idx):
        mk = all_m.copy(); mk[drop] = False
        jk[k] = _m_from(va, mk) - _m_from(vb, mk)
    ok = np.isfinite(jk)
    se = float(np.sqrt((ok.sum() - 1) / max(ok.sum(), 1) * np.sum((jk[ok] - np.mean(jk[ok])) ** 2)))
    return {"dm_1e3": float(dm_all), "se_dm_1e3": float(se)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-bin", type=int, default=120)
    ap.add_argument("--n-noisy", type=int, default=80)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=str, default="validation/results/neighbor_1_3_bias.json")
    args = ap.parse_args()

    t0 = time.time()
    print(f"Loading Euclid Q1 EDF-N scenes (n_per_bin={args.n_per_bin})...", flush=True)
    data = load_euclid_scenes(n_per_bin=args.n_per_bin)
    scenes, census = data["scenes"], data["census"]
    print(f"Loaded {len(scenes)} stratified scenes from {census['n_pri_total']} primaries.", flush=True)

    print(f"Running Suite 1 (noiseless, {len(scenes)} scenes, {args.workers} workers)...", flush=True)
    t1 = time.time()
    with Pool(args.workers, initializer=_init_worker, initargs=(scenes,)) as pool:
        res1 = pool.map(_eval_scene_suite1, range(len(scenes)))
    print(f"Suite 1 done in {time.time() - t1:.1f}s.", flush=True)

    noisy_idx, cnt = [], {b[0]: 0 for b in DIST_BINS}
    for i, sc in enumerate(scenes):
        if cnt[sc["bin"]] < args.n_noisy:
            noisy_idx.append(i); cnt[sc["bin"]] += 1

    print(f"Running Suite 2 (paired-noise fixnoise=True, {len(noisy_idx)} scenes, {args.workers} workers)...", flush=True)
    t2 = time.time()
    with Pool(args.workers, initializer=_init_worker, initargs=(scenes,)) as pool:
        res2 = pool.map(_eval_scene_suite2, [(i, 20261227) for i in noisy_idx])
    print(f"Suite 2 done in {time.time() - t2:.1f}s.", flush=True)

    rot45_idx, c45 = [], {"1_1p5": 0, "1p5_2": 0, "2_3": 0}
    for i, sc in enumerate(scenes):
        if sc["bin"] in c45 and c45[sc["bin"]] < 40:
            rot45_idx.append(i); c45[sc["bin"]] += 1
    with Pool(args.workers, initializer=_init_worker, initargs=(scenes,)) as pool:
        res45 = pool.map(_eval_scene_rot45, rot45_idx)

    summary = {"census": census, "suite1": {}, "suite1_paired_diffs": {}, "suite2": {}, "suite2_paired_diffs": {}, "rot45": {}}
    s1_keys = [
        ("unsheared_uberseg", GAMMA_TRUE),
        ("unsheared_noseg", GAMMA_TRUE),
        ("cosheared_big", GAMMA_TRUE),
        ("cosheared_noseg", GAMMA_TRUE),
        ("cosheared_big_g01", GAMMA_SMALL),
        ("cosheared_51", GAMMA_TRUE),
        ("cosheared_fixeddet", GAMMA_TRUE),
        ("cosheared_fof4", GAMMA_TRUE),
    ]

    print("\n=== SUITE 1: NOISELESS m (10^-3, matched unweighted — exact R_tot=R_gam) ===", flush=True)
    for key, gam in s1_keys:
        summary["suite1"][key] = {"matched_w": {}, "matched_u": {}, "full_u": {}}
        parts = []
        for bname, _, _ in DIST_BINS:
            sub = [r for r in res1 if r["bin"] == bname]
            rmw = aggregate_m(sub, key, gam, weighted=True, apply_cuts=True, matched_only=True)
            rmu = aggregate_m(sub, key, gam, weighted=False, apply_cuts=True, matched_only=True)
            rfu = aggregate_m(sub, key, gam, weighted=False, apply_cuts=True, matched_only=False)
            summary["suite1"][key]["matched_w"][bname] = rmw
            summary["suite1"][key]["matched_u"][bname] = rmu
            summary["suite1"][key]["full_u"][bname] = rfu
            parts.append(f"{bname}:{rmu['m_1e3']:+6.1f}±{rmu['se_m_1e3']:.1f}")
        print(f"  {key:19s} | " + " | ".join(parts), flush=True)

    # Deblended vs merged split on 0.3-3" pairs (using cosheared_big noshear n_nbr_det)
    summary["deblend_split"] = {}
    for split_name, cond in [
        ("merged_lt2", lambda r: r["bin"] in ("lt1", "1_1p5", "1p5_2") and all(
            (row["mc"]["noshear"] is not None and row["mc"]["noshear"].get("n_nbr_det", 0) == 0)
            for row in r["res"]["cosheared_big"]
        )),
        ("deblended_1_2", lambda r: r["bin"] in ("1_1p5", "1p5_2") and all(
            (row["mc"]["noshear"] is not None and row["mc"]["noshear"].get("n_nbr_det", 0) >= 1)
            for row in r["res"]["cosheared_big"]
        )),
        ("deblended_2_3", lambda r: r["bin"] == "2_3" and all(
            (row["mc"]["noshear"] is not None and row["mc"]["noshear"].get("n_nbr_det", 0) >= 1)
            for row in r["res"]["cosheared_big"]
        )),
    ]:
        sub = [r for r in res1 if cond(r)]
        summary["deblend_split"][split_name] = {
            k: aggregate_m(sub, k, GAMMA_TRUE, weighted=False, apply_cuts=True, matched_only=True)
            for k in ("unsheared_uberseg", "unsheared_noseg", "cosheared_big", "cosheared_noseg", "cosheared_fixeddet")
        }
        s = summary["deblend_split"][split_name]
        print(f"  SPLIT {split_name:14s} (n={len(sub):3d}) | "
              f"unsh_ub:{s['unsheared_uberseg']['m_1e3']:+6.1f}±{s['unsheared_uberseg']['se_m_1e3']:.1f} | "
              f"unsh_no:{s['unsheared_noseg']['m_1e3']:+6.1f}±{s['unsheared_noseg']['se_m_1e3']:.1f} | "
              f"cosh_ub:{s['cosheared_big']['m_1e3']:+6.1f}±{s['cosheared_big']['se_m_1e3']:.1f} | "
              f"cosh_no:{s['cosheared_noseg']['m_1e3']:+6.1f}±{s['cosheared_noseg']['se_m_1e3']:.1f} | "
              f"fixed:{s['cosheared_fixeddet']['m_1e3']:+6.1f}±{s['cosheared_fixeddet']['se_m_1e3']:.1f}", flush=True)

    for pname, ka, kb in [
        ("stamp51_minus_big", "cosheared_51", "cosheared_big"),
        ("fof4_minus_big", "cosheared_fof4", "cosheared_big"),
        ("fixeddet_minus_perdet", "cosheared_fixeddet", "cosheared_big"),
    ]:
        summary["suite1_paired_diffs"][pname] = {}
        parts = []
        for bname, _, _ in DIST_BINS:
            sub = [r for r in res1 if r["bin"] == bname]
            d = paired_diff_m(sub, ka, kb, GAMMA_TRUE, weighted=False, matched_only=True)
            summary["suite1_paired_diffs"][pname][bname] = d
            parts.append(f"{bname}:{d['dm_1e3']:+5.2f}±{d['se_dm_1e3']:.2f}")
        print(f"  DIFF {pname:17s}| " + " | ".join(parts), flush=True)

    print("\n=== SUITE 2: PAIRED-NOISE (fixnoise=True) m (10^-3, matched R_gam, UNIONS shape-weighted) ===", flush=True)
    for key in ("noisy_gauss_big", "noisy_gauss_51", "noisy_poisson_big"):
        summary["suite2"][key] = {"matched_w": {}, "matched_u": {}, "full_w": {}}
        parts = []
        for bname, _, _ in DIST_BINS:
            sub = [r for r in res2 if r["bin"] == bname]
            rmw = aggregate_m(sub, key, GAMMA_TRUE, weighted=True, apply_cuts=True, matched_only=True)
            rmu = aggregate_m(sub, key, GAMMA_TRUE, weighted=False, apply_cuts=True, matched_only=True)
            rfw = aggregate_m(sub, key, GAMMA_TRUE, weighted=True, apply_cuts=True, matched_only=False)
            summary["suite2"][key]["matched_w"][bname] = rmw
            summary["suite2"][key]["matched_u"][bname] = rmu
            summary["suite2"][key]["full_w"][bname] = rfw
            parts.append(f"{bname}:{rmw['m_1e3']:+6.1f}±{rmw['se_m_1e3']:.1f}(deb={rmw['f_deblended']:.2f})")
        print(f"  {key:19s} | " + " | ".join(parts), flush=True)

    for pname, ka, kb in [
        ("noisy_51_minus_big", "noisy_gauss_51", "noisy_gauss_big"),
        ("poisson_minus_gauss", "noisy_poisson_big", "noisy_gauss_big"),
    ]:
        summary["suite2_paired_diffs"][pname] = {}
        parts = []
        for bname, _, _ in DIST_BINS:
            sub = [r for r in res2 if r["bin"] == bname]
            d = paired_diff_m(sub, ka, kb, GAMMA_TRUE, weighted=True, matched_only=True)
            summary["suite2_paired_diffs"][pname][bname] = d
            parts.append(f"{bname}:{d['dm_1e3']:+5.2f}±{d['se_dm_1e3']:.2f}")
        print(f"  DIFF {pname:17s}| " + " | ".join(parts), flush=True)

    summary["rot45"]["m2_1_3_matched"] = aggregate_m(res45, "rows", GAMMA_TRUE, weighted=False, apply_cuts=True, matched_only=True, comp=2)
    e1_p = [row["mc"]["noshear"]["e1"] for r in res45 for row in r["rows"]
            if row["sgn"] > 0 and row["mc"]["noshear"] is not None and row["mc"]["noshear"]["passed"]]
    e1_m = [row["mc"]["noshear"]["e1"] for r in res45 for row in r["rows"]
            if row["sgn"] < 0 and row["mc"]["noshear"] is not None and row["mc"]["noshear"]["passed"]]
    cross = 0.5 * (np.mean(e1_p) - np.mean(e1_m)) / GAMMA_TRUE
    summary["rot45"]["cross_e1_over_g2"] = float(cross)
    print(f"\nRot45 null (1-3\"): m2 = {summary['rot45']['m2_1_3_matched']['m_1e3']:+.2f} ± {summary['rot45']['m2_1_3_matched']['se_m_1e3']:.2f} x 10^-3, cross = {cross:+.4f}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {out_path} (total elapsed {time.time() - t0:.1f}s).", flush=True)


if __name__ == "__main__":
    main()
