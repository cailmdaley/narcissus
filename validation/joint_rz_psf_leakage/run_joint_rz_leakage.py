#!/usr/bin/env python3
"""Joint CFIS r + Subaru HSC z PSF leakage (alpha_r, alpha_z) on real Euclid Q1 EDF-N blends.

Extends Run 6's zero-free-parameter Euclid Q1 T/T_PSF > 3 PSF-leakage closure to
UNIONS joint CFIS r (0.187"/pix, FWHM 0.70") + Subaru HSC z (0.168"/pix, FWHM 0.60")
ngmix metacalibration when MegaCam r and HSC z have independent PSF ellipticities.

Arms tested:
  1. r_only_rdet   : CFIS r alone, fixed r SExtractor + Voronoi uberseg, e_r=+0.10 (Run 6 baseline)
  2. rz_rdet_er    : Joint r+z, fixed r SExtractor + uberseg, e_r=+0.10, e_z=0.0 (alpha_r, stack-1z)
  3. rz_rdet_ez    : Joint r+z, fixed r SExtractor + uberseg, e_r=0.0, e_z=+0.10 (alpha_z, stack-1z)
  4. rz_rzdet_er   : Joint r+z, fixed IVW r+z SExtractor + uberseg, e_r=+0.10, e_z=0.0 (alpha_r)
  5. rz_rzdet_ez   : Joint r+z, fixed IVW r+z SExtractor + uberseg, e_r=0.0, e_z=+0.10 (alpha_z)
  6. rz_rdet_algn  : Joint r+z, fixed r det, e_r=+0.10, e_z=+0.10 (linearity check)
  7. rz_rdet_anti  : Joint r+z, fixed r det, e_r=+0.10, e_z=-0.10 (linearity check)
  8. rz_rdet_rot45 : Joint r+z, fixed r det, e_r=(0,+0.10), e_z=(0,0) (rot45 null + g2 check)
  9. rz_mdet_er    : Joint r+z, per-image metadetection (r-band), e_r=+0.10, e_z=0.0 (UNIONS edge)
 10. rz_mdet_ez    : Joint r+z, per-image metadetection (r-band), e_r=0.0, e_z=+0.10 (UNIONS edge)
 11. rz_mdet_rz_er : Joint r+z, per-image metadetection (r+z), e_r=+0.10, e_z=0.0
 12. rz_mdet_rz_ez : Joint r+z, per-image metadetection (r+z), e_r=0.0, e_z=+0.10

Plus full UNIONS paired-noise (fixnoise=True, NOISE_R=0.0077, NOISE_Z=0.0126) verification
on faint <2" blends across r_only_rdet, rz_rdet_er/ez, rz_rzdet_er/ez, and rz_mdet_er/ez.

Runs strictly on <= 2 cores (OMP/OPENBLAS/MKL = 1).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import galsim
import ngmix
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from ngmix.jacobian import DiagonalJacobian
from ngmix.observation import MultiBandObsList, ObsList, Observation
from scipy.ndimage import convolve, label, map_coordinates, maximum_filter
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

SCALE_R = 0.187      # MegaCam r [arcsec/pix]
SCALE_Z = 0.168      # HSC z [arcsec/pix]
NPIX = 33            # 6.17" in r, 5.54" in z
HALF = NPIX // 2     # 16
E_PSF = 0.10         # Amplified PSF ellipticity (linear to <1%)
STEP = 0.01
ZP_UJY = 23.9

# UNIONS depths (matching Run 11 / Run 12)
NOISE_R = 0.0077     # uJy/pix (~24.8 5-sigma in 2")
NOISE_Z = 0.0126     # uJy/pix (~24.15 5-sigma in 2")
FWHM_R = 0.70
FWHM_Z = 0.60
BETA_PSF = 3.0

# SExtractor 7x7 Gaussian detection kernel (identical to Run 6)
_x = np.arange(-3, 4)
_xx, _yy = np.meshgrid(_x, _x)
_sig = 3.0 / 2.354820045
SEX_7X7 = np.exp(-0.5 * (_xx**2 + _yy**2) / _sig**2)
SEX_7X7 /= SEX_7X7.sum()
NOISE_NORM = float(np.sqrt(np.sum(SEX_7X7**2)))
STRUCT8 = np.ones((3, 3), dtype=int)

# Precomputed sky-coordinate grids in arcsec (origin at pixel HALF)
_Y_IDX, _X_IDX = np.mgrid[0:NPIX, 0:NPIX]
_X_R = (_X_IDX - HALF) * SCALE_R
_Y_R = (_Y_IDX - HALF) * SCALE_R
_X_Z = (_X_IDX - HALF) * SCALE_Z
_Y_Z = (_Y_IDX - HALF) * SCALE_Z
_Z_COORDS_ON_R = np.array([_Y_R / SCALE_Z + HALF, _X_R / SCALE_Z + HALF])
_AREA_RATIO = (SCALE_R / SCALE_Z) ** 2
_SIG_Z_ON_R = NOISE_Z * _AREA_RATIO
_WR = 1.0 / (NOISE_R**2)
_WZ = 1.0 / (_SIG_Z_ON_R**2)
_SIG_RZ_COMB = float(1.0 / np.sqrt(_WR + _WZ))

PRIOR_R = ngmix.joint_prior.PriorSimpleSep(
    ngmix.priors.CenPrior(0.0, 0.0, 2.0 * SCALE_R, 2.0 * SCALE_R),
    ngmix.priors.GPriorBA(0.25),
    ngmix.priors.TwoSidedErf(-10.0, 1e-6, 1e6, 1e5),
    ngmix.priors.TwoSidedErf(-100.0, 1.0, 1e9, 1e8),
)

PRIOR_RZ = ngmix.joint_prior.PriorSimpleSep(
    ngmix.priors.CenPrior(0.0, 0.0, 2.0 * SCALE_R, 2.0 * SCALE_R),
    ngmix.priors.GPriorBA(0.25),
    ngmix.priors.TwoSidedErf(-10.0, 1e-6, 1e6, 1e5),
    [
        ngmix.priors.TwoSidedErf(-100.0, 1.0, 1e9, 1e8),
        ngmix.priors.TwoSidedErf(-100.0, 1.0, 1e9, 1e8),
    ],
)

MAG_BINS = [(21.0, 22.0), (22.0, 23.0), (23.0, 23.5), (23.5, 24.0), (24.0, 24.5)]
TOMO_BINS = [(0.10, 0.38), (0.38, 0.55), (0.55, 0.75), (0.75, 1.20)]


def load_euclid_q1_scenes() -> dict:
    """Load real Euclid Q1 EDF-N galaxies with exact ugriz fr/fz and <3\" companions."""
    base = Path.home() / "data/public/euclid/q1"
    m = pq.read_table(base / "edfn_mer_morph.parquet").to_pandas()
    u = pq.read_table(
        base / "edfn_mer_ugrizYJH.parquet",
        columns=["object_id", "fr", "fz"],
    ).to_pandas()
    z = pq.read_table(
        base / "edfn_phz.parquet",
        columns=["object_id", "phz_median"],
    ).to_pandas()

    df = m.merge(u, on="object_id", how="left").merge(z, on="object_id", how="left")
    is_gal = (df["point_like_prob"].fillna(0) < 0.1) & np.isfinite(df["ra"]) & np.isfinite(df["dec"])
    df = df[is_gal].reset_index(drop=True)

    has_u = np.isfinite(df["fr"]) & (df["fr"] > 0) & np.isfinite(df["fz"]) & (df["fz"] > 0)
    fr_m = df["flux_r_ext_megacam_templfit"].to_numpy(dtype=np.float64)
    fvis = np.where(
        np.isfinite(df["flux_detection_total"]) & (df["flux_detection_total"] > 0),
        df["flux_detection_total"].to_numpy(dtype=np.float64),
        0.0,
    )
    fr = np.where(
        has_u,
        df["fr"].to_numpy(dtype=np.float64),
        np.where(np.isfinite(fr_m) & (fr_m > 0.02), fr_m, 0.85 * fvis),
    )
    rvis = np.where(
        (fr > 0) & (fvis > 0),
        -2.5 * np.log10(np.maximum(fr, 1e-12) / np.maximum(fvis, 1e-12)),
        0.4,
    )
    fz_pred = fr * (10.0 ** (0.4 * np.clip(1.095 * rvis + 0.396, -0.5, 2.5)))
    fz = np.where(has_u, df["fz"].to_numpy(dtype=np.float64), fz_pred)

    mag_r = np.where(fr > 0, ZP_UJY - 2.5 * np.log10(np.maximum(fr, 1e-12)), np.nan)
    mag_z = np.where(fz > 0, ZP_UJY - 2.5 * np.log10(np.maximum(fz, 1e-12)), np.nan)

    re_raw = df["sersic_re"].to_numpy(dtype=np.float64)
    sma_as = df["semimajor_axis"].to_numpy(dtype=np.float64) * 0.1
    re_eff = np.where(np.isfinite(re_raw) & (re_raw > 0) & (re_raw < 5.0), re_raw, sma_as * 1.18)
    re_eff = np.clip(np.nan_to_num(re_eff, nan=0.35), 0.05, 2.5)
    q_eff = np.clip(df["sersic_q"].fillna(1.0 - df["ellipticity"].fillna(0.3)).to_numpy(dtype=np.float64), 0.15, 1.0)
    n_eff = np.clip(df["sersic_n"].fillna(1.0).to_numpy(dtype=np.float64), 0.5, 4.0)
    pa_eff = df["sersic_angle"].fillna(df["position_angle"].fillna(0.0)).to_numpy(dtype=np.float64)
    phz = df["phz_median"].to_numpy(dtype=np.float64)

    ra0, dec0 = float(df["ra"].median()), float(df["dec"].median())
    x_as = (df["ra"].to_numpy(dtype=np.float64) - ra0) * np.cos(np.deg2rad(dec0)) * 3600.0
    y_as = (df["dec"].to_numpy(dtype=np.float64) - dec0) * 3600.0
    xy = np.column_stack([x_as, y_as])
    tree = cKDTree(xy)
    in_int = (
        (x_as > x_as.min() + 5.0)
        & (x_as < x_as.max() - 5.0)
        & (y_as > y_as.min() + 5.0)
        & (y_as < y_as.max() - 5.0)
    )

    blends = []
    isolated = []
    bin_counts = {}
    scene_id = 0
    for bi, (lo, hi) in enumerate(MAG_BINS):
        cand = np.flatnonzero(in_int & has_u & np.isfinite(mag_r) & (mag_r >= lo) & (mag_r < hi))
        nbr_lists = tree.query_ball_point(xy[cand], r=3.0)
        n_b = 0
        n_i = 0
        for gi, nbs in zip(cand, nbr_lists):
            fg_r = float(fr[gi])
            fg_z = float(fz[gi])
            nbr_dicts = []
            d_nn = 99.0
            fr_ratio_nn = 0.0
            fz_ratio_nn = 0.0
            drz_nn = 0.0
            n2 = 0
            for nj in nbs:
                if nj == gi:
                    continue
                dx = float(x_as[nj] - x_as[gi])
                dy = float(y_as[nj] - y_as[gi])
                d = float(np.hypot(dx, dy))
                if d < 0.05 or d > 3.0:
                    continue
                if fr[nj] <= 1e-4 and fz[nj] <= 1e-4:
                    continue
                nbr_dicts.append({
                    "dx": dx,
                    "dy": dy,
                    "d": d,
                    "fr": float(fr[nj]),
                    "fz": float(fz[nj]),
                    "re": float(re_eff[nj]),
                    "q": float(q_eff[nj]),
                    "n": float(n_eff[nj]),
                    "pa": float(pa_eff[nj]),
                    "mag_r": float(mag_r[nj]),
                    "mag_z": float(mag_z[nj]),
                })
                if d < 2.0:
                    n2 += 1
                if d < d_nn:
                    d_nn = d
                    fr_ratio_nn = float(fr[nj] / fg_r)
                    fz_ratio_nn = float(fz[nj] / fg_z)
                    drz_nn = float((mag_r[nj] - mag_z[nj]) - (mag_r[gi] - mag_z[gi]))

            tbin = -1
            if np.isfinite(phz[gi]):
                for ti, (zlo, zhi) in enumerate(TOMO_BINS):
                    if zlo <= phz[gi] < zhi:
                        tbin = ti
                        break

            sc = {
                "scene_id": scene_id,
                "bin_idx": bi,
                "tomo_bin": tbin,
                "mag_r": float(mag_r[gi]),
                "mag_z": float(mag_z[gi]),
                "rz": float(mag_r[gi] - mag_z[gi]),
                "fr": fg_r,
                "fz": fg_z,
                "re": float(re_eff[gi]),
                "q": float(q_eff[gi]),
                "n": float(n_eff[gi]),
                "pa": float(pa_eff[gi]),
                "n_nbr_3": len(nbr_dicts),
                "n_nbr_2": n2,
                "d_nn": d_nn,
                "fr_ratio_nn": fr_ratio_nn,
                "fz_ratio_nn": fz_ratio_nn,
                "drz_nn": drz_nn,
                "nbrs": nbr_dicts,
            }
            scene_id += 1
            if nbr_dicts:
                blends.append(sc)
                n_b += 1
            else:
                isolated.append(sc)
                n_i += 1
        bin_counts[f"{lo}-{hi}"] = {"n_blend": n_b, "n_iso": n_i, "n_tot": n_b + n_i}
    return {"blends": blends, "isolated": isolated, "bin_counts": bin_counts}


def make_psf(fwhm: float, scale: float, g1: float, g2: float):
    psf = galsim.Moffat(beta=BETA_PSF, fwhm=fwhm)
    if g1 != 0.0 or g2 != 0.0:
        psf = psf.shear(g1=g1, g2=g2)
    psf_img = psf.drawImage(nx=NPIX, ny=NPIX, scale=scale).array.astype(np.float64)
    return psf, psf_img


def draw_gal_rot(flux: float, a_e: float, q: float, n: float, pa_deg: float, dx: float, dy: float, rot_deg: float):
    hlr_circ = a_e * np.sqrt(q)
    ang = pa_deg + rot_deg
    th = np.deg2rad(rot_deg)
    c, s = np.cos(th), np.sin(th)
    dx_r = c * dx - s * dy
    dy_r = s * dx + c * dy
    g = galsim.Sersic(n=n, half_light_radius=hlr_circ, flux=flux)
    g = g.shear(q=q, beta=ang * galsim.degrees)
    if dx_r != 0.0 or dy_r != 0.0:
        g = g.shift(dx_r, dy_r)
    return g


def draw_scene(sc: dict, rot_deg: float, psf_r, psf_z):
    objs_r = [draw_gal_rot(sc["fr"], sc["re"], sc["q"], sc["n"], sc["pa"], 0.0, 0.0, rot_deg)]
    objs_z = [draw_gal_rot(sc["fz"], sc["re"], sc["q"], sc["n"], sc["pa"], 0.0, 0.0, rot_deg)]
    for nb in sc["nbrs"]:
        objs_r.append(draw_gal_rot(nb["fr"], nb["re"], nb["q"], nb["n"], nb["pa"], nb["dx"], nb["dy"], rot_deg))
        objs_z.append(draw_gal_rot(nb["fz"], nb["re"], nb["q"], nb["n"], nb["pa"], nb["dx"], nb["dy"], rot_deg))
    im_r = galsim.Convolve([galsim.Add(objs_r), psf_r]).drawImage(nx=NPIX, ny=NPIX, scale=SCALE_R).array.astype(np.float64)
    im_z = galsim.Convolve([galsim.Add(objs_z), psf_z]).drawImage(nx=NPIX, ny=NPIX, scale=SCALE_Z).array.astype(np.float64)
    return im_r, im_z


def detect_and_mask_sex_sky(
    img_r: np.ndarray,
    img_z: np.ndarray | None,
    det_mode: str,  # "r_det" or "rz_det"
    sigma_r: float = NOISE_R,
    sigma_z: float = NOISE_Z,
):
    """UNIONS SExtractor detection (7x7 gauss, minarea=5, saddle<0.92) + sky-coord Voronoi uberseg.

    Returns (detected, cx_arc, cy_arc, wt_r, wt_z, n_deb).
    """
    if det_mode == "r_det" or img_z is None:
        det_img = img_r
        sig_det = sigma_r
    else:
        z_on_r = map_coordinates(img_z, _Z_COORDS_ON_R, order=1, mode="constant", cval=0.0) * _AREA_RATIO
        det_img = (_WR * img_r + _WZ * z_on_r) / (_WR + _WZ)
        sig_det = _SIG_RZ_COMB

    sm = convolve(det_img, SEX_7X7, mode="nearest")
    sig_sm = sig_det * NOISE_NORM

    det_mask = sm > 3.8 * sig_sm
    lbl, n_comp = label(det_mask, structure=STRUCT8)
    if n_comp == 0:
        return False, 0.0, 0.0, None, None, 0

    counts = np.bincount(lbl.ravel())
    valid_comp = np.zeros(n_comp + 1, dtype=bool)
    valid_comp[1:] = counts[1:] >= 5
    clean_mask = valid_comp[lbl]
    if not clean_mask.any():
        return False, 0.0, 0.0, None, None, 0

    loc_max = clean_mask & (sm == maximum_filter(sm, size=5)) & (sm > 4.8 * sig_sm)
    py, px = np.nonzero(loc_max)
    if len(px) == 0:
        return False, 0.0, 0.0, None, None, 0

    dists = np.hypot(px - HALF, py - HALF)
    i0 = int(np.argmin(dists))
    if dists[i0] > 5.0:
        return False, 0.0, 0.0, None, None, 0

    cx, cy = float(px[i0]), float(py[i0])
    ix, iy = int(px[i0]), int(py[i0])
    if 1 <= ix < NPIX - 1 and 1 <= iy < NPIX - 1:
        patch = np.maximum(sm[iy - 1 : iy + 2, ix - 1 : ix + 2], 0.0)
        s = patch.sum()
        if s > 0:
            gy, gx = np.mgrid[iy - 1 : iy + 2, ix - 1 : ix + 2]
            cx = float((gx * patch).sum() / s)
            cy = float((gy * patch).sum() / s)

    cx_arc = (cx - HALF) * SCALE_R
    cy_arc = (cy - HALF) * SCALE_R

    nbr_peaks_arc = []
    p0_val = sm[iy, ix]
    for j in range(len(px)):
        if j == i0:
            continue
        d_p = np.hypot(px[j] - px[i0], py[j] - py[i0])
        if d_p < 3.5:
            continue
        if lbl[py[j], px[j]] != lbl[iy, ix]:
            nbr_peaks_arc.append(((float(px[j]) - HALF) * SCALE_R, (float(py[j]) - HALF) * SCALE_R))
        else:
            ts = np.linspace(0.15, 0.85, 7)
            xs = np.round(px[i0] + ts * (px[j] - px[i0])).astype(int)
            ys = np.round(py[i0] + ts * (py[j] - py[i0])).astype(int)
            saddle = sm[ys, xs].min()
            min_pk = min(p0_val, sm[py[j], px[j]])
            if saddle < 0.92 * min_pk:
                nbr_peaks_arc.append(((float(px[j]) - HALF) * SCALE_R, (float(py[j]) - HALF) * SCALE_R))

    wt_r = np.full((NPIX, NPIX), 1.0 / (sigma_r**2), dtype=np.float64)
    wt_z = np.full((NPIX, NPIX), 1.0 / (sigma_z**2), dtype=np.float64)
    if nbr_peaks_arc:
        d0_r = (_X_R - cx_arc) ** 2 + (_Y_R - cy_arc) ** 2
        d0_z = (_X_Z - cx_arc) ** 2 + (_Y_Z - cy_arc) ** 2
        for nx_a, ny_a in nbr_peaks_arc:
            wt_r[(_X_R - nx_a) ** 2 + (_Y_R - ny_a) ** 2 < d0_r] = 0.0
            wt_z[(_X_Z - nx_a) ** 2 + (_Y_Z - ny_a) ** 2 < d0_z] = 0.0

    return True, cx_arc, cy_arc, wt_r, wt_z, len(nbr_peaks_arc)


def _get_psf_gmix(psf_obs, cache: dict, key: tuple):
    if key not in cache:
        pf = ngmix.admom.Admom(psf_obs)
        pf.go(guess=ngmix.gmix.GMixModel([0, 0, 0, 0, 0.25, 1.0], "gauss"))
        gm = pf.get_gmix()
        cache[key] = (gm, float(gm.get_T()))
    return cache[key]


def fit_r_only_fixed(
    im_r, wt_r, cx_arc, cy_arc, psf_r_img, psf_key, psf_cache, fixnoise=False, rng=None, types=("noshear", "1p", "1m")
):
    cx_r = HALF + cx_arc / SCALE_R
    cy_r = HALF + cy_arc / SCALE_R
    jac_r = DiagonalJacobian(row=cy_r, col=cx_r, scale=SCALE_R)
    pjac_r = DiagonalJacobian(row=HALF, col=HALF, scale=SCALE_R)
    obs_r = Observation(im_r, weight=wt_r, jacobian=jac_r, psf=Observation(psf_r_img, jacobian=pjac_r))
    try:
        mcal = ngmix.metacal.get_all_metacal(
            obs_r, psf="gauss", step=STEP, fixnoise=fixnoise, rng=rng, types=list(types)
        )
    except Exception:
        return None
    out = {}
    for br in types:
        o = mcal[br]
        gm_p, T_p = _get_psf_gmix(o.psf, psf_cache, (psf_key, "r", br))
        o.psf.set_gmix(gm_p)
        try:
            f = ngmix.fitting.LMSimple(o, "gauss", prior=PRIOR_R)
            f.go(np.array([0.0, 0.0, 0.0, 0.0, 0.35, max(float(im_r.sum()), 0.5)]))
            res = f.get_result()
            if res["flags"] == 0:
                out[br] = (float(res["g"][0]), float(res["g"][1]), float(res["T"] / T_p), float(res["s2n"]))
            else:
                out[br] = None
        except Exception:
            out[br] = None
    return out


def fit_rz_fixed(
    im_r, im_z, wt_r, wt_z, cx_arc, cy_arc, psf_r_img, psf_z_img, psf_key, psf_cache,
    fixnoise=False, rng=None, types=("noshear", "1p", "1m")
):
    cx_r = HALF + cx_arc / SCALE_R
    cy_r = HALF + cy_arc / SCALE_R
    cx_z = HALF + cx_arc / SCALE_Z
    cy_z = HALF + cy_arc / SCALE_Z
    jac_r = DiagonalJacobian(row=cy_r, col=cx_r, scale=SCALE_R)
    jac_z = DiagonalJacobian(row=cy_z, col=cx_z, scale=SCALE_Z)
    pjac_r = DiagonalJacobian(row=HALF, col=HALF, scale=SCALE_R)
    pjac_z = DiagonalJacobian(row=HALF, col=HALF, scale=SCALE_Z)

    ol_r = ObsList()
    ol_r.append(Observation(im_r, weight=wt_r, jacobian=jac_r, psf=Observation(psf_r_img, jacobian=pjac_r)))
    ol_z = ObsList()
    ol_z.append(Observation(im_z, weight=wt_z, jacobian=jac_z, psf=Observation(psf_z_img, jacobian=pjac_z)))
    mb = MultiBandObsList()
    mb.append(ol_r)
    mb.append(ol_z)

    try:
        mcal = ngmix.metacal.get_all_metacal(
            mb, psf="gauss", step=STEP, fixnoise=fixnoise, rng=rng, types=list(types)
        )
    except Exception:
        return None

    out = {}
    for br in types:
        o_r = mcal[br][0][0]
        o_z = mcal[br][1][0]
        gm_pr, T_pr = _get_psf_gmix(o_r.psf, psf_cache, (psf_key, "r", br))
        gm_pz, T_pz = _get_psf_gmix(o_z.psf, psf_cache, (psf_key, "z", br))
        o_r.psf.set_gmix(gm_pr)
        o_z.psf.set_gmix(gm_pz)
        try:
            f = ngmix.fitting.LMSimple(mcal[br], "gauss", prior=PRIOR_RZ)
            f.go(np.array([0.0, 0.0, 0.0, 0.0, 0.35, max(float(im_r.sum()), 0.5), max(float(im_z.sum()), 0.5)]))
            res = f.get_result()
            if res["flags"] == 0:
                # Reference T_PSF is MegaCam r (matching UNIONS sp_validation)
                out[br] = (float(res["g"][0]), float(res["g"][1]), float(res["T"] / T_pr), float(res["s2n"]))
            else:
                out[br] = None
        except Exception:
            out[br] = None
    return out


def fit_rz_metadetect(
    im_r, im_z, psf_r_img, psf_z_img, psf_key, psf_cache, det_mode="r_det",
    fixnoise=False, rng=None, types=("noshear", "1p", "1m")
):
    """Per-image metadetection: metacalibrate full stamp first, then detect + uberseg per branch."""
    jac_r = DiagonalJacobian(row=HALF, col=HALF, scale=SCALE_R)
    jac_z = DiagonalJacobian(row=HALF, col=HALF, scale=SCALE_Z)
    wt0_r = np.full((NPIX, NPIX), 1.0 / (NOISE_R**2), dtype=np.float64)
    wt0_z = np.full((NPIX, NPIX), 1.0 / (NOISE_Z**2), dtype=np.float64)

    ol_r = ObsList()
    ol_r.append(Observation(im_r, weight=wt0_r, jacobian=jac_r, psf=Observation(psf_r_img, jacobian=jac_r)))
    ol_z = ObsList()
    ol_z.append(Observation(im_z, weight=wt0_z, jacobian=jac_z, psf=Observation(psf_z_img, jacobian=jac_z)))
    mb = MultiBandObsList()
    mb.append(ol_r)
    mb.append(ol_z)

    try:
        mcal = ngmix.metacal.get_all_metacal(
            mb, psf="gauss", step=STEP, fixnoise=fixnoise, rng=rng, types=list(types)
        )
    except Exception:
        return None

    out = {}
    n_deb_ns = 0
    for br in types:
        o_r = mcal[br][0][0]
        o_z = mcal[br][1][0]
        det, cx_arc, cy_arc, wt_r, wt_z, n_deb = detect_and_mask_sex_sky(
            o_r.image, o_z.image, det_mode=det_mode
        )
        if br == "noshear":
            n_deb_ns = n_deb
        if not det:
            out[br] = None
            continue
        cx_r = HALF + cx_arc / SCALE_R
        cy_r = HALF + cy_arc / SCALE_R
        cx_z = HALF + cx_arc / SCALE_Z
        cy_z = HALF + cy_arc / SCALE_Z
        jr = DiagonalJacobian(row=cy_r, col=cx_r, scale=SCALE_R)
        jz = DiagonalJacobian(row=cy_z, col=cx_z, scale=SCALE_Z)
        gm_pr, T_pr = _get_psf_gmix(o_r.psf, psf_cache, (psf_key, "r", br))
        gm_pz, T_pz = _get_psf_gmix(o_z.psf, psf_cache, (psf_key, "z", br))

        or_m = Observation(o_r.image, weight=wt_r, jacobian=jr, psf=o_r.psf)
        oz_m = Observation(o_z.image, weight=wt_z, jacobian=jz, psf=o_z.psf)
        or_m.psf.set_gmix(gm_pr)
        oz_m.psf.set_gmix(gm_pz)
        mb_m = MultiBandObsList()
        l_r = ObsList()
        l_r.append(or_m)
        l_z = ObsList()
        l_z.append(oz_m)
        mb_m.append(l_r)
        mb_m.append(l_z)
        try:
            f = ngmix.fitting.LMSimple(mb_m, "gauss", prior=PRIOR_RZ)
            f.go(np.array([0.0, 0.0, 0.0, 0.0, 0.35, max(float(o_r.image.sum()), 0.5), max(float(o_z.image.sum()), 0.5)]))
            res = f.get_result()
            if res["flags"] == 0:
                out[br] = (float(res["g"][0]), float(res["g"][1]), float(res["T"] / T_pr), float(res["s2n"]))
            else:
                out[br] = None
        except Exception:
            out[br] = None
    return out, n_deb_ns


def _pack_row(arm, sc, pair_idx, rot90, n_deb, res, is_rot45=False):
    if res is None:
        return None
    ns = res.get("noshear")
    if ns is None:
        return None
    if is_rot45:
        p = res.get("2p")
        m = res.get("2m")
        gp = p[1] if p else np.nan
        gm = m[1] if m else np.nan
    else:
        p = res.get("1p")
        m = res.get("1m")
        gp = p[0] if p else np.nan
        gm = m[0] if m else np.nan
    tr_p = p[2] if p else np.nan
    sn_p = p[3] if p else np.nan
    tr_m = m[2] if m else np.nan
    sn_m = m[3] if m else np.nan
    return (
        arm, sc["scene_id"], sc["bin_idx"], sc["tomo_bin"], pair_idx, rot90,
        sc["mag_r"], sc["mag_z"], sc["rz"], sc["n_nbr_3"], sc["n_nbr_2"],
        sc["d_nn"], sc["fr_ratio_nn"], sc["fz_ratio_nn"], sc["drz_nn"], n_deb,
        ns[0], ns[1], ns[2], ns[3], gp, tr_p, sn_p, gm, tr_m, sn_m,
    )


def worker_noiseless(args):
    wid, scenes, angles, arms, do_extra_ids = args
    psf_r0, psf_r0_im = make_psf(FWHM_R, SCALE_R, 0.0, 0.0)
    psf_re, psf_re_im = make_psf(FWHM_R, SCALE_R, E_PSF, 0.0)
    psf_r45, psf_r45_im = make_psf(FWHM_R, SCALE_R, 0.0, E_PSF)
    psf_z0, psf_z0_im = make_psf(FWHM_Z, SCALE_Z, 0.0, 0.0)
    psf_ze, psf_ze_im = make_psf(FWHM_Z, SCALE_Z, E_PSF, 0.0)
    psf_zm, psf_zm_im = make_psf(FWHM_Z, SCALE_Z, -E_PSF, 0.0)
    cache = {}
    rows = []
    t0 = time.time()

    need_er = any(a in arms for a in ("r_only_rdet", "rz_rdet_er", "rz_rzdet_er", "rz_mdet_er", "rz_mdet_rz_er"))
    need_ez = any(a in arms for a in ("rz_rdet_ez", "rz_rzdet_ez", "rz_mdet_ez", "rz_mdet_rz_ez"))
    need_extra = any(a in arms for a in ("rz_rdet_algn", "rz_rdet_anti", "rz_rdet_rot45"))

    for idx, sc in enumerate(scenes):
        if idx > 0 and idx % 400 == 0:
            print(f"[nl w{wid}] {idx}/{len(scenes)} ({time.time()-t0:.1f}s, {len(rows)} rows)", flush=True)
        in_extra = (sc["scene_id"] in do_extra_ids) and need_extra
        for pair_idx, rot_deg, rot90 in angles:
            # Draw needed images once
            im_re = im_z0 = im_r0 = im_ze = None
            if need_er or in_extra:
                im_re, im_z0 = draw_scene(sc, rot_deg, psf_re, psf_z0)
            if need_ez or in_extra:
                im_r0, im_ze = draw_scene(sc, rot_deg, psf_r0, psf_ze)

            # Fixed r-det on (im_re, im_z0)
            if any(a in arms for a in ("r_only_rdet", "rz_rdet_er")):
                det, cx_a, cy_a, wt_r, wt_z, n_deb = detect_and_mask_sex_sky(im_re, im_z0, "r_det")
                if det:
                    if "r_only_rdet" in arms:
                        r = fit_r_only_fixed(im_re, wt_r, cx_a, cy_a, psf_re_im, "re", cache)
                        row = _pack_row("r_only_rdet", sc, pair_idx, rot90, n_deb, r)
                        if row: rows.append(row)
                    if "rz_rdet_er" in arms:
                        r = fit_rz_fixed(im_re, im_z0, wt_r, wt_z, cx_a, cy_a, psf_re_im, psf_z0_im, "re_z0", cache)
                        row = _pack_row("rz_rdet_er", sc, pair_idx, rot90, n_deb, r)
                        if row: rows.append(row)

            # Fixed r-det on (im_r0, im_ze)
            if "rz_rdet_ez" in arms:
                det, cx_a, cy_a, wt_r, wt_z, n_deb = detect_and_mask_sex_sky(im_r0, im_ze, "r_det")
                if det:
                    r = fit_rz_fixed(im_r0, im_ze, wt_r, wt_z, cx_a, cy_a, psf_r0_im, psf_ze_im, "r0_ze", cache)
                    row = _pack_row("rz_rdet_ez", sc, pair_idx, rot90, n_deb, r)
                    if row: rows.append(row)

            # Fixed r+z det on (im_re, im_z0) and (im_r0, im_ze)
            if "rz_rzdet_er" in arms:
                det, cx_a, cy_a, wt_r, wt_z, n_deb = detect_and_mask_sex_sky(im_re, im_z0, "rz_det")
                if det:
                    r = fit_rz_fixed(im_re, im_z0, wt_r, wt_z, cx_a, cy_a, psf_re_im, psf_z0_im, "re_z0", cache)
                    row = _pack_row("rz_rzdet_er", sc, pair_idx, rot90, n_deb, r)
                    if row: rows.append(row)

            if "rz_rzdet_ez" in arms:
                det, cx_a, cy_a, wt_r, wt_z, n_deb = detect_and_mask_sex_sky(im_r0, im_ze, "rz_det")
                if det:
                    r = fit_rz_fixed(im_r0, im_ze, wt_r, wt_z, cx_a, cy_a, psf_r0_im, psf_ze_im, "r0_ze", cache)
                    row = _pack_row("rz_rzdet_ez", sc, pair_idx, rot90, n_deb, r)
                    if row: rows.append(row)

            # Per-image metadetection
            if "rz_mdet_er" in arms:
                out = fit_rz_metadetect(im_re, im_z0, psf_re_im, psf_z0_im, "re_z0", cache, det_mode="r_det")
                if out is not None:
                    row = _pack_row("rz_mdet_er", sc, pair_idx, rot90, out[1], out[0])
                    if row: rows.append(row)

            if "rz_mdet_ez" in arms:
                out = fit_rz_metadetect(im_r0, im_ze, psf_r0_im, psf_ze_im, "r0_ze", cache, det_mode="r_det")
                if out is not None:
                    row = _pack_row("rz_mdet_ez", sc, pair_idx, rot90, out[1], out[0])
                    if row: rows.append(row)

            if "rz_mdet_rz_er" in arms:
                out = fit_rz_metadetect(im_re, im_z0, psf_re_im, psf_z0_im, "re_z0", cache, det_mode="rz_det")
                if out is not None:
                    row = _pack_row("rz_mdet_rz_er", sc, pair_idx, rot90, out[1], out[0])
                    if row: rows.append(row)

            if "rz_mdet_rz_ez" in arms:
                out = fit_rz_metadetect(im_r0, im_ze, psf_r0_im, psf_ze_im, "r0_ze", cache, det_mode="rz_det")
                if out is not None:
                    row = _pack_row("rz_mdet_rz_ez", sc, pair_idx, rot90, out[1], out[0])
                    if row: rows.append(row)

            # Extra control arms on subset (linearity + rot45)
            if in_extra and pair_idx == 0:
                if "rz_rdet_algn" in arms:
                    det, cx_a, cy_a, wt_r, wt_z, n_deb = detect_and_mask_sex_sky(im_re, im_ze, "r_det")
                    if det:
                        r = fit_rz_fixed(im_re, im_ze, wt_r, wt_z, cx_a, cy_a, psf_re_im, psf_ze_im, "re_ze", cache)
                        row = _pack_row("rz_rdet_algn", sc, pair_idx, rot90, n_deb, r)
                        if row: rows.append(row)
                if "rz_rdet_anti" in arms:
                    _, im_zm = draw_scene(sc, rot_deg, psf_re, psf_zm)
                    det, cx_a, cy_a, wt_r, wt_z, n_deb = detect_and_mask_sex_sky(im_re, im_zm, "r_det")
                    if det:
                        r = fit_rz_fixed(im_re, im_zm, wt_r, wt_z, cx_a, cy_a, psf_re_im, psf_zm_im, "re_zm", cache)
                        row = _pack_row("rz_rdet_anti", sc, pair_idx, rot90, n_deb, r)
                        if row: rows.append(row)
                if "rz_rdet_rot45" in arms:
                    im_r45, _ = draw_scene(sc, rot_deg, psf_r45, psf_z0)
                    det, cx_a, cy_a, wt_r, wt_z, n_deb = detect_and_mask_sex_sky(im_r45, im_z0, "r_det")
                    if det:
                        r = fit_rz_fixed(
                            im_r45, im_z0, wt_r, wt_z, cx_a, cy_a, psf_r45_im, psf_z0_im, "r45_z0", cache,
                            types=("noshear", "2p", "2m"),
                        )
                        row = _pack_row("rz_rdet_rot45", sc, pair_idx, rot90, n_deb, r, is_rot45=True)
                        if row: rows.append(row)
    return rows


def worker_noisy(args):
    """Full UNIONS paired-noise (fixnoise=True) verification on faint <2\" blends."""
    wid, scenes, arms, seed_base = args
    psf_r0, psf_r0_im = make_psf(FWHM_R, SCALE_R, 0.0, 0.0)
    psf_re, psf_re_im = make_psf(FWHM_R, SCALE_R, E_PSF, 0.0)
    psf_z0, psf_z0_im = make_psf(FWHM_Z, SCALE_Z, 0.0, 0.0)
    psf_ze, psf_ze_im = make_psf(FWHM_Z, SCALE_Z, E_PSF, 0.0)
    cache = {}
    rows = []
    t0 = time.time()

    for idx, sc in enumerate(scenes):
        if idx > 0 and idx % 250 == 0:
            print(f"[noisy w{wid}] {idx}/{len(scenes)} ({time.time()-t0:.1f}s, {len(rows)} rows)", flush=True)
        rng = np.random.RandomState(seed_base + sc["scene_id"] * 17)
        # Paired sky noise shared across 0/90 orientations (cancels background noise to first order)
        nr_base = rng.normal(0.0, NOISE_R, size=(NPIX, NPIX))
        nz_base = rng.normal(0.0, NOISE_Z, size=(NPIX, NPIX))

        for rot_deg, rot90 in [(0.0, 0), (90.0, 1)]:
            nr = nr_base if rot90 == 0 else np.rot90(nr_base)
            nz = nz_base if rot90 == 0 else np.rot90(nz_base)
            im_re, im_z0 = draw_scene(sc, rot_deg, psf_re, psf_z0)
            im_r0, im_ze = draw_scene(sc, rot_deg, psf_r0, psf_ze)
            im_re_n, im_z0_n = im_re + nr, im_z0 + nz
            im_r0_n, im_ze_n = im_r0 + nr, im_ze + nz

            # Fixed r-det
            if any(a in arms for a in ("r_only_rdet", "rz_rdet_er")):
                det, cx_a, cy_a, wt_r, wt_z, n_deb = detect_and_mask_sex_sky(im_re_n, im_z0_n, "r_det")
                if det:
                    if "r_only_rdet" in arms:
                        r = fit_r_only_fixed(
                            im_re_n, wt_r, cx_a, cy_a, psf_re_im, "re", cache,
                            fixnoise=True, rng=np.random.RandomState(seed_base + sc["scene_id"] * 31 + rot90),
                        )
                        row = _pack_row("r_only_rdet", sc, 0, rot90, n_deb, r)
                        if row: rows.append(row)
                    if "rz_rdet_er" in arms:
                        r = fit_rz_fixed(
                            im_re_n, im_z0_n, wt_r, wt_z, cx_a, cy_a, psf_re_im, psf_z0_im, "re_z0", cache,
                            fixnoise=True, rng=np.random.RandomState(seed_base + sc["scene_id"] * 37 + rot90),
                        )
                        row = _pack_row("rz_rdet_er", sc, 0, rot90, n_deb, r)
                        if row: rows.append(row)

            if "rz_rdet_ez" in arms:
                det, cx_a, cy_a, wt_r, wt_z, n_deb = detect_and_mask_sex_sky(im_r0_n, im_ze_n, "r_det")
                if det:
                    r = fit_rz_fixed(
                        im_r0_n, im_ze_n, wt_r, wt_z, cx_a, cy_a, psf_r0_im, psf_ze_im, "r0_ze", cache,
                        fixnoise=True, rng=np.random.RandomState(seed_base + sc["scene_id"] * 41 + rot90),
                    )
                    row = _pack_row("rz_rdet_ez", sc, 0, rot90, n_deb, r)
                    if row: rows.append(row)

            # Fixed r+z det
            if "rz_rzdet_er" in arms:
                det, cx_a, cy_a, wt_r, wt_z, n_deb = detect_and_mask_sex_sky(im_re_n, im_z0_n, "rz_det")
                if det:
                    r = fit_rz_fixed(
                        im_re_n, im_z0_n, wt_r, wt_z, cx_a, cy_a, psf_re_im, psf_z0_im, "re_z0", cache,
                        fixnoise=True, rng=np.random.RandomState(seed_base + sc["scene_id"] * 43 + rot90),
                    )
                    row = _pack_row("rz_rzdet_er", sc, 0, rot90, n_deb, r)
                    if row: rows.append(row)

            if "rz_rzdet_ez" in arms:
                det, cx_a, cy_a, wt_r, wt_z, n_deb = detect_and_mask_sex_sky(im_r0_n, im_ze_n, "rz_det")
                if det:
                    r = fit_rz_fixed(
                        im_r0_n, im_ze_n, wt_r, wt_z, cx_a, cy_a, psf_r0_im, psf_ze_im, "r0_ze", cache,
                        fixnoise=True, rng=np.random.RandomState(seed_base + sc["scene_id"] * 47 + rot90),
                    )
                    row = _pack_row("rz_rzdet_ez", sc, 0, rot90, n_deb, r)
                    if row: rows.append(row)

            # Per-image metadetection
            if "rz_mdet_er" in arms:
                out = fit_rz_metadetect(
                    im_re_n, im_z0_n, psf_re_im, psf_z0_im, "re_z0", cache, det_mode="r_det",
                    fixnoise=True, rng=np.random.RandomState(seed_base + sc["scene_id"] * 53 + rot90),
                )
                if out is not None:
                    row = _pack_row("rz_mdet_er", sc, 0, rot90, out[1], out[0])
                    if row: rows.append(row)

            if "rz_mdet_ez" in arms:
                out = fit_rz_metadetect(
                    im_r0_n, im_ze_n, psf_r0_im, psf_ze_im, "r0_ze", cache, det_mode="r_det",
                    fixnoise=True, rng=np.random.RandomState(seed_base + sc["scene_id"] * 59 + rot90),
                )
                if out is not None:
                    row = _pack_row("rz_mdet_ez", sc, 0, rot90, out[1], out[0])
                    if row: rows.append(row)
    return rows


COLS = [
    "arm", "scene_id", "bin_idx", "tomo_bin", "pair_idx", "rot90",
    "mag_r", "mag_z", "rz", "n_nbr_3", "n_nbr_2",
    "d_nn", "fr_ratio_nn", "fz_ratio_nn", "drz_nn", "n_deb",
    "g1_ns", "g2_ns", "tr_ns", "sn_ns", "g_p", "tr_p", "sn_p", "g_m", "tr_m", "sn_m",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "noiseless", "mdet", "noisy"], required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out-dir", type=str, default="validation/results/joint_rz_psf_leakage")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = load_euclid_q1_scenes()
    blends = data["blends"]
    isolated = data["isolated"]
    (out_dir / "census.json").write_text(json.dumps(data["bin_counts"], indent=2))
    print(f"Loaded {len(blends)} <3\" blends + {len(isolated)} isolated in {time.time()-t0:.1f}s", flush=True)

    if args.mode == "smoke":
        sub = blends[:150]
        arms = ("r_only_rdet", "rz_rdet_er", "rz_rdet_ez", "rz_rzdet_er", "rz_rzdet_ez", "rz_mdet_er", "rz_mdet_ez")
        angles = [(0, 0.0, 0), (0, 90.0, 1)]
        chunks = [(w, sub[w::args.workers], angles, arms, set()) for w in range(args.workers)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            res = list(ex.map(worker_noiseless, chunks))
        rows = [r for part in res for r in part]
        df = pd.DataFrame(rows, columns=COLS)
        df.to_parquet(out_dir / "smoke.parquet", index=False)
        print(f"Smoke done: {len(df)} rows in {time.time()-t0:.1f}s", flush=True)

    elif args.mode == "noiseless":
        # All 4,589 <3" blends with 2 orthogonal angle pairs (0/90, 45/135 -> 4 orientations)
        # Plus 1,500 stratified isolated galaxies (0/90 -> 2 orientations) for exact population weighting
        arms = (
            "r_only_rdet", "rz_rdet_er", "rz_rdet_ez",
            "rz_rzdet_er", "rz_rzdet_ez",
            "rz_rdet_algn", "rz_rdet_anti", "rz_rdet_rot45",
        )
        rng = np.random.RandomState(42)
        extra_ids = set(sc["scene_id"] for sc in rng.choice(blends, size=min(1200, len(blends)), replace=False))
        angles_b = [(0, 0.0, 0), (0, 90.0, 1), (1, 45.0, 0), (1, 135.0, 1)]
        chunks_b = [(w, blends[w::args.workers], angles_b, arms, extra_ids) for w in range(args.workers)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            res_b = list(ex.map(worker_noiseless, chunks_b))
        rows_b = [r for part in res_b for r in part]
        df_b = pd.DataFrame(rows_b, columns=COLS)
        df_b.to_parquet(out_dir / "noiseless_blends.parquet", index=False)
        print(f"Noiseless blends done: {len(df_b)} rows in {time.time()-t0:.1f}s", flush=True)

        # Stratified isolated sample (300 per mag bin -> 1,500 isolated)
        iso_sub = []
        for bi in range(len(MAG_BINS)):
            bi_iso = [sc for sc in isolated if sc["bin_idx"] == bi]
            take = min(300, len(bi_iso))
            idx = rng.choice(len(bi_iso), size=take, replace=False)
            iso_sub.extend(bi_iso[k] for k in idx)
        arms_iso = ("r_only_rdet", "rz_rdet_er", "rz_rdet_ez", "rz_rzdet_er", "rz_rzdet_ez")
        angles_i = [(0, 0.0, 0), (0, 90.0, 1)]
        chunks_i = [(w, iso_sub[w::args.workers], angles_i, arms_iso, set()) for w in range(args.workers)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            res_i = list(ex.map(worker_noiseless, chunks_i))
        rows_i = [r for part in res_i for r in part]
        df_i = pd.DataFrame(rows_i, columns=COLS)
        df_i.to_parquet(out_dir / "noiseless_iso.parquet", index=False)
        print(f"Noiseless iso done: {len(df_i)} rows in {time.time()-t0:.1f}s", flush=True)

    elif args.mode == "mdet":
        # Per-image metadetection on all 2,213 <2" blends (0/90 + 45/135)
        lt2 = [sc for sc in blends if sc["n_nbr_2"] > 0]
        arms = ("rz_mdet_er", "rz_mdet_ez", "rz_mdet_rz_er", "rz_mdet_rz_ez")
        angles = [(0, 0.0, 0), (0, 90.0, 1), (1, 45.0, 0), (1, 135.0, 1)]
        chunks = [(w, lt2[w::args.workers], angles, arms, set()) for w in range(args.workers)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            res = list(ex.map(worker_noiseless, chunks))
        rows = [r for part in res for r in part]
        df = pd.DataFrame(rows, columns=COLS)
        df.to_parquet(out_dir / "noiseless_mdet.parquet", index=False)
        print(f"Noiseless mdet done: {len(df)} rows in {time.time()-t0:.1f}s", flush=True)

    elif args.mode == "noisy":
        # Full UNIONS paired-noise (fixnoise=True) on 1,500 <2" blends (0/90)
        lt2 = [sc for sc in blends if sc["n_nbr_2"] > 0]
        rng = np.random.RandomState(123)
        idx = rng.choice(len(lt2), size=min(1500, len(lt2)), replace=False)
        sub = [lt2[k] for k in idx]
        arms = (
            "r_only_rdet", "rz_rdet_er", "rz_rdet_ez",
            "rz_rzdet_er", "rz_rzdet_ez", "rz_mdet_er", "rz_mdet_ez",
        )
        chunks = [(w, sub[w::args.workers], arms, 9000 + w * 100000) for w in range(args.workers)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            res = list(ex.map(worker_noisy, chunks))
        rows = [r for part in res for r in part]
        df = pd.DataFrame(rows, columns=COLS)
        df.to_parquet(out_dir / "noisy_lt2.parquet", index=False)
        print(f"Noisy <2\" done: {len(df)} rows in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
