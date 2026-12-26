"""Chromatic galaxy-galaxy blending in UNIONS joint CFIS r + Subaru HSC z metacalibration.

Tests real Euclid Q1 EDF-N <2" and 2-5" galaxy environments (true sky positions,
VIS Sersic morphologies, MegaCam r & HSC z fluxes, and Euclid phz_median) under
UNIONS's joint CFIS r (0.187"/pix) + Subaru HSC z (0.168"/pix) ngmix metacalibration
with per-image Voronoi uberseg masking.

Compares:
  - r_only        : CFIS r alone with r-band detection + uberseg
  - rz_achrom     : joint r+z where neighbours are forced to the primary's (r-z) color
  - rz_true_rseg  : joint r+z with true Euclid Q1 colors and r-band uberseg (UNIONS edge)
  - rz_true_rzseg : joint r+z with true Euclid Q1 colors and joint r+z uberseg
  - rz_true_noseg : joint r+z with true Euclid Q1 colors and no uberseg

Suites:
  1. Same-redshift (<2", gamma_shared = +-0.02): does chromatic blending + r-only uberseg
     bias m in joint r+z relative to r-only or achromatic blends?
  2. Cross-redshift (<2", gamma_nbr = +-0.02, shape-only physical): how does neighbor
     color contrast Delta(r-z) and r-dropout red neighbours alter cross-z response R_cross
     across UNIONS's 4 tomographic bins?
  3. Cross-redshift (2-5", gamma_nbr = +-0.02, shape-only physical): does Narcissus's 2"
     cross-redshift cutoff hold in joint r+z (including r>=24.5, z-bright background)?
  4. Paired-noise (fixnoise=True, S/N > 7, T/T_PSF > 0.2) verification on <2" blends.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import galsim
import ngmix
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

SCALE_R = 0.187  # CFHT MegaCam r [arcsec/pix]
SCALE_Z = 0.168  # Subaru HSC z [arcsec/pix]
STAMP_SIZE = 51
STEP = 0.01
GAMMA_TRUE = 0.02
ZP_UJY = 23.9

# UNIONS depths (matching Run 11 / joint_rz_morphology_psf)
NOISE_R = 0.0077  # uJy/pix (~24.8 5-sigma in 2")
NOISE_Z = 0.0126  # uJy/pix (~24.15 5-sigma in 2")

FWHM_R = 0.70
FWHM_Z = 0.60
BETA_PSF = 3.0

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
_X_Z = (_X_IDX - _HALF) * SCALE_Z
_Y_Z = (_Y_IDX - _HALF) * SCALE_Z
# Coordinates of r-grid pixels in z-grid pixel units (for resampling z onto r)
_Z_COORDS_ON_R = np.array([
    _Y_R / SCALE_Z + _HALF,
    _X_R / SCALE_Z + _HALF,
])

_PSF_R = None
_PSF_Z = None
_PSF_R_IM = None
_PSF_Z_IM = None
_SCENES = None


def _init_worker(scenes: list[dict]):
    global _PSF_R, _PSF_Z, _PSF_R_IM, _PSF_Z_IM, _SCENES
    _SCENES = scenes
    _PSF_R = galsim.Moffat(beta=BETA_PSF, fwhm=FWHM_R)
    _PSF_Z = galsim.Moffat(beta=BETA_PSF, fwhm=FWHM_Z)
    _PSF_R_IM = _PSF_R.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=SCALE_R).array
    _PSF_Z_IM = _PSF_Z.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=SCALE_Z).array


def load_euclid_blend_catalog() -> dict:
    """Load all 70k Euclid Q1 EDF-N morph galaxies + exact ugriz fr/fz + phz."""
    base = Path.home() / "data/public/euclid/q1"
    m = pq.read_table(base / "edfn_mer_morph.parquet").to_pandas()
    u = pq.read_table(
        base / "edfn_mer_ugrizYJH.parquet",
        columns=["object_id", "fr", "er", "fz", "ez"],
    ).to_pandas()
    z = pq.read_table(base / "edfn_phz.parquet").to_pandas()

    df = m.merge(u, on="object_id", how="left").merge(z[["object_id", "phz_median"]], on="object_id", how="left")
    is_gal = (df["point_like_prob"] < 0.1) & np.isfinite(df["ra"]) & np.isfinite(df["dec"])
    df = df[is_gal].reset_index(drop=True)

    # Exact fr/fz where available in ugrizYJH; fallback to morph templfit r + calibrated (r-VIS)->(r-z)
    has_ugriz = np.isfinite(df["fr"]) & (df["fr"] > 0) & np.isfinite(df["fz"]) & (df["fz"] > 0)
    fr_m = df["flux_r_ext_megacam_templfit"].to_numpy(dtype=np.float64)
    fvis = df["flux_detection_total"].to_numpy(dtype=np.float64)
    fr = np.where(has_ugriz, df["fr"].to_numpy(dtype=np.float64), np.where(np.isfinite(fr_m) & (fr_m > 0), fr_m, np.nan))

    # Calibrated on the 14.6k overlap: rz = 1.095 * (r - VIS) + 0.396 (corr=0.864)
    rvis = np.where((fr > 0) & (fvis > 0), -2.5 * np.log10(np.maximum(fr, 1e-12) / np.maximum(fvis, 1e-12)), 0.4)
    rz_pred = np.clip(1.095 * rvis + 0.396, -0.5, 2.5)
    fz_pred = fr * (10.0 ** (0.4 * rz_pred))
    fz = np.where(has_ugriz, df["fz"].to_numpy(dtype=np.float64), fz_pred)

    # Valid flux mask
    valid_flux = np.isfinite(fr) & (fr > 1e-4) & np.isfinite(fz) & (fz > 1e-4)
    df = df[valid_flux].reset_index(drop=True)
    fr = fr[valid_flux]
    fz = fz[valid_flux]
    has_ugriz = has_ugriz.to_numpy()[valid_flux]

    mag_r = ZP_UJY - 2.5 * np.log10(fr)
    mag_z = ZP_UJY - 2.5 * np.log10(fz)

    # Clean morphology with safe fallbacks for faint background neighbours
    hlr = np.clip(np.nan_to_num(df["sersic_re"].to_numpy(dtype=np.float64), nan=0.25), 0.08, 1.8)
    n_ser = np.clip(np.nan_to_num(df["sersic_n"].to_numpy(dtype=np.float64), nan=1.0), 0.5, 4.5)
    q = np.clip(np.nan_to_num(df["sersic_q"].to_numpy(dtype=np.float64), nan=0.6), 0.15, 1.0)
    pa = np.nan_to_num(df["sersic_angle"].to_numpy(dtype=np.float64), nan=0.0)
    phz = df["phz_median"].to_numpy(dtype=np.float64)

    ra0 = float(np.median(df["ra"]))
    dec0 = float(np.median(df["dec"]))
    cosd = np.cos(np.deg2rad(dec0))
    x_arc = (df["ra"].to_numpy(dtype=np.float64) - ra0) * cosd * 3600.0
    y_arc = (df["dec"].to_numpy(dtype=np.float64) - dec0) * 3600.0

    # UNIONS primary selection: exact ugriz fr/fz, 19<=r<=24.5, good Sersic, 0.1<=z<1.2
    pri_mask = (
        has_ugriz
        & (mag_r >= 19.0)
        & (mag_r <= 24.5)
        & np.isfinite(df["sersic_re"])
        & (df["sersic_re"] >= 0.08)
        & (df["sersic_re"] <= 1.8)
        & np.isfinite(phz)
        & (phz >= 0.10)
        & (phz < 1.20)
    )

    coords = np.column_stack([x_arc, y_arc])
    tree = cKDTree(coords)
    pri_idx = np.where(pri_mask)[0]
    nbr_lists = tree.query_ball_point(coords[pri_idx], r=5.0)

    # Build scene list for primaries with <2" or 2-5" neighbours, plus census stats
    scenes_lt2 = []
    scenes_2_5 = []
    bin_total_pri = {b[0]: 0 for b in TOMO_BINS}
    bin_has_lt2 = {b[0]: 0 for b in TOMO_BINS}
    bin_has_lt2_cross = {b[0]: 0 for b in TOMO_BINS}
    bin_has_2_5_cross = {b[0]: 0 for b in TOMO_BINS}
    bin_has_rdrop_lt2 = {b[0]: 0 for b in TOMO_BINS}
    bin_has_rdrop_2_5 = {b[0]: 0 for b in TOMO_BINS}

    for k, i in enumerate(pri_idx):
        zi = float(phz[i])
        b_idx = -1
        for bi, (bn, zlo, zhi) in enumerate(TOMO_BINS):
            if zlo <= zi < zhi:
                b_idx = bi
                break
        if b_idx < 0:
            continue
        bname = TOMO_BINS[b_idx][0]
        bin_total_pri[bname] += 1

        nbrs_lt2 = []
        nbrs_2_5 = []
        for j in nbr_lists[k]:
            if j == i:
                continue
            dx = float(x_arc[j] - x_arc[i])
            dy = float(y_arc[j] - y_arc[i])
            d = float(np.hypot(dx, dy))
            if d < 0.08 or d > 5.0:
                continue
            zj = float(phz[j]) if np.isfinite(phz[j]) else -1.0
            cross_z = (abs(zj - zi) >= 0.10) if zj > 0 else True
            drz = float((mag_r[j] - mag_z[j]) - (mag_r[i] - mag_z[i]))
            r_drop = bool((mag_r[j] >= 24.5) and (mag_z[j] < 24.0))
            rec = {
                "dx": dx,
                "dy": dy,
                "d": d,
                "fr": float(fr[j]),
                "fz": float(fz[j]),
                "mag_r": float(mag_r[j]),
                "mag_z": float(mag_z[j]),
                "hlr": float(hlr[j]),
                "n": float(n_ser[j]),
                "q": float(q[j]),
                "pa": float(pa[j]),
                "phz": zj,
                "cross_z": bool(cross_z),
                "drz": drz,
                "r_drop": r_drop,
                "exact_ugriz": bool(has_ugriz[j]),
            }
            if d < 2.0:
                nbrs_lt2.append(rec)
            else:
                nbrs_2_5.append(rec)

        pri_rec = {
            "fr": float(fr[i]),
            "fz": float(fz[i]),
            "mag_r": float(mag_r[i]),
            "mag_z": float(mag_z[i]),
            "hlr": float(hlr[i]),
            "n": float(n_ser[i]),
            "q": float(q[i]),
            "pa": float(pa[i]),
            "phz": zi,
            "tomo_bin": b_idx,
            "rz": float(mag_r[i] - mag_z[i]),
        }

        if nbrs_lt2:
            bin_has_lt2[bname] += 1
            if any(n["cross_z"] for n in nbrs_lt2):
                bin_has_lt2_cross[bname] += 1
            if any(n["r_drop"] for n in nbrs_lt2):
                bin_has_rdrop_lt2[bname] += 1
            scenes_lt2.append({"pri": pri_rec, "nbrs": nbrs_lt2, "all_nbrs": nbrs_lt2 + nbrs_2_5})

        if nbrs_2_5 and any(n["cross_z"] for n in nbrs_2_5):
            bin_has_2_5_cross[bname] += 1
            if any(n["r_drop"] for n in nbrs_2_5):
                bin_has_rdrop_2_5[bname] += 1
            scenes_2_5.append({"pri": pri_rec, "nbrs": nbrs_2_5})

    census = {
        "n_pri_total": int(sum(bin_total_pri.values())),
        "bin_total_pri": bin_total_pri,
        "bin_has_lt2": bin_has_lt2,
        "bin_has_lt2_cross": bin_has_lt2_cross,
        "bin_has_2_5_cross": bin_has_2_5_cross,
        "bin_has_rdrop_lt2": bin_has_rdrop_lt2,
        "bin_has_rdrop_2_5": bin_has_rdrop_2_5,
        "f_lt2_all": float(sum(bin_has_lt2.values()) / sum(bin_total_pri.values())),
        "f_lt2_cross_all": float(sum(bin_has_lt2_cross.values()) / sum(bin_total_pri.values())),
        "f_2_5_cross_all": float(sum(bin_has_2_5_cross.values()) / sum(bin_total_pri.values())),
        "f_rdrop_lt2_all": float(sum(bin_has_rdrop_lt2.values()) / sum(bin_total_pri.values())),
        "f_rdrop_2_5_all": float(sum(bin_has_rdrop_2_5.values()) / sum(bin_total_pri.values())),
    }
    return {"census": census, "scenes_lt2": scenes_lt2, "scenes_2_5": scenes_2_5}


def make_galsim_obj(rec: dict, flux: float, rot90: bool = False) -> galsim.GSObject:
    """Create GalSim Sersic profile from Euclid Q1 morph record."""
    g = galsim.Sersic(n=rec["n"], half_light_radius=rec["hlr"], flux=flux)
    q = rec["q"]
    if q < 0.999:
        pa_rad = np.deg2rad(rec["pa"] + (90.0 if rot90 else 0.0))
        g = g.shear(q=q, beta=pa_rad * galsim.radians)
    return g


def detect_peaks_voronoi(
    img_r: np.ndarray,
    img_z: np.ndarray | None,
    mode: str,  # "r_seg", "rz_seg", "noseg"
) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-image matched-filter peak detection and sky-coordinate Voronoi uberseg masks.

    Returns (mask_r, mask_z, n_nbr_peaks) where mask=True means pixel belongs to primary.
    """
    if mode == "noseg":
        return (
            np.ones((STAMP_SIZE, STAMP_SIZE), dtype=bool),
            np.ones((STAMP_SIZE, STAMP_SIZE), dtype=bool),
            0,
        )

    sigma_pix = 1.6  # ~0.30" matched filter for 0.70" seeing
    # Effective noise of Gaussian-filtered image: sigma_filt = sigma_pix_noise / sqrt(4 * pi * sigma_pix^2)
    # 5-sigma detection threshold on matched-filtered map
    if mode == "r_seg" or img_z is None:
        det_img = img_r
        sig_eff = NOISE_R / np.sqrt(4.0 * np.pi * sigma_pix ** 2)
    else:
        # Inverse-variance weighted r+z detection image on r pixel grid
        # Account for pixel-area ratio (SCALE_R/SCALE_Z)^2 in surface brightness
        area_ratio = (SCALE_R / SCALE_Z) ** 2
        z_on_r = map_coordinates(img_z, _Z_COORDS_ON_R, order=1, mode="constant", cval=0.0) * area_ratio
        sig_z_on_r = NOISE_Z * area_ratio
        wr = 1.0 / (NOISE_R ** 2)
        wz = 1.0 / (sig_z_on_r ** 2)
        det_img = (wr * img_r + wz * z_on_r) / (wr + wz)
        sig_comb = 1.0 / np.sqrt(wr + wz)
        sig_eff = sig_comb / np.sqrt(4.0 * np.pi * sigma_pix ** 2)

    smooth = gaussian_filter(det_img, sigma=sigma_pix, mode="constant")
    thresh = 5.0 * sig_eff
    loc_max = (smooth == maximum_filter(smooth, size=5)) & (smooth >= thresh)
    py_idx, px_idx = np.where(loc_max)

    if len(py_idx) == 0:
        return (
            np.ones((STAMP_SIZE, STAMP_SIZE), dtype=bool),
            np.ones((STAMP_SIZE, STAMP_SIZE), dtype=bool),
            0,
        )

    px_arc = (px_idx - _HALF) * SCALE_R
    py_arc = (py_idx - _HALF) * SCALE_R
    dists0 = np.hypot(px_arc, py_arc)

    # Identify primary peak (nearest center within 0.75"); otherwise insert (0, 0)
    nearest = int(np.argmin(dists0))
    if dists0[nearest] <= 0.75:
        pri_x, pri_y = float(px_arc[nearest]), float(py_arc[nearest])
        nbr_mask = np.arange(len(px_arc)) != nearest
        nbr_x, nbr_y = px_arc[nbr_mask], py_arc[nbr_mask]
    else:
        pri_x, pri_y = 0.0, 0.0
        nbr_x, nbr_y = px_arc, py_arc

    n_nbr = len(nbr_x)
    if n_nbr == 0:
        return (
            np.ones((STAMP_SIZE, STAMP_SIZE), dtype=bool),
            np.ones((STAMP_SIZE, STAMP_SIZE), dtype=bool),
            0,
        )

    # Sky-coordinate Voronoi assignment on both r and z grids
    d_pri_r = (_X_R - pri_x) ** 2 + (_Y_R - pri_y) ** 2
    d_nbr_r = np.min((_X_R[None, :, :] - nbr_x[:, None, None]) ** 2 + (_Y_R[None, :, :] - nbr_y[:, None, None]) ** 2, axis=0)
    mask_r = d_pri_r <= d_nbr_r

    d_pri_z = (_X_Z - pri_x) ** 2 + (_Y_Z - pri_y) ** 2
    d_nbr_z = np.min((_X_Z[None, :, :] - nbr_x[:, None, None]) ** 2 + (_Y_Z[None, :, :] - nbr_y[:, None, None]) ** 2, axis=0)
    mask_z = d_pri_z <= d_nbr_z
    return mask_r, mask_z, n_nbr


def draw_scene_images(
    scene: dict,
    rot90: bool,
    g_pri: tuple[float, float],
    g_nbr: tuple[float, float],
    shear_pos: bool,
    achromatic: bool,
    nbr_filter: str = "all",  # "all", "cross_only", "r_bright", "r_faint", "r_drop"
) -> tuple[np.ndarray, np.ndarray]:
    """Draw exact CFIS r and Subaru HSC z stamps for a real Euclid Q1 scene."""
    pri = scene["pri"]
    g1p, g2p = g_pri
    g1n, g2n = g_nbr

    # Primary galaxy
    obj_pr = make_galsim_obj(pri, pri["fr"], rot90=rot90)
    obj_pz = make_galsim_obj(pri, pri["fz"], rot90=rot90)
    if g1p != 0.0 or g2p != 0.0:
        obj_pr = obj_pr.shear(g1=g1p, g2=g2p)
        obj_pz = obj_pz.shear(g1=g1p, g2=g2p)

    objs_r = [obj_pr]
    objs_z = [obj_pz]
    pri_zr_ratio = pri["fz"] / pri["fr"]

    for nb in scene["nbrs"]:
        if nbr_filter == "cross_only" and not nb["cross_z"]:
            continue
        if nbr_filter == "r_bright" and nb["mag_r"] >= 24.5:
            continue
        if nbr_filter == "r_faint" and nb["mag_r"] < 24.5:
            continue
        if nbr_filter == "r_drop" and not nb["r_drop"]:
            continue

        dx, dy = nb["dx"], nb["dy"]
        if rot90:
            dx, dy = -dy, dx

        # Shear neighbour position only in same-redshift (shared-shear) mode
        if shear_pos and (g1n != 0.0 or g2n != 0.0):
            dx_s = (1.0 + g1n) * dx + g2n * dy
            dy_s = g2n * dx + (1.0 - g1n) * dy
        else:
            dx_s, dy_s = dx, dy

        fr_n = nb["fr"]
        fz_n = fr_n * pri_zr_ratio if achromatic else nb["fz"]

        nr = make_galsim_obj(nb, fr_n, rot90=rot90)
        nz = make_galsim_obj(nb, fz_n, rot90=rot90)
        if g1n != 0.0 or g2n != 0.0:
            nr = nr.shear(g1=g1n, g2=g2n)
            nz = nz.shear(g1=g1n, g2=g2n)
        objs_r.append(nr.shift(dx=dx_s, dy=dy_s))
        objs_z.append(nz.shift(dx=dx_s, dy=dy_s))

    im_r = galsim.Convolve(galsim.Add(objs_r), _PSF_R).drawImage(
        nx=STAMP_SIZE, ny=STAMP_SIZE, scale=SCALE_R
    ).array
    im_z = galsim.Convolve(galsim.Add(objs_z), _PSF_Z).drawImage(
        nx=STAMP_SIZE, ny=STAMP_SIZE, scale=SCALE_Z
    ).array
    return im_r, im_z


def fit_metacal_per_image(
    im_r: np.ndarray,
    im_z: np.ndarray,
    band_mode: str,   # "r_only", "rz"
    seg_mode: str,    # "r_seg", "rz_seg", "noseg"
    noisy: bool,
    noise_r: np.ndarray | None,
    noise_z: np.ndarray | None,
    rng: np.random.RandomState,
) -> dict | None:
    """Run ngmix metacalibration with per-image Voronoi uberseg masking."""
    sig_r = NOISE_R if noisy else 1e-4 * NOISE_R
    sig_z = NOISE_Z if noisy else 1e-4 * NOISE_Z

    jr = ngmix.DiagonalJacobian(row=_HALF, col=_HALF, scale=SCALE_R)
    jz = ngmix.DiagonalJacobian(row=_HALF, col=_HALF, scale=SCALE_Z)

    ir = im_r + noise_r if (noisy and noise_r is not None) else im_r
    iz = im_z + noise_z if (noisy and noise_z is not None) else im_z

    or_ = ngmix.Observation(
        ir,
        weight=np.full_like(ir, 1.0 / (sig_r ** 2)),
        jacobian=jr,
        psf=ngmix.Observation(_PSF_R_IM, jacobian=jr),
    )
    oz_ = ngmix.Observation(
        iz,
        weight=np.full_like(iz, 1.0 / (sig_z ** 2)),
        jacobian=jz,
        psf=ngmix.Observation(_PSF_Z_IM, jacobian=jz),
    )

    # Always metacalibrate both bands together so r_seg and rz_seg see identical metacal shears
    mb = ngmix.MultiBandObsList()
    olr = ngmix.ObsList()
    olr.append(or_)
    olz = ngmix.ObsList()
    olz.append(oz_)
    mb.append(olr)
    mb.append(olz)

    try:
        mcal = ngmix.metacal.get_all_metacal(
            mb,
            psf="gauss",
            step=STEP,
            fixnoise=noisy,
            rng=rng,
            types=["noshear", "1p", "1m"],
        )
    except Exception:
        return None

    if band_mode == "r_only":
        prior = ngmix.joint_prior.PriorSimpleSep(
            ngmix.priors.CenPrior(0.0, 0.0, SCALE_R, SCALE_R, rng=rng),
            ngmix.priors.GPriorBA(0.3, rng=rng),
            ngmix.priors.FlatPrior(-10.0, 1e6, rng=rng),
            ngmix.priors.FlatPrior(-1e4, 1e9, rng=rng),
        )
    else:
        prior = ngmix.joint_prior.PriorSimpleSep(
            ngmix.priors.CenPrior(0.0, 0.0, SCALE_R, SCALE_R, rng=rng),
            ngmix.priors.GPriorBA(0.3, rng=rng),
            ngmix.priors.FlatPrior(-10.0, 1e6, rng=rng),
            [
                ngmix.priors.FlatPrior(-1e4, 1e9, rng=rng),
                ngmix.priors.FlatPrior(-1e4, 1e9, rng=rng),
            ],
        )

    out = {}
    n_peaks_noshear = 0
    for k in ("noshear", "1p", "1m"):
        mk_r = mcal[k][0][0]
        mk_z = mcal[k][1][0]
        mask_r, mask_z, n_nbr = detect_peaks_voronoi(mk_r.image, mk_z.image, seg_mode)
        if k == "noshear":
            n_peaks_noshear = n_nbr

        # Apply uberseg masks to weight maps
        wr = np.where(mask_r, mk_r.weight, 0.0)
        wz = np.where(mask_z, mk_z.weight, 0.0)
        obs_rk = ngmix.Observation(mk_r.image, weight=wr, jacobian=mk_r.jacobian, psf=mk_r.psf)
        obs_zk = ngmix.Observation(mk_z.image, weight=wz, jacobian=mk_z.jacobian, psf=mk_z.psf)

        if band_mode == "r_only":
            fit_obs = obs_rk
        else:
            fit_obs = ngmix.MultiBandObsList()
            lr = ngmix.ObsList()
            lr.append(obs_rk)
            lz = ngmix.ObsList()
            lz.append(obs_zk)
            fit_obs.append(lr)
            fit_obs.append(lz)

        try:
            b = ngmix.bootstrap.Bootstrapper(fit_obs)
            b.fit_psfs("gauss", 0.25)
            b.fit_max("gauss", {"lm_pars": {"maxfev": 2000}}, prior=prior)
            r = b.get_max_fitter().get_result()
            # Reconvolved PSF T from r-band PSF fit
            tpsf = float(obs_rk.psf.meta["result"]["T"]) if "result" in obs_rk.psf.meta else 0.25
            out[k] = (
                int(r["flags"]),
                float(r["g"][0]),
                float(r["g"][1]),
                float(r["T"]),
                tpsf,
                float(r["s2n"]),
            )
        except Exception:
            return None

    out["n_nbr_det"] = n_peaks_noshear
    return out


def _eval_scene_worker(args: tuple) -> dict:
    """Worker for one scene across all requested arms and both 0/90 rotations."""
    idx, suite_mode, arms, noisy, seed = args
    scene = _SCENES[idx]
    rng = np.random.RandomState(seed + idx * 97)

    results = {}
    # Pre-draw paired noise per rotation so all arms & +-gamma share identical noise!
    noises = {}
    if noisy:
        for rot_idx in (0, 1):
            noises[rot_idx] = (
                rng.normal(0.0, NOISE_R, size=(STAMP_SIZE, STAMP_SIZE)),
                rng.normal(0.0, NOISE_Z, size=(STAMP_SIZE, STAMP_SIZE)),
            )

    for arm in arms:
        arm_name, band_mode, seg_mode, achromatic, nbr_filter = arm
        arm_out = []
        for rot_idx in (0, 1):
            rot90 = bool(rot_idx == 1)
            nr, nz = noises[rot_idx] if noisy else (None, None)
            pm = []
            for sgn in (+1, -1):
                g_val = sgn * GAMMA_TRUE
                if suite_mode == "same_z":
                    g_pri = (g_val, 0.0)
                    g_nbr = (g_val, 0.0)
                    shear_pos = True
                elif suite_mode == "cross_z":
                    g_pri = (0.0, 0.0)
                    g_nbr = (g_val, 0.0)
                    shear_pos = False  # Physical cross-z: shape-only!
                else:
                    raise ValueError(suite_mode)

                im_r, im_z = draw_scene_images(
                    scene,
                    rot90=rot90,
                    g_pri=g_pri,
                    g_nbr=g_nbr,
                    shear_pos=shear_pos,
                    achromatic=achromatic,
                    nbr_filter=nbr_filter,
                )
                sub_rng = np.random.RandomState(seed + idx * 1009 + rot_idx * 17 + (0 if sgn > 0 else 3))
                res = fit_metacal_per_image(
                    im_r, im_z, band_mode=band_mode, seg_mode=seg_mode,
                    noisy=noisy, noise_r=nr, noise_z=nz, rng=sub_rng,
                )
                pm.append(res)
            arm_out.append(pm)
        results[arm_name] = arm_out

    # Scene metadata for subgroup slicing
    pri = scene["pri"]
    nbrs = scene["nbrs"]
    # Dominant neighbour (brightest in z)
    dom = max(nbrs, key=lambda n: n["fz"])
    return {
        "idx": idx,
        "tomo_bin": pri["tomo_bin"],
        "mag_r": pri["mag_r"],
        "rz_pri": pri["rz"],
        "dom_drz": dom["drz"],
        "dom_d": dom["d"],
        "dom_mag_r": dom["mag_r"],
        "dom_mag_z": dom["mag_z"],
        "has_rdrop": any(n["r_drop"] for n in nbrs),
        "has_r_faint": any(n["mag_r"] >= 24.5 for n in nbrs),
        "has_cross_z": any(n["cross_z"] for n in nbrs),
        "results": results,
    }


def summarize_arm(
    records: list[dict],
    arm_name: str,
    suite_mode: str,
    noisy: bool,
    mask_fn=None,
) -> dict:
    """Compute m (same_z) or R_cross (cross_z) with pair-matched 0/90 jackknife errors."""
    de1_list = []
    de2_list = []
    R11_list = []
    n_det_list = []

    # For noisy mode, also compute full R = R_gamma + R_S via selection
    pass_p_ns, pass_m_ns = [], []
    e1_p_ns, e1_m_ns, e2_p_ns, e2_m_ns = [], [], [], []
    e1_1p_all, e1_1m_all = [], []
    s_1p_e1, s_1m_e1 = [], []

    for rec in records:
        if mask_fn is not None and not mask_fn(rec):
            continue
        arm_out = rec["results"][arm_name]  # [rot0, rot1], each [plus, minus]

        if not noisy:
            # Strict 0/90 pair-matched noiseless estimator
            ok = True
            pair_de1, pair_de2, pair_R11, pair_nd = 0.0, 0.0, 0.0, 0.0
            for rot_idx in (0, 1):
                rp, rm = arm_out[rot_idx]
                if rp is None or rm is None:
                    ok = False
                    break
                if rp["noshear"][0] != 0 or rm["noshear"][0] != 0 or rp["1p"][0] != 0 or rp["1m"][0] != 0 or rm["1p"][0] != 0 or rm["1m"][0] != 0:
                    ok = False
                    break
                if abs(rp["noshear"][1]) > 0.99 or abs(rm["noshear"][1]) > 0.99:
                    ok = False
                    break
                pair_de1 += 0.5 * (rp["noshear"][1] - rm["noshear"][1]) / (2.0 * GAMMA_TRUE)
                pair_de2 += 0.5 * (rp["noshear"][2] - rm["noshear"][2]) / (2.0 * GAMMA_TRUE)
                R_p = (rp["1p"][1] - rp["1m"][1]) / (2.0 * STEP)
                R_m = (rm["1p"][1] - rm["1m"][1]) / (2.0 * STEP)
                pair_R11 += 0.25 * (R_p + R_m)
                pair_nd += 0.5 * rp["n_nbr_det"]
            if ok and np.isfinite(pair_de1) and np.isfinite(pair_R11) and abs(pair_R11) < 5.0:
                de1_list.append(pair_de1)
                de2_list.append(pair_de2)
                R11_list.append(pair_R11)
                n_det_list.append(pair_nd)
        else:
            # Noisy mode: UNIONS edge cuts (S/N > 7, T/T_PSF > 0.2, flags==0)
            def _pass(t):
                return (t[0] == 0) and (t[5] > 7.0) and (t[3] / max(t[4], 1e-4) > 0.2) and (abs(t[1]) < 0.99)

            for rot_idx in (0, 1):
                rp, rm = arm_out[rot_idx]
                if rp is None or rm is None:
                    continue
                if _pass(rp["noshear"]):
                    e1_p_ns.append(rp["noshear"][1])
                    e2_p_ns.append(rp["noshear"][2])
                    if rp["1p"][0] == 0 and rp["1m"][0] == 0:
                        e1_1p_all.append(rp["1p"][1])
                        e1_1m_all.append(rp["1m"][1])
                    n_det_list.append(rp["n_nbr_det"])
                if _pass(rm["noshear"]):
                    e1_m_ns.append(rm["noshear"][1])
                    e2_m_ns.append(rm["noshear"][2])
                    if rm["1p"][0] == 0 and rm["1m"][0] == 0:
                        e1_1p_all.append(rm["1p"][1])
                        e1_1m_all.append(rm["1m"][1])
                if _pass(rp["1p"]) and rp["noshear"][0] == 0:
                    s_1p_e1.append(rp["noshear"][1])
                if _pass(rp["1m"]) and rp["noshear"][0] == 0:
                    s_1m_e1.append(rp["noshear"][1])
                if _pass(rm["1p"]) and rm["noshear"][0] == 0:
                    s_1p_e1.append(rm["noshear"][1])
                if _pass(rm["1m"]) and rm["noshear"][0] == 0:
                    s_1m_e1.append(rm["noshear"][1])

                # Also collect paired fixed-selection for low-variance comparison
                if _pass(rp["noshear"]) and _pass(rm["noshear"]) and rp["1p"][0] == 0 and rp["1m"][0] == 0 and rm["1p"][0] == 0 and rm["1m"][0] == 0:
                    de1_list.append((rp["noshear"][1] - rm["noshear"][1]) / (2.0 * GAMMA_TRUE))
                    de2_list.append((rp["noshear"][2] - rm["noshear"][2]) / (2.0 * GAMMA_TRUE))
                    R11_list.append(0.5 * ((rp["1p"][1] - rp["1m"][1]) / (2.0 * STEP) + (rm["1p"][1] - rm["1m"][1]) / (2.0 * STEP)))

    if not noisy:
        n = len(de1_list)
        if n < 5:
            return {"n": n, "val_1e3": np.nan, "err_1e3": np.nan, "e2_1e3": np.nan, "R11": np.nan}
        de1 = np.asarray(de1_list)
        de2 = np.asarray(de2_list)
        R11 = np.asarray(R11_list)
        mean_R = float(np.mean(R11))
        ratio = float(np.mean(de1) / mean_R)
        val = (ratio - 1.0) if suite_mode == "same_z" else ratio
        # Leave-one-out / linearization SE on ratio
        if suite_mode == "same_z":
            resid = (de1 - ratio * R11) / mean_R
        else:
            resid = (de1 - ratio * R11) / mean_R
        err = float(np.std(resid, ddof=1) / np.sqrt(n))
        e2_val = float(np.mean(de2) / mean_R)
        e2_err = float(np.std(de2 / mean_R, ddof=1) / np.sqrt(n))
        # Bulk estimator (excluding catastrophic |de1 - expected| > 1.5 outliers, as in Run 8)
        target_de1 = 1.0 if suite_mode == "same_z" else 0.0
        bulk = np.abs(de1 - target_de1) < 1.5
        if np.sum(bulk) >= 5:
            b_mean_R = float(np.mean(R11[bulk]))
            b_ratio = float(np.mean(de1[bulk]) / b_mean_R)
            b_val = (b_ratio - 1.0) if suite_mode == "same_z" else b_ratio
            b_resid = (de1[bulk] - b_ratio * R11[bulk]) / b_mean_R
            b_err = float(np.std(b_resid, ddof=1) / np.sqrt(np.sum(bulk)))
        else:
            b_val, b_err = np.nan, np.nan
        return {
            "n": n,
            "n_bulk": int(np.sum(bulk)),
            "val_1e3": round(val * 1e3, 3),
            "err_1e3": round(err * 1e3, 3),
            "bulk_val_1e3": round(b_val * 1e3, 3) if np.isfinite(b_val) else np.nan,
            "bulk_err_1e3": round(b_err * 1e3, 3) if np.isfinite(b_err) else np.nan,
            "e2_1e3": round(e2_val * 1e3, 3),
            "e2_err_1e3": round(e2_err * 1e3, 3),
            "R11": round(mean_R, 5),
            "mean_nbr_det": round(float(np.mean(n_det_list)), 3),
        }
    else:
        n_p, n_m = len(e1_p_ns), len(e1_m_ns)
        if n_p < 10 or n_m < 10:
            return {"n": min(n_p, n_m), "val_1e3": np.nan, "err_1e3": np.nan}
        de1_full = (np.mean(e1_p_ns) - np.mean(e1_m_ns)) / (2.0 * GAMMA_TRUE)
        de2_full = (np.mean(e2_p_ns) - np.mean(e2_m_ns)) / (2.0 * GAMMA_TRUE)
        R_g = float(np.mean(np.asarray(e1_1p_all) - np.asarray(e1_1m_all)) / (2.0 * STEP))
        R_s = float((np.mean(s_1p_e1) - np.mean(s_1m_e1)) / (2.0 * STEP)) if (s_1p_e1 and s_1m_e1) else 0.0
        R_tot = R_g + R_s
        ratio = float(de1_full / R_tot)
        val = (ratio - 1.0) if suite_mode == "same_z" else ratio
        # Paired fixed-selection SE for precision
        n_pair = len(de1_list)
        if n_pair >= 5:
            de1_arr = np.asarray(de1_list)
            R11_arr = np.asarray(R11_list)
            rat_p = float(np.mean(de1_arr) / np.mean(R11_arr))
            val_p = (rat_p - 1.0) if suite_mode == "same_z" else rat_p
            err_p = float(np.std((de1_arr - rat_p * R11_arr) / np.mean(R11_arr), ddof=1) / np.sqrt(n_pair))
        else:
            val_p, err_p = np.nan, np.nan
        return {
            "n_pass_p": n_p,
            "n_pass_m": n_m,
            "n_paired": n_pair,
            "val_full_1e3": round(val * 1e3, 2),
            "val_paired_1e3": round(val_p * 1e3, 2),
            "err_paired_1e3": round(err_p * 1e3, 2),
            "e2_full_1e3": round(float(de2_full / R_tot) * 1e3, 2),
            "R_gamma": round(R_g, 4),
            "R_S": round(R_s, 4),
            "R_tot": round(R_tot, 4),
            "mean_nbr_det": round(float(np.mean(n_det_list)), 3) if n_det_list else 0.0,
        }


def paired_diff(records: list[dict], arm_a: str, arm_b: str, suite_mode: str, mask_fn=None) -> dict:
    """Exact paired difference (arm_a - arm_b) on identical scenes (cancels geometric variance)."""
    diffs = []
    for rec in records:
        if mask_fn is not None and not mask_fn(rec):
            continue
        vals = []
        ok = True
        for aname in (arm_a, arm_b):
            arm_out = rec["results"][aname]
            p_de1, p_R = 0.0, 0.0
            for rot_idx in (0, 1):
                rp, rm = arm_out[rot_idx]
                if rp is None or rm is None:
                    ok = False
                    break
                if rp["noshear"][0] != 0 or rm["noshear"][0] != 0 or rp["1p"][0] != 0 or rp["1m"][0] != 0 or rm["1p"][0] != 0 or rm["1m"][0] != 0:
                    ok = False
                    break
                if abs(rp["noshear"][1]) > 0.99 or abs(rm["noshear"][1]) > 0.99:
                    ok = False
                    break
                p_de1 += 0.5 * (rp["noshear"][1] - rm["noshear"][1]) / (2.0 * GAMMA_TRUE)
                p_R += 0.25 * ((rp["1p"][1] - rp["1m"][1]) / (2.0 * STEP) + (rm["1p"][1] - rm["1m"][1]) / (2.0 * STEP))
            if not ok or not np.isfinite(p_de1) or not np.isfinite(p_R) or abs(p_R) >= 5.0:
                ok = False
                break
            vals.append((p_de1, p_R))
        if ok:
            diffs.append(vals)
    n = len(diffs)
    if n < 5:
        return {"n": n, "diff_1e3": np.nan, "err_1e3": np.nan}
    de1_a = np.array([d[0][0] for d in diffs])
    R_a = np.array([d[0][1] for d in diffs])
    de1_b = np.array([d[1][0] for d in diffs])
    R_b = np.array([d[1][1] for d in diffs])
    ra = float(np.mean(de1_a) / np.mean(R_a))
    rb = float(np.mean(de1_b) / np.mean(R_b))
    delta = ra - rb
    # Paired jackknife SE on (ra - rb)
    ia = (de1_a - ra * R_a) / np.mean(R_a)
    ib = (de1_b - rb * R_b) / np.mean(R_b)
    err = float(np.std(ia - ib, ddof=1) / np.sqrt(n))
    return {"n": n, "diff_1e3": round(delta * 1e3, 3), "err_1e3": round(err * 1e3, 3)}


def run_suite(
    scenes: list[dict],
    suite_mode: str,
    arms: list[tuple],
    noisy: bool,
    n_workers: int,
    seed: int,
) -> list[dict]:
    tasks = [(i, suite_mode, arms, noisy, seed) for i in range(len(scenes))]
    if n_workers <= 1:
        _init_worker(scenes)
        return [_eval_scene_worker(t) for t in tasks]
    with Pool(processes=n_workers, initializer=_init_worker, initargs=(scenes,)) as pool:
        return pool.map(_eval_scene_worker, tasks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-lt2", type=int, default=400, help="Number of <2\" blend scenes")
    ap.add_argument("--n-2-5", type=int, default=400, help="Number of 2-5\" blend scenes")
    ap.add_argument("--n-noisy", type=int, default=200, help="Number of <2\" noisy scenes")
    ap.add_argument("--n-workers", type=int, default=2, help="Max 2 cores on epona")
    ap.add_argument("--out-json", type=str, default="validation/results/joint_rz_chromatic_blends.json")
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    t0 = time.time()
    print("Loading Euclid Q1 EDF-N chromatic blend catalogue...")
    data = load_euclid_blend_catalog()
    census = data["census"]
    print(f"Census: {census['n_pri_total']} primaries; <2\"={100*census['f_lt2_all']:.2f}%, "
          f"<2\" cross-z={100*census['f_lt2_cross_all']:.2f}%, "
          f"2-5\" cross-z={100*census['f_2_5_cross_all']:.2f}%, "
          f"r-drop <2\"={100*census['f_rdrop_lt2_all']:.2f}%, 2-5\"={100*census['f_rdrop_2_5_all']:.2f}%")

    rng = np.random.default_rng(args.seed)
    all_lt2 = data["scenes_lt2"]
    all_2_5 = data["scenes_2_5"]

    # Stratify <2" scenes: take up to n_lt2 (include all r-dropouts + random remainder!)
    rdrop_lt2 = [s for s in all_lt2 if any(n["r_drop"] for n in s["nbrs"])]
    other_lt2 = [s for s in all_lt2 if not any(n["r_drop"] for n in s["nbrs"])]
    n_take_lt2 = min(args.n_lt2, len(all_lt2))
    idx_lt2 = rng.choice(len(all_lt2), size=n_take_lt2, replace=False)
    scenes_lt2 = [all_lt2[i] for i in idx_lt2]

    # Separate dedicated r-dropout <2" sample (all of them!)
    scenes_rdrop_lt2 = rdrop_lt2

    # Cross-z <2" sample
    cross_lt2_all = [s for s in all_lt2 if any(n["cross_z"] for n in s["nbrs"])]
    n_take_cross = min(args.n_lt2, len(cross_lt2_all))
    idx_cross = rng.choice(len(cross_lt2_all), size=n_take_cross, replace=False)
    scenes_cross_lt2 = [cross_lt2_all[i] for i in idx_cross]

    # 2-5" cross-z sample
    n_take_25 = min(args.n_2_5, len(all_2_5))
    idx_25 = rng.choice(len(all_2_5), size=n_take_25, replace=False)
    scenes_2_5 = [all_2_5[i] for i in idx_25]

    out = {"census": census, "config": vars(args)}

    # --- Suite 1: Same-redshift (<2", gamma_shared = +-0.02) ---
    arms_s1 = [
        ("r_only", "r_only", "r_seg", False, "all"),
        ("rz_achrom", "rz", "r_seg", True, "all"),
        ("rz_true_rseg", "rz", "r_seg", False, "all"),
        ("rz_true_rzseg", "rz", "rz_seg", False, "all"),
    ]
    print(f"\n[Suite 1] Same-z <2\" blends (N={len(scenes_lt2)}, 4 arms, 2 rot)...")
    t1 = time.time()
    rec_s1 = run_suite(scenes_lt2, "same_z", arms_s1, noisy=False, n_workers=args.n_workers, seed=args.seed + 100)
    print(f"  Done in {time.time()-t1:.1f}s")
    s1_sum = {}
    for aname, *_ in arms_s1:
        s1_sum[aname] = summarize_arm(rec_s1, aname, "same_z", noisy=False)
        print(f"  {aname:15s}: m = {s1_sum[aname]['val_1e3']:+6.2f} +- {s1_sum[aname]['err_1e3']:.2f} x10^-3  (e2={s1_sum[aname]['e2_1e3']:+.2f}, R={s1_sum[aname]['R11']:.4f}, det={s1_sum[aname]['mean_nbr_det']:.2f})")
    s1_sum["diff_true_vs_achrom"] = paired_diff(rec_s1, "rz_true_rseg", "rz_achrom", "same_z")
    s1_sum["diff_rzseg_vs_rseg"] = paired_diff(rec_s1, "rz_true_rzseg", "rz_true_rseg", "same_z")
    s1_sum["diff_rz_vs_r"] = paired_diff(rec_s1, "rz_true_rseg", "r_only", "same_z")
    print(f"  Paired Delta m (true - achrom): {s1_sum['diff_true_vs_achrom']['diff_1e3']:+.2f} +- {s1_sum['diff_true_vs_achrom']['err_1e3']:.2f} x10^-3")
    print(f"  Paired Delta m (rzseg - rseg):  {s1_sum['diff_rzseg_vs_rseg']['diff_1e3']:+.2f} +- {s1_sum['diff_rzseg_vs_rseg']['err_1e3']:.2f} x10^-3")
    print(f"  Paired Delta m (rz - r_only):   {s1_sum['diff_rz_vs_r']['diff_1e3']:+.2f} +- {s1_sum['diff_rz_vs_r']['err_1e3']:.2f} x10^-3")

    # Slice Suite 1 by Delta(r-z) and tomo_bin
    s1_by_bin = {}
    for bi, (bname, zlo, zhi) in enumerate(TOMO_BINS):
        fn = lambda r, b=bi: r["tomo_bin"] == b
        s1_by_bin[bname] = {aname: summarize_arm(rec_s1, aname, "same_z", False, mask_fn=fn) for aname, *_ in arms_s1}
        s1_by_bin[bname]["diff_true_vs_achrom"] = paired_diff(rec_s1, "rz_true_rseg", "rz_achrom", "same_z", mask_fn=fn)
        s1_by_bin[bname]["diff_rz_vs_r"] = paired_diff(rec_s1, "rz_true_rseg", "r_only", "same_z", mask_fn=fn)
    s1_by_drz = {}
    for lbl, fn in [
        ("blue_nbr (drz<-0.4)", lambda r: r["dom_drz"] < -0.4),
        ("mid_nbr (-0.4..+0.4)", lambda r: -0.4 <= r["dom_drz"] <= 0.4),
        ("red_nbr (drz>+0.4)", lambda r: r["dom_drz"] > 0.4),
    ]:
        s1_by_drz[lbl] = {
            aname: summarize_arm(rec_s1, aname, "same_z", False, mask_fn=fn) for aname, *_ in arms_s1
        }
        s1_by_drz[lbl]["diff_true_vs_achrom"] = paired_diff(rec_s1, "rz_true_rseg", "rz_achrom", "same_z", mask_fn=fn)
    out["suite1_same_z_lt2"] = {"overall": s1_sum, "by_bin": s1_by_bin, "by_drz": s1_by_drz}

    # --- Suite 2: Cross-redshift (<2", gamma_nbr = +-0.02, shape-only) ---
    arms_s2 = [
        ("r_only", "r_only", "r_seg", False, "cross_only"),
        ("rz_achrom", "rz", "r_seg", True, "cross_only"),
        ("rz_true_rseg", "rz", "r_seg", False, "cross_only"),
        ("rz_true_rzseg", "rz", "rz_seg", False, "cross_only"),
        ("rz_true_noseg", "rz", "noseg", False, "cross_only"),
    ]
    print(f"\n[Suite 2] Cross-z <2\" blends (N={len(scenes_cross_lt2)}, 5 arms, 2 rot)...")
    t2 = time.time()
    rec_s2 = run_suite(scenes_cross_lt2, "cross_z", arms_s2, noisy=False, n_workers=args.n_workers, seed=args.seed + 200)
    print(f"  Done in {time.time()-t2:.1f}s")
    s2_sum = {}
    for aname, *_ in arms_s2:
        s2_sum[aname] = summarize_arm(rec_s2, aname, "cross_z", noisy=False)
        print(f"  {aname:15s}: R_cross = {s2_sum[aname]['val_1e3']:+6.2f} +- {s2_sum[aname]['err_1e3']:.2f} x10^-3  (e2={s2_sum[aname]['e2_1e3']:+.2f}, det={s2_sum[aname]['mean_nbr_det']:.2f})")
    s2_sum["diff_true_vs_achrom"] = paired_diff(rec_s2, "rz_true_rseg", "rz_achrom", "cross_z")
    s2_sum["diff_rz_vs_r"] = paired_diff(rec_s2, "rz_true_rseg", "r_only", "cross_z")
    s2_sum["diff_rzseg_vs_rseg"] = paired_diff(rec_s2, "rz_true_rzseg", "rz_true_rseg", "cross_z")

    # Slice Suite 2 by tomographic bin AND by Delta(r-z)
    s2_by_bin = {}
    print("  By primary tomographic bin (per-blend R_cross [x10^-3]):")
    for bi, (bname, zlo, zhi) in enumerate(TOMO_BINS):
        fn = lambda r, b=bi: r["tomo_bin"] == b
        s2_by_bin[bname] = {aname: summarize_arm(rec_s2, aname, "cross_z", False, mask_fn=fn) for aname, *_ in arms_s2}
        s2_by_bin[bname]["diff_true_vs_achrom"] = paired_diff(rec_s2, "rz_true_rseg", "rz_achrom", "cross_z", mask_fn=fn)
        s2_by_bin[bname]["diff_rz_vs_r"] = paired_diff(rec_s2, "rz_true_rseg", "r_only", "cross_z", mask_fn=fn)
        f_cross_bin = census["bin_has_lt2_cross"][bname] / census["bin_total_pri"][bname]
        s2_by_bin[bname]["f_lt2_cross"] = round(f_cross_bin, 5)
        r_v = s2_by_bin[bname]["r_only"]["val_1e3"]
        rz_v = s2_by_bin[bname]["rz_true_rseg"]["val_1e3"]
        ach_v = s2_by_bin[bname]["rz_achrom"]["val_1e3"]
        print(f"    {bname} (f={100*f_cross_bin:.2f}%): r_only={r_v:+.1f}, rz_achrom={ach_v:+.1f}, rz_true={rz_v:+.1f} | Delta(true-achrom)={s2_by_bin[bname]['diff_true_vs_achrom']['diff_1e3']:+.2f}+-{s2_by_bin[bname]['diff_true_vs_achrom']['err_1e3']:.2f}")

    s2_by_drz = {}
    print("  By neighbour color contrast Delta(r-z):")
    for lbl, fn in [
        ("blue_nbr (drz<-0.4)", lambda r: r["dom_drz"] < -0.4),
        ("mid_nbr (-0.4..+0.4)", lambda r: -0.4 <= r["dom_drz"] <= 0.4),
        ("red_nbr (drz>+0.4)", lambda r: r["dom_drz"] > 0.4),
    ]:
        s2_by_drz[lbl] = {aname: summarize_arm(rec_s2, aname, "cross_z", False, mask_fn=fn) for aname, *_ in arms_s2}
        s2_by_drz[lbl]["diff_true_vs_achrom"] = paired_diff(rec_s2, "rz_true_rseg", "rz_achrom", "cross_z", mask_fn=fn)
        s2_by_drz[lbl]["diff_rz_vs_r"] = paired_diff(rec_s2, "rz_true_rseg", "r_only", "cross_z", mask_fn=fn)
        print(f"    {lbl:22s}: r_only={s2_by_drz[lbl]['r_only']['val_1e3']:+.1f}, rz_achrom={s2_by_drz[lbl]['rz_achrom']['val_1e3']:+.1f}, rz_true={s2_by_drz[lbl]['rz_true_rseg']['val_1e3']:+.1f} | Delta(true-achrom)={s2_by_drz[lbl]['diff_true_vs_achrom']['diff_1e3']:+.2f}+-{s2_by_drz[lbl]['diff_true_vs_achrom']['err_1e3']:.2f}")

    out["suite2_cross_z_lt2"] = {"overall": s2_sum, "by_bin": s2_by_bin, "by_drz": s2_by_drz}

    # --- Suite 2b: Dedicated ALL r-dropout (<2", r>=24.5 & z<24.0) cross-z + same-z test ---
    if len(scenes_rdrop_lt2) >= 10:
        print(f"\n[Suite 2b] Dedicated ALL r-dropout <2\" neighbours (N={len(scenes_rdrop_lt2)})...")
        arms_rd = [
            ("r_only", "r_only", "r_seg", False, "r_drop"),
            ("rz_true_rseg", "rz", "r_seg", False, "r_drop"),
            ("rz_true_rzseg", "rz", "rz_seg", False, "r_drop"),
        ]
        rec_rd = run_suite(scenes_rdrop_lt2, "cross_z", arms_rd, noisy=False, n_workers=args.n_workers, seed=args.seed + 250)
        rd_sum = {aname: summarize_arm(rec_rd, aname, "cross_z", False) for aname, *_ in arms_rd}
        rd_sum["diff_rz_vs_r"] = paired_diff(rec_rd, "rz_true_rseg", "r_only", "cross_z")
        rd_sum["diff_rzseg_vs_rseg"] = paired_diff(rec_rd, "rz_true_rzseg", "rz_true_rseg", "cross_z")
        for aname, *_ in arms_rd:
            print(f"  r-drop {aname:15s}: R_cross = {rd_sum[aname]['val_1e3']:+6.2f} +- {rd_sum[aname]['err_1e3']:.2f} x10^-3 (det={rd_sum[aname]['mean_nbr_det']:.2f})")
        out["suite2b_rdrop_lt2"] = rd_sum

    # --- Suite 3: Cross-redshift 2-5" blends (testing 2" cutoff in joint r+z!) ---
    arms_s3 = [
        ("r_only", "r_only", "r_seg", False, "cross_only"),
        ("rz_true_rseg", "rz", "r_seg", False, "cross_only"),
        ("rz_true_rzseg", "rz", "rz_seg", False, "cross_only"),
        ("rz_true_noseg", "rz", "noseg", False, "cross_only"),
        ("rz_faint_rseg", "rz", "r_seg", False, "r_faint"),
    ]
    print(f"\n[Suite 3] Cross-z 2-5\" blends (N={len(scenes_2_5)}, 5 arms, 2 rot)...")
    t3 = time.time()
    rec_s3 = run_suite(scenes_2_5, "cross_z", arms_s3, noisy=False, n_workers=args.n_workers, seed=args.seed + 300)
    print(f"  Done in {time.time()-t3:.1f}s")
    s3_sum = {}
    for aname, *_ in arms_s3:
        s3_sum[aname] = summarize_arm(rec_s3, aname, "cross_z", noisy=False)
        print(f"  {aname:15s}: R_cross(2-5\") = {s3_sum[aname]['val_1e3']:+6.2f} +- {s3_sum[aname]['err_1e3']:.2f} (bulk {s3_sum[aname]['bulk_val_1e3']:+.2f} +- {s3_sum[aname]['bulk_err_1e3']:.2f}) x10^-3 (e2={s3_sum[aname]['e2_1e3']:+.2f}, det={s3_sum[aname]['mean_nbr_det']:.2f})")
    s3_sum["diff_rz_vs_r"] = paired_diff(rec_s3, "rz_true_rseg", "r_only", "cross_z")
    s3_sum["diff_rzseg_vs_rseg"] = paired_diff(rec_s3, "rz_true_rzseg", "rz_true_rseg", "cross_z")
    out["suite3_cross_z_2_5"] = s3_sum

    # --- Suite 4: Full paired-noise verification on <2" cross-z and same-z ---
    n_ny = min(args.n_noisy, len(scenes_cross_lt2))
    scenes_ny = scenes_cross_lt2[:n_ny]
    arms_s4 = [
        ("r_only", "r_only", "r_seg", False, "cross_only"),
        ("rz_achrom", "rz", "r_seg", True, "cross_only"),
        ("rz_true_rseg", "rz", "r_seg", False, "cross_only"),
    ]
    print(f"\n[Suite 4] Paired-noise cross-z <2\" verification (N={n_ny}, fixnoise=True)...")
    t4 = time.time()
    rec_s4 = run_suite(scenes_ny, "cross_z", arms_s4, noisy=True, n_workers=args.n_workers, seed=args.seed + 400)
    print(f"  Done in {time.time()-t4:.1f}s")
    s4_sum = {}
    for aname, *_ in arms_s4:
        s4_sum[aname] = summarize_arm(rec_s4, aname, "cross_z", noisy=True)
        print(f"  noisy {aname:13s}: full={s4_sum[aname]['val_full_1e3']:+6.1f}, paired={s4_sum[aname]['val_paired_1e3']:+6.1f} +- {s4_sum[aname]['err_paired_1e3']:.1f} x10^-3 (R_tot={s4_sum[aname]['R_tot']:.3f})")
    s4_sum["diff_true_vs_achrom"] = paired_diff(rec_s4, "rz_true_rseg", "rz_achrom", "cross_z")
    s4_sum["diff_rz_vs_r"] = paired_diff(rec_s4, "rz_true_rseg", "r_only", "cross_z")
    print(f"  noisy paired Delta(true-achrom): {s4_sum['diff_true_vs_achrom']['diff_1e3']:+.1f} +- {s4_sum['diff_true_vs_achrom']['err_1e3']:.1f} x10^-3")
    out["suite4_noisy_cross_lt2"] = s4_sum

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path} (total wall time: {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
