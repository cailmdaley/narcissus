"""Real-data validation of narcissus.redshift.calibration and narcissus.redshift.redshift_clustering on UNIONS DR6 + CANFAR HATS zensus/20261122.

Stages (--part):
  - prep  : clean UNIONS DR6 galaxy selection, 1" cross-match to zensus/20261122,
            4 equal-count BPZ tomographic bins on [0.10, 1.20], and WZ footprint
            masks + uniform randoms under $SCRATCH/unions-nz/work/.
  - som   : Euclidean & noise-aware asinh SOMs, Ward cell grouping, gold selection,
            direct calibration across calibrator sets / SOM sizes / group counts,
            zero-point autodiff derivatives, bootstrap & 3sDir ensembles, and
            cosmic-shear WL-modes compression.
  - wz    : TreeCorr w_ur(z) and w_rr(z) with 48-patch jackknife covariance on
            DESI DR1 and SDSS DR17 at 1.5-5 and 5-15 cMpc, forward clustering +
            magnification operators, and shift-stretch + mode fits across scale
            cuts, bias priors, magnification, w_mm(z), and covariance choices.
  - plots : write validation/results/unions_photometry_nz.json and three figures under
            docs/figures/ in docs/assets/narcissus.mplstyle.
  - all   : run prep -> som -> wz -> plots sequentially.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology import theory
from narcissus.redshift import calibration as rz
from narcissus.redshift import redshift_clustering as wz

ROOT = Path(__file__).resolve().parents[1]
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
FIGURES_DIR = ROOT / "docs" / "figures"
RESULTS_DIR = ROOT / "validation" / "results"
FIGURES_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

SCRATCH = Path(os.environ.get("SCRATCH", "/scratch/cdaley")) / "unions-nz"
STAGED_DIR = SCRATCH / "staged"
WORK_DIR = SCRATCH / "work"
WORK_DIR.mkdir(parents=True, exist_ok=True)

# UNIONS v2 conventions (sp_validation/config/calibration/nz/v2.yaml)
Z2_OFFSET = -0.1104888916015625
BPZ_RANGE = (0.10, 1.20)
N_BINS = 4
RA_MIN, RA_MAX = 202.0, 226.0
DEC_MIN, DEC_MAX = 42.0, 54.5
PATCH_AREA_DEG2 = (
    (RA_MAX - RA_MIN)
    * (math.sin(math.radians(DEC_MAX)) - math.sin(math.radians(DEC_MIN)))
    * (180.0 / math.pi)
)
EGS_BOX = (213.0, 217.0, 51.5, 54.0)

COSMO = theory.Cosmology(
    omega_m=0.3153, omega_b=0.0493, h=0.6736, sigma_8=0.811, A_s=None
)


def sph2xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    r = np.radians(ra_deg)
    d = np.radians(dec_deg)
    cd = np.cos(d)
    return np.column_stack([cd * np.cos(r), cd * np.sin(r), np.sin(d)])


def ugriz_features(mag: np.ndarray) -> np.ndarray:
    """UNIONS 11-feature vector: all 10 ugriz colours plus r magnitude."""
    cols = [mag[:, i] - mag[:, j] for i in range(5) for j in range(i + 1, 5)]
    cols.append(mag[:, 2])
    return np.column_stack(cols)


def ugriz_features_jax(mag: jax.Array) -> jax.Array:
    cols = [mag[:, i] - mag[:, j] for i in range(5) for j in range(i + 1, 5)]
    cols.append(mag[:, 2])
    return jnp.stack(cols, axis=-1)


def quantile_bpz_edges(photoz: np.ndarray, n_bins: int = 4, z_range: tuple[float, float] = BPZ_RANGE) -> np.ndarray:
    """Equal-count BPZ bin edges matching sp_validation.nz.calibration.quantile_edges."""
    lo, hi = z_range
    keep = np.isfinite(photoz) & (photoz >= lo) & (photoz < hi)
    vals, inv = np.unique(photoz[keep], return_inverse=True)
    below = np.r_[0, np.cumsum(np.bincount(inv))]
    targets = np.arange(1, n_bins) / n_bins * below[-1]
    inner = vals[np.abs(below[:-1, None] - targets).argmin(axis=0)]
    return np.r_[lo, inner, hi].astype(np.float64)


def combine_z_z2(mag6: np.ndarray, flux6: np.ndarray, fluxerr6: np.ndarray, flag6: np.ndarray):
    """Fill missing canonical z from Pan-STARRS z2 + Z2_OFFSET."""
    mag5 = mag6[:, :5].astype(np.float64).copy()
    flux5 = flux6[:, :5].astype(np.float64).copy()
    ferr5 = fluxerr6[:, :5].astype(np.float64).copy()
    flag5 = flag6[:, :5].astype(np.int16).copy()

    z_ok = np.isfinite(mag5[:, 4]) & (mag5[:, 4] > 0.0) & (mag5[:, 4] < 50.0) & (flag5[:, 4] == 0)
    z2_ok = np.isfinite(mag6[:, 5]) & (mag6[:, 5] > 0.0) & (mag6[:, 5] < 50.0) & (flag6[:, 5] == 0)
    use_z2 = (~z_ok) & z2_ok
    scale_z2 = 10.0 ** (-0.4 * Z2_OFFSET)
    mag5[use_z2, 4] = mag6[use_z2, 5] + Z2_OFFSET
    flux5[use_z2, 4] = flux6[use_z2, 5] * scale_z2
    ferr5[use_z2, 4] = fluxerr6[use_z2, 5] * scale_z2
    flag5[use_z2, 4] = 0
    return mag5, flux5, ferr5, flag5, use_z2


# ---------------------------------------------------------------------------
# Stage 1: Data preparation, cross-match, tomographic binning, WZ randoms
# ---------------------------------------------------------------------------


def run_prep() -> dict:
    t0 = time.perf_counter()
    print("=== Stage 1: Preparing UNIONS DR6 + zensus/20261122 arrays ===", flush=True)

    unions_pq = STAGED_DIR / "unions_dr6_patch.parquet"
    zensus_pq = STAGED_DIR / "zensus_20261122_specz_patch.parquet"
    tu = pq.read_table(unions_pq)
    tz = pq.read_table(zensus_pq)
    n_unions_raw = tu.num_rows
    print(f"Loaded UNIONS DR6: {n_unions_raw:,} rows; zensus spec: {tz.num_rows:,} rows", flush=True)

    ra_u = tu["ALPHA_J2000"].to_numpy().astype(np.float64)
    dec_u = tu["DELTA_J2000"].to_numpy().astype(np.float64)
    flag_sx = tu["Flag"].to_numpy().astype(np.int16)
    flux_rad = tu["FLUX_RADIUS"].to_numpy().astype(np.float32)
    mu_max = tu["MU_MAX"].to_numpy().astype(np.float32)
    mag_auto = tu["MAG_AUTO"].to_numpy().astype(np.float32)
    z_b = tu["Z_B"].to_numpy().astype(np.float64)
    odds = tu["ODDS"].to_numpy().astype(np.float32)

    bands6 = ("u", "g", "r", "i", "z", "z2")
    mag6 = np.column_stack([tu[f"MAG_GAAP_{b}"].to_numpy() for b in bands6])
    flux6 = np.column_stack([tu[f"FLUX_GAAP_{b}"].to_numpy() for b in bands6])
    ferr6 = np.column_stack([tu[f"FLUXERR_GAAP_{b}"].to_numpy() for b in bands6])
    flag6 = np.column_stack([tu[f"FLAG_GAAP_{b}"].to_numpy() for b in bands6])
    del tu

    mag5, flux5, ferr5, flag5, used_z2 = combine_z_z2(mag6, flux6, ferr6, flag6)
    del mag6, flux6, ferr6, flag6

    det5 = np.all(np.isfinite(mag5) & (mag5 > 0.0) & (mag5 < 50.0) & (flag5 == 0), axis=1)
    flux_ok = np.all(np.isfinite(flux5) & np.isfinite(ferr5) & (ferr5 > 0.0), axis=1)
    # Extended galaxy morphology + lensing-like r-band depth cut
    gal_morph = (
        (flag_sx == 0)
        & np.isfinite(flux_rad) & (flux_rad > 2.2)
        & np.isfinite(mu_max) & np.isfinite(mag_auto) & ((mu_max - mag_auto) > -0.6)
        & (mag5[:, 2] > 18.0) & (mag5[:, 2] < 24.5)
    )
    in_bpz = np.isfinite(z_b) & (z_b >= BPZ_RANGE[0]) & (z_b < BPZ_RANGE[1])
    clean_gal = det5 & flux_ok & gal_morph
    src_keep = clean_gal & in_bpz

    print(
        f"Selection counts: raw={n_unions_raw:,} | det5={det5.sum():,} | "
        f"clean_gal(r<24.5)={clean_gal.sum():,} | in_BPZ[0.1,1.2]={src_keep.sum():,} "
        f"(z2 fallback={used_z2[src_keep].sum():,})",
        flush=True,
    )

    # Check star rejection on all det5 objects matched to zensus
    ra_z = tz["ra"].to_numpy().astype(np.float64)
    dec_z = tz["dec"].to_numpy().astype(np.float64)
    zspec = tz["zspec"].to_numpy().astype(np.float64)
    wspec = tz["wspec"].to_numpy().astype(np.float32)
    pgal = tz["prob_gal"].to_numpy().astype(np.float32)
    pstr = tz["prob_str"].to_numpy().astype(np.float32)
    conf = tz["conflict_zspec"].to_numpy().astype(bool)
    sref = np.array(tz["spec_refs"].to_pylist(), dtype=object)
    del tz

    z_clean = np.isfinite(zspec) & (zspec > 0.002) & (zspec < 4.5) & (wspec >= 0.95) & (~conf) & (pgal >= 0.5)
    z_desi = z_clean & np.array(["desi_dr1" in str(x) for x in sref])
    z_sdss = z_clean & np.array(["sdss_specobj_dr17-legacy" in str(x) for x in sref])
    z_deep23 = z_clean & np.array([("deep2_final" in str(x)) or ("deep3_final" in str(x)) for x in sref])

    # Build source arrays (in BPZ [0.10, 1.20])
    s_idx = np.flatnonzero(src_keep)
    s_ra = ra_u[s_idx]
    s_dec = dec_u[s_idx]
    s_mag = mag5[s_idx].astype(np.float32)
    s_flux = flux5[s_idx].astype(np.float32)
    s_ferr = ferr5[s_idx].astype(np.float32)
    s_zb = z_b[s_idx].astype(np.float64)
    s_odds = odds[s_idx]

    bpz_edges = quantile_bpz_edges(s_zb, n_bins=N_BINS, z_range=BPZ_RANGE)
    s_bins = np.searchsorted(bpz_edges, s_zb, side="right").astype(np.int8) - 1
    s_bins = np.clip(s_bins, 0, N_BINS - 1)
    print(f"BPZ equal-count edges: {np.round(bpz_edges, 4)}", flush=True)
    for b in range(N_BINS):
        m = s_bins == b
        print(
            f"  Bin {b+1} [{bpz_edges[b]:.3f}, {bpz_edges[b+1]:.3f}): "
            f"N={m.sum():,} ({m.sum() / (PATCH_AREA_DEG2 * 3600.0):.2f} arcmin^-2), "
            f"med_r={np.median(s_mag[m, 2]):.2f}, mean_ZB={np.mean(s_zb[m]):.4f}",
            flush=True,
        )

    # Cross-match clean spectroscopic galaxies to ALL clean_gal UNIONS objects (not only BPZ [0.1,1.2],
    # so we can also inspect out-of-range objects and keep exact UNIONS bin-matched calibrators)
    cg_idx = np.flatnonzero(clean_gal)
    print(f"Building 3D KDTree on {len(cg_idx):,} clean UNIONS galaxies for 1\" spec-z match...", flush=True)
    tree = cKDTree(sph2xyz(ra_u[cg_idx], dec_u[cg_idx]))

    # Check star contamination rate among clean_gal using zensus stars
    z_star = np.isfinite(pstr) & (pstr >= 0.8)
    if z_star.any():
        d_st, _ = tree.query(sph2xyz(ra_z[z_star], dec_z[z_star]), distance_upper_bound=np.radians(1.0 / 3600.0))
        n_star_matched = int(np.isfinite(d_st).sum())
    else:
        n_star_matched = 0

    zc_idx = np.flatnonzero(z_clean)
    d_gal, nn = tree.query(sph2xyz(ra_z[zc_idx], dec_z[zc_idx]), distance_upper_bound=np.radians(1.0 / 3600.0))
    ok_m = np.isfinite(d_gal)
    # Deduplicate if two spec entries match the same UNIONS object (keep closest)
    u_matched_local = nn[ok_m]
    z_matched_global = zc_idx[ok_m]
    d_matched = d_gal[ok_m]
    order_d = np.argsort(d_matched)
    _, uniq_pos = np.unique(u_matched_local[order_d], return_index=True)
    keep_m = order_d[uniq_pos]

    u_cal_idx = cg_idx[u_matched_local[keep_m]]
    z_cal_idx = z_matched_global[keep_m]

    cal_ra = ra_u[u_cal_idx]
    cal_dec = dec_u[u_cal_idx]
    cal_mag = mag5[u_cal_idx].astype(np.float32)
    cal_flux = flux5[u_cal_idx].astype(np.float32)
    cal_ferr = ferr5[u_cal_idx].astype(np.float32)
    cal_zb = z_b[u_cal_idx].astype(np.float64)
    cal_zspec = zspec[z_cal_idx].astype(np.float64)
    cal_wspec = wspec[z_cal_idx].astype(np.float32)
    cal_is_desi = z_desi[z_cal_idx]
    cal_is_sdss = z_sdss[z_cal_idx]
    cal_is_deep23 = z_deep23[z_cal_idx]
    cal_in_egs = (
        (cal_ra >= EGS_BOX[0]) & (cal_ra <= EGS_BOX[1])
        & (cal_dec >= EGS_BOX[2]) & (cal_dec <= EGS_BOX[3])
    )
    cal_in_bpz = np.isfinite(cal_zb) & (cal_zb >= bpz_edges[0]) & (cal_zb < bpz_edges[-1])
    cal_bins = np.full(len(cal_zb), -1, dtype=np.int8)
    cal_bins[cal_in_bpz] = np.clip(
        np.searchsorted(bpz_edges, cal_zb[cal_in_bpz], side="right") - 1, 0, N_BINS - 1
    )

    dz_rel = (cal_zb[cal_in_bpz] - cal_zspec[cal_in_bpz]) / (1.0 + cal_zspec[cal_in_bpz])
    bpz_nmad = float(1.4826 * np.median(np.abs(dz_rel - np.median(dz_rel))))
    bpz_out15 = float(np.mean(np.abs(dz_rel) > 0.15))
    print(
        f"Matched clean calibrators: total={len(cal_zspec):,}, in_BPZ={cal_in_bpz.sum():,}, "
        f"DESI={cal_is_desi.sum():,}, SDSS={cal_is_sdss.sum():,}, "
        f"EGS DEEP2/3={(cal_is_deep23 & cal_in_egs).sum():,}, "
        f"BPZ NMAD={bpz_nmad:.4f}, outlier(>0.15)={100*bpz_out15:.2f}%, "
        f"star_matches={n_star_matched:,}",
        flush=True,
    )

    # Save SOM inputs
    np.savez(
        WORK_DIR / "unions_sources.npz",
        ra=s_ra, dec=s_dec, mag=s_mag, flux=s_flux, ferr=s_ferr,
        z_b=s_zb, odds=s_odds, tomo_bin=s_bins, bpz_edges=bpz_edges,
    )
    np.savez(
        WORK_DIR / "unions_calibrators.npz",
        ra=cal_ra, dec=cal_dec, mag=cal_mag, flux=cal_flux, ferr=cal_ferr,
        z_b=cal_zb, z_spec=cal_zspec, wspec=cal_wspec, tomo_bin=cal_bins,
        is_desi=cal_is_desi, is_sdss=cal_is_sdss, is_deep23=cal_is_deep23, in_egs=cal_in_egs,
    )

    # Build clean WZ footprint masks (nside=128 RING) & uniform randoms
    # Verify uniform UNIONS density per nside=128 pixel (0.21 deg^2 each)
    nside = 128
    npix = hp.nside2npix(nside)
    pix_ra, pix_dec = hp.pix2ang(nside, np.arange(npix), nest=False, lonlat=True)
    # Require pixel centre well inside box (>0.25 deg margin so every kept pixel is 100% covered)
    in_inner = (
        (pix_ra >= RA_MIN + 0.25) & (pix_ra <= RA_MAX - 0.25)
        & (pix_dec >= DEC_MIN + 0.25) & (pix_dec <= DEC_MAX - 0.25)
    )
    u_pix = hp.ang2pix(nside, s_ra, s_dec, nest=False, lonlat=True)
    u_cnt = np.bincount(u_pix, minlength=npix)
    med_u = float(np.median(u_cnt[in_inner]))
    unions_mask = in_inner & (u_cnt >= 0.4 * med_u)

    # Exclude EGS deep rosette and NE DESI low-completeness corner for clean DESI WZ mask
    egs_excl = (pix_ra >= 212.0) & (pix_ra <= 217.5) & (pix_dec >= 50.5) & (pix_dec <= 54.5)
    ne_excl = (pix_ra >= 218.5) & (pix_dec >= 50.5)
    # Restrict DESI mask to pixels observed in BOTH bright time (BGS, z<0.45) and
    # single-pass dark time (LRG+ELG, z>0.55), avoiding Y1 dark-time gaps and overlap hotspots.
    desi_lo_cnt = np.bincount(
        hp.ang2pix(nside, ra_z[z_desi & (zspec < 0.45)], dec_z[z_desi & (zspec < 0.45)], nest=False, lonlat=True),
        minlength=npix,
    )
    desi_hi_cnt = np.bincount(
        hp.ang2pix(nside, ra_z[z_desi & (zspec > 0.55)], dec_z[z_desi & (zspec > 0.55)], nest=False, lonlat=True),
        minlength=npix,
    )
    desi_mask = unions_mask & (~egs_excl) & (~ne_excl) & (desi_lo_cnt >= 60) & (desi_hi_cnt >= 30) & (desi_hi_cnt <= 110)

    # SDSS DR17 mask: uniform everywhere outside EGS eBOSS/TDSS bump
    sdss_egs_excl = (pix_ra >= 212.5) & (pix_ra <= 217.5) & (pix_dec >= 51.5) & (pix_dec <= 54.5)
    sdss_pix = hp.ang2pix(nside, ra_z[z_sdss], dec_z[z_sdss], nest=False, lonlat=True)
    sdss_cnt = np.bincount(sdss_pix, minlength=npix)
    sdss_mask = unions_mask & (~sdss_egs_excl) & (sdss_cnt >= 10)

    pix_area = hp.nside2pixarea(nside, degrees=True)
    area_unions_mask = float(unions_mask.sum() * pix_area)
    area_desi_mask = float(desi_mask.sum() * pix_area)
    area_sdss_mask = float(sdss_mask.sum() * pix_area)
    print(
        f"WZ masks (nside={nside}, pix={pix_area:.3f} deg^2): "
        f"UNIONS={area_unions_mask:.1f} deg^2 ({unions_mask.sum()} pix), "
        f"DESI={area_desi_mask:.1f} deg^2 ({desi_mask.sum()} pix), "
        f"SDSS={area_sdss_mask:.1f} deg^2 ({sdss_mask.sum()} pix)",
        flush=True,
    )

    # Generate high-density uniform randoms on the rectangle, then filter by mask
    rng = np.random.default_rng(202612)
    n_rand_draw = 3_000_000
    r_ra = rng.uniform(RA_MIN, RA_MAX, size=n_rand_draw)
    sin_lo, sin_hi = math.sin(math.radians(DEC_MIN)), math.sin(math.radians(DEC_MAX))
    r_dec = np.degrees(np.arcsin(rng.uniform(sin_lo, sin_hi, size=n_rand_draw)))
    r_pix = hp.ang2pix(nside, r_ra, r_dec, nest=False, lonlat=True)

    rand_desi_sel = desi_mask[r_pix]
    rand_sdss_sel = sdss_mask[r_pix]

    # Filter DESI and SDSS references to their respective masks
    ref_desi_ok = desi_mask[hp.ang2pix(nside, ra_z[z_desi], dec_z[z_desi], nest=False, lonlat=True)]
    ref_sdss_ok = sdss_mask[hp.ang2pix(nside, ra_z[z_sdss], dec_z[z_sdss], nest=False, lonlat=True)]

    print(
        f"WZ reference samples: DESI={ref_desi_ok.sum():,} (rand={rand_desi_sel.sum():,}), "
        f"SDSS={ref_sdss_ok.sum():,} (rand={rand_sdss_sel.sum():,})",
        flush=True,
    )

    np.savez(
        WORK_DIR / "wz_inputs.npz",
        nside=np.int32(nside),
        unions_mask=unions_mask,
        desi_mask=desi_mask,
        sdss_mask=sdss_mask,
        area_unions_deg2=np.float64(area_unions_mask),
        area_desi_deg2=np.float64(area_desi_mask),
        area_sdss_deg2=np.float64(area_sdss_mask),
        ra_ref_desi=ra_z[z_desi][ref_desi_ok],
        dec_ref_desi=dec_z[z_desi][ref_desi_ok],
        z_ref_desi=zspec[z_desi][ref_desi_ok],
        ra_rand_desi=r_ra[rand_desi_sel],
        dec_rand_desi=r_dec[rand_desi_sel],
        ra_ref_sdss=ra_z[z_sdss][ref_sdss_ok],
        dec_ref_sdss=dec_z[z_sdss][ref_sdss_ok],
        z_ref_sdss=zspec[z_sdss][ref_sdss_ok],
        ra_rand_sdss=r_ra[rand_sdss_sel],
        dec_rand_sdss=r_dec[rand_sdss_sel],
    )

    prep_summary = {
        "patch": {
            "ra_range": [RA_MIN, RA_MAX],
            "dec_range": [DEC_MIN, DEC_MAX],
            "box_area_deg2": float(PATCH_AREA_DEG2),
            "unions_mask_area_deg2": area_unions_mask,
            "desi_wz_area_deg2": area_desi_mask,
            "sdss_wz_area_deg2": area_sdss_mask,
        },
        "counts": {
            "unions_raw": int(n_unions_raw),
            "unions_det5": int(det5.sum()),
            "unions_clean_gal": int(clean_gal.sum()),
            "unions_sources_in_bpz": int(src_keep.sum()),
            "unions_z2_fallback_in_bpz": int(used_z2[src_keep].sum()),
            "sources_per_bin": [int((s_bins == b).sum()) for b in range(N_BINS)],
            "source_ngal_arcmin2_per_bin": [
                float((s_bins == b).sum() / (PATCH_AREA_DEG2 * 3600.0)) for b in range(N_BINS)
            ],
            "calibrators_total_matched": int(len(cal_zspec)),
            "calibrators_in_bpz": int(cal_in_bpz.sum()),
            "calibrators_in_bpz_per_bin": [int((cal_bins == b).sum()) for b in range(N_BINS)],
            "calibrators_desi": int(cal_is_desi.sum()),
            "calibrators_sdss": int(cal_is_sdss.sum()),
            "calibrators_egs_deep23": int((cal_is_deep23 & cal_in_egs).sum()),
            "calibrators_egs_deep23_in_bpz": int((cal_is_deep23 & cal_in_egs & cal_in_bpz).sum()),
            "star_matches_in_clean_gal": n_star_matched,
            "wz_ref_desi": int(ref_desi_ok.sum()),
            "wz_rand_desi": int(rand_desi_sel.sum()),
            "wz_ref_sdss": int(ref_sdss_ok.sum()),
            "wz_rand_sdss": int(rand_sdss_sel.sum()),
        },
        "bpz_edges": bpz_edges.tolist(),
        "bpz_vs_zspec_nmad": bpz_nmad,
        "bpz_vs_zspec_outlier15_frac": bpz_out15,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    (WORK_DIR / "prep_summary.json").write_text(json.dumps(prep_summary, indent=2))
    print(f"Prep completed in {prep_summary['elapsed_seconds']:.1f}s", flush=True)
    return prep_summary


# ---------------------------------------------------------------------------
# Stage 2: SOM direct calibration, diagnostics, ZP gradients, 3sDir, WL-modes
# ---------------------------------------------------------------------------


def run_som(asinh_train_max: int = 120_000, asinh_assign_max: int = 400_000) -> dict:
    t0 = time.perf_counter()
    print("=== Stage 2: narcissus.redshift.calibration SOM calibration & diagnostics ===", flush=True)
    print(f"JAX devices: {jax.devices()}", flush=True)

    src = np.load(WORK_DIR / "unions_sources.npz")
    cal = np.load(WORK_DIR / "unions_calibrators.npz")

    s_mag = src["mag"].astype(np.float64)
    s_flux = src["flux"].astype(np.float64)
    s_ferr = src["ferr"].astype(np.float64)
    s_zb = src["z_b"].astype(np.float64)
    s_bins = src["tomo_bin"].astype(np.int32)
    s_w = np.ones(len(s_zb), dtype=np.float64)
    bpz_edges = src["bpz_edges"].astype(np.float64)

    c_mag = cal["mag"].astype(np.float64)
    c_flux = cal["flux"].astype(np.float64)
    c_ferr = cal["ferr"].astype(np.float64)
    c_zb = cal["z_b"].astype(np.float64)
    c_z = cal["z_spec"].astype(np.float64)
    c_bins = cal["tomo_bin"].astype(np.int32)
    c_is_desi = cal["is_desi"].astype(bool)
    c_is_sdss = cal["is_sdss"].astype(bool)
    c_is_deep23 = cal["is_deep23"].astype(bool)
    c_in_egs = cal["in_egs"].astype(bool)

    # Keep calibrators with finite Z_B in [0.10, 1.20] for bin-matched calibration
    # (also check full-calibrator SOM training on all matched clean calibrators)
    s_feat = ugriz_features(s_mag).astype(np.float32)
    c_feat = ugriz_features(c_mag).astype(np.float32)

    z_grid = np.linspace(0.0, 3.0, 61)  # dz = 0.05 (UNIONS standard)
    z_grid_fine = np.linspace(0.0, 3.0, 301)  # dz = 0.01 (for WZ forward model)

    # 1. Fiducial Euclidean 64x64 SOM trained on all matched calibrators (UNIONS style)
    print("Training fiducial 64x64 Euclidean SOM...", flush=True)
    t1 = time.perf_counter()
    som64 = rz.train_som(
        c_feat, (64, 64), metric="euclidean", epochs=60,
        standardize=True, wrap=False, init="pca", key=jax.random.key(42),
    )
    t_train64 = time.perf_counter() - t1
    s_cells64, s_dsq64 = rz.assign_som(som64, s_feat)
    c_cells64, c_dsq64 = rz.assign_som(som64, c_feat)
    s_cells64_np = np.asarray(s_cells64, dtype=np.int32)
    c_cells64_np = np.asarray(c_cells64, dtype=np.int32)
    print(f"  64x64 trained in {t_train64:.1f}s; assigned {len(s_feat):,} sources", flush=True)

    # Fiducial Ward grouping (n_groups=1000) + gold selection + direct calibration
    groups64_1000 = rz.group_som_cells(som64, n_groups=1000)
    in_bpz_cal = c_bins >= 0
    thresh_all = rz.gold_threshold(c_z[in_bpz_cal], c_zb[in_bpz_cal], floor=0.4, nmad_factor=5.0)

    fid = rz.direct_calibrate(
        groups64_1000[s_cells64_np], s_bins, s_w,
        c_z[in_bpz_cal], groups64_1000[c_cells64_np[in_bpz_cal]],
        n_bins=N_BINS, n_groups=1000, z_grid=z_grid,
        source_photoz=s_zb, cal_bins=c_bins[in_bpz_cal], cal_photoz=c_zb[in_bpz_cal],
        threshold=thresh_all,
    )
    fid_fine = rz.direct_calibrate(
        groups64_1000[s_cells64_np], s_bins, s_w,
        c_z[in_bpz_cal], groups64_1000[c_cells64_np[in_bpz_cal]],
        n_bins=N_BINS, n_groups=1000, z_grid=z_grid_fine,
        source_photoz=s_zb, cal_bins=c_bins[in_bpz_cal], cal_photoz=c_zb[in_bpz_cal],
        threshold=thresh_all,
    )
    fid_mean_z = np.asarray(fid.mean_z, dtype=np.float64)
    fid_gold_frac = np.asarray(fid.gold_fraction, dtype=np.float64)
    fid_nz = np.asarray(fid.nz, dtype=np.float64)
    fid_nz_fine = np.asarray(fid_fine.nz, dtype=np.float64)
    print(f"  Fiducial 64x64 (1000 grp, gold_thr={thresh_all:.3f}):", flush=True)
    for b in range(N_BINS):
        print(f"    Bin {b+1}: <z>={fid_mean_z[b]:.4f}, gold_frac={100*fid_gold_frac[b]:.2f}%", flush=True)

    # Cell & group occupancy diagnostics
    src_cell_cnt = np.bincount(s_cells64_np, minlength=4096)
    cal_cell_cnt = np.bincount(c_cells64_np[in_bpz_cal], minlength=4096)
    cal_cell_zsum = np.bincount(c_cells64_np[in_bpz_cal], weights=c_z[in_bpz_cal], minlength=4096)
    cal_cell_zmean = np.where(cal_cell_cnt > 0, cal_cell_zsum / np.maximum(cal_cell_cnt, 1), np.nan)
    src_grp_cnt = np.bincount(groups64_1000[s_cells64_np], minlength=1000)
    cal_grp_cnt = np.bincount(groups64_1000[c_cells64_np[in_bpz_cal]], minlength=1000)
    occ_stats = {
        "cells_with_sources": int((src_cell_cnt > 0).sum()),
        "cells_with_ge1_cal": int((cal_cell_cnt >= 1).sum()),
        "cells_with_ge5_cal": int((cal_cell_cnt >= 5).sum()),
        "median_cal_per_cell": float(np.median(cal_cell_cnt[cal_cell_cnt > 0])),
        "groups_with_sources": int((src_grp_cnt > 0).sum()),
        "groups_with_ge1_cal": int((cal_grp_cnt >= 1).sum()),
        "groups_with_ge5_cal": int((cal_grp_cnt >= 5).sum()),
        "median_cal_per_group": float(np.median(cal_grp_cnt[cal_grp_cnt > 0])),
        "source_frac_in_supported_cells": float(src_cell_cnt[cal_cell_cnt > 0].sum() / src_cell_cnt.sum()),
        "source_frac_in_supported_groups": float(src_grp_cnt[cal_grp_cnt > 0].sum() / src_grp_cnt.sum()),
    }
    print(f"  Occupancy: {occ_stats}", flush=True)

    # 2. Sensitivity to SOM size, group count, and training sample (wide vs calibrators)
    sensitivity = {}
    for ng in (250, 500, 1000, 2000):
        gr = rz.group_som_cells(som64, n_groups=ng)
        res = rz.direct_calibrate(
            gr[s_cells64_np], s_bins, s_w,
            c_z[in_bpz_cal], gr[c_cells64_np[in_bpz_cal]],
            n_bins=N_BINS, n_groups=ng, z_grid=z_grid,
            source_photoz=s_zb, cal_bins=c_bins[in_bpz_cal], cal_photoz=c_zb[in_bpz_cal],
            threshold=thresh_all,
        )
        sensitivity[f"euclid_64x64_g{ng}"] = {
            "mean_z": np.asarray(res.mean_z, dtype=np.float64).tolist(),
            "gold_fraction": np.asarray(res.gold_fraction, dtype=np.float64).tolist(),
            "delta_from_fid": (np.asarray(res.mean_z) - fid_mean_z).tolist(),
        }

    # 32x32 and 101x101 Euclidean SOMs
    for side, ng_list in [(32, (250, 500)), (101, (1000, 2000))]:
        ts = time.perf_counter()
        som_s = rz.train_som(
            c_feat, (side, side), metric="euclidean", epochs=60,
            standardize=True, wrap=False, init="pca", key=jax.random.key(42),
        )
        sc_s, _ = rz.assign_som(som_s, s_feat)
        cc_s, _ = rz.assign_som(som_s, c_feat)
        sc_np = np.asarray(sc_s, dtype=np.int32)
        cc_np = np.asarray(cc_s, dtype=np.int32)
        print(f"  {side}x{side} Euclidean SOM trained & assigned in {time.perf_counter()-ts:.1f}s", flush=True)
        for ng in ng_list:
            gr = rz.group_som_cells(som_s, n_groups=ng)
            res = rz.direct_calibrate(
                gr[sc_np], s_bins, s_w,
                c_z[in_bpz_cal], gr[cc_np[in_bpz_cal]],
                n_bins=N_BINS, n_groups=ng, z_grid=z_grid,
                source_photoz=s_zb, cal_bins=c_bins[in_bpz_cal], cal_photoz=c_zb[in_bpz_cal],
                threshold=thresh_all,
            )
            sensitivity[f"euclid_{side}x{side}_g{ng}"] = {
                "mean_z": np.asarray(res.mean_z, dtype=np.float64).tolist(),
                "gold_fraction": np.asarray(res.gold_fraction, dtype=np.float64).tolist(),
                "delta_from_fid": (np.asarray(res.mean_z) - fid_mean_z).tolist(),
            }

    # Also train 64x64 Euclidean SOM on 200k wide sources (checking wide vs calibrator training)
    rng = np.random.default_rng(101)
    w_sub = rng.choice(len(s_feat), size=min(200_000, len(s_feat)), replace=False)
    som64_wide = rz.train_som(
        s_feat[w_sub], (64, 64), metric="euclidean", epochs=60,
        standardize=True, wrap=False, init="pca", key=jax.random.key(43),
    )
    sc_w, _ = rz.assign_som(som64_wide, s_feat)
    cc_w, _ = rz.assign_som(som64_wide, c_feat)
    gr_w = rz.group_som_cells(som64_wide, n_groups=1000)
    res_w = rz.direct_calibrate(
        gr_w[np.asarray(sc_w, dtype=np.int32)], s_bins, s_w,
        c_z[in_bpz_cal], gr_w[np.asarray(cc_w, dtype=np.int32)[in_bpz_cal]],
        n_bins=N_BINS, n_groups=1000, z_grid=z_grid,
        source_photoz=s_zb, cal_bins=c_bins[in_bpz_cal], cal_photoz=c_zb[in_bpz_cal],
        threshold=thresh_all,
    )
    sensitivity["euclid_64x64_wide_trained_g1000"] = {
        "mean_z": np.asarray(res_w.mean_z, dtype=np.float64).tolist(),
        "gold_fraction": np.asarray(res_w.gold_fraction, dtype=np.float64).tolist(),
        "delta_from_fid": (np.asarray(res_w.mean_z) - fid_mean_z).tolist(),
    }

    # 3. Calibrator-subset comparisons (EGS DEEP2/3 vs DESI+SDSS vs All zensus)
    cal_subsets = {}
    # 3a. EGS DEEP2/DEEP3 only (UNIONS v2 exact recipe: train SOM on EGS DEEP2/3!)
    egs_mask = c_is_deep23 & c_in_egs
    egs_bpz = egs_mask & in_bpz_cal
    print(f"  Training EGS DEEP2/3-only SOM (N={egs_mask.sum():,}, in_BPZ={egs_bpz.sum():,})...", flush=True)
    som_egs = rz.train_som(
        c_feat[egs_mask], (64, 64), metric="euclidean", epochs=60,
        standardize=True, wrap=False, init="pca", key=jax.random.key(42),
    )
    sc_egs, _ = rz.assign_som(som_egs, s_feat)
    cc_egs, _ = rz.assign_som(som_egs, c_feat[egs_bpz])
    gr_egs = rz.group_som_cells(som_egs, n_groups=500)
    thr_egs = rz.gold_threshold(c_z[egs_bpz], c_zb[egs_bpz], floor=0.4, nmad_factor=5.0)
    res_egs = rz.direct_calibrate(
        gr_egs[np.asarray(sc_egs, dtype=np.int32)], s_bins, s_w,
        c_z[egs_bpz], gr_egs[np.asarray(cc_egs, dtype=np.int32)],
        n_bins=N_BINS, n_groups=500, z_grid=z_grid,
        source_photoz=s_zb, cal_bins=c_bins[egs_bpz], cal_photoz=c_zb[egs_bpz],
        threshold=thr_egs,
    )
    cal_subsets["egs_deep23_only"] = {
        "n_cal_in_bpz": int(egs_bpz.sum()),
        "gold_threshold": float(thr_egs),
        "mean_z": np.asarray(res_egs.mean_z, dtype=np.float64).tolist(),
        "gold_fraction": np.asarray(res_egs.gold_fraction, dtype=np.float64).tolist(),
        "delta_from_fid": (np.asarray(res_egs.mean_z) - fid_mean_z).tolist(),
    }
    nz_egs = np.asarray(res_egs.nz, dtype=np.float64)

    # 3b. DESI DR1 + SDSS DR17 only (on fiducial 64x64 SOM, n_groups=1000)
    ds_bpz = (c_is_desi | c_is_sdss) & in_bpz_cal
    thr_ds = rz.gold_threshold(c_z[ds_bpz], c_zb[ds_bpz], floor=0.4, nmad_factor=5.0)
    res_ds = rz.direct_calibrate(
        groups64_1000[s_cells64_np], s_bins, s_w,
        c_z[ds_bpz], groups64_1000[c_cells64_np[ds_bpz]],
        n_bins=N_BINS, n_groups=1000, z_grid=z_grid,
        source_photoz=s_zb, cal_bins=c_bins[ds_bpz], cal_photoz=c_zb[ds_bpz],
        threshold=thr_ds,
    )
    cal_subsets["desi_sdss_only"] = {
        "n_cal_in_bpz": int(ds_bpz.sum()),
        "gold_threshold": float(thr_ds),
        "mean_z": np.asarray(res_ds.mean_z, dtype=np.float64).tolist(),
        "gold_fraction": np.asarray(res_ds.gold_fraction, dtype=np.float64).tolist(),
        "delta_from_fid": (np.asarray(res_ds.mean_z) - fid_mean_z).tolist(),
    }
    nz_ds = np.asarray(res_ds.nz, dtype=np.float64)

    # 3c. Without gold selection (supported groups only, testing impact of gold QC)
    res_nogold = rz.direct_calibrate(
        groups64_1000[s_cells64_np], s_bins, s_w,
        c_z[in_bpz_cal], groups64_1000[c_cells64_np[in_bpz_cal]],
        n_bins=N_BINS, n_groups=1000, z_grid=z_grid,
        cal_bins=c_bins[in_bpz_cal],
    )
    cal_subsets["all_zensus_no_gold_qc"] = {
        "mean_z": np.asarray(res_nogold.mean_z, dtype=np.float64).tolist(),
        "gold_fraction": np.asarray(res_nogold.gold_fraction, dtype=np.float64).tolist(),
        "delta_from_fid": (np.asarray(res_nogold.mean_z) - fid_mean_z).tolist(),
    }

    # 4. Noise-aware asinh SOM on linear GAaP fluxes & flux errors
    print("Training noise-aware 32x32 asinh SOM on linear GAaP fluxes + flux errors...", flush=True)
    ta = time.perf_counter()
    c_tr_idx = rng.choice(len(c_flux), size=min(asinh_train_max, len(c_flux)), replace=False)
    s_as_idx = rng.choice(len(s_flux), size=min(asinh_assign_max, len(s_flux)), replace=False)
    som_asinh = rz.train_som(
        c_flux[c_tr_idx].astype(np.float32), (32, 32), metric="asinh",
        errors=c_ferr[c_tr_idx].astype(np.float32), epochs=25,
        wrap=False, init="pca", key=jax.random.key(77),
        min_error=0.02, ln_scale_sigma=0.4, ln_scale_step=0.04,
    )
    sc_as, _ = rz.assign_som(
        som_asinh, s_flux[s_as_idx].astype(np.float32),
        errors=s_ferr[s_as_idx].astype(np.float32),
        min_error=0.02, ln_scale_sigma=0.4, ln_scale_step=0.04,
    )
    cc_as, _ = rz.assign_som(
        som_asinh, c_flux[in_bpz_cal].astype(np.float32),
        errors=c_ferr[in_bpz_cal].astype(np.float32),
        min_error=0.02, ln_scale_sigma=0.4, ln_scale_step=0.04,
    )
    t_asinh = time.perf_counter() - ta
    gr_as = rz.group_som_cells(np.log(np.asarray(som_asinh.code)), n_groups=400)
    res_as = rz.direct_calibrate(
        gr_as[np.asarray(sc_as, dtype=np.int32)], s_bins[s_as_idx], np.ones(len(s_as_idx)),
        c_z[in_bpz_cal], gr_as[np.asarray(cc_as, dtype=np.int32)],
        n_bins=N_BINS, n_groups=400, z_grid=z_grid,
        source_photoz=s_zb[s_as_idx], cal_bins=c_bins[in_bpz_cal], cal_photoz=c_zb[in_bpz_cal],
        threshold=thresh_all,
    )
    nz_asinh = np.asarray(res_as.nz, dtype=np.float64)
    asinh_mean_z = np.asarray(res_as.mean_z, dtype=np.float64)
    asinh_gold = np.asarray(res_as.gold_fraction, dtype=np.float64)
    print(
        f"  32x32 asinh SOM finished in {t_asinh:.1f}s (N_src_sub={len(s_as_idx):,}): "
        f"<z>={np.round(asinh_mean_z, 4)}, gold={np.round(100*asinh_gold, 2)}%",
        flush=True,
    )
    sensitivity["asinh_32x32_g400"] = {
        "n_train": int(len(c_tr_idx)),
        "n_sources_assigned": int(len(s_as_idx)),
        "elapsed_seconds": float(t_asinh),
        "mean_z": asinh_mean_z.tolist(),
        "gold_fraction": asinh_gold.tolist(),
        "delta_from_fid": (asinh_mean_z - fid_mean_z).tolist(),
    }

    # 5. Zero-point derivatives d<z>_b / d delta_ZP_X via soft_cell_weights + jax.grad
    print("Computing zero-point derivatives d<z>/d delta_ZP with soft_cell_weights + jax.grad...", flush=True)
    # Use 120k stratified source subsample (30k per bin) for exact autodiff + FD check
    zp_sub_idx = np.concatenate([
        rng.choice(np.flatnonzero(s_bins == b), size=min(30_000, int((s_bins == b).sum())), replace=False)
        for b in range(N_BINS)
    ])
    m_zp = jnp.asarray(s_mag[zp_sub_idx], dtype=jnp.float64)
    b_zp = s_bins[zp_sub_idx]
    bin_masks_zp = [jnp.asarray(b_zp == b, dtype=jnp.float64) for b in range(N_BINS)]
    som64_f64 = rz.SOM(
        code=som64.code.astype(jnp.float64),
        shape=som64.shape,
        center=som64.center.astype(jnp.float64),
        scale=som64.scale.astype(jnp.float64),
        metric="euclidean",
        wrap=False,
    )
    # Group aggregation matrix (1000, 4096)
    g_idx_j = jnp.asarray(groups64_1000, dtype=jnp.int32)
    cz_j = jnp.asarray(c_z[in_bpz_cal], dtype=jnp.float64)
    cg_j = jnp.asarray(groups64_1000[c_cells64_np[in_bpz_cal]], dtype=jnp.int32)
    cb_j = jnp.asarray(c_bins[in_bpz_cal], dtype=jnp.int32)
    gold_j = jnp.asarray(fid.gold, dtype=bool)
    zg_j = jnp.asarray(z_grid, dtype=jnp.float64)

    def soft_mean_z_fn(delta_zp: jax.Array) -> jax.Array:
        feat_shifted = ugriz_features_jax(m_zp + delta_zp[None, :])
        sgw_list = []
        for b in range(N_BINS):
            cw = rz.soft_cell_weights(
                som64_f64, feat_shifted, weights=bin_masks_zp[b],
                temperature=0.25, batch_size=4096,
            )
            gw = jnp.zeros((1000,), dtype=jnp.float64).at[g_idx_j].add(cw)
            sgw_list.append(gw)
        sgw = jnp.stack(sgw_list, axis=0)
        nz_soft = rz.direct_nz_from_group_weights(
            sgw, cz_j, cg_j, zg_j, cal_bins=cb_j, gold=gold_j,
        )
        return jnp.trapezoid(zg_j[None, :] * nz_soft, zg_j, axis=-1)

    zp0 = jnp.zeros((5,), dtype=jnp.float64)
    soft_means0 = np.asarray(soft_mean_z_fn(zp0), dtype=np.float64)
    jac_ad = np.asarray(jax.jacrev(soft_mean_z_fn)(zp0), dtype=np.float64)  # (4, 5)
    # Central finite-difference verification
    h_fd = 1e-5
    jac_fd = np.zeros_like(jac_ad)
    for j in range(5):
        e = np.zeros(5, dtype=np.float64)
        e[j] = h_fd
        mp = np.asarray(soft_mean_z_fn(jnp.asarray(e)), dtype=np.float64)
        mm = np.asarray(soft_mean_z_fn(jnp.asarray(-e)), dtype=np.float64)
        jac_fd[:, j] = (mp - mm) / (2.0 * h_fd)
    zp_fd_max_rel = float(np.max(np.abs(jac_ad - jac_fd) / np.maximum(np.abs(jac_fd), 1e-6)))
    print(f"  Soft <z> at dZP=0: {np.round(soft_means0, 4)} (hard: {np.round(fid_mean_z, 4)})", flush=True)
    print(f"  d<z>/dZP (u,g,r,i,z) max rel diff AD vs FD: {zp_fd_max_rel:.3e}", flush=True)
    for b in range(N_BINS):
        print(f"    Bin {b+1}: {np.round(jac_ad[b], 4)}", flush=True)

    # 6. Uncertainty ensembles: Bootstrap (1000 draws) & 3sDir (2000 draws) + WL-modes
    print("Generating bootstrap (1000) & 3sDir (2000) ensembles + WL-modes...", flush=True)
    # 6a. Multinomial bootstrap of calibrators (exact UNIONS shot-noise ensemble)
    n_boot = 1000
    c_z_bpz = c_z[in_bpz_cal]
    c_g_bpz = groups64_1000[c_cells64_np[in_bpz_cal]]
    c_b_bpz = c_bins[in_bpz_cal]
    gold_np = np.asarray(fid.gold, dtype=bool)
    src_grp_w = np.zeros((N_BINS, 1000), dtype=np.float64)
    for b in range(N_BINS):
        m = s_bins == b
        src_grp_w[b] = np.bincount(groups64_1000[s_cells64_np[m]], weights=s_w[m], minlength=1000)

    # Precompute linear deposition indices for fast vectorized bootstrap
    lo_dep = np.clip(np.searchsorted(z_grid, c_z_bpz, side="right") - 1, 0, len(z_grid) - 2)
    frac_dep = (c_z_bpz - z_grid[lo_dep]) / (z_grid[lo_dep + 1] - z_grid[lo_dep])
    quad_dep = 0.5 * np.r_[z_grid[1] - z_grid[0], z_grid[2:] - z_grid[:-2], z_grid[-1] - z_grid[-2]]

    boot_nz = np.zeros((n_boot, N_BINS, len(z_grid)), dtype=np.float64)
    for b in range(N_BINS):
        idx_b = np.flatnonzero(c_b_bpz == b)
        gb = c_g_bpz[idx_b]
        lob = lo_dep[idx_b]
        frb = frac_dep[idx_b]
        n_cb = len(idx_b)
        sw_b = src_grp_w[b]
        gm_b = gold_np[b]
        for d in range(n_boot):
            mult = rng.multinomial(n_cb, np.full(n_cb, 1.0 / n_cb))
            ctot = np.bincount(gb, weights=mult, minlength=1000)
            keep_g = gm_b & (ctot > 0)
            rat = np.divide(sw_b, ctot, out=np.zeros(1000), where=keep_g)
            wc = rat[gb] * mult
            norm = wc.sum()
            if norm > 0:
                wc /= norm
                mass = np.bincount(lob, weights=wc * (1.0 - frb), minlength=len(z_grid))
                mass += np.bincount(lob + 1, weights=wc * frb, minlength=len(z_grid))
                boot_nz[d, b] = mass / quad_dep
    boot_means = np.trapezoid(z_grid[None, None, :] * boot_nz, z_grid, axis=-1)
    boot_std = np.std(boot_means, axis=0)

    # 6b. 3sDir ensemble on the 1000 SOM groups (dz=0.05 histogram bins over [0, 2.5])
    z_edges_3s = np.linspace(0.0, 2.5, 51)
    z_mid_3s = 0.5 * (z_edges_3s[:-1] + z_edges_3s[1:])
    n_z3 = len(z_mid_3s)
    counts_gz = np.zeros((1000, n_z3), dtype=np.float64)
    zbin_cal = np.clip(np.searchsorted(z_edges_3s, c_z_bpz, side="right") - 1, 0, n_z3 - 1)
    in_3s = (c_z_bpz >= z_edges_3s[0]) & (c_z_bpz <= z_edges_3s[-1])
    np.add.at(counts_gz, (c_g_bpz[in_3s], zbin_cal[in_3s]), 1.0)

    # Effective per-bin group weight p(g | b) restricted to gold groups
    p_g_given_b = np.where(gold_np, src_grp_w, 0.0)
    p_g_given_b /= np.maximum(p_g_given_b.sum(axis=1, keepdims=True), 1e-30)

    sup = rz.build_superphenotypes(counts_gz, z_mid_3s, n_super=10)
    sup_overlap = rz.superphenotype_overlap(counts_gz, sup)
    # Effective calibration patch area: ~200 deg^2 for wide spec-z, ~1.5 deg^2 for EGS-dominated high-z
    # Evaluate 3sDir at both full patch area (199.4 deg^2) and EGS-like area (2.0 deg^2) for comparison
    lam_wide, _ = rz.sample_variance_lambda(
        COSMO, z_edges_3s, area_deg2=PATCH_AREA_DEG2, counts_z=counts_gz.sum(axis=0), bias=1.3,
    )
    lam_egs_area, _ = rz.sample_variance_lambda(
        COSMO, z_edges_3s, area_deg2=2.0, counts_z=counts_gz.sum(axis=0), bias=1.3,
    )
    nz_3s_wide = np.asarray(
        rz.sample_3sdir_nz(
            counts_gz, sup, lam_wide, p_g_given_b, jax.random.key(301),
            n_draws=2000, z_edges=z_edges_3s, batch_size=250,
        ),
        dtype=np.float64,
    )
    nz_3s_egs = np.asarray(
        rz.sample_3sdir_nz(
            counts_gz, sup, lam_egs_area, p_g_given_b, jax.random.key(302),
            n_draws=2000, z_edges=z_edges_3s, batch_size=250,
        ),
        dtype=np.float64,
    )
    std_3s_wide = np.std(np.sum(nz_3s_wide * z_mid_3s[None, None, :] * 0.05, axis=-1), axis=0)
    std_3s_egs = np.std(np.sum(nz_3s_egs * z_mid_3s[None, None, :] * 0.05, axis=-1), axis=0)
    print(f"  sigma(<z>) bootstrap:      {np.round(boot_std, 5)}", flush=True)
    print(f"  sigma(<z>) 3sDir(199deg2): {np.round(std_3s_wide, 5)}", flush=True)
    print(f"  sigma(<z>) 3sDir(2deg2):   {np.round(std_3s_egs, 5)}", flush=True)

    # 6c. WL-modes cosmic-shear Fisher compression on bootstrap and 3sDir ensembles
    ell = np.geomspace(30.0, 2000.0, 25)
    f_sky_unions = 0.12  # UNIONS 5000 deg^2 survey forecast
    n_gal_per_bin = np.array([
        float((s_bins == b).sum() / (PATCH_AREA_DEG2 * 3600.0)) * fid_gold_frac[b]
        for b in range(N_BINS)
    ])
    # Bootstrap ensemble WL-modes
    cls_b = rz.cosmic_shear_cls(COSMO, z_grid, boot_nz.mean(axis=0), ell)
    cov_b = rz.gaussian_shear_covariance(cls_b, ell, f_sky_unions, n_gal_per_bin, sigma_e=0.27)
    met_b = rz.cosmic_shear_metric(COSMO, z_grid, ell, cov_b)
    modes_boot = rz.fit_nz_modes(z_grid, boot_nz, met_b, threshold=0.01)

    # 3sDir (2 deg^2 sample-variance dominated, realistic calibration field) WL-modes
    cls_3s = rz.cosmic_shear_cls(COSMO, z_mid_3s, nz_3s_egs.mean(axis=0), ell)
    cov_3s = rz.gaussian_shear_covariance(cls_3s, ell, f_sky_unions, n_gal_per_bin, sigma_e=0.27)
    met_3s = rz.cosmic_shear_metric(COSMO, z_mid_3s, ell, cov_3s)
    modes_3s = rz.fit_nz_modes(z_mid_3s, nz_3s_egs, met_3s, threshold=0.01)

    # 3sDir (199 deg^2) WL-modes
    cls_3w = rz.cosmic_shear_cls(COSMO, z_mid_3s, nz_3s_wide.mean(axis=0), ell)
    cov_3w = rz.gaussian_shear_covariance(cls_3w, ell, f_sky_unions, n_gal_per_bin, sigma_e=0.27)
    met_3w = rz.cosmic_shear_metric(COSMO, z_mid_3s, ell, cov_3w)
    modes_3w = rz.fit_nz_modes(z_mid_3s, nz_3s_wide, met_3w, threshold=0.01)

    ev_boot = np.asarray(modes_boot.eigenvalues, dtype=np.float64)
    ev_3s = np.asarray(modes_3s.eigenvalues, dtype=np.float64)
    ev_3w = np.asarray(modes_3w.eigenvalues, dtype=np.float64)
    print(
        f"  WL-modes (1% dchi2): boot n={modes_boot.n_modes} (E[dchi2]={ev_boot.sum():.3f}), "
        f"3sDir(199deg2) n={modes_3w.n_modes} (E[dchi2]={ev_3w.sum():.3f}), "
        f"3sDir(2deg2) n={modes_3s.n_modes} (E[dchi2]={ev_3s.sum():.3f})",
        flush=True,
    )

    # Save arrays for WZ stage & plotting
    np.savez(
        WORK_DIR / "som_results.npz",
        z_grid=z_grid,
        z_grid_fine=z_grid_fine,
        z_mid_3s=z_mid_3s,
        bpz_edges=bpz_edges,
        fid_nz=fid_nz,
        fid_nz_fine=fid_nz_fine,
        fid_mean_z=fid_mean_z,
        fid_gold_frac=fid_gold_frac,
        fid_gold_mask=gold_np,
        nz_egs=nz_egs,
        nz_ds=nz_ds,
        nz_asinh=nz_asinh,
        som64_src_cnt=src_cell_cnt.reshape(64, 64),
        som64_cal_cnt=cal_cell_cnt.reshape(64, 64),
        som64_cal_zmean=cal_cell_zmean.reshape(64, 64),
        som64_groups=groups64_1000.reshape(64, 64),
        zp_jac_ad=jac_ad,
        zp_jac_fd=jac_fd,
        boot_nz_p16=np.percentile(boot_nz, 16, axis=0),
        boot_nz_p84=np.percentile(boot_nz, 84, axis=0),
        nz_3s_egs_mean=nz_3s_egs.mean(axis=0),
        nz_3s_egs_p16=np.percentile(nz_3s_egs, 16, axis=0),
        nz_3s_egs_p84=np.percentile(nz_3s_egs, 84, axis=0),
        modes_3s_decoder=np.asarray(modes_3s.decoder, dtype=np.float64),
        modes_3s_mean=np.asarray(modes_3s.mean, dtype=np.float64),
        modes_3s_ev=ev_3s,
        modes_boot_ev=ev_boot,
        modes_3w_ev=ev_3w,
        # Also save gold-selected source mask for WZ
        s_gold_keep=gold_np[s_bins, groups64_1000[s_cells64_np]],
    )

    som_summary = {
        "fiducial": {
            "som_shape": [64, 64],
            "n_groups": 1000,
            "metric": "euclidean",
            "train_seconds": float(t_train64),
            "gold_threshold": float(thresh_all),
            "mean_z": fid_mean_z.tolist(),
            "gold_fraction": fid_gold_frac.tolist(),
            "n_eff_gold_arcmin2": n_gal_per_bin.tolist(),
        },
        "occupancy": occ_stats,
        "sensitivity": sensitivity,
        "calibrator_subsets": cal_subsets,
        "zero_point_derivatives": {
            "bands": ["u", "g", "r", "i", "z"],
            "temperature": 0.25,
            "soft_mean_z": soft_means0.tolist(),
            "d_mean_z_d_zp_ad": jac_ad.tolist(),
            "d_mean_z_d_zp_fd": jac_fd.tolist(),
            "max_rel_diff_ad_vs_fd": zp_fd_max_rel,
        },
        "ensembles": {
            "bootstrap_draws": n_boot,
            "sigma_mean_z_bootstrap": boot_std.tolist(),
            "superphenotype_overlap": float(sup_overlap),
            "sigma_mean_z_3sdir_199deg2": std_3s_wide.tolist(),
            "sigma_mean_z_3sdir_2deg2": std_3s_egs.tolist(),
        },
        "wl_modes": {
            "f_sky": f_sky_unions,
            "sigma_e": 0.27,
            "bootstrap_n_modes_99": int(modes_boot.n_modes),
            "bootstrap_total_dchi2": float(ev_boot.sum()),
            "bootstrap_eigenvalues_top12": ev_boot[:12].tolist(),
            "s3dir_199deg2_n_modes_99": int(modes_3w.n_modes),
            "s3dir_199deg2_total_dchi2": float(ev_3w.sum()),
            "s3dir_199deg2_eigenvalues_top12": ev_3w[:12].tolist(),
            "s3dir_2deg2_n_modes_99": int(modes_3s.n_modes),
            "s3dir_2deg2_total_dchi2": float(ev_3s.sum()),
            "s3dir_2deg2_eigenvalues_top12": ev_3s[:12].tolist(),
        },
        "elapsed_seconds": time.perf_counter() - t0,
    }
    (WORK_DIR / "som_summary.json").write_text(json.dumps(som_summary, indent=2))
    print(f"SOM stage completed in {som_summary['elapsed_seconds']:.1f}s", flush=True)
    return som_summary


# ---------------------------------------------------------------------------
# Stage 3: Clustering redshifts (narcissus.redshift.redshift_clustering)
# ---------------------------------------------------------------------------


def reweight_measurement_wmm(
    meas: wz.ClusteringMeasurement, w_mm_new: np.ndarray
) -> wz.ClusteringMeasurement:
    """Recompute nz_bias and jackknife covariance using a specified w_mm(z) array."""
    assert meas.w_rr is not None and meas.w_rr_jk is not None
    b_r = np.sqrt(np.maximum(meas.w_rr * meas.dz / w_mm_new, 0.0))
    denom = np.sqrt(np.where(meas.w_rr > 0.0, meas.w_rr * meas.dz * w_mm_new, np.nan))
    denom_jk = np.sqrt(
        np.where(meas.w_rr_jk > 0.0, meas.w_rr_jk * meas.dz[None, :] * w_mm_new[None, :], np.nan)
    )
    nz_b = meas.w_ur / denom
    nz_b_jk = meas.w_ur_jk / denom_jk
    nz_b_cov = wz.jackknife_covariance(nz_b_jk)
    nz_b_err = np.sqrt(np.maximum(np.diag(nz_b_cov), 0.0))
    return wz.ClusteringMeasurement(
        z_edges=meas.z_edges, z_mid=meas.z_mid, dz=meas.dz,
        w_ur=meas.w_ur, w_ur_err=meas.w_ur_err, w_ur_cov=meas.w_ur_cov, w_ur_jk=meas.w_ur_jk,
        w_rr=meas.w_rr, w_rr_err=meas.w_rr_err, w_rr_jk=meas.w_rr_jk,
        w_mm=w_mm_new, b_r=b_r,
        nz_bias=nz_b, nz_bias_err=nz_b_err, nz_bias_cov=nz_b_cov, nz_bias_jk=nz_b_jk,
        scale_range=meas.scale_range, scale_unit=meas.scale_unit,
        estimator=meas.estimator, weight_mode=meas.weight_mode,
        r_power=meas.r_power, n_patch=meas.n_patch,
    )


def make_const_wmm_ops(ops: wz.WZForwardOperators) -> wz.WZForwardOperators:
    """Replace w_mm with ones to reproduce the raw w_ur/sqrt(dz w_rr) recipe."""
    return wz.WZForwardOperators(
        z_grid=ops.z_grid,
        z_edges=ops.z_edges,
        z_mid=ops.z_mid,
        dz=ops.dz,
        w_mm_slice=jnp.ones_like(ops.w_mm_slice),
        w_mm_grid=jnp.ones_like(ops.w_mm_grid),
        R_mat=ops.R_mat,
        M_r_to_u=ops.M_r_to_u,
        M_u_to_r=ops.M_u_to_r,
        M_kk=ops.M_kk,
    )


def summarize_fit(fit: wz.ShiftStretchFit, som_mean: float) -> dict:
    return {
        "z_mean_som": float(som_mean),
        "z_mean_post": float(fit.z_mean_post),
        "z_mean_std": float(fit.z_mean_std),
        "delta_mean_z": float(fit.z_mean_post - som_mean),
        "dz_mean": float(fit.dz_mean),
        "dz_std": float(fit.dz_std),
        "dz_map": float(fit.dz_map),
        "ln_stretch_mean": float(fit.ln_stretch_mean),
        "ln_stretch_std": float(fit.ln_stretch_std),
        "ln_stretch_map": float(fit.ln_stretch_map),
    }


def run_wz(num_threads: int = 16, n_patch: int = 48, only_sdss: bool = False) -> dict:
    import treecorr

    t0 = time.perf_counter()
    print(f"=== Stage 3: narcissus.redshift.redshift_clustering (threads={num_threads}, n_patch={n_patch}, only_sdss={only_sdss}) ===", flush=True)

    src = np.load(WORK_DIR / "unions_sources.npz")
    som = np.load(WORK_DIR / "som_results.npz")
    wzi = np.load(WORK_DIR / "wz_inputs.npz")

    s_ra = src["ra"].astype(np.float64)
    s_dec = src["dec"].astype(np.float64)
    s_bins = src["tomo_bin"].astype(np.int32)
    s_gold = som["s_gold_keep"].astype(bool)
    z_grid_fine = som["z_grid_fine"].astype(np.float64)
    fid_nz_fine = som["fid_nz_fine"].astype(np.float64)
    fid_mean_z = som["fid_mean_z"].astype(np.float64)

    nside = int(wzi["nside"])
    desi_mask_in = wzi["desi_mask"].astype(bool)
    sdss_mask = wzi["sdss_mask"].astype(bool)
    s_pix = hp.ang2pix(nside, s_ra, s_dec, nest=False, lonlat=True)

    # Enforce joint DESI bright+dark completeness (c_lo>=60, 30<=c_hi<=110 per nside=128 pixel)
    ra_rd0, dec_rd0, z_rd0 = wzi["ra_ref_desi"], wzi["dec_ref_desi"], wzi["z_ref_desi"]
    p_rd0 = hp.ang2pix(nside, ra_rd0, dec_rd0, nest=False, lonlat=True)
    c_lo = np.bincount(p_rd0[z_rd0 < 0.45], minlength=len(desi_mask_in))
    c_hi = np.bincount(p_rd0[z_rd0 > 0.55], minlength=len(desi_mask_in))
    desi_mask = desi_mask_in & (c_lo >= 60) & (c_hi >= 30) & (c_hi <= 110)
    keep_rd = desi_mask[p_rd0]
    p_rand_d = hp.ang2pix(nside, wzi["ra_rand_desi"], wzi["dec_rand_desi"], nest=False, lonlat=True)
    keep_rand_d = desi_mask[p_rand_d]
    area_desi_clean = float(desi_mask.sum() * hp.nside2pixarea(nside, degrees=True))
    area_sdss_clean = float(sdss_mask.sum() * hp.nside2pixarea(nside, degrees=True))
    print(
        f"Clean DESI bright+dark WZ mask: {desi_mask.sum()} pix ({area_desi_clean:.1f} deg^2), "
        f"N_ref={keep_rd.sum():,}, N_rand_avail={keep_rand_d.sum():,}",
        flush=True,
    )

    # Subsample uniform randoms to 10x ref count (~1.5M DESI, ~500k SDSS) so LS pair counting is crisp and fast
    rng = np.random.default_rng(777)

    def prep_ref_set(name: str, mask_hp: np.ndarray, ra_r, dec_r, z_r, ra_rr, dec_rr, z_edges: np.ndarray):
        # 200k uniform randoms give 15x-100x density per redshift slice while keeping LS RR fast
        max_rr = min(len(ra_rr), 200_000)
        sel_rr = rng.choice(len(ra_rr), size=max_rr, replace=False)
        ra_rr_s = ra_rr[sel_rr]
        dec_rr_s = dec_rr[sel_rr]
        # Shared spatial k-means patches for this footprint
        base = treecorr.Catalog(
            ra=ra_rr_s, dec=dec_rr_s, ra_units="deg", dec_units="deg",
            npatch=n_patch, rng=np.random.default_rng(42),
        )
        pc = base.patch_centers
        p_rr = base.patch
        p_r = treecorr.Catalog(ra=ra_r, dec=dec_r, ra_units="deg", dec_units="deg", patch_centers=pc).patch

        # Unknown gold galaxies inside this footprint mask
        in_m = s_gold & mask_hp[s_pix]
        bin_data = []
        for b in range(N_BINS):
            mb = in_m & (s_bins == b)
            ra_u = s_ra[mb]
            dec_u = s_dec[mb]
            p_u = treecorr.Catalog(ra=ra_u, dec=dec_u, ra_units="deg", dec_units="deg", patch_centers=pc).patch
            bin_data.append((ra_u, dec_u, p_u))
            print(f"  [{name}] Bin {b+1}: N_unk={len(ra_u):,}", flush=True)
        return dict(
            ra_r=ra_r, dec_r=dec_r, z_r=z_r, p_r=p_r,
            ra_rr=ra_rr_s, dec_rr=dec_rr_s, p_rr=p_rr,
            bin_data=bin_data, z_edges=z_edges,
        )

    z_edges_desi = np.linspace(0.10, 1.40, 27)  # 26 slices of dz=0.05
    z_edges_sdss = np.linspace(0.10, 0.90, 17)  # 16 slices of dz=0.05

    desi_pack = prep_ref_set(
        "DESI", desi_mask,
        ra_rd0[keep_rd], dec_rd0[keep_rd], z_rd0[keep_rd],
        wzi["ra_rand_desi"][keep_rand_d], wzi["dec_rand_desi"][keep_rand_d], z_edges_desi,
    )
    sdss_pack = prep_ref_set(
        "SDSS", sdss_mask,
        wzi["ra_ref_sdss"], wzi["dec_ref_sdss"], wzi["z_ref_sdss"],
        wzi["ra_rand_sdss"], wzi["dec_rand_sdss"], z_edges_sdss,
    )

    # Measure w_ur and w_rr across scale cuts (1.5-5 and 5-15 cMpc)
    # Note: w_rr is identical across all 4 unknown bins! Measure compute_ref_auto=True on Bin 1 and reuse w_rr on Bins 2-4
    # to save 40% TreeCorr time while staying 100% exact!
    def measure_all_bins(pack: dict, scale_range: tuple[float, float], estimator: str = "LS", label: str = ""):
        meas_list = []
        w_rr_cache = None
        for b in range(N_BINS):
            tb = time.perf_counter()
            ra_u, dec_u, p_u = pack["bin_data"][b]
            m = wz.measure_clustering_redshifts(
                ra_u, dec_u,
                pack["ra_r"], pack["dec_r"], pack["z_r"],
                pack["ra_rr"], pack["dec_rr"],
                pack["z_edges"],
                cosmo=COSMO,
                ra_rand_unk=pack["ra_rr"] if estimator == "LS" else None,
                dec_rand_unk=pack["dec_rr"] if estimator == "LS" else None,
                scale_range=scale_range,
                scale_unit="cMpc",
                n_rad_bins=10,
                estimator=estimator,
                weight_mode="bin",
                r_power=-1.0,
                compute_ref_auto=(b == 0),
                n_patch=n_patch,
                patch_unk=p_u,
                patch_ref=pack["p_r"],
                patch_rand_ref=pack["p_rr"],
                patch_rand_unk=pack["p_rr"] if estimator == "LS" else None,
                bin_slop=0.05,
                num_threads=num_threads,
                nonlinear_wmm=True,
            )
            if b == 0:
                w_rr_cache = (m.w_rr, m.w_rr_err, m.w_rr_jk, m.w_mm, m.b_r)
            else:
                w_rr, w_rr_err, w_rr_jk, w_mm, b_r = w_rr_cache
                denom = np.sqrt(np.where(w_rr > 0.0, w_rr * m.dz * w_mm, np.nan))
                denom_jk = np.sqrt(np.where(w_rr_jk > 0.0, w_rr_jk * m.dz[None, :] * w_mm[None, :], np.nan))
                nz_b = m.w_ur / denom
                nz_b_jk = m.w_ur_jk / denom_jk
                nz_b_cov = wz.jackknife_covariance(nz_b_jk)
                nz_b_err = np.sqrt(np.maximum(np.diag(nz_b_cov), 0.0))
                m = wz.ClusteringMeasurement(
                    z_edges=m.z_edges, z_mid=m.z_mid, dz=m.dz,
                    w_ur=m.w_ur, w_ur_err=m.w_ur_err, w_ur_cov=m.w_ur_cov, w_ur_jk=m.w_ur_jk,
                    w_rr=w_rr, w_rr_err=w_rr_err, w_rr_jk=w_rr_jk,
                    w_mm=w_mm, b_r=b_r,
                    nz_bias=nz_b, nz_bias_err=nz_b_err, nz_bias_cov=nz_b_cov, nz_bias_jk=nz_b_jk,
                    scale_range=m.scale_range, scale_unit=m.scale_unit,
                    estimator=m.estimator, weight_mode=m.weight_mode,
                    r_power=m.r_power, n_patch=m.n_patch,
                )
            meas_list.append(m)
            print(
                f"  [{label}] Bin {b+1} measured in {time.perf_counter()-tb:.1f}s "
                f"(peak nz_bias={np.nanmax(m.nz_bias):.2f}, med b_r={np.nanmedian(m.b_r):.2f})",
                flush=True,
            )
        return meas_list

    if not only_sdss:
        m_desi_1p5_5 = measure_all_bins(desi_pack, (1.5, 5.0), estimator="LS", label="DESI 1.5-5 LS")
        m_desi_5_15 = measure_all_bins(desi_pack, (5.0, 15.0), estimator="LS", label="DESI 5-15 LS")
        m_desi_1p5_5_dp = measure_all_bins(desi_pack, (1.5, 5.0), estimator="DP", label="DESI 1.5-5 DP")
    else:
        m_desi_1p5_5 = m_desi_5_15 = m_desi_1p5_5_dp = None
    m_sdss_1p5_5 = measure_all_bins(sdss_pack, (1.5, 5.0), estimator="LS", label="SDSS 1.5-5 LS")
    m_sdss_5_15 = measure_all_bins(sdss_pack, (5.0, 15.0), estimator="LS", label="SDSS 5-15 LS")

    # Precompute forward operators (nonlinear Halofit, linear P(k), and constant-w_mm)
    print("Precomputing WZ forward operators...", flush=True)
    if not only_sdss:
        ops_desi_1p5 = wz.build_wz_operators(COSMO, z_edges_desi, z_grid_fine, scale_range=(1.5, 5.0), nonlinear=True)
        ops_desi_5 = wz.build_wz_operators(COSMO, z_edges_desi, z_grid_fine, scale_range=(5.0, 15.0), nonlinear=True)
        ops_desi_1p5_lin = wz.build_wz_operators(COSMO, z_edges_desi, z_grid_fine, scale_range=(1.5, 5.0), nonlinear=False)
        ops_desi_1p5_nowmm = make_const_wmm_ops(ops_desi_1p5)
        ops_desi_5_nowmm = make_const_wmm_ops(ops_desi_5)
    else:
        ops_desi_1p5 = ops_desi_5 = ops_desi_1p5_lin = ops_desi_1p5_nowmm = ops_desi_5_nowmm = None

    ops_sdss_1p5 = wz.build_wz_operators(COSMO, z_edges_sdss, z_grid_fine, scale_range=(1.5, 5.0), nonlinear=True)
    ops_sdss_5 = wz.build_wz_operators(COSMO, z_edges_sdss, z_grid_fine, scale_range=(5.0, 15.0), nonlinear=True)
    ops_sdss_1p5_lin = wz.build_wz_operators(COSMO, z_edges_sdss, z_grid_fine, scale_range=(1.5, 5.0), nonlinear=False)
    ops_sdss_1p5_nowmm = make_const_wmm_ops(ops_sdss_1p5)
    ops_sdss_5_nowmm = make_const_wmm_ops(ops_sdss_5)

    # Fit matrix: evaluate shift-and-stretch posteriors per tomographic bin
    print("Fitting SOM templates with fit_nz_shift_stretch across scale cuts & priors...", flush=True)
    fit_grid_kw = dict(
        dz_prior=(0.0, 0.15),
        ln_stretch_prior=(0.0, 0.25),
        dz_bounds=(-0.25, 0.25),
        ln_stretch_bounds=(-0.5, 0.5),
        n_dz=51,
        n_stretch=25,
    )

    configs = {}
    nz_map_store = {}
    if only_sdss and (WORK_DIR / "wz_summary.json").exists():
        prev_j = json.loads((WORK_DIR / "wz_summary.json").read_text())
        configs.update(prev_j["fits"])

    def run_cfg(name: str, meas_list, ops, *, bins_run=(0, 1, 2, 3), **kw):
        out = []
        maps = np.zeros((N_BINS, len(z_grid_fine)), dtype=np.float64)
        for b in range(N_BINS):
            if b not in bins_run:
                out.append(None)
                continue
            f = wz.fit_nz_shift_stretch(meas_list[b], ops, fid_nz_fine[b], **fit_grid_kw, **kw)
            out.append(summarize_fit(f, fid_mean_z[b]))
            maps[b] = f.nz_map
        configs[name] = out
        nz_map_store[name] = maps
        deltas = [f"{r['delta_mean_z']:+.4f}±{r['z_mean_std']:.4f}" if r else "—" for r in out]
        print(f"  {name:34s}: " + "  |  ".join(deltas), flush=True)

    if not only_sdss:
        # DESI 1.5-5 cMpc ablations
        run_cfg("desi_1p5_5_fid_diag", m_desi_1p5_5, ops_desi_1p5,
                bias_model="powerlaw", alpha_prior=(1.0, 1.0), include_magnification=True, diagonal_cov=True)
        run_cfg("desi_1p5_5_fullcov_hartlap", m_desi_1p5_5, ops_desi_1p5,
                bias_model="powerlaw", alpha_prior=(1.0, 1.0), include_magnification=True, diagonal_cov=False, hartlap=True)
        run_cfg("desi_1p5_5_dp_diag", m_desi_1p5_5_dp, ops_desi_1p5,
                bias_model="powerlaw", alpha_prior=(1.0, 1.0), include_magnification=True, diagonal_cov=True)
        run_cfg("desi_1p5_5_alpha_0_fixed", m_desi_1p5_5, ops_desi_1p5,
                bias_model="powerlaw", alpha_prior=(0.0, 0.0), include_magnification=True, diagonal_cov=True)
        run_cfg("desi_1p5_5_alpha_0_1", m_desi_1p5_5, ops_desi_1p5,
                bias_model="powerlaw", alpha_prior=(0.0, 1.0), include_magnification=True, diagonal_cov=True)
        run_cfg("desi_1p5_5_alpha_0_2p5", m_desi_1p5_5, ops_desi_1p5,
                bias_model="powerlaw", alpha_prior=(0.0, 2.5), include_magnification=True, diagonal_cov=True)
        run_cfg("desi_1p5_5_exp_poly", m_desi_1p5_5, ops_desi_1p5,
                bias_model="exp_poly", poly_order=2, include_magnification=True, diagonal_cov=True)
        run_cfg("desi_1p5_5_no_mag", m_desi_1p5_5, ops_desi_1p5,
                bias_model="powerlaw", alpha_prior=(1.0, 1.0), include_magnification=False, diagonal_cov=True)

        # w_mm(z) ablations on DESI 1.5-5 cMpc
        wmm_lin = np.asarray(ops_desi_1p5_lin.w_mm_slice, dtype=np.float64)
        wmm_one = np.ones_like(wmm_lin)
        m_desi_1p5_lin = [reweight_measurement_wmm(m, wmm_lin) for m in m_desi_1p5_5]
        m_desi_1p5_nowmm = [reweight_measurement_wmm(m, wmm_one) for m in m_desi_1p5_5]
        run_cfg("desi_1p5_5_linear_wmm", m_desi_1p5_lin, ops_desi_1p5_lin,
                bias_model="powerlaw", alpha_prior=(1.0, 1.0), include_magnification=False, diagonal_cov=True)
        run_cfg("desi_1p5_5_no_wmm", m_desi_1p5_nowmm, ops_desi_1p5_nowmm,
                bias_model="powerlaw", alpha_prior=(1.0, 1.0), include_magnification=False, diagonal_cov=True)

        # DESI 5-15 cMpc ablations
        run_cfg("desi_5_15_fid_diag", m_desi_5_15, ops_desi_5,
                bias_model="powerlaw", alpha_prior=(1.0, 1.0), include_magnification=True, diagonal_cov=True)
        run_cfg("desi_5_15_fullcov_hartlap", m_desi_5_15, ops_desi_5,
                bias_model="powerlaw", alpha_prior=(1.0, 1.0), include_magnification=True, diagonal_cov=False, hartlap=True)
        run_cfg("desi_5_15_alpha_0_fixed", m_desi_5_15, ops_desi_5,
                bias_model="powerlaw", alpha_prior=(0.0, 0.0), include_magnification=True, diagonal_cov=True)
        run_cfg("desi_5_15_alpha_0_2p5", m_desi_5_15, ops_desi_5,
                bias_model="powerlaw", alpha_prior=(0.0, 2.5), include_magnification=True, diagonal_cov=True)
        run_cfg("desi_5_15_no_mag", m_desi_5_15, ops_desi_5,
                bias_model="powerlaw", alpha_prior=(1.0, 1.0), include_magnification=False, diagonal_cov=True)
        m_desi_5_nowmm = [reweight_measurement_wmm(m, np.ones_like(m_desi_5_15[0].w_mm)) for m in m_desi_5_15]
        run_cfg("desi_5_15_no_wmm", m_desi_5_nowmm, ops_desi_5_nowmm,
                bias_model="powerlaw", alpha_prior=(1.0, 1.0), include_magnification=False, diagonal_cov=True)

    # Full SDSS DR17 ablation suite (173.1 deg^2, bins 1-3 well inside z < 0.90)
    run_cfg("sdss_1p5_5_fid_diag", m_sdss_1p5_5, ops_sdss_1p5,
            bins_run=(0, 1, 2),
            bias_model="powerlaw", alpha_prior=(1.0, 1.0), include_magnification=True, diagonal_cov=True)
    run_cfg("sdss_1p5_5_fullcov_hartlap", m_sdss_1p5_5, ops_sdss_1p5,
            bins_run=(0, 1, 2),
            bias_model="powerlaw", alpha_prior=(1.0, 1.0), include_magnification=True, diagonal_cov=False, hartlap=True)
    run_cfg("sdss_1p5_5_alpha_0_fixed", m_sdss_1p5_5, ops_sdss_1p5,
            bins_run=(0, 1, 2),
            bias_model="powerlaw", alpha_prior=(0.0, 0.0), include_magnification=True, diagonal_cov=True)
    run_cfg("sdss_1p5_5_alpha_0_1", m_sdss_1p5_5, ops_sdss_1p5,
            bins_run=(0, 1, 2),
            bias_model="powerlaw", alpha_prior=(0.0, 1.0), include_magnification=True, diagonal_cov=True)
    run_cfg("sdss_1p5_5_alpha_0_2p5", m_sdss_1p5_5, ops_sdss_1p5,
            bins_run=(0, 1, 2),
            bias_model="powerlaw", alpha_prior=(0.0, 2.5), include_magnification=True, diagonal_cov=True)
    run_cfg("sdss_1p5_5_exp_poly", m_sdss_1p5_5, ops_sdss_1p5,
            bins_run=(0, 1, 2),
            bias_model="exp_poly", poly_order=2, include_magnification=True, diagonal_cov=True)
    run_cfg("sdss_1p5_5_no_mag", m_sdss_1p5_5, ops_sdss_1p5,
            bins_run=(0, 1, 2),
            bias_model="powerlaw", alpha_prior=(1.0, 1.0), include_magnification=False, diagonal_cov=True)
    wmm_s_lin = np.asarray(ops_sdss_1p5_lin.w_mm_slice, dtype=np.float64)
    m_sdss_1p5_lin = [reweight_measurement_wmm(m, wmm_s_lin) for m in m_sdss_1p5_5]
    m_sdss_1p5_nowmm = [reweight_measurement_wmm(m, np.ones_like(wmm_s_lin)) for m in m_sdss_1p5_5]
    run_cfg("sdss_1p5_5_linear_wmm", m_sdss_1p5_lin, ops_sdss_1p5_lin,
            bins_run=(0, 1, 2),
            bias_model="powerlaw", alpha_prior=(1.0, 1.0), include_magnification=False, diagonal_cov=True)
    run_cfg("sdss_1p5_5_no_wmm", m_sdss_1p5_nowmm, ops_sdss_1p5_nowmm,
            bins_run=(0, 1, 2),
            bias_model="powerlaw", alpha_prior=(1.0, 1.0), include_magnification=False, diagonal_cov=True)
    run_cfg("sdss_5_15_fid_diag", m_sdss_5_15, ops_sdss_5,
            bins_run=(0, 1, 2),
            bias_model="powerlaw", alpha_prior=(1.0, 1.0), include_magnification=True, diagonal_cov=True)
    run_cfg("sdss_5_15_fullcov_hartlap", m_sdss_5_15, ops_sdss_5,
            bins_run=(0, 1, 2),
            bias_model="powerlaw", alpha_prior=(1.0, 1.0), include_magnification=True, diagonal_cov=False, hartlap=True)
    run_cfg("sdss_5_15_alpha_0_fixed", m_sdss_5_15, ops_sdss_5,
            bins_run=(0, 1, 2),
            bias_model="powerlaw", alpha_prior=(0.0, 0.0), include_magnification=True, diagonal_cov=True)
    m_sdss_5_nowmm = [reweight_measurement_wmm(m, np.ones_like(m_sdss_5_15[0].w_mm)) for m in m_sdss_5_15]
    run_cfg("sdss_5_15_no_wmm", m_sdss_5_nowmm, ops_sdss_5_nowmm,
            bins_run=(0, 1, 2),
            bias_model="powerlaw", alpha_prior=(1.0, 1.0), include_magnification=False, diagonal_cov=True)

    # Mode-amplitude WZ fit using SOM 3sDir WL-modes basis (interpolated onto z_grid_fine)
    z_mid_3s = som["z_mid_3s"].astype(np.float64)
    dec_3s = som["modes_3s_decoder"].astype(np.float64)  # (K, 4, n_z3)
    mean_3s = som["modes_3s_mean"].astype(np.float64)
    n_k_modes = min(dec_3s.shape[0], 6)

    def _fit_modes(meas_list, ops, bins_run=(0, 1, 2, 3)):
        out_m = []
        for b in range(N_BINS):
            if b not in bins_run:
                out_m.append(None)
                continue
            m_interp = np.interp(z_grid_fine, z_mid_3s, mean_3s[b], left=0.0, right=0.0)
            d_interp = np.vstack([
                np.interp(z_grid_fine, z_mid_3s, dec_3s[k, b], left=0.0, right=0.0)
                for k in range(n_k_modes)
            ])
            mf = wz.fit_nz_modes(
                meas_list[b], ops, m_interp, d_interp,
                bias_model="powerlaw", alpha_prior=(1.0, 1.0),
                include_magnification=True, diagonal_cov=True,
            )
            out_m.append({
                "z_mean_som": float(fid_mean_z[b]),
                "z_mean_post": float(mf.z_mean_post),
                "z_mean_std": float(mf.z_mean_std),
                "delta_mean_z": float(mf.z_mean_post - fid_mean_z[b]),
                "u_map": mf.u_map.tolist(),
            })
        return out_m

    mode_fits_sdss = _fit_modes(m_sdss_1p5_5, ops_sdss_1p5, bins_run=(0, 1, 2))
    print(
        "  WL-mode WZ fit (SDSS 1.5-5):       "
        + "  |  ".join(f"{r['delta_mean_z']:+.4f}±{r['z_mean_std']:.4f}" if r else "—" for r in mode_fits_sdss),
        flush=True,
    )

    if only_sdss:
        prev_npz = dict(np.load(WORK_DIR / "wz_results.npz"))
        prev_npz.update(
            z_mid_sdss=m_sdss_1p5_5[0].z_mid,
            b_r_sdss_1p5=m_sdss_1p5_5[0].b_r,
            b_r_sdss_5=m_sdss_5_15[0].b_r,
            nz_bias_sdss_1p5=np.stack([m.nz_bias for m in m_sdss_1p5_5], axis=0),
            nz_bias_err_sdss_1p5=np.stack([m.nz_bias_err for m in m_sdss_1p5_5], axis=0),
            nz_bias_sdss_5=np.stack([m.nz_bias for m in m_sdss_5_15], axis=0),
            nz_bias_err_sdss_5=np.stack([m.nz_bias_err for m in m_sdss_5_15], axis=0),
            nz_map_sdss_1p5=nz_map_store["sdss_1p5_5_fid_diag"],
            nz_map_sdss_5=nz_map_store["sdss_5_15_fid_diag"],
        )
        np.savez(WORK_DIR / "wz_results.npz", **prev_npz)
        wz_summary = json.loads((WORK_DIR / "wz_summary.json").read_text())
        wz_summary["sdss_1p5_5_b_r"] = np.asarray(m_sdss_1p5_5[0].b_r, dtype=np.float64).tolist()
        wz_summary["sdss_5_15_b_r"] = np.asarray(m_sdss_5_15[0].b_r, dtype=np.float64).tolist()
        wz_summary["fits"] = configs
        wz_summary["wl_mode_fits_sdss_1p5_5"] = mode_fits_sdss
        (WORK_DIR / "wz_summary.json").write_text(json.dumps(wz_summary, indent=2))
        print(f"SDSS WZ ablation stage completed in {time.perf_counter()-t0:.1f}s", flush=True)
        return wz_summary

    mode_fits = _fit_modes(m_desi_1p5_5, ops_desi_1p5, bins_run=(0, 1, 2, 3))
    print(
        "  WL-mode WZ fit (DESI 1.5-5):       "
        + "  |  ".join(f"{r['delta_mean_z']:+.4f}±{r['z_mean_std']:.4f}" for r in mode_fits),
        flush=True,
    )

    # Save measured vectors and MAP curves for plotting
    np.savez(
        WORK_DIR / "wz_results.npz",
        z_mid_desi=m_desi_1p5_5[0].z_mid,
        z_edges_desi=z_edges_desi,
        b_r_desi_1p5=m_desi_1p5_5[0].b_r,
        b_r_desi_5=m_desi_5_15[0].b_r,
        w_mm_desi_1p5=m_desi_1p5_5[0].w_mm,
        w_mm_desi_5=m_desi_5_15[0].w_mm,
        nz_bias_desi_1p5=np.stack([m.nz_bias for m in m_desi_1p5_5], axis=0),
        nz_bias_err_desi_1p5=np.stack([m.nz_bias_err for m in m_desi_1p5_5], axis=0),
        nz_bias_desi_5=np.stack([m.nz_bias for m in m_desi_5_15], axis=0),
        nz_bias_err_desi_5=np.stack([m.nz_bias_err for m in m_desi_5_15], axis=0),
        z_mid_sdss=m_sdss_1p5_5[0].z_mid,
        b_r_sdss_1p5=m_sdss_1p5_5[0].b_r,
        b_r_sdss_5=m_sdss_5_15[0].b_r,
        nz_bias_sdss_1p5=np.stack([m.nz_bias for m in m_sdss_1p5_5], axis=0),
        nz_bias_err_sdss_1p5=np.stack([m.nz_bias_err for m in m_sdss_1p5_5], axis=0),
        nz_bias_sdss_5=np.stack([m.nz_bias for m in m_sdss_5_15], axis=0),
        nz_bias_err_sdss_5=np.stack([m.nz_bias_err for m in m_sdss_5_15], axis=0),
        nz_map_desi_1p5=nz_map_store["desi_1p5_5_fid_diag"],
        nz_map_desi_5=nz_map_store["desi_5_15_fid_diag"],
        nz_map_sdss_1p5=nz_map_store["sdss_1p5_5_fid_diag"],
        nz_map_sdss_5=nz_map_store["sdss_5_15_fid_diag"],
    )

    wz_summary = {
        "n_patch": n_patch,
        "desi_bright_dark_area_deg2": area_desi_clean,
        "desi_bright_dark_n_ref": int(keep_rd.sum()),
        "sdss_area_deg2": area_sdss_clean,
        "sdss_n_ref": int(len(wzi["z_ref_sdss"])),
        "desi_z_edges": z_edges_desi.tolist(),
        "sdss_z_edges": z_edges_sdss.tolist(),
        "desi_1p5_5_b_r": np.asarray(m_desi_1p5_5[0].b_r, dtype=np.float64).tolist(),
        "desi_5_15_b_r": np.asarray(m_desi_5_15[0].b_r, dtype=np.float64).tolist(),
        "sdss_1p5_5_b_r": np.asarray(m_sdss_1p5_5[0].b_r, dtype=np.float64).tolist(),
        "sdss_5_15_b_r": np.asarray(m_sdss_5_15[0].b_r, dtype=np.float64).tolist(),
        "fits": configs,
        "wl_mode_fits_desi_1p5_5": mode_fits,
        "wl_mode_fits_sdss_1p5_5": mode_fits_sdss,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    (WORK_DIR / "wz_summary.json").write_text(json.dumps(wz_summary, indent=2))
    print(f"WZ stage completed in {wz_summary['elapsed_seconds']:.1f}s", flush=True)
    return wz_summary


# ---------------------------------------------------------------------------
# Stage 4: Merge JSON summary & produce figures in narcissus.mplstyle
# ---------------------------------------------------------------------------


def run_plots() -> None:
    print("=== Stage 4: Writing results JSON and figures ===", flush=True)
    prep = json.loads((WORK_DIR / "prep_summary.json").read_text())
    som_j = json.loads((WORK_DIR / "som_summary.json").read_text())
    wz_j = json.loads((WORK_DIR / "wz_summary.json").read_text())
    som = np.load(WORK_DIR / "som_results.npz")
    wzr = np.load(WORK_DIR / "wz_results.npz")

    combined = {
        "prep": prep,
        "som": som_j,
        "wz": wz_j,
    }
    out_json = RESULTS_DIR / "unions_photometry_nz.json"
    out_json.write_text(json.dumps(combined, indent=2))
    print(f"Wrote {out_json}", flush=True)

    colors = ["#008c99", "#d2691e", "#3f4a9a", "#b0850a", "#9a3466", "#2f9450"]

    # ------------------------------------------------------------------
    # Figure 1: SOM colour-space diagnostics, ZP derivatives, WL-modes
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.7))

    # Panel A: 64x64 SOM mean spectroscopic redshift map
    ax = axes[0]
    zmap = som["som64_cal_zmean"]
    im = ax.imshow(zmap, origin="lower", cmap="cividis", vmin=0.1, vmax=1.25, aspect="equal")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(r"Cell mean $z_{\rm spec}$")
    ax.set_xlabel("SOM $x$")
    ax.set_ylabel("SOM $y$")
    occ = som_j["occupancy"]
    ax.set_title(
        f"64×64 SOM ({100*occ['source_frac_in_supported_groups']:.1f}% src in spec groups)",
        fontsize=9.5,
    )

    # Panel B: Zero-point derivatives d<z>/d delta_ZP per band (AD vs FD)
    ax = axes[1]
    jac_ad = som["zp_jac_ad"]
    jac_fd = som["zp_jac_fd"]
    x_b = np.arange(5)
    band_labels = ["$u$", "$g$", "$r$", "$i$", "$z$"]
    for b in range(N_BINS):
        offset = (b - 1.5) * 0.16
        ax.bar(x_b + offset, jac_ad[b], width=0.15, color=colors[b], alpha=0.88, label=f"Bin {b+1}")
        ax.plot(x_b + offset, jac_fd[b], "o", color="#0c121b", ms=2.6, zorder=4)
    ax.axhline(0.0, color="#5b6470", lw=0.8)
    ax.set_xticks(x_b)
    ax.set_xticklabels(band_labels)
    ax.set_ylim(-0.33, 0.46)
    ax.set_ylabel(r"$\partial\langle z\rangle / \partial\delta_{\rm ZP}$ [mag$^{-1}$]")
    ax.set_title("Zero-point sensitivity (bars: AD, dots: FD)", fontsize=9.5)
    ax.legend(loc="upper left", ncol=2, fontsize=8.0)

    # Panel C: Cosmic-shear WL-modes discarded delta-chi^2 fraction
    ax = axes[2]
    ev_3s = som["modes_3s_ev"]
    ev_3w = som["modes_3w_ev"]
    ev_bt = som["modes_boot_ev"]
    for ev, col, ls, lbl in [
        (ev_3s, colors[0], "-", f"3sDir 2 deg² ({som_j['wl_modes']['s3dir_2deg2_n_modes_99']} modes)"),
        (ev_3w, colors[1], "--", f"3sDir 199 deg² ({som_j['wl_modes']['s3dir_199deg2_n_modes_99']} modes)"),
        (ev_bt, colors[2], ":", f"Bootstrap ({som_j['wl_modes']['bootstrap_n_modes_99']} modes)"),
    ]:
        k = np.arange(1, min(14, len(ev) + 1))
        rem = 1.0 - np.cumsum(ev[:len(k)]) / np.sum(ev)
        ax.plot(k, np.maximum(rem, 1e-5), "o", ls=ls, color=col, ms=3.5, label=lbl)
    ax.axhline(0.01, color="#5b6470", ls="--", lw=0.9, label="1% threshold")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 13.5)
    ax.set_ylim(1e-4, 1.15)
    ax.set_xlabel("Number of WL-modes kept")
    ax.set_ylabel(r"Discarded $E[\Delta\chi^2]$ fraction")
    ax.set_title("Cosmic-shear WL-mode compression", fontsize=9.5)
    ax.legend(loc="upper right", fontsize=7.6)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "unions_som_diagnostics.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: SOM direct calibration vs clustering-redshift n(z) per bin
    # ------------------------------------------------------------------
    z_grid = som["z_grid"]
    fid_nz = som["fid_nz"]
    nz_egs = som["nz_egs"]
    nz_as = som["nz_asinh"]
    fid_m = som["fid_mean_z"]
    bpz_edges = som["bpz_edges"]
    zm_d = wzr["z_mid_desi"]
    nzb_1p5 = wzr["nz_bias_desi_1p5"]
    err_1p5 = wzr["nz_bias_err_desi_1p5"]
    zm_s = wzr["z_mid_sdss"]
    nzb_s1 = wzr["nz_bias_sdss_1p5"]
    err_s1 = wzr["nz_bias_err_sdss_1p5"]

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.8), sharex=True, sharey=True)
    for b, ax in enumerate(axes.flat):
        fd = wz_j["fits"]["desi_1p5_5_fid_diag"][b]
        fs = wz_j["fits"]["sdss_1p5_5_fid_diag"][b]

        # Evaluate WZ MAP shift-and-stretch on the same dz=0.025 grid as fid_nz
        map_d_grid = np.asarray(
            wz.shift_stretch_nz(z_grid, fid_nz[b], fd["dz_map"], np.exp(fd["ln_stretch_map"])),
            dtype=np.float64,
        )
        map_s_grid = (
            np.asarray(
                wz.shift_stretch_nz(z_grid, fid_nz[b], fs["dz_map"], np.exp(fs["ln_stretch_map"])),
                dtype=np.float64,
            )
            if fs is not None
            else None
        )

        # Rescale raw nz_bias points by weighted best-fit bias amplitude against WZ MAP n(z)
        def _scale_pts(zm_arr, y_arr, e_arr, ref_nz):
            good = np.isfinite(y_arr) & np.isfinite(e_arr) & (e_arr > 0)
            pred = np.interp(zm_arr[good], z_grid, ref_nz)
            iv = 1.0 / (e_arr[good] ** 2)
            amp = float(np.sum(iv * y_arr[good] * pred) / np.maximum(np.sum(iv * pred * pred), 1e-12))
            return good, (amp if amp > 0.2 else 1.0)

        # Show SDSS DR17 (173 deg^2) data points in bins 1-3, DESI DR1 (38 deg^2) in bin 4
        if b < 3:
            gd_s, amp_s = _scale_pts(zm_s, nzb_s1[b], err_s1[b], map_s_grid)
            ax.errorbar(
                zm_s[gd_s], nzb_s1[b, gd_s] / amp_s, yerr=err_s1[b, gd_s] / amp_s,
                fmt="o", color="#0c121b", ms=3.4, lw=1.0, zorder=4,
                label="SDSS DR17 (173 deg², 1.5–5 cMpc)" if b == 0 else None,
            )
        else:
            gd_d, amp_d = _scale_pts(zm_d, nzb_1p5[b], err_1p5[b], map_d_grid)
            ax.errorbar(
                zm_d[gd_d], nzb_1p5[b, gd_d] / amp_d, yerr=err_1p5[b, gd_d] / amp_d,
                fmt="s", color="#5b6470", ms=3.2, lw=0.9, alpha=0.78, zorder=3,
                label="DESI DR1 (38 deg², 1.5–5 cMpc, bin 4)",
            )

        ax.plot(z_grid, fid_nz[b], color=colors[0], lw=1.9,
                label="SOM Euclidean (all zensus)" if b == 0 else None)
        ax.plot(z_grid, nz_egs[b], color=colors[2], lw=1.35, ls=":",
                label="SOM Euclidean (EGS DEEP2/3)" if b == 0 else None)
        ax.plot(z_grid, nz_as[b], color=colors[3], lw=1.35, ls="-.",
                label="SOM asinh fluxes (32×32)" if b == 0 else None)
        if map_s_grid is not None:
            ax.plot(z_grid, map_s_grid, color=colors[1], lw=1.6, ls="--",
                    label="WZ fit SDSS 1.5–5 cMpc (MAP)" if b == 0 else None)
        ax.plot(z_grid, map_d_grid, color=colors[5], lw=1.35, ls="-", alpha=0.85,
                label="WZ fit DESI 1.5–5 cMpc (MAP)" if b == 0 else None)

        ax.axvline(fid_m[b], color=colors[0], ls=":", lw=1.0, alpha=0.85)
        if fs is not None:
            ax.axvline(fs["z_mean_post"], color=colors[1], ls="--", lw=1.0, alpha=0.85)
            sub_wz = f"SDSS ${fs['delta_mean_z']:+.3f}\\pm{fs['z_mean_std']:.3f}$ | DESI ${fd['delta_mean_z']:+.3f}\\pm{fd['z_mean_std']:.3f}$"
        else:
            ax.axvline(fd["z_mean_post"], color=colors[5], ls="--", lw=1.0, alpha=0.85)
            sub_wz = f"DESI ${fd['delta_mean_z']:+.3f}\\pm{fd['z_mean_std']:.3f}$"
        ax.set_title(
            f"Bin {b+1} ($Z_B\\in[{bpz_edges[b]:.2f},{bpz_edges[b+1]:.2f})$, SOM $\\langle z\\rangle={fid_m[b]:.3f}$)\n{sub_wz}",
            fontsize=8.6,
        )
        ax.set_xlim(0.0, 1.48)
        ax.set_ylim(-0.65, 4.35)

    axes[1, 0].set_xlabel("Redshift $z$")
    axes[1, 1].set_xlabel("Redshift $z$")
    axes[0, 0].set_ylabel("$n(z)$")
    axes[1, 0].set_ylabel("$n(z)$")
    h0, l0 = axes[0, 0].get_legend_handles_labels()
    h3, l3 = axes[1, 1].get_legend_handles_labels()
    fig.legend(h0 + h3, l0 + l3, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.01), fontsize=8.2)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIGURES_DIR / "unions_som_vs_wz_nz.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: WZ shift delta<z> = <z>_WZ - <z>_SOM across ablations
    # ------------------------------------------------------------------
    rows = [
        ("sdss_1p5_5_fid_diag", "SDSS 1.5–5 cMpc ($\\alpha=1\\pm1$, mag, diag)"),
        ("sdss_1p5_5_fullcov_hartlap", "SDSS 1.5–5 cMpc (full cov + Hartlap)"),
        ("sdss_1p5_5_alpha_0_fixed", "SDSS 1.5–5 cMpc (fixed $\\alpha=0$)"),
        ("sdss_1p5_5_alpha_0_1", "SDSS 1.5–5 cMpc ($\\alpha=0\\pm1$)"),
        ("sdss_1p5_5_alpha_0_2p5", "SDSS 1.5–5 cMpc ($\\alpha=0\\pm2.5$)"),
        ("sdss_1p5_5_exp_poly", "SDSS 1.5–5 cMpc (exp-poly, DES Y6)"),
        ("sdss_1p5_5_no_mag", "SDSS 1.5–5 cMpc (no magnification)"),
        ("sdss_1p5_5_linear_wmm", "SDSS 1.5–5 cMpc (linear $w_{mm}$, no mag)"),
        ("sdss_1p5_5_no_wmm", "SDSS 1.5–5 cMpc (omit $w_{mm}$, no mag)"),
        ("sdss_5_15_fid_diag", "SDSS 5–15 cMpc ($\\alpha=1\\pm1$, mag, diag)"),
        ("sdss_5_15_no_wmm", "SDSS 5–15 cMpc (omit $w_{mm}$, no mag)"),
        ("desi_1p5_5_fid_diag", "DESI 1.5–5 cMpc ($\\alpha=1\\pm1$, mag, diag)"),
        ("desi_1p5_5_alpha_0_fixed", "DESI 1.5–5 cMpc (fixed $\\alpha=0$)"),
        ("desi_1p5_5_no_mag", "DESI 1.5–5 cMpc (no magnification)"),
        ("desi_1p5_5_no_wmm", "DESI 1.5–5 cMpc (omit $w_{mm}$, no mag)"),
        ("desi_5_15_fid_diag", "DESI 5–15 cMpc ($\\alpha=1\\pm1$, mag, diag)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(11.6, 5.9), sharey=True)
    y_pos = np.arange(len(rows))
    for b, ax in enumerate(axes):
        sig_som = som_j["ensembles"]["sigma_mean_z_3sdir_2deg2"][b]
        ax.axvspan(-sig_som, sig_som, color="#e4e1d8", alpha=0.8, zorder=0)
        ax.axvline(0.0, color="#0c121b", lw=0.85)
        ax.axhline(10.5, color="#c8c4b8", ls=":", lw=0.8)
        for i, (key, _) in enumerate(rows):
            entry = wz_j["fits"].get(key, [None] * N_BINS)[b]
            if entry is None:
                continue
            d = entry["delta_mean_z"]
            s = entry["z_mean_std"]
            if "no_wmm" in key or "linear_wmm" in key:
                col = colors[1]
            elif "5_15" in key:
                col = colors[5]
            elif "desi" in key:
                col = colors[2]
            else:
                col = colors[0]
            ax.errorbar(d, i, xerr=s, fmt="o", color=col, ms=4.2, lw=1.2, zorder=3)
        ax.set_title(f"Bin {b+1} (SOM $\\langle z\\rangle={fid_m[b]:.3f}$)", fontsize=9.2)
        ax.set_xlabel(r"$\langle z\rangle_{\rm WZ} - \langle z\rangle_{\rm SOM}$")
        ax.set_xlim(-0.155, 0.145)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([lbl for _, lbl in rows], fontsize=8.2)
    axes[0].invert_yaxis()
    from matplotlib.lines import Line2D
    leg_handles = [
        Line2D([0], [0], marker="o", color=colors[0], lw=1.2, ms=4.2, label="SDSS 1.5–5 cMpc"),
        Line2D([0], [0], marker="o", color=colors[2], lw=1.2, ms=4.2, label="DESI 1.5–5 cMpc"),
        Line2D([0], [0], marker="o", color=colors[1], lw=1.2, ms=4.2, label=r"$w_{mm}$ ablation"),
        Line2D([0], [0], marker="o", color=colors[5], lw=1.2, ms=4.2, label="5–15 cMpc"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", ncol=4, bbox_to_anchor=(0.56, 0.955), fontsize=8.2)
    fig.suptitle(
        "Clustering-redshift shift relative to fiducial SOM (shaded: ±1σ 3sDir SOM uncertainty)",
        x=0.02, ha="left", fontsize=9.8, y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIGURES_DIR / "unions_wz_ablations.png")
    plt.close(fig)
    print(f"Saved figures under {FIGURES_DIR}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["prep", "som", "wz", "plots", "all"], default="all")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--n-patch", type=int, default=48)
    parser.add_argument("--asinh-train-max", type=int, default=120_000)
    parser.add_argument("--asinh-assign-max", type=int, default=400_000)
    parser.add_argument("--only-sdss", action="store_true")
    args = parser.parse_args()

    if args.part in ("prep", "all"):
        run_prep()
    if args.part in ("som", "all"):
        run_som(asinh_train_max=args.asinh_train_max, asinh_assign_max=args.asinh_assign_max)
    if args.part in ("wz", "all"):
        run_wz(num_threads=args.threads, n_patch=args.n_patch, only_sdss=args.only_sdss)
    if args.part in ("plots", "all"):
        run_plots()


if __name__ == "__main__":
    main()
