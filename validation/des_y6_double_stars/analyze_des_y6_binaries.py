#!/usr/bin/env python3
"""Analyze unresolved Gaia DR4/DR3 binary contamination in DES Y6 public Piff reserve stars.

Computes:
1. Gaia DR4 & DR3 cross-match, sep2 nearest-neighbor distances, completeness vs m_r.
2. 90-deg Gaia DR3 -> DR4 scan-angle phase convention check & IPD directional alignment (E+, B+, E-)
   for both 2nd-moment (q2) and 4th-moment (q4) PSF residuals, with 30-patch sky jackknife & 200 shuffles.
3. Single-epoch variance, size residuals (dT/T, dT4/T4), and cross-exposure repeating variance
   (sigma_att^2) across Gaia binary classes, bright (m_r < 16.5) vs faint (m_r >= 16.5), and |b| boxes.
4. Matched-control binary veto tests (DR4 Cut A, DR4 Cut C, Naive DR4 Cut A, DR3 Cut A) vs
   1-to-1 (m_r, g-i, RA, Dec, BAND) matched controls, unweighted and DES band-S/N weighted.
5. Saves enriched parquet for treecorr Rowe & 4th-moment 2pt correlations (run_treecorr_rho.py).
"""
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

DATA_DIR = os.path.expanduser("~/data/public/des/y6-psf-sample")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)

# DES Y6 galaxy S/N band weights from gate3_mdet.py / weights.json (normalized to z=1)
DES_BAND_W = {"r": 1.582746, "i": 1.446068, "z": 1.000000, "g": 0.0}
BOX_NAMES = {0: "low_b_west (|b|~40)", 1: "high_b_stripe82 (|b|~60)", 2: "sgp_high_b (|b|~85)"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def radec_to_xyz(ra_deg, dec_deg):
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    cd = np.cos(dec)
    return np.column_stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)])


def compute_sep2_arcsec(ra_deg, dec_deg):
    """Nearest other source separation in arcsec using 3D unit-sphere cKDTree."""
    xyz = radec_to_xyz(ra_deg, dec_deg)
    tree = cKDTree(xyz)
    d, _ = tree.query(xyz, k=2, workers=2)
    # chord distance -> angular separation in arcsec
    chord = np.clip(d[:, 1], 0.0, 2.0)
    ang_rad = 2.0 * np.arcsin(0.5 * chord)
    return np.rad2deg(ang_rad) * 3600.0


def assign_jk_patches(ra, dec, box_id, nx=5, ny=2):
    """Assign 30 deterministic sky-jackknife patches (10 per box, 5x2 RA/Dec grid)."""
    patch = np.zeros(len(ra), dtype=np.int32)
    for b in range(3):
        m = box_id == b
        if not np.any(m):
            continue
        r0, r1 = np.percentile(ra[m], [0, 100])
        d0, d1 = np.percentile(dec[m], [0, 100])
        ix = np.clip(np.floor((ra[m] - r0) / max(r1 - r0, 1e-6) * nx).astype(int), 0, nx - 1)
        iy = np.clip(np.floor((dec[m] - d0) / max(d1 - d0, 1e-6) * ny).astype(int), 0, ny - 1)
        patch[m] = b * (nx * ny) + iy * nx + ix
    return patch


def jk_mean_err(vals, weights, patches, npatch=30):
    """Weighted mean and leave-one-patch-out jackknife standard error."""
    wsum = np.bincount(patches, weights=weights, minlength=npatch)
    vwsum = np.bincount(patches, weights=vals * weights, minlength=npatch)
    W = wsum.sum()
    if W <= 0:
        return np.nan, np.nan
    full = vwsum.sum() / W
    valid = wsum < W
    jk_vals = (vwsum.sum() - vwsum[valid]) / (W - wsum[valid])
    n = jk_vals.size
    if n < 2:
        return float(full), np.nan
    err = np.sqrt((n - 1) / n * np.sum((jk_vals - jk_vals.mean()) ** 2))
    return float(full), float(err)


def jk_diff_err(v1, w1, p1, v2, w2, p2, npatch=30):
    """Jackknife paired difference (mean1 - mean2) and its standard error."""
    w1s = np.bincount(p1, weights=w1, minlength=npatch)
    v1s = np.bincount(p1, weights=v1 * w1, minlength=npatch)
    w2s = np.bincount(p2, weights=w2, minlength=npatch)
    v2s = np.bincount(p2, weights=v2 * w2, minlength=npatch)
    W1, W2 = w1s.sum(), w2s.sum()
    if W1 <= 0 or W2 <= 0:
        return np.nan, np.nan
    full = v1s.sum() / W1 - v2s.sum() / W2
    jk = (v1s.sum() - v1s) / np.maximum(W1 - w1s, 1e-30) - (v2s.sum() - v2s) / np.maximum(W2 - w2s, 1e-30)
    err = np.sqrt((npatch - 1) / npatch * np.sum((jk - jk.mean()) ** 2))
    return float(full), float(err)


def ipd_alignment(q1, q2, phase_deg, w, patches, rng, n_shuf=200):
    """Directional IPD alignment E+, B+, E- with JK errors and phase-shuffled null."""
    ok = np.isfinite(q1) & np.isfinite(q2) & np.isfinite(phase_deg) & (w > 0)
    if ok.sum() < 20:
        return {"n": int(ok.sum())}
    q1, q2, ph, w, p = q1[ok], q2[ok], np.deg2rad(phase_deg[ok]), w[ok], patches[ok]
    c2, s2 = np.cos(2.0 * ph), np.sin(2.0 * ph)
    ep = q1 * c2 + q2 * s2
    bp = -q1 * s2 + q2 * c2
    em = q1 * c2 - q2 * s2

    ep_m, ep_jk = jk_mean_err(ep, w, p)
    bp_m, bp_jk = jk_mean_err(bp, w, p)
    em_m, em_jk = jk_mean_err(em, w, p)

    # 200 phase-shuffled nulls
    shuf_ep = np.empty(n_shuf)
    W = w.sum()
    for i in range(n_shuf):
        perm = rng.permutation(len(ph))
        shuf_ep[i] = np.sum(w * (q1 * c2[perm] + q2 * s2[perm])) / W
    shuf_std = float(np.std(shuf_ep, ddof=1))

    return {
        "n": int(ok.sum()),
        "E_plus": ep_m,
        "E_plus_jk_err": ep_jk,
        "E_plus_shuf_err": shuf_std,
        "E_plus_snr_jk": float(ep_m / ep_jk) if ep_jk > 0 else np.nan,
        "E_plus_snr_shuf": float(ep_m / shuf_std) if shuf_std > 0 else np.nan,
        "B_plus": bp_m,
        "B_plus_jk_err": bp_jk,
        "B_plus_snr_jk": float(bp_m / bp_jk) if bp_jk > 0 else np.nan,
        "E_minus": em_m,
        "E_minus_jk_err": em_jk,
        "E_minus_snr_jk": float(em_m / em_jk) if em_jk > 0 else np.nan,
    }


def compute_repeating_pairs(df):
    """Build cross-exposure same-star pairs (same COADD_OBJECT_ID, different EXPNUM, r/i/z).

    Returns DataFrame of pairs with per-pair products for q2, q4, dT/T, and both star flags.
    """
    valid = (df["COADD_OBJECT_ID"] > 0) & df["is_riz"]
    sub = df.loc[valid, [
        "COADD_OBJECT_ID", "EXPNUM", "BAND", "patch", "w_des", "R_MAG", "BOX_ID",
        "q2_1", "q2_2", "q4_1", "q4_2", "dT_T", "dT4_T4",
        "dr4_matched", "dr4_ruwe", "dr4_fmp", "dr4_amp", "dr4_sep2", "dr4_nss", "dr4_blended", "dr4_galcand",
        "cut_dr4_A", "cut_dr4_C", "cut_dr4_naiveA", "cut_dr3_A",
    ]].copy()
    sub["row_idx"] = sub.index.values

    # Group by COADD_OBJECT_ID and form adjacent-exposure pairs (fast, unbiased, ~N_obs - 1 pairs per star)
    # Sort by COADD_OBJECT_ID, EXPNUM
    sub = sub.sort_values(["COADD_OBJECT_ID", "EXPNUM"]).reset_index(drop=True)
    cid = sub["COADD_OBJECT_ID"].values
    exp = sub["EXPNUM"].values
    # Pair i with i+1 when same COADD_OBJECT_ID and different EXPNUM
    same = (cid[:-1] == cid[1:]) & (exp[:-1] != exp[1:])
    i1 = np.where(same)[0]
    i2 = i1 + 1

    pairs = pd.DataFrame({
        "idx1": sub["row_idx"].values[i1],
        "idx2": sub["row_idx"].values[i2],
        "COADD_OBJECT_ID": cid[i1],
        "patch": sub["patch"].values[i1],
        "BOX_ID": sub["BOX_ID"].values[i1],
        "R_MAG": sub["R_MAG"].values[i1],
        "w_des": np.sqrt(sub["w_des"].values[i1] * sub["w_des"].values[i2]),
        "same_band": (sub["BAND"].values[i1] == sub["BAND"].values[i2]),
        "q2_prod": 0.5 * (sub["q2_1"].values[i1] * sub["q2_1"].values[i2] + sub["q2_2"].values[i1] * sub["q2_2"].values[i2]),
        "q4_prod": 0.5 * (sub["q4_1"].values[i1] * sub["q4_1"].values[i2] + sub["q4_2"].values[i1] * sub["q4_2"].values[i2]),
        "dT_prod": sub["dT_T"].values[i1] * sub["dT_T"].values[i2],
        "dT4_prod": sub["dT4_T4"].values[i1] * sub["dT4_T4"].values[i2],
        "dr4_matched": sub["dr4_matched"].values[i1],
        "dr4_ruwe": sub["dr4_ruwe"].values[i1],
        "dr4_fmp": sub["dr4_fmp"].values[i1],
        "dr4_amp": sub["dr4_amp"].values[i1],
        "dr4_sep2": sub["dr4_sep2"].values[i1],
        "dr4_nss": sub["dr4_nss"].values[i1],
        "dr4_blended": sub["dr4_blended"].values[i1],
        "dr4_galcand": sub["dr4_galcand"].values[i1],
        "cut_dr4_A": sub["cut_dr4_A"].values[i1],
        "cut_dr4_C": sub["cut_dr4_C"].values[i1],
        "cut_dr4_naiveA": sub["cut_dr4_naiveA"].values[i1],
        "cut_dr3_A": sub["cut_dr3_A"].values[i1],
    })
    return pairs


def build_matched_control(df, cut_mask, seed=42):
    """Star-level 1-to-1 matched control: for every vetoed unique star (COADD_OBJECT_ID),
    find a unique non-vetoed star matched in (BOX_ID, R_MAG, g-i, RA, DEC, log(N_obs))
    without replacement, then project that star-level mask onto all exposures of those stars.
    Guarantees identical unique-star counts and matched exposure multiplicity for repeating pairs.
    """
    rng = np.random.default_rng(seed)
    ctrl_mask = np.zeros(len(df), dtype=bool)

    # Build star-level table (assign negative unique IDs to rare rows with COADD_OBJECT_ID <= 0)
    cid = df["COADD_OBJECT_ID"].values.copy()
    bad = cid <= 0
    if np.any(bad):
        cid[bad] = -np.arange(1, int(bad.sum()) + 1, dtype=cid.dtype)

    tmp = pd.DataFrame({
        "cid": cid,
        "box": df["BOX_ID"].values,
        "mr": np.where((df["R_MAG"] > 0) & (df["R_MAG"] < 30), df["R_MAG"].values, 19.5),
        "gi": np.where((df["G_MAG"] > 0) & (df["I_MAG"] > 0), (df["G_MAG"] - df["I_MAG"]).values, 1.3),
        "ra": df["RA"].values,
        "dec": df["DEC"].values,
        "veto": cut_mask.astype(bool),
    })
    stars = tmp.groupby("cid", as_index=False).agg(
        box=("box", "first"),
        mr=("mr", "first"),
        gi=("gi", "first"),
        ra=("ra", "mean"),
        dec=("dec", "mean"),
        nobs=("veto", "size"),
        veto=("veto", "any"),
    )
    ctrl_cids = set()
    for bx in range(3):
        in_bx = stars["box"].values == bx
        veto_idx = np.where(in_bx & stars["veto"].values)[0]
        pool_idx = np.where(in_bx & (~stars["veto"].values))[0]
        if len(veto_idx) == 0 or len(pool_idx) == 0:
            continue
        cosd = np.cos(np.deg2rad(np.median(stars["dec"].values[in_bx])))
        feat_pool = np.column_stack([
            stars["mr"].values[pool_idx] / 0.25,
            stars["gi"].values[pool_idx] / 0.25,
            (stars["ra"].values[pool_idx] * cosd) / 1.5,
            stars["dec"].values[pool_idx] / 1.5,
            np.log1p(stars["nobs"].values[pool_idx]) / 0.35,
        ])
        feat_veto = np.column_stack([
            stars["mr"].values[veto_idx] / 0.25,
            stars["gi"].values[veto_idx] / 0.25,
            (stars["ra"].values[veto_idx] * cosd) / 1.5,
            stars["dec"].values[veto_idx] / 1.5,
            np.log1p(stars["nobs"].values[veto_idx]) / 0.35,
        ])
        tree = cKDTree(feat_pool)
        k = min(20, len(pool_idx))
        _, nbrs = tree.query(feat_veto, k=k, workers=2)
        used = np.zeros(len(pool_idx), dtype=bool)
        order = rng.permutation(len(veto_idx))
        for oi in order:
            row_nbrs = nbrs[oi] if k > 1 else [nbrs[oi]]
            picked = -1
            for nb in row_nbrs:
                if not used[nb]:
                    picked = nb
                    break
            if picked < 0:
                avail = np.where(~used)[0]
                if len(avail) == 0:
                    continue
                picked = int(rng.choice(avail))
            used[picked] = True
            ctrl_cids.add(stars["cid"].values[pool_idx[picked]])

    ctrl_mask = np.isin(cid, list(ctrl_cids))
    return ctrl_mask


def main():
    t0 = time.time()
    log("Loading DES Y6 3-box reserve stars and Gaia DR4/DR3...")
    des = pd.read_parquet(os.path.join(DATA_DIR, "des_y6_piff_reserve_3boxes.parquet"))
    g4 = pd.read_parquet(os.path.join(DATA_DIR, "gaia_dr4_3boxes.parquet"))
    g3 = pd.read_parquet(os.path.join(DATA_DIR, "gaia_dr3_3boxes.parquet"))
    log(f"Loaded DES={len(des):,}, Gaia DR4={len(g4):,}, Gaia DR3={len(g3):,}")

    # Clean finite DES moments (same quality cuts as gate3_psf.py)
    ok = (
        np.isfinite(des["T_DATA"]) & np.isfinite(des["T_MODEL"]) & (des["T_MODEL"] > 0)
        & np.isfinite(des["T4_DATA"]) & np.isfinite(des["T4_MODEL"]) & (des["T4_MODEL"] > 0)
        & np.isfinite(des["G1_DATA"]) & np.isfinite(des["G1_MODEL"])
        & np.isfinite(des["G2_DATA"]) & np.isfinite(des["G2_MODEL"])
        & np.isfinite(des["G41_DATA"]) & np.isfinite(des["G41_MODEL"])
        & np.isfinite(des["G42_DATA"]) & np.isfinite(des["G42_MODEL"])
    )
    des = des.loc[ok].reset_index(drop=True)
    des["is_riz"] = des["BAND"].isin(["r", "i", "z"])
    des["w_des"] = des["BAND"].map(DES_BAND_W).astype(np.float64)
    des["patch"] = assign_jk_patches(des["RA"].values, des["DEC"].values, des["BOX_ID"].values)

    # Residuals
    des["q2_1"] = (des["G1_DATA"] - des["G1_MODEL"]).astype(np.float64)
    des["q2_2"] = (des["G2_DATA"] - des["G2_MODEL"]).astype(np.float64)
    des["q4_1"] = (des["G41_DATA"] - des["G41_MODEL"]).astype(np.float64)
    des["q4_2"] = (des["G42_DATA"] - des["G42_MODEL"]).astype(np.float64)
    des["dT_T"] = ((des["T_DATA"] - des["T_MODEL"]) / des["T_MODEL"]).astype(np.float64)
    des["dT4_T4"] = ((des["T4_DATA"] - des["T4_MODEL"]) / des["T4_MODEL"]).astype(np.float64)
    des["q2_var"] = 0.5 * (des["q2_1"] ** 2 + des["q2_2"] ** 2)
    des["q4_var"] = 0.5 * (des["q4_1"] ** 2 + des["q4_2"] ** 2)
    des["q2_abs"] = np.hypot(des["q2_1"], des["q2_2"])
    des["gi"] = np.where((des["G_MAG"] > 0) & (des["I_MAG"] > 0), des["G_MAG"] - des["I_MAG"], np.nan)

    # Compute sep2 inside complete Gaia DR4 & DR3
    log("Computing Gaia DR4 & DR3 nearest-neighbor sep2...")
    g4["sep2"] = compute_sep2_arcsec(g4["ra"].values, g4["dec"].values)
    g3["sep2"] = compute_sep2_arcsec(g3["ra"].values, g3["dec"].values)

    # Cross-match DES -> Gaia DR4 and DR3 within 1.0 arcsec
    log("Cross-matching DES Y6 to Gaia DR4 and DR3 (1.0 arcsec)...")
    xyz_des = radec_to_xyz(des["RA"].values, des["DEC"].values)
    max_chord = 2.0 * np.sin(0.5 * np.deg2rad(1.0 / 3600.0))

    tree4 = cKDTree(radec_to_xyz(g4["ra"].values, g4["dec"].values))
    d4, idx4 = tree4.query(xyz_des, distance_upper_bound=max_chord, workers=2)
    m4 = np.isfinite(d4) & (idx4 < len(g4))
    des["dr4_matched"] = m4
    for col, outc in [
        ("phot_g_mean_mag", "dr4_gmag"), ("bp_rp", "dr4_bprp"), ("ruwe", "dr4_ruwe"),
        ("ipd_frac_multi_peak", "dr4_fmp"), ("ipd_gof_harmonic_amplitude", "dr4_amp"),
        ("ipd_gof_harmonic_phase", "dr4_phase"), ("sep2", "dr4_sep2"),
        ("blended", "dr4_blended"), ("non_single_star", "dr4_nss"),
        ("in_galaxy_candidates", "dr4_galcand"), ("in_qso_candidates", "dr4_qsocand"),
    ]:
        arr = np.full(len(des), np.nan, dtype=np.float64)
        vals = pd.to_numeric(g4[col], errors="coerce").values
        arr[m4] = vals[idx4[m4]]
        des[outc] = arr

    tree3 = cKDTree(radec_to_xyz(g3["ra"].values, g3["dec"].values))
    d3, idx3 = tree3.query(xyz_des, distance_upper_bound=max_chord, workers=2)
    m3 = np.isfinite(d3) & (idx3 < len(g3))
    des["dr3_matched"] = m3
    for col, outc in [
        ("ruwe", "dr3_ruwe"), ("ipd_frac_multi_peak", "dr3_fmp"),
        ("ipd_gof_harmonic_amplitude", "dr3_amp"), ("ipd_gof_harmonic_phase", "dr3_phase"),
        ("sep2", "dr3_sep2"), ("non_single_star", "dr3_nss"), ("duplicated_source", "dr3_dup"),
    ]:
        arr = np.full(len(des), np.nan, dtype=np.float64)
        vals = pd.to_numeric(g3[col], errors="coerce").values
        arr[m3] = vals[idx3[m3]]
        des[outc] = arr

    # Define Gaia binary veto flags (applied to matched stars)
    dr4_nss_pos = des["dr4_matched"] & np.isfinite(des["dr4_nss"]) & (des["dr4_nss"] > 0)
    dr4_blended_pos = des["dr4_matched"] & np.isfinite(des["dr4_blended"]) & (des["dr4_blended"] > 0)
    dr4_gal_pos = des["dr4_matched"] & np.isfinite(des["dr4_galcand"]) & (des["dr4_galcand"] > 0)

    des["cut_dr4_A"] = (
        des["dr4_matched"] & (
            (des["dr4_ruwe"] > 1.4) | (des["dr4_fmp"] > 2) | dr4_nss_pos
            | (des["dr4_sep2"] < 1.5) | dr4_blended_pos | dr4_gal_pos
        )
    )
    # Scan-law-safe Cut C (no fixed global ipd_gof_harmonic_amplitude threshold, which varies 1.8x with ecliptic latitude)
    des["cut_dr4_C_noamp"] = (
        des["dr4_matched"] & (
            (des["dr4_ruwe"] > 1.2) | (des["dr4_fmp"] > 1)
            | dr4_nss_pos | (des["dr4_sep2"] < 2.0) | dr4_blended_pos | dr4_gal_pos
        )
    )
    des["cut_dr4_C"] = (
        des["cut_dr4_C_noamp"] | (des["dr4_matched"] & (des["dr4_amp"] > 0.20))
    )
    des["cut_dr4_naiveA"] = (
        des["dr4_matched"] & ((des["dr4_ruwe"] > 1.4) | (des["dr4_fmp"] > 2) | dr4_nss_pos)
    )
    des["cut_dr3_A"] = (
        des["dr3_matched"] & (
            (des["dr3_ruwe"] > 1.4) | (des["dr3_fmp"] > 2)
            | (np.isfinite(des["dr3_nss"]) & (des["dr3_nss"] > 0))
            | (np.isfinite(des["dr3_dup"]) & (des["dr3_dup"] > 0))
        )
    )

    # Focus analysis on DES Y6 shear bands r, i, z (matching gate3_psf.py)
    riz = des.loc[des["is_riz"]].reset_index(drop=True)
    log(f"Shear bands (r,i,z): {len(riz):,} star-exposures, {riz['COADD_OBJECT_ID'].nunique():,} unique COADD_OBJECT_IDs")

    # Build star-level 1-to-1 matched controls for each cut
    log("Building star-level 1-to-1 (m_r, g-i, RA, Dec, N_obs) matched controls...")
    for cname in ["cut_dr4_A", "cut_dr4_C_noamp", "cut_dr4_C", "cut_dr4_naiveA", "cut_dr3_A"]:
        riz[f"ctrl_{cname}"] = build_matched_control(riz, riz[cname].values, seed=100 + len(cname))

    # Save enriched r,i,z parquet for treecorr script
    enriched_path = os.path.join(DATA_DIR, "des_y6_riz_gaia_matched.parquet")
    riz.to_parquet(enriched_path, compression="zstd", index=False)
    log(f"Saved enriched r,i,z table to {enriched_path} ({os.path.getsize(enriched_path)/1e6:.1f} MB)")

    results = {
        "sample_summary": {
            "n_all_bands": int(len(des)),
            "n_riz": int(len(riz)),
            "n_unique_coadd_riz": int(riz.loc[riz["COADD_OBJECT_ID"] > 0, "COADD_OBJECT_ID"].nunique()),
            "dr4_match_frac_riz": float(riz["dr4_matched"].mean()),
            "dr3_match_frac_riz": float(riz["dr3_matched"].mean()),
            "bright_frac_mr_lt_16p5": float(((riz["R_MAG"] > 0) & (riz["R_MAG"] < 16.5)).mean()),
            "faint_frac_mr_ge_16p5": float((riz["R_MAG"] >= 16.5).mean()),
            "gaia_star_counts": {int(k): int(v) for k, v in riz["GAIA_STAR"].value_counts().items()},
            "median_T_model_by_band": {b: float(des.loc[des["BAND"] == b, "T_MODEL"].median()) for b in ["g", "r", "i", "z"]},
        }
    }

    # 1. Magnitude-bin completeness & residuals
    mag_bins = [(0, 16.5, "<16.5 (bright)"), (16.5, 18.0, "16.5-18.0"), (18.0, 19.5, "18.0-19.5"),
                (19.5, 20.5, "19.5-20.5"), (20.5, 21.5, "20.5-21.5"), (21.5, 30.0, ">=21.5")]
    mag_table = []
    for m0, m1, label in mag_bins:
        sel = (riz["R_MAG"] >= m0) & (riz["R_MAG"] < m1)
        sub = riz.loc[sel]
        w = np.ones(len(sub))
        p = sub["patch"].values
        q2v, q2e = jk_mean_err(sub["q2_var"].values, w, p)
        q4v, q4e = jk_mean_err(sub["q4_var"].values, w, p)
        dt, dte = jk_mean_err(sub["dT_T"].values, w, p)
        mag_table.append({
            "bin": label, "n": int(len(sub)),
            "dr4_match": float(sub["dr4_matched"].mean()),
            "dr3_match": float(sub["dr3_matched"].mean()),
            "dr4_ruwe_cov": float((sub["dr4_matched"] & np.isfinite(sub["dr4_ruwe"])).mean()),
            "dr3_ruwe_cov": float((sub["dr3_matched"] & np.isfinite(sub["dr3_ruwe"])).mean()),
            "cut_dr4_A_frac": float(sub["cut_dr4_A"].mean()),
            "cut_dr4_C_frac": float(sub["cut_dr4_C"].mean()),
            "var_q2": q2v, "var_q2_err": q2e,
            "var_q4": q4v, "var_q4_err": q4e,
            "mean_dT_T": dt, "mean_dT_T_err": dte,
        })
    results["mag_bins"] = mag_table

    # 2. Directional IPD alignment (DR4 vs DR3 -> 90 deg flip check, 2nd & 4th moments!)
    log("Measuring Gaia DR4 vs DR3 directional IPD alignment (E+, B+, E-)...")
    rng = np.random.default_rng(2026)
    w_unw = np.ones(len(riz))
    w_des = riz["w_des"].values
    p_all = riz["patch"].values

    clean_dr4 = (
        riz["dr4_matched"] & (riz["dr4_ruwe"] < 1.1) & (riz["dr4_amp"] < 0.05)
        & (riz["dr4_fmp"] == 0) & (riz["dr4_sep2"] > 2.0)
        & (~(np.isfinite(riz["dr4_nss"]) & (riz["dr4_nss"] > 0)))
        & (~(np.isfinite(riz["dr4_blended"]) & (riz["dr4_blended"] > 0)))
    )
    ipd_tests = {
        "dr4_clean_single": (clean_dr4, "dr4_phase"),
        "dr4_ruwe_gt_1p4": (riz["dr4_matched"] & (riz["dr4_ruwe"] > 1.4), "dr4_phase"),
        "dr3_ruwe_gt_1p4": (riz["dr3_matched"] & (riz["dr3_ruwe"] > 1.4), "dr3_phase"),
        "dr4_fmp_gt_2": (riz["dr4_matched"] & (riz["dr4_fmp"] > 2), "dr4_phase"),
        "dr3_fmp_gt_2": (riz["dr3_matched"] & (riz["dr3_fmp"] > 2), "dr3_phase"),
        "dr4_amp_gt_0p20": (riz["dr4_matched"] & (riz["dr4_amp"] > 0.20), "dr4_phase"),
        "dr3_amp_gt_0p10": (riz["dr3_matched"] & (riz["dr3_amp"] > 0.10), "dr3_phase"),
        "dr4_sep2_lt_1p0": (riz["dr4_matched"] & (riz["dr4_sep2"] < 1.0), "dr4_phase"),
        "dr4_ruwe_gt_1p4_bright": (riz["dr4_matched"] & (riz["dr4_ruwe"] > 1.4) & (riz["R_MAG"] > 0) & (riz["R_MAG"] < 16.5), "dr4_phase"),
        "dr4_ruwe_gt_1p4_faint": (riz["dr4_matched"] & (riz["dr4_ruwe"] > 1.4) & (riz["R_MAG"] >= 16.5), "dr4_phase"),
        "dr4_fmp_gt_2_faint": (riz["dr4_matched"] & (riz["dr4_fmp"] > 2) & (riz["R_MAG"] >= 16.5), "dr4_phase"),
    }
    ipd_res = {}
    for name, (mask, phcol) in ipd_tests.items():
        m = mask.values
        ipd_res[name] = {
            "q2_unw": ipd_alignment(riz["q2_1"].values[m], riz["q2_2"].values[m], riz[phcol].values[m], w_unw[m], p_all[m], rng),
            "q2_desw": ipd_alignment(riz["q2_1"].values[m], riz["q2_2"].values[m], riz[phcol].values[m], w_des[m], p_all[m], rng),
            "q4_unw": ipd_alignment(riz["q4_1"].values[m], riz["q4_2"].values[m], riz[phcol].values[m], w_unw[m], p_all[m], rng),
        }
    results["ipd_alignment"] = ipd_res

    # 3. Cross-exposure repeating star-attached variance & single-epoch breakdown by binary class
    log("Computing cross-exposure repeating star-attached variance...")
    pairs = compute_repeating_pairs(riz)
    log(f"Built {len(pairs):,} cross-exposure same-star pairs ({int(pairs['same_band'].sum()):,} same-band)")

    classes = {
        "all_riz": np.ones(len(riz), dtype=bool),
        "bright_mr_lt_16p5": (riz["R_MAG"] > 0) & (riz["R_MAG"] < 16.5),
        "faint_mr_ge_16p5": (riz["R_MAG"] >= 16.5),
        "dr4_clean_single": clean_dr4,
        "dr4_ruwe_1p2_1p4": riz["dr4_matched"] & (riz["dr4_ruwe"] >= 1.2) & (riz["dr4_ruwe"] < 1.4),
        "dr4_ruwe_1p4_2p0": riz["dr4_matched"] & (riz["dr4_ruwe"] >= 1.4) & (riz["dr4_ruwe"] < 2.0),
        "dr4_ruwe_gt_2p0": riz["dr4_matched"] & (riz["dr4_ruwe"] >= 2.0),
        "dr4_fmp_gt_2": riz["dr4_matched"] & (riz["dr4_fmp"] > 2),
        "dr4_sep2_lt_0p5": riz["dr4_matched"] & (riz["dr4_sep2"] < 0.5),
        "dr4_sep2_0p5_1p0": riz["dr4_matched"] & (riz["dr4_sep2"] >= 0.5) & (riz["dr4_sep2"] < 1.0),
        "dr4_sep2_1p0_1p5": riz["dr4_matched"] & (riz["dr4_sep2"] >= 1.0) & (riz["dr4_sep2"] < 1.5),
        "dr4_blended": riz["dr4_matched"] & np.isfinite(riz["dr4_blended"]) & (riz["dr4_blended"] > 0),
        "dr4_nss": riz["dr4_matched"] & np.isfinite(riz["dr4_nss"]) & (riz["dr4_nss"] > 0),
        "dr4_galcand": riz["dr4_matched"] & np.isfinite(riz["dr4_galcand"]) & (riz["dr4_galcand"] > 0),
        "dr4_unmatched_faint": ~riz["dr4_matched"],
    }
    class_stats = {}
    for cname, mask in classes.items():
        m = np.asarray(mask, dtype=bool)
        w = np.ones(m.sum())
        p = p_all[m]
        q2v, q2e = jk_mean_err(riz["q2_var"].values[m], w, p)
        q4v, q4e = jk_mean_err(riz["q4_var"].values[m], w, p)
        dt, dte = jk_mean_err(riz["dT_T"].values[m], w, p)
        dt4, dt4e = jk_mean_err(riz["dT4_T4"].values[m], w, p)
        out5 = float((riz["q2_abs"].values[m] > 0.05).mean()) if m.sum() > 0 else np.nan
        # Repeating pairs belonging to this class (using idx1)
        pm = m[pairs["idx1"].values]
        pw = np.ones(pm.sum())
        pp = pairs["patch"].values[pm]
        rq2, rq2e = jk_mean_err(pairs["q2_prod"].values[pm], pw, pp)
        rq4, rq4e = jk_mean_err(pairs["q4_prod"].values[pm], pw, pp)
        rdt, rdte = jk_mean_err(pairs["dT_prod"].values[pm], pw, pp)
        class_stats[cname] = {
            "n_obs": int(m.sum()), "frac": float(m.mean()),
            "var_q2": q2v, "var_q2_err": q2e,
            "var_q4": q4v, "var_q4_err": q4e,
            "mean_dT_T": dt, "mean_dT_T_err": dte,
            "mean_dT4_T4": dt4, "mean_dT4_T4_err": dt4e,
            "outlier_q2_gt_0p05": out5,
            "n_pairs": int(pm.sum()),
            "rep_q2": rq2, "rep_q2_err": rq2e,
            "rep_q4": rq4, "rep_q4_err": rq4e,
            "rep_dT": rdt, "rep_dT_err": rdte,
        }
    results["binary_classes"] = class_stats

    # 4. Matched-control veto evaluation (unweighted & DES band-S/N weighted)
    log("Evaluating star-level matched-control binary vetoes...")
    veto_res = {}
    for cname in ["cut_dr4_A", "cut_dr4_C_noamp", "cut_dr4_C", "cut_dr4_naiveA", "cut_dr3_A"]:
        v_drop = riz[cname].values
        c_drop = riz[f"ctrl_{cname}"].values
        keep_base = np.ones(len(riz), dtype=bool)
        keep_veto = ~v_drop
        keep_ctrl = ~c_drop

        # Balance check on dropped stars
        bal = {
            "n_dropped_veto": int(v_drop.sum()),
            "n_dropped_ctrl": int(c_drop.sum()),
            "drop_frac": float(v_drop.mean()),
            "veto_mean_mr": float(riz.loc[v_drop & (riz["R_MAG"] > 0), "R_MAG"].mean()),
            "ctrl_mean_mr": float(riz.loc[c_drop & (riz["R_MAG"] > 0), "R_MAG"].mean()),
            "veto_mean_gi": float(riz.loc[v_drop, "gi"].mean()),
            "ctrl_mean_gi": float(riz.loc[c_drop, "gi"].mean()),
            "veto_box_fracs": [float((riz.loc[v_drop, "BOX_ID"] == b).mean()) for b in range(3)],
            "ctrl_box_fracs": [float((riz.loc[c_drop, "BOX_ID"] == b).mean()) for b in range(3)],
        }

        # Evaluate single-epoch and repeating metrics for unweighted and DES-weighted
        entry = {"balance": bal}
        for wname, wvec in [("unw", w_unw), ("desw", w_des)]:
            e = {}
            for col in ["q2_var", "q4_var", "dT_T", "dT4_T4"]:
                x = riz[col].values
                b_m, b_e = jk_mean_err(x[keep_base], wvec[keep_base], p_all[keep_base])
                v_m, v_e = jk_mean_err(x[keep_veto], wvec[keep_veto], p_all[keep_veto])
                c_m, c_e = jk_mean_err(x[keep_ctrl], wvec[keep_ctrl], p_all[keep_ctrl])
                dv_m, dv_e = jk_diff_err(x[keep_veto], wvec[keep_veto], p_all[keep_veto],
                                         x[keep_base], wvec[keep_base], p_all[keep_base])
                net_m, net_e = jk_diff_err(x[keep_veto], wvec[keep_veto], p_all[keep_veto],
                                           x[keep_ctrl], wvec[keep_ctrl], p_all[keep_ctrl])
                e[col] = {
                    "base": b_m, "base_err": b_e, "veto": v_m, "veto_err": v_e,
                    "ctrl": c_m, "ctrl_err": c_e,
                    "raw_delta": dv_m, "raw_delta_err": dv_e,
                    "net_vs_ctrl": net_m, "net_vs_ctrl_err": net_e,
                    "net_snr": float(net_m / net_e) if net_e > 0 else np.nan,
                }
            # Repeating variance (keep pairs where BOTH observations survive)
            pw = np.ones(len(pairs)) if wname == "unw" else pairs["w_des"].values
            pp = pairs["patch"].values
            pk_v = keep_veto[pairs["idx1"].values] & keep_veto[pairs["idx2"].values]
            pk_c = keep_ctrl[pairs["idx1"].values] & keep_ctrl[pairs["idx2"].values]
            for col in ["q2_prod", "q4_prod", "dT_prod"]:
                x = pairs[col].values
                b_m, b_e = jk_mean_err(x, pw, pp)
                v_m, v_e = jk_mean_err(x[pk_v], pw[pk_v], pp[pk_v])
                c_m, c_e = jk_mean_err(x[pk_c], pw[pk_c], pp[pk_c])
                net_m, net_e = jk_diff_err(x[pk_v], pw[pk_v], pp[pk_v], x[pk_c], pw[pk_c], pp[pk_c])
                e[f"rep_{col}"] = {
                    "base": b_m, "base_err": b_e, "veto": v_m, "veto_err": v_e,
                    "ctrl": c_m, "ctrl_err": c_e,
                    "net_vs_ctrl": net_m, "net_vs_ctrl_err": net_e,
                    "net_snr": float(net_m / net_e) if net_e > 0 else np.nan,
                    "frac_removed_vs_ctrl": float(-net_m / b_m) if b_m != 0 else np.nan,
                }
            entry[wname] = e
        veto_res[cname] = entry
    results["matched_veto"] = veto_res

    # 5. Galactic latitude (box) dependence
    box_res = {}
    for bi in range(3):
        m = (riz["BOX_ID"] == bi).values
        pm = (pairs["BOX_ID"] == bi).values
        box_res[BOX_NAMES[bi]] = {
            "n_obs": int(m.sum()),
            "dr4_match": float(riz.loc[m, "dr4_matched"].mean()),
            "cut_dr4_A_frac": float(riz.loc[m, "cut_dr4_A"].mean()),
            "var_q2": float(riz.loc[m, "q2_var"].mean()),
            "var_q4": float(riz.loc[m, "q4_var"].mean()),
            "rep_q2": float(pairs.loc[pm, "q2_prod"].mean()),
            "rep_q2_after_dr4A": float(pairs.loc[pm & (~pairs["cut_dr4_A"]), "q2_prod"].mean()),
        }
    results["by_galactic_box"] = box_res

    out_json = os.path.join(OUT_DIR, "des_y6_binaries_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    log(f"Wrote {out_json} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
