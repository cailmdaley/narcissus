"""Measure DES Y6 small-scale B-modes (ell = 1000-2048) on pre-registered sky splits.

For a single named split (High vs Low), this script:
  1. Loads the nside=1024 RING sky map and defines an exact equal-weight median split
     (or top-20% vs bottom-80% for star_density_top20) over valid DES Y6 footprint pixels.
  2. Recomputes the metadetection response R_b = (R11 + R22)/2 for EACH half and EACH
     tomographic bin directly from the stratified 6% sheared-arm pixel sums.
  3. Runs the exact catalogue-based pseudo-Cl estimator (CatalogAccumulator, lmax=2048,
     zero pixel-window bias) on High and Low, with:
       - 20-region sky jackknife (patch_num // 10, exact leave-one-out alm subtraction)
         giving sigma_JK(High), sigma_JK(Low), and paired sigma_JK(High - Low).
       - 10 random rotations of the exact same galaxies inside each half (noise B-mode
         bias check and shape-noise sigma_rot).
       - EE and EB cross-checks (verifying R_split calibration and parity null).

Usage:
  python 03_sky_splits.py --split <name>
  where <name> is one of:
    star_density, depth_maglim_i, nepoch_i, psf_fwhm_i, airmass_i,
    star_density_top20, control_ra_ew
"""
import argparse
import gc
import json
import os
import time

from astropy.io import fits
import healpy as hp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pymaster as nmt

from cat_pcl import CatalogAccumulator, make_linear_bins

DES_DIR = os.path.expanduser(
    "~/nibi_mirror/project/6001537/cmurray/epona_holiday_kit_dec2026/04_desy6_and_hydrosims"
)
SP_DIR = os.path.expanduser("~/data/public/des/y6-sp-maps")
RESP_JSON = os.path.join(DES_DIR, "des_y6_response.json")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT_DIR, exist_ok=True)

LMAX = 2048
NSIDE_SP = 1024
NPIX_SP = hp.nside2npix(NSIDE_SP)
N_JK = 20
N_ROT = 10
BATCH_ROWS = 3_000_000

VALID_SPLITS = (
    "star_density",
    "depth_maglim_i",
    "nepoch_i",
    "psf_fwhm_i",
    "airmass_i",
    "star_density_top20",
    "control_ra_ew",
)


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def make_wide_bin(lmax=LMAX):
    ells = np.arange(2, lmax + 1, dtype=int)
    bpws = (ells >= 1000).astype(int)
    return nmt.NmtBin(ells=ells, bpws=bpws, lmax=lmax)


def load_sp_fits(filename):
    path = os.path.join(SP_DIR, filename)
    m = np.full(NPIX_SP, np.nan, dtype=np.float64)
    with fits.open(path) as hdul:
        t = hdul[1].data
        pix = np.asarray(t["PIXEL"], dtype=np.int64)
        sig = np.asarray(t["SIGNAL"], dtype=np.float64)
        ok = np.isfinite(sig) & (sig > -1e20) & (np.abs(sig) < 1e20)
        m[pix[ok]] = sig[ok]
    return m


def load_split_map(split_name):
    """Return full nside=1024 RING map of the split variable and upper-tail quantile."""
    if split_name == "star_density":
        return load_sp_fits("GAIA_DR3_STELLAR_DENS_20_1024_RING.fits.gz"), 0.50
    if split_name == "star_density_top20":
        return load_sp_fits("GAIA_DR3_STELLAR_DENS_20_1024_RING.fits.gz"), 0.80
    if split_name == "depth_maglim_i":
        return load_sp_fits("y6_MAGLIM_decasu_WMEAN_i_1024_RING.fits.gz"), 0.50
    if split_name == "psf_fwhm_i":
        return load_sp_fits("y6_FWHM_decasu_WMEAN_i_1024_RING.fits.gz"), 0.50
    if split_name == "airmass_i":
        return load_sp_fits("y6_AIRMASS_decasu_WMEAN_i_1024_RING.fits.gz"), 0.50
    if split_name == "nepoch_i":
        z = np.load(os.path.join(SP_DIR, "y6_nepoch_i_1024_RING.npz"))
        m = np.full(NPIX_SP, np.nan, dtype=np.float64)
        m[z["pix"]] = z["nepoch_wmean"]
        return m, 0.50
    if split_name == "control_ra_ew":
        # Continuous RA shifted by +90 deg mod 360 so DES footprint (RA~300..90) is unbroken
        _, phi = hp.pix2ang(NSIDE_SP, np.arange(NPIX_SP))
        ra_deg = np.degrees(phi)
        ra_cont = (ra_deg + 90.0) % 360.0
        return ra_cont, 0.50
    raise ValueError(f"Unknown split: {split_name}")


def compute_threshold_and_masks(sp_map, q_hi):
    """Compute weighted quantile threshold over valid DES Y6 pixels using nepoch weight map."""
    z_nep = np.load(os.path.join(SP_DIR, "y6_nepoch_i_1024_RING.npz"))
    fp_pix = z_nep["pix"]
    fp_w = z_nep["w"]
    vals = sp_map[fp_pix]
    valid = np.isfinite(vals)
    fp_pix = fp_pix[valid]
    fp_w = fp_w[valid]
    vals = vals[valid]

    order = np.argsort(vals)
    cdf = np.cumsum(fp_w[order])
    cdf /= cdf[-1]
    thresh = float(np.interp(q_hi, cdf, vals[order]))

    # Pixel membership: 1 = high (>= thresh), 0 = low (< thresh), -1 = invalid/outside
    pix_cls = np.full(NPIX_SP, -1, dtype=np.int8)
    pix_cls[fp_pix] = (vals >= thresh).astype(np.int8)
    w_hi = float(fp_w[vals >= thresh].sum())
    w_lo = float(fp_w[vals < thresh].sum())
    mean_hi = float(np.average(vals[vals >= thresh], weights=fp_w[vals >= thresh]))
    mean_lo = float(np.average(vals[vals < thresh], weights=fp_w[vals < thresh]))
    info = {
        "threshold": thresh,
        "q_hi": q_hi,
        "w_frac_hi": w_hi / (w_hi + w_lo),
        "w_frac_lo": w_lo / (w_hi + w_lo),
        "mean_hi": mean_hi,
        "mean_lo": mean_lo,
        "n_pix_hi": int((pix_cls == 1).sum()),
        "n_pix_lo": int((pix_cls == 0).sum()),
    }
    return pix_cls, info


def compute_split_responses(pix_cls):
    """Recompute metadetection response R_b = (R11 + R22)/2 for High and Low per bin."""
    z = np.load(os.path.join(SP_DIR, "y6_sheared_arms_strat6pct_1024_RING.npz"))
    pix = z["pix"]
    cls = pix_cls[pix]
    ref = json.load(open(RESP_JSON))
    out = {"high": {}, "low": {}, "full_ref": {}}
    for b in range(4):
        out["full_ref"][str(b)] = float(ref["bins"][str(b)]["R"])
        for label, code in [("high", 1), ("low", 0)]:
            sel = cls == code
            arms = {}
            for arm in ("1p", "1m", "2p", "2m"):
                sw = float(z[f"b{b}_{arm}_w"][sel].sum())
                swe = float(z[f"b{b}_{arm}_we"][sel].sum())
                arms[arm] = swe / sw
            R11 = (arms["1p"] - arms["1m"]) / 0.02
            R22 = (arms["2p"] - arms["2m"]) / 0.02
            R = 0.5 * (R11 + R22)
            out[label][str(b)] = {"R11": float(R11), "R22": float(R22), "R": float(R)}
    return out


def run_half(pix_cls, code, R_bin, bn_lin, bn_wide, seed_base, tag="half"):
    """Run exact catalogue pseudo-Cl + 20 JK + N_ROT rotations on one half (code=1 or 0)."""
    nalm = hp.Alm.getsize(LMAX)
    acc_full = CatalogAccumulator(lmax=LMAX, nthreads=2)
    jk_alm_path = os.path.join(OUT_DIR, f"_tmp_{tag}_jk_alm.dat")
    jk_malm_path = os.path.join(OUT_DIR, f"_tmp_{tag}_jk_malm.dat")
    jk_alm = np.memmap(jk_alm_path, dtype=np.complex64, mode="w+", shape=(N_JK, 2, nalm))
    jk_malm = np.memmap(jk_malm_path, dtype=np.complex64, mode="w+", shape=(N_JK, nalm))
    jk_alm[:] = 0
    jk_malm[:] = 0
    jk_Nw = np.zeros(N_JK, dtype=np.float64)
    jk_Nf = np.zeros(N_JK, dtype=np.float64)

    # Pre-pass: streaming weighted mean (e1, e2) inside this split
    mean_e = {}
    for b in range(4):
        pq_path = os.path.join(DES_DIR, f"des_y6_mdet_bin{b}_slim.parquet")
        pf = pq.ParquetFile(pq_path)
        sw = 0.0
        se1 = 0.0
        se2 = 0.0
        for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=["ra", "dec", "w", "gauss_g_1", "gauss_g_2"]):
            ra = batch.column(0).to_numpy(zero_copy_only=False).astype(np.float64)
            dec = batch.column(1).to_numpy(zero_copy_only=False).astype(np.float64)
            pix = hp.ang2pix(NSIDE_SP, ra, dec, lonlat=True)
            sel = pix_cls[pix] == code
            if not np.any(sel):
                continue
            w = batch.column(2).to_numpy(zero_copy_only=False)[sel].astype(np.float64)
            e1 = batch.column(3).to_numpy(zero_copy_only=False)[sel].astype(np.float64)
            e2 = batch.column(4).to_numpy(zero_copy_only=False)[sel].astype(np.float64)
            sw += float(w.sum())
            se1 += float(np.sum(w * e1))
            se2 += float(np.sum(w * e2))
        mean_e[b] = (se1 / sw, se2 / sw)
        pa.default_memory_pool().release_unused()
    gc.collect()

    # Pass 1: streaming data + 20 JK regions
    for b in range(4):
        tb = time.time()
        R_b = R_bin[str(b)]["R"]
        m1, m2 = mean_e[b]
        pq_path = os.path.join(DES_DIR, f"des_y6_mdet_bin{b}_slim.parquet")
        pf = pq.ParquetFile(pq_path)
        cols = ["ra", "dec", "w", "gauss_g_1", "gauss_g_2", "patch_num"]
        n_b = 0
        for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=cols):
            ra_all = batch.column(0).to_numpy(zero_copy_only=False)
            dec_all = batch.column(1).to_numpy(zero_copy_only=False)
            pix = hp.ang2pix(NSIDE_SP, ra_all.astype(np.float64), dec_all.astype(np.float64), lonlat=True)
            sel = pix_cls[pix] == code
            if not np.any(sel):
                continue
            ra = ra_all[sel]
            dec = dec_all[sel]
            w = batch.column(2).to_numpy(zero_copy_only=False)[sel]
            g1 = ((batch.column(3).to_numpy(zero_copy_only=False)[sel] - m1) / R_b).astype(np.float32)
            g2 = ((batch.column(4).to_numpy(zero_copy_only=False)[sel] - m2) / R_b).astype(np.float32)
            jk = (batch.column(5).to_numpy(zero_copy_only=False)[sel] // 10).astype(np.int16)
            n_b += ra.size
            for k in range(N_JK):
                sk = jk == k
                if not np.any(sk):
                    continue
                acc_k = CatalogAccumulator(lmax=LMAX, nthreads=2)
                acc_k.add_chunk(ra[sk], dec[sk], w[sk], g1[sk], g2[sk], sub_chunk=BATCH_ROWS)
                acc_full.add_accumulator(acc_k, sign=1.0)
                jk_alm[k] += acc_k.alm.astype(np.complex64)
                jk_malm[k] += acc_k.alm_mask.astype(np.complex64)
                jk_Nw[k] += acc_k.Nw
                jk_Nf[k] += acc_k.Nf
                del acc_k
            del ra_all, dec_all, pix, sel, ra, dec, w, g1, g2, jk
        pa.default_memory_pool().release_unused()
        gc.collect()
        log(f"  code={code} bin {b}: n={n_b}, R={R_b:.5f}, pass1={time.time() - tb:.1f}s")

    wsp_lin = acc_full.build_workspace(bn_lin)
    wsp_wide = acc_full.build_workspace(bn_wide)
    cl_lin = acc_full.decouple(wsp_lin)
    cl_wide = acc_full.decouple(wsp_wide)

    ell_lin = bn_lin.get_effective_ells()
    ell_wide = bn_wide.get_effective_ells()
    jk_bb_lin = np.zeros((N_JK, ell_lin.size))
    jk_ee_lin = np.zeros((N_JK, ell_lin.size))
    jk_bb_wide = np.zeros((N_JK, ell_wide.size))
    jk_ee_wide = np.zeros((N_JK, ell_wide.size))
    for k in range(N_JK):
        acc_loo = CatalogAccumulator(lmax=LMAX, nthreads=2)
        acc_loo.alm = acc_full.alm - jk_alm[k].astype(np.complex128)
        acc_loo.alm_mask = acc_full.alm_mask - jk_malm[k].astype(np.complex128)
        acc_loo.Nw = acc_full.Nw - jk_Nw[k]
        acc_loo.Nf = acc_full.Nf - jk_Nf[k]
        pcl_k = acc_loo.coupled_cl()
        w_k = acc_loo.build_workspace(bn_lin)
        c_kl = w_k.decouple_cell(pcl_k)
        w_k.update_bins(bn_wide)
        c_kw = w_k.decouple_cell(pcl_k)
        jk_ee_lin[k] = c_kl[0]
        jk_bb_lin[k] = c_kl[3]
        jk_ee_wide[k] = c_kw[0]
        jk_bb_wide[k] = c_kw[3]
        del w_k, acc_loo, pcl_k
        gc.collect()
    del jk_alm, jk_malm, jk_Nw, jk_Nf
    for p in (jk_alm_path, jk_malm_path):
        if os.path.exists(p):
            os.remove(p)
    gc.collect()

    # Pass 2: streaming N_ROT random rotations of the exact same galaxies
    rot_alm_path = os.path.join(OUT_DIR, f"_tmp_{tag}_rot_alm.dat")
    rot_alm = np.memmap(rot_alm_path, dtype=np.complex64, mode="w+", shape=(N_ROT, 2, nalm))
    rot_alm[:] = 0
    rot_Nf = np.zeros(N_ROT, dtype=np.float64)
    for b in range(4):
        tr = time.time()
        R_b = R_bin[str(b)]["R"]
        m1, m2 = mean_e[b]
        pq_path = os.path.join(DES_DIR, f"des_y6_mdet_bin{b}_slim.parquet")
        pf = pq.ParquetFile(pq_path)
        cols = ["ra", "dec", "w", "gauss_g_1", "gauss_g_2"]
        for bi, batch in enumerate(pf.iter_batches(batch_size=BATCH_ROWS, columns=cols)):
            ra_all = batch.column(0).to_numpy(zero_copy_only=False)
            dec_all = batch.column(1).to_numpy(zero_copy_only=False)
            pix = hp.ang2pix(NSIDE_SP, ra_all.astype(np.float64), dec_all.astype(np.float64), lonlat=True)
            sel = pix_cls[pix] == code
            if not np.any(sel):
                continue
            ra = ra_all[sel]
            dec = dec_all[sel]
            w = batch.column(2).to_numpy(zero_copy_only=False)[sel]
            g1 = ((batch.column(3).to_numpy(zero_copy_only=False)[sel] - m1) / R_b).astype(np.float32)
            g2 = ((batch.column(4).to_numpy(zero_copy_only=False)[sel] - m2) / R_b).astype(np.float32)
            for r in range(N_ROT):
                rng = np.random.default_rng(seed_base + r * 1000 + b * 100 + bi)
                phi = rng.uniform(0.0, 2.0 * np.pi, g1.size).astype(np.float32)
                cphi = np.cos(phi)
                sphi = np.sin(phi)
                del phi
                r1 = g1 * cphi - g2 * sphi
                r2 = g1 * sphi + g2 * cphi
                del cphi, sphi
                acc_r = CatalogAccumulator(lmax=LMAX, nthreads=2)
                acc_r.add_chunk(ra, dec, w, r1, r2, sub_chunk=BATCH_ROWS, compute_mask=False)
                rot_alm[r] += acc_r.alm.astype(np.complex64)
                rot_Nf[r] += acc_r.Nf
                del acc_r, r1, r2
            del ra_all, dec_all, pix, sel, ra, dec, w, g1, g2
        pa.default_memory_pool().release_unused()
        gc.collect()
        log(f"  code={code} bin {b}: {N_ROT} rotations done in {time.time() - tr:.1f}s")

    rot_bb_lin = np.zeros((N_ROT, ell_lin.size))
    rot_bb_wide = np.zeros((N_ROT, ell_wide.size))
    for r in range(N_ROT):
        a0 = rot_alm[r, 0].astype(np.complex128)
        a1 = rot_alm[r, 1].astype(np.complex128)
        pcl = np.array([
            hp.alm2cl(a0, lmax=LMAX) - rot_Nf[r],
            hp.alm2cl(a0, a1, lmax=LMAX),
            hp.alm2cl(a0, a1, lmax=LMAX),
            hp.alm2cl(a1, lmax=LMAX) - rot_Nf[r],
        ])
        rot_bb_lin[r] = wsp_lin.decouple_cell(pcl)[3]
        rot_bb_wide[r] = wsp_wide.decouple_cell(pcl)[3]
    del rot_alm, rot_Nf, wsp_lin, wsp_wide
    if os.path.exists(rot_alm_path):
        os.remove(rot_alm_path)
    gc.collect()

    return {
        "n_gal": int(acc_full.n_gal),
        "w_sum": float(acc_full.w_sum),
        "cl_lin": cl_lin,
        "cl_wide": cl_wide,
        "jk_bb_lin": jk_bb_lin,
        "jk_ee_lin": jk_ee_lin,
        "jk_bb_wide": jk_bb_wide,
        "jk_ee_wide": jk_ee_wide,
        "rot_bb_lin": rot_bb_lin,
        "rot_bb_wide": rot_bb_wide,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=VALID_SPLITS)
    args = ap.parse_args()
    split = args.split
    t0 = time.time()

    log(f"=== Sky split: {split} ===")
    sp_map, q_hi = load_split_map(split)
    pix_cls, split_info = compute_threshold_and_masks(sp_map, q_hi)
    resp_info = compute_split_responses(pix_cls)
    log("Split info:", json.dumps(split_info))
    for b in range(4):
        rh = resp_info["high"][str(b)]["R"]
        rl = resp_info["low"][str(b)]["R"]
        rf = resp_info["full_ref"][str(b)]
        log(f"  bin {b} R: high={rh:.5f} low={rl:.5f} ratio={rh / rl:.4f} (full_ref={rf:.5f})")

    bn_lin = make_linear_bins(lmax=LMAX, ell_min=2, dell=100)
    bn_wide = make_wide_bin(lmax=LMAX)
    ell_lin = bn_lin.get_effective_ells()
    ell_wide = bn_wide.get_effective_ells()

    seed_split = 200000 + VALID_SPLITS.index(split) * 10000
    res_hi = run_half(pix_cls, 1, resp_info["high"], bn_lin, bn_wide, seed_split + 1000, tag=f"{split}_hi")
    res_lo = run_half(pix_cls, 0, resp_info["low"], bn_lin, bn_wide, seed_split + 5000, tag=f"{split}_lo")

    jk_scale = (N_JK - 1.0) / N_JK
    bb_hi = float(res_hi["cl_wide"][3, 1])
    bb_lo = float(res_lo["cl_wide"][3, 1])
    diff_bb = bb_hi - bb_lo
    ee_hi = float(res_hi["cl_wide"][0, 1])
    ee_lo = float(res_lo["cl_wide"][0, 1])
    eb_hi = float(res_hi["cl_wide"][1, 1])
    eb_lo = float(res_lo["cl_wide"][1, 1])

    sig_jk_hi = float(np.sqrt(jk_scale * np.sum((res_hi["jk_bb_wide"][:, 1] - res_hi["jk_bb_wide"][:, 1].mean()) ** 2)))
    sig_jk_lo = float(np.sqrt(jk_scale * np.sum((res_lo["jk_bb_wide"][:, 1] - res_lo["jk_bb_wide"][:, 1].mean()) ** 2)))
    jk_diff = res_hi["jk_bb_wide"][:, 1] - res_lo["jk_bb_wide"][:, 1]
    sig_jk_diff = float(np.sqrt(jk_scale * np.sum((jk_diff - jk_diff.mean()) ** 2)))

    sig_rot_hi = float(np.std(res_hi["rot_bb_wide"][:, 1], ddof=1))
    sig_rot_lo = float(np.std(res_lo["rot_bb_wide"][:, 1], ddof=1))
    sig_rot_diff = float(np.hypot(sig_rot_hi, sig_rot_lo))
    rot_mean_hi = float(res_hi["rot_bb_wide"][:, 1].mean())
    rot_mean_lo = float(res_lo["rot_bb_wide"][:, 1].mean())

    # Paired JK error on EE ratio (sanity check)
    jk_ee_rat = res_hi["jk_ee_wide"][:, 1] / res_lo["jk_ee_wide"][:, 1]
    sig_ee_rat = float(np.sqrt(jk_scale * np.sum((jk_ee_rat - jk_ee_rat.mean()) ** 2)))

    # Primary pre-registered statistic: mode-weighted (2l+1) mean of 10 linear bands in [1002, 2002)
    m_hi = ell_lin >= 1000.0
    w_mode = 2.0 * ell_lin[m_hi] + 1.0
    w_mode /= w_mode.sum()

    def mode_avg(arr):
        return arr[..., m_hi] @ w_mode

    bb_lin_hi = float(mode_avg(res_hi["cl_lin"][3]))
    bb_lin_lo = float(mode_avg(res_lo["cl_lin"][3]))
    diff_lin_bb = bb_lin_hi - bb_lin_lo
    ee_lin_hi = float(mode_avg(res_hi["cl_lin"][0]))
    ee_lin_lo = float(mode_avg(res_lo["cl_lin"][0]))
    eb_lin_hi = float(mode_avg(res_hi["cl_lin"][1]))
    eb_lin_lo = float(mode_avg(res_lo["cl_lin"][1]))

    jk_lin_hi = mode_avg(res_hi["jk_bb_lin"])
    jk_lin_lo = mode_avg(res_lo["jk_bb_lin"])
    jk_lin_diff = jk_lin_hi - jk_lin_lo
    sig_jk_lin_hi = float(np.sqrt(jk_scale * np.sum((jk_lin_hi - jk_lin_hi.mean()) ** 2)))
    sig_jk_lin_lo = float(np.sqrt(jk_scale * np.sum((jk_lin_lo - jk_lin_lo.mean()) ** 2)))
    sig_jk_lin_diff = float(np.sqrt(jk_scale * np.sum((jk_lin_diff - jk_lin_diff.mean()) ** 2)))

    rot_lin_hi = mode_avg(res_hi["rot_bb_lin"])
    rot_lin_lo = mode_avg(res_lo["rot_bb_lin"])
    sig_rot_lin_hi = float(np.std(rot_lin_hi, ddof=1))
    sig_rot_lin_lo = float(np.std(rot_lin_lo, ddof=1))
    sig_rot_lin_diff = float(np.hypot(sig_rot_lin_hi, sig_rot_lin_lo))

    jk_ee_lin_rat = mode_avg(res_hi["jk_ee_lin"]) / mode_avg(res_lo["jk_ee_lin"])
    sig_ee_lin_rat = float(np.sqrt(jk_scale * np.sum((jk_ee_lin_rat - jk_ee_lin_rat.mean()) ** 2)))

    summary = {
        "split": split,
        "split_info": split_info,
        "responses": resp_info,
        "n_gal_hi": res_hi["n_gal"],
        "n_gal_lo": res_lo["n_gal"],
        "lin_1002_2002": {
            "bb_hi": bb_lin_hi,
            "bb_lo": bb_lin_lo,
            "diff_bb": diff_lin_bb,
            "sig_jk_hi": sig_jk_lin_hi,
            "sig_jk_lo": sig_jk_lin_lo,
            "sig_jk_diff": sig_jk_lin_diff,
            "sig_rot_hi": sig_rot_lin_hi,
            "sig_rot_lo": sig_rot_lin_lo,
            "sig_rot_diff": sig_rot_lin_diff,
            "rot_mean_hi": float(rot_lin_hi.mean()),
            "rot_mean_lo": float(rot_lin_lo.mean()),
            "z_diff_jk": float(diff_lin_bb / sig_jk_lin_diff),
            "z_diff_rot": float(diff_lin_bb / sig_rot_lin_diff),
            "z_hi_jk": float(bb_lin_hi / sig_jk_lin_hi),
            "z_lo_jk": float(bb_lin_lo / sig_jk_lin_lo),
            "ee_hi": ee_lin_hi,
            "ee_lo": ee_lin_lo,
            "ee_ratio": float(ee_lin_hi / ee_lin_lo),
            "ee_ratio_err_jk": sig_ee_lin_rat,
            "eb_hi": eb_lin_hi,
            "eb_lo": eb_lin_lo,
        },
        "wide_1000_2048": {
            "bb_hi": bb_hi,
            "bb_lo": bb_lo,
            "diff_bb": diff_bb,
            "sig_jk_hi": sig_jk_hi,
            "sig_jk_lo": sig_jk_lo,
            "sig_jk_diff": sig_jk_diff,
            "sig_rot_hi": sig_rot_hi,
            "sig_rot_lo": sig_rot_lo,
            "sig_rot_diff": sig_rot_diff,
            "rot_mean_hi": rot_mean_hi,
            "rot_mean_lo": rot_mean_lo,
            "z_diff_jk": float(diff_bb / sig_jk_diff),
            "z_diff_rot": float(diff_bb / sig_rot_diff),
            "z_hi_jk": float(bb_hi / sig_jk_hi),
            "z_lo_jk": float(bb_lo / sig_jk_lo),
            "ee_hi": ee_hi,
            "ee_lo": ee_lo,
            "ee_ratio": float(ee_hi / ee_lo),
            "ee_ratio_err_jk": sig_ee_rat,
            "eb_hi": eb_hi,
            "eb_lo": eb_lo,
        },
        "elapsed_s": float(time.time() - t0),
    }

    np.savez(
        os.path.join(OUT_DIR, f"split_{split}.npz"),
        ell_lin=ell_lin,
        ell_wide=ell_wide,
        cl_lin_hi=res_hi["cl_lin"],
        cl_lin_lo=res_lo["cl_lin"],
        cl_wide_hi=res_hi["cl_wide"],
        cl_wide_lo=res_lo["cl_wide"],
        jk_bb_lin_hi=res_hi["jk_bb_lin"],
        jk_bb_lin_lo=res_lo["jk_bb_lin"],
        jk_bb_wide_hi=res_hi["jk_bb_wide"],
        jk_bb_wide_lo=res_lo["jk_bb_wide"],
        jk_ee_wide_hi=res_hi["jk_ee_wide"],
        jk_ee_wide_lo=res_lo["jk_ee_wide"],
        rot_bb_lin_hi=res_hi["rot_bb_lin"],
        rot_bb_lin_lo=res_lo["rot_bb_lin"],
        rot_bb_wide_hi=res_hi["rot_bb_wide"],
        rot_bb_wide_lo=res_lo["rot_bb_wide"],
    )
    with open(os.path.join(OUT_DIR, f"split_{split}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log(
        f"DONE {split} [lin 1002-2002]: hi={bb_lin_hi * 1e11:+.3f}+/-{sig_jk_lin_hi * 1e11:.3f}, "
        f"lo={bb_lin_lo * 1e11:+.3f}+/-{sig_jk_lin_lo * 1e11:.3f}, "
        f"diff={diff_lin_bb * 1e11:+.3f}+/-{sig_jk_lin_diff * 1e11:.3f} (JK z={diff_lin_bb / sig_jk_lin_diff:+.2f}), "
        f"+/-{sig_rot_lin_diff * 1e11:.3f} (rot z={diff_lin_bb / sig_rot_lin_diff:+.2f}); "
        f"EE_hi/EE_lo={ee_lin_hi / ee_lin_lo:.4f}+/-{sig_ee_lin_rat:.4f}"
    )


if __name__ == "__main__":
    main()
