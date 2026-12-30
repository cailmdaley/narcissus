#!/usr/bin/env python3
"""Direct test of DES Y6 galaxy-star tangential shear (gamma_t, gamma_x) around faint (m_r >= 16.5)
reserve stars before/after Gaia DR4 binary veto vs 1-to-1 matched controls, plus binaries-only vs
matched-singles-only.

Streams 1 DES Y6 metadetect source bin per invocation (--bin 0..3) to keep peak RAM < 1.5 GB,
then --combine merges the 4 bins with exact 30-patch sky jackknife errors.
Run in lens-lite conda env (which has treecorr).
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import treecorr

STAR_PATH = os.path.expanduser("~/data/public/des/y6-psf-sample/des_y6_riz_gaia_matched.parquet")
SRC_DIR = os.path.expanduser("~/nibi_mirror/project/6001537/cmurray/epona_holiday_kit_dec2026/04_desy6_and_hydrosims")
RES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OUT_PATH = os.path.join(RES_DIR, "des_y6_starshear_results.json")

BOXES = [
    (308.0, 320.0, -56.0, -48.0),
    (30.0, 40.0, -6.0, 0.0),
    (10.0, 22.0, -32.0, -24.0),
]
NPATCH = 30
NBINS = 10
CFG = dict(nbins=NBINS, min_sep=1.0, max_sep=60.0, sep_units="arcmin",
           bin_slop=0.05, var_method="jackknife", num_threads=1)
ARM_NAMES = [
    "bright_all",
    "faint_all",
    "faint_dr4_cutA",
    "faint_ctrl_cutA",
    "faint_binaries_cutA",
    "faint_singles_ctrlA",
]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def in_boxes_mask(ra, dec, pad=0.0):
    m = np.zeros(len(ra), dtype=bool)
    for r0, r1, d0, d1 in BOXES:
        m |= (ra >= r0 - pad) & (ra <= r1 + pad) & (dec >= d0 - pad) & (dec <= d1 + pad)
    return m


def load_stars():
    df = pd.read_parquet(
        STAR_PATH,
        columns=["COADD_OBJECT_ID", "RA", "DEC", "R_MAG", "BOX_ID", "patch",
                 "cut_dr4_A", "cut_dr4_C", "ctrl_cut_dr4_A", "ctrl_cut_dr4_C"],
    )
    df = df.loc[(df["COADD_OBJECT_ID"] > 0) & (df["R_MAG"] > 0) & (df["R_MAG"] < 30)].copy()
    stars = df.groupby("COADD_OBJECT_ID", as_index=False).agg({
        "RA": "mean", "DEC": "mean", "R_MAG": "first", "BOX_ID": "first", "patch": "first",
        "cut_dr4_A": "any", "cut_dr4_C": "any", "ctrl_cut_dr4_A": "any", "ctrl_cut_dr4_C": "any",
    })
    return stars


def extract_loo_sums(ng):
    """Extract per-patch leave-one-out sums (w, w*xi, w*xi_im, w*r) from ng.results.
    For patch k dropped, we exclude all pairs where i == k or j == k.
    """
    tot_w = np.zeros(NBINS, dtype=np.float64)
    tot_re = np.zeros(NBINS, dtype=np.float64)
    tot_im = np.zeros(NBINS, dtype=np.float64)
    tot_r = np.zeros(NBINS, dtype=np.float64)

    drop_w = np.zeros((NPATCH, NBINS), dtype=np.float64)
    drop_re = np.zeros((NPATCH, NBINS), dtype=np.float64)
    drop_im = np.zeros((NPATCH, NBINS), dtype=np.float64)

    for (p1, p2), res in ng.results.items():
        w = np.asarray(res.weight, dtype=np.float64)
        # In TreeCorr, ng.results[(p1, p2)].xi / xi_im / meanr are ALREADY unnormalized weighted sums!
        re = np.asarray(res.xi, dtype=np.float64)
        im = np.asarray(res.xi_im, dtype=np.float64)
        wr = np.asarray(res.meanr, dtype=np.float64)
        tot_w += w
        tot_re += re
        tot_im += im
        tot_r += wr
        drop_w[p1] += w
        drop_re[p1] += re
        drop_im[p1] += im
        if p2 != p1:
            drop_w[p2] += w
            drop_re[p2] += re
            drop_im[p2] += im

    assert np.allclose(tot_re / np.maximum(tot_w, 1e-30), ng.xi, rtol=1e-6, atol=1e-12), (
        f"LOO sum mismatch: {(tot_re/tot_w)[:3]} vs {ng.xi[:3]}"
    )

    loo_w = tot_w[None, :] - drop_w
    loo_re = tot_re[None, :] - drop_re
    loo_im = tot_im[None, :] - drop_im
    return tot_w, tot_re, tot_im, tot_r, loo_w, loo_re, loo_im


def run_single_bin(b):
    t0 = time.time()
    stars = load_stars()
    with open(os.path.join(SRC_DIR, "des_y6_response.json")) as f:
        resp = json.load(f)["bins"]

    filters = [
        [("ra", ">=", r0 - 1.5), ("ra", "<=", r1 + 1.5), ("dec", ">=", d0 - 1.5), ("dec", "<=", d1 + 1.5)]
        for r0, r1, d0, d1 in BOXES
    ]
    path = os.path.join(SRC_DIR, f"des_y6_mdet_bin{b}_slim.parquet")
    df = pq.read_table(path, columns=["ra", "dec", "gauss_g_1", "gauss_g_2", "w"],
                       filters=filters, use_threads=False).to_pandas()
    R = float(resp[str(b)]["R"])
    wb = df["w"].values.astype(np.float64)
    e1 = df["gauss_g_1"].values.astype(np.float64)
    e2 = df["gauss_g_2"].values.astype(np.float64)
    g1 = (e1 - np.average(e1, weights=wb)) / R
    g2 = (e2 - np.average(e2, weights=wb)) / R
    ra_g = df["ra"].values.astype(np.float64)
    dec_g = df["dec"].values.astype(np.float64)
    n_gal = len(df)
    del df, e1, e2
    log(f"bin {b}: loaded {n_gal:,} galaxies (R={R:.4f})")

    star_cat_all = treecorr.Catalog(
        ra=stars["RA"].values, dec=stars["DEC"].values,
        ra_units="deg", dec_units="deg", patch=stars["patch"].values,
    )
    gal_cat = treecorr.Catalog(
        ra=ra_g, dec=dec_g, g1=g1, g2=g2, w=wb,
        ra_units="deg", dec_units="deg", patch_centers=star_cat_all.patch_centers,
    )
    del ra_g, dec_g, g1, g2, wb

    faint = stars["R_MAG"].values >= 16.5
    bright = stars["R_MAG"].values < 16.5
    masks = {
        "bright_all": bright,
        "faint_all": faint,
        "faint_dr4_cutA": faint & (~stars["cut_dr4_A"].values),
        "faint_ctrl_cutA": faint & (~stars["ctrl_cut_dr4_A"].values),
        "faint_binaries_cutA": faint & stars["cut_dr4_A"].values,
        "faint_singles_ctrlA": faint & stars["ctrl_cut_dr4_A"].values,
    }

    save_dict = {"n_gal": np.array(n_gal, dtype=np.int64)}
    for name in ARM_NAMES:
        m = masks[name]
        sc = treecorr.Catalog(
            ra=stars["RA"].values[m], dec=stars["DEC"].values[m],
            ra_units="deg", dec_units="deg", patch=stars["patch"].values[m],
        )
        ng = treecorr.NGCorrelation(**CFG)
        ng.process(sc, gal_cat, low_mem=True)
        tw, tre, tim, tr, lw, lre, lim = extract_loo_sums(ng)
        save_dict[f"{name}_n"] = np.array(int(m.sum()), dtype=np.int64)
        save_dict[f"{name}_tw"] = tw
        save_dict[f"{name}_tre"] = tre
        save_dict[f"{name}_tim"] = tim
        save_dict[f"{name}_tr"] = tr
        save_dict[f"{name}_lw"] = lw
        save_dict[f"{name}_lre"] = lre
        save_dict[f"{name}_lim"] = lim

    # Randoms
    ran_df = pd.read_parquet(os.path.join(SRC_DIR, "randoms_des_act.parquet"), columns=["ra", "dec"])
    rm = in_boxes_mask(ran_df["ra"].values, ran_df["dec"].values, pad=0.0)
    rcat = treecorr.Catalog(
        ra=ran_df["ra"].values[rm], dec=ran_df["dec"].values[rm],
        ra_units="deg", dec_units="deg", patch_centers=star_cat_all.patch_centers,
    )
    rg = treecorr.NGCorrelation(**CFG)
    rg.process(rcat, gal_cat, low_mem=True)
    tw, tre, tim, tr, lw, lre, lim = extract_loo_sums(rg)
    save_dict["ran_tw"] = tw
    save_dict["ran_tre"] = tre
    save_dict["ran_tim"] = tim
    save_dict["ran_lw"] = lw
    save_dict["ran_lre"] = lre
    save_dict["ran_lim"] = lim

    out_npz = os.path.join(RES_DIR, f"starshear_bin{b}.npz")
    np.savez(out_npz, **save_dict)
    log(f"bin {b}: saved {out_npz} in {time.time() - t0:.1f}s")


def combine_bins():
    parts = [np.load(os.path.join(RES_DIR, f"starshear_bin{b}.npz")) for b in range(4)]
    n_gal = int(sum(int(p["n_gal"]) for p in parts))

    ran_tw = sum(p["ran_tw"] for p in parts)
    ran_tre = sum(p["ran_tre"] for p in parts)
    ran_tim = sum(p["ran_tim"] for p in parts)
    ran_lw = sum(p["ran_lw"] for p in parts)
    ran_lre = sum(p["ran_lre"] for p in parts)
    ran_lim = sum(p["ran_lim"] for p in parts)
    ran_gt = ran_tre / ran_tw
    ran_gx = ran_tim / ran_tw
    ran_loo_gt = ran_lre / ran_lw
    ran_loo_gx = ran_lim / ran_lw

    arms_data = {}
    out = {"use_random_subtraction": True, "n_galaxies": n_gal, "arms": {}, "contrasts": {}}
    for name in ARM_NAMES:
        tw = sum(p[f"{name}_tw"] for p in parts)
        tre = sum(p[f"{name}_tre"] for p in parts)
        tim = sum(p[f"{name}_tim"] for p in parts)
        tr = sum(p[f"{name}_tr"] for p in parts)
        lw = sum(p[f"{name}_lw"] for p in parts)
        lre = sum(p[f"{name}_lre"] for p in parts)
        lim = sum(p[f"{name}_lim"] for p in parts)

        # res.meanr in ng.results is in radians; convert to arcmin
        meanr = (tr / tw) * (180.0 / np.pi * 60.0)
        gt = tre / tw - ran_gt
        gx = tim / tw - ran_gx
        loo_gt = lre / lw - ran_loo_gt
        loo_gx = lim / lw - ran_loo_gx
        err_t = np.sqrt((NPATCH - 1) / NPATCH * np.sum((loo_gt - loo_gt.mean(axis=0)) ** 2, axis=0))
        err_x = np.sqrt((NPATCH - 1) / NPATCH * np.sum((loo_gx - loo_gx.mean(axis=0)) ** 2, axis=0))

        arms_data[name] = (meanr, tw, gt, gx, lw, loo_gt, loo_gx)
        out["arms"][name] = {
            "n_stars": int(parts[0][f"{name}_n"]),
            "meanr": meanr.tolist(),
            "gt": gt.tolist(),
            "gt_err": err_t.tolist(),
            "gx": gx.tolist(),
            "gx_err": err_x.tolist(),
        }
        sel310 = (meanr >= 3.0) & (meanr < 10.0)
        gt310 = float(np.sum(tw[sel310] * gt[sel310]) / np.sum(tw[sel310]))
        loo310 = np.sum(lw[:, sel310] * loo_gt[:, sel310], axis=1) / np.sum(lw[:, sel310], axis=1)
        e310 = float(np.sqrt((NPATCH - 1) / NPATCH * np.sum((loo310 - loo310.mean()) ** 2)))
        log(f"  {name:20s} (n={int(parts[0][f'{name}_n']):6d}): gt(3-10')={gt310*1e5:+.2f}±{e310*1e5:.2f}e-5 ({gt310/e310:+.1f}σ)")

    def band_contrast(na, nb, rmin, rmax):
        mr, wa, gta, _, lwa, lgta, _ = arms_data[na]
        _, wb, gtb, _, lwb, lgtb, _ = arms_data[nb]
        sel = (mr >= rmin) & (mr < rmax)
        va = float(np.sum(wa[sel] * gta[sel]) / np.sum(wa[sel]))
        vb = float(np.sum(wb[sel] * gtb[sel]) / np.sum(wb[sel]))
        la = np.sum(lwa[:, sel] * lgta[:, sel], axis=1) / np.sum(lwa[:, sel], axis=1)
        lb = np.sum(lwb[:, sel] * lgtb[:, sel], axis=1) / np.sum(lwb[:, sel], axis=1)
        ld = la - lb
        ea = float(np.sqrt((NPATCH - 1) / NPATCH * np.sum((la - la.mean()) ** 2)))
        eb = float(np.sqrt((NPATCH - 1) / NPATCH * np.sum((lb - lb.mean()) ** 2)))
        ed = float(np.sqrt((NPATCH - 1) / NPATCH * np.sum((ld - ld.mean()) ** 2)))
        d = va - vb
        return {
            "a": va, "a_err": ea, "b": vb, "b_err": eb,
            "diff": d, "diff_err": ed, "diff_snr": float(d / ed) if ed > 0 else np.nan,
        }

    out["contrasts"] = {
        "faint_cutA_vs_ctrlA_3_10": band_contrast("faint_dr4_cutA", "faint_ctrl_cutA", 3.0, 10.0),
        "faint_cutA_vs_ctrlA_1_60": band_contrast("faint_dr4_cutA", "faint_ctrl_cutA", 1.0, 60.0),
        "faint_cutA_vs_all_3_10": band_contrast("faint_dr4_cutA", "faint_all", 3.0, 10.0),
        "binaries_vs_matched_singles_3_10": band_contrast("faint_binaries_cutA", "faint_singles_ctrlA", 3.0, 10.0),
        "binaries_vs_matched_singles_1_60": band_contrast("faint_binaries_cutA", "faint_singles_ctrlA", 1.0, 60.0),
    }
    for k, v in out["contrasts"].items():
        log(f"  contrast {k}: diff={v['diff']*1e5:+.3f}±{v['diff_err']*1e5:.3f}e-5 ({v['diff_snr']:+.1f}σ)")

    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    log(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", type=int, default=None)
    ap.add_argument("--combine", action="store_true")
    args = ap.parse_args()
    if args.bin is not None:
        run_single_bin(args.bin)
    elif args.combine:
        combine_bins()
    else:
        ap.error("Specify --bin 0..3 or --combine")
