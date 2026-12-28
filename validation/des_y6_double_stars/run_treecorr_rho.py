#!/usr/bin/env python3
"""Compute DES Y6 Rowe statistics (rho_1..rho_5) and 4th-moment correlations (q4-q4, q2-q4)
before and after Gaia DR4 binary veto vs matched control, with 30-patch sky jackknife errors.

Run in lens-lite conda env (which has treecorr).
"""
import json
import os
import time

import numpy as np
import pandas as pd
import treecorr

DATA_PATH = os.path.expanduser("~/data/public/des/y6-psf-sample/des_y6_riz_gaia_matched.parquet")
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "des_y6_rho_results.json")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run_corr(ra, dec, g1a, g2a, g1b, g2b, w, patches, same=True):
    cfg = dict(nbins=12, min_sep=0.5, max_sep=100.0, sep_units="arcmin",
               bin_slop=0.05, var_method="jackknife", num_threads=2)
    ca = treecorr.Catalog(ra=ra, dec=dec, g1=g1a, g2=g2a, w=w,
                          ra_units="deg", dec_units="deg", patch=patches)
    gg = treecorr.GGCorrelation(**cfg)
    if same:
        gg.process(ca)
    else:
        cb = treecorr.Catalog(ra=ra, dec=dec, g1=g1b, g2=g2b, w=w,
                              ra_units="deg", dec_units="deg", patch=patches)
        gg.process(ca, cb)
    # Extract leave-one-patch-out jackknife vector for paired differences
    # TreeCorr stores results per patch pair; use estimate_cov('jackknife') and also compute
    # exact LOO xip via treecorr's built-in jackknife vectors:
    cov = gg.estimate_cov("jackknife")
    return gg, cov


def paired_jk_diff(gg_a, gg_b):
    """Compute paired jackknife difference (gg_a.xip - gg_b.xip) and its covariance."""
    cov = treecorr.estimate_multi_cov([gg_a, gg_b], "jackknife",
                                      func=lambda cs: cs[0].xip - cs[1].xip)
    diff = gg_a.xip - gg_b.xip
    err = np.sqrt(np.diag(cov))
    return diff, err, cov


def band_avg(gg_a, gg_b, rmin, rmax):
    """Pair-weighted average of xip over [rmin, rmax) arcmin, plus paired JK error."""
    sel = (gg_a.meanr >= rmin) & (gg_a.meanr < rmax)
    if not np.any(sel):
        return {}
    w_a = gg_a.weight[sel]
    w_b = gg_b.weight[sel]
    val_a = float(np.sum(w_a * gg_a.xip[sel]) / np.sum(w_a))
    val_b = float(np.sum(w_b * gg_b.xip[sel]) / np.sum(w_b))

    def f_a(cs):
        return np.array([np.sum(cs[0].weight[sel] * cs[0].xip[sel]) / np.sum(cs[0].weight[sel])])

    def f_diff(cs):
        a = np.sum(cs[0].weight[sel] * cs[0].xip[sel]) / np.sum(cs[0].weight[sel])
        b = np.sum(cs[1].weight[sel] * cs[1].xip[sel]) / np.sum(cs[1].weight[sel])
        return np.array([a - b])

    err_a = float(np.sqrt(treecorr.estimate_multi_cov([gg_a], "jackknife", func=f_a)[0, 0]))
    err_b = float(np.sqrt(treecorr.estimate_multi_cov([gg_b], "jackknife", func=f_a)[0, 0]))
    err_d = float(np.sqrt(treecorr.estimate_multi_cov([gg_a, gg_b], "jackknife", func=f_diff)[0, 0]))
    diff = val_a - val_b
    return {
        "a": val_a, "a_err": err_a,
        "b": val_b, "b_err": err_b,
        "diff": diff, "diff_err": err_d,
        "diff_snr": float(diff / err_d) if err_d > 0 else np.nan,
        "rel_change": float(diff / val_b) if val_b != 0 else np.nan,
    }


def main():
    t0 = time.time()
    log("Loading enriched DES Y6 r,i,z table...")
    df = pd.read_parquet(DATA_PATH)
    log(f"Loaded {len(df):,} rows")

    # Fields (matching gate3_psf.py):
    # p2 = G_model, q2 = G_data - G_model, w2 = G_data * dT/T_model
    # p4 = G4_model, q4 = G4_data - G4_model
    p2_1, p2_2 = df["G1_MODEL"].values.astype(np.float64), df["G2_MODEL"].values.astype(np.float64)
    q2_1, q2_2 = df["q2_1"].values, df["q2_2"].values
    w2_1 = df["G1_DATA"].values.astype(np.float64) * df["dT_T"].values
    w2_2 = df["G2_DATA"].values.astype(np.float64) * df["dT_T"].values
    q4_1, q4_2 = df["q4_1"].values, df["q4_2"].values
    p4_1, p4_2 = df["G41_MODEL"].values.astype(np.float64), df["G42_MODEL"].values.astype(np.float64)

    ra = df["RA"].values
    dec = df["DEC"].values
    patch = df["patch"].values

    stats = [
        ("rho1_q2q2", q2_1, q2_2, q2_1, q2_2, True),
        ("rho2_p2q2", p2_1, p2_2, q2_1, q2_2, False),
        ("rho3_w2w2", w2_1, w2_2, w2_1, w2_2, True),
        ("rho4_q2w2", q2_1, q2_2, w2_1, w2_2, False),
        ("rho5_p2w2", p2_1, p2_2, w2_1, w2_2, False),
        ("rho_q4q4",  q4_1, q4_2, q4_1, q4_2, True),
        ("rho_q2q4",  q2_1, q2_2, q4_1, q4_2, False),
        ("rho_p4q4",  p4_1, p4_2, q4_1, q4_2, False),
    ]

    arms = {
        "base": np.ones(len(df), dtype=bool),
        "dr4_cutA": ~df["cut_dr4_A"].values,
        "ctrl_dr4_cutA": ~df["ctrl_cut_dr4_A"].values,
        "dr4_cutC": ~df["cut_dr4_C"].values,
        "ctrl_dr4_cutC": ~df["ctrl_cut_dr4_C"].values,
    }

    out = {"unw": {}, "desw": {}}
    for wname, wvec in [("unw", np.ones(len(df))), ("desw", df["w_des"].values)]:
        log(f"=== Running treecorr ({wname}) ===")
        for sname, a1, a2, b1, b2, is_same in stats:
            ggs = {}
            for aname, m in arms.items():
                gg, _ = run_corr(ra[m], dec[m], a1[m], a2[m], b1[m], b2[m], wvec[m], patch[m], same=is_same)
                ggs[aname] = gg

            entry = {
                "meanr": ggs["base"].meanr.tolist(),
                "base_xip": ggs["base"].xip.tolist(),
                "base_err": np.sqrt(np.diag(ggs["base"].estimate_cov("jackknife"))).tolist(),
            }
            for cut, ctrl in [("dr4_cutA", "ctrl_dr4_cutA"), ("dr4_cutC", "ctrl_dr4_cutC")]:
                d_net, e_net, _ = paired_jk_diff(ggs[cut], ggs[ctrl])
                entry[f"{cut}_xip"] = ggs[cut].xip.tolist()
                entry[f"{ctrl}_xip"] = ggs[ctrl].xip.tolist()
                entry[f"{cut}_minus_ctrl"] = d_net.tolist()
                entry[f"{cut}_minus_ctrl_err"] = e_net.tolist()
                entry[f"{cut}_vs_ctrl_0p5_5"] = band_avg(ggs[cut], ggs[ctrl], 0.5, 5.0)
                entry[f"{cut}_vs_ctrl_10_100"] = band_avg(ggs[cut], ggs[ctrl], 10.0, 100.0)
                entry[f"{cut}_vs_base_0p5_5"] = band_avg(ggs[cut], ggs["base"], 0.5, 5.0)
                entry[f"{cut}_vs_base_10_100"] = band_avg(ggs[cut], ggs["base"], 10.0, 100.0)
            out[wname][sname] = entry
            log(f"  {wname} {sname}: base(0.5-5)={entry['dr4_cutA_vs_base_0p5_5']['b']:.3e}, "
                f"cutA-ctrl(0.5-5)={entry['dr4_cutA_vs_ctrl_0p5_5']['diff']:.3e} "
                f"({entry['dr4_cutA_vs_ctrl_0p5_5']['diff_snr']:.1f}σ), "
                f"cutA-ctrl(10-100)={entry['dr4_cutA_vs_ctrl_10_100']['diff']:.3e} "
                f"({entry['dr4_cutA_vs_ctrl_10_100']['diff_snr']:.1f}σ)")

    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    log(f"Wrote {OUT_PATH} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
