#!/usr/bin/env python3
"""Generate publication-quality 3-panel figure for joint r+z PSF leakage."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parent))
from analyze_joint_rz_leakage import compute_alpha_stats, make_population_df

OUT_DIR = Path("validation/results/joint_rz_psf_leakage")
STYLE = Path("docs/assets/narcissus.mplstyle")


def main():
    if STYLE.exists():
        plt.style.use(str(STYLE))

    census = json.loads((OUT_DIR / "census.json").read_text())
    df_b = pd.read_parquet(OUT_DIR / "noiseless_blends.parquet")
    df_i = pd.read_parquet(OUT_DIR / "noiseless_iso.parquet")
    df_m = pd.read_parquet(OUT_DIR / "noiseless_mdet.parquet")
    df_n = pd.read_parquet(OUT_DIR / "noisy_lt2.parquet")

    # Compute T/T_PSF <= 9 (fiducial UNIONS cut) and < 20 summaries
    main_arms = ["r_only_rdet", "rz_rdet_er", "rz_rdet_ez", "rz_rzdet_er", "rz_rzdet_ez"]
    pop9 = {}
    lt2_9 = {}
    for arm in main_arms:
        comb, w = make_population_df(df_b, df_i, census, arm)
        pop9[arm] = compute_alpha_stats(comb, tr_hi=9.0, weights=w)
        lt2_9[arm] = compute_alpha_stats(df_b[(df_b["arm"] == arm) & (df_b["n_nbr_2"] > 0)], tr_hi=9.0)

    mdet9 = {}
    for arm in ["rz_mdet_er", "rz_mdet_ez", "rz_mdet_rz_er", "rz_mdet_rz_ez"]:
        mdet9[arm] = compute_alpha_stats(df_m[df_m["arm"] == arm], tr_hi=9.0)

    noisy20 = {}
    for arm in ["r_only_rdet", "rz_rdet_er", "rz_rdet_ez", "rz_rzdet_er", "rz_rzdet_ez", "rz_mdet_er", "rz_mdet_ez"]:
        noisy20[arm] = compute_alpha_stats(df_n[df_n["arm"] == arm], tr_hi=20.0)

    # Colour split on <2" blends (tr_hi=9)
    col9 = {}
    for cname, cond in [("blue", lambda d: d["rz"] < 0.8), ("red", lambda d: d["rz"] >= 0.8)]:
        col9[cname] = {}
        for arm in main_arms:
            g = df_b[(df_b["arm"] == arm) & (df_b["n_nbr_2"] > 0)]
            col9[cname][arm] = compute_alpha_stats(g[cond(g)], tr_hi=9.0)

    # Bin 4 (tr_hi=9)
    bin4_9 = {}
    for arm in main_arms:
        comb, w = make_population_df(df_b, df_i, census, arm)
        m = comb["tomo_bin"] == 3
        bin4_9[arm] = compute_alpha_stats(comb[m], tr_hi=9.0, weights=w[m.to_numpy()])

    # Save exact tr_hi=9 summary for tables
    (OUT_DIR / "summary_tr9.json").write_text(json.dumps({
        "pop9": pop9, "lt2_9": lt2_9, "mdet9": mdet9, "col9": col9, "bin4_9": bin4_9, "noisy20": noisy20
    }, indent=2))

    # Print key tr_hi=9 numbers for verification
    print("=== <2\" BLENDS (0.2 < T/T_PSF <= 9) ===")
    for k, st in {**lt2_9, **mdet9}.items():
        print(f"  {k:14s}: all={st['all']['alpha']:+6.2f}±{st['all']['err']:4.2f} | >3={st['gt3']['alpha']:+6.2f}±{st['gt3']['err']:4.2f} | diff={st['diff']:+6.2f}±{st['diff_err']:4.2f}")

    # Build 3-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), constrained_layout=True)

    c_r = "#1b4f72"   # MegaCam r PSF (deep blue)
    c_z = "#c0392b"   # HSC z PSF (crimson)
    c_g = "#566573"   # neutral slate

    # --- Panel A: Per-blend (<2") alpha_r vs alpha_z across architectures ---
    ax = axes[0]
    cats = ["r-only\n(fixed r)", "r+z fit\n(fixed r\nstack-1z)", "r+z fit\n(fixed r+z)", "r+z fit\n(r mdet\nedge)", "r+z fit\n(r+z mdet)"]
    x = np.arange(len(cats))
    ar_vals = [
        lt2_9["r_only_rdet"]["all"]["alpha"],
        lt2_9["rz_rdet_er"]["all"]["alpha"],
        lt2_9["rz_rzdet_er"]["all"]["alpha"],
        mdet9["rz_mdet_er"]["all"]["alpha"],
        mdet9["rz_mdet_rz_er"]["all"]["alpha"],
    ]
    ar_errs = [
        lt2_9["r_only_rdet"]["all"]["err"],
        lt2_9["rz_rdet_er"]["all"]["err"],
        lt2_9["rz_rzdet_er"]["all"]["err"],
        mdet9["rz_mdet_er"]["all"]["err"],
        mdet9["rz_mdet_rz_er"]["all"]["err"],
    ]
    az_vals = [
        np.nan,
        lt2_9["rz_rdet_ez"]["all"]["alpha"],
        lt2_9["rz_rzdet_ez"]["all"]["alpha"],
        mdet9["rz_mdet_ez"]["all"]["alpha"],
        mdet9["rz_mdet_rz_ez"]["all"]["alpha"],
    ]
    az_errs = [
        np.nan,
        lt2_9["rz_rdet_ez"]["all"]["err"],
        lt2_9["rz_rzdet_ez"]["all"]["err"],
        mdet9["rz_mdet_ez"]["all"]["err"],
        mdet9["rz_mdet_rz_ez"]["all"]["err"],
    ]

    w_bar = 0.34
    ax.axhline(0, color="0.4", lw=0.8, ls="--")
    ax.bar(x - w_bar / 2, ar_vals, w_bar, yerr=ar_errs, color=c_r, alpha=0.88, capsize=3, label=r"MegaCam $r$ PSF ($\alpha_r$)")
    ax.bar(x[1:] + w_bar / 2, az_vals[1:], w_bar, yerr=az_errs[1:], color=c_z, alpha=0.88, capsize=3, label=r"HSC $z$ PSF ($\alpha_z$)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel(r"Per-blend PSF leakage $\alpha_{\mathrm{all}}$ [$10^{-3}$]")
    ax.set_title(r"A. $<2''$ blends: $\alpha_r$ vs $\alpha_z$ by architecture", fontsize=10.5)
    ax.set_ylim(-10, 56)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.annotate("87% retained\nin stack-1z", xy=(1 - w_bar / 2, ar_vals[1] + ar_errs[1]), xytext=(1.2, 46),
                fontsize=7.8, color=c_r, ha="center", arrowprops=dict(arrowstyle="->", color=c_r, lw=0.8))
    ax.annotate(r"$\alpha_z \approx 0$", xy=(1 + w_bar / 2, 1.5), xytext=(1.35, -7.8),
                fontsize=7.8, color=c_z, ha="center", arrowprops=dict(arrowstyle="->", color=c_z, lw=0.8))
    ax.annotate("Per-image mdet\nzeros both", xy=(3.5, 2.0), xytext=(3.5, 22),
                fontsize=7.8, color="0.25", ha="center", arrowprops=dict(arrowstyle="->", color="0.35", lw=0.8))

    # --- Panel B: Full-survey T/T_PSF > 3 split & two-point leakage power ---
    ax = axes[1]
    b_cats = ["r-only\n(fixed r)", "r+z\n(fixed r\nstack-1z)", "r+z\n(fixed r+z)", "Bin 4\n(fixed r)", "Bin 4\n(fixed r+z)"]
    xb = np.arange(len(b_cats))
    # Two-point effective leakage power alpha_r^2 + alpha_z^2 (x 10^-6)
    p2_r = [
        pop9["r_only_rdet"]["all"]["alpha"] ** 2,
        pop9["rz_rdet_er"]["all"]["alpha"] ** 2,
        pop9["rz_rzdet_er"]["all"]["alpha"] ** 2,
        bin4_9["rz_rdet_er"]["all"]["alpha"] ** 2,
        bin4_9["rz_rzdet_er"]["all"]["alpha"] ** 2,
    ]
    p2_z = [
        0.0,
        pop9["rz_rdet_ez"]["all"]["alpha"] ** 2,
        pop9["rz_rzdet_ez"]["all"]["alpha"] ** 2,
        bin4_9["rz_rdet_ez"]["all"]["alpha"] ** 2,
        bin4_9["rz_rzdet_ez"]["all"]["alpha"] ** 2,
    ]
    ax.bar(xb, p2_r, 0.54, color=c_r, alpha=0.88, label=r"MegaCam $r$ ($\alpha_r^2$)")
    ax.bar(xb, p2_z, 0.54, bottom=p2_r, color=c_z, alpha=0.88, label=r"HSC $z$ ($\alpha_z^2$)")
    for i, (pr, pz) in enumerate(zip(p2_r, p2_z)):
        tot = pr + pz
        ax.text(i, tot + 2.5, f"{tot:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.axvline(2.5, color="0.6", lw=0.8, ls=":")
    ax.set_xticks(xb)
    ax.set_xticklabels(b_cats, fontsize=8.5)
    ax.set_ylabel(r"2-pt PSF leakage power $\alpha_r^2 + \alpha_z^2$ [$10^{-6}$]")
    ax.set_title(r"B. Uncorrelated 2-camera power ($\xi_{pp}^{rz}=0$)", fontsize=10.5)
    ax.set_ylim(0, 118)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.text(1.0, 82, r"$-16\%$ only", ha="center", fontsize=8, color="0.3")
    ax.text(2.0, 42, r"$-63\%$ ($2.7\times$)", ha="center", fontsize=8, color=c_r, fontweight="bold")
    ax.text(4.0, 18, r"Bin 4: $>100\times$" "\ncollapse", ha="center", fontsize=7.8, color=c_r, fontweight="bold")

    # --- Panel C: Full UNIONS paired-noise (fixnoise=True) T/T_PSF > 3 split ---
    ax = axes[2]
    n_labels = [
        r"$r$-only ($\alpha_r$)",
        r"$r+z$ fixed $r$ ($\alpha_r$)",
        r"$r+z$ fixed $r$ ($\alpha_z$)",
        r"$r+z$ fixed $r+z$ ($\alpha_r$)",
        r"$r+z$ fixed $r+z$ ($\alpha_z$)",
        r"$r+z$ mdet ($\alpha_r$)",
        r"$r+z$ mdet ($\alpha_z$)",
    ]
    n_keys = ["r_only_rdet", "rz_rdet_er", "rz_rdet_ez", "rz_rzdet_er", "rz_rzdet_ez", "rz_mdet_er", "rz_mdet_ez"]
    n_cols = [c_r, c_r, c_z, c_r, c_z, c_r, c_z]
    y_pos = np.arange(len(n_keys))[::-1]
    ax.axvline(0, color="0.4", lw=0.8, ls="--")
    for yp, k, col in zip(y_pos, n_keys, n_cols):
        val = noisy20[k]["diff"]
        err = noisy20[k]["diff_err"]
        ax.errorbar(val, yp, xerr=err, fmt="o", color=col, capsize=3.5, ms=6, lw=1.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(n_labels, fontsize=8.5)
    ax.set_xlabel(r"Paired-noise $\Delta\alpha = \alpha(>3) - \alpha(\leq 3)$ [$10^{-3}$]")
    ax.set_title(r"C. Noisy (fixnoise=True) $<2''$ size-3 split", fontsize=10.5)
    ax.set_xlim(-220, 360)

    out_png = OUT_DIR / "joint_rz_psf_leakage.png"
    fig.savefig(out_png, dpi=180)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
