"""3-panel summary figure for chromatic blending in UNIONS joint CFIS r + Subaru HSC z."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
STYLE = REPO / "docs/assets/narcissus.mplstyle"
if STYLE.exists():
    plt.style.use(str(STYLE))


def main():
    d = json.loads((REPO / "validation/results/joint_rz_chromatic_blends.json").read_text())
    rd = json.loads((REPO / "validation/results/joint_rz_rdrop_verify.json").read_text())
    c = d["census"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=180)
    plt.subplots_adjust(wspace=0.38, left=0.055, right=0.985, top=0.86, bottom=0.19)

    col_r = "#4C72B0"
    col_ach = "#8C8C8C"
    col_rz = "#C44E52"
    col_rzseg = "#55A868"

    # --- Panel A: Cross-z <2" R_cross vs neighbour colour contrast + r-dropouts ---
    ax = axes[0]
    cats = [
        ("Blue nbr\n$\\Delta(r-z)<-0.4$", d["suite2_cross_z_lt2"]["by_drz"]["blue_nbr (drz<-0.4)"]),
        ("Neutral\n$[-0.4,+0.4]$", d["suite2_cross_z_lt2"]["by_drz"]["mid_nbr (-0.4..+0.4)"]),
        ("Red nbr\n$\\Delta(r-z)>+0.4$", d["suite2_cross_z_lt2"]["by_drz"]["red_nbr (drz>+0.4)"]),
        ("$r$-dropout\n$r\\geq24.5,z<24$", rd),
    ]
    x = np.arange(len(cats))
    offs = [-0.24, -0.08, +0.08, +0.24]
    arm_specs = [
        ("r_only", "CFIS $r$ only ($r$-seg)", col_r, "o"),
        ("rz_achrom", "$r+z$ achromatic ($r$-seg)", col_ach, "s"),
        ("rz_true_rseg", "$r+z$ true color ($r$-seg)", col_rz, "D"),
        ("rz_true_rzseg", "$r+z$ true color ($r+z$-seg)", col_rzseg, "^"),
    ]
    for (ak, lbl, col, mk), dx in zip(arm_specs, offs):
        ys = [cat[1][ak]["bulk_val_1e3"] for cat in cats]
        es = [cat[1][ak]["bulk_err_1e3"] for cat in cats]
        ax.errorbar(x + dx, ys, yerr=es, fmt=mk, color=col, ms=6, lw=1.4, capsize=2.5, label=lbl)

    ax.axhline(0.0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax.axvline(2.5, color="k", lw=0.7, ls=":", alpha=0.4)
    ax.annotate("+3.0σ", xy=(2 + 0.08, 59), ha="center", fontsize=8.5, color=col_rz, fontweight="bold")
    ax.annotate("+4.1σ", xy=(3 + 0.08, 82), ha="center", fontsize=8.5, color=col_rz, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([cat[0] for cat in cats], fontsize=8.5)
    ax.set_ylabel("Per-blend cross-$z$ $R_{\\rm cross}$ ($\\times 10^{-3}$)")
    ax.set_title("A. $<2''$ cross-$z$ response vs colour contrast")
    ax.set_ylim(-48, 95)
    ax.legend(fontsize=7.5, loc="upper left", frameon=True, framealpha=0.9)

    # --- Panel B: Tomographic bin asymmetry (per-blend bulk R_cross) ---
    ax = axes[1]
    bins = ["bin1", "bin2", "bin3", "bin4"]
    blabels = ["Bin 1\n0.10–0.38\n(blue pri)", "Bin 2\n0.38–0.55", "Bin 3\n0.55–0.75", "Bin 4\n0.75–1.20\n(red pri)"]
    xb = np.arange(len(bins))
    for (ak, lbl, col, mk), dx in zip(arm_specs, offs):
        ys = [d["suite2_cross_z_lt2"]["by_bin"][b][ak]["bulk_val_1e3"] for b in bins]
        es = [d["suite2_cross_z_lt2"]["by_bin"][b][ak]["bulk_err_1e3"] for b in bins]
        ax.errorbar(xb + dx, ys, yerr=es, fmt=mk, color=col, ms=6, lw=1.4, capsize=2.5, label=lbl)

    ax.axhline(0.0, color="k", lw=0.8, ls="--", alpha=0.5)
    ax.annotate("paired $+14.7\\pm5.5$\n($+2.7\\sigma$)", xy=(0.08, 43), xytext=(0.15, 53),
                fontsize=7.8, color=col_rz, ha="center",
                arrowprops=dict(arrowstyle="->", color=col_rz, lw=0.9))
    ax.annotate("$-65\\%$ bulk\n(blue fg nbrs)", xy=(3.08, 12), xytext=(2.92, 46),
                fontsize=7.8, color=col_rz, ha="center",
                arrowprops=dict(arrowstyle="->", color=col_rz, lw=0.9))
    ax.set_xticks(xb)
    ax.set_xticklabels(blabels, fontsize=8.3)
    ax.set_ylabel("Per-blend cross-$z$ $R_{\\rm cross}$ ($\\times 10^{-3}$)")
    ax.set_title("B. Tomographic asymmetry (Bins 1–4)")
    ax.set_ylim(-68, 72)

    # --- Panel C: Survey-wide shear budget (scaled by real Euclid Q1 blend fractions) ---
    ax = axes[2]
    f_lt2 = c["f_lt2_all"]
    f_lt2_c = c["f_lt2_cross_all"]
    f_rdrop = c["f_rdrop_lt2_all"]
    f_25_c = c["f_2_5_cross_all"]
    f_b1 = c["bin_has_lt2_cross"]["bin1"] / c["bin_total_pri"]["bin1"]

    s1 = d["suite1_same_z_lt2"]["overall"]
    s2 = d["suite2_cross_z_lt2"]["overall"]
    s3 = d["suite3_cross_z_2_5"]
    b1 = d["suite2_cross_z_lt2"]["by_bin"]["bin1"]

    rows = [
        ("Same-$z$ $<2''$\n$\\Delta m(rz-{\\rm achr})$", f_lt2 * s1["diff_true_vs_achrom"]["diff_1e3"], f_lt2 * s1["diff_true_vs_achrom"]["err_1e3"], col_rz),
        ("Cross-$z$ $<2''$ all\n$r+z$ ($r$-seg)", f_lt2_c * s2["rz_true_rseg"]["bulk_val_1e3"], f_lt2_c * s2["rz_true_rseg"]["bulk_err_1e3"], col_rz),
        ("Cross-$z$ $<2''$ Bin 1\n$\\Delta(rz-r)$", f_b1 * b1["diff_rz_vs_r"]["diff_1e3"], f_b1 * b1["diff_rz_vs_r"]["err_1e3"], col_rz),
        ("Cross-$z$ $<2''$ $r$-drop\n$r+z$ ($r$-seg)", f_rdrop * rd["rz_true_rseg"]["val_1e3"], f_rdrop * rd["rz_true_rseg"]["err_1e3"], col_rz),
        ("Cross-$z$ $<2''$ $r$-drop\n$r+z$ ($r+z$-seg)", f_rdrop * rd["rz_true_rzseg"]["val_1e3"], f_rdrop * rd["rz_true_rzseg"]["err_1e3"], col_rzseg),
        ("Cross-$z$ $2$–$5''$ all\n$r+z$ ($r$-seg)", f_25_c * s3["rz_true_rseg"]["bulk_val_1e3"], f_25_c * s3["rz_true_rseg"]["bulk_err_1e3"], col_r),
        ("Cross-$z$ $2$–$5''$ faint\n$r\\geq24.5$ ($r$-seg)", f_25_c * s3["rz_faint_rseg"]["bulk_val_1e3"], f_25_c * s3["rz_faint_rseg"]["bulk_err_1e3"], col_ach),
    ]
    yy = np.arange(len(rows))[::-1]
    ax.axvspan(-5.0, 5.0, color="#EEEEEE", alpha=0.7, zorder=0, label="UNIONS $\\pm5\\times10^{-3}$ scale")
    ax.axvline(0.0, color="k", lw=0.8, ls="--", alpha=0.5)
    for y0, (lbl, val, err, col) in zip(yy, rows):
        ax.errorbar(val, y0, xerr=err, fmt="o", color=col, ms=6, lw=1.6, capsize=3)
        if val >= 0:
            ax.text(val + err + 0.3, y0, f"{val:+.2f}$\\pm${err:.2f}", va="center", ha="left", fontsize=7.6, color=col)
        else:
            ax.text(val, y0 + 0.28, f"{val:+.2f}$\\pm${err:.2f}", va="bottom", ha="center", fontsize=7.6, color=col)
    ax.set_yticks(yy)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.8)
    ax.set_xlabel("Survey-wide $\\Delta m$ or stray shear ($\\times 10^{-3}$)")
    ax.set_title("C. Survey-wide joint $r+z$ blend budget")
    ax.set_xlim(-6.5, 6.8)
    ax.set_ylim(-0.6, len(rows) - 0.15)

    fig.suptitle(
        "Chromatic galaxy–galaxy blending in UNIONS joint CFIS $r$ + Subaru HSC $z$ metacalibration (Euclid Q1 EDF-N)",
        fontsize=11.5,
        fontweight="bold",
        y=0.96,
    )

    out_repo = REPO / "validation/joint_rz_chromatic_blends/joint_rz_chromatic_blends.png"
    fig.savefig(out_repo, dpi=180)
    print(f"Saved {out_repo}")


if __name__ == "__main__":
    main()
