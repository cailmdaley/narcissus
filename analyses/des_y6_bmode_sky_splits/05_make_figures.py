"""Generate publication-quality figures for the DES Y6 sky-split B-mode analysis.

Outputs (in out/figs/ and copied beside the Pando finding):
  1. fig1_baseline_and_pixwin.png — whole-catalogue BB reproduction + nside=1024 pixel-window bias
  2. fig2_sky_splits_summary.png  — headline High vs Low and paired High - Low differences + power benchmarks
  3. fig3_bandpowers_and_nulls.png — ell-resolved High vs Low bandpowers + rotation/EB/EE null tests
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
FIG_DIR = os.path.join(OUT_DIR, "figs")
os.makedirs(FIG_DIR, exist_ok=True)
STAGE1 = os.path.expanduser(
    "~/nibi_mirror/scratch/cmurray/des_y6_bmode_reconcile/out_ablation_fast/stage1_cat.npz"
)

SPLITS_ORDER = [
    ("star_density", "Star density (Gaia DR3)"),
    ("depth_maglim_i", "Depth (MAGLIM_i)"),
    ("nepoch_i", "Exposure count (nepoch_i)"),
    ("psf_fwhm_i", "PSF size (FWHM_i)"),
    ("airmass_i", "Airmass (i-band)"),
    ("star_density_top20", "Star density (Top 20%)"),
    ("control_ra_ew", "Control: RA East–West"),
]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "figure.dpi": 180,
})


def make_fig1():
    b = np.load(os.path.join(OUT_DIR, "baseline_desy6.npz"))
    s1 = np.load(STAGE1)
    leak = json.load(open(os.path.join(OUT_DIR, "pure_e_leakage.json")))
    ell = b["ell_lin"]
    m_hi = ell >= 1000.0
    wm = 2.0 * ell[m_hi] + 1.0
    wm /= wm.sum()

    bb_cat = b["cl_cat_lin"][3] * 1e11
    sig_jk = b["sig_jk_lin"] * 1e11
    sig_rot = b["sig_rot_lin"] * 1e11
    rot_mean = b["rot_bb_lin"].mean(axis=0) * 1e11
    bb_nibi = s1["cat_perbinR_cl"][3, : len(ell)] * 1e11

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: whole-catalogue BB(ell)
    ax1.axvspan(1000, 2002, color="#f2ece1", alpha=0.85, zorder=0, label=r"Target band $\ell\in[1002,2002)$")
    ax1.axhline(0.0, color="#444", lw=0.8, ls="--")
    ax1.fill_between(ell, rot_mean - sig_rot, rot_mean + sig_rot, color="#b8c4d0", alpha=0.35, label="20 random rotations (1σ)")
    ax1.plot(ell, rot_mean, color="#556b82", lw=1.0, ls=":", label="Rotation mean (noise bias)")
    ax1.errorbar(ell - 12, bb_cat, yerr=sig_jk, fmt="o", ms=4.5, color="#1c3557", capsize=2.5, lw=1.2,
                 label="This work: cat. pseudo-$C_\\ell$ (JK 1σ)")
    ax1.plot(ell + 12, bb_nibi, "s", ms=4.0, mfc="none", mec="#b84a27", mew=1.2,
             label="Prior Nibi cat. ($\\ell_{\\max}=3071$)")
    mu_bb = (bb_cat[m_hi] @ wm) - leak["full"]["full"]["bb_mean"] * 1e11
    ax1.hlines(bb_cat[m_hi] @ wm, 1002, 2002, colors="#1c3557", lw=2.0, ls="-",
               label=f"Mean $\\bar{{C}}_{{BB}} = +{bb_cat[m_hi]@wm:.2f} \\times 10^{{-11}}$ (5.1σ JK)")
    ax1.set_xlabel(r"Multipole $\ell$")
    ax1.set_ylabel(r"$C_\ell^{BB}$ [$10^{-11}$]")
    ax1.set_title("Whole-catalogue DES Y6 B-mode reproduction (139.7M galaxies)")
    ax1.set_xlim(0, 2050)
    ax1.set_ylim(-2.8, 3.8)
    ax1.legend(frameon=False, fontsize=8.0, loc="lower left")

    # Right: nside=1024 pixel-window bias on EE
    ee_cat = b["cl_cat_lin"][0]
    ee_nopw = b["map1024_nopw_ee_lin"]
    ee_pw = b["map1024_pw_ee_lin"]
    ax2.axvspan(1000, 2002, color="#f2ece1", alpha=0.85, zorder=0)
    ax2.axhline(1.0, color="#444", lw=0.8, ls="--")
    ax2.plot(ell, ee_nopw / ee_cat, "o-", ms=4.2, color="#b84a27", lw=1.4, label="Map nside=1024 (no pixwin)")
    ax2.plot(ell, ee_pw / ee_cat, "s-", ms=4.0, color="#2a6f5b", lw=1.4, label="Map nside=1024 (pixwin deconv.)")
    pw_sq = np.interp(ell, np.arange(2049), (np.ones(2049)))  # placeholder
    import healpy as hp
    pw1024 = hp.pixwin(1024, pol=True)[1][:2049] ** 2
    ax2.plot(ell, np.interp(ell, np.arange(2049), pw1024), ":", color="#777", lw=1.2, label=r"$p_\ell^2(\mathrm{nside}=1024)$")
    ax2.annotate(r"$-14.7\%$ bias" + "\nat $\\ell=1002$–$2002$", xy=(1350, 0.885), xytext=(480, 0.84),
                 arrowprops=dict(arrowstyle="->", color="#b84a27", lw=1.0), color="#b84a27", fontsize=8.5)
    ax2.set_xlabel(r"Multipole $\ell$")
    ax2.set_ylabel(r"$C_\ell^{EE}(\mathrm{map}) / C_\ell^{EE}(\mathrm{cat})$")
    ax2.set_title(r"Pixel-window bias at $\mathrm{nside}=1024$")
    ax2.set_xlim(0, 2050)
    ax2.set_ylim(0.70, 1.12)
    ax2.legend(frameon=False, fontsize=8.0, loc="lower left")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_baseline_and_pixwin.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig2():
    b = np.load(os.path.join(OUT_DIR, "baseline_desy6.npz"))
    leak = json.load(open(os.path.join(OUT_DIR, "pure_e_leakage.json")))
    ell = b["ell_lin"]
    m_hi = ell >= 1000.0
    wm = 2.0 * ell[m_hi] + 1.0
    wm /= wm.sum()
    jk_m = b["jk_bb_lin"][:, m_hi] @ wm
    base_bb = float((b["cl_cat_lin"][3, m_hi] @ wm) - leak["full"]["full"]["bb_mean"]) * 1e11
    base_jk = float(np.sqrt(19.0 / 20.0 * np.sum((jk_m - jk_m.mean()) ** 2))) * 1e11

    y = np.arange(len(SPLITS_ORDER))[::-1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True, gridspec_kw={"width_ratios": [1.0, 1.15]})

    ax1.axvline(0.0, color="#666", lw=0.8, ls="--")
    ax1.axvspan(base_bb - base_jk, base_bb + base_jk, color="#d8e3ee", alpha=0.7, label=f"Full sky ({base_bb:+.2f}±{base_jk:.2f})")
    ax1.axvline(base_bb, color="#1c3557", lw=1.2)

    ax2.axvline(0.0, color="#666", lw=0.8, ls="--")
    ax2.axvline(2.0 * base_bb, color="#b84a27", lw=1.1, ls=":", label=f"100% in High half (+{2*base_bb:.2f})")
    ax2.axvline(-2.0 * base_bb, color="#b84a27", lw=1.1, ls=":")

    for idx, (sp, label) in enumerate(SPLITS_ORDER):
        d = json.load(open(os.path.join(OUT_DIR, f"split_{sp}.json")))
        ln = d["lin_1002_2002"]
        lk_hi = leak[sp]["high"]["bb_mean"] * 1e11
        lk_lo = leak[sp]["low"]["bb_mean"] * 1e11
        hi = ln["bb_hi"] * 1e11 - lk_hi
        lo = ln["bb_lo"] * 1e11 - lk_lo
        eh = ln["sig_jk_hi"] * 1e11
        el = ln["sig_jk_lo"] * 1e11
        diff = hi - lo
        ed_jk = ln["sig_jk_diff"] * 1e11
        ed_rot = ln["sig_rot_diff"] * 1e11

        yi = y[idx]
        c_hi = "#1c3557" if sp != "control_ra_ew" else "#555"
        c_lo = "#b84a27" if sp != "control_ra_ew" else "#888"
        ax1.errorbar(hi, yi + 0.14, xerr=eh, fmt="o", ms=5.5, color=c_hi, capsize=2.5, lw=1.3,
                     label="High half (pure-E sub.)" if idx == 0 else None)
        ax1.errorbar(lo, yi - 0.14, xerr=el, fmt="s", ms=5.0, mfc="white", mec=c_lo, ecolor=c_lo, mew=1.3, capsize=2.5, lw=1.3,
                     label="Low half (pure-E sub.)" if idx == 0 else None)

        ax2.errorbar(diff, yi + 0.10, xerr=ed_jk, fmt="o", ms=5.5, color=c_hi, capsize=2.8, lw=1.4,
                     label="Paired sky JK (1σ)" if idx == 0 else None)
        ax2.errorbar(diff, yi - 0.12, xerr=ed_rot, fmt="none", ecolor="#7b93ad", capsize=2.5, lw=1.2, ls="--",
                     label="Random rotations (1σ)" if idx == 0 else None)
        z_jk = diff / ed_jk
        z_rot = diff / ed_rot
        ax2.text(diff + max(ed_jk, ed_rot) + 0.12, yi, f"z={z_jk:+.2f} JK / {z_rot:+.2f} rot",
                 va="center", fontsize=8.0, color="#222")

    # Separator lines for secondary and control splits
    ax1.axhline(1.5, color="#bbb", lw=0.7, ls="-")
    ax2.axhline(1.5, color="#bbb", lw=0.7, ls="-")
    ax1.axhline(0.5, color="#bbb", lw=0.7, ls="-")
    ax2.axhline(0.5, color="#bbb", lw=0.7, ls="-")

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in SPLITS_ORDER], fontsize=9.5)
    ax1.set_xlabel(r"$\bar{C}_{BB}(1002\text{–}2002)$ [$10^{-11}$] (pure-$E$ leakage subtracted)")
    ax1.set_title("Both halves carry the B-mode", pad=38)
    ax1.set_xlim(-0.5, 2.8)
    ax1.legend(frameon=False, fontsize=7.8, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2)

    ax2.set_xlabel(r"$\Delta \bar{C}_{BB} = \bar{C}_{BB}(\mathrm{High}) - \bar{C}_{BB}(\mathrm{Low})$ [$10^{-11}$]")
    ax2.set_title("Paired High − Low difference (null across all splits)", pad=38)
    ax2.set_xlim(-2.6, 3.8)
    ax2.legend(frameon=False, fontsize=7.8, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_sky_splits_summary.png"), bbox_inches="tight")
    plt.close(fig)


def make_fig3():
    leak = json.load(open(os.path.join(OUT_DIR, "pure_e_leakage.json")))
    fig = plt.figure(figsize=(11.5, 8.0))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 0.85], hspace=0.50, wspace=0.25)

    for idx, (sp, label) in enumerate(SPLITS_ORDER[:6]):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        z = np.load(os.path.join(OUT_DIR, f"split_{sp}.npz"))
        ell = z["ell_lin"]
        bb_hi = z["cl_lin_hi"][3] * 1e11
        bb_lo = z["cl_lin_lo"][3] * 1e11
        jk_s = 19.0 / 20.0
        sh = np.sqrt(jk_s * np.sum((z["jk_bb_lin_hi"] - z["jk_bb_lin_hi"].mean(0, keepdims=True)) ** 2, axis=0)) * 1e11
        sl = np.sqrt(jk_s * np.sum((z["jk_bb_lin_lo"] - z["jk_bb_lin_lo"].mean(0, keepdims=True)) ** 2, axis=0)) * 1e11
        ax.axvspan(1000, 2002, color="#f2ece1", alpha=0.8, zorder=0)
        ax.axhline(0.0, color="#666", lw=0.7, ls="--")
        ax.errorbar(ell - 14, bb_hi, yerr=sh, fmt="o", ms=3.5, color="#1c3557", lw=1.0, capsize=1.8, label="High")
        ax.errorbar(ell + 14, bb_lo, yerr=sl, fmt="s", ms=3.2, mfc="white", mec="#b84a27", ecolor="#b84a27", lw=1.0, capsize=1.8, label="Low")
        ax.set_title(label, fontsize=9.5)
        ax.set_xlim(250, 2050)
        ax.set_ylim(-4.5, 5.5)
        if idx >= 3:
            ax.set_xlabel(r"$\ell$")
        if idx % 3 == 0:
            ax.set_ylabel(r"$C_\ell^{BB}$ [$10^{-11}$]")
        if idx == 0:
            ax.legend(frameon=False, fontsize=8.0, loc="upper left")

    # Bottom row: Null tests (rot_mean, EB, EE ratio) across all 7 splits
    ax_rot = fig.add_subplot(gs[2, 0])
    ax_eb = fig.add_subplot(gs[2, 1])
    ax_ee = fig.add_subplot(gs[2, 2])
    xs = np.arange(len(SPLITS_ORDER))
    short = ["Star", "Depth", "Nexp", "FWHM", "Airm", "Star20", "RA"]

    for i, (sp, _) in enumerate(SPLITS_ORDER):
        d = json.load(open(os.path.join(OUT_DIR, f"split_{sp}.json")))["lin_1002_2002"]
        # Rotation mean +/- SE of mean (sig_rot / sqrt(10))
        ax_rot.errorbar(i - 0.12, d["rot_mean_hi"] * 1e11, yerr=d["sig_rot_hi"] * 1e11 / np.sqrt(10),
                        fmt="o", ms=4, color="#1c3557", capsize=2)
        ax_rot.errorbar(i + 0.12, d["rot_mean_lo"] * 1e11, yerr=d["sig_rot_lo"] * 1e11 / np.sqrt(10),
                        fmt="s", ms=3.8, mfc="white", mec="#b84a27", ecolor="#b84a27", capsize=2)
        # EB
        ax_eb.errorbar(i - 0.12, d["eb_hi"] * 1e11, yerr=d["sig_jk_hi"] * 1e11, fmt="o", ms=4, color="#1c3557", capsize=2)
        ax_eb.errorbar(i + 0.12, d["eb_lo"] * 1e11, yerr=d["sig_jk_lo"] * 1e11, fmt="s", ms=3.8, mfc="white", mec="#b84a27", ecolor="#b84a27", capsize=2)
        # EE ratio
        ax_ee.errorbar(i, d["ee_ratio"], yerr=d["ee_ratio_err_jk"], fmt="o", ms=4.5, color="#2a6f5b", capsize=2.5)

    for ax, title, ylab, y0 in [
        (ax_rot, "Null 1: Random-rotation mean", r"$\langle \bar{C}_{BB}^{\rm rot}\rangle$ [$10^{-11}$]", 0.0),
        (ax_eb, "Null 2: Parity $\\bar{C}_{EB}(1002\\text{–}2002)$", r"$\bar{C}_{EB}$ [$10^{-11}$]", 0.0),
        (ax_ee, "Calib.: $\\bar{C}_{EE}(\\mathrm{Hi})/\\bar{C}_{EE}(\\mathrm{Lo})$", r"Ratio (split-$R$ cal.)", 1.0),
    ]:
        ax.axhline(y0, color="#666", lw=0.8, ls="--")
        ax.set_xticks(xs)
        ax.set_xticklabels(short, fontsize=8.0, rotation=20)
        ax.set_title(title, fontsize=9.2)
        ax.set_ylabel(ylab, fontsize=8.5)

    ax_rot.set_ylim(-0.45, 0.45)
    ax_eb.set_ylim(-1.6, 1.6)
    ax_ee.set_ylim(0.65, 1.35)

    fig.savefig(os.path.join(FIG_DIR, "fig3_bandpowers_and_nulls.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Saved all 3 figures to", FIG_DIR)
