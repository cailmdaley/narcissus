#!/usr/bin/env python3
"""Generate publication-quality figures for DES Y6 unresolved double stars & PSF residuals."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(HERE, "results")
FIG_DIR = os.path.join(HERE, "figs")
os.makedirs(FIG_DIR, exist_ok=True)

# Clean editorial ink-on-paper matplotlib styling
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

INK = "#1a1a1a"
RED = "#b8332a"
BLUE = "#24578a"
TEAL = "#1f7a6e"
GOLD = "#b8821d"
GRAY = "#6e737b"


def fig1_ipd_alignment(res):
    ipd = res["ipd_alignment"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    rows = [
        ("DR4 RUWE > 1.4 (all)", "dr4_ruwe_gt_1p4", RED),
        ("DR4 RUWE > 1.4 (faint ≥16.5)", "dr4_ruwe_gt_1p4_faint", RED),
        ("DR4 RUWE > 1.4 (bright <16.5)", "dr4_ruwe_gt_1p4_bright", RED),
        ("DR4 fmp > 2", "dr4_fmp_gt_2", RED),
        ("DR4 sep2 < 1.0″", "dr4_sep2_lt_1p0", RED),
        ("DR4 ipd_amp > 0.20", "dr4_amp_gt_0p20", RED),
        ("DR3 RUWE > 1.4", "dr3_ruwe_gt_1p4", BLUE),
        ("DR3 fmp > 2", "dr3_fmp_gt_2", BLUE),
        ("DR3 ipd_amp > 0.10", "dr3_amp_gt_0p10", BLUE),
        ("DR4 clean single (ctrl)", "dr4_clean_single", GRAY),
    ]
    y = np.arange(len(rows))[::-1]
    ax1.axvline(0, color=INK, lw=0.8, ls="--", alpha=0.6)
    for yi, (label, key, col) in zip(y, rows):
        q2 = ipd[key]["q2_unw"]
        ep, ee = q2["E_plus"] * 1e3, q2["E_plus_jk_err"] * 1e3
        bp, be = q2["B_plus"] * 1e3, q2["B_plus_jk_err"] * 1e3
        em, eme = q2["E_minus"] * 1e3, q2["E_minus_jk_err"] * 1e3
        ax1.errorbar(ep, yi, xerr=ee, fmt="o", color=col, ms=6, capsize=3, lw=1.5,
                     label=None)
        ax1.errorbar(bp, yi - 0.18, xerr=be, fmt="s", color=GRAY, ms=3.5, alpha=0.65, lw=1.0)
        ax1.errorbar(em, yi + 0.18, xerr=eme, fmt="^", color=TEAL, ms=3.5, alpha=0.65, lw=1.0)
        snr = q2["E_plus_snr_jk"]
        if ep < -0.5:
            ax1.text(ep - ee - 0.25, yi, f"{snr:+.1f}σ", va="center", ha="right",
                     fontsize=8.2, color=col, fontweight="bold" if abs(snr) > 5 else "normal")
        elif ep > 0.5:
            ax1.text(ep + ee + 0.25, yi, f"{snr:+.1f}σ", va="center", ha="left",
                     fontsize=8.2, color=col, fontweight="bold" if abs(snr) > 5 else "normal")
        else:
            ax1.text(ep + ee + 0.30, yi, f"{snr:+.1f}σ", va="center", ha="left",
                     fontsize=8.2, color=col)

    # Legend proxies
    ax1.errorbar([], [], xerr=[], fmt="o", color=RED, ms=6, label="DR4 $E_+$ (90° flipped)")
    ax1.errorbar([], [], xerr=[], fmt="o", color=BLUE, ms=6, label="DR3 $E_+$")
    ax1.errorbar([], [], xerr=[], fmt="s", color=GRAY, ms=4, label="45° $B_+$ null")
    ax1.errorbar([], [], xerr=[], fmt="^", color=TEAL, ms=4, label="Opposite-chirality $E_-$ null")
    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows])
    ax1.set_xlabel(r"Directional IPD alignment $\langle q_2 \cdot \hat{e}_{\rm IPD} \rangle \times 10^3$")
    ax1.set_title("2nd-moment PSF residual alignment & DR3→DR4 90° flip")
    ax1.set_xlim(-9.8, 10.5)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95)

    # Panel 2: q2 vs q4 alignment
    q4_rows = [
        ("DR4 RUWE > 1.4", "dr4_ruwe_gt_1p4", RED),
        ("DR3 RUWE > 1.4", "dr3_ruwe_gt_1p4", BLUE),
        ("DR4 fmp > 2", "dr4_fmp_gt_2", RED),
        ("DR3 fmp > 2", "dr3_fmp_gt_2", BLUE),
        ("DR4 clean single", "dr4_clean_single", GRAY),
    ]
    y2 = np.arange(len(q4_rows))[::-1]
    ax2.axvline(0, color=INK, lw=0.8, ls="--", alpha=0.6)
    for yi, (label, key, col) in zip(y2, q4_rows):
        q2 = ipd[key]["q2_unw"]
        q4 = ipd[key]["q4_unw"]
        ax2.errorbar(q2["E_plus"] * 1e3, yi + 0.14, xerr=q2["E_plus_jk_err"] * 1e3,
                     fmt="o", color=col, ms=6, capsize=3, lw=1.5)
        ax2.errorbar(q4["E_plus"] * 1e3, yi - 0.14, xerr=q4["E_plus_jk_err"] * 1e3,
                     fmt="D", color=GOLD, ms=5.5, capsize=3, lw=1.5)
        ax2.text(q4["E_plus"] * 1e3 + (0.25 if q4["E_plus"] >= 0 else -0.25), yi - 0.34,
                 f"q4: {q4['E_plus_snr_jk']:+.1f}σ", va="top",
                 ha="left" if q4["E_plus"] >= 0 else "right", fontsize=8, color=GOLD)
    ax2.errorbar([], [], xerr=[], fmt="o", color=INK, ms=6, label="2nd moment $q_2$ ($E_+$)")
    ax2.errorbar([], [], xerr=[], fmt="D", color=GOLD, ms=5.5, label="4th moment $q_4$ ($E_+$)")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([r[0] for r in q4_rows])
    ax2.set_xlabel(r"Directional alignment $E_+ \times 10^3$")
    ax2.set_title("4th-moment $q_4$ coupling is ~6× weaker than $q_2$")
    ax2.set_xlim(-8.5, 9.2)
    ax2.set_ylim(-0.7, 4.6)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig1_ipd_alignment_90deg_flip.png")
    fig.savefig(out)
    plt.close(fig)
    print("Saved", out)


def fig2_classes_and_veto(res):
    bc = res["binary_classes"]
    mv = res["matched_veto"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.9), gridspec_kw={"width_ratios": [1.15, 1.0]})

    cls_list = [
        ("Clean DR4 single", "dr4_clean_single", GRAY),
        ("Unmatched faint", "dr4_unmatched_faint", "#8d99ae"),
        ("RUWE 1.2–1.4", "dr4_ruwe_1p2_1p4", GOLD),
        ("RUWE 1.4–2.0", "dr4_ruwe_1p4_2p0", RED),
        ("RUWE ≥ 2.0", "dr4_ruwe_gt_2p0", RED),
        ("fmp > 2", "dr4_fmp_gt_2", RED),
        ("Non-single star", "dr4_nss", BLUE),
        ("Blended", "dr4_blended", TEAL),
        ("sep2 < 0.5″", "dr4_sep2_lt_0p5", "#7a1c1c"),
        ("sep2 0.5–1.0″", "dr4_sep2_0p5_1p0", "#7a1c1c"),
        ("sep2 1.0–1.5″", "dr4_sep2_1p0_1p5", "#7a1c1c"),
    ]
    y = np.arange(len(cls_list))
    vals = [bc[k]["rep_q2"] * 1e6 for _, k, _ in cls_list]
    errs = [bc[k]["rep_q2_err"] * 1e6 for _, k, _ in cls_list]
    dts = [bc[k]["mean_dT_T"] * 100 for _, k, _ in cls_list]
    cols = [c for _, _, c in cls_list]

    ax1.barh(y, vals, xerr=errs, color=cols, alpha=0.85, height=0.68, capsize=2.5, ecolor=INK)
    ax1.axvline(bc["all_riz"]["rep_q2"] * 1e6, color=INK, ls="--", lw=1.0, label=f"All r,i,z ({bc['all_riz']['rep_q2']*1e6:.2f}×10⁻⁶)")
    for yi, v, e, dt in zip(y, vals, errs, dts):
        ax1.text(max(v + e, 0) + 2.5, yi, f"δT/T={dt:+.2f}%", va="center", fontsize=8, color=INK)
    ax1.set_yticks(y)
    ax1.set_yticklabels([l for l, _, _ in cls_list])
    ax1.set_xlabel(r"Cross-exposure repeating variance $\langle q_2^{(a)} \cdot q_2^{(b)} \rangle \times 10^6$")
    ax1.set_title("Repeating shape floor & size excess by Gaia DR4 class")
    ax1.set_xlim(0, 175)
    ax1.legend(loc="lower right", frameon=True)

    # Panel 2: Matched-control veto fractional reduction (DES-weighted, star-level matched controls)
    cuts = [
        ("DR4 Cut A\n(1.15% cut)", "cut_dr4_A"),
        ("DR4 Cut C*\n(no amp, 1.78%)", "cut_dr4_C_noamp"),
        ("Naive DR4 A\n(0.86% cut)", "cut_dr4_naiveA"),
        ("DR3 Cut A\n(1.30% cut)", "cut_dr3_A"),
    ]
    x = np.arange(len(cuts))
    w = 0.25
    m_q2 = [mv[k]["desw"]["rep_q2_prod"]["frac_removed_vs_ctrl"] * 100 for _, k in cuts]
    e_q2 = [mv[k]["desw"]["rep_q2_prod"]["net_vs_ctrl_err"] / mv[k]["desw"]["rep_q2_prod"]["base"] * 100 for _, k in cuts]
    m_q4 = [mv[k]["desw"]["rep_q4_prod"]["frac_removed_vs_ctrl"] * 100 for _, k in cuts]
    e_q4 = [mv[k]["desw"]["rep_q4_prod"]["net_vs_ctrl_err"] / mv[k]["desw"]["rep_q4_prod"]["base"] * 100 for _, k in cuts]
    m_dt = [mv[k]["desw"]["rep_dT_prod"]["frac_removed_vs_ctrl"] * 100 for _, k in cuts]
    e_dt = [mv[k]["desw"]["rep_dT_prod"]["net_vs_ctrl_err"] / mv[k]["desw"]["rep_dT_prod"]["base"] * 100 for _, k in cuts]

    ax2.bar(x - w, m_q2, width=w, yerr=e_q2, color=RED, alpha=0.88, capsize=3, label="Repeating $q_2$ floor")
    ax2.bar(x, m_dt, width=w, yerr=e_dt, color=TEAL, alpha=0.88, capsize=3, label="Repeating $\\delta T/T$ floor")
    ax2.bar(x + w, m_q4, width=w, yerr=e_q4, color=GOLD, alpha=0.88, capsize=3, label="Repeating $q_4$ floor")
    ax2.axhline(0, color=INK, lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([l for l, _ in cuts])
    ax2.set_ylabel("Matched-control variance removed (%)")
    ax2.set_title("Star-level matched-control veto leverage (DES weighted)")
    ax2.set_ylim(-3, 22)
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig2_binary_classes_and_matched_veto.png")
    fig.savefig(out)
    plt.close(fig)
    print("Saved", out)


def fig3_rowe_and_4th_moment(rho):
    d = rho["desw"]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), sharex=True)

    # Panel A: rho5 (p2 w2)
    ax = axes[0, 0]
    e = d["rho5_p2w2"]
    r = np.array(e["meanr"])
    base_err = np.array(e["base_err"])[:len(r)] * 1e7
    ax.errorbar(r, np.array(e["base_xip"]) * 1e7, yerr=base_err,
                fmt="o-", color=INK, ms=4.5, lw=1.3, label="Baseline DES Y6 (r,i,z)")
    ax.errorbar(r * 1.04, np.array(e["dr4_cutA_xip"]) * 1e7, yerr=base_err,
                fmt="s-", color=RED, ms=4.5, lw=1.3, label="After DR4 Cut A (1.15%)")
    ax.errorbar(r * 1.08, np.array(e["dr4_cutC_xip"]) * 1e7, yerr=base_err,
                fmt="^-", color=TEAL, ms=4.5, lw=1.3, label="After DR4 Cut C (7.45%)")
    ax.axhline(0, color=GRAY, ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_ylabel(r"$\rho_5(\theta) = \langle p_2 w_2 \rangle \times 10^7$")
    ax.set_title(r"$\rho_5$: $-7.7\sigma$ (0.5–5′) & $-2.9\sigma$ (10–100′) binary size bias")
    ax.legend(loc="upper right", frameon=True)

    # Panel B: paired difference (Cut A - Control) for rho5
    ax = axes[0, 1]
    diffA = np.array(e["dr4_cutA_minus_ctrl"]) * 1e7
    errA = np.array(e["dr4_cutA_minus_ctrl_err"]) * 1e7
    diffC = np.array(e["dr4_cutC_minus_ctrl"]) * 1e7
    errC = np.array(e["dr4_cutC_minus_ctrl_err"]) * 1e7
    ax.axhline(0, color=INK, ls="--", lw=0.8)
    ax.errorbar(r, diffA, yerr=errA, fmt="s-", color=RED, ms=5, lw=1.4, label="DR4 Cut A − matched ctrl")
    ax.errorbar(r * 1.06, diffC, yerr=errC, fmt="^-", color=TEAL, ms=5, lw=1.4, label="DR4 Cut C − matched ctrl")
    ax.set_xscale("log")
    ax.set_ylabel(r"$\Delta \rho_5(\theta) \times 10^7$")
    ax.set_title(r"Paired $\Delta \rho_5$ (veto − matched control)")
    ax.legend(loc="lower right", frameon=True)

    # Panel C: rho(q4, q4)
    ax = axes[1, 0]
    eq4 = d["rho_q4q4"]
    r4 = np.array(eq4["meanr"])
    ax.axhline(0, color=INK, ls="--", lw=0.8)
    ax.errorbar(r4, np.array(eq4["dr4_cutA_minus_ctrl"]) * 1e7, yerr=np.array(eq4["dr4_cutA_minus_ctrl_err"]) * 1e7,
                fmt="s-", color=RED, ms=5, lw=1.4, label="$\Delta\\rho(q_4,q_4)$ Cut A − ctrl")
    ax.errorbar(r4 * 1.06, np.array(eq4["dr4_cutC_minus_ctrl"]) * 1e7, yerr=np.array(eq4["dr4_cutC_minus_ctrl_err"]) * 1e7,
                fmt="^-", color=GOLD, ms=5, lw=1.4, label="$\Delta\\rho(q_4,q_4)$ Cut C − ctrl")
    ax.set_xscale("log")
    ax.set_xlabel(r"Angular separation $\theta$ [arcmin]")
    ax.set_ylabel(r"$\Delta \rho(q_4, q_4) \times 10^7$")
    ax.set_title(r"$\Delta\rho(q_4, q_4)$: null ($+0.5\sigma$ at 10–100′) — does not explain $\beta_4$")
    ax.legend(loc="lower right", frameon=True)

    # Panel D: rho1 (q2,q2) & rho(q2,q4) paired differences
    ax = axes[1, 1]
    e1 = d["rho1_q2q2"]
    e24 = d["rho_q2q4"]
    ax.axhline(0, color=INK, ls="--", lw=0.8)
    ax.errorbar(r, np.array(e1["dr4_cutA_minus_ctrl"]) * 1e7, yerr=np.array(e1["dr4_cutA_minus_ctrl_err"]) * 1e7,
                fmt="o-", color=BLUE, ms=5, lw=1.4, label=r"$\Delta\rho_1(q_2,q_2)$ Cut A − ctrl")
    ax.errorbar(r * 1.06, np.array(e24["dr4_cutA_minus_ctrl"]) * 1e7, yerr=np.array(e24["dr4_cutA_minus_ctrl_err"]) * 1e7,
                fmt="D-", color=GRAY, ms=4.5, lw=1.4, label=r"$\Delta\rho(q_2,q_4)$ Cut A − ctrl")
    ax.set_xscale("log")
    ax.set_xlabel(r"Angular separation $\theta$ [arcmin]")
    ax.set_ylabel(r"$\Delta \rho(\theta) \times 10^7$")
    ax.set_title(r"$\Delta\rho_1$ & $\Delta\rho(q_2,q_4)$: null across 0.5–100′")
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig3_rowe_and_4th_moment_2pt.png")
    fig.savefig(out)
    plt.close(fig)
    print("Saved", out)


def fig4_faint_stars_and_gammat(res, ss=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.7))

    # Left: Gaia completeness & Cut A fraction vs m_r
    mb = res["mag_bins"]
    x = np.arange(len(mb))
    labels = [m["bin"].replace(" (bright)", "\n(bright)") for m in mb]
    dr4_m = [m["dr4_match"] * 100 for m in mb]
    dr3_m = [m["dr3_match"] * 100 for m in mb]
    cutA = [m["cut_dr4_A_frac"] * 100 for m in mb]

    ax1.plot(x, dr4_m, "o-", color=RED, lw=2.0, ms=6, label="Gaia DR4 match (%)")
    ax1.plot(x, dr3_m, "s--", color=BLUE, lw=1.6, ms=5.5, label="Gaia DR3 match (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Gaia cross-match completeness (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("Gaia completeness cliff & binary flag rate vs $m_r$")

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.bar(x, cutA, width=0.38, color=GOLD, alpha=0.45, label="DR4 Cut A flagged (%)")
    ax1b.set_ylabel("DR4 Cut A flagged fraction (%)", color=GOLD)
    ax1b.tick_params(axis="y", colors=GOLD)
    ax1b.set_ylim(0, 12.5)
    lines1, lab1 = ax1.get_legend_handles_labels()
    lines2, lab2 = ax1b.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lab1 + lab2, loc="center left", frameon=True)

    # Right: gamma_t around faint stars before/after DR4 Cut A vs matched control
    if ss is not None:
        a_all = ss["arms"]["faint_all"]
        a_cut = ss["arms"]["faint_dr4_cutA"]
        a_ctl = ss["arms"]["faint_ctrl_cutA"]
        a_bin = ss["arms"]["faint_binaries_cutA"]
        a_sng = ss["arms"]["faint_singles_ctrlA"]
        r = np.array(a_all["meanr"])
        ax2.axhline(0, color=INK, ls="--", lw=0.8)
        ax2.axvspan(3.0, 10.0, color=GOLD, alpha=0.10, label="3–10′ DES failure band")
        ax2.errorbar(r, np.array(a_all["gt"]) * 1e5, yerr=np.array(a_all["gt_err"]) * 1e5,
                     fmt="o-", color=INK, ms=5, lw=1.4, label=r"All faint stars ($m_r \geq 16.5$)")
        ax2.errorbar(r * 1.05, np.array(a_cut["gt"]) * 1e5, yerr=np.array(a_cut["gt_err"]) * 1e5,
                     fmt="s-", color=RED, ms=4.5, lw=1.2, label="After DR4 Cut A")
        ax2.errorbar(r * 1.10, np.array(a_ctl["gt"]) * 1e5, yerr=np.array(a_ctl["gt_err"]) * 1e5,
                     fmt="^--", color=BLUE, ms=4.5, lw=1.2, label="Matched control")
        ax2.set_xscale("log")
        ax2.set_xlabel(r"Angular separation $\theta$ [arcmin]")
        ax2.set_ylabel(r"Tangential shear $\gamma_t(\theta) \times 10^5$")
        c310 = ss["contrasts"]["faint_cutA_vs_ctrlA_3_10"]
        ax2.set_title(f"Faint-star $\\gamma_t$: Cut A − ctrl (3–10′) = {c310['diff']*1e5:+.2f}±{c310['diff_err']*1e5:.2f}×10⁻⁵ ({c310['diff_snr']:+.1f}σ)")
        ax2.legend(loc="lower right", frameon=True, fontsize=8)
    else:
        ax2.text(0.5, 0.5, "Star-shear gamma_t pending", ha="center", va="center", transform=ax2.transAxes)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "fig4_faint_stars_completeness_and_gammat.png")
    fig.savefig(out)
    plt.close(fig)
    print("Saved", out)


def main():
    res = json.load(open(os.path.join(RES_DIR, "des_y6_binaries_results.json")))
    rho = json.load(open(os.path.join(RES_DIR, "des_y6_rho_results.json")))
    ss_path = os.path.join(RES_DIR, "des_y6_starshear_results.json")
    ss = json.load(open(ss_path)) if os.path.exists(ss_path) else None
    fig1_ipd_alignment(res)
    fig2_classes_and_veto(res)
    fig3_rowe_and_4th_moment(rho)
    fig4_faint_stars_and_gammat(res, ss)


if __name__ == "__main__":
    main()
