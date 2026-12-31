"""Generate three clean ink-on-paper figures for tapestry.html."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WORK = Path("/mnt/calum/work/morphology_ia_work")

# Ink-on-paper palette matching Calum's tapestry style
INK = "#1d2733"
QUIET = "#6b675f"
RED = "#a43820"
BLUE = "#26547c"
TEAL = "#2a7b6f"
AMBER = "#b8732a"
GRID = "#e6e2da"

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": INK,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "font.size": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig1_lsx_recovery():
    d = json.loads((WORK / "lsx_recovery.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left panel: w_g+(r_p) at z = 0.28 for red spheroids, small & large blue discs, and random null
    zkey = "z=0.28"
    specs = [
        ("red_sph_highM", "Red spheroid (log M* = 11.7)", RED, "o", 1.0),
        ("red_sph_lowM", "Red spheroid (log M* = 10.9)", "#d07058", "s", 1.0),
        ("blue_disc_small", "Small blue disc (R_e = 2.8 kpc)", AMBER, "^", 1.0),
        ("blue_disc_large", "Large blue disc (R_e = 9.0 kpc)", BLUE, "v", 1.0),
        ("null_random", "Random orientation null", QUIET, "d", 1.0),
    ]
    ax1.axhline(0.0, color=QUIET, lw=0.8, ls="--")
    for sname, label, col, mk, _ in specs:
        rec = d["subsamples"][sname][zkey]
        rp = np.array(rec["rp_mpc"])
        w_o = np.array(rec["wgp_oracle_mean"])
        w_se = np.array(rec["wgp_oracle_se"])
        w_an = np.array(rec["wgp_analytic"])
        ax1.plot(rp, rp * w_an, color=col, lw=1.4, alpha=0.85)
        ax1.errorbar(rp, rp * w_o, yerr=rp * w_se, fmt=mk, color=col, ms=5, lw=1.1, capsize=2, label=label)

    ax1.set_xscale("log")
    ax1.set_xlabel(r"Projected separation $r_p$ [Mpc]")
    ax1.set_ylabel(r"$r_p\, w_{g+}(r_p)$ [Mpc$^2$]")
    ax1.set_title(r"LSx-style recovery at $z = 0.28$ ($\Pi_{\max} = 60$ Mpc)", fontsize=11, loc="left")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax1.grid(True, color=GRID, lw=0.6)

    # Right panel: Recovered A1 vs input A1 across all 3 redshift slices (z = 0.13, 0.28, 0.45)
    z_markers = {"z=0.13": ("o", "z = 0.13"), "z=0.28": ("s", "z = 0.28"), "z=0.45": ("^", "z = 0.45")}
    x_lim = [-3.2, 14.5]
    ax2.plot(x_lim, x_lim, color=QUIET, lw=1.0, ls="--", label="1:1 input = recovered")
    for zk, (mk, zlab) in z_markers.items():
        ain, aout, ase = [], [], []
        for sname in ["null_random", "blue_disc_large", "blue_disc_small", "red_sph_lowM", "red_sph_midM", "red_sph_highM"]:
            rec = d["subsamples"][sname][zk]
            ain.append(rec["a1_input"])
            aout.append(rec["a1_rec_oracle_mean"])
            ase.append(rec["a1_rec_oracle_se"])
        ax2.errorbar(ain, aout, yerr=ase, fmt=mk, ms=5.5, lw=1.1, capsize=2.5, label=f"3D oracle ({zlab})")
    ax2.annotate("5% unit-sphere\nsaturation", xy=(13.09, 12.43), xytext=(7.2, 10.2),
                 arrowprops=dict(arrowstyle="->", color=QUIET, lw=0.8), fontsize=8.5, color=QUIET)
    ax2.set_xlim(x_lim)
    ax2.set_ylim(x_lim)
    ax2.set_xlabel(r"Input amplitude $A_{1,\mathrm{in}}$")
    ax2.set_ylabel(r"Recovered $A_{1,\mathrm{rec}}$ from $w_{g+}(r_p)$")
    ax2.set_title("Recovery across types and redshifts", fontsize=11, loc="left")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax2.grid(True, color=GRID, lw=0.6)

    fig.tight_layout()
    fig.savefig(WORK / "fig1_lsx_recovery.png", dpi=170)
    plt.close(fig)


def make_fig2_unions_3x2pt():
    d = json.loads((WORK / "unions_3x2pt_test.json").read_text())
    mix = d["mix"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    bins = np.arange(1, 5)
    ax1.axhline(0.0, color=QUIET, lw=0.8, ls="--")
    ax1.plot(bins, mix["a1_red"], "o-", color=RED, lw=1.6, ms=6, label="Red galaxies ($A_1^{\\rm red}$)")
    ax1.plot(bins, mix["a1_blue"], "s-", color=BLUE, lw=1.6, ms=6, label="Blue discs ($A_1^{\\rm blue}$, $R_e = 3.3\\to 5.3$ kpc)")
    ax1.plot(bins, mix["a1_eff"], "D-", color=INK, lw=2.2, ms=6.5, label="Combined UNIONS bin ($A_1^{\\rm eff}$)")
    for b in range(4):
        ax1.annotate(f"{mix['a1_eff'][b]:+.2f}", (bins[b], mix["a1_eff"][b]),
                     textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(bins)
    ax1.set_xticklabels([f"Bin {b}\n(z={mix['z_mean'][b-1]:.2f})" for b in bins])
    ax1.set_ylabel(r"Linear alignment amplitude $A_1$")
    ax1.set_title("UNIONS v2.0.1 source-bin alignment mix", fontsize=11, loc="left")
    ax1.legend(frameon=False, fontsize=8.5, loc="center right")
    ax1.set_ylim(-0.9, 3.3)
    ax1.grid(True, color=GRID, lw=0.6)

    # Right panel: S8 shift in sigma for Calum's headline (A2=0) vs full TATT (free A2)
    # Includes independent reviewer's exact bin-varying b_TA check (-0.037 sigma).
    labels = [
        "LSx mix, bin-varying $b_{\\rm TA}$\n($A_2 = 0$, audited)",
        "LSx + 3D oracle\n($A_2 = -0.0005$)",
        "Modest blue TTT\n($A_2^{\\rm eff} = -0.26$)",
        "Strong blue TTT\n($A_2^{\\rm eff} = -0.51$)",
    ]
    m5_vals = [
        -0.037,
        d["fits"]["morph_oracle_a2"]["models"]["M5_perbinflat3_freebta_noA2"]["dS8_sigma"],
        d["fits"]["morph_ttt_modest"]["models"]["M5_perbinflat3_freebta_noA2"]["dS8_sigma"],
        d["fits"]["morph_ttt_strong"]["models"]["M5_perbinflat3_freebta_noA2"]["dS8_sigma"],
    ]
    m4_vals = [
        -0.037,  # bin-varying b_TA is independent of A2
        d["fits"]["morph_oracle_a2"]["models"]["M4_perbinflat3_freebta"]["dS8_sigma"],
        d["fits"]["morph_ttt_modest"]["models"]["M4_perbinflat3_freebta"]["dS8_sigma"],
        d["fits"]["morph_ttt_strong"]["models"]["M4_perbinflat3_freebta"]["dS8_sigma"],
    ]

    y = np.arange(len(labels))
    ax2.axvline(0.1, color=RED, lw=1.2, ls="--", label=r"$\pm 0.1\sigma$ threshold")
    ax2.axvline(-0.1, color=RED, lw=1.2, ls="--")
    ax2.axvline(0.0, color=QUIET, lw=0.8)
    ax2.barh(y - 0.16, m5_vals, height=0.30, color=AMBER, label=r"Headline ($A_2 = 0$)")
    ax2.barh(y + 0.16, m4_vals, height=0.30, color=TEAL, label=r"Full TATT (free $A_2, \eta_2$)")
    for i, v in enumerate(m5_vals):
        x_txt = v + 0.015 if v >= 0 else v - 0.015
        ha = "left" if v >= 0 else "right"
        ax2.text(x_txt, i - 0.16, f"{v:+.3f}σ", va="center", ha=ha, fontsize=8.8, color=INK)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlabel(r"Noiseless $S_8$ bias $\Delta S_8 / \sigma(S_8)$")
    ax2.set_title("UNIONS 3x2pt noiseless $S_8$ test", fontsize=11, loc="left")
    ax2.set_xlim(-0.22, 0.82)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax2.grid(True, axis="x", color=GRID, lw=0.6)

    fig.tight_layout()
    fig.savefig(WORK / "fig2_unions_3x2pt.png", dpi=170)
    plt.close(fig)


def make_fig3_small_box_fnl():
    d = json.loads((WORK / "small_box_fnl_response.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    seeds = np.arange(1, d["n_seeds"] + 1)

    # Left panel: Halo shape response R_P and spin/disc response R_P^disc across 6 matched seeds
    ax1.axhline(0.0, color=QUIET, lw=0.8, ls="--")
    rp = d["R_P_halo"]["seeds"]
    rpd = d["R_P_disc"]["seeds"]
    ax1.plot(seeds, rp, "o-", color=RED, lw=1.4, ms=6, label=rf"Halo $R_P = {d['R_P_halo']['mean']:+.4f} \pm {d['R_P_halo']['se']:.4f}$ ($-7.8\sigma$)")
    ax1.axhspan(d["R_P_halo"]["mean"] - d["R_P_halo"]["se"], d["R_P_halo"]["mean"] + d["R_P_halo"]["se"], color=RED, alpha=0.14)
    ax1.plot(seeds, rpd, "s--", color=BLUE, lw=1.3, ms=5.5, label=rf"Disc spin $R_P^{{\rm disc}} = {d['R_P_disc']['mean']:+.4f} \pm {d['R_P_disc']['se']:.4f}$")
    ax1.axhspan(d["R_P_disc"]["mean"] - d["R_P_disc"]["se"], d["R_P_disc"]["mean"] + d["R_P_disc"]["se"], color=BLUE, alpha=0.12)
    ax1.set_xticks(seeds)
    ax1.set_xlabel("Matched-seed realisation")
    ax1.set_ylabel("Shape response to anisotropic $P_{\\rm init}(k)$")
    ax1.set_title(r"Small-box ($64^3$, 160 Mpc) shape responses", fontsize=11, loc="left")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax1.set_ylim(-0.045, 0.060)
    ax1.grid(True, color=GRID, lw=0.6)

    # Right panel: Linear count null (d ln n / d alpha) and mixed count response R_c^mix
    ax2.axhline(0.0, color=QUIET, lw=0.8, ls="--")
    nlin = d["count_linear_null"]["seeds"]
    rcm = d["count_mixed_Rc"]["seeds"]
    ax2.plot(seeds, nlin, "o-", color=QUIET, lw=1.4, ms=6, label=rf"Linear null $\partial\ln n/\partial\alpha = {d['count_linear_null']['mean']:+.3f} \pm {d['count_linear_null']['se']:.3f}$")
    ax2.plot(seeds, rcm, "D-", color=TEAL, lw=1.5, ms=5.5, label=rf"Kinematic dry-run $R_c^{{\rm kin}} = {d['count_mixed_Rc']['mean']:+.2f} \pm {d['count_mixed_Rc']['se']:.2f}$")
    ax2.axhspan(d["count_mixed_Rc"]["mean"] - d["count_mixed_Rc"]["se"], d["count_mixed_Rc"]["mean"] + d["count_mixed_Rc"]["se"], color=TEAL, alpha=0.14)
    ax2.set_xticks(seeds)
    ax2.set_xlabel("Matched-seed realisation")
    ax2.set_ylabel("Halo count response")
    ax2.set_title(r"Linear count null & mixed ($\alpha \times K$) count response", fontsize=11, loc="left")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax2.grid(True, color=GRID, lw=0.6)

    fig.tight_layout()
    fig.savefig(WORK / "fig3_small_box_fnl.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_lsx_recovery()
    make_fig2_unions_3x2pt()
    make_fig3_small_box_fnl()
    print("Generated all 3 figures in", WORK)
