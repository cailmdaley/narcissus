"""Plot the 3-panel figure for the point-source metacalibration response study.

Panel A: Isolated stars (exact PSF, +2%/+5% PSF area mismatch, 9 mas jitter,
         3.5% extended aureole) — noiseless R_gamma vs noisy R_tot (T/T_PSF > 0.2).
Panel B: Unresolved binary stars (d = 0.15"-0.40", q = 1.0 & 0.3) — R_gamma,
         R_S, and R_tot = R_gamma + R_S at T/T_PSF > 0.2 vs > 0.3, showing the
         boundary selection-response amplification.
Panel C: Real Euclid Q1 EDF-N star-galaxy blends (<2.0") — R_gamma, R_tot, and
         true cosmic-shear response dg/dgamma (physical vs shape-only, with and
         without uberseg).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    style_path = root / "docs" / "assets" / "narcissus.mplstyle"
    if style_path.exists():
        plt.style.use(str(style_path))

    d1 = json.loads((root / "validation/results/star_metacal_response.json").read_text())
    d2 = json.loads((root / "validation/results/star_metacal_precision.json").read_text())

    r_gal = d1["exp4_euclid_galaxies_ref"]["cut_0p2"]["R_tot"]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), constrained_layout=True)

    # ------------------------------------------------------------------
    # Panel A: Isolated stars & PSF mismatch (noiseless vs noisy >0.2)
    # ------------------------------------------------------------------
    ax = axes[0]
    labels_a = ["Exact\nPSF", "+2% PSF\narea", "+5% PSF\narea", "9 mas\njitter", "3.5%\naureole"]
    x_a = np.arange(len(labels_a))
    nl = d1["noiseless_diagnostics"]["psf_mismatch"]
    nl_vals = [
        nl["exact"]["R_gamma"],
        nl["dT_plus_2p0pct"]["R_gamma"],
        nl["dT_plus_5p0pct"]["R_gamma"],
        nl["jitter_9mas"]["R_gamma"],
        nl["aureole_3p5pct"]["R_gamma"],
    ]
    hs = d2["highstat_isolated"]
    e2 = d1["exp2_psf_mismatch"]
    noisy_vals = [
        hs["iso_exact_10k"]["cut_0p2"]["R_tot"],
        hs["iso_dT2pct_10k"]["cut_0p2"]["R_tot"],
        hs["iso_dT5pct_10k"]["cut_0p2"]["R_tot"],
        e2["jitter_9mas"]["cut_0p2"]["R_tot"],
        e2["aureole_3p5pct"]["cut_0p2"]["R_tot"],
    ]
    noisy_errs = [
        hs["iso_exact_10k"]["cut_0p2"]["R_tot_err"],
        hs["iso_dT2pct_10k"]["cut_0p2"]["R_tot_err"],
        hs["iso_dT5pct_10k"]["cut_0p2"]["R_tot_err"],
        e2["jitter_9mas"]["cut_0p2"]["R_tot_err"],
        e2["aureole_3p5pct"]["cut_0p2"]["R_tot_err"],
    ]

    ax.axhline(0.0, color="0.35", lw=0.9, ls="--")
    ax.axhline(r_gal, color="#4c72b0", lw=0.9, ls=":", label=f"Ref. galaxies ($R={r_gal:.2f}$)")
    ax.scatter(x_a - 0.12, nl_vals, marker="D", s=45, color="#dd8452", zorder=4, label=r"Noiseless $R_\gamma$ (no cut)")
    ax.errorbar(
        x_a + 0.12,
        noisy_vals,
        yerr=noisy_errs,
        fmt="o",
        ms=6,
        color="#1f4e78",
        capsize=3,
        zorder=5,
        label=r"Noisy $R_{\rm tot}$ ($T/T_{\rm PSF}>0.2$)",
    )
    ax.set_xticks(x_a)
    ax.set_xticklabels(labels_a, fontsize=8.5)
    ax.set_ylabel("Metacalibration response $R$")
    ax.set_ylim(-0.55, 1.05)
    ax.set_title("A. Isolated stars & PSF mismatch", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.8, frameon=True)

    # ------------------------------------------------------------------
    # Panel B: Unresolved binary stars (q=1.0) vs separation d
    # ------------------------------------------------------------------
    ax = axes[1]
    seps = np.array([0.25, 0.30, 0.35, 0.40])
    b_entries_02 = [
        hs["bin_d0p25_q1p0_4k"]["cut_0p2"],
        hs["bin_d0p30_q1p0_4k"]["cut_0p2"],
        hs["bin_d0p35_q1p0_4k"]["cut_0p2"],
        d1["exp3_unresolved_binaries"]["d0p40_q1p0"]["cut_0p2"],
    ]
    b_entries_03 = [
        hs["bin_d0p25_q1p0_4k"]["cut_0p3"],
        hs["bin_d0p30_q1p0_4k"]["cut_0p3"],
        hs["bin_d0p35_q1p0_4k"]["cut_0p3"],
        d1["exp3_unresolved_binaries"]["d0p40_q1p0"]["cut_0p3"],
    ]

    ax.axhline(0.0, color="0.35", lw=0.9, ls="--")
    ax.axhline(r_gal, color="#4c72b0", lw=0.9, ls=":")
    ax.errorbar(
        seps,
        [e["R_tot"] for e in b_entries_02],
        yerr=[e["R_tot_err"] for e in b_entries_02],
        fmt="o-",
        color="#c44e52",
        lw=1.8,
        capsize=3,
        label=r"$R_{\rm tot}$ ($T/T_{\rm PSF}>0.2$)",
    )
    ax.errorbar(
        seps,
        [e["R_gamma"] for e in b_entries_02],
        yerr=[e["R_gamma_err"] for e in b_entries_02],
        fmt="s--",
        color="#dd8452",
        lw=1.3,
        capsize=3,
        label=r"$R_\gamma$ only ($>0.2$)",
    )
    ax.errorbar(
        seps + 0.004,
        [e["R_tot"] for e in b_entries_03],
        yerr=[e["R_tot_err"] for e in b_entries_03],
        fmt="^:",
        color="#2a7b5f",
        lw=1.5,
        capsize=3,
        label=r"$R_{\rm tot}$ ($T/T_{\rm PSF}>0.3$)",
    )
    # Annotate pass fractions at >0.2
    for s, e in zip(seps, b_entries_02):
        ax.annotate(
            f"{100*e['pass_frac']:.0f}%",
            (s, e["R_tot"] + e["R_tot_err"] + 0.07),
            ha="center",
            fontsize=8,
            color="#c44e52",
        )
    ax.set_xlabel("Binary separation $d$ [arcsec] ($q=1$)")
    ax.set_ylabel("Metacalibration response $R$")
    ax.set_xlim(0.22, 0.43)
    ax.set_ylim(-0.25, 2.75)
    ax.set_title("B. Unresolved binaries ($\\partial g/\\partial\\gamma = 0$)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)

    # ------------------------------------------------------------------
    # Panel C: Euclid Q1 star-galaxy blends (<2.0") — R_gamma vs dg/dgamma
    # ------------------------------------------------------------------
    ax = axes[2]
    nb_nl = d2["noiseless_blends"]
    nb_no = d2["noisy_blends"]
    cats = [
        "Noiseless\nno-uberseg\n(phys.)",
        "Noiseless\nuberseg\n(phys.)",
        "Noiseless\nuberseg\n(shape only)",
        "Noisy 4x\nno-uberseg\n(>0.3)",
        "Noisy 4x\nuberseg\n(>0.3)",
    ]
    x_c = np.arange(len(cats))
    rg_c = [
        nb_nl["nouberseg_phys"]["cut_0p2"]["R_gamma"],
        nb_nl["uberseg_phys"]["cut_0p2"]["R_gamma"],
        nb_nl["uberseg_shapeonly"]["cut_0p2"]["R_gamma"],
        nb_no["nouberseg_phys"]["cut_0p3"]["R_gamma"],
        nb_no["uberseg_phys"]["cut_0p3"]["R_gamma"],
    ]
    dg_c = [
        nb_nl["nouberseg_phys"]["cut_0p2"]["dg_dgamma_shared"],
        nb_nl["uberseg_phys"]["cut_0p2"]["dg_dgamma_shared"],
        nb_nl["uberseg_shapeonly"]["cut_0p2"]["dg_dgamma_shared"],
        nb_no["nouberseg_phys"]["cut_0p3"]["dg_dgamma_shared"],
        nb_no["uberseg_phys"]["cut_0p3"]["dg_dgamma_shared"],
    ]
    dg_err = [
        nb_nl["nouberseg_phys"]["cut_0p2"]["dg_dgamma_shared_err"],
        nb_nl["uberseg_phys"]["cut_0p2"]["dg_dgamma_shared_err"],
        nb_nl["uberseg_shapeonly"]["cut_0p2"]["dg_dgamma_shared_err"],
        nb_no["nouberseg_phys"]["cut_0p3"]["dg_dgamma_shared_err"],
        nb_no["uberseg_phys"]["cut_0p3"]["dg_dgamma_shared_err"],
    ]

    ax.axhline(0.0, color="0.35", lw=0.9, ls="--")
    w = 0.34
    ax.bar(x_c - w / 2, rg_c, width=w, color="#4c72b0", alpha=0.85, label=r"Metacal $R_\gamma$")
    ax.bar(
        x_c + w / 2,
        dg_c,
        width=w,
        yerr=dg_err,
        capsize=3,
        color="#55a868",
        alpha=0.85,
        label=r"True $\partial g/\partial\gamma_{\rm bg}$ (shared)",
    )
    ax.set_xticks(x_c)
    ax.set_xticklabels(cats, fontsize=7.6)
    ax.set_ylabel("Response")
    ax.set_ylim(-0.65, 1.15)
    ax.set_title(r"C. Euclid Q1 star-galaxy blends ($<2''$)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.8, frameon=True)

    out_fig = root / "validation/star_metacal_response/star_metacal_response.png"
    fig.savefig(out_fig, dpi=180)
    print(f"Saved {out_fig}")


if __name__ == "__main__":
    main()
