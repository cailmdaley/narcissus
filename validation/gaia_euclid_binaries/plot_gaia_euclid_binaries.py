"""Build 3-panel summary figure for Gaia DR3 x Euclid Q1 EDF-N binary stars and low-|b| UNIONS shear bias."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

STYLE = Path("/Users/cm280186/Documents/work/narcissus-gaia-euclid-binaries/docs/assets/narcissus.mplstyle")
STATS_JSON = Path("/Users/cm280186/Documents/work/narcissus-gaia-euclid-binaries/validation/results/gaia_euclid_unsat_stats.json")
MCAL_JSON = Path("/Users/cm280186/Documents/work/narcissus-gaia-euclid-binaries/validation/results/gaia_euclid_metacal_bias.json")
OUT_PNG = Path("/Users/cm280186/Documents/work/narcissus-gaia-euclid-binaries/validation/gaia_euclid_binaries/gaia_euclid_binaries.png")


def main() -> None:
    if STYLE.exists():
        plt.style.use(STYLE)
    stats = json.loads(STATS_JSON.read_text())
    mcal = json.loads(MCAL_JSON.read_text())

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=180)
    plt.subplots_adjust(wspace=0.30, left=0.06, right=0.98, top=0.86, bottom=0.17)

    # --- Panel A: Real-sky binary separation distribution vs Narcissus 726e67d (+ shifted-sky null) ---
    ax = axes[0]
    sep_c = stats["sep_comparison"]
    labels = ["0.15–0.40″\n(sub-MER)", "0.40–0.60″", "0.60–1.00″", "1.00–1.50″", "1.50–3.00″"]
    real_vals = [sep_c["sub_mer_re08_pct"]] + [b["excess"] for b in sep_c["resolved_bins"]]
    narc_vals = [sep_c["narcissus_015_040_pct"]] + [b["narcissus"] for b in sep_c["resolved_bins"]]
    null_vals = [0.0] + [b["null"] for b in sep_c["resolved_bins"]]
    x = np.arange(len(labels))
    w = 0.34
    ax.bar(x - w / 2, real_vals, width=w, color="#1f5a99", label="Euclid Q1 EDF-N excess (3.77%)")
    ax.bar(x + w / 2, narc_vals, width=w, color="#d97724", alpha=0.88, label="Narcissus 726e67d (3.92%)")
    ax.plot(x[1:], null_vals[1:], "o--", color="#666666", lw=1.2, ms=4, label="+60″ shifted-sky null")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Fraction of stars (%)")
    ax.set_title("A. Real binary rate vs Narcissus (19 ≤ G < 21)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_ylim(0, 2.35)
    ax.text(0.03, 0.92, "MER blends <0.6″\ninto sub-MER bin", transform=ax.transAxes, fontsize=7.5, color="#333333", va="top")

    # --- Panel B: Gaia DR3 flag rates across real-sky populations (separating binaries vs <2" star-galaxy blends) ---
    ax = axes[1]
    pop_map = {p["name"]: p for p in stats["populations"]}
    sel_keys = [
        ("Clean single (re<0.05\", no nb<2\")", "Clean\nsingle"),
        ("<2\" star-galaxy blend", "<2″ star–gal\nblend"),
        ("Sub-MER: re 0.08-0.12\" (d~0.16-0.25\")", "Sub-MER\n0.16–0.25″"),
        ("Sub-MER: re 0.12-0.18\" (d~0.25-0.36\")", "Sub-MER\n0.25–0.36″"),
        ("VIS pair: 0.40-0.60\" (dmag<=3)", "VIS pair\n0.40–0.60″"),
        ("VIS pair: 0.60-1.00\" (dmag<=3)", "VIS pair\n0.60–1.00″"),
    ]
    xb = np.arange(len(sel_keys))
    wb = 0.25
    ca_v = [pop_map[k]["cut_a"] for k, _ in sel_keys]
    cc_v = [pop_map[k]["cut_c"] for k, _ in sel_keys]
    fmp_v = [pop_map[k]["fmp"] for k, _ in sel_keys]
    ax.bar(xb - wb, fmp_v, width=wb, color="#2b8a6e", label="ipd_frac_multi_peak > 2")
    ax.bar(xb, ca_v, width=wb, color="#1f5a99", label="Gaia Cut A (UNIONS)")
    ax.bar(xb + wb, cc_v, width=wb, color="#c43c35", alpha=0.88, label="Gaia Cut C")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in sel_keys], fontsize=7.8)
    ax.set_ylabel("Gaia DR3 flagged fraction (%)")
    ax.set_title("B. Gaia flags isolate binaries, not star–gal blends", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_ylim(0, 100)

    # --- Panel C: Predicted low-|b| (|b|=30 deg, EDF-N) UNIONS Delta m_star budget ---
    ax = axes[2]
    bb = mcal["bias_budget_e3"]
    regimes = [
        ("T_gt_0.2", "baseline", "T>0.2\nBaseline"),
        ("T_gt_0.2", "cutA", "T>0.2\n+Cut A"),
        ("T_gt_0.2", "cutC", "T>0.2\n+Cut C"),
        ("T_gt_0.2", "narcissus_726_optimistic", "T>0.2\nNarc 726"),
        ("T_gt_0.3", "baseline", "T>0.3\nBaseline"),
        ("T_gt_0.3", "cutC", "T>0.3\n+Cut C"),
    ]
    xc = np.arange(len(regimes))
    gaia_bin = np.array([-(bb[tk][rk]["low_b"]["dm_sub_gaia"] + bb[tk][rk]["low_b"]["dm_vis_gaia"]) for tk, rk, _ in regimes])
    faint_bin = np.array([-(bb[tk][rk]["low_b"]["dm_sub_faint"] + bb[tk][rk]["low_b"]["dm_vis_faint"]) for tk, rk, _ in regimes])
    sg_b = np.array([-bb[tk][rk]["low_b"]["dm_sg_gaia"] for tk, rk, _ in regimes])
    tot_b = np.array([-bb[tk][rk]["low_b"]["dm_total_e3"] for tk, rk, _ in regimes])

    ax.bar(xc, gaia_bin, width=0.58, color="#1f5a99", label="Gaia-range binaries (r = 18.5–21)")
    ax.bar(xc, faint_bin, bottom=gaia_bin, width=0.58, color="#c43c35", alpha=0.88, label="Beyond-Gaia binaries (r = 21–23)")
    ax.bar(xc, np.maximum(sg_b, 0), bottom=gaia_bin + faint_bin, width=0.58, color="#888888", label="<2″ star–galaxy blends")
    for i, t in enumerate(tot_b):
        ax.text(i, t + 0.08, f"−{t:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, _, lbl in regimes], fontsize=8.0)
    ax.set_ylabel(r"$-\Delta m_{\rm star}$ at $|b|=30^\circ$ ($\times 10^{-3}$)")
    ax.set_title("C. Low-|b| UNIONS shear bias budget (EDF-N)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")
    ax.set_ylim(0, 3.55)

    fig.suptitle(
        "Real-sky Euclid Q1 EDF-N (0.16″ VIS) × Gaia DR3: Unresolved Binaries, Veto Efficiency, and Low-|b| UNIONS Shear Bias",
        fontsize=11.5,
        fontweight="bold",
        y=0.97,
    )
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
