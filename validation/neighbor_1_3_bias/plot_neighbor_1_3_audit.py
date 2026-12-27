"""Three-panel figure for the 1-3" neighbor shear bias and Poisson noise audit."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

STYLE = Path(__file__).resolve().parents[2] / "docs/assets/narcissus.mplstyle"
if STYLE.exists():
    plt.style.use(STYLE)


def main():
    res_dir = Path(__file__).resolve().parents[1] / "results"
    d = json.loads((res_dir / "neighbor_1_3_bias.json").read_text())
    g = json.loads((res_dir / "neighbor_1_3_synthetic_grid.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), constrained_layout=True)

    # Panel A: Synthetic pair curve m(d) — exact <1" (-) -> 1-2" (+) uberseg sign flip
    ax = axes[0]
    seps = sorted(float(k) for k in g.keys())
    # Skip the 1.35" mixed-deblending singularity point in the line plot and mark deblend cliff
    seps_clean = [s for s in seps if abs(s - 1.35) > 0.01]
    u_ub = [g[str(s)]["unsh_ub"]["m_1e3"] for s in seps_clean]
    u_no = [g[str(s)]["unsh_no"]["m_1e3"] for s in seps_clean]
    c_ub = [g[str(s)]["cosh_ub"]["m_1e3"] for s in seps_clean]
    c_no = [g[str(s)]["cosh_no"]["m_1e3"] for s in seps_clean]

    ax.axhline(0.0, color="0.5", lw=0.8, ls="--")
    ax.axvline(1.35, color="#b7950b", lw=1.0, ls=":", alpha=0.9, label="Deblend cliff (~1.35\")")
    ax.plot(seps_clean, u_ub, "o-", color="#1b4f72", lw=1.8, ms=5.5, label="Unsheared pos + uberseg")
    ax.plot(seps_clean, u_no, "s--", color="#c0392b", lw=1.5, ms=5.0, label="Unsheared pos, no uberseg")
    ax.plot(seps_clean, c_ub, "^-", color="#1e8449", lw=1.4, ms=5.0, alpha=0.85, label="Co-sheared + uberseg")
    ax.plot(seps_clean, c_no, "d:", color="#7d3c98", lw=1.2, ms=4.5, alpha=0.85, label="Co-sheared, no uberseg")
    ax.annotate("+99", xy=(1.65, 99.3), xytext=(1.95, 130), fontsize=8.5, color="#1b4f72",
                arrowprops=dict(arrowstyle="->", color="#1b4f72", lw=0.9))
    ax.annotate("-708", xy=(1.65, -708.1), xytext=(2.15, -670), fontsize=8.5, color="#c0392b",
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9))
    ax.set_xlabel("Pair separation $d$ (arcsec)")
    ax.set_ylabel(r"Multiplicative bias $m$ ($\times 10^{-3}$)")
    ax.set_title("A. Unsheared sign flip: uberseg wing recession")
    ax.set_ylim(-800, 190)
    ax.set_xlim(0.45, 4.7)
    ax.legend(frameon=False, fontsize=7.8, loc="lower right")

    # Panel B: Real Euclid Q1 EDF-N co-sheared pairs vs Narcissus half-1
    ax = axes[1]
    bins = ["lt1", "1_1p5", "1p5_2", "2_3", "3_4", "iso_faint"]
    labels = ["<1\"", "1-1.5\"", "1.5-2\"", "2-3\"", "3-4\"", ">5\"\n(iso)"]
    x = np.arange(len(bins))
    cail_m = np.array([-2.0, 21.0, 10.0, 7.0, 2.0, 1.0])
    cail_se = np.array([4.0, 7.0, 5.0, 3.0, 3.0, 1.9])

    ax.axhline(0.0, color="0.5", lw=0.8, ls="--")
    ax.axvspan(0.55, 3.45, color="#fef5e7", alpha=0.85, zorder=0, label="Half-1 excess (1-3\")")
    ax.errorbar(x - 0.22, cail_m, yerr=cail_se, fmt="D", color="#111111", ms=5.5, capsize=3, zorder=5,
                label="Narcissus half-1 (r-alone)")
    for offset, grp, key, subk, col, mk, lbl in [
        (-0.07, "suite1", "cosheared_big", "matched_u", "#2874a6", "o", "Q1 co-sheared + uberseg"),
        (+0.07, "suite1", "cosheared_noseg", "matched_u", "#1e8449", "^", "Q1 co-sheared, no uberseg"),
        (+0.22, "suite2", "noisy_gauss_big", "matched_w", "#d35400", "s", "Q1 paired-noise (fixnoise)"),
    ]:
        ym = [d[grp][key][subk][b]["m_1e3"] for b in bins]
        ye = [d[grp][key][subk][b]["se_m_1e3"] for b in bins]
        ax.errorbar(x + offset, ym, yerr=ye, fmt=mk, color=col, ms=4.8, capsize=2.5, label=lbl)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"Multiplicative bias $m$ ($\times 10^{-3}$)")
    ax.set_title("B. Real Euclid Q1 co-sheared vs half-1")
    ax.set_ylim(-95, 115)
    ax.legend(frameon=False, fontsize=7.6, loc="upper right")

    # Panel C: Paired differential checks (51x51 stamp, 4" FoF boundary, Poisson photon noise)
    ax = axes[2]
    bins_c = ["1_1p5", "1p5_2", "2_3", "3_4", "iso_bright", "iso_faint"]
    labels_c = ["1-1.5\"", "1.5-2\"", "2-3\"", "3-4\"", "Iso\nr<21.5", "Iso\nr>=21.5"]
    xc = np.arange(len(bins_c))
    ax.axhline(0.0, color="0.5", lw=0.8, ls="--")

    for offset, grp, key, col, mk, lbl in [
        (-0.18, "suite1_paired_diffs", "stamp51_minus_big", "#1e8449", "^", "51x51 - 101x101 (noiseless)"),
        (0.0, "suite1_paired_diffs", "fof4_minus_big", "#7d3c98", "v", "FoF 4\" boundary - all co-sheared"),
        (+0.18, "suite2_paired_diffs", "poisson_minus_gauss", "#c0392b", "o", "Poisson - Gaussian (fixnoise)"),
    ]:
        ym = [d[grp][key][b]["dm_1e3"] for b in bins_c]
        ye = [d[grp][key][b]["se_dm_1e3"] for b in bins_c]
        ax.errorbar(xc + offset, ym, yerr=ye, fmt=mk, color=col, ms=5.0, capsize=2.5, label=lbl)

    ax.set_xticks(xc)
    ax.set_xticklabels(labels_c)
    ax.set_ylabel(r"Paired $\Delta m$ ($\times 10^{-3}$)")
    ax.set_title("C. Differential tests (stamp, 4\" FoF, Poisson)")
    ax.set_ylim(-145, 75)
    ax.legend(frameon=False, fontsize=7.8, loc="lower left")

    out_png = Path(__file__).resolve().parent / "neighbor_1_3_bias.png"
    fig.savefig(out_png, dpi=180)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
