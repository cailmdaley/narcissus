"""Plot summary figure for multi-band metadetection search-PSF errors (Rows 2 & 3)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path("/Users/cm280186/Documents/work/narcissus-search-psf-errors")
    style = root / "docs/assets/narcissus.mplstyle"
    if style.exists():
        plt.style.use(str(style))

    d = json.load(open(root / "validation/results/multiband_search_psf_errors.json"))
    f_12 = d["q1_counts"]["f_1_2"]  # 0.07763

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), constrained_layout=True)

    # ------------------------------------------------------------------
    # Panel A: Row 3 Delta m on real Euclid Q1 1-2" pairs vs dT/T
    # ------------------------------------------------------------------
    ax = axes[0]
    dts = [-15, -7, 0, 7, 15]
    dt_keys = ["dt_-0.15", "dt_-0.07", "exact", "dt_+0.07", "dt_+0.15"]

    series = [
        ("rz_zerr", "r+z (REJECTED repaired)", "C0", "o", -0.6, False),
        ("rz_zerr", "r+z (CLIPPED drop-z)", "C0", "s", +0.6, True),
        ("rgz_zerr", "r+g+z (REJECTED repaired)", "C2", "^", -0.2, False),
        ("rg_gerr", "r+g (WHIGS g missing visit)", "C1", "D", +0.2, False),
    ]
    for cname, label, col, mk, xoff, is_drop in series:
        g = d["suite2a_q1_row3"][cname]["p1_2"]
        xs, ys, es = [], [], []
        for xv, k in zip(dts, dt_keys):
            kk = f"drop_{k}" if is_drop else k
            if kk not in g:
                continue
            if k == "exact":
                yv, ev = 0.0, 0.0
            else:
                yv, ev = g[kk]["dm_vs_base"], g[kk]["dm_err_vs_base"]
            xs.append(xv + xoff)
            ys.append(yv)
            es.append(ev)
        ls = "--" if is_drop else "-"
        mfc = "white" if is_drop else col
        ax.errorbar(xs, ys, yerr=es, fmt=mk + ls, color=col, mfc=mfc, ms=5.5, capsize=3, lw=1.3, label=label)

    ax.axhline(0.0, color="0.3", lw=0.9, ls=":")
    ax.axhspan(-1.0, 1.0, color="0.88", alpha=0.5, zorder=0, label=r"$\pm 1\times 10^{-3}$ per pair")
    ax.set_xlabel(r"Search-PSF area error $\Delta T/T_{\rm true}$ [%]")
    ax.set_ylabel(r"$\Delta m$ on 1–2$''$ pairs [$10^{-3}$]")
    ax.set_title("Row 3: Missing-visit search PSF area error\n(Euclid Q1 1–2$''$ pairs, 2,058 scenes/band)")
    ax.set_xlim(-19, 19)
    ax.set_ylim(-8.5, 4.5)
    ax.legend(fontsize=7.5, loc="lower left", frameon=True)

    # ------------------------------------------------------------------
    # Panel B: Search-level PSF leakage dc1 from de1 search PSF error
    # ------------------------------------------------------------------
    ax = axes[1]
    # Show alpha_search = dc1 / (e_true - e_search) = -dc1 / de1_search [10^-3]
    labels_b = [
        "r+z synth\n(0.8–2$''$)",
        "r+z rot45\n(0.8–2$''$)",
        "r+z Q1\n(repaired)",
        "r+z Q1\n(CLIPPED)",
        "r+g+z Q1\n(repaired)",
        "r+g Q1\n(WHIGS g)",
    ]
    vals_b = [
        -d["suite1_synth"]["rz"]["all_pairs"]["de1_+0.08"]["dc1_e4_vs_base"] * 1e-4 / 0.08 * 1e3,
        -d["suite1_synth"]["rz_rot45"]["all_pairs"]["de1_+0.08"]["dc1_e4_vs_base"] * 1e-4 / 0.08 * 1e3,
        -d["suite2a_q1_row3"]["rz_zerr"]["p1_2"]["de1_+0.06"]["dc1_e4_vs_base"] * 1e-4 / 0.06 * 1e3,
        -d["suite2a_q1_row3"]["rz_zerr"]["p1_2"]["drop_de1_+0.06"]["dc1_e4_vs_base"] * 1e-4 / 0.06 * 1e3,
        -d["suite2a_q1_row3"]["rgz_zerr"]["p1_2"]["de1_+0.06"]["dc1_e4_vs_base"] * 1e-4 / 0.06 * 1e3,
        -d["suite2a_q1_row3"]["rg_gerr"]["p1_2"]["de1_+0.06"]["dc1_e4_vs_base"] * 1e-4 / 0.06 * 1e3,
    ]
    errs_b = [
        d["suite1_synth"]["rz"]["all_pairs"]["de1_+0.08"]["dc1_err_e4_vs_base"] * 1e-4 / 0.08 * 1e3,
        d["suite1_synth"]["rz_rot45"]["all_pairs"]["de1_+0.08"]["dc1_err_e4_vs_base"] * 1e-4 / 0.08 * 1e3,
        d["suite2a_q1_row3"]["rz_zerr"]["p1_2"]["de1_+0.06"]["dc1_err_e4_vs_base"] * 1e-4 / 0.06 * 1e3,
        d["suite2a_q1_row3"]["rz_zerr"]["p1_2"]["drop_de1_+0.06"]["dc1_err_e4_vs_base"] * 1e-4 / 0.06 * 1e3,
        d["suite2a_q1_row3"]["rgz_zerr"]["p1_2"]["de1_+0.06"]["dc1_err_e4_vs_base"] * 1e-4 / 0.06 * 1e3,
        d["suite2a_q1_row3"]["rg_gerr"]["p1_2"]["de1_+0.06"]["dc1_err_e4_vs_base"] * 1e-4 / 0.06 * 1e3,
    ]
    cols_b = ["0.45", "0.6", "C0", "C0", "C2", "C1"]
    xb = np.arange(len(labels_b))
    bars = ax.bar(xb, vals_b, yerr=errs_b, color=cols_b, alpha=0.85, capsize=3, width=0.62)
    bars[3].set_hatch("//")
    bars[3].set_edgecolor("white")
    ax.axhline(0.0, color="0.3", lw=0.9, ls=":")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=7.5)
    ax.set_ylabel(r"$\alpha_{\rm search} = \Delta c_1 / (e_{\rm true}-e_{\rm search})$ [$10^{-3}$ / pair]")
    ax.set_title("Row 3: Search-only PSF leakage on blends\n(exact fit PSF; survey-wide $< 0.15\\times 10^{-3}$)")
    ax.text(
        0.97, 0.94,
        "Diluted by 7.8% pairs\n× 10% REJECTED:\n" + r"$\alpha_{\rm survey} \approx 0.1\times 10^{-3}$",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.9),
    )

    # ------------------------------------------------------------------
    # Panel C: Row 2 tightened (5,704 Q1 1-2" scenes) survey-wide budget
    # ------------------------------------------------------------------
    ax = axes[2]
    r2_rg = d["suite2b_q1_row2"]["rg"]
    r2_rgz = d["suite2b_q1_row2"]["rgz"]

    # Survey-wide 1-2" contribution = dm_pair * f_12 (7.76%)
    items = [
        ("Run 17 limit\n(r+g, 220 pairs)", +0.80, 0.80, "0.65", "o"),
        ("Row 2: r+g\n(5,704 scenes)", r2_rg["p1_2_all"]["achrom_search"]["dm_vs_base"] * f_12,
         r2_rg["p1_2_all"]["achrom_search"]["dm_err_vs_base"] * f_12, "C1", "D"),
        ("Row 2: r+g+z\n(5,704 scenes)", r2_rgz["p1_2_all"]["achrom_search"]["dm_vs_base"] * f_12,
         r2_rgz["p1_2_all"]["achrom_search"]["dm_err_vs_base"] * f_12, "C2", "^"),
        ("Row 3: r+z REJ\n(10%, -15% dT)", d["suite2a_q1_row3"]["rz_zerr"]["p1_2"]["dt_-0.15"]["dm_vs_base"] * f_12 * 0.10,
         d["suite2a_q1_row3"]["rz_zerr"]["p1_2"]["dt_-0.15"]["dm_err_vs_base"] * f_12 * 0.10, "C0", "o"),
        ("Row 3: r+z CLIP\n(3%, -15% dT)", d["suite2a_q1_row3"]["rz_zerr"]["p1_2"]["drop_dt_-0.15"]["dm_vs_base"] * f_12 * 0.03,
         d["suite2a_q1_row3"]["rz_zerr"]["p1_2"]["drop_dt_-0.15"]["dm_err_vs_base"] * f_12 * 0.03, "C0", "s"),
        ("Row 3: r+g WHIGS\n(13%, +15% dT)", d["suite2a_q1_row3"]["rg_gerr"]["p1_2"]["dt_+0.15"]["dm_vs_base"] * f_12 * 0.13,
         d["suite2a_q1_row3"]["rg_gerr"]["p1_2"]["dt_+0.15"]["dm_err_vs_base"] * f_12 * 0.13, "C3", "P"),
    ]
    yc = np.arange(len(items))
    for i, (lbl, val, err, col, mk) in enumerate(items):
        ax.errorbar(val, i, xerr=err, fmt=mk, color=col, ms=6.5, capsize=3.5, lw=1.6)
        ax.text(val + err + 0.06, i, f"{val:+.3f} ± {err:.3f}", va="center", ha="left", fontsize=7.5)

    ax.axvline(0.0, color="0.3", lw=0.9, ls=":")
    ax.axvspan(-0.5, 0.5, color="0.90", alpha=0.5, zorder=0)
    ax.set_yticks(yc)
    ax.set_yticklabels([it[0] for it in items], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel(r"Full-survey shear bias $\Delta m_{\rm survey}$ [$10^{-3}$]")
    ax.set_title("Rows 2 & 3 full-survey shear budget\n(all well below $1\\times 10^{-3}$)")
    ax.set_xlim(-0.4, 2.35)

    out_png = root / "validation/multiband_search_psf/multiband_search_psf_summary.png"
    fig.savefig(out_png, dpi=180)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
