"""Plot Narcissus PSF sky-floor calibration and calibrated benchmark headroom."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    plt.style.use(root / "docs/assets/narcissus.mplstyle")

    val36 = json.loads((root / "validation/results/psf_sky_floor_validation.json").read_text())["summary"]
    ladder = json.loads((root / "validation/results/psf_benchmark_ladder.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))

    # Panel 1: Per-CCD field left after static + LOO-CCD fp6, over fit noise (before vs after vs sky)
    ax = axes[0]
    labels = ["UNIONS sky\n(5.4M stars)", "Narcissus\nbefore\n(drift)", "Narcissus\ncalibrated\n(drift)"]
    left_over_fit = [49.72 / 7.35, 1.08, val36["left_over_fit"]]
    colors = ["#d2691e", "#8c96a0", "#008c99"]
    bars = ax.bar(range(3), left_over_fit, color=colors, width=0.58)
    ax.axhspan(6.8 - 1.5, 6.8 + 1.5, color="#d2691e", alpha=0.12, zorder=0)
    ax.axhline(6.8, color="#d2691e", ls="--", lw=1.0, zorder=1)
    for i, v in enumerate(left_over_fit):
        ax.text(i, v + 0.28, f"{v:.2f}×", ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Per-CCD residual / fit noise")
    ax.set_title("A. Unpredicted per-CCD field")
    ax.set_ylim(0, 9.6)

    # Panel 2: Next-exposure correlation at 2-4 min by Legendre degree 0/1/2
    ax = axes[1]
    x = np.arange(3)
    w = 0.25
    sky_tc = [0.20, 0.17, 0.09]
    old_tc = [0.51, 0.51, 0.51]  # mean reported across modes before calibration
    cal_tc = val36["tcorr_2_4m"]
    cal_se = val36["tcorr_2_4m_se"]
    ax.bar(x - w, sky_tc, width=w, color="#d2691e", label="UNIONS sky")
    ax.bar(x, old_tc, width=w, color="#8c96a0", label="Before")
    ax.bar(x + w, cal_tc, width=w, yerr=cal_se, color="#008c99", label="Calibrated", error_kw=dict(ecolor="#0c121b", lw=1.0))
    ax.set_xticks(x)
    ax.set_xticklabels(["deg 0", "deg 1", "deg 2"])
    ax.set_ylabel("2–4 min correlation")
    ax.set_title("B. Next-exposure persistence")
    ax.set_ylim(0, 0.72)
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel 3: Calibrated 36-CCD drift variance relative to pooled Wiener floor W_pool^2
    ax = axes[2]
    m36 = val36["models"]
    m_order = [
        ("fp6_gp8", "fp6+gp8", "#3f4a9a"),
        ("poly_ccd", "poly_ccd\n(unreg.)", "#8c96a0"),
        ("psfex_tuned", "psfex_tuned\n(rc.2-like)", "#008c99"),
        ("wiener_1exp", "oracle\nwiener_1exp", "#2f9450"),
        ("wiener_pooled", "oracle\nwiener_pool", "#2f9450"),
    ]
    ys = np.arange(len(m_order))[::-1]
    vals = [m36[k]["var_ratio_wp"] for k, _, _ in m_order]
    errs = [m36[k]["var_ratio_wp_se"] for k, _, _ in m_order]
    cols = [c for _, _, c in m_order]
    ax.barh(ys, vals, xerr=errs, height=0.58, color=cols, error_kw=dict(ecolor="#0c121b", lw=1.0))
    ax.axvline(1.0, color="#0c121b", ls="-", lw=1.0)
    ax.axvline(1.2, color="#d2691e", ls="--", lw=1.1)
    ax.text(1.23, 4.62, "+20% var", color="#d2691e", fontsize=8.5, va="center")
    for y_i, v, e in zip(ys, vals, errs):
        ax.text(v + e + 0.03, y_i, f"{v:.2f}×", va="center", fontsize=8.5)
    ax.set_yticks(ys)
    ax.set_yticklabels([lbl for _, lbl, _ in m_order], fontsize=8.5)
    ax.set_xlabel(r"Ellipticity error variance / $W_{\mathrm{pool}}^2$")
    ax.set_title("C. Headroom (36 CCDs, drift)")
    ax.set_xlim(0, 2.25)
    ax.set_ylim(-0.6, 4.95)

    fig.tight_layout()
    out_fig = root / "docs/figures/psf_sky_calibration.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=200)
    print(f"Saved -> {out_fig}")

    # Also save a second figure showing the full calibrated 7-level ladder variance ratio vs W_pool^2
    fig2, ax2 = plt.subplots(figsize=(8.2, 4.0))
    levels = [r["level"] for r in ladder["levels"]]
    lx = np.arange(len(levels))
    for key, label, col, marker in [
        ("poly_vs_wp", "poly_ccd (unregularized)", "#8c96a0", "s"),
        ("fp6_vs_wp", "fp6+gp8", "#3f4a9a", "^"),
        ("tuned_vs_wp", "psfex_tuned (rc.2-like)", "#008c99", "o"),
    ]:
        ym = [r[key]["mean_var_ratio"] for r in ladder["levels"]]
        ye = [r[key]["se_var_ratio"] for r in ladder["levels"]]
        ax2.errorbar(lx, ym, yerr=ye, marker=marker, color=col, label=label)
    # Realized oracle wiener_pooled^2 / W_pool^2
    wp_rat = [r["wiener_pooled_vs_bound"]["mean_ratio"] ** 2 for r in ladder["levels"]]
    ax2.plot(lx, wp_rat, "--", marker="d", color="#2f9450", label="oracle wiener_pooled")
    ax2.axhline(1.0, color="#0c121b", ls="-", lw=0.9)
    ax2.axhline(1.2, color="#d2691e", ls="--", lw=1.0, label="+20% variance above $W_{\\mathrm{pool}}^2$")
    ax2.set_xticks(lx)
    ax2.set_xticklabels(levels, rotation=15, ha="right")
    ax2.set_yscale("log")
    ax2.set_ylabel(r"Ellipticity error variance / $W_{\mathrm{pool}}^2$")
    ax2.set_title("Calibrated 7-level CRN benchmark ladder (N=16 keys, 200 s)")
    ax2.legend(loc="upper right", fontsize=8.5)
    fig2.tight_layout()
    out_fig2 = root / "docs/figures/psf_calibrated_ladder.png"
    fig2.savefig(out_fig2, dpi=200)
    print(f"Saved -> {out_fig2}")


if __name__ == "__main__":
    main()
