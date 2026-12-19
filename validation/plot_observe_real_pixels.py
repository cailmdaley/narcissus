"""Plot real-pixel oracle closure: SWarp + SExtractor vs `observe.emulated` and `python + sep`."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
plt.style.use(ROOT / "docs" / "assets" / "narcissus.mplstyle")


def main() -> None:
    data = json.loads((ROOT / "validation" / "results" / "observe_real_pixels.json").read_text())
    sw_emu = data["swarp_sex_vs_emulated"]
    sw_py = data["swarp_sex_vs_python_sep"]
    sr = data["shear_response"]["cuts"]

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3))

    # (a) Detection completeness vs true r-band magnitude
    ax = axes[0]
    edges = np.asarray(sw_emu["completeness"]["edges"])
    mids = 0.5 * (edges[:-1] + edges[1:])
    ax.plot(mids, sw_emu["completeness"]["oracle"], "o-", color="#008c99", label="SWarp + SExtractor")
    ax.plot(mids, sw_emu["completeness"]["emulated"], "s--", color="#d2691e", label="Emulated (fitted to SWarp+SEx)")
    ax.plot(mids, sw_py["completeness"]["emulated"], "^:", color="#3f4a9a", label="Python + SEP")
    ax.set_xlabel(r"True $r$-band magnitude [mag]")
    ax.set_ylabel("Detected fraction")
    ax.set_ylim(-0.03, 1.06)
    ax.set_title("(a) Completeness (3-exp dithered tiles)")
    ax.legend(loc="lower left", fontsize=8.5)
    cal = sw_emu["calibration"]
    ax.text(
        0.03, 0.30,
        f"AUC = {cal['auc']:.3f}\nECE = {cal['ece']:.3f}\n"
        rf"$\max|\Delta| = {sw_emu['completeness']['max_abs_diff']:.3f}$",
        transform=ax.transAxes, fontsize=8.5, color="#0c121b",
    )

    # (b) Shear & selection response across cuts (no refit)
    ax = axes[1]
    cut_keys = ["no_cut", "mag_lt_23p5", "mag_lt_22p5", "snr_gt_15"]
    cut_labels = ["No cut", r"$m < 23.5$", r"$m < 22.5$", r"$\mathrm{SNR} > 15$"]
    x = np.arange(len(cut_keys), dtype=float)
    off = 0.16

    for metric, marker, y_label in (
        ("R_gamma", "o", r"$R_\gamma$"),
        ("R_total", "s", r"$R_{\mathrm{total}}$"),
    ):
        sw_v = [sr[k][f"swarp_sex_{metric}"] for k in cut_keys]
        sw_e = [sr[k][f"swarp_sex_{metric}_err"] for k in cut_keys]
        em_v = [sr[k][f"emulated_{metric}"] for k in cut_keys]
        em_e = [sr[k][f"emulated_{metric}_err"] for k in cut_keys]
        py_v = [sr[k][f"python_sep_{metric}"] for k in cut_keys]
        py_e = [sr[k][f"python_sep_{metric}_err"] for k in cut_keys]
        lbl_sw = f"SWarp+SEx ({y_label})"
        lbl_em = f"Emulated ({y_label})"
        lbl_py = f"Python+SEP ({y_label})"
        ax.errorbar(x - off, sw_v, yerr=sw_e, fmt=marker, color="#008c99", label=lbl_sw)
        ax.errorbar(x, em_v, yerr=em_e, fmt=marker, mfc="white", color="#d2691e", label=lbl_em)
        ax.errorbar(x + off, py_v, yerr=py_e, fmt=marker, color="#3f4a9a", alpha=0.85, label=lbl_py)

    # Plot autodiff R_total ticks on top of emulated R_total
    ad_v = [sr[k]["emulated_R_total_autodiff"] for k in cut_keys]
    ax.plot(x, ad_v, "x", color="#9a3466", ms=6, mew=1.3, label=r"Autodiff $R_{\mathrm{total}}$")
    ax.set_xticks(x, cut_labels)
    ax.set_ylabel("Shear response")
    ax.set_ylim(0.785, 0.925)
    ax.set_title("(b) Shear response across cuts (no refit)")
    ax.legend(loc="lower center", ncol=2, fontsize=7.5, columnspacing=1.0, handletextpad=0.4)

    # (c) Residual 16–84% half-width: SWarp+SExtractor vs Emulated vs Python+SEP
    ax = axes[2]
    # Show selection response R_sel across cuts + residual width inset or direct comparison?
    # Cleanest: show R_sel across cuts on top half? Better: show residual widths cleanly as grouped bars!
    metrics = [
        ("mag", r"$\sigma_{68}(\Delta m)$ [mag]", 1.0),
        ("hlr", r"$\sigma_{68}(\Delta r_{1/2})$ [arcsec]", 1.0),
        ("snr", r"$\sigma_{68}(\mathrm{SNR}) / 100$", 0.01),
    ]
    xm = np.arange(len(metrics), dtype=float)
    w = 0.24
    sw_w = [sw_emu["residuals"][m]["oracle_width"] * s for m, _, s in metrics]
    em_w = [sw_emu["residuals"][m]["emulated_width"] * s for m, _, s in metrics]
    py_w = [sw_py["residuals"][m]["emulated_width"] * s for m, _, s in metrics]
    ax.bar(xm - w, sw_w, w, color="#008c99", label="SWarp + SExtractor")
    ax.bar(xm, em_w, w, color="#d2691e", label="Emulated")
    ax.bar(xm + w, py_w, w, color="#3f4a9a", label="Python + SEP")
    for xi, v1, v2, v3 in zip(xm, sw_w, em_w, py_w):
        ax.text(xi - w, v1 + 0.015, f"{v1:.2f}", ha="center", va="bottom", fontsize=7.5, color="#008c99")
        ax.text(xi, v2 + 0.015, f"{v2:.2f}", ha="center", va="bottom", fontsize=7.5, color="#d2691e")
        ax.text(xi + w, v3 + 0.015, f"{v3:.2f}", ha="center", va="bottom", fontsize=7.5, color="#3f4a9a")
    ax.set_xticks(xm, [lbl for _, lbl, _ in metrics])
    ax.set_ylabel("16–84% half-width")
    ax.set_ylim(0.0, 0.85)
    ax.set_title("(c) Photometry & size scatter (blended tiles)")
    ax.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    out_path = ROOT / "docs" / "figures" / "observe_real_pixels.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
