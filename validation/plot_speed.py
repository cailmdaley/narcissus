"""Plot the accuracy of the fast modes from validation/results/speed_validation.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "validation" / "results"
PLOTS = ROOT / "docs" / "figures"
PLOTS.mkdir(parents=True, exist_ok=True)

plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))


def plot_validation_accuracy() -> None:
    """Figure 4: HEALPix kappa_to_shear accuracy vs nside + GL aliasing spectrum ratio at nside=1024."""
    val = json.loads((RESULTS / "speed_validation.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))

    # Left panel: kappa_to_shear RMS relative error vs exact bandlimited truth
    nsides = [64, 256, 1024]
    acc = val["kappa_to_shear_accuracy"]
    methods = [
        ("uniform_niter0", "HPX uniform niter=0 (1 SHT)", "0.6", "o", ":"),
        ("pixel_niter0", "HPX pixel niter=0 / GLASS (1 SHT)", "C1", "s", "--"),
        ("uniform_niter3", "HPX uniform niter=3 (7 SHTs)", "C4", "D", "--"),
        ("pixel_niter1", "HPX pixel niter=1 default (3 SHTs)", "C0", "^", "-"),
        ("pixel_niter2", "HPX pixel niter=2 (5 SHTs)", "C2", "v", ":"),
        ("gl_exact_1pass", "GL exact analysis_2d (1 SHT)", "C3", "*", "-"),
    ]
    for key, lbl, clr, mk, ls in methods:
        ys = [acc[str(ns)][key]["rel_rms"] for ns in nsides]
        ax1.plot(nsides, ys, marker=mk, linestyle=ls, color=clr, linewidth=2.0, markersize=7, label=lbl)
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(nsides)
    ax1.set_xticklabels([str(ns) for ns in nsides])
    ax1.set_xlabel(r"HEALPix $N_{\rm side}$ ($\ell_{\max} = 2 N_{\rm side}$)")
    ax1.set_ylabel("Shear relative RMS error vs exact truth")
    ax1.set_title(r"$\kappa \to \gamma$ quadrature error")
    ax1.legend(loc="center left", bbox_to_anchor=(0.02, 0.44))

    # Right panel: Binned C_ell^{kk} ratio vs HEALPix at nside=1024 (showing GL aliasing & oversample=1.25)
    sp = val["spectra_and_skewness"]["1024"]
    curves = sp["cl_kk_curves"]
    lmax = sp["lmax"]
    ell = np.arange(lmax + 1)
    edges = np.linspace(20, lmax + 1, 36)

    def _binned_ratio(num, den):
        cx, cy = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (ell >= lo) & (ell < hi)
            if np.any(m):
                w = 2 * ell[m] + 1
                cx.append(np.sum(w * ell[m]) / np.sum(w))
                cy.append(np.sum(w * num[m]) / np.sum(w * den[m]))
        return np.array(cx), np.array(cy)

    ref = np.array(curves["hpx_f64"])
    for key, lbl, clr, mk in [
        ("gl_f64", "GL 1.0x (f64) / HPX (f64)", "C1", "o"),
        ("gl125_f64", "GL 1.25x (f64) / HPX (f64)", "C3", "^"),
        ("gl_f32", "GL 1.0x (f32) / HPX (f64)", "C5", "x"),
    ]:
        cx, cy = _binned_ratio(np.array(curves[key]), ref)
        ax2.plot(cx, (cy - 1.0) * 100.0, marker=mk, markersize=4.5, linewidth=1.7, color=clr, label=lbl)
    ax2.axhline(0.0, color="0.3", linestyle="--", linewidth=1.0)
    ax2.axhspan(-0.1, 0.1, color="0.5", alpha=0.12, label="±0.1% band")
    ax2.set_xlabel(r"Multipole $\ell$")
    ax2.set_ylabel(r"Relative $C_\ell^{\kappa\kappa}$ difference vs HEALPix (%)")
    ax2.set_title(r"Convergence spectrum against HEALPix, $N_{\rm side}=1024$")
    ax2.set_xlim(0, lmax)
    ax2.legend(loc="upper left")

    fig.tight_layout()
    out = PLOTS / "speed_validation_accuracy.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    plot_validation_accuracy()
