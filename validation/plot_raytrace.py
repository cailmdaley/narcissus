"""Figures for the ray-tracing validation and landscape pages, from the JSON in validation/results/.

Reads validation/results/raytrace_trueframe.json, raytrace_theory.json and validation/results/landscape/raytrace.json; writes
docs/figures/raytrace_*.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
FIG = ROOT / "docs" / "figures"


def _centres(edges):
    e = np.asarray(edges, dtype=float)
    return np.sqrt(e[:-1] * e[1:])


def _stage4_sigma(cl, ell_edges, fsky, n_eff, sigma_e):
    """Fractional Gaussian error of a band power for one tomographic bin."""
    e = np.asarray(ell_edges, dtype=float)
    n_modes = fsky * (e[1:] ** 2 - e[:-1] ** 2)
    noise = sigma_e**2 / (n_eff * (180.0 * 60.0 / np.pi) ** 2)
    return np.sqrt(2.0 / n_modes) * (np.asarray(cl) + noise) / np.asarray(cl)


def _theory():
    path = ROOT / "validation" / "results" / "raytrace_theory.json"
    return json.loads(path.read_text()) if path.exists() else None


def plot_trueframe() -> None:
    """Born against full ray tracing through true-frame particle-mesh (and lognormal) shells."""
    rep = json.loads((ROOT / "validation" / "results" / "raytrace_trueframe.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    styles = {"pm_seed100": "-", "pm_seed101": "--", "lognormal_seed100": ":"}
    names = {"pm_seed100": "PM, seed 100", "pm_seed101": "PM, seed 101", "lognormal_seed100": "lognormal"}
    for name, r in rep.items():
        ell = _centres(r["ell_edges"])
        for zs, colour in (("zs16", "C0"), ("zs25", "C1")):
            src = r["sources"][zs]
            lab = f"{names.get(name, name)}, $z_s = {src['z_source']:.2f}$"
            axes[0].plot(ell, np.asarray(src["born_over_raytraced"]) - 1.0, ls=styles.get(name, "-"), color=colour, label=lab)
            axes[2].plot(ell, np.asarray(src["shearE_remapped_over_raytraced"]) - 1.0, ls=styles.get(name, "-"), color=colour, label=lab)
            one = src.get("noisy_2arcmin", {})
            if zs == "zs25" and "pdf_delta_over_sigma" in one:
                nu = np.linspace(-4.0, 6.0, 21)
                axes[1].plot(0.5 * (nu[1:] + nu[:-1]), one["pdf_delta_over_sigma"], ls=styles.get(name, "-"), color="C0",
                             marker="o", ms=3, label=f"{names.get(name, name)}: PDF")
                axes[1].plot(0.5 * (nu[1:] + nu[:-1]), one["peaks_delta_over_sigma"], ls=styles.get(name, "-"), color="C3",
                             marker="s", ms=3, label=f"{names.get(name, name)}: peaks")
    axes[0].axhline(0, color="0.5", lw=0.5)
    axes[0].set_xscale("log")
    axes[0].set_xlim(20, 3000)  # the traced planes are band-limited at l = 4096
    axes[0].set_xlabel(r"multipole $\ell$")
    axes[0].set_ylabel(r"$C_\ell^{\kappa\kappa,\rm Born} / C_\ell^{\kappa\kappa,\rm ray\ traced} - 1$")
    axes[0].set_title("convergence power", fontsize="medium")
    axes[1].axhspan(-1, 1, color="0.9", lw=0)
    axes[1].axhline(0, color="0.5", lw=0.5)
    axes[1].set_xlabel(r"$\nu = \kappa / \sigma_\kappa$")
    axes[1].set_ylabel("Born minus ray traced [Stage-IV $\\sigma$ per bin]")
    axes[1].set_title("$z_s = 2.05$, 2 arcmin, shape noise", fontsize="medium")
    axes[2].axhline(0, color="0.5", lw=0.5)
    axes[2].set_xscale("log")
    axes[2].set_xlim(20, 2500)
    axes[2].set_xlabel(r"multipole $\ell$")
    axes[2].set_ylabel(r"$C_\ell^{EE} / C_\ell^{EE,\rm ray\ traced} - 1$")
    axes[2].set_title("unlensed-position shear moved to observed positions", fontsize="medium")
    for ax in axes:
        ax.legend(fontsize="xx-small")
    fig.savefig(FIG / "raytrace_trueframe.png", dpi=150)
    plt.close(fig)


LANDSCAPE = {  # code: (label, family)
    "narcissus_rt": ("narcissus ray tracing", "ray tracing"),
    "dorian_nufft": ("Dorian ray tracing, exact fields", "ray tracing"),
    "dorian_bilinear": ("Dorian ray tracing, bilinear fields", "ray tracing"),
    "narcissus_born": ("narcissus Born, plane centres", "Born, plane centres"),
    "jaxfli_born_midpoint": ("jax-fli Born, plane centres", "Born, plane centres"),
    "bornraytrace": ("BornRaytrace Born, plane centres", "Born, plane centres"),
    "glass_born": ("GLASS Born recurrence", "Born, plane centres"),
    "narcissus_born_quad": ("narcissus Born, 16-node cells", "Born, cells integrated"),
    "jaxfli_born_gl": ("jax-fli Born, 16-node cells", "Born, cells integrated"),
    "ufalcon": ("UFalcon Born, exact cell integral", "Born, cells integrated"),
}
# One colour per code from the style's six-colour cycle; markers tell a code's variants apart.
CODE_COLOUR = {"narcissus": "C0", "dorian": "C1", "jaxfli": "C2", "bornraytrace": "C3", "glass": "C4", "ufalcon": "C5"}
MARKERS = "osD^v<>ph*"


def plot_landscape() -> None:
    rows = json.loads((ROOT / "validation" / "results" / "landscape" / "raytrace.json").read_text())
    rows = [r for r in rows if r["problem"].endswith("nside 2048") and r["code"] in LANDSCAPE]
    codes = list(dict.fromkeys(r["code"] for r in rows))
    value = lambda c, m: next((r["value"] for r in rows if r["code"] == c and r["metric"] == m), np.nan)
    bands = ("100_1000", "1000_2000", "2000_3000")
    centres = np.array([np.sqrt(100 * 1000), np.sqrt(1000 * 2000), np.sqrt(2000 * 3000)])
    colour = {c: CODE_COLOUR[c.split("_")[0]] for c in LANDSCAPE}
    fig = plt.figure(figsize=(13, 5.6))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1, 1.4])
    bars = fig.add_subplot(grid[:, 0])
    order = sorted(codes, key=lambda c: value(c, "wall_time"))
    bars.barh(range(len(order)), [value(c, "wall_time") for c in order], color=[colour[c] for c in order])
    bars.set_yticks(range(len(order)), [LANDSCAPE[c][0] for c in order], fontsize="small")
    bars.set_xscale("log")
    bars.set_xlabel("wall time [s]")
    bars.set_title("one source plane, 16 shells, nside 2048, 32 threads", fontsize="medium")
    full, zoom = fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
    others = [c for c in codes if c != "narcissus_rt"]
    for i, c in enumerate(others):
        ratio = np.array([value(c, f"cl_ratio_vs_narcissus_rt_{b}") for b in bands]) - 1.0
        jitter = 1.0 + 0.02 * (i - len(others) / 2)  # side by side, so codes that agree stay visible
        for ax in (full, zoom):
            ax.plot(centres * jitter, ratio, ls="-" if LANDSCAPE[c][1] == "ray tracing" else ":",
                    marker=MARKERS[i % len(MARKERS)], ms=5, color=colour[c], label=LANDSCAPE[c][0])
    for ax in (full, zoom):
        ax.axhline(0, color="0.5", lw=0.5)
        ax.set_xscale("log")
    zoom.set_ylim(-0.0035, 0.0006)
    full.set_title("convergence power over narcissus ray tracing, minus 1", fontsize="medium")
    zoom.set_xlabel(r"multipole $\ell$ (centre of the band)")
    zoom.set_ylabel("same, magnified")
    full.legend(fontsize="xx-small", ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "raytrace_landscape.png", dpi=150)
    plt.close(fig)


def main() -> None:
    for f in (plot_trueframe, plot_landscape):
        try:
            f()
        except FileNotFoundError as err:
            print(f"{f.__name__}: skipped, {err.filename} missing")


if __name__ == "__main__":
    main()
