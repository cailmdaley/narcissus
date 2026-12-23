"""Accuracy against wall time of the angular-power-spectrum codes, from `bench_spectra.py`.

Reads `validation/results/landscape/spectra.json` and writes `docs/figures/spectra_landscape.png`.

    python validation/plot_spectra.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "validation" / "results"
FIGURES = ROOT / "docs" / "figures"
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))


def plot_landscape() -> None:
    rows = json.loads((RESULTS / "landscape" / "spectra.json").read_text())
    n5k = [r for r in rows if r["problem"].startswith("N5K")]
    families = ["narcissus", "CCL", "jax-cosmo", "pylevin", "LimberJack", "N5K FKEM entry", "N5K Levin entry", "N5K MATTER entry"]
    colours = [f"C{i}" for i in range(6)] + ["#0c121b", "#8a8f98"]
    colour = lambda code: colours[next(i for i, f in enumerate(families) if code.startswith(f))]
    marker = lambda hw: "s" if "GPU" in hw else ("o" if hw.endswith(" 1 cores") else "^")
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    labels = {}
    for r in n5k:
        if r["metric"] != "wall_time_data_vector":
            continue
        chi2 = [q["value"] for q in n5k if q["code"] == r["code"] and q["hardware"] == r["hardware"] and q["metric"] == "n5k_spurious_chi2"][0]
        exact = "non-Limber" in r["code"] or "FKEM" in r["code"] or "entry" in r["code"]
        ax.plot(chi2, r["value"], marker(r["hardware"]), ms=6, mec=colour(r["code"]), mfc=colour(r["code"]) if exact else "none")
        if exact:
            label = r["code"].split(" (")[1].rstrip(")").replace("non-Limber below ell", "exact below").replace("precompute_splines", "splines")
            key = (colour(r["code"]), r["hardware"], round(chi2, 3), round(r["value"], 1))  # identical configurations share one label
            labels.setdefault(key, [chi2, r["value"], []])[2].append(label.replace("target ", ""))
    for (c, hw, x, _), (chi2, t, names) in labels.items():
        # the lower of two neighbouring points of one family is labelled below, on the side away from its other neighbours
        near = [v for k, v in labels.items() if k[:2] == (c, hw) and (v[0], v[1]) != (chi2, t) and 1 / 1.3 < v[0] / chi2 < 1.3]
        below = any(v[1] > t for v in near)
        left = below and any(v[0] > chi2 and v[1] < t for v in near)
        ax.annotate(", ".join(names), (chi2, t), xytext=((-5 if left else 5), (-9 if below else 3)), ha="right" if left else "left",
                    textcoords="offset points", fontsize=6, color="0.3")
    for f in families:
        ax.scatter([], [], color=colour(f), marker="o", label=f)
    for hw, m in [("1 core", "o"), ("8 cores", "^"), ("A100 1g.5gb slice", "s")]:
        ax.scatter([], [], color="0.5", marker=m, label=hw)
    ax.plot([], [], "o", mec="0.5", mfc="none", label="open: Limber only")
    ax.axvline(1.0, color="0.6", lw=0.8)
    ax.set(xscale="log", yscale="log", xlabel=r"N5K spurious $\Delta\chi^2$ (LSST Y10)", ylabel="wall time per data vector [s]")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.savefig(FIGURES / "spectra_landscape.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_landscape()
