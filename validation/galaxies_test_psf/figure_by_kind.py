"""Galaxies minus stars, for each kind of galaxy. usage: figure_by_kind.py OUT.png LABEL=by_kind.json ..."""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS, MARKS = ("#1f5fa8", "#c8641b", "#4b8b3b"), ("o", "s", "D")
TITLES = {
    "leak shape": "Leakage, shape\n(share of the PSF's ellipticity)",
    "leak size": "Leakage, size\n(share of the PSF's relative area)",
    "error shape": "PSF model error, shape\n(excess over what stars see)",
    "error size": "PSF model error, size\n(excess over what stars see)",
}
LABELS = {
    "brightness (VIS)": ("VIS 20 to 22", "VIS 22 to 23", "VIS 23 to 24"),
    "size (arcsec)": ('smaller than 0.35"', '0.35 to 0.6"', 'larger than 0.6"'),
    "color (VIS - H)": ("blue", "middle color", "red"),
    "concentration (Sersic n)": ("n below 1", "n 1 to 2.5", "n above 2.5"),
    "neighbor (arcsec)": ('neighbor 1.2 to 2.5"', 'neighbor 2.5 to 4"', 'neighbor beyond 4"'),
}


def main(out, *args):
    sets = [(a.split("=")[0], json.load(open(a.split("=")[1]))) for a in args]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 4, figsize=(15, 8), sharey=True)
    names = list(sets[0][1]["leak shape"]["kinds"])
    labels = ["all galaxies"] + [v for k in LABELS.values() for v in k]
    y = np.array([0.0] + [1.6 + 3.6 * i + q for i in range(len(LABELS)) for q in range(3)])
    for ax, (number, title) in zip(axes, TITLES.items()):
        ax.axvline(0, color="0.3", lw=1)
        for j, (label, r) in enumerate(sets):
            v = np.array([r[number]["kinds"][n][:2] for n in names])
            ax.errorbar(v[:, 0], y + 0.24 * (j - (len(sets) - 1) / 2), xerr=v[:, 1], fmt=MARKS[j], ms=5, lw=1.6, color=COLORS[j], mfc=COLORS[j] if j else "white", label=label)
        ax.set_title(title, fontsize=11.5)
        ax.set_xlim(-0.42, 0.42)
        ax.set_xlabel("galaxies minus stars")
        ax.grid(axis="x", color="0.92")
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(sets), frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:])
