"""Figure of each redshift bin's response to shear in the other slices, from `slice_responses.py`'s output.

    slice_figure.py RESPONSES.npz OUT.png

One panel per bin inside the slice edges. Blue: the response to one sheared slice, from the close neighbors of the
bin's galaxies; gray: the same read from the bin directly. The bin's own slice is off the scale and written out."""
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from narcissus.images.five_band.truth import N_SLICES, SLICES

BLUE, GRAY, INK = "#2a78d6", "#9a9893", "#3d3d3a"
NAMES = [f"< {SLICES[0]:.2f}", *(f"{lo:.2f} to {hi:.2f}" for lo, hi in zip(SLICES, SLICES[1:])), f"> {SLICES[-1]:.2f}"]

if __name__ == "__main__":
    r = np.load(sys.argv[1])
    err = {k: np.sqrt((r[f"{k}_deviations"] ** 2).sum(0)) for k in ("table", "direct")}
    bins, x = range(1, N_SLICES - 1), np.arange(N_SLICES)
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRAY, "xtick.color": INK, "ytick.color": INK})
    fig, axes = plt.subplots(1, len(bins), figsize=(13, 4), sharey=True, layout="constrained")
    for i, ax in zip(bins, axes):
        other = x != i
        ax.axhline(0, color=GRAY, lw=0.8)
        ax.axvspan(i - 0.4, i + 0.4, color=GRAY, alpha=0.15, lw=0)
        ax.text(i, 0.97, f"own slice\n{r['direct'][i, i]:.3f} ± {err['direct'][i, i]:.3f}", transform=ax.get_xaxis_transform(), ha="center", va="top", rotation=90, fontsize=9)
        style = dict(lw=0, elinewidth=1.6, capsize=0)
        ax.errorbar(x[other] + 0.14, 1e3 * r["direct"][i, :N_SLICES][other], 1e3 * err["direct"][i, :N_SLICES][other], marker="s", ms=5, color=GRAY, label="read from the bin directly", **style)
        ax.errorbar(x[other] - 0.14, 1e3 * r["table"][i][other], 1e3 * err["table"][i][other], marker="o", ms=7, color=BLUE, label="from the bin's close neighbors", **style)
        ax.set_xticks(x, NAMES, rotation=45, ha="right")
        ax.set_title(f"bin {NAMES[i]}", loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("change of the bin's mean shear\nper unit shear of one slice (× 10⁻³)")
    fig.supxlabel("true-redshift slice that is sheared", fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper right", ncols=2, frameon=False)
    fig.savefig(sys.argv[2], dpi=160)
