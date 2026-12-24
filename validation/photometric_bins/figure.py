"""The bias of the four bins and its parts, for simulated and for real galaxies: figure.py REAL.json BINS.json OTHER_NOISE.json OUT.png"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

real, bins, other = (json.loads(Path(f).read_text()) for f in sys.argv[1:4])
CROSSING, RESPONSE, SUM = "#0072B2", "#D55E00", "#222222"


def parts(which):
    """Value and error of what galaxies that change bin cause, of the response inside the bins, and of the sum."""
    shape, noise, response, total = (np.array(real[f"{which} | 20 | {k}"]) for k in ("shape", "noise", "response", "sum"))
    return [np.array([shape[0] + noise[0], np.hypot(shape[1], noise[1])]), response, total]


fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True, layout="constrained")
for ax, which in zip(axes, ("simulated", "real")):
    crossing, response, total = parts(which)
    rows = [("galaxies change bin", CROSSING, "o", True, crossing), ("shapes respond differently inside a bin", RESPONSE, "s", True, response), ("both: the bias of the bin", SUM, "D", True, total)]
    if which == "simulated":
        rows[1:1] = [("the same, counted directly", CROSSING, "o", False, bins["all | every change, direct"])]
        rows[3:3] = [("the same, by drawing the r noise again", RESPONSE, "s", False, other["all | 20 | response | own - another"])]
    ax.axhspan(-8, 8, color="0.92", zorder=0), ax.axhline(0, color="0.5", lw=0.8, zorder=1)
    for i, (label, color, marker, full, (v, e)) in enumerate(rows):
        ax.errorbar(np.arange(1, 5) + 0.14 * (i - (len(rows) - 1) / 2), v, e, fmt=marker, color=color, mfc=color if full else "white", ms=6, lw=1.5, label=label)
    ax.set(title=f"{which.capitalize()} galaxies", xlabel="photometric bin", xticks=range(1, 5))
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel(r"shear bias $m$  [$10^{-3}$]")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=8, frameon=False)
axes[1].text(4.45, -7.6, "carried in the error budget", ha="right", fontsize=8, color="0.4")
fig.savefig(sys.argv[4], dpi=160)
