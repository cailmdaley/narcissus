"""The bias of the four bins, simulated and expected for real galaxies.

    figure.py WHOLE.json REAL.json WHOLE_RELEASE.json REAL_RELEASE.json OUT.png [--each-image TOTAL.json]

The first pair is what `whole_bias.py` and `real_sky.py` wrote for the survey's cuts and ShapePipe's photometry, the second for v2.0.1's with the release's.
TOTAL.json holds the same sums for bins made on each metacalibrated image, from the own-colors stage of ShapePipe."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

EACH_IMAGE = ("new catalog's sample, its own edges | every row | image - true z", "release's sample, release's edges | every row | image - true z")

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("results", type=Path, nargs=4), p.add_argument("out", type=Path), p.add_argument("--each-image", type=Path)
a = p.parse_args()
whole, real, whole_release, real_release = (json.loads(f.read_text()) for f in a.results)
fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True, layout="constrained")
for ax, title, w, r, key in zip(axes, ("New catalog, ShapePipe's photometry", "v2.0.1, the release's photometry"), (whole, whole_release), (real, real_release), EACH_IMAGE):
    direct = w["photometric bins less true-redshift bins"]
    rows = [("simulated galaxies, measured", "#222222", "D", True, (direct["m"], direct["error"])),
            ("simulated galaxies, from how fluxes follow shear and noise", "#D55E00", "o", False, r["simulated | 20 | sum"]),
            ("real galaxies, from the same", "#D55E00", "o", True, r["real | 20 | sum"])]
    if a.each_image:
        rows.append(("simulated galaxies, bins made on each metacalibrated image", "#0072B2", "s", True, json.loads(a.each_image.read_text())[key]))
    ax.axhspan(-8, 8, color="0.92", zorder=0), ax.axhline(0, color="0.5", lw=0.8, zorder=1)
    for i, (label, color, marker, full, (v, e)) in enumerate(rows):
        ax.errorbar(np.arange(1, 5) + 0.16 * (i - (len(rows) - 1) / 2), v, e, fmt=marker, color=color, mfc=color if full else "white", ms=6, lw=1.5, label=label)
    ax.set(title=title, xlabel="redshift bin", xticks=range(1, 5))
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel(r"shear bias $m$  [$10^{-3}$]")
axes[1].text(4.45, -7.6, "carried in the error budget", ha="right", fontsize=8, color="0.4")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, fontsize=8, frameon=False)
fig.savefig(a.out, dpi=160)
