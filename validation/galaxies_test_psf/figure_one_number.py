"""Galaxies minus stars in shape error, tile by tile, beside what the stars alone predict. usage: figure_one_number.py ONE.json BLUR.json OUT.png"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

one, blur, out = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
S, u, m = np.array(one["slopes"]), np.array(one["weights"]), np.mean(one["mocks"])
b = S[:, :, 0] / S[:, :, 1]
d, v = b[:, 0] / b[:, 1] - 1 - m, np.array(blur["all galaxies"][2])
sd = one["error"] / u**0.5  # the weights are the mocks' inverse variances
order = np.argsort(d)
y = np.arange(len(d))[::-1] + 2.5
fig, ax = plt.subplots(figsize=(7.2, 6.2), layout="constrained")
ax.axvline(0, color="0.4", lw=1)
ax.errorbar(100 * d[order], y, xerr=100 * sd[order], fmt="o", color="#2a5d9f", ms=5, lw=1.4, label="measured in galaxies; bars: scatter of the mocks")
ax.plot(100 * v[order], y, "D", color="#d9822b", ms=5, label="predicted from the tile's stars alone")
error = max(one["error"], one["jackknife"])
ax.errorbar(100 * one["value"], 1, xerr=100 * error, fmt="o", color="#2a5d9f", ms=8, lw=2.4, capsize=4)
ax.errorbar(100 * blur["all galaxies"][0], 0.3, xerr=100 * blur["all galaxies"][1], fmt="D", color="#d9822b", ms=7, lw=2.4, capsize=4)
ax.axhline(1.75, color="0.8", lw=1)
ax.set_yticks([*y, 0.65], [*np.array(one["tiles"])[order], f"all {len(d)}"])
ax.set_xlabel("shape error taken by galaxies, beyond what stars take [%]")
ax.legend(loc="upper left", bbox_to_anchor=(0, 1.13), frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(out, dpi=170)
