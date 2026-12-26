"""How much more of a patchy PSF error galaxies take than stars, in each set of tiles. usage: figure_excess.py OUT.png LABEL=kinds.json[:PUT_IN] ...   (from kind_mocks.py)

What mocks with one error for all give is taken off. PUT_IN is what a simulation holds."""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out, *args = sys.argv[1:]
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(12, 0.62 * len(args) + 1.7), sharey=True)
labels = []
for i, a in enumerate(args):
    label, f = a.split("=")
    f, _, put = f.partition(":")
    labels.append(label)
    r = json.load(open(f))
    for ax, number in zip(axes, ("error shape", "error size")):
        k = r[number]["kinds"]["all galaxies"]
        ax.errorbar(k["value"] - k["mocks"], i, xerr=k["error"], fmt="s" if put else "o", ms=7, lw=2, color="#c8641b" if put else "#1f5fa8")
        if put:
            ax.plot([float(put)] * 2, [i - 0.3, i + 0.3], color="0.2", lw=2)
for ax, t in zip(axes, ("shape", "size")):
    ax.axvline(0, color="0.5", lw=1)
    ax.set_title(f"PSF model error in {t}")
    ax.set_xlabel("galaxies minus stars, as a share of what stars take")
    ax.grid(axis="x", color="0.92")
    ax.set_axisbelow(True)
axes[0].set_yticks(range(len(labels)), labels)
axes[0].invert_yaxis()
fig.tight_layout()
fig.savefig(out, dpi=150)
