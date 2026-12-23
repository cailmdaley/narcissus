"""The verdict on the leakage estimators: alpha and beta from stars, minus the answer read off at the galaxies.

    verdict_figure.py TRAINING_STARS.npz EVERY_STAR.npz OUT.png

Inputs come from `mock_closure.py`. Upper group: the galaxies' PSF leaves out the held-out stars; lower group: it
is fitted to every star, as in v2.1.0-rc.2. Filled: noiseless shapes on the image simulations, which isolates what
an estimator gets wrong; open: the measured shapes; diamonds: noiseless shapes on the catalog-level mock. Bars are
jackknife errors of the difference over blocks."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.style.use(Path(__file__).parents[2] / "docs/assets/narcissus.mplstyle")
ESTIMATORS = (("plain", "star pairs"), ("weighted", "star pairs weighted\nto the galaxies' sky"), ("at_galaxies", "PSF model at\nthe galaxies"))
GROUPS = ("held-out stars kept out of the galaxies' PSF", "galaxies' PSF fitted to every star (v2.1.0-rc.2)")
MARKS = (("images", 1, "o", "C0", "C0", "image simulations, noiseless shapes"),
         ("images", 0, "o", "white", "C0", "image simulations, measured shapes"),
         ("mock", 1, "D", "C1", "C1", "catalog-level mock, noiseless shapes"))

if __name__ == "__main__":
    files, out = [np.load(p) for p in sys.argv[1:3]], sys.argv[3]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 5.2), sharey=True, layout="constrained")
    for j, (ax, name, digits) in enumerate(zip(axes, (r"$\alpha$: share of the PSF ellipticity in shapes", r"$\beta$: response to an error of the PSF model"), (4, 2))):
        ax.axvline(0, color="0.35", lw=1)
        for group, z in enumerate(files):
            top = -4.4 * group
            value, err = z["images_direct"][0, j], z["images_direct_err"][0, j]
            ax.text(0.99, top - 2.75, f"at the galaxies: {value:.{digits}f} ± {err:.{digits}f}", transform=ax.get_yaxis_transform(), ha="right", fontsize=8.5, color="0.35")
            for i, (key, _) in enumerate(ESTIMATORS):
                for m, (kind, shapes, marker, face, edge, label) in enumerate(MARKS):
                    ax.errorbar((z[f"{kind}_{key}"] - z[f"{kind}_direct"])[shapes, j], top - i + 0.24 * (1 - m), xerr=z[f"{kind}_{key}_minus_direct_err"][shapes, j],
                                fmt=marker, mfc=face, mec=edge, ecolor=edge, ms=5.5, label=label if not group and not i else None)
            if j == 0:
                ax.text(0, top + 0.62, GROUPS[group], transform=ax.get_yaxis_transform(), fontsize=9.5, style="italic")
        ax.set_title(name)
        ax.set_xlabel("from the stars minus read off at the galaxies")
        ax.grid(axis="y", visible=False)
        ax.locator_params(axis="x", nbins=6)
    axes[0].set_yticks([-4.4 * g - i for g in (0, 1) for i in range(3)], [t for _ in GROUPS for _, t in ESTIMATORS])
    axes[0].set_ylim(-7.4, 1.1)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    fig.savefig(out)
