"""The verdict on the leakage estimators: how far each template moves alpha and beta from the answer at the galaxies.

    verdict_figure.py TRAINING_STARS.npz EVERY_STAR.npz OUT.png [MOCK.npz ...] [--fitted-truth MOCK.npz ...]

Inputs come from `star_estimators.py`, the mocks from `mock_closure.py` with the held-out stars kept out. The shift is
that of a sample with THETA, close to the survey's, in a fit weighted as the survey's. Circles: image simulations, with
jackknife errors over blocks. Diamonds: the mean of the mocks and its error, filled with the PSFs of the images and open
with ones that vary across a chip as the sky's do (`mock_closure.py --fitted-truth`). Gray: the precision asked for.

Where the PSF model has a mean size error kappa, the size term is nearly kappa times the alpha term, and the fit trades
one for the other. What galaxies carry is alpha + kappa eta: the left panel shows that sum, and alpha alone in pale."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from star_estimators import jackknife_error

plt.style.use(Path(__file__).parents[2] / "docs/assets/narcissus.mplstyle")
THETA = np.array([0.01, 1.05, 0.9])  # alpha, beta, eta
ROWS = (("M_plain", 0, "star pairs"), ("M_weighted", 0, "star pairs weighted\nto the galaxies' sky"), ("M_overlaps_chips", 0, "and corrected for overlaps\nand same-chip pairs"), ("M_per_chip", 0, "star pairs weighted\nper chip"), ("M_at_galaxies", 0, "PSF model at\nthe galaxies"),
        ("M_noise", 0, "held-out stars' noise,\nstars not in the fit"), ("M_noise", 1, "held-out stars' noise,\nstars in the fit (rc.2)"))
PANELS = ((r"$\alpha + \kappa\eta$: share of the PSF ellipticity in shapes", 0.002), (r"$\beta$: response to an error of the PSF model", 0.03))



def shifts(z, key):
    """Shifts of (alpha + kappa eta, beta, alpha) for one template, and the same for the jackknife samples if there are any."""
    sums = z["sum_galaxies_quiet"].sum(0)[0, :, 0].sum(-1)  # model ellipticity at stars with each column at the galaxies
    kappa = sums[2] / sums[0]
    out = [z[k] @ THETA for k in (key, f"{key}_samples") if k in z]
    return [np.stack([v[..., 0] + kappa * v[..., 2], v[..., 1], v[..., 0]], -1) for v in out]


if __name__ == "__main__":
    images, out, mocks = [np.load(p) for p in sys.argv[1:3]], sys.argv[3], sys.argv[4:]
    cut = mocks.index("--fitted-truth") if "--fitted-truth" in mocks else len(mocks)
    mocks = [([np.load(p) for p in m], *style) for m, *style in ((mocks[:cut], "C1", "mocks, PSFs of the images"), (mocks[cut + 1:], "white", "mocks, PSFs that vary like the sky's")) if m]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 5.8), sharey=True, layout="constrained")
    for j, (ax, (name, goal)) in enumerate(zip(axes, PANELS)):
        ax.axvspan(-goal, goal, color="0.88", lw=0)
        ax.axvline(0, color="0.35", lw=1)
        for y, (key, which, _) in enumerate(ROWS):
            value, *samples = shifts(images[which], key)
            err = jackknife_error(samples[0]) if samples else np.full(3, np.nan)
            if j == 0:
                ax.errorbar(value[2], -y + 0.17, xerr=err[2], fmt="o", color="C0", alpha=0.35, ms=5, label=None if y else r"$\alpha$ alone")
            ax.errorbar(value[j], -y, xerr=err[j], fmt="o", color="C0", ms=6, label=None if y else "image simulations")
            for i, (some, face, label) in enumerate(mocks if which == 0 else ()):
                v = np.array([shifts(m, key)[0][j] for m in some])
                ax.errorbar(v.mean(), -y - 0.2 * (i + 1), xerr=v.std(ddof=1) / len(v) ** 0.5, fmt="D", color="C1", mfc=face, ms=5, label=None if y else label)
        ax.set_title(name)
        ax.set_xlabel("shift from the answer at the galaxies")
        ax.grid(axis="y", visible=False)
        ax.locator_params(axis="x", nbins=6)
    axes[0].set_yticks(-np.arange(len(ROWS)), [t for *_, t in ROWS])
    axes[0].set_ylim(-len(ROWS) + 0.3, 0.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    fig.savefig(out)
