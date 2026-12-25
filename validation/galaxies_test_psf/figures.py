"""Figures of the pilot and the forecast. usage: figures.py PILOT.json SAMPLING.json OUT_DIR"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": INK, "axes.titlesize": 13, "axes.titlelocation": "left", "figure.dpi": 160})


def asks(pilot, out):
    kinds = list(pilot["real"]["asks"])
    names = {"all": "all galaxies", "bright": "brighter than 22", "faint": "22 to 23", "small": "smaller than 0.35″", "large": "0.35 to 0.6″"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    y = -np.arange(len(kinds))
    for a, q, title in ((ax[0], 0, "Shape: extra g1, 10⁻³"), (ax[1], 2, "Size: extra PSF area, 10⁻³")):
        for run, c, label, dy in (("real", BLUE, "PSF model as built", 0.12), ("spoiled PSF", ORANGE, "spoiled on purpose", -0.12)):
            v = 1e3 * np.array([pilot[run]["asks"][k][q] for k in kinds])
            a.errorbar(v[:, 0], y + dy, xerr=v[:, 1], fmt="o", ms=7, color=c, lw=2, label=label)
        a.set_title(title, pad=20)
        a.axvline(0, color=GREY, lw=1)
    ax[0].axvline(-10, color=ORANGE, lw=1, ls=":")
    ax[0].text(-10, 1.12, "put in", color=GREY, ha="center", fontsize=10)
    ax[1].axvspan(6.4, 21.0, color="#efefef", zorder=0)
    ax[1].text(13.7, 1.12, "expected from r band", color=GREY, ha="center", fontsize=10)
    ax[0].set_yticks(y, [names.get(k, k) for k in kinds])
    ax[0].set_ylim(y[-1] - 0.6, 1.0)
    for a in ax:
        a.set_xlabel("galaxies minus stars, 10⁻³")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f"{out}/fig_pilot_asks.png"), plt.close(fig)


def two_point(pilot, sampling, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    theta = np.array(pilot["real"]["xi"]["theta"])
    for a, k, title in ((ax[0], "frozen 4.0", "Shears and response as frozen"), (ax[1], "raw 4.0", "Same response on both sides (after the pilot)")):
        r = {q: 1e5 * np.array(v) for q, v in sampling[k].items() if isinstance(v, list)}
        a.axhline(0, color=GREY, lw=1)
        a.fill_between(theta, r["stars"] - r["scatter"], r["stars"] + r["scatter"], color=ORANGE, alpha=0.2, lw=0)
        a.plot(theta, r["stars"], color=ORANGE, lw=2, label="predicted from stars, with sampling scatter")
        a.errorbar(theta, r["galaxies"], yerr=r["noise"], fmt="o", ms=7, lw=2, color=BLUE, label="galaxies' leftover, shape noise")
        a.set_xscale("log"), a.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"]), a.minorticks_off()
        a.set_title(title), a.set_xlabel("separation, arcmin")
        p = sampling[k]["p"]
        a.text(0.97, 0.93, f"{p:.1%} of mocks differ more", transform=a.transAxes, ha="right")
    ax[0].set_ylabel("ξ₊ of the leftover, 10⁻⁵")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f"{out}/fig_pilot_two_point.png"), plt.close(fig)


def reach(out):
    """1 sigma shifts of S8, five tiles, from forecast.py and common_error.py; stars and the survey from pando unions/psf/what-is-settled."""
    rows = [("Stars: known PSF errors, whole survey", 0.0006, 0.0006, GREY), ("Galaxies: one error shared by all", 0.00085, 0.0013, BLUE), ("Galaxies: average around lenses", 0.0024, 0.0032, BLUE),
            ("Survey's own B modes", 0.0078, 0.0078, GREY), ("Galaxies: error free in each bin pair", 0.0079, 0.0124, BLUE), ("Statistical error of S8", 0.0135, 0.0135, INK)]
    fig, a = plt.subplots(figsize=(9.5, 4))
    for i, (n, lo, hi, c) in enumerate(rows):
        a.plot([lo, hi], [-i, -i], color=c, lw=6, solid_capstyle="round", marker="o", ms=8)
        a.text(hi * 1.15, -i, f"{lo:.4f}" if lo == hi else f"{lo:.4f} to {hi:.4f}", va="center", fontsize=11)
    a.set_xscale("log"), a.set_xlim(4e-4, 3e-2), a.set_xticks([0.0005, 0.001, 0.002, 0.005, 0.01, 0.02], ["0.0005", "0.001", "0.002", "0.005", "0.01", "0.02"]), a.minorticks_off()
    a.set_yticks(-np.arange(len(rows)), [r[0] for r in rows])
    a.set_xlabel("smallest shift of S8 that shows, 1σ")
    fig.tight_layout()
    fig.savefig(f"{out}/fig_reach.png"), plt.close(fig)


if __name__ == "__main__":
    pilot, sampling = (json.load(open(f)) for f in sys.argv[1:3])
    asks(pilot, sys.argv[3]), reach(sys.argv[3]), two_point(pilot, sampling, sys.argv[3])
