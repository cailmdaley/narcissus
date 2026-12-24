"""Figure of docs/tools/skymaps.md.

Reads validation/results/skymaps_validation.json and validation/results/skymaps_validation_hist.npz; writes
docs/figures/skymaps_validation.png.

Run: sbatch --account=<account> --mem=4G --time=00:10:00 validation/slurm/run.sh python validation/plot_skymaps.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.style.use("docs/assets/narcissus.mplstyle")

val = json.loads(Path("validation/results/skymaps_validation.json").read_text())
hist = np.load("validation/results/skymaps_validation_hist.npz")


def _steps(ax, bins, counts, **kw):
    return ax.step(bins, np.r_[counts, counts[-1]], where="post", **kw)


def _style_legend(ax, styles, loc="upper left"):
    """One legend entry per band colour and per line style, in the empty upper-left corner."""
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=f"C{i}", label=b) for i, b in enumerate("grz")]
    handles += [Line2D([], [], color="0.3", ls=ls, label=lab) for ls, lab in zip(("-", "--"), styles)]
    ax.legend(handles=handles, loc=loc)


def validation_figure():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    ax = axes[0]
    bins = hist["ccd_bins"]
    for band in "grz":
        beta = val["ccd_depth"][band]["moffat_beta_matching_psfdepth"]
        (line,) = _steps(ax, bins, hist[f"ccd_{band}_gauss"], label=f"{band}, Gaussian")
        _steps(ax, bins, hist[f"ccd_{band}_moffat"], ls="--", color=line.get_color(),
               label=rf"{band}, Moffat $\beta={beta:.1f}$")
    ax.set_xlabel("model depth $-$ PSFEx depth per CCD [mag]")
    ax.set_ylabel("CCDs")
    ax.set_title("Per-CCD 5σ point-source depth")
    _style_legend(ax, ("Gaussian", "Moffat"), loc="upper right")

    ax = axes[1]
    bins = hist["pw_bins"]
    for band in "grz":
        (line,) = _steps(ax, bins, hist[f"pw_{band}_median"], label=f"{band}, per-position median")
        _steps(ax, bins, hist[f"pw_{band}_mean"], ls="--", color=line.get_color(), label=f"{band}, area mean")
    ax.set_xlabel("narcissus $-$ DESI pixweight PSFDEPTH [mag]")
    ax.set_ylabel("nside-256 pixels")
    ax.set_title("Depth maps, LS DR9 north")
    _style_legend(ax, ("per-position median", "area mean"))

    ax = axes[2]
    rows = val["extinction"]["sf11_bands"]
    systems = (("SDSS", "sdss2010-", "ugriz"), ("DECam", "decam2014-", "grizY"), ("PS1", "panstarrs-", "grizy"),
               ("LS DR9\nBASS, MzLS", None, ("BASS-g", "BASS-r", "MzLS-z")), ("Landolt", "bessell-", "V"))
    ticks = []
    x0 = 0.0
    for label, prefix, bands in systems:
        names = [prefix + b for b in bands] if prefix else list(bands)
        xs = x0 + np.arange(len(names))
        ys = [100.0 * rows[n]["rel_diff_ck7000"] for n in names]
        ax.plot(xs, ys, "o", color="C0" if not label.startswith("LS") else "C1")
        for x, y, n in zip(xs, ys, names):
            ax.annotate(n.split("-")[-1], (x, y), xytext=(0, 5), textcoords="offset points", ha="center")
        ticks.append((xs.mean(), label))
        x0 += len(names) + 2.5
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.15, hi + 0.35)
    ax.axhline(0.0, color="0.5", lw=0.8)
    ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks])
    ax.set_ylabel("narcissus / published $-$ 1 [%]")
    ax.set_title(r"Band coefficients $A_b/E(B-V)_{\rm SFD}$, SF11 recipe")
    fig.tight_layout()
    fig.savefig("docs/figures/skymaps_validation.png")


validation_figure()
