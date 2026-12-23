"""Plot the structure of simulated star moments against the sky's, from `validate_psf_sky_floor.py`."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    plt.style.use(root / "docs/assets/narcissus.mplstyle")
    s = json.loads((root / "validation/results/psf_sky_floor_validation.json").read_text())["summary"]

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    x, w = np.arange(3), 0.38
    for ax, key, label in (
        (axes[0], "left_e6", r"Unpredicted variance [$10^{-6}$]"),
        (axes[1], "tcorr_2_4m", "Correlation with the next exposure"),
    ):
        ax.bar(x - w / 2, s["sky"][key], width=w, color="#d2691e", label="UNIONS, 5.4 million stars")
        ax.bar(x + w / 2, s[key], width=w, yerr=s[key + "_se"], color="#008c99", label="Simulated",
               error_kw=dict(ecolor="#0c121b", lw=1.0))
        ax.set_xticks(x, ["constant", "slope", "curvature"])
        ax.set_xlabel("Ellipticity across a chip")
        ax.set_ylabel(label)
    axes[0].legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(root / "docs/figures/psf_sky_calibration.png", dpi=200)


if __name__ == "__main__":
    main()
