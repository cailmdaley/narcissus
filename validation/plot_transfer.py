"""Figure of `docs/tools/transfer.md`, from validation/results/transfer_sp_trends.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.style.use("docs/assets/narcissus.mplstyle")
RES = Path("validation/results")
FIG = Path("docs/figures")
LABELS = {
    "dmag_g": r"$\Delta m_g$", "dmag_r": r"$\Delta m_r$", "dmag_i": r"$\Delta m_i$", "dmag_z": r"$\Delta m_z$",
    "log_flux_err_i": r"$\log_{10}\sigma_{F,i}$", "log_s2n": r"$\log_{10}(S/N - 10)$",
    "log_T_ratio": r"$\log_{10}(T/T_{\rm PSF} - 0.5)$",
}
SP_LABELS = {
    "depth_i": r"10$\sigma$ depth $i$ [mag]", "depth_g": r"10$\sigma$ depth $g$ [mag]",
    "depth_r": r"10$\sigma$ depth $r$ [mag]", "depth_z": r"10$\sigma$ depth $z$ [mag]",
    "fwhm_i": r"seeing FWHM $i$ [arcsec]", "fwhm_g": r"seeing FWHM $g$ [arcsec]",
    "sky_i": r"sky noise $i$ [ADU]", "sky_g": r"sky noise $g$ [ADU]", "airmass": "airmass $i$",
    "ebv": r"$E(B-V)$ [mag]", "stars": r"$\log_{10}(1 + n_{\rm Gaia})$",
}


def sp_trends(t):
    names = ["depth_i", "fwhm_i", "sky_i", "airmass", "ebv", "stars"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)
    tr = t["trends"]["all"]
    for ax, k in zip(axes.ravel(), names):
        r = tr[k]
        c = np.array(r["center"])
        ax.errorbar(c, r["data"], r["data_err"], fmt="ko", ms=3, label="MagLim++ data (unweighted)")
        ax.plot(c, r["des_weight_model"], "C1-", label="DES weights (1/w)")
        ax.errorbar(c, r["balrog_tier0"], r["balrog_tier0_err"], fmt="C2s", ms=3, alpha=0.7,
                    label="Balrog, unweighted tier")
        ax.plot(c, r["emulator_tier0"], "C0--", label="emulator, uniform deep-field population")
        chi = t["chi2"]["all"][k]
        ax.set(xlabel=SP_LABELS[k],
               title=rf"$\chi^2_{{10}}$: emulator {chi['data_vs_emulator_tier0']:.0f}, "
                     rf"Balrog {chi['data_vs_balrog_tier0']:.0f}, flat {chi['data_vs_flat']:.0f}")
        ax.axhline(1, color="0.6", lw=1)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$n / \langle n \rangle$")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "transfer_sp_trends.png", dpi=150)


if __name__ == "__main__":
    sp_trends(json.loads((RES / "transfer_sp_trends.json").read_text()))
