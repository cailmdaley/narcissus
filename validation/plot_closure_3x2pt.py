"""Figure of the 3x2pt closure-to-cosmology validation.

Reads `validation/results/closure/` and writes `docs/figures/closure_recovery.png`: ensemble parameter
recovery (NUTS against Laplace) and the failing controls (no magnification; wrong mask).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "validation" / "results" / "closure"
FIGURES = ROOT / "docs" / "figures"

plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))

PARAM_ORDER = ["omega_m", "sigma_8", "S_8", "A_IA", "eta_IA", "b0", "b1", "b2"]
PARAM_LABELS = {
    "omega_m": r"$\Omega_m$",
    "sigma_8": r"$\sigma_8$",
    "S_8": r"$S_8$",
    "A_IA": r"$A_{\rm IA}$",
    "eta_IA": r"$\eta_{\rm IA}$",
    "b0": r"$b_1^{(1)}$",
    "b1": r"$b_1^{(2)}$",
    "b2": r"$b_1^{(3)}$",
}
# Index mapping into the 8-column arrays [omega_m, sigma_8, A_IA, eta_IA, b0, b1, b2, S_8]
COL_IDX = {
    "omega_m": 0,
    "sigma_8": 1,
    "A_IA": 2,
    "eta_IA": 3,
    "b0": 4,
    "b1": 5,
    "b2": 6,
    "S_8": 7,
}


def plot_recovery(summary: dict, ens: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1.0]))

    fid = summary["fits"]["fiducial"]
    nomag = summary["fits"]["nomag"]
    bad = summary["fits"].get("badmask")
    has_fid_nuts = "nuts" in fid
    has_nomag_nuts = "nuts" in nomag

    y = np.arange(len(PARAM_ORDER))
    ax1.axvspan(-0.25, 0.25, color="C0", alpha=0.08, label=r"$\pm 0.25\sigma$")
    ax1.axvline(0.0, color="#5b6470", lw=0.9, ls="--")

    fid_key = "nuts" if has_fid_nuts else "laplace"
    b_fid = np.array([fid[fid_key][p]["bias_sigma"] for p in PARAM_ORDER])
    e_fid = np.array([fid[fid_key][p]["err_sigma"] for p in PARAM_ORDER])
    ax1.errorbar(
        b_fid, y + 0.16, xerr=e_fid, fmt="o", color="C0",
        label=f"Fiducial ({'NUTS' if has_fid_nuts else 'Laplace'}, N={fid['n_mocks']})",
    )

    if has_fid_nuts:
        b_lap = np.array([fid["laplace"][p]["bias_sigma"] for p in PARAM_ORDER])
        e_lap = np.array([fid["laplace"][p]["err_sigma"] for p in PARAM_ORDER])
        ax1.errorbar(
            b_lap, y - 0.01, xerr=e_lap, fmt="s", mfc="white", color="C2",
            label="Fiducial (MAP + Laplace)",
        )

    nm_key = "nuts" if has_nomag_nuts else "laplace"
    b_nm = np.array([nomag[nm_key][p]["bias_sigma"] for p in PARAM_ORDER])
    e_nm = np.array([nomag[nm_key][p]["err_sigma"] for p in PARAM_ORDER])
    ax1.errorbar(
        b_nm, y - 0.18, xerr=e_nm, fmt="D", color="C1",
        label="Control 1: no magnification",
    )

    ax1.set_yticks(y)
    ax1.set_yticklabels([PARAM_LABELS[p] for p in PARAM_ORDER])
    ax1.invert_yaxis()
    ax1.set_xlim(-1.68, 1.32)
    ax1.set_xlabel(r"Ensemble mean bias $(\bar{\hat{\theta}} - \theta_{\rm true}) / \bar{\sigma}_\theta$")
    ax1.set_title("Parameter recovery across 64 mocks")
    ax1.legend(loc="lower right", framealpha=0.92)

    # Right panel: (Omega_m, S_8) single-mock posterior means for fiducial vs no-magnification
    fid_arr = np.asarray(ens["fiducial"]["mean_nuts" if "mean_nuts" in ens["fiducial"] else "map_ext"])
    nm_arr = np.asarray(ens["nomag"]["mean_nuts" if "mean_nuts" in ens["nomag"] else "map_ext"])
    om_true = fid[fid_key]["omega_m"]["true"]
    s8_true = fid[fid_key]["S_8"]["true"]

    ax2.scatter(fid_arr[:, 0], fid_arr[:, 7], s=22, alpha=0.55, color="C0", label="Fiducial mocks")
    ax2.scatter(nm_arr[:, 0], nm_arr[:, 7], s=22, alpha=0.55, marker="D", color="C1", label="No-magnification control")
    ax2.errorbar(
        fid_arr[:, 0].mean(), fid_arr[:, 7].mean(),
        xerr=fid_arr[:, 0].std(ddof=1) / math.sqrt(len(fid_arr)),
        yerr=fid_arr[:, 7].std(ddof=1) / math.sqrt(len(fid_arr)),
        fmt="o", color="C0", mec="#0c121b", ms=7, lw=1.8, zorder=5, label="Fiducial mean",
    )
    ax2.errorbar(
        nm_arr[:, 0].mean(), nm_arr[:, 7].mean(),
        xerr=nm_arr[:, 0].std(ddof=1) / math.sqrt(len(nm_arr)),
        yerr=nm_arr[:, 7].std(ddof=1) / math.sqrt(len(nm_arr)),
        fmt="D", color="C1", mec="#0c121b", ms=7, lw=1.8, zorder=5, label="No-mag mean",
    )
    ax2.axvline(om_true, color="#5b6470", lw=0.9, ls="--")
    ax2.axhline(s8_true, color="#5b6470", lw=0.9, ls="--")
    ax2.scatter([om_true], [s8_true], marker="*", s=130, color="#0c121b", zorder=6, label="Input truth")

    if bad is not None:
        chi2_bad = bad["chi2_map_mean"]
        dof_bad = bad["dof"]
        ax2.text(
            0.03, 0.03,
            f"Control 2 (uniform mask, depth ignored):\n"
            f"$\\bar{{\\chi}}^2/\\mathrm{{dof}} = {chi2_bad:.0f}/{dof_bad}$ ($\\Omega_m \\to 0.15$ prior edge)",
            transform=ax2.transAxes, va="bottom", ha="left", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f5ef", edgecolor="#d4cfc2"),
        )

    ax2.set_ylim(0.811, 0.854)
    ax2.set_xlabel(r"$\Omega_m$")
    ax2.set_ylabel(r"$S_8 = \sigma_8 \sqrt{\Omega_m / 0.3}$")
    ax2.set_title(r"Single-mock $(\Omega_m, S_8)$ estimates")
    ax2.legend(loc="upper right", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIGURES / "closure_recovery.png")
    plt.close(fig)


def main() -> None:
    summary = json.loads((RESULTS / "summary.json").read_text())
    plot_recovery(summary, json.loads((RESULTS / "ensemble_fits.json").read_text()))


if __name__ == "__main__":
    main()
