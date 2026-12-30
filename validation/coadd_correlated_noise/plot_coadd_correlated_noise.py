"""Plot 3-panel summary figure for coadd correlated sky noise in UNIONS metacalibration."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
STYLE = ROOT.parents[1] / "docs/assets/narcissus.mplstyle"
if STYLE.exists():
    plt.style.use(str(STYLE))

BINS = ["21.0-22.0", "22.0-23.0", "23.0-23.75", "23.75-24.5"]
MAG_X = np.array([21.5, 22.5, 23.375, 24.125])


def get_curve(summary_mode: dict, arm: str, field: str = "dm"):
    y = np.array([summary_mode[arm]["bins"][b][field] for b in BINS], dtype=float)
    ye = np.array([summary_mode[arm]["bins"][b][f"{field}_err"] for b in BINS], dtype=float)
    s = summary_mode[arm]["survey"][field]
    se = summary_mode[arm]["survey"][f"{field}_err"]
    return y, ye, s, se


def main():
    p1a = json.loads((ROOT / "results/part1a_fusion.json").read_text())
    p1b = json.loads((ROOT / "results/part1b_fixnoise.json").read_text())
    p2 = json.loads((ROOT / "results/part2_row8_fusion.json").read_text())

    s1a = p1a["summary"]["snr10_fixed"]
    s1b = p1b["summary"]["snr10_fixed"]
    s2 = p2["summary"]["snr10_fixed"]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9), constrained_layout=True)

    # ------------------------------------------------------------------
    # Panel A: CFIS r Lanczos-3 (delta-burst16) & Subaru r+z vs mag
    # ------------------------------------------------------------------
    ax = axes[0]
    ax.axhline(0.0, color="0.4", lw=0.9, ls="--", zorder=1)
    ax.axhspan(-1.0, 1.0, color="0.90", zorder=0, label=r"$\pm 1\times 10^{-3}$ band")

    y, ye, _, _ = get_curve(s1a, "r_cfis_white", "dm")
    ax.errorbar(MAG_X - 0.04, y, yerr=ye, fmt="o-", color="#c0392b", ms=5.5, lw=1.8,
                label="CFIS $r$ Lanczos-3 (FusionFilter, white corr)")

    y, ye, _, _ = get_curve(s1a, "r_cfis_white_rot45", "dm")
    ax.errorbar(MAG_X + 0.04, y, yerr=ye, fmt="s--", color="#e67e22", ms=5.0, lw=1.3,
                label="CFIS $r$ Lanczos-3 ($\\mathrm{rot45}$, $g_2$)")

    y, ye, _, _ = get_curve(s1b, "r_cfis_white_fn", "dm")
    # Plot bins 0-2 cleanly; bin 3 has +-26 error bar
    ax.errorbar(MAG_X[:3], y[:3], yerr=ye[:3], fmt="^-", color="#8e44ad", ms=5.5, lw=1.4,
                label="CFIS $r$ Lanczos-3 (stock ngmix fixnoise)")

    y, ye, _, _ = get_curve(s1a, "r_cfis_matched", "dm")
    ax.errorbar(MAG_X - 0.02, y, yerr=ye, fmt="o:", color="0.35", ms=4.5, lw=1.1,
                label="CFIS $r$ matched corr (null)")

    y, ye, _, _ = get_curve(s1a, "rz_subaru_white", "dm")
    ax.errorbar(MAG_X + 0.02, y, yerr=ye, fmt="D-", color="#2980b9", ms=5.0, lw=1.7,
                label="Subaru $r+z$ (FusionFilter, white corr)")

    y, ye, _, _ = get_curve(s1b, "rz_subaru_white_fn", "dm")
    ax.errorbar(MAG_X - 0.02, y, yerr=ye, fmt="v--", color="#16a085", ms=5.0, lw=1.3,
                label="Subaru $r+z$ (stock ngmix fixnoise)")

    ax.set_xlabel(r"Magnitude $r$ (Euclid Q1 EDF-N)")
    ax.set_ylabel(r"Paired $\Delta m$ [$10^{-3}$]")
    ax.set_title("A. White correction on correlated coadds")
    ax.set_xlim(21.1, 24.45)
    ax.set_ylim(-16, 62)
    ax.legend(fontsize=7.3, loc="upper left", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Universal linear scaling Delta m_R vs Delta P_eff / P_eff
    # ------------------------------------------------------------------
    ax = axes[1]
    ax.axhline(0.0, color="0.4", lw=0.9, ls="--", zorder=1)
    ax.axvline(0.0, color="0.4", lw=0.9, ls=":", zorder=1)
    ax.axhspan(-1.0, 1.0, color="0.90", zorder=0)

    peff2 = p2["peff"]
    pg0 = peff2["subaru_g_g"]
    pz0 = peff2["subaru_z_z"]

    # r+g points (survey dm_R)
    rg_pts = [
        ("rg_unrepaired_white", (pg0 - 1.0) / pg0),
        ("rg_fov_edge", (peff2["lanczos5_edge_g"] - pg0) / pg0),
        ("rg_row8_m5p0", (peff2["subaru_g_dP_-0.050_g"] - pg0) / pg0),
        ("rg_matched", 0.0),
        ("rg_row8_p1p5", (peff2["subaru_g_dP_+0.015_g"] - pg0) / pg0),
        ("rg_row8_p5p0", (peff2["subaru_g_dP_+0.050_g"] - pg0) / pg0),
        ("rg_fov_center", (peff2["lanczos5_center_g"] - pg0) / pg0),
    ]
    xg = np.array([p[1] * 100.0 for p in rg_pts])
    yg = np.array([s2[p[0]]["survey"]["dm_R"] for p in rg_pts])
    yge = np.array([s2[p[0]]["survey"]["dm_R_err"] for p in rg_pts])
    ax.errorbar(xg, yg, yerr=yge, fmt="o", color="#27ae60", ms=5.5, label=r"$r+g$ (Subaru $g$ mismatch)")
    # Weighted linear fit through origin
    w = np.where(yge > 0, 1.0 / yge**2, 0.0)
    slope_g = np.sum(w * xg * yg) / np.sum(w * xg**2)
    xx_line = np.linspace(-16, 10, 100)
    ax.plot(xx_line, slope_g * xx_line, "-", color="#27ae60", lw=1.4, alpha=0.8)

    # r+z points (survey dm_R)
    rz_pts = [
        ("rz_subaru_white", (pz0 - 1.0) / pz0, s1a),
        ("rz_row8_m5p0", (peff2["subaru_z_dP_-0.050_z"] - pz0) / pz0, s2),
        ("rz_fov_edge", (peff2["lanczos5_edge_z"] - pz0) / pz0, s2),
        ("rz_matched", 0.0, s2),
        ("rz_row8_p1p5", (peff2["subaru_z_dP_+0.015_z"] - pz0) / pz0, s2),
        ("rz_row8_p5p0", (peff2["subaru_z_dP_+0.050_z"] - pz0) / pz0, s2),
        ("rz_fov_center", (peff2["lanczos5_center_z"] - pz0) / pz0, s2),
    ]
    xz = np.array([p[1] * 100.0 for p in rz_pts])
    yz = np.array([p[2][p[0]]["survey"]["dm_R"] for p in rz_pts])
    yze = np.array([p[2][p[0]]["survey"]["dm_R_err"] for p in rz_pts])
    ax.errorbar(xz, yz, yerr=yze, fmt="D", color="#2980b9", ms=5.5, label=r"$r+z$ (Subaru $z$ mismatch)")
    wz = np.where(yze > 0, 1.0 / yze**2, 0.0)
    slope_z = np.sum(wz * xz * yz) / np.sum(wz * xz**2)
    ax.plot(xx_line, slope_z * xx_line, "-", color="#2980b9", lw=1.4, alpha=0.8)

    ax.annotate(
        f"$r+z$: {slope_z*100:+.1f}e-3 / (100% $\\Delta P/P$)\n$r+g$: {slope_g*100:+.1f}e-3 / (100% $\\Delta P/P$)",
        xy=(-14.5, 3.0), fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.92),
    )
    ax.set_xlabel(r"PSF-scale noise power mismatch $\Delta P_{\rm eff}/P_{\rm eff}$ [%]")
    ax.set_ylabel(r"Survey-weighted $\Delta m_R$ [$10^{-3}$]")
    ax.set_title("B. Linear scaling & tile-scatter symmetry")
    ax.set_xlim(-16.5, 10.0)
    ax.set_ylim(-7.0, 4.8)
    ax.legend(fontsize=7.6, loc="lower right", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Row 8 & HSC FOV scatter budget (survey-weighted & 23-23.75)
    # ------------------------------------------------------------------
    ax = axes[2]
    ax.axvline(0.0, color="0.4", lw=0.9, ls="--", zorder=1)
    ax.axvspan(-1.0, 1.0, color="0.90", zorder=0, label=r"Cail $0\pm 1\times 10^{-3}$ prior")

    rows = [
        ("r+g+z: unrepaired white", "rgz_unrepaired_white", "#c0392b"),
        ("r+g+z: HSC FOV center (+8% P)", "rgz_fov_center", "#2980b9"),
        ("r+g+z: HSC FOV edge (-4% P)", "rgz_fov_edge", "#2980b9"),
        ("r+g+z: Row 8 +5% g outlier", "rgz_g_p5p0", "#e67e22"),
        ("r+g+z: Row 8 +1.5% g&z", "rgz_gz_p1p5", "#27ae60"),
        ("r+g: Row 8 +5% g outlier", "rg_row8_p5p0", "#e67e22"),
        ("r+g: 5% aniso noise (null)", "rg_aniso5", "0.45"),
        ("r+z: Row 8 +1.5% z", "rz_row8_p1p5", "#27ae60"),
        ("r+z: matched COADD_NOISE", "rz_matched", "0.35"),
    ]
    y_pos = np.arange(len(rows))[::-1]
    for yi, (lbl, arm, col) in zip(y_pos, rows):
        # Plot both 23-23.75 (open square, ultra-tight error) and survey dm_R (filled circle)
        val_s = s2[arm]["survey"]["dm_R"]
        err_s = s2[arm]["survey"]["dm_R_err"]
        val_b = s2[arm]["bins"]["23.0-23.75"]["dm_R"]
        err_b = s2[arm]["bins"]["23.0-23.75"]["dm_R_err"]
        ax.errorbar(val_s, yi + 0.13, xerr=err_s, fmt="o", color=col, ms=5.0, lw=1.4,
                    label="Survey-weighted" if yi == y_pos[0] else None)
        ax.errorbar(val_b, yi - 0.13, xerr=err_b, fmt="s", mfc="white", mec=col, ecolor=col,
                    ms=4.5, lw=1.1, label="r = 23–23.75" if yi == y_pos[0] else None)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.6)
    ax.set_xlabel(r"$\Delta m_R$ [$10^{-3}$]")
    ax.set_title("C. Row 8 & FOV-scatter budget (FusionFilter)")
    ax.set_xlim(-7.2, 7.2)
    ax.legend(fontsize=7.3, loc="lower right", frameon=True, framealpha=0.92)

    out_png = ROOT / "coadd_correlated_noise_summary.png"
    fig.savefig(out_png, dpi=180)
    print(f"Saved {out_png}")
    print(f"Fitted linear slopes (survey dm_R per 100% dP/P): r+z = {slope_z*100:+.2f}e-3, r+g = {slope_g*100:+.2f}e-3")


if __name__ == "__main__":
    main()
