"""Plot 100-trial `nside=32` field-level coverage calibration diagnostics for `narcissus.recipes.shear`."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
plt.style.use(ROOT / "docs" / "assets" / "narcissus.mplstyle")


def main() -> None:
    data = json.loads((ROOT / "validation" / "results" / "field_coverage_nside32.json").read_text())
    trials = data["trials"]
    n = len(trials)
    summary = data["summary"]
    field_sum = data["field_summary"]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3))

    # (a) PIT empirical CDF vs Uniform(0, 1) with 95% KS band
    ax = axes[0]
    u_grid = np.linspace(0.0, 1.0, 200)
    ks_band = 1.358 / np.sqrt(n)
    ax.fill_between(
        u_grid, np.clip(u_grid - ks_band, 0.0, 1.0), np.clip(u_grid + ks_band, 0.0, 1.0),
        color="#e4e1d8", alpha=0.8, label="95% KS band",
    )
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.7)

    series = [
        ("omega_m", r"$\Omega_m$", "#008c99", "-"),
        ("sigma_8", r"$\sigma_8$", "#d2691e", "--"),
        ("S_8", r"$S_8$", "#3f4a9a", "-."),
    ]
    for key, lbl, col, ls in series:
        pits = np.sort([float(t["params"][key]["pit"]) for t in trials])
        ecdf = np.arange(1, n + 1) / float(n)
        s = summary[key]
        ax.step(
            np.concatenate([[0.0], pits, [1.0]]),
            np.concatenate([[0.0], ecdf, [1.0]]),
            where="post", color=col, ls=ls,
            label=f"{lbl} (68%: {s['k68']}/{n}, p={s['ks_pte']:.2f})",
        )
    ax.set_xlabel("PIT rank")
    ax.set_ylabel("Empirical CDF")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_title(f"(a) Rank uniformity ({n} trials, nside=32)")
    ax.legend(loc="upper left", fontsize=8.0)

    # (b) S_8 posterior mean +/- 1 sigma vs true S_8
    ax = axes[1]
    s8_true = np.array([float(t["params"]["S_8"]["truth"]) for t in trials])
    s8_mean = np.array([float(t["params"]["S_8"]["post_mean"]) for t in trials])
    s8_std = np.array([float(t["params"]["S_8"]["post_std"]) for t in trials])
    in68 = np.array([bool(t["params"]["S_8"]["in68"]) for t in trials])

    lo = min(float(s8_true.min()), float(s8_mean.min())) - 0.04
    hi = max(float(s8_true.max()), float(s8_mean.max())) + 0.04
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.0, alpha=0.7)
    ax.errorbar(
        s8_true[in68], s8_mean[in68], yerr=s8_std[in68],
        fmt="o", ms=3.5, elinewidth=0.9, alpha=0.85, color="#008c99", label="Inside 68% CI",
    )
    ax.errorbar(
        s8_true[~in68], s8_mean[~in68], yerr=s8_std[~in68],
        fmt="o", ms=3.5, elinewidth=0.9, alpha=0.85, color="#d2691e", label="Outside 68% CI",
    )
    sS = summary["S_8"]
    ax.text(
        0.04, 0.72,
        f"68% cov: {100*sS['coverage_68']:.1f}% ({sS['k68']}/{n})\n"
        f"95% cov: {100*sS['coverage_95']:.1f}% ({sS['k95']}/{n})\n"
        rf"$\bar{{z}} = {sS['mean_z']:+.2f} \pm {sS['mean_z_se']:.2f}$" "\n"
        rf"$\sigma_z = {sS['std_z']:.2f}$",
        transform=ax.transAxes, fontsize=8.2, color="#0c121b",
    )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"True $S_8$")
    ax.set_ylabel(r"Posterior mean $S_8 \pm 1\sigma$")
    ax.set_title(r"(b) Field-level $S_8$ recovery")
    ax.legend(loc="lower right", fontsize=8.0)

    # (c) Posterior z-score distributions + field-level map correlation inset
    ax = axes[2]
    z_grid = np.linspace(-3.5, 3.5, 200)
    ax.plot(z_grid, np.exp(-0.5 * z_grid**2) / np.sqrt(2.0 * np.pi), "k--", lw=1.2, label=r"$\mathcal{N}(0, 1)$")
    bins = np.linspace(-3.2, 3.2, 15)
    for key, lbl, col in (
        ("omega_m", r"$\Omega_m$", "#008c99"),
        ("sigma_8", r"$\sigma_8$", "#d2691e"),
        ("S_8", r"$S_8$", "#3f4a9a"),
    ):
        zs = np.array([float(t["params"][key]["z_score"]) for t in trials])
        ax.hist(zs, bins=bins, density=True, histtype="step", lw=1.6, color=col, label=f"{lbl} ($\\sigma_z$={summary[key]['std_z']:.2f})")

    ax.text(
        0.03, 0.76,
        rf"$\kappa$ map $r = {field_sum['kappa_corr_mean']:.3f} \pm {field_sum['kappa_corr_std']:.3f}$" "\n"
        f"Pix 68% cov: {100*field_sum['pixel_coverage_68_mean']:.1f}%\n"
        f"Pix 95% cov: {100*field_sum['pixel_coverage_95_mean']:.1f}%",
        transform=ax.transAxes, fontsize=8.0, color="#0c121b",
    )
    ax.set_xlabel(r"Standardized residual $z = (\theta_{\mathrm{true}} - \bar{\theta}) / \sigma_\theta$")
    ax.set_ylabel("Density")
    ax.set_xlim(-3.4, 3.4)
    ax.set_ylim(0.0, 0.52)
    ax.set_title(r"(c) Standardized residuals & $\kappa$ map")
    ax.legend(loc="upper right", fontsize=7.8)

    fig.tight_layout()
    out_path = ROOT / "docs" / "figures" / "field_coverage_nside32.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
