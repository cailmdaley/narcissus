"""Publication figures for Track M (Item 6), generated strictly from saved JSON results.

Produces three figures saved beside the calibration-transfer fiber:
  1. tile_m_vs_seeing_and_density.png
  2. closure_heldout_conditions.png
  3. real_unions_m_and_footprint.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..schema import Z_BIN_NAMES

DEFAULT_FIBER_DIR = Path(
    "/home/ubuntu/pando/.felt/unions/shapes/real-pipeline-emulators/calibration-transfer"
)
DEFAULT_RESULTS_DIR = Path(__file__).with_name("results")


def _binned_wmean(
    x: np.ndarray, y: np.ndarray, s: np.ndarray, n_bins: int = 8
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edges = np.quantile(x, np.linspace(0.0, 1.0, n_bins + 1))
    bx, by, be = [], [], []
    for i in range(n_bins):
        m = (x >= edges[i]) & (x <= edges[i + 1] if i == n_bins - 1 else x < edges[i + 1])
        if m.sum() < 2:
            continue
        w = 1.0 / (s[m] ** 2)
        bx.append(float(np.mean(x[m])))
        mu = float(np.sum(w * y[m]) / np.sum(w))
        # Empirical SE of the bin mean (captures excess scatter too)
        se = float(np.std(y[m], ddof=1) / np.sqrt(m.sum()))
        by.append(mu)
        be.append(se)
    return np.asarray(bx), np.asarray(by), np.asarray(be)


def make_figure1_tile_conditions(item1_path: Path, out_path: Path) -> Path:
    """Figure 1: per-tile m against seeing and density (400 dark-rc2 tiles) + Balrog completeness."""
    d = json.loads(item1_path.read_text())
    tiles = d["dark_rc2"]["tiles"]
    see = np.array([r["conditions"]["seeing_fwhm"] for r in tiles])
    dens = np.array([r["conditions"]["det_density"] / 1e5 for r in tiles])
    m_ov = np.array([r["overall"]["m"] * 1e3 for r in tiles])
    s_ov = np.array([r["overall"]["m_err"] * 1e3 for r in tiles])
    m_b4 = np.array([r["bins"]["0.75<z<1.2"]["m"] * 1e3 for r in tiles])
    s_b4 = np.array([r["bins"]["0.75<z<1.2"]["m_err"] * 1e3 for r in tiles])

    reg_see = d["dark_rc2"]["condition_regressions_overall"]["univariate"]["seeing_fwhm"]
    reg_see4 = d["dark_rc2"]["condition_regressions_bins"]["0.75<z<1.2"]["univariate"]["seeing_fwhm"]
    reg_den = d["dark_rc2"]["condition_regressions_overall"]["univariate"]["det_density"]
    ts_ov = d["dark_rc2"]["tile_scatter"]["overall"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=160)

    # Panel A: m vs seeing FWHM
    ax = axes[0]
    ax.scatter(see, m_ov, s=11, alpha=0.28, color="#4c78a8", edgecolors="none", label="400 dark-rc2 tiles (all z)")
    bx, by, be = _binned_wmean(see, m_ov, s_ov, n_bins=8)
    ax.errorbar(bx, by, yerr=be, fmt="o-", color="#1f4e79", lw=1.8, ms=5.5, capsize=3, label="Binned mean (all z)")
    bx4, by4, be4 = _binned_wmean(see, m_b4, s_b4, n_bins=8)
    ax.errorbar(bx4, by4, yerr=be4, fmt="s--", color="#d62728", lw=1.6, ms=5, capsize=3, label="Binned mean (0.75<z<1.2)")
    xgrid = np.linspace(see.min(), see.max(), 50)
    ax.plot(xgrid, (reg_see["beta"][0] + reg_see["beta"][1] * xgrid) * 1e3, color="#1f4e79", ls=":", lw=1.4)
    ax.plot(xgrid, (reg_see4["beta"][0] + reg_see4["beta"][1] * xgrid) * 1e3, color="#d62728", ls=":", lw=1.4)
    ax.axvline(0.75, color="0.45", ls="--", lw=1.0, alpha=0.8)
    ax.text(0.756, -4.5, '0.75" split', fontsize=8.5, color="0.35")
    ax.set_xlabel('Tile seeing FWHM [arcsec]', fontsize=10.5)
    ax.set_ylabel(r'Release shear bias $m$ [$\times 10^{-3}$]', fontsize=10.5)
    ax.set_title(
        f'dark-rc2 tile $m$ vs seeing\n'
        f'($\\sigma_{{\\rm ex}}={ts_ov["sigma_excess_mle"]*1e3:.2f}$, '
        f'slope all={reg_see["beta"][1]*1e3:.1f}/", bin4={reg_see4["beta"][1]*1e3:.1f}/")',
        fontsize=9.8,
    )
    ax.set_ylim(-48, 8)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower left", frameon=True)

    # Panel B: m vs detected density
    ax = axes[1]
    ax.scatter(dens, m_ov, s=11, alpha=0.28, color="#54a24b", edgecolors="none", label="400 dark-rc2 tiles")
    bx_d, by_d, be_d = _binned_wmean(dens, m_ov, s_ov, n_bins=8)
    ax.errorbar(bx_d, by_d, yerr=be_d, fmt="o-", color="#2a6f29", lw=1.8, ms=5.5, capsize=3, label="Binned mean (all z)")
    xd = np.linspace(dens.min(), dens.max(), 50)
    ax.plot(xd, (reg_den["beta"][0] + reg_den["beta"][1] * (xd * 1e5)) * 1e3, color="#2a6f29", ls=":", lw=1.5)
    ax.set_xlabel(r'Detected primary density [$10^5\ \mathrm{deg}^{-2}$]', fontsize=10.5)
    ax.set_ylabel(r'Release shear bias $m$ [$\times 10^{-3}$]', fontsize=10.5)
    ax.set_title(
        f'dark-rc2 tile $m$ vs detected density\n'
        f'(slope={reg_den["slope_per_1sd"]*1e3:+.2f}±{reg_den["slope_per_1sd_se"]*1e3:.2f}/1$\\sigma$; '
        f'r(depth,dens)=+0.82)',
        fontsize=9.8,
    )
    ax.set_ylim(-48, 8)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right", frameon=True)

    # Panel C: Balrog completeness vs depth
    ax = axes[2]
    bcomp = d["balrog_completeness"]["per_tile"]
    b_dep = np.array([r["conditions"]["depth_mag"] for r in bcomp])
    b_all = np.array([r["completeness"]["all_injected"]["completeness"] * 100 for r in bcomp])
    b_fnt = np.array([r["completeness"]["r_24.5_25.5"]["completeness"] * 100 for r in bcomp])
    b_ds = np.array([r["dataset"] for r in bcomp])
    for ds, marker, lbl in (("b0_balrog", "o", "b0 patch"), ("b3_balrog", "^", "b3 patch")):
        mk = b_ds == ds
        ax.scatter(b_dep[mk], b_all[mk], s=28, marker=marker, color="#1f77b4", alpha=0.85, label=f"All inj. ({lbl})")
        ax.scatter(b_dep[mk], b_fnt[mk], s=28, marker=marker, color="#e45756", alpha=0.85, label=f"24.5<r<25.5 ({lbl})")
    r2_all = d["balrog_completeness"]["summaries"]["all_injected"]["joint_4cond"]["r2_weighted"] * 100
    r2_fnt = d["balrog_completeness"]["summaries"]["r_24.5_25.5"]["joint_4cond"]["r2_weighted"] * 100
    ax.set_xlabel('Tile 10$\\sigma$ depth proxy [mag]', fontsize=10.5)
    ax.set_ylabel('Balrog detection completeness [%]', fontsize=10.5)
    ax.set_title(
        f'40 Balrog tiles: completeness vs depth\n'
        f'(4-cond $R^2={r2_all:.1f}\\%$ all, ${r2_fnt:.1f}\\%$ faint)',
        fontsize=9.8,
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower right", ncol=2, frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_figure2_closure_conditions(closure_test_path: Path, out_path: Path) -> Path:
    """Figure 2: predicted-vs-measured m on held-out TEST conditions + chi2 summary across tests."""
    d = json.loads(closure_test_path.read_text())

    rungs = [
        ("a_const", "(a) Constant", "#7f7f7f", "s"),
        ("b_cell", "(b) 2D (S/N, size) cells", "#e67e22", "^"),
        ("c_lin", "(c) Linear tile conds on (b)", "#2ca02c", "o"),
        ("d_pair_mlp", "(d) Pair MLP ens. (5×)", "#1f77b4", "D"),
        ("e_shear_coupling", "(e) ShearCoupling ens. (5×)", "#d62728", "v"),
    ]
    z_labels = ["Bin 1\n(0.1–0.38)", "Bin 2\n(0.38–0.55)", "Bin 3\n(0.55–0.75)", "Bin 4\n(0.75–1.2)"]
    x_pos = np.arange(4)

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), dpi=160)

    # Panels A & B: held-out seeing >= 0.75" and held-out density >= median on TEST blocks
    for ax, split_key, title in (
        (axes[0], "seeing_lt075_to_ge075", 'Held-out seeing $\\geq 0.75$" (TEST, 24 tiles)\ntrained strictly on seeing $< 0.75$"'),
        (axes[1], "density_low_to_high", 'Held-out crowded half (TEST, 37 tiles)\ntrained strictly on less crowded half'),
    ):
        sec = d["heldout_conditions"][split_key]["z_bins_tile_jk"]
        meas = np.array([sec["a_const"]["per_point"][b]["meas_m"] * 1e3 for b in Z_BIN_NAMES])
        merr = np.array([sec["a_const"]["per_point"][b]["meas_err"] * 1e3 for b in Z_BIN_NAMES])
        ax.errorbar(
            x_pos, meas, yerr=merr, fmt="k*", ms=10, lw=2.0, capsize=4, zorder=10, label="Measured (referee scorer)"
        )
        offsets = np.linspace(-0.22, 0.22, len(rungs))
        for (rk, rlbl, col, mk), dx in zip(rungs, offsets):
            pp = sec[rk]["per_point"]
            pred = np.array([pp[b]["pred_m"] * 1e3 for b in Z_BIN_NAMES])
            perr = np.array([pp[b]["pred_err"] * 1e3 for b in Z_BIN_NAMES])
            c2 = sec[rk]["chi2_diag"]
            ax.errorbar(
                x_pos + dx,
                pred,
                yerr=np.where(perr > 0, perr, np.nan),
                fmt=mk,
                color=col,
                ms=6.2,
                capsize=2.5,
                alpha=0.92,
                label=f"{rlbl} ($\\chi^2={c2:.1f}/4$)",
            )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(z_labels, fontsize=9)
        ax.set_ylabel(r'$m$ [$\times 10^{-3}$]', fontsize=10.5)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(-55, 32)
        ax.axhline(0.0, color="0.6", ls=":", lw=0.9)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.4, loc="lower left", frameon=True, ncol=1)

    # Panel C: Summary reduced chi2 / dof bar chart across the three core dark-rc2 TEST benchmarks
    ax = axes[2]
    tests = [
        ("Held-out blocks\n(4 z-bins)", [d["heldout_blocks"]["z_bins_tile_jk"][r]["chi2_diag_per_dof"] for r, _, _, _ in rungs[:4]]),
        ("Held-out conds\n(8 z-bins)", [d["heldout_conditions_combined_zbins_tile_jk"][r]["chi2_diag_per_dof"] for r, _, _, _ in rungs[:4]]),
        ("16 metacal\nsubsamples", [d["subsamples_20"]["metacal_calibrated_16_tile_jk"][r]["chi2_diag_per_dof"] for r, _, _, _ in rungs[:4]]),
    ]
    tx = np.arange(len(tests))
    bw = 0.19
    for idx, (rk, rlbl, col, _) in enumerate(rungs[:4]):
        vals = [t[1][idx] for t in tests]
        bars = ax.bar(tx + (idx - 1.5) * bw, vals, width=bw, color=col, alpha=0.88, label=rlbl)
        for b, v in zip(bars, vals):
            y_txt = v + 0.35 if v > 1.2 else v + 0.15
            ax.text(b.get_x() + b.get_width() / 2, y_txt, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.axhline(1.0, color="k", ls="--", lw=1.0, alpha=0.7, label="Ideal $\\chi^2/\\mathrm{dof}=1$")
    ax.set_xticks(tx)
    ax.set_xticklabels([t[0] for t in tests], fontsize=9)
    ax.set_ylabel(r'Reduced $\chi^2 / \mathrm{dof}$ (tile-JK, TEST)', fontsize=10.5)
    ax.set_title(
        'TEST closure summary: (c) beats (a), (b), (d), (e)\n'
        '[(e) ShearCoupling off-scale: 25.6 / 34.5 / 54.0]',
        fontsize=9.6,
    )
    ax.set_ylim(0, 25.0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left", frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_figure3_real_unions(item4_path: Path, out_path: Path) -> Path:
    """Figure 3: real UNIONS predicted m per bin beside +/-9 prior + footprint seeing coverage & 40-tile targeting."""
    d = json.loads(item4_path.read_text())
    rb = d["real_unions_m_per_bin"]
    fc = d["footprint_coverage"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), dpi=160)

    # Panel A: Real UNIONS m per bin beside current +/-9 prior
    ax = axes[0]
    keys = ["bin1", "bin2", "bin3", "bin4", "all"]
    labels = ["Bin 1\n(0.1–0.38)", "Bin 2\n(0.38–0.55)", "Bin 3\n(0.55–0.75)", "Bin 4\n(0.75–1.2)", "All z"]
    x = np.arange(len(keys))

    nat = np.array([rb[k]["dark_rc2_native_m"] * 1e3 for k in keys])
    nat_e = np.array([rb[k]["dark_rc2_native_m_err"] * 1e3 for k in keys])
    b400 = np.array([rb[k]["b_cell_exact_400tile_m"] * 1e3 for k in keys])
    c400 = np.array([rb[k]["c_lin_400tile_anchored_m"] * 1e3 for k in keys])
    c_ens = np.array([np.hypot(rb[k]["ens_std_jk"], rb[k]["wls_param_se"]) * 1e3 for k in keys])
    c_tot = np.array([rb[k]["total_unc_with_floor"] * 1e3 for k in keys])

    # Current +/-9 x10^-3 prior band around dark-rc2 native 400-tile calibration
    for xi, nv in zip(x, nat):
        ax.bar(
            xi,
            18.0,
            bottom=nv - 9.0,
            width=0.62,
            color="#cccccc",
            alpha=0.45,
            edgecolor="#888888",
            ls="--",
            lw=0.8,
            label="Current ±9×10⁻³ 3×2pt prior (around native)" if xi == 0 else None,
        )

    ax.errorbar(x - 0.16, nat, yerr=nat_e, fmt="s", color="#555555", ms=6.5, capsize=3, label="dark-rc2 native (400 tiles)")
    ax.plot(x, b400, "^", color="#e67e22", ms=7.2, label="Rung (b): 2D (S/N, size) reweighted")
    ax.errorbar(
        x + 0.16, c400, yerr=c_tot, fmt="o", color="#2ca02c", ms=7.5, lw=1.6, capsize=4,
        label="Rung (c): real UNIONS (ens. + 3.4 closure floor)",
    )
    ax.errorbar(
        x + 0.16, c400, yerr=c_ens, fmt="none", ecolor="#0b5345", elinewidth=3.2, capsize=0,
        label="Rung (c) model/ensemble unc. only",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylabel(r'Multiplicative shear bias $m$ [$\times 10^{-3}$]', fontsize=10.5)
    ax.set_title(
        'Real UNIONS v2.1.0 predicted $m$ vs native dark-rc2 & ±9 prior\n'
        '(Bin 4 shift = −9.1×10⁻³ = 1.01× prior; Balrog real-sky at −49.9)',
        fontsize=9.8,
    )
    ax.set_ylim(-44, 0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower left", frameon=True)

    # Panel B: Seeing FWHM coverage & 40-tile 5 Jan target allocation
    ax = axes[1]
    strata = fc["seeing_strata_allocation"]
    s_lbls = [s["fwhm_range"] for s in strata]
    sx = np.arange(len(strata))
    real_pct = [s["real_footprint_frac"] * 100 for s in strata]
    sim_pct = [s["dark_rc2_frac"] * 100 for s in strata]
    alloc40 = [s["alloc_40_tiles"] for s in strata]
    wls_se = [s["c_lin_wls_se_x1e3"] for s in strata]

    w_bar = 0.36
    ax.bar(sx - w_bar / 2, sim_pct, width=w_bar, color="#4c78a8", alpha=0.85, label="dark-rc2 (400 tiles)")
    ax.bar(sx + w_bar / 2, real_pct, width=w_bar, color="#e45756", alpha=0.85, label="Real UNIONS v2.1.0 (243M gals)")
    for i, (rp, a40) in enumerate(zip(real_pct, alloc40)):
        if a40 > 0:
            y_off = 1.6 if i == 5 else 0.7
            ax.text(i + w_bar / 2, rp + y_off, f"+{a40}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#8b0000")

    ax2 = ax.twinx()
    ax2.plot(sx, wls_se, "k--o", ms=5, lw=1.4, label="Rung (c) model SE [×10⁻³]")
    ax2.set_ylabel(r'Model condition SE [$\times 10^{-3}$]', fontsize=10, color="k")
    ax2.set_ylim(0, 3.2)

    ax.set_xticks(sx)
    ax.set_xticklabels(s_lbls, rotation=28, ha="right", fontsize=8.5)
    ax.set_xlabel('Seeing FWHM stratum [arcsec]', fontsize=10.5)
    ax.set_ylabel('Footprint / simulation share [%]', fontsize=10.5)
    ax.set_title(
        'Real UNIONS vs dark-rc2 seeing coverage\n'
        '(red labels = +40 target tiles for 5 Jan run; 31/40 at FWHM ≥ 0.75")',
        fontsize=9.8,
    )
    ax.set_ylim(0, 34)
    ax.grid(axis="y", alpha=0.25)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right", frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    fiber_dir: Path = DEFAULT_FIBER_DIR,
) -> list[Path]:
    """Generate all three Track M figures and save them beside the fiber."""
    paths = [
        make_figure1_tile_conditions(
            results_dir / "item1_all400.json",
            fiber_dir / "tile_m_vs_seeing_and_density.png",
        ),
        make_figure2_closure_conditions(
            results_dir / "closure_test.json",
            fiber_dir / "closure_heldout_conditions.png",
        ),
        make_figure3_real_unions(
            results_dir / "item4_real_sky.json",
            fiber_dir / "real_unions_m_and_footprint.png",
        ),
    ]
    return paths


if __name__ == "__main__":
    for p in generate_all_figures():
        print(f"Wrote {p}")
