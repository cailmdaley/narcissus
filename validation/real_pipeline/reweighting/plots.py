"""Figures for the real-population reweighting audit.

Saves figures beside the fiber:
  1. per_cell_m_and_occupancy.png: 4x4 grid (one row per tomographic bin):
     (col 0) dark-rc2 per-cell m [x 10^-3] with tile-JK error,
     (col 1) dark-rc2 weight occupancy [%],
     (col 2) real UNIONS v2.1.0 weight occupancy [%],
     (col 3) occupancy ratio (real / sim) highlighting where weight shifts.
  2. reweighting_variants_vs_prior.png: m per bin under every variant in item 3
     with tile-JK errors, beside native dark-rc2, Route A, Route B, and the +/-9 prior.
  3. gap_and_sim_closure.png: (left) exact Route B -> Route A gap decomposition
     waterfall per bin; (right) dark-rc2 simulation closure self-tests vs resolution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

M_PRIOR_X1E3 = 9.0
BIN_KEYS = ("bin1", "bin2", "bin3", "bin4")
BIN_LABELS = (
    "Bin 1 (0.10–0.38)",
    "Bin 2 (0.38–0.55)",
    "Bin 3 (0.55–0.75)",
    "Bin 4 (0.75–1.20)",
)


def _edge_tick_labels(edges: list[float], lo: float, hi: float, fmt: str) -> list[str]:
    vals = [lo, *edges, hi]
    return [f"{vals[i]:{fmt}}–{vals[i + 1]:{fmt}}" for i in range(len(vals) - 1)]


def plot_per_cell_m_and_occupancy(res: dict[str, Any], out_path: Path) -> Path:
    """4x4 panel: per-cell m, simulated occupancy, real v2.1.0 occupancy, and ratio."""
    cmap_data = res["cell_maps"]["g6x5"]
    sn_labels = _edge_tick_labels(cmap_data["snr_edges"], 10.0, 500.0, ".0f")
    sz_labels = _edge_tick_labels(cmap_data["size_edges"], 0.4, 9.0, ".2f")

    fig, axes = plt.subplots(4, 4, figsize=(17.5, 14.5), constrained_layout=True)

    for row, (bkey, blab) in enumerate(zip(BIN_KEYS, BIN_LABELS)):
        b = cmap_data["bins"][bkey]
        m_mat = np.asarray(b["m_cell"], dtype=np.float64) * 1e3
        e_mat = np.asarray(b["m_cell_err"], dtype=np.float64) * 1e3
        sim_w = np.asarray(b["sim_w_frac"], dtype=np.float64) * 100.0
        real_w = np.asarray(b["real_w_frac"], dtype=np.float64) * 100.0
        ratio = np.divide(
            real_w,
            sim_w,
            out=np.full_like(real_w, np.nan),
            where=sim_w > 1e-4,
        )
        log2_ratio = np.log2(np.clip(ratio, 0.25, 4.0))

        # Col 0: per-cell m
        ax = axes[row, 0]
        im0 = ax.imshow(m_mat, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-120, vmax=60)
        for i in range(m_mat.shape[0]):
            for j in range(m_mat.shape[1]):
                if np.isfinite(m_mat[i, j]):
                    txt_c = "white" if (m_mat[i, j] < -65 or m_mat[i, j] > 35) else "black"
                    ax.text(
                        j,
                        i,
                        f"{m_mat[i, j]:+.0f}\n±{e_mat[i, j]:.0f}",
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color=txt_c,
                    )
        if row == 0:
            ax.set_title("dark-rc2 per-cell $m$ [$\\times 10^{-3}$]", fontsize=10, fontweight="bold")
        ax.set_ylabel(f"{blab}\nS/N bin", fontsize=8.5, fontweight="bold")
        ax.set_yticks(range(len(sn_labels)))
        ax.set_yticklabels(sn_labels, fontsize=7.5)

        # Col 1: simulated weight occupancy
        ax = axes[row, 1]
        vmax_occ = 15.0
        im1 = ax.imshow(sim_w, origin="lower", aspect="auto", cmap="YlGnBu", vmin=0, vmax=vmax_occ)
        for i in range(sim_w.shape[0]):
            for j in range(sim_w.shape[1]):
                txt_c = "white" if sim_w[i, j] > 0.55 * vmax_occ else "black"
                ax.text(j, i, f"{sim_w[i, j]:.1f}%", ha="center", va="center", fontsize=7.0, color=txt_c)
        if row == 0:
            ax.set_title("dark-rc2 weight occupancy [%]", fontsize=10, fontweight="bold")
        ax.set_yticks(range(len(sn_labels)))
        ax.set_yticklabels([])

        # Col 2: real UNIONS v2.1.0 weight occupancy
        ax = axes[row, 2]
        ax.imshow(real_w, origin="lower", aspect="auto", cmap="YlGnBu", vmin=0, vmax=vmax_occ)
        for i in range(real_w.shape[0]):
            for j in range(real_w.shape[1]):
                txt_c = "white" if real_w[i, j] > 0.55 * vmax_occ else "black"
                ax.text(j, i, f"{real_w[i, j]:.1f}%", ha="center", va="center", fontsize=7.0, color=txt_c)
        if row == 0:
            ax.set_title("Real UNIONS v2.1.0 weight occupancy [%]", fontsize=10, fontweight="bold")
        ax.set_yticks(range(len(sn_labels)))
        ax.set_yticklabels([])

        # Col 3: real / sim ratio
        ax = axes[row, 3]
        im3 = ax.imshow(log2_ratio, origin="lower", aspect="auto", cmap="PuOr_r", vmin=-2.0, vmax=2.0)
        for i in range(ratio.shape[0]):
            for j in range(ratio.shape[1]):
                if np.isfinite(ratio[i, j]):
                    txt_c = "white" if abs(log2_ratio[i, j]) > 1.1 else "black"
                    ax.text(j, i, f"{ratio[i, j]:.2f}×", ha="center", va="center", fontsize=7.0, color=txt_c)
        if row == 0:
            ax.set_title("Weight ratio (Real v2.1.0 / dark-rc2)", fontsize=10, fontweight="bold")
        ax.set_yticks(range(len(sn_labels)))
        ax.set_yticklabels([])

        for col in range(4):
            a = axes[row, col]
            a.set_xticks(range(len(sz_labels)))
            if row == 3:
                a.set_xticklabels(sz_labels, fontsize=7.5, rotation=25, ha="right")
                a.set_xlabel("$T / T_{\\rm PSF}$ bin", fontsize=8.5)
            else:
                a.set_xticklabels([])

        if row == 3:
            fig.colorbar(im0, ax=axes[:, 0], location="bottom", shrink=0.85, pad=0.02, label="$m \\times 10^3$")
            fig.colorbar(im1, ax=axes[:, 1:3], location="bottom", shrink=0.55, pad=0.02, extend="max", label="Cell weight [%]")
            cb3 = fig.colorbar(im3, ax=axes[:, 3], location="bottom", shrink=0.85, pad=0.02, label="Real / Sim weight")
            cb3.set_ticks([-2, -1, 0, 1, 2])
            cb3.set_ticklabels(["0.25×", "0.5×", "1×", "2×", "4×"])

    fig.suptitle(
        "Per-cell shear bias $m$ and weight occupancy: dark-rc2 (400 tiles) vs Real UNIONS v2.1.0 (98 patches, 6×5 grid)",
        fontsize=12,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_variants_vs_prior(res: dict[str, Any], out_path: Path) -> Path:
    """m per bin across all reweighting variants with tile-JK errors, beside native and +/-9 prior."""
    nat = res["native_dark_rc2_400"]
    v = res["variants_400tile_real_v210"]
    ra = res["route_a_reproduction"]
    rb = res["gap_decomposition_route_b_to_a"]["steps"]["step0_route_b"]
    f3d = res["fwhm_stratified_3d_reweighting"]
    see_shift = res["track_m_seeing"]["per_bin_shift_from_400tile"]

    # Ordered list of rows to display in each bin panel
    rows_spec: list[tuple[str, str, str, Any]] = [
        ("Native dark-rc2 (400 tiles)", "#222222", "D", lambda b: (nat[b]["m"], nat[b]["m_err"])),
        ("Route A (gain.npz v2.0.1 cnt, 8×6)", "#c0392b", "X", lambda b: (ra[b]["m"], ra[b]["m_err"])),
        ("Route B (Track M IPF, 200t all-z 6×5)", "#8e44ad", "P", lambda b: (rb[b]["m"], rb[b]["m_err"])),
        ("6×5 within-z, weight (drop20)", "#1f77b4", "o", lambda b: (v["g6x5__within_z__weight__drop_20"][b]["m"], v["g6x5__within_z__weight__drop_20"][b]["m_err_dyn"])),
        ("6×5 within-z, count (drop20)", "#5dade2", "s", lambda b: (v["g6x5__within_z__count__drop_20"][b]["m"], v["g6x5__within_z__count__drop_20"][b]["m_err_dyn"])),
        ("6×5 all-z, weight (drop20)", "#7f8c8d", "^", lambda b: (v["g6x5__all_z__weight__drop_20"][b]["m"], v["g6x5__all_z__weight__drop_20"][b]["m_err_dyn"])),
        ("8×6 (gain edges) v2.1.0, wt (drop20)", "#2980b9", "o", lambda b: (v["gain_8x6__within_z__weight__drop_20"][b]["m"], v["gain_8x6__within_z__weight__drop_20"][b]["m_err_dyn"])),
        ("8×6 (gain edges) v2.1.0, cnt (drop20)", "#85c1e9", "s", lambda b: (v["gain_8x6__within_z__count__drop_20"][b]["m"], v["gain_8x6__within_z__count__drop_20"][b]["m_err_dyn"])),
        ("10×10 within-z, weight (drop20)", "#16a085", "o", lambda b: (v["g10x10__within_z__weight__drop_20"][b]["m"], v["g10x10__within_z__weight__drop_20"][b]["m_err_dyn"])),
        ("10×10 within-z, weight (drop100)", "#1abc9c", "v", lambda b: (v["g10x10__within_z__weight__drop_100"][b]["m"], v["g10x10__within_z__weight__drop_100"][b]["m_err_dyn"])),
        ("10×10 within-z, weight (merge20)", "#117a65", "<", lambda b: (v["g10x10__within_z__weight__merge_20"][b]["m"], v["g10x10__within_z__weight__merge_20"][b]["m_err_dyn"])),
        ("10×10 within-z, weight (cap10)", "#48c9b0", ">", lambda b: (v["g10x10__within_z__weight__cap_10"][b]["m"], v["g10x10__within_z__weight__cap_10"][b]["m_err_dyn"])),
        ("10×10 within-z, count (drop20)", "#76d7c4", "s", lambda b: (v["g10x10__within_z__count__drop_20"][b]["m"], v["g10x10__within_z__count__drop_20"][b]["m_err_dyn"])),
        ("10×10 all-z, weight (drop20)", "#95a5a6", "^", lambda b: (v["g10x10__all_z__weight__drop_20"][b]["m"], v["g10x10__all_z__weight__drop_20"][b]["m_err_dyn"])),
        ("20×20 within-z, weight (drop20)", "#d35400", "o", lambda b: (v["g20x20__within_z__weight__drop_20"][b]["m"], v["g20x20__within_z__weight__drop_20"][b]["m_err_dyn"])),
        ("20×20 within-z, weight (drop100)", "#e67e22", "v", lambda b: (v["g20x20__within_z__weight__drop_100"][b]["m"], v["g20x20__within_z__weight__drop_100"][b]["m_err_dyn"])),
        ("20×20 within-z, weight (merge20)", "#a04000", "<", lambda b: (v["g20x20__within_z__weight__merge_20"][b]["m"], v["g20x20__within_z__weight__merge_20"][b]["m_err_dyn"])),
        ("20×20 within-z, weight (cap10)", "#f39c12", ">", lambda b: (v["g20x20__within_z__weight__cap_10"][b]["m"], v["g20x20__within_z__weight__cap_10"][b]["m_err_dyn"])),
        ("20×20 all-z, weight (drop20)", "#bdc3c7", "^", lambda b: (v["g20x20__all_z__weight__drop_20"][b]["m"], v["g20x20__all_z__weight__drop_20"][b]["m_err_dyn"])),
        ("10×10 within-z + Track M seeing slope", "#2c3e50", "*", lambda b: (v["g10x10__within_z__weight__drop_20"][b]["m"] + see_shift[b], v["g10x10__within_z__weight__drop_20"][b]["m_err_dyn"])),
        ("3D (FWHM × 6×5) direct reweight", "#27ae60", "*", lambda b: (f3d["g6x5"][b]["m"], f3d["g6x5"][b]["m_err"])),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(18.5, 9.2), sharey=True, constrained_layout=True)
    y_pos = np.arange(len(rows_spec))

    for col, (bkey, blab) in enumerate(zip(BIN_KEYS, BIN_LABELS)):
        ax = axes[col]
        m_nat = nat[bkey]["m"] * 1e3
        ax.axvspan(m_nat - M_PRIOR_X1E3, m_nat + M_PRIOR_X1E3, color="#d5dbdb", alpha=0.35, label="Native ±9 prior" if col == 0 else None)
        ax.axvline(m_nat, color="#222222", linestyle="--", linewidth=1.0, alpha=0.8)

        for idx, (label, color, marker, fn) in enumerate(rows_spec):
            m_val, m_err = fn(bkey)
            ax.errorbar(
                m_val * 1e3,
                idx,
                xerr=m_err * 1e3,
                fmt=marker,
                color=color,
                markersize=6.5 if marker != "*" else 8.5,
                capsize=2.5,
                linewidth=1.3,
            )

        ax.axhline(2.5, color="#bbbbbb", linestyle=":", linewidth=0.9)
        ax.axhline(18.5, color="#bbbbbb", linestyle=":", linewidth=0.9)
        ax.set_title(blab, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("$m$ [$\\times 10^{-3}$]", fontsize=9.5)
        ax.grid(axis="x", alpha=0.3)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([r[0] for r in rows_spec], fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower left", fontsize=8.5)

    fig.suptitle(
        "UNIONS v2.1.0 reweighted shear bias $m$ across all 400 dark-rc2 tiles (tile-JK errors; shaded band = native ±9 × 10⁻³ prior)",
        fontsize=12,
        fontweight="bold",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_gap_and_sim_closure(res: dict[str, Any], out_path: Path) -> Path:
    """Two-panel summary: Route B -> Route A gap decomposition + simulation closure self-tests."""
    fig, (ax_gap, ax_cl) = plt.subplots(1, 2, figsize=(15.5, 6.2), constrained_layout=True)

    # Panel A: Grouped bar chart of Route B -> Route A gap components
    deltas = res["gap_decomposition_route_b_to_a"]["deltas"]
    step_spec = [
        ("1_tiles_200_to_400", "200t → 400t"),
        ("2_allz_to_within_z", "All-z → Within-z"),
        ("3a_ipf_to_true2d_sn200", "IPF → True 2D\n(S/N<200)"),
        ("3b_sn200_to_full_snr", "S/N<200 →\nFull S/N<500"),
        ("4_grid_6x5_to_8x6", "6×5 → 8×6\ngrid"),
        ("5_weight_to_count_ratio", "Weight →\nCount"),
        ("6_v210_to_v201_gain_npz", "v2.1.0 → v2.0.1\n(gain.npz)"),
    ]
    x = np.arange(len(step_spec))
    width = 0.19
    colors = ["#2e86c1", "#28b463", "#f39c12", "#c0392b"]
    for bi, (bkey, blab, col) in enumerate(zip(BIN_KEYS, BIN_LABELS, colors)):
        vals = [deltas[k][bkey]["dm"] * 1e3 for k, _ in step_spec]
        errs = [deltas[k][bkey]["dm_err"] * 1e3 for k, _ in step_spec]
        ax_gap.bar(
            x + (bi - 1.5) * width,
            vals,
            width=width,
            yerr=errs,
            capsize=2,
            color=col,
            alpha=0.88,
            label=blab,
        )
    ax_gap.axhline(0.0, color="black", linewidth=0.9)
    ax_gap.set_xticks(x)
    ax_gap.set_xticklabels([lab for _, lab in step_spec], fontsize=8.0)
    ax_gap.set_ylabel("$\\Delta m$ [$\\times 10^{-3}$] (step contribution)", fontsize=9.5)
    ax_gap.set_title("Exact telescoping decomposition: Route B → Route A", fontsize=10.5, fontweight="bold")
    ax_gap.legend(fontsize=8.0, loc="lower left")
    ax_gap.grid(axis="y", alpha=0.3)

    # Panel B: Simulation closure self-tests (residual = pred - truth, x 10^-3) across resolutions
    sc = res["simulation_closure"]
    tests = [
        ("Null: Half A → Half B (bin 4)", [sc["test4e_null_halfA_to_halfB"][g]["drop_20"]["bin4"] for g in ("g6x5", "g10x10", "g20x20")]),
        ("All-z Half A → Bin 4 Half B", [sc["test4b_allz_halfA_to_zbin_halfB"][g]["drop_20"]["weight"]["bin4"] for g in ("g6x5", "g10x10", "g20x20")]),
        ("Bins 1–3 → Bin 4 (400t)", [sc["test4c_bins123_to_bin4"][g]["drop_20"]["weight"] for g in ("g6x5", "g10x10", "g20x20")]),
        ("Low → High density (bin 4)", [sc["test4d_density_low_to_high"][g]["drop_20"]["bin4"] for g in ("g6x5", "g10x10", "g20x20")]),
        ("Seeing <0.75\" → ≥0.75\" (all)", [sc["test4a_seeing_lt075_to_ge075"][g]["drop_20"]["weight"]["all"] for g in ("g6x5", "g10x10", "g20x20")]),
        ("Seeing <0.75\" → ≥0.75\" (bin 4)", [sc["test4a_seeing_lt075_to_ge075"][g]["drop_20"]["weight"]["bin4"] for g in ("g6x5", "g10x10", "g20x20")]),
    ]
    y_t = np.arange(len(tests))
    g_colors = ["#1f77b4", "#16a085", "#d35400"]
    g_labels = ["6×5 (30 cells)", "10×10 (100 cells)", "20×20 (400 cells)"]
    offsets = [-0.22, 0.0, 0.22]
    ax_cl.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
    for gi, (gcol, glab, off) in enumerate(zip(g_colors, g_labels, offsets)):
        resids = [t[1][gi]["resid"] * 1e3 for t in tests]
        errs = [t[1][gi]["resid_err"] * 1e3 for t in tests]
        ax_cl.errorbar(
            resids,
            y_t + off,
            xerr=errs,
            fmt="o",
            color=gcol,
            capsize=3,
            label=glab,
        )
    ax_cl.set_yticks(y_t)
    ax_cl.set_yticklabels([t[0] for t in tests], fontsize=8.5)
    ax_cl.invert_yaxis()
    ax_cl.set_xlabel("Closure residual $m_{\\rm reweight} - m_{\\rm truth}$ [$\\times 10^{-3}$]", fontsize=9.5)
    ax_cl.set_title("dark-rc2 known-truth closure tests (drop20, weight ratio)", fontsize=10.5, fontweight="bold")
    ax_cl.legend(fontsize=8.5, loc="upper left")
    ax_cl.grid(axis="x", alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def generate_all_figures(res: dict[str, Any], *, fig_dir: Path) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_per_cell_m_and_occupancy(res, fig_dir / "per_cell_m_and_occupancy.png"),
        plot_variants_vs_prior(res, fig_dir / "reweighting_variants_vs_prior.png"),
        plot_gap_and_sim_closure(res, fig_dir / "gap_and_sim_closure.png"),
    ]
