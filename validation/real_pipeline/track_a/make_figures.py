"""Generate the three Track A figures beside the fiber from frozen results JSONs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..schema import Z_BIN_NAMES

FIBER_DIR = Path(
    "/home/ubuntu/pando/.felt/unions/shapes/real-pipeline-emulators/weights-and-estimators"
)

# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "rung1_baseline": "#4D4D4D",
    "rung2_plugin": "#E69F00",
    "rung3_direct": "#0072B2",
    "rung4_emulator": "#D55E00",
    "rung5_score": "#009E73",
    "rung6_blend": "#CC79A7",
}


def plot_rung_info_vs_m(data: dict, out_path: Path) -> None:
    """Plot shear information (I/I_rel) against m (x1e-3) and reconciled sigma(S8)."""
    dt = data["dark_rc2_test_tile_jk"]
    db = data["dark_rc2_test_block_jk"]
    pr_t = data["dark_rc2_test_paired_vs_release_tile_jk"]
    rungs = data["rungs"]
    s8_3x2 = data["s8_3x2pt"]
    rel_info = dt["release"]["overall"]["shear_info"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel 1: I/I_rel vs m (excluding extreme exploiting outliers with |m| > 80e-3, annotated)
    ax1.axhline(0.0, color="0.3", ls="-", lw=0.8, alpha=0.6)
    ax1.axhspan(-9.0, 9.0, color="#E0E0E0", alpha=0.35, label="Reconciled m prior (±9)")
    ax1.axvline(1.0, color="0.5", ls=":", lw=1.0)
    esc_ratio = dt["escore"]["overall"]["shear_info"] / rel_info
    ax1.axvline(esc_ratio, color="#009E73", ls="--", lw=1.0, alpha=0.7, label=f"e_score ({esc_ratio:.3f}×)")

    exploits: list[str] = []
    seen_rungs: set[str] = set()
    markers = {
        "rung1_baseline": "o",
        "rung2_plugin": "s",
        "rung3_direct": "^",
        "rung4_emulator": "D",
        "rung5_score": "*",
        "rung6_blend": "v",
    }
    labels_rung = {
        "rung1_baseline": "Rung 1: Baselines",
        "rung2_plugin": "Rung 2: Plug-in R/V",
        "rung3_direct": "Rung 3: Direct diff.",
        "rung4_emulator": "Rung 4: Emulator",
        "rung5_score": "Rung 5: Cond. score",
        "rung6_blend": "Rung 6: Blend cut",
    }

    for cname, res in dt.items():
        rung = rungs[cname]
        if rung == "rung6_blend":
            continue
        ov = res["overall"]
        m_v = ov["m"] * 1e3
        m_e_t = ov["m_err"] * 1e3
        m_e_b = db[cname]["overall"]["m_err"] * 1e3
        ir = ov["shear_info"] / rel_info
        ir_e = pr_t.get(cname, {}).get("overall", {}).get("info_gain_ratio_err", 0.0)

        if abs(m_v) > 80.0 or ir > 1.8:
            exploits.append(f"{cname}: I/I_rel={ir:.2f}, m={m_v:+.0f}")
            continue

        lbl = labels_rung[rung] if rung not in seen_rungs else None
        seen_rungs.add(rung)
        ms = 11 if rung == "rung5_score" else 7
        ax1.errorbar(
            ir,
            m_v,
            xerr=ir_e,
            yerr=m_e_t,
            fmt=markers[rung],
            color=PALETTE[rung],
            ms=ms,
            capsize=2.5,
            lw=1.3,
            label=lbl,
            zorder=4,
        )
        # Lighter thin bar for 5-block JK error
        ax1.errorbar(
            ir, m_v, yerr=m_e_b, fmt="none", color=PALETTE[rung], alpha=0.30, lw=3.0, zorder=3
        )
        short = (
            cname.replace("direct_", "dir:")
            .replace("plugin_", "plug:")
            .replace("score_", "sc:")
            .replace("emu_", "emu:")
            .replace("_branch", "")
            .replace("_mlp", "")
            .replace("_noneigh", "-noN")
        )
        # Explicit offsets so clustered points remain legible without overlaps
        offsets_map: dict[str, tuple[int, int, str]] = {
            "release": (-46, 5, "left"),
            "snr_gt_12": (7, 4, "left"),
            "snr_gt_15": (7, 4, "left"),
            "snr_gt_20": (7, 4, "left"),
            "size_gt_07": (7, 4, "left"),
            "size_gt_10": (7, 4, "left"),
            "cell_iv": (-48, 8, "left"),
            "escore": (-44, 7, "left"),
            "plugin_snr_size": (9, -8, "left"),
            "plugin_ngmix_branch": (7, 4, "left"),
            "plugin_all_obs_noneigh": (9, 5, "left"),
            "plugin_all_obs": (9, -10, "left"),
            "direct_snr_size_quad": (-18, -18, "left"),
            "direct_ngmix_no_err_mlp": (10, -2, "left"),
            "direct_ngmix_3d_quad": (10, -14, "left"),
            "direct_ngmix_branch_mlp": (8, 5, "left"),
            "direct_ngmix_branch_mlp_mpen500": (8, 5, "left"),
            "direct_all_obs_noneigh_mlp_mpen500": (-118, -12, "left"),
            "direct_all_obs_mlp_mpen500": (-102, 8, "left"),
            "emu_snr_size_quad": (8, 4, "left"),
            "emu_ngmix_3d_quad": (8, 4, "left"),
            "score_snr_size": (-14, -22, "left"),
            "score_ngmix_no_err": (-82, -16, "left"),
            "score_ngmix_branch": (9, 8, "left"),
            "score_ngmix_branch_mpen500": (-104, -5, "left"),
            "score_all_obs_noneigh_mpen500": (-90, 12, "left"),
        }
        dx, dy, ha = offsets_map.get(cname, (6, 4, "left"))
        need_arrow = abs(dx) > 12 or abs(dy) > 12
        ax1.annotate(
            short,
            (ir, m_v),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=7.2,
            color="0.15",
            arrowprops={"arrowstyle": "-", "color": "0.55", "lw": 0.65, "shrinkA": 2, "shrinkB": 3}
            if need_arrow
            else None,
        )

    ax1.set_xlim(0.70, 1.35)
    ax1.set_ylim(-55.0, 12.0)

    if exploits:
        ax1.text(
            0.02,
            0.03,
            "Off-scale static-vs-branch exploit:\n" + "\n".join(exploits),
            transform=ax1.transAxes,
            fontsize=7.5,
            bbox={"boxstyle": "round,pad=0.35", "fc": "#FFF3CD", "ec": "#D55E00", "alpha": 0.9},
        )

    ax1.set_xlabel(r"Shear information relative to release ($I / I_{\mathrm{release}}$)", fontsize=10.5)
    ax1.set_ylabel(r"Multiplicative shear bias $m$ [$\times 10^{-3}$] (dark-rc2 test)", fontsize=10.5)
    ax1.set_title("Dark-rc2 test: shear information vs bias (solid=100-tile JK, faint=5-block JK)", fontsize=10.5)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    # Panel 2: Reconciled 3x2pt sigma(S8) (fixed vs scaled m prior) for key rungs
    key_order = [
        k
        for k in dt
        if rungs[k] != "rung6_blend"
        and abs(dt[k]["overall"]["m"] * 1e3) < 80.0
        and dt[k]["overall"]["shear_info"] / rel_info < 1.8
    ]
    y_pos = np.arange(len(key_order))
    ds8_fix = [s8_3x2[k]["fixed"]["delta_sigma_s8_pct"] for k in key_order]
    ds8_scl = [s8_3x2[k]["scaled"]["delta_sigma_s8_pct"] for k in key_order]
    colors = [PALETTE[rungs[k]] for k in key_order]

    ax2.axvline(0.0, color="0.3", ls="-", lw=0.8)
    ax2.axvline(-1.0, color="0.5", ls=":", lw=0.9, label="−1% win threshold")
    ax2.barh(y_pos - 0.18, ds8_fix, height=0.34, color=colors, alpha=0.9, label="Fixed prior (±9, ρ=0.7)")
    ax2.barh(
        y_pos + 0.18,
        ds8_scl,
        height=0.34,
        color=colors,
        alpha=0.38,
        hatch="//",
        edgecolor="0.3",
        lw=0.6,
        label="Scaled prior (blend + Balrog gap)",
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(key_order, fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlabel(r"$\Delta \sigma(S_8)$ vs release [%] (UNIONS 3×2pt)", fontsize=10.5)
    ax2.set_title("3×2pt σ(S8): fixed vs scaled reconciled m prior", fontsize=10.5)
    ax2.grid(True, axis="x", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_blend_frontier(blend_val: dict, test_data: dict, out_path: Path) -> None:
    """Plot Rung 6 blend removal curve and (|m|, I/I_rel) frontier vs raised S/N & size cuts."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))

    # Panel 1: Blend removal curves on val (with test AUCs annotated if available)
    abl = blend_val["auc_metrics"]["ablations"]
    test_auc = test_data.get("blend_test_auc", {})
    fs_styles = [
        ("all_obs", "All obs (34 cols)", "#0072B2", "-o"),
        ("all_obs_noneigh", "All obs no-NEIGH (29 cols)", "#56B4E9", "--s"),
        ("ngmix_branch", "ngmix per-branch (7 cols)", "#009E73", "-^"),
        ("snr_size", "(S/N, size) only (2 cols)", "#E69F00", "-.d"),
        ("neigh_flags", "NEIGH + flags only (8 cols)", "#CC79A7", ":v"),
    ]
    ax1.plot([0, 40], [0, 40], color="0.6", ls="--", lw=1.0, label="Random cut (AUC 0.500)")
    for fs, label, col, sty in fs_styles:
        if fs not in abl:
            continue
        rc = abl[fs]["removal_curve"]
        xs = [0.0] + [rc[k]["cut_frac"] * 100.0 for k in ("5pct", "10pct", "20pct", "30pct", "40pct")]
        ys = [0.0] + [
            rc[k]["blends_removed_frac"] * 100.0
            for k in ("5pct", "10pct", "20pct", "30pct", "40pct")
        ]
        va_auc = abl[fs]["val_auc"]
        te_str = f", test {test_auc[fs]['test_auc']:.3f}" if fs in test_auc else ""
        ax1.plot(xs, ys, sty, color=col, lw=1.8, ms=5, label=f"{label} (val {va_auc:.3f}{te_str})")

    ax1.set_xlabel("Fraction of galaxies cut [%]", fontsize=10.5)
    ax1.set_ylabel("Fraction of truth blends (N_TRUTH > 1) removed [%]", fontsize=10.5)
    ax1.set_title("Full-scale blend classifier removal curve (2.88M train / 1.41M val)", fontsize=10.5)
    ax1.set_xlim(0, 42)
    ax1.set_ylim(0, 56)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.0, framealpha=0.92)

    # Panel 2: Frontier of |m| vs shear information retained (I/I_rel) on val + test points
    fr = blend_val["frontier"]
    rel_i_va = fr["release"]["overall"]["shear_info"]

    def _pts(names: list[str], src: dict, r_info: float):
        xs = [src[n]["overall"]["shear_info"] / r_info for n in names if n in src]
        ys = [abs(src[n]["overall"]["m"]) * 1e3 for n in names if n in src]
        ye = [src[n]["overall"]["m_err"] * 1e3 for n in names if n in src]
        return np.array(xs), np.array(ys), np.array(ye)

    for grp_label, names, col, mk, ls in [
        (
            "Raised S/N cut (10→30, val)",
            ["release", "snr_gt_12", "snr_gt_15", "snr_gt_20", "snr_gt_25", "snr_gt_30"],
            "#4D4D4D",
            "o",
            "-",
        ),
        (
            "Raised size cut (0.4→1.0, val)",
            ["release", "size_gt_07", "size_gt_10"],
            "#E69F00",
            "s",
            "--",
        ),
        (
            "Blend cut: ngmix_branch (10–40%, val)",
            [
                "release",
                "blend_cut_ngmix_branch_10pct",
                "blend_cut_ngmix_branch_20pct",
                "blend_cut_ngmix_branch_30pct",
                "blend_cut_ngmix_branch_40pct",
            ],
            "#009E73",
            "^",
            "-",
        ),
        (
            "Blend cut: all_obs (10–40%, val — SExtractor bias!)",
            [
                "release",
                "blend_cut_all_obs_10pct",
                "blend_cut_all_obs_20pct",
                "blend_cut_all_obs_30pct",
                "blend_cut_all_obs_40pct",
            ],
            "#D55E00",
            "D",
            "-.",
        ),
        (
            "Smooth blend down-weight: ngmix (p=2,4,8, val)",
            ["release", "blend_dw_ngmix_branch_p2", "blend_dw_ngmix_branch_p4", "blend_dw_ngmix_branch_p8"],
            "#0072B2",
            "v",
            ":",
        ),
    ]:
        xs, ys, ye = _pts(names, fr, rel_i_va)
        ax2.errorbar(xs, ys, yerr=ye, fmt=f"{mk}{ls}", color=col, capsize=2.5, lw=1.6, ms=5.5, label=grp_label)

    # Overlay key dark-rc2 test-block learned |m|-penalised direct & score points!
    dt = test_data["dark_rc2_test_tile_jk"]
    rel_i_te = dt["release"]["overall"]["shear_info"]
    for cname, lbl, col, mk in [
        ("direct_ngmix_branch_mlp_mpen500", "Rung 3 |m|-pen (ngmix, test)", "#0072B2", "P"),
        ("score_ngmix_branch_mpen500", "Rung 5 |m|-pen score (ngmix, test)", "#009E73", "*"),
    ]:
        if cname in dt:
            ov = dt[cname]["overall"]
            ax2.errorbar(
                ov["shear_info"] / rel_i_te,
                abs(ov["m"]) * 1e3,
                yerr=ov["m_err"] * 1e3,
                fmt=mk,
                color=col,
                ms=10,
                capsize=3,
                mec="black",
                mew=0.8,
                label=lbl,
                zorder=6,
            )

    ax2.set_xlabel(r"Shear information retained ($I / I_{\mathrm{release}}$)", fontsize=10.5)
    ax2.set_ylabel(r"Absolute shear bias $|m|$ [$\times 10^{-3}$]", fontsize=10.5)
    ax2.set_title("Bias-vs-information frontier: blend cuts vs raised cuts vs learned |m|-penalty", fontsize=10.0)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower left", fontsize=7.6, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_m_per_zbin_top3(data: dict, out_path: Path) -> None:
    """Plot m(z) per true-redshift bin for release + top three rungs on dark-rc2 test & Balrog."""
    dt = data["dark_rc2_test_tile_jk"]
    db = data["dark_rc2_test_block_jk"]
    brg = data["balrog_combined40"]

    # Pick release + top 3 non-exploiting rungs (e_score, best Rung 3 ngmix, best Rung 5 score)
    candidates_to_plot = [
        ("release", "Release weights (Rung 1)", "#4D4D4D", "o"),
        ("escore", "e_score (Rung 1)", "#E69F00", "s"),
        ("direct_ngmix_branch_mlp", "Direct diff. ngmix (Rung 3)", "#0072B2", "^"),
        ("score_ngmix_branch", "Learned cond. score ngmix (Rung 5)", "#009E73", "*"),
    ]
    if "score_ngmix_branch_mpen500" in dt:
        candidates_to_plot.append(
            ("score_ngmix_branch_mpen500", "Learned |m|-pen score ngmix (Rung 5)", "#CC79A7", "D")
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), sharey=False)
    x = np.arange(len(Z_BIN_NAMES))
    offsets = np.linspace(-0.18, 0.18, len(candidates_to_plot))

    # Panel 1: dark-rc2 test blocks
    ax1.axhline(0.0, color="0.3", ls="-", lw=0.8)
    ax1.axhspan(-9.0, 9.0, color="#E0E0E0", alpha=0.35, label="±9×10⁻³ reconciled prior")
    for (cname, lbl, col, mk), dx in zip(candidates_to_plot, offsets):
        if cname not in dt:
            continue
        ms = [dt[cname]["bins"][b]["m"] * 1e3 for b in Z_BIN_NAMES]
        et = [dt[cname]["bins"][b]["m_err"] * 1e3 for b in Z_BIN_NAMES]
        eb = [db[cname]["bins"][b]["m_err"] * 1e3 for b in Z_BIN_NAMES]
        ax1.errorbar(
            x + dx,
            ms,
            yerr=et,
            fmt=f"{mk}-",
            color=col,
            ms=7 if mk != "*" else 10,
            capsize=3,
            lw=1.5,
            label=lbl,
        )
        ax1.errorbar(x + dx, ms, yerr=eb, fmt="none", color=col, alpha=0.28, lw=3.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels(Z_BIN_NAMES, fontsize=9.5)
    ax1.set_xlabel("True-redshift bin (no photometry in simulations)", fontsize=10.0)
    ax1.set_ylabel(r"Multiplicative shear bias $m(z)$ [$\times 10^{-3}$]", fontsize=10.5)
    ax1.set_title("Dark-rc2 test blocks (solid=100-tile JK, faint=5-block JK)", fontsize=10.5)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    # Panel 2: Balrog combined40 real-sky cross-check
    ax2.axhline(0.0, color="0.3", ls="-", lw=0.8)
    for (cname, lbl, col, mk), dx in zip(candidates_to_plot, offsets):
        if cname not in brg:
            continue
        ms = [brg[cname]["bins"][b]["m"] * 1e3 for b in Z_BIN_NAMES]
        et = [brg[cname]["bins"][b]["m_err"] * 1e3 for b in Z_BIN_NAMES]
        ax2.errorbar(
            x + dx,
            ms,
            yerr=et,
            fmt=f"{mk}-",
            color=col,
            ms=7 if mk != "*" else 10,
            capsize=3,
            lw=1.5,
            label=lbl,
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(Z_BIN_NAMES, fontsize=9.5)
    ax2.set_xlabel("True-redshift bin", fontsize=10.0)
    ax2.set_ylabel(r"Real-sky injection bias $m(z)$ [$\times 10^{-3}$]", fontsize=10.5)
    ax2.set_title("Balrog combined-40 real-sky cross-check (40-tile JK)", fontsize=10.5)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-json",
        type=Path,
        default=Path(__file__).with_name("results_track_a.json"),
    )
    parser.add_argument(
        "--blend-val-json",
        type=Path,
        default=Path("/mnt/cail/scratch/track-a-weights/blend_study_val.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=FIBER_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.results_json.read_text())
    blend_val = json.loads(args.blend_val_json.read_text())

    p1 = args.out_dir / "rung_info_vs_m.png"
    p2 = args.out_dir / "blend_frontier.png"
    p3 = args.out_dir / "m_per_zbin_top3.png"
    plot_rung_info_vs_m(data, p1)
    plot_blend_frontier(blend_val, data, p2)
    plot_m_per_zbin_top3(data, p3)
    print(f"[figures] Wrote:\n  {p1}\n  {p2}\n  {p3}", flush=True)


if __name__ == "__main__":
    main()
