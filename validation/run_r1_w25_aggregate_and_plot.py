#!/usr/bin/env python3
"""River 1 Wave 25 (Part 3): Aggregate Part 1 (`7194ac8` flux R_sel) + Part 2
(`images.bright_stars` halo/spike closure), derive UNIONS 4,800 deg^2 mask radii,
write summary JSON, and generate 2 publication-grade PNG figures.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.observe import unions_flux_rsel_bright_stars as ufb

RIVER1_DIR = Path("/project/6001537/cmurray/holiday_watershed/river1")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
PART1_JSON = RIVER1_DIR / "r1_w25_flux_rsel_part1.json"
PART2_JSON = RIVER1_DIR / "r1_w25_bright_stars_part2.json"
SUMMARY_JSON = RIVER1_DIR / "r1_w25_flux_rsel_bright_stars_summary.json"
FIG1_PATH = FIG_DIR / "r1_w25_flux_rsel_vs_balrog_oracle.png"
FIG2_PATH = FIG_DIR / "r1_w25_bright_star_halo_spike_genshear_vs_metacal.png"


def plot_flux_rsel(p1: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)
    plt.rcParams.update({"font.size": 10})

    # Panel 1 & 2: T_ratio steepness ladder for gs_0.4_smooth and mcal_0.707
    for ax, est, title in zip(
        axes[:2],
        ("gs_0.4_smooth", "mcal_0.707"),
        ("Decoupled genshear (gs_0.4_smooth)", "Metacalibration (mcal_0.707)"),
    ):
        e = p1["estimators"][est]
        rows = [r for r in e["oracle_ladder"] if r["axis"] == "T_ratio"]
        slopes = np.array([r["slope"] for r in rows])
        or_m = np.array([np.mean(r["oracle_R_sel"]) for r in rows])
        or_e = np.array([np.sqrt(np.mean(np.square(r["oracle_R_sel_err"]))) / 2.0 for r in rows])
        def_m = np.array([np.mean(r["default_R_sel"]) for r in rows])
        w16_m = np.array([np.mean(r["calibrated_w16_R_sel"]) for r in rows])
        flx_m = np.array([np.mean(r["flux_7194ac8_R_sel"]) for r in rows])

        ax.axhline(0.0, color="#999999", lw=0.8, ls=":")
        ax.errorbar(slopes, or_m, yerr=or_e, fmt="ko-", lw=2.0, ms=5.5, capsize=3, label="Disjoint 10-tile Balrog oracle", zorder=5)
        ax.plot(slopes, def_m, "s--", color="#d62728", lw=1.6, ms=4.5, alpha=0.85, label=f"Old _default_lensing (RMS={e['ladder_summary']['rms_default_w15']:.4f})")
        ax.plot(slopes, w16_m, "^-.", color="#1f77b4", lw=1.6, ms=4.8, alpha=0.9, label=f"Wave 16 empirical R_sel (RMS={e['ladder_summary']['rms_calibrated_w16']:.4f})")
        ax.plot(slopes, flx_m, "D-", color="#2ca02c", lw=2.2, ms=5.2, label=f"New 7194ac8 flux R_sel (RMS={e['ladder_summary']['rms_flux_7194ac8']:.4f})")
        ax.set_xlabel(r"Smooth weight slope $\alpha_{T}$ on $\log_{10}(T/T_{\mathrm{PSF}})$")
        ax.set_ylabel(r"Mean tomographic $R_{\mathrm{sel}}$ (S1–S4)")
        ax.set_title(title, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.2, loc="upper left", frameon=True)

    # Panel 3: Disjoint Balrog oracle closure on sigma(S8) & FoM
    ax = axes[2]
    labels = ["gs_0.4_smooth\nFiducial", "gs_0.4_smooth\n7194ac8 Opt", "mcal_0.707\nFiducial", "mcal_0.707\n7194ac8 Opt"]
    emu_s8 = [
        p1["estimators"]["gs_0.4_smooth"]["disjoint_oracle_closure"]["emulator_fid"]["sigma_s8"],
        p1["estimators"]["gs_0.4_smooth"]["disjoint_oracle_closure"]["emulator_opt"]["sigma_s8"],
        p1["estimators"]["mcal_0.707"]["disjoint_oracle_closure"]["emulator_fid"]["sigma_s8"],
        p1["estimators"]["mcal_0.707"]["disjoint_oracle_closure"]["emulator_opt"]["sigma_s8"],
    ]
    or_s8 = [
        p1["estimators"]["gs_0.4_smooth"]["disjoint_oracle_closure"]["oracle_fid"]["sigma_s8"],
        p1["estimators"]["gs_0.4_smooth"]["disjoint_oracle_closure"]["oracle_opt"]["sigma_s8"],
        p1["estimators"]["mcal_0.707"]["disjoint_oracle_closure"]["oracle_fid"]["sigma_s8"],
        p1["estimators"]["mcal_0.707"]["disjoint_oracle_closure"]["oracle_opt"]["sigma_s8"],
    ]
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, emu_s8, width=w, color="#2ca02c", alpha=0.88, label="7194ac8 Flux Emulator")
    ax.bar(x + w / 2, or_s8, width=w, color="#222222", alpha=0.85, label="Disjoint 10-tile Balrog Oracle")
    for i, (ev, ov) in enumerate(zip(emu_s8, or_s8)):
        rel = 100.0 * (ev - ov) / ov
        ax.text(i, max(ev, ov) + 0.0005, f"{rel:+.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel(r"UNIONS 4,582 deg$^2$ marginalised $\sigma(S_8)$")
    ax.set_title(r"Disjoint Oracle Closure on $\sigma(S_8)$", fontweight="bold")
    ax.set_ylim(0.0, max(max(emu_s8), max(or_s8)) * 1.18)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right")

    fig.suptitle(
        "River 1 Wave 25: Cail 7194ac8 Flux-Through-the-Cuts observe.selection vs Disjoint 10-Tile UNIONS Balrog Oracle",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG1_PATH, bbox_inches="tight")
    plt.close(fig)


def plot_bright_stars(p2: dict, mask_gs: dict, mask_mc: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.4), dpi=180)
    colors = {"10-12": "#d62728", "12-14": "#ff7f0e", "14-16": "#1f77b4", "16-18": "#2ca02c"}

    # Panel 1: |Delta c_t(r)| around bright stars (gs_0.4_smooth vs mcal_0.707)
    ax = axes[0]
    ax.axhline(1e-4, color="#333333", ls="--", lw=1.2, label=r"UNIONS gate $|\Delta c| = 10^{-4}$")
    for m_key, col in colors.items():
        b_gs = p2["estimators"]["gs_0.4_smooth"][m_key]["all_azimuth"]["bins"]
        b_mc = p2["estimators"]["mcal_0.707"][m_key]["all_azimuth"]["bins"]
        r_m = np.array([b["r_mid_arcsec"] for b in b_gs])
        ct_gs = np.array([abs(b["delta_c_t"]) for b in b_gs])
        ct_mc = np.array([abs(b["delta_c_t"]) for b in b_mc])
        ax.loglog(r_m, np.maximum(ct_gs, 1e-5), "o-", color=col, lw=2.0, ms=4.8, label=f"gs r={m_key}")
        ax.loglog(r_m, np.maximum(ct_mc, 1e-5), "s--", color=col, lw=1.3, ms=4.0, alpha=0.65, label=f"mcal r={m_key}")
    ax.set_xlabel("Angular separation from bright star $r$ [arcsec]")
    ax.set_ylabel(r"$|\Delta c_t(r)|$ (tangential additive shear)")
    ax.set_title(r"Tangential Additive Shear $|\Delta c_t(r)|$ (gs solid, mcal dashed)", fontweight="bold")
    ax.grid(which="both", alpha=0.22)
    ax.legend(fontsize=7.3, ncol=2, loc="lower left")

    # Panel 2: Multiplicative bias m(r) around bright stars (r=10-12 and 12-14, all vs on-spike)
    ax = axes[1]
    ax.axhline(0.0, color="#666666", lw=0.9)
    ax.axhspan(-0.001, 0.001, color="#2ca02c", alpha=0.14, label=r"UNIONS gate $|m| < 0.1\%$")
    for m_key, col in (("10-12", "#d62728"), ("12-14", "#ff7f0e"), ("14-16", "#1f77b4")):
        b_gs = p2["estimators"]["gs_0.4_smooth"][m_key]["all_azimuth"]["bins"]
        b_mc = p2["estimators"]["mcal_0.707"][m_key]["all_azimuth"]["bins"]
        r_m = np.array([b["r_mid_arcsec"] for b in b_gs])
        m_gs = np.array([b["m"] for b in b_gs])
        e_gs = np.array([b["m_err"] for b in b_gs])
        m_mc = np.array([b["m"] for b in b_mc])
        ax.errorbar(r_m, m_gs, yerr=e_gs, fmt="o-", color=col, lw=1.9, ms=4.8, capsize=2.5, label=f"gs r={m_key}")
        ax.plot(r_m, m_mc, "s--", color=col, lw=1.3, ms=4.0, alpha=0.65, label=f"mcal r={m_key}")
    ax.set_xscale("log")
    ax.set_xlabel("Angular separation from bright star $r$ [arcsec]")
    ax.set_ylabel("Multiplicative shear bias $m(r)$")
    ax.set_title("Multiplicative Shear Bias $m(r)$ Around Bright Stars", fontweight="bold")
    ax.grid(which="both", alpha=0.22)
    ax.legend(fontsize=7.8, loc="lower right")

    # Panel 3: Recommended UNIONS v2.2+ bright-star mask radius r_mask(mag) vs Gaia body mask
    ax = axes[2]
    m_mids = np.array([11.0, 13.0, 15.0, 17.0])
    m_keys = ["10-12", "12-14", "14-16", "16-18"]
    r_gs_surv = [mask_gs["per_mag_bin"][k]["r_mask_survey_arcsec"] for k in m_keys]
    r_mc_surv = [mask_mc["per_mag_bin"][k]["r_mask_survey_arcsec"] for k in m_keys]
    r_gaia = ufb.gaia_star_body_radius_arcsec(m_mids)

    ax.semilogy(
        m_mids,
        r_gs_surv,
        "o-",
        color="#2ca02c",
        lw=2.3,
        ms=6.5,
        label=f"gs_0.4_smooth 4,800 deg² gate (loss={100*mask_gs['total_area_loss_frac_survey']:.2f}%)",
    )
    ax.semilogy(
        m_mids,
        r_mc_surv,
        "s--",
        color="#d62728",
        lw=2.0,
        ms=6.0,
        label=f"mcal_0.707 4,800 deg² gate (loss={100*mask_mc['total_area_loss_frac_survey']:.2f}%)",
    )
    ax.semilogy(m_mids, r_gaia, "k:", lw=1.8, label="UNIONS v1/v2 Gaia body mask reference")
    ax.set_xlabel("Bright star MegaCam $r$-band magnitude")
    ax.set_ylabel(r"Minimum mask radius $r_{\mathrm{mask}}$ [arcsec]")
    ax.set_title(r"Recommended Mask Radius ($|\Delta c|<10^{-4}$, $|\Delta m|<0.1\%$)", fontweight="bold")
    ax.grid(which="both", alpha=0.22)
    ax.legend(fontsize=8.0, loc="upper right")

    fig.suptitle(
        "River 1 Wave 25: MegaCam images.bright_stars Halo & Diffraction-Spike Shear Leakage (gs_0.4_smooth + uberseg vs mcal_0.707)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIG2_PATH, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    p1 = json.loads(PART1_JSON.read_text())
    p2 = json.loads(PART2_JSON.read_text())

    gs_profs = {k: v["all_azimuth"] for k, v in p2["estimators"]["gs_0.4_smooth"].items()}
    mc_profs = {k: v["all_azimuth"] for k, v in p2["estimators"]["mcal_0.707"].items()}

    mask_gs = ufb.derive_bright_star_mask_radius(gs_profs, c_budget=1e-4, m_budget=1e-3, footprint_deg2=4800.0)
    mask_mc = ufb.derive_bright_star_mask_radius(mc_profs, c_budget=1e-4, m_budget=1e-3, footprint_deg2=4800.0)

    plot_flux_rsel(p1)
    plot_bright_stars(p2, mask_gs, mask_mc)

    summary = {
        "schema_version": "r1_w25_flux_rsel_bright_stars_summary_v1",
        "blinding_guardrail": "Strictly synthetic/injected Euclid DR1 galaxies + real UNIONS star positions/PSFs/backgrounds + Fisher forecasts; ZERO real UNIONS galaxy shear, ZERO unblinded cosmology, ZERO Euclid Q1.",
        "narcissus_base_commit": "e7d01d3",
        "flux_selection_commit": "7194ac8",
        "part1_flux_rsel_audit": p1,
        "part2_bright_stars_balrog": p2,
        "bright_star_mask_closure": {
            "gs_0.4_smooth": mask_gs,
            "mcal_0.707": mask_mc,
        },
        "figures": {
            "flux_rsel_vs_balrog_oracle": str(FIG1_PATH),
            "bright_star_halo_spike_genshear_vs_metacal": str(FIG2_PATH),
        },
        "aggregate_runtime_sec": float(time.time() - t0),
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    print(f"[r1w25-agg] Wrote {SUMMARY_JSON} and 2 PNG figures in {summary['aggregate_runtime_sec']:.1f}s")


if __name__ == "__main__":
    main()
