"""Generate publication figures for the pixel-level MegaCam PSF closed-loop study.

Reads the tracked JSON outputs in ``validation/results/``:
- ``pixel_psf_sky_gate.json``
- ``pixel_psf_crb_floor.json``
- ``pixel_psf_loop_benchmark.json``
- ``star_split_metacal_proof.json``

and writes four figures styled with ``docs/assets/narcissus.mplstyle`` to ``docs/figures/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "teal": "#008c99",
    "orange": "#d2691e",
    "indigo": "#3f4a9a",
    "saffron": "#b0850a",
    "plum": "#9a3466",
    "green": "#2f9450",
    "ink": "#0c121b",
    "muted": "#5b6470",
}


def plot_sky_gate(gate_path: Path, out_path: Path) -> None:
    data = json.loads(gate_path.read_text())
    s = data["summary"]
    gate = s["gate_20pct"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel A: Ratio Sim / UNIONS rc.2 target across all 6 gate metrics + real PSFEx parity.
    items = [
        (r"Same-CCD $\rho_1$ (0.5–5$'$)", gate["rho1_same_e6"]["sim"] / gate["rho1_same_e6"]["target"],
         f"{gate['rho1_same_e6']['sim']:.2f} / {gate['rho1_same_e6']['target']:.2f}"),
        (r"Obs. excess var ($10^{-6}$)", gate["excess_var_obs_e6"]["sim"] / gate["excess_var_obs_e6"]["target"],
         f"{gate['excess_var_obs_e6']['sim']:.1f} / {gate['excess_var_obs_e6']['target']:.1f}"),
        (r"Star HSM noise ($10^{-6}$)", gate["star_noise_e6"]["sim"] / gate["star_noise_e6"]["target"],
         f"{gate['star_noise_e6']['sim']:.1f} / {gate['star_noise_e6']['target']:.1f}"),
        (r"Size corr $\langle\delta T/T\rangle$ (0.5–5$'$)", gate["size_same_e6"]["sim"] / gate["size_same_e6"]["target"],
         f"{gate['size_same_e6']['sim']:.1f} / {gate['size_same_e6']['target']:.1f}"),
        (r"Residual cont. (1–4$'$)", gate["cont_1_4"]["sim"] / gate["cont_1_4"]["target"],
         f"{gate['cont_1_4']['sim']:.2f} / {gate['cont_1_4']['target']:.2f}"),
        (r"Field cont. (1–4$'$)", gate["field_cont_1_4"]["sim"] / gate["field_cont_1_4"]["target"],
         f"{gate['field_cont_1_4']['sim']:.2f} / {gate['field_cont_1_4']['target']:.2f}"),
    ]
    if s.get("real_psfex_parity", {}).get("ok"):
        rp = s["real_psfex_parity"]
        ratio_psfex = rp["real_psfex"]["true_var_e_per_comp"] / rp["py_stage_a"]["true_var_e_per_comp"]
        items.append((r"Real PSFEx / Python Stage A", ratio_psfex, f"var ratio {ratio_psfex:.2f}"))

    y_pos = np.arange(len(items))
    ratios = [x[1] for x in items]
    ax1.axvspan(0.80, 1.20, color=COLORS["teal"], alpha=0.10, label=r"$\pm 20\%$ gate")
    ax1.axvline(1.0, color=COLORS["muted"], ls="--", lw=1.0)
    cols = [COLORS["teal"] if abs(r - 1.0) <= 0.20 else COLORS["orange"] for r in ratios]
    ax1.hlines(y_pos, 1.0, ratios, color=cols, lw=2.2)
    ax1.scatter(ratios, y_pos, color=cols, s=46, zorder=4)
    for y, r, txt in zip(y_pos, ratios, [x[2] for x in items]):
        offset = 0.025 if r >= 1.0 else -0.025
        ha = "left" if r >= 1.0 else "right"
        ax1.text(r + offset, y, txt, va="center", ha=ha, fontsize=8.2, color=COLORS["ink"])
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([x[0] for x in items])
    ax1.invert_yaxis()
    ax1.set_xlim(0.55, 1.48)
    ax1.set_xlabel("Pixel twin / UNIONS rc.2 sky target")
    ax1.set_title("UNIONS v2.1.0-rc.2 sky-calibration gate (32 × 40 CCDs)")
    ax1.legend(loc="lower right")

    # Panel B: rc.2 stage progression & excess variance decomposition.
    labels_b = ["Stage A\n(raw CCD)", "Stage B\n(joint)", "rc.2\n(true err)", "rc.2\nobs. exc.", "UNIONS\nsky exc."]
    raw_v = s["raw_true_var_e_e6"]["mean"]
    joint_v = s["joint_true_var_e_e6"]["mean"]
    rc2_v = s["rc2_true_var_e_e6"]["mean"]
    obs_ex = s["rc2_excess_var_obs_e6"]["mean"]
    astro_v = max(obs_ex - rc2_v, 0.0)

    x_b = np.arange(len(labels_b))
    ax2.bar(x_b[:3], [raw_v, joint_v, rc2_v], width=0.58, color=[COLORS["muted"], COLORS["indigo"], COLORS["teal"]])
    ax2.bar(x_b[3], rc2_v, width=0.58, color=COLORS["teal"], label="Model error (true)")
    ax2.bar(x_b[3], astro_v, bottom=rc2_v, width=0.58, color=COLORS["saffron"], alpha=0.85, label="Star scatter + binaries")
    ax2.bar(x_b[4], 10.1, width=0.58, color=COLORS["orange"], alpha=0.85, label="UNIONS rc.2 sky (472 exp)")

    for xi, val in zip(x_b, [raw_v, joint_v, rc2_v, obs_ex, 10.1]):
        ax2.text(xi, val + 0.25, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(labels_b, fontsize=8.5)
    ax2.set_ylabel(r"Ellipticity variance per component [$10^{-6}$]")
    ax2.set_ylim(0, max(raw_v, obs_ex, 10.1) * 1.25)
    ax2.set_title("Stage progression and reserve excess budget")
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_crb_floor(crb_path: Path, out_path: Path) -> None:
    data = json.loads(crb_path.read_text())
    mechs = {r["label"]: r for r in data["single_star_mechanisms"]}
    eb_typ = data["multi_epoch_eb_floor"]["typical_with_floor"]["floors"]
    eb_spa = data["multi_epoch_eb_floor"]["sparse_with_floor"]["floors"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.1), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel A: Single-star Var_HSM / Var_CRB vs S/N for UNIONS Moffat+Poisson stars.
    snrs = [40, 80, 140, 220, 320]
    eta_g = [mechs[f"moffat3p4_poisson_snr{s}"]["eta_g"] for s in snrs]
    eta_g_se = [mechs[f"moffat3p4_poisson_snr{s}"]["eta_g_se"] for s in snrs]
    eta_t = [mechs[f"moffat3p4_poisson_snr{s}"]["eta_lnT"] for s in snrs]
    eta_t_se = [mechs[f"moffat3p4_poisson_snr{s}"]["eta_lnT_se"] for s in snrs]

    ax1.axhline(1.0, color=COLORS["muted"], ls="--", lw=1.0, label="Pixel CRB (ideal = 1.0)")
    ax1.errorbar(snrs, eta_g, yerr=eta_g_se, marker="o", color=COLORS["teal"], label=r"$\eta_g$ (Moffat $\beta=3.4$, Poisson)")
    ax1.errorbar(snrs, eta_t, yerr=eta_t_se, marker="s", color=COLORS["orange"], ls="-.", label=r"$\eta_{\ln T}$ (Moffat $\beta=3.4$, Poisson)")

    # Overlay key mechanism reference points at SNR~100-140.
    ax1.errorbar(
        [100], [mechs["gauss_sky_snr100"]["eta_g"]], yerr=[mechs["gauss_sky_snr100"]["eta_g_se"]],
        marker="^", color=COLORS["indigo"], ms=6.5, label=r"Gaussian sky ($\eta_g=1.01$)"
    )
    ax1.errorbar(
        [133], [mechs["moffat3p4_poisson_snr140_badcol2"]["eta_g"]],
        yerr=[mechs["moffat3p4_poisson_snr140_badcol2"]["eta_g_se"]],
        marker="D", color=COLORS["plum"], ms=5.5, label=r"Bad col at $r=2$ px ($\eta_g$, debiased)"
    )

    fg_no = data["calibrated_prior"]["eff_fisher_gain_no_floor"]
    fg_fl = data["calibrated_prior"]["eff_fisher_gain_with_floor"]
    w_red = data["exposure_spatial_crb"]["with_unions_star_floor"]["typical_62"]["pixel_vs_hsm_var_reduction_pct"]
    ax1.text(
        0.04, 0.96,
        f"Pop. Fisher gain: {fg_no:.3f}× (photon)\n"
        f"With UNIONS star floor: {fg_fl:.3f}×\n"
        f"40-CCD Wiener var: -{w_red:.1f}%",
        transform=ax1.transAxes, va="top", ha="left", fontsize=8.2,
        bbox={"facecolor": "white", "edgecolor": "#e4e1d8", "pad": 4},
    )
    ax1.set_xlabel("Star matched-filter S/N")
    ax1.set_ylabel(r"Variance ratio $\eta = \mathrm{Var}_{\mathrm{HSM,deb}} / \mathrm{Var}_{\mathrm{CRB}}$")
    ax1.set_ylim(0.88, 1.44)
    ax1.set_xlim(20, 345)
    ax1.set_xticks(np.arange(50, 350, 50))
    ax1.set_title("Single-star pixel CRB vs HSM efficiency")
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Multi-epoch irreducible C_ell^BB spectrum (typical & sparse) vs UNIONS rc.2 sky.
    ell = np.array(eb_typ["hsm"]["ell_profile"], dtype=np.float64)
    ok = np.isfinite(ell) & (ell >= 250) & (ell <= 3000)

    def _p(eb_d, key):
        return np.array(eb_d[key]["C_BB_profile"], dtype=np.float64)[ok] * 1e11

    ax2.plot(ell[ok], _p(eb_typ, "hsm"), color=COLORS["ink"], lw=2.0, label="Single-pass HSM CRB (59/CCD)")
    ax2.plot(ell[ok], _p(eb_typ, "pixel"), color=COLORS["teal"], lw=1.6, ls="--", label="Single-pass Pixel CRB (59/CCD)")
    ax2.plot(ell[ok], _p(eb_typ, "hsm_fit"), color=COLORS["orange"], lw=1.3, ls=":", label="Fit-noise component (59/CCD)")
    ax2.plot(ell[ok], _p(eb_typ, "hsm_struct"), color=COLORS["plum"], lw=1.3, ls="-.", label="Unresolved structure (59/CCD)")
    ax2.plot(ell[ok], _p(eb_typ, "hsm_cross_AB"), color=COLORS["green"], lw=1.9, label=r"Star-split $\langle e_A e_B\rangle$ CRB (59/CCD)")
    ax2.plot(ell[ok], _p(eb_spa, "hsm"), color=COLORS["indigo"], lw=1.4, alpha=0.75, label="Sparse single-pass CRB (34/CCD)")

    # Overlay UNIONS rc.2 measured joint-fit B-mode band (1000-2048: 0.81 +/- 0.31 e-11) in exact data coords.
    ax2.fill_between([1000.0, 2048.0], 0.81 - 0.31, 0.81 + 0.31, color=COLORS["orange"], alpha=0.16)
    ax2.hlines(0.81, 1000.0, 2048.0, color=COLORS["orange"], lw=2.0)
    ax2.text(980.0, 1.22, r"UNIONS rc.2 joint-fit B ($0.81 \pm 0.31$)", fontsize=7.8, color=COLORS["orange"], ha="center")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(280, 2900)
    ax2.set_ylim(0.012, 2.2)
    ax2.set_xlabel(r"Multipole $\ell$")
    ax2.set_ylabel(r"Irreducible $C_\ell^{BB}$ [$10^{-11}\,\mathrm{sr}$]")
    ax2.set_title(r"Multi-epoch $C_\ell^{BB}$ CRB floor ($\beta_{\mathrm{eff}}=1.15$, 4 pass)")
    ax2.legend(loc="lower left", fontsize=7.1, ncol=1, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_candidate_benchmark(bench_path: Path, crb_path: Path, out_path: Path) -> None:
    data = json.loads(bench_path.read_text())
    crb = json.loads(crb_path.read_text())
    arms_d = data["summary"]["arms"]
    order = [a for a in [
        "psfex_raw", "psfex_joint", "rc2", "rc2_matched_prior", "jax_rung1_2m_only", "jax_rung1", "jax_rung2",
        "piff_oracle", "wavediff_param", "wavediff_hybrid"
    ] if a in arms_d]
    nice = {
        "psfex_raw": "PSFEx raw",
        "psfex_joint": "PSFEx joint",
        "rc2": "UNIONS rc.2",
        "rc2_matched_prior": "rc.2 (matched prior)",
        "jax_rung1_2m_only": "JAX Rung 1 (2nd mom)",
        "jax_rung1": "JAX Rung 1 (+PCA+BF)",
        "jax_rung2": "JAX Rung 2 (+chrom)",
        "piff_oracle": "Piff (PixelGrid)",
        "wavediff_param": "WaveDiff (param)",
        "wavediff_hybrid": "WaveDiff (hybrid)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.4), sharey=True)
    y = np.arange(len(order))

    # Panel A: True ellipticity error variance [1e-6/comp] on galaxy positions (and reserve stars).
    ax = axes[0]
    ve_gal = [arms_d[a]["galaxy"]["true_var_e_per_comp"]["mean"] * 1e6 for a in order]
    ve_gal_se = [arms_d[a]["galaxy"]["true_var_e_per_comp"]["se"] * 1e6 for a in order]
    ve_res = [arms_d[a]["reserve"]["true_var_e_per_comp"]["mean"] * 1e6 for a in order]
    pix_floor = crb["exposure_spatial_crb"]["with_unions_star_floor"]["typical_62"]["pixel_var_post_e6"]
    ax.axvline(pix_floor, color=COLORS["plum"], ls="--", lw=1.2, label=f"40-CCD Pixel CRB ({pix_floor:.2f})")
    ax.barh(y - 0.16, ve_gal, height=0.30, xerr=ve_gal_se, color=COLORS["teal"], label="Galaxy pos. & colour")
    ax.barh(y + 0.16, ve_res, height=0.30, color=COLORS["indigo"], alpha=0.55, label="Reserve stars")
    ax.set_yticks(y)
    ax.set_yticklabels([nice[a] for a in order], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel(r"True $\mathrm{Var}(\delta g)$ per comp [$10^{-6}$]")
    ax.set_xlim(0, max(ve_gal) * 1.15)
    ax.set_title("2nd-moment ellipticity error")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Mean star-to-galaxy size bias mean(dT/T) [%].
    ax = axes[1]
    dt_gal = [arms_d[a]["galaxy"]["true_mean_dT_over_T"]["mean"] * 100.0 for a in order]
    dt_gal_se = [arms_d[a]["galaxy"]["true_mean_dT_over_T"]["se"] * 100.0 for a in order]
    dt_res = [arms_d[a]["reserve"]["true_mean_dT_over_T"]["mean"] * 100.0 for a in order]
    ax.axvline(0.0, color=COLORS["muted"], ls="--", lw=1.0)
    ax.errorbar(dt_gal, y - 0.12, xerr=dt_gal_se, fmt="o", color=COLORS["orange"], label="Galaxy (blue SED, no BF)")
    ax.plot(dt_res, y + 0.14, "s", color=COLORS["teal"], alpha=0.75, ms=4.5, label="Reserve (star SED, no BF)")
    ax.set_xlabel(r"Mean $\delta T / T$ [%] (truth $-$ model)")
    ax.set_title("Brighter-fatter & chromatic size bias")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    # Panel C: 4th-moment fidelity (M4_0 radial kurtosis and M4_2 spin-2).
    ax = axes[2]
    m40 = [arms_d[a]["galaxy"]["true_rms_dM4_0"]["mean"] * 1e3 for a in order]
    m40_se = [arms_d[a]["galaxy"]["true_rms_dM4_0"]["se"] * 1e3 for a in order]
    m42 = [arms_d[a]["galaxy"]["true_rms_dM4_2"]["mean"] * 1e3 for a in order]
    m42_se = [arms_d[a]["galaxy"]["true_rms_dM4_2"]["se"] * 1e3 for a in order]
    ax.barh(y - 0.16, m40, height=0.30, xerr=m40_se, color=COLORS["saffron"], label=r"$\mathrm{RMS}(\delta M^{(4)}_0)$ [$\times 10^{-3}$]")
    ax.barh(y + 0.16, m42, height=0.30, xerr=m42_se, color=COLORS["green"], label=r"$\mathrm{RMS}(\delta M^{(4)}_2)$ [$\times 10^{-3}$]")
    ax.set_xlabel(r"Galaxy 4th-moment RMS residual [$10^{-3}$]")
    ax.set_title("4th-moment & wing fidelity")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_star_split_proof(ss_path: Path, out_path: Path) -> None:
    data = json.loads(ss_path.read_text())
    s_rc2 = data["summary"]["rc2"]
    s_r1 = data["summary"].get("jax_rung1")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2), gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Panel A: Paired shear-bias differences (canceling galaxy noise) + Option (a)/(b) selection tests.
    m_items = [
        (r"rc.2 $\Delta m_{AB-\mathrm{full}}$ (uncut, paired)", s_rc2["delta_m_AB_vs_full_uncut"]),
        (r"rc.2 $\Delta m_{A-\mathrm{full}}$ (1-pt, paired)", s_rc2["delta_m_A_vs_full_1pt"]),
        (r"rc.2 $\Delta m_{\mathrm{full}-\mathrm{true}}$ (chromatic)", s_rc2["delta_m_full_vs_true_1pt"]),
        (r"rc.2 Opt (a): $sel_A \times sel_B$ ($R_g+R_S$)", s_rc2["m_AB_2pt_opt_a"]),
        (r"rc.2 Opt (b): $sel_{A\cap B}$ ($R_{A\cap B}$)", s_rc2["m_AB_2pt_opt_b"]),
        (r"rc.2 Opt (b) $-$ Opt (a) (paired)", s_rc2["delta_opt_b_minus_opt_a"]),
        (r"rc.2 Opt (a) no $R_S$", s_rc2["m_AB_2pt_opt_a_no_RS"]),
    ]
    if s_r1 is not None:
        m_items.append((r"JAX Rung 1 $\Delta m_{AB-\mathrm{full}}$ (paired)", s_r1["delta_m_AB_vs_full_uncut"]))
        m_items.append((r"JAX Rung 1 Opt (a): $sel_A \times sel_B$", s_r1["m_AB_2pt_opt_a"]))
        m_items.append((r"JAX Rung 1 Opt (b): $sel_{A\cap B}$", s_r1["m_AB_2pt_opt_b"]))

    y = np.arange(len(m_items))
    vals = [x[1]["mean"] * 1e3 for x in m_items]
    errs = [x[1]["se"] * 1e3 for x in m_items]
    ax1.axvspan(-3.0, 3.0, color=COLORS["teal"], alpha=0.08, label=r"$|\Delta m| < 3\times 10^{-3}$")
    ax1.axvline(0.0, color=COLORS["muted"], ls="--", lw=1.0)
    cols = [COLORS["orange"] if "no $R_S$" in x[0] else COLORS["teal"] for x in m_items]
    for yi, v, e, c in zip(y, vals, errs, cols):
        ax1.errorbar(v, yi, xerr=e, fmt="o", color=c, lw=1.6, ms=5.5)
    dm_ab = s_rc2["delta_m_AB_vs_full_uncut"]
    ax1.text(
        0.97, 0.96,
        f"Paired $\\Delta m_{{AB-\\mathrm{{full}}}} = {dm_ab['mean']*1e3:+.2f} \\pm {dm_ab['se']*1e3:.2f}\\times 10^{{-3}}$",
        transform=ax1.transAxes, va="top", ha="right", fontsize=7.8,
        bbox={"facecolor": "white", "edgecolor": "#e4e1d8", "pad": 3.5},
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels([x[0] for x in m_items], fontsize=8.2)
    ax1.invert_yaxis()
    ax1.set_ylim(len(m_items) - 0.3, -0.7)
    ax1.set_xlabel(r"Multiplicative shear bias $m$ or paired $\Delta m$ [$10^{-3}$]")
    ax1.set_title(r"Multi-epoch metacal shear bias ($g = \pm 0.03$)")
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: 2-point same-CCD fit-noise variance cancellation & coherent metacal transfer!
    cats = ["Full rc.2\n2-pt", "Half A\n2-pt", "Half B\n2-pt", r"Cross $A \times B$" + "\n(unresolved)", r"$(e_A-e_B)/2$" + "\n(fit noise)"]
    v_means = [
        s_rc2["pair2pt_gal_full_e6"]["mean"],
        s_rc2["pair2pt_gal_AA_e6"]["mean"],
        s_rc2["pair2pt_gal_BB_e6"]["mean"],
        s_rc2["pair2pt_gal_AB_e6"]["mean"],
        s_rc2["pair2pt_gal_diff_half_e6"]["mean"],
    ]
    v_ses = [
        s_rc2["pair2pt_gal_full_e6"]["se"],
        s_rc2["pair2pt_gal_AA_e6"]["se"],
        s_rc2["pair2pt_gal_BB_e6"]["se"],
        s_rc2["pair2pt_gal_AB_e6"]["se"],
        s_rc2["pair2pt_gal_diff_half_e6"]["se"],
    ]
    x_c = np.arange(len(cats))
    b_cols = [COLORS["indigo"], COLORS["muted"], COLORS["muted"], COLORS["green"], COLORS["orange"]]
    ax2.bar(x_c, v_means, yerr=v_ses, width=0.58, color=b_cols, alpha=0.88)
    for xi, vm, vs in zip(x_c, v_means, v_ses):
        ax2.text(xi, vm + vs + max(v_means) * 0.03, f"{vm:.2f}", ha="center", va="bottom", fontsize=8.3)

    cancel_aa = s_rc2["cancel_2pt_vs_AA"]["mean"] * 100.0
    cancel_fl = s_rc2["cancel_2pt_vs_full"]["mean"] * 100.0
    b_2pt = s_rc2["beta_transfer_2pt"]["mean"]
    b_nl = s_rc2["nl_beta_all"]["mean"]
    b_sm = s_rc2["nl_beta_small_gal"]["mean"]
    b_lg = s_rc2["nl_beta_large_gal"]["mean"]
    corr_nl = s_rc2["nl_corr_linear"]["mean"]
    ax2.text(
        0.97, 0.96,
        f"2-pt cancel: {cancel_aa:.0f}% vs AA, {cancel_fl:.0f}% vs full\n"
        f"Transfer $(e_A-e_B)/2$ / $\\delta g_\\mathrm{{PSF}}$:\n"
        f"  2-pt noisy = {b_2pt:.2f}× (UNIONS: 1.13–1.44×)\n"
        f"  noiseless = {b_nl:.2f}× (r={corr_nl:+.2f})\n"
        f"  small gal = {b_sm:.2f}×, large = {b_lg:.2f}×",
        transform=ax2.transAxes, va="top", ha="right", fontsize=7.9,
        bbox={"facecolor": "white", "edgecolor": "#e4e1d8", "pad": 4},
    )
    ax2.set_xticks(x_c)
    ax2.set_xticklabels(cats, fontsize=8.0)
    ax2.set_ylabel(r"Same-CCD 2-pt shear error cov [$10^{-6}$/comp]")
    ax2.set_ylim(0.0, max(v_means) * 1.82)
    ax2.set_title("2-pt fit-noise cancellation & metacal transfer")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--style", type=str, default="docs/assets/narcissus.mplstyle")
    ap.add_argument("--results-dir", type=str, default="validation/results")
    ap.add_argument("--fig-dir", type=str, default="docs/figures")
    args = ap.parse_args()

    plt.style.use(args.style)
    res_dir = Path(args.results_dir)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_sky_gate(res_dir / "pixel_psf_sky_gate.json", fig_dir / "pixel_psf_sky_calibration.png")
    plot_crb_floor(res_dir / "pixel_psf_crb_floor.json", fig_dir / "pixel_psf_crb_floor.png")
    plot_candidate_benchmark(
        res_dir / "pixel_psf_loop_benchmark.json",
        res_dir / "pixel_psf_crb_floor.json",
        fig_dir / "pixel_psf_candidate_benchmark.png",
    )
    plot_star_split_proof(res_dir / "star_split_metacal_proof.json", fig_dir / "star_split_metacal_proof.png")
    print(f"Wrote 4 figures to {fig_dir}")


if __name__ == "__main__":
    main()
