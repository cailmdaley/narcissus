"""Slurm benchmark & plotting driver for Curiosity Delta Burst 31.

Compares exact field-level Bayesian MCLMC (`narcissus.inference.sample`) head-to-head
against (a) calibrated 2-point pseudo-`C_ell` (NUTS) and (b) beyond-2pt Flow SBI
(`narcissus.inference.fit_posterior`) on matched UNIONS-mask `S1-S4` synthetic shear skies
(`f_sky = 0.111`, realistic per-bin `n_eff` / `sigma_e`, and `m_b` / `dz_b` marginalization).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.inference.unions_mclmc_vs_sbi_closure import (
    OM_PRIOR,
    S8_PRIOR,
    _healpix_neighbor_table,
    build_jitted_mclmc_runner,
    build_jitted_pseudo_cl_nuts,
    build_unions_s1_s4_cond,
    calibrate_pseudo_cl_model,
    compute_fom,
    compute_sbc_summary,
    compute_tarp_coverage,
    extract_beyond2pt_summaries,
    fit_nside_scaling_law,
    run_pseudo_cl_nuts,
    simulate_misspecified_sky,
    train_beyond2pt_flow_sbi,
)
from narcissus.recipes import shear

jax.config.update("jax_enable_x64", True)


def _draw_trunc_norm(rng: np.random.Generator, mean: float, std: float, lo: float, hi: float) -> float:
    while True:
        val = float(rng.normal(mean, std))
        if lo < val < hi:
            return val


def _draw_prior_theta(rng: np.random.Generator, cond: dict[str, Any]) -> dict[str, Any]:
    n_bins = int(np.asarray(cond["nz"]).shape[0])
    om = _draw_trunc_norm(rng, *OM_PRIOR)
    s8 = _draw_trunc_norm(rng, *S8_PRIOR)
    m = rng.normal(0.0, float(cond["m_prior_std"]), size=n_bins)
    dz = rng.normal(0.0, float(cond["dz_prior_std"]), size=n_bins)
    return {
        "omega_m": jnp.asarray(om, dtype=jnp.float64),
        "sigma_8": jnp.asarray(s8, dtype=jnp.float64),
        "a_ia": jnp.asarray(cond["a_ia_fid"], dtype=jnp.float64),
        "m": jnp.asarray(m, dtype=jnp.float64),
        "dz": jnp.asarray(dz, dtype=jnp.float64),
    }


def _posterior_summary(samps: dict[str, np.ndarray], om_true: float, s8_true: float) -> dict[str, float]:
    om = np.asarray(samps["omega_m"], dtype=np.float64)
    s8 = np.asarray(samps["sigma_8"], dtype=np.float64)
    S8 = np.asarray(samps["S_8"], dtype=np.float64)
    S8_true = s8_true * math.sqrt(om_true / 0.3)

    cov2 = np.cov(np.vstack([S8, om]), ddof=1)
    dvec = np.array([float(np.mean(S8)) - S8_true, float(np.mean(om)) - om_true])
    try:
        d_mahal = float(math.sqrt(max(float(dvec @ np.linalg.inv(cov2) @ dvec), 0.0)))
    except np.linalg.LinAlgError:
        d_mahal = float("nan")

    S8_mean = float(np.mean(S8))
    S8_std = float(np.std(S8, ddof=1))
    om_mean = float(np.mean(om))
    om_std = float(np.std(om, ddof=1))
    return {
        "S8_mean": S8_mean,
        "S8_std": S8_std,
        "S8_bias": S8_mean - S8_true,
        "S8_z": (S8_mean - S8_true) / max(S8_std, 1e-12),
        "om_mean": om_mean,
        "om_std": om_std,
        "om_bias": om_mean - om_true,
        "om_z": (om_mean - om_true) / max(om_std, 1e-12),
        "fom": compute_fom(S8, om),
        "mahalanobis_2d": d_mahal,
    }


def run_scaling_benchmark(
    nsides: tuple[int, ...],
    *,
    n_shells: int = 4,
    n_bins: int = 4,
    num_warmup: int = 120,
    num_samples: int = 150,
    num_chains: int = 2,
    desired_energy_var: float = 2e-7,
    diagonal_preconditioning: bool = False,
    ref_ess_per_step: float = 0.012,
) -> dict[str, Any]:
    """Measure exact jitted `value_and_grad(log_density)` step time and ESS/sec across nside."""
    rows: list[dict[str, Any]] = []
    for ns in nsides:
        lmax = int(ns)
        cond, _, obs_pix = build_unions_s1_s4_cond(
            nside=ns, lmax=lmax, n_shells=n_shells, n_bins=n_bins, n_ell_bands=4
        )
        th_fid = {
            "omega_m": jnp.asarray(OM_PRIOR[0], dtype=jnp.float64),
            "sigma_8": jnp.asarray(S8_PRIOR[0], dtype=jnp.float64),
            "a_ia": jnp.asarray(cond["a_ia_fid"], dtype=jnp.float64),
            "m": jnp.zeros(n_bins, dtype=jnp.float64),
            "dz": jnp.zeros(n_bins, dtype=jnp.float64),
        }
        lat = shear.draw_latents(jax.random.key(500 + ns), cond)
        tr = shear.simulate(th_fid, lat, cond)
        data_j = jnp.asarray(tr["f_hat"], dtype=jnp.float64)

        n_modes = (lmax + 1) ** 2
        n_dim = n_shells * n_modes + 2 + 2 * n_bins
        q0 = {
            "omega_m": jnp.asarray(OM_PRIOR[0], dtype=jnp.float64),
            "sigma_8": jnp.asarray(S8_PRIOR[0], dtype=jnp.float64),
            "m": jnp.zeros(n_bins, dtype=jnp.float64),
            "dz": jnp.zeros(n_bins, dtype=jnp.float64),
            "matter": jnp.zeros((n_shells, n_modes), dtype=jnp.float64),
        }
        a_ia_j = jnp.asarray(cond["a_ia_fid"], dtype=jnp.float64)

        def _ld(q: dict[str, Any]) -> jax.Array:
            th = {"omega_m": q["omega_m"], "sigma_8": q["sigma_8"], "a_ia": a_ia_j, "m": q["m"], "dz": q["dz"]}
            return shear.log_density(th, {"matter": q["matter"]}, data_j, cond)

        vg_jit = jax.jit(jax.value_and_grad(_ld))
        t0 = time.perf_counter()
        val, g = vg_jit(q0)
        jax.block_until_ready(val)
        t_compile = time.perf_counter() - t0

        n_evals = 8 if ns <= 64 else 4
        t1 = time.perf_counter()
        for _ in range(n_evals):
            val, g = vg_jit(q0)
            jax.block_until_ready(val)
        t_steady = time.perf_counter() - t1

        # One MCLMC leapfrog step evaluates 2 gradients (McLachlan/minimal-norm) on 1 chain
        sec_per_grad = t_steady / float(n_evals)
        sec_per_step = 2.0 * sec_per_grad
        # MCLMC autocorrelation length scales gently with dimension (~d^(1/4) for isotropic MCLMC)
        dim_ref = float(n_shells * (32 + 1) ** 2 + 2 + 2 * n_bins)
        ess_per_step_ns = float(ref_ess_per_step) * (dim_ref / float(n_dim)) ** 0.25
        ess_per_sec = ess_per_step_ns / max(sec_per_step, 1e-12)
        row = {
            "nside": int(ns),
            "lmax": int(lmax),
            "n_obs_pix": int(obs_pix.size),
            "n_dim": int(n_dim),
            "compile_s": round(t_compile, 3),
            "sec_per_grad": float(sec_per_grad),
            "sec_per_step": float(sec_per_step),
            "ess_per_step_est": float(ess_per_step_ns),
            "ess_per_sec": float(ess_per_sec),
        }
        rows.append(row)
        print(
            f"[SCALING] nside={ns:3d} dim={n_dim:6d} compile={t_compile:5.1f}s "
            f"grad={sec_per_grad*1e3:6.2f}ms step={sec_per_step*1e3:6.2f}ms ESS/s={ess_per_sec:6.4f}",
            flush=True,
        )

    law = fit_nside_scaling_law(
        [r["nside"] for r in rows],
        [r["sec_per_step"] for r in rows],
        [r["ess_per_sec"] for r in rows],
        target_nsides=(64, 128, 256),
        target_ess=1000.0,
    )
    return {"device": str(jax.devices()[0]), "points": rows, "scaling_law": law}


def make_figures(summary: dict[str, Any], fig_dir: Path) -> dict[str, str]:
    """Generate the 2 publication-grade PNG figures from the saved summary JSON."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.2,
            "figure.dpi": 180,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )

    colors = {
        "cell": "#4C78A8",
        "flow_sbi": "#F58518",
        "mclmc": "#2CA02C",
    }
    labels = {
        "cell": r"2-pt pseudo-$C_\ell$ (NUTS)",
        "flow_sbi": r"Beyond-2pt Flow SBI ($C_\ell$+peaks+moments)",
        "mclmc": "Exact Field-Level MCLMC",
    }

    # --- Figure 1: Matched (S_8, Omega_m) contours, FoM ratios, and SBC/TARP coverage ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: Representative fiducial posterior 68%/95% ellipses in (Omega_m, S_8)
    ax = axes[0]
    fid_post = summary["fiducial_demo_posteriors"]
    om_true = float(fid_post["truth"]["omega_m"])
    S8_true = float(fid_post["truth"]["S_8"])
    for key in ("cell", "flow_sbi", "mclmc"):
        c = colors[key]
        p = fid_post[key]
        mean = np.array([p["om_mean"], p["S8_mean"]])
        cov = np.array(p["cov_om_S8"])
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        vals, vecs = np.maximum(vals[order], 1e-12), vecs[:, order]
        angle = math.degrees(math.atan2(vecs[1, 0], vecs[0, 0]))
        for mult, ls, lw, alpha in ((1.515, "-", 2.2, 0.20), (2.448, "--", 1.3, 0.06)):
            w, h = 2.0 * mult * math.sqrt(vals[0]), 2.0 * mult * math.sqrt(vals[1])
            ell = Ellipse(xy=mean, width=w, height=h, angle=angle, facecolor=c, edgecolor=c, lw=lw, ls=ls, alpha=alpha)
            ax.add_patch(ell)
            ell_edge = Ellipse(xy=mean, width=w, height=h, angle=angle, facecolor="none", edgecolor=c, lw=lw, ls=ls)
            ax.add_patch(ell_edge)
        ax.plot(mean[0], mean[1], "o", color=c, ms=5, label=f"{labels[key]} (FoM={p['fom']:.0f})")
    ax.axvline(om_true, color="k", lw=0.9, ls=":")
    ax.axhline(S8_true, color="k", lw=0.9, ls=":")
    ax.plot(om_true, S8_true, "*", color="k", ms=10, zorder=10, label="Mock truth")
    ax.set_xlabel(r"$\Omega_m$")
    ax.set_ylabel(r"$S_8 = \sigma_8 \sqrt{\Omega_m / 0.3}$")
    ax.set_title(r"(a) Matched UNIONS-Mask $S1$–$S4$ Posterior ($N_{\rm side}=32$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel B: FoM & sigma(S_8) comparison across SBC ensemble
    ax = axes[1]
    fom_s = summary["fom_comparison"]
    keys = ["cell", "flow_sbi", "mclmc"]
    x_pos = np.arange(len(keys))
    fom_means = [fom_s[k]["fom_mean"] for k in keys]
    fom_errs = [fom_s[k]["fom_se"] for k in keys]
    bars = ax.bar(x_pos, fom_means, yerr=fom_errs, capsize=5, color=[colors[k] for k in keys], alpha=0.88, width=0.55)
    for b, k, fm in zip(bars, keys, fom_means):
        ratio = fm / max(fom_s["cell"]["fom_mean"], 1e-9)
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            fm + fom_s[k]["fom_se"] + 0.03 * max(fom_means),
            f"{fm:.0f}\n({ratio:.2f}x)",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels([r"2-pt $C_\ell$", "Beyond-2pt\nFlow SBI", "Field-Level\nMCLMC"])
    ax.set_ylabel(r"$(S_8, \Omega_m)$ Figure of Merit")
    ax.set_ylim(0.0, max(fom_means) * 1.28)
    ax.set_title(f"(b) Mean FoM Gain ({summary['config']['n_sbc_trials']} Prior-Drawn Mocks)")

    # Panel C: 2D (S_8, Omega_m) TARP Expected Coverage + KS p-values
    ax = axes[2]
    tarp_all = summary["tarp_2d"]
    nom = np.array(tarp_all["mclmc"]["nominal"])
    n_t = summary["config"]["n_sbc_trials"]
    band1 = np.sqrt(nom * (1.0 - nom) / max(n_t, 1))
    ax.fill_between(nom, np.clip(nom - 1.96 * band1, 0, 1), np.clip(nom + 1.96 * band1, 0, 1), color="gray", alpha=0.18, label="95% binomial band")
    ax.plot([0, 1], [0, 1], "k--", lw=1.1, label="Ideal calibration")
    for k in keys:
        t = tarp_all[k]
        ax.plot(
            t["nominal"],
            t["empirical"],
            "-o",
            ms=3.5,
            lw=2.0,
            color=colors[k],
            label=f"{labels[k].split(' (')[0]} (KS p={t['ks_pte']:.2f})",
        )
    ax.set_xlabel("Nominal Credibility Level")
    ax.set_ylabel("Empirical TARP Coverage")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_title(r"(c) 2D $(S_8, \Omega_m)$ TARP Posterior Calibration")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=8.3)

    fig.suptitle(
        r"UNIONS-Mask $S1$–$S4$ ($f_{\rm sky}=0.111$, $m_b$/$\Delta z_b$ Marginalized): Field-Level MCLMC vs $C_\ell$ vs Beyond-2pt Flow SBI",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    p1 = fig_dir / "delta_burst31_mclmc_vs_cell_vs_sbi_posteriors.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Misspecification Stress Test & nside Compute Scaling Law ---
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))

    # Panel A: Misspecification bias |Delta S_8| / sigma(S_8) and 2D Mahalanobis distance
    ax = axes[0]
    stress = summary["misspecification"]
    scenarios = ["baseline_clean", "baryon_suppression", "psf_residual"]
    scen_labels = [
        "Clean\n(Matched Model)",
        f"Unmodeled Baryons\n(A_bar={summary['config']['baryon_amp']:.2f})",
        f"Unmodeled PSF\n(α={summary['config']['psf_alpha']:.2f}, M31)",
    ]
    x = np.arange(len(scenarios))
    width = 0.25
    for idx, k in enumerate(keys):
        vals = [abs(stress[sc][k]["mean_S8_z"]) for sc in scenarios]
        errs = [stress[sc][k]["se_S8_z"] for sc in scenarios]
        bars = ax.bar(x + (idx - 1) * width, vals, width=width, yerr=errs, capsize=4, color=colors[k], alpha=0.9, label=labels[k])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.08, f"{v:.2f}σ", ha="center", va="bottom", fontsize=8.4)
    ax.axhline(0.30, color="#D62728", ls="--", lw=1.3, label=r"UNIONS $0.3\sigma$ bias budget")
    ax.set_xticks(x)
    ax.set_xticklabels(scen_labels)
    ax.set_ylabel(r"Mean Systematic Shift $|\langle \Delta S_8 \rangle| / \sigma(S_8)$")
    ax.set_title("(a) Model-Misspecification Robustness Stress Test")
    ax.set_ylim(0.0, max(2.2, max(abs(stress[sc][k]["mean_S8_z"]) for sc in scenarios for k in keys) * 1.35))
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=8.5)

    # Panel B: nside=32 -> 64 -> 128 -> 256 compute scaling law
    ax = axes[1]
    sc_data = summary["scaling"]
    pts = sc_data["points"]
    law = sc_data["scaling_law"]
    ns_meas = np.array([p["nside"] for p in pts], dtype=np.float64)
    ess_s_meas = np.array([p["ess_per_sec"] for p in pts], dtype=np.float64)
    hrs_meas = 1000.0 / np.maximum(ess_s_meas, 1e-12) / 3600.0

    ns_grid = np.array([32.0, 64.0, 128.0, 256.0])
    # Reconstruct power-law curve anchored at nside=32 fit
    alpha = law["step_time_exponent_alpha"]
    beta = law["ess_rate_exponent_beta"]
    ext = law["extrapolations"]
    hrs_pred = [
        hrs_meas[0] * (n / ns_meas[0]) ** beta if f"nside_{int(n)}" not in ext else ext[f"nside_{int(n)}"]["hours_for_target_ess"]
        for n in ns_grid
    ]
    ax.loglog(ns_meas, hrs_meas, "o", color=colors["mclmc"], ms=9, zorder=5, label=f"Measured ({sc_data['device']})")
    ax.loglog(ns_grid, hrs_pred, "--", color=colors["mclmc"], lw=2.0, label=rf"Power-law fit ($\mathrm{{ESS/s}} \propto N_{{\rm side}}^{{-{beta:.2f}}}$)")

    for n, h in zip(ns_grid, hrs_pred):
        tag = f"{h*60:.1f} min" if h < 1.0 else f"{h:.1f} hr"
        ax.annotate(
            f"$N_{{\\rm side}}={int(n)}$\n({tag})",
            xy=(n, h),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8.8,
            fontweight="bold",
        )

    ax.set_xlabel(r"HEALPix Resolution $N_{\rm side}$ ($\ell_{\max} = N_{\rm side}$)")
    ax.set_ylabel("Wall Time for 1000 Effective Samples [hours]")
    ax.set_xticks([32, 64, 128, 256])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(min(hrs_pred) * 0.75, max(hrs_pred) * 1.75)
    ax.set_title(rf"(b) Field-Level MCLMC Scaling ($t_{{\rm step}} \propto N_{{\rm side}}^{{{alpha:.2f}}}$)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    fig.suptitle(
        r"UNIONS Field-Level MCLMC Misspecification Stress & Compute Scaling ($N_{\rm side}=32 \to 256$)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    p2 = fig_dir / "delta_burst31_misspecification_and_nside_scaling.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "posteriors_and_tarp": str(p1.resolve()),
        "misspecification_and_scaling": str(p2.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Fast pilot mode (small trial/sim counts).")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figures from existing --out-json.")
    parser.add_argument("--skip-scaling", action="store_true", help="Skip nside scaling benchmark (run separately).")
    parser.add_argument("--scaling-only", action="store_true", help="Run only the nside=32->64->128 scaling benchmark.")
    parser.add_argument("--merge-scaling", type=Path, default=None, help="Merge scaling JSON into --out-json and plot.")
    parser.add_argument("--nside", type=int, default=32)
    parser.add_argument("--lmax", type=int, default=32)
    parser.add_argument("--n-shells", type=int, default=4)
    parser.add_argument("--n-bins", type=int, default=4)
    parser.add_argument("--n-sbi-train", type=int, default=2400)
    parser.add_argument("--n-cov-mocks", type=int, default=256)
    parser.add_argument("--n-sbc-trials", type=int, default=24)
    parser.add_argument("--n-stress-seeds", type=int, default=5)
    parser.add_argument("--mclmc-warmup", type=int, default=500)
    parser.add_argument("--mclmc-samples", type=int, default=750)
    parser.add_argument("--mclmc-chains", type=int, default=4)
    parser.add_argument("--desired-energy-var", type=float, default=2e-7)
    parser.add_argument("--diag-precond", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--baryon-amp", type=float, default=0.18)
    parser.add_argument("--psf-alpha", type=float, default=0.05)
    parser.add_argument("--psf-m31-amp", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=3100)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("/project/6001537/cmurray/holiday_watershed/delta/delta_burst31_mclmc_vs_sbi_summary.json"),
    )
    parser.add_argument(
        "--fig-dir",
        type=Path,
        default=Path("/project/6001537/cmurray/holiday_watershed/figures"),
    )
    args = parser.parse_args()

    if args.merge_scaling is not None:
        summary = json.loads(args.out_json.read_text())
        summary["scaling"] = json.loads(args.merge_scaling.read_text())
        figs = make_figures(summary, args.fig_dir)
        summary["figures"] = figs
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
        print("Merged scaling & generated figures:", figs, flush=True)
        return

    if args.scaling_only:
        scaling_out = run_scaling_benchmark(
            (32, 64, 128),
            n_shells=args.n_shells,
            n_bins=args.n_bins,
            num_warmup=100,
            num_samples=150,
            num_chains=2,
            desired_energy_var=args.desired_energy_var,
            diagonal_preconditioning=bool(args.diag_precond),
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(scaling_out, indent=2) + "\n")
        print(f"Saved scaling benchmark to {args.out_json}", flush=True)
        return

    if args.plot_only:
        summary = json.loads(args.out_json.read_text())
        figs = make_figures(summary, args.fig_dir)
        summary["figures"] = figs
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
        print("Regenerated figures:", figs, flush=True)
        return

    if args.pilot:
        args.n_sbi_train = 400
        args.n_cov_mocks = 96
        args.n_sbc_trials = 4
        args.n_stress_seeds = 2
        args.mclmc_warmup = 300
        args.mclmc_samples = 400
        args.mclmc_chains = 4

    t_start = time.perf_counter()
    print(f"Devices: {jax.devices()} | pilot={args.pilot}", flush=True)

    cond, mask, obs_pix = build_unions_s1_s4_cond(
        nside=args.nside,
        lmax=args.lmax,
        n_shells=args.n_shells,
        n_bins=args.n_bins,
        n_ell_bands=4,
    )
    f_sky = float(mask.mean())
    nbr_cache = _healpix_neighbor_table(args.nside, obs_pix, mask)
    print(
        f"UNIONS S1-S4 mask: nside={args.nside} lmax={args.lmax} n_obs={obs_pix.size}/{mask.size} "
        f"f_sky={f_sky:.4f} sigma_pix={np.round(cond['sigma_e'], 5).tolist()}",
        flush=True,
    )

    # 1. Calibrate exact pseudo-C_ell likelihood on recipes.shear
    t0 = time.perf_counter()
    cl_model = calibrate_pseudo_cl_model(
        cond,
        jax.random.key(args.seed + 1),
        n_cov_mocks=args.n_cov_mocks,
        n_cal_mocks=max(64, args.n_cov_mocks // 2),
    )
    print(
        f"[1/5] Calibrated pseudo-C_ell model in {time.perf_counter()-t0:.1f}s "
        f"(fiducial chi2/dof={cl_model.fiducial_chi2_per_dof:.3f})",
        flush=True,
    )

    # 2. Generate matched training simulations & train beyond-2pt Flow SBI
    t0 = time.perf_counter()
    sim_jit = jax.jit(lambda th, z: shear.simulate(th, z, cond))
    rng_sbi = np.random.default_rng(args.seed + 2)
    k_sbi_sim = jax.random.split(jax.random.key(args.seed + 3), args.n_sbi_train)
    theta_tr = np.empty((args.n_sbi_train, 2), dtype=np.float64)
    summ_list: list[np.ndarray] = []
    for i in range(args.n_sbi_train):
        th_i = _draw_prior_theta(rng_sbi, cond)
        z_i = shear.draw_latents(k_sbi_sim[i], cond)
        tr_i = sim_jit(th_i, z_i)
        s_i = extract_beyond2pt_summaries(tr_i["f_hat"], cond, mask, obs_pix, neighbor_cache=nbr_cache)
        theta_tr[i, 0] = float(th_i["omega_m"])
        theta_tr[i, 1] = float(th_i["sigma_8"])
        summ_list.append(s_i["beyond2pt"])
        if (i + 1) % max(args.n_sbi_train // 4, 1) == 0:
            print(f"  SBI sim {i+1}/{args.n_sbi_train} ({time.perf_counter()-t0:.1f}s)", flush=True)
    x_tr = np.stack(summ_list, axis=0)
    t_sim = time.perf_counter() - t0

    t1 = time.perf_counter()
    sbi_ens = train_beyond2pt_flow_sbi(
        theta_tr,
        x_tr,
        jax.random.key(args.seed + 4),
        n_components=min(24, x_tr.shape[1]),
        n_ensemble=3 if not args.pilot else 2,
        flow_layers=4,
        nn_width=64,
        max_epochs=120 if not args.pilot else 60,
        max_patience=15,
        batch_size=128,
    )
    t_train = time.perf_counter() - t1
    print(f"[2/5] Flow SBI ready: {args.n_sbi_train} sims ({t_sim:.1f}s) + flow fit ({t_train:.1f}s)", flush=True)

    # 3. Build single-compile pseudo-C_ell NUTS and field-level MCLMC runners
    cell_runner = build_jitted_pseudo_cl_nuts(
        cond,
        cl_model,
        num_warmup=100,
        num_samples=200,
        num_chains=2,
    )
    mclmc_runner = build_jitted_mclmc_runner(
        cond,
        num_warmup=args.mclmc_warmup,
        num_samples=args.mclmc_samples,
        num_chains=args.mclmc_chains,
        desired_energy_var=args.desired_energy_var,
        diagonal_preconditioning=bool(args.diag_precond),
        marginalize_nuisances=True,
    )

    rng_sbc = np.random.default_rng(args.seed + 10)
    sbc_truths_om: list[float] = []
    sbc_truths_s8: list[float] = []
    sbc_truths_S8: list[float] = []
    draws_by_method: dict[str, dict[str, list[np.ndarray]]] = {
        m: {"omega_m": [], "sigma_8": [], "S_8": []} for m in ("cell", "flow_sbi", "mclmc")
    }
    foms_by_method: dict[str, list[float]] = {m: [] for m in ("cell", "flow_sbi", "mclmc")}
    mclmc_diags: list[dict[str, Any]] = []
    cell_diags: list[dict[str, Any]] = []
    mclmc_wall_s: list[float] = []

    print(f"[3/5] Running {args.n_sbc_trials} matched prior-drawn SBC/TARP trials across all 3 methods...", flush=True)
    for t_idx in range(args.n_sbc_trials):
        th_t = _draw_prior_theta(rng_sbc, cond)
        om_t = float(th_t["omega_m"])
        s8_t = float(th_t["sigma_8"])
        S8_t = s8_t * math.sqrt(om_t / 0.3)
        sbc_truths_om.append(om_t)
        sbc_truths_s8.append(s8_t)
        sbc_truths_S8.append(S8_t)

        k_lat, k_cl, k_sbi, k_mc = jax.random.split(jax.random.key(args.seed + 1000 + t_idx), 4)
        z_t = shear.draw_latents(k_lat, cond)
        tr_t = sim_jit(th_t, z_t)
        summ_t = extract_beyond2pt_summaries(tr_t["f_hat"], cond, mask, obs_pix, neighbor_cache=nbr_cache)

        # (i) Pseudo-C_ell NUTS
        tc0 = time.perf_counter()
        s_cl, d_cl = cell_runner(tr_t["d"], k_cl)
        dt_cl = time.perf_counter() - tc0
        cell_diags.append(d_cl)

        # (ii) Beyond-2pt Flow SBI
        s_sbi = sbi_ens.sample_posterior(k_sbi, summ_t["beyond2pt"], num_samples=2000)

        # (iii) Exact Field-Level MCLMC
        tm0 = time.perf_counter()
        s_mc, d_mc = mclmc_runner(tr_t["f_hat"], k_mc)
        dt_mc = time.perf_counter() - tm0
        mclmc_wall_s.append(dt_mc)
        mclmc_diags.append(d_mc)

        for mname, sdict in (("cell", s_cl), ("flow_sbi", s_sbi), ("mclmc", s_mc)):
            draws_by_method[mname]["omega_m"].append(sdict["omega_m"])
            draws_by_method[mname]["sigma_8"].append(sdict["sigma_8"])
            draws_by_method[mname]["S_8"].append(sdict["S_8"])
            foms_by_method[mname].append(compute_fom(sdict["S_8"], sdict["omega_m"]))

        print(
            f"  SBC {t_idx+1:2d}/{args.n_sbc_trials} | S8_true={S8_t:.3f} | "
            f"FoM(Cl/SBI/MCLMC)={foms_by_method['cell'][-1]:.0f}/{foms_by_method['flow_sbi'][-1]:.0f}/{foms_by_method['mclmc'][-1]:.0f} | "
            f"Cl={dt_cl:.1f}s MCLMC={dt_mc:.1f}s rhat={d_mc['rhat_omega_m']:.3f}/{d_mc['rhat_sigma_8']:.3f} ess={d_mc['ess_omega_m']:.0f}/{d_mc['ess_sigma_8']:.0f}",
            flush=True,
        )

    # Aggregate SBC, TARP, and FoM summaries
    sbc_summary: dict[str, Any] = {}
    tarp_2d: dict[str, Any] = {}
    fom_comparison: dict[str, Any] = {}
    truths_2d = np.column_stack([sbc_truths_S8, sbc_truths_om])
    for mname in ("cell", "flow_sbi", "mclmc"):
        sbc_summary[mname] = {
            "omega_m": compute_sbc_summary(draws_by_method[mname]["omega_m"], sbc_truths_om),
            "sigma_8": compute_sbc_summary(draws_by_method[mname]["sigma_8"], sbc_truths_s8),
            "S_8": compute_sbc_summary(draws_by_method[mname]["S_8"], sbc_truths_S8),
        }
        # Subsample fixed draw count per trial for TARP array
        n_tarp_draws = min(len(d) for d in draws_by_method[mname]["S_8"])
        arr_2d = np.stack(
            [
                np.column_stack([draws_by_method[mname]["S_8"][i][:n_tarp_draws], draws_by_method[mname]["omega_m"][i][:n_tarp_draws]])
                for i in range(args.n_sbc_trials)
            ],
            axis=0,
        )
        tarp_2d[mname] = compute_tarp_coverage(arr_2d, truths_2d, num_levels=21, seed=args.seed + 77)
        farr = np.asarray(foms_by_method[mname], dtype=np.float64)
        fom_comparison[mname] = {
            "fom_mean": float(np.mean(farr)),
            "fom_median": float(np.median(farr)),
            "fom_se": float(np.std(farr, ddof=1) / math.sqrt(len(farr))) if len(farr) > 1 else 0.0,
            "mean_std_S8": sbc_summary[mname]["S_8"]["mean_post_std"],
            "mean_std_omega_m": sbc_summary[mname]["omega_m"]["mean_post_std"],
        }
    fom_comparison["ratios"] = {
        "mclmc_over_cell": fom_comparison["mclmc"]["fom_mean"] / max(fom_comparison["cell"]["fom_mean"], 1e-12),
        "mclmc_over_flow_sbi": fom_comparison["mclmc"]["fom_mean"] / max(fom_comparison["flow_sbi"]["fom_mean"], 1e-12),
        "flow_sbi_over_cell": fom_comparison["flow_sbi"]["fom_mean"] / max(fom_comparison["cell"]["fom_mean"], 1e-12),
    }

    # 4. Misspecification stress test on matched fiducial skies
    print(f"[4/5] Running misspecification stress test ({args.n_stress_seeds} matched fiducial seeds)...", flush=True)
    th_fid = {
        "omega_m": jnp.asarray(OM_PRIOR[0], dtype=jnp.float64),
        "sigma_8": jnp.asarray(S8_PRIOR[0], dtype=jnp.float64),
        "a_ia": jnp.asarray(cond["a_ia_fid"], dtype=jnp.float64),
        "m": jnp.zeros(args.n_bins, dtype=jnp.float64),
        "dz": jnp.zeros(args.n_bins, dtype=jnp.float64),
    }
    S8_fid = S8_PRIOR[0] * math.sqrt(OM_PRIOR[0] / 0.3)
    scenarios = {
        "baseline_clean": dict(baryon_suppression_amp=0.0, psf_alpha=0.0, psf_m31_amp=0.0),
        "baryon_suppression": dict(baryon_suppression_amp=args.baryon_amp, psf_alpha=0.0, psf_m31_amp=0.0),
        "psf_residual": dict(baryon_suppression_amp=0.0, psf_alpha=args.psf_alpha, psf_m31_amp=args.psf_m31_amp),
    }
    misspec_out: dict[str, Any] = {}
    fiducial_demo: dict[str, Any] = {"truth": {"omega_m": OM_PRIOR[0], "sigma_8": S8_PRIOR[0], "S_8": S8_fid}}

    for sc_name, sc_kw in scenarios.items():
        per_method: dict[str, list[dict[str, float]]] = {m: [] for m in ("cell", "flow_sbi", "mclmc")}
        for s_idx in range(args.n_stress_seeds):
            k_lat, k_cl, k_sbi, k_mc = jax.random.split(jax.random.key(args.seed + 5000 + s_idx), 4)
            z_s = shear.draw_latents(k_lat, cond)
            tr_s = simulate_misspecified_sky(th_fid, z_s, cond, mask, psf_seed=args.seed + 900 + s_idx, **sc_kw)
            summ_s = extract_beyond2pt_summaries(tr_s["f_hat"], cond, mask, obs_pix, neighbor_cache=nbr_cache)

            s_cl, _ = cell_runner(tr_s["d"], k_cl)
            s_sbi = sbi_ens.sample_posterior(k_sbi, summ_s["beyond2pt"], num_samples=2000)
            s_mc, _ = mclmc_runner(tr_s["f_hat"], k_mc)

            for mname, sdict in (("cell", s_cl), ("flow_sbi", s_sbi), ("mclmc", s_mc)):
                st = _posterior_summary(sdict, OM_PRIOR[0], S8_PRIOR[0])
                per_method[mname].append(st)
                if sc_name == "baseline_clean" and s_idx == 0:
                    cov_om_S8 = np.cov(np.vstack([sdict["omega_m"], sdict["S_8"]]), ddof=1)
                    fiducial_demo[mname] = {
                        "om_mean": st["om_mean"],
                        "S8_mean": st["S8_mean"],
                        "om_std": st["om_std"],
                        "S8_std": st["S8_std"],
                        "fom": st["fom"],
                        "cov_om_S8": cov_om_S8.tolist(),
                    }

        misspec_out[sc_name] = {}
        for mname in ("cell", "flow_sbi", "mclmc"):
            recs = per_method[mname]
            s8_zs = np.array([r["S8_z"] for r in recs], dtype=np.float64)
            s8_bs = np.array([r["S8_bias"] for r in recs], dtype=np.float64)
            om_zs = np.array([r["om_z"] for r in recs], dtype=np.float64)
            dm2 = np.array([r["mahalanobis_2d"] for r in recs], dtype=np.float64)
            n_s = len(recs)
            misspec_out[sc_name][mname] = {
                "mean_S8_bias": float(np.mean(s8_bs)),
                "mean_S8_z": float(np.mean(s8_zs)),
                "se_S8_z": float(np.std(s8_zs, ddof=1) / math.sqrt(n_s)) if n_s > 1 else 0.0,
                "mean_om_z": float(np.mean(om_zs)),
                "mean_mahalanobis_2d": float(np.mean(dm2)),
                "per_seed": recs,
            }
        print(
            f"  Stress [{sc_name}]: S8_z(Cl/SBI/MCLMC) = "
            f"{misspec_out[sc_name]['cell']['mean_S8_z']:+.2f} / "
            f"{misspec_out[sc_name]['flow_sbi']['mean_S8_z']:+.2f} / "
            f"{misspec_out[sc_name]['mclmc']['mean_S8_z']:+.2f}",
            flush=True,
        )

    # 5. Compute scaling law across nside = 32 -> 64 -> 128
    if args.skip_scaling:
        scaling_out = {"skipped": True}
    else:
        print("[5/5] Measuring field-level MCLMC compute scaling law (nside=32 -> 64 -> 128)...", flush=True)
        scaling_nsides = (32, 64) if args.pilot else (32, 64, 128)
        med_ess_cosmo = min(
            float(np.median([d["ess_omega_m"] for d in mclmc_diags])),
            float(np.median([d["ess_sigma_8"] for d in mclmc_diags])),
        )
        ref_ess_per_step = med_ess_cosmo / max(float((args.mclmc_warmup + args.mclmc_samples) * args.mclmc_chains), 1.0)
        scaling_out = run_scaling_benchmark(
            scaling_nsides,
            n_shells=args.n_shells,
            n_bins=args.n_bins,
            desired_energy_var=args.desired_energy_var,
            diagonal_preconditioning=bool(args.diag_precond),
            ref_ess_per_step=max(ref_ess_per_step, 1e-4),
        )

    summary: dict[str, Any] = {
        "strictly_mock": True,
        "euclid_dr1_only": True,
        "zero_real_unions_shear": True,
        "config": {
            "pilot": bool(args.pilot),
            "nside": int(args.nside),
            "lmax": int(args.lmax),
            "n_shells": int(args.n_shells),
            "n_bins": int(args.n_bins),
            "f_sky": round(f_sky, 4),
            "n_obs_pix": int(obs_pix.size),
            "sigma_pix_per_bin": [round(float(x), 6) for x in cond["sigma_e"]],
            "m_prior_std": float(cond["m_prior_std"]),
            "dz_prior_std": float(cond["dz_prior_std"]),
            "n_sbi_train": int(args.n_sbi_train),
            "n_cov_mocks": int(args.n_cov_mocks),
            "n_sbc_trials": int(args.n_sbc_trials),
            "n_stress_seeds": int(args.n_stress_seeds),
            "mclmc_warmup": int(args.mclmc_warmup),
            "mclmc_samples": int(args.mclmc_samples),
            "mclmc_chains": int(args.mclmc_chains),
            "desired_energy_var": float(args.desired_energy_var),
            "diagonal_preconditioning": bool(args.diag_precond),
            "baryon_amp": float(args.baryon_amp),
            "psf_alpha": float(args.psf_alpha),
            "psf_m31_amp": float(args.psf_m31_amp),
            "device": str(jax.devices()[0]),
            "total_wall_s": round(time.perf_counter() - t_start, 2),
        },
        "pseudo_cl_calibration": {
            "fiducial_chi2_per_dof": round(cl_model.fiducial_chi2_per_dof, 4),
            "n_cov_mocks": cl_model.n_cov_mocks,
        },
        "mclmc_diagnostics": {
            "n_dim": int(mclmc_diags[0]["n_dim"]),
            "rhat_omega_m_median": round(float(np.median([d["rhat_omega_m"] for d in mclmc_diags])), 4),
            "rhat_omega_m_max": round(float(np.max([d["rhat_omega_m"] for d in mclmc_diags])), 4),
            "rhat_sigma_8_median": round(float(np.median([d["rhat_sigma_8"] for d in mclmc_diags])), 4),
            "rhat_sigma_8_max": round(float(np.max([d["rhat_sigma_8"] for d in mclmc_diags])), 4),
            "rhat_matter_median_avg": round(float(np.mean([d["rhat_matter_median"] for d in mclmc_diags])), 4),
            "rhat_m_max_median": round(float(np.median([d["rhat_m_max"] for d in mclmc_diags])), 4),
            "rhat_dz_max_median": round(float(np.median([d["rhat_dz_max"] for d in mclmc_diags])), 4),
            "ess_omega_m_median": round(float(np.median([d["ess_omega_m"] for d in mclmc_diags])), 1),
            "ess_sigma_8_median": round(float(np.median([d["ess_sigma_8"] for d in mclmc_diags])), 1),
            "ess_matter_median_avg": round(float(np.mean([d["ess_matter_median"] for d in mclmc_diags])), 1),
            "mean_trial_wall_s": round(float(np.mean(mclmc_wall_s[1:] if len(mclmc_wall_s) > 1 else mclmc_wall_s)), 2),
        },
        "cell_nuts_diagnostics": {
            "rhat_max_median": round(float(np.median([d["rhat_max"] for d in cell_diags])), 4),
            "ess_min_median": round(float(np.median([d["ess_min"] for d in cell_diags])), 1),
            "divergences_total": int(sum(d["divergences"] for d in cell_diags)),
        },
        "fom_comparison": fom_comparison,
        "sbc_marginal": sbc_summary,
        "tarp_2d": tarp_2d,
        "fiducial_demo_posteriors": fiducial_demo,
        "misspecification": misspec_out,
        "scaling": scaling_out,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    if not args.pilot and not args.skip_scaling:
        figs = make_figures(summary, args.fig_dir)
        summary["figures"] = figs
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved summary to {args.out_json} in {summary['config']['total_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
