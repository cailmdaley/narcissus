"""Simulation-based field-level posterior coverage test for `narcissus.recipes.shear`.

Draws independent `(omega_m, sigma_8, latents)` realizations from the exact
prior, simulates partial-sky tomographic cosmic-shear maps with
`recipes.shear.simulate`, samples the joint field-level posterior
`(omega_m, sigma_8, latents["matter"])` with `narcissus.inference.sample`, and
measures:

- 68% and 95% credible-interval coverage with binomial standard errors for
  `omega_m`, `sigma_8`, and derived `S_8 = sigma_8 * sqrt(omega_m / 0.3)`
- PIT / rank uniformity (Kolmogorov-Smirnov statistic and PTE)
- Posterior z-score distribution and recovery bias
- Sampler diagnostics (split-chain R-hat, bulk ESS, divergences if NUTS)
- Field-level tomographic convergence map reconstruction: Pearson correlation
  `r(kappa_post_mean, kappa_true)` and pixel-level 68%/95% coverage

Supports sharding across Slurm tasks via `--start-trial` / `--end-trial` and
merging shard JSON files via `--merge`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from typing import Any

import ducc0
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from scipy.stats import kstest

from narcissus.cosmology import theory
from narcissus.fields import sht
from narcissus.inference import sample, unconstrain
from narcissus.observe import analytic
from narcissus.recipes import shear

jax.config.update("jax_enable_x64", True)

COSMO_FIXED = dict(omega_b=0.049, h=0.674, n_s=0.965, m_nu=0.06)
OM_PRIOR = (0.315, 0.05, 0.15, 0.55)  # mean, std, low, high
S8_PRIOR = (0.811, 0.08, 0.45, 1.25)  # mean, std, low, high


def _draw_truncated_normal(rng: np.random.Generator, mean: float, std: float, lo: float, hi: float) -> float:
    while True:
        val = float(rng.normal(mean, std))
        if lo < val < hi:
            return val


def build_cond(
    *,
    nside: int = 32,
    lmax: int = 32,
    n_shells: int = 4,
    n_bins: int = 2,
    sigma_e: float = 0.004,
    sigma_meas: float = 0.0005,
    response: float = 0.85,
    dec_min_deg: float = -20.0,
) -> tuple[dict[str, Any], np.ndarray]:
    """Build static survey conditions for partial-sky `nside` tomographic cosmic shear."""
    cosmo_fid = theory.Cosmology(omega_m=0.315, sigma_8=0.811, A_s=None, **COSMO_FIXED)
    zb = theory.distance_grid(cosmo_fid, 0.0, 1.8, num=n_shells + 1)
    shells = theory.linear_windows(zb)

    z_nz = np.linspace(0.02, 1.75, 120)
    centers = np.linspace(0.55, 1.05, n_bins)
    nz = np.stack([np.exp(-0.5 * ((z_nz - z0) / 0.16) ** 2) for z0 in centers], axis=0)

    npix = sht.nside2npix(nside)
    ang = ducc0.healpix.Healpix_Base(nside, "RING").pix2ang(np.arange(npix))
    dec_pix = 90.0 - np.degrees(ang[:, 0])
    ra_pix = np.degrees(ang[:, 1])
    obs_pix = np.flatnonzero(dec_pix > dec_min_deg)

    ra = np.concatenate([ra_pix[obs_pix] for _ in range(n_bins)])
    dec = np.concatenate([dec_pix[obs_pix] for _ in range(n_bins)])
    tomo_bin = np.concatenate([np.full(obs_pix.size, b, dtype=np.int64) for b in range(n_bins)])
    ell_edges = np.linspace(2, lmax + 1, 5, dtype=np.int64)

    cond = {
        "shells": shells,
        "z_nz": z_nz,
        "nz": nz,
        "nside": int(nside),
        "lmax": int(lmax),
        "ra": ra,
        "dec": dec,
        "tomo_bin": tomo_bin,
        "weight": np.ones(ra.size, dtype=np.float64),
        "ell_edges": ell_edges,
        "sigma_e": float(sigma_e),
        "sigma_meas": float(sigma_meas),
        "response": float(response),
        "observe": analytic.observe,
        "draw_observe_latents": analytic.draw_latents,
        "cosmo_fixed": COSMO_FIXED,
        "priors": {
            "omega_m": dist.Normal(OM_PRIOR[0], OM_PRIOR[1]),
            "sigma_8": dist.Normal(S8_PRIOR[0], S8_PRIOR[1]),
        },
    }
    return cond, obs_pix


def _param_stats(draws: np.ndarray, truth: float, prior_std: float) -> dict[str, float | bool]:
    mean = float(np.mean(draws))
    std = float(np.std(draws, ddof=1))
    q025, q16, q50, q84, q975 = [float(x) for x in np.quantile(draws, [0.025, 0.16, 0.50, 0.84, 0.975])]
    return {
        "truth": float(truth),
        "post_mean": mean,
        "post_median": q50,
        "post_std": std,
        "bias": mean - float(truth),
        "z_score": (float(truth) - mean) / max(std, 1e-12),
        "pit": float(np.mean(draws <= truth)),
        "in68": bool(q16 <= truth <= q84),
        "in95": bool(q025 <= truth <= q975),
        "std_over_prior": std / prior_std,
    }


def aggregate_trials(trials: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    """Compute ensemble calibration metrics across all completed trials."""
    trials = sorted(trials, key=lambda t: (t.get("seed", 0), int(t["trial"])))
    n = len(trials)
    if n == 0:
        raise ValueError("No trials to aggregate.")

    summary_params: dict[str, Any] = {}
    for pname in ("omega_m", "sigma_8", "S_8"):
        in68 = [bool(t["params"][pname]["in68"]) for t in trials]
        in95 = [bool(t["params"][pname]["in95"]) for t in trials]
        pits = np.array([float(t["params"][pname]["pit"]) for t in trials], dtype=np.float64)
        zs = np.array([float(t["params"][pname]["z_score"]) for t in trials], dtype=np.float64)
        biases = np.array([float(t["params"][pname]["bias"]) for t in trials], dtype=np.float64)
        stds = np.array([float(t["params"][pname]["post_std"]) for t in trials], dtype=np.float64)
        norm_bias = biases / np.maximum(stds, 1e-12)
        p68 = float(np.mean(in68))
        p95 = float(np.mean(in95))
        ks_stat, ks_p = kstest(pits, "uniform")
        summary_params[pname] = {
            "n_trials": n,
            "k68": int(sum(in68)),
            "coverage_68": round(p68, 4),
            "coverage_68_se": round(math.sqrt(p68 * (1.0 - p68) / n), 4),
            "coverage_68_nom_se": round(math.sqrt(0.68 * 0.32 / n), 4),
            "k95": int(sum(in95)),
            "coverage_95": round(p95, 4),
            "coverage_95_se": round(math.sqrt(p95 * (1.0 - p95) / n), 4),
            "coverage_95_nom_se": round(math.sqrt(0.95 * 0.05 / n), 4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_pte": round(float(ks_p), 4),
            "mean_z": round(float(np.mean(zs)), 4),
            "mean_z_se": round(float(np.std(zs, ddof=1) / math.sqrt(n)) if n > 1 else 0.0, 4),
            "std_z": round(float(np.std(zs, ddof=1)) if n > 1 else 0.0, 4),
            "mean_bias": round(float(np.mean(biases)), 5),
            "mean_bias_se": round(float(np.std(biases, ddof=1) / math.sqrt(n)) if n > 1 else 0.0, 5),
            "mean_norm_bias": round(float(np.mean(norm_bias)), 4),
            "mean_norm_bias_se": round(float(np.std(norm_bias, ddof=1) / math.sqrt(n)) if n > 1 else 0.0, 4),
            "mean_post_std": round(float(np.mean(stds)), 5),
            "mean_std_over_prior": round(float(np.mean([t["params"][pname]["std_over_prior"] for t in trials])), 4),
        }

    rhats_om = [float(t["diagnostics"]["rhat_omega_m"]) for t in trials]
    rhats_s8 = [float(t["diagnostics"]["rhat_sigma_8"]) for t in trials]
    rhats_field_med = [float(t["diagnostics"]["rhat_matter_median"]) for t in trials]
    rhats_field_p95 = [float(t["diagnostics"]["rhat_matter_p95"]) for t in trials]
    ess_om = [float(t["diagnostics"]["ess_omega_m"]) for t in trials]
    ess_s8 = [float(t["diagnostics"]["ess_sigma_8"]) for t in trials]
    ess_field_med = [float(t["diagnostics"]["ess_matter_median"]) for t in trials]
    times = [float(t["wall_s"]) for t in trials]

    map_r = [float(t["field"]["kappa_corr_mean"]) for t in trials]
    map_r_bins = np.array([t["field"]["kappa_corr_bins"] for t in trials], dtype=np.float64)
    map_cov68 = [float(t["field"]["pixel_coverage_68"]) for t in trials]
    map_cov95 = [float(t["field"]["pixel_coverage_95"]) for t in trials]
    map_z_std = [float(t["field"]["pixel_z_std"]) for t in trials]

    return {
        "config": config,
        "n_trials": n,
        "summary": summary_params,
        "diagnostics": {
            "rhat_omega_m_median": round(float(np.median(rhats_om)), 4),
            "rhat_omega_m_max": round(float(np.max(rhats_om)), 4),
            "rhat_sigma_8_median": round(float(np.median(rhats_s8)), 4),
            "rhat_sigma_8_max": round(float(np.max(rhats_s8)), 4),
            "rhat_matter_median_avg": round(float(np.mean(rhats_field_med)), 4),
            "rhat_matter_p95_avg": round(float(np.mean(rhats_field_p95)), 4),
            "ess_omega_m_median": round(float(np.median(ess_om)), 1),
            "ess_omega_m_min": round(float(np.min(ess_om)), 1),
            "ess_sigma_8_median": round(float(np.median(ess_s8)), 1),
            "ess_sigma_8_min": round(float(np.min(ess_s8)), 1),
            "ess_matter_median_avg": round(float(np.mean(ess_field_med)), 1),
            "divergences_total": int(sum(int(t["diagnostics"].get("divergences", 0)) for t in trials)),
            "mean_trial_wall_s": round(float(np.mean(times)), 2),
            "total_trial_wall_s": round(float(np.sum(times)), 2),
        },
        "field_summary": {
            "kappa_corr_mean": round(float(np.mean(map_r)), 4),
            "kappa_corr_std": round(float(np.std(map_r, ddof=1)) if n > 1 else 0.0, 4),
            "kappa_corr_per_bin_mean": [round(float(x), 4) for x in np.mean(map_r_bins, axis=0)],
            "pixel_coverage_68_mean": round(float(np.mean(map_cov68)), 4),
            "pixel_coverage_95_mean": round(float(np.mean(map_cov95)), 4),
            "pixel_z_std_mean": round(float(np.mean(map_z_std)), 4),
        },
        "trials": trials,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-trials", type=int, default=100)
    parser.add_argument("--start-trial", type=int, default=0)
    parser.add_argument("--end-trial", type=int, default=None)
    parser.add_argument("--nside", type=int, default=32)
    parser.add_argument("--lmax", type=int, default=32)
    parser.add_argument("--n-shells", type=int, default=4)
    parser.add_argument("--n-bins", type=int, default=2)
    parser.add_argument("--sigma-e", type=float, default=0.004)
    parser.add_argument("--sigma-meas", type=float, default=0.0005)
    parser.add_argument("--dec-min", type=float, default=-20.0)
    parser.add_argument("--method", choices=("mclmc", "nuts"), default="mclmc")
    parser.add_argument("--num-warmup", type=int, default=500)
    parser.add_argument("--num-samples", type=int, default=750)
    parser.add_argument("--num-chains", type=int, default=4)
    parser.add_argument("--desired-energy-var", type=float, default=2e-7)
    parser.add_argument("--diag-precond", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--kappa-draws", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--out-json", type=Path, default=Path("validation/results/field_coverage_nside32.json"))
    parser.add_argument("--merge", nargs="+", type=Path, default=None, help="Merge shard JSON files and write --out-json.")
    args = parser.parse_args()

    if args.merge:
        merged_trials: list[dict[str, Any]] = []
        cfg = None
        for p in args.merge:
            blob = json.loads(p.read_text())
            if cfg is None:
                cfg = blob["config"]
            merged_trials.extend({"seed": blob["config"]["seed"], **t} for t in blob["trials"])
        # A seed and a trial number name one sky; overlapping shards count once.
        by_id = {(t["seed"], int(t["trial"])): t for t in merged_trials}
        cfg["seed"] = sorted({seed for seed, _ in by_id})
        report = aggregate_trials(list(by_id.values()), cfg)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "trials"}, indent=2))
        return

    end_trial = args.n_trials if args.end_trial is None else int(args.end_trial)
    cond, obs_pix = build_cond(
        nside=args.nside,
        lmax=args.lmax,
        n_shells=args.n_shells,
        n_bins=args.n_bins,
        sigma_e=args.sigma_e,
        sigma_meas=args.sigma_meas,
        dec_min_deg=args.dec_min,
    )
    n_modes = args.n_shells * (args.lmax + 1) ** 2
    n_dim = n_modes + 2
    print(
        f"Devices: {jax.devices()} | nside={args.nside} lmax={args.lmax} n_shells={args.n_shells} "
        f"n_bins={args.n_bins} obs_pix={obs_pix.size}/{sht.nside2npix(args.nside)} "
        f"dim={n_dim} (2 cosmo + {n_modes} matter) | trials [{args.start_trial}, {end_trial})",
        flush=True,
    )

    fixed_nuis = {
        "a_ia": jnp.asarray(0.5, dtype=jnp.float64),
        "m": jnp.zeros(args.n_bins, dtype=jnp.float64),
        "dz": jnp.zeros(args.n_bins, dtype=jnp.float64),
    }

    sim_jit = jax.jit(lambda th, z: shear.simulate({**th, **fixed_nuis}, z, cond))
    kappa_jit = jax.jit(lambda om, s8, mat: shear._forward_fields({"omega_m": om, "sigma_8": s8, **fixed_nuis}, {"matter": mat}, cond)[0]["kappa"])

    # Compute exact Monte Carlo prior std for derived S_8 for contraction reporting.
    rng_pr = np.random.default_rng(12345)
    om_pr = np.array([_draw_truncated_normal(rng_pr, *OM_PRIOR) for _ in range(20000)])
    s8_pr = np.array([_draw_truncated_normal(rng_pr, *S8_PRIOR) for _ in range(20000)])
    S8_prior_std = float(np.std(s8_pr * np.sqrt(om_pr / 0.3)))

    example = {
        "omega_m": jnp.asarray(OM_PRIOR[0], dtype=jnp.float64),
        "sigma_8": jnp.asarray(S8_PRIOR[0], dtype=jnp.float64),
        "matter": jnp.zeros((args.n_shells, (args.lmax + 1) ** 2), dtype=jnp.float64),
    }
    bounds = {
        "omega_m": (OM_PRIOR[2], OM_PRIOR[3]),
        "sigma_8": (S8_PRIOR[2], S8_PRIOR[3]),
    }

    # Build a single reusable jitted sampler parameterized by observed data so XLA compiles once!
    def _log_post_for_data(q: dict[str, Any], data: jax.Array) -> jax.Array:
        return shear.log_density(
            {"omega_m": q["omega_m"], "sigma_8": q["sigma_8"], **fixed_nuis},
            {"matter": q["matter"]},
            data,
            cond,
        )

    _, to_params, to_u = unconstrain(lambda q: _log_post_for_data(q, jnp.zeros((args.n_bins, 2, sht.nside2npix(args.nside)))), bounds, example)
    u0 = to_u(example)

    # Exact linear coordinate rescaling so logit-bounded cosmological parameters have O(1)
    # posterior width matching the standard-normal matter field latents during MCLMC warmup.
    scale_tree = jax.tree.map(lambda a: jnp.ones_like(a, dtype=jnp.float64), example)
    scale_tree["omega_m"] = jnp.asarray(0.35, dtype=jnp.float64)
    scale_tree["sigma_8"] = jnp.asarray(0.15, dtype=jnp.float64)
    precond_scale, _ = jax.flatten_util.ravel_pytree(scale_tree)
    log_det_scale = jnp.sum(jnp.log(precond_scale))
    v0 = u0 / precond_scale

    # Pre-compile unconstrained transform + sampler once across all trials.
    # Reuse the exact unconstrained density wrapper from `unconstrain` inside a jitted function of `(data, key)`.
    def _run_one_trial(data: jax.Array, key: jax.Array):
        log_p_u, _, _ = unconstrain(lambda q: _log_post_for_data(q, data), bounds, example)
        log_p_v = lambda v: log_p_u(precond_scale * v) + log_det_scale
        extra: dict[str, Any] = (
            {"diagonal_preconditioning": bool(args.diag_precond), "desired_energy_var": float(args.desired_energy_var)}
            if args.method == "mclmc"
            else {}
        )
        v_samps, diag = sample(
            log_p_v,
            v0,
            key,
            method=args.method,
            num_warmup=args.num_warmup,
            num_samples=args.num_samples,
            num_chains=args.num_chains,
            **extra,
        )
        return v_samps * precond_scale, diag

    run_trial_jit = jax.jit(_run_one_trial) if args.method == "mclmc" else _run_one_trial

    config = {
        "recipe": "shear",
        "nside": args.nside,
        "lmax": args.lmax,
        "n_shells": args.n_shells,
        "n_bins": args.n_bins,
        "n_obs_pix": int(obs_pix.size),
        "f_sky": round(float(obs_pix.size / sht.nside2npix(args.nside)), 4),
        "n_dim": int(n_dim),
        "sigma_e": args.sigma_e,
        "sigma_meas": args.sigma_meas,
        "response": 0.85,
        "method": args.method,
        "num_warmup": args.num_warmup,
        "num_samples": args.num_samples,
        "num_chains": args.num_chains,
        "desired_energy_var": args.desired_energy_var,
        "diag_precond": bool(args.diag_precond),
        "seed": args.seed,
        "device": str(jax.devices()[0]),
    }

    trials_out: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    for trial in range(args.start_trial, end_trial):
        rng_t = np.random.default_rng(args.seed + trial)
        om_true = _draw_truncated_normal(rng_t, *OM_PRIOR)
        s8_true = _draw_truncated_normal(rng_t, *S8_PRIOR)
        S8_true = s8_true * math.sqrt(om_true / 0.3)

        k_lat, k_samp = jax.random.split(jax.random.key(args.seed + 10000 + trial), 2)
        z_true = shear.draw_latents(k_lat, cond)
        th_true = {"omega_m": jnp.asarray(om_true, dtype=jnp.float64), "sigma_8": jnp.asarray(s8_true, dtype=jnp.float64)}
        trace_true = sim_jit(th_true, z_true)
        data = trace_true["f_hat"]
        kappa_true = np.asarray(trace_true["f"]["kappa"], dtype=np.float64)

        t0 = time.perf_counter()
        u_samps, diag = run_trial_jit(data, k_samp)
        jax.block_until_ready(u_samps)
        dt = time.perf_counter() - t0

        p_samps = to_params(u_samps)
        om_draws = np.asarray(p_samps["omega_m"], dtype=np.float64).ravel()
        s8_draws = np.asarray(p_samps["sigma_8"], dtype=np.float64).ravel()
        S8_draws = s8_draws * np.sqrt(om_draws / 0.3)

        rhat_u = np.asarray(diag["rhat"], dtype=np.float64)
        ess_u = np.asarray(diag["ess"], dtype=np.float64)
        # ravel_pytree orders dict keys alphabetically: "matter", "omega_m", "sigma_8"
        # Verify exact leaf indices via a mask pytree so we never guess ordering!
        idx_tree = jax.tree.map(lambda a: jnp.zeros_like(a, dtype=jnp.int32), example)
        idx_tree["omega_m"] = jnp.asarray(1, dtype=jnp.int32)
        idx_tree["sigma_8"] = jnp.asarray(2, dtype=jnp.int32)
        idx_flat = np.asarray(jax.flatten_util.ravel_pytree(idx_tree)[0])
        i_om = int(np.flatnonzero(idx_flat == 1)[0])
        i_s8 = int(np.flatnonzero(idx_flat == 2)[0])
        i_mat = idx_flat == 0

        # Reconstruct convergence maps for a thinned set of posterior draws.
        mat_flat = np.asarray(p_samps["matter"], dtype=np.float64).reshape(-1, args.n_shells, (args.lmax + 1) ** 2)
        n_total = len(om_draws)
        sel_idx = np.linspace(0, n_total - 1, min(args.kappa_draws, n_total), dtype=int)
        kappas = np.stack(
            [
                np.asarray(
                    kappa_jit(
                        jnp.asarray(om_draws[j], dtype=jnp.float64),
                        jnp.asarray(s8_draws[j], dtype=jnp.float64),
                        jnp.asarray(mat_flat[j], dtype=jnp.float64),
                    ),
                    dtype=np.float64,
                )
                for j in sel_idx
            ],
            axis=0,
        )  # (n_k, n_bins, npix)
        k_mean = np.mean(kappas, axis=0)
        k_std = np.std(kappas, axis=0, ddof=1)
        corrs = [
            float(np.corrcoef(k_mean[b, obs_pix], kappa_true[b, obs_pix])[0, 1])
            for b in range(args.n_bins)
        ]
        k_z = (kappa_true[:, obs_pix] - k_mean[:, obs_pix]) / np.maximum(k_std[:, obs_pix], 1e-12)
        q025_k = np.quantile(kappas[:, :, obs_pix], 0.025, axis=0)
        q16_k = np.quantile(kappas[:, :, obs_pix], 0.16, axis=0)
        q84_k = np.quantile(kappas[:, :, obs_pix], 0.84, axis=0)
        q975_k = np.quantile(kappas[:, :, obs_pix], 0.975, axis=0)
        pix_cov68 = float(np.mean((kappa_true[:, obs_pix] >= q16_k) & (kappa_true[:, obs_pix] <= q84_k)))
        pix_cov95 = float(np.mean((kappa_true[:, obs_pix] >= q025_k) & (kappa_true[:, obs_pix] <= q975_k)))

        rec = {
            "trial": int(trial),
            "wall_s": round(dt, 2),
            "params": {
                "omega_m": _param_stats(om_draws, om_true, OM_PRIOR[1]),
                "sigma_8": _param_stats(s8_draws, s8_true, S8_PRIOR[1]),
                "S_8": _param_stats(S8_draws, S8_true, S8_prior_std),
            },
            "diagnostics": {
                "rhat_omega_m": round(float(rhat_u[i_om]), 4),
                "rhat_sigma_8": round(float(rhat_u[i_s8]), 4),
                "rhat_matter_median": round(float(np.nanmedian(rhat_u[i_mat])), 4),
                "rhat_matter_p95": round(float(np.nanpercentile(rhat_u[i_mat], 95)), 4),
                "ess_omega_m": round(float(ess_u[i_om]), 1),
                "ess_sigma_8": round(float(ess_u[i_s8]), 1),
                "ess_matter_median": round(float(np.nanmedian(ess_u[i_mat])), 1),
                "divergences": int(diag.get("divergences", 0)),
                "step_size_mean": round(float(np.mean(np.asarray(diag["step_size"]))), 5) if "step_size" in diag else None,
                "L_mean": round(float(np.mean(np.asarray(diag["L"]))), 4) if "L" in diag else None,
            },
            "field": {
                "kappa_corr_bins": [round(c, 4) for c in corrs],
                "kappa_corr_mean": round(float(np.mean(corrs)), 4),
                "pixel_coverage_68": round(pix_cov68, 4),
                "pixel_coverage_95": round(pix_cov95, 4),
                "pixel_z_mean": round(float(np.mean(k_z)), 4),
                "pixel_z_std": round(float(np.std(k_z)), 4),
            },
        }
        trials_out.append(rec)

        pS = rec["params"]["S_8"]
        d = rec["diagnostics"]
        print(
            f"trial {trial:3d} ({dt:5.1f}s) | S8 {pS['truth']:.4f} -> {pS['post_mean']:.4f}+/-{pS['post_std']:.4f} "
            f"(z={pS['z_score']:+.2f}, pit={pS['pit']:.3f}) | "
            f"om_std={rec['params']['omega_m']['post_std']:.4f} s8_std={rec['params']['sigma_8']['post_std']:.4f} | "
            f"rhat(om/s8/fld)={d['rhat_omega_m']:.3f}/{d['rhat_sigma_8']:.3f}/{d['rhat_matter_median']:.3f} "
            f"ess={d['ess_omega_m']:.0f}/{d['ess_sigma_8']:.0f}/{d['ess_matter_median']:.0f} | "
            f"r(k)={rec['field']['kappa_corr_mean']:.3f} pix68={pix_cov68:.3f}",
            flush=True,
        )

        # Checkpoint after every trial so long runs never lose progress.
        report = aggregate_trials(trials_out, config)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\nCompleted {len(trials_out)} trials in {time.perf_counter() - t_all:.1f}s", flush=True)
    report = aggregate_trials(trials_out, config)
    print(json.dumps({k: v for k, v in report.items() if k != "trials"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
