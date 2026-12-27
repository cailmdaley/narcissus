"""End-to-end closure tests and benchmarks for `narcissus.fullshape.mocks`.

Verifies unbiased recovery of input `f * sigma_8` and `b_1 * sigma_8` from
3D redshift-space mock catalogues across:
1. Spec-z (sigma_z = 0) at z = 0.5 for ZA, 2LPT, FastPM, and lognormal+ZA.
2. High-z precise photo-z (z = 0.8, sigma_NMAD = 0.01, f_cat = 0.02) — Calum's
   primary high-z spectrophotometric target.
3. Low-z LSx / SPHEREx x Legacy Surveys (z = 0.3, sigma_NMAD = 0.005, f_cat = 0.01).
4. Lightcone 2LPT mock with HEALPix mask, radial n(z), photo-z, and fiber collisions.
5. JIT forward + reverse-mode autodiff wall-time benchmark.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.cosmology import theory
from narcissus.fields import nbody
from narcissus.fullshape import mocks
from narcissus.fullshape.estimators import power_spectrum_multipoles
from narcissus.fullshape.window import sigma_r_from_sigma_nmad

jax.config.update("jax_enable_x64", True)

COSMO = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.677, n_s=0.966, sigma_8=0.81, A_s=None, m_nu=0.0)


def fit_kaiser_fsigma8(
    k_eff: np.ndarray | jax.Array,
    pk_ells: np.ndarray | jax.Array,
    pk_lin_at_k: np.ndarray | jax.Array,
    sigma8_z: float,
    *,
    pk_err: np.ndarray | jax.Array | None = None,
    ells: Sequence[int] = (0, 2),
    k_min: float = 0.0,
    k_max: float = 0.12,
    fit_fog: bool = False,
    sigma_z_chi: float = 0.0,
    f_cat: float = 0.0,
    sigma_cat_chi: float = 0.0,
) -> dict[str, float]:
    """Fit Kaiser (+ optional FoG damping and known photo-z kernel) to recover `(b1 * sigma8, f * sigma8)`.

    Uses SciPy nonlinear least squares on `k_min <= k_eff <= k_max`. Returns a
    dictionary with `b1`, `f`, `b1_sigma8`, `f_sigma8`, `sigma_fog`, `chi2`,
    and `ndof`.
    """
    from scipy.optimize import least_squares

    k_np = np.asarray(k_eff, dtype=np.float64)
    p_np = np.asarray(pk_ells, dtype=np.float64)
    plin_np = np.asarray(pk_lin_at_k, dtype=np.float64)

    sel = (k_np >= k_min) & (k_np <= k_max) & np.isfinite(k_np) & (k_np > 0)
    k_use = k_np[sel]
    p_use = p_np[: len(ells), sel]
    plin_use = plin_np[sel]
    if pk_err is None:
        err_use = np.maximum(0.05 * np.abs(p_use[0])[None, :], 1.0)
        err_use = np.broadcast_to(err_use, p_use.shape)
    else:
        err_use = np.asarray(pk_err, dtype=np.float64)[: len(ells), sel]

    def residuals(theta):
        b1_val, f_val = theta[0], theta[1]
        sig_val = theta[2] if fit_fog else 0.0
        model = np.asarray(
            mocks.kaiser_pk_multipoles(
                jnp.asarray(k_use),
                jnp.asarray(plin_use),
                b1_val,
                f_val,
                ells=ells,
                sigma_fog=sig_val,
                sigma_z_chi=sigma_z_chi,
                f_cat=f_cat,
                sigma_cat_chi=sigma_cat_chi,
            )
        )
        return ((p_use - model) / err_use).ravel()

    x0 = [1.5, 0.7, 3.0] if fit_fog else [1.5, 0.7]
    bounds = ([0.1, 0.0, 0.0], [10.0, 3.0, 30.0]) if fit_fog else ([0.1, 0.0], [10.0, 3.0])
    res = least_squares(residuals, x0=x0, bounds=bounds)
    b1_hat = float(res.x[0])
    f_hat = float(res.x[1])
    sig_hat = float(res.x[2]) if fit_fog else 0.0
    chi2 = float(np.sum(res.fun**2))
    ndof = int(res.fun.size - len(res.x))
    return {
        "b1": b1_hat,
        "f": f_hat,
        "b1_sigma8": b1_hat * float(sigma8_z),
        "f_sigma8": f_hat * float(sigma8_z),
        "sigma_fog": sig_hat,
        "chi2": chi2,
        "ndof": ndof,
    }


def run_box_closure(
    *,
    label: str,
    model: str,
    z: float,
    b1: float,
    box_size: float,
    n_grid: int,
    n_mocks: int,
    nbar: float,
    sigma_z: float = 0.0,
    f_cat: float = 0.0,
    sigma_cat: float = 0.15,
    k_max_fit: float = 0.065,
    fit_fog: bool = False,
    paint_mesh: int = 128,
    seed: int = 100,
) -> dict:
    k_grid = jnp.geomspace(1e-4, 10.0, 256)
    pk0_grid = theory.linear_matter_power(COSMO, k_grid, jnp.asarray(0.0))

    bg = nbody.background(COSMO)
    a = 1.0 / (1.0 + z)
    d1 = float(bg.at(bg.d1, jnp.asarray(a)))
    f_true = float(theory.growth_rate(COSMO, z))
    s8_z = d1 * COSMO.sigma_8
    fs8_true = f_true * s8_z
    bs8_true = b1 * s8_z

    h_z = 100.0 * COSMO.h * theory.hubble_e(COSMO, z)
    sig_chi = float(sigma_r_from_sigma_nmad(sigma_z, z, h_z)) if sigma_z > 0 else 0.0
    sig_cat_chi = float(sigma_r_from_sigma_nmad(sigma_cat, z, h_z)) if f_cat > 0 else 0.0

    k_edges = np.linspace(0.01, 0.20, 20)

    pk_list = []
    n_gal_list = []
    t0 = time.perf_counter()

    for i in range(n_mocks):
        key = jax.random.key(seed + i)
        k_lat, k_cat = jax.random.split(key)
        latents = jax.random.normal(k_lat, (n_grid, n_grid, n_grid))
        # Average over all 3 Cartesian lines of sight (x, y, z) to reduce P_2 cosmic variance by sqrt(3).
        pk_3 = []
        for axis_idx, los_axis in enumerate(("x", "y", "z")):
            cat = mocks.sample_box_catalog(
                COSMO,
                latents,
                k_grid,
                pk0_grid,
                box_size=box_size,
                z=z,
                nbar=nbar,
                key=jax.random.fold_in(k_cat, axis_idx),
                model=model,
                b1=b1,
                los=los_axis,
                sigma_z=sigma_z,
                f_cat=f_cat,
                sigma_cat=sigma_cat,
                n_steps=5,
                mesh_factor=2,
            )
            n_gal = int(cat.pos_rsd.shape[0])
            if axis_idx == 0:
                n_gal_list.append(n_gal)
            pk = power_spectrum_multipoles(
                cat.pos_rsd, k_edges=k_edges, nmesh=paint_mesh, boxsize=box_size, los=los_axis, ells=(0, 2, 4)
            )
            pk_3.append(np.asarray(pk.poles))
        pk_list.append(np.mean(pk_3, axis=0))

    elapsed = time.perf_counter() - t0
    pk_arr = np.asarray(pk_list)  # (n_mocks, 3, nk)
    pk_mean = np.mean(pk_arr, axis=0)
    pk_sem = np.std(pk_arr, axis=0, ddof=1) / np.sqrt(n_mocks)

    k_eff_np = np.asarray(pk.k)
    pk_lin_z = (d1**2) * np.interp(k_eff_np, np.asarray(k_grid), np.asarray(pk0_grid))

    fit = fit_kaiser_fsigma8(
        k_eff_np,
        pk_mean,
        pk_lin_z,
        s8_z,
        pk_err=pk_sem,
        ells=(0, 2),
        k_min=0.015,
        k_max=k_max_fit,
        fit_fog=fit_fog,
        sigma_z_chi=sig_chi,
        f_cat=f_cat,
        sigma_cat_chi=sig_cat_chi,
    )

    # Estimate uncertainty on f*sigma8 from per-mock fits (jackknife/ensemble scatter / sqrt(N)).
    fs8_samples = []
    bs8_samples = []
    for i in range(n_mocks):
        fi = fit_kaiser_fsigma8(
            k_eff_np,
            pk_arr[i],
            pk_lin_z,
            s8_z,
            pk_err=pk_sem * np.sqrt(n_mocks),
            ells=(0, 2),
            k_min=0.015,
            k_max=k_max_fit,
            fit_fog=fit_fog,
            sigma_z_chi=sig_chi,
            f_cat=f_cat,
            sigma_cat_chi=sig_cat_chi,
        )
        fs8_samples.append(fi["f_sigma8"])
        bs8_samples.append(fi["b1_sigma8"])

    fs8_sem = float(np.std(fs8_samples, ddof=1) / np.sqrt(n_mocks))
    bs8_sem = float(np.std(bs8_samples, ddof=1) / np.sqrt(n_mocks))
    fs8_bias_pct = 100.0 * (fit["f_sigma8"] - fs8_true) / fs8_true
    bs8_bias_pct = 100.0 * (fit["b1_sigma8"] - bs8_true) / bs8_true
    fs8_zscore = (fit["f_sigma8"] - fs8_true) / max(fs8_sem, 1e-9)

    pk_theory = np.asarray(
        mocks.kaiser_pk_multipoles(
            jnp.asarray(k_eff_np),
            jnp.asarray(pk_lin_z),
            b1,
            f_true,
            ells=(0, 2, 4),
            sigma_z_chi=sig_chi,
            f_cat=f_cat,
            sigma_cat_chi=sig_cat_chi,
        )
    )

    print(
        f"[{label}] {model:9s} z={z:.2f} sig_z={sigma_z:.4f} f_cat={f_cat:.2f} | "
        f"fs8={fit['f_sigma8']:.4f}+-{fs8_sem:.4f} (true {fs8_true:.4f}, {fs8_bias_pct:+.2f}%, {fs8_zscore:+.2f}sig) | "
        f"bs8={fit['b1_sigma8']:.4f}+-{bs8_sem:.4f} (true {bs8_true:.4f}, {bs8_bias_pct:+.2f}%) | "
        f"N_gal={np.mean(n_gal_list):.0f} | {elapsed:.1f}s"
    )

    return {
        "label": label,
        "model": model,
        "z": z,
        "b1": b1,
        "box_size": box_size,
        "n_grid": n_grid,
        "n_mocks": n_mocks,
        "sigma_z": sigma_z,
        "sigma_chi": sig_chi,
        "f_cat": f_cat,
        "f_true": f_true,
        "fs8_true": fs8_true,
        "fs8_fit": fit["f_sigma8"],
        "fs8_sem": fs8_sem,
        "fs8_bias_pct": fs8_bias_pct,
        "fs8_zscore": fs8_zscore,
        "sigma_fog_fit": fit["sigma_fog"],
        "bs8_true": bs8_true,
        "bs8_fit": fit["b1_sigma8"],
        "bs8_sem": bs8_sem,
        "bs8_bias_pct": bs8_bias_pct,
        "chi2": fit["chi2"],
        "ndof": fit["ndof"],
        "mean_n_gal": float(np.mean(n_gal_list)),
        "wall_s": elapsed,
        "k_eff": k_eff_np.tolist(),
        "pk_mean": pk_mean.tolist(),
        "pk_sem": pk_sem.tolist(),
        "pk_theory": pk_theory.tolist(),
    }


def run_lightcone_benchmark() -> dict:
    n, box = 48, 800.0
    k_grid = jnp.geomspace(1e-4, 10.0, 256)
    pk0_grid = theory.linear_matter_power(COSMO, k_grid, jnp.asarray(0.0))
    latents = jax.random.normal(jax.random.key(500), (n, n, n))

    t0 = time.perf_counter()
    d0 = nbody.linear_field(latents, box, k_grid, pk0_grid)
    lc = mocks.lightcone_particles(COSMO, d0, box_size=box, z_min=0.15, z_max=0.35, model="2lpt", margin=48.0)
    jax.block_until_ready(lc.pos_rsd)
    t_lc = time.perf_counter() - t0

    nside = 32
    mask_map = jnp.ones(12 * nside**2)
    z_grid = jnp.linspace(0.1, 0.4, 60)
    nz_grid = 5e-4 * jnp.exp(-0.5 * ((z_grid - 0.25) / 0.08) ** 2)

    t1 = time.perf_counter()
    cat = mocks.extract_lightcone_catalog(
        lc,
        COSMO,
        key=jax.random.key(501),
        b1=1.4,
        mask_map=mask_map,
        ra_bounds=(120.0, 240.0),
        dec_bounds=(-10.0, 40.0),
        z_grid=z_grid,
        nz_grid=nz_grid,
        sigma_z=0.01,
        f_cat=0.02,
        theta_fc_deg=62.0 / 3600.0,
        p_fc=1.0,
        n_target_per_particle=0.4,
    )
    t_cat = time.perf_counter() - t1

    z_true = np.asarray(cat.z_true)
    z_rsd = np.asarray(cat.z_rsd)
    z_obs = np.asarray(cat.z_obs)
    nmad = float(1.4826 * np.median(np.abs(z_obs - z_rsd) / (1.0 + z_rsd)))
    out_frac = float(np.mean(np.abs(z_obs - z_rsd) / (1.0 + z_rsd) > 0.05))
    res = {
        "n_particles_in_cone": int(np.sum(np.asarray(lc.in_cone))),
        "n_galaxies": int(cat.pos_rsd.shape[0]),
        "lc_wall_s": t_lc,
        "cat_wall_s": t_cat,
        "measured_nmad": nmad,
        "outlier_frac_gt5pct": out_frac,
        "z_mean": float(np.mean(z_true)),
    }
    print(f"[lightcone] {res}")
    return res


def run_autodiff_timing() -> dict:
    n, box = 32, 600.0
    k_grid = jnp.geomspace(1e-4, 10.0, 256)
    pk0_grid = theory.linear_matter_power(COSMO, k_grid, jnp.asarray(0.0))
    latents = jax.random.normal(jax.random.key(600), (n, n, n))
    k_edges = np.linspace(0.015, 0.15, 10)

    out = {}
    for model in ("2lpt", "pm"):
        @jax.jit
        def val_and_grad(lat, om, b1):
            def loss(l, o, b):
                c = theory.Cosmology(omega_m=o, omega_b=0.049, h=0.677, n_s=0.966, sigma_8=0.81, A_s=None, m_nu=0.0)
                d0 = nbody.linear_field(l, box, k_grid, pk0_grid)
                pf = mocks.box_particles(c, d0, box_size=box, z=0.5, model=model, n_steps=5, mesh_factor=2)
                w = mocks.lagrangian_bias_weights(pf.delta_lag, b1=b, positive_mode="softplus")
                s = mocks.apply_rsd(pf.pos, pf.rsd_disp, los="z", box_size=box)
                return jnp.sum(power_spectrum_multipoles(s, weights=w, k_edges=k_edges, nmesh=n, boxsize=box, ells=(0, 2)).poles)

            return jax.value_and_grad(loss, argnums=(0, 1, 2))(lat, om, b1)

        t0 = time.perf_counter()
        v, g = val_and_grad(latents, 0.31, 1.5)
        jax.block_until_ready(v)
        t_compile = time.perf_counter() - t0

        t1 = time.perf_counter()
        for _ in range(3):
            v, g = val_and_grad(latents, 0.31, 1.5)
            jax.block_until_ready(v)
        t_run = (time.perf_counter() - t1) / 3.0
        out[model] = {"compile_s": t_compile, "run_s": t_run, "grad_om": float(g[1]), "grad_b1": float(g[2])}
        print(f"[autodiff {model}] compile={t_compile:.2f}s run={t_run:.3f}s grad_om={float(g[1]):.3e} grad_b1={float(g[2]):.3e}")
    return out


def main():
    out_dir = Path("validation/results")
    out_dir.mkdir(exist_ok=True)

    results = {"closures": []}
    # 1. Spec-z closure across PM, 2LPT, ZA, lognormal+ZA (linear Kaiser regime k <= 0.065 Mpc^-1)
    for model in ("pm", "2lpt", "za", "lognormal"):
        results["closures"].append(
            run_box_closure(
                label=f"specz_{model}",
                model=model,
                z=0.5,
                b1=1.6,
                box_size=1200.0,
                n_grid=64,
                n_mocks=12,
                nbar=5e-4,
                sigma_z=0.0,
                f_cat=0.0,
                k_max_fit=0.065,
                fit_fog=False,
                seed=100,
            )
        )

    # 2. High-z precise photo-z (sigma_NMAD = 0.01, f_cat = 0.02) — PM and 2LPT
    for model in ("pm", "2lpt"):
        results["closures"].append(
            run_box_closure(
                label=f"highz_photoz_0p01_{model}",
                model=model,
                z=0.8,
                b1=1.8,
                box_size=1500.0,
                n_grid=64,
                n_mocks=12,
                nbar=4e-4,
                sigma_z=0.01,
                f_cat=0.02,
                sigma_cat=0.15,
                k_max_fit=0.065,
                fit_fog=False,
                seed=200,
            )
        )

    # 3. Low-z LSx (SPHEREx x Legacy Surveys: z = 0.3, sigma_NMAD = 0.005, f_cat = 0.01) — PM and 2LPT
    for model in ("pm", "2lpt"):
        results["closures"].append(
            run_box_closure(
                label=f"lsx_lowz_0p005_{model}",
                model=model,
                z=0.3,
                b1=1.4,
                box_size=1000.0,
                n_grid=64,
                n_mocks=12,
                nbar=8e-4,
                sigma_z=0.005,
                f_cat=0.01,
                sigma_cat=0.15,
                k_max_fit=0.065,
                fit_fog=False,
                seed=300,
            )
        )

    # 4. Lightcone survey realism benchmark
    results["lightcone"] = run_lightcone_benchmark()

    # 5. Autodiff timing
    results["autodiff"] = run_autodiff_timing()

    out_path = out_dir / "fullshape_mocks_validation.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved validation results to {out_path}")

    # Plot summary figure (P_0, P_2 across spec-z, LSx low-z, and high-z sigma_NMAD=0.01).
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        style = Path("docs/assets/narcissus.mplstyle")
        if style.exists():
            plt.style.use(str(style))

        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=False)
        wanted = [
            ("specz_pm", r"Spec-$z$ ($z=0.5$, PM)"),
            ("lsx_lowz_0p005_pm", r"LSx low-$z$ ($z=0.3$, $\sigma_z=0.005$, $f_{\rm cat}=1\%$)"),
            ("highz_photoz_0p01_2lpt", r"High-$z$ photo-$z$ ($z=0.8$, $\sigma_z=0.01$, $f_{\rm cat}=2\%$)"),
        ]
        by_label = {c["label"]: c for c in results["closures"]}
        for ax, (lbl, title) in zip(axes, wanted):
            c = by_label[lbl]
            k = np.asarray(c["k_eff"])
            pm = np.asarray(c["pk_mean"])
            ps = np.asarray(c["pk_sem"])
            pt = np.asarray(c["pk_theory"])
            sel = k <= 0.14
            ax.errorbar(k[sel], k[sel] * pm[0, sel], yerr=k[sel] * ps[0, sel], fmt="o", ms=4, label=r"$P_0$ mock")
            ax.plot(k[sel], k[sel] * pt[0, sel], "-", lw=1.6, label=r"$P_0$ Kaiser+pz")
            ax.errorbar(k[sel], k[sel] * pm[1, sel], yerr=k[sel] * ps[1, sel], fmt="s", ms=4, label=r"$P_2$ mock")
            ax.plot(k[sel], k[sel] * pt[1, sel], "--", lw=1.6, label=r"$P_2$ Kaiser+pz")
            ax.axhline(0.0, color="0.5", lw=0.7)
            ax.set_xlabel(r"$k\;[\mathrm{Mpc}^{-1}]$")
            ax.set_ylabel(r"$k\,P_\ell(k)\;[\mathrm{Mpc}^2]$")
            ax.set_title(title, fontsize=10)
            ax.text(
                0.04,
                0.06,
                f"$f\\sigma_8={c['fs8_fit']:.3f}\\pm{c['fs8_sem']:.3f}$\n(true ${c['fs8_true']:.3f}$)",
                transform=ax.transAxes,
                fontsize=8.5,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"),
            )
        axes[0].legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        fig_path = out_dir / "fullshape_mocks_closure.png"
        fig.savefig(fig_path, dpi=160)
        plt.close(fig)
        print(f"Saved closure figure to {fig_path}")
    except Exception as exc:
        print(f"Skipping plot generation: {exc}")


if __name__ == "__main__":
    main()
