"""PSF closure benchmark: physical PSF oracle additivity, jitter calibration, and model scoring.

Simulates a MegaCam-like 8-CCD (4 x 2) sub-array across 6 exposures with shared focal-plane
optics, per-CCD height offsets and tilts, independent frozen-flow von Kármán atmospheres,
calibrated per-exposure anisotropic guiding jitter, charge diffusion, and S/N-scaled star
measurement noise (40 training stars and 30 held-out reserve stars per CCD per exposure,
matching UNIONS MegaCam star density and S/N).

Scores two PSF models on held-out stars with `narcissus.images.psf.closure`:
1. Per-CCD degree-2 polynomial interpolation (`fit_predict_poly_ccd`, PSFEx-like baseline).
2. `fp6` focal-plane static map + `gp8` cross-CCD atmospheric GP (`fit_predict_fp6_gp8`).

Writes:
- `validation/results/psf_closure_validation.json`
- `docs/figures/psf_closure_power.png`

Run from the repository root:

    OMP_NUM_THREADS=2 python validation/validate_psf_closure.py
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import jax
import matplotlib
import matplotlib.ticker as mticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from narcissus.images import psf
from narcissus.images.psf import (
    DEFAULT_JITTER_SIGMA_ANISO_ARCSEC,
    DEFAULT_JITTER_SIGMA_ISO_ARCSEC,
    AtmosphereConfig,
    OpticsConfig,
    SiteConfig,
    angular_power_spectrum,
    ccd_pathologies_from_latents,
    draw_psf_latents,
    fit_predict_fp6_gp8,
    fit_predict_poly_ccd,
    jitter_from_latents,
    megacam_layout,
    simulate_star_moments,
    slice_trace,
)

N_EXP = 6
NX_CCD, NY_CCD = 4, 2
TRAIN_PER_CCD = 40
TEST_PER_CCD = 25
STARS_PER_CCD = TRAIN_PER_CCD + TEST_PER_CCD
N_PHOTONS = 100_000
STAMP_SIZE = 37
EXPTIME_S = 20.0
SCREEN_SCALE_M = 0.35
MAX_SCREEN_SIZE_M = 512.0
OUTER_SCALE_M = 50.0
KCRIT = 0.2


def _simulate_one_exposure(args: tuple) -> dict:
    """Worker simulating one exposure (sets OMP_NUM_THREADS=1 for safe multiprocessing)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    (
        e,
        ccd_e,
        u_e,
        v_e,
        snr_e,
        optics,
        atm_e,
        z_jit_e,
        z_noise_e,
        atm_seed_e,
        centers_arcmin,
    ) = args
    n_e = len(ccd_e)
    tr = simulate_star_moments(
        np.zeros(n_e, dtype=np.int64),
        ccd_e,
        u_e,
        v_e,
        snr_e,
        optics=optics,
        atmosphere=atm_e,
        latents={
            "jitter": z_jit_e[None, :],
            "noise": z_noise_e,
            "atmosphere_seeds": np.array([atm_seed_e], dtype=np.int64),
        },
        site=SiteConfig(),
        n_photons=N_PHOTONS,
        stamp_size=STAMP_SIZE,
        ccd_centers_arcmin=centers_arcmin,
    )
    tr["exp_idx"] = np.full(n_e, e, dtype=np.int64)
    return tr


def _merge_exposure_traces(traces: list[dict], centers_arcmin: np.ndarray) -> dict:
    per_star_keys = (
        "exp_idx",
        "ccd",
        "u_arcmin",
        "v_arcmin",
        "snr",
        "optics",
        "ccd_terms",
        "atmosphere",
        "jitter",
        "diffusion",
        "total",
        "component_sum",
        "additivity_residual",
        "noise_sigma",
        "noise",
        "measured",
    )
    merged: dict = {k: np.concatenate([t[k] for t in traces], axis=0) for k in per_star_keys}
    merged["wind_vec_uv"] = np.concatenate([t["wind_vec_uv"] for t in traces], axis=0)
    merged["jitter_kernels"] = [t["jitter_kernels"][0] for t in traces]
    merged["ccd_centers_arcmin"] = centers_arcmin
    return merged


def _plot_from_summary(summary: dict) -> None:
    """Render `docs/figures/psf_closure_power.png` from a saved validation summary."""
    plt.style.use("docs/assets/narcissus.mplstyle")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharex=True)

    atm_ps = summary["atmosphere_full_power"]
    score_poly = summary["models"]["poly_ccd"]
    score_fp6 = summary["models"]["fp6_gp8"]

    theta = np.asarray(atm_ps["theta_arcmin"], dtype=np.float64)
    p_atm_full_e = np.asarray(atm_ps["P_atmosphere_e"], dtype=np.float64)
    p_atm_full_t = np.asarray(atm_ps["P_atmosphere_T"], dtype=np.float64)
    p_poly_e = np.asarray(score_poly["power_spectrum"]["P_error_e"], dtype=np.float64)
    p_fp6_e = np.asarray(score_fp6["power_spectrum"]["P_error_e"], dtype=np.float64)
    p_poly_t = np.asarray(score_poly["power_spectrum"]["P_error_T"], dtype=np.float64)
    p_fp6_t = np.asarray(score_fp6["power_spectrum"]["P_error_T"], dtype=np.float64)
    p_noise_e = float(atm_ps["P_noise_e"])
    p_noise_t = float(atm_ps["P_noise_T"])
    tc_e = float(atm_ps["theta_cross_e_arcmin"])
    tc_t = float(atm_ps["theta_cross_T_arcmin"])

    exptime_path = Path("validation/results/psf_exptime_scaling.json")
    row_200 = None
    if exptime_path.exists():
        ex_data = json.loads(exptime_path.read_text())
        for r in ex_data.get("scaling", []):
            if abs(float(r["exptime_s"]) - 200.0) < 1.0:
                row_200 = r
                break

    panels = [
        (
            axes[0],
            p_atm_full_e,
            None if row_200 is None else np.asarray(row_200["P_atmosphere_e"], dtype=np.float64),
            p_poly_e,
            p_fp6_e,
            p_noise_e,
            tc_e,
            r"Ellipticity power $P_e(\theta)$ [arcmin$^2$]",
            "Ellipticity error power",
            (6e-7, 2.2e-3),
        ),
        (
            axes[1],
            p_atm_full_t,
            None if row_200 is None else np.asarray(row_200["P_atmosphere_T"], dtype=np.float64),
            p_poly_t,
            p_fp6_t,
            p_noise_t,
            tc_t,
            r"Size power $P_{\delta T/T}(\theta)$ [arcmin$^2$]",
            "Fractional size error power",
            (2e-6, 6e-3),
        ),
    ]

    for ax, p_atm, p_atm200, p_pol, p_fp, p_n, tc, ylabel, title, ylim in panels:
        m_atm = np.isfinite(p_atm) & (p_atm > 0)
        m_pol = np.isfinite(p_pol) & (p_pol > 0)
        m_fp = np.isfinite(p_fp) & (p_fp > 0)
        ax.plot(theta[m_atm], p_atm[m_atm], "o-", color="#3f4a9a", label="Atmosphere (20 s)")
        if p_atm200 is not None:
            th200 = np.asarray(row_200["theta_arcmin"], dtype=np.float64)
            m200 = np.isfinite(p_atm200) & (p_atm200 > 0)
            ax.plot(
                th200[m200], p_atm200[m200], "o--", color="#3f4a9a", alpha=0.55, ms=4, label="Atmosphere (200 s)"
            )
        ax.plot(theta[m_pol], p_pol[m_pol], "s-", color="#d2691e", label="Per-CCD poly (20 s)")
        ax.plot(theta[m_fp], p_fp[m_fp], "^-", color="#008c99", label=r"$\mathrm{fp6}+\mathrm{gp8}$ (20 s)")
        ax.axhline(p_n, color="#5b6470", ls="--", lw=1.2, label="Star-noise floor")
        if np.isfinite(tc):
            ax.axvline(tc, color="#9a3466", ls=":", lw=1.2, label=rf"20 s crossing $\theta_* = {tc:.1f}'$")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(*ylim)
        ax.set_xlim(1.3, 16.0)
        ax.invert_xaxis()
        ax.xaxis.set_major_locator(mticker.FixedLocator([2, 3, 5, 10, 15]))
        ax.xaxis.set_major_formatter(mticker.FixedFormatter(["2", "3", "5", "10", "15"]))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xlabel(r"Angular scale $\theta = \pi / k$ [arcmin]")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=18)
        ax.legend(fontsize=8, loc="upper right")
        top = ax.secondary_xaxis(
            "top",
            functions=(
                lambda th: 180.0 * 60.0 / np.maximum(th, 1e-9),
                lambda el: 180.0 * 60.0 / np.maximum(el, 1e-9),
            ),
        )
        top.xaxis.set_major_locator(mticker.FixedLocator([1000, 2000, 5000]))
        top.xaxis.set_major_formatter(mticker.FixedFormatter(["1000", "2000", "5000"]))
        top.xaxis.set_minor_formatter(mticker.NullFormatter())
        top.set_xlabel(r"Multipole $\ell = 180^\circ / \theta$", fontsize=9)

    fig.tight_layout()
    Path("docs/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("docs/figures/psf_closure_power.png")
    print("Saved docs/figures/psf_closure_power.png and validation/results/psf_closure_validation.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true", help="Re-plot from saved JSON.")
    args = parser.parse_args()
    if args.plot_only:
        summary = json.loads(Path("validation/results/psf_closure_validation.json").read_text())
        _plot_from_summary(summary)
        return
    t0 = time.time()
    layout, centers_as = megacam_layout(nx_ccd=NX_CCD, ny_ccd=NY_CCD)
    n_ccd = layout.n_ccd
    stars_per_exp = n_ccd * STARS_PER_CCD
    n_stars = N_EXP * stars_per_exp

    rng = np.random.default_rng(2026)
    exp_list, ccd_list, x_list, y_list, test_list = [], [], [], [], []
    for e in range(N_EXP):
        for c in range(n_ccd):
            exp_list.append(np.full(STARS_PER_CCD, e, dtype=np.int64))
            ccd_list.append(np.full(STARS_PER_CCD, c, dtype=np.int64))
            x_list.append(rng.uniform(0.0, layout.ccd_shape_px[0], size=STARS_PER_CCD))
            y_list.append(rng.uniform(0.0, layout.ccd_shape_px[1], size=STARS_PER_CCD))
            is_te = np.zeros(STARS_PER_CCD, dtype=bool)
            is_te[TRAIN_PER_CCD:] = True
            test_list.append(is_te)

    exp_idx = np.concatenate(exp_list)
    ccd = np.concatenate(ccd_list)
    x_px = np.concatenate(x_list)
    y_px = np.concatenate(y_list)
    is_test = np.concatenate(test_list)
    uv = layout.pixel_to_uv(ccd, x_px, y_px)
    # Log-uniform star S/N in [50, 300] (median ~122, matching UNIONS PSF stars).
    snr = np.exp(rng.uniform(np.log(50.0), np.log(300.0), size=n_stars))

    latents = draw_psf_latents(jax.random.key(42), N_EXP, n_stars, n_ccd=n_ccd)
    heights, tilts = ccd_pathologies_from_latents(
        latents["ccd"], centers_as, sigma_height_waves=0.10, sigma_tilt_waves=0.08
    )
    optics = OpticsConfig(
        night_state=(0.05, 0.06, -0.04),
        ccd_height=heights,
        ccd_tilt=tilts,
        ccd_centers_arcsec=centers_as,
    )

    wind_dirs = rng.uniform(0.0, 360.0, size=N_EXP)
    atms = [
        AtmosphereConfig(
            airmass=1.20,
            dimm_seeing_arcsec=0.75,
            mass_seeing_arcsec=0.45,
            wind_dir_deg=float(wind_dirs[e]),
            exptime_s=EXPTIME_S,
            outer_scale_m=OUTER_SCALE_M,
            screen_scale_m=SCREEN_SCALE_M,
            max_screen_size_m=MAX_SCREEN_SIZE_M,
            kcrit=KCRIT,
            free_alt_km=(0.5, 2.0, 5.0),
            free_cn2_m13=(0.30, 0.40, 0.30),
            ground_alt_km=(0.05,),
            ground_weights=(1.0,),
        )
        for e in range(N_EXP)
    ]

    jobs = []
    for e in range(N_EXP):
        m = exp_idx == e
        jobs.append(
            (
                e,
                ccd[m],
                uv[m, 0],
                uv[m, 1],
                snr[m],
                optics,
                atms[e],
                latents["jitter"][e],
                latents["noise"][m],
                int(latents["atmosphere_seeds"][e]),
                layout.ccd_centers_arcmin,
            )
        )

    n_workers = min(3, N_EXP)
    with ProcessPoolExecutor(
        max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        exp_traces = list(pool.map(_simulate_one_exposure, jobs))
    trace = _merge_exposure_traces(exp_traces, layout.ccd_centers_arcmin)
    t_sim = time.time() - t0
    print(f"Simulated {N_EXP} exp x {stars_per_exp} stars ({n_stars} total) in {t_sim:.1f}s")

    # Component additivity check over all simulated stars.
    tot = trace["total"]
    res = trace["additivity_residual"]
    t_tot = tot[:, 0]
    additivity = {
        "mean_T_arcsec2": float(t_tot.mean()),
        "dT_over_T_mean": float(np.mean(res[:, 0] / t_tot)),
        "dT_over_T_rms": float(np.sqrt(np.mean((res[:, 0] / t_tot) ** 2))),
        "dM1_over_T_mean": float(np.mean(res[:, 1] / t_tot)),
        "dM1_over_T_rms": float(np.sqrt(np.mean((res[:, 1] / t_tot) ** 2))),
        "dM2_over_T_mean": float(np.mean(res[:, 2] / t_tot)),
        "dM2_over_T_rms": float(np.sqrt(np.mean((res[:, 2] / t_tot) ** 2))),
        "component_rms_moments": {
            k: np.sqrt(np.mean(trace[k] ** 2, axis=0)).tolist()
            for k in ("optics", "ccd_terms", "atmosphere", "jitter", "diffusion", "total", "additivity_residual")
        },
    }

    # Jitter calibration summary on 10,000 latent draws at the simulated baseline T0.
    t0_base = float(
        np.mean(trace["atmosphere"][:, 0] + trace["optics"][:, 0] + trace["ccd_terms"][:, 0] + trace["diffusion"][:, 0])
    )
    z_cal = np.random.default_rng(0).normal(size=(10_000, 2))
    jm_cal = np.array(
        [
            jitter_from_latents(
                z,
                sigma_aniso_arcsec=DEFAULT_JITTER_SIGMA_ANISO_ARCSEC,
                sigma_iso_arcsec=DEFAULT_JITTER_SIGMA_ISO_ARCSEC,
            ).moments
            for z in z_cal
        ]
    )
    e1_j = jm_cal[:, 1] / (t0_base + jm_cal[:, 0])
    e2_j = jm_cal[:, 2] / (t0_base + jm_cal[:, 0])
    jit_rms_e = float(np.sqrt(np.mean(e1_j**2 + e2_j**2) / 2.0))
    jitter_cal = {
        "sigma_aniso_arcsec": DEFAULT_JITTER_SIGMA_ANISO_ARCSEC,
        "sigma_iso_arcsec": DEFAULT_JITTER_SIGMA_ISO_ARCSEC,
        "baseline_T0_arcsec2": t0_base,
        "mean_T_jitter_arcsec2": float(jm_cal[:, 0].mean()),
        "jitter_e_rms_per_comp": jit_rms_e,
        "baseline_megacam_e_rms": 0.0151,
        "target_unions_e_rms": 0.0264,
        "combined_e_rms": float(np.sqrt(0.0151**2 + jit_rms_e**2)),
    }

    # Split train / held-out reserve and fit models.
    train = slice_trace(trace, ~is_test)
    test = slice_trace(trace, is_test)

    lu = float(uv[:, 0].max() - uv[:, 0].min())
    lv = float(uv[:, 1].max() - uv[:, 1].min())
    area = lu * lv
    train_density = (n_ccd * TRAIN_PER_CCD) / area

    t_fit0 = time.time()
    pred_poly = fit_predict_poly_ccd(train, test, degree=2)
    t_poly = time.time() - t_fit0

    t_fit1 = time.time()
    pred_fp6_gp8 = fit_predict_fp6_gp8(
        train,
        test,
        ccd_centers_arcmin=layout.ccd_centers_arcmin,
        nx_sub=2,
        ny_sub=4,
        static_shrinkage=2.0,
        min_length_arcmin=1.5,
        maxiter=40,
        n_hyper=200,
        seed=0,
    )
    t_fp6 = time.time() - t_fit1
    print(f"Fit times: poly_ccd={t_poly:.2f}s, fp6+gp8={t_fp6:.2f}s")

    k_edges = np.geomspace(2.0 * np.pi / max(lu, lv), 2.0 * np.pi / 2.5, 9)
    score_poly = psf.closure(
        test,
        pred_poly,
        k_edges_inv_arcmin=k_edges,
        n_power_modes=14,
        train_star_density_per_arcmin2=train_density,
    )
    score_fp6 = psf.closure(
        test,
        pred_fp6_gp8,
        k_edges_inv_arcmin=k_edges,
        n_power_modes=14,
        train_star_density_per_arcmin2=train_density,
    )

    # Full-catalog atmosphere spectrum (all 480 stars/exp) for a clean reference curve in the figure.
    atm_all = trace["atmosphere"]
    t_all = trace["total"][:, 0]
    atm_et_all = np.column_stack(
        [(atm_all[:, 0] - atm_all[:, 0].mean()) / t_all, atm_all[:, 1] / t_all, atm_all[:, 2] / t_all]
    )
    ps_atm_full = angular_power_spectrum(
        trace["exp_idx"],
        trace["u_arcmin"],
        trace["v_arcmin"],
        atm_et_all,
        area_arcmin2=area,
        k_edges_inv_arcmin=k_edges,
        n_modes_per_axis=14,
    )
    p_atm_full = np.asarray(ps_atm_full["power_arcmin2"], dtype=np.float64)
    p_atm_full_e = p_atm_full[:, 1] + p_atm_full[:, 2]
    p_atm_full_t = p_atm_full[:, 0]

    # Crossing scales from full-catalog atmosphere spectrum vs training-star noise floor.
    k_mean = np.asarray(ps_atm_full["k_inv_arcmin"], dtype=np.float64)
    p_noise_e = float(score_fp6["power_spectrum"]["P_noise_e"])
    p_noise_t = float(score_fp6["power_spectrum"]["P_noise_T"])

    def _crossing(k_arr: np.ndarray, p_arr: np.ndarray, floor: float) -> tuple[float, float]:
        ok = np.isfinite(k_arr) & np.isfinite(p_arr) & (p_arr > 0.0)
        if int(ok.sum()) < 2 or not np.isfinite(floor) or floor <= 0.0:
            return float("nan"), float("nan")
        lk, lp = np.log(k_arr[ok]), np.log(p_arr[ok])
        tgt = np.log(floor)
        for j in range(len(lk) - 1):
            if (lp[j] - tgt) * (lp[j + 1] - tgt) <= 0.0 and lp[j] != lp[j + 1]:
                frac = (tgt - lp[j]) / (lp[j + 1] - lp[j])
                kc = float(np.exp(lk[j] + frac * (lk[j + 1] - lk[j])))
                return kc, float(np.pi / kc)
        return float("nan"), float("nan")

    kc_e, tc_e = _crossing(k_mean, p_atm_full_e, p_noise_e)
    kc_t, tc_t = _crossing(k_mean, p_atm_full_t, p_noise_t)

    summary = {
        "config": {
            "n_exposures": N_EXP,
            "nx_ccd": NX_CCD,
            "ny_ccd": NY_CCD,
            "n_ccd": n_ccd,
            "train_per_ccd": TRAIN_PER_CCD,
            "test_per_ccd": TEST_PER_CCD,
            "n_stars_total": n_stars,
            "area_arcmin2": area,
            "train_star_density_per_arcmin2": train_density,
            "snr_range": [50.0, 300.0],
            "median_snr": float(np.median(snr)),
            "exptime_s": EXPTIME_S,
            "outer_scale_m": OUTER_SCALE_M,
            "kcrit": KCRIT,
            "screen_scale_m": SCREEN_SCALE_M,
            "max_screen_size_m": MAX_SCREEN_SIZE_M,
            "n_photons": N_PHOTONS,
            "stamp_size": STAMP_SIZE,
            "sim_elapsed_s": t_sim,
            "poly_fit_s": t_poly,
            "fp6_gp8_fit_s": t_fp6,
        },
        "additivity": additivity,
        "jitter_calibration": jitter_cal,
        "atmosphere_full_power": {
            "k_inv_arcmin": ps_atm_full["k_inv_arcmin"],
            "theta_arcmin": ps_atm_full["theta_arcmin"],
            "ell": ps_atm_full["ell"],
            "P_atmosphere_e": p_atm_full_e.tolist(),
            "P_atmosphere_T": p_atm_full_t.tolist(),
            "P_noise_e": p_noise_e,
            "P_noise_T": p_noise_t,
            "k_cross_e_inv_arcmin": kc_e,
            "theta_cross_e_arcmin": tc_e,
            "k_cross_T_inv_arcmin": kc_t,
            "theta_cross_T_arcmin": tc_t,
        },
        "models": {
            "poly_ccd": score_poly,
            "fp6_gp8": score_fp6,
        },
    }

    Path("validation/results").mkdir(exist_ok=True)
    Path("validation/results/psf_closure_validation.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Print concise summary table.
    print("\n=== Frame-by-frame error RMS in (dT/T, e_rms) ===")
    for name, sc in (("poly_ccd", score_poly), ("fp6+gp8", score_fp6)):
        f = sc["frames"]
        print(
            f"{name:10s} | total: dT/T={f['total']['rms'][0]:.5f}, e={f['total']['rms_e']:.5f} "
            f"| jitter_e={f['jitter']['rms_e']:.5f} "
            f"| optics_e(unb)={f['optics']['rms_e_unbiased']:.5f} "
            f"| atm_e={f['atmosphere']['rms_e']:.5f} "
            f"| white_e={f['white']['rms_e']:.5f} "
            f"| edge_jump_e={f['atmosphere']['chip_edge']['edge_jump_rms_e']:.5f}"
        )
    print(f"\nAdditivity residual: dT/T rms={additivity['dT_over_T_rms']:.5f}, dM1/T rms={additivity['dM1_over_T_rms']:.5f}, dM2/T rms={additivity['dM2_over_T_rms']:.5f}")
    print(f"Crossing scales: e -> theta*={tc_e:.2f}' (k*={kc_e:.3f}/'), T -> theta*={tc_t:.2f}' (k*={kc_t:.3f}/')")

    _plot_from_summary(summary)


if __name__ == "__main__":
    main()
