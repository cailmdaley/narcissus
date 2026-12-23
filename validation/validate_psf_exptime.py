"""Exposure-time scaling of the physical PSF: 20 s, 60 s, and 200 s.

Measures how atmospheric PSF ellipticity and size variance, 2D angular power spectra, and
the crossing scale against the MegaCam star-noise floor move from 20 s exposures to real
UNIONS r-band 200 s exposures, using paired phase screens (1024 m periodic screens at 0.5 m
pixels) across 4 exposures and 8 MegaCam CCDs (4 x 2, 786 arcmin^2).

Writes `validation/results/psf_exptime_scaling.json`.

Run locally:
    OMP_NUM_THREADS=2 python validation/validate_psf_exptime.py

For a full UNIONS 40-CCD, 100-exposure, 200 s run with 4096 m screens at 0.35 m pixels on a
Slurm cluster:
    sbatch --cpus-per-task=32 --mem=128G --time=02:00:00 validation/slurm/run.sh \\
        python validation/validate_psf_exptime.py --full-cluster
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import time

import jax
import numpy as np

from narcissus.contracts import RenderMode
from narcissus.images.psf import (
    AtmosphereConfig,
    PhysicalPsfConfig,
    PhysicalPsfField,
    SiteConfig,
    megacam_layout,
    unweighted_moments,
)


def _eval_atmosphere_exposure(args: tuple) -> tuple[int, float, np.ndarray]:
    os.environ["OMP_NUM_THREADS"] = "1"
    e, exptime_s, atm_seed, wind_dir, uv_e, ccd_e, screen_scale, max_screen_size, n_photons = args
    atm = AtmosphereConfig(
        airmass=1.20,
        dimm_seeing_arcsec=0.75,
        mass_seeing_arcsec=0.45,
        wind_speed_mps=6.0,
        wind_dir_deg=float(wind_dir),
        outer_scale_m=50.0,
        exptime_s=float(exptime_s),
        screen_scale_m=float(screen_scale),
        max_screen_size_m=float(max_screen_size),
        kcrit=0.2,
        free_alt_km=(0.5, 2.0, 5.0),
        free_cn2_m13=(0.30, 0.40, 0.30),
        ground_alt_km=(0.05,),
        ground_weights=(1.0,),
    )
    cfg = PhysicalPsfConfig(
        ra0_deg=150.0,
        dec0_deg=30.0,
        site=SiteConfig(),
        atmosphere=atm,
        n_photons=int(n_photons),
        stamp_size=37,
        seed=int(atm_seed),
        include_atmosphere=True,
        include_optics=False,
        include_ccd=False,
        include_chip_flatness=False,
        include_jitter=False,
        include_chromatic=False,
        include_diffusion=False,
        include_dcr=False,
    )
    field = PhysicalPsfField(cfg)
    moms = np.zeros((len(ccd_e), 3), dtype=np.float64)
    for i in range(len(ccd_e)):
        st = field.eval_with_switches(
            float(uv_e[i, 0] * 60.0),
            float(uv_e[i, 1] * 60.0),
            exp_id=e,
            ccd_id=int(ccd_e[i]),
            band="cfis_megacam_r",
            render_mode=RenderMode.CENTRED,
            method="phot",
            seed_key=(int(atm_seed), e, i),
        )
        moms[i] = unweighted_moments(st.image, cfg.site.pixel_scale_arcsec)
    return e, float(exptime_s), moms


def angular_power_spectrum(
    exp_idx: np.ndarray, u: np.ndarray, v: np.ndarray, values: np.ndarray, *, area: float, k_edges: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mean wavenumber [1/arcmin] of each bin and power [arcmin^2] of each column of `values` there.

    Sums over scattered stars at the Fourier modes of the field's bounding box, without the stars'
    own noise, `A / (N (N - 1)) (|sum f exp(-i k.x)|^2 - sum f^2)`, averaged over exposures."""
    n = np.arange(-14, 15)
    kx, ky = (k.ravel() for k in np.meshgrid(2 * np.pi * n / np.ptp(u), 2 * np.pi * n / np.ptp(v)))
    kmag = np.hypot(kx, ky)
    keep = ((ky > 0) | ((ky == 0) & (kx > 0))) & (kmag >= k_edges[0]) & (kmag < k_edges[-1])
    kx, ky, kmag = kx[keep], ky[keep], kmag[keep]
    power = 0.0
    exposures = np.unique(exp_idx)
    for e in exposures:
        m = exp_idx == e
        f = values[m] - values[m].mean(axis=0)
        ft = np.exp(-1j * (np.outer(kx, u[m]) + np.outer(ky, v[m]))) @ f
        power = power + area / (m.sum() * (m.sum() - 1)) * (np.abs(ft) ** 2 - np.sum(f * f, axis=0))
    bins = np.digitize(kmag, k_edges) - 1
    members = [bins == b for b in range(len(k_edges) - 1)]
    return (
        np.array([kmag[b].mean() if b.any() else np.nan for b in members]),
        np.array([power[b].mean(axis=0) if b.any() else np.full(values.shape[1], np.nan) for b in members])
        / len(exposures),
    )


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-cluster", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    if args.full_cluster:
        n_exp, nx_ccd, ny_ccd, stars_per_ccd = 100, 9, 4, 65
        screen_scale, max_screen_size, n_photons = 0.35, 4096.0, 100_000
        n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))
    else:
        n_exp, nx_ccd, ny_ccd, stars_per_ccd = 4, 4, 2, 55
        screen_scale, max_screen_size, n_photons = 0.5, 1024.0, 100_000
        n_workers = 3

    exptimes = (20.0, 60.0, 200.0)
    layout, _ = megacam_layout(nx_ccd=nx_ccd, ny_ccd=ny_ccd)
    n_ccd = layout.n_ccd
    rng = np.random.default_rng(777)

    exp_list, ccd_list, x_list, y_list = [], [], [], []
    for e in range(n_exp):
        for c in range(n_ccd):
            exp_list.append(np.full(stars_per_ccd, e, dtype=np.int64))
            ccd_list.append(np.full(stars_per_ccd, c, dtype=np.int64))
            x_list.append(rng.uniform(0.0, layout.ccd_shape_px[0], size=stars_per_ccd))
            y_list.append(rng.uniform(0.0, layout.ccd_shape_px[1], size=stars_per_ccd))
    exp_idx = np.concatenate(exp_list)
    ccd = np.concatenate(ccd_list)
    uv = layout.pixel_to_uv(ccd, np.concatenate(x_list), np.concatenate(y_list))
    lu = float(uv[:, 0].max() - uv[:, 0].min())
    lv = float(uv[:, 1].max() - uv[:, 1].min())
    area = lu * lv
    k_edges = np.geomspace(2.0 * np.pi / max(lu, lv), 2.0 * np.pi / 2.5, 9)

    # MegaCam training-star noise floor (40 train stars/CCD, log-uniform S/N in [50, 300]).
    snr_ref = np.exp(rng.uniform(np.log(50.0), np.log(300.0), size=10_000))
    train_density = (n_ccd * 40.0) / area
    var_eff_e = 2.0 / float(np.mean(snr_ref**2))
    p_noise_e = var_eff_e / train_density
    p_noise_t = var_eff_e / train_density

    atm_seeds = np.asarray(
        jax.random.randint(jax.random.key(99), (n_exp,), 1, 2**31 - 1, dtype=jax.numpy.int32),
        dtype=np.int64,
    )
    wind_dirs = rng.uniform(0.0, 360.0, size=n_exp)

    jobs = []
    for exptime_s in exptimes:
        for e in range(n_exp):
            m = exp_idx == e
            jobs.append(
                (
                    e,
                    exptime_s,
                    int(atm_seeds[e]),
                    float(wind_dirs[e]),
                    uv[m],
                    ccd[m],
                    screen_scale,
                    max_screen_size,
                    n_photons,
                )
            )

    with ProcessPoolExecutor(
        max_workers=min(n_workers, len(jobs)), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(pool.map(_eval_atmosphere_exposure, jobs))

    by_exp: dict[float, dict[int, np.ndarray]] = {et: {} for et in exptimes}
    for e, et, moms in results:
        by_exp[et][e] = moms

    rows = []
    for et in exptimes:
        moms_all = np.concatenate([by_exp[et][e] for e in range(n_exp)], axis=0)
        t = moms_all[:, 0]
        e1 = moms_all[:, 1] / t
        e2 = moms_all[:, 2] / t
        # Remove per-exposure mean to isolate spatially varying atmospheric field.
        dt_rel = np.zeros_like(t)
        de1 = np.zeros_like(e1)
        de2 = np.zeros_like(e2)
        exp_mean_e = []
        for e in range(n_exp):
            m = exp_idx == e
            dt_rel[m] = (t[m] - t[m].mean()) / t[m].mean()
            de1[m] = e1[m] - e1[m].mean()
            de2[m] = e2[m] - e2[m].mean()
            exp_mean_e.append([float(e1[m].mean()), float(e2[m].mean())])
        exp_mean_e_arr = np.asarray(exp_mean_e)

        et_arr = np.column_stack([dt_rel, de1, de2])
        k_arr, p_arr = angular_power_spectrum(exp_idx, uv[:, 0], uv[:, 1], et_arr, area=area, k_edges=k_edges)
        p_t = p_arr[:, 0]
        p_e = p_arr[:, 1] + p_arr[:, 2]
        kc_e, tc_e = _crossing(k_arr, p_e, p_noise_e)
        kc_t, tc_t = _crossing(k_arr, p_t, p_noise_t)

        # Estimate true correlated atmospheric variance by integrating positive P(k) over the box
        # (free of photon-shooting white noise!).
        dk = np.diff(k_edges)
        var_corr_e = float(np.sum(np.maximum(np.nan_to_num(p_e), 0.0) * k_arr * dk / (2.0 * np.pi)))
        var_corr_t = float(np.sum(np.maximum(np.nan_to_num(p_t), 0.0) * k_arr * dk / (2.0 * np.pi)))

        row = {
            "exptime_s": float(et),
            "mean_T_arcsec2": float(t.mean()),
            "spatial_rms_e_total": float(np.sqrt(0.5 * (de1.var() + de2.var()))),
            "spatial_rms_e_correlated": float(np.sqrt(0.5 * var_corr_e)),
            "spatial_rms_dT_over_T_total": float(dt_rel.std()),
            "spatial_rms_dT_over_T_correlated": float(np.sqrt(var_corr_t)),
            "exp_mean_e_rms": float(np.sqrt(np.mean(exp_mean_e_arr**2))),
            "P_e_at_14arcmin": float(p_e[0]),
            "P_T_at_14arcmin": float(p_t[0]),
            "theta_arcmin": (np.pi / k_arr).tolist(),
            "k_inv_arcmin": k_arr.tolist(),
            "P_atmosphere_e": p_e.tolist(),
            "P_atmosphere_T": p_t.tolist(),
            "k_cross_e_inv_arcmin": kc_e,
            "theta_cross_e_arcmin": tc_e,
            "k_cross_T_inv_arcmin": kc_t,
            "theta_cross_T_arcmin": tc_t,
        }
        rows.append(row)
        print(
            f"exptime={et:5.0f}s | corr_e_rms={row['spatial_rms_e_correlated']:.5f} "
            f"| corr_dT/T_rms={row['spatial_rms_dT_over_T_correlated']:.5f} "
            f"| P_e(14')={row['P_e_at_14arcmin']:.2e} "
            f"| theta*_e={tc_e:.2f}' | theta*_T={tc_t:.2f}'"
        )

    out = {
        "config": {
            "n_exp": n_exp,
            "nx_ccd": nx_ccd,
            "ny_ccd": ny_ccd,
            "stars_per_ccd": stars_per_ccd,
            "area_arcmin2": area,
            "screen_scale_m": screen_scale,
            "max_screen_size_m": max_screen_size,
            "n_photons": n_photons,
            "P_noise_e": p_noise_e,
            "P_noise_T": p_noise_t,
            "elapsed_s": float(time.time() - t0),
        },
        "scaling": rows,
    }
    Path("validation/results").mkdir(exist_ok=True)
    Path("validation/results/psf_exptime_scaling.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Done in {time.time() - t0:.1f}s -> validation/results/psf_exptime_scaling.json")


if __name__ == "__main__":
    main()
