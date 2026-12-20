"""Closed-loop pixel-twin candidate truth benchmark: rc.2 vs jax-pixel-psf vs Piff vs WaveDiff.

Evaluates every campaign PSF candidate paired on the exact same 20%-sky-calibrated 40-CCD
MegaCam pixel-level exposures, scoring BOTH:

1. **Held-out reserve stars** (matching real UNIONS reserve-star benchmarks), AND
2. **True galaxy positions and colours** (random positions across all 40 CCDs, bluer galaxy
   SED distribution ``g - i ~ N(0.55, 0.45)``, zero brighter-fatter, zero Gaia binaries —
   directly exposing bright-star BF bias, star-to-galaxy chromatic size bias, 4th-moment
   ``M4_0 / M4_2`` fidelity, and per-galaxy posterior ``Sigma_PSF`` calibration!).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from narcissus.images.psf.pixel_models import (
    fit_predict_jax_rung1,
    fit_predict_jax_rung2,
    fit_predict_piff_oracle,
    fit_predict_rc2_pixels,
    fit_predict_wavediff_oracle,
    score_pixel_model_on_exposure,
)
from narcissus.images.psf.pixel_sim import (
    PixelPsfSimConfig,
    simulate_pixel_exposure,
)


def _run_one_exposure(args: tuple[int, int, bool]) -> dict[str, Any]:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["JAX_PLATFORMS"] = "cpu"
    seed, n_gal_eval, include_piff = args
    t0 = time.perf_counter()

    cfg = PixelPsfSimConfig()  # Uses locked 20%-sky-calibrated UNIONS rc.2 defaults.
    exp = simulate_pixel_exposure(int(seed), config=cfg, exp_id=int(seed), measure_hsm=True)
    res_idx = np.flatnonzero(exp.is_reserve)
    n_res = len(res_idx)

    # Sample held-out galaxy positions, sub-pixel phases, and bluer galaxy colours (g-i ~ N(0.55, 0.45)).
    rng = np.random.default_rng(int(seed) + 99991)
    nx_px, ny_px = exp.layout.ccd_shape_px
    margin = float(cfg.stamp_size // 2 + 4)
    gal_ccd = rng.integers(0, exp.layout.n_ccd, size=int(n_gal_eval), dtype=np.int64)
    gal_x = rng.uniform(margin, float(nx_px) - margin, size=int(n_gal_eval))
    gal_y = rng.uniform(margin, float(ny_px) - margin, size=int(n_gal_eval))
    gal_dx = rng.uniform(-0.5, 0.5, size=int(n_gal_eval))
    gal_dy = rng.uniform(-0.5, 0.5, size=int(n_gal_eval))
    gal_gi = np.clip(rng.normal(0.55, 0.45, size=int(n_gal_eval)), -0.2, 2.0)

    # Evaluate exact ground-truth galaxy PSF stamps (with galaxy colour, zero BF, zero binary!).
    gal_true = exp.eval_true_psf_at(
        gal_ccd, gal_x, gal_y, gi_color=gal_gi, dx_px=gal_dx, dy_px=gal_dy, flux_bf=None
    )

    # Concatenate [reserve_stars, galaxies] so every PSF model fits ONCE per exposure!
    tgt_ccd = np.concatenate([exp.ccd[res_idx], gal_ccd])
    tgt_x = np.concatenate([exp.x_px[res_idx], gal_x])
    tgt_y = np.concatenate([exp.y_px[res_idx], gal_y])
    tgt_dx = np.concatenate([exp.dx_px[res_idx], gal_dx])
    tgt_dy = np.concatenate([exp.dy_px[res_idx], gal_dy])
    # Target flux for BF: reserve stars have their own flux (for observable reserve scoring),
    # while faint galaxies have flux_bf = 0.0 (and galaxy-like true PSF at reserve pos has flux_bf = 0.0!).
    tgt_flux_zero = np.zeros(len(tgt_ccd), dtype=np.float64)
    tgt_gi_gal = np.concatenate([np.full(n_res, 1.15, dtype=np.float64), gal_gi])

    arms_out: dict[str, dict[str, Any]] = {}
    timings: dict[str, float] = {}

    def _score_arm(name: str, st_all: np.ndarray, post_var: np.ndarray | None = None, dt_s: float = 0.0) -> None:
        st_res = st_all[:n_res]
        st_gal = st_all[n_res:]
        pv_res = None if post_var is None else post_var[:n_res]
        pv_gal = None if post_var is None else post_var[n_res:]
        sc_res = score_pixel_model_on_exposure(exp, st_res, res_idx, post_var_override=pv_res)
        sc_gal = score_pixel_model_on_exposure(
            exp,
            st_gal,
            true_stamps_override=gal_true["stamps"],
            u_arcmin_override=gal_true["u_arcmin"],
            v_arcmin_override=gal_true["v_arcmin"],
            ccd_override=gal_ccd,
            post_var_override=pv_gal,
        )
        arms_out[name] = {"reserve": sc_res, "galaxy": sc_gal}
        timings[name] = round(dt_s, 3)

    # 1. UNIONS rc.2 baseline (raw Stage A, joint Stage B, full rc.2 Stage C).
    out_rc2 = fit_predict_rc2_pixels(exp, tgt_ccd, tgt_x, tgt_y, tgt_dx, tgt_dy, return_stages=True)
    _score_arm("psfex_raw", out_rc2["stamps_raw"], dt_s=out_rc2["elapsed_s"])
    _score_arm("psfex_joint", out_rc2["stamps_joint"], dt_s=out_rc2["elapsed_s"])
    _score_arm("rc2", out_rc2["stamps"], dt_s=out_rc2["elapsed_s"])

    # Realized post-convolution HSM spatial prior scales (accounting for ~0.77x optical/jitter/pixel dilution).
    hsm_dil = 0.7713
    gp_amp_sh = hsm_dil * float(cfg.fresh_spatial.e_rms)
    gp_amp_sz = hsm_dil * float(cfg.fresh_spatial.t_rel_rms)
    ccd_sh = tuple(hsm_dil * float(c) for c in cfg.ccd_jump_e_rms)
    ccd_sz = tuple(hsm_dil * float(c) for c in cfg.ccd_jump_t_rms)

    # 1b. Prior-matched rc.2 control (exact same HSM star_field.py with the matched Matérn-3/2 prior
    #     used by jax_rung1, cleanly separating prior-matching from pixel-level Fisher + IRLS + PCA/BF!).
    matched_rc2_scales = {
        "shape": {
            "ccd": ccd_sh,
            "atmosphere": (gp_amp_sh, float(cfg.fresh_spatial.corr_arcmin)),
            "star": (float(cfg.micro_e_rms), 1.45),
        },
        "size": {
            "ccd": ccd_sz,
            "atmosphere": (gp_amp_sz, float(cfg.fresh_spatial.corr_arcmin)),
            "star": (float(cfg.micro_t_rms), 2.90),
        },
    }
    out_rc2_m = fit_predict_rc2_pixels(
        exp, tgt_ccd, tgt_x, tgt_y, tgt_dx, tgt_dy, gp_scales=matched_rc2_scales, gp_kernel_kind="matern32"
    )
    _score_arm("rc2_matched_prior", out_rc2_m["stamps"], dt_s=out_rc2_m["elapsed_s"])

    # 2. jax-pixel-psf Rung 1 (matched realized HSM prior + 3 PCA wing modes + BF mode + IRLS).
    out_r1 = fit_predict_jax_rung1(
        exp,
        tgt_ccd,
        tgt_x,
        tgt_y,
        tgt_dx,
        tgt_dy,
        target_flux_for_bf=tgt_flux_zero,
        n_pca_modes=3,
        include_bf_mode=True,
        gp_length_arcmin=float(cfg.fresh_spatial.corr_arcmin),
        gp_amp_shape=gp_amp_sh,
        gp_amp_size=gp_amp_sz,
        ccd_rms_shape=ccd_sh,
        ccd_rms_size=ccd_sz,
        star_floor_shape=float(cfg.micro_e_rms),
        star_floor_size=float(cfg.micro_t_rms),
    )
    _score_arm("jax_rung1", out_r1["stamps"], post_var=out_r1["post_var_tgt"], dt_s=out_r1["elapsed_s"])

    # 3. jax-pixel-psf Rung 1 ablation (no BF regression, no PCA wing modes: pure pixel 2nd-moment gain).
    out_r1_2m = fit_predict_jax_rung1(
        exp,
        tgt_ccd,
        tgt_x,
        tgt_y,
        tgt_dx,
        tgt_dy,
        target_flux_for_bf=tgt_flux_zero,
        n_pca_modes=0,
        include_bf_mode=False,
        gp_length_arcmin=float(cfg.fresh_spatial.corr_arcmin),
        gp_amp_shape=gp_amp_sh,
        gp_amp_size=gp_amp_sz,
        ccd_rms_shape=ccd_sh,
        ccd_rms_size=ccd_sz,
        star_floor_shape=float(cfg.micro_e_rms),
        star_floor_size=float(cfg.micro_t_rms),
    )
    _score_arm("jax_rung1_2m_only", out_r1_2m["stamps"], post_var=out_r1_2m["post_var_tgt"], dt_s=out_r1_2m["elapsed_s"])

    # 4. jax-pixel-psf Rung 2 (standalone Moffat + kurtosis + 4 PCA + BF + chromatic colour wedge, NO PSFEx!).
    out_r2 = fit_predict_jax_rung2(
        exp,
        tgt_ccd,
        tgt_x,
        tgt_y,
        tgt_dx,
        tgt_dy,
        target_gi_color=tgt_gi_gal,
        target_flux_for_bf=tgt_flux_zero,
        n_pca_modes=4,
        include_chromatic=True,
        include_bf_mode=True,
    )
    _score_arm("jax_rung2", out_r2["stamps"], post_var=out_r2["post_var_tgt"], dt_s=out_r2["elapsed_s"])

    # 5. WaveDiff-style optical pupil-plane Zernike wavefront + atmospheric Moffat (parametric & hybrid).
    out_wd_p = fit_predict_wavediff_oracle(
        exp, tgt_ccd, tgt_x, tgt_y, tgt_dx, tgt_dy, n_pupil=64, include_nonparam_residual=False
    )
    _score_arm("wavediff_param", out_wd_p["stamps"], dt_s=out_wd_p["elapsed_s"])

    out_wd_h = fit_predict_wavediff_oracle(
        exp, tgt_ccd, tgt_x, tgt_y, tgt_dx, tgt_dy, n_pupil=64, include_nonparam_residual=True
    )
    _score_arm("wavediff_hybrid", out_wd_h["stamps"], dt_s=out_wd_h["elapsed_s"])

    # 6. Real Piff oracle (PixelGrid + BasisPolynomial per CCD).
    if include_piff:
        out_piff = fit_predict_piff_oracle(
            exp, tgt_ccd, tgt_x, tgt_y, tgt_dx, tgt_dy, model_size=21, poly_order=2, max_iter=6
        )
        _score_arm("piff_oracle", out_piff["stamps"], dt_s=out_piff["elapsed_s"])

    return {
        "seed": int(seed),
        "seeing": float(exp.conditions["seeing_fwhm_arcsec"]),
        "n_reserve": int(n_res),
        "n_gal": int(n_gal_eval),
        "wall_s": round(time.perf_counter() - t0, 2),
        "timings": timings,
        "arms": arms_out,
        "rung1_bf_slopes": [float(x) for x in out_r1["bf_slopes"][:3]],
        "rung2_size_gls_beta": [float(x) for x in out_r2["size_gls_beta"]],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-exp", type=int, default=16)
    ap.add_argument("--n-gal", type=int, default=320)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed-base", type=int, default=8000)
    ap.add_argument("--skip-piff", action="store_true")
    ap.add_argument("--out", type=str, default="validation/results/pixel_psf_loop_benchmark.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    jobs = [(args.seed_base + i, args.n_gal, not args.skip_piff) for i in range(args.n_exp)]
    with ProcessPoolExecutor(
        max_workers=int(args.workers), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        rows = list(pool.map(_run_one_exposure, jobs))

    arm_names = list(rows[0]["arms"].keys())
    metrics_keys = [
        "true_var_e_per_comp",
        "true_rms_e",
        "true_rho1_same_0p5_5",
        "true_mean_dT_over_T",
        "true_rms_dT_over_T",
        "true_size_same_0p5_5",
        "true_rms_dM4_0",
        "true_rms_dM4_2",
        "pixel_rel_l2",
        "posterior_chi2_e",
        "posterior_chi2_T",
    ]

    def _agg(vals):
        arr = np.asarray(vals, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        n = len(arr)
        m = float(np.mean(arr)) if n else float("nan")
        se = float(np.std(arr, ddof=1) / np.sqrt(n)) if n >= 2 else float("nan")
        return {"mean": m, "se": se, "n": n}

    summary: dict[str, Any] = {
        "n_exp": len(rows),
        "n_gal_per_exp": int(args.n_gal),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "arms": {},
        "paired_vs_rc2": {},
    }
    for arm in arm_names:
        summary["arms"][arm] = {
            "timing_s": _agg([r["timings"][arm] for r in rows]),
            "reserve": {},
            "galaxy": {},
        }
        summary["paired_vs_rc2"][arm] = {"reserve": {}, "galaxy": {}}
        for split in ("reserve", "galaxy"):
            for mk in metrics_keys:
                vals = [r["arms"][arm][split].get(mk, np.nan) for r in rows]
                if any(np.isfinite(vals)):
                    summary["arms"][arm][split][mk] = _agg(vals)
                    rc2_vals = [r["arms"]["rc2"][split].get(mk, np.nan) for r in rows]
                    if any(np.isfinite(rc2_vals)):
                        diffs = [a - b for a, b in zip(vals, rc2_vals)]
                        summary["paired_vs_rc2"][arm][split][mk] = _agg(diffs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "per_exp": rows}, indent=2) + "\n")

    print(f"\n=== Closed-Loop Pixel-Twin Candidate Truth Benchmark (N={len(rows)} x 40 CCDs, {summary['elapsed_s']}s) ===")
    for split in ("reserve", "galaxy"):
        print(f"\n--- Target split: {split.upper()} (paired jackknife vs rc.2) ---")
        print(
            f"{'Arm':18s} | {'var_e[e-6]':14s} | {'d_var[e-6]':13s} | {'rho1[e-6]':12s} | {'mean_dT%':10s} | "
            f"{'rms_dT%':8s} | {'rms_dM4_0':9s} | {'rms_dM4_2':9s} | {'pixL2%':7s} | {'chi2_e/T':11s} | {'t[s]':5s}"
        )
        for arm in arm_names:
            d = summary["arms"][arm][split]
            p = summary["paired_vs_rc2"][arm][split]
            ve = d["true_var_e_per_comp"]["mean"] * 1e6
            ve_se = d["true_var_e_per_comp"]["se"] * 1e6
            dv = p["true_var_e_per_comp"]["mean"] * 1e6
            dv_se = p["true_var_e_per_comp"]["se"] * 1e6
            r1 = d["true_rho1_same_0p5_5"]["mean"] * 1e6
            r1_se = d["true_rho1_same_0p5_5"]["se"] * 1e6
            mt = d["true_mean_dT_over_T"]["mean"] * 100.0
            rt = d["true_rms_dT_over_T"]["mean"] * 100.0
            m40 = d["true_rms_dM4_0"]["mean"]
            m42 = d["true_rms_dM4_2"]["mean"]
            pl2 = d["pixel_rel_l2"]["mean"] * 100.0
            c2e = d.get("posterior_chi2_e", {}).get("mean", np.nan)
            c2t = d.get("posterior_chi2_T", {}).get("mean", np.nan)
            c2s = f"{c2e:4.2f}/{c2t:4.2f}" if np.isfinite(c2e) else "    -      "
            ts = summary["arms"][arm]["timing_s"]["mean"]
            print(
                f"{arm:18s} | {ve:5.2f} +/- {ve_se:4.2f} | {dv:+5.2f} +/- {dv_se:4.2f} | {r1:5.2f} +/- {r1_se:3.2f} | "
                f"{mt:+8.3f}% | {rt:7.3f}% | {m40:9.5f} | {m42:9.5f} | {pl2:6.2f}% | {c2s:11s} | {ts:5.2f}"
            )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
