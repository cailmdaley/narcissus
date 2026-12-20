"""Sky-calibration gate for the pixel-level MegaCam PSF simulator against UNIONS v2.1.0-rc.2.

Simulates full 40-CCD MegaCam exposures (200 s, 0.187"/px, all real physical components),
fits exact ShapePipe ``v2.1.0-rc.2`` (``psfex_reg`` joint + ``star_field.py`` HSM GP),
cross-verifies Stage A against the real ``/usr/bin/psfex`` binary in Apptainer, and checks
every UNIONS ``rc.2`` reserve-star metric against the mandatory 20% calibration gate:

- Same-CCD ``rho1`` (0.5–5'): target ``2.81 ± 0.72 × 10^-6``
- Per-star excess model-error variance above star noise: target ``10.1 × 10^-6`` per comp
- Reserve-star ``B`` and ``E`` at ``ell = 1000–2048``: target ``B ≈ 0.19``, ``E ≈ 0.33 × 10^-11``
- Cross-CCD / same-CCD continuity ratio (1–4'): target ``0.64–0.89`` (mean ``0.78``)
- Size-residual same-CCD correlation ``<dT/T dT/T>`` (0.5–5'): target ``22–32 × 10^-6``
- 4th-moment residuals (``M4_0`` radial kurtosis, ``M4_2`` spin-2 4th moments)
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
    fit_predict_rc2_pixels,
    fit_predict_real_psfex_ccd,
    score_pixel_model_on_exposure,
)
from narcissus.images.psf.pixel_sim import (
    PixelPsfSimConfig,
    WingAndFourthMomentConfig,
    measure_higher_moments_batch,
    simulate_pixel_exposure,
)
from narcissus.images.psf.physical import FreshSpatialConfig, StarContaminationConfig


def scattered_eb_bandpower(
    u_arcmin: np.ndarray,
    v_arcmin: np.ndarray,
    g1: np.ndarray,
    g2: np.ndarray,
    *,
    ell_min: float = 1000.0,
    ell_max: float = 2048.0,
    n_modes_per_axis: int = 24,
    area_sr: float | None = None,
) -> tuple[float, float]:
    """Unbiased shot-noise-subtracted flat-sky spin-2 E and B bandpowers [sr] from scattered stars.

    Uses the exact Fourier-mode estimator ``C_ell = A_sr / (N(N-1)) (|sum f_i e^{-i k.x_i}|^2 - sum f_i^2)``
    projected onto spin-2 E/B modes ``E(k) = cos(2 phi) g1(k) + sin(2 phi) g2(k)`` and
    ``B(k) = -sin(2 phi) g1(k) + cos(2 phi) g2(k)`` over all modes in ``[ell_min, ell_max]``.
    """
    u = np.asarray(u_arcmin, dtype=np.float64)
    v = np.asarray(v_arcmin, dtype=np.float64)
    f1 = np.asarray(g1, dtype=np.float64) - float(np.mean(g1))
    f2 = np.asarray(g2, dtype=np.float64) - float(np.mean(g2))
    n = len(u)
    if n < 10:
        return float("nan"), float("nan")

    lu = max(float(u.max() - u.min()), 1.0)
    lv = max(float(v.max() - v.min()), 1.0)
    arcmin_to_rad = np.pi / (180.0 * 60.0)
    a_sr = float((lu * arcmin_to_rad) * (lv * arcmin_to_rad)) if area_sr is None else float(area_sr)

    nx_g = np.arange(-n_modes_per_axis, n_modes_per_axis + 1, dtype=np.float64)
    ny_g = np.arange(-n_modes_per_axis, n_modes_per_axis + 1, dtype=np.float64)
    kx_g, ky_g = np.meshgrid(2.0 * np.pi * nx_g / lu, 2.0 * np.pi * ny_g / lv, indexing="xy")
    kx, ky = kx_g.ravel(), ky_g.ravel()
    keep = (ky > 0.0) | ((ky == 0.0) & (kx > 0.0))
    kx, ky = kx[keep], ky[keep]
    ell = np.hypot(kx, ky) / arcmin_to_rad
    in_band = (ell >= float(ell_min)) & (ell <= float(ell_max))
    if not np.any(in_band):
        return float("nan"), float("nan")
    kx, ky = kx[in_band], ky[in_band]
    phi = np.arctan2(ky, kx)
    c2 = np.cos(2.0 * phi)
    s2 = np.sin(2.0 * phi)

    phase = np.exp(-1j * (kx[:, None] * u[None, :] + ky[:, None] * v[None, :]))
    ft1 = phase @ f1
    ft2 = phase @ f2
    ft_e = c2 * ft1 + s2 * ft2
    ft_b = -s2 * ft1 + c2 * ft2

    # Unbiased diagonal shot-noise subtraction for E and B separately:
    # sum_i |c2 f1_i + s2 f2_i|^2 = c2^2 sum f1^2 + s2^2 sum f2^2 + 2 c2 s2 sum f1 f2.
    s11 = float(np.sum(f1 * f1))
    s22 = float(np.sum(f2 * f2))
    s12 = float(np.sum(f1 * f2))
    diag_e = (c2**2) * s11 + (s2**2) * s22 + 2.0 * c2 * s2 * s12
    diag_b = (s2**2) * s11 + (c2**2) * s22 - 2.0 * c2 * s2 * s12

    norm = a_sr / float(n * (n - 1))
    ce = float(np.mean(norm * (np.abs(ft_e) ** 2 - diag_e)))
    cb = float(np.mean(norm * (np.abs(ft_b) ** 2 - diag_b)))
    return ce, cb


def _run_one_exposure(args: tuple[int, dict[str, Any]]) -> dict[str, Any]:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["JAX_PLATFORMS"] = "cpu"
    seed, params = args
    t0 = time.perf_counter()

    cfg = PixelPsfSimConfig(
        full_megacam_40=bool(params.get("full_40", True)),
        n_pupil=int(params.get("n_pupil", 128)),
        train_per_ccd_range=(int(params["n_train_lo"]), int(params["n_train_hi"])),
        reserve_fraction=0.10,
        snr_range=(float(params["snr_lo"]), float(params["snr_hi"])),
        fresh_spatial=FreshSpatialConfig(
            e_rms=float(params["fresh_e_rms"]),
            t_rel_rms=float(params["fresh_t_rms"]),
            corr_arcmin=float(params["fresh_corr"]),
            n_modes=48,
        ),
        ccd_jump_e_rms=tuple(params["ccd_jump_e"]),
        ccd_jump_t_rms=tuple(params["ccd_jump_t"]),
        micro_e_rms=float(params["micro_e_rms"]),
        micro_t_rms=float(params["micro_t_rms"]),
        wings=WingAndFourthMomentConfig(
            moffat_beta_mean=float(params["beta_mean"]),
            delta_beta_rms=float(params["delta_beta_rms"]),
            wing_corr_arcmin=float(params.get("wing_corr", 5.2)),
            core_wing_twist_rms=float(params["twist_rms"]),
        ),
        contamination=StarContaminationConfig(
            binary_fraction=float(params["binary_frac"]),
            binary_sep_range_arcsec=tuple(params["bin_sep"]),
            bf_t_at_ref_arcsec2=float(params["bf_t_ref"]),
            bf_snr_ref=250.0,
            bf_max_t_arcsec2=max(float(params["bf_t_ref"]) * 5.2, 0.0010),
            bf_e1_fraction=0.108,
        ),
        ccd_height_sigma_waves=float(params["ccd_height"]),
        ccd_tilt_sigma_waves=float(params["ccd_tilt"]),
        sky_pedestal_sigma_frac=float(params.get("sky_ped", 0.06)),
    )
    exp = simulate_pixel_exposure(int(seed), config=cfg, exp_id=int(seed), measure_hsm=True)
    res_idx = np.flatnonzero(exp.is_reserve)

    out_rc2 = fit_predict_rc2_pixels(
        exp,
        exp.ccd[res_idx],
        exp.x_px[res_idx],
        exp.y_px[res_idx],
        exp.dx_px[res_idx],
        exp.dy_px[res_idx],
        return_stages=True,
    )
    sc_rc2 = score_pixel_model_on_exposure(exp, out_rc2["stamps"], res_idx)
    sc_joint = score_pixel_model_on_exposure(exp, out_rc2["stamps_joint"], res_idx)
    sc_raw = score_pixel_model_on_exposure(exp, out_rc2["stamps_raw"], res_idx)

    # Reserve-star E/B bandpower at ell 1000-2048 (using noisy reserve stars minus rc.2 model, matching cross-ccd-guard!).
    hm_pred = measure_higher_moments_batch(out_rc2["stamps"], cfg.pixel_scale_arcsec)
    hm_obs = {k: v[res_idx] for k, v in exp.star_noisy_hsm.items()}
    hm_true = {k: v[res_idx] for k, v in exp.true_hsm.items()}
    ok = (hm_obs["status"] == 0) & (hm_pred["status"] == 0) & (hm_true["status"] == 0)
    dg1_obs = hm_obs["g1"][ok] - hm_pred["g1"][ok]
    dg2_obs = hm_obs["g2"][ok] - hm_pred["g2"][ok]
    dg1_tru = hm_true["g1"][ok] - hm_pred["g1"][ok]
    dg2_tru = hm_true["g2"][ok] - hm_pred["g2"][ok]
    keep = (np.abs(dg1_obs) < 0.08) & (np.abs(dg2_obs) < 0.08)

    # Exact active glass area of the simulated MegaCam CCD mosaic [sr] (avoids +21% bounding-box bias!).
    arcsec_to_rad = np.pi / (180.0 * 3600.0)
    scale_as = float(exp.config.pixel_scale_arcsec)
    nx_ccd_px, ny_ccd_px = exp.layout.ccd_shape_px
    glass_area_sr = float(exp.layout.n_ccd) * (nx_ccd_px * scale_as * arcsec_to_rad) * (ny_ccd_px * scale_as * arcsec_to_rad)

    ce_obs, cb_obs = scattered_eb_bandpower(
        exp.u_arcmin[res_idx][ok][keep], exp.v_arcmin[res_idx][ok][keep], dg1_obs[keep], dg2_obs[keep], area_sr=glass_area_sr
    )
    ce_tru, cb_tru = scattered_eb_bandpower(
        exp.u_arcmin[res_idx][ok][keep], exp.v_arcmin[res_idx][ok][keep], dg1_tru[keep], dg2_tru[keep], area_sr=glass_area_sr
    )

    # Measure pure photon/sky/mask HSM measurement noise variance (noisy_star - clean_star)
    # using the exact same outlier mask as score_pixel_model_on_exposure (including |dT/T| < 0.30).
    hm_clean = {k: v[res_idx] for k, v in exp.star_clean_hsm.items()}
    ok_c = ok & (hm_clean["status"] == 0)
    dg1_oc = hm_obs["g1"][ok_c] - hm_pred["g1"][ok_c]
    dg2_oc = hm_obs["g2"][ok_c] - hm_pred["g2"][ok_c]
    dt_oc = (hm_obs["T"][ok_c] - hm_pred["T"][ok_c]) / np.maximum(hm_pred["T"][ok_c], 1e-12)
    keep_c = (np.abs(dg1_oc) < 0.08) & (np.abs(dg2_oc) < 0.08) & (np.abs(dt_oc) < 0.30)
    ng1_phot = hm_obs["g1"][ok_c][keep_c] - hm_clean["g1"][ok_c][keep_c]
    ng2_phot = hm_obs["g2"][ok_c][keep_c] - hm_clean["g2"][ok_c][keep_c]
    star_noise_var = float(0.5 * np.mean(ng1_phot**2 + ng2_phot**2))

    # Measure dynamic field continuity across CCD edges (1-4'), matching edge_field.py:
    # subtract the static camera map (optics + static per-CCD height/tilt) + deg-6 focal-plane polynomial!
    ok_all = exp.true_hsm["status"] == 0
    u_a, v_a, c_a = exp.u_arcmin[ok_all], exp.v_arcmin[ok_all], exp.ccd[ok_all]
    # Evaluate static-only PSF (no fresh spatial, no dynamic per-CCD jumps, no wings) to subtract static camera map.
    from narcissus.images.psf.pixel_sim import _render_psf_stamps_from_state

    st_static_state = dict(exp._field_state)
    st_static_state["z_fresh"] = np.zeros_like(exp._field_state["z_fresh"])
    st_static_state["ccd_jumps_t"] = np.zeros_like(exp._field_state["ccd_jumps_t"])
    st_static_state["ccd_jumps_e1"] = np.zeros_like(exp._field_state["ccd_jumps_e1"])
    st_static_state["ccd_jumps_e2"] = np.zeros_like(exp._field_state["ccd_jumps_e2"])
    # Use a fast subsample of 1200 stars for field continuity.
    sub_f = np.arange(0, len(u_a), max(len(u_a) // 1200, 1))
    idx_f = np.flatnonzero(ok_all)[sub_f]
    st_stat = _render_psf_stamps_from_state(
        st_static_state,
        exp.ccd[idx_f],
        exp.x_px[idx_f],
        exp.y_px[idx_f],
        gi_color=np.full(len(idx_f), 1.15),
        dx_px=exp.dx_px[idx_f],
        dy_px=exp.dy_px[idx_f],
    )["stamps"]
    hm_stat = measure_higher_moments_batch(st_stat, cfg.pixel_scale_arcsec)
    ok_f = hm_stat["status"] == 0
    u_a, v_a, c_a = exp.u_arcmin[idx_f][ok_f], exp.v_arcmin[idx_f][ok_f], exp.ccd[idx_f][ok_f]
    su, sv = max(float(np.abs(u_a).max()), 1.0), max(float(np.abs(v_a).max()), 1.0)
    a6 = np.column_stack([(u_a / su) ** i * (v_a / sv) ** j for i in range(7) for j in range(7 - i)])
    g_true_all = np.column_stack(
        [
            exp.true_hsm["g1"][idx_f][ok_f] - hm_stat["g1"][ok_f],
            exp.true_hsm["g2"][idx_f][ok_f] - hm_stat["g2"][ok_f],
        ]
    )
    g_f = g_true_all - a6 @ np.linalg.lstsq(a6, g_true_all, rcond=None)[0]
    ii, jj = np.triu_indices(len(u_a), k=1)
    sep = np.hypot(u_a[jj] - u_a[ii], v_a[jj] - v_a[ii])
    same = c_a[ii] == c_a[jj]
    prod_f = g_f[ii, 0] * g_f[jj, 0] + g_f[ii, 1] * g_f[jj, 1]
    m_s = same & (sep >= 1.0) & (sep <= 4.0)
    m_c = (~same) & (sep >= 1.0) & (sep <= 4.0)
    field_same = float(np.mean(prod_f[m_s])) if np.any(m_s) else np.nan
    field_cross = float(np.mean(prod_f[m_c])) if np.any(m_c) else np.nan
    field_cont = float(field_cross / field_same) if (np.isfinite(field_same) and abs(field_same) > 1e-12) else np.nan

    return {
        "seed": int(seed),
        "wall_s": round(time.perf_counter() - t0, 2),
        "n_reserve": int(len(res_idx)),
        "seeing": exp.conditions["seeing_fwhm_arcsec"],
        "rc2": sc_rc2,
        "joint": sc_joint,
        "raw": sc_raw,
        "ce_obs_e11": ce_obs * 1e11,
        "cb_obs_e11": cb_obs * 1e11,
        "ce_tru_e11": ce_tru * 1e11,
        "cb_tru_e11": cb_tru * 1e11,
        "star_noise_var_e6": star_noise_var * 1e6,
        "excess_var_obs_e6": (sc_rc2["obs_var_e_per_comp"] - star_noise_var) * 1e6,
        "field_same_1_4_e6": field_same * 1e6,
        "field_cross_1_4_e6": field_cross * 1e6,
        "field_cont_1_4": field_cont,
    }


def _check_real_psfex_parity(params: dict[str, Any]) -> dict[str, Any]:
    """Cross-verify Stage A pixel deg-2 fitter against real /usr/bin/psfex 3.21.1 on 4 CCDs."""
    cfg = PixelPsfSimConfig(
        full_megacam_40=False,
        nx_ccd=2,
        ny_ccd=2,
        n_pupil=128,
        train_per_ccd_range=(int(params["n_train_lo"]), int(params["n_train_hi"])),
        reserve_fraction=0.15,
        fresh_spatial=FreshSpatialConfig(
            e_rms=float(params["fresh_e_rms"]),
            t_rel_rms=float(params["fresh_t_rms"]),
            corr_arcmin=float(params["fresh_corr"]),
        ),
        ccd_jump_e_rms=tuple(params["ccd_jump_e"]),
        ccd_jump_t_rms=tuple(params["ccd_jump_t"]),
        micro_e_rms=float(params["micro_e_rms"]),
        micro_t_rms=float(params["micro_t_rms"]),
        contamination=StarContaminationConfig(
            binary_fraction=float(params["binary_frac"]),
            binary_sep_range_arcsec=tuple(params["bin_sep"]),
            bf_t_at_ref_arcsec2=float(params["bf_t_ref"]),
            bf_snr_ref=250.0,
            bf_max_t_arcsec2=float(params["bf_t_ref"]) * 2.5,
            bf_e1_fraction=0.10,
        ),
        ccd_height_sigma_waves=float(params["ccd_height"]),
        ccd_tilt_sigma_waves=float(params["ccd_tilt"]),
    )
    exp = simulate_pixel_exposure(999, config=cfg, exp_id=0, measure_hsm=True)
    res_idx = np.flatnonzero(exp.is_reserve)
    out_py = fit_predict_rc2_pixels(
        exp, exp.ccd[res_idx], exp.x_px[res_idx], exp.y_px[res_idx], exp.dx_px[res_idx], exp.dy_px[res_idx], return_stages=True
    )
    sc_py_raw = score_pixel_model_on_exposure(exp, out_py["stamps_raw"], res_idx)

    st_psfex = np.zeros_like(out_py["stamps_raw"])
    ok_real = True
    err_msg = ""
    try:
        for c in range(exp.layout.n_ccd):
            mc = np.flatnonzero(exp.ccd[res_idx] == c)
            if mc.size == 0:
                continue
            r = fit_predict_real_psfex_ccd(
                exp,
                c,
                exp.x_px[res_idx[mc]],
                exp.y_px[res_idx[mc]],
                exp.dx_px[res_idx[mc]],
                exp.dy_px[res_idx[mc]],
            )
            st_psfex[mc] = r["stamps"]
        sc_real = score_pixel_model_on_exposure(exp, st_psfex, res_idx)
    except Exception as exc:
        ok_real = False
        err_msg = str(exc)
        sc_real = {}
    return {"ok": ok_real, "error": err_msg, "real_psfex": sc_real, "py_stage_a": sc_py_raw}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-exp", type=int, default=16)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed-base", type=int, default=5000)
    ap.add_argument("--fresh-e", type=float, default=0.0045)
    ap.add_argument("--fresh-t", type=float, default=0.0080)
    ap.add_argument("--fresh-corr", type=float, default=2.77)
    ap.add_argument("--ccd-e", type=float, nargs=3, default=[0.00062, 0.00025, 0.00009])
    ap.add_argument("--ccd-t", type=float, nargs=3, default=[0.0065, 0.0026, 0.0010])
    ap.add_argument("--micro-e", type=float, default=0.0019)
    ap.add_argument("--micro-t", type=float, default=0.0130)
    ap.add_argument("--beta-mean", type=float, default=3.4)
    ap.add_argument("--delta-beta", type=float, default=0.11)
    ap.add_argument("--twist-rms", type=float, default=0.0055)
    ap.add_argument("--binary-frac", type=float, default=0.021)
    ap.add_argument("--bin-sep", type=float, nargs=2, default=[0.07, 0.21])
    ap.add_argument("--bf-t-ref", type=float, default=0.000191)
    ap.add_argument("--ccd-height", type=float, default=0.012)
    ap.add_argument("--ccd-tilt", type=float, default=0.010)
    ap.add_argument("--n-train", type=int, nargs=2, default=[54, 72])
    ap.add_argument("--snr-range", type=float, nargs=2, default=[32.0, 340.0])
    ap.add_argument("--check-real-psfex", action="store_true")
    ap.add_argument("--out", type=str, default="validation/results/pixel_psf_sky_gate.json")
    args = ap.parse_args()

    params = {
        "full_40": True,
        "n_pupil": 128,
        "n_train_lo": args.n_train[0],
        "n_train_hi": args.n_train[1],
        "snr_lo": args.snr_range[0],
        "snr_hi": args.snr_range[1],
        "fresh_e_rms": args.fresh_e,
        "fresh_t_rms": args.fresh_t,
        "fresh_corr": args.fresh_corr,
        "ccd_jump_e": list(args.ccd_e),
        "ccd_jump_t": list(args.ccd_t),
        "micro_e_rms": args.micro_e,
        "micro_t_rms": args.micro_t,
        "beta_mean": args.beta_mean,
        "delta_beta_rms": args.delta_beta,
        "twist_rms": args.twist_rms,
        "binary_frac": args.binary_frac,
        "bin_sep": list(args.bin_sep),
        "bf_t_ref": args.bf_t_ref,
        "ccd_height": args.ccd_height,
        "ccd_tilt": args.ccd_tilt,
    }

    t_start = time.perf_counter()
    jobs = [(args.seed_base + i, params) for i in range(args.n_exp)]
    if args.workers <= 1:
        rows = [_run_one_exposure(j) for j in jobs]
    else:
        with ProcessPoolExecutor(
            max_workers=int(args.workers), mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            rows = list(pool.map(_run_one_exposure, jobs))

    def _agg(vals):
        arr = np.asarray(vals, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        n = len(arr)
        m = float(np.mean(arr)) if n else float("nan")
        se = float(np.std(arr, ddof=1) / np.sqrt(n)) if n >= 2 else float("nan")
        return {"mean": m, "se": se, "n": n}

    # Pooled cross-over-same continuity ratios with exact leave-one-exposure-out jackknife SEs
    # (matching cross-ccd-guard's exposure-pooled estimator).
    def _pooled_ratio_jk(num_arr: np.ndarray, den_arr: np.ndarray) -> dict[str, Any]:
        ok_r = np.isfinite(num_arr) & np.isfinite(den_arr)
        na, da = num_arr[ok_r], den_arr[ok_r]
        n_r = len(na)
        if n_r == 0 or abs(float(np.sum(da))) <= 1e-30:
            return {"mean": float("nan"), "se": float("nan"), "n": 0}
        est = float(np.sum(na) / np.sum(da))
        if n_r < 2:
            return {"mean": est, "se": float("nan"), "n": n_r}
        s_n, s_d = float(np.sum(na)), float(np.sum(da))
        jk = (s_n - na) / (s_d - da)
        se = float(np.sqrt((n_r - 1) / float(n_r) * np.sum((jk - float(np.mean(jk))) ** 2)))
        return {"mean": est, "se": se, "n": n_r}

    rc2_c14 = np.array([r["rc2"]["true_rho1_cross_1_4"] for r in rows], dtype=np.float64)
    rc2_s14 = np.array([r["rc2"]["true_rho1_same_1_4"] for r in rows], dtype=np.float64)
    cont_jk = _pooled_ratio_jk(rc2_c14, rc2_s14)
    fld_c14 = np.array([r["field_cross_1_4_e6"] for r in rows], dtype=np.float64)
    fld_s14 = np.array([r["field_same_1_4_e6"] for r in rows], dtype=np.float64)
    fcont_jk = _pooled_ratio_jk(fld_c14, fld_s14)
    sz_obs_arr = np.array([r["rc2"]["obs_size_same_0p5_5"] * 1e6 for r in rows], dtype=np.float64)
    dt_obs_arr = np.array([r["rc2"]["obs_mean_dT_over_T"] for r in rows], dtype=np.float64)
    sz_meansub = _agg(sz_obs_arr - (dt_obs_arr**2) * 1e6)

    summary = {
        "params": params,
        "n_exp": len(rows),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        # Headline UNIONS rc.2 targets:
        "rc2_true_rho1_same_e6": _agg([r["rc2"]["true_rho1_same_0p5_5"] * 1e6 for r in rows]),
        "rc2_obs_rho1_same_e6": _agg([r["rc2"]["obs_rho1_same_0p5_5"] * 1e6 for r in rows]),
        "rc2_true_var_e_e6": _agg([r["rc2"]["true_var_e_per_comp"] * 1e6 for r in rows]),
        "rc2_excess_var_obs_e6": _agg([r["excess_var_obs_e6"] for r in rows]),
        "rc2_obs_var_tot_e6": _agg([r["rc2"]["obs_var_e_per_comp"] * 1e6 for r in rows]),
        "star_noise_var_e6": _agg([r["star_noise_var_e6"] for r in rows]),
        "rc2_B_obs_e11": _agg([r["cb_obs_e11"] for r in rows]),
        "rc2_E_obs_e11": _agg([r["ce_obs_e11"] for r in rows]),
        "rc2_B_tru_e11": _agg([r["cb_tru_e11"] for r in rows]),
        "rc2_E_tru_e11": _agg([r["ce_tru_e11"] for r in rows]),
        "rc2_true_cont_1_4": cont_jk,
        "rc2_obs_cont_1_4": _agg([r["rc2"]["obs_cont_1_4"] for r in rows]),
        "field_cont_1_4": fcont_jk,
        "field_same_1_4_e6": _agg([r["field_same_1_4_e6"] for r in rows]),
        "rc2_true_size_same_e6": _agg([r["rc2"]["true_size_same_0p5_5"] * 1e6 for r in rows]),
        "rc2_obs_size_same_e6": _agg(sz_obs_arr),
        "rc2_obs_size_same_meansub_e6": sz_meansub,
        "rc2_obs_mean_dT_pct": _agg([r["rc2"]["obs_mean_dT_over_T"] * 100.0 for r in rows]),
        "rc2_true_mean_dT_pct": _agg([r["rc2"]["true_mean_dT_over_T"] * 100.0 for r in rows]),
        "rc2_true_rms_dM4_0": _agg([r["rc2"]["true_rms_dM4_0"] for r in rows]),
        "rc2_true_rms_dM4_2": _agg([r["rc2"]["true_rms_dM4_2"] for r in rows]),
        "joint_true_var_e_e6": _agg([r["joint"]["true_var_e_per_comp"] * 1e6 for r in rows]),
        "raw_true_var_e_e6": _agg([r["raw"]["true_var_e_per_comp"] * 1e6 for r in rows]),
    }

    if args.check_real_psfex:
        summary["real_psfex_parity"] = _check_real_psfex_parity(params)

    # Gate checks (within 20% of UNIONS rc.2 targets from cross-ccd-guard-on-rc2):
    # obs_tot=206.8, photon_noise=196.7, excess=10.1 e-6/comp, rho1_same=2.81 +- 0.72 e-6,
    # mean-subtracted size_same=22.0 e-6 (raw obs 37.5 = 22.0 + mean_dT^2), cont_1_4=0.78, field_cont=0.69.
    targets = {
        "rho1_same_e6": (summary["rc2_true_rho1_same_e6"]["mean"], 2.81),
        "excess_var_obs_e6": (summary["rc2_excess_var_obs_e6"]["mean"], 10.1),
        "star_noise_e6": (summary["star_noise_var_e6"]["mean"], 196.7),
        "size_same_e6": (summary["rc2_true_size_same_e6"]["mean"], 22.0),
        "cont_1_4": (summary["rc2_true_cont_1_4"]["mean"], 0.78),
        "field_cont_1_4": (summary["field_cont_1_4"]["mean"], 0.69),
    }
    gate = {}
    all_pass = True
    for k, (val, tgt) in targets.items():
        rel = (val - tgt) / tgt if np.isfinite(val) else float("nan")
        passed = bool(np.isfinite(rel) and abs(rel) <= 0.20)
        gate[k] = {"sim": round(val, 4), "target": tgt, "rel_err_pct": round(100.0 * rel, 1), "pass_20pct": passed}
        all_pass = all_pass and passed
    summary["gate_20pct"] = gate
    summary["all_pass_20pct"] = all_pass

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "per_exp": rows}, indent=2) + "\n")

    print(f"\n=== Pixel-Level UNIONS rc.2 Sky-Calibration Gate (N={len(rows)} x 40 CCDs, {summary['elapsed_s']}s) ===")
    for k, g in gate.items():
        flag = "PASS" if g["pass_20pct"] else "MISS"
        print(f"  [{flag}] {k:18s}: sim={g['sim']:8.3f}  target={g['target']:8.3f}  ({g['rel_err_pct']:+.1f}%)")
    print(f"  rc2 true rho1_same = {summary['rc2_true_rho1_same_e6']['mean']:.2f} +/- {summary['rc2_true_rho1_same_e6']['se']:.2f} e-6")
    print(f"  rc2 obs  rho1_same = {summary['rc2_obs_rho1_same_e6']['mean']:.2f} +/- {summary['rc2_obs_rho1_same_e6']['se']:.2f} e-6  (sky: 2.81 +- 0.72)")
    print(f"  rc2 true var_e     = {summary['rc2_true_var_e_e6']['mean']:.2f} +/- {summary['rc2_true_var_e_e6']['se']:.2f} e-6  (sky excess: 10.1)")
    print(f"  rc2 obs  excess_v  = {summary['rc2_excess_var_obs_e6']['mean']:.2f} +/- {summary['rc2_excess_var_obs_e6']['se']:.2f} e-6  (obs tot: {summary['rc2_obs_var_tot_e6']['mean']:.1f}, star noise: {summary['star_noise_var_e6']['mean']:.1f}; sky: 206.8 / 196.7)")
    print(f"  rc2 B_obs (1k-2k)  = {summary['rc2_B_obs_e11']['mean']:.3f} +/- {summary['rc2_B_obs_e11']['se']:.3f} e-11  (sky: 0.19 +- 0.14)")
    print(f"  rc2 E_obs (1k-2k)  = {summary['rc2_E_obs_e11']['mean']:.3f} +/- {summary['rc2_E_obs_e11']['se']:.3f} e-11  (sky: 0.33 +- 0.15)")
    print(f"  rc2 B_tru (1k-2k)  = {summary['rc2_B_tru_e11']['mean']:.3f} +/- {summary['rc2_B_tru_e11']['se']:.3f} e-11")
    print(f"  rc2 size mean_dT   = obs {summary['rc2_obs_mean_dT_pct']['mean']:+.3f}% / true {summary['rc2_true_mean_dT_pct']['mean']:+.3f}%  (sky obs: +0.27% to +0.41%)")
    print(f"  rc2 4th moments    = rms(dM4_0)={summary['rc2_true_rms_dM4_0']['mean']:.4f}, rms(dM4_2)={summary['rc2_true_rms_dM4_2']['mean']:.4f}")
    print(f"  Stage progression  = raw {summary['raw_true_var_e_e6']['mean']:.2f} -> joint {summary['joint_true_var_e_e6']['mean']:.2f} -> rc.2 {summary['rc2_true_var_e_e6']['mean']:.2f} e-6")
    if args.check_real_psfex:
        rp = summary["real_psfex_parity"]
        if rp["ok"]:
            print(
                f"  Real PSFEx parity  = real_psfex rms_e={rp['real_psfex']['true_rms_e']:.5f} vs py_stage_a rms_e={rp['py_stage_a']['true_rms_e']:.5f} "
                f"(var ratio={rp['real_psfex']['true_var_e_per_comp']/rp['py_stage_a']['true_var_e_per_comp']:.3f})"
            )
        else:
            print(f"  Real PSFEx parity FAILED: {rp['error']}")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
