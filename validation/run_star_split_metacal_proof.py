"""Closed-loop multi-epoch metacalibration truth proof for star-split-bmodes (<e_A e_B> / R_A R_B).

Implements the exact ``star-split-bmodes`` (commit ``39101ef7``) specification on the
20%-sky-calibrated 40-CCD MegaCam pixel twin (including ``fourth-moment-and-bin4-leakage``'s
real UNIONS brighter-fatter and 4th-moment calibration):

1. Deterministic recursive 2D KD-tree pairing per CCD-exposure partitioning 100% of
   training stars into strictly disjoint 50/50 halves ``S_A`` and ``S_B``.
2. Exact ``v2.1.0-rc.2`` PSF fits ``PSF_A``, ``PSF_B`` (``train_only=True``), and ``PSF_full``
   (plus ``jax-pixel-psf`` Rung 1 star-split comparison) across full 40-CCD exposures.
3. Full 4-epoch GalSim metacalibration on noisy sheared galaxies (placed across 4 central
   CCDs per survey to accumulate >12,000 distinct same-CCD galaxy pairs across 16 surveys)
   with paired ``(+g, -g, 0)`` shear realizations (``g = 0.03``) and 90-degree
   shape-noise-cancelled pairs.
4. High-precision verification with **global-catalogue pooled response** ``R_g + R_S`` and
   leave-one-survey-out jackknife error bars:
   - Zero multiplicative shear bias ``m`` for ``<e_A(i) e_B(j)> / (R_A R_B)`` under BOTH
     Option (a) independent selections ``sel_A`` (``R_A = R_{g,A} + R_{S,A}``) x ``sel_B``
     and Option (b) intersection ``sel_A & sel_B`` with joint ``R_{A cap B}`` (plus
     a no-``R_S`` control confirming why ``R_S`` is essential),
   - Exact **2-point same-CCD** PSF-fit-noise cancellation in ``<dgam_A(i) dgam_B(j)>``
     vs ``<dgam_full(i) dgam_full(j)>`` and ``<dgam_A(i) dgam_A(j)>`` (where incoherent
     deconvolved galaxy pixel noise vanishes identically for ``i != j``!),
   - Exact **2-point coherent** AND **noiseless-galaxy** nonlinear metacal fit-noise transfer
     ``(gam_A - gam_B)/2`` relative to the linear 2nd-moment PSF-fit-noise template
     ``mean_e[(g_PSF,A - g_PSF,B)/2]``, split by galaxy size ratio ``T_gal / T_PSF`` and S/N.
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
    fit_predict_rc2_pixels,
    measure_multiepoch_metacal,
    stratified_star_split,
)
from narcissus.images.psf.pixel_sim import (
    PixelPsfSimConfig,
    measure_higher_moments_batch,
    simulate_galaxy_stamps,
    simulate_pixel_exposure,
)


def _same_ccd_pair_cov(
    f_a: np.ndarray,
    f_b: np.ndarray,
    ccd_id: np.ndarray,
    pair_group: np.ndarray,
) -> tuple[float, int]:
    """Distinct-position same-CCD spin-2 pair correlation <f_a(i) . f_b(j)> / 2 (per comp) excluding SNC twins."""
    num = 0.0
    den = 0
    for c in np.unique(ccd_id):
        mc = np.flatnonzero(ccd_id == c)
        if mc.size < 2:
            continue
        fa = f_a[mc]
        fb = f_b[mc]
        pg = pair_group[mc]
        # Total sum over all pairs in CCD minus pairs sharing the same SNC twin group!
        tot = float(np.dot(fa.sum(axis=0), fb.sum(axis=0)))
        n_tot = mc.size * mc.size
        # Subtract within-group pairs (self + 90-deg twin).
        uniq_g, inv_g = np.unique(pg, return_inverse=True)
        for gi in range(len(uniq_g)):
            mg = inv_g == gi
            cnt = int(np.sum(mg))
            tot -= float(np.dot(fa[mg].sum(axis=0), fb[mg].sum(axis=0)))
            n_tot -= cnt * cnt
        num += tot
        den += n_tot
    if den <= 0:
        return float("nan"), 0
    # Divide by 2 for per-component covariance (matching rho1 / 2 and var per comp).
    return float(0.5 * num / float(den)), int(den // 2)


def _run_one_survey(args: tuple[int, int, int, float, bool]) -> dict[str, Any]:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["JAX_PLATFORMS"] = "cpu"
    survey_idx, n_exp, n_gal, g_amp, run_rung1 = args
    t0 = time.perf_counter()

    cfg = PixelPsfSimConfig()
    base_seed = 9000 + int(survey_idx) * 20
    exposures = [
        simulate_pixel_exposure(base_seed + e, config=cfg, exp_id=base_seed + e, measure_hsm=True)
        for e in range(int(n_exp))
    ]

    # Place galaxies on 4 central MegaCam CCDs (12, 13, 21, 22) so each survey has ~750 distinct
    # same-CCD galaxy pairs while PSF models still fit all 40 CCDs!
    ccd_pool = (12, 13, 21, 22)
    gal_seed = 50000 + int(survey_idx)
    gal_p = simulate_galaxy_stamps(
        exposures, n_galaxies=int(n_gal), shear=(float(g_amp), 0.0), seed=gal_seed, shape_noise_cancel=True, ccd_pool=ccd_pool
    )
    gal_m = simulate_galaxy_stamps(
        exposures, n_galaxies=int(n_gal), shear=(-float(g_amp), 0.0), seed=gal_seed, shape_noise_cancel=True, ccd_pool=ccd_pool
    )
    gal_0 = simulate_galaxy_stamps(
        exposures, n_galaxies=int(n_gal), shear=(0.0, 0.0), seed=gal_seed, shape_noise_cancel=True, ccd_pool=ccd_pool
    )

    st_n = cfg.stamp_size
    scale = float(cfg.pixel_scale_arcsec)

    def _fit_halves(fitter, **fkw):
        p_full = np.empty((int(n_gal), int(n_exp), st_n, st_n), dtype=np.float64)
        p_a = np.empty((int(n_gal), int(n_exp), st_n, st_n), dtype=np.float64)
        p_b = np.empty((int(n_gal), int(n_exp), st_n, st_n), dtype=np.float64)
        max_imbal = 0
        for e, exp in enumerate(exposures):
            mask_a, mask_b = stratified_star_split(exp)
            assert not np.any(mask_a & mask_b)
            for c in range(exp.layout.n_ccd):
                na = int(np.sum(mask_a & (exp.ccd == c)))
                nb = int(np.sum(mask_b & (exp.ccd == c)))
                max_imbal = max(max_imbal, abs(na - nb))
            c_e, x_e, y_e = gal_0["ccd"][:, e], gal_0["x_px"][:, e], gal_0["y_px"][:, e]
            dx_e, dy_e = gal_0["dx_px"][:, e], gal_0["dy_px"][:, e]
            p_a[:, e] = fitter(exp, c_e, x_e, y_e, dx_e, dy_e, train_mask=mask_a, **fkw)["stamps"]
            p_b[:, e] = fitter(exp, c_e, x_e, y_e, dx_e, dy_e, train_mask=mask_b, **fkw)["stamps"]
            p_full[:, e] = fitter(exp, c_e, x_e, y_e, dx_e, dy_e, train_mask=(mask_a | mask_b), **fkw)["stamps"]
        return p_full, p_a, p_b, max_imbal

    def _pack_mc(mc: dict[str, Any]) -> dict[str, Any]:
        return {
            "e": mc["e"].tolist(),
            "R11": mc["R11"].tolist(),
            "R22": mc["R22"].tolist(),
            "ok": mc["ok"].tolist(),
            "step": float(mc["step"]),
            "snr": {k: v.tolist() for k, v in mc["snr"].items()},
            "t_ratio": {k: v.tolist() for k, v in mc["t_ratio"].items()},
        }

    def _eval_arm(psf_full, psf_a, psf_b, max_imbal: int) -> dict[str, Any]:
        fix_seed = 12345 + int(survey_idx)

        def _run_three(psf_st):
            return (
                measure_multiepoch_metacal(gal_p["stamps_noisy"], psf_st, gal_p["sky_var"], pixel_scale=scale, fixnoise_seed=fix_seed),
                measure_multiepoch_metacal(gal_m["stamps_noisy"], psf_st, gal_m["sky_var"], pixel_scale=scale, fixnoise_seed=fix_seed),
                measure_multiepoch_metacal(gal_0["stamps_noisy"], psf_st, gal_0["sky_var"], pixel_scale=scale, fixnoise_seed=fix_seed),
            )

        mc_tr_p, mc_tr_m, mc_tr_0 = _run_three(gal_0["true_psf_stamps"])
        mc_fl_p, mc_fl_m, mc_fl_0 = _run_three(psf_full)
        mc_a_p, mc_a_m, mc_a_0 = _run_three(psf_a)
        mc_b_p, mc_b_m, mc_b_0 = _run_three(psf_b)

        # Also run noiseless g=0 metacal on A, B, true to isolate PURE coherent metacal PSF transfer
        # (free of deconvolved galaxy pixel noise)!
        sv_tiny = np.full_like(gal_0["sky_var"], 1e-8)
        mc_tr_nl = measure_multiepoch_metacal(gal_0["stamps_clean"], gal_0["true_psf_stamps"], sv_tiny, pixel_scale=scale, fixnoise_seed=fix_seed)
        mc_fl_nl = measure_multiepoch_metacal(gal_0["stamps_clean"], psf_full, sv_tiny, pixel_scale=scale, fixnoise_seed=fix_seed)
        mc_a_nl = measure_multiepoch_metacal(gal_0["stamps_clean"], psf_a, sv_tiny, pixel_scale=scale, fixnoise_seed=fix_seed)
        mc_b_nl = measure_multiepoch_metacal(gal_0["stamps_clean"], psf_b, sv_tiny, pixel_scale=scale, fixnoise_seed=fix_seed)

        # Compute exact multi-epoch averaged 2nd-moment PSF-fit-noise template!
        hm_pa = measure_higher_moments_batch(psf_a.reshape(-1, st_n, st_n), scale)
        hm_pb = measure_higher_moments_batch(psf_b.reshape(-1, st_n, st_n), scale)
        hm_pf = measure_higher_moments_batch(psf_full.reshape(-1, st_n, st_n), scale)
        hm_pt = measure_higher_moments_batch(gal_0["true_psf_stamps"].reshape(-1, st_n, st_n), scale)
        w_e = 1.0 / np.maximum(gal_0["sky_var"], 1e-12)
        w_e /= np.sum(w_e, axis=1, keepdims=True)

        def _ep_avg_g(hm):
            gg = np.stack([hm["g1"].reshape(int(n_gal), int(n_exp)), hm["g2"].reshape(int(n_gal), int(n_exp))], axis=-1)
            return np.sum(w_e[:, :, None] * gg, axis=1)

        ga_psf, gb_psf, gf_psf, gt_psf = _ep_avg_g(hm_pa), _ep_avg_g(hm_pb), _ep_avg_g(hm_pf), _ep_avg_g(hm_pt)
        dpsf_diff_half = 0.5 * (ga_psf - gb_psf)
        dpsf_full = gf_psf - gt_psf
        dpsf_a = ga_psf - gt_psf
        dpsf_b = gb_psf - gt_psf

        # Compute exact 2-point same-CCD correlations on BOTH noisy and noiseless g=0 galaxies!
        ok0 = mc_tr_0["ok"] & mc_fl_0["ok"] & mc_a_0["ok"] & mc_b_0["ok"]
        ccd0 = gal_0["ccd"][ok0, 0]
        pg0 = (np.arange(int(n_gal)) // 2)[ok0]

        def _cal_gam(mc, mask):
            r1 = float(np.mean(mc["R11"][mask]))
            r2 = float(np.mean(mc["R22"][mask]))
            return mc["e"][mask] / np.array([[r1, r2]])

        g_tr0, g_fl0, g_a0, g_b0 = _cal_gam(mc_tr_0, ok0), _cal_gam(mc_fl_0, ok0), _cal_gam(mc_a_0, ok0), _cal_gam(mc_b_0, ok0)
        df_0, da_0, db_0 = g_fl0 - g_tr0, g_a0 - g_tr0, g_b0 - g_tr0
        dhalf_0 = 0.5 * (g_a0 - g_b0)

        c2_full, n_pr = _same_ccd_pair_cov(df_0, df_0, ccd0, pg0)
        c2_aa, _ = _same_ccd_pair_cov(da_0, da_0, ccd0, pg0)
        c2_bb, _ = _same_ccd_pair_cov(db_0, db_0, ccd0, pg0)
        c2_ab, _ = _same_ccd_pair_cov(da_0, db_0, ccd0, pg0)
        c2_dhalf, _ = _same_ccd_pair_cov(dhalf_0, dhalf_0, ccd0, pg0)
        c2_psf_full, _ = _same_ccd_pair_cov(dpsf_full[ok0], dpsf_full[ok0], ccd0, pg0)
        c2_psf_aa, _ = _same_ccd_pair_cov(dpsf_a[ok0], dpsf_a[ok0], ccd0, pg0)
        c2_psf_ab, _ = _same_ccd_pair_cov(dpsf_a[ok0], dpsf_b[ok0], ccd0, pg0)
        c2_psf_dhalf, _ = _same_ccd_pair_cov(dpsf_diff_half[ok0], dpsf_diff_half[ok0], ccd0, pg0)

        # Noiseless pure metacal transfer (exact PSF -> galaxy shear amplification without galaxy noise!).
        ok_nl = mc_tr_nl["ok"] & mc_fl_nl["ok"] & mc_a_nl["ok"] & mc_b_nl["ok"]
        gnl_tr = _cal_gam(mc_tr_nl, ok_nl)
        gnl_fl = _cal_gam(mc_fl_nl, ok_nl)
        gnl_a = _cal_gam(mc_a_nl, ok_nl)
        gnl_b = _cal_gam(mc_b_nl, ok_nl)
        nl_dhalf = 0.5 * (gnl_a - gnl_b)
        nl_df = gnl_fl - gnl_tr
        nl_da = gnl_a - gnl_tr
        nl_db = gnl_b - gnl_tr
        dp_nl = dpsf_diff_half[ok_nl]

        v_nl_full = float(0.5 * np.mean(np.sum(nl_df**2, axis=1)))
        v_nl_aa = float(0.5 * np.mean(np.sum(nl_da**2, axis=1)))
        v_nl_bb = float(0.5 * np.mean(np.sum(nl_db**2, axis=1)))
        c_nl_ab = float(0.5 * np.mean(np.sum(nl_da * nl_db, axis=1)))
        v_nl_dhalf = float(0.5 * np.mean(np.sum(nl_dhalf**2, axis=1)))
        v_psf_dhalf = float(0.5 * np.mean(np.sum(dp_nl**2, axis=1)))
        beta_nl_all = float(np.sqrt(v_nl_dhalf / max(v_psf_dhalf, 1e-30)))
        corr_nl = float(np.sum(nl_dhalf * dp_nl) / max(np.sqrt(np.sum(nl_dhalf**2) * np.sum(dp_nl**2)), 1e-30))
        slope_nl = float(np.sum(nl_dhalf * dp_nl) / max(np.sum(dp_nl**2), 1e-30))

        # Split noiseless transfer by galaxy size ratio T_gal / T_PSF, calibrating EACH size bin
        # with its own subsample response R_bin (critical because R_small < R_large!).
        tr_nl = mc_fl_nl["t_ratio"]["noshear"][ok_nl]
        med_tr = float(np.median(tr_nl))
        m_sm = tr_nl <= med_tr
        m_lg = tr_nl > med_tr

        def _bin_beta(sub_m: np.ndarray) -> float:
            idx_sub = np.flatnonzero(ok_nl)[sub_m]
            ga_sub = _cal_gam(mc_a_nl, idx_sub)
            gb_sub = _cal_gam(mc_b_nl, idx_sub)
            dh_sub = 0.5 * (ga_sub - gb_sub)
            dp_sub = dpsf_diff_half[idx_sub]
            return float(np.sqrt(np.mean(np.sum(dh_sub**2, axis=1)) / max(np.mean(np.sum(dp_sub**2, axis=1)), 1e-30)))

        beta_nl_sm = _bin_beta(m_sm)
        beta_nl_lg = _bin_beta(m_lg)

        return {
            "max_ccd_imbalance": max_imbal,
            "n_same_ccd_pairs": n_pr,
            "raw_mc": {
                "true_p": _pack_mc(mc_tr_p), "true_m": _pack_mc(mc_tr_m), "true_0": _pack_mc(mc_tr_0),
                "full_p": _pack_mc(mc_fl_p), "full_m": _pack_mc(mc_fl_m), "full_0": _pack_mc(mc_fl_0),
                "A_p": _pack_mc(mc_a_p), "A_m": _pack_mc(mc_a_m), "A_0": _pack_mc(mc_a_0),
                "B_p": _pack_mc(mc_b_p), "B_m": _pack_mc(mc_b_m), "B_0": _pack_mc(mc_b_0),
            },
            "pair_2pt_e6": {
                "gal_full": c2_full * 1e6,
                "gal_AA": c2_aa * 1e6,
                "gal_BB": c2_bb * 1e6,
                "gal_AB": c2_ab * 1e6,
                "gal_diff_half": c2_dhalf * 1e6,
                "psf_full": c2_psf_full * 1e6,
                "psf_AA": c2_psf_aa * 1e6,
                "psf_AB": c2_psf_ab * 1e6,
                "psf_diff_half": c2_psf_dhalf * 1e6,
            },
            "noiseless_e6": {
                "gal_full": v_nl_full * 1e6,
                "gal_AA": v_nl_aa * 1e6,
                "gal_BB": v_nl_bb * 1e6,
                "gal_AB": c_nl_ab * 1e6,
                "gal_diff_half": v_nl_dhalf * 1e6,
                "psf_diff_half": v_psf_dhalf * 1e6,
                "beta_all": beta_nl_all,
                "beta_small_gal": beta_nl_sm,
                "beta_large_gal": beta_nl_lg,
                "corr_linear": corr_nl,
                "slope_signed": slope_nl,
                "median_t_ratio": med_tr,
            },
        }

    pf_r, pa_r, pb_r, imb_r = _fit_halves(fit_predict_rc2_pixels)
    res_rc2 = _eval_arm(pf_r, pa_r, pb_r, imb_r)
    out: dict[str, Any] = {"survey_idx": int(survey_idx), "wall_s": round(time.perf_counter() - t0, 2), "rc2": res_rc2}
    if run_rung1:
        pf1, pa1, pb1, imb1 = _fit_halves(fit_predict_jax_rung1, n_pca_modes=3, include_bf_mode=True)
        out["jax_rung1"] = _eval_arm(pf1, pa1, pb1, imb1)
    return out


def _pooled_metacal_stats(arm_rows: list[dict[str, Any]], g_amp: float) -> dict[str, Any]:
    """Pool galaxies globally across surveys for exact catalogue-level R_g + R_S and survey-jackknife SEs."""
    n_s = len(arm_rows)
    step = float(arm_rows[0]["raw_mc"]["A_0"]["step"])
    g2 = float(g_amp) ** 2

    def _concat(key: str, sub_idx: list[int]) -> dict[str, Any]:
        e = np.concatenate([np.asarray(arm_rows[i]["raw_mc"][key]["e"], dtype=np.float64) for i in sub_idx], axis=0)
        r11 = np.concatenate([np.asarray(arm_rows[i]["raw_mc"][key]["R11"], dtype=np.float64) for i in sub_idx], axis=0)
        r22 = np.concatenate([np.asarray(arm_rows[i]["raw_mc"][key]["R22"], dtype=np.float64) for i in sub_idx], axis=0)
        ok = np.concatenate([np.asarray(arm_rows[i]["raw_mc"][key]["ok"], dtype=bool) for i in sub_idx], axis=0)
        snr = {
            st: np.concatenate([np.asarray(arm_rows[i]["raw_mc"][key]["snr"][st], dtype=np.float64) for i in sub_idx], axis=0)
            for st in ("noshear", "1p", "1m", "2p", "2m")
        }
        tr = {
            st: np.concatenate([np.asarray(arm_rows[i]["raw_mc"][key]["t_ratio"][st], dtype=np.float64) for i in sub_idx], axis=0)
            for st in ("noshear", "1p", "1m", "2p", "2m")
        }
        return {"e": e, "R11": r11, "R22": r22, "ok": ok, "snr": snr, "t_ratio": tr}

    def _sel(mc, st: str) -> np.ndarray:
        return mc["ok"] & (mc["snr"][st] > 16.0) & (mc["t_ratio"][st] > 0.55)

    def _resp(mc, s0, s1p, s1m, s2p, s2m):
        rg1 = float(np.mean(mc["R11"][s0]))
        rg2 = float(np.mean(mc["R22"][s0]))
        rs1 = (float(np.mean(mc["e"][s1p, 0])) - float(np.mean(mc["e"][s1m, 0]))) / (2.0 * step)
        rs2 = (float(np.mean(mc["e"][s2p, 1])) - float(np.mean(mc["e"][s2m, 1]))) / (2.0 * step)
        return np.array([rg1 + rs1, rg2 + rs2]), np.array([rs1, rs2])

    def _pair_cross_snc(e_a, e_b, ma, mb, ra, rb):
        n_g = len(e_a)
        ga = np.zeros((n_g, 2), dtype=np.float64)
        gb = np.zeros((n_g, 2), dtype=np.float64)
        ga[ma] = e_a[ma] / ra[None, :]
        gb[mb] = e_b[mb] / rb[None, :]
        tot = float(np.dot(ga.sum(0), gb.sum(0)))
        pa = ga[0::2] + ga[1::2]
        pb = gb[0::2] + gb[1::2]
        ca = ma[0::2].astype(np.int64) + ma[1::2].astype(np.int64)
        cb = mb[0::2].astype(np.int64) + mb[1::2].astype(np.int64)
        n_p = int(int(ma.sum()) * int(mb.sum()) - int(np.sum(ca * cb)))
        return float((tot - float(np.sum(pa * pb))) / max(n_p, 1))

    def _compute_on_subset(sub_idx: list[int]) -> dict[str, float]:
        tr_p, tr_m, tr_0 = _concat("true_p", sub_idx), _concat("true_m", sub_idx), _concat("true_0", sub_idx)
        fl_p, fl_m, fl_0 = _concat("full_p", sub_idx), _concat("full_m", sub_idx), _concat("full_0", sub_idx)
        a_p, a_m, a_0 = _concat("A_p", sub_idx), _concat("A_m", sub_idx), _concat("A_0", sub_idx)
        b_p, b_m, b_0 = _concat("B_p", sub_idx), _concat("B_m", sub_idx), _concat("B_0", sub_idx)

        ok_all = tr_p["ok"] & tr_m["ok"] & fl_p["ok"] & fl_m["ok"] & a_p["ok"] & a_m["ok"] & b_p["ok"] & b_m["ok"]

        def _m1(mp, mm):
            gp = float(np.mean(mp["e"][ok_all, 0])) / float(np.mean(mp["R11"][ok_all]))
            gm = float(np.mean(mm["e"][ok_all, 0])) / float(np.mean(mm["R11"][ok_all]))
            return float((gp - gm) / (2.0 * float(g_amp)) - 1.0)

        def _c2_modes(ma_mc, mb_mc):
            ok_ab = ma_mc["ok"] & mb_mc["ok"]
            ra_u = np.array([float(np.mean(ma_mc["R11"][ok_ab])), float(np.mean(ma_mc["R22"][ok_ab]))])
            rb_u = np.array([float(np.mean(mb_mc["R11"][ok_ab])), float(np.mean(mb_mc["R22"][ok_ab]))])
            c_uncut = _pair_cross_snc(ma_mc["e"], mb_mc["e"], ok_ab, ok_ab, ra_u, rb_u)

            sa0, sb0 = _sel(ma_mc, "noshear"), _sel(mb_mc, "noshear")
            ra_a, rsa_a = _resp(ma_mc, sa0, _sel(ma_mc, "1p"), _sel(ma_mc, "1m"), _sel(ma_mc, "2p"), _sel(ma_mc, "2m"))
            rb_a, rsb_a = _resp(mb_mc, sb0, _sel(mb_mc, "1p"), _sel(mb_mc, "1m"), _sel(mb_mc, "2p"), _sel(mb_mc, "2m"))
            c_opt_a = _pair_cross_snc(ma_mc["e"], mb_mc["e"], sa0, sb0, ra_a, rb_a)

            ra_nr = np.array([float(np.mean(ma_mc["R11"][sa0])), float(np.mean(ma_mc["R22"][sa0]))])
            rb_nr = np.array([float(np.mean(mb_mc["R11"][sb0])), float(np.mean(mb_mc["R22"][sb0]))])
            c_opt_a_nors = _pair_cross_snc(ma_mc["e"], mb_mc["e"], sa0, sb0, ra_nr, rb_nr)

            sint0 = sa0 & sb0
            ra_b, rsa_b = _resp(
                ma_mc, sint0,
                _sel(ma_mc, "1p") & _sel(mb_mc, "1p"), _sel(ma_mc, "1m") & _sel(mb_mc, "1m"),
                _sel(ma_mc, "2p") & _sel(mb_mc, "2p"), _sel(ma_mc, "2m") & _sel(mb_mc, "2m"),
            )
            rb_b, rsb_b = _resp(
                mb_mc, sint0,
                _sel(ma_mc, "1p") & _sel(mb_mc, "1p"), _sel(ma_mc, "1m") & _sel(mb_mc, "1m"),
                _sel(ma_mc, "2p") & _sel(mb_mc, "2p"), _sel(ma_mc, "2m") & _sel(mb_mc, "2m"),
            )
            c_opt_b = _pair_cross_snc(ma_mc["e"], mb_mc["e"], sint0, sint0, ra_b, rb_b)
            return {
                "uncut": c_uncut, "opt_a": c_opt_a, "opt_b": c_opt_b, "opt_a_no_RS": c_opt_a_nors,
                "RS_a": float(0.5 * (rsa_a[0] + rsb_a[0])), "RS_b": float(0.5 * (rsa_b[0] + rsb_b[0])),
                "R_a": float(0.5 * (ra_a[0] + rb_a[0])), "R_b": float(0.5 * (ra_b[0] + rb_b[0])),
            }

        c_ab_p, c_ab_m, c_ab_0 = _c2_modes(a_p, b_p), _c2_modes(a_m, b_m), _c2_modes(a_0, b_0)
        c_tr_p, c_tr_m, c_tr_0 = _c2_modes(tr_p, tr_p), _c2_modes(tr_m, tr_m), _c2_modes(tr_0, tr_0)
        c_fl_p, c_fl_m, c_fl_0 = _c2_modes(fl_p, fl_p), _c2_modes(fl_m, fl_m), _c2_modes(fl_0, fl_0)

        def _m2(cp, cm, c0, k):
            sig = 0.5 * (cp[k] + cm[k]) - c0[k]
            return float(np.sqrt(max(sig, 1e-12) / g2) - 1.0)

        m_tr1, m_fl1, m_a1, m_b1 = _m1(tr_p, tr_m), _m1(fl_p, fl_m), _m1(a_p, a_m), _m1(b_p, b_m)
        m_tr_u = _m2(c_tr_p, c_tr_m, c_tr_0, "uncut")
        m_fl_u = _m2(c_fl_p, c_fl_m, c_fl_0, "uncut")
        m_ab_u = _m2(c_ab_p, c_ab_m, c_ab_0, "uncut")
        m_tr_a = _m2(c_tr_p, c_tr_m, c_tr_0, "opt_a")
        m_fl_a = _m2(c_fl_p, c_fl_m, c_fl_0, "opt_a")
        m_ab_a = _m2(c_ab_p, c_ab_m, c_ab_0, "opt_a")
        m_ab_b = _m2(c_ab_p, c_ab_m, c_ab_0, "opt_b")
        m_ab_nors = _m2(c_ab_p, c_ab_m, c_ab_0, "opt_a_no_RS")

        return {
            "m_true_1pt": m_tr1, "m_full_1pt": m_fl1, "m_A_1pt": m_a1, "m_B_1pt": m_b1,
            "m_true_2pt_uncut": m_tr_u, "m_full_2pt_uncut": m_fl_u, "m_AB_2pt_uncut": m_ab_u,
            "m_true_2pt_opt_a": m_tr_a, "m_full_2pt_opt_a": m_fl_a,
            "m_AB_2pt_opt_a": m_ab_a, "m_AB_2pt_opt_b": m_ab_b, "m_AB_2pt_opt_a_no_RS": m_ab_nors,
            "delta_m_full_vs_true_1pt": m_fl1 - m_tr1,
            "delta_m_A_vs_full_1pt": m_a1 - m_fl1,
            "delta_m_AB_vs_true_uncut": m_ab_u - m_tr_u,
            "delta_m_AB_vs_full_uncut": m_ab_u - m_fl_u,
            "delta_m_AB_vs_true_opt_a": m_ab_a - m_tr_a,
            "delta_m_AB_vs_true_opt_b": m_ab_b - m_tr_a,
            "delta_m_AB_vs_full_opt_a": m_ab_a - m_fl_a,
            "delta_opt_b_minus_opt_a": m_ab_b - m_ab_a,
            "RS_opt_a": c_ab_0["RS_a"], "RS_opt_b": c_ab_0["RS_b"],
            "R_opt_a": c_ab_0["R_a"], "R_opt_b": c_ab_0["R_b"],
        }

    all_idx = list(range(n_s))
    full_est = _compute_on_subset(all_idx)
    # Leave-one-survey-out jackknife standard errors!
    jk_ests = [_compute_on_subset([j for j in all_idx if j != drop]) for drop in all_idx]
    out: dict[str, Any] = {}
    for k, v0 in full_est.items():
        arr = np.array([d[k] for d in jk_ests], dtype=np.float64)
        se = float(np.sqrt((n_s - 1.0) / n_s * np.sum((arr - np.mean(arr)) ** 2))) if n_s >= 2 else float("nan")
        out[k] = {"mean": v0, "se": se, "n": n_s}

    # Aggregate 2-point same-CCD correlations and noiseless transfer across surveys.
    def _agg(vals):
        arr = np.asarray(vals, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        m = float(np.mean(arr)) if len(arr) else float("nan")
        se = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) >= 2 else float("nan")
        return {"mean": m, "se": se, "n": len(arr)}

    out["max_ccd_imbalance"] = {"mean": float(max(r["max_ccd_imbalance"] for r in arm_rows)), "se": 0.0, "n": n_s}
    out["total_same_ccd_pairs"] = int(sum(r["n_same_ccd_pairs"] for r in arm_rows))
    for k in arm_rows[0]["pair_2pt_e6"]:
        out[f"pair2pt_{k}_e6"] = _agg([r["pair_2pt_e6"][k] for r in arm_rows])
    for k in arm_rows[0]["noiseless_e6"]:
        out[f"nl_{k}"] = _agg([r["noiseless_e6"][k] for r in arm_rows])

    # Derived 2-point cancellation and 2-point coherent transfer ratios (with survey jackknife SEs!).
    p_full = np.array([r["pair_2pt_e6"]["gal_full"] for r in arm_rows])
    p_aa = np.array([0.5 * (r["pair_2pt_e6"]["gal_AA"] + r["pair_2pt_e6"]["gal_BB"]) for r in arm_rows])
    p_ab = np.array([r["pair_2pt_e6"]["gal_AB"] for r in arm_rows])
    p_dh = np.array([r["pair_2pt_e6"]["gal_diff_half"] for r in arm_rows])
    p_pdh = np.array([r["pair_2pt_e6"]["psf_diff_half"] for r in arm_rows])

    def _jk_ratio(num_arr, den_arr, sqrt_it=False, one_minus=False):
        def _f(m):
            val = float(np.mean(num_arr[m])) / max(float(np.mean(den_arr[m])), 1e-30)
            if one_minus:
                return 1.0 - val
            return float(np.sqrt(max(val, 0.0))) if sqrt_it else val

        m0 = np.ones(n_s, dtype=bool)
        v0 = _f(m0)
        jks = np.array([_f(np.arange(n_s) != i) for i in range(n_s)], dtype=np.float64)
        se = float(np.sqrt((n_s - 1.0) / n_s * np.sum((jks - np.mean(jks)) ** 2)))
        return {"mean": v0, "se": se, "n": n_s}

    out["cancel_2pt_vs_full"] = _jk_ratio(p_ab, p_full, one_minus=True)
    out["cancel_2pt_vs_AA"] = _jk_ratio(p_ab, p_aa, one_minus=True)
    out["beta_transfer_2pt"] = _jk_ratio(p_dh, p_pdh, sqrt_it=True)

    nl_full = np.array([r["noiseless_e6"]["gal_full"] for r in arm_rows])
    nl_aa = np.array([0.5 * (r["noiseless_e6"]["gal_AA"] + r["noiseless_e6"]["gal_BB"]) for r in arm_rows])
    nl_ab = np.array([r["noiseless_e6"]["gal_AB"] for r in arm_rows])
    out["cancel_nl_vs_full"] = _jk_ratio(nl_ab, nl_full, one_minus=True)
    out["cancel_nl_vs_AA"] = _jk_ratio(nl_ab, nl_aa, one_minus=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-surveys", type=int, default=16)
    ap.add_argument("--n-exp", type=int, default=4)
    ap.add_argument("--n-gal", type=int, default=80)
    ap.add_argument("--shear", type=float, default=0.03)
    ap.add_argument("--n-rung1", type=int, default=8)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", type=str, default="validation/results/star_split_metacal_proof.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    jobs = [(i, args.n_exp, args.n_gal, args.shear, i < args.n_rung1) for i in range(args.n_surveys)]
    with ProcessPoolExecutor(
        max_workers=int(args.workers), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        rows = list(pool.map(_run_one_survey, jobs))

    summary: dict[str, Any] = {
        "n_surveys": len(rows),
        "n_exp_per_survey": int(args.n_exp),
        "n_gal_per_survey": int(args.n_gal),
        "total_galaxies": len(rows) * int(args.n_gal),
        "shear": float(args.shear),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rc2": _pooled_metacal_stats([r["rc2"] for r in rows], args.shear),
    }
    r1_rows = [r["jax_rung1"] for r in rows if "jax_rung1" in r]
    if r1_rows:
        summary["jax_rung1"] = _pooled_metacal_stats(r1_rows, args.shear)

    # Strip heavy raw_mc arrays before saving tracked JSON!
    compact_rows = []
    for r in rows:
        cr = {"survey_idx": r["survey_idx"], "wall_s": r["wall_s"]}
        for arm in ("rc2", "jax_rung1"):
            if arm in r:
                cr[arm] = {k: v for k, v in r[arm].items() if k != "raw_mc"}
        compact_rows.append(cr)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "per_survey": compact_rows}, indent=2) + "\n")

    print(
        f"\n=== Star-Split Multi-Epoch Metacalibration Proof "
        f"(N={len(rows)} x {args.n_exp} ep x {args.n_gal} gal = {summary['total_galaxies']} gal, {summary['elapsed_s']}s) ==="
    )
    for arm_name in ("rc2", "jax_rung1"):
        if arm_name not in summary:
            continue
        s = summary[arm_name]
        print(
            f"\n--- PSF Model: {arm_name} (max KD-tree imbal={int(s['max_ccd_imbalance']['mean'])}, "
            f"same-CCD pairs={s['total_same_ccd_pairs']}) ---"
        )
        for k in (
            "m_true_1pt", "m_full_1pt", "m_A_1pt", "m_B_1pt",
            "m_AB_2pt_uncut", "m_AB_2pt_opt_a", "m_AB_2pt_opt_b", "m_AB_2pt_opt_a_no_RS",
            "delta_m_full_vs_true_1pt", "delta_m_A_vs_full_1pt",
            "delta_m_AB_vs_true_uncut", "delta_m_AB_vs_full_uncut",
            "delta_m_AB_vs_true_opt_a", "delta_m_AB_vs_true_opt_b",
            "delta_m_AB_vs_full_opt_a", "delta_opt_b_minus_opt_a",
        ):
            v = s[k]
            print(f"  {k:30s}: {v['mean']:+.5f} +/- {v['se']:.5f}")
        print(
            f"  2-pt same-CCD cov [e-6] : full={s['pair2pt_gal_full_e6']['mean']:.2f}+/-{s['pair2pt_gal_full_e6']['se']:.2f}, "
            f"AA={s['pair2pt_gal_AA_e6']['mean']:.2f}, BB={s['pair2pt_gal_BB_e6']['mean']:.2f}, "
            f"AB={s['pair2pt_gal_AB_e6']['mean']:.2f}+/-{s['pair2pt_gal_AB_e6']['se']:.2f} "
            f"(cancel vs full={s['cancel_2pt_vs_full']['mean']*100:.1f}%+/-{s['cancel_2pt_vs_full']['se']*100:.1f}%, "
            f"vs AA={s['cancel_2pt_vs_AA']['mean']*100:.1f}%+/-{s['cancel_2pt_vs_AA']['se']*100:.1f}%)"
        )
        print(
            f"  Noiseless gal var [e-6] : full={s['nl_gal_full']['mean']:.2f}, AA={s['nl_gal_AA']['mean']:.2f}, "
            f"AB={s['nl_gal_AB']['mean']:.2f} (cancel vs full={s['cancel_nl_vs_full']['mean']*100:.1f}%, vs AA={s['cancel_nl_vs_AA']['mean']*100:.1f}%)"
        )
        print(
            f"  Fit-noise transfer (e_A-e_B)/2 / dPSF: "
            f"2-pt noisy={s['beta_transfer_2pt']['mean']:.3f}+/-{s['beta_transfer_2pt']['se']:.3f} | "
            f"noiseless all={s['nl_beta_all']['mean']:.3f}+/-{s['nl_beta_all']['se']:.3f} "
            f"(small={s['nl_beta_small_gal']['mean']:.3f}, large={s['nl_beta_large_gal']['mean']:.3f}, corr={s['nl_corr_linear']['mean']:+.3f})"
        )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
