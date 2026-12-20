"""Step 1: Unclustered Random-Position Null Test & Quantitative +34e-3 Audit.

Runs through REAL ShapePipe v2.1.0-rc.2 (SExtractor 2.25.0 + GPU JaxEngine FusionFilter,
T/T_PSF > 0.4, S/N > 10, T < 10, R_joint = R_g + R_S) on Rorqual:

  0. Startup sign & closure verification for both g1 and g2 (isolated + close pairs).
  1A. 16-tile padded unclustered Poisson null test comparing ``pos+shape`` vs ``shape-only``
      (fixed-noise-plane vs independent-noise-plane, single-sign +N vs antithetic ±N,
      pre-shear vs post-shear close-pair splits, and full R_joint vs fixed-sample m_fix).
  1B. Exact audit of ``feat/subtract-and-reshear`` (cb248b9)'s ``+34e-3`` local-position-shear
      jump on the SAME 16 unclustered Poisson tiles (where true physical Δm_pos == 0):
      decomposes frozen mask (d_0 > 8.1 px), following mask, unmasked, disc truncation,
      and fixed-sample m_shear vs R_joint m_full.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

from narcissus.images.multiband import (
    _compose_reduced_shear,
    psf_stamp_to_rfft,
    render_bdf_fft_batched,
    render_fft_batched,
)
from narcissus.images.sampling import make_multiband_paired_arms

from pos_shear_common import (
    DEFAULT_SIF,
    DEFAULT_SP_DIR,
    MCAL_STEP,
    PIXEL_SCALE,
    SP_DILATE_NEIGHBOUR,
    SP_STAMP_SIZE,
    add_white_noise_antithetic,
    get_sp_jax_engine,
    make_r_band_conditions,
    package_det_catalog,
    pad_psf_to_size,
    render_r_noiseless,
    run_sextractor_v210_batch,
    run_sp_jax_on_det,
    sample_padded_tile,
    score_paired_arms,
    unpack_jax_results,
)

SHEAR_STEP: float = 0.02


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# 0. Startup Sign & Closure Verification (g1 & g2, Isolated + Close Pairs)
# ---------------------------------------------------------------------------


def run_startup_checks(sp_dir: Path = DEFAULT_SP_DIR) -> dict[str, Any]:
    """Verify g1 and g2 signs + exact noiseless closure for both shapes and positions."""
    print("\n=== STARTUP CHECK: g1 & g2 Sign and Noiseless Pair-Shear Verification ===", flush=True)
    _, psf_45, sigma_pix = make_r_band_conditions(tile_id="000.000", seeing_r=0.68, psf_g1_r=0.0, psf_g2_r=0.0)
    psf_51 = pad_psf_to_size(psf_45, SP_STAMP_SIZE)
    psf_k = psf_stamp_to_rfft(psf_51, fft_size=128, includes_pixel=True, dtype=jnp.float64)
    engine = get_sp_jax_engine(metacal_noise="fusion", metacal_psf="fitgauss", sp_dir=sp_dir)

    rng = np.random.default_rng(20261220)
    n_pairs = 64
    e_abs = rng.uniform(0.05, 0.35, size=n_pairs)
    ang = rng.uniform(0.0, np.pi, size=n_pairs)
    e1_0 = np.concatenate([e_abs * np.cos(2 * ang), -e_abs * np.cos(2 * ang)])
    e2_0 = np.concatenate([e_abs * np.sin(2 * ang), -e_abs * np.sin(2 * ang)])
    n_obj = 2 * n_pairs
    hlr = np.tile(rng.uniform(0.28, 0.55, size=n_pairs), 2)
    flux = np.full(n_obj, 5000.0, dtype=np.float64)
    # Pair neighbour at sep = 0.9" (~4.85 px) at random angle
    phi_p = rng.uniform(0.0, 2.0 * np.pi, size=n_pairs)
    sep_px = 0.9 / PIXEL_SCALE
    dx_n0 = np.tile(sep_px * np.cos(phi_p), 2)
    dy_n0 = np.tile(sep_px * np.sin(phi_p), 2)

    jac = np.array([[[PIXEL_SCALE, 0.0], [0.0, PIXEL_SCALE]]], dtype=np.float64)
    wht = np.full((1, SP_STAMP_SIZE, SP_STAMP_SIZE), 1.0 / (sigma_pix * sigma_pix), dtype=np.float64)
    noise_zero = np.zeros((1, SP_STAMP_SIZE, SP_STAMP_SIZE), dtype=np.float64)
    off_zero = np.zeros((1, 2), dtype=np.float64)

    def _measure_stamps(stamps: np.ndarray) -> dict[str, np.ndarray]:
        objs = [
            {
                "image": stamps[i : i + 1].astype(np.float64),
                "weight": wht,
                "noise": noise_zero,
                "psf": psf_51[None, :, :],
                "jac": jac,
                "offset": off_zero,
                "psf_offset": off_zero,
            }
            for i in range(len(stamps))
        ]
        res = engine.run(objs, [PIXEL_SCALE] * len(stamps))
        return unpack_jax_results(len(stamps), list(range(len(stamps))), res)

    def _eval_mode(comp: int, with_nbr: bool, shear_pos: bool) -> float:
        dg1 = SHEAR_STEP if comp == 1 else 0.0
        dg2 = SHEAR_STEP if comp == 2 else 0.0
        c_idx = comp - 1
        r_key = "R11" if comp == 1 else "R22"
        fac = 1.0 / math.sqrt(1.0 - SHEAR_STEP * SHEAR_STEP)
        out_m = {}
        for sgn, lbl in ((+1.0, "p"), (-1.0, "m")):
            g1, g2 = _compose_reduced_shear(e1_0, e2_0, np.full(n_obj, sgn * dg1), np.full(n_obj, sgn * dg2))
            st = np.asarray(
                render_fft_batched(
                    profile="exponential", flux=flux, hlr=hlr, g1=g1, g2=g2,
                    dx=np.zeros(n_obj), dy=np.zeros(n_obj), psf_rfft=psf_k,
                    nx=SP_STAMP_SIZE, ny=SP_STAMP_SIZE, scale=PIXEL_SCALE, fft_size=128,
                    dtype=jnp.float64, validate=False,
                ),
                dtype=np.float64,
            )
            if with_nbr:
                if shear_pos:
                    dxn = fac * ((1.0 + sgn * dg1) * dx_n0 + (sgn * dg2) * dy_n0)
                    dyn = fac * ((sgn * dg2) * dx_n0 + (1.0 - sgn * dg1) * dy_n0)
                else:
                    dxn, dyn = dx_n0, dy_n0
                g1n, g2n = _compose_reduced_shear(
                    np.zeros(n_obj), np.zeros(n_obj), np.full(n_obj, sgn * dg1), np.full(n_obj, sgn * dg2)
                )
                st = st + np.asarray(
                    render_fft_batched(
                        profile="exponential", flux=0.5 * flux, hlr=hlr, g1=g1n, g2=g2n,
                        dx=dxn, dy=dyn, psf_rfft=psf_k,
                        nx=SP_STAMP_SIZE, ny=SP_STAMP_SIZE, scale=PIXEL_SCALE, fft_size=128,
                        dtype=jnp.float64, validate=False,
                    ),
                    dtype=np.float64,
                )
            out_m[lbl] = _measure_stamps(st)
        ok = (out_m["p"]["mcal_flags"] == 0) & (out_m["m"]["mcal_flags"] == 0)
        de = float(np.mean(out_m["p"]["g"][ok, 0, c_idx] - out_m["m"]["g"][ok, 0, c_idx])) / (2.0 * SHEAR_STEP)
        rg = 0.5 * float(np.mean(out_m["p"][r_key][ok] + out_m["m"][r_key][ok]))
        return (de / rg - 1.0) * 1e3

    checks = {
        "iso_m1_e3": round(_eval_mode(1, False, False), 2),
        "iso_m2_e3": round(_eval_mode(2, False, False), 2),
        "pair_0p9arcsec_shape_only_m1_e3": round(_eval_mode(1, True, False), 2),
        "pair_0p9arcsec_shape_only_m2_e3": round(_eval_mode(2, True, False), 2),
        "pair_0p9arcsec_pos_shape_m1_e3": round(_eval_mode(1, True, True), 2),
        "pair_0p9arcsec_pos_shape_m2_e3": round(_eval_mode(2, True, True), 2),
    }
    print(f"  Startup checks (x1e-3): {checks}", flush=True)
    assert abs(checks["iso_m1_e3"]) < 5.0, f"Isolated g1 closure failed: {checks}"
    assert abs(checks["iso_m2_e3"]) < 5.0, f"Isolated g2 closure failed: {checks}"
    assert abs(checks["pair_0p9arcsec_pos_shape_m1_e3"]) < 25.0, f"Pair pos+shape g1 sign wrong: {checks}"
    assert abs(checks["pair_0p9arcsec_pos_shape_m2_e3"]) < 25.0, f"Pair pos+shape g2 sign wrong: {checks}"
    return checks


# ---------------------------------------------------------------------------
# 1A. Full Real ShapePipe v2.1.0-rc.2 Unclustered Poisson Null Test (16 tiles)
# ---------------------------------------------------------------------------


def run_exp1a_poisson_null(
    *,
    n_tiles: int = 16,
    n_indep_noise_tiles: int = 8,
    sif_path: Path = DEFAULT_SIF,
    sp_dir: Path = DEFAULT_SP_DIR,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run 16 padded unclustered Poisson tiles through real SExtractor 2.25.0 + ShapePipe JaxEngine."""
    print(f"\n=== EXP 1A: Unclustered Poisson Null Test ({n_tiles} padded tiles, real ShapePipe v2.1.0-rc.2) ===", flush=True)
    t0 = time.perf_counter()

    base_arms = ("1p", "1m", "2p", "2m", "1p_rot90", "1m_rot90", "2p_rot90", "2m_rot90")
    recs_shp: list[dict[str, dict[str, np.ndarray]]] = []
    recs_pos: list[dict[str, dict[str, np.ndarray]]] = []
    recs_pos_edge: list[dict[str, dict[str, np.ndarray]]] = []
    recs_shp_edge: list[dict[str, dict[str, np.ndarray]]] = []
    recs_pos_indep: list[dict[str, dict[str, np.ndarray]]] = []
    recs_shp_indep_match: list[dict[str, dict[str, np.ndarray]]] = []
    tile_assets: list[dict[str, Any]] = []

    timings = {"render": 0.0, "sex": 0.0, "jax": 0.0}
    close_fracs = []

    for ti in range(n_tiles):
        sd = 4100 + ti
        tid = f"187.{sd % 1000:03d}"
        cat = sample_padded_tile(
            tile_id=tid, nx=2048, ny=2048, pad_px=128, seed=sd,
            gal_density_arcmin2=22.0, star_density_arcmin2=1.8,
            cluster_mode="poisson", cluster_pair_fraction=0.0,
            include_faint_bg=False, bulge_disc=True,
        )
        # Measure interior true close-pair fraction
        in_i = (cat.x_px >= 100) & (cat.x_px < 1948) & (cat.y_px >= 100) & (cat.y_px < 1948) & (cat.truth["object_type"] == 0)
        close_fracs.append(float(np.mean(cat.r_near_arcsec[in_i] < 1.5)))

        psf_g1 = 0.015 if (ti % 2 == 0) else -0.015
        psf_g2 = -0.010 if (ti % 2 == 0) else 0.010
        cond, psf_s, sigma_pix = make_r_band_conditions(tile_id=tid, seeing_r=0.68, psf_g1_r=psf_g1, psf_g2_r=psf_g2)
        wht = np.full((2048, 2048), 1.0 / (sigma_pix * sigma_pix), dtype=np.float32)

        # Shared white sky & shot noise templates per tile (antithetic ±N applied cleanly!)
        rng_n = np.random.default_rng(70000 + sd)
        sky_u = rng_n.standard_normal((2048, 2048))
        shot_u = rng_n.standard_normal((2048, 2048))

        # Save lightweight assets for Exp 1B reuse on the EXACT same Poisson skies!
        tile_assets.append({"seed": sd, "tile_id": tid, "cat": cat, "psf_s": psf_s, "sigma_pix": sigma_pix})

        arms_shp = make_multiband_paired_arms(cat, dg=SHEAR_STEP, include_g2=True, include_rot90=True, shear_positions=False)
        arms_pos = make_multiband_paired_arms(cat, dg=SHEAR_STEP, include_g2=True, include_rot90=True, shear_positions=True)

        def _process_mode(arms_map, *, indep_noise: bool = False):
            t_r = time.perf_counter()
            frames: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            frame_meta: dict[str, tuple[Any, float, int]] = {}
            for a_idx, an in enumerate(base_arms):
                sig = render_r_noiseless(arms_map[an], psf_s)
                if indep_noise:
                    rng_i = np.random.default_rng(910000 + sd * 31 + a_idx)
                    su = rng_i.standard_normal((2048, 2048))
                    shu = rng_i.standard_normal((2048, 2048))
                    t_sd = sd * 31 + a_idx
                else:
                    su, shu, t_sd = sky_u, shot_u, sd
                for sgn, s_lbl in ((+1.0, "pN"), (-1.0, "mN")):
                    key = f"{an}_{s_lbl}"
                    img = add_white_noise_antithetic(sig, sigma_pix, su, shu, noise_sign=sgn)
                    frames[key] = (img, wht)
                    frame_meta[key] = (arms_map[an], sgn, t_sd)
            timings["render"] += time.perf_counter() - t_r

            t_s = time.perf_counter()
            sex_out = run_sextractor_v210_batch(frames, sif_path=sif_path, sp_dir=sp_dir, border_px=16, max_concurrent=8)
            timings["sex"] += time.perf_counter() - t_s

            t_j = time.perf_counter()
            rec_int: dict[str, dict[str, np.ndarray]] = {}
            rec_edg: dict[str, dict[str, np.ndarray]] = {}
            for key, (img, _) in frames.items():
                cat_a, sgn, t_sd = frame_meta[key]
                sex = sex_out[key]
                img_sub = (img - sex["bkg"]).astype(np.float64)
                sp_m = run_sp_jax_on_det(
                    img_sub, wht, sex["seg"], psf_s, sex["x0"], sex["y0"], sex["number"],
                    metacal_noise="fusion", dilate_neighbour=SP_DILATE_NEIGHBOUR,
                    tile_seed=t_sd, noise_sign=sgn, sp_dir=sp_dir,
                )
                rec_int[key] = package_det_catalog(cat_a, sex, sp_m, interior_margin_px=100)
                rec_edg[key] = package_det_catalog(cat_a, sex, sp_m, interior_margin_px=26)
            timings["jax"] += time.perf_counter() - t_j
            return rec_int, rec_edg

        r_shp, r_shp_e = _process_mode(arms_shp, indep_noise=False)
        r_pos, r_pos_e = _process_mode(arms_pos, indep_noise=False)
        recs_shp.append(r_shp)
        recs_pos.append(r_pos)
        recs_shp_edge.append(r_shp_e)
        recs_pos_edge.append(r_pos_e)

        if ti < n_indep_noise_tiles:
            r_pi, _ = _process_mode(arms_pos, indep_noise=True)
            recs_pos_indep.append(r_pi)
            recs_shp_indep_match.append(r_shp)

        if (ti + 1) % 4 == 0 or ti == 0:
            cur = score_paired_arms(recs_pos, recs_shp, dg=SHEAR_STEP)
            print(
                f"  [1A] tile {ti + 1:2d}/{n_tiles} ({time.perf_counter() - t0:5.1f}s) | "
                f"m_shp={cur['m_shp_e3']:+6.2f}±{cur['m_shp_err_e3'] or 0:4.2f}  "
                f"m_pos={cur['m_pos_e3']:+6.2f}±{cur['m_pos_err_e3'] or 0:4.2f}  "
                f"Δm_pos={cur['dm_pos_e3']:+6.2f}±{cur['dm_pos_err_e3'] or 0:4.2f} ({cur['dm_pos_sigma']}σ)",
                flush=True,
            )

    summary = {
        "n_tiles": n_tiles,
        "wall_sec": round(time.perf_counter() - t0, 2),
        "timings_sec": {k: round(v, 2) for k, v in timings.items()},
        "true_close_lt_1p5_frac": round(float(np.mean(close_fracs)), 4),
        "all_det_Rjoint": score_paired_arms(recs_pos, recs_shp, dg=SHEAR_STEP),
        "all_det_single_pN_no_antithetic": score_paired_arms(
            recs_pos, recs_shp, dg=SHEAR_STEP, suffixes=("_pN", "_rot90_pN")
        ),
        "all_det_edge_margin26_Rjoint": score_paired_arms(recs_pos_edge, recs_shp_edge, dg=SHEAR_STEP),
        "indep_noise_plane_Rjoint": score_paired_arms(recs_pos_indep, recs_shp_indep_match, dg=SHEAR_STEP),
        "matched_true_gals_Rjoint": score_paired_arms(
            recs_pos, recs_shp, dg=SHEAR_STEP, extra_fn=lambda d: d["has_truth"] & (d["object_type"] == 0)
        ),
        "pre_shear_close_lt_1p5": score_paired_arms(
            recs_pos, recs_shp, dg=SHEAR_STEP,
            extra_fn=lambda d: d["has_truth"] & (d["object_type"] == 0) & (d["r_near_pre"] < 1.5),
        ),
        "pre_shear_nonclose_ge_1p5": score_paired_arms(
            recs_pos, recs_shp, dg=SHEAR_STEP,
            extra_fn=lambda d: d["has_truth"] & (d["object_type"] == 0) & (d["r_near_pre"] >= 1.5),
        ),
        "post_shear_close_lt_1p5": score_paired_arms(
            recs_pos, recs_shp, dg=SHEAR_STEP,
            extra_fn=lambda d: d["has_truth"] & (d["object_type"] == 0) & (d["r_near_post"] < 1.5),
        ),
        "post_shear_nonclose_ge_1p5": score_paired_arms(
            recs_pos, recs_shp, dg=SHEAR_STEP,
            extra_fn=lambda d: d["has_truth"] & (d["object_type"] == 0) & (d["r_near_post"] >= 1.5),
        ),
    }
    print(f"  [1A FINAL] all_det_Rjoint: {summary['all_det_Rjoint']}", flush=True)
    print(f"  [1A FINAL] single_+N:      {summary['all_det_single_pN_no_antithetic']}", flush=True)
    print(f"  [1A FINAL] indep_noise:    {summary['indep_noise_plane_Rjoint']}", flush=True)
    print(f"  [1A FINAL] pre_close<1.5:  {summary['pre_shear_close_lt_1p5']}", flush=True)
    print(f"  [1A FINAL] pre_noncl>=1.5: {summary['pre_shear_nonclose_ge_1p5']}", flush=True)
    print(f"  [1A FINAL] post_close<1.5: {summary['post_shear_close_lt_1p5']}", flush=True)
    return summary, tile_assets


# ---------------------------------------------------------------------------
# 1B. Exact Audit of feat/subtract-and-reshear (cb248b9) +34e-3 on Poisson Sky
# ---------------------------------------------------------------------------


def _build_noisefill_masks_cb248b9(
    stamp_s: int,
    x0_st: np.ndarray,
    y0_st: np.ndarray,
    nbr_xy_st: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    min_deblend_pix: float = 8.1,
    r_keep_pix: float = 6.5,
) -> np.ndarray:
    """Exact port of ``validate_subtract_reshear.py`` ``_build_noisefill_masks`` (cb248b9)."""
    n = len(x0_st)
    yy, xx = np.mgrid[0:stamp_s, 0:stamp_s].astype(np.float32)
    mask = np.zeros((n, stamp_s, stamp_s), dtype=bool)
    for i in range(n):
        nx, ny, nrad = nbr_xy_st[i]
        if len(nx) == 0:
            continue
        xi, yi = float(x0_st[i]), float(y0_st[i])
        d_self = np.hypot(nx - xi, ny - yi)
        # Keep only neighbours beyond SExtractor deblending radius
        debl = d_self > float(min_deblend_pix)
        if not np.any(debl):
            continue
        nx_d, ny_d, nr_d, d_d = nx[debl], ny[debl], nrad[debl], d_self[debl]
        r_m = np.minimum(d_d - float(r_keep_pix), np.maximum(4.5, 2.5 * nr_d))
        r_m = np.maximum(r_m, 0.0)
        m_i = np.zeros((stamp_s, stamp_s), dtype=bool)
        for j in range(len(nx_d)):
            if r_m[j] <= 0.5:
                continue
            m_i |= ((xx - nx_d[j]) ** 2 + (yy - ny_d[j]) ** 2) <= (r_m[j] ** 2)
        mask[i] = m_i
    return mask


def _render_stamp_batch_bdf(
    disc_adu: np.ndarray,
    bulge_adu: np.ndarray,
    hlr: np.ndarray,
    bhlr: np.ndarray,
    g1: np.ndarray,
    g2: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    psf_k: jax.Array,
    chunk: int = 1024,
) -> np.ndarray:
    n = len(disc_adu)
    out = np.empty((n, SP_STAMP_SIZE, SP_STAMP_SIZE), dtype=np.float32)
    for st in range(0, n, chunk):
        sl = slice(st, min(st + chunk, n))
        res = render_bdf_fft_batched(
            disc_flux=jnp.asarray(disc_adu[sl], dtype=jnp.float32),
            bulge_flux=jnp.asarray(bulge_adu[sl], dtype=jnp.float32),
            disc_hlr=jnp.asarray(hlr[sl], dtype=jnp.float32),
            bulge_hlr=jnp.asarray(bhlr[sl], dtype=jnp.float32),
            g1=jnp.asarray(g1[sl], dtype=jnp.float32),
            g2=jnp.asarray(g2[sl], dtype=jnp.float32),
            dx=jnp.asarray(dx[sl], dtype=jnp.float32),
            dy=jnp.asarray(dy[sl], dtype=jnp.float32),
            psf_rfft=psf_k,
            nx=SP_STAMP_SIZE,
            ny=SP_STAMP_SIZE,
            scale=PIXEL_SCALE,
            fft_size=128,
            dtype=jnp.float32,
        )
        out[sl] = np.asarray(res, dtype=np.float32)
    return out


def run_exp1b_reshear_34e3_audit(
    tile_assets: list[dict[str, Any]],
    *,
    n_pairs_per_tile: int = 500,
    sp_dir: Path = DEFAULT_SP_DIR,
) -> dict[str, Any]:
    """Reproduce and decompose cb248b9's local-position-shearing +34e-3 jump on unclustered Poisson sky.

    Because the background sky is 100% unclustered Poisson AND injections are uniformly random,
    ANY non-zero ``Δm_pos = m(shape+pos) - m(shape-only)`` here is 100% artifact!
    """
    n_tiles = len(tile_assets)
    print(
        f"\n=== EXP 1B: Exact cb248b9 +34e-3 Audit on Unclustered Poisson Sky "
        f"({n_tiles} tiles x {2 * n_pairs_per_tile} inj = {2 * n_tiles * n_pairs_per_tile} inj) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    engine = get_sp_jax_engine(metacal_noise="fusion", metacal_psf="fitgauss", sp_dir=sp_dir)

    arm_keys = (
        "std_balrog",
        "rs_shape",
        "rs_shape_pos_frozen_r24",
        "rs_shape_pos_follow_r24",
        "rs_shape_pos_nomask_r24",
        "rs_shape_pos_follow_r36",
    )
    # Per-tile arrays for jackknife across tiles
    tile_meas: dict[str, list[dict[str, Any]]] = {k: [] for k in arm_keys}

    half = SP_STAMP_SIZE // 2
    fac = 1.0 / math.sqrt(1.0 - SHEAR_STEP * SHEAR_STEP)
    zp_scale = 10.0 ** (0.4 * (30.0 - 22.5))
    jac = np.array([[[PIXEL_SCALE, 0.0], [0.0, PIXEL_SCALE]]], dtype=np.float64)
    psf_off = np.zeros((1, 2), dtype=np.float64)

    for ti, asset in enumerate(tile_assets):
        sd = asset["seed"]
        cat = asset["cat"]
        psf_s = asset["psf_s"]
        sigma_pix = asset["sigma_pix"]
        psf_51 = pad_psf_to_size(psf_s, SP_STAMP_SIZE)
        psf_k = psf_stamp_to_rfft(psf_51, fft_size=128, includes_pixel=True, dtype=jnp.float32)

        t = cat.truth
        is_gal = t["object_type"] == 0
        # Background galaxies only (stars never resheared, kept in sky image as in cb248b9)
        bg_x = cat.x_px
        bg_y = cat.y_px
        bg_is_gal = is_gal
        bg_hlr = np.where(is_gal, t["hlr"], 0.1).astype(np.float64)
        bg_bhlr = np.where(is_gal & np.isfinite(t["bulge_hlr"]), t["bulge_hlr"], bg_hlr * 0.5).astype(np.float64)
        bg_disc = cat.disc_flux_nmgy[:, 2].astype(np.float64) * zp_scale
        bg_bulge = cat.bulge_flux_nmgy[:, 2].astype(np.float64) * zp_scale
        bg_e1 = t["e1_int"].astype(np.float64)
        bg_e2 = t["e2_int"].astype(np.float64)
        # Approximate flux_radius [px] for foreign-island mask matching cb248b9 (1.0 - 15.0 px)
        bg_fr = np.clip(np.hypot(0.68 / 2.355, bg_hlr) / PIXEL_SCALE, 1.0, 15.0)

        # Render full background frames: unsheared, +g1 shape-only, -g1 shape-only
        bg_img_0 = render_r_noiseless(cat, psf_s)
        cat_sp = cat.with_shear_and_rotation(dg1=+SHEAR_STEP, shear_positions=False)
        cat_sm = cat.with_shear_and_rotation(dg1=-SHEAR_STEP, shear_positions=False)
        bg_img_sp = render_r_noiseless(cat_sp, psf_s)
        bg_img_sm = render_r_noiseless(cat_sm, psf_s)

        # Uniform random injection sites strictly interior
        rng_b = np.random.default_rng(880000 + sd)
        bx_p = rng_b.uniform(120.0, 2048.0 - 120.0, size=n_pairs_per_tile)
        by_p = rng_b.uniform(120.0, 2048.0 - 120.0, size=n_pairs_per_tile)

        tree_all = cKDTree(np.c_[bg_x, bg_y])
        d_near_px, _ = tree_all.query(np.c_[bx_p, by_p], k=1)
        r_near_arcsec = np.repeat(d_near_px * PIXEL_SCALE, 2)

        # Draw clean WL-like target templates from interior galaxies (r in [20, 24.3])
        mags_r = 22.5 - 2.5 * np.log10(np.maximum(t["flux_r"].astype(np.float64), 1e-30))
        pool = np.flatnonzero(is_gal & (mags_r > 20.0) & (mags_r < 24.3) & (t["hlr"] > 0.15) & (t["hlr"] < 1.2))
        draw_i = rng_b.choice(pool, size=n_pairs_per_tile, replace=True)

        bx = np.repeat(bx_p, 2)
        by = np.repeat(by_p, 2)
        b_ix = np.rint(bx).astype(np.int64)
        b_iy = np.rint(by).astype(np.int64)
        dx_t = (bx - b_ix).astype(np.float64)
        dy_t = (by - b_iy).astype(np.float64)
        sx_t = (half + dx_t).astype(np.float32)
        sy_t = (half + dy_t).astype(np.float32)

        t_disc = np.repeat(bg_disc[draw_i], 2)
        t_bulge = np.repeat(bg_bulge[draw_i], 2)
        t_hlr = np.repeat(bg_hlr[draw_i], 2)
        t_bhlr = np.repeat(bg_bhlr[draw_i], 2)
        t_e1 = np.empty(2 * n_pairs_per_tile, dtype=np.float64)
        t_e2 = np.empty(2 * n_pairs_per_tile, dtype=np.float64)
        t_e1[0::2] = bg_e1[draw_i]
        t_e2[0::2] = bg_e2[draw_i]
        t_e1[1::2] = -bg_e1[draw_i]
        t_e2[1::2] = -bg_e2[draw_i]

        n_inj = 2 * n_pairs_per_tile

        def _cut(im: np.ndarray) -> np.ndarray:
            out = np.empty((n_inj, SP_STAMP_SIZE, SP_STAMP_SIZE), dtype=np.float32)
            for i in range(n_inj):
                out[i] = im[b_iy[i] - half : b_iy[i] + half + 1, b_ix[i] - half : b_ix[i] + half + 1]
            return out

        # Exact co-moving white sky noise on each injection stamp (same noise for +g and -g!)
        sky_st = (rng_b.standard_normal((n_inj, SP_STAMP_SIZE, SP_STAMP_SIZE)) * sigma_pix).astype(np.float32)
        mcal_st = (rng_b.standard_normal((n_inj, SP_STAMP_SIZE, SP_STAMP_SIZE)) * sigma_pix).astype(np.float64)
        fill_st = (rng_b.standard_normal((n_inj, SP_STAMP_SIZE, SP_STAMP_SIZE)) * sigma_pix).astype(np.float32)

        st_bg0 = _cut(bg_img_0) + sky_st
        st_sp = _cut(bg_img_sp) + sky_st
        st_sm = _cut(bg_img_sm) + sky_st

        # Local shape + position reshear of neighbours around each injection site (for r_max=24 and 36 px)
        def _make_local_pos_stamps(r_max_px: float):
            nbr_lists = tree_all.query_ball_point(np.c_[bx_p, by_p], r=r_max_px)
            u_l, j_l = [], []
            dx0_l, dy0_l, dxp_l, dyp_l, dxm_l, dym_l = [], [], [], [], [], []
            for u, nlist in enumerate(nbr_lists):
                ix_u = int(b_ix[2 * u])
                iy_u = int(b_iy[2 * u])
                tx = float(bx_p[u] - ix_u)  # target offset from stamp center
                ty = float(by_p[u] - iy_u)
                for j in nlist:
                    if not bg_is_gal[j]:
                        continue
                    nx0 = float(bg_x[j] - ix_u)
                    ny0 = float(bg_y[j] - iy_u)
                    ddx = nx0 - tx
                    ddy = ny0 - ty
                    u_l.append(u)
                    j_l.append(j)
                    dx0_l.append(nx0)
                    dy0_l.append(ny0)
                    dxp_l.append(tx + fac * (1.0 + SHEAR_STEP) * ddx)
                    dyp_l.append(ty + fac * (1.0 - SHEAR_STEP) * ddy)
                    dxm_l.append(tx + fac * (1.0 - SHEAR_STEP) * ddx)
                    dym_l.append(ty + fac * (1.0 + SHEAR_STEP) * ddy)

            st_p = st_bg0.copy()
            st_m = st_bg0.copy()
            if j_l:
                ja = np.asarray(j_l, dtype=np.int64)
                ua = np.asarray(u_l, dtype=np.int64)
                ng1_p, ng2_p = _compose_reduced_shear(bg_e1[ja], bg_e2[ja], np.full(len(ja), +SHEAR_STEP), np.zeros(len(ja)))
                ng1_m, ng2_m = _compose_reduced_shear(bg_e1[ja], bg_e2[ja], np.full(len(ja), -SHEAR_STEP), np.zeros(len(ja)))
                m0 = _render_stamp_batch_bdf(bg_disc[ja], bg_bulge[ja], bg_hlr[ja], bg_bhlr[ja], bg_e1[ja], bg_e2[ja], np.asarray(dx0_l), np.asarray(dy0_l), psf_k)
                mp = _render_stamp_batch_bdf(bg_disc[ja], bg_bulge[ja], bg_hlr[ja], bg_bhlr[ja], ng1_p, ng2_p, np.asarray(dxp_l), np.asarray(dyp_l), psf_k)
                mm = _render_stamp_batch_bdf(bg_disc[ja], bg_bulge[ja], bg_hlr[ja], bg_bhlr[ja], ng1_m, ng2_m, np.asarray(dxm_l), np.asarray(dym_l), psf_k)
                dp = (mp - m0).astype(np.float32)
                dm = (mm - m0).astype(np.float32)
                for k in range(len(ua)):
                    u = int(ua[k])
                    st_p[2 * u] += dp[k]
                    st_p[2 * u + 1] += dp[k]
                    st_m[2 * u] += dm[k]
                    st_m[2 * u + 1] += dm[k]
            return st_p, st_m

        st_pos24_p, st_pos24_m = _make_local_pos_stamps(24.0)
        st_pos36_p, st_pos36_m = _make_local_pos_stamps(36.0)

        # Build frozen mask (unmoved positions, cb248b9 exact) AND following masks (+g, -g moved positions!)
        nbr_mask_lists = tree_all.query_ball_point(np.c_[bx, by], r=36.0)
        nbr_xy_0 = []
        nbr_xy_p = []
        nbr_xy_m = []
        for i, nlist in enumerate(nbr_mask_lists):
            if len(nlist) == 0:
                empty = np.empty(0, dtype=np.float64)
                nbr_xy_0.append((empty, empty, empty))
                nbr_xy_p.append((empty, empty, empty))
                nbr_xy_m.append((empty, empty, empty))
                continue
            nl = np.asarray(nlist, dtype=np.int64)
            sx0 = bg_x[nl] - (b_ix[i] - half)
            sy0 = bg_y[nl] - (b_iy[i] - half)
            fr = bg_fr[nl]
            ddx = sx0 - float(sx_t[i])
            ddy = sy0 - float(sy_t[i])
            gal_n = bg_is_gal[nl]
            sxp = np.where(gal_n, float(sx_t[i]) + fac * (1.0 + SHEAR_STEP) * ddx, sx0)
            syp = np.where(gal_n, float(sy_t[i]) + fac * (1.0 - SHEAR_STEP) * ddy, sy0)
            sxm = np.where(gal_n, float(sx_t[i]) + fac * (1.0 - SHEAR_STEP) * ddx, sx0)
            sym = np.where(gal_n, float(sy_t[i]) + fac * (1.0 + SHEAR_STEP) * ddy, sy0)
            nbr_xy_0.append((sx0, sy0, fr))
            nbr_xy_p.append((sxp, syp, fr))
            nbr_xy_m.append((sxm, sym, fr))

        ub_frozen = _build_noisefill_masks_cb248b9(SP_STAMP_SIZE, sx_t, sy_t, nbr_xy_0)
        ub_fol_p = _build_noisefill_masks_cb248b9(SP_STAMP_SIZE, sx_t, sy_t, nbr_xy_p)
        ub_fol_m = _build_noisefill_masks_cb248b9(SP_STAMP_SIZE, sx_t, sy_t, nbr_xy_m)
        ub_none = np.zeros_like(ub_frozen)

        # Render clean sheared injected targets
        tg1_p, tg2_p = _compose_reduced_shear(t_e1, t_e2, np.full(n_inj, +SHEAR_STEP), np.zeros(n_inj))
        tg1_m, tg2_m = _compose_reduced_shear(t_e1, t_e2, np.full(n_inj, -SHEAR_STEP), np.zeros(n_inj))
        inj_p = _render_stamp_batch_bdf(t_disc, t_bulge, t_hlr, t_bhlr, tg1_p, tg2_p, dx_t, dy_t, psf_k)
        inj_m = _render_stamp_batch_bdf(t_disc, t_bulge, t_hlr, t_bhlr, tg1_m, tg2_m, dx_t, dy_t, psf_k)

        w_base = np.full((SP_STAMP_SIZE, SP_STAMP_SIZE), 1.0 / (sigma_pix * sigma_pix), dtype=np.float64)
        offs = np.column_stack([dy_t, dx_t]).astype(np.float64)

        def _run_mcal_pair(bg_p, bg_m, mask_p, mask_m):
            def _one(im_src, msk):
                img_f = np.where(msk, fill_st, im_src).astype(np.float64)
                objs = [
                    {
                        "image": img_f[i : i + 1],
                        "weight": np.where(msk[i], 0.0, w_base)[None, :, :],
                        "noise": mcal_st[i : i + 1],
                        "psf": psf_51[None, :, :],
                        "jac": jac,
                        "offset": offs[i : i + 1],
                        "psf_offset": psf_off,
                    }
                    for i in range(n_inj)
                ]
                res = engine.run(objs, [PIXEL_SCALE] * n_inj)
                return unpack_jax_results(n_inj, list(range(n_inj)), res)

            return _one(bg_p + inj_p, mask_p), _one(bg_m + inj_m, mask_m)

        arm_configs = {
            "std_balrog": (st_bg0, st_bg0, ub_frozen, ub_frozen),
            "rs_shape": (st_sp, st_sm, ub_frozen, ub_frozen),
            "rs_shape_pos_frozen_r24": (st_pos24_p, st_pos24_m, ub_frozen, ub_frozen),
            "rs_shape_pos_follow_r24": (st_pos24_p, st_pos24_m, ub_fol_p, ub_fol_m),
            "rs_shape_pos_nomask_r24": (st_pos24_p, st_pos24_m, ub_none, ub_none),
            "rs_shape_pos_follow_r36": (st_pos36_p, st_pos36_m, ub_fol_p, ub_fol_m),
        }
        for ak, (bp, bm, mp_m, mm_m) in arm_configs.items():
            mp, mm = _run_mcal_pair(bp, bm, mp_m, mm_m)
            tile_meas[ak].append({"p": mp, "m": mm, "r_near": r_near_arcsec})

        if (ti + 1) % 4 == 0 or ti == 0:
            print(f"  [1B] tile {ti + 1:2d}/{n_tiles} done ({time.perf_counter() - t0:5.1f}s)", flush=True)

    # Score all 6 arms with delete-one-tile jackknife, both m_shear (fixed sel_p & sel_m) and m_full (R_joint)
    def _sel(d: dict[str, np.ndarray], v: int) -> np.ndarray:
        g_v = d["g"][:, v, :]
        T_v = d["T"][:, v]
        s_v = d["s2n"][:, v]
        tp = np.maximum(d["T_psf_reconv"], 1e-6)
        return (
            (d["mcal_flags"] == 0)
            & np.isfinite(g_v[:, 0])
            & np.isfinite(d["R11"])
            & (s_v > 10.0)
            & ((T_v / tp) > 0.4)
            & (T_v < 10.0)
            & (np.hypot(g_v[:, 0], g_v[:, 1]) < 0.99)
        )

    def _tile_suff_1b(item: dict[str, Any], r_mask_fn) -> np.ndarray:
        p, m, rn = item["p"], item["m"], item["r_near"]
        rm = r_mask_fn(rn)
        sp = _sel(p, 0) & rm
        sm = _sel(m, 0) & rm
        sp1p = _sel(p, 1) & rm
        sp1m = _sel(p, 2) & rm
        sm1p = _sel(m, 1) & rm
        sm1m = _sel(m, 2) & rm
        sb = sp & sm
        return np.array(
            [
                float(np.sum(p["g"][sp, 0, 0])),
                float(np.sum(sp)),
                float(np.sum(m["g"][sm, 0, 0])),
                float(np.sum(sm)),
                float(np.sum(p["R11"][sp])),
                float(np.sum(m["R11"][sm])),
                float(np.sum(p["g"][sp1p, 0, 0])),
                float(np.sum(sp1p)),
                float(np.sum(p["g"][sp1m, 0, 0])),
                float(np.sum(sp1m)),
                float(np.sum(m["g"][sm1p, 0, 0])),
                float(np.sum(sm1p)),
                float(np.sum(m["g"][sm1m, 0, 0])),
                float(np.sum(sm1m)),
                float(np.sum((p["g"][sb, 0, 0] - m["g"][sb, 0, 0]) / (2.0 * SHEAR_STEP))),
                float(np.sum(0.5 * (p["R11"][sb] + m["R11"][sb]))),
                float(np.sum(sb)),
            ],
            dtype=np.float64,
        )

    def _eval_s(s: np.ndarray) -> tuple[float, float]:
        n_p, n_m = s[1], s[3]
        if n_p < 2 or n_m < 2:
            return np.nan, np.nan
        de = (s[0] / n_p - s[2] / n_m) / (2.0 * SHEAR_STEP)
        rg = 0.5 * (s[4] / n_p + s[5] / n_m)
        rsp = (s[6] / s[7] - s[8] / s[9]) / (2.0 * MCAL_STEP) if (s[7] >= 2 and s[9] >= 2) else 0.0
        rsm = (s[10] / s[11] - s[12] / s[13]) / (2.0 * MCAL_STEP) if (s[11] >= 2 and s[13] >= 2) else 0.0
        rs = 0.5 * (rsp + rsm)
        m_full = de / (rg + rs) - 1.0 if abs(rg + rs) > 1e-12 else np.nan
        m_sh = s[14] / s[15] - 1.0 if abs(s[15]) > 1e-12 else np.nan
        return float(m_full), float(m_sh)

    def _jk(arr: list[float]) -> float:
        a = np.asarray([v for v in arr if np.isfinite(v)])
        return float(math.sqrt((len(a) - 1) / len(a) * np.sum((a - np.mean(a)) ** 2))) if len(a) >= 2 else float("nan")

    splits = {
        "all": lambda r: np.ones(len(r), dtype=bool),
        "close_lt_1p5": lambda r: r < 1.5,
        "isolated_ge_1p5": lambda r: r >= 1.5,
    }
    out_1b: dict[str, Any] = {
        "n_tiles": n_tiles,
        "n_inj_total": 2 * n_tiles * n_pairs_per_tile,
        "wall_sec": round(time.perf_counter() - t0, 2),
        "arms": {},
        "paired_vs_rs_shape": {},
    }

    suff_cache: dict[tuple[str, str], np.ndarray] = {}
    for ak in arm_keys:
        out_1b["arms"][ak] = {}
        for sk, sfn in splits.items():
            mat = np.stack([_tile_suff_1b(it, sfn) for it in tile_meas[ak]])
            suff_cache[(ak, sk)] = mat
            tot = mat.sum(axis=0)
            mf, ms = _eval_s(tot)
            jk_f = [_eval_s(tot - mat[i])[0] for i in range(n_tiles)]
            jk_s = [_eval_s(tot - mat[i])[1] for i in range(n_tiles)]
            out_1b["arms"][ak][sk] = {
                "n_both": int(tot[16]),
                "m_shear_e3": round(ms * 1e3, 2),
                "m_shear_err_e3": round(_jk(jk_s) * 1e3, 2),
                "m_full_e3": round(mf * 1e3, 2),
                "m_full_err_e3": round(_jk(jk_f) * 1e3, 2),
            }

    for ak in arm_keys:
        if ak == "rs_shape":
            continue
        out_1b["paired_vs_rs_shape"][ak] = {}
        for sk in splits:
            ma = suff_cache[(ak, sk)]
            mb = suff_cache[("rs_shape", sk)]
            ta, tb = ma.sum(axis=0), mb.sum(axis=0)
            fa, sa = _eval_s(ta)
            fb, sb = _eval_s(tb)
            jk_df = [_eval_s(ta - ma[i])[0] - _eval_s(tb - mb[i])[0] for i in range(n_tiles)]
            jk_ds = [_eval_s(ta - ma[i])[1] - _eval_s(tb - mb[i])[1] for i in range(n_tiles)]
            out_1b["paired_vs_rs_shape"][ak][sk] = {
                "dm_shear_e3": round((sa - sb) * 1e3, 2),
                "dm_shear_err_e3": round(_jk(jk_ds) * 1e3, 2),
                "dm_full_e3": round((fa - fb) * 1e3, 2),
                "dm_full_err_e3": round(_jk(jk_df) * 1e3, 2),
            }

    print("\n  [1B SUMMARY — Unclustered Poisson Sky (True Δm_pos == 0)]", flush=True)
    for ak in arm_keys:
        a = out_1b["arms"][ak]["all"]
        c = out_1b["arms"][ak]["close_lt_1p5"]
        iso = out_1b["arms"][ak]["isolated_ge_1p5"]
        d = out_1b["paired_vs_rs_shape"].get(ak, {}).get("all", {})
        print(
            f"  {ak:26s} | m_sh={a['m_shear_e3']:+6.2f}±{a['m_shear_err_e3']:4.2f} "
            f"(d={d.get('dm_shear_e3', 0.0):+6.2f}±{d.get('dm_shear_err_e3', 0.0):4.2f}) "
            f"| m_full={a['m_full_e3']:+6.2f}±{a['m_full_err_e3']:4.2f} "
            f"(d={d.get('dm_full_e3', 0.0):+6.2f}±{d.get('dm_full_err_e3', 0.0):4.2f}) "
            f"| close={c['m_shear_e3']:+6.1f} iso={iso['m_shear_e3']:+6.1f}",
            flush=True,
        )
    return out_1b


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: Unclustered Poisson null test & +34e-3 audit")
    parser.add_argument("--n-tiles", type=int, default=16)
    parser.add_argument("--n-indep-tiles", type=int, default=8)
    parser.add_argument("--n-balrog-pairs", type=int, default=500)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/scratch/cdaley/pos-shear-cal/results/step1_unclustered_null.json"),
    )
    args = parser.parse_args()

    print(f"JAX devices: {jax.devices()}", flush=True)
    t_start = time.perf_counter()
    results: dict[str, Any] = {
        "meta": {
            "n_tiles": args.n_tiles,
            "shear_step": SHEAR_STEP,
            "shapepipe_ref": "v2.1.0-rc.2 (0bb1c1ca)",
            "metacal_noise": "fusion",
            "cuts": "S/N > 10, T/T_PSF > 0.4, T < 10, |g| < 1, R_joint = R_g + R_S",
            "devices": [str(d) for d in jax.devices()],
        }
    }
    results["startup_checks"] = run_startup_checks()
    _save_json(args.out, results)

    exp1a, tile_assets = run_exp1a_poisson_null(
        n_tiles=args.n_tiles, n_indep_noise_tiles=args.n_indep_tiles
    )
    results["exp1a_poisson_null"] = exp1a
    _save_json(args.out, results)

    results["exp1b_cb248b9_34e3_audit"] = run_exp1b_reshear_34e3_audit(
        tile_assets, n_pairs_per_tile=args.n_balrog_pairs
    )
    results["meta"]["total_wall_sec"] = round(time.perf_counter() - t_start, 2)
    _save_json(args.out, results)
    print(f"\nDONE Step 1 in {results['meta']['total_wall_sec']:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
