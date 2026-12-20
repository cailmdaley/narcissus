"""Paired pos+shape vs shape-only calibration runner (Step 1C tight Poisson null & Step 2 40-tile SKiLLS).

Runs large 4096x4096 padded tiles (white-noise exposures, UNIONS r-band density ~9.5 WL/arcmin^2)
through REAL ShapePipe v2.1.0-rc.2 (SExtractor 2.25.0 + GPU JaxEngine FusionFilter,
T/T_PSF > 0.4, S/N > 10, T < 10, |g| < 1, R_joint = R_g + R_S) on identical paired seeds
for BOTH ``shape-only`` and ``pos+shape`` with antithetic ±N white noise + rot90 + g1/g2 arms.

Supports shardable per-tile NPZ checkpointing (``--tile-start`` / ``--tile-end``) and
``--merge-only`` aggregation across all tiles for fast multi-GPU completion.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import jax
import numpy as np
from scipy.spatial import cKDTree

from narcissus.images.sampling import make_multiband_paired_arms

from pos_shear_common import (
    DEFAULT_SIF,
    DEFAULT_SP_DIR,
    PIXEL_SCALE,
    SP_DILATE_NEIGHBOUR,
    UNIONS_DARK_RC2_TOMO_EDGES,
    add_white_noise_antithetic,
    make_r_band_conditions,
    package_det_catalog,
    render_r_noiseless,
    run_sextractor_v210_batch,
    run_sp_jax_on_det,
    sample_padded_tile,
    score_paired_arms,
)

BASE_ARMS: tuple[str, ...] = ("1p", "1m", "2p", "2m", "1p_rot90", "1m_rot90", "2p_rot90", "2m_rot90")


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def _measure_w_theta(x_px: np.ndarray, y_px: np.ndarray, nx: int, ny: int, bins_arcsec: np.ndarray) -> np.ndarray:
    """Measure DD/RR - 1 excess pair correlation w(theta) on interior sources."""
    in_b = (x_px >= 100) & (x_px < nx - 100) & (y_px >= 100) & (y_px < ny - 100)
    xy = np.column_stack([x_px[in_b], y_px[in_b]]) * PIXEL_SCALE
    n = len(xy)
    if n < 10:
        return np.full(len(bins_arcsec) - 1, np.nan)
    area = ((nx - 200) * PIXEL_SCALE) * ((ny - 200) * PIXEL_SCALE)
    dens = n / area
    tree = cKDTree(xy)
    counts_cum = np.array([tree.count_neighbors(tree, float(r)) - n for r in bins_arcsec], dtype=np.float64)
    dd = np.diff(counts_cum)
    rr = n * dens * np.pi * np.diff(bins_arcsec**2)
    return dd / np.maximum(rr, 1e-12) - 1.0


def _save_tile_npz(
    path: Path,
    rec_pos: dict[str, dict[str, np.ndarray]],
    rec_shp: dict[str, dict[str, np.ndarray]],
    meta: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flat: dict[str, Any] = {"__meta_json__": np.array(json.dumps(meta))}
    for mode, rec in (("pos", rec_pos), ("shp", rec_shp)):
        for ak, d in rec.items():
            for ck, arr in d.items():
                flat[f"{mode}__{ak}__{ck}"] = arr
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **flat)
    tmp.replace(path)


def _load_tile_npz(
    path: Path,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["__meta_json__"]))
    rec_pos: dict[str, dict[str, np.ndarray]] = {}
    rec_shp: dict[str, dict[str, np.ndarray]] = {}
    for k in z.files:
        if k == "__meta_json__":
            continue
        mode, ak, ck = k.split("__", 2)
        target = rec_pos if mode == "pos" else rec_shp
        target.setdefault(ak, {})[ck] = z[k]
    return rec_pos, rec_shp, meta


def run_tile_shard(
    *,
    tile_start: int,
    tile_end: int,
    cache_dir: Path,
    nx: int = 4096,
    pad_px: int = 192,
    dg: float = 0.04,
    gal_density: float = 24.0,
    mag_max: float = 24.5,
    cluster_mode: str = "powerlaw_skills",
    cluster_pair_fraction: float = 0.11,
    include_faint_bg: bool = True,
    faint_bg_density: float = 60.0,
    fixed_seeing: float | None = None,
    seed_offset: int = 6200,
    sif_path: Path = DEFAULT_SIF,
    sp_dir: Path = DEFAULT_SP_DIR,
) -> None:
    """Run tiles ``[tile_start, tile_end)`` and checkpoint each tile as compressed NPZ."""
    print(
        f"\n=== SHARD [{tile_start}, {tile_end}) | {nx}x{nx} (pad={pad_px}) | dg={dg} | "
        f"mode={cluster_mode} f_pair={cluster_pair_fraction} | gd={gal_density} r<{mag_max} | "
        f"faint_bg={include_faint_bg} ({faint_bg_density}) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    w_bins = np.array([0.25, 0.5, 1.0, 1.5, 2.5, 4.0, 8.0], dtype=np.float64)

    for ti in range(tile_start, tile_end):
        out_npz = cache_dir / f"tile_{ti:03d}.npz"
        if out_npz.exists():
            print(f"  [tile {ti:02d}] cached -> {out_npz.name}", flush=True)
            continue

        t_tile = time.perf_counter()
        sd = seed_offset + ti
        tid = f"210.{sd % 1000:03d}"
        if fixed_seeing is not None:
            seeing_r = float(fixed_seeing)
        else:
            rng_see = np.random.default_rng(51000 + ti)
            seeing_r = float(np.clip(rng_see.normal(0.69, 0.06), 0.55, 0.85))
        psf_g1 = 0.015 if (ti % 2 == 0) else -0.015
        psf_g2 = -0.010 if (ti % 2 == 0) else 0.010

        cat = sample_padded_tile(
            tile_id=tid,
            nx=nx,
            ny=nx,
            pad_px=pad_px,
            seed=sd,
            gal_density_arcmin2=gal_density,
            star_density_arcmin2=1.8,
            cluster_mode=cluster_mode,
            cluster_pair_fraction=cluster_pair_fraction,
            powerlaw_gamma=0.8,
            powerlaw_r_range_arcsec=(0.25, 8.0),
            same_z_pair_frac=0.85,
            mag_r_range=(18.5, mag_max),
            include_faint_bg=include_faint_bg,
            faint_bg_density_arcmin2=faint_bg_density,
            bulge_disc=True,
        )

        is_prim_gal = (~cat.is_faint_bg) & (cat.truth["object_type"] == 0)
        in_i = is_prim_gal & (cat.x_px >= 100) & (cat.x_px < nx - 100) & (cat.y_px >= 100) & (cat.y_px < nx - 100)
        close_frac_1p5 = float(np.mean(cat.r_near_arcsec[in_i] < 1.5))
        close_frac_1p0 = float(np.mean(cat.r_near_arcsec[in_i] < 1.0))
        w_theta = _measure_w_theta(cat.x_px[is_prim_gal], cat.y_px[is_prim_gal], nx, nx, w_bins)

        _, psf_s, sigma_pix = make_r_band_conditions(
            tile_id=tid, seeing_r=seeing_r, psf_g1_r=psf_g1, psf_g2_r=psf_g2
        )
        wht = np.full((nx, nx), 1.0 / (sigma_pix * sigma_pix), dtype=np.float32)

        rng_n = np.random.default_rng(74000 + sd)
        sky_u = rng_n.standard_normal((nx, nx))
        shot_u = rng_n.standard_normal((nx, nx))

        arms_shp = make_multiband_paired_arms(
            cat, dg=dg, include_g2=True, include_rot90=True, shear_positions=False, shear_faint_bg=True
        )
        arms_pos = make_multiband_paired_arms(
            cat, dg=dg, include_g2=True, include_rot90=True, shear_positions=True, shear_faint_bg=True
        )

        def _process(arms_map):
            frames: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            frame_meta: dict[str, tuple[Any, float]] = {}
            for an in BASE_ARMS:
                sig = render_r_noiseless(arms_map[an], psf_s)
                for sgn, s_lbl in ((+1.0, "pN"), (-1.0, "mN")):
                    key = f"{an}_{s_lbl}"
                    frames[key] = (add_white_noise_antithetic(sig, sigma_pix, sky_u, shot_u, noise_sign=sgn), wht)
                    frame_meta[key] = (arms_map[an], sgn)
            sex_out = run_sextractor_v210_batch(
                frames, sif_path=sif_path, sp_dir=sp_dir, border_px=16, max_concurrent=8
            )
            rec: dict[str, dict[str, np.ndarray]] = {}
            for key, (img, _) in frames.items():
                cat_a, sgn = frame_meta[key]
                sex = sex_out[key]
                img_sub = (img - sex["bkg"]).astype(np.float64)
                sp_m = run_sp_jax_on_det(
                    img_sub, wht, sex["seg"], psf_s, sex["x0"], sex["y0"], sex["number"],
                    metacal_noise="fusion", dilate_neighbour=SP_DILATE_NEIGHBOUR,
                    tile_seed=sd, noise_sign=sgn, sp_dir=sp_dir,
                )
                rec[key] = package_det_catalog(cat_a, sex, sp_m, interior_margin_px=100)
            return rec

        rec_shp = _process(arms_shp)
        rec_pos = _process(arms_pos)
        meta = {
            "tile_idx": ti,
            "tile_id": tid,
            "seed": sd,
            "nx": nx,
            "dg": dg,
            "cluster_mode": cluster_mode,
            "cluster_pair_fraction": cluster_pair_fraction,
            "seeing_r": round(seeing_r, 4),
            "close_frac_1p5": round(close_frac_1p5, 5),
            "close_frac_1p0": round(close_frac_1p0, 5),
            "w_bins_arcsec": w_bins.tolist(),
            "w_theta": [round(float(x), 4) if np.isfinite(x) else None for x in w_theta],
            "wall_sec": round(time.perf_counter() - t_tile, 2),
        }
        _save_tile_npz(out_npz, rec_pos, rec_shp, meta)
        print(
            f"  [tile {ti:02d}] seeing={seeing_r:.3f}\" r<1.5={close_frac_1p5*100:.2f}% "
            f"wall={meta['wall_sec']:.1f}s (total {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )


def merge_and_score_all(cache_dir: Path, n_tiles: int, out_json: Path, dg: float) -> dict[str, Any]:
    """Load all cached tile NPZs and compute full paired jackknife summaries (unweighted & DES-weighted)."""
    recs_pos, recs_shp, metas = [], [], []
    for ti in range(n_tiles):
        p = cache_dir / f"tile_{ti:03d}.npz"
        if not p.exists():
            raise FileNotFoundError(f"Missing tile checkpoint: {p}")
        rp, rs, m = _load_tile_npz(p)
        recs_pos.append(rp)
        recs_shp.append(rs)
        metas.append(m)

    seeings = np.array([m["seeing_r"] for m in metas])
    close15 = np.array([m["close_frac_1p5"] for m in metas])
    close10 = np.array([m["close_frac_1p0"] for m in metas])
    w_arr = np.array([[x if x is not None else np.nan for x in m["w_theta"]] for m in metas])

    def _gal(d):
        return d["has_truth"] & (d["object_type"] == 0)

    def _tratio(d):
        return d["T"][:, 0] / np.maximum(d["T_psf_reconv"], 1e-6)

    def _both_weights(extra_fn=None) -> dict[str, Any]:
        return {
            "unweighted": score_paired_arms(recs_pos, recs_shp, dg=dg, extra_fn=extra_fn, weighted=False),
            "des_weighted": score_paired_arms(recs_pos, recs_shp, dg=dg, extra_fn=extra_fn, weighted=True),
        }

    tomo_bins = {}
    edges = UNIONS_DARK_RC2_TOMO_EDGES
    for b in range(len(edges) - 1):
        zlo, zhi = float(edges[b]), float(edges[b + 1])
        tomo_bins[f"B{b+1}_{zlo:.2f}_{zhi:.2f}"] = _both_weights(
            lambda d, a=zlo, c=zhi: _gal(d) & (d["z_true"] >= a) & (d["z_true"] < c)
        )
    tomo_bins["z_ge_1.20"] = _both_weights(lambda d: _gal(d) & (d["z_true"] >= 1.20))

    low_see_idx = [i for i, s in enumerate(seeings) if s < 0.69]
    hi_see_idx = [i for i, s in enumerate(seeings) if s >= 0.69]
    seeing_split = {}
    if len(low_see_idx) >= 2 and len(hi_see_idx) >= 2:
        seeing_split["fwhm_lt_0p69"] = score_paired_arms(
            [recs_pos[i] for i in low_see_idx], [recs_shp[i] for i in low_see_idx], dg=dg, weighted=True
        )
        seeing_split["fwhm_ge_0p69"] = score_paired_arms(
            [recs_pos[i] for i in hi_see_idx], [recs_shp[i] for i in hi_see_idx], dg=dg, weighted=True
        )

    summary: dict[str, Any] = {
        "meta": {
            "n_tiles": n_tiles,
            "nx": metas[0].get("nx", 4096),
            "shear_step": dg,
            "cluster_mode": metas[0].get("cluster_mode"),
            "cluster_pair_fraction": metas[0].get("cluster_pair_fraction"),
            "shapepipe_ref": "v2.1.0-rc.2 (0bb1c1ca)",
            "metacal_noise": "fusion",
            "cuts": "S/N > 10, T/T_PSF > 0.4, T < 10, |g| < 1, R_joint = R_g + R_S",
            "median_seeing_arcsec": round(float(np.median(seeings)), 4),
            "seeing_p05_p95_arcsec": [round(float(x), 4) for x in np.percentile(seeings, [5, 95])],
            "true_close_lt_1p5_mean": round(float(np.mean(close15)), 4),
            "true_close_lt_1p0_mean": round(float(np.mean(close10)), 4),
            "w_bins_arcsec": metas[0]["w_bins_arcsec"],
            "w_theta_mean": [round(float(x), 4) for x in np.nanmean(w_arr, axis=0)],
            "w_theta_err": [round(float(x), 4) for x in np.nanstd(w_arr, axis=0) / math.sqrt(n_tiles)],
        },
        "global": {
            "all_det_Rjoint": score_paired_arms(recs_pos, recs_shp, dg=dg, weighted=False),
            "all_det_Rjoint_des_weighted": score_paired_arms(recs_pos, recs_shp, dg=dg, weighted=True),
            "all_det_single_pN_no_antithetic": score_paired_arms(
                recs_pos, recs_shp, dg=dg, suffixes=("_pN", "_rot90_pN"), weighted=False
            ),
            "matched_true_gals_Rjoint": score_paired_arms(recs_pos, recs_shp, dg=dg, extra_fn=_gal, weighted=False),
            "matched_true_gals_des_weighted": score_paired_arms(recs_pos, recs_shp, dg=dg, extra_fn=_gal, weighted=True),
        },
        "tomographic_bins": tomo_bins,
        "separation_pre_shear": {
            "r_lt_1p0": _both_weights(lambda d: _gal(d) & (d["r_near_pre"] < 1.0)),
            "r_1p0_1p5": _both_weights(lambda d: _gal(d) & (d["r_near_pre"] >= 1.0) & (d["r_near_pre"] < 1.5)),
            "r_lt_1p5": _both_weights(lambda d: _gal(d) & (d["r_near_pre"] < 1.5)),
            "r_ge_1p5": _both_weights(lambda d: _gal(d) & (d["r_near_pre"] >= 1.5)),
            "r_1p5_3p0": _both_weights(lambda d: _gal(d) & (d["r_near_pre"] >= 1.5) & (d["r_near_pre"] < 3.0)),
            "r_ge_3p0": _both_weights(lambda d: _gal(d) & (d["r_near_pre"] >= 3.0)),
        },
        "separation_post_shear": {
            "r_lt_1p5": _both_weights(lambda d: _gal(d) & (d["r_near_post"] < 1.5)),
            "r_ge_1p5": _both_weights(lambda d: _gal(d) & (d["r_near_post"] >= 1.5)),
            "r_ge_3p0": _both_weights(lambda d: _gal(d) & (d["r_near_post"] >= 3.0)),
        },
        "magnitude_r": {
            "r_lt_22p5": _both_weights(lambda d: _gal(d) & (d["mag_true_r"] < 22.5)),
            "r_22p5_23p5": _both_weights(lambda d: _gal(d) & (d["mag_true_r"] >= 22.5) & (d["mag_true_r"] < 23.5)),
            "r_ge_23p5": _both_weights(lambda d: _gal(d) & (d["mag_true_r"] >= 23.5)),
        },
        "size_hlr_arcsec": {
            "hlr_lt_0p30": _both_weights(lambda d: _gal(d) & (d["hlr_true"] < 0.30)),
            "hlr_0p30_0p50": _both_weights(lambda d: _gal(d) & (d["hlr_true"] >= 0.30) & (d["hlr_true"] < 0.50)),
            "hlr_ge_0p50": _both_weights(lambda d: _gal(d) & (d["hlr_true"] >= 0.50)),
        },
        "size_T_over_Tpsf": {
            "Tr_0p4_1p0": _both_weights(lambda d: (_tratio(d) >= 0.4) & (_tratio(d) < 1.0)),
            "Tr_1p0_2p0": _both_weights(lambda d: (_tratio(d) >= 1.0) & (_tratio(d) < 2.0)),
            "Tr_ge_2p0": _both_weights(lambda d: _tratio(d) >= 2.0),
        },
        "seeing_split": seeing_split,
    }
    _save_json(out_json, summary)

    gu = summary["global"]["all_det_Rjoint"]
    gw = summary["global"]["all_det_Rjoint_des_weighted"]
    print(f"\n=== FINAL MERGED SUMMARY ({n_tiles} tiles, mode={summary['meta']['cluster_mode']}) ===", flush=True)
    print(f"  True r_near < 1.5\": {summary['meta']['true_close_lt_1p5_mean']*100:.2f}% | w(theta): {summary['meta']['w_theta_mean']}", flush=True)
    print(
        f"  GLOBAL unweighted:   m_shp={gu['m_shp_e3']:+6.2f}±{gu['m_shp_err_e3']:4.2f}  "
        f"m_pos={gu['m_pos_e3']:+6.2f}±{gu['m_pos_err_e3']:4.2f}  "
        f"Δm_pos={gu['dm_pos_e3']:+6.2f}±{gu['dm_pos_err_e3']:4.2f} ({gu['dm_pos_sigma']}σ)",
        flush=True,
    )
    print(
        f"  GLOBAL DES-weighted: m_shp={gw['m_shp_e3']:+6.2f}±{gw['m_shp_err_e3']:4.2f}  "
        f"m_pos={gw['m_pos_e3']:+6.2f}±{gw['m_pos_err_e3']:4.2f}  "
        f"Δm_pos={gw['dm_pos_e3']:+6.2f}±{gw['dm_pos_err_e3']:4.2f} ({gw['dm_pos_sigma']}σ)",
        flush=True,
    )
    for bk, bv in summary["tomographic_bins"].items():
        w = bv["des_weighted"]
        print(
            f"  [DES-wt] {bk:16s}: m_shp={w['m_shp_e3']:+6.2f}±{w['m_shp_err_e3']:4.2f}  "
            f"m_pos={w['m_pos_e3']:+6.2f}±{w['m_pos_err_e3']:4.2f}  "
            f"Δm_pos={w['dm_pos_e3']:+6.2f}±{w['dm_pos_err_e3']:4.2f} ({w['dm_pos_sigma']}σ)",
            flush=True,
        )
    for label, grp in (("pre_shear", summary["separation_pre_shear"]), ("post_shear", summary["separation_post_shear"])):
        for sk, sv in grp.items():
            w = sv["des_weighted"]
            print(
                f"  [{label:10s}] {sk:10s}: m_shp={w['m_shp_e3']:+6.2f}  m_pos={w['m_pos_e3']:+6.2f}  "
                f"Δm_pos={w['dm_pos_e3']:+6.2f}±{w['dm_pos_err_e3']:4.2f} ({w['dm_pos_sigma']}σ)",
                flush=True,
            )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired pos+shape vs shape-only calibration runner")
    parser.add_argument("--tile-start", type=int, default=0)
    parser.add_argument("--tile-end", type=int, default=40)
    parser.add_argument("--n-tiles-total", type=int, default=40)
    parser.add_argument("--nx", type=int, default=4096)
    parser.add_argument("--pad-px", type=int, default=192)
    parser.add_argument("--dg", type=float, default=0.04)
    parser.add_argument("--gal-density", type=float, default=24.0)
    parser.add_argument("--mag-max", type=float, default=24.5)
    parser.add_argument("--cluster-mode", type=str, default="powerlaw_skills")
    parser.add_argument("--f-pair", type=float, default=0.11)
    parser.add_argument("--no-faint-bg", action="store_true")
    parser.add_argument("--faint-bg-density", type=float, default=60.0)
    parser.add_argument("--fixed-seeing", type=float, default=None)
    parser.add_argument("--seed-offset", type=int, default=6200)
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=Path("/scratch/cdaley/pos-shear-cal/step2_tiles"))
    parser.add_argument("--out", type=Path, default=Path("/scratch/cdaley/pos-shear-cal/results/step2_clustered_skills_40t.json"))
    args = parser.parse_args()

    if not args.merge_only:
        print(f"JAX devices: {jax.devices()}", flush=True)
        run_tile_shard(
            tile_start=args.tile_start,
            tile_end=args.tile_end,
            cache_dir=args.cache_dir,
            nx=args.nx,
            pad_px=args.pad_px,
            dg=args.dg,
            gal_density=args.gal_density,
            mag_max=args.mag_max,
            cluster_mode=args.cluster_mode,
            cluster_pair_fraction=args.f_pair,
            include_faint_bg=(not args.no_faint_bg),
            faint_bg_density=args.faint_bg_density,
            fixed_seeing=args.fixed_seeing,
            seed_offset=args.seed_offset,
        )
    if args.merge_only or (args.tile_start == 0 and args.tile_end == args.n_tiles_total):
        merge_and_score_all(args.cache_dir, args.n_tiles_total, args.out, dg=args.dg)


if __name__ == "__main__":
    main()
