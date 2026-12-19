"""Run the reference and oracle Wiener PSF models through every level of `psf.benchmark` with CRN and error bars.

Scores:
- `fit_predict_poly_ccd` (per-CCD degree-2 polynomial, PSFEx-like baseline)
- `fit_predict_fp6_gp8` (`fp6` focal-plane static map + `gp8` cross-CCD GP)
- `OracleWienerFitter(pooled=False)` (single-exposure per-CCD oracle Wiener predictor)
- `OracleWienerFitter(pooled=True)` (cross-exposure + cross-CCD-jitter pooled oracle Wiener predictor)
- Clean-measurement variants (`use_clean_measured=True`, without binary or brighter-fatter
  contamination) to isolate non-Gaussian training-star contamination on `sparse_binaries` and `heldout`.

Across all six progressive difficulty levels (`BENCHMARK_LEVELS`, sharing common random numbers
across levels on each key) plus the disjoint-seed `heldout` pathology level, over `N` independent
keys at real UNIONS 200 s exposure time.

Writes `validation/results/psf_benchmark_ladder.json`.

Run from the repository root:

    OMP_NUM_THREADS=2 python validation/run_psf_benchmark_ladder.py --n-keys 10 --workers 2
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import jax
import numpy as np

from narcissus.images.psf import (
    BENCHMARK_LEVELS,
    HELDOUT_LEVEL,
    OracleWienerFitter,
    evaluate_benchmark_case,
    fit_predict_fp6_gp8,
    fit_predict_poly_ccd,
    fit_predict_psfex_tuned,
    generate_benchmark_ladder_cases,
    paired_difference,
    summarize_evaluations,
)

ALL_LEVELS: tuple[str, ...] = (*BENCHMARK_LEVELS, HELDOUT_LEVEL)


def _pack_eval(res: dict) -> dict:
    return {
        "level": res["level"],
        "heldout_seed": res["heldout_seed"],
        "headline": res["headline"],
        "frames": res["closure"]["frames"],
        "wiener_bound": res["closure"]["wiener_bound"],
        "shrinkage_bias": res["closure"]["shrinkage_bias"],
        "shear_bias": res["closure"]["shear_bias"],
    }


def _run_one_key(args: tuple[int, int, int]) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    key_idx, base_seed, n_photons = args
    t_wall0 = time.perf_counter()
    t_cpu0 = time.process_time()

    base_key = jax.random.key(int(base_seed))
    key = jax.random.fold_in(base_key, int(key_idx))

    cases = generate_benchmark_ladder_cases(
        key,
        levels=ALL_LEVELS,
        n_exp=5,
        nx_ccd=3,
        ny_ccd=2,
        test_per_ccd=18,
        exptime_s=200.0,
        n_photons=int(n_photons),
        stamp_size=37,
        screen_scale_m=0.5,
        max_screen_size_m=512.0,
        kcrit=0.2,
    )

    per_level: dict[str, dict] = {}
    for lv in ALL_LEVELS:
        case = cases[lv]
        c0 = time.process_time()
        res_poly = evaluate_benchmark_case(
            lambda tr, te: fit_predict_poly_ccd(tr, te, degree=2),
            case,
        )
        poly_cpu_s = float(time.process_time() - c0)

        c_t = time.process_time()
        res_tuned = evaluate_benchmark_case(
            lambda tr, te: fit_predict_psfex_tuned(tr, te),
            case,
        )
        tuned_cpu_s = float(time.process_time() - c_t)

        c1 = time.process_time()
        res_fp6 = evaluate_benchmark_case(
            lambda tr, te, s=key_idx: fit_predict_fp6_gp8(
                tr,
                te,
                nx_sub=2,
                ny_sub=4,
                static_shrinkage=2.0,
                min_length_arcmin=1.5,
                maxiter=35,
                n_hyper=180,
                seed=int(s),
            ),
            case,
        )
        fp6_cpu_s = float(time.process_time() - c1)

        res_w1 = evaluate_benchmark_case(OracleWienerFitter(pooled=False, degree=2), case)
        res_wp = evaluate_benchmark_case(OracleWienerFitter(pooled=True, degree=2), case)
        res_w1c = evaluate_benchmark_case(
            OracleWienerFitter(pooled=False, degree=2, use_clean_measured=True), case
        )
        res_wpc = evaluate_benchmark_case(
            OracleWienerFitter(pooled=True, degree=2, use_clean_measured=True), case
        )

        per_level[lv] = {
            "level": lv,
            "heldout_seed": case["heldout_seed"],
            "sim_wall_s": float(case.get("sim_elapsed_s", 0.0)),
            "poly_cpu_s": poly_cpu_s,
            "tuned_cpu_s": tuned_cpu_s,
            "fp6_cpu_s": fp6_cpu_s,
            "conditions": case["conditions"],
            "additivity_rms": case["additivity_rms"],
            "poly_ccd": _pack_eval(res_poly),
            "psfex_tuned": _pack_eval(res_tuned),
            "fp6_gp8": _pack_eval(res_fp6),
            "wiener_1exp": _pack_eval(res_w1),
            "wiener_pooled": _pack_eval(res_wp),
            "wiener_1exp_clean": _pack_eval(res_w1c),
            "wiener_pooled_clean": _pack_eval(res_wpc),
        }

    return {
        "key_idx": int(key_idx),
        "wall_s": float(time.perf_counter() - t_wall0),
        "cpu_s": float(time.process_time() - t_cpu0),
        "levels": per_level,
    }


def _strip_per_key(summary_dict: dict) -> dict:
    return {k: v for k, v in summary_dict.items() if k != "per_key"}


def _paired_vs_bound(evals: list[dict], bound_key: str) -> dict:
    rms = np.array([float(ev["headline"]["rms_e"]) for ev in evals], dtype=np.float64)
    bnd = np.array([float(ev["headline"][bound_key]) for ev in evals], dtype=np.float64)
    diff = rms - bnd
    n = len(diff)
    mean = float(np.mean(diff))
    std = float(np.std(diff, ddof=1)) if n >= 2 else float("nan")
    se = float(std / np.sqrt(n)) if n >= 2 else float("nan")
    z = float(mean / se) if (np.isfinite(se) and se > 0.0) else float("nan")
    ratio = rms / np.maximum(bnd, 1e-30)
    r_mean = float(np.mean(ratio))
    r_se = float(np.std(ratio, ddof=1) / np.sqrt(n)) if n >= 2 else float("nan")
    vratio = ratio**2
    vr_mean = float(np.mean(vratio))
    vr_se = float(np.std(vratio, ddof=1) / np.sqrt(n)) if n >= 2 else float("nan")
    return {
        "mean_diff": mean,
        "se_diff": se,
        "z_diff": z,
        "mean_ratio": r_mean,
        "se_ratio": r_se,
        "mean_var_ratio": vr_mean,
        "se_var_ratio": vr_se,
        "values_diff": diff.tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-keys", type=int, default=10, help="Number of independent keys per level.")
    ap.add_argument("--workers", type=int, default=2, help="Parallel worker processes.")
    ap.add_argument("--seed", type=int, default=20260, help="Base JAX key integer.")
    ap.add_argument("--n-photons", type=int, default=40_000, help="Photons per atmospheric stamp.")
    ap.add_argument("--out", type=str, default="validation/results/psf_benchmark_ladder.json", help="Output JSON path.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    jobs = [(i, args.seed, args.n_photons) for i in range(args.n_keys)]
    if args.workers <= 1:
        key_runs = []
        for j in jobs:
            r = _run_one_key(j)
            key_runs.append(r)
            print(
                f"key {r['key_idx']+1}/{args.n_keys} done in {r['wall_s']:.1f}s wall / {r['cpu_s']:.1f}s cpu",
                flush=True,
            )
    else:
        key_runs_map: dict[int, dict] = {}
        with ProcessPoolExecutor(
            max_workers=int(args.workers), mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futs = {pool.submit(_run_one_key, j): j[0] for j in jobs}
            for fut in as_completed(futs):
                r = fut.result()
                key_runs_map[r["key_idx"]] = r
                print(
                    f"key {r['key_idx']} ({len(key_runs_map)}/{args.n_keys}) done in "
                    f"{r['wall_s']:.1f}s wall / {r['cpu_s']:.1f}s cpu",
                    flush=True,
                )
        key_runs = [key_runs_map[i] for i in range(args.n_keys)]

    total_wall_s = float(time.perf_counter() - t0)
    total_cpu_s = float(sum(r["cpu_s"] for r in key_runs))

    level_summaries = []
    for lv in ALL_LEVELS:
        evals_poly = [r["levels"][lv]["poly_ccd"] for r in key_runs]
        evals_tuned = [r["levels"][lv]["psfex_tuned"] for r in key_runs]
        evals_fp6 = [r["levels"][lv]["fp6_gp8"] for r in key_runs]
        evals_w1 = [r["levels"][lv]["wiener_1exp"] for r in key_runs]
        evals_wp = [r["levels"][lv]["wiener_pooled"] for r in key_runs]
        evals_w1c = [r["levels"][lv]["wiener_1exp_clean"] for r in key_runs]
        evals_wpc = [r["levels"][lv]["wiener_pooled_clean"] for r in key_runs]

        sum_poly = summarize_evaluations(evals_poly)
        sum_tuned = summarize_evaluations(evals_tuned)
        sum_fp6 = summarize_evaluations(evals_fp6)
        sum_w1 = summarize_evaluations(evals_w1)
        sum_wp = summarize_evaluations(evals_wp)
        sum_w1c = summarize_evaluations(evals_w1c)
        sum_wpc = summarize_evaluations(evals_wpc)
        pdiff = paired_difference(evals_fp6, evals_poly)
        pdiff_tuned_poly = paired_difference(evals_tuned, evals_poly)
        pdiff_fp6_tuned = paired_difference(evals_fp6, evals_tuned)

        sim_wall_s = float(sum(r["levels"][lv]["sim_wall_s"] for r in key_runs))
        fit_cpu_s = float(sum(r["levels"][lv]["poly_cpu_s"] + r["levels"][lv]["fp6_cpu_s"] for r in key_runs))
        lv_cpu_s = 0.0
        for r in key_runs:
            weights = {
                lv2: r["levels"][lv2]["sim_wall_s"] + r["levels"][lv2]["poly_cpu_s"] + r["levels"][lv2]["fp6_cpu_s"]
                for lv2 in ALL_LEVELS
            }
            w_tot = max(sum(weights.values()), 1e-9)
            lv_cpu_s += r["cpu_s"] * (weights[lv] / w_tot)

        pd_gam = pdiff["additive_shear_rms"]
        gap_gam = abs(float(pd_gam["mean"]))
        se_gam = float(pd_gam["se"])
        std_gam = float(pd_gam["std"])
        se_frac_gam = se_gam / gap_gam if gap_gam > 0.0 and np.isfinite(se_gam) else float("nan")
        n_req_paired_gam = (
            int(math.ceil((10.0 * std_gam / gap_gam) ** 2))
            if gap_gam > 0.0 and np.isfinite(std_gam)
            else -1
        )
        max_unpaired_std = max(
            float(sum_poly["summary"]["additive_shear_rms"]["std"]),
            float(sum_fp6["summary"]["additive_shear_rms"]["std"]),
        )
        n_req_unpaired_gam = (
            int(math.ceil((10.0 * max_unpaired_std / gap_gam) ** 2))
            if gap_gam > 0.0 and np.isfinite(max_unpaired_std)
            else -1
        )
        pd_e = pdiff["rms_e"]
        gap_e = abs(float(pd_e["mean"]))
        std_e = float(pd_e["std"])
        n_req_paired_e = (
            int(math.ceil((10.0 * std_e / gap_e) ** 2))
            if gap_e > 0.0 and np.isfinite(std_e)
            else -1
        )

        level_summaries.append(
            {
                "level": lv,
                "heldout_seed": bool(evals_poly[0]["heldout_seed"]),
                "n_keys": int(args.n_keys),
                "core_minutes_total": float(lv_cpu_s / 60.0),
                "core_minutes_per_key": float(lv_cpu_s / 60.0 / max(args.n_keys, 1)),
                "sim_wall_s_total": sim_wall_s,
                "fit_cpu_s_total": fit_cpu_s,
                "paired_se_frac_of_gap_gamma": float(se_frac_gam),
                "n_req_10pct_paired_gamma": n_req_paired_gam,
                "n_req_10pct_unpaired_gamma": n_req_unpaired_gam,
                "n_req_10pct_paired_rms_e": n_req_paired_e,
                "poly_ccd": _strip_per_key(sum_poly),
                "psfex_tuned": _strip_per_key(sum_tuned),
                "fp6_gp8": _strip_per_key(sum_fp6),
                "wiener_1exp": _strip_per_key(sum_w1),
                "wiener_pooled": _strip_per_key(sum_wp),
                "wiener_1exp_clean": _strip_per_key(sum_w1c),
                "wiener_pooled_clean": _strip_per_key(sum_wpc),
                "paired_diff_fp6_minus_poly": pdiff,
                "paired_diff_tuned_minus_poly": pdiff_tuned_poly,
                "paired_diff_fp6_minus_tuned": pdiff_fp6_tuned,
                "poly_vs_w1": _paired_vs_bound(evals_poly, "wiener_rms_e"),
                "poly_vs_wp": _paired_vs_bound(evals_poly, "wiener_pooled_rms_e"),
                "tuned_vs_w1": _paired_vs_bound(evals_tuned, "wiener_rms_e"),
                "tuned_vs_wp": _paired_vs_bound(evals_tuned, "wiener_pooled_rms_e"),
                "fp6_vs_w1": _paired_vs_bound(evals_fp6, "wiener_rms_e"),
                "fp6_vs_wp": _paired_vs_bound(evals_fp6, "wiener_pooled_rms_e"),
                "wiener_1exp_vs_bound": _paired_vs_bound(evals_w1, "wiener_rms_e"),
                "wiener_pooled_vs_bound": _paired_vs_bound(evals_wp, "wiener_pooled_rms_e"),
                "wiener_1exp_clean_vs_bound": _paired_vs_bound(evals_w1c, "wiener_rms_e"),
                "wiener_pooled_clean_vs_bound": _paired_vs_bound(evals_wpc, "wiener_pooled_rms_e"),
            }
        )

    out = {
        "exptime_s": 200.0,
        "n_exp": 5,
        "n_ccd": 6,
        "n_keys": int(args.n_keys),
        "base_seed": int(args.seed),
        "n_photons": int(args.n_photons),
        "workers": int(args.workers),
        "wall_s": total_wall_s,
        "cpu_core_minutes_total": float(total_cpu_s / 60.0),
        "cpu_core_minutes_per_key": float(total_cpu_s / 60.0 / max(args.n_keys, 1)),
        "levels": level_summaries,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")

    print(
        f"\n=== Oracle Wiener Floor Verification (N={args.n_keys} keys, 200 s, "
        f"{total_cpu_s/60.0:.2f} core-min, {total_wall_s/60.0:.2f} wall-min) ==="
    )
    hdr = (
        f"{'Level':15s} | {'poly e':15s} | {'tuned e':15s} | {'fp6 e':15s} | {'W_1exp':15s} "
        f"| {'W_pool':15s} | {'t^2/W1^2':11s} | {'t^2/Wp^2':11s} | {'w1/W1':6s} | {'wp/Wp':6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in level_summaries:
        hp, sp = r["poly_ccd"]["headline"], r["poly_ccd"]["headline_se"]
        ht, st = r["psfex_tuned"]["headline"], r["psfex_tuned"]["headline_se"]
        hf, sf = r["fp6_gp8"]["headline"], r["fp6_gp8"]["headline_se"]
        tv1, tvp = r["tuned_vs_w1"], r["tuned_vs_wp"]
        print(
            f"{r['level']:15s} "
            f"| {hp['rms_e']:.5f}+-{sp['rms_e']:.5f} "
            f"| {ht['rms_e']:.5f}+-{st['rms_e']:.5f} "
            f"| {hf['rms_e']:.5f}+-{sf['rms_e']:.5f} "
            f"| {hf['wiener_rms_e']:.5f}+-{sf['wiener_rms_e']:.5f} "
            f"| {hf['wiener_pooled_rms_e']:.5f}+-{sf['wiener_pooled_rms_e']:.5f} "
            f"| {tv1['mean_var_ratio']:.3f}+-{tv1['se_var_ratio']:.3f} "
            f"| {tvp['mean_var_ratio']:.3f}+-{tvp['se_var_ratio']:.3f} "
            f"| {r['wiener_1exp_vs_bound']['mean_ratio']:6.3f} "
            f"| {r['wiener_pooled_vs_bound']['mean_ratio']:6.3f}"
        )
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
