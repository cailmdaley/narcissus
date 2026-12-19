"""Validate that `psf.benchmark` reproduces the UNIONS sky floor statistic on 36 CCDs at 200 s.

Measures the per-CCD Legendre degree 0–2 reduced-shear ellipticity field left after removing
the static camera map and a leave-one-CCD-out degree-6 focal-plane polynomial (script 22 /
stat22_fp6), comparing against the S/N-weighted per-CCD degree-2 fit noise and the 2–4 minute
next-exposure correlation on 5.4M UNIONS reserve stars. Both sides use reduced shear ``g``
(``HSM_G1/G2`` on the sky; ``M_k / T = ((Qxx - Qyy) / (2 T), Qxy / T) = g / (1 + |g|^2)`` in
Narcissus, not distortion ``2g``):

- Leftover field: ~49.7 × 10^-6, split ~27.4 / 16.0 / 6.4 across degrees 0 / 1 / 2
- Per-CCD fit noise: ~7.35 × 10^-6
- Ratio left / fit: 6.8 ± 1.5
- Next-exposure correlation (2–4 min): ~0.20 / 0.17 / 0.09 across degrees 0 / 1 / 2

With ``--with-models``, also scores `poly_ccd`, `psfex_tuned`, `fp6_gp8`, and both oracle
Wiener predictors on the exact same 36-CCD cases.

Run from the repository root:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu \
        python validation/validate_psf_sky_floor.py --n-keys 8 --workers 8 --level drift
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
import numpy as np

from narcissus.images.psf import (
    OracleWienerFitter,
    evaluate_benchmark_case,
    fit_predict_fp6_gp8,
    fit_predict_poly_ccd,
    fit_predict_psfex_tuned,
    generate_benchmark_case,
)

DEG = np.array([0, 1, 1, 2, 2, 2], dtype=np.int64)
STATIC_KEYS = ("optics", "ccd_terms", "chip_flatness", "diffusion")


def _legendre_basis(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    p1x, p1y = np.sqrt(3.0) * x, np.sqrt(3.0) * y
    p2x = np.sqrt(5.0) * (3.0 * x * x - 1.0) / 2.0
    p2y = np.sqrt(5.0) * (3.0 * y * y - 1.0) / 2.0
    return np.stack([np.ones_like(x), p1x, p1y, p2x, p1x * p1y, p2y], axis=1)


def _ccd_coefs(tr: dict, field: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    e, c = tr["exp_idx"], tr["ccd"]
    u, v = tr["u_arcmin"], tr["v_arcmin"]
    ne, nc = int(e.max()) + 1, int(c.max()) + 1
    out = np.full((ne, nc, 6, 2), np.nan, dtype=np.float64)
    for ci in range(nc):
        mc = c == ci
        um, uh = 0.5 * (u[mc].min() + u[mc].max()), 0.5 * (u[mc].max() - u[mc].min())
        vm, vh = 0.5 * (v[mc].min() + v[mc].max()), 0.5 * (v[mc].max() - v[mc].min())
        for ei in range(ne):
            m = mc & (e == ei)
            a_mat = _legendre_basis((u[m] - um) / uh, (v[m] - vm) / vh)
            ww = np.ones(int(m.sum()), dtype=np.float64) if w is None else w[m]
            aw = a_mat * ww[:, None]
            out[ei, ci] = np.linalg.solve(a_mat.T @ aw + 1e-12 * np.eye(6), aw.T @ field[m])
    return out


def _run_one(args: tuple[str, int, int, int, int, bool]) -> dict:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    level, k, seed_base, nx_ccd, ny_ccd, with_models = args
    t0 = time.perf_counter()
    case = generate_benchmark_case(
        jax.random.key(int(seed_base) + int(k)),
        level=level,
        nx_ccd=nx_ccd,
        ny_ccd=ny_ccd,
    )
    tr, te = case["train_truth"], case["test_truth"]
    keys = ("exp_idx", "ccd", "u_arcmin", "v_arcmin", "total") + tuple(
        kk for kk in STATIC_KEYS if kk in tr
    )
    allt = {kk: np.concatenate([np.asarray(tr[kk]), np.asarray(te[kk])]) for kk in keys}
    t_tot = allt["total"][:, 0:1]
    mstat = sum(allt[kk] for kk in STATIC_KEYS if kk in allt)
    c_raw = _ccd_coefs(allt, allt["total"][:, 1:3] / t_tot)
    field = (allt["total"][:, 1:3] - mstat[:, 1:3]) / t_tot

    n_exp, n_ccd = c_raw.shape[:2]
    u, v, ee, cc = allt["u_arcmin"], allt["v_arcmin"], allt["exp_idx"], allt["ccd"]
    su, sv = float(np.abs(u).max()), float(np.abs(v).max())
    a_fp6 = np.stack([(u / su) ** i * (v / sv) ** j for i in range(7) for j in range(7 - i)], axis=1)
    pred = np.zeros_like(field)
    for ei in range(n_exp):
        me = ee == ei
        ae, fe, cce = a_fp6[me], field[me], cc[me]
        gram = ae.T @ ae + 1e-10 * np.eye(ae.shape[1])
        atf = ae.T @ fe
        idx_e = np.flatnonzero(me)
        for ci in range(n_ccd):
            t_loc = cce == ci
            at = ae[t_loc]
            beta = np.linalg.solve(gram - at.T @ at, atf - at.T @ fe[t_loc])
            pred[idx_e[t_loc]] = at @ beta
    rb = _ccd_coefs(allt, field - pred)

    w_tr = np.asarray(tr["snr"], dtype=np.float64) ** 2
    e_tr_tot = tr["total"][:, 1:3] / tr["total"][:, 0:1]
    e_tr_meas = tr["measured"][:, 1:3] / tr["measured"][:, 0:1]
    f_err = _ccd_coefs(tr, e_tr_meas, w_tr) - _ccd_coefs(tr, e_tr_tot, w_tr)

    dt = np.diff(case["conditions"]["exposure_times_s"])
    short = dt < 300.0
    tcorr_short = [
        float(np.corrcoef(rb[:-1][short][:, :, DEG == g, :].ravel(), rb[1:][short][:, :, DEG == g, :].ravel())[0, 1])
        for g in range(3)
    ]
    tcorr_all = [
        float(np.corrcoef(rb[:-1, :, DEG == g, :].ravel(), rb[1:, :, DEG == g, :].ravel())[0, 1])
        for g in range(3)
    ]

    row: dict = {
        "level": level,
        "k": int(k),
        "wall_s": round(time.perf_counter() - t0, 1),
        "raw": [float(np.sum(c_raw[:, :, DEG == g, :].var(axis=(0, 1)))) for g in range(3)],
        "left": [float(np.mean(np.sum(rb[:, :, DEG == g, :] ** 2, axis=(2, 3)))) for g in range(3)],
        "fit": [float(np.mean(np.sum(f_err[:, :, DEG == g, :] ** 2, axis=(2, 3)))) for g in range(3)],
        "tcorr_2_4m": tcorr_short,
        "tcorr_all": tcorr_all,
        "train_per_ccd": int(case["conditions"]["train_per_ccd"]),
    }

    if with_models:
        models = {
            "poly_ccd": lambda tr_s, te_p: fit_predict_poly_ccd(tr_s, te_p, degree=2),
            "psfex_tuned": lambda tr_s, te_p: fit_predict_psfex_tuned(tr_s, te_p),
            "fp6_gp8": lambda tr_s, te_p, s=k: fit_predict_fp6_gp8(
                tr_s, te_p, nx_sub=2, ny_sub=4, static_shrinkage=2.0, min_length_arcmin=1.5,
                maxiter=35, n_hyper=240, seed=int(s),
            ),
            "wiener_1exp": OracleWienerFitter(pooled=False, degree=2),
            "wiener_pooled": OracleWienerFitter(pooled=True, degree=2),
        }
        row["models"] = {
            name: evaluate_benchmark_case(fn, case)["headline"] for name, fn in models.items()
        }
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=str, default="drift")
    ap.add_argument("--n-keys", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--nx-ccd", type=int, default=9)
    ap.add_argument("--ny-ccd", type=int, default=4)
    ap.add_argument("--with-models", action="store_true")
    ap.add_argument("--out", type=str, default="validation/results/psf_sky_floor_validation.json")
    args = ap.parse_args()

    jobs = [(args.level, k, args.seed_base, args.nx_ccd, args.ny_ccd, args.with_models) for k in range(args.n_keys)]
    if args.workers <= 1:
        rows = [_run_one(j) for j in jobs]
    else:
        with ProcessPoolExecutor(
            max_workers=int(args.workers), mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            rows = list(pool.map(_run_one, jobs))

    left = np.array([r["left"] for r in rows]) * 1e6
    fit = np.array([r["fit"] for r in rows]) * 1e6
    tc_s = np.array([r["tcorr_2_4m"] for r in rows])
    tc_a = np.array([r["tcorr_all"] for r in rows])
    lm, fm = left.mean(0), fit.mean(0)
    n = len(rows)
    se = lambda arr: (arr.std(0, ddof=1) / np.sqrt(n)) if n >= 2 else np.zeros_like(arr.mean(0))
    ratio_per_key = left.sum(1) / fit.sum(1)
    summary = {
        "level": args.level,
        "n_keys": n,
        "n_ccd": args.nx_ccd * args.ny_ccd,
        "left_e6": lm.round(2).tolist(),
        "left_e6_se": se(left).round(2).tolist(),
        "left_sum_e6": float(lm.sum()),
        "left_sum_e6_se": float(se(left.sum(1))),
        "fit_e6": fm.round(2).tolist(),
        "fit_e6_se": se(fit).round(2).tolist(),
        "fit_sum_e6": float(fm.sum()),
        "fit_sum_e6_se": float(se(fit.sum(1))),
        "left_over_fit": float(lm.sum() / fm.sum()),
        "left_over_fit_mean_key": float(ratio_per_key.mean()),
        "left_over_fit_se": float(se(ratio_per_key)),
        "wiener_over_fit": float(np.sum(lm * fm / (lm + fm)) / fm.sum()),
        "tcorr_2_4m": tc_s.mean(0).round(3).tolist(),
        "tcorr_2_4m_se": se(tc_s).round(3).tolist(),
        "tcorr_all": tc_a.mean(0).round(3).tolist(),
    }

    if args.with_models:
        model_names = list(rows[0]["models"].keys())
        msum = {}
        for mn in model_names:
            rms_e = np.array([r["models"][mn]["rms_e"] for r in rows])
            w1 = np.array([r["models"][mn]["wiener_rms_e"] for r in rows])
            wp = np.array([r["models"][mn]["wiener_pooled_rms_e"] for r in rows])
            sh = np.array([r["models"][mn]["shrinkage_slope_e"] for r in rows])
            gam = np.array([r["models"][mn]["additive_shear_rms"] for r in rows])
            vr1 = (rms_e / w1) ** 2
            vrp = (rms_e / wp) ** 2
            msum[mn] = {
                "rms_e": float(rms_e.mean()),
                "rms_e_se": float(se(rms_e)),
                "additive_shear_rms": float(gam.mean()),
                "additive_shear_rms_se": float(se(gam)),
                "rms_ratio_w1": float((rms_e / w1).mean()),
                "rms_ratio_w1_se": float(se(rms_e / w1)),
                "var_ratio_w1": float(vr1.mean()),
                "var_ratio_w1_se": float(se(vr1)),
                "rms_ratio_wp": float((rms_e / wp).mean()),
                "rms_ratio_wp_se": float(se(rms_e / wp)),
                "var_ratio_wp": float(vrp.mean()),
                "var_ratio_wp_se": float(se(vrp)),
                "shrinkage_slope_e": float(sh.mean()),
                "shrinkage_slope_e_se": float(se(sh)),
            }
        summary["models"] = msum

    out = {"summary": summary, "per_key": rows}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")

    print(f"\n=== Sky-Floor Validation ({args.level}, N={n}, {args.nx_ccd*args.ny_ccd} CCDs, 200 s) ===")
    print(f"  left_e6      = {summary['left_e6']}  sum = {summary['left_sum_e6']:.2f} +/- {summary['left_sum_e6_se']:.2f}  (sky: [27.4, 16.0, 6.4], sum 49.7)")
    print(f"  fit_e6       = {summary['fit_e6']}  sum = {summary['fit_sum_e6']:.2f} +/- {summary['fit_sum_e6_se']:.2f}  (sky: 7.35)")
    print(f"  left / fit   = {summary['left_over_fit']:.2f}  (per-key: {summary['left_over_fit_mean_key']:.2f} +/- {summary['left_over_fit_se']:.2f}; sky: 6.8 +/- 1.5)")
    print(f"  wiener / fit = {summary['wiener_over_fit']:.3f}  (sky: 0.82)")
    print(f"  tcorr (2-4m) = {summary['tcorr_2_4m']} +/- {summary['tcorr_2_4m_se']}  (sky: [0.20, 0.17, 0.09])")
    if args.with_models:
        w1m = np.mean([r["models"]["poly_ccd"]["wiener_rms_e"] for r in rows])
        wpm = np.mean([r["models"]["poly_ccd"]["wiener_pooled_rms_e"] for r in rows])
        print(f"\n  W_1exp = {w1m:.5f}, W_pool = {wpm:.5f} (W_pool/W_1exp = {wpm/w1m:.3f}, var ratio = {(wpm/w1m)**2:.3f})")
        print(f"  {'Model':15s} | {'rms_e':17s} | {'e/W1 (RMS)':15s} | {'(e/W1)^2 var':15s} | {'(e/Wp)^2 var':15s} | {'shrink':15s}")
        for mn, ms in summary["models"].items():
            print(
                f"  {mn:15s} | {ms['rms_e']:.5f}+-{ms['rms_e_se']:.5f} "
                f"| {ms['rms_ratio_w1']:.3f}+-{ms['rms_ratio_w1_se']:.3f}   "
                f"| {ms['var_ratio_w1']:.3f}+-{ms['var_ratio_w1_se']:.3f}   "
                f"| {ms['var_ratio_wp']:.3f}+-{ms['var_ratio_wp_se']:.3f}   "
                f"| {ms['shrinkage_slope_e']:+.4f}+-{ms['shrinkage_slope_e_se']:.4f}"
            )
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
