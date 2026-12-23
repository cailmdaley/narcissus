"""Compare the spatial structure of simulated star moments with 5.4 million real UNIONS stars.

`narcissus.images.psf.draw_star_moments` simulates 36 chips and five 200 s exposures per key. For
every chip and exposure the script takes the Legendre coefficients of degrees 0 to 2 of the true
reduced-shear ellipticity, subtracts the camera's static pattern and a degree-6 focal-plane
polynomial fitted to the other chips, and compares the variance that is left with the noise of an
S/N-weighted degree-2 fit to the chip's training stars. On the sky (`SKY`):

- the field that is left is 49.7e-6, split 27.4 / 16.0 / 6.4 over degrees 0 / 1 / 2;
- the fit noise is 7.35e-6, and the ratio 6.8 +- 1.5;
- the field's correlation with the next exposure, 2 to 4 minutes later, is 0.20 / 0.17 / 0.09.

Both sides use reduced shear g: `HSM_G1/G2` on the sky, and `M_k / T = g / (1 + |g|^2)` here.
The script also records how well the moments of the separate causes add up to the total. Then draw
the figure with `plot_psf_sky_calibration.py`:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu \
        python validation/validate_psf_sky_floor.py --n-keys 8 --workers 8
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

from narcissus.images.psf import draw_star_moments

DEG = np.array([0, 1, 1, 2, 2, 2], dtype=np.int64)
STATIC_KEYS = ("optics", "ccd_terms", "chip_flatness", "diffusion")
SKY = {"left_e6": [27.4, 16.0, 6.4], "fit_sum_e6": 7.35, "left_over_fit": [6.8, 1.5], "tcorr_2_4m": [0.20, 0.17, 0.09]}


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


def _run_one(args: tuple[int, int, int]) -> dict:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    seed, nx_ccd, ny_ccd = args
    t0 = time.perf_counter()
    case = draw_star_moments(jax.random.key(seed), nx_ccd=nx_ccd, ny_ccd=ny_ccd)
    tr, te = case["train"], case["test"]
    keys = ("exp_idx", "ccd", "u_arcmin", "v_arcmin", "total", "additivity_residual", *STATIC_KEYS)
    allt = {kk: np.concatenate([tr[kk], te[kk]]) for kk in keys}
    t_tot = allt["total"][:, 0:1]
    mstat = sum(allt[kk] for kk in STATIC_KEYS)
    c_raw = _ccd_coefs(allt, allt["total"][:, 1:3] / t_tot)
    field = (allt["total"][:, 1:3] - mstat[:, 1:3]) / t_tot

    n_exp, n_ccd = c_raw.shape[:2]
    u, v, ee, cc = allt["u_arcmin"], allt["v_arcmin"], allt["exp_idx"], allt["ccd"]
    su, sv = float(np.abs(u).max()), float(np.abs(v).max())
    a_poly = np.stack([(u / su) ** i * (v / sv) ** j for i in range(7) for j in range(7 - i)], axis=1)
    pred = np.zeros_like(field)
    for ei in range(n_exp):
        me = ee == ei
        ae, fe, cce = a_poly[me], field[me], cc[me]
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

    return {
        "seed": seed,
        "wall_s": round(time.perf_counter() - t0, 1),
        "raw": [float(np.sum(c_raw[:, :, DEG == g, :].var(axis=(0, 1)))) for g in range(3)],
        "left": [float(np.mean(np.sum(rb[:, :, DEG == g, :] ** 2, axis=(2, 3)))) for g in range(3)],
        "fit": [float(np.mean(np.sum(f_err[:, :, DEG == g, :] ** 2, axis=(2, 3)))) for g in range(3)],
        "tcorr_2_4m": tcorr_short,
        "tcorr_all": tcorr_all,
        "train_per_ccd": case["conditions"]["train_per_ccd"],
        "additivity_rms": np.sqrt(np.mean((allt["additivity_residual"] / t_tot) ** 2, axis=0)).tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-keys", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--nx-ccd", type=int, default=9)
    ap.add_argument("--ny-ccd", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("validation/results/psf_sky_floor_validation.json"))
    args = ap.parse_args()

    jobs = [(args.seed + k, args.nx_ccd, args.ny_ccd) for k in range(args.n_keys)]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = list(pool.map(_run_one, jobs))

    n = len(rows)
    col = {k: np.array([r[k] for r in rows]) for k in ("left", "fit", "tcorr_2_4m", "tcorr_all", "additivity_rms")}
    left, fit = col["left"] * 1e6, col["fit"] * 1e6
    lm, fm = left.mean(0), fit.mean(0)

    def se(a):
        return a.std(0, ddof=1) / np.sqrt(n)

    summary = {
        "n_keys": n,
        "n_ccd": args.nx_ccd * args.ny_ccd,
        "sky": SKY,
        "left_e6": lm.round(2).tolist(),
        "left_e6_se": se(left).round(2).tolist(),
        "left_sum_e6": float(lm.sum()),
        "left_sum_e6_se": float(se(left.sum(1))),
        "fit_e6": fm.round(2).tolist(),
        "fit_e6_se": se(fit).round(2).tolist(),
        "fit_sum_e6": float(fm.sum()),
        "fit_sum_e6_se": float(se(fit.sum(1))),
        "left_over_fit": float(lm.sum() / fm.sum()),
        "left_over_fit_se": float(se(left.sum(1) / fit.sum(1))),
        "tcorr_2_4m": col["tcorr_2_4m"].mean(0).round(3).tolist(),
        "tcorr_2_4m_se": se(col["tcorr_2_4m"]).round(3).tolist(),
        "tcorr_all": col["tcorr_all"].mean(0).round(3).tolist(),
        "additivity_rms": {
            k: float(v) for k, v in zip(("dT_over_T", "dM1_over_T", "dM2_over_T"), col["additivity_rms"].mean(0))
        },
    }
    args.out.write_text(json.dumps({"summary": summary, "per_key": rows}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
