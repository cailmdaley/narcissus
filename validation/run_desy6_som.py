"""Self-organizing maps of DES Y6 galaxies that `validate_selection_optimise.py` reads.

Runs on a GPU (or a multi-core CPU) on the columns that `staging/desy6/stage_data.py`
puts under `$SCRATCH/desy6/staged/`, and writes to `$SCRATCH/desy6/som_outputs/`:

  --part deep  a 64x64 map of the detected deep-field galaxies in ugrizJHKs, and the cell of
               each galaxy under 100 draws of the deep-field zero points
               (`det_idx.npy`, `full_to_det.npy`, `deep_cell_zp100.npy`)
  --part wide  DES's own 32x32 map of the wide-field galaxies, recovered from their published
               cells, and the cell of every Balrog detection in it
               (`wide_som_des_rec.npy`, `balrog_wide_cell_des_rec.npy`)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import norm

from narcissus.redshift.calibration import SOM, assign_som, train_som

SCRATCH_DIR = Path(os.environ.get("SCRATCH", "/scratch/cdaley")) / "desy6"
STAGED_DIR = SCRATCH_DIR / "staged"
OUT_DIR = SCRATCH_DIR / "som_outputs"
# Error floor and flux-scale prior of DES's distance between galaxy and cell.
METRIC = dict(min_error=0.02, ln_scale_sigma=0.4, ln_scale_step=0.03, max_sigma=3.0)


def lhs_normal(n_draws: int, n_dim: int, sigma: np.ndarray, seed: int) -> np.ndarray:
    """Latin Hypercube Gaussian draws of shape ``(n_draws, n_dim)``."""
    rng = np.random.default_rng(seed)
    u = np.empty((n_draws, n_dim), dtype=np.float64)
    for j in range(n_dim):
        perm = rng.permutation(n_draws)
        u[:, j] = (perm + rng.uniform(size=n_draws)) / n_draws
    return norm.ppf(np.clip(u, 1e-6, 1.0 - 1e-6)) * sigma[None, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "deep", "wide"], default="all")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"JAX devices: {jax.devices()}", flush=True)
    is_gpu = any(d.platform == "gpu" for d in jax.devices())
    if args.part in ("all", "deep"):
        run_deep(4096 if is_gpu else 512)
    if args.part in ("all", "wide"):
        run_wide(16384 if is_gpu else 1024)


def run_deep(batch_size: int):
    deep = np.load(STAGED_DIR / "deep_y3.npz")
    meta = np.load(STAGED_DIR / "balrog" / "deep_meta.npz")
    det_idx = np.flatnonzero(meta["n_det"] > 0).astype(np.int32)
    n_det_deep = len(det_idx)
    d_flux = deep["flux"][det_idx].astype(np.float32)       # (490k, 8) ugrizJHKs
    d_err = deep["flux_err"][det_idx].astype(np.float32)    # (490k, 8)
    d_field = deep["field"][det_idx].astype(np.int8)        # 0=COSMOS, 1=C3, 2=E2, 3=X3
    print(f"Detected clean deep sample: {n_det_deep:,} objects", flush=True)

    # Index of every clean deep object in the detected subset
    full_to_det = np.full(len(deep["id"]), -1, dtype=np.int32)
    full_to_det[det_idx] = np.arange(n_det_deep, dtype=np.int32)
    np.save(OUT_DIR / "det_idx.npy", det_idx)
    np.save(OUT_DIR / "full_to_det.npy", full_to_det)

    t0 = time.perf_counter()
    som = train_som(
        d_flux, (64, 64), metric="asinh", errors=d_err, epochs=60, sigma_init=30.0, sigma_final=1.0,
        init="sample", key=jax.random.PRNGKey(0), batch_size=batch_size, **METRIC,
    )
    cells, _ = assign_som(som, d_flux, errors=d_err, batch_size=batch_size, **METRIC)
    base_dc = np.asarray(cells, dtype=np.int16)
    print(f"64x64 deep map trained and assigned in {time.perf_counter() - t0:.1f}s, "
          f"occupied cells={len(np.unique(base_dc))}/4096", flush=True)

    # Cells under 100 draws of the zero points of the three fields other than COSMOS (Yin+25 §5.2)
    t0 = time.perf_counter()
    n_zp = 100
    sigma_zp = np.array([0.055, 0.005, 0.005, 0.005, 0.005, 0.008, 0.008, 0.008], dtype=np.float64)
    # 3 fields (C3, E2, X3) x 8 bands = 24 LHS dimensions
    dm_all = lhs_normal(n_zp, 24, np.tile(sigma_zp, 3), seed=2026).reshape(n_zp, 3, 8)
    nc_idx = np.flatnonzero(d_field > 0)
    nc_fld = d_field[nc_idx] - 1  # 0, 1, 2
    dc_zp = np.tile(base_dc, (n_zp, 1))
    for k in range(n_zp):
        scale = (10.0 ** (-0.4 * dm_all[k]))[nc_fld].astype(np.float32)  # (N_nc, 8)
        cells, _ = assign_som(som, d_flux[nc_idx] * scale, errors=d_err[nc_idx] * scale, batch_size=batch_size, **METRIC)
        dc_zp[k, nc_idx] = np.asarray(cells, dtype=np.int16)
    np.save(OUT_DIR / "deep_cell_zp100.npy", dc_zp)
    print(f"100 zero-point draws assigned in {time.perf_counter() - t0:.1f}s; "
          f"mean fraction changing cell = {np.mean(dc_zp != base_dc):.3f}", flush=True)


def run_wide(batch_size: int):
    wide_dir = STAGED_DIR / "wide"
    w_flux_mm = np.load(wide_dir / "flux.npy", mmap_mode="r")
    w_err_mm = np.load(wide_dir / "flux_err.npy", mmap_mode="r")
    w_cw_mm = np.load(wide_dir / "cell_wide.npy", mmap_mode="r")
    train_idx = np.load(wide_dir / "train_idx_10m.npy")

    # Prototype of each DES cell: weighted mean log flux of 10M of the galaxies DES puts in it
    t0 = time.perf_counter()
    w_sum = np.zeros((1024, 4), dtype=np.float64)
    wy_sum = np.zeros((1024, 4), dtype=np.float64)
    for s in range(0, len(train_idx), 2_000_000):
        sl = train_idx[s:s + 2_000_000]
        fl = np.asarray(w_flux_mm[sl], dtype=np.float64)
        fe = np.asarray(w_err_mm[sl], dtype=np.float64)
        cw = np.asarray(w_cw_mm[sl], dtype=np.int32)
        ee = np.maximum(fe, np.abs(fl) * METRIC["min_error"])
        vf = np.maximum(fl / ee, 0.0)
        bw = (vf * vf) / (1.0 + vf * vf)
        lf = np.log(np.maximum(fl, ee))
        for b_i in range(4):
            w_sum[:, b_i] += np.bincount(cw, weights=bw[:, b_i], minlength=1024)
            wy_sum[:, b_i] += np.bincount(cw, weights=bw[:, b_i] * lf[:, b_i], minlength=1024)
    des_code = np.exp(np.divide(wy_sum, w_sum, out=np.zeros_like(wy_sum), where=w_sum > 0)).astype(np.float32)
    des_wide_som = SOM(
        code=jnp.asarray(des_code),
        shape=(32, 32),
        center=jnp.zeros(4, dtype=jnp.float32),
        scale=jnp.ones(4, dtype=jnp.float32),
        metric="asinh",
    )
    np.save(OUT_DIR / "wide_som_des_rec.npy", des_code)

    # Compare the cells and tomographic bins it gives 500k galaxies with DES's
    cell_to_bin = np.argmax(np.load(wide_dir / "response_and_weight_grids.npz")["pchat_des_wR"], axis=0)
    chk_idx = train_idx[:500_000]
    chk_c, _ = assign_som(
        des_wide_som, np.asarray(w_flux_mm[chk_idx]), errors=np.asarray(w_err_mm[chk_idx]),
        batch_size=batch_size, **METRIC,
    )
    chk_c, des_c = np.asarray(chk_c), np.asarray(w_cw_mm[chk_idx], dtype=np.int32)
    print(f"DES wide map recovered in {time.perf_counter() - t0:.1f}s: same cell={np.mean(chk_c == des_c):.3f}, "
          f"same tomographic bin={np.mean(cell_to_bin[chk_c] == cell_to_bin[des_c]):.3f}", flush=True)

    # Cells of all 41,065,732 Balrog detections
    t0 = time.perf_counter()
    b_flux = np.load(STAGED_DIR / "balrog" / "flux.npy", mmap_mode="r")
    b_err = np.load(STAGED_DIR / "balrog" / "flux_err.npy", mmap_mode="r")
    n_bal = len(b_flux)
    bal_wc_des = np.empty(n_bal, dtype=np.int16)
    for s in range(0, n_bal, 5_000_000):
        e = min(s + 5_000_000, n_bal)
        cells, _ = assign_som(
            des_wide_som, np.asarray(b_flux[s:e]), errors=np.asarray(b_err[s:e]), batch_size=batch_size, **METRIC,
        )
        bal_wc_des[s:e] = np.asarray(cells, dtype=np.int16)
    np.save(OUT_DIR / "balrog_wide_cell_des_rec.npy", bal_wc_des)
    print(f"{n_bal:,} Balrog detections assigned in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
