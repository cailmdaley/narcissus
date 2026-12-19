"""Stage 1 of DES Y6 redshift validation: train & assign deep and wide SOMs with `narcissus.redshift.calibration`.

Runs on a Narval GPU (or multi-core CPU) using the staged column subsets under
`$SCRATCH/desy6/staged/`, and writes trained SOM weights and cell assignments
to `$SCRATCH/desy6/som_outputs/`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import norm

from narcissus.redshift import calibration as rz

SCRATCH_DIR = Path(os.environ.get("SCRATCH", "/scratch/cdaley")) / "desy6"
STAGED_DIR = SCRATCH_DIR / "staged"
OUT_DIR = SCRATCH_DIR / "som_outputs"


def assign_loggrid(x, y, xmin=10.0, xmax=300.0, xsteps=20, ymin=0.5, ymax=5.0, ysteps=20):
    xc = np.clip(x, xmin, xmax)
    yc = np.clip(y, ymin, ymax)
    logstepx = np.log10(xmax / xmin) / xsteps
    logstepy = np.log10(ymax / ymin) / ysteps
    ix = np.minimum((np.log10(xc / xmin) / logstepx).astype(np.int64), xsteps - 1)
    iy = np.minimum((np.log10(yc / ymin) / logstepy).astype(np.int64), ysteps - 1)
    return ix, iy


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
    t_start = time.perf_counter()
    print(f"JAX devices: {jax.devices()}", flush=True)
    is_gpu = any(d.platform == "gpu" for d in jax.devices())
    deep_bs = 4096 if is_gpu else 512
    wide_bs = 16384 if is_gpu else 1024
    timings: dict[str, float] = {}

    # ------------------------------------------------------------------
    # 1. Load detected clean Y3 deep objects (n_det > 0)
    # ------------------------------------------------------------------
    if args.part in ("all", "deep"):
        _run_deep(deep_bs, timings)
    if args.part in ("all", "wide"):
        _run_wide(wide_bs, timings)

    timings["total_seconds"] = time.perf_counter() - t_start
    (OUT_DIR / f"som_timings_{args.part}.json").write_text(json.dumps(timings, indent=2))
    print(f"SOM stage ({args.part}) done in {timings['total_seconds']:.1f}s", flush=True)


def _run_deep(deep_bs: int, timings: dict[str, float]):
    deep = np.load(STAGED_DIR / "deep_y3.npz")
    meta = np.load(STAGED_DIR / "balrog" / "deep_meta.npz")
    det_mask = meta["n_det"] > 0
    det_idx = np.flatnonzero(det_mask).astype(np.int32)
    n_det_deep = len(det_idx)

    d_flux = deep["flux"][det_idx].astype(np.float32)       # (490k, 8) ugrizJHKs
    d_err = deep["flux_err"][det_idx].astype(np.float32)    # (490k, 8)
    d_field = deep["field"][det_idx].astype(np.int8)        # 0=COSMOS, 1=C3, 2=E2, 3=X3
    print(f"Detected clean deep sample: {n_det_deep:,} objects", flush=True)

    # Save index mapping from full clean deep_y3 -> detected deep subset
    full_to_det = np.full(len(deep["id"]), -1, dtype=np.int32)
    full_to_det[det_idx] = np.arange(n_det_deep, dtype=np.int32)
    np.save(OUT_DIR / "det_idx.npy", det_idx)
    np.save(OUT_DIR / "full_to_det.npy", full_to_det)

    # ------------------------------------------------------------------
    # 2. Train & assign 64x64 Deep SOM (seed 0, seed 1, Y6-deep-griz)
    # ------------------------------------------------------------------
    som_kw_deep = dict(
        metric="asinh",
        epochs=60,
        sigma_init=30.0,
        sigma_final=1.0,
        wrap=False,
        init="sample",
        min_error=0.02,
        ln_scale_sigma=0.4,
        ln_scale_step=0.03,
        max_sigma=3.0,
        batch_size=deep_bs,
    )
    assign_kw = dict(min_error=0.02, ln_scale_sigma=0.4, ln_scale_step=0.03, max_sigma=3.0)

    print("=== Training 64x64 Deep SOM (seed 0) ===", flush=True)
    t0 = time.perf_counter()
    deep_som_s0 = rz.train_som(d_flux, (64, 64), errors=d_err, key=jax.random.PRNGKey(0), **som_kw_deep)
    deep_som_s0.code.block_until_ready()
    timings["train_deep_s0"] = time.perf_counter() - t0
    print(f"  deep_som_s0 trained in {timings['train_deep_s0']:.1f}s", flush=True)

    t0 = time.perf_counter()
    dc_s0, dd_s0 = rz.assign_som(deep_som_s0, d_flux, errors=d_err, batch_size=deep_bs, **assign_kw)
    dc_s0.block_until_ready()
    timings["assign_deep_s0"] = time.perf_counter() - t0
    np.save(OUT_DIR / "deep_som_s0.npy", np.asarray(deep_som_s0.code, dtype=np.float32))
    np.save(OUT_DIR / "deep_cell_s0.npy", np.asarray(dc_s0, dtype=np.int16))
    print(f"  deep_cell_s0 assigned in {timings['assign_deep_s0']:.1f}s, "
          f"occupied cells={len(np.unique(np.asarray(dc_s0)))}/4096", flush=True)

    # Seed 1 for SOM training scatter
    print("=== Training 64x64 Deep SOM (seed 1) ===", flush=True)
    t0 = time.perf_counter()
    deep_som_s1 = rz.train_som(d_flux, (64, 64), errors=d_err, key=jax.random.PRNGKey(1), **som_kw_deep)
    dc_s1, _ = rz.assign_som(deep_som_s1, d_flux, errors=d_err, batch_size=deep_bs, **assign_kw)
    dc_s1.block_until_ready()
    timings["train_assign_deep_s1"] = time.perf_counter() - t0
    np.save(OUT_DIR / "deep_som_s1.npy", np.asarray(deep_som_s1.code, dtype=np.float32))
    np.save(OUT_DIR / "deep_cell_s1.npy", np.asarray(dc_s1, dtype=np.int16))
    print(f"  deep_som_s1 done in {timings['train_assign_deep_s1']:.1f}s", flush=True)

    # Y6 re-fit deep griz substitution test (replace bands 1..4 = g,r,i,z with Balrog Y6 bdf_flux_deredden)
    print("=== Training 64x64 Deep SOM (Y6 griz substitution) ===", flush=True)
    y6_f = meta["y6_bdf_flux"][det_idx].astype(np.float32)
    y6_e = meta["y6_bdf_err"][det_idx].astype(np.float32)
    d_flux_y6 = d_flux.copy()
    d_err_y6 = d_err.copy()
    ok_y6 = np.all(np.isfinite(y6_f) & np.isfinite(y6_e) & (y6_e > 0), axis=1)
    d_flux_y6[ok_y6, 1:5] = y6_f[ok_y6]
    d_err_y6[ok_y6, 1:5] = y6_e[ok_y6]
    t0 = time.perf_counter()
    deep_som_y6 = rz.train_som(d_flux_y6, (64, 64), errors=d_err_y6, key=jax.random.PRNGKey(0), **som_kw_deep)
    dc_y6, _ = rz.assign_som(deep_som_y6, d_flux_y6, errors=d_err_y6, batch_size=deep_bs, **assign_kw)
    dc_y6.block_until_ready()
    timings["train_assign_deep_y6griz"] = time.perf_counter() - t0
    np.save(OUT_DIR / "deep_som_y6griz.npy", np.asarray(deep_som_y6.code, dtype=np.float32))
    np.save(OUT_DIR / "deep_cell_y6griz.npy", np.asarray(dc_y6, dtype=np.int16))
    print(f"  deep_som_y6griz done in {timings['train_assign_deep_y6griz']:.1f}s (replaced {ok_y6.sum():,}/{n_det_deep:,})", flush=True)

    # ------------------------------------------------------------------
    # 3. Precompute 100 zero-point-perturbed deep-SOM assignments (Yin+25 §5.2)
    # ------------------------------------------------------------------
    print("=== Computing 100 ZP-perturbed deep SOM assignments ===", flush=True)
    t0 = time.perf_counter()
    n_zp = 100
    sigma_zp = np.array([0.055, 0.005, 0.005, 0.005, 0.005, 0.008, 0.008, 0.008], dtype=np.float64)
    # 3 non-COSMOS fields (C3, E2, X3) x 8 bands = 24 LHS dimensions
    dm_all = lhs_normal(n_zp, 24, np.tile(sigma_zp, 3), seed=2026).reshape(n_zp, 3, 8)
    dc_zp = np.empty((n_zp, n_det_deep), dtype=np.int16)
    non_cos = d_field > 0
    nc_idx = np.flatnonzero(non_cos)
    nc_fld = d_field[nc_idx] - 1  # 0, 1, 2
    base_dc = np.asarray(dc_s0, dtype=np.int16)
    dc_zp[:, :] = base_dc[None, :]
    f_nc_base = d_flux[nc_idx]
    e_nc_base = d_err[nc_idx]

    frac_changed = []
    for k in range(n_zp):
        scale = (10.0 ** (-0.4 * dm_all[k]))[nc_fld].astype(np.float32)  # (N_nc, 8)
        c_k, _ = rz.assign_som(
            deep_som_s0, f_nc_base * scale, errors=e_nc_base * scale,
            batch_size=deep_bs, **assign_kw,
        )
        c_k_np = np.asarray(c_k, dtype=np.int16)
        dc_zp[k, nc_idx] = c_k_np
        frac_changed.append(float(np.mean(dc_zp[k] != base_dc)))
    timings["assign_deep_zp100"] = time.perf_counter() - t0
    np.save(OUT_DIR / "deep_cell_zp100.npy", dc_zp)
    np.save(OUT_DIR / "deep_zp100_dm.npy", dm_all.astype(np.float32))
    print(f"  100 ZP draws assigned in {timings['assign_deep_zp100']:.1f}s; "
          f"mean fraction changing cell = {np.mean(frac_changed):.3f}", flush=True)

    # ------------------------------------------------------------------
    # 4. Train 32x32 Wide SOM on 2M wide galaxies & assign Balrog + all 139.7M wide
    # ------------------------------------------------------------------
def _run_wide(wide_bs: int, timings: dict[str, float]):
    assign_kw = dict(min_error=0.02, ln_scale_sigma=0.4, ln_scale_step=0.03, max_sigma=3.0)
    wide_dir = STAGED_DIR / "wide"
    w_flux_mm = np.load(wide_dir / "flux.npy", mmap_mode="r")
    w_err_mm = np.load(wide_dir / "flux_err.npy", mmap_mode="r")
    w_cw_mm = np.load(wide_dir / "cell_wide.npy", mmap_mode="r")
    w_bin_mm = np.load(wide_dir / "tomo_bin.npy", mmap_mode="r")
    w_w_mm = np.load(wide_dir / "w.npy", mmap_mode="r")
    w_s2n_mm = np.load(wide_dir / "s2n.npy", mmap_mode="r")
    w_tr_mm = np.load(wide_dir / "t_ratio.npy", mmap_mode="r")
    train_idx = np.load(wide_dir / "train_idx_10m.npy")
    grids = np.load(wide_dir / "response_and_weight_grids.npz")
    r_grid = grids["r_grid_w"]

    n_wide_tot = len(w_bin_mm)
    n_train_wide = 2_000_000
    rng = np.random.default_rng(10)
    sub_idx = np.sort(rng.choice(train_idx, size=n_train_wide, replace=False))
    wf_tr = np.asarray(w_flux_mm[sub_idx], dtype=np.float32)
    we_tr = np.asarray(w_err_mm[sub_idx], dtype=np.float32)

    print(f"=== Training 32x32 Wide SOM on {n_train_wide:,} galaxies ===", flush=True)
    t0 = time.perf_counter()
    wide_som = rz.train_som(
        wf_tr, (32, 32),
        metric="asinh",
        errors=we_tr,
        epochs=40,
        sigma_init=15.0,
        sigma_final=1.0,
        wrap=False,
        init="sample",
        key=jax.random.PRNGKey(10),
        min_error=0.02,
        ln_scale_sigma=0.4,
        ln_scale_step=0.03,
        max_sigma=3.0,
        batch_size=wide_bs,
    )
    wide_som.code.block_until_ready()
    timings["train_wide_s0"] = time.perf_counter() - t0
    np.save(OUT_DIR / "wide_som_s0.npy", np.asarray(wide_som.code, dtype=np.float32))
    print(f"  wide_som_s0 trained in {timings['train_wide_s0']:.1f}s", flush=True)

    # Also recover DES's own 32x32 wide SOM prototypes from published cell_wide on 10M wide sample
    print("=== Recovering DES 32x32 wide SOM prototypes from cell_wide ===", flush=True)
    t0 = time.perf_counter()
    w_sum = np.zeros((1024, 4), dtype=np.float64)
    wy_sum = np.zeros((1024, 4), dtype=np.float64)
    for s in range(0, len(train_idx), 2_000_000):
        sl = train_idx[s:s + 2_000_000]
        fl = np.asarray(w_flux_mm[sl], dtype=np.float64)
        fe = np.asarray(w_err_mm[sl], dtype=np.float64)
        cw = np.asarray(w_cw_mm[sl], dtype=np.int32)
        ee = np.maximum(fe, np.abs(fl) * 0.02)
        vf = np.maximum(fl / ee, 0.0)
        bw = (vf * vf) / (1.0 + vf * vf)
        lf = np.log(np.maximum(fl, ee))
        for b_i in range(4):
            w_sum[:, b_i] += np.bincount(cw, weights=bw[:, b_i], minlength=1024)
            wy_sum[:, b_i] += np.bincount(cw, weights=bw[:, b_i] * lf[:, b_i], minlength=1024)
    des_code = np.exp(np.divide(wy_sum, w_sum, out=np.zeros_like(wy_sum), where=w_sum > 0)).astype(np.float32)
    des_wide_som = rz.SOM(
        code=jnp.asarray(des_code),
        shape=(32, 32),
        center=jnp.zeros(4, dtype=jnp.float32),
        scale=jnp.ones(4, dtype=jnp.float32),
        metric="asinh",
        wrap=False,
    )
    # Check self-consistency on 500k wide galaxies
    chk_idx = train_idx[:500_000]
    chk_c, _ = rz.assign_som(
        des_wide_som, np.asarray(w_flux_mm[chk_idx], dtype=np.float32),
        errors=np.asarray(w_err_mm[chk_idx], dtype=np.float32),
        batch_size=wide_bs, **assign_kw,
    )
    des_cw_true = np.asarray(w_cw_mm[chk_idx], dtype=np.int32)
    des_bin_true = np.asarray(w_bin_mm[chk_idx], dtype=np.int8)
    # Map each DES cell_wide -> its DES tomo_bin
    cell_to_des_bin = np.full(1024, -1, dtype=np.int8)
    for c_id in range(1024):
        m = des_cw_true == c_id
        if np.any(m):
            cell_to_des_bin[c_id] = int(np.bincount(des_bin_true[m], minlength=4).argmax())
    rec_cell_match = float(np.mean(np.asarray(chk_c) == des_cw_true))
    rec_bin_match = float(np.mean(cell_to_des_bin[np.asarray(chk_c)] == des_bin_true))
    np.save(OUT_DIR / "wide_som_des_rec.npy", des_code)
    np.save(OUT_DIR / "des_cell_to_bin.npy", cell_to_des_bin)
    print(f"  DES recovered wide SOM: exact cell match={rec_cell_match:.3f}, "
          f"tomo-bin match={rec_bin_match:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Assign ALL 41,065,732 Balrog detections to both our wide SOM and DES recovered wide SOM
    bal_dir = STAGED_DIR / "balrog"
    b_flux = np.load(bal_dir / "flux.npy", mmap_mode="r")
    b_err = np.load(bal_dir / "flux_err.npy", mmap_mode="r")
    n_bal = len(b_flux)

    print(f"=== Assigning {n_bal:,} Balrog detections to our 32x32 wide SOM ===", flush=True)
    t0 = time.perf_counter()
    bal_wc_ours = np.empty(n_bal, dtype=np.int16)
    chunk_assign = 5_000_000
    for s in range(0, n_bal, chunk_assign):
        e = min(s + chunk_assign, n_bal)
        c_b, _ = rz.assign_som(
            wide_som, np.asarray(b_flux[s:e], dtype=np.float32),
            errors=np.asarray(b_err[s:e], dtype=np.float32),
            batch_size=wide_bs, **assign_kw,
        )
        bal_wc_ours[s:e] = np.asarray(c_b, dtype=np.int16)
    timings["assign_balrog_wide_ours"] = time.perf_counter() - t0
    np.save(OUT_DIR / "balrog_wide_cell_ours.npy", bal_wc_ours)
    print(f"  Balrog -> our wide SOM done in {timings['assign_balrog_wide_ours']:.1f}s", flush=True)

    print(f"=== Assigning {n_bal:,} Balrog detections to DES recovered wide SOM ===", flush=True)
    t0 = time.perf_counter()
    bal_wc_des = np.empty(n_bal, dtype=np.int16)
    for s in range(0, n_bal, chunk_assign):
        e = min(s + chunk_assign, n_bal)
        c_b, _ = rz.assign_som(
            des_wide_som, np.asarray(b_flux[s:e], dtype=np.float32),
            errors=np.asarray(b_err[s:e], dtype=np.float32),
            batch_size=wide_bs, **assign_kw,
        )
        bal_wc_des[s:e] = np.asarray(c_b, dtype=np.int16)
    timings["assign_balrog_wide_des_rec"] = time.perf_counter() - t0
    np.save(OUT_DIR / "balrog_wide_cell_des_rec.npy", bal_wc_des)
    print(f"  Balrog -> DES recovered wide SOM done in {timings['assign_balrog_wide_des_rec']:.1f}s", flush=True)

    # Assign ALL 139,662,173 wide galaxies to our 32x32 wide SOM & accumulate exact p(c_hat | b)
    print(f"=== Assigning ALL {n_wide_tot:,} wide galaxies to our 32x32 wide SOM ===", flush=True)
    t0 = time.perf_counter()
    pchat_ours_by_desbin_wR = np.zeros((4, 1024), dtype=np.float64)
    pchat_ours_by_desbin_w = np.zeros((4, 1024), dtype=np.float64)
    pchat_ours_by_desbin_unw = np.zeros((4, 1024), dtype=np.float64)
    pchat_ours_tot_wR = np.zeros(1024, dtype=np.float64)
    pchat_ours_tot_w = np.zeros(1024, dtype=np.float64)
    pchat_ours_tot_unw = np.zeros(1024, dtype=np.float64)

    for s in range(0, n_wide_tot, chunk_assign):
        e = min(s + chunk_assign, n_wide_tot)
        c_b, _ = rz.assign_som(
            wide_som, np.asarray(w_flux_mm[s:e], dtype=np.float32),
            errors=np.asarray(w_err_mm[s:e], dtype=np.float32),
            batch_size=wide_bs, **assign_kw,
        )
        c_np = np.asarray(c_b, dtype=np.int32)
        wb = np.asarray(w_bin_mm[s:e], dtype=np.int32)
        ww = np.asarray(w_w_mm[s:e], dtype=np.float64)
        ix, iy = assign_loggrid(np.asarray(w_s2n_mm[s:e]), np.asarray(w_tr_mm[s:e]))
        wr = ww * r_grid[ix, iy]

        pchat_ours_tot_wR += np.bincount(c_np, weights=wr, minlength=1024)
        pchat_ours_tot_w += np.bincount(c_np, weights=ww, minlength=1024)
        pchat_ours_tot_unw += np.bincount(c_np, minlength=1024)
        for b in range(4):
            m = wb == b
            if np.any(m):
                pchat_ours_by_desbin_wR[b] += np.bincount(c_np[m], weights=wr[m], minlength=1024)
                pchat_ours_by_desbin_w[b] += np.bincount(c_np[m], weights=ww[m], minlength=1024)
                pchat_ours_by_desbin_unw[b] += np.bincount(c_np[m], minlength=1024)

    timings["assign_wide_140m_ours"] = time.perf_counter() - t0
    print(f"  All 139.7M wide galaxies assigned in {timings['assign_wide_140m_ours']:.1f}s "
          f"({n_wide_tot / timings['assign_wide_140m_ours'] / 1e6:.2f} M obj/s)", flush=True)

    np.savez(
        OUT_DIR / "wide_cell_weights_ours.npz",
        pchat_ours_by_desbin_wR=pchat_ours_by_desbin_wR,
        pchat_ours_by_desbin_w=pchat_ours_by_desbin_w,
        pchat_ours_by_desbin_unw=pchat_ours_by_desbin_unw,
        pchat_ours_tot_wR=pchat_ours_tot_wR,
        pchat_ours_tot_w=pchat_ours_tot_w,
        pchat_ours_tot_unw=pchat_ours_tot_unw,
        des_rec_cell_match=rec_cell_match,
        des_rec_bin_match=rec_bin_match,
    )


if __name__ == "__main__":
    main()
