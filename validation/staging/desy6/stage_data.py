"""Stage public DES Y6 SOMPZ inputs as compact column subsets under $SCRATCH/desy6/.

Subcommands (run sequentially on the login node, one download/stream at a time):
  deep       Extract clean Y3 deep-field ugrizJHKs photometry from OSN Parquet files.
  wide       Extract DES Y6 metadetect noshear columns and 20x20 R/w grids from OSN HDF5.
  balrog     Extract Balrog injection counts and matched-measured detections from OSN HDF5.
  cosmos2020 Download and cross-match COSMOS2020 FARMER+CLASSIC redshifts and full p(z).
  specz      Download and cross-match public spectroscopic catalogs (C3R2, zCOSMOS, VVDS, VIPERS).
  manifest   Summarize staged files, sizes, and SHA-256 checksums.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

import fsspec
import h5py
import healsparse as hsp
import numpy as np
import pyarrow.parquet as pq
from astropy.io import fits
from scipy.spatial import cKDTree

OSN_BASE = "https://ncsa1.osn.mghpcc.org/phy240006-bucket01/despublic"
SCRATCH_DIR = Path(os.environ.get("SCRATCH", "/scratch/cdaley")) / "desy6"
RAW_DIR = SCRATCH_DIR / "raw"
STAGED_DIR = SCRATCH_DIR / "staged"

DEEP_FIELDS = [
    ("COSMOS", "y3a2_files/deepfields/Y3_DEEP_FIELDS_PHOTOM/Y3_DEEP_FIELDS_PHOTOM-COSMOS-0000.parquet"),
    ("SN-C3", "y3a2_files/deepfields/Y3_DEEP_FIELDS_PHOTOM/Y3_DEEP_FIELDS_PHOTOM-SN-C3-0000.parquet"),
    ("SN-E2", "y3a2_files/deepfields/Y3_DEEP_FIELDS_PHOTOM/Y3_DEEP_FIELDS_PHOTOM-SN-E2-0000.parquet"),
    ("SN-X3", "y3a2_files/deepfields/Y3_DEEP_FIELDS_PHOTOM/Y3_DEEP_FIELDS_PHOTOM-SN-X3-0000.parquet"),
]
DEEP_BANDS = ["U", "G", "R", "I", "Z", "J", "H", "KS"]
WIDE_BANDS = ["g", "r", "i", "z"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def assign_loggrid(x, y, xmin=10.0, xmax=300.0, xsteps=20, ymin=0.5, ymax=5.0, ysteps=20):
    xc = np.clip(x, xmin, xmax)
    yc = np.clip(y, ymin, ymax)
    logstepx = np.log10(xmax / xmin) / xsteps
    logstepy = np.log10(ymax / ymin) / ysteps
    ix = np.minimum((np.log10(xc / xmin) / logstepx).astype(np.int64), xsteps - 1)
    iy = np.minimum((np.log10(yc / ymin) / logstepy).astype(np.int64), ysteps - 1)
    return ix, iy


def stage_deep():
    STAGED_DIR.mkdir(parents=True, exist_ok=True)
    fs = fsspec.filesystem("http")
    cols = (
        ["ID", "RA", "DEC", "FLAGS", "FLAGS_NIR", "MASK_FLAGS", "MASK_FLAGS_NIR"]
        + [f"BDF_FLUX_DERED_CALIB_{b}" for b in DEEP_BANDS]
        + [f"BDF_FLUX_ERR_DERED_CALIB_{b}" for b in DEEP_BANDS]
    )

    ids, ras, decs, fields, fluxes, errs = [], [], [], [], [], []
    total_raw = 0
    for fidx, (fname, rel) in enumerate(DEEP_FIELDS):
        url = f"{OSN_BASE}/{rel}"
        t0 = time.time()
        with fs.open(url, "rb") as f:
            tbl = pq.read_table(f, columns=cols)
        n = tbl.num_rows
        total_raw += n
        flags = tbl["FLAGS"].to_numpy()
        flags_nir = tbl["FLAGS_NIR"].to_numpy()
        mflags = tbl["MASK_FLAGS"].to_numpy()
        mflags_nir = tbl["MASK_FLAGS_NIR"].to_numpy()
        good = (flags == 0) & (flags_nir == 0) & (mflags == 0) & (mflags_nir == 0)

        fl = np.column_stack([tbl[f"BDF_FLUX_DERED_CALIB_{b}"].to_numpy() for b in DEEP_BANDS])
        fe = np.column_stack([tbl[f"BDF_FLUX_ERR_DERED_CALIB_{b}"].to_numpy() for b in DEEP_BANDS])
        good &= np.all(np.isfinite(fl), axis=1) & np.all(np.isfinite(fe) & (fe > 0), axis=1)

        ids.append(tbl["ID"].to_numpy()[good].astype(np.int64))
        ras.append(tbl["RA"].to_numpy()[good].astype(np.float64))
        decs.append(tbl["DEC"].to_numpy()[good].astype(np.float64))
        fields.append(np.full(int(good.sum()), fidx, dtype=np.int8))
        fluxes.append(fl[good].astype(np.float32))
        errs.append(fe[good].astype(np.float32))
        print(f"  {fname}: {n:,} raw -> {int(good.sum()):,} clean ({time.time()-t0:.1f}s)", flush=True)

    out = STAGED_DIR / "deep_y3.npz"
    id_all = np.concatenate(ids)
    # Sort by ID for fast searchsorted lookup during Balrog staging
    order = np.argsort(id_all)
    np.savez(
        out,
        id=id_all[order],
        ra=np.concatenate(ras)[order],
        dec=np.concatenate(decs)[order],
        field=np.concatenate(fields)[order],
        flux=np.concatenate(fluxes)[order],
        flux_err=np.concatenate(errs)[order],
        field_names=np.array([x[0] for x in DEEP_FIELDS]),
        bands=np.array(DEEP_BANDS),
    )
    print(f"Saved {out} ({out.stat().st_size/1e6:.1f} MB): {len(id_all):,} clean / {total_raw:,} total", flush=True)


def stage_wide():
    out_dir = STAGED_DIR / "wide"
    out_dir.mkdir(parents=True, exist_ok=True)
    url = f"{OSN_BASE}/y6a2_files/y6_psf/final_version/metadetect_2024-11-07.hdf5"
    fs = fsspec.filesystem("http", block_size=16 * 1024 * 1024)

    n_grid = 20
    n_fine = 50
    chunk = 8_000_000

    # 1. Measure 20x20 smooth response grid R(s2n, T_ratio) from 1p, 1m, 2p, 2m
    t0 = time.time()
    print("=== Computing 20x20 R(s2n, T_ratio) from 1p/1m/2p/2m ===", flush=True)
    sums_u = {arm: np.zeros((n_grid, n_grid), dtype=np.float64) for arm in ["1p", "1m", "2p", "2m"]}
    cnts_u = {arm: np.zeros((n_grid, n_grid), dtype=np.float64) for arm in ["1p", "1m", "2p", "2m"]}
    sums_w = {arm: np.zeros((n_grid, n_grid), dtype=np.float64) for arm in ["1p", "1m", "2p", "2m"]}
    cnts_w = {arm: np.zeros((n_grid, n_grid), dtype=np.float64) for arm in ["1p", "1m", "2p", "2m"]}
    bin_r_num = np.zeros((4, 4), dtype=np.float64)  # [bin, arm] weighted sum g
    bin_r_den = np.zeros((4, 4), dtype=np.float64)  # [bin, arm] sum w

    with fs.open(url, "rb") as f:
        with h5py.File(f, "r") as h5:
            for aidx, arm in enumerate(["1p", "1m", "2p", "2m"]):
                gkey = "gauss_g_1" if arm[0] == "1" else "gauss_g_2"
                ta = time.time()
                for b in range(4):
                    grp = h5[f"{arm}/tomo_bin_{b}"]
                    n = grp[gkey].shape[0]
                    for s in range(0, n, chunk):
                        e = min(s + chunk, n)
                        g = grp[gkey][s:e].astype(np.float64)
                        w = grp["w"][s:e].astype(np.float64)
                        s2n = grp["gauss_s2n"][s:e].astype(np.float64)
                        tr = grp["gauss_T_ratio"][s:e].astype(np.float64)
                        ix, iy = assign_loggrid(s2n, tr, xsteps=n_grid, ysteps=n_grid)
                        flat = ix * n_grid + iy
                        sums_u[arm] += np.bincount(flat, weights=g, minlength=n_grid * n_grid).reshape(n_grid, n_grid)
                        cnts_u[arm] += np.bincount(flat, minlength=n_grid * n_grid).reshape(n_grid, n_grid)
                        sums_w[arm] += np.bincount(flat, weights=w * g, minlength=n_grid * n_grid).reshape(n_grid, n_grid)
                        cnts_w[arm] += np.bincount(flat, weights=w, minlength=n_grid * n_grid).reshape(n_grid, n_grid)
                        bin_r_num[b, aidx] += np.sum(w * g)
                        bin_r_den[b, aidx] += np.sum(w)
                print(f"  arm {arm} done ({time.time()-ta:.1f}s)", flush=True)

            def _make_r(sdict, cdict):
                m1p = np.divide(sdict["1p"], cdict["1p"], out=np.zeros_like(sdict["1p"]), where=cdict["1p"] > 0)
                m1m = np.divide(sdict["1m"], cdict["1m"], out=np.zeros_like(sdict["1m"]), where=cdict["1m"] > 0)
                m2p = np.divide(sdict["2p"], cdict["2p"], out=np.zeros_like(sdict["2p"]), where=cdict["2p"] > 0)
                m2m = np.divide(sdict["2m"], cdict["2m"], out=np.zeros_like(sdict["2m"]), where=cdict["2m"] > 0)
                r11 = (m1p - m1m) / 0.02
                r22 = (m2p - m2m) / 0.02
                return 0.5 * (r11 + r22), r11, r22

            r_unw, r11_u, r22_u = _make_r(sums_u, cnts_u)
            r_w, r11_w, r22_w = _make_r(sums_w, cnts_w)
            bin_r = 0.5 * (
                (bin_r_num[:, 0] / bin_r_den[:, 0] - bin_r_num[:, 1] / bin_r_den[:, 1]) / 0.02
                + (bin_r_num[:, 2] / bin_r_den[:, 2] - bin_r_num[:, 3] / bin_r_den[:, 3]) / 0.02
            )
            print(f"  Per-bin weighted <R>: {np.round(bin_r, 5)} (total {time.time()-t0:.1f}s)", flush=True)

            # 2. Stream noshear/tomo_bin_{0..3}
            print("=== Staging noshear/tomo_bin_{0..3} ===", flush=True)
            t1 = time.time()
            bin_counts = [h5[f"noshear/tomo_bin_{b}/cell_wide"].shape[0] for b in range(4)]
            n_tot = sum(bin_counts)
            print(f"  noshear counts: {bin_counts}, total={n_tot:,}", flush=True)

            # Pre-allocate memory-mapped .npy files so peak RAM stays tiny
            mm_flux = np.lib.format.open_memmap(out_dir / "flux.npy", mode="w+", dtype=np.float32, shape=(n_tot, 4))
            mm_ferr = np.lib.format.open_memmap(out_dir / "flux_err.npy", mode="w+", dtype=np.float32, shape=(n_tot, 4))
            mm_w = np.lib.format.open_memmap(out_dir / "w.npy", mode="w+", dtype=np.float32, shape=(n_tot,))
            mm_s2n = np.lib.format.open_memmap(out_dir / "s2n.npy", mode="w+", dtype=np.float32, shape=(n_tot,))
            mm_tr = np.lib.format.open_memmap(out_dir / "t_ratio.npy", mode="w+", dtype=np.float32, shape=(n_tot,))
            mm_cw = np.lib.format.open_memmap(out_dir / "cell_wide.npy", mode="w+", dtype=np.int16, shape=(n_tot,))
            mm_bin = np.lib.format.open_memmap(out_dir / "tomo_bin.npy", mode="w+", dtype=np.int8, shape=(n_tot,))

            w_sum_20 = np.zeros((n_grid, n_grid), dtype=np.float64)
            w_cnt_20 = np.zeros((n_grid, n_grid), dtype=np.float64)
            w_sum_50 = np.zeros((n_fine, n_fine), dtype=np.float64)
            w_cnt_50 = np.zeros((n_fine, n_fine), dtype=np.float64)
            w_sq_50 = np.zeros((n_fine, n_fine), dtype=np.float64)

            pchat_wR = np.zeros((4, 1024), dtype=np.float64)
            pchat_w = np.zeros((4, 1024), dtype=np.float64)
            pchat_u = np.zeros((4, 1024), dtype=np.float64)

            offset = 0
            for b in range(4):
                tb = time.time()
                grp = h5[f"noshear/tomo_bin_{b}"]
                n = bin_counts[b]
                for s in range(0, n, chunk):
                    e = min(s + chunk, n)
                    m = e - s
                    cw = grp["cell_wide"][s:e].astype(np.int16)
                    w = grp["w"][s:e].astype(np.float32)
                    s2n = grp["gauss_s2n"][s:e].astype(np.float32)
                    tr = grp["gauss_T_ratio"][s:e].astype(np.float32)
                    fl = np.column_stack([grp[f"pgauss_band_flux_{band}"][s:e].astype(np.float32) for band in WIDE_BANDS])
                    fe = np.column_stack([grp[f"pgauss_band_flux_err_{band}"][s:e].astype(np.float32) for band in WIDE_BANDS])

                    mm_flux[offset:offset + m] = fl
                    mm_ferr[offset:offset + m] = fe
                    mm_w[offset:offset + m] = w
                    mm_s2n[offset:offset + m] = s2n
                    mm_tr[offset:offset + m] = tr
                    mm_cw[offset:offset + m] = cw
                    mm_bin[offset:offset + m] = b

                    ix20, iy20 = assign_loggrid(s2n, tr, xsteps=n_grid, ysteps=n_grid)
                    r_val = r_w[ix20, iy20]
                    w64 = w.astype(np.float64)
                    f20 = ix20 * n_grid + iy20
                    w_sum_20 += np.bincount(f20, weights=w64, minlength=n_grid * n_grid).reshape(n_grid, n_grid)
                    w_cnt_20 += np.bincount(f20, minlength=n_grid * n_grid).reshape(n_grid, n_grid)

                    ix50, iy50 = assign_loggrid(s2n, tr, xsteps=n_fine, ysteps=n_fine)
                    f50 = ix50 * n_fine + iy50
                    w_sum_50 += np.bincount(f50, weights=w64, minlength=n_fine * n_fine).reshape(n_fine, n_fine)
                    w_sq_50 += np.bincount(f50, weights=w64 * w64, minlength=n_fine * n_fine).reshape(n_fine, n_fine)
                    w_cnt_50 += np.bincount(f50, minlength=n_fine * n_fine).reshape(n_fine, n_fine)

                    pchat_wR[b] += np.bincount(cw, weights=w64 * r_val, minlength=1024)
                    pchat_w[b] += np.bincount(cw, weights=w64, minlength=1024)
                    pchat_u[b] += np.bincount(cw, minlength=1024)

                    offset += m
                print(f"  tomo_bin_{b}: {n:,} rows ({time.time()-tb:.1f}s)", flush=True)

            del mm_flux, mm_ferr, mm_w, mm_s2n, mm_tr, mm_cw, mm_bin

            w_grid_20 = np.divide(w_sum_20, w_cnt_20, out=np.zeros_like(w_sum_20), where=w_cnt_20 > 0)
            w_grid_50 = np.divide(w_sum_50, w_cnt_50, out=np.zeros_like(w_sum_50), where=w_cnt_50 > 0)
            w_var_50 = np.divide(w_sq_50, w_cnt_50, out=np.zeros_like(w_sq_50), where=w_cnt_50 > 0) - w_grid_50 ** 2
            w_std_50 = np.sqrt(np.maximum(w_var_50, 0.0))
            rel_std = np.median(w_std_50[w_cnt_50 > 100] / np.maximum(w_grid_50[w_cnt_50 > 100], 1e-12))
            print(f"  w(s2n, T_ratio) 50x50 median relative std within cells: {rel_std:.4f}", flush=True)

            rng = np.random.default_rng(42)
            train_idx = np.sort(rng.choice(n_tot, size=10_000_000, replace=False).astype(np.int32))
            np.save(out_dir / "train_idx_10m.npy", train_idx)

            np.savez(
                out_dir / "response_and_weight_grids.npz",
                r_grid_w=r_w,
                r_grid_unw=r_unw,
                r11_w=r11_w,
                r22_w=r22_w,
                r_counts=cnts_u["1p"],
                bin_r=bin_r,
                w_grid_20=w_grid_20,
                w_cnt_20=w_cnt_20,
                w_grid_50=w_grid_50,
                w_std_50=w_std_50,
                w_cnt_50=w_cnt_50,
                pchat_des_wR=pchat_wR,
                pchat_des_w=pchat_w,
                pchat_des_unw=pchat_u,
                bin_counts=np.array(bin_counts, dtype=np.int64),
            )
            print(f"Wide staging complete ({time.time()-t1:.1f}s)", flush=True)


def stage_balrog():
    out_dir = STAGED_DIR / "balrog"
    out_dir.mkdir(parents=True, exist_ok=True)
    deep = np.load(STAGED_DIR / "deep_y3.npz")
    deep_ids = deep["id"]  # sorted int64
    n_deep = len(deep_ids)
    print(f"Loaded {n_deep:,} clean Y3 deep objects", flush=True)

    mask = hsp.HealSparseMap.read(str(RAW_DIR / "jointmask_DESY6_2024-06-04.hsp"))
    print("Loaded jointmask", flush=True)

    fs = fsspec.filesystem("http", block_size=16 * 1024 * 1024)
    chunk = 8_000_000

    # 1. Injection counts from fiducial_injected_noshear.hdf5
    inj_url = f"{OSN_BASE}/y6a2_files/y6_balrog/Data_catalogs/fiducial_injected_noshear.hdf5"
    print("=== Streaming fiducial_injected_noshear.hdf5 for N_inj ===", flush=True)
    t0 = time.time()
    n_inj_all = np.zeros(n_deep, dtype=np.int32)
    n_inj_masked = np.zeros(n_deep, dtype=np.int32)
    n_inj_goodzp = np.zeros(n_deep, dtype=np.int32)
    n_inj_masked_goodzp = np.zeros(n_deep, dtype=np.int32)
    scheme_counts = {}

    with fs.open(inj_url, "rb") as f:
        with h5py.File(f, "r") as h5:
            n_inj_tot = h5["id"].shape[0]
            for s in range(0, n_inj_tot, chunk):
                e = min(s + chunk, n_inj_tot)
                ids = h5["id"][s:e].astype(np.int64)
                ra = h5["ra"][s:e]
                dec = h5["dec"][s:e]
                bad_zp = h5["flags_bad_zp"][s:e].astype(bool)
                in_m = mask.get_values_pos(ra, dec, lonlat=True).astype(bool)

                pos = np.searchsorted(deep_ids, ids)
                valid = (pos < n_deep) & (deep_ids[np.minimum(pos, n_deep - 1)] == ids)
                p = pos[valid]
                gzp = ~bad_zp[valid]
                im = in_m[valid]

                n_inj_all += np.bincount(p, minlength=n_deep).astype(np.int32)
                n_inj_masked += np.bincount(p[im], minlength=n_deep).astype(np.int32)
                n_inj_goodzp += np.bincount(p[gzp], minlength=n_deep).astype(np.int32)
                n_inj_masked_goodzp += np.bincount(p[im & gzp], minlength=n_deep).astype(np.int32)

                if s == 0:
                    ws = h5["weight_scheme"][:100_000]
                    vals, cnts = np.unique(ws, return_counts=True)
                    scheme_counts = {str(v): int(c) for v, c in zip(vals, cnts)}
                print(f"  inj {e:,}/{n_inj_tot:,} ({time.time()-t0:.1f}s)", flush=True)

    print(f"  Injections matched to clean deep: all={n_inj_all.sum():,}, masked={n_inj_masked.sum():,}, "
          f"goodzp={n_inj_goodzp.sum():,}, masked+goodzp={n_inj_masked_goodzp.sum():,}", flush=True)
    print(f"  Sample weight_scheme breakdown (first 100k): {scheme_counts}", flush=True)

    # 2. Matched-measured detections from fiducial_matched_measured_noshear.hdf5
    meas_url = f"{OSN_BASE}/y6a2_files/y6_balrog/Data_catalogs/fiducial_matched_measured_noshear.hdf5"
    print("=== Streaming fiducial_matched_measured_noshear.hdf5 ===", flush=True)
    t1 = time.time()

    # Keep per-deep-object metadata from Balrog
    flag_cosmos2020 = np.zeros(n_deep, dtype=np.int8)
    flag_paus = np.zeros(n_deep, dtype=np.int8)
    flag_specz = np.zeros(n_deep, dtype=np.int8)
    flag_highqz = np.zeros(n_deep, dtype=np.int8)
    wl_weight = np.full(n_deep, np.nan, dtype=np.float32)
    wl_weight_hqz = np.full(n_deep, np.nan, dtype=np.float32)
    y6_bdf_flux = np.full((n_deep, 4), np.nan, dtype=np.float32)
    y6_bdf_err = np.full((n_deep, 4), np.nan, dtype=np.float32)

    kept_deep_idx = []
    kept_flux = []
    kept_ferr = []
    kept_s2n = []
    kept_tr = []

    with fs.open(meas_url, "rb") as f:
        with h5py.File(f, "r") as h5:
            n_meas_tot = h5["id"].shape[0]
            for s in range(0, n_meas_tot, chunk):
                e = min(s + chunk, n_meas_tot)
                ids = h5["id"][s:e].astype(np.int64)
                pos = np.searchsorted(deep_ids, ids)
                in_deep = (pos < n_deep) & (deep_ids[np.minimum(pos, n_deep - 1)] == ids)

                bad_zp = h5["flags_bad_zp"][s:e].astype(bool)
                mra = h5["meas_ra"][s:e]
                mdec = h5["meas_dec"][s:e]
                in_mask = mask.get_values_pos(mra, mdec, lonlat=True).astype(bool)

                fl = np.column_stack([h5[f"meas_pgauss_band_flux_{b}"][s:e].astype(np.float32) for b in WIDE_BANDS])
                fe = np.column_stack([h5[f"meas_pgauss_band_flux_err_{b}"][s:e].astype(np.float32) for b in WIDE_BANDS])

                # Eq. 1: g,r,z > 15.2, 18.2 < i < 24.7, -1.5 < g-r, r-i, i-z < 4
                # Convert flux -> mag with ZP=30; guard positive fluxes for mag cuts
                with np.errstate(divide="ignore", invalid="ignore"):
                    mag = np.where(fl > 0, 30.0 - 2.5 * np.log10(fl), np.nan)
                mg, mr, mi, mz = mag[:, 0], mag[:, 1], mag[:, 2], mag[:, 3]
                eq1 = (
                    (mg > 15.2) & (mr > 15.2) & (mz > 15.2)
                    & (mi > 18.2) & (mi < 24.7)
                    & (mg - mr > -1.5) & (mg - mr < 4.0)
                    & (mr - mi > -1.5) & (mr - mi < 4.0)
                    & (mi - mz > -1.5) & (mi - mz < 4.0)
                )
                eq1 &= np.all(np.isfinite(fe) & (fe > 0), axis=1)

                keep = in_deep & (~bad_zp) & in_mask & eq1
                idx_k = pos[keep].astype(np.int32)
                s2n = h5["meas_gauss_s2n"][s:e].astype(np.float32)[keep]
                tr = h5["meas_gauss_T_ratio"][s:e].astype(np.float32)[keep]

                kept_deep_idx.append(idx_k)
                kept_flux.append(fl[keep])
                kept_ferr.append(fe[keep])
                kept_s2n.append(s2n)
                kept_tr.append(tr)

                # Update per-deep-object metadata from passing detections
                if len(idx_k) > 0:
                    c20 = (h5["COSMOS2020"][s:e][keep] == 84).astype(np.int8)
                    pau = (h5["PAUS+COSMOS"][s:e][keep] == 84).astype(np.int8)
                    spz = (h5["specZ"][s:e][keep] == 84).astype(np.int8)
                    hqz = (h5["highQz"][s:e][keep] == 84).astype(np.int8)
                    wlw = h5["WL_weight"][s:e][keep].astype(np.float32)
                    wlwh = h5["WL_weight_highQz"][s:e][keep].astype(np.float32)
                    bdf = h5["bdf_flux_deredden"][s:e][keep].astype(np.float32)
                    bdfe = h5["bdf_flux_err"][s:e][keep].astype(np.float32)

                    # Take first occurrence per unique deep_idx in chunk
                    u_idx, first = np.unique(idx_k, return_index=True)
                    flag_cosmos2020[u_idx] = np.maximum(flag_cosmos2020[u_idx], c20[first])
                    flag_paus[u_idx] = np.maximum(flag_paus[u_idx], pau[first])
                    flag_specz[u_idx] = np.maximum(flag_specz[u_idx], spz[first])
                    flag_highqz[u_idx] = np.maximum(flag_highqz[u_idx], hqz[first])
                    wl_weight[u_idx] = wlw[first]
                    wl_weight_hqz[u_idx] = wlwh[first]
                    y6_bdf_flux[u_idx] = bdf[first]
                    y6_bdf_err[u_idx] = bdfe[first]

                print(f"  meas {e:,}/{n_meas_tot:,}, kept so far={sum(len(x) for x in kept_deep_idx):,} ({time.time()-t1:.1f}s)", flush=True)

    d_idx = np.concatenate(kept_deep_idx)
    fl_all = np.concatenate(kept_flux)
    fe_all = np.concatenate(kept_ferr)
    s2n_all = np.concatenate(kept_s2n)
    tr_all = np.concatenate(kept_tr)

    n_det = np.bincount(d_idx, minlength=n_deep).astype(np.int32)
    n_det_deep = int(np.sum(n_det > 0))
    print(f"TOTAL Balrog kept: {len(d_idx):,} detections (DES Table 1: 41,013,618), "
          f"{n_det_deep:,} unique deep objects (DES Table 1: 489,886)", flush=True)

    np.save(out_dir / "deep_idx.npy", d_idx)
    np.save(out_dir / "flux.npy", fl_all)
    np.save(out_dir / "flux_err.npy", fe_all)
    np.save(out_dir / "s2n.npy", s2n_all)
    np.save(out_dir / "t_ratio.npy", tr_all)
    np.savez(
        out_dir / "deep_meta.npz",
        n_inj_all=n_inj_all,
        n_inj_masked=n_inj_masked,
        n_inj_goodzp=n_inj_goodzp,
        n_inj_masked_goodzp=n_inj_masked_goodzp,
        n_det=n_det,
        flag_cosmos2020=flag_cosmos2020,
        flag_paus=flag_paus,
        flag_specz=flag_specz,
        flag_highqz=flag_highqz,
        wl_weight=wl_weight,
        wl_weight_highqz=wl_weight_hqz,
        y6_bdf_flux=y6_bdf_flux,
        y6_bdf_err=y6_bdf_err,
    )
    print(f"Balrog staging complete ({time.time()-t0:.1f}s)", flush=True)


def _download_file(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  Using existing {dest.name} ({dest.stat().st_size/1e6:.1f} MB)", flush=True)
        return
    print(f"  Downloading {url} -> {dest}", flush=True)
    t0 = time.time()
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "narcissus-desy6-validation"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        while True:
            buf = resp.read(1 << 22)
            if not buf:
                break
            out.write(buf)
    tmp.rename(dest)
    print(f"  Done {dest.name}: {dest.stat().st_size/1e6:.1f} MB in {time.time()-t0:.1f}s", flush=True)


def _xyz(ra_deg, dec_deg):
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    c = np.cos(dec)
    return np.column_stack([c * np.cos(ra), c * np.sin(ra), np.sin(dec)])


def stage_cosmos2020():
    base = "https://irsa.ipac.caltech.edu/data/COSMOS/tables/cosmos2020"
    files = [
        ("COSMOS2020_FARMER_R1_v2.2_p3.fits.gz", f"{base}/COSMOS2020_FARMER_R1_v2.2_p3.fits.gz"),
        ("COSMOS2020_CLASSIC_R1_v2.2_p3.fits.gz", f"{base}/COSMOS2020_CLASSIC_R1_v2.2_p3.fits.gz"),
        ("COSMOS2020_FARMER_R1_v2.1_LEPHARE_PZ_p3.fits.gz", f"{base}/PZ/COSMOS2020_FARMER_R1_v2.1_LEPHARE_PZ_p3.fits.gz"),
        ("COSMOS2020_CLASSIC_R1_v2.1_LEPHARE_PZ_p3.fits.gz", f"{base}/PZ/COSMOS2020_CLASSIC_R1_v2.1_LEPHARE_PZ_p3.fits.gz"),
    ]
    for name, url in files:
        _download_file(url, RAW_DIR / name)

    deep = np.load(STAGED_DIR / "deep_y3.npz")
    meta = np.load(STAGED_DIR / "balrog" / "deep_meta.npz")
    # Restrict matching to COSMOS deep objects with >=1 Balrog detection (field == 0)
    cos_mask = (deep["field"] == 0) & (meta["n_det"] > 0)
    cos_idx = np.flatnonzero(cos_mask)
    cos_xyz = _xyz(deep["ra"][cos_idx], deep["dec"][cos_idx])
    print(f"Matching {len(cos_idx):,} detected COSMOS deep objects against COSMOS2020...", flush=True)

    # Read FARMER v2.2 catalog
    with fits.open(RAW_DIR / "COSMOS2020_FARMER_R1_v2.2_p3.fits.gz", memmap=False) as hdul:
        d = hdul[1].data
        f_id = np.asarray(d["ID"], dtype=np.int64)
        f_ra = np.asarray(d["ALPHA_J2000"], dtype=np.float64)
        f_dec = np.asarray(d["DELTA_J2000"], dtype=np.float64)
        f_zpdf = np.asarray(d["lp_zPDF"], dtype=np.float32)
        f_zbest = np.asarray(d["lp_zBEST"], dtype=np.float32)
    print(f"  Loaded FARMER: {len(f_id):,} rows", flush=True)

    tree_f = cKDTree(_xyz(f_ra, f_dec))
    rad_075 = 2.0 * np.sin(np.deg2rad(0.75 / 3600.0) / 2.0)
    dist_f, idx_f = tree_f.query(cos_xyz, distance_upper_bound=rad_075)
    hit_f = np.isfinite(dist_f)

    # Read CLASSIC v2.2 catalog
    with fits.open(RAW_DIR / "COSMOS2020_CLASSIC_R1_v2.2_p3.fits.gz", memmap=False) as hdul:
        d = hdul[1].data
        c_id = np.asarray(d["ID"], dtype=np.int64)
        c_ra = np.asarray(d["ALPHA_J2000"], dtype=np.float64)
        c_dec = np.asarray(d["DELTA_J2000"], dtype=np.float64)
        c_zpdf = np.asarray(d["lp_zPDF"], dtype=np.float32)
        c_zbest = np.asarray(d["lp_zBEST"], dtype=np.float32)
    print(f"  Loaded CLASSIC: {len(c_id):,} rows", flush=True)

    tree_c = cKDTree(_xyz(c_ra, c_dec))
    rad_100 = 2.0 * np.sin(np.deg2rad(1.0 / 3600.0) / 2.0)
    dist_c, idx_c = tree_c.query(cos_xyz, distance_upper_bound=rad_100)
    hit_c = np.isfinite(dist_c)

    des_c20 = meta["flag_cosmos2020"][cos_idx].astype(bool)
    print(f"  DES COSMOS2020 flag: {des_c20.sum():,}", flush=True)
    print(f"  FARMER <=0.75\": {hit_f.sum():,} (overlap w/ DES flag: {(hit_f & des_c20).sum():,})", flush=True)
    print(f"  CLASSIC <=1.00\": {hit_c.sum():,} (overlap w/ DES flag: {(hit_c & des_c20).sum():,})", flush=True)

    # Load full LePhare P(z) for matched objects (FARMER preferred, CLASSIC fallback)
    use_f = hit_f & (f_zpdf[np.minimum(idx_f, len(f_id) - 1)] > 0)
    use_c = (~use_f) & hit_c & (c_zpdf[np.minimum(idx_c, len(c_id) - 1)] > 0)
    # Note: if lp_zPDF is valid, prefer FARMER when hit_f, else CLASSIC when hit_c
    z_point = np.full(len(cos_idx), np.nan, dtype=np.float32)
    z_best = np.full(len(cos_idx), np.nan, dtype=np.float32)
    source = np.zeros(len(cos_idx), dtype=np.int8)  # 0=none, 1=FARMER, 2=CLASSIC

    f_match_rows = idx_f[use_f]
    z_point[use_f] = f_zpdf[f_match_rows]
    z_best[use_f] = f_zbest[f_match_rows]
    source[use_f] = 1

    c_match_rows = idx_c[use_c]
    z_point[use_c] = c_zpdf[c_match_rows]
    z_best[use_c] = c_zbest[c_match_rows]
    source[use_c] = 2

    # Inspect and extract full p(z)
    with fits.open(RAW_DIR / "COSMOS2020_FARMER_R1_v2.1_LEPHARE_PZ_p3.fits.gz", memmap=False) as hdul:
        # Usually HDU 1 has Z grid or PDFs; inspect columns
        print("  FARMER PZ HDUs:", [(i, h.name, getattr(h.data, "shape", None)) for i, h in enumerate(hdul)], flush=True)
        # In Weaver+22 COSMOS2020 PZ files, Primary or HDU1 is a 2D image [N_obj+1, 601] where row 0 is z grid!
        arr_f = np.asarray(hdul[0].data if hdul[0].data is not None else hdul[1].data)
        print("  FARMER PZ array shape:", arr_f.shape, arr_f.dtype, flush=True)
        if arr_f.ndim == 2 and arr_f.shape[0] == len(f_id) + 1:
            z_grid_pz = arr_f[0].astype(np.float32)
            pz_f_all = arr_f[1:]
        else:
            # Fallback if table with ID / PZ
            z_grid_pz = np.arange(0.0, 6.005, 0.01, dtype=np.float32)
            pz_f_all = arr_f

        n_z_pz = pz_f_all.shape[1]
        full_pz = np.zeros((len(cos_idx), n_z_pz), dtype=np.float32)
        if pz_f_all.shape[0] == len(f_id):
            full_pz[use_f] = pz_f_all[f_match_rows].astype(np.float32)
        else:
            # Match by ID if v2.1 vs v2.2 lengths differ
            print(f"  NOTE: FARMER PZ rows ({pz_f_all.shape[0]}) != v2.2 rows ({len(f_id)}); matching via ID-1", flush=True)
            fid_m = f_id[f_match_rows] - 1
            ok = (fid_m >= 0) & (fid_m < pz_f_all.shape[0])
            idx_uf = np.flatnonzero(use_f)
            full_pz[idx_uf[ok]] = pz_f_all[fid_m[ok]].astype(np.float32)

    with fits.open(RAW_DIR / "COSMOS2020_CLASSIC_R1_v2.1_LEPHARE_PZ_p3.fits.gz", memmap=False) as hdul:
        arr_c = np.asarray(hdul[0].data if hdul[0].data is not None else hdul[1].data)
        print("  CLASSIC PZ array shape:", arr_c.shape, arr_c.dtype, flush=True)
        if arr_c.ndim == 2 and arr_c.shape[0] == len(c_id) + 1:
            pz_c_all = arr_c[1:]
        else:
            pz_c_all = arr_c
        if pz_c_all.shape[0] == len(c_id):
            full_pz[use_c] = pz_c_all[c_match_rows].astype(np.float32)
        else:
            cid_m = c_id[c_match_rows] - 1
            ok = (cid_m >= 0) & (cid_m < pz_c_all.shape[0])
            idx_uc = np.flatnonzero(use_c)
            full_pz[idx_uc[ok]] = pz_c_all[cid_m[ok]].astype(np.float32)

    # Keep only matched objects
    has_match = source > 0
    out = STAGED_DIR / "cosmos2020_matched.npz"
    np.savez(
        out,
        deep_idx=cos_idx[has_match].astype(np.int32),
        z_point=z_point[has_match],
        z_best=z_best[has_match],
        source=source[has_match],
        z_grid_pz=z_grid_pz,
        full_pz=full_pz[has_match],
        des_flag=des_c20[has_match],
    )
    print(f"Saved {out} ({out.stat().st_size/1e6:.1f} MB): {int(has_match.sum()):,} matched "
          f"(FARMER={int(use_f.sum()):,}, CLASSIC={int(use_c.sum()):,}, "
          f"nonzero_pz={int((full_pz[has_match].sum(axis=1) > 0).sum()):,})", flush=True)


def stage_specz():
    """Fetch public spectroscopic catalogs from VizieR US mirror and cross-match to DES deep fields."""
    import urllib.parse

    deep = np.load(STAGED_DIR / "deep_y3.npz")
    meta = np.load(STAGED_DIR / "balrog" / "deep_meta.npz")
    det_idx = np.flatnonzero(meta["n_det"] > 0)
    det_xyz = _xyz(deep["ra"][det_idx], deep["dec"][det_idx])

    base_url = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
    spec_dir = RAW_DIR / "specz"
    spec_dir.mkdir(parents=True, exist_ok=True)

    # (name, vizier_table, z_col, q_col, q_mode)
    catalogs = [
        ("c3r2_dr1", "J/ApJ/841/111/table3", "zspec", "Qual", "c3r2"),
        ("c3r2_dr2", "J/ApJ/877/81/table6", "zspec", "Qual", "c3r2"),
        ("c3r2_dr3", "J/ApJS/256/9/table4", "zspec", "Qual", "c3r2"),
        ("zcosmos_dr3", "J/ApJS/172/70/zcosmos3", "z", "CC", "zcosmos"),
        ("vvds_cdfs", "J/A+A/559/A14/cdfsdeep", "z", "f_z", "vvds"),
        ("vvds_f02deep", "J/A+A/559/A14/f02deep", "z", "f_z", "vvds"),
        ("vvds_f02udeep", "J/A+A/559/A14/f02udeep", "z", "f_z", "vvds"),
        ("vipers_w1", "J/A+A/609/A84/vipersw1", "zsp", "zflg", "vvds"),
        ("vipers_w4", "J/A+A/609/A84/vipersw4", "zsp", "zflg", "vvds"),
    ]

    all_ra, all_dec, all_z, all_src = [], [], [], []
    for sidx, (name, table, zcol, qcol, qmode) in enumerate(catalogs):
        dest = spec_dir / f"{name}.tsv"
        if not dest.exists() or dest.stat().st_size == 0:
            params = urllib.parse.urlencode({
                "-source": table,
                "-out": f"_RAJ2000,_DEJ2000,{zcol},{qcol}",
                "-out.max": "unlimited",
                "-out.form": "Tab-Separated-Values",
            })
            url = f"{base_url}?{params}"
            print(f"  Fetching VizieR: {name} ({table})...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "narcissus-desy6-validation"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = resp.read()
            dest.write_bytes(data)
            print(f"    -> {len(data)/1e6:.2f} MB", flush=True)
        else:
            print(f"  Using cached {dest.name} ({dest.stat().st_size/1e6:.2f} MB)", flush=True)

        ras, decs, zs = [], [], []
        header_seen = False
        skip_units = 0
        for ln in dest.read_text(errors="ignore").splitlines():
            if not ln or ln.startswith("#"):
                continue
            if not header_seen:
                if ln.startswith("_RAJ2000"):
                    header_seen = True
                    skip_units = 2  # skip units line and dashes line
                continue
            if skip_units > 0:
                skip_units -= 1
                continue
            parts = ln.split("\t")
            if len(parts) < 4:
                continue
            try:
                r = float(parts[0].strip())
                d = float(parts[1].strip())
                z = float(parts[2].strip())
                q = float(parts[3].strip())
            except ValueError:
                continue
            if not (np.isfinite(r) and np.isfinite(d) and np.isfinite(z) and 0.0 < z < 6.0):
                continue
            if qmode == "c3r2":
                if q < 3.0:
                    continue
            elif qmode == "zcosmos":
                qmod = q % 10.0
                if not (3.0 <= qmod < 5.0 or abs(qmod - 2.5) < 0.05 or abs(qmod - 9.5) < 0.05):
                    continue
            elif qmode == "vvds":
                qmod = q % 10.0
                if not (3.0 <= qmod < 5.0 or qmod >= 9.0):
                    continue
            ras.append(r)
            decs.append(d)
            zs.append(z)
        print(f"    Parsed {name}: {len(zs):,} high-Q spectra", flush=True)
        if zs:
            all_ra.append(np.array(ras, dtype=np.float64))
            all_dec.append(np.array(decs, dtype=np.float64))
            all_z.append(np.array(zs, dtype=np.float32))
            all_src.append(np.full(len(zs), sidx, dtype=np.int8))

    if not all_z:
        raise RuntimeError("No spectra loaded from VizieR!")

    s_ra = np.concatenate(all_ra)
    s_dec = np.concatenate(all_dec)
    s_z = np.concatenate(all_z)
    s_src = np.concatenate(all_src)

    rad_100 = 2.0 * np.sin(np.deg2rad(1.0 / 3600.0) / 2.0)
    tree_s = cKDTree(_xyz(s_ra, s_dec))
    dist, idx = tree_s.query(det_xyz, distance_upper_bound=rad_100)
    hit = np.isfinite(dist)

    matched_deep_idx = det_idx[hit].astype(np.int32)
    matched_z = s_z[idx[hit]]
    matched_src = s_src[idx[hit]]

    des_sp = meta["flag_specz"][det_idx].astype(bool)
    fnames = deep["field_names"]
    fld = deep["field"][det_idx]
    print(f"\nSpec-z match summary (total matched={hit.sum():,}, DES specZ flag={des_sp.sum():,}):", flush=True)
    for fi, fn in enumerate(fnames):
        m = fld == fi
        print(f"  {fn}: matched={int((hit & m).sum()):,}, DES_flag={int((des_sp & m).sum()):,}, "
              f"overlap={int((hit & des_sp & m).sum()):,}", flush=True)

    out = STAGED_DIR / "specz_matched.npz"
    np.savez(
        out,
        deep_idx=matched_deep_idx,
        z_spec=matched_z,
        source=matched_src,
        source_names=np.array([q[0] for q in catalogs]),
    )
    print(f"Saved {out} ({out.stat().st_size/1e6:.2f} MB)", flush=True)


def print_manifest():
    records = []
    for base in [RAW_DIR, STAGED_DIR]:
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file():
                sz = p.stat().st_size
                h = sha256_file(p)
                records.append({"path": str(p.relative_to(SCRATCH_DIR)), "bytes": sz, "sha256": h})
                print(f"{sz/1e6:9.2f} MB  {h[:16]}  {p.relative_to(SCRATCH_DIR)}")
    out = STAGED_DIR / "manifest.json"
    out.write_text(json.dumps(records, indent=2))
    print(f"Total size: {sum(r['bytes'] for r in records)/1e9:.2f} GB -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["deep", "wide", "balrog", "cosmos2020", "specz", "manifest"])
    args = ap.parse_args()
    {
        "deep": stage_deep,
        "wide": stage_wide,
        "balrog": stage_balrog,
        "cosmos2020": stage_cosmos2020,
        "specz": stage_specz,
        "manifest": print_manifest,
    }[args.step]()


if __name__ == "__main__":
    main()
