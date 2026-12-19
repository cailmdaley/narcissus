#!/usr/bin/env python3
"""Extract strictly non-shear 2D (S/N, T/T_PSF) occupancy grids from UNIONS v2.1.0.

Reads ONLY non-shear columns from the calibrated v2.1.0 release-line patches:
  - galaxies.parquet: RA, Dec, w, SNR, SIZE_RATIO, TOM_BIN_ID
  - stars.parquet:    RA, DEC, HSM_T_PSF, HSM_FLAG_STAR, HSM_FLAG_PSF

Never opens unblinded shear columns (e1, e2, R_DIAG, etc.) or unions.blind.json.
Produces compact .npz occupancy grids on:
  1. A universal fine log-spaced grid (102 S/N x 82 size) with underflow/overflow bins,
     for samples [all, tomo, bin0, bin1, bin2, bin3, bin4] and 5 PSF FWHM strata
     [all, <0.65", 0.65-0.75", 0.75-0.85", >=0.85"].
  2. Exact unbinned counts and sums of release weights on the exact dark-rc2 quantile
     grids (6x5, 10x10, 20x20 shared and per-bin, Track M 6x5) and gain.npz 8x6 edges.
  3. Both the full 98-patch release_line (4,356.5 deg^2, 243.4M galaxies) and the
     pure 42-patch stack_4 (v2.1.0-rc.2) subset.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import healpy as hp
import numpy as np
import pandas as pd

NSIDE_TPSF = 512
FWHM_FROM_SIGMA = 2.3548200450309493
SAMPLE_NAMES = ("all", "tomo", "bin0", "bin1", "bin2", "bin3", "bin4")


def _cell_index_2d(
    snr: np.ndarray, size: np.ndarray, snr_edges: np.ndarray, size_edges: np.ndarray
) -> np.ndarray:
    return np.searchsorted(snr_edges, snr) * (len(size_edges) + 1) + np.searchsorted(
        size_edges, size
    )


def _load_local_fwhm(stars_path: Path, ra_gal: np.ndarray, dec_gal: np.ndarray) -> np.ndarray:
    """Local PSF FWHM [arcsec] per galaxy from patch stars.parquet on NSIDE=512 pixels."""
    st = pd.read_parquet(
        stars_path,
        columns=["RA", "DEC", "HSM_T_PSF", "HSM_FLAG_STAR", "HSM_FLAG_PSF"],
    )
    ok = (
        (st["HSM_FLAG_STAR"] == 0)
        & (st["HSM_FLAG_PSF"] == 0)
        & np.isfinite(st["HSM_T_PSF"])
        & (st["HSM_T_PSF"] > 0.01)
        & (st["HSM_T_PSF"] < 2.0)
    )
    st = st.loc[ok]
    if len(st) == 0:
        return np.full(len(ra_gal), np.nan, dtype=np.float64)
    t_vals = st["HSM_T_PSF"].to_numpy(dtype=np.float64)
    med = float(np.median(t_vals))
    spix = hp.ang2pix(
        NSIDE_TPSF,
        st["RA"].to_numpy(dtype=np.float64),
        st["DEC"].to_numpy(dtype=np.float64),
        lonlat=True,
    )
    upix, inv = np.unique(spix, return_inverse=True)
    cnt = np.bincount(inv)
    val = np.bincount(inv, weights=t_vals) / cnt
    gpix = hp.ang2pix(NSIDE_TPSF, ra_gal, dec_gal, lonlat=True)
    idx = np.searchsorted(upix, gpix)
    idx_clip = np.clip(idx, 0, len(upix) - 1)
    t_psf = np.where(upix[idx_clip] == gpix, val[idx_clip], med)
    return FWHM_FROM_SIGMA * np.sqrt(np.maximum(t_psf, 0.0) / 2.0)


def _process_unit(args: tuple[str, str, dict[str, Any]]) -> dict[str, Any]:
    uid, unit_dir_str, edges_cfg = args
    udir = Path(unit_dir_str)
    gal = pd.read_parquet(
        udir / "galaxies.parquet",
        columns=["RA", "Dec", "w", "SNR", "SIZE_RATIO", "TOM_BIN_ID"],
    )
    ra = gal["RA"].to_numpy(dtype=np.float64)
    dec = gal["Dec"].to_numpy(dtype=np.float64)
    w = gal["w"].to_numpy(dtype=np.float64)
    snr = gal["SNR"].to_numpy(dtype=np.float64)
    sz = gal["SIZE_RATIO"].to_numpy(dtype=np.float64)
    tom = gal["TOM_BIN_ID"].to_numpy(dtype=np.int32)
    fwhm = _load_local_fwhm(udir / "stars.parquet", ra, dec)

    ok = np.isfinite(w) & np.isfinite(snr) & np.isfinite(sz) & (w >= 0.0)
    w, snr, sz, tom, fwhm = w[ok], snr[ok], sz[ok], tom[ok], fwhm[ok]

    fine_sn = np.asarray(edges_cfg["fine_snr_edges"], dtype=np.float64)
    fine_sz = np.asarray(edges_cfg["fine_size_edges"], dtype=np.float64)
    fwhm_edges = np.asarray(edges_cfg["fwhm_split_edges"], dtype=np.float64)
    n_fs = len(fine_sn) - 1
    n_fz = len(fine_sz) - 1
    n_fw = len(fwhm_edges) - 1  # 4 strata; index 0 is all_fwhm, 1..4 are strata

    isn = np.clip(np.searchsorted(fine_sn, snr, side="right") - 1, 0, n_fs - 1)
    isz = np.clip(np.searchsorted(fine_sz, sz, side="right") - 1, 0, n_fz - 1)
    flat_f = isn * n_fz + isz
    fw_bin = np.where(
        np.isfinite(fwhm),
        np.clip(np.searchsorted(fwhm_edges, fwhm, side="right") - 1, 0, n_fw - 1),
        -1,
    )

    # Fine grid arrays: (7 samples, 5 fwhm [0=all, 1..4=strata], n_fs, n_fz)
    fine_cnt = np.zeros((7, n_fw + 1, n_fs, n_fz), dtype=np.int64)
    fine_sw = np.zeros((7, n_fw + 1, n_fs, n_fz), dtype=np.float64)
    fine_sw2 = np.zeros((7, n_fw + 1, n_fs, n_fz), dtype=np.float64)
    fwhm_stats = np.zeros((7, n_fw + 1, 4), dtype=np.float64)  # cnt, sw, sw*fwhm, sw*fwhm^2

    sample_masks = [
        np.ones(len(w), dtype=bool),
        tom > 0,
        tom == 0,
        tom == 1,
        tom == 2,
        tom == 3,
        tom == 4,
    ]

    for si, sm in enumerate(sample_masks):
        if not np.any(sm):
            continue
        ff = flat_f[sm]
        ws = w[sm]
        fws = fwhm[sm]
        fwb = fw_bin[sm]

        # All FWHM (index 0)
        fine_cnt[si, 0] = np.bincount(ff, minlength=n_fs * n_fz).reshape(n_fs, n_fz)
        fine_sw[si, 0] = np.bincount(ff, weights=ws, minlength=n_fs * n_fz).reshape(n_fs, n_fz)
        fine_sw2[si, 0] = np.bincount(ff, weights=ws * ws, minlength=n_fs * n_fz).reshape(
            n_fs, n_fz
        )
        ok_f = np.isfinite(fws)
        if np.any(ok_f):
            wf = ws[ok_f]
            ff_v = fws[ok_f]
            fwhm_stats[si, 0, 0] = float(ok_f.sum())
            fwhm_stats[si, 0, 1] = float(wf.sum())
            fwhm_stats[si, 0, 2] = float((wf * ff_v).sum())
            fwhm_stats[si, 0, 3] = float((wf * ff_v * ff_v).sum())

        for fi in range(n_fw):
            mf = fwb == fi
            if not np.any(mf):
                continue
            ff_m = ff[mf]
            ws_m = ws[mf]
            fws_m = fws[mf]
            fine_cnt[si, fi + 1] = np.bincount(ff_m, minlength=n_fs * n_fz).reshape(n_fs, n_fz)
            fine_sw[si, fi + 1] = np.bincount(
                ff_m, weights=ws_m, minlength=n_fs * n_fz
            ).reshape(n_fs, n_fz)
            fine_sw2[si, fi + 1] = np.bincount(
                ff_m, weights=ws_m * ws_m, minlength=n_fs * n_fz
            ).reshape(n_fs, n_fz)
            fwhm_stats[si, fi + 1, 0] = float(len(ws_m))
            fwhm_stats[si, fi + 1, 1] = float(ws_m.sum())
            fwhm_stats[si, fi + 1, 2] = float((ws_m * fws_m).sum())
            fwhm_stats[si, fi + 1, 3] = float((ws_m * fws_m * fws_m).sum())

    # Exact unbinned accumulation on dark-rc2 shared grids: (7 samples, 5 fwhm, nc)
    shared_out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for gname, gdef in edges_cfg["shared"].items():
        es = np.asarray(gdef["snr"], dtype=np.float64)
        ez = np.asarray(gdef["size"], dtype=np.float64)
        nc = (len(es) + 1) * (len(ez) + 1)
        cb = _cell_index_2d(snr, sz, es, ez)
        g_cnt = np.zeros((7, n_fw + 1, nc), dtype=np.int64)
        g_sw = np.zeros((7, n_fw + 1, nc), dtype=np.float64)
        for si, sm in enumerate(sample_masks):
            if not np.any(sm):
                continue
            cs = cb[sm]
            ws = w[sm]
            fwb = fw_bin[sm]
            g_cnt[si, 0] = np.bincount(cs, minlength=nc)
            g_sw[si, 0] = np.bincount(cs, weights=ws, minlength=nc)
            for fi in range(n_fw):
                mf = fwb == fi
                if np.any(mf):
                    g_cnt[si, fi + 1] = np.bincount(cs[mf], minlength=nc)
                    g_sw[si, fi + 1] = np.bincount(cs[mf], weights=ws[mf], minlength=nc)
        shared_out[gname] = (g_cnt, g_sw)

    # Exact unbinned accumulation on per-bin grids: (4 z-bins, 5 fwhm, nc)
    perbin_out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for gname, bdict in edges_cfg["per_bin"].items():
        es0 = np.asarray(bdict["bin1"]["snr"], dtype=np.float64)
        ez0 = np.asarray(bdict["bin1"]["size"], dtype=np.float64)
        nc = (len(es0) + 1) * (len(ez0) + 1)
        g_cnt = np.zeros((4, n_fw + 1, nc), dtype=np.int64)
        g_sw = np.zeros((4, n_fw + 1, nc), dtype=np.float64)
        for zi in range(4):
            mz = tom == (zi + 1)
            if not np.any(mz):
                continue
            bkey = f"bin{zi + 1}"
            es = np.asarray(bdict[bkey]["snr"], dtype=np.float64)
            ez = np.asarray(bdict[bkey]["size"], dtype=np.float64)
            cs = _cell_index_2d(snr[mz], sz[mz], es, ez)
            ws = w[mz]
            fwb = fw_bin[mz]
            g_cnt[zi, 0] = np.bincount(cs, minlength=nc)
            g_sw[zi, 0] = np.bincount(cs, weights=ws, minlength=nc)
            for fi in range(n_fw):
                mf = fwb == fi
                if np.any(mf):
                    g_cnt[zi, fi + 1] = np.bincount(cs[mf], minlength=nc)
                    g_sw[zi, fi + 1] = np.bincount(cs[mf], weights=ws[mf], minlength=nc)
        perbin_out[gname] = (g_cnt, g_sw)

    return {
        "uid": uid,
        "n_rows": len(w),
        "fine_cnt": fine_cnt,
        "fine_sw": fine_sw,
        "fine_sw2": fine_sw2,
        "fwhm_stats": fwhm_stats,
        "shared": shared_out,
        "per_bin": perbin_out,
    }


def _aggregate_and_save(
    results: list[dict[str, Any]],
    edges_cfg: dict[str, Any],
    out_prefix: Path,
    subset_name: str,
) -> None:
    fine_cnt = sum(r["fine_cnt"] for r in results)
    fine_sw = sum(r["fine_sw"] for r in results)
    fine_sw2 = sum(r["fine_sw2"] for r in results)
    fwhm_stats = sum(r["fwhm_stats"] for r in results)

    np.savez_compressed(
        out_prefix.with_name(f"{out_prefix.name}_fine.npz"),
        subset=subset_name,
        n_units=len(results),
        sample_names=np.array(SAMPLE_NAMES),
        fwhm_labels=np.array(["all", *edges_cfg["fwhm_split_labels"]]),
        fwhm_split_edges=np.asarray(edges_cfg["fwhm_split_edges"], dtype=np.float64),
        snr_edges=np.asarray(edges_cfg["fine_snr_edges"], dtype=np.float64),
        size_edges=np.asarray(edges_cfg["fine_size_edges"], dtype=np.float64),
        cnt=fine_cnt,
        sum_w=fine_sw,
        sum_w2=fine_sw2,
        fwhm_stats=fwhm_stats,
    )

    grid_payload: dict[str, Any] = {
        "subset": subset_name,
        "n_units": len(results),
        "sample_names": np.array(SAMPLE_NAMES),
        "fwhm_labels": np.array(["all", *edges_cfg["fwhm_split_labels"]]),
    }
    for gname, gdef in edges_cfg["shared"].items():
        grid_payload[f"shared_{gname}_snr_edges"] = np.asarray(gdef["snr"], dtype=np.float64)
        grid_payload[f"shared_{gname}_size_edges"] = np.asarray(gdef["size"], dtype=np.float64)
        grid_payload[f"shared_{gname}_cnt"] = sum(r["shared"][gname][0] for r in results)
        grid_payload[f"shared_{gname}_sum_w"] = sum(r["shared"][gname][1] for r in results)
    for gname, bdict in edges_cfg["per_bin"].items():
        for zi in range(4):
            bkey = f"bin{zi + 1}"
            grid_payload[f"perbin_{gname}_{bkey}_snr_edges"] = np.asarray(
                bdict[bkey]["snr"], dtype=np.float64
            )
            grid_payload[f"perbin_{gname}_{bkey}_size_edges"] = np.asarray(
                bdict[bkey]["size"], dtype=np.float64
            )
        grid_payload[f"perbin_{gname}_cnt"] = sum(r["per_bin"][gname][0] for r in results)
        grid_payload[f"perbin_{gname}_sum_w"] = sum(r["per_bin"][gname][1] for r in results)

    np.savez_compressed(
        out_prefix.with_name(f"{out_prefix.name}_exact_grids.npz"), **grid_payload
    )

    print(f"\n=== {subset_name} ({len(results)} patches) ===", flush=True)
    for si, sname in enumerate(SAMPLE_NAMES):
        c_tot = int(fine_cnt[si, 0].sum())
        w_tot = float(fine_sw[si, 0].sum())
        fs = fwhm_stats[si, 0]
        f_mean = fs[2] / max(fs[1], 1e-30)
        f_std = np.sqrt(max(fs[3] / max(fs[1], 1e-30) - f_mean * f_mean, 0.0))
        print(
            f"  {sname:5s}: N={c_tot:11,d}  sum_w={w_tot:14.1f}  "
            f"FWHM={f_mean:.4f} +/- {f_std:.4f}\"",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--cal-root", type=Path, required=True)
    ap.add_argument("--edges-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "16")))
    args = ap.parse_args()

    t0 = time.perf_counter()
    manifest = json.loads(args.manifest.read_text())
    edges_cfg = json.loads(args.edges_json.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rl_uids = manifest["unions"]["release_line"]
    s4_set = set(manifest["unions"]["stack_4"])
    tasks = [(uid, str(args.cal_root / uid), edges_cfg) for uid in rl_uids]

    print(
        f"[real-occ] Processing {len(tasks)} release_line patches on {args.workers} workers...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(_process_unit, tasks))
    print(f"[real-occ] Read all {len(results)} patches in {time.perf_counter() - t0:.1f}s", flush=True)

    _aggregate_and_save(
        results, edges_cfg, args.out_dir / "unions_v210_release_line", "release_line"
    )
    s4_results = [r for r in results if r["uid"] in s4_set]
    _aggregate_and_save(s4_results, edges_cfg, args.out_dir / "unions_v210_stack4", "stack_4")
    print(f"[real-occ] Done in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
