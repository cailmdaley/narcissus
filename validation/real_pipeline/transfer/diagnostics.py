"""Item 1 diagnostics: per-tile and per-block m scatter, tile conditions, and Balrog completeness.

Computes exact mean-form metacalibration shear bias m per tile (with 4x4 spatial
sub-tile jackknife errors that preserve paired-arm noise cancellation) and per block,
measures excess scatter over internal noise, regresses tile-level m and Balrog
detection completeness against observable tile conditions, and saves compact JSON
results for downstream modelling and plotting.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from ..baselines import DESWeightTable, fit_des_table
from ..cache import load_balrog_truth_match, load_obs, load_tile_metadata, load_truth
from ..schema import (
    ARMS,
    BRANCH_SUFFIX,
    BRANCHES,
    CACHE_DIR,
    H_MCAL,
    Z_BIN_NAMES,
)
from ..scorer import _metrics_from_sums, _UnitAccum, assign_z_bins, preselect_mask
from ..split import tiles_for_split

DIAG_COLS: tuple[str, ...] = (
    "XWIN_WORLD",
    "YWIN_WORLD",
    "FLAGS",
    "PRIMARY",
    "MASK_4_Stars",
    "N_EPOCH",
    "NGMIX_N_EPOCH",
    "MAG_AUTO",
    "NGMIX_MCAL_TYPES_FAIL",
    "NGMIX_G1_PSF_ORIG_NOSHEAR",
    "NGMIX_G2_PSF_ORIG_NOSHEAR",
    "NGMIX_T_PSF_RECONV_NOSHEAR",
    "TILE_SEEING_FWHM",
    "TILE_DEPTH_MAG",
    "TILE_DET_DENSITY",
    *(
        f"{p}_{s}"
        for s in BRANCH_SUFFIX.values()
        for p in (
            "NGMIX_G1",
            "NGMIX_G2",
            "NGMIX_FLAGS",
            "NGMIX_T",
            "NGMIX_FLUX",
            "NGMIX_FLUX_ERR",
        )
    ),
)

CONDITION_NAMES: tuple[str, ...] = (
    "seeing_fwhm",
    "depth_mag",
    "det_density",
    "star_mask_frac",
    "star_density",
    "epoch_mean",
    "psf_e_rms",
)


def _spatial_patch_ids(
    ra: np.ndarray,
    dec: np.ndarray,
    ra_min: float,
    ra_max: float,
    dec_min: float,
    dec_max: float,
    n_side: int = 4,
) -> np.ndarray:
    """Assign each row to a 0..(n_side^2 - 1) spatial sub-patch using fixed tile bounds."""
    ix = np.floor((ra - ra_min) / max(ra_max - ra_min, 1e-9) * n_side).astype(np.int32)
    iy = np.floor((dec - dec_min) / max(dec_max - dec_min, 1e-9) * n_side).astype(
        np.int32
    )
    ix = np.clip(ix, 0, n_side - 1)
    iy = np.clip(iy, 0, n_side - 1)
    return iy * n_side + ix


def _des_branch_weights(
    obs: dict[str, np.ndarray],
    des_table: DESWeightTable,
    pre: np.ndarray,
    suf: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = obs[f"NGMIX_FLUX_{suf}"].astype(np.float64) / obs[
            f"NGMIX_FLUX_ERR_{suf}"
        ].astype(np.float64)
        size = obs[f"NGMIX_T_{suf}"].astype(np.float64) / obs[
            "NGMIX_T_PSF_RECONV_NOSHEAR"
        ].astype(np.float64)
    sel = (
        pre
        & (obs[f"NGMIX_FLAGS_{suf}"] == 0)
        & (snr > 10.0)
        & (snr < 500.0)
        & (size > 0.4)
        & (size < 9.0)
        & np.isfinite(snr)
        & np.isfinite(size)
    )
    w = np.zeros(len(sel), dtype=np.float64)
    if np.any(sel):
        w[sel] = des_table.evaluate(snr[sel], size[sel])
    return w, snr, size


def _summarize_patches(patches: list[_UnitAccum]) -> dict[str, float]:
    """Point estimate and delete-one-patch jackknife error for a tile's spatial patches."""
    n_gal = np.array([u.n_gal for u in patches])
    w_sum = np.array([u.w_sum for u in patches])
    w2_sum = np.array([u.w2_sum for u in patches])
    w_blend = np.array([u.w_blend for u in patches])
    e_ns_sum = np.array([u.e_ns_sum for u in patches])
    e_own_sum = np.array([u.e_own_sum for u in patches])
    rg_sum = np.array([u.rg_sum for u in patches])
    w2_e_sum = np.array([u.w2_e_sum for u in patches])
    w2_e2_sum = np.array([u.w2_e2_sum for u in patches])

    tot_n = n_gal.sum(0)
    tot_w = w_sum.sum(0)
    tot_w2 = w2_sum.sum(0)
    tot_wb = w_blend.sum(0)
    tot_ens = e_ns_sum.sum(0)
    tot_eown = e_own_sum.sum(0)
    tot_rg = rg_sum.sum(0)
    tot_w2e = w2_e_sum.sum(0)
    tot_w2e2 = w2_e2_sum.sum(0)

    full = _metrics_from_sums(
        tot_n,
        tot_w,
        tot_w2,
        tot_wb,
        tot_ens,
        tot_eown,
        tot_rg,
        tot_w2e,
        tot_w2e2,
        transformed=False,
    )

    k = len(patches)
    jk_m, jk_m1, jk_m2 = [], [], []
    for i in range(k):
        d = _metrics_from_sums(
            tot_n - n_gal[i],
            tot_w - w_sum[i],
            tot_w2 - w2_sum[i],
            tot_wb - w_blend[i],
            tot_ens - e_ns_sum[i],
            tot_eown - e_own_sum[i],
            tot_rg - rg_sum[i],
            tot_w2e - w2_e_sum[i],
            tot_w2e2 - w2_e2_sum[i],
            transformed=False,
        )
        jk_m.append(d["m"])
        jk_m1.append(d["m1"])
        jk_m2.append(d["m2"])

    def _jk_err(vals: list[float]) -> float:
        a = np.asarray(vals, dtype=np.float64)
        if not np.all(np.isfinite(a)):
            return float("nan")
        return float(np.sqrt((k - 1.0) / k * np.sum((a - a.mean()) ** 2)))

    return {
        "m": full["m"],
        "m_err": _jk_err(jk_m),
        "m1": full["m1"],
        "m1_err": _jk_err(jk_m1),
        "m2": full["m2"],
        "m2_err": _jk_err(jk_m2),
        "R_total": full["R_total"],
        "R_shear": full["R_shear"],
        "R_sel": full["R_sel"],
        "n_gal": full["n_gal"],
        "n_eff": full["n_eff"],
        "weighted_blend_fraction": full["weighted_blend_fraction"],
    }


def _merge_accums(acc_list: list[_UnitAccum]) -> _UnitAccum:
    out = _UnitAccum()
    for a in acc_list:
        out.n_gal += a.n_gal
        out.w_sum += a.w_sum
        out.w2_sum += a.w2_sum
        out.w_blend += a.w_blend
        out.e_ns_sum += a.e_ns_sum
        out.e_own_sum += a.e_own_sum
        out.rg_sum += a.rg_sum
        out.w2_e_sum += a.w2_e_sum
        out.w2_e2_sum += a.w2_e2_sum
    return out


def measure_tile_and_block_stats(
    dataset: str,
    des_table: DESWeightTable,
    *,
    tiles: list[str] | None = None,
    split: str | None = None,
    n_side: int = 4,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, Any]:
    """Measure per-tile conditions, m (overall & per z-bin) with spatial-JK errors, and per-block m."""
    if dataset == "balrog_combined40":
        sub_datasets = ("b0_balrog", "b3_balrog")
    else:
        sub_datasets = (dataset,)

    allowed: set[str] | None = set(tiles) if tiles is not None else None
    if dataset == "dark_rc2" and allowed is None and split is not None:
        if split == "train+val":
            allowed = set(tiles_for_split("train")) | set(tiles_for_split("val"))
        else:
            allowed = set(tiles_for_split(split))

    entries: list[tuple[str, dict]] = []
    for ds in sub_datasets:
        for row in sorted(
            load_tile_metadata(ds, cache_dir=cache_dir), key=lambda r: r["tile"]
        ):
            if allowed is not None and row["tile"] not in allowed:
                continue
            entries.append((ds, row))

    n_patch = n_side * n_side
    slices = ("all",) + Z_BIN_NAMES
    tile_rows: list[dict[str, Any]] = []
    block_tile_accums: dict[int, dict[str, list[_UnitAccum]]] = {}
    block_tile_meta: dict[int, list[dict[str, Any]]] = {}

    for idx, (ds, meta) in enumerate(entries):
        tile = meta["tile"]
        block = int(meta["block"])
        is_balrog = ds in ("b0_balrog", "b3_balrog", "b3_balrog_rc2psf")

        # Determine tile sky bounds from 1p2z for consistent spatial patch grids across arms.
        obs0 = load_obs(
            ds, tile, ARMS[0], columns=("XWIN_WORLD", "YWIN_WORLD", "PRIMARY"), cache_dir=cache_dir
        )
        prim0 = obs0["PRIMARY"].astype(bool)
        ra0 = obs0["XWIN_WORLD"][prim0].astype(np.float64)
        dec0 = obs0["YWIN_WORLD"][prim0].astype(np.float64)
        ok0 = np.isfinite(ra0) & np.isfinite(dec0)
        ra_min, ra_max = float(ra0[ok0].min()), float(ra0[ok0].max())
        dec_min, dec_max = float(dec0[ok0].min()), float(dec0[ok0].max())
        cos_dec = float(np.cos(np.deg2rad(np.median(dec0[ok0]))))
        area_deg2 = max((ra_max - ra_min) * cos_dec * (dec_max - dec_min), 1e-4)

        patch_acc: dict[str, list[_UnitAccum]] = {
            s: [_UnitAccum() for _ in range(n_patch)] for s in slices
        }

        star_mask_fracs = []
        star_densities = []
        epoch_means = []
        epoch_meds = []
        psf_e_rmss = []
        mean_log_snrs = []
        mean_log_sizes = []

        for arm_idx, arm in enumerate(ARMS):
            obs = load_obs(ds, tile, arm, columns=DIAG_COLS, cache_dir=cache_dir)
            n = len(obs["FLAGS"])
            pre = preselect_mask(obs)

            w_br: list[np.ndarray] = []
            e_br: list[np.ndarray] = []
            pos_br: list[np.ndarray] = []
            snr_ns = None
            size_ns = None
            for bi, b in enumerate(BRANCHES):
                suf = BRANCH_SUFFIX[b]
                wb, snrb, szb = _des_branch_weights(obs, des_table, pre, suf)
                if bi == 0:
                    snr_ns, size_ns = snrb, szb
                w_br.append(wb)
                pos_br.append(wb > 0.0)
                e_br.append(
                    np.vstack(
                        [
                            obs[f"NGMIX_G1_{suf}"].astype(np.float64),
                            obs[f"NGMIX_G2_{suf}"].astype(np.float64),
                        ]
                    )
                )

            rg_per_obj = np.zeros((2, 2, n), dtype=np.float64)
            p0 = pos_br[0]
            if np.any(p0):
                inv_2h = 1.0 / (2.0 * H_MCAL)
                rg_per_obj[0, 0, p0] = (e_br[1][0, p0] - e_br[2][0, p0]) * inv_2h
                rg_per_obj[1, 0, p0] = (e_br[1][1, p0] - e_br[2][1, p0]) * inv_2h
                rg_per_obj[0, 1, p0] = (e_br[3][0, p0] - e_br[4][0, p0]) * inv_2h
                rg_per_obj[1, 1, p0] = (e_br[3][1, p0] - e_br[4][1, p0]) * inv_2h

            # Observable tile conditions from this arm
            prim = obs["PRIMARY"].astype(bool)
            if np.any(prim):
                star_mask_fracs.append(float(np.mean(obs["MASK_4_Stars"][prim].astype(bool))))
                pt = (
                    prim
                    & (obs["NGMIX_FLAGS_NOSHEAR"] == 0)
                    & np.isfinite(size_ns)
                    & (size_ns < 0.25)
                    & (obs["MAG_AUTO"] > 15.0)
                    & (obs["MAG_AUTO"] < 22.0)
                )
                star_densities.append(float(pt.sum() / area_deg2))
            if np.any(p0):
                ep = obs["N_EPOCH"][p0].astype(np.float64)
                epoch_means.append(float(np.mean(ep)))
                epoch_meds.append(float(np.median(ep)))
                g1p = obs["NGMIX_G1_PSF_ORIG_NOSHEAR"][p0].astype(np.float64)
                g2p = obs["NGMIX_G2_PSF_ORIG_NOSHEAR"][p0].astype(np.float64)
                psf_e_rmss.append(float(np.sqrt(np.mean(g1p * g1p + g2p * g2p))))
                mean_log_snrs.append(float(np.mean(np.log10(snr_ns[p0]))))
                mean_log_sizes.append(float(np.mean(np.log10(size_ns[p0]))))

            # Truth ONLY for z-bins and blend reporting
            if is_balrog:
                tr = load_truth(
                    ds, tile, arm, columns=("Z_TRUE", "R_REAL_ARCSEC"), cache_dir=cache_dir
                )
                z_bin = assign_z_bins(tr["Z_TRUE"])
                is_blend = np.isfinite(tr["R_REAL_ARCSEC"]) & (tr["R_REAL_ARCSEC"] < 1.5)
            else:
                tr = load_truth(
                    ds, tile, arm, columns=("Z_TRUE", "N_TRUTH"), cache_dir=cache_dir
                )
                z_bin = assign_z_bins(tr["Z_TRUE"])
                is_blend = tr["N_TRUTH"] > 1

            pids = _spatial_patch_ids(
                obs["XWIN_WORLD"].astype(np.float64),
                obs["YWIN_WORLD"].astype(np.float64),
                ra_min,
                ra_max,
                dec_min,
                dec_max,
                n_side=n_side,
            )

            # Vectorized accumulation into (5 slices: 0=all, 1..4=z_bins) x n_patch via bincount.
            # Slice 0 accumulates all rows; slices 1..4 accumulate z_bin == bi.
            n_tot_bins = 5 * n_patch
            p0 = pos_br[0]
            if np.any(p0):
                pid0 = pids[p0]
                zb0 = z_bin[p0]
                w0 = w_br[0][p0]
                w0_sq = w0 * w0
                e00 = e_br[0][0, p0]
                e01 = e_br[0][1, p0]
                bl0 = is_blend[p0]
                rg00 = rg_per_obj[0, 0, p0]
                rg10 = rg_per_obj[1, 0, p0]
                rg01 = rg_per_obj[0, 1, p0]
                rg11 = rg_per_obj[1, 1, p0]

                for idx_arr, sl_mask in ((pid0, None), (zb0 * n_patch + pid0, zb0 > 0)):
                    if sl_mask is not None:
                        if not np.any(sl_mask):
                            continue
                        idx_a = idx_arr[sl_mask]
                        ww = w0[sl_mask]
                        ww2 = w0_sq[sl_mask]
                        e0a, e1a = e00[sl_mask], e01[sl_mask]
                        bla = bl0[sl_mask]
                        r00a, r10a, r01a, r11a = (
                            rg00[sl_mask],
                            rg10[sl_mask],
                            rg01[sl_mask],
                            rg11[sl_mask],
                        )
                    else:
                        idx_a, ww, ww2 = idx_arr, w0, w0_sq
                        e0a, e1a, bla = e00, e01, bl0
                        r00a, r10a, r01a, r11a = rg00, rg10, rg01, rg11
                    if len(idx_a) == 0:
                        continue
                    ng = np.bincount(idx_a, minlength=n_tot_bins)
                    ws = np.bincount(idx_a, weights=ww, minlength=n_tot_bins)
                    w2s = np.bincount(idx_a, weights=ww2, minlength=n_tot_bins)
                    wbs = np.bincount(idx_a, weights=ww * bla, minlength=n_tot_bins)
                    we0 = np.bincount(idx_a, weights=ww * e0a, minlength=n_tot_bins)
                    we1 = np.bincount(idx_a, weights=ww * e1a, minlength=n_tot_bins)
                    w2e0 = np.bincount(idx_a, weights=ww2 * e0a, minlength=n_tot_bins)
                    w2e1 = np.bincount(idx_a, weights=ww2 * e1a, minlength=n_tot_bins)
                    w2e2 = np.bincount(
                        idx_a,
                        weights=0.5 * ww2 * (e0a * e0a + e1a * e1a),
                        minlength=n_tot_bins,
                    )
                    wr00 = np.bincount(idx_a, weights=ww * r00a, minlength=n_tot_bins)
                    wr10 = np.bincount(idx_a, weights=ww * r10a, minlength=n_tot_bins)
                    wr01 = np.bincount(idx_a, weights=ww * r01a, minlength=n_tot_bins)
                    wr11 = np.bincount(idx_a, weights=ww * r11a, minlength=n_tot_bins)
                    for si, sname in enumerate(slices):
                        base = si * n_patch
                        for pid in range(n_patch):
                            k = base + pid
                            if ng[k] == 0:
                                continue
                            u = patch_acc[sname][pid]
                            u.n_gal[arm_idx] += ng[k]
                            u.w_sum[arm_idx, 0] += ws[k]
                            u.w2_sum[arm_idx] += w2s[k]
                            u.w_blend[arm_idx] += wbs[k]
                            u.e_ns_sum[arm_idx, 0, 0] += we0[k]
                            u.e_ns_sum[arm_idx, 0, 1] += we1[k]
                            u.e_own_sum[arm_idx, 0, 0] += we0[k]
                            u.e_own_sum[arm_idx, 0, 1] += we1[k]
                            u.w2_e_sum[arm_idx, 0] += w2e0[k]
                            u.w2_e_sum[arm_idx, 1] += w2e1[k]
                            u.w2_e2_sum[arm_idx] += w2e2[k]
                            u.rg_sum[arm_idx, 0, 0] += wr00[k]
                            u.rg_sum[arm_idx, 1, 0] += wr10[k]
                            u.rg_sum[arm_idx, 0, 1] += wr01[k]
                            u.rg_sum[arm_idx, 1, 1] += wr11[k]

            for b in range(1, 5):
                pb = pos_br[b]
                if not np.any(pb):
                    continue
                pidb = pids[pb]
                zbb = z_bin[pb]
                wb = w_br[b][pb]
                ens0 = e_br[0][0, pb]
                ens1 = e_br[0][1, pb]
                eow0 = e_br[b][0, pb]
                eow1 = e_br[b][1, pb]
                for idx_a, mask_a in ((pidb, None), (zbb * n_patch + pidb, zbb > 0)):
                    if mask_a is not None:
                        if not np.any(mask_a):
                            continue
                        idx_a = idx_a[mask_a]
                        ww = wb[mask_a]
                        n0, n1 = ens0[mask_a], ens1[mask_a]
                        o0, o1 = eow0[mask_a], eow1[mask_a]
                    else:
                        ww, n0, n1, o0, o1 = wb, ens0, ens1, eow0, eow1
                    ws = np.bincount(idx_a, weights=ww, minlength=n_tot_bins)
                    wn0 = np.bincount(idx_a, weights=ww * n0, minlength=n_tot_bins)
                    wn1 = np.bincount(idx_a, weights=ww * n1, minlength=n_tot_bins)
                    wo0 = np.bincount(idx_a, weights=ww * o0, minlength=n_tot_bins)
                    wo1 = np.bincount(idx_a, weights=ww * o1, minlength=n_tot_bins)
                    for si, sname in enumerate(slices):
                        base = si * n_patch
                        for pid in range(n_patch):
                            k = base + pid
                            if ws[k] == 0.0:
                                continue
                            u = patch_acc[sname][pid]
                            u.w_sum[arm_idx, b] += ws[k]
                            u.e_ns_sum[arm_idx, b, 0] += wn0[k]
                            u.e_ns_sum[arm_idx, b, 1] += wn1[k]
                            u.e_own_sum[arm_idx, b, 0] += wo0[k]
                            u.e_own_sum[arm_idx, b, 1] += wo1[k]

        tile_entry: dict[str, Any] = {
            "dataset": ds,
            "tile": tile,
            "block": block,
            "split": meta["split"],
            "conditions": {
                "seeing_fwhm": float(meta["seeing_fwhm"]),
                "depth_mag": float(meta["depth_mag"]),
                "det_density": float(meta["det_density"]),
                "star_mask_frac": float(np.mean(star_mask_fracs)),
                "star_density": float(np.mean(star_densities)),
                "epoch_mean": float(np.mean(epoch_means)),
                "epoch_median": float(np.median(epoch_meds)),
                "psf_e_rms": float(np.mean(psf_e_rmss)),
                "mean_log_snr": float(np.mean(mean_log_snrs)),
                "mean_log_size": float(np.mean(mean_log_sizes)),
            },
            "overall": _summarize_patches(patch_acc["all"]),
            "bins": {bname: _summarize_patches(patch_acc[bname]) for bname in Z_BIN_NAMES},
        }
        tile_rows.append(tile_entry)

        # Store tile-level merged accumulators for block-level summary
        if block not in block_tile_accums:
            block_tile_accums[block] = {s: [] for s in slices}
            block_tile_meta[block] = []
        for s in slices:
            block_tile_accums[block][s].append(_merge_accums(patch_acc[s]))
        block_tile_meta[block].append(tile_entry)

    # Summarize blocks (delete-one-tile jackknife within each block)
    block_rows: list[dict[str, Any]] = []
    for blk in sorted(block_tile_accums):
        t_metas = block_tile_meta[blk]
        cond_avg = {
            c: float(np.mean([tm["conditions"][c] for tm in t_metas]))
            for c in CONDITION_NAMES
        }
        # Also compute pure internal-noise error of block mean from spatial-JK tile errors
        # (inverse-variance / equal-weight combination)
        blk_entry: dict[str, Any] = {
            "block": blk,
            "split": t_metas[0]["split"],
            "n_tiles": len(t_metas),
            "conditions": cond_avg,
            "overall": _summarize_patches(block_tile_accums[blk]["all"]),
            "bins": {
                bname: _summarize_patches(block_tile_accums[blk][bname])
                for bname in Z_BIN_NAMES
            },
        }
        # Propagated internal-noise error (sqrt(sum (w_t sigma_t)^2) / sum w_t, w_t = n_eff)
        w_t = np.array([tm["overall"]["n_eff"] for tm in t_metas], dtype=np.float64)
        s_t = np.array([tm["overall"]["m_err"] for tm in t_metas], dtype=np.float64)
        blk_entry["overall"]["m_err_internal_noise"] = float(
            np.sqrt(np.sum((w_t * s_t) ** 2)) / max(w_t.sum(), 1e-30)
        )
        block_rows.append(blk_entry)

    # Compute scatter and condition-regression summaries
    tile_scatter = {
        "overall": _excess_scatter_summary(
            [r["overall"]["m"] for r in tile_rows],
            [r["overall"]["m_err"] for r in tile_rows],
            m1=[r["overall"]["m1"] for r in tile_rows],
            m2=[r["overall"]["m2"] for r in tile_rows],
        ),
        "bins": {
            bname: _excess_scatter_summary(
                [r["bins"][bname]["m"] for r in tile_rows],
                [r["bins"][bname]["m_err"] for r in tile_rows],
                m1=[r["bins"][bname]["m1"] for r in tile_rows],
                m2=[r["bins"][bname]["m2"] for r in tile_rows],
            )
            for bname in Z_BIN_NAMES
        },
    }
    block_scatter = {
        "overall_tile_jk_err": _excess_scatter_summary(
            [r["overall"]["m"] for r in block_rows],
            [r["overall"]["m_err"] for r in block_rows],
        ),
        "overall_internal_noise_err": _excess_scatter_summary(
            [r["overall"]["m"] for r in block_rows],
            [r["overall"]["m_err_internal_noise"] for r in block_rows],
        ),
        "bins_tile_jk_err": {
            bname: _excess_scatter_summary(
                [r["bins"][bname]["m"] for r in block_rows],
                [r["bins"][bname]["m_err"] for r in block_rows],
            )
            for bname in Z_BIN_NAMES
        },
    }

    cond_reg_overall = _regress_conditions(tile_rows, slice_key="overall")
    cond_reg_bins = {
        bname: _regress_conditions(tile_rows, slice_key=bname) for bname in Z_BIN_NAMES
    }

    return {
        "dataset": dataset,
        "split": split,
        "n_tiles": len(tile_rows),
        "n_blocks": len(block_rows),
        "tile_scatter": tile_scatter,
        "block_scatter": block_scatter,
        "condition_regressions_overall": cond_reg_overall,
        "condition_regressions_bins": cond_reg_bins,
        "tiles": tile_rows,
        "blocks": block_rows,
    }


def _excess_scatter_summary(
    y: list[float],
    y_err: list[float],
    *,
    m1: list[float] | None = None,
    m2: list[float] | None = None,
) -> dict[str, float]:
    """DerSimonian-Laird and Gaussian-MLE excess scatter above measurement noise."""
    yv = np.asarray(y, dtype=np.float64)
    sv = np.asarray(y_err, dtype=np.float64)
    ok = np.isfinite(yv) & np.isfinite(sv) & (sv > 0.0)
    yv, sv = yv[ok], sv[ok]
    n = len(yv)
    if n < 2:
        return {"n": n}

    w = 1.0 / (sv * sv)
    mean_w = float(np.sum(w * yv) / np.sum(w))
    chi2 = float(np.sum(w * (yv - mean_w) ** 2))
    dof = n - 1
    pte = float(stats.chi2.sf(chi2, dof))

    # DerSimonian-Laird moment estimator for tau^2 (excess variance)
    c_dl = float(np.sum(w) - np.sum(w * w) / np.sum(w))
    tau2_dl = max((chi2 - dof) / max(c_dl, 1e-30), 0.0)

    # Profile-likelihood MLE for tau^2 (exact under Gaussian noise + intrinsic scatter)
    def neg_loglik(tau2: float) -> float:
        v = sv * sv + tau2
        inv_v = 1.0 / v
        mu = np.sum(inv_v * yv) / np.sum(inv_v)
        return float(0.5 * np.sum(np.log(v) + (yv - mu) ** 2 * inv_v))

    grid = np.concatenate([[0.0], np.geomspace(1e-9, max(np.var(yv) * 4.0, 1e-6), 400)])
    nlls = np.array([neg_loglik(t2) for t2 in grid])
    i_best = int(np.argmin(nlls))
    tau2_mle = float(grid[i_best])
    # 1-sigma profile CI where 2*(nll - nll_min) <= 1
    in_ci = (2.0 * (nlls - nlls[i_best])) <= 1.0
    tau_lo = float(np.sqrt(grid[in_ci].min()))
    tau_hi = float(np.sqrt(grid[in_ci].max()))

    # Weighted total RMS and median noise RMS
    rms_total = float(np.sqrt(np.sum(w * (yv - mean_w) ** 2) / np.sum(w)))
    rms_noise = float(np.sqrt(n / np.sum(w)))  # harmonic-mean noise

    out = {
        "n": int(n),
        "weighted_mean": mean_w,
        "unweighted_mean": float(np.mean(yv)),
        "unweighted_std": float(np.std(yv, ddof=1)),
        "rms_total": rms_total,
        "rms_noise_harmonic": rms_noise,
        "median_err": float(np.median(sv)),
        "chi2": chi2,
        "dof": int(dof),
        "chi2_per_dof": chi2 / dof,
        "pte": pte,
        "sigma_excess_dl": float(np.sqrt(tau2_dl)),
        "sigma_excess_mle": float(np.sqrt(tau2_mle)),
        "sigma_excess_ci68_lo": tau_lo,
        "sigma_excess_ci68_hi": tau_hi,
        "excess_var_fraction": float(tau2_mle / max(tau2_mle + rms_noise**2, 1e-30)),
    }

    # Independent noise cross-check from (m1 - m2)/2 (if m1 and m2 are uncorrelated,
    # std((m1-m2)/2) == rms_noise of m = (m1+m2)/2).
    if m1 is not None and m2 is not None:
        m1v = np.asarray(m1, dtype=np.float64)[ok]
        m2v = np.asarray(m2, dtype=np.float64)[ok]
        diff = 0.5 * (m1v - m2v)
        out["m1_minus_m2_half_rms"] = float(np.sqrt(np.mean(diff * diff)))
        out["m1_m2_corr"] = float(np.corrcoef(m1v, m2v)[0, 1])
    return out


def _wls_fit(X: np.ndarray, y: np.ndarray, sigma: np.ndarray) -> dict[str, Any]:
    """Weighted least squares y ~ [1, X] with inverse-variance weights 1/sigma^2."""
    w = 1.0 / (sigma * sigma)
    n, p = X.shape
    A = np.column_stack([np.ones(n), X])
    Aw = A * np.sqrt(w)[:, None]
    yw = y * np.sqrt(w)
    beta, _, _, _ = np.linalg.lstsq(Aw, yw, rcond=None)
    yhat = A @ beta
    resid = y - yhat
    cov = np.linalg.pinv(Aw.T @ Aw)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))

    mu_y = float(np.sum(w * y) / np.sum(w))
    chi2_null = float(np.sum(w * (y - mu_y) ** 2))
    chi2_fit = float(np.sum(w * resid**2))
    delta_chi2 = chi2_null - chi2_fit
    dof_fit = max(n - (p + 1), 1)
    r2_w = float(delta_chi2 / max(chi2_null, 1e-30))
    # Excess chi2 above dof
    excess_null = max(chi2_null - (n - 1), 0.0)
    excess_fit = max(chi2_fit - dof_fit, 0.0)
    frac_excess_explained = (
        float(max(excess_null - excess_fit, 0.0) / excess_null)
        if excess_null > 0.0
        else float("nan")
    )

    # Also DerSimonian-Laird excess scatter before and after regression
    c_dl = float(np.sum(w) - np.sum(w * w) / np.sum(w))
    sig_ex_null = float(np.sqrt(max((chi2_null - (n - 1)) / max(c_dl, 1e-30), 0.0)))
    sig_ex_resid = float(np.sqrt(max((chi2_fit - dof_fit) / max(c_dl, 1e-30), 0.0)))

    return {
        "n": int(n),
        "n_features": int(p),
        "beta": [float(b) for b in beta],
        "beta_se": [float(s) for s in se],
        "t_stat": [float(b / max(s, 1e-30)) for b, s in zip(beta, se)],
        "chi2_null": chi2_null,
        "chi2_fit": chi2_fit,
        "delta_chi2": float(delta_chi2),
        "dof_fit": int(dof_fit),
        "chi2_per_dof_fit": float(chi2_fit / dof_fit),
        "pte_improvement": float(stats.chi2.sf(max(delta_chi2, 0.0), p)),
        "pte_resid": float(stats.chi2.sf(chi2_fit, dof_fit)),
        "r2_weighted": r2_w,
        "frac_excess_explained": frac_excess_explained,
        "sigma_excess_before": sig_ex_null,
        "sigma_excess_after": sig_ex_resid,
    }


def _regress_conditions(
    tile_rows: list[dict[str, Any]],
    *,
    slice_key: str = "overall",
) -> dict[str, Any]:
    """Univariate and multivariate WLS regressions of per-tile m against tile conditions."""
    y = np.array(
        [
            r["overall"]["m"] if slice_key == "overall" else r["bins"][slice_key]["m"]
            for r in tile_rows
        ],
        dtype=np.float64,
    )
    s = np.array(
        [
            r["overall"]["m_err"]
            if slice_key == "overall"
            else r["bins"][slice_key]["m_err"]
            for r in tile_rows
        ],
        dtype=np.float64,
    )
    ok = np.isfinite(y) & np.isfinite(s) & (s > 0.0)

    univariate: dict[str, Any] = {}
    for cname in CONDITION_NAMES:
        x = np.array([r["conditions"][cname] for r in tile_rows], dtype=np.float64)
        m = ok & np.isfinite(x)
        if m.sum() < 4 or np.std(x[m]) < 1e-12:
            continue
        fit = _wls_fit(x[m, None], y[m], s[m])
        # Standardized slope (per 1-sigma change in condition)
        fit["x_mean"] = float(np.mean(x[m]))
        fit["x_std"] = float(np.std(x[m]))
        fit["slope_per_1sd"] = float(fit["beta"][1] * fit["x_std"])
        fit["slope_per_1sd_se"] = float(fit["beta_se"][1] * fit["x_std"])
        fit["pearson_r"] = float(np.corrcoef(x[m], y[m])[0, 1])
        univariate[cname] = fit

    # Joint 5-condition model (seeing, depth, density, star_density, epoch_mean)
    joint_cols = ("seeing_fwhm", "depth_mag", "det_density", "star_density", "epoch_mean")
    X_joint = np.column_stack(
        [[r["conditions"][c] for r in tile_rows] for c in joint_cols]
    ).astype(np.float64)
    mj = ok & np.all(np.isfinite(X_joint), axis=1)
    joint_all = None
    if mj.sum() > len(joint_cols) + 2:
        # Standardize X for well-conditioned coefficients, report standardized slopes
        mu_x = np.mean(X_joint[mj], axis=0)
        sd_x = np.maximum(np.std(X_joint[mj], axis=0), 1e-12)
        joint_all = _wls_fit((X_joint[mj] - mu_x) / sd_x, y[mj], s[mj])
        joint_all["features"] = list(joint_cols)
        joint_all["x_mean"] = mu_x.tolist()
        joint_all["x_std"] = sd_x.tolist()

    # Joint 4-condition portable model (without det_density, which Balrog lacks)
    port_cols = ("seeing_fwhm", "depth_mag", "star_mask_frac", "epoch_mean")
    X_port = np.column_stack(
        [[r["conditions"][c] for r in tile_rows] for c in port_cols]
    ).astype(np.float64)
    mp = ok & np.all(np.isfinite(X_port), axis=1)
    joint_portable = None
    if mp.sum() > len(port_cols) + 2:
        mu_p = np.mean(X_port[mp], axis=0)
        sd_p = np.maximum(np.std(X_port[mp], axis=0), 1e-12)
        joint_portable = _wls_fit((X_port[mp] - mu_p) / sd_p, y[mp], s[mp])
        joint_portable["features"] = list(port_cols)

    return {
        "univariate": univariate,
        "joint_5cond": joint_all,
        "joint_4cond_portable": joint_portable,
    }


def measure_balrog_completeness(
    balrog_tile_rows: list[dict[str, Any]],
    *,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, Any]:
    """Measure per-tile Balrog detection completeness from truth_match against tile conditions."""
    mag_cuts = {
        "all_injected": (0.0, 99.0),
        "r_lt_23.5": (15.0, 23.5),
        "r_23.5_24.5": (23.5, 24.5),
        "r_24.5_25.5": (24.5, 25.5),
    }

    per_tile: list[dict[str, Any]] = []
    for row in balrog_tile_rows:
        ds = row["dataset"]
        tile = row["tile"]
        comp: dict[str, dict[str, float]] = {}
        # Accumulate across 4 arms (average per arm; arm-to-arm variance is tiny because same sky)
        counts = {k: [0, 0] for k in mag_cuts}  # [det, inj]
        arm_rates = {k: [] for k in mag_cuts}
        for arm in ARMS:
            tm = load_balrog_truth_match(
                ds,
                tile,
                arm,
                columns=("INJECTED", "DETECTED", "MAG_TRUE"),
                cache_dir=cache_dir,
            )
            inj = tm["INJECTED"].astype(bool)
            det = tm["DETECTED"].astype(bool)
            mag = tm["MAG_TRUE"].astype(np.float64)
            for k, (lo, hi) in mag_cuts.items():
                m = inj & np.isfinite(mag) & (mag >= lo) & (mag < hi)
                ni = int(m.sum())
                nd = int((m & det).sum())
                counts[k][0] += nd
                counts[k][1] += ni
                if ni > 0:
                    arm_rates[k].append(nd / ni)
        for k in mag_cuts:
            nd_arm = counts[k][0] / 4.0
            ni_arm = counts[k][1] / 4.0
            p = nd_arm / max(ni_arm, 1.0)
            # Effective independent injection error (1 arm's binomial error since same sky/injections)
            se = float(np.sqrt(max(p * (1.0 - p), 1e-12) / max(ni_arm, 1.0)))
            comp[k] = {
                "completeness": float(p),
                "err_binom": se,
                "n_injected_per_arm": float(ni_arm),
                "n_detected_per_arm": float(nd_arm),
            }
        per_tile.append(
            {
                "dataset": ds,
                "tile": tile,
                "conditions": row["conditions"],
                "completeness": comp,
            }
        )

    # Summarize excess scatter and condition regressions for each magnitude cut
    summaries: dict[str, Any] = {}
    for k in mag_cuts:
        y = [r["completeness"][k]["completeness"] for r in per_tile]
        s = [r["completeness"][k]["err_binom"] for r in per_tile]
        scat = _excess_scatter_summary(y, s)
        # Regress against portable Balrog conditions
        yv = np.asarray(y, dtype=np.float64)
        sv = np.asarray(s, dtype=np.float64)
        uni = {}
        for cname in ("seeing_fwhm", "depth_mag", "star_mask_frac", "epoch_mean"):
            x = np.array([r["conditions"][cname] for r in per_tile], dtype=np.float64)
            ok = np.isfinite(yv) & np.isfinite(sv) & (sv > 0) & np.isfinite(x)
            if ok.sum() >= 4 and np.std(x[ok]) > 1e-12:
                f = _wls_fit(x[ok, None], yv[ok], sv[ok])
                f["pearson_r"] = float(np.corrcoef(x[ok], yv[ok])[0, 1])
                uni[cname] = f
        X_p = np.column_stack(
            [
                [r["conditions"][c] for r in per_tile]
                for c in ("seeing_fwhm", "depth_mag", "star_mask_frac", "epoch_mean")
            ]
        )
        okp = np.isfinite(yv) & np.isfinite(sv) & (sv > 0) & np.all(np.isfinite(X_p), 1)
        mu_p = X_p[okp].mean(0)
        sd_p = np.maximum(X_p[okp].std(0), 1e-12)
        joint = _wls_fit((X_p[okp] - mu_p) / sd_p, yv[okp], sv[okp])
        joint["features"] = ["seeing_fwhm", "depth_mag", "star_mask_frac", "epoch_mean"]

        # Patch means (b0 vs b3)
        patch_means = {}
        for ds in ("b0_balrog", "b3_balrog"):
            vals = [
                r["completeness"][k]["completeness"]
                for r in per_tile
                if r["dataset"] == ds
            ]
            patch_means[ds] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)),
                "n": len(vals),
            }
        summaries[k] = {
            "scatter": scat,
            "univariate": uni,
            "joint_4cond": joint,
            "patch_means": patch_means,
        }

    return {"per_tile": per_tile, "summaries": summaries}


def run_item1_diagnostics(
    out_path: Path,
    *,
    dark_split: str = "train+val",
    cache_dir: Path = CACHE_DIR,
) -> dict[str, Any]:
    """Run full Item 1 diagnostic suite and write JSON summary."""
    t0 = time.perf_counter()
    train_tiles = tiles_for_split("train")
    des_table = fit_des_table("dark_rc2", train_tiles, cache_dir=cache_dir)

    dark_diag = measure_tile_and_block_stats(
        "dark_rc2", des_table, split=dark_split, cache_dir=cache_dir
    )
    balrog_diag = measure_tile_and_block_stats(
        "balrog_combined40", des_table, cache_dir=cache_dir
    )
    balrog_comp = measure_balrog_completeness(balrog_diag["tiles"], cache_dir=cache_dir)

    # Also compare b0_balrog vs b3_balrog patch m
    balrog_patches = {}
    for ds in ("b0_balrog", "b3_balrog"):
        sub = [r for r in balrog_diag["tiles"] if r["dataset"] == ds]
        balrog_patches[ds] = _excess_scatter_summary(
            [r["overall"]["m"] for r in sub],
            [r["overall"]["m_err"] for r in sub],
        )

    result = {
        "dark_rc2_split": dark_split,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "dark_rc2": dark_diag,
        "balrog_combined40": balrog_diag,
        "balrog_patches": balrog_patches,
        "balrog_completeness": balrog_comp,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    return result
