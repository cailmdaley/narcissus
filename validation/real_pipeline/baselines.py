"""Baseline weight and estimator ladder for the UNIONS real-pipeline referee.

All trainable baseline tables (DES weights, per-cell inverse-variance weights,
and ``e_score``) are fitted strictly on observable columns (never ``Z_TRUE`` or
any simulation truth). For the frozen baseline ladder on dark-rc2 test blocks
and Balrog, all tables are fitted on dark-rc2 ``train`` blocks only.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .cache import load_obs
from .s8_map import S8ResponseMap
from .schema import ARMS, BRANCH_SUFFIX, BRANCHES, CACHE_DIR, H_MCAL, Z_BIN_NAMES
from .scorer import (
    compare_candidates,
    metacal_select,
    preselect_mask,
    score_candidate,
    strip_jk,
)
from .split import tiles_for_split

BASELINES_PATH = Path(__file__).with_name("baselines.json")

# Hat knots matching score_dark_rc2_escore.py KNOTS_CV (r0 = 0.03, capped at 0.75).
ESCORE_KNOTS = np.array(
    [0.03, 0.05, 0.075, 0.1, 0.13, 0.17, 0.22, 0.28, 0.35, 0.43, 0.52, 0.62, 0.75],
    dtype=np.float64,
)


def _cell_index(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Right-closed 1D cell index matching ``sp_validation.response.cell_index``."""
    return np.clip(np.searchsorted(edges, x, side="left") - 1, 0, len(edges) - 2)


def _des_ratio(n: np.ndarray, r: np.ndarray, e2: np.ndarray) -> np.ndarray:
    return np.divide(r * r, n * e2, out=np.zeros_like(r), where=n * e2 > 0)


def _box_sums(moments: np.ndarray, radius: int) -> np.ndarray:
    padded = np.pad(moments, ((0, 0), (radius, radius), (radius, radius)))
    rows = sliding_window_view(padded, 2 * radius + 1, axis=1).sum(axis=-1)
    return sliding_window_view(rows, 2 * radius + 1, axis=2).sum(axis=-1)


def _pool_des(
    count: np.ndarray, rsum: np.ndarray, esum: np.ndarray, min_count: int
) -> np.ndarray:
    """Exact concentric-square pooling from ``sp_validation.response.pool``."""
    moments = np.array([count, rsum, esum], dtype=np.float64)
    w = _des_ratio(*moments)
    pending = count < min_count
    largest = max(count.shape) - 1
    for radius in range(1, largest + 1):
        if not pending.any():
            break
        window = _box_sums(moments, radius)
        ready = pending & ((window[0] >= min_count) | (radius == largest))
        w[ready] = _des_ratio(*window)[ready]
        pending &= ~ready
    return w


@dataclass(frozen=True)
class DESWeightTable:
    """DES (S/N, size) shear weight table matching ``sp_validation.response.Table``."""

    snr_edges: np.ndarray
    size_edges: np.ndarray
    w: np.ndarray
    count: np.ndarray
    min_count: int

    def evaluate(self, snr: np.ndarray, size: np.ndarray) -> np.ndarray:
        snr_a = np.asarray(snr, dtype=np.float64)
        size_a = np.asarray(size, dtype=np.float64)
        w = self.w[
            _cell_index(snr_a, self.snr_edges),
            _cell_index(size_a, self.size_edges),
        ]
        return np.where(np.isfinite(snr_a) & np.isfinite(size_a), w, 0.0)


def fit_des_table(
    dataset: str,
    tiles: list[str],
    *,
    snr_min: float = 10.0,
    snr_max: float = 500.0,
    size_min: float = 0.4,
    size_max: float = 9.0,
    num_bins: int = 20,
    min_count: int = 3,
    sky_mask: str = "mask4",
    cache_dir: Path = CACHE_DIR,
) -> DESWeightTable:
    """Fit the DES (S/N, size) weight table from no-shear training moments."""
    snr_edges = np.logspace(np.log10(snr_min), np.log10(snr_max), num_bins + 1)
    size_edges = np.logspace(np.log10(size_min), np.log10(size_max), num_bins + 1)
    n_cells = num_bins * num_bins
    count = np.zeros(n_cells, dtype=np.float64)
    rsum = np.zeros(n_cells, dtype=np.float64)
    esum = np.zeros(n_cells, dtype=np.float64)

    cols = (
        "FLAGS",
        "PRIMARY",
        "MASK_4_Stars",
        "MASK_8_Manual",
        "MASK_64_r",
        "MASK_1024_Maximask",
        "N_EPOCH",
        "MAG_AUTO",
        "NGMIX_MCAL_TYPES_FAIL",
        "NGMIX_N_EPOCH",
        "NGMIX_G1_PSF_ORIG_NOSHEAR",
        "NGMIX_G2_PSF_ORIG_NOSHEAR",
        "NGMIX_G1_NOSHEAR",
        "NGMIX_G2_NOSHEAR",
        "NGMIX_G1_1P",
        "NGMIX_G1_1M",
        "NGMIX_G2_2P",
        "NGMIX_G2_2M",
        "NGMIX_FLAGS_NOSHEAR",
        "NGMIX_T_NOSHEAR",
        "NGMIX_T_PSF_RECONV_NOSHEAR",
        "NGMIX_FLUX_NOSHEAR",
        "NGMIX_FLUX_ERR_NOSHEAR",
    )

    sub_datasets = (
        ("b0_balrog", "b3_balrog")
        if dataset == "balrog_combined40"
        else ("b0_syn_clean", "b3_syn")
        if dataset == "syn_combined40"
        else (dataset,)
    )

    for ds in sub_datasets:
        ds_tiles = (
            tiles
            if len(sub_datasets) == 1
            else sorted(
                p.name for p in (Path(cache_dir) / "obs" / ds).iterdir() if p.is_dir()
            )
        )
        for tile in ds_tiles:
            for arm in ARMS:
                obs = load_obs(ds, tile, arm, columns=cols, cache_dir=cache_dir)
                keep = preselect_mask(obs, sky_mask=sky_mask)
                with np.errstate(divide="ignore", invalid="ignore"):
                    snr = obs["NGMIX_FLUX_NOSHEAR"].astype(np.float64) / obs[
                        "NGMIX_FLUX_ERR_NOSHEAR"
                    ].astype(np.float64)
                    size = obs["NGMIX_T_NOSHEAR"].astype(np.float64) / obs[
                        "NGMIX_T_PSF_RECONV_NOSHEAR"
                    ].astype(np.float64)
                sel = (
                    keep
                    & (obs["NGMIX_FLAGS_NOSHEAR"] == 0)
                    & (snr > snr_min)
                    & (snr < snr_max)
                    & (size > size_min)
                    & (size < size_max)
                    & np.isfinite(snr)
                    & np.isfinite(size)
                )
                if not np.any(sel):
                    continue
                g1 = obs["NGMIX_G1_NOSHEAR"][sel].astype(np.float64)
                g2 = obs["NGMIX_G2_NOSHEAR"][sel].astype(np.float64)
                r11 = (
                    obs["NGMIX_G1_1P"][sel].astype(np.float64)
                    - obs["NGMIX_G1_1M"][sel].astype(np.float64)
                ) / (2.0 * H_MCAL)
                r22 = (
                    obs["NGMIX_G2_2P"][sel].astype(np.float64)
                    - obs["NGMIX_G2_2M"][sel].astype(np.float64)
                ) / (2.0 * H_MCAL)
                r_mean = 0.5 * (r11 + r22)
                e2_mean = 0.5 * (g1 * g1 + g2 * g2)
                ok = np.isfinite(r_mean) & np.isfinite(e2_mean)
                if not np.any(ok):
                    continue
                idx = _cell_index(snr[sel][ok], snr_edges) * num_bins + _cell_index(
                    size[sel][ok], size_edges
                )
                count += np.bincount(idx, minlength=n_cells)
                rsum += np.bincount(idx, weights=r_mean[ok], minlength=n_cells)
                esum += np.bincount(idx, weights=e2_mean[ok], minlength=n_cells)

    shape = (num_bins, num_bins)
    c2d = count.reshape(shape)
    w2d = _pool_des(c2d, rsum.reshape(shape), esum.reshape(shape), min_count)
    return DESWeightTable(snr_edges, size_edges, w2d, c2d.astype(np.int64), min_count)


def make_des_candidate(
    table: DESWeightTable,
    *,
    name: str = "release",
    snr_min: float = 10.0,
    snr_max: float = 500.0,
    size_min: float = 0.4,
    size_max: float = 9.0,
    sky_mask: str = "mask4",
):
    """Return a candidate callable applying preselection, metacal cuts, and DES weights."""

    def candidate(obs: Mapping[str, np.ndarray]) -> np.ndarray:
        sel = preselect_mask(obs, sky_mask=sky_mask) & metacal_select(
            obs,
            snr_min=snr_min,
            snr_max=snr_max,
            size_min=size_min,
            size_max=size_max,
        )
        w = np.zeros(len(sel), dtype=np.float64)
        if np.any(sel):
            w[sel] = table.evaluate(obs["snr"][sel], obs["size"][sel])
        return w

    candidate.name = name  # type: ignore[attr-defined]
    candidate.params = {  # type: ignore[attr-defined]
        "snr_min": snr_min,
        "snr_max": snr_max,
        "size_min": size_min,
        "size_max": size_max,
        "sky_mask": sky_mask,
        "w_sum": float(table.w.sum()),
    }
    return candidate


# ---- e_score and per-cell inverse-variance estimator (observable-only) ----


def _hat(r: np.ndarray, knots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rc = np.clip(r, knots[0], knots[-1] - 1e-9)
    j = np.searchsorted(knots, rc, side="right") - 1
    return j, (rc - knots[j]) / (knots[j + 1] - knots[j])


def _hat_vec(
    cell: np.ndarray, ncell: int, r: np.ndarray, x: np.ndarray, knots: np.ndarray
) -> np.ndarray:
    k = len(knots)
    j, t = _hat(r, knots)
    idx = np.r_[cell * k + j, cell * k + j + 1]
    return np.bincount(idx, np.r_[x * (1.0 - t), x * t], minlength=ncell * k).reshape(
        ncell, k
    )


def _hat_mat(
    cell: np.ndarray, ncell: int, r: np.ndarray, x: np.ndarray, knots: np.ndarray
) -> np.ndarray:
    k = len(knots)
    j, t = _hat(r, knots)
    base = cell * k * k
    idx = np.r_[
        base + j * k + j,
        base + (j + 1) * (k + 1),
        base + j * k + j + 1,
        base + (j + 1) * k + j,
    ]
    val = np.r_[
        x * (1.0 - t) ** 2,
        x * t**2,
        x * t * (1.0 - t),
        x * t * (1.0 - t),
    ]
    return np.bincount(idx, val, minlength=ncell * k * k).reshape(ncell, k, k)


def _quantile_cells(
    snr: np.ndarray, size: np.ndarray, snr_edges: np.ndarray, size_edges: np.ndarray
) -> np.ndarray:
    return np.searchsorted(snr_edges, snr) * (len(size_edges) + 1) + np.searchsorted(
        size_edges, size
    )


@dataclass(frozen=True)
class ScoreWeightTable:
    """Observable-only ``e_score`` and per-cell inverse-variance table."""

    snr_edges: np.ndarray
    size_edges: np.ndarray
    knots: np.ndarray
    a: np.ndarray  # (ncell, K) score-weight hat coefficients
    rho: np.ndarray  # (ncell,) mean response of psi per cell
    w_std: np.ndarray  # (ncell,) per-cell inverse-variance scalar weight R_c / var_c
    rho_std: np.ndarray  # (ncell,) mean response of standard estimator per cell
    n: np.ndarray  # (ncell,) training galaxy counts

    def eval_weight_rad(self, r: np.ndarray, cell: np.ndarray) -> np.ndarray:
        j, t = _hat(r, self.knots)
        return self.a[cell, j] * (1.0 - t) + self.a[cell, j + 1] * t


def fit_escore_table(
    dataset: str,
    tiles: list[str],
    *,
    shape: tuple[int, int] = (4, 3),
    knots: np.ndarray = ESCORE_KNOTS,
    snr_min: float = 10.0,
    snr_max: float = 500.0,
    size_min: float = 0.4,
    size_max: float = 9.0,
    min_count: int = 200,
    ridge: float = 1e-4,
    sky_mask: str = "mask4",
    cache_dir: Path = CACHE_DIR,
) -> ScoreWeightTable:
    """Fit observable-only ``e_score`` and per-cell IV weights on ``tiles``."""
    core_cols = (
        "FLAGS",
        "PRIMARY",
        "MASK_4_Stars",
        "MASK_8_Manual",
        "MASK_64_r",
        "MASK_1024_Maximask",
        "N_EPOCH",
        "MAG_AUTO",
        "NGMIX_MCAL_TYPES_FAIL",
        "NGMIX_N_EPOCH",
        "NGMIX_G1_PSF_ORIG_NOSHEAR",
        "NGMIX_G2_PSF_ORIG_NOSHEAR",
        *(
            f"{p}_{s}"
            for s in BRANCH_SUFFIX.values()
            for p in (
                "NGMIX_G1",
                "NGMIX_G2",
                "NGMIX_FLAGS",
                "NGMIX_T",
                "NGMIX_T_PSF_RECONV",
                "NGMIX_FLUX",
                "NGMIX_FLUX_ERR",
            )
        ),
    )

    # Pass 1: quantile (snr, size) cell edges on no-shear selected galaxies (1p2z).
    snr_sub = []
    size_sub = []
    for tile in tiles:
        obs = load_obs(
            dataset,
            tile,
            "1p2z",
            columns=(
                "FLAGS",
                "PRIMARY",
                "MASK_4_Stars",
                "MASK_8_Manual",
                "MASK_64_r",
                "MASK_1024_Maximask",
                "N_EPOCH",
                "MAG_AUTO",
                "NGMIX_MCAL_TYPES_FAIL",
                "NGMIX_N_EPOCH",
                "NGMIX_G1_PSF_ORIG_NOSHEAR",
                "NGMIX_G2_PSF_ORIG_NOSHEAR",
                "NGMIX_FLAGS_NOSHEAR",
                "NGMIX_T_NOSHEAR",
                "NGMIX_T_PSF_RECONV_NOSHEAR",
                "NGMIX_FLUX_NOSHEAR",
                "NGMIX_FLUX_ERR_NOSHEAR",
            ),
            cache_dir=cache_dir,
        )
        keep = preselect_mask(obs, sky_mask=sky_mask)
        with np.errstate(divide="ignore", invalid="ignore"):
            snr = obs["NGMIX_FLUX_NOSHEAR"].astype(np.float64) / obs[
                "NGMIX_FLUX_ERR_NOSHEAR"
            ].astype(np.float64)
            size = obs["NGMIX_T_NOSHEAR"].astype(np.float64) / obs[
                "NGMIX_T_PSF_RECONV_NOSHEAR"
            ].astype(np.float64)
        sel = (
            keep
            & (obs["NGMIX_FLAGS_NOSHEAR"] == 0)
            & (snr > snr_min)
            & (snr < snr_max)
            & (size > size_min)
            & (size < size_max)
            & np.isfinite(snr)
            & np.isfinite(size)
        )
        snr_sub.append(snr[sel][::5].astype(np.float32))
        size_sub.append(size[sel][::5].astype(np.float32))

    snr_edges = np.quantile(
        np.concatenate(snr_sub), np.linspace(0.0, 1.0, shape[0] + 1)[1:-1]
    )
    size_edges = np.quantile(
        np.concatenate(size_sub), np.linspace(0.0, 1.0, shape[1] + 1)[1:-1]
    )

    ncell = shape[0] * shape[1]
    k = len(knots)
    n_sum = np.zeros(ncell, dtype=np.float64)
    c_sum = np.zeros((ncell, k, k), dtype=np.float64)
    rsh_sum = np.zeros((ncell, k), dtype=np.float64)
    rsel_sum = np.zeros((ncell, k), dtype=np.float64)

    # Pass 2: accumulate per-cell sufficient statistics across all 4 arms.
    for tile in tiles:
        for arm in ARMS:
            obs = load_obs(dataset, tile, arm, columns=core_cols, cache_dir=cache_dir)
            keep = preselect_mask(obs, sky_mask=sky_mask)
            g = np.empty((5, 2, len(keep)), dtype=np.float64)
            cell = np.empty((5, len(keep)), dtype=np.int64)
            sel = np.empty((5, len(keep)), dtype=bool)
            for bi, b in enumerate(BRANCHES):
                suf = BRANCH_SUFFIX[b]
                g[bi, 0] = obs[f"NGMIX_G1_{suf}"]
                g[bi, 1] = obs[f"NGMIX_G2_{suf}"]
                with np.errstate(divide="ignore", invalid="ignore"):
                    snr = obs[f"NGMIX_FLUX_{suf}"].astype(np.float64) / obs[
                        f"NGMIX_FLUX_ERR_{suf}"
                    ].astype(np.float64)
                    size = obs[f"NGMIX_T_{suf}"].astype(np.float64) / obs[
                        f"NGMIX_T_PSF_RECONV_{suf}"
                    ].astype(np.float64)
                sel[bi] = (
                    keep
                    & (obs[f"NGMIX_FLAGS_{suf}"] == 0)
                    & (snr > snr_min)
                    & (snr < snr_max)
                    & (size > size_min)
                    & (size < size_max)
                    & np.isfinite(snr)
                    & np.isfinite(size)
                )
                cell[bi] = _quantile_cells(snr, size, snr_edges, size_edges)

            ns = sel[0]
            c0 = cell[0][ns]
            e0 = g[0][:, ns]
            r0_ns = np.hypot(e0[0], e0[1])
            r0_all = np.hypot(g[0, 0], g[0, 1])

            n_sum += np.bincount(c0, minlength=ncell)
            c_sum += _hat_mat(c0, ncell, r0_ns, 0.5 * r0_ns * r0_ns, knots)
            for comp, (bp, bm) in enumerate(((1, 2), (3, 4))):
                for b_idx, sgn in ((bp, 1.0), (bm, -1.0)):
                    xb = g[b_idx][:, ns]
                    rsh_sum += (
                        sgn
                        * _hat_vec(c0, ncell, np.hypot(xb[0], xb[1]), xb[comp], knots)
                        / (4.0 * H_MCAL)
                    )
                    kb = sel[b_idx]
                    rsel_sum += (
                        sgn
                        * _hat_vec(
                            cell[b_idx][kb], ncell, r0_all[kb], g[0, comp, kb], knots
                        )
                        / (4.0 * H_MCAL)
                    )

    r_tot = rsh_sum + rsel_sum
    a = np.zeros((ncell, k), dtype=np.float64)
    rho = np.zeros(ncell, dtype=np.float64)
    w_std = np.zeros(ncell, dtype=np.float64)
    rho_std = np.zeros(ncell, dtype=np.float64)
    for c in range(ncell):
        if n_sum[c] < min_count:
            continue
        cc = c_sum[c]
        diag = np.diag(cc)
        live = diag > 1e-5 * diag.max()
        if not np.any(live):
            continue
        cl = cc[np.ix_(live, live)] + ridge * diag[live].max() * np.eye(live.sum())
        a[c, live] = np.linalg.solve(cl, r_tot[c, live])
        rho[c] = max(float(r_tot[c] @ a[c]) / n_sum[c], 0.0)
        ws = float(r_tot[c].sum() / max(cc.sum(), 1e-30))
        w_std[c] = max(ws, 0.0)
        rho_std[c] = max(float(r_tot[c].sum() * w_std[c]) / n_sum[c], 0.0)

    return ScoreWeightTable(
        snr_edges=snr_edges,
        size_edges=size_edges,
        knots=knots,
        a=a,
        rho=rho,
        w_std=w_std,
        rho_std=rho_std,
        n=n_sum,
    )


def make_cell_iv_candidate(
    table: ScoreWeightTable,
    *,
    name: str = "cell_iv",
    snr_min: float = 10.0,
    snr_max: float = 500.0,
    size_min: float = 0.4,
    size_max: float = 9.0,
    sky_mask: str = "mask4",
):
    """Per-cell inverse-variance weight candidate (``standard_cv`` counterpart)."""

    def candidate(obs: Mapping[str, np.ndarray]) -> np.ndarray:
        sel = preselect_mask(obs, sky_mask=sky_mask) & metacal_select(
            obs,
            snr_min=snr_min,
            snr_max=snr_max,
            size_min=size_min,
            size_max=size_max,
        )
        w = np.zeros(len(sel), dtype=np.float64)
        if np.any(sel):
            cell = _quantile_cells(
                obs["snr"][sel], obs["size"][sel], table.snr_edges, table.size_edges
            )
            w[sel] = table.w_std[cell]
        return w

    candidate.name = name  # type: ignore[attr-defined]
    candidate.params = {"w_std": table.w_std.tolist(), "sky_mask": sky_mask}  # type: ignore[attr-defined]
    return candidate


def make_escore_candidate(
    table: ScoreWeightTable,
    *,
    name: str = "escore",
    snr_min: float = 10.0,
    snr_max: float = 500.0,
    size_min: float = 0.4,
    size_max: float = 9.0,
    sky_mask: str = "mask4",
):
    """Score-shear estimator candidate returning ``(w_score, e_score)`` per branch."""

    def candidate(obs: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        sel = preselect_mask(obs, sky_mask=sky_mask) & metacal_select(
            obs,
            snr_min=snr_min,
            snr_max=snr_max,
            size_min=size_min,
            size_max=size_max,
        )
        n = len(sel)
        w = np.zeros(n, dtype=np.float64)
        e_hat = np.zeros((2, n), dtype=np.float64)
        if np.any(sel):
            g1 = obs["g1"][sel].astype(np.float64)
            g2 = obs["g2"][sel].astype(np.float64)
            cell = _quantile_cells(
                obs["snr"][sel], obs["size"][sel], table.snr_edges, table.size_edges
            )
            rho = table.rho[cell]
            rad_w = table.eval_weight_rad(np.hypot(g1, g2), cell)
            valid = rho > 0.0
            scale = np.divide(rad_w, rho, out=np.zeros_like(rad_w), where=valid)
            w[sel] = np.where(valid, rho, 0.0)
            e_hat[0, sel] = g1 * scale
            e_hat[1, sel] = g2 * scale
        return w, e_hat

    candidate.name = name  # type: ignore[attr-defined]
    candidate.params = {"rho": table.rho.tolist(), "sky_mask": sky_mask}  # type: ignore[attr-defined]
    return candidate


def build_train_baselines(cache_dir: Path = CACHE_DIR) -> dict[str, object]:
    """Fit release DES, cell-IV, and e_score tables on dark-rc2 train blocks only."""
    train_tiles = tiles_for_split("train")
    des_table = fit_des_table("dark_rc2", train_tiles, cache_dir=cache_dir)
    escore_table = fit_escore_table("dark_rc2", train_tiles, cache_dir=cache_dir)
    return {
        "release": make_des_candidate(des_table, name="release"),
        "snr_gt_12": make_des_candidate(des_table, name="snr_gt_12", snr_min=12.0),
        "snr_gt_15": make_des_candidate(des_table, name="snr_gt_15", snr_min=15.0),
        "snr_gt_20": make_des_candidate(des_table, name="snr_gt_20", snr_min=20.0),
        "size_gt_07": make_des_candidate(des_table, name="size_gt_07", size_min=0.7),
        "size_gt_10": make_des_candidate(des_table, name="size_gt_10", size_min=1.0),
        "cell_iv": make_cell_iv_candidate(escore_table, name="cell_iv"),
        "escore": make_escore_candidate(escore_table, name="escore"),
    }


def run_baseline_ladder(
    out_path: Path = BASELINES_PATH,
    cache_dir: Path = CACHE_DIR,
) -> dict:
    """Evaluate the full baseline ladder on dark-rc2 test blocks and Balrog combined40."""
    candidates = build_train_baselines(cache_dir=cache_dir)
    dark_results: dict[str, dict] = {}
    balrog_results: dict[str, dict] = {}

    for cname, cand in candidates.items():
        print(f"[baselines] Scoring {cname} on dark_rc2 test...", flush=True)
        dark_results[cname] = score_candidate(
            cand,
            dataset="dark_rc2",
            split="test",
            name=cname,
            cache_dir=cache_dir,
            caller="baselines.py:run_baseline_ladder",
        )
        print(f"[baselines] Scoring {cname} on balrog_combined40...", flush=True)
        balrog_results[cname] = score_candidate(
            cand,
            dataset="balrog_combined40",
            name=cname,
            cache_dir=cache_dir,
            caller="baselines.py:run_baseline_ladder",
        )

    dark_vs_release = {
        cname: compare_candidates(res, dark_results["release"])
        for cname, res in dark_results.items()
        if cname != "release"
    }
    dark_vs_cell_iv = {
        "escore_vs_cell_iv": compare_candidates(
            dark_results["escore"], dark_results["cell_iv"]
        )
    }
    balrog_vs_release = {
        cname: compare_candidates(res, balrog_results["release"])
        for cname, res in balrog_results.items()
        if cname != "release"
    }

    s8_map = S8ResponseMap()
    rel_test = dark_results["release"]
    s8_forecasts_dark_test: dict[str, dict] = {}
    for cname, res in dark_results.items():
        dm_vs_rel = [
            res["bins"][b]["m"] - rel_test["bins"][b]["m"] for b in Z_BIN_NAMES
        ]
        m_abs = [res["bins"][b]["m"] for b in Z_BIN_NAMES]
        s8_forecasts_dark_test[cname] = {
            "3x2pt_calibrated_m_prior_001": s8_map.from_scorer(
                res, rel_test, m_prior=0.01, delta_m=None, mode="3x2pt"
            ),
            "shear_calibrated_m_prior_001": s8_map.from_scorer(
                res, rel_test, m_prior=0.01, delta_m=None, mode="shear"
            ),
            "3x2pt_uncalibrated_m_shift": s8_map.from_scorer(
                res, rel_test, m_prior=0.01, delta_m=m_abs, mode="3x2pt"
            ),
            "3x2pt_delta_m_vs_release": s8_map.from_scorer(
                res, rel_test, m_prior=0.01, delta_m=dm_vs_rel, mode="3x2pt"
            ),
        }

    payload = {
        "description": (
            "Baseline ladder fitted strictly on dark-rc2 train blocks (blocks 2,3,6,7,10,11,14,15,18,19) "
            "and evaluated on dark-rc2 test blocks (blocks 0,4,8,12,16; block-jackknife) "
            "and Balrog combined40 (b0_balrog + b3_balrog; tile-jackknife)."
        ),
        "units": "dimensionless",
        "dark_rc2_test": strip_jk(dark_results),
        "dark_rc2_test_paired_vs_release": dark_vs_release,
        "dark_rc2_test_paired_extra": dark_vs_cell_iv,
        "dark_rc2_test_s8_map": s8_forecasts_dark_test,
        "balrog_combined40": strip_jk(balrog_results),
        "balrog_combined40_paired_vs_release": balrog_vs_release,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


if __name__ == "__main__":
    run_baseline_ladder()
