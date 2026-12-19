"""Five-rung shear-bias transfer model ladder (Item 2):

  (a) ConstantBiasModel          — one constant per redshift bin (and overall constant)
  (b) CellReweightModel          — 2D (S/N, size) cell reweighting as in score_dark_rc2_escore.py
  (c) LinearConditionModel       — weighted linear model in tile conditions on top of (b)
  (d) PairEnsembleModel          — 5-member smooth JAX MLP ensemble trained on matched sheared-arm pairs
  (e) ShearCouplingEnsembleModel — 5-member ensemble using narcissus.observe.transfer ShearCoupling

All deployable models take strictly observable inputs from ``pairs.FULL_FEATURES``
(or ``pairs.PORTABLE_FEATURES`` for Balrog-comparable variants without crowding/NEIGH_*).
``plus_z=True`` adds ``Z_TRUE`` strictly for the Item 3 diagnostic.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from narcissus.observe.transfer import (
    Measurement,
    Shapes,
    ShearCoupling,
    ShearResponse,
    _adam,
    _init_mlp,
    _mlp,
    _moments,
    _sub_gaussian,
    fit_measurement,
    fit_shapes,
    fit_shear_coupling,
    fit_shear_response,
)

from ..baselines import DESWeightTable
from ..cache import load_obs, load_tile_metadata, load_truth
from ..schema import ARMS, BRANCH_SUFFIX, BRANCHES, CACHE_DIR, G_IN, H_MCAL, Z_BIN_NAMES
from ..scorer import assign_z_bins, preselect_mask
from .pairs import (
    FULL_FEATURES,
    PAIR_OBS_COLS,
    MatchedPairDataset,
    compute_arm_tile_conditions,
)

FULL_COND_NAMES: tuple[str, ...] = (
    "tile_seeing",
    "tile_depth",
    "tile_det_density",
    "tile_star_density",
    "tile_epoch_mean",
)
PORTABLE_COND_NAMES: tuple[str, ...] = (
    "tile_seeing",
    "tile_depth",
    "tile_epoch_mean",
)


def _cell_index_2d(
    snr: np.ndarray, size: np.ndarray, snr_edges: np.ndarray, size_edges: np.ndarray
) -> np.ndarray:
    return np.searchsorted(snr_edges, snr) * (len(size_edges) + 1) + np.searchsorted(
        size_edges, size
    )


def _mean_form_m_from_cell_sums(
    w_br: np.ndarray,  # (4, 5, nc) or (4, 5)
    e_br: np.ndarray,  # (4, 5, 2, nc) or (4, 5, 2)
    rg: np.ndarray,  # (4, 2, nc) or (4, 2)
    omega: np.ndarray | None = None,
) -> dict[str, float]:
    """Exact mean-form metacalibration m and R_total from (optionally reweighted) cell sums."""
    if w_br.ndim == 3:
        if omega is None:
            W = w_br.sum(axis=2)
            E = e_br.sum(axis=3)
            RG = rg.sum(axis=2)
        else:
            om = np.asarray(omega, dtype=np.float64)
            W = np.einsum("abc,c->ab", w_br, om)
            E = np.einsum("abjc,c->abj", e_br, om)
            RG = np.einsum("ajc,c->aj", rg, om)
    else:
        W, E, RG = w_br, e_br, rg

    if np.any(W <= 0.0):
        return {"m": float("nan"), "m1": float("nan"), "m2": float("nan"), "R_total": float("nan"), "R_shear": float("nan"), "R_sel": float("nan")}

    g_hat = np.empty((4, 2), dtype=np.float64)
    r_sh = np.empty(4, dtype=np.float64)
    r_sel = np.empty(4, dtype=np.float64)
    r_tot = np.empty(4, dtype=np.float64)
    for a in range(4):
        m_br = E[a] / W[a, :, None]  # (5, 2)
        rsh_a = RG[a] / W[a, 0]  # (2,)
        rsel_a = np.array(
            [
                (m_br[1, 0] - m_br[2, 0]) / (2.0 * H_MCAL),
                (m_br[3, 1] - m_br[4, 1]) / (2.0 * H_MCAL),
            ],
            dtype=np.float64,
        )
        rtot_a = rsh_a + rsel_a
        g_hat[a] = m_br[0] / rtot_a
        r_sh[a] = 0.5 * (rsh_a[0] + rsh_a[1])
        r_sel[a] = 0.5 * (rsel_a[0] + rsel_a[1])
        r_tot[a] = 0.5 * (rtot_a[0] + rtot_a[1])

    m1 = (g_hat[0, 0] - g_hat[1, 0]) / (2.0 * G_IN) - 1.0
    m2 = (g_hat[2, 1] - g_hat[3, 1]) / (2.0 * G_IN) - 1.0
    return {
        "m": float(0.5 * (m1 + m2)),
        "m1": float(m1),
        "m2": float(m2),
        "R_total": float(np.mean(r_tot)),
        "R_shear": float(np.mean(r_sh)),
        "R_sel": float(np.mean(r_sel)),
    }


@dataclass
class TileCellStats:
    """Exact per-tile x 2D-(S/N, size)-cell sufficient statistics on training tiles."""

    tiles: tuple[str, ...]
    blocks: np.ndarray  # (nt,) int32
    snr_edges: np.ndarray
    size_edges: np.ndarray
    ncell: int
    # Per-tile overall cell sums: shapes (nt, 4, 5, nc), (nt, 4, 5, 2, nc), (nt, 4, 2, nc)
    w_br: np.ndarray
    e_br: np.ndarray
    rg: np.ndarray
    # Per-tile per-z-bin cell sums: z_bin index 0..3
    w_br_z: np.ndarray  # (nt, 4_z, 4_arm, 5_br, nc)
    e_br_z: np.ndarray  # (nt, 4_z, 4_arm, 5_br, 2, nc)
    rg_z: np.ndarray  # (nt, 4_z, 4_arm, 2, nc)
    tile_conditions: list[dict[str, float]]
    tile_m: np.ndarray  # (nt,) exact tile m
    tile_m_err: np.ndarray  # (nt,) tile m internal error (or approximate 1/sqrt(n_eff))


def build_tile_cell_stats(
    tiles: list[str],
    des_table: DESWeightTable,
    *,
    grid_shape: tuple[int, int] = (6, 5),
    snr_edges: np.ndarray | None = None,
    size_edges: np.ndarray | None = None,
    tile_err_map: dict[str, float] | None = None,
    dataset: str = "dark_rc2",
    cache_dir: Path = CACHE_DIR,
) -> TileCellStats:
    """Accumulate exact 4-arm 5-branch per-tile x 2D-cell sufficient statistics."""
    meta_map = {
        r["tile"]: r for r in load_tile_metadata(dataset, cache_dir=cache_dir)
    }

    # Pass 1: quantile edges on 1p2z NOSHEAR if not provided
    if snr_edges is None or size_edges is None:
        snr_sub, sz_sub = [], []
        for tile in tiles:
            obs = load_obs(
                dataset,
                tile,
                "1p2z",
                columns=(
                    "FLAGS",
                    "PRIMARY",
                    "MASK_4_Stars",
                    "N_EPOCH",
                    "MAG_AUTO",
                    "NGMIX_MCAL_TYPES_FAIL",
                    "NGMIX_N_EPOCH",
                    "NGMIX_G1_PSF_ORIG_NOSHEAR",
                    "NGMIX_G2_PSF_ORIG_NOSHEAR",
                    "NGMIX_FLAGS_NOSHEAR",
                    "NGMIX_FLUX_NOSHEAR",
                    "NGMIX_FLUX_ERR_NOSHEAR",
                    "NGMIX_T_NOSHEAR",
                    "NGMIX_T_PSF_RECONV_NOSHEAR",
                ),
                cache_dir=cache_dir,
            )
            pre = preselect_mask(obs)
            with np.errstate(divide="ignore", invalid="ignore"):
                snr = obs["NGMIX_FLUX_NOSHEAR"].astype(np.float64) / obs[
                    "NGMIX_FLUX_ERR_NOSHEAR"
                ].astype(np.float64)
                sz = obs["NGMIX_T_NOSHEAR"].astype(np.float64) / obs[
                    "NGMIX_T_PSF_RECONV_NOSHEAR"
                ].astype(np.float64)
            sel = (
                pre
                & (obs["NGMIX_FLAGS_NOSHEAR"] == 0)
                & (snr > 10.0)
                & (snr < 500.0)
                & (sz > 0.4)
                & (sz < 9.0)
                & np.isfinite(snr)
                & np.isfinite(sz)
            )
            snr_sub.append(snr[sel][::5].astype(np.float32))
            sz_sub.append(sz[sel][::5].astype(np.float32))
        snr_edges = np.quantile(
            np.concatenate(snr_sub), np.linspace(0.0, 1.0, grid_shape[0] + 1)[1:-1]
        )
        size_edges = np.quantile(
            np.concatenate(sz_sub), np.linspace(0.0, 1.0, grid_shape[1] + 1)[1:-1]
        )

    ncell = (len(snr_edges) + 1) * (len(size_edges) + 1)
    nt = len(tiles)
    w_br = np.zeros((nt, 4, 5, ncell), dtype=np.float64)
    e_br = np.zeros((nt, 4, 5, 2, ncell), dtype=np.float64)
    rg = np.zeros((nt, 4, 2, ncell), dtype=np.float64)
    w_br_z = np.zeros((nt, 4, 4, 5, ncell), dtype=np.float64)
    e_br_z = np.zeros((nt, 4, 4, 5, 2, ncell), dtype=np.float64)
    rg_z = np.zeros((nt, 4, 4, 2, ncell), dtype=np.float64)
    blocks = np.zeros(nt, dtype=np.int32)
    tile_conds: list[dict[str, float]] = []
    tile_m = np.zeros(nt, dtype=np.float64)
    tile_m_err = np.zeros(nt, dtype=np.float64)

    for ti, tile in enumerate(tiles):
        blocks[ti] = int(meta_map[tile]["block"])
        tc_list = []
        n_eff_list = []
        for ai, arm in enumerate(ARMS):
            obs = load_obs(dataset, tile, arm, columns=PAIR_OBS_COLS, cache_dir=cache_dir)
            tr = load_truth(dataset, tile, arm, columns=("Z_TRUE",), cache_dir=cache_dir)
            z_bin = assign_z_bins(tr["Z_TRUE"])
            pre = preselect_mask(obs)

            g0_1 = obs["NGMIX_G1_NOSHEAR"].astype(np.float64)
            g0_2 = obs["NGMIX_G2_NOSHEAR"].astype(np.float64)
            r11 = (
                obs["NGMIX_G1_1P"].astype(np.float64)
                - obs["NGMIX_G1_1M"].astype(np.float64)
            ) / (2.0 * H_MCAL)
            r22 = (
                obs["NGMIX_G2_2P"].astype(np.float64)
                - obs["NGMIX_G2_2M"].astype(np.float64)
            ) / (2.0 * H_MCAL)

            for bi, b in enumerate(BRANCHES):
                suf = BRANCH_SUFFIX[b]
                with np.errstate(divide="ignore", invalid="ignore"):
                    snr = obs[f"NGMIX_FLUX_{suf}"].astype(np.float64) / obs[
                        f"NGMIX_FLUX_ERR_{suf}"
                    ].astype(np.float64)
                    sz = obs[f"NGMIX_T_{suf}"].astype(np.float64) / obs[
                        "NGMIX_T_PSF_RECONV_NOSHEAR"
                    ].astype(np.float64)
                sel = (
                    pre
                    & (obs[f"NGMIX_FLAGS_{suf}"] == 0)
                    & (snr > 10.0)
                    & (snr < 500.0)
                    & (sz > 0.4)
                    & (sz < 9.0)
                    & np.isfinite(snr)
                    & np.isfinite(sz)
                )
                if not np.any(sel):
                    continue
                wb = des_table.evaluate(snr[sel], sz[sel])
                cb = _cell_index_2d(snr[sel], sz[sel], snr_edges, size_edges)
                g1s = g0_1[sel]
                g2s = g0_2[sel]
                zbs = z_bin[sel]

                w_br[ti, ai, bi] = np.bincount(cb, weights=wb, minlength=ncell)
                e_br[ti, ai, bi, 0] = np.bincount(cb, weights=wb * g1s, minlength=ncell)
                e_br[ti, ai, bi, 1] = np.bincount(cb, weights=wb * g2s, minlength=ncell)

                if bi == 0:
                    tc_list.append(compute_arm_tile_conditions(obs, sel))
                    ws = wb.sum()
                    w2s = (wb * wb).sum()
                    n_eff_list.append(ws * ws / max(w2s, 1e-30))
                    r11s = r11[sel]
                    r22s = r22[sel]
                    rg[ti, ai, 0] = np.bincount(cb, weights=wb * r11s, minlength=ncell)
                    rg[ti, ai, 1] = np.bincount(cb, weights=wb * r22s, minlength=ncell)

                # Per-z-bin accumulation
                for zi in range(4):
                    mz = zbs == (zi + 1)
                    if not np.any(mz):
                        continue
                    cz = cb[mz]
                    wz = wb[mz]
                    w_br_z[ti, zi, ai, bi] = np.bincount(cz, weights=wz, minlength=ncell)
                    e_br_z[ti, zi, ai, bi, 0] = np.bincount(
                        cz, weights=wz * g1s[mz], minlength=ncell
                    )
                    e_br_z[ti, zi, ai, bi, 1] = np.bincount(
                        cz, weights=wz * g2s[mz], minlength=ncell
                    )
                    if bi == 0:
                        rg_z[ti, zi, ai, 0] = np.bincount(
                            cz, weights=wz * r11s[mz], minlength=ncell
                        )
                        rg_z[ti, zi, ai, 1] = np.bincount(
                            cz, weights=wz * r22s[mz], minlength=ncell
                        )

        tcond = {k: float(np.mean([tc[k] for tc in tc_list])) for k in tc_list[0]}
        tile_conds.append(tcond)
        met = _mean_form_m_from_cell_sums(w_br[ti], e_br[ti], rg[ti])
        tile_m[ti] = met["m"]
        if tile_err_map is not None and tile in tile_err_map:
            tile_m_err[ti] = float(tile_err_map[tile])
        else:
            # Fallback scaling ~0.009 * sqrt(10800 / n_eff) when spatial-JK error not supplied
            tile_m_err[ti] = float(0.009 * np.sqrt(10800.0 / max(float(np.mean(n_eff_list)), 100.0)))

    return TileCellStats(
        tiles=tuple(tiles),
        blocks=blocks,
        snr_edges=snr_edges,
        size_edges=size_edges,
        ncell=ncell,
        w_br=w_br,
        e_br=e_br,
        rg=rg,
        w_br_z=w_br_z,
        e_br_z=e_br_z,
        rg_z=rg_z,
        tile_conditions=tile_conds,
        tile_m=tile_m,
        tile_m_err=tile_m_err,
    )


# ---------------------------------------------------------------------------
# Rung (a): Constant per redshift bin (and overall)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConstantBiasModel:
    """Rung (a): constant m overall and per true-redshift bin."""

    m_overall: float
    m_bins: dict[str, float]

    @classmethod
    def fit(cls, stats: TileCellStats, tile_mask: np.ndarray | None = None) -> ConstantBiasModel:
        idx = np.arange(len(stats.tiles)) if tile_mask is None else np.flatnonzero(tile_mask)
        m_all = _mean_form_m_from_cell_sums(
            stats.w_br[idx].sum(0), stats.e_br[idx].sum(0), stats.rg[idx].sum(0)
        )["m"]
        m_bins = {}
        for zi, bname in enumerate(Z_BIN_NAMES):
            m_bins[bname] = _mean_form_m_from_cell_sums(
                stats.w_br_z[idx, zi].sum(0),
                stats.e_br_z[idx, zi].sum(0),
                stats.rg_z[idx, zi].sum(0),
            )["m"]
        return cls(m_overall=float(m_all), m_bins=m_bins)

    def predict(self, z_bin_name: str | None = None) -> dict[str, float]:
        val = self.m_bins[z_bin_name] if z_bin_name is not None else self.m_overall
        return {"m": float(val), "m_err": 0.0}


# ---------------------------------------------------------------------------
# Rung (b): 2D (S/N, size) cell reweighting as in score_dark_rc2_escore.py
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CellReweightModel:
    """Rung (b): 2D (S/N, size) cell reweighting (observable-only, or +Z_TRUE diagnostic)."""

    snr_edges: np.ndarray
    size_edges: np.ndarray
    w_br: np.ndarray  # (4, 5, nc)
    e_br: np.ndarray  # (4, 5, 2, nc)
    rg: np.ndarray  # (4, 2, nc)
    w_train_cell: np.ndarray  # (nc,) mean NOSHEAR weight per cell
    # Optional per-z-bin cell sums for +Z_TRUE diagnostic only
    w_br_z: np.ndarray | None = None
    e_br_z: np.ndarray | None = None
    rg_z: np.ndarray | None = None
    w_train_cell_z: np.ndarray | None = None

    @classmethod
    def fit(
        cls,
        stats: TileCellStats,
        tile_mask: np.ndarray | None = None,
        *,
        include_z_bins: bool = False,
    ) -> CellReweightModel:
        idx = np.arange(len(stats.tiles)) if tile_mask is None else np.flatnonzero(tile_mask)
        wb = stats.w_br[idx].sum(0)
        eb = stats.e_br[idx].sum(0)
        rg = stats.rg[idx].sum(0)
        wtc = wb[:, 0, :].mean(axis=0)
        if include_z_bins:
            wbz = stats.w_br_z[idx].sum(0)
            ebz = stats.e_br_z[idx].sum(0)
            rgz = stats.rg_z[idx].sum(0)
            wtcz = wbz[:, :, 0, :].mean(axis=1)
        else:
            wbz = ebz = rgz = wtcz = None
        return cls(
            snr_edges=stats.snr_edges,
            size_edges=stats.size_edges,
            w_br=wb,
            e_br=eb,
            rg=rg,
            w_train_cell=wtc,
            w_br_z=wbz,
            e_br_z=ebz,
            rg_z=rgz,
            w_train_cell_z=wtcz,
        )

    def predict_from_cell_weights(
        self, target_cell_w: np.ndarray, *, z_bin_idx: int | None = None
    ) -> dict[str, float]:
        if z_bin_idx is not None and self.w_br_z is not None:
            wtc = self.w_train_cell_z[z_bin_idx]
            wb, eb, rg = self.w_br_z[z_bin_idx], self.e_br_z[z_bin_idx], self.rg_z[z_bin_idx]
        else:
            wtc = self.w_train_cell
            wb, eb, rg = self.w_br, self.e_br, self.rg
        ok = wtc > 1e-12
        omega = np.where(ok, target_cell_w / np.where(ok, wtc, 1.0), 0.0)
        met = _mean_form_m_from_cell_sums(wb, eb, rg, omega=omega)
        return {"m": float(met["m"]), "m_err": 0.0, "R_total": float(met["R_total"])}

    def predict(
        self,
        log_snr: np.ndarray,
        log_size: np.ndarray,
        w_des: np.ndarray,
        *,
        z_bin_idx: int | None = None,
    ) -> dict[str, float]:
        snr = 10.0 ** np.asarray(log_snr, dtype=np.float64)
        sz = 10.0 ** np.asarray(log_size, dtype=np.float64)
        c = _cell_index_2d(snr, sz, self.snr_edges, self.size_edges)
        ncell = len(self.w_train_cell)
        tw = np.bincount(c, weights=np.asarray(w_des, dtype=np.float64), minlength=ncell)
        return self.predict_from_cell_weights(tw, z_bin_idx=z_bin_idx)


# ---------------------------------------------------------------------------
# Rung (c): Linear model in tile conditions on top of Rung (b)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LinearConditionModel:
    """Rung (c): weighted ridge-linear residual in tile conditions on top of Rung (b)."""

    cell_model: CellReweightModel
    cond_names: tuple[str, ...]
    x_mean: np.ndarray
    x_std: np.ndarray
    beta: np.ndarray  # (1 + P,) intercept + standardized slopes
    cov_beta: np.ndarray  # (1 + P, 1 + P)

    @classmethod
    def fit(
        cls,
        stats: TileCellStats,
        tile_mask: np.ndarray | None = None,
        *,
        cond_names: tuple[str, ...] = FULL_COND_NAMES,
        ridge_alpha: float = 1.0,
    ) -> LinearConditionModel:
        idx = np.arange(len(stats.tiles)) if tile_mask is None else np.flatnonzero(tile_mask)
        cell_model = CellReweightModel.fit(stats, tile_mask=tile_mask)
        # Predict Rung (b) on each training tile
        resid = np.empty(len(idx), dtype=np.float64)
        sigma = np.empty(len(idx), dtype=np.float64)
        X_raw = np.empty((len(idx), len(cond_names)), dtype=np.float64)
        for j, ti in enumerate(idx):
            tw = stats.w_br[ti, :, 0, :].mean(axis=0)
            m_b = cell_model.predict_from_cell_weights(tw)["m"]
            resid[j] = stats.tile_m[ti] - m_b
            sigma[j] = stats.tile_m_err[ti]
            tc = stats.tile_conditions[ti]
            for ci, cn in enumerate(cond_names):
                val = tc[cn]
                if cn == "tile_det_density":
                    val /= 1e5
                elif cn == "tile_star_density":
                    val /= 1e4
                X_raw[j, ci] = val

        ok = np.isfinite(resid) & np.isfinite(sigma) & (sigma > 0.0) & np.all(np.isfinite(X_raw), axis=1)
        resid, sigma, X_raw = resid[ok], sigma[ok], X_raw[ok]
        x_mean = X_raw.mean(axis=0)
        x_std = np.maximum(X_raw.std(axis=0), 1e-6)
        Xs = (X_raw - x_mean) / x_std
        A = np.column_stack([np.ones(len(resid)), Xs])
        w = 1.0 / (sigma * sigma)
        AtWA = A.T @ (A * w[:, None])
        reg = np.diag([0.0] + [ridge_alpha] * len(cond_names))
        # Scale ridge penalty by typical precision weight so alpha=1 is weak shrinkage
        w_scale = float(np.median(w))
        H = AtWA + reg * w_scale
        beta = np.linalg.solve(H, A.T @ (w * resid))
        cov_beta = np.linalg.inv(H) @ AtWA @ np.linalg.inv(H)
        return cls(
            cell_model=cell_model,
            cond_names=cond_names,
            x_mean=x_mean,
            x_std=x_std,
            beta=beta,
            cov_beta=cov_beta,
        )

    def predict(
        self,
        X: np.ndarray,
        feature_names: tuple[str, ...],
        w_des: np.ndarray,
    ) -> dict[str, float]:
        fidx = {n: i for i, n in enumerate(feature_names)}
        w = np.asarray(w_des, dtype=np.float64)
        base = self.cell_model.predict(X[:, fidx["log_snr"]], X[:, fidx["log_size"]], w)
        # Weighted mean standardized tile conditions of target sample
        c_vec = np.array(
            [
                float(np.dot(w, X[:, fidx[cn]]) / max(w.sum(), 1e-30))
                for cn in self.cond_names
            ],
            dtype=np.float64,
        )
        cs = (c_vec - self.x_mean) / self.x_std
        a_vec = np.concatenate([[1.0], cs])
        dm = float(a_vec @ self.beta)
        dm_se = float(np.sqrt(max(a_vec @ self.cov_beta @ a_vec, 0.0)))
        return {"m": float(base["m"] + dm), "m_err": dm_se, "m_base_b": float(base["m"]), "dm_cond": dm}


# ---------------------------------------------------------------------------
# Helper: block-stratified 5-fold assignment for ensembles
# ---------------------------------------------------------------------------


def _make_ensemble_folds(
    blocks: np.ndarray, tiles: tuple[str, ...], n_members: int = 5
) -> list[np.ndarray]:
    """Return list of boolean tile-masks (one per ensemble member, holding out ~1/n_members of blocks/tiles)."""
    uniq_blk = np.unique(blocks)
    masks: list[np.ndarray] = []
    if len(uniq_blk) >= n_members:
        for k in range(n_members):
            hold = set(uniq_blk[k::n_members].tolist())
            masks.append(np.array([int(b) not in hold for b in blocks], dtype=bool))
    else:
        # Fallback when a condition split has fewer than n_members blocks: fold over tiles
        nt = len(tiles)
        for k in range(n_members):
            m = np.ones(nt, dtype=bool)
            m[k::n_members] = False
            masks.append(m)
    return masks


def _smooth_poly_basis(log_snr: np.ndarray, log_size: np.ndarray) -> np.ndarray:
    """Smooth degree-2 polynomial basis in (log_snr, log_size) for selection-boundary residual.

    Intentionally excludes tile conditions so all survey-condition extrapolation is
    learned directly by the pair-response model rather than polynomial extrapolation.
    """
    s = (log_snr - 1.4) / 0.3
    z = (log_size - 0.05) / 0.3
    return np.column_stack([np.ones_like(s), s, z, s * s, z * z, s * z])


def _calibrate_selection_residual(
    pred_dr_pair: np.ndarray,
    pred_r_mcal: np.ndarray,
    X_fold: np.ndarray,
    w_fold: np.ndarray,
    tile_idx_fold: np.ndarray,
    fidx: dict[str, int],
    stats: TileCellStats,
    train_tile_indices: np.ndarray,
    *,
    ridge: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit smooth (log_snr, log_size, seeing) selection-response residual on exact cell & tile moments.

    Calibrates the difference between matched-pair response (which omits selection/weight
    boundary crossing and outside-NOSHEAR 1P/1M contributions) and exact mean-form metacal m.
    Returns ``(beta_dr_sel, beta_r_sel)`` for ``_smooth_poly_basis``.
    """
    snr = 10.0 ** X_fold[:, fidx["log_snr"]].astype(np.float64)
    sz = 10.0 ** X_fold[:, fidx["log_size"]].astype(np.float64)
    cell = _cell_index_2d(snr, sz, stats.snr_edges, stats.size_edges)
    nc = stats.ncell

    # Exact cell-level residuals across all training tiles in this fold
    wb_c = stats.w_br[train_tile_indices].sum(0)
    eb_c = stats.e_br[train_tile_indices].sum(0)
    rg_c = stats.rg[train_tile_indices].sum(0)

    B_all = _smooth_poly_basis(
        X_fold[:, fidx["log_snr"]].astype(np.float64),
        X_fold[:, fidx["log_size"]].astype(np.float64),
    )
    w_f = w_fold.astype(np.float64)

    rows_B = []
    rows_y_dr = []
    rows_y_rs = []
    rows_w = []

    for c in range(nc):
        mc = cell == c
        if not np.any(mc):
            continue
        wc_sum = float(w_f[mc].sum())
        if wc_sum <= 0.0:
            continue
        met_c = _mean_form_m_from_cell_sums(wb_c[:, :, c], eb_c[:, :, :, c], rg_c[:, :, c])
        if not (np.isfinite(met_c["m"]) and np.isfinite(met_c["R_total"])):
            continue
        dr_exact_c = met_c["m"] * met_c["R_total"]
        dr_pair_c = float(np.dot(w_f[mc], pred_dr_pair[mc]) / wc_sum)
        r_mcal_c = float(np.dot(w_f[mc], pred_r_mcal[mc]) / wc_sum)
        b_mean = (w_f[mc] @ B_all[mc]) / wc_sum
        rows_B.append(b_mean)
        rows_y_dr.append(dr_exact_c - dr_pair_c)
        rows_y_rs.append(met_c["R_total"] - r_mcal_c)
        rows_w.append(wc_sum)

    # 2. Also include per-tile residuals so seeing dependence of selection residual is anchored
    t_set = set(train_tile_indices.tolist())
    # Normalize tile weights to match total cell weight budget (equal 50/50 anchor)
    tot_cell_w = sum(rows_w)
    tile_w_raw = []
    tile_rows = []
    for ti in train_tile_indices:
        mt = tile_idx_fold == ti
        if not np.any(mt):
            continue
        wt_sum = float(w_f[mt].sum())
        if wt_sum <= 0.0:
            continue
        met_t = _mean_form_m_from_cell_sums(stats.w_br[ti], stats.e_br[ti], stats.rg[ti])
        if not (np.isfinite(met_t["m"]) and np.isfinite(met_t["R_total"])):
            continue
        dr_exact_t = met_t["m"] * met_t["R_total"]
        dr_pair_t = float(np.dot(w_f[mt], pred_dr_pair[mt]) / wt_sum)
        r_mcal_t = float(np.dot(w_f[mt], pred_r_mcal[mt]) / wt_sum)
        b_mean = (w_f[mt] @ B_all[mt]) / wt_sum
        tile_rows.append((b_mean, dr_exact_t - dr_pair_t, met_t["R_total"] - r_mcal_t))
        tile_w_raw.append(wt_sum)
    if tile_rows and sum(tile_w_raw) > 0:
        scale_t = 0.5 * tot_cell_w / sum(tile_w_raw)
        for (bm, ydr, yrs), wt in zip(tile_rows, tile_w_raw):
            rows_B.append(bm)
            rows_y_dr.append(ydr)
            rows_y_rs.append(yrs)
            rows_w.append(wt * scale_t)

    _ = t_set
    B = np.asarray(rows_B, dtype=np.float64)
    y_dr = np.asarray(rows_y_dr, dtype=np.float64)
    y_rs = np.asarray(rows_y_rs, dtype=np.float64)
    W = np.asarray(rows_w, dtype=np.float64)
    W = W / max(np.mean(W), 1e-30)

    p = B.shape[1]
    reg = np.diag([0.0] + [ridge] * (p - 1))
    H = B.T @ (B * W[:, None]) + reg
    beta_dr = np.linalg.solve(H, B.T @ (W * y_dr))
    beta_rs = np.linalg.solve(H, B.T @ (W * y_rs))
    return beta_dr, beta_rs


# ---------------------------------------------------------------------------
# Rung (d): Smooth JAX MLP ensemble trained on matched sheared-arm pairs
# ---------------------------------------------------------------------------


def _pair_mlp_loss(params, xs, dr_t, rm_t, w, *, weight_decay: float = 3e-3):
    out = _mlp(params, xs)
    err_dr = out[:, 0] - dr_t
    err_rm = out[:, 1] - rm_t
    w_sum = jnp.maximum(jnp.sum(w), 1e-12)
    mse = jnp.sum(w * (err_dr * err_dr + 0.25 * err_rm * err_rm)) / w_sum
    reg = weight_decay * sum(jnp.sum(wt * wt) for wt, _ in params)
    return mse + reg


@dataclass(frozen=True)
class _PairMember:
    params: Any
    x_mean: jax.Array
    x_scale: jax.Array
    beta_dr_sel: np.ndarray
    beta_r_sel: np.ndarray


@dataclass(frozen=True)
class PairEnsembleModel:
    """Rung (d): 5-member smooth JAX MLP ensemble trained on matched sheared-arm pairs."""

    feature_names: tuple[str, ...]
    members: tuple[_PairMember, ...]
    use_z_true: bool = False

    @classmethod
    def fit(
        cls,
        pairs: MatchedPairDataset,
        stats: TileCellStats,
        *,
        feature_names: tuple[str, ...] = FULL_FEATURES,
        use_z_true: bool = False,
        tile_mask: np.ndarray | None = None,
        n_members: int = 5,
        hidden: tuple[int, ...] = (32, 32),
        steps: int = 1200,
        batch_size: int = 8192,
        learning_rate: float = 2e-3,
        weight_decay: float = 1e-2,
        seed: int = 42,
    ) -> PairEnsembleModel:
        fidx_all = {n: i for i, n in enumerate(pairs.feature_names)}
        col_idx = [fidx_all[n] for n in feature_names]
        X_all = pairs.X[:, col_idx]
        if use_z_true:
            zt_clean = np.clip(np.nan_to_num(pairs.z_true, nan=0.6), 0.0, 3.0)
            X_all = np.column_stack([X_all, zt_clean[:, None]]).astype(np.float32)

        # Compute per-galaxy matched-pair target with 0.5/1.0 pair weighting
        ep = pairs.e_plus.astype(np.float64)
        em = pairs.e_minus.astype(np.float64)
        rm = pairs.r_mcal.astype(np.float64)
        ok = np.isfinite(ep) & np.isfinite(em) & np.isfinite(rm)
        cnt = np.sum(ok, axis=1)
        r_pair = np.sum(np.where(ok, (ep - em) / (2.0 * G_IN), 0.0), axis=1) / np.maximum(cnt, 1)
        r_mc = np.sum(np.where(ok, rm, 0.0), axis=1) / np.maximum(cnt, 1)
        dr_target = r_pair - r_mc
        w_fit_all = pairs.w_des.astype(np.float64) * (0.5 * cnt)
        valid_row = (cnt > 0) & np.isfinite(dr_target) & np.isfinite(r_mc) & (w_fit_all > 0.0)

        # Restrict to allowed training tiles (for condition splits)
        if tile_mask is not None:
            allowed_ti = np.flatnonzero(tile_mask)
            allowed_set = set(allowed_ti.tolist())
            sub_blocks = stats.blocks[allowed_ti]
            sub_tiles = tuple(stats.tiles[i] for i in allowed_ti)
            fold_sub_masks = _make_ensemble_folds(sub_blocks, sub_tiles, n_members=n_members)
            fold_tile_indices = [allowed_ti[fm] for fm in fold_sub_masks]
        else:
            fold_masks = _make_ensemble_folds(stats.blocks, stats.tiles, n_members=n_members)
            fold_tile_indices = [np.flatnonzero(fm) for fm in fold_masks]
            allowed_set = set(range(len(stats.tiles)))
        _ = allowed_set

        members: list[_PairMember] = []
        loss_fn = partial(_pair_mlp_loss, weight_decay=float(weight_decay))
        key_master = jax.random.PRNGKey(seed)

        for k, tr_ti in enumerate(fold_tile_indices):
            in_fold = valid_row & np.isin(pairs.tile_idx, tr_ti)
            Xk = jnp.asarray(X_all[in_fold], dtype=jnp.float32)
            drk = jnp.asarray(dr_target[in_fold], dtype=jnp.float32)
            rmk = jnp.asarray(r_mc[in_fold], dtype=jnp.float32)
            wk = jnp.asarray(w_fit_all[in_fold], dtype=jnp.float32)

            xm, xs_std = _moments(Xk)
            xs = (Xk - xm) / xs_std

            key_master, ki, kf = jax.random.split(key_master, 3)
            params = _init_mlp(ki, (Xk.shape[1], *hidden, 2))
            # Initialize output biases to weighted training means for fast unbiased convergence
            w_last, _b_last = params[-1]
            dr_mean = jnp.sum(wk * drk) / jnp.sum(wk)
            rm_mean = jnp.sum(wk * rmk) / jnp.sum(wk)
            params = [*params[:-1], (w_last * 0.1, jnp.array([dr_mean, rm_mean], dtype=jnp.float32))]

            params = _adam(
                loss_fn,
                params,
                (xs, drk, rmk, wk),
                key=kf,
                steps=steps,
                batch_size=batch_size,
                learning_rate=learning_rate,
            )

            # Evaluate predictions on this fold's training rows in chunks to calibrate selection residual
            pred_dr, pred_rm = _eval_mlp_2ch(params, X_all[in_fold], xm, xs_std)
            beta_dr_sel, beta_r_sel = _calibrate_selection_residual(
                pred_dr,
                pred_rm,
                pairs.X[in_fold],
                pairs.w_des[in_fold],
                pairs.tile_idx[in_fold],
                fidx_all,
                stats,
                tr_ti,
            )
            members.append(
                _PairMember(
                    params=params,
                    x_mean=xm,
                    x_scale=xs_std,
                    beta_dr_sel=beta_dr_sel,
                    beta_r_sel=beta_r_sel,
                )
            )

        return cls(
            feature_names=feature_names,
            members=tuple(members),
            use_z_true=use_z_true,
        )

    def predict_per_object(
        self,
        X: np.ndarray,
        source_feature_names: tuple[str, ...],
        *,
        z_true: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(dr_members, r_members)`` each of shape ``(n_members, N)``."""
        fidx = {n: i for i, n in enumerate(source_feature_names)}
        col_idx = [fidx[n] for n in self.feature_names]
        X_in = X[:, col_idx]
        if self.use_z_true:
            if z_true is None:
                raise ValueError("z_true required when use_z_true=True")
            zt_clean = np.clip(np.nan_to_num(z_true, nan=0.6), 0.0, 3.0)
            X_in = np.column_stack([X_in, zt_clean[:, None]]).astype(np.float32)

        B = _smooth_poly_basis(
            X[:, fidx["log_snr"]].astype(np.float64),
            X[:, fidx["log_size"]].astype(np.float64),
        )
        dr_list, r_list = [], []
        for mem in self.members:
            dr_p, r_p = _eval_mlp_2ch(mem.params, X_in, mem.x_mean, mem.x_scale)
            dr_list.append(dr_p + B @ mem.beta_dr_sel)
            r_list.append(r_p + B @ mem.beta_r_sel)
        return np.stack(dr_list, axis=0), np.stack(r_list, axis=0)

    def predict(
        self,
        X: np.ndarray,
        source_feature_names: tuple[str, ...],
        w_des: np.ndarray,
        *,
        z_true: np.ndarray | None = None,
        r_total_obs: float | None = None,
    ) -> dict[str, Any]:
        dr_m, r_m = self.predict_per_object(X, source_feature_names, z_true=z_true)
        w = np.asarray(w_des, dtype=np.float64)
        w_sum = max(float(w.sum()), 1e-30)
        ms = []
        for k in range(len(self.members)):
            num = float(np.dot(w, dr_m[k]) / w_sum)
            den = float(r_total_obs) if r_total_obs is not None else float(np.dot(w, r_m[k]) / w_sum)
            ms.append(num / max(den, 1e-6))
        ms_arr = np.asarray(ms, dtype=np.float64)
        return {
            "m": float(np.mean(ms_arr)),
            "m_err": float(np.std(ms_arr, ddof=1)) if len(ms_arr) > 1 else 0.0,
            "members": [float(v) for v in ms_arr],
        }


def _eval_mlp_2ch(
    params: Any, X: np.ndarray, x_mean: jax.Array, x_scale: jax.Array, chunk_size: int = 131_072
) -> tuple[np.ndarray, np.ndarray]:
    n = len(X)
    dr = np.empty(n, dtype=np.float64)
    rm = np.empty(n, dtype=np.float64)

    @jax.jit
    def _fwd(xc):
        xs = (xc - x_mean) / x_scale
        return _mlp(params, xs)

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        out = np.asarray(_fwd(jnp.asarray(X[s:e], dtype=jnp.float32)), dtype=np.float64)
        dr[s:e] = out[:, 0]
        rm[s:e] = out[:, 1]
    return dr, rm


# ---------------------------------------------------------------------------
# Rung (e): narcissus.observe.transfer ShearCoupling ensemble (5 members)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ShearCouplingMember:
    measurement: Measurement
    shapes: Shapes
    resp_diff: ShearResponse
    coupling_diff: ShearCoupling
    coupling_obs_img: ShearCoupling
    coupling_obs_mcal: ShearCoupling
    resp_mcal: ShearResponse
    xi_coef: np.ndarray  # (2,) linear coupling weight on delta_xi = xi_img - xi_mcal
    beta_dr_sel: np.ndarray
    beta_r_sel: np.ndarray


@dataclass(frozen=True)
class ShearCouplingEnsembleModel:
    """Rung (e): 5-member ensemble built on narcissus.observe.transfer ShearCoupling."""

    input_feature_names: tuple[str, ...]  # observables excluding log_snr, log_size (those are y_obs)
    members: tuple[_ShearCouplingMember, ...]
    use_z_true: bool = False

    @classmethod
    def fit(
        cls,
        pairs: MatchedPairDataset,
        stats: TileCellStats,
        *,
        feature_names: tuple[str, ...] = FULL_FEATURES,
        use_z_true: bool = False,
        tile_mask: np.ndarray | None = None,
        n_members: int = 5,
        max_rows_per_member: int = 400_000,
        steps: int = 800,
        batch_size: int = 8192,
        seed: int = 1042,
    ) -> ShearCouplingEnsembleModel:
        # y_obs = (ln(snr), ln(size)) are the ShearCoupling outputs; all other features are inputs.
        input_names = tuple(n for n in feature_names if n not in ("log_snr", "log_size"))
        fidx_all = {n: i for i, n in enumerate(pairs.feature_names)}
        ln10 = float(np.log(10.0))

        # Valid rows with finite pair & metacal values
        ep = pairs.e_plus.astype(np.float64)
        em = pairs.e_minus.astype(np.float64)
        rm = pairs.r_mcal.astype(np.float64)
        ok_p = np.isfinite(ep) & np.isfinite(em) & np.isfinite(rm)
        cnt = np.sum(ok_p, axis=1)
        valid_row = (
            (cnt > 0)
            & (pairs.w_des > 0.0)
            & np.all(np.isfinite(pairs.e_obs), axis=1)
            & np.all(np.isfinite(pairs.e_psf), axis=1)
        )

        if tile_mask is not None:
            allowed_ti = np.flatnonzero(tile_mask)
            sub_blocks = stats.blocks[allowed_ti]
            sub_tiles = tuple(stats.tiles[i] for i in allowed_ti)
            fold_sub_masks = _make_ensemble_folds(sub_blocks, sub_tiles, n_members=n_members)
            fold_tile_indices = [allowed_ti[fm] for fm in fold_sub_masks]
        else:
            fold_masks = _make_ensemble_folds(stats.blocks, stats.tiles, n_members=n_members)
            fold_tile_indices = [np.flatnonzero(fm) for fm in fold_masks]

        members: list[_ShearCouplingMember] = []
        key_master = jax.random.PRNGKey(seed)
        rng = np.random.default_rng(seed)

        for _k, tr_ti in enumerate(fold_tile_indices):
            in_fold_idx = np.flatnonzero(valid_row & np.isin(pairs.tile_idx, tr_ti))
            if len(in_fold_idx) > max_rows_per_member:
                fit_idx = np.sort(rng.choice(in_fold_idx, size=max_rows_per_member, replace=False))
            else:
                fit_idx = in_fold_idx

            inp_fit = {
                n: jnp.asarray(pairs.X[fit_idx, fidx_all[n]], dtype=jnp.float32)
                for n in input_names
            }
            if use_z_true:
                zt_f = np.clip(np.nan_to_num(pairs.z_true[fit_idx], nan=0.6), 0.0, 3.0)
                inp_fit["z_true"] = jnp.asarray(zt_f, dtype=jnp.float32)

            y_obs_fit = {
                "ln_snr": jnp.asarray(pairs.X[fit_idx, fidx_all["log_snr"]] * ln10, dtype=jnp.float32),
                "ln_size": jnp.asarray(pairs.X[fit_idx, fidx_all["log_size"]] * ln10, dtype=jnp.float32),
            }
            w_fit = jnp.asarray(pairs.w_des[fit_idx], dtype=jnp.float32)

            ep_f = pairs.e_plus[fit_idx].astype(np.float64)
            em_f = pairs.e_minus[fit_idx].astype(np.float64)
            rm_f = pairs.r_mcal[fit_idx].astype(np.float64)
            dr_comp = (ep_f - em_f) / (2.0 * G_IN) - rm_f
            # Encode dr_comp and rm_f directly with step=0.5 (no float32 e_obs cancellation).
            ep_diff = jnp.asarray(0.5 * dr_comp, dtype=jnp.float32)
            em_diff = jnp.asarray(-0.5 * dr_comp, dtype=jnp.float32)
            ep_rm = jnp.asarray(0.5 * rm_f, dtype=jnp.float32)
            em_rm = jnp.asarray(-0.5 * rm_f, dtype=jnp.float32)

            # Image-arm and metacal observable-shear pairs for obs_params (xi_img, xi_mcal).
            ep_img = jnp.asarray(ep_f, dtype=jnp.float32)
            em_img = jnp.asarray(em_f, dtype=jnp.float32)
            e_obs_f = pairs.e_obs[fit_idx].astype(np.float32)
            yp_img = {
                "ln_snr": jnp.asarray(pairs.log_snr_plus[fit_idx], dtype=jnp.float32),
                "ln_size": jnp.asarray(pairs.log_size_plus[fit_idx], dtype=jnp.float32),
            }
            ym_img = {
                "ln_snr": jnp.asarray(pairs.log_snr_minus[fit_idx], dtype=jnp.float32),
                "ln_size": jnp.asarray(pairs.log_size_minus[fit_idx], dtype=jnp.float32),
            }
            yp_mc = {
                "ln_snr": jnp.asarray(pairs.log_snr_mcal_p[fit_idx], dtype=jnp.float32),
                "ln_size": jnp.asarray(pairs.log_size_mcal_p[fit_idx], dtype=jnp.float32),
            }
            ym_mc = {
                "ln_snr": jnp.asarray(pairs.log_snr_mcal_m[fit_idx], dtype=jnp.float32),
                "ln_size": jnp.asarray(pairs.log_size_mcal_m[fit_idx], dtype=jnp.float32),
            }

            key_master, k_meas, k_shp, k_rd, k_cd, k_rm, k_oi, k_om = jax.random.split(
                key_master, 8
            )

            measurement = fit_measurement(
                inp_fit,
                y_obs_fit,
                key=k_meas,
                weight=w_fit,
                n_components=3,
                hidden=(32, 32),
                steps=steps,
                batch_size=batch_size,
            )
            shapes = fit_shapes(
                inp_fit,
                jnp.zeros((len(fit_idx), 2), dtype=jnp.float32),
                jnp.asarray(pairs.e_psf[fit_idx], dtype=jnp.float32),
                jnp.asarray(e_obs_f, dtype=jnp.float32),
                key=k_shp,
                weight=w_fit,
                hidden=(16,),
                steps=min(200, steps),
                batch_size=batch_size,
            )
            # Direct unbiased MSE fit of response excess dr = r_img - r_mcal + c_R(x).(y - E[y|x])
            resp_diff = fit_shear_response(
                inp_fit,
                ep_diff,
                em_diff,
                step=0.5,
                key=k_rd,
                weight=w_fit,
                hidden=(32, 32),
                steps=steps,
                batch_size=batch_size,
                weight_decay=1e-2,
            )
            coupling_diff = fit_shear_coupling(
                measurement,
                shapes,
                resp_diff,
                inp_fit,
                e_plus=ep_diff,
                e_minus=em_diff,
                y_obs=y_obs_fit,
                step=0.5,
                key=k_cd,
                weight=w_fit,
                hidden=(32, 32),
                steps=steps,
                batch_size=batch_size,
                resp_weight_decay=1e-2,
                huber_delta=None,
            )
            # Observable-shear couplings xi_img(x) and xi_mcal(x)
            coupling_obs_img = fit_shear_coupling(
                measurement,
                shapes,
                resp_diff,
                inp_fit,
                e_plus=ep_img,
                e_minus=em_img,
                y_plus=yp_img,
                y_minus=ym_img,
                step=G_IN,
                key=k_oi,
                weight=w_fit,
                hidden=(32, 32),
                steps=steps,
                batch_size=batch_size,
                obs_weight_decay=1e-2,
                huber_delta=5.0,
            )
            coupling_obs_mcal = fit_shear_coupling(
                measurement,
                shapes,
                resp_diff,
                inp_fit,
                e_plus=jnp.asarray(e_obs_f, dtype=jnp.float32),
                e_minus=jnp.asarray(e_obs_f, dtype=jnp.float32),
                y_plus=yp_mc,
                y_minus=ym_mc,
                step=H_MCAL,
                key=k_om,
                weight=w_fit,
                hidden=(32, 32),
                steps=steps,
                batch_size=batch_size,
                obs_weight_decay=1e-2,
                huber_delta=5.0,
            )
            resp_mcal = fit_shear_response(
                inp_fit,
                ep_rm,
                em_rm,
                step=0.5,
                key=k_rm,
                weight=w_fit,
                hidden=(32, 32),
                steps=steps,
                batch_size=batch_size,
                weight_decay=1e-2,
            )

            dr_ev, r_mc_ev, dxi_ev = _eval_sc_member_raw(
                measurement,
                resp_diff,
                coupling_diff,
                coupling_obs_img,
                coupling_obs_mcal,
                resp_mcal,
                pairs.X[in_fold_idx],
                pairs.feature_names,
                input_names,
                z_true=pairs.z_true[in_fold_idx] if use_z_true else None,
            )

            xi_coef, beta_dr_sel, beta_r_sel = _calibrate_sc_residual(
                dr_ev,
                r_mc_ev,
                dxi_ev,
                pairs.X[in_fold_idx],
                pairs.w_des[in_fold_idx],
                pairs.tile_idx[in_fold_idx],
                fidx_all,
                stats,
                tr_ti,
            )

            members.append(
                _ShearCouplingMember(
                    measurement=measurement,
                    shapes=shapes,
                    resp_diff=resp_diff,
                    coupling_diff=coupling_diff,
                    coupling_obs_img=coupling_obs_img,
                    coupling_obs_mcal=coupling_obs_mcal,
                    resp_mcal=resp_mcal,
                    xi_coef=xi_coef,
                    beta_dr_sel=beta_dr_sel,
                    beta_r_sel=beta_r_sel,
                )
            )

        return cls(
            input_feature_names=input_names,
            members=tuple(members),
            use_z_true=use_z_true,
        )

    def predict_per_object(
        self,
        X: np.ndarray,
        source_feature_names: tuple[str, ...],
        *,
        z_true: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        fidx = {n: i for i, n in enumerate(source_feature_names)}
        B = _smooth_poly_basis(
            X[:, fidx["log_snr"]].astype(np.float64),
            X[:, fidx["log_size"]].astype(np.float64),
        )
        dr_list, r_list = [], []
        for mem in self.members:
            dr_p, r_mc, dxi = _eval_sc_member_raw(
                mem.measurement,
                mem.resp_diff,
                mem.coupling_diff,
                mem.coupling_obs_img,
                mem.coupling_obs_mcal,
                mem.resp_mcal,
                X,
                source_feature_names,
                self.input_feature_names,
                z_true=z_true if self.use_z_true else None,
            )
            dr_list.append(dr_p + np.clip(dxi, -2.0, 2.0) @ mem.xi_coef + B @ mem.beta_dr_sel)
            r_list.append(r_mc + B @ mem.beta_r_sel)
        return np.stack(dr_list, axis=0), np.stack(r_list, axis=0)

    def predict(
        self,
        X: np.ndarray,
        source_feature_names: tuple[str, ...],
        w_des: np.ndarray,
        *,
        z_true: np.ndarray | None = None,
        r_total_obs: float | None = None,
    ) -> dict[str, Any]:
        dr_m, r_m = self.predict_per_object(X, source_feature_names, z_true=z_true)
        w = np.asarray(w_des, dtype=np.float64)
        w_sum = max(float(w.sum()), 1e-30)
        ms = []
        for k in range(len(self.members)):
            num = float(np.dot(w, dr_m[k]) / w_sum)
            den = float(r_total_obs) if r_total_obs is not None else float(np.dot(w, r_m[k]) / w_sum)
            ms.append(num / max(den, 1e-6))
        ms_arr = np.asarray(ms, dtype=np.float64)
        return {
            "m": float(np.mean(ms_arr)),
            "m_err": float(np.std(ms_arr, ddof=1)) if len(ms_arr) > 1 else 0.0,
            "members": [float(v) for v in ms_arr],
        }


def _eval_sc_member_raw(
    measurement: Measurement,
    resp_diff: ShearResponse,
    coupling_diff: ShearCoupling,
    coupling_obs_img: ShearCoupling,
    coupling_obs_mcal: ShearCoupling,
    resp_mcal: ShearResponse,
    X: np.ndarray,
    source_feature_names: tuple[str, ...],
    input_names: tuple[str, ...],
    *,
    z_true: np.ndarray | None = None,
    chunk_size: int = 65_536,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate direct dr(x, y), R_mcal(x), and delta_xi(x) = xi_img(x) - xi_mcal(x)."""
    fidx = {n: i for i, n in enumerate(source_feature_names)}
    ln10 = float(np.log(10.0))
    n = len(X)
    dr_out = np.empty(n, dtype=np.float64)
    r_mc_out = np.empty(n, dtype=np.float64)
    dxi_out = np.empty((n, 2), dtype=np.float64)

    @jax.jit
    def _eval_chunk(inp_c, y_c):
        wm, mum, _ = _sub_gaussian(measurement, inp_c, ("ln_snr", "ln_size"))
        y_bar = jnp.clip(
            jnp.sum(wm[..., None] * mum, axis=1),
            measurement.out_min,
            measurement.out_max,
        )
        dy = y_c - y_bar

        x_arr = jnp.stack([inp_c[k] for k in resp_diff.input_names], axis=-1)
        xr_d = (x_arr - resp_diff.mean) / resp_diff.scale
        dr0 = _mlp(resp_diff.params, xr_d)[:, 0]
        xc_d = (x_arr - coupling_diff.mean) / coupling_diff.scale
        cr_d = _mlp(coupling_diff.resp_params, xc_d)
        dr = dr0 + jnp.sum(cr_d * dy, axis=-1)

        xc_i = (x_arr - coupling_obs_img.mean) / coupling_obs_img.scale
        xi_i = _mlp(coupling_obs_img.obs_params, xc_i)
        xc_m = (x_arr - coupling_obs_mcal.mean) / coupling_obs_mcal.scale
        xi_m = _mlp(coupling_obs_mcal.obs_params, xc_m)

        xr_m = (x_arr - resp_mcal.mean) / resp_mcal.scale
        r_m = _mlp(resp_mcal.params, xr_m)[:, 0]
        return dr, r_m, xi_i - xi_m

    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        inp_c = {
            name: jnp.asarray(X[s:e, fidx[name]], dtype=jnp.float32)
            for name in input_names
        }
        if z_true is not None:
            zt_c = np.clip(np.nan_to_num(z_true[s:e], nan=0.6), 0.0, 3.0)
            inp_c["z_true"] = jnp.asarray(zt_c, dtype=jnp.float32)
        y_c = jnp.stack(
            [
                jnp.asarray(X[s:e, fidx["log_snr"]] * ln10, dtype=jnp.float32),
                jnp.asarray(X[s:e, fidx["log_size"]] * ln10, dtype=jnp.float32),
            ],
            axis=-1,
        )
        dr, rm, dx = _eval_chunk(inp_c, y_c)
        dr_out[s:e] = np.asarray(dr, dtype=np.float64)
        r_mc_out[s:e] = np.asarray(rm, dtype=np.float64)
        dxi_out[s:e] = np.asarray(dx, dtype=np.float64)

    return dr_out, r_mc_out, dxi_out


def _calibrate_sc_residual(
    pred_dr: np.ndarray,
    pred_rm: np.ndarray,
    dxi: np.ndarray,
    X_fold: np.ndarray,
    w_fold: np.ndarray,
    tile_idx_fold: np.ndarray,
    fidx: dict[str, int],
    stats: TileCellStats,
    train_tile_indices: np.ndarray,
    *,
    ridge: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calibrate ShearCoupling delta_xi coefficients + smooth (snr, size) selection residual."""
    snr = 10.0 ** X_fold[:, fidx["log_snr"]].astype(np.float64)
    sz = 10.0 ** X_fold[:, fidx["log_size"]].astype(np.float64)
    cell = _cell_index_2d(snr, sz, stats.snr_edges, stats.size_edges)
    nc = stats.ncell

    wb_c = stats.w_br[train_tile_indices].sum(0)
    eb_c = stats.e_br[train_tile_indices].sum(0)
    rg_c = stats.rg[train_tile_indices].sum(0)
    B_all = _smooth_poly_basis(
        X_fold[:, fidx["log_snr"]].astype(np.float64),
        X_fold[:, fidx["log_size"]].astype(np.float64),
    )
    dxi_c = np.clip(dxi, -2.0, 2.0)
    w_f = w_fold.astype(np.float64)

    rows_A = []
    rows_B = []
    rows_y_dr = []
    rows_y_rs = []
    rows_w = []

    for c in range(nc):
        mc = cell == c
        if not np.any(mc):
            continue
        wc_sum = float(w_f[mc].sum())
        if wc_sum <= 0.0:
            continue
        met_c = _mean_form_m_from_cell_sums(wb_c[:, :, c], eb_c[:, :, :, c], rg_c[:, :, c])
        if not (np.isfinite(met_c["m"]) and np.isfinite(met_c["R_total"])):
            continue
        b_mean = (w_f[mc] @ B_all[mc]) / wc_sum
        dx_mean = (w_f[mc] @ dxi_c[mc]) / wc_sum
        rows_A.append(np.concatenate([dx_mean, b_mean]))
        rows_B.append(b_mean)
        rows_y_dr.append(met_c["m"] * met_c["R_total"] - float(np.dot(w_f[mc], pred_dr[mc]) / wc_sum))
        rows_y_rs.append(met_c["R_total"] - float(np.dot(w_f[mc], pred_rm[mc]) / wc_sum))
        rows_w.append(wc_sum)

    tot_cell_w = sum(rows_w)
    tile_rows = []
    tile_w_raw = []
    for ti in train_tile_indices:
        mt = tile_idx_fold == ti
        if not np.any(mt):
            continue
        wt_sum = float(w_f[mt].sum())
        if wt_sum <= 0.0:
            continue
        met_t = _mean_form_m_from_cell_sums(stats.w_br[ti], stats.e_br[ti], stats.rg[ti])
        if not (np.isfinite(met_t["m"]) and np.isfinite(met_t["R_total"])):
            continue
        b_mean = (w_f[mt] @ B_all[mt]) / wt_sum
        dx_mean = (w_f[mt] @ dxi_c[mt]) / wt_sum
        tile_rows.append(
            (
                np.concatenate([dx_mean, b_mean]),
                b_mean,
                met_t["m"] * met_t["R_total"] - float(np.dot(w_f[mt], pred_dr[mt]) / wt_sum),
                met_t["R_total"] - float(np.dot(w_f[mt], pred_rm[mt]) / wt_sum),
            )
        )
        tile_w_raw.append(wt_sum)
    if tile_rows and sum(tile_w_raw) > 0:
        scale_t = 0.5 * tot_cell_w / sum(tile_w_raw)
        for (am, bm, ydr, yrs), wt in zip(tile_rows, tile_w_raw):
            rows_A.append(am)
            rows_B.append(bm)
            rows_y_dr.append(ydr)
            rows_y_rs.append(yrs)
            rows_w.append(wt * scale_t)

    A = np.asarray(rows_A, dtype=np.float64)
    B = np.asarray(rows_B, dtype=np.float64)
    y_dr = np.asarray(rows_y_dr, dtype=np.float64)
    y_rs = np.asarray(rows_y_rs, dtype=np.float64)
    W = np.asarray(rows_w, dtype=np.float64)
    W = W / max(np.mean(W), 1e-30)

    pa = A.shape[1]
    reg_a = np.diag([ridge, ridge, 0.0] + [ridge] * (pa - 3))
    sol_a = np.linalg.solve(A.T @ (A * W[:, None]) + reg_a, A.T @ (W * y_dr))
    xi_coef = sol_a[:2]
    beta_dr = sol_a[2:]

    pb = B.shape[1]
    reg_b = np.diag([0.0] + [ridge] * (pb - 1))
    beta_rs = np.linalg.solve(B.T @ (B * W[:, None]) + reg_b, B.T @ (W * y_rs))
    return xi_coef, beta_dr, beta_rs
