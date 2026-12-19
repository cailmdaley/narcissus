"""Observable feature extraction, matched sheared-arm pair builder, and noise-cancellation verification.

All deployable feature extractors read ONLY columns in ``schema.OBSERVABLES``
through ``cache.load_obs``. Simulation truth (``TRUTH_ID`` for cross-arm matching,
``Z_TRUE`` for reporting and the Item 3 diagnostic) is loaded strictly via
``cache.load_truth`` during training-label construction and never enters any
deployable feature vector.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..baselines import DESWeightTable
from ..cache import load_obs, load_tile_metadata, load_truth
from ..schema import ARMS, BRANCH_SUFFIX, CACHE_DIR, G_IN, H_MCAL, OBSERVABLES
from ..scorer import preselect_mask

# 16 non-shear observables + tile conditions directly comparable between dark-rc2, Balrog, and real UNIONS.
# Note: tile_star_mask_frac is excluded from PORTABLE_FEATURES because dark-rc2 STAR_MASK4 (~0.3%)
# and real-sky Balrog MASK_4_Stars (~9.0%) have disjoint mask definitions.
PORTABLE_FEATURES: tuple[str, ...] = (
    "log_snr",
    "log_size",
    "mag_auto",
    "log_magerr_auto",
    "log_flux_radius",
    "log_aper_ratio",
    "log_fwhm_image",
    "log_t_psf_orig",
    "psf_e_abs",
    "log_g_err",
    "log_t_err_rel",
    "n_epoch",
    "ngmix_epoch_frac",
    "tile_seeing",
    "tile_depth",
    "tile_epoch_mean",
)

# Additional 7 crowding/mask/neighbour features valid on dark-rc2 (NOT comparable on Balrog where
# arm tables hold matched injections only and MASK_4_Stars has real-sky bright-star coverage).
CROWDING_FEATURES: tuple[str, ...] = (
    "tile_star_mask_frac",
    "tile_det_density",
    "tile_star_density",
    "log_neigh_dist",
    "neigh_dmag",
    "neigh_cnt2",
    "neigh_cnt5",
)

FULL_FEATURES: tuple[str, ...] = PORTABLE_FEATURES + CROWDING_FEATURES

# Observable columns required from cache.load_obs to build FULL_FEATURES and release weights.
PAIR_OBS_COLS: tuple[str, ...] = (
    "XWIN_WORLD",
    "YWIN_WORLD",
    "FLAGS",
    "PRIMARY",
    "MASK_4_Stars",
    "N_EPOCH",
    "NGMIX_N_EPOCH",
    "MAG_AUTO",
    "MAGERR_AUTO",
    "FLUX_AUTO",
    "FLUX_APER",
    "FLUX_RADIUS",
    "FWHM_IMAGE",
    "NGMIX_MCAL_TYPES_FAIL",
    "NGMIX_G1_PSF_ORIG_NOSHEAR",
    "NGMIX_G2_PSF_ORIG_NOSHEAR",
    "NGMIX_T_PSF_ORIG_NOSHEAR",
    "NGMIX_T_PSF_RECONV_NOSHEAR",
    "NEIGH_DIST_ARCSEC",
    "NEIGH_DMAG",
    "NEIGH_COUNT_2ARCSEC",
    "NEIGH_COUNT_5ARCSEC",
    "TILE_SEEING_FWHM",
    "TILE_DEPTH_MAG",
    "TILE_DET_DENSITY",
    "NGMIX_G1_ERR_NOSHEAR",
    "NGMIX_G2_ERR_NOSHEAR",
    "NGMIX_T_ERR_NOSHEAR",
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

# Allowlist invariant checked at import time.
assert set(PAIR_OBS_COLS).issubset(set(OBSERVABLES))


def compute_arm_tile_conditions(obs: Mapping[str, np.ndarray], sel: np.ndarray) -> dict[str, float]:
    """Compute scalar tile-level observable conditions from one arm's observable table."""
    prim = np.asarray(obs["PRIMARY"], dtype=bool)
    ra = np.asarray(obs["XWIN_WORLD"], dtype=np.float64)
    dec = np.asarray(obs["YWIN_WORLD"], dtype=np.float64)
    ok_pos = prim & np.isfinite(ra) & np.isfinite(dec)
    if np.any(ok_pos):
        cos_dec = float(np.cos(np.deg2rad(np.median(dec[ok_pos]))))
        area_deg2 = max(
            (float(ra[ok_pos].max()) - float(ra[ok_pos].min()))
            * cos_dec
            * (float(dec[ok_pos].max()) - float(dec[ok_pos].min())),
            1e-4,
        )
    else:
        area_deg2 = 1.0

    star_mask_frac = (
        float(np.mean(np.asarray(obs["MASK_4_Stars"], dtype=bool)[prim]))
        if np.any(prim)
        else 0.0
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        size_ns = np.asarray(obs["NGMIX_T_NOSHEAR"], dtype=np.float64) / np.asarray(
            obs["NGMIX_T_PSF_RECONV_NOSHEAR"], dtype=np.float64
        )
    pt = (
        prim
        & (np.asarray(obs["NGMIX_FLAGS_NOSHEAR"]) == 0)
        & np.isfinite(size_ns)
        & (size_ns < 0.25)
        & (np.asarray(obs["MAG_AUTO"], dtype=np.float64) > 15.0)
        & (np.asarray(obs["MAG_AUTO"], dtype=np.float64) < 22.0)
    )
    star_density = float(pt.sum() / area_deg2)
    epoch_mean = (
        float(np.mean(np.asarray(obs["N_EPOCH"], dtype=np.float64)[sel]))
        if np.any(sel)
        else 3.0
    )
    return {
        "tile_seeing": float(obs["TILE_SEEING_FWHM"][0]),
        "tile_depth": float(obs["TILE_DEPTH_MAG"][0]),
        "tile_det_density": float(obs["TILE_DET_DENSITY"][0]),
        "tile_star_mask_frac": star_mask_frac,
        "tile_star_density": star_density,
        "tile_epoch_mean": epoch_mean,
    }


def extract_features_from_obs(
    obs: Mapping[str, np.ndarray],
    idx: np.ndarray,
    tile_cond: Mapping[str, float],
    *,
    feature_names: tuple[str, ...] = FULL_FEATURES,
) -> np.ndarray:
    """Extract float32 non-shear observable feature matrix ``(len(idx), len(feature_names))``."""
    n = len(idx)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = obs["NGMIX_FLUX_NOSHEAR"][idx].astype(np.float64) / obs[
            "NGMIX_FLUX_ERR_NOSHEAR"
        ][idx].astype(np.float64)
        t_gal = obs["NGMIX_T_NOSHEAR"][idx].astype(np.float64)
        t_psf_r = obs["NGMIX_T_PSF_RECONV_NOSHEAR"][idx].astype(np.float64)
        size = t_gal / t_psf_r
        aper_ratio = obs["FLUX_AUTO"][idx].astype(np.float64) / np.maximum(
            obs["FLUX_APER"][idx].astype(np.float64), 1e-9
        )
        g_err = np.sqrt(
            0.5
            * (
                obs["NGMIX_G1_ERR_NOSHEAR"][idx].astype(np.float64) ** 2
                + obs["NGMIX_G2_ERR_NOSHEAR"][idx].astype(np.float64) ** 2
            )
        )
        t_err_rel = obs["NGMIX_T_ERR_NOSHEAR"][idx].astype(np.float64) / np.maximum(
            t_gal, 1e-4
        )
        n_ep = obs["N_EPOCH"][idx].astype(np.float64)
        ng_ep_frac = obs["NGMIX_N_EPOCH"][idx].astype(np.float64) / np.maximum(n_ep, 1.0)

    ndist = obs["NEIGH_DIST_ARCSEC"][idx].astype(np.float64)
    ndist = np.where(np.isfinite(ndist), np.clip(ndist, 0.3, 30.0), 30.0)
    ndmag = obs["NEIGH_DMAG"][idx].astype(np.float64)
    ndmag = np.where(np.isfinite(ndmag), np.clip(ndmag, -5.0, 5.0), 5.0)

    cols: dict[str, np.ndarray] = {
        "log_snr": np.log10(np.clip(np.nan_to_num(snr, nan=10.0), 1.0, 1e4)),
        "log_size": np.log10(np.clip(np.nan_to_num(size, nan=0.4), 0.1, 100.0)),
        "mag_auto": np.clip(
            np.nan_to_num(obs["MAG_AUTO"][idx].astype(np.float64), nan=23.5), 15.0, 30.0
        ),
        "log_magerr_auto": np.log10(
            np.clip(
                np.nan_to_num(obs["MAGERR_AUTO"][idx].astype(np.float64), nan=0.1),
                1e-4,
                2.0,
            )
        ),
        "log_flux_radius": np.log10(
            np.clip(
                np.nan_to_num(obs["FLUX_RADIUS"][idx].astype(np.float64), nan=3.0),
                0.2,
                50.0,
            )
        ),
        "log_aper_ratio": np.log10(
            np.clip(np.nan_to_num(aper_ratio, nan=3.0), 0.2, 50.0)
        ),
        "log_fwhm_image": np.log10(
            np.clip(
                np.nan_to_num(obs["FWHM_IMAGE"][idx].astype(np.float64), nan=5.0),
                0.5,
                50.0,
            )
        ),
        "log_t_psf_orig": np.log10(
            np.clip(
                np.nan_to_num(
                    obs["NGMIX_T_PSF_ORIG_NOSHEAR"][idx].astype(np.float64), nan=0.2
                ),
                0.01,
                5.0,
            )
        ),
        "psf_e_abs": np.hypot(
            np.nan_to_num(obs["NGMIX_G1_PSF_ORIG_NOSHEAR"][idx].astype(np.float64)),
            np.nan_to_num(obs["NGMIX_G2_PSF_ORIG_NOSHEAR"][idx].astype(np.float64)),
        ),
        "log_g_err": np.log10(np.clip(np.nan_to_num(g_err, nan=0.1), 1e-4, 2.0)),
        "log_t_err_rel": np.log10(
            np.clip(np.nan_to_num(t_err_rel, nan=0.1), 1e-4, 10.0)
        ),
        "n_epoch": np.clip(np.nan_to_num(n_ep, nan=3.0), 1.0, 20.0),
        "ngmix_epoch_frac": np.clip(np.nan_to_num(ng_ep_frac, nan=1.0), 0.0, 1.5),
        "tile_seeing": np.full(n, tile_cond["tile_seeing"], dtype=np.float64),
        "tile_depth": np.full(n, tile_cond["tile_depth"], dtype=np.float64),
        "tile_star_mask_frac": np.full(
            n, tile_cond["tile_star_mask_frac"], dtype=np.float64
        ),
        "tile_epoch_mean": np.full(n, tile_cond["tile_epoch_mean"], dtype=np.float64),
        "tile_det_density": np.full(
            n, tile_cond["tile_det_density"] / 1e5, dtype=np.float64
        ),
        "tile_star_density": np.full(
            n, tile_cond["tile_star_density"] / 1e4, dtype=np.float64
        ),
        "log_neigh_dist": np.log10(ndist),
        "neigh_dmag": ndmag,
        "neigh_cnt2": np.clip(
            obs["NEIGH_COUNT_2ARCSEC"][idx].astype(np.float64), 0.0, 10.0
        ),
        "neigh_cnt5": np.clip(
            obs["NEIGH_COUNT_5ARCSEC"][idx].astype(np.float64), 0.0, 20.0
        ),
    }
    return np.column_stack([cols[name] for name in feature_names]).astype(np.float32)


def _release_sel_and_weight(
    obs: Mapping[str, np.ndarray], des_table: DESWeightTable, suf: str = "NOSHEAR"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pre = preselect_mask(obs)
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
    return sel, w, snr, size


@dataclass
class MatchedPairDataset:
    """Compact float32 matched sheared-arm dataset across tiles."""

    feature_names: tuple[str, ...]
    X: np.ndarray  # (N, D) float32 non-shear observables + tile conditions
    w_des: np.ndarray  # (N,) float32 release DES weight
    e_plus: np.ndarray  # (N, 2) float32 [g1(1p2z), g2(1z2p)], NaN if pair missing
    e_minus: np.ndarray  # (N, 2) float32 [g1(1m2z), g2(1z2m)], NaN if pair missing
    r_mcal: np.ndarray  # (N, 2) float32 [mean R11_mcal, mean R22_mcal]
    log_snr_plus: np.ndarray  # (N, 2) float32
    log_snr_minus: np.ndarray  # (N, 2) float32
    log_size_plus: np.ndarray  # (N, 2) float32
    log_size_minus: np.ndarray  # (N, 2) float32
    log_snr_mcal_p: np.ndarray  # (N, 2) float32 [log snr 1P, 2P]
    log_snr_mcal_m: np.ndarray  # (N, 2) float32 [log snr 1M, 2M]
    log_size_mcal_p: np.ndarray  # (N, 2) float32 [log size 1P, 2P]
    log_size_mcal_m: np.ndarray  # (N, 2) float32 [log size 1M, 2M]
    e_obs: np.ndarray  # (N, 2) float32 NOSHEAR (g1, g2) for fit_shapes
    e_psf: np.ndarray  # (N, 2) float32 PSF (g1, g2) for fit_shapes
    z_true: np.ndarray  # (N,) float32 (ONLY for reporting / +Z_TRUE diagnostic)
    tile_idx: np.ndarray  # (N,) int32
    block: np.ndarray  # (N,) int32
    tiles: tuple[str, ...]
    tile_conditions: dict[str, dict[str, float]]
    cancellation_stats: dict[str, float]


def _unique_sel_map(
    sel_mask: np.ndarray, truth_id: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return uniquely matched non-negative TRUTH_IDs and their row indices."""
    idx = np.flatnonzero(sel_mask)
    tid = truth_id[idx]
    ok = tid >= 0
    idx, tid = idx[ok], tid[ok]
    u, first, cnt = np.unique(tid, return_index=True, return_counts=True)
    keep = cnt == 1
    return u[keep], idx[first[keep]]


def build_matched_pair_dataset(
    tiles: list[str],
    des_table: DESWeightTable,
    *,
    dataset: str = "dark_rc2",
    subsample_stride: int = 1,
    cache_dir: Path = CACHE_DIR,
) -> MatchedPairDataset:
    """Build matched sheared-arm pairs (1p2z/1m2z and 1z2p/1z2m) across ``tiles``.

    Retains every uniquely matched selected galaxy present in at least one shear
    pair (with NaN for the missing component if only one pair matched), avoiding
    4-arm intersection selection bias. Also verifies and reports shape/pixel-noise
    cancellation between matched arms.
    """
    meta_map = {
        r["tile"]: r for r in load_tile_metadata(dataset, cache_dir=cache_dir)
    }

    chunks: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "X",
            "w_des",
            "e_plus",
            "e_minus",
            "r_mcal",
            "log_snr_plus",
            "log_snr_minus",
            "log_size_plus",
            "log_size_minus",
            "log_snr_mcal_p",
            "log_snr_mcal_m",
            "log_size_mcal_p",
            "log_size_mcal_m",
            "e_obs",
            "e_psf",
            "z_true",
            "tile_idx",
            "block",
        )
    }
    tile_conds: dict[str, dict[str, float]] = {}

    # Cancellation accumulators
    n_sel_arms = 0
    n_matched_pair1 = 0
    n_matched_pair2 = 0
    sum_e2 = 0.0
    sum_de2 = 0.0
    n_cancel = 0

    for t_i, tile in enumerate(tiles):
        blk = int(meta_map[tile]["block"])
        # Load all 4 arms for this single tile (~40 MB in RAM at once)
        obs_arms = {
            a: load_obs(dataset, tile, a, columns=PAIR_OBS_COLS, cache_dir=cache_dir)
            for a in ARMS
        }
        tr_arms = {
            a: load_truth(
                dataset, tile, a, columns=("TRUTH_ID", "Z_TRUE"), cache_dir=cache_dir
            )
            for a in ARMS
        }

        sel_arms = {}
        w_arms = {}
        snr_arms = {}
        sz_arms = {}
        tcond_list = []
        for a in ARMS:
            sel, w, snr, sz = _release_sel_and_weight(obs_arms[a], des_table, "NOSHEAR")
            sel_arms[a] = sel
            w_arms[a] = w
            snr_arms[a] = snr
            sz_arms[a] = sz
            tcond_list.append(compute_arm_tile_conditions(obs_arms[a], sel))
            n_sel_arms += int(sel.sum())

        tcond = {
            k: float(np.mean([tc[k] for tc in tcond_list])) for k in tcond_list[0]
        }
        tile_conds[tile] = tcond

        # Match unique selected TRUTH_ID >= 0 within pair 1 (1p2z, 1m2z) and pair 2 (1z2p, 1z2m)
        u_1p, i_1p = _unique_sel_map(sel_arms["1p2z"], tr_arms["1p2z"]["TRUTH_ID"])
        u_1m, i_1m = _unique_sel_map(sel_arms["1m2z"], tr_arms["1m2z"]["TRUTH_ID"])
        u_2p, i_2p = _unique_sel_map(sel_arms["1z2p"], tr_arms["1z2p"]["TRUTH_ID"])
        u_2m, i_2m = _unique_sel_map(sel_arms["1z2m"], tr_arms["1z2m"]["TRUTH_ID"])

        c1, a1, b1 = np.intersect1d(u_1p, u_1m, return_indices=True)
        c2, a2, b2 = np.intersect1d(u_2p, u_2m, return_indices=True)
        n_matched_pair1 += len(c1)
        n_matched_pair2 += len(c2)

        # Union of TRUTH_IDs matched in pair 1 or pair 2
        union_tids = np.union1d(c1, c2)
        if subsample_stride > 1:
            union_tids = union_tids[::subsample_stride]
        nu = len(union_tids)
        if nu == 0:
            continue

        # Map union_tids into pair 1 and pair 2 indices
        p1_pos = np.searchsorted(c1, union_tids)
        has1 = (p1_pos < len(c1)) & (c1[np.minimum(p1_pos, max(len(c1) - 1, 0))] == union_tids)
        p2_pos = np.searchsorted(c2, union_tids)
        has2 = (p2_pos < len(c2)) & (c2[np.minimum(p2_pos, max(len(c2) - 1, 0))] == union_tids)

        idx_1p_u = np.where(has1, i_1p[a1[np.minimum(p1_pos, max(len(c1) - 1, 0))]], -1)
        idx_1m_u = np.where(has1, i_1m[b1[np.minimum(p1_pos, max(len(c1) - 1, 0))]], -1)
        idx_2p_u = np.where(has2, i_2p[a2[np.minimum(p2_pos, max(len(c2) - 1, 0))]], -1)
        idx_2m_u = np.where(has2, i_2m[b2[np.minimum(p2_pos, max(len(c2) - 1, 0))]], -1)

        # Build observable features: average across available matched pairs so +-g_in cancels
        X_acc = np.zeros((nu, len(FULL_FEATURES)), dtype=np.float64)
        X_cnt = np.zeros(nu, dtype=np.float64)
        w_acc = np.zeros(nu, dtype=np.float64)
        e_obs_acc = np.zeros((nu, 2), dtype=np.float64)
        e_psf_acc = np.zeros((nu, 2), dtype=np.float64)
        z_arr = np.zeros(nu, dtype=np.float32)

        for arm_name, idx_u, mask_u in (
            ("1p2z", idx_1p_u, has1),
            ("1m2z", idx_1m_u, has1),
            ("1z2p", idx_2p_u, has2),
            ("1z2m", idx_2m_u, has2),
        ):
            if not np.any(mask_u):
                continue
            ii = idx_u[mask_u]
            oa = obs_arms[arm_name]
            X_acc[mask_u] += extract_features_from_obs(oa, ii, tcond, feature_names=FULL_FEATURES)
            w_acc[mask_u] += w_arms[arm_name][ii]
            e_obs_acc[mask_u, 0] += oa["NGMIX_G1_NOSHEAR"][ii]
            e_obs_acc[mask_u, 1] += oa["NGMIX_G2_NOSHEAR"][ii]
            e_psf_acc[mask_u, 0] += oa["NGMIX_G1_PSF_ORIG_NOSHEAR"][ii]
            e_psf_acc[mask_u, 1] += oa["NGMIX_G2_PSF_ORIG_NOSHEAR"][ii]
            X_cnt[mask_u] += 1.0
            z_arr[mask_u] = tr_arms[arm_name]["Z_TRUE"][ii].astype(np.float32)

        X_tile = (X_acc / X_cnt[:, None]).astype(np.float32)
        w_tile = (w_acc / X_cnt).astype(np.float32)
        e_obs_tile = (e_obs_acc / X_cnt[:, None]).astype(np.float32)
        e_psf_tile = (e_psf_acc / X_cnt[:, None]).astype(np.float32)

        # Pair arrays (shape (nu, 2), NaN where component pair absent)
        e_plus = np.full((nu, 2), np.nan, dtype=np.float32)
        e_minus = np.full((nu, 2), np.nan, dtype=np.float32)
        r_mcal = np.full((nu, 2), np.nan, dtype=np.float32)
        lsnr_p = np.full((nu, 2), np.nan, dtype=np.float32)
        lsnr_m = np.full((nu, 2), np.nan, dtype=np.float32)
        lsz_p = np.full((nu, 2), np.nan, dtype=np.float32)
        lsz_m = np.full((nu, 2), np.nan, dtype=np.float32)
        lsnr_mp = np.full((nu, 2), np.nan, dtype=np.float32)
        lsnr_mm = np.full((nu, 2), np.nan, dtype=np.float32)
        lsz_mp = np.full((nu, 2), np.nan, dtype=np.float32)
        lsz_mm = np.full((nu, 2), np.nan, dtype=np.float32)

        for comp, arm_p, arm_m, ip_u, im_u, mask_u, g_col, suf_p, suf_m in (
            (0, "1p2z", "1m2z", idx_1p_u, idx_1m_u, has1, "NGMIX_G1", "1P", "1M"),
            (1, "1z2p", "1z2m", idx_2p_u, idx_2m_u, has2, "NGMIX_G2", "2P", "2M"),
        ):
            if not np.any(mask_u):
                continue
            ip = ip_u[mask_u]
            im = im_u[mask_u]
            op, om = obs_arms[arm_p], obs_arms[arm_m]
            gp = op[f"{g_col}_NOSHEAR"][ip].astype(np.float64)
            gm = om[f"{g_col}_NOSHEAR"][im].astype(np.float64)
            e_plus[mask_u, comp] = gp.astype(np.float32)
            e_minus[mask_u, comp] = gm.astype(np.float32)
            rp_mc = (
                op[f"{g_col}_{suf_p}"][ip].astype(np.float64)
                - op[f"{g_col}_{suf_m}"][ip].astype(np.float64)
            ) / (2.0 * H_MCAL)
            rm_mc = (
                om[f"{g_col}_{suf_p}"][im].astype(np.float64)
                - om[f"{g_col}_{suf_m}"][im].astype(np.float64)
            ) / (2.0 * H_MCAL)
            r_mcal[mask_u, comp] = (0.5 * (rp_mc + rm_mc)).astype(np.float32)
            lsnr_p[mask_u, comp] = np.log(np.clip(snr_arms[arm_p][ip], 1.0, 1e4)).astype(np.float32)
            lsnr_m[mask_u, comp] = np.log(np.clip(snr_arms[arm_m][im], 1.0, 1e4)).astype(np.float32)
            lsz_p[mask_u, comp] = np.log(np.clip(sz_arms[arm_p][ip], 0.1, 100.0)).astype(np.float32)
            lsz_m[mask_u, comp] = np.log(np.clip(sz_arms[arm_m][im], 0.1, 100.0)).astype(np.float32)

            # Metacal internal log_snr and log_size on cP/cM branches (averaged over + and - arms)
            with np.errstate(divide="ignore", invalid="ignore"):
                s_pp = op[f"NGMIX_FLUX_{suf_p}"][ip].astype(np.float64) / op[f"NGMIX_FLUX_ERR_{suf_p}"][ip].astype(np.float64)
                s_pm = op[f"NGMIX_FLUX_{suf_m}"][ip].astype(np.float64) / op[f"NGMIX_FLUX_ERR_{suf_m}"][ip].astype(np.float64)
                s_mp = om[f"NGMIX_FLUX_{suf_p}"][im].astype(np.float64) / om[f"NGMIX_FLUX_ERR_{suf_p}"][im].astype(np.float64)
                s_mm = om[f"NGMIX_FLUX_{suf_m}"][im].astype(np.float64) / om[f"NGMIX_FLUX_ERR_{suf_m}"][im].astype(np.float64)
                z_pp = op[f"NGMIX_T_{suf_p}"][ip].astype(np.float64) / op["NGMIX_T_PSF_RECONV_NOSHEAR"][ip].astype(np.float64)
                z_pm = op[f"NGMIX_T_{suf_m}"][ip].astype(np.float64) / op["NGMIX_T_PSF_RECONV_NOSHEAR"][ip].astype(np.float64)
                z_mp = om[f"NGMIX_T_{suf_p}"][im].astype(np.float64) / om["NGMIX_T_PSF_RECONV_NOSHEAR"][im].astype(np.float64)
                z_mm = om[f"NGMIX_T_{suf_m}"][im].astype(np.float64) / om["NGMIX_T_PSF_RECONV_NOSHEAR"][im].astype(np.float64)
            lsnr_mp[mask_u, comp] = (0.5 * (np.log(np.clip(s_pp, 1.0, 1e4)) + np.log(np.clip(s_mp, 1.0, 1e4)))).astype(np.float32)
            lsnr_mm[mask_u, comp] = (0.5 * (np.log(np.clip(s_pm, 1.0, 1e4)) + np.log(np.clip(s_mm, 1.0, 1e4)))).astype(np.float32)
            lsz_mp[mask_u, comp] = (0.5 * (np.log(np.clip(z_pp, 0.1, 100.0)) + np.log(np.clip(z_mp, 0.1, 100.0)))).astype(np.float32)
            lsz_mm[mask_u, comp] = (0.5 * (np.log(np.clip(z_pm, 0.1, 100.0)) + np.log(np.clip(z_mm, 0.1, 100.0)))).astype(np.float32)

            okc = np.isfinite(gp) & np.isfinite(gm)
            if np.any(okc):
                # Subtract mean signal 2*G_IN*R from (gp - gm) when measuring noise cancellation
                de = gp[okc] - gm[okc]
                sum_e2 += float(np.sum(0.5 * (gp[okc] ** 2 + gm[okc] ** 2)))
                sum_de2 += float(np.sum((de - np.mean(de)) ** 2))
                n_cancel += int(okc.sum())

        chunks["X"].append(X_tile)
        chunks["w_des"].append(w_tile)
        chunks["e_plus"].append(e_plus)
        chunks["e_minus"].append(e_minus)
        chunks["r_mcal"].append(r_mcal)
        chunks["log_snr_plus"].append(lsnr_p)
        chunks["log_snr_minus"].append(lsnr_m)
        chunks["log_size_plus"].append(lsz_p)
        chunks["log_size_minus"].append(lsz_m)
        chunks["log_snr_mcal_p"].append(lsnr_mp)
        chunks["log_snr_mcal_m"].append(lsnr_mm)
        chunks["log_size_mcal_p"].append(lsz_mp)
        chunks["log_size_mcal_m"].append(lsz_mm)
        chunks["e_obs"].append(e_obs_tile)
        chunks["e_psf"].append(e_psf_tile)
        chunks["z_true"].append(z_arr)
        chunks["tile_idx"].append(np.full(nu, t_i, dtype=np.int32))
        chunks["block"].append(np.full(nu, blk, dtype=np.int32))

    std_e = float(np.sqrt(sum_e2 / max(n_cancel, 1)))
    std_de = float(np.sqrt(sum_de2 / max(n_cancel, 1)))
    uncancelled_std_de = float(np.sqrt(2.0) * std_e)
    mean_per_arm = n_sel_arms / 4.0
    cancel_stats: dict[str, float] = {
        "n_tiles": float(len(tiles)),
        "mean_selected_per_arm": float(mean_per_arm),
        "match_rate_pair1": float(n_matched_pair1 / max(mean_per_arm, 1.0)),
        "match_rate_pair2": float(n_matched_pair2 / max(mean_per_arm, 1.0)),
        "std_e_single_arm": std_e,
        "std_de_paired": std_de,
        "std_de_uncancelled": uncancelled_std_de,
        "std_reduction_factor": float(uncancelled_std_de / max(std_de, 1e-12)),
        "var_reduction_factor": float((uncancelled_std_de / max(std_de, 1e-12)) ** 2),
        "std_r_pair_per_obj": float(std_de / (2.0 * G_IN)),
    }

    return MatchedPairDataset(
        feature_names=FULL_FEATURES,
        X=np.concatenate(chunks["X"], axis=0),
        w_des=np.concatenate(chunks["w_des"], axis=0),
        e_plus=np.concatenate(chunks["e_plus"], axis=0),
        e_minus=np.concatenate(chunks["e_minus"], axis=0),
        r_mcal=np.concatenate(chunks["r_mcal"], axis=0),
        log_snr_plus=np.concatenate(chunks["log_snr_plus"], axis=0),
        log_snr_minus=np.concatenate(chunks["log_snr_minus"], axis=0),
        log_size_plus=np.concatenate(chunks["log_size_plus"], axis=0),
        log_size_minus=np.concatenate(chunks["log_size_minus"], axis=0),
        log_snr_mcal_p=np.concatenate(chunks["log_snr_mcal_p"], axis=0),
        log_snr_mcal_m=np.concatenate(chunks["log_snr_mcal_m"], axis=0),
        log_size_mcal_p=np.concatenate(chunks["log_size_mcal_p"], axis=0),
        log_size_mcal_m=np.concatenate(chunks["log_size_mcal_m"], axis=0),
        e_obs=np.concatenate(chunks["e_obs"], axis=0),
        e_psf=np.concatenate(chunks["e_psf"], axis=0),
        z_true=np.concatenate(chunks["z_true"], axis=0),
        tile_idx=np.concatenate(chunks["tile_idx"], axis=0),
        block=np.concatenate(chunks["block"], axis=0),
        tiles=tuple(tiles),
        tile_conditions=tile_conds,
        cancellation_stats=cancel_stats,
    )


def load_eval_observables(
    tiles: list[str],
    des_table: DESWeightTable,
    *,
    dataset: str = "dark_rc2",
    cache_dir: Path = CACHE_DIR,
) -> dict[str, Any]:
    """Load strictly observable features & release weights on ``1p2z`` (plus z_true for binning only).

    Used to evaluate a fitted model's prediction on held-out blocks, condition splits,
    subsamples, or Balrog without touching simulation truth as an input.
    """
    sub_datasets = (
        ("b0_balrog", "b3_balrog") if dataset == "balrog_combined40" else (dataset,)
    )
    allowed = set(tiles) if tiles is not None else None
    X_list, w_list, z_list, tidx_list, blk_list, r_mcal_list = [], [], [], [], [], []
    tile_names: list[str] = []
    tile_conds: dict[str, dict[str, float]] = {}

    for ds in sub_datasets:
        for meta in sorted(load_tile_metadata(ds, cache_dir=cache_dir), key=lambda r: r["tile"]):
            tile = meta["tile"]
            if allowed is not None and tile not in allowed:
                continue
            obs = load_obs(ds, tile, "1p2z", columns=PAIR_OBS_COLS, cache_dir=cache_dir)
            sel, w, _snr, _sz = _release_sel_and_weight(obs, des_table, "NOSHEAR")
            idx = np.flatnonzero(sel)
            if len(idx) == 0:
                continue
            tcond = compute_arm_tile_conditions(obs, sel)
            tkey = f"{ds}:{tile}" if len(sub_datasets) > 1 else tile
            t_i = len(tile_names)
            tile_names.append(tkey)
            tile_conds[tkey] = tcond

            X_list.append(extract_features_from_obs(obs, idx, tcond, feature_names=FULL_FEATURES))
            w_list.append(w[idx].astype(np.float32))
            r11 = (obs["NGMIX_G1_1P"][idx].astype(np.float64) - obs["NGMIX_G1_1M"][idx].astype(np.float64)) / (2.0 * H_MCAL)
            r22 = (obs["NGMIX_G2_2P"][idx].astype(np.float64) - obs["NGMIX_G2_2M"][idx].astype(np.float64)) / (2.0 * H_MCAL)
            r_mcal_list.append((0.5 * (r11 + r22)).astype(np.float32))

            tr = load_truth(ds, tile, "1p2z", columns=("Z_TRUE",), cache_dir=cache_dir)
            z_list.append(tr["Z_TRUE"][idx].astype(np.float32))
            tidx_list.append(np.full(len(idx), t_i, dtype=np.int32))
            blk_list.append(np.full(len(idx), int(meta["block"]), dtype=np.int32))

    return {
        "feature_names": FULL_FEATURES,
        "X": np.concatenate(X_list, axis=0),
        "w_des": np.concatenate(w_list, axis=0),
        "r_mcal": np.concatenate(r_mcal_list, axis=0),
        "z_true": np.concatenate(z_list, axis=0),
        "tile_idx": np.concatenate(tidx_list, axis=0),
        "block": np.concatenate(blk_list, axis=0),
        "tiles": tuple(tile_names),
        "tile_conditions": tile_conds,
    }
