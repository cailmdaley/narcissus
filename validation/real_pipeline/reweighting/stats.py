"""Accumulate exact 400-tile dark-rc2 per-tile x 2D-(S/N, size)-cell sufficient statistics.

All statistics use the referee's cached dark-rc2 catalogues, exact preselection,
per-branch metacal selection, and 400-tile DES weight table (matching SCORE.json
and score_dark_rc2_escore.py to 0.001 x 10^-3).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..baselines import DESWeightTable, fit_des_table
from ..cache import load_obs, load_tile_metadata, load_truth
from ..schema import ARMS, BRANCH_SUFFIX, BRANCHES, CACHE_DIR, G_IN, H_MCAL
from ..scorer import assign_z_bins, preselect_mask
from ..split import tiles_for_split

REAL_OCC_DIR = Path("/mnt/cail/unions-emu/real_occupancy")
GAIN_NPZ_PATH = REAL_OCC_DIR / "gain.npz"
DARK_GRIDS_DIR = REAL_OCC_DIR / "dark_rc2_grids"
GRID_EDGES_JSON = REAL_OCC_DIR / "grid_edges.json"

# Track M's exact 200-train-tile 6x5 edges from train_stats_pairs_v2.pkl.
TRACK_M_TRAIN_SNR_EDGES = np.array(
    [
        12.591227213541666,
        16.118473052978516,
        21.707157135009766,
        32.40193684895833,
        62.29431406656901,
    ],
    dtype=np.float64,
)
TRACK_M_TRAIN_SIZE_EDGES = np.array(
    [
        0.6376026391983032,
        0.9421609520912171,
        1.4035798311233523,
        2.308377027511597,
    ],
    dtype=np.float64,
)

# Universal fine log-spaced grid (102 S/N bins x 82 size bins) with underflow/overflow
# sentinels so zero galaxies are dropped.
FINE_SNR_EDGES = np.concatenate(
    ([0.0], np.geomspace(10.0, 500.0, 101), [1000.0, np.inf])
)
FINE_SIZE_EDGES = np.concatenate(
    ([0.0], np.geomspace(0.4, 9.0, 81), [15.0, np.inf])
)
FWHM_SPLIT_EDGES = np.array([0.0, 0.65, 0.75, 0.85, np.inf], dtype=np.float64)
FWHM_SPLIT_LABELS = ("lt_0.65", "0.65_0.75", "0.75_0.85", "ge_0.85")

_PASS1_COLS: tuple[str, ...] = (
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
)

_PASS2_COLS: tuple[str, ...] = (
    "FLAGS",
    "PRIMARY",
    "MASK_4_Stars",
    "N_EPOCH",
    "MAG_AUTO",
    "NGMIX_MCAL_TYPES_FAIL",
    "NGMIX_N_EPOCH",
    "NGMIX_G1_PSF_ORIG_NOSHEAR",
    "NGMIX_G2_PSF_ORIG_NOSHEAR",
    "NGMIX_T_PSF_RECONV_NOSHEAR",
    *(
        f"{prefix}_{suf}"
        for suf in BRANCH_SUFFIX.values()
        for prefix in (
            "NGMIX_G1",
            "NGMIX_G2",
            "NGMIX_FLAGS",
            "NGMIX_T",
            "NGMIX_FLUX",
            "NGMIX_FLUX_ERR",
        )
    ),
)


def cell_index_2d(
    snr: np.ndarray, size: np.ndarray, snr_edges: np.ndarray, size_edges: np.ndarray
) -> np.ndarray:
    """2D cell index matching score_dark_rc2_escore.py and models.py."""
    return np.searchsorted(snr_edges, snr) * (len(size_edges) + 1) + np.searchsorted(
        size_edges, size
    )


def mean_form_m(
    w_br: np.ndarray,  # (4, 5) or (4, 5, nc)
    e_br: np.ndarray,  # (4, 5, 2) or (4, 5, 2, nc)
    rg: np.ndarray,  # (4, 2) or (4, 2, nc)
    omega: np.ndarray | None = None,
) -> dict[str, float]:
    """Exact mean-form metacalibration shear bias from 4-arm 5-branch sums."""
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
        return {
            "m": float("nan"),
            "m1": float("nan"),
            "m2": float("nan"),
            "c1": float("nan"),
            "c2": float("nan"),
            "R_total": float("nan"),
            "R_shear": float("nan"),
            "R_sel": float("nan"),
        }

    g_hat = np.empty((4, 2), dtype=np.float64)
    r_sh = np.empty(4, dtype=np.float64)
    r_sel = np.empty(4, dtype=np.float64)
    r_tot = np.empty(4, dtype=np.float64)
    for a in range(4):
        m_br = E[a] / W[a, :, None]
        rsh_a = RG[a] / W[a, 0]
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
    c1 = 0.5 * (g_hat[0, 0] + g_hat[1, 0])
    c2 = 0.5 * (g_hat[2, 1] + g_hat[3, 1])
    return {
        "m": float(0.5 * (m1 + m2)),
        "m1": float(m1),
        "m2": float(m2),
        "c1": float(c1),
        "c2": float(c2),
        "R_total": float(np.mean(r_tot)),
        "R_shear": float(np.mean(r_sh)),
        "R_sel": float(np.mean(r_sel)),
    }


def compute_dark_rc2_quantile_edges(
    tiles: list[str],
    *,
    cache_dir: Path = CACHE_DIR,
    gain_npz_path: Path = GAIN_NPZ_PATH,
) -> dict[str, Any]:
    """Compute exact 400-tile dark-rc2 quantile edges (shared and per-z-bin) plus gain.npz edges."""
    snr_all: list[np.ndarray] = []
    sz_all: list[np.ndarray] = []
    snr_z: list[list[np.ndarray]] = [[] for _ in range(4)]
    sz_z: list[list[np.ndarray]] = [[] for _ in range(4)]

    for tile in tiles:
        obs = load_obs("dark_rc2", tile, "1p2z", columns=_PASS1_COLS, cache_dir=cache_dir)
        tr = load_truth("dark_rc2", tile, "1p2z", columns=("Z_TRUE",), cache_dir=cache_dir)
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
        snr_s = snr[sel].astype(np.float32)
        sz_s = sz[sel].astype(np.float32)
        zb = assign_z_bins(tr["Z_TRUE"])[sel]
        snr_all.append(snr_s)
        sz_all.append(sz_s)
        for zi in range(4):
            mz = zb == (zi + 1)
            snr_z[zi].append(snr_s[mz])
            sz_z[zi].append(sz_s[mz])

    sn_cat = np.concatenate(snr_all)
    sz_cat = np.concatenate(sz_all)

    def _q_edges(x: np.ndarray, n: int) -> list[float]:
        return np.quantile(x, np.linspace(0.0, 1.0, n + 1)[1:-1]).astype(float).tolist()

    shared: dict[str, dict[str, list[float]]] = {
        "g6x5": {"snr": _q_edges(sn_cat, 6), "size": _q_edges(sz_cat, 5)},
        "g10x10": {"snr": _q_edges(sn_cat, 10), "size": _q_edges(sz_cat, 10)},
        "g20x20": {"snr": _q_edges(sn_cat, 20), "size": _q_edges(sz_cat, 20)},
        "g6x5_train": {
            "snr": TRACK_M_TRAIN_SNR_EDGES.tolist(),
            "size": TRACK_M_TRAIN_SIZE_EDGES.tolist(),
        },
    }

    per_bin: dict[str, dict[str, dict[str, list[float]]]] = {
        "g6x5_zbin": {},
        "g10x10_zbin": {},
        "g20x20_zbin": {},
        "gain_8x6": {},
    }
    for zi in range(4):
        bkey = f"bin{zi + 1}"
        sn_b = np.concatenate(snr_z[zi])
        sz_b = np.concatenate(sz_z[zi])
        per_bin["g6x5_zbin"][bkey] = {"snr": _q_edges(sn_b, 6), "size": _q_edges(sz_b, 5)}
        per_bin["g10x10_zbin"][bkey] = {
            "snr": _q_edges(sn_b, 10),
            "size": _q_edges(sz_b, 10),
        }
        per_bin["g20x20_zbin"][bkey] = {
            "snr": _q_edges(sn_b, 20),
            "size": _q_edges(sz_b, 20),
        }

    if gain_npz_path.exists():
        g_data = np.load(gain_npz_path)
        for zi in range(4):
            bkey = f"bin{zi + 1}"
            per_bin["gain_8x6"][bkey] = {
                "snr": g_data[f"{bkey}_snr_edges"].astype(float).tolist(),
                "size": g_data[f"{bkey}_size_edges"].astype(float).tolist(),
            }

    return {
        "n_tiles": len(tiles),
        "n_gal_1p2z": len(sn_cat),
        "fine_snr_edges": FINE_SNR_EDGES.tolist(),
        "fine_size_edges": FINE_SIZE_EDGES.tolist(),
        "fwhm_split_edges": FWHM_SPLIT_EDGES.tolist(),
        "fwhm_split_labels": list(FWHM_SPLIT_LABELS),
        "shared": shared,
        "per_bin": per_bin,
    }


def build_all_dark_rc2_grids(
    *,
    cache_dir: Path = CACHE_DIR,
    out_dir: Path = DARK_GRIDS_DIR,
    edges_json: Path = GRID_EDGES_JSON,
    force: bool = False,
) -> dict[str, Any]:
    """Single-pass 400-tile dark-rc2 accumulation for all shared and per-bin grids."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    edges_json.parent.mkdir(parents=True, exist_ok=True)

    all_tiles = tiles_for_split("all")
    train_set = set(tiles_for_split("train"))
    meta_map = {r["tile"]: r for r in load_tile_metadata("dark_rc2", cache_dir=cache_dir)}

    if edges_json.exists() and not force:
        edges_cfg = json.loads(edges_json.read_text())
    else:
        print("[stats] Pass 1: computing 400-tile quantile edges...", flush=True)
        edges_cfg = compute_dark_rc2_quantile_edges(all_tiles, cache_dir=cache_dir)
        edges_json.write_text(json.dumps(edges_cfg, indent=2) + "\n")
        print(
            f"[stats] Pass 1 done in {time.perf_counter() - t0:.1f}s -> {edges_json}",
            flush=True,
        )

    meta_npz_path = out_dir / "meta_and_native.npz"
    if meta_npz_path.exists() and not force:
        print(f"[stats] Reusing existing dark-rc2 grids in {out_dir}", flush=True)
        return edges_cfg

    print("[stats] Fitting 400-tile DESWeightTable (matching SCORE.json)...", flush=True)
    t_des = time.perf_counter()
    des_table: DESWeightTable = fit_des_table("dark_rc2", all_tiles, cache_dir=cache_dir)
    print(f"[stats] DESWeightTable fitted in {time.perf_counter() - t_des:.1f}s", flush=True)

    nt = len(all_tiles)
    blocks = np.array([int(meta_map[t]["block"]) for t in all_tiles], dtype=np.int32)
    fwhms = np.array([float(meta_map[t]["seeing_fwhm"]) for t in all_tiles], dtype=np.float64)
    depths = np.array([float(meta_map[t]["depth_mag"]) for t in all_tiles], dtype=np.float64)
    det_dens = np.array([float(meta_map[t]["det_density"]) for t in all_tiles], dtype=np.float64)
    is_train = np.array([t in train_set for t in all_tiles], dtype=bool)
    fwhm_bin_of_tile = np.clip(
        np.searchsorted(FWHM_SPLIT_EDGES, fwhms, side="right") - 1,
        0,
        len(FWHM_SPLIT_LABELS) - 1,
    )

    # Native totals (size > 0.4 release and size > 0.707 v2.0.1 cut check)
    nat_w = np.zeros((nt, 5, 4, 5), dtype=np.float64)  # (nt, sample[0=all,1..4=z], arm, br)
    nat_e = np.zeros((nt, 5, 4, 5, 2), dtype=np.float64)
    nat_rg = np.zeros((nt, 5, 4, 2), dtype=np.float64)
    nat_n = np.zeros((nt, 5, 4), dtype=np.float64)

    v201_w = np.zeros((nt, 5, 4, 5), dtype=np.float64)
    v201_e = np.zeros((nt, 5, 4, 5, 2), dtype=np.float64)
    v201_rg = np.zeros((nt, 5, 4, 2), dtype=np.float64)
    v201_n = np.zeros((nt, 5, 4), dtype=np.float64)

    # Fine 102x82 occupancy (all 400 tiles summed, average over 4 arms):
    # shape (5 samples [all, bin1..4], 5 fwhm [all + 4 splits], n_snr_fine, n_size_fine)
    n_fs = len(FINE_SNR_EDGES) - 1
    n_fz = len(FINE_SIZE_EDGES) - 1
    fine_cnt = np.zeros((5, 5, n_fs, n_fz), dtype=np.float64)
    fine_sw = np.zeros((5, 5, n_fs, n_fz), dtype=np.float64)

    # Shared-edge grids: store both all-z and per-z-bin per-tile sums
    shared_specs: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    shared_acc: dict[str, dict[str, np.ndarray]] = {}
    for gname, gdef in edges_cfg["shared"].items():
        es = np.asarray(gdef["snr"], dtype=np.float64)
        ez = np.asarray(gdef["size"], dtype=np.float64)
        nc = (len(es) + 1) * (len(ez) + 1)
        shared_specs[gname] = (es, ez, nc)
        shared_acc[gname] = {
            "w_br": np.zeros((nt, 4, 5, nc), dtype=np.float64),
            "e_br": np.zeros((nt, 4, 5, 2, nc), dtype=np.float64),
            "rg": np.zeros((nt, 4, 2, nc), dtype=np.float64),
            "n_ns": np.zeros((nt, 4, nc), dtype=np.float64),
            "w_br_z": np.zeros((nt, 4, 4, 5, nc), dtype=np.float64),
            "e_br_z": np.zeros((nt, 4, 4, 5, 2, nc), dtype=np.float64),
            "rg_z": np.zeros((nt, 4, 4, 2, nc), dtype=np.float64),
            "n_ns_z": np.zeros((nt, 4, 4, nc), dtype=np.float64),
        }

    # Per-bin-edge grids: store per-z-bin per-tile sums (different edges per z-bin)
    perbin_specs: dict[str, list[tuple[np.ndarray, np.ndarray, int]]] = {}
    perbin_acc: dict[str, dict[str, np.ndarray]] = {}
    for gname, bdict in edges_cfg["per_bin"].items():
        specs_b = []
        for zi in range(4):
            bkey = f"bin{zi + 1}"
            es = np.asarray(bdict[bkey]["snr"], dtype=np.float64)
            ez = np.asarray(bdict[bkey]["size"], dtype=np.float64)
            nc = (len(es) + 1) * (len(ez) + 1)
            specs_b.append((es, ez, nc))
        nc_max = specs_b[0][2]
        assert all(s[2] == nc_max for s in specs_b)
        perbin_specs[gname] = specs_b
        perbin_acc[gname] = {
            "w_br_z": np.zeros((nt, 4, 4, 5, nc_max), dtype=np.float64),
            "e_br_z": np.zeros((nt, 4, 4, 5, 2, nc_max), dtype=np.float64),
            "rg_z": np.zeros((nt, 4, 4, 2, nc_max), dtype=np.float64),
            "n_ns_z": np.zeros((nt, 4, 4, nc_max), dtype=np.float64),
        }

    print(f"[stats] Pass 2: accumulating {nt} tiles across 4 arms x 5 branches...", flush=True)
    t_p2 = time.perf_counter()
    for ti, tile in enumerate(all_tiles):
        if ti > 0 and ti % 50 == 0:
            print(
                f"  [stats] {ti}/{nt} tiles ({time.perf_counter() - t_p2:.1f}s)",
                flush=True,
            )
        f_idx = int(fwhm_bin_of_tile[ti])
        for ai, arm in enumerate(ARMS):
            obs = load_obs("dark_rc2", tile, arm, columns=_PASS2_COLS, cache_dir=cache_dir)
            tr = load_truth("dark_rc2", tile, arm, columns=("Z_TRUE",), cache_dir=cache_dir)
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
            t_psf = obs["NGMIX_T_PSF_RECONV_NOSHEAR"].astype(np.float64)

            for bi, b in enumerate(BRANCHES):
                suf = BRANCH_SUFFIX[b]
                with np.errstate(divide="ignore", invalid="ignore"):
                    snr = obs[f"NGMIX_FLUX_{suf}"].astype(np.float64) / obs[
                        f"NGMIX_FLUX_ERR_{suf}"
                    ].astype(np.float64)
                    sz = obs[f"NGMIX_T_{suf}"].astype(np.float64) / t_psf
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

                sn_s = snr[sel]
                sz_s = sz[sel]
                wb = des_table.evaluate(sn_s, sz_s)
                g1s = g0_1[sel]
                g2s = g0_2[sel]
                zbs = z_bin[sel]
                if bi == 0:
                    r11s = r11[sel]
                    r22s = r22[sel]

                # Native totals (size > 0.4)
                nat_w[ti, 0, ai, bi] = wb.sum()
                nat_e[ti, 0, ai, bi, 0] = (wb * g1s).sum()
                nat_e[ti, 0, ai, bi, 1] = (wb * g2s).sum()
                if bi == 0:
                    nat_n[ti, 0, ai] = float(len(wb))
                    nat_rg[ti, 0, ai, 0] = (wb * r11s).sum()
                    nat_rg[ti, 0, ai, 1] = (wb * r22s).sum()

                # v2.0.1 size > 0.707 check (using same DES table)
                m707 = sz_s > 0.707
                if np.any(m707):
                    w7 = wb[m707]
                    v201_w[ti, 0, ai, bi] = w7.sum()
                    v201_e[ti, 0, ai, bi, 0] = (w7 * g1s[m707]).sum()
                    v201_e[ti, 0, ai, bi, 1] = (w7 * g2s[m707]).sum()
                    if bi == 0:
                        v201_n[ti, 0, ai] = float(len(w7))
                        v201_rg[ti, 0, ai, 0] = (w7 * r11s[m707]).sum()
                        v201_rg[ti, 0, ai, 1] = (w7 * r22s[m707]).sum()

                # Fine occupancy on NOSHEAR
                if bi == 0:
                    isn = np.clip(
                        np.searchsorted(FINE_SNR_EDGES, sn_s, side="right") - 1,
                        0,
                        n_fs - 1,
                    )
                    isz = np.clip(
                        np.searchsorted(FINE_SIZE_EDGES, sz_s, side="right") - 1,
                        0,
                        n_fz - 1,
                    )
                    flat_f = isn * n_fz + isz
                    c_all = np.bincount(flat_f, minlength=n_fs * n_fz).reshape(n_fs, n_fz)
                    w_all = np.bincount(flat_f, weights=wb, minlength=n_fs * n_fz).reshape(
                        n_fs, n_fz
                    )
                    fine_cnt[0, 0] += c_all * 0.25
                    fine_sw[0, 0] += w_all * 0.25
                    fine_cnt[0, f_idx + 1] += c_all * 0.25
                    fine_sw[0, f_idx + 1] += w_all * 0.25

                # Precompute per-z masks once for this branch
                z_masks = [zbs == (zi + 1) for zi in range(4)]
                for zi, mz in enumerate(z_masks):
                    if not np.any(mz):
                        continue
                    wz = wb[mz]
                    nat_w[ti, zi + 1, ai, bi] = wz.sum()
                    nat_e[ti, zi + 1, ai, bi, 0] = (wz * g1s[mz]).sum()
                    nat_e[ti, zi + 1, ai, bi, 1] = (wz * g2s[mz]).sum()
                    if bi == 0:
                        nat_n[ti, zi + 1, ai] = float(len(wz))
                        nat_rg[ti, zi + 1, ai, 0] = (wz * r11s[mz]).sum()
                        nat_rg[ti, zi + 1, ai, 1] = (wz * r22s[mz]).sum()
                        flat_z = flat_f[mz]
                        cz = np.bincount(flat_z, minlength=n_fs * n_fz).reshape(n_fs, n_fz)
                        wzf = np.bincount(flat_z, weights=wz, minlength=n_fs * n_fz).reshape(
                            n_fs, n_fz
                        )
                        fine_cnt[zi + 1, 0] += cz * 0.25
                        fine_sw[zi + 1, 0] += wzf * 0.25
                        fine_cnt[zi + 1, f_idx + 1] += cz * 0.25
                        fine_sw[zi + 1, f_idx + 1] += wzf * 0.25

                    m7z = mz & m707
                    if np.any(m7z):
                        w7z = wb[m7z]
                        v201_w[ti, zi + 1, ai, bi] = w7z.sum()
                        v201_e[ti, zi + 1, ai, bi, 0] = (w7z * g1s[m7z]).sum()
                        v201_e[ti, zi + 1, ai, bi, 1] = (w7z * g2s[m7z]).sum()
                        if bi == 0:
                            v201_n[ti, zi + 1, ai] = float(len(w7z))
                            v201_rg[ti, zi + 1, ai, 0] = (w7z * r11s[m7z]).sum()
                            v201_rg[ti, zi + 1, ai, 1] = (w7z * r22s[m7z]).sum()

                # Shared grids
                wg1 = wb * g1s
                wg2 = wb * g2s
                if bi == 0:
                    wr11 = wb * r11s
                    wr22 = wb * r22s
                for gname, (es, ez, nc) in shared_specs.items():
                    cb = cell_index_2d(sn_s, sz_s, es, ez)
                    acc = shared_acc[gname]
                    acc["w_br"][ti, ai, bi] = np.bincount(cb, weights=wb, minlength=nc)
                    acc["e_br"][ti, ai, bi, 0] = np.bincount(cb, weights=wg1, minlength=nc)
                    acc["e_br"][ti, ai, bi, 1] = np.bincount(cb, weights=wg2, minlength=nc)
                    if bi == 0:
                        acc["n_ns"][ti, ai] = np.bincount(cb, minlength=nc)
                        acc["rg"][ti, ai, 0] = np.bincount(cb, weights=wr11, minlength=nc)
                        acc["rg"][ti, ai, 1] = np.bincount(cb, weights=wr22, minlength=nc)
                    for zi, mz in enumerate(z_masks):
                        if not np.any(mz):
                            continue
                        cz = cb[mz]
                        acc["w_br_z"][ti, zi, ai, bi] = np.bincount(
                            cz, weights=wb[mz], minlength=nc
                        )
                        acc["e_br_z"][ti, zi, ai, bi, 0] = np.bincount(
                            cz, weights=wg1[mz], minlength=nc
                        )
                        acc["e_br_z"][ti, zi, ai, bi, 1] = np.bincount(
                            cz, weights=wg2[mz], minlength=nc
                        )
                        if bi == 0:
                            acc["n_ns_z"][ti, zi, ai] = np.bincount(cz, minlength=nc)
                            acc["rg_z"][ti, zi, ai, 0] = np.bincount(
                                cz, weights=wr11[mz], minlength=nc
                            )
                            acc["rg_z"][ti, zi, ai, 1] = np.bincount(
                                cz, weights=wr22[mz], minlength=nc
                            )

                # Per-bin grids
                for gname, specs_b in perbin_specs.items():
                    acc = perbin_acc[gname]
                    for zi, mz in enumerate(z_masks):
                        if not np.any(mz):
                            continue
                        es, ez, nc = specs_b[zi]
                        cz = cell_index_2d(sn_s[mz], sz_s[mz], es, ez)
                        acc["w_br_z"][ti, zi, ai, bi] = np.bincount(
                            cz, weights=wb[mz], minlength=nc
                        )
                        acc["e_br_z"][ti, zi, ai, bi, 0] = np.bincount(
                            cz, weights=wg1[mz], minlength=nc
                        )
                        acc["e_br_z"][ti, zi, ai, bi, 1] = np.bincount(
                            cz, weights=wg2[mz], minlength=nc
                        )
                        if bi == 0:
                            acc["n_ns_z"][ti, zi, ai] = np.bincount(cz, minlength=nc)
                            acc["rg_z"][ti, zi, ai, 0] = np.bincount(
                                cz, weights=wr11[mz], minlength=nc
                            )
                            acc["rg_z"][ti, zi, ai, 1] = np.bincount(
                                cz, weights=wr22[mz], minlength=nc
                            )

    print(f"[stats] Pass 2 done in {time.perf_counter() - t_p2:.1f}s; saving...", flush=True)
    np.savez(
        meta_npz_path,
        tiles=np.array(all_tiles),
        blocks=blocks,
        fwhms=fwhms,
        depths=depths,
        det_dens=det_dens,
        is_train=is_train,
        des_w=des_table.w,
        des_snr_edges=des_table.snr_edges,
        des_size_edges=des_table.size_edges,
        nat_w=nat_w,
        nat_e=nat_e,
        nat_rg=nat_rg,
        nat_n=nat_n,
        v201_w=v201_w,
        v201_e=v201_e,
        v201_rg=v201_rg,
        v201_n=v201_n,
        fine_cnt=fine_cnt,
        fine_sw=fine_sw,
        fine_snr_edges=FINE_SNR_EDGES,
        fine_size_edges=FINE_SIZE_EDGES,
    )
    for gname, acc in shared_acc.items():
        es, ez, _ = shared_specs[gname]
        np.savez(out_dir / f"{gname}.npz", snr_edges=es, size_edges=ez, **acc)
    for gname, acc in perbin_acc.items():
        np.savez(out_dir / f"{gname}.npz", **acc)

    print(f"[stats] Saved all dark-rc2 grids in {time.perf_counter() - t0:.1f}s", flush=True)
    return edges_cfg


if __name__ == "__main__":
    build_all_dark_rc2_grids()
