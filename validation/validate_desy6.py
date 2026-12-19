"""Stage 2 of DES Y6 redshift validation: SOMPZ calibration, ablations, 3sDir, ZPU, RU, and WL-modes.

Uses `narcissus.redshift.calibration` and `narcissus.cosmology.theory` on the staged DES Y6 inputs and
SOM assignments produced by `validation/run_desy6_som.py`. Writes numerical results
to `validation/results/desy6_validation.json` and four comparison figures under `docs/figures/`
using `docs/assets/narcissus.mplstyle`.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology import theory
from narcissus.redshift import calibration as rz

ROOT = Path(__file__).resolve().parents[1]
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
FIGURES_DIR = ROOT / "docs" / "figures"
RESULTS_DIR = ROOT / "validation" / "results"

SCRATCH_DIR = Path(os.environ.get("SCRATCH", "/scratch/cdaley")) / "desy6"
STAGED_DIR = SCRATCH_DIR / "staged"
SOM_DIR = SCRATCH_DIR / "som_outputs"

# Published DES Y6 Table 2 (Yin et al. 2025, arXiv:2510.23566, Table 2)
DES_T2 = {
    "sn": {"mean": np.array([0.420, 0.553, 0.843, 1.182]), "sigma": np.array([0.003, 0.002, 0.001, 0.003])},
    "svsn": {"mean": np.array([0.416, 0.549, 0.841, 1.178]), "sigma": np.array([0.008, 0.005, 0.004, 0.009])},
    "svsn_zpu": {"mean": np.array([0.417, 0.549, 0.841, 1.179]), "sigma": np.array([0.010, 0.008, 0.006, 0.010])},
    "sompz": {"mean": np.array([0.415, 0.548, 0.842, 1.179]), "sigma": np.array([0.012, 0.011, 0.012, 0.028])},
    "sompz_wz": {"mean": np.array([0.428, 0.561, 0.849, 1.191]), "sigma": np.array([0.009, 0.008, 0.008, 0.025])},
    "sompz_wz_bl": {"mean": np.array([0.415, 0.540, 0.847, 1.157]), "sigma": np.array([0.012, 0.009, 0.009, 0.025])},
    "final_modes": {"mean": np.array([0.414, 0.538, 0.846, 1.157]), "sigma": np.array([0.012, 0.008, 0.009, 0.024])},
}
# Per-component quadrature differences from Table 2
DES_SIGMA_COMP = {
    "sn": np.array([0.003, 0.002, 0.001, 0.003]),
    "sv": np.sqrt(np.maximum(DES_T2["svsn"]["sigma"] ** 2 - DES_T2["sn"]["sigma"] ** 2, 0.0)),
    "zpu": np.sqrt(np.maximum(DES_T2["svsn_zpu"]["sigma"] ** 2 - DES_T2["svsn"]["sigma"] ** 2, 0.0)),
    "ru": np.sqrt(np.maximum(DES_T2["sompz"]["sigma"] ** 2 - DES_T2["svsn_zpu"]["sigma"] ** 2, 0.0)),
}

# DES Y6 tomographic bin edges (Yin+25 §4.1(E))
DES_TOMO_EDGES = np.array([0.0, 0.40, 0.68, 0.96, 3.0], dtype=np.float64)


def assign_loggrid(x, y, xmin=10.0, xmax=300.0, xsteps=20, ymin=0.5, ymax=5.0, ysteps=20):
    xc = np.clip(x, xmin, xmax)
    yc = np.clip(y, ymin, ymax)
    logstepx = np.log10(xmax / xmin) / xsteps
    logstepy = np.log10(ymax / ymin) / ysteps
    ix = np.minimum((np.log10(xc / xmin) / logstepx).astype(np.int64), xsteps - 1)
    iy = np.minimum((np.log10(yc / ymin) / logstepy).astype(np.int64), ysteps - 1)
    return ix, iy


def nz_means(nz: np.ndarray, z_mid: np.ndarray, dz: float = 0.01) -> np.ndarray:
    norm_val = np.sum(nz * dz, axis=-1)
    return np.sum(nz * z_mid * dz, axis=-1) / np.where(norm_val > 0, norm_val, 1.0)


def pileup_pz(pz_601: np.ndarray, n_z: int = 300, dz: float = 0.01) -> np.ndarray:
    """Pile up z >= 2.995 into bin 299 (z=2.99) and normalise to unit integral."""
    out = np.zeros((pz_601.shape[0], n_z), dtype=np.float64)
    out[:, :n_z - 1] = pz_601[:, :n_z - 1]
    out[:, n_z - 1] = np.sum(pz_601[:, n_z - 1:], axis=1)
    area = np.sum(out, axis=1, keepdims=True) * dz
    return np.divide(out, area, out=np.zeros_like(out), where=area > 0)


def point_to_hist(z: np.ndarray, z_edges: np.ndarray) -> np.ndarray:
    """Convert 1D point redshifts (clipped to pileup at last bin) to unit-integral histograms."""
    n_z = len(z_edges) - 1
    dz = z_edges[1] - z_edges[0]
    zc = np.clip(z, z_edges[0] + 1e-6, z_edges[-1] - 1e-6)
    idx = np.clip(np.searchsorted(z_edges, zc, side="right") - 1, 0, n_z - 1)
    out = np.zeros((len(z), n_z), dtype=np.float64)
    out[np.arange(len(z)), idx] = 1.0 / dz
    return out


def compute_twosom_bin_conditioned(
    wcw: np.ndarray,
    bal_deep_cell: np.ndarray,
    bal_wide_cell: np.ndarray,
    bal_pair_weight: np.ndarray,
    bal_det_idx: np.ndarray,
    wide_cell_to_bin: np.ndarray,
    z_det_idx: np.ndarray,
    z_deep_cell: np.ndarray,
    z_full_pz: np.ndarray,
    z_edges: np.ndarray,
    *,
    n_deep: int = 4096,
    n_wide: int = 1024,
    n_bins: int = 4,
    bin_conditioned: bool = True,
    fill_empty_cells: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run two-SOM calibration via `narcissus.redshift.calibration.{transfer_matrix,deep_cell_nz,twosom_nz}`.

    Aggregates Balrog weights per unique redshift-sample deep object (overall and per wide
    tomographic bin) so `deep_cell_nz` evaluates exact DES bin-conditioned `p(z | c, b)`
    without duplicating full `(n_z,)` PDFs across tens of millions of Balrog detections.
    """
    pcchat = np.asarray(
        rz.transfer_matrix(
            bal_deep_cell, bal_wide_cell, n_deep, n_wide,
            weights=bal_pair_weight, normalize="wide",
        ),
        dtype=np.float64,
    )

    # Aggregate Balrog weights per detected deep object (total and per tomographic bin)
    n_det_deep = int(bal_det_idx.max()) + 1
    w_obj_tot = np.bincount(bal_det_idx, weights=bal_pair_weight, minlength=n_det_deep)
    w_z_tot = w_obj_tot[z_det_idx]

    base_dnz = np.array(
        rz.deep_cell_nz(
            None, z_deep_cell, n_deep,
            z_edges=z_edges, weights=w_z_tot, full_pz=z_full_pz,
        ),
        dtype=np.float64,
        copy=True,
    )

    if fill_empty_cells:
        # Fill unpopulated deep cells from nearest populated 2D grid neighbour
        pop = np.sum(base_dnz, axis=1) > 0
        if not np.all(pop):
            gy, gx = np.divmod(np.arange(n_deep), 64)
            coords = np.column_stack([gy, gx]).astype(np.float64)
            from scipy.spatial import cKDTree
            tree = cKDTree(coords[pop])
            pop_idx = np.flatnonzero(pop)
            empty_idx = np.flatnonzero(~pop)
            _, nn = tree.query(coords[empty_idx])
            base_dnz[empty_idx] = base_dnz[pop_idx[nn]]

    if bin_conditioned:
        bal_bin = wide_cell_to_bin[bal_wide_cell]
        dnz_bins = []
        for b in range(n_bins):
            m = bal_bin == b
            w_obj_b = np.bincount(bal_det_idx[m], weights=bal_pair_weight[m], minlength=n_det_deep)
            h_b = np.asarray(
                rz.deep_cell_nz(
                    None, z_deep_cell, n_deep,
                    z_edges=z_edges, weights=w_obj_b[z_det_idx], full_pz=z_full_pz,
                ),
                dtype=np.float64,
            )
            has_b = np.sum(h_b, axis=1, keepdims=True) > 0
            dnz_bins.append(np.where(has_b, h_b, base_dnz))
        dnz = np.stack(dnz_bins, axis=0)
    else:
        dnz = base_dnz

    # Normalise wide-cell weights per bin
    wcw_n = np.divide(wcw, np.sum(wcw, axis=1, keepdims=True), out=np.zeros_like(wcw),
                      where=np.sum(wcw, axis=1, keepdims=True) > 0)
    nz = np.asarray(rz.twosom_nz(wcw_n, pcchat, dnz, z_edges=z_edges), dtype=np.float64)
    p_c_given_b = wcw_n @ pcchat.T
    empty_frac = np.sum(p_c_given_b[:, np.sum(base_dnz, axis=1) == 0], axis=1)
    return nz, pcchat, p_c_given_b, base_dnz, empty_frac


def assign_wide_cells_to_bins(
    pcchat: np.ndarray,
    base_dnz: np.ndarray,
    z_edges: np.ndarray,
    tomo_edges: np.ndarray = DES_TOMO_EDGES,
) -> np.ndarray:
    """Assign each wide SOM cell to the tomographic bin with largest p(z | c_hat) mass."""
    n_wide = pcchat.shape[1]
    pz_chat = np.asarray(
        rz.twosom_nz(np.eye(n_wide, dtype=np.float64), pcchat, base_dnz, z_edges=z_edges),
        dtype=np.float64,
    )  # (n_wide, n_z)
    z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])
    dz = z_edges[1] - z_edges[0]
    n_bins = len(tomo_edges) - 1
    mass = np.zeros((n_wide, n_bins), dtype=np.float64)
    for b in range(n_bins):
        lo, hi = tomo_edges[b], tomo_edges[b + 1]
        in_b = (z_mid >= lo) & (z_mid < hi if b < n_bins - 1 else z_mid <= hi)
        mass[:, b] = np.sum(pz_chat[:, in_b], axis=1) * dz
    return np.argmax(mass, axis=1).astype(np.int8)


def build_ru_bias_table(
    z_spec: np.ndarray,
    z_phot: np.ndarray,
    i_mag: np.ndarray,
    mag_edges: np.ndarray,
    z_edges_ru: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute DES Y6 Fig. 7 style (4 mag x 8 z) median bias B and std sigma_B."""
    n_m = len(mag_edges) - 1
    n_z = len(z_edges_ru) - 1
    counts = np.zeros((n_m, n_z), dtype=np.int32)
    bias = np.zeros((n_m, n_z), dtype=np.float64)
    sigma = np.zeros((n_m, n_z), dtype=np.float64)

    # Outlier rejection per Yin+25 §5.1: |z_spec - z_phot| / (1 + z_spec) <= 0.15
    dz_val = z_spec - z_phot
    good = np.isfinite(z_spec) & np.isfinite(z_phot) & (z_spec > 0) & (np.abs(dz_val) / (1.0 + z_spec) <= 0.15)
    for mi in range(n_m):
        mm = good & (i_mag >= mag_edges[mi]) & (i_mag < mag_edges[mi + 1])
        for zi in range(n_z):
            mz = mm & (z_phot >= z_edges_ru[zi]) & (z_phot < z_edges_ru[zi + 1])
            n = int(np.sum(mz))
            counts[mi, zi] = n
            if n >= 10:
                bias[mi, zi] = float(np.median(dz_val[mz]))
                sigma[mi, zi] = float(np.std(dz_val[mz]))
            elif zi > 0:
                # Per Yin+25 Fig. 7 caption: borrow adjacent lower z bin when N < 10
                bias[mi, zi] = bias[mi, zi - 1]
                sigma[mi, zi] = sigma[mi, zi - 1]
    return bias, sigma, counts


def shift_pz_grid(pz: np.ndarray, shifts: np.ndarray, z_mid: np.ndarray, dz: float = 0.01) -> np.ndarray:
    """Shift per-object p(z) curves by `shifts` on uniform `z_mid` grid (linear interp + pileup)."""
    n_obj, n_z = pz.shape
    # Evaluate p(z - shift) on z_mid
    idx_f = (z_mid[None, :] - shifts[:, None] - z_mid[0]) / dz
    lo = np.floor(idx_f).astype(np.int32)
    frac = idx_f - lo
    valid_lo = (lo >= 0) & (lo < n_z)
    valid_hi = (lo + 1 >= 0) & (lo + 1 < n_z)
    rows = np.arange(n_obj)[:, None]
    v0 = np.where(valid_lo, pz[rows, np.clip(lo, 0, n_z - 1)], 0.0)
    v1 = np.where(valid_hi, pz[rows, np.clip(lo + 1, 0, n_z - 1)], 0.0)
    shifted = (1.0 - frac) * v0 + frac * v1
    # Pile up any mass shifted above z_max into last bin
    hi_excess = np.sum(np.where(z_mid[None, :] + shifts[:, None] > z_mid[-1], pz, 0.0), axis=1)
    shifted[:, -1] += hi_excess
    area = np.sum(shifted, axis=1, keepdims=True) * dz
    return np.divide(shifted, area, out=np.zeros_like(shifted), where=area > 0)


def main():
    t_all = time.perf_counter()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load staged data, SOM assignments, redshifts, and published key
    # ------------------------------------------------------------------
    deep = np.load(STAGED_DIR / "deep_y3.npz")
    meta = np.load(STAGED_DIR / "balrog" / "deep_meta.npz")
    grids = np.load(STAGED_DIR / "wide" / "response_and_weight_grids.npz")
    pub = np.load(STAGED_DIR / "published_nz.npz")

    z_low = pub["z_low"].astype(np.float64)
    z_mid = pub["z_mid"].astype(np.float64)
    z_high = pub["z_high"].astype(np.float64)
    z_edges = np.concatenate([z_low, z_high[-1:]])
    dz = float(z_mid[1] - z_mid[0])
    pub_nz_mean = pub["nz_mean"].astype(np.float64)  # (4, 300)
    pub_nz_p025 = pub["nz_p025"].astype(np.float64)
    pub_nz_p16 = pub["nz_p16"].astype(np.float64)
    pub_nz_p84 = pub["nz_p84"].astype(np.float64)
    pub_nz_p975 = pub["nz_p975"].astype(np.float64)
    pub_mean_z = nz_means(pub_nz_mean, z_mid, dz)
    pub_sigma_z = np.std(pub["mean_z_draws"], axis=0)

    det_idx = np.load(SOM_DIR / "det_idx.npy")           # (n_det_deep,) indices into deep_y3
    full_to_det = np.load(SOM_DIR / "full_to_det.npy")   # (n_clean_deep,) -> [0..n_det_deep-1] or -1
    n_det_deep = len(det_idx)

    dc_s0 = np.load(SOM_DIR / "deep_cell_s0.npy").astype(np.int32)
    dc_s1 = np.load(SOM_DIR / "deep_cell_s1.npy").astype(np.int32)
    dc_y6 = np.load(SOM_DIR / "deep_cell_y6griz.npy").astype(np.int32)
    dc_zp100 = np.load(SOM_DIR / "deep_cell_zp100.npy").astype(np.int32)

    bal_full_idx = np.load(STAGED_DIR / "balrog" / "deep_idx.npy")
    bal_det_idx = full_to_det[bal_full_idx]
    assert np.all(bal_det_idx >= 0)
    bal_s2n = np.load(STAGED_DIR / "balrog" / "s2n.npy")
    bal_tr = np.load(STAGED_DIR / "balrog" / "t_ratio.npy")
    bal_wc_ours = np.load(SOM_DIR / "balrog_wide_cell_ours.npy").astype(np.int32)
    bal_wc_des = np.load(SOM_DIR / "balrog_wide_cell_des_rec.npy").astype(np.int32)
    des_cell_to_bin = np.load(SOM_DIR / "des_cell_to_bin.npy").astype(np.int8)
    wcw_ours_data = np.load(SOM_DIR / "wide_cell_weights_ours.npz")

    # Compute Balrog weights: R (20x20 grid), w (50x50 grid), and N_inj variants
    ix20, iy20 = assign_loggrid(bal_s2n, bal_tr, xsteps=20, ysteps=20)
    ix50, iy50 = assign_loggrid(bal_s2n, bal_tr, xsteps=50, ysteps=50)
    r_bal_w = grids["r_grid_w"][ix20, iy20]
    r_bal_unw = grids["r_grid_unw"][ix20, iy20]
    w_bal = grids["w_grid_50"][ix50, iy50]

    n_inj_all_det = np.maximum(meta["n_inj_all"][det_idx].astype(np.float64), 1.0)
    n_inj_msk_det = np.maximum(meta["n_inj_masked"][det_idx].astype(np.float64), 1.0)
    n_inj_mgz_det = np.maximum(meta["n_inj_masked_goodzp"][det_idx].astype(np.float64), 1.0)
    bal_n_inj_all = n_inj_all_det[bal_det_idx]
    bal_n_inj_msk = n_inj_msk_det[bal_det_idx]
    bal_n_inj_mgz = n_inj_mgz_det[bal_det_idx]

    bal_weight_fid = (w_bal * r_bal_w) / bal_n_inj_all

    # ------------------------------------------------------------------
    # 2. Build redshift calibration sample (spec-z > COSMOS2020 FARMER > CLASSIC)
    # ------------------------------------------------------------------
    c20 = np.load(STAGED_DIR / "cosmos2020_matched.npz")
    spz = np.load(STAGED_DIR / "specz_matched.npz")

    # Map matched indices into [0..n_det_deep-1]
    c20_det = full_to_det[c20["deep_idx"]]
    spz_det = full_to_det[spz["deep_idx"]]

    # Per-detected-deep-object redshift tables
    has_c20 = np.zeros(n_det_deep, dtype=bool)
    c20_zpt = np.full(n_det_deep, np.nan, dtype=np.float64)
    c20_src = np.zeros(n_det_deep, dtype=np.int8)
    c20_pz_map = np.full(n_det_deep, -1, dtype=np.int32)
    has_c20[c20_det] = True
    c20_zpt[c20_det] = c20["z_point"]
    c20_src[c20_det] = c20["source"]
    c20_pz_map[c20_det] = np.arange(len(c20_det), dtype=np.int32)

    # COSMOS2020 LePhare PZ files store object ID in column 0 and p(z) for z=0.00..10.00 in columns 1..1001
    c20_raw_pz = c20["full_pz"].astype(np.float64)
    if np.isnan(c20["z_grid_pz"][0]):
        c20_raw_pz = c20_raw_pz[:, 1:]
    c20_pz_300 = pileup_pz(c20_raw_pz, n_z=300, dz=dz)
    # Fallback to point histogram where full_pz is empty (e.g. v2.1 vs v2.2 ID mismatch)
    empty_pz = np.sum(c20_pz_300, axis=1) == 0
    if np.any(empty_pz):
        c20_pz_300[empty_pz] = point_to_hist(c20["z_point"][empty_pz], z_edges)

    has_spz = np.zeros(n_det_deep, dtype=bool)
    spz_val = np.full(n_det_deep, np.nan, dtype=np.float64)
    has_spz[spz_det] = True
    spz_val[spz_det] = spz["z_spec"]

    # Combined priority sample: spec-z > COSMOS2020
    has_z = has_spz | has_c20
    z_det_idx = np.flatnonzero(has_z).astype(np.int32)
    n_z_obj = len(z_det_idx)
    z_is_spec = has_spz[z_det_idx]
    z_field = deep["field"][det_idx[z_det_idx]]
    z_flag_paus = meta["flag_paus"][det_idx[z_det_idx]].astype(bool)

    # Full p(z) array (n_z_obj, 300) and point-z array (n_z_obj,)
    z_full_pz = np.zeros((n_z_obj, 300), dtype=np.float64)
    z_point = np.zeros(n_z_obj, dtype=np.float64)
    spec_rows = np.flatnonzero(z_is_spec)
    phot_rows = np.flatnonzero(~z_is_spec)

    z_point[spec_rows] = spz_val[z_det_idx[spec_rows]]
    z_full_pz[spec_rows] = point_to_hist(z_point[spec_rows], z_edges)

    phot_c20_idx = c20_pz_map[z_det_idx[phot_rows]]
    z_point[phot_rows] = c20_zpt[z_det_idx[phot_rows]]
    z_full_pz[phot_rows] = c20_pz_300[phot_c20_idx]

    z_point_hist = point_to_hist(z_point, z_edges)

    print(f"Redshift calibration sample: {n_z_obj:,} objects "
          f"(spec={int(z_is_spec.sum()):,}, C2020={int((~z_is_spec).sum()):,}, "
          f"PAUS-fallback={int((~z_is_spec & z_flag_paus).sum()):,})", flush=True)

    # ------------------------------------------------------------------
    # 3. Core DES Y6 SOMPZ reconstructions (3 wide-side configurations)
    # ------------------------------------------------------------------
    # (a) DES wide SOM (recovered) + DES published p(c_hat | b) + DES bins
    wcw_des = grids["pchat_des_wR"]
    nz_des_rec, pcchat_des, p_c_b_des, base_dnz_des, empty_frac_des = compute_twosom_bin_conditioned(
        wcw_des, dc_s0[bal_det_idx], bal_wc_des, bal_weight_fid, bal_det_idx,
        des_cell_to_bin, z_det_idx, dc_s0[z_det_idx], z_full_pz, z_edges,
    )
    mean_des_rec = nz_means(nz_des_rec, z_mid, dz)

    # (b) Our 32x32 wide SOM + DES published wide bin labels (p(c_hat_ours | b_des))
    wcw_ours_desbin = wcw_ours_data["pchat_ours_by_desbin_wR"]
    our_wide_cell_des_maj = np.argmax(wcw_ours_desbin, axis=0).astype(np.int8)
    nz_ours_desbin, pcchat_ours, p_c_b_ours, base_dnz_ours, empty_frac_ours = compute_twosom_bin_conditioned(
        wcw_ours_desbin, dc_s0[bal_det_idx], bal_wc_ours, bal_weight_fid, bal_det_idx,
        our_wide_cell_des_maj, z_det_idx, dc_s0[z_det_idx], z_full_pz, z_edges,
    )
    mean_ours_desbin = nz_means(nz_ours_desbin, z_mid, dz)

    # (c) Full end-to-end narcissus: our deep SOM + our wide SOM + our own bin assignment
    our_wide_cell_own_bin = assign_wide_cells_to_bins(pcchat_ours, base_dnz_ours, z_edges)
    # Weighted agreement of our own bin assignment with DES published wide bin labels
    wcw_tot = wcw_ours_data["pchat_ours_tot_wR"]
    agree_weight = sum(wcw_ours_desbin[b, our_wide_cell_own_bin == b].sum() for b in range(4))
    own_bin_agreement = float(agree_weight / wcw_ours_desbin.sum())
    wcw_ours_ownbin = np.zeros((4, 1024), dtype=np.float64)
    for b in range(4):
        m = our_wide_cell_own_bin == b
        wcw_ours_ownbin[b, m] = wcw_tot[m]
    nz_ours_ownbin, _, _, _, _ = compute_twosom_bin_conditioned(
        wcw_ours_ownbin, dc_s0[bal_det_idx], bal_wc_ours, bal_weight_fid, bal_det_idx,
        our_wide_cell_own_bin, z_det_idx, dc_s0[z_det_idx], z_full_pz, z_edges,
    )
    mean_ours_ownbin = nz_means(nz_ours_ownbin, z_mid, dz)

    # Parity check with rz.twosom_calibrate (unconditioned point-z)
    w_obj_tot = np.bincount(bal_det_idx, weights=bal_weight_fid, minlength=n_det_deep)
    cal_check = rz.twosom_calibrate(
        np.tile(np.arange(1024, dtype=np.int32), 4),
        np.repeat(np.arange(4, dtype=np.int32), 1024),
        dc_s0[bal_det_idx], bal_wc_des,
        dc_s0[z_det_idx], np.clip(z_point, 0.0, 2.99),
        4096, 1024, 4,
        wide_weights=wcw_des.reshape(-1),
        pair_weights=bal_weight_fid,
        deep_weights=w_obj_tot[z_det_idx],
        z_edges=z_edges,
    )
    nz_uncond_pt, _, _, _, _ = compute_twosom_bin_conditioned(
        wcw_des, dc_s0[bal_det_idx], bal_wc_des, bal_weight_fid, bal_det_idx,
        des_cell_to_bin, z_det_idx, dc_s0[z_det_idx], z_point_hist, z_edges,
        bin_conditioned=False,
    )
    twosom_calibrate_parity = float(np.max(np.abs(np.asarray(cal_check.nz) - nz_uncond_pt)))
    print(f"twosom_calibrate parity max abs diff: {twosom_calibrate_parity:.3e}", flush=True)

    print("\n=== Mean <z> comparison vs DES Table 2 ===", flush=True)
    for label, m in [
        ("narcissus (our wide SOM + DES bins)", mean_ours_desbin),
        ("narcissus (DES rec wide SOM + DES bins)", mean_des_rec),
        ("narcissus (full end-to-end, own bins)", mean_ours_ownbin),
        ("DES Table 2 SOMPZ stage", DES_T2["sompz"]["mean"]),
        ("DES Table 2 SN-only", DES_T2["sn"]["mean"]),
        ("DES published final (h5)", pub_mean_z),
    ]:
        sig = (m - DES_T2["sompz"]["mean"]) / DES_T2["sompz"]["sigma"]
        print(f"  {label:40s}: {np.round(m, 4)}  (vs T2 SOMPZ in sigma: {np.round(sig, 2)})", flush=True)
    print(f"  Own-bins weighted agreement with DES labels: {own_bin_agreement*100:.1f}%", flush=True)
    print(f"  Empty deep-cell fraction of p(c|b): {np.round(empty_frac_ours*100, 3)}%", flush=True)

    # Shape comparison at dz = 0.05 against published final n(z)
    pub_005 = pub_nz_mean.reshape(4, 60, 5).mean(axis=2)
    ours_005 = nz_ours_desbin.reshape(4, 60, 5).mean(axis=2)
    tv_005 = 0.5 * np.sum(np.abs(ours_005 - pub_005) * 0.05, axis=1)
    # Also <z> restricted to z < 1.5 and tail weight at z = 2.99
    m15 = z_mid < 1.5
    mean_lt15_ours = np.sum(nz_ours_desbin[:, m15] * z_mid[m15], axis=1) / np.sum(nz_ours_desbin[:, m15], axis=1)
    mean_lt15_pub = np.sum(pub_nz_mean[:, m15] * z_mid[m15], axis=1) / np.sum(pub_nz_mean[:, m15], axis=1)
    pileup_ours = nz_ours_desbin[:, -1] * dz
    pileup_pub = pub_nz_mean[:, -1] * dz

    # ------------------------------------------------------------------
    # 4. Single-ingredient ablation suite (relative to fiducial `ours_desbin`)
    # ------------------------------------------------------------------
    print("\n=== Running single-ingredient ablations ===", flush=True)
    ablations: dict[str, dict] = {}

    def _run_abl(
        name: str,
        *,
        wcw=wcw_ours_desbin,
        dc=dc_s0,
        bwc=bal_wc_ours,
        pw=bal_weight_fid,
        w2b=our_wide_cell_des_maj,
        z_idx=z_det_idx,
        z_pz=z_full_pz,
        bin_cond=True,
        fill_empty=False,
    ):
        nz_a, _, _, _, _ = compute_twosom_bin_conditioned(
            wcw, dc[bal_det_idx], bwc, pw, bal_det_idx,
            w2b, z_idx, dc[z_idx], z_pz, z_edges,
            bin_conditioned=bin_cond, fill_empty_cells=fill_empty,
        )
        m_a = nz_means(nz_a, z_mid, dz)
        delta = m_a - mean_ours_desbin
        ablations[name] = {
            "mean_z": m_a.tolist(),
            "delta_from_fid": delta.tolist(),
            "delta_in_sigma": (delta / DES_T2["sompz"]["sigma"]).tolist(),
            "max_abs_delta": float(np.max(np.abs(delta))),
        }
        print(f"  {name:34s}: d<z> = {np.round(delta, 4)}  (max |d<z>|={np.max(np.abs(delta)):.4f})", flush=True)

    # Transfer-weight levers
    _run_abl("Drop w and R (Balrog + wide)", wcw=wcw_ours_data["pchat_ours_by_desbin_unw"], pw=1.0 / bal_n_inj_all)
    _run_abl("Drop shear weight w (Balrog only)", pw=r_bal_w / bal_n_inj_all)
    _run_abl("Drop response R (Balrog + wide)", wcw=wcw_ours_data["pchat_ours_by_desbin_w"], pw=w_bal / bal_n_inj_all)
    _run_abl("Drop response R (Balrog only)", pw=w_bal / bal_n_inj_all)
    _run_abl("Drop 1/N_inj weight", pw=w_bal * r_bal_w)
    _run_abl("N_inj in joint mask only", pw=(w_bal * r_bal_w) / bal_n_inj_msk)
    _run_abl("N_inj in mask + good zp", pw=(w_bal * r_bal_w) / bal_n_inj_mgz)
    _run_abl("Unweighted R grid", pw=(w_bal * r_bal_unw) / bal_n_inj_all)

    # Binning & conditioning levers
    _run_abl("Own wide-cell bin assignment", wcw=wcw_ours_ownbin, w2b=our_wide_cell_own_bin)
    _run_abl("DES recovered wide SOM", wcw=wcw_des, bwc=bal_wc_des, w2b=des_cell_to_bin)
    _run_abl("No bin-conditioning p(z|c)", bin_cond=False)
    _run_abl("Fill empty deep cells (NN)", fill_empty=True)

    # Redshift-sample levers
    _run_abl("COSMOS2020 point z (no p(z))", z_pz=z_point_hist)
    c20_only_idx = np.flatnonzero(has_c20).astype(np.int32)
    _run_abl("No spectra (COSMOS2020 only)", z_idx=c20_only_idx, z_pz=c20_pz_300[c20_pz_map[c20_only_idx]])
    spz_only_idx = np.flatnonzero(has_spz).astype(np.int32)
    _run_abl("Spectra only (no COSMOS2020)", z_idx=spz_only_idx, z_pz=point_to_hist(spz_val[spz_only_idx], z_edges))
    cos_field_m = z_field == 0
    _run_abl("COSMOS field redshifts only", z_idx=z_det_idx[cos_field_m], z_pz=z_full_pz[cos_field_m])

    # Deep SOM / photometry levers
    _run_abl("Deep SOM seed 1", dc=dc_s1)
    _run_abl("Y6 deep griz + Y3 uJHKs", dc=dc_y6)

    # ------------------------------------------------------------------
    # 5. Uncertainty model using narcissus.redshift.calibration (3sDir + ZPU + RU)
    # ------------------------------------------------------------------
    print("\n=== Uncertainty model (3sDir SN/SVSN + ZPU + RU) ===", flush=True)
    # 5a. Three-step Dirichlet (SN and SVSN) on dz = 0.05 grid (60 bins, matching Sánchez+20 / Yin+25 §5.3)
    z_edges_sv = np.linspace(0.0, 3.0, 61)
    z_mid_sv = 0.5 * (z_edges_sv[:-1] + z_edges_sv[1:])

    # Unweighted integer/effective counts M_{cz} for the redshift sample in deep cells
    # Rebin z_full_pz (n_z_obj, 300) -> (n_z_obj, 60) probabilities summing to 1 per object
    z_prob_60 = z_full_pz.reshape(n_z_obj, 60, 5).sum(axis=2) * dz
    counts_cz = np.zeros((4096, 60), dtype=np.float64)
    np.add.at(counts_cz, dc_s0[z_det_idx], z_prob_60)
    counts_z_R = counts_cz.sum(axis=0)  # (60,)

    sup = rz.build_superphenotypes(counts_cz, z_mid_sv, n_super=10)
    sup_overlap = rz.superphenotype_overlap(counts_cz, sup)
    print(f"  3sDir superphenotypes (n_super=10): overlap metric = {sup_overlap:.4f}", flush=True)

    # Deep sample counts per superphenotype (Step 1 uses full 5.88 deg^2 deep sample!)
    deep_counts_c = np.bincount(dc_s0, minlength=4096).astype(np.float64)
    deep_counts_T = np.bincount(sup, weights=deep_counts_c, minlength=10).astype(np.float64)

    # Theoretical sample variance via narcissus.redshift.calibration.sample_variance_lambda
    # Call in 3 chunks of 20 shells at lmax=800 (F_l^2 < 1e-3 above ell=600 for 1.38 deg^2)
    # because sample_variance_lambda calls theory.shell_cls(..., method="hybrid", ell_limber=400)
    # for all S x S pairs before taking the diagonal.
    cosmo = theory.Cosmology(
        omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, A_s=2.1e-9, m_nu=0.06,
    )
    z_edges_limber = z_edges_sv.copy()
    z_edges_limber[0] = 0.02

    def _chunked_sv_lambda(edges_all: np.ndarray, area_deg2: float, counts_all: np.ndarray, chunk_sz: int = 20):
        n_sh = len(edges_all) - 1
        lam_out = np.empty(n_sh, dtype=np.float64)
        sv_out = np.empty(n_sh, dtype=np.float64)
        for i0 in range(0, n_sh, chunk_sz):
            i1 = min(i0 + chunk_sz, n_sh)
            tc = time.perf_counter()
            lm, sv = rz.sample_variance_lambda(
                cosmo, edges_all[i0:i1 + 1], area_deg2=area_deg2,
                counts_z=counts_all[i0:i1], bias=1.0, lmax=800,
            )
            lam_out[i0:i1] = np.asarray(lm)
            sv_out[i0:i1] = np.asarray(sv)
            print(f"    sample_variance_lambda[{i0}:{i1}] area={area_deg2}: {time.perf_counter()-tc:.1f}s", flush=True)
        return lam_out, sv_out

    # Redshift field area = 1.38 deg^2 (Table 1); deep field area = 5.88 deg^2 (Table 1)
    # Scale galaxy bias b(z) = 1 + 0.84 * z (standard Sánchez+20 COSMOS bias) and also check b=1.0
    lam_R_b1, sv_R_b1 = _chunked_sv_lambda(z_edges_limber, 1.38, counts_z_R)
    b_z = 1.0 + 0.84 * z_mid_sv
    sv_R_bz = sv_R_b1 * (b_z ** 2)
    lam_R_bz = 1.0 + counts_z_R * sv_R_bz

    # Deep-sample counts per z bin (reweighted by deep/redshift ratio per cell, Yin+25 §5.3)
    # Compute 5.88 deg^2 SV directly from Limber auto-spectra so we do not rerun hybrid shell_cls
    red_counts_c = counts_cz.sum(axis=1)
    scale_c = np.divide(deep_counts_c, red_counts_c, out=np.zeros_like(deep_counts_c), where=red_counts_c > 0)
    counts_z_D = (counts_cz * scale_c[:, None]).sum(axis=0)
    # Approximate deep-field SV from 5.88 deg^2 top-hat smoothing via Limber auto-spectra
    from scipy.special import eval_legendre
    shells_d = [
        theory.RadialWindow(
            za=np.linspace(z_edges_limber[k], z_edges_limber[k + 1], 17),
            wa=np.ones(17),
            zeff=0.5 * (z_edges_limber[k] + z_edges_limber[k + 1]),
        )
        for k in range(60)
    ]
    cls_d_lim = theory.shell_cls(cosmo, shells_d, lmax=800, bias=1.0, matter_type="cb", method="limber")
    auto_d = np.asarray(jnp.diagonal(cls_d_lim, axis1=0, axis2=1).T)
    area_sr_d = 5.88 * (np.pi / 180.0) ** 2
    cos_th_d = 1.0 - area_sr_d / (2.0 * np.pi)
    ell_d = np.arange(801, dtype=np.float64)
    fl_d = np.ones(801, dtype=np.float64)
    fl_d[1:] = (2.0 * np.pi / area_sr_d) * (
        eval_legendre(ell_d[1:] - 1, cos_th_d) - eval_legendre(ell_d[1:] + 1, cos_th_d)
    ) / (2.0 * ell_d[1:] + 1.0)
    w_ell_d = (2.0 * ell_d + 1.0) / (4.0 * np.pi) * (fl_d ** 2)
    sv_D_b1 = auto_d @ w_ell_d
    lam_D_b1 = 1.0 + counts_z_D * sv_D_b1
    sv_D_bz = sv_D_b1 * (b_z ** 2)
    lam_D_bz = 1.0 + counts_z_D * sv_D_bz
    lam_bar_D_b1 = float(np.sum(lam_D_b1 * counts_z_D) / np.sum(counts_z_D))
    lam_bar_D_bz = float(np.sum(lam_D_bz * counts_z_D) / np.sum(counts_z_D))

    # Draw 2000 realisations directly via narcissus.redshift.calibration.sample_3sdir_nz (jitted & streaming)
    def _sample_3sdir_nz(c_cz_in, lam_z, lam_bar, seed, n_draws=2000):
        # Zero sub-1e-6 COSMOS2020 p(z) numerical tails so sparse 3sDir path activates cleanly
        c_clean = np.where(c_cz_in >= 1e-6, c_cz_in, 0.0).astype(np.float32)
        return np.asarray(
            rz.sample_3sdir_nz(
                c_clean, sup, np.asarray(lam_z, dtype=np.float32), p_c_b_ours.astype(np.float32),
                jax.random.PRNGKey(seed),
                n_draws=n_draws,
                deep_counts_T=deep_counts_T.astype(np.float32),
                lambda_bar=float(lam_bar),
                z_edges=z_edges_sv,
                batch_size=250,
            ),
            dtype=np.float64,
        )

    t3s = time.perf_counter()
    nz_3s_sn = _sample_3sdir_nz(counts_cz, np.ones(60), 1.0, seed=100)
    sig_sn = np.std(nz_means(nz_3s_sn, z_mid_sv, 0.05), axis=0)

    # Also test Balrog-weight effective sample size N_eff = (sum w)^2 / sum(w^2) per deep cell
    w_obj_tot_all = np.bincount(bal_det_idx, weights=bal_weight_fid, minlength=n_det_deep)
    w_z_obj = w_obj_tot_all[z_det_idx]
    sw1 = np.bincount(dc_s0[z_det_idx], weights=w_z_obj, minlength=4096)
    sw2 = np.bincount(dc_s0[z_det_idx], weights=w_z_obj ** 2, minlength=4096)
    n_raw_c = np.bincount(dc_s0[z_det_idx], minlength=4096).astype(np.float64)
    n_eff_c = np.divide(sw1 ** 2, sw2, out=np.zeros_like(sw1), where=sw2 > 0)
    eff_scale = np.divide(n_eff_c, n_raw_c, out=np.ones_like(n_raw_c), where=n_raw_c > 0)
    counts_cz_neff = counts_cz * eff_scale[:, None]
    nz_3s_sn_neff = _sample_3sdir_nz(counts_cz_neff, np.ones(60), 1.0, seed=103)
    sig_sn_neff = np.std(nz_means(nz_3s_sn_neff, z_mid_sv, 0.05), axis=0)

    nz_3s_sv_b1 = _sample_3sdir_nz(counts_cz, lam_R_b1, lam_bar_D_b1, seed=101)
    sig_svsn_b1 = np.std(nz_means(nz_3s_sv_b1, z_mid_sv, 0.05), axis=0)

    nz_3s_sv_bz = _sample_3sdir_nz(counts_cz, lam_R_bz, lam_bar_D_bz, seed=102)
    sig_svsn_bz = np.std(nz_means(nz_3s_sv_bz, z_mid_sv, 0.05), axis=0)

    lam_R_bz_neff = 1.0 + counts_cz_neff.sum(axis=0) * sv_R_bz
    nz_3s_sv_neff = _sample_3sdir_nz(counts_cz_neff, lam_R_bz_neff, lam_bar_D_bz, seed=104)
    sig_svsn_neff = np.std(nz_means(nz_3s_sv_neff, z_mid_sv, 0.05), axis=0)

    print(f"  3sDir finished in {time.perf_counter()-t3s:.1f}s (median N_eff/N_raw = {np.median(eff_scale[n_raw_c>0]):.3f})", flush=True)
    print(f"  3sDir SN (raw counts) sig:    {np.round(sig_sn, 4)}  (DES T2: {DES_T2['sn']['sigma']})", flush=True)
    print(f"  3sDir SN (N_eff counts) sig:  {np.round(sig_sn_neff, 4)}  (DES T2: {DES_T2['sn']['sigma']})", flush=True)
    print(f"  3sDir SVSN (b=1) sigma<z>:    {np.round(sig_svsn_b1, 4)}  (DES T2: {DES_T2['svsn']['sigma']})", flush=True)
    print(f"  3sDir SVSN (b=1+0.84z) sig:   {np.round(sig_svsn_bz, 4)}  (DES T2: {DES_T2['svsn']['sigma']})", flush=True)
    print(f"  3sDir SVSN (N_eff, b(z)) sig: {np.round(sig_svsn_neff, 4)}  (DES T2: {DES_T2['svsn']['sigma']})", flush=True)

    # 5b. Zero-point calibration uncertainty (100 LHS draws from run_desy6_som.py)
    # Pre-aggregate Balrog weights by unique (det_idx, wide_cell) pair once so each ZPU draw
    # only scatters unique pairs instead of all 41.1M detections (exact, ~10x faster).
    t_zpu = time.perf_counter()
    pair_key = bal_det_idx.astype(np.int64) * 1024 + bal_wc_ours.astype(np.int64)
    order_p = np.argsort(pair_key)
    pk_s = pair_key[order_p]
    pw_s = bal_weight_fid[order_p]
    uniq_mask = np.empty(len(pk_s), dtype=bool)
    uniq_mask[0] = True
    uniq_mask[1:] = pk_s[1:] != pk_s[:-1]
    u_starts = np.flatnonzero(uniq_mask)
    u_keys = pk_s[u_starts]
    u_weights = np.add.reduceat(pw_s, u_starts)
    u_det = (u_keys // 1024).astype(np.int32)
    u_wc = (u_keys % 1024).astype(np.int32)
    print(f"  Pre-aggregated 41.1M Balrog detections -> {len(u_keys):,} unique (deep_obj, wide_cell) pairs", flush=True)

    # Precompute per-object weights (unchanged across deep-cell reassignments!)
    bal_bin_ours = our_wide_cell_des_maj[bal_wc_ours]
    w_z_per_bin = np.zeros((4, n_z_obj), dtype=np.float64)
    w_z_all = np.bincount(bal_det_idx, weights=bal_weight_fid, minlength=n_det_deep)[z_det_idx]
    for b in range(4):
        m = bal_bin_ours == b
        w_z_per_bin[b] = np.bincount(bal_det_idx[m], weights=bal_weight_fid[m], minlength=n_det_deep)[z_det_idx]

    u_wc_j = jnp.asarray(u_wc, dtype=jnp.int32)
    u_w_j = jnp.asarray(u_weights, dtype=jnp.float64)
    w_z_all_j = jnp.asarray(w_z_all, dtype=jnp.float64)
    w_z_bin_j = jnp.asarray(w_z_per_bin, dtype=jnp.float64)
    z_full_pz_j = jnp.asarray(z_full_pz, dtype=jnp.float64)
    wcw_j = jnp.asarray(wcw_ours_desbin / np.sum(wcw_ours_desbin, axis=1, keepdims=True), dtype=jnp.float64)
    z_edges_j = jnp.asarray(z_edges, dtype=jnp.float64)

    @jax.jit
    def _eval_zpu_one(dc_pairs: jax.Array, dc_z: jax.Array) -> jax.Array:
        pc = rz.transfer_matrix(dc_pairs, u_wc_j, 4096, 1024, weights=u_w_j, normalize="wide")
        bd = rz.deep_cell_nz(None, dc_z, 4096, z_edges=z_edges_j, weights=w_z_all_j, full_pz=z_full_pz_j)
        dnz_b = []
        for b in range(4):
            hb = rz.deep_cell_nz(None, dc_z, 4096, z_edges=z_edges_j, weights=w_z_bin_j[b], full_pz=z_full_pz_j)
            dnz_b.append(jnp.where(jnp.sum(hb, axis=1, keepdims=True) > 0, hb, bd))
        return rz.twosom_nz(wcw_j, pc, jnp.stack(dnz_b, axis=0), z_edges=z_edges_j)

    n_zp = dc_zp100.shape[0]
    nz_zp_draws = np.empty((n_zp, 4, 300), dtype=np.float64)
    for k in range(n_zp):
        dc_k = dc_zp100[k]
        nz_zp_draws[k] = np.asarray(_eval_zpu_one(jnp.asarray(dc_k[u_det]), jnp.asarray(dc_k[z_det_idx])))
    mean_zp_draws = nz_means(nz_zp_draws, z_mid, dz)
    sig_zpu = np.std(mean_zp_draws, axis=0)
    print(f"  ZPU (100 LHS) finished in {time.perf_counter()-t_zpu:.1f}s; "
          f"sigma<z> = {np.round(sig_zpu, 4)}  (DES T2 quad: {np.round(DES_SIGMA_COMP['zpu'], 4)})", flush=True)

    # 5c. Redshift-sample bias uncertainty (RU) from spec-COSMOS matches
    both_sc = has_spz & has_c20
    sc_idx = np.flatnonzero(both_sc)
    sc_i_flux = deep["flux"][det_idx[sc_idx], 3]  # band 3 = I
    with np.errstate(divide="ignore", invalid="ignore"):
        sc_i_mag = np.where(sc_i_flux > 0, 30.0 - 2.5 * np.log10(sc_i_flux), 25.0)
    mag_edges_ru = np.array([15.0, 21.5, 22.5, 23.5, 30.0])
    z_edges_ru = np.array([0.0, 0.3, 0.5, 0.7, 0.9, 1.2, 1.6, 2.2, 6.0])
    ru_B, ru_sig, ru_cnt = build_ru_bias_table(
        spz_val[sc_idx], c20_zpt[sc_idx], sc_i_mag, mag_edges_ru, z_edges_ru,
    )
    print(f"  spec-COSMOS matches for RU table: {len(sc_idx):,}", flush=True)

    # Assign each COSMOS2020-calibrated object (phot_rows) to its (mag_bin, z_bin) cell
    phot_i_flux = deep["flux"][det_idx[z_det_idx[phot_rows]], 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        phot_i_mag = np.where(phot_i_flux > 0, 30.0 - 2.5 * np.log10(phot_i_flux), 25.0)
    mi_phot = np.clip(np.searchsorted(mag_edges_ru, phot_i_mag, side="right") - 1, 0, len(mag_edges_ru) - 2)
    zi_phot = np.clip(np.searchsorted(z_edges_ru, z_point[phot_rows], side="right") - 1, 0, len(z_edges_ru) - 2)
    b_phot = ru_B[mi_phot, zi_phot]
    s_phot = ru_sig[mi_phot, zi_phot]

    # Propagate 100 LHS draws: (i) one coherent g across all COSMOS2020 (Yin+25 §5.1), (ii) independent g per (mag,z) cell
    n_ru = 100
    rng_ru = np.random.default_rng(303)
    u_coh = (rng_ru.permutation(n_ru) + rng_ru.uniform(size=n_ru)) / n_ru
    g_coh = norm.ppf(np.clip(u_coh, 1e-6, 1.0 - 1e-6))

    # Precompute per-object weights per bin (already prepared in 5b) for fast jitted RU evaluation
    z_dc_j = jnp.asarray(dc_s0[z_det_idx], dtype=jnp.int32)
    pcchat_j = jnp.asarray(pcchat_ours, dtype=jnp.float64)

    @jax.jit
    def _eval_nz_for_pz(pz_arr: jax.Array) -> jax.Array:
        bd = rz.deep_cell_nz(None, z_dc_j, 4096, z_edges=z_edges_j, weights=w_z_all_j, full_pz=pz_arr)
        dnz_b = []
        for b in range(4):
            hb = rz.deep_cell_nz(None, z_dc_j, 4096, z_edges=z_edges_j, weights=w_z_bin_j[b], full_pz=pz_arr)
            dnz_b.append(jnp.where(jnp.sum(hb, axis=1, keepdims=True) > 0, hb, bd))
        return rz.twosom_nz(wcw_j, pcchat_j, jnp.stack(dnz_b, axis=0), z_edges=z_edges_j)

    t_ru = time.perf_counter()
    nz_ru_coh = np.empty((n_ru, 4, 300), dtype=np.float64)
    pz_work = z_full_pz.copy()
    phot_base_pz = z_full_pz[phot_rows]
    for k in range(n_ru):
        shifts = b_phot + s_phot * g_coh[k]
        pz_work[phot_rows] = shift_pz_grid(phot_base_pz, shifts, z_mid, dz)
        nz_ru_coh[k] = np.asarray(_eval_nz_for_pz(jnp.asarray(pz_work)))
    sig_ru_coh = np.std(nz_means(nz_ru_coh, z_mid, dz), axis=0)

    # Independent per-(mag, z) cell draws
    g_cell = rng_ru.normal(size=(n_ru, len(mag_edges_ru) - 1, len(z_edges_ru) - 1))
    nz_ru_cell = np.empty((n_ru, 4, 300), dtype=np.float64)
    for k in range(n_ru):
        shifts = b_phot + s_phot * g_cell[k, mi_phot, zi_phot]
        pz_work[phot_rows] = shift_pz_grid(phot_base_pz, shifts, z_mid, dz)
        nz_ru_cell[k] = np.asarray(_eval_nz_for_pz(jnp.asarray(pz_work)))
    sig_ru_cell = np.std(nz_means(nz_ru_cell, z_mid, dz), axis=0)
    print(f"  RU (200 draws) finished in {time.perf_counter()-t_ru:.1f}s", flush=True)

    print(f"  RU (coherent g) sigma<z>:     {np.round(sig_ru_coh, 4)}  (DES T2 quad: {np.round(DES_SIGMA_COMP['ru'], 4)})", flush=True)
    print(f"  RU (per-cell g) sigma<z>:     {np.round(sig_ru_cell, 4)}", flush=True)

    sig_tot_coh = np.sqrt(sig_svsn_bz ** 2 + sig_zpu ** 2 + sig_ru_coh ** 2)
    sig_tot_cell = np.sqrt(sig_svsn_bz ** 2 + sig_zpu ** 2 + sig_ru_cell ** 2)
    print(f"  Total SOMPZ (coherent RU):    {np.round(sig_tot_coh, 4)}  (DES T2: {DES_T2['sompz']['sigma']})", flush=True)
    print(f"  Total SOMPZ (per-cell RU):    {np.round(sig_tot_cell, 4)}  (DES T2: {DES_T2['sompz']['sigma']})", flush=True)

    # ------------------------------------------------------------------
    # 6. WL-modes compression via narcissus.redshift.calibration.{fit_nz_modes,cosmic_shear_metric}
    # ------------------------------------------------------------------
    print("\n=== WL-modes compression via narcissus.redshift.calibration.fit_nz_modes ===", flush=True)
    ell = np.geomspace(30.0, 2000.0, 25)
    f_sky = 4031.0 / 41252.96
    # Effective galaxy number density per bin (Yin+25 §3.1: total ~8.22 arcmin^-2, roughly equal per bin)
    bin_counts = grids["bin_counts"].astype(np.float64)
    n_gal_arcmin2 = 8.22 * (bin_counts / bin_counts.sum())

    # 6a. On DES Y6 published ensemble (4,000 draws from desy6_source_redshift.h5, rebinned to dz=0.02 for speed)
    pub_draws = pub["nz_draws_4k"].astype(np.float64)  # (4000, 4, 300)
    z_m = z_mid.reshape(150, 2).mean(axis=1)
    pub_draws_150 = pub_draws.reshape(pub_draws.shape[0], 4, 150, 2).mean(axis=3)
    cls_pub = rz.cosmic_shear_cls(cosmo, z_m, pub_draws_150.mean(axis=0), ell)
    cov_pub = rz.gaussian_shear_covariance(cls_pub, ell, f_sky, n_gal_arcmin2, sigma_e=0.29)
    metric_pub = rz.cosmic_shear_metric(cosmo, z_m, ell, cov_pub)
    modes_pub = rz.fit_nz_modes(z_m, pub_draws_150, metric_pub, threshold=0.01)
    ev_pub = np.asarray(modes_pub.eigenvalues)
    cum_pub = np.cumsum(ev_pub) / np.sum(ev_pub)
    print(f"  Published DES Y6 ensemble: n_modes(99% chi2)={modes_pub.n_modes}, "
          f"total E[dchi2]={np.sum(ev_pub):.2f}, top-10 cum={np.round(cum_pub[:10], 4)}", flush=True)

    # 6b. On our rebuilt joint ensemble (combine 3sDir SVSN + ZPU + RU_cell draws on dz=0.05 grid -> 60 bins)
    rng_ens = np.random.default_rng(404)
    n_ens = 2000
    # Combine deltas around each component's mean: n_draw = n_fid + d_svsn + d_zpu + d_ru
    base_60 = nz_ours_desbin.reshape(4, 60, 5).mean(axis=2)
    d_sv = nz_3s_sv_bz - nz_3s_sv_bz.mean(axis=0, keepdims=True)
    zp_60 = nz_zp_draws.reshape(n_zp, 4, 60, 5).mean(axis=3)
    d_zp = zp_60 - zp_60.mean(axis=0, keepdims=True)
    ru_60 = nz_ru_cell.reshape(n_ru, 4, 60, 5).mean(axis=3)
    d_ru = ru_60 - ru_60.mean(axis=0, keepdims=True)
    joint_ens = (
        base_60[None, :, :]
        + d_sv[:n_ens]
        + d_zp[rng_ens.integers(0, n_zp, size=n_ens)]
        + d_ru[rng_ens.integers(0, n_ru, size=n_ens)]
    )
    joint_ens = np.maximum(joint_ens, 0.0)
    joint_ens /= (np.sum(joint_ens, axis=-1, keepdims=True) * 0.05)

    cls_ours = rz.cosmic_shear_cls(cosmo, z_mid_sv, joint_ens.mean(axis=0), ell)
    cov_ours = rz.gaussian_shear_covariance(cls_ours, ell, f_sky, n_gal_arcmin2, sigma_e=0.29)
    metric_ours = rz.cosmic_shear_metric(cosmo, z_mid_sv, ell, cov_ours)
    modes_ours = rz.fit_nz_modes(z_mid_sv, joint_ens, metric_ours, threshold=0.01)
    ev_ours = np.asarray(modes_ours.eigenvalues)
    cum_ours = np.cumsum(ev_ours) / np.sum(ev_ours)
    print(f"  Rebuilt SOMPZ ensemble:    n_modes(99% chi2)={modes_ours.n_modes}, "
          f"total E[dchi2]={np.sum(ev_ours):.2f}, top-10 cum={np.round(cum_ours[:10], 4)}", flush=True)

    # ------------------------------------------------------------------
    # 7. Save JSON summary
    # ------------------------------------------------------------------
    results = {
        "counts": {
            "clean_deep_y3": int(len(deep["id"])),
            "detected_deep": int(n_det_deep),
            "balrog_detections": int(len(bal_det_idx)),
            "wide_galaxies": int(bin_counts.sum()),
            "wide_bin_counts": bin_counts.astype(int).tolist(),
            "redshift_sample_total": int(n_z_obj),
            "redshift_sample_spec": int(z_is_spec.sum()),
            "redshift_sample_c2020": int((~z_is_spec).sum()),
            "redshift_sample_paus_fallback": int((~z_is_spec & z_flag_paus).sum()),
            "spec_cosmos_overlap": int(len(sc_idx)),
        },
        "wide_som": {
            "des_rec_cell_match": float(wcw_ours_data["des_rec_cell_match"]),
            "des_rec_bin_match": float(wcw_ours_data["des_rec_bin_match"]),
            "own_bin_agreement_with_des": own_bin_agreement,
            "empty_deep_cell_frac": empty_frac_ours.tolist(),
            "twosom_calibrate_parity": twosom_calibrate_parity,
        },
        "mean_z": {
            "ours_des_bins": mean_ours_desbin.tolist(),
            "ours_des_rec_wide": mean_des_rec.tolist(),
            "ours_own_bins": mean_ours_ownbin.tolist(),
            "des_t2_sompz": DES_T2["sompz"]["mean"].tolist(),
            "des_t2_sompz_sigma": DES_T2["sompz"]["sigma"].tolist(),
            "des_t2_sn": DES_T2["sn"]["mean"].tolist(),
            "des_published_final": pub_mean_z.tolist(),
            "des_published_final_sigma": pub_sigma_z.tolist(),
            "diff_vs_t2_sompz_sigma_des_bins": ((mean_ours_desbin - DES_T2["sompz"]["mean"]) / DES_T2["sompz"]["sigma"]).tolist(),
            "diff_vs_t2_sompz_sigma_des_rec": ((mean_des_rec - DES_T2["sompz"]["mean"]) / DES_T2["sompz"]["sigma"]).tolist(),
            "diff_vs_t2_sompz_sigma_own_bins": ((mean_ours_ownbin - DES_T2["sompz"]["mean"]) / DES_T2["sompz"]["sigma"]).tolist(),
        },
        "shape": {
            "tv_distance_dz005_vs_published": tv_005.tolist(),
            "mean_z_lt_1p5_ours": mean_lt15_ours.tolist(),
            "mean_z_lt_1p5_pub": mean_lt15_pub.tolist(),
            "pileup_mass_z299_ours": pileup_ours.tolist(),
            "pileup_mass_z299_pub": pileup_pub.tolist(),
        },
        "ablations": ablations,
        "uncertainty": {
            "superphenotype_overlap": float(sup_overlap),
            "sigma_sn_3sdir": sig_sn.tolist(),
            "sigma_sn_3sdir_neff": sig_sn_neff.tolist(),
            "sigma_svsn_3sdir_b1": sig_svsn_b1.tolist(),
            "sigma_svsn_3sdir_bz": sig_svsn_bz.tolist(),
            "sigma_svsn_3sdir_neff": sig_svsn_neff.tolist(),
            "median_neff_over_nraw": float(np.median(eff_scale[n_raw_c > 0])),
            "sigma_zpu": sig_zpu.tolist(),
            "sigma_ru_coherent": sig_ru_coh.tolist(),
            "sigma_ru_per_cell": sig_ru_cell.tolist(),
            "sigma_total_coherent": sig_tot_coh.tolist(),
            "sigma_total_per_cell": sig_tot_cell.tolist(),
            "des_t2_sn": DES_T2["sn"]["sigma"].tolist(),
            "des_t2_svsn": DES_T2["svsn"]["sigma"].tolist(),
            "des_t2_zpu_quad": DES_SIGMA_COMP["zpu"].tolist(),
            "des_t2_ru_quad": DES_SIGMA_COMP["ru"].tolist(),
            "des_t2_sompz": DES_T2["sompz"]["sigma"].tolist(),
            "des_t2_final": DES_T2["final_modes"]["sigma"].tolist(),
        },
        "wl_modes": {
            "published_n_modes_99": int(modes_pub.n_modes),
            "published_total_dchi2": float(np.sum(ev_pub)),
            "published_eigenvalues_top12": ev_pub[:12].tolist(),
            "rebuilt_n_modes_99": int(modes_ours.n_modes),
            "rebuilt_total_dchi2": float(np.sum(ev_ours)),
            "rebuilt_eigenvalues_top12": ev_ours[:12].tolist(),
        },
        "elapsed_seconds": time.perf_counter() - t_all,
    }
    res_path = RESULTS_DIR / "desy6_validation.json"
    res_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {res_path}", flush=True)

    # ------------------------------------------------------------------
    # 8. Figures (one per comparison, in docs/assets/narcissus.mplstyle)
    # ------------------------------------------------------------------
    colors = ["#008c99", "#d2691e", "#3f4a9a", "#b0850a"]

    # Figure 1: Full n(z) per tomographic bin vs published DES Y6
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.2), sharex=True, sharey=True)
    for b, ax in enumerate(axes.flat):
        ax.fill_between(z_mid, pub_nz_p025[b], pub_nz_p975[b], color="#9aa4b2", alpha=0.22, label="DES public 95%" if b == 0 else None)
        ax.fill_between(z_mid, pub_nz_p16[b], pub_nz_p84[b], color="#5b6470", alpha=0.30, label="DES public 68%" if b == 0 else None)
        ax.plot(z_mid, pub_nz_mean[b], color="#0c121b", lw=1.4, label="DES public final (SOMPZ+WZ+BL)" if b == 0 else None)
        ax.plot(z_mid, nz_ours_desbin[b], color=colors[0], lw=1.5, label="narcissus SOMPZ (DES wide bins)" if b == 0 else None)
        ax.plot(z_mid, nz_ours_ownbin[b], color=colors[1], lw=1.2, ls="--", label="narcissus SOMPZ (own wide bins)" if b == 0 else None)

        ax.axvline(DES_T2["sompz"]["mean"][b], color="#0c121b", ls=":", lw=1.0, alpha=0.8)
        ax.axvline(mean_ours_desbin[b], color=colors[0], ls=":", lw=1.1)
        dz_sig = (mean_ours_desbin[b] - DES_T2["sompz"]["mean"][b]) / DES_T2["sompz"]["sigma"][b]
        ax.set_title(
            f"Bin {b+1}: $\\langle z \\rangle = {mean_ours_desbin[b]:.3f}$ "
            f"(DES T2: ${DES_T2['sompz']['mean'][b]:.3f} \\pm {DES_T2['sompz']['sigma'][b]:.3f}$, {dz_sig:+.2f}$\\sigma$)",
            fontsize=9.2,
        )
        ax.set_xlim(0.0, 2.2)
        ax.set_ylim(0.0, 3.2)
    axes[1, 0].set_xlabel("Redshift $z$")
    axes[1, 1].set_xlabel("Redshift $z$")
    axes[0, 0].set_ylabel("$n(z)$")
    axes[1, 0].set_ylabel("$n(z)$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03), fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "desy6_nz_comparison.png")
    plt.close(fig)

    # Figure 2: Single-ingredient ablations (which ingredient moves <z> most)
    abl_order = [
        "Drop w and R (Balrog + wide)",
        "Drop shear weight w (Balrog only)",
        "Drop 1/N_inj weight",
        "Drop response R (Balrog + wide)",
        "Drop response R (Balrog only)",
        "Own wide-cell bin assignment",
        "Spectra only (no COSMOS2020)",
        "No bin-conditioning p(z|c)",
        "DES recovered wide SOM",
        "Deep SOM seed 1",
        "Y6 deep griz + Y3 uJHKs",
        "COSMOS field redshifts only",
        "No spectra (COSMOS2020 only)",
        "COSMOS2020 point z (no p(z))",
        "Fill empty deep cells (NN)",
        "N_inj in joint mask only",
        "N_inj in mask + good zp",
        "Unweighted R grid",
    ]
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 5.6), sharey=True)
    y_pos = np.arange(len(abl_order))
    for b, ax in enumerate(axes):
        sig_b = DES_T2["sompz"]["sigma"][b]
        ax.axvspan(-sig_b, sig_b, color="#e4e1d8", alpha=0.75, zorder=0)
        ax.axvline(0.0, color="#0c121b", lw=0.8)
        vals = [ablations[k]["delta_from_fid"][b] for k in abl_order]
        bar_c = [colors[1] if abs(v) > sig_b else colors[0] for v in vals]
        ax.barh(y_pos, vals, height=0.62, color=bar_c, alpha=0.9, zorder=2)
        ax.set_title(f"Bin {b+1} ($\\sigma_{{\\rm T2}}={sig_b:.3f}$)", fontsize=9.5)
        ax.set_xlabel("$\\Delta \\langle z \\rangle$")
        lim = max(0.068, 1.15 * max(abs(v) for v in vals))
        ax.set_xlim(-lim, lim)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(abl_order, fontsize=8.5)
    axes[0].invert_yaxis()
    fig.suptitle("Single-ingredient shifts relative to fiducial narcissus SOMPZ (shaded: DES Table 2 ±1σ)",
                 x=0.02, ha="left", fontsize=10.5, y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "desy6_ablations.png")
    plt.close(fig)

    # Figure 3: Uncertainty budget comparison (narcissus vs DES Table 2)
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 4.0), sharey=True)
    comp_labels = ["SN\n($N_{\\rm eff}$)", "SVSN\n($N_{\\rm eff}$)", "ZPU", "RU\n(coh.)", "RU\n(cell)", "Total\n(cell)"]
    x_c = np.arange(len(comp_labels))
    w_bar = 0.36
    for b, ax in enumerate(axes):
        ours_vals = [sig_sn_neff[b], sig_svsn_neff[b], sig_zpu[b], sig_ru_coh[b], sig_ru_cell[b], sig_tot_cell[b]]
        des_vals = [
            DES_T2["sn"]["sigma"][b],
            DES_T2["svsn"]["sigma"][b],
            DES_SIGMA_COMP["zpu"][b],
            DES_SIGMA_COMP["ru"][b],
            DES_SIGMA_COMP["ru"][b],
            DES_T2["sompz"]["sigma"][b],
        ]
        ax.bar(x_c - w_bar / 2, ours_vals, width=w_bar, color=colors[0], label="narcissus" if b == 0 else None)
        ax.bar(x_c + w_bar / 2, des_vals, width=w_bar, color="#5b6470", alpha=0.85, label="DES Table 2" if b == 0 else None)
        ax.set_xticks(x_c)
        ax.set_xticklabels(comp_labels, fontsize=8.0)
        ax.set_title(f"Bin {b+1}", fontsize=9.5)
    axes[0].set_ylabel("$\\sigma_{\\langle z \\rangle}$")
    axes[0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Uncertainty budget per tomographic bin: narcissus against DES Table 2",
                 x=0.02, ha="left", fontsize=10.5, y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "desy6_uncertainty_budget.png")
    plt.close(fig)

    # Figure 4: WL-modes compression (eigenvalue spectrum & leading modes)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9))
    k_pub = np.arange(1, min(16, len(ev_pub) + 1))
    k_our = np.arange(1, min(16, len(ev_ours) + 1))
    ax1.plot(k_pub, 1.0 - cum_pub[:len(k_pub)], "o-", color="#0c121b",
             label=f"DES public ensemble ({modes_pub.n_modes} modes at 1%)")
    ax1.plot(k_our, 1.0 - cum_ours[:len(k_our)], "s--", color=colors[0],
             label=f"narcissus rebuilt ({modes_ours.n_modes} modes at 1%)")
    ax1.axhline(0.01, color=colors[1], ls=":", lw=1.1, label="1% discarded $\\Delta\\chi^2$ threshold")
    ax1.set_yscale("log")
    ax1.set_ylim(1e-4, 1.1)
    ax1.set_xlabel("Number of WL-modes kept")
    ax1.set_ylabel("Fraction of expected $\\Delta\\chi^2$ discarded")
    ax1.set_title("Cosmic-shear Fisher compression")
    ax1.legend(loc="lower left", fontsize=8.2)

    dec_pub = np.asarray(modes_pub.decoder)
    for b in range(4):
        ax2.plot(z_m, dec_pub[0, b], color=colors[b], lw=1.4, label=f"Bin {b+1}")
    ax2.axhline(0.0, color="#5b6470", lw=0.7)
    ax2.set_xlim(0.0, 2.2)
    ax2.set_ylim(-0.105, 0.125)
    ax2.set_xlabel("Redshift $z$")
    ax2.set_ylabel("Mode 1 decoder $\\delta n(z)$")
    ax2.set_title("Leading cosmic-shear WL-mode (DES public ensemble)")
    ax2.legend(loc="upper right", fontsize=8.2, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "desy6_wl_modes.png")
    plt.close(fig)

    print(f"All figures written to {FIGURES_DIR} in {time.perf_counter()-t_all:.1f}s total", flush=True)


if __name__ == "__main__":
    main()
