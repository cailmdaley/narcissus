"""Validation suite for `narcissus.measure.blending` and redshift-sliced `narcissus.images.sampling`.

Runs four checks and writes `validation/results/blending_validation.json` and
`docs/figures/blending_validation.png`:
  1. Direct numerical parity against `CosmoStat/sp_validation` (`feat/blending-joint-m-nz`,
     `sp_validation.zslice_blending`) on identical multi-tile catalogues (both the
     jackknife `N_gamma` estimator and the MacCrann+22 smooth kernel fitter vs `emcee`).
  2. Recovery of a known UNIONS-like 4-bin x 5-slice injected blending response on
     synthetic 25-tile `MatchedTable` catalogues, plus a 20-realisation jackknife pull check.
  3. Z-slice position-shear and star-invariance verification of `sampling.make_zslice_arms`
     against GalSim `CelestialCoord` gnomonic projection.
  4. Empirical `1 / sqrt(N_tiles)` error scaling across 10..100 synthetic tiles and
     tile-count forecasts anchored to the 25-tile UNIONS pilot (`skills_2-zslice25`).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.contracts import (
    CatalogMetadata,
    EllipticityType,
    MatchedTable,
    ObjectType,
    Reddening,
    Spin2Convention,
)
from narcissus.images.sampling import (
    assign_shear_slices,
    make_zslice_arms,
    sample_tile_balrog,
)
from narcissus.measure import blending
from narcissus.survey.surveys.unions_tiles import (
    Q_MAX,
    Q_MIN,
    SERSIC_N_MAX,
    SERSIC_N_MIN,
    GalaxyParentPool,
    StarParentPool,
    TanWcs,
    TileGeometry,
)

ROOT = Path(__file__).resolve().parents[1]
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
PLOTS_DIR = ROOT / "docs" / "figures"
RESULTS_DIR = ROOT / "validation" / "results"

# Published 25-tile UNIONS pilot (`skills_2-zslice25`, Route 2a SOM blended, Nibi)
# Recorded in pando/unions/shapes/blending-joint-m-nz/tapestry.html.
UNIONS_PILOT25 = {
    "n_tiles": 25,
    "z_slices": [list(s) for s in blending.UNIONS_Z_SLICES],
    "non_tomo_m": -0.0110,
    "non_tomo_m_err": 0.0028,
    "non_tomo_closure_sigma": -1.07,
    "bin_n_sel": [25457, 35121, 34357, 78132],
    "bin_m_const": [0.0021, -0.0110, -0.0215, -0.0123],
    "bin_m_const_err": [0.0078, 0.0062, 0.0055, 0.0051],
    "bin_m_fit": [0.0021, -0.0155, -0.0166, -0.0141],
    "bin_m_fit_err": [0.0075, 0.0050, 0.0045, 0.0045],
    "bin_dz_fit": [0.0194, 0.0030, -0.0009, -0.0029],
    "bin_dz_fit_err": [0.0047, 0.0024, 0.0032, 0.0036],
}


def _unions_like_nz_phot(z: np.ndarray, *, bimodal_bin1: bool = False) -> np.ndarray:
    """Smooth 4-bin UNIONS-like photometric n(z) curves on `z` (normalized to 1)."""
    # Smooth unimodal curves matching UNIONS v2 tomographic means (0.293, 0.456, 0.609, 0.916).
    specs = [
        (2.4, 0.24, 1.8),
        (4.0, 0.41, 2.4),
        (5.0, 0.56, 2.6),
        (5.5, 0.87, 2.5),
    ]
    curves = []
    for idx, (a, b, c) in enumerate(specs):
        base = (np.maximum(z, 0.0) ** a) * np.exp(-((np.maximum(z, 0.0) / b) ** c))
        base /= np.trapezoid(base, z)
        if bimodal_bin1 and idx == 0:
            tail = np.exp(-0.5 * ((z - 1.35) / 0.35) ** 2)
            tail /= np.trapezoid(tail, z)
            base = 0.982 * base + 0.018 * tail
            base /= np.trapezoid(base, z)
        curves.append(base)
    return np.stack(curves, axis=0)


def _highz_background_template(z: np.ndarray) -> np.ndarray:
    """Normalized high-z background blending template G(z) for Bin 1 (MacCrann+22 Eq. 20)."""
    g = np.exp(-0.5 * ((z - 1.45) / 0.35) ** 2)
    return g / np.trapezoid(g, z)


def _inject_blending_truth(
    z: np.ndarray,
    nz_phot: np.ndarray,
    z_slices: list[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct known ground-truth `(nz_gamma, nz_eff, N_gamma, m_true, dz_true, g_tpl)`.

    Calibrated to the UNIONS 25-tile pilot's physical scale:
    - Bin 1: high-z background blending tail `g_0 G(z)` (MacCrann+22 Eq. 20) giving
      `m_1 = +2.1e-3` and `Delta z_bar_1 = +0.0194`.
    - Bins 2-4: multiplicative bias `m = (-11.0, -21.5, -12.3)e-3` and small shifts
      `Delta z_bar = (+0.0030, -0.0009, -0.0029)`.
    """
    m_targets = np.array([0.0021, -0.0110, -0.0215, -0.0123])
    dz_targets = np.array([0.0194, 0.0030, -0.0009, -0.0029])
    g_tpl = _highz_background_template(z)

    nz_gamma = np.empty_like(nz_phot)
    nz_eff = np.empty_like(nz_phot)
    n_gamma = np.empty((len(nz_phot), len(z_slices)), dtype=np.float64)
    m_true = np.empty(len(nz_phot), dtype=np.float64)
    dz_true = np.empty(len(nz_phot), dtype=np.float64)

    for b in range(len(nz_phot)):
        if b == 0:
            # Exact additive high-z background blend: (1 + a_0) n_phot + g_0 G(z)
            zbar_p = float(np.trapezoid(z * nz_phot[0], z))
            zbar_g = float(np.trapezoid(z * g_tpl, z))
            # Choose g_0 so dz = g_0 * (zbar_g - zbar_p) / (1 + m_1) = +0.0194
            g0 = dz_targets[0] * (1.0 + m_targets[0]) / (zbar_g - zbar_p)
            a0 = m_targets[0] - g0
            nz_g = (1.0 + a0) * nz_phot[0] + g0 * g_tpl
        else:
            shifted = np.interp(z - dz_targets[b], z, nz_phot[b], left=0.0, right=0.0)
            shifted /= np.trapezoid(shifted, z)
            nz_g = (1.0 + m_targets[b]) * shifted
        norm = float(np.trapezoid(nz_g, z))
        nz_gamma[b] = nz_g
        nz_eff[b] = nz_g / norm
        n_gamma[b] = blending._integrate_slices(z, nz_g, z_slices)
        m_true[b] = norm - 1.0
        dz_true[b] = float(
            np.trapezoid(z * nz_eff[b], z) - np.trapezoid(z * nz_phot[b], z)
        )
    return nz_gamma, nz_eff, n_gamma, m_true, dz_true, g_tpl


def _sample_from_pdf(rng: np.random.Generator, z: np.ndarray, pdf: np.ndarray, size: int) -> np.ndarray:
    cdf = np.cumsum(0.5 * (pdf[:-1] + pdf[1:]) * np.diff(z))
    cdf = np.concatenate(([0.0], cdf / cdf[-1]))
    return np.interp(rng.random(size), cdf, z)


def _simulate_matched_campaign(
    n_tiles: int,
    n_per_bin_tile: np.ndarray,
    z_grid: np.ndarray,
    nz_phot: np.ndarray,
    n_gamma_true: np.ndarray,
    z_slices: list[tuple[float, float]],
    *,
    g_in: float = 0.025,
    r_true: float = 0.84,
    sigma_e_shared: float = 0.26,
    sigma_e_arm: float = 0.036,
    seed: int = 100,
) -> dict[str, MatchedTable]:
    """Generate a synthetic 15-arm `MatchedTable` campaign (noshear + 4 const + 10 minus-bg slices)."""
    meta = CatalogMetadata(
        spin2=Spin2Convention.IAU,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=Reddening.EXTINCTED,
        bands=("cfis_megacam_r",),
    )
    n_bins = len(n_per_bin_tile)
    n_slices = len(z_slices)
    rng_shared = np.random.default_rng(seed)

    tile_ids_all = []
    bins_all = []
    z_all = []
    e1_int_all = []
    e2_int_all = []
    w_all = []
    r11_all = []
    r22_all = []
    for t in range(n_tiles):
        for b in range(n_bins):
            nb = int(n_per_bin_tile[b])
            tile_ids_all.append(np.full(nb, t, dtype=np.int64))
            bins_all.append(np.full(nb, b, dtype=np.int16))
            z_all.append(_sample_from_pdf(rng_shared, z_grid, nz_phot[b], nb).astype(np.float32))
            e1_int_all.append(rng_shared.normal(0.0, sigma_e_shared, size=nb))
            e2_int_all.append(rng_shared.normal(0.0, sigma_e_shared, size=nb))
            w_all.append(rng_shared.uniform(0.6, 1.4, size=nb).astype(np.float32))
            r11_all.append(
                np.clip(rng_shared.normal(r_true, 0.05, size=nb), 0.3, 1.3).astype(np.float32)
            )
            r22_all.append(
                np.clip(rng_shared.normal(r_true, 0.05, size=nb), 0.3, 1.3).astype(np.float32)
            )

    tile_col = np.concatenate(tile_ids_all)
    bin_col = np.concatenate(bins_all)
    z_col = np.concatenate(z_all)
    e1_int = np.concatenate(e1_int_all)
    e2_int = np.concatenate(e2_int_all)
    w_col = np.concatenate(w_all)
    r11_col = np.concatenate(r11_all)
    r22_col = np.concatenate(r22_all)
    n_tot = len(tile_col)
    oids = np.arange(1, n_tot + 1, dtype=np.int64)

    base_cols = {
        "object_id": oids,
        "meas_id": oids,
        "detected": np.ones(n_tot, dtype=np.bool_),
        "injected": np.ones(n_tot, dtype=np.bool_),
        "injection_flag": np.zeros(n_tot, dtype=np.uint32),
        "match_sep": np.zeros(n_tot, dtype=np.float32),
        "is_good_match": np.ones(n_tot, dtype=np.bool_),
        "is_nearest_neighbor": np.ones(n_tot, dtype=np.bool_),
        "is_unique_truth_entry": np.ones(n_tot, dtype=np.bool_),
        "group_id": np.full(n_tot, -1, dtype=np.int64),
        "n_input_group": np.ones(n_tot, dtype=np.int32),
        "n_detec_group": np.ones(n_tot, dtype=np.int32),
        "blend_flag": np.zeros(n_tot, dtype=np.uint8),
        "tile_id": tile_col,
        "tomo_bin": bin_col,
        "z_true": z_col,
        "weight": w_col,
        "r11": r11_col,
        "r22": r22_col,
        "flags": np.zeros(n_tot, dtype=np.int32),
    }

    ones = np.ones(n_slices)
    zeros = np.zeros(n_slices)
    arm_shears: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "noshear": (zeros, zeros),
        "1p": (+g_in * ones, zeros),
        "1m": (-g_in * ones, zeros),
        "2p": (zeros, +g_in * ones),
        "2m": (zeros, -g_in * ones),
    }
    for a in range(n_slices):
        sh = -g_in * ones
        sh[a] = +g_in
        arm_shears[f"1p_z{a}"] = (sh, zeros)
        arm_shears[f"2p_z{a}"] = (zeros, sh)

    arms: dict[str, MatchedTable] = {}
    for arm_idx, (name, (s1, s2)) in enumerate(arm_shears.items()):
        rng_arm = np.random.default_rng(seed * 100 + arm_idx + 1)
        g_eff_1 = n_gamma_true @ s1
        g_eff_2 = n_gamma_true @ s2
        # Per-object shear response r11 * g_eff + independent arm-level blending/measurement scatter.
        e1 = (
            e1_int + r11_col * g_eff_1[bin_col] + rng_arm.normal(0.0, sigma_e_arm, size=n_tot)
        ).astype(np.float32)
        e2 = (
            e2_int + r22_col * g_eff_2[bin_col] + rng_arm.normal(0.0, sigma_e_arm, size=n_tot)
        ).astype(np.float32)
        cols = dict(base_cols, e1=e1, e2=e2)
        arms[name] = MatchedTable.from_arrays(cols, metadata=meta)
    return arms


def check_sp_validation_parity() -> dict:
    """Direct value-for-value comparison against `CosmoStat/sp_validation` `zslice_blending.py`."""
    scratch = Path(os.environ.get("SCRATCH", "/scratch/cdaley"))
    sp_src = scratch / "ref_blending" / "sp_validation" / "src"
    emcee_pkg = scratch / "ref_blending" / "emcee_pkg"
    if not sp_src.is_dir():
        return {"skipped": True, "reason": f"{sp_src} not found"}

    sys.path.insert(0, str(sp_src))
    if emcee_pkg.is_dir():
        sys.path.insert(0, str(emcee_pkg))

    from sp_validation import response as sp_resp
    from sp_validation import zslice_blending as sp_zb

    z_slices = list(blending.UNIONS_Z_SLICES)
    z_grid = np.linspace(0.0, 3.0, 301)
    nz_phot = _unions_like_nz_phot(z_grid)
    _, _, n_gamma_true, _, _, _ = _inject_blending_truth(z_grid, nz_phot, z_slices)

    n_tiles = 12
    g_in = 0.025
    step = 0.01
    arms = _simulate_matched_campaign(
        n_tiles=n_tiles,
        n_per_bin_tile=np.array([600, 700, 700, 900]),
        z_grid=z_grid,
        nz_phot=nz_phot,
        n_gamma_true=n_gamma_true,
        z_slices=z_slices,
        g_in=g_in,
        sigma_e_arm=0.02,
        seed=303,
    )

    # Run narcissus.measure.blending on MatchedTables (with uniform weights matching unit_table in sp_validation)
    t0 = time.perf_counter()
    cal = blending.calibrate_blending(
        arms,
        z_slices,
        z_grid,
        g_in=g_in,
        background="minus",
        weight_col="no_weight",  # force unit weights to match sp_validation unit_table
        n_samples=6000,
        seed=42,
    )
    t_narcissus = time.perf_counter() - t0

    # Convert the exact same MatchedTable rows into sp_validation NGMIX dicts with zero selection response
    cuts = sp_resp.Cuts(10.0, 500.0, 0.707, 9.0, False)
    edges = sp_resp.table_edges(cuts, num_bins=5)
    tab = sp_resp.unit_table(edges)
    labels = np.arange(n_tiles)

    def to_sp_sums(tbl: MatchedTable, bin_val: int):
        sel = tbl["tomo_bin"] == bin_val
        e1 = tbl["e1"][sel].astype(np.float64)
        e2 = tbl["e2"][sel].astype(np.float64)
        r11 = tbl["r11"][sel].astype(np.float64)
        r22 = tbl["r22"][sel].astype(np.float64)
        tiles = tbl["tile_id"][sel]
        n = len(e1)
        rows = {}
        for suffix, (dg1, dg2) in [
            ("NOSHEAR", (0.0, 0.0)),
            ("1P", (step, 0.0)),
            ("1M", (-step, 0.0)),
            ("2P", (0.0, step)),
            ("2M", (0.0, -step)),
        ]:
            rows[f"NGMIX_G1_{suffix}"] = e1 + r11 * dg1
            rows[f"NGMIX_G2_{suffix}"] = e2 + r22 * dg2
            rows[f"NGMIX_FLUX_{suffix}"] = np.full(n, 50.0)
            rows[f"NGMIX_FLUX_ERR_{suffix}"] = np.ones(n)
            rows[f"NGMIX_T_{suffix}"] = np.full(n, 2.0)
            rows[f"NGMIX_T_PSF_RECONV_{suffix}"] = np.ones(n)
            rows[f"NGMIX_FLAGS_{suffix}"] = np.zeros(n, dtype=np.int32)
        return sp_resp.accumulate(rows, cuts, edges, groups=tiles, labels=labels, step=step)

    max_rbar_diff = 0.0
    max_ngamma_diff = 0.0
    max_closure_diff = 0.0
    max_cov_diff = 0.0
    max_mcal_ng_diff = 0.0
    max_mcal_nz_diff = 0.0
    max_theta_map_diff = 0.0
    max_m_fit_diff = 0.0
    max_m_err_diff = 0.0
    max_dz_fit_diff = 0.0
    max_dz_err_diff = 0.0

    t1 = time.perf_counter()
    for b in range(4):
        s_1p, s_1m = to_sp_sums(arms["1p"], b), to_sp_sums(arms["1m"], b)
        s_2p, s_2m = to_sp_sums(arms["2p"], b), to_sp_sums(arms["2m"], b)
        sl_1 = [(to_sp_sums(arms[f"1p_z{a}"], b), s_1m) for a in range(len(z_slices))]
        sl_2 = [(to_sp_sums(arms[f"2p_z{a}"], b), s_2m) for a in range(len(z_slices))]
        sp_jk = sp_zb.ngamma_jackknife(
            {0: (s_1p, s_1m), 1: (s_2p, s_2m)},
            {0: sl_1, 1: sl_2},
            g_in,
            tab,
        )
        max_rbar_diff = max(max_rbar_diff, abs(cal.response.R_bar[b] - sp_jk["estimate"]["R_bar"]))
        max_ngamma_diff = max(
            max_ngamma_diff, float(np.max(np.abs(cal.response.N_gamma[b] - sp_jk["estimate"]["N_gamma"])))
        )
        max_closure_diff = max(
            max_closure_diff,
            abs(cal.response.closure[b] - sp_jk["estimate"]["closure_residual"]),
        )
        max_cov_diff = max(max_cov_diff, float(np.max(np.abs(cal.response.cov[b] - sp_jk["cov"]))))

        # Baseline N_gamma^{mcal} and nz_mcal parity
        ns = arms["noshear"]
        in_b = ns["tomo_bin"] == b
        r_trace = 0.5 * (ns["r11"][in_b].astype(np.float64) + ns["r22"][in_b].astype(np.float64))
        sp_pred = sp_zb.ngamma_mcal_prediction(
            ns["z_true"][in_b].astype(np.float64),
            np.ones(int(np.sum(in_b))),
            r_trace,
            z_slices,
            z_grid=z_grid,
        )
        max_mcal_ng_diff = max(
            max_mcal_ng_diff, float(np.max(np.abs(cal.N_gamma_phot[b] - sp_pred["N_gamma_mcal"])))
        )
        max_mcal_nz_diff = max(
            max_mcal_nz_diff, float(np.max(np.abs(cal.nz_phot[b] - sp_pred["nz_mcal"])))
        )

        # Smooth kernel fit parity (exact linear-Gaussian GLS vs emcee MCMC)
        sp_fit = sp_zb.fit_ngamma_model(
            z_grid,
            sp_pred["nz_mcal"],
            z_slices,
            sp_jk["estimate"]["R_bar"],
            sp_jk["estimate"]["N_gamma"],
            sp_jk["cov"],
            n_walkers=16,
            n_steps=4000,
            burn_in=1000,
            thin=4,
            seed=42 + b,
        )
        nf = cal.fits[b]
        max_theta_map_diff = max(
            max_theta_map_diff, float(np.max(np.abs(nf.theta_map - sp_fit["theta_map"])))
        )
        max_m_fit_diff = max(max_m_fit_diff, abs(nf.m - sp_fit["m_mean"]))
        max_m_err_diff = max(max_m_err_diff, abs(nf.m_err - sp_fit["m_std"]))
        max_dz_fit_diff = max(max_dz_fit_diff, abs(nf.dz - sp_fit["dz_mean"]))
        max_dz_err_diff = max(max_dz_err_diff, abs(nf.dz_err - sp_fit["dz_std"]))
    t_sp = time.perf_counter() - t1

    return {
        "skipped": False,
        "n_tiles": n_tiles,
        "max_R_bar_abs_diff": max_rbar_diff,
        "max_N_gamma_abs_diff": max_ngamma_diff,
        "max_closure_abs_diff": max_closure_diff,
        "max_cov_abs_diff": max_cov_diff,
        "max_N_gamma_mcal_abs_diff": max_mcal_ng_diff,
        "max_nz_mcal_abs_diff": max_mcal_nz_diff,
        "max_theta_map_abs_diff": max_theta_map_diff,
        "max_m_fit_diff_vs_emcee": max_m_fit_diff,
        "max_m_err_diff_vs_emcee": max_m_err_diff,
        "max_dz_fit_diff_vs_emcee": max_dz_fit_diff,
        "max_dz_err_diff_vs_emcee": max_dz_err_diff,
        "wall_narcissus_s": t_narcissus,
        "wall_sp_validation_emcee_s": t_sp,
    }


def check_synthetic_recovery_and_pulls() -> tuple[dict, dict]:
    """25-tile UNIONS-like injected recovery + 20-realisation jackknife pull calibration."""
    z_slices = list(blending.UNIONS_Z_SLICES)
    z_grid = np.linspace(0.0, 3.0, 301)
    nz_phot = _unions_like_nz_phot(z_grid)
    nz_gamma_true, nz_eff_true, n_gamma_true, m_true, dz_true, g_tpl = _inject_blending_truth(
        z_grid, nz_phot, z_slices
    )
    n_gamma_phot_true = np.stack(
        [blending._integrate_slices(z_grid, nz_phot[b], z_slices) for b in range(4)], axis=0
    )
    g_templates = [g_tpl, None, None, None]

    # Match UNIONS 25-tile pilot per-tile selected counts: (25.5k, 35.1k, 34.4k, 78.1k) / 25
    n_per_bin_tile = np.array([1018, 1405, 1374, 3125])
    arms_25 = _simulate_matched_campaign(
        n_tiles=25,
        n_per_bin_tile=n_per_bin_tile,
        z_grid=z_grid,
        nz_phot=nz_phot,
        n_gamma_true=n_gamma_true,
        z_slices=z_slices,
        g_in=0.025,
        sigma_e_arm=0.036,
        seed=2026,
    )
    cal = blending.calibrate_blending(
        arms_25,
        z_slices,
        z_grid,
        g_in=0.025,
        background="minus",
        g_template=g_templates,
        n_samples=8000,
        seed=42,
    )
    resp = cal.response

    ng_pulls = (resp.N_gamma - n_gamma_true) / resp.N_gamma_err
    m_fit_pulls = (cal.m - m_true) / cal.m_err
    dz_fit_pulls = (cal.dz - dz_true) / cal.dz_err
    closure_pulls = resp.closure / resp.closure_err

    # 20-realisation Monte Carlo pull check on 16 tiles
    mc_m_pulls = []
    mc_m_fit_pulls = []
    mc_ng_pulls = []
    mc_cl_pulls = []
    mc_dz_pulls = []
    for rep in range(20):
        arms_mc = _simulate_matched_campaign(
            n_tiles=16,
            n_per_bin_tile=np.array([400, 500, 500, 800]),
            z_grid=z_grid,
            nz_phot=nz_phot,
            n_gamma_true=n_gamma_true,
            z_slices=z_slices,
            g_in=0.025,
            sigma_e_arm=0.036,
            seed=9000 + rep,
        )
        c_mc = blending.calibrate_blending(
            arms_mc,
            z_slices,
            z_grid,
            g_in=0.025,
            background="minus",
            g_template=g_templates,
            n_samples=2000,
            seed=rep,
        )
        r_mc = c_mc.response
        mc_m_pulls.append((r_mc.m - m_true) / r_mc.R_bar_err)
        mc_m_fit_pulls.append((c_mc.m - m_true) / c_mc.m_err)
        mc_ng_pulls.append(((r_mc.N_gamma - n_gamma_true) / r_mc.N_gamma_err).ravel())
        mc_cl_pulls.append(r_mc.closure / r_mc.closure_err)
        mc_dz_pulls.append((c_mc.dz - dz_true) / c_mc.dz_err)

    mc_m_pulls = np.concatenate(mc_m_pulls)
    mc_m_fit_pulls = np.concatenate(mc_m_fit_pulls)
    mc_ng_pulls = np.concatenate(mc_ng_pulls)
    mc_cl_pulls = np.concatenate(mc_cl_pulls)
    mc_dz_pulls = np.concatenate(mc_dz_pulls)

    # Diagnostic: 2-param unimodal basis vs 3-param additive G(z) on a bimodal Bin-1 n_phot(z)
    nz_bimodal = _unions_like_nz_phot(z_grid, bimodal_bin1=True)[0]
    dz_bimodal_inj = 0.0194
    nz_shifted = np.interp(z_grid - dz_bimodal_inj, z_grid, nz_bimodal, left=0.0, right=0.0)
    nz_shifted /= np.trapezoid(nz_shifted, z_grid)
    ng_bimodal = blending._integrate_slices(z_grid, nz_shifted, z_slices)
    cov_diag = np.diag([0.005**2] + [0.004**2] * len(z_slices))
    fit_2par = blending.fit_blending_kernel(
        z_grid, nz_bimodal, z_slices, ng_bimodal, cov_diag, r_bar=1.0, n_samples=4000, seed=7
    )
    g_tail = np.exp(-0.5 * ((z_grid - 1.35) / 0.35) ** 2)
    g_tail /= np.trapezoid(g_tail, z_grid)
    fit_3par = blending.fit_blending_kernel(
        z_grid, nz_bimodal, z_slices, ng_bimodal, cov_diag, r_bar=1.0, g_template=g_tail, n_samples=4000, seed=7
    )

    summary = {
        "n_tiles": 25,
        "n_per_bin_total": (25 * n_per_bin_tile).tolist(),
        "m_injected": m_true.tolist(),
        "m_const_recovered": resp.m.tolist(),
        "m_const_err": resp.R_bar_err.tolist(),
        "m_fit_recovered": cal.m.tolist(),
        "m_fit_err": cal.m_err.tolist(),
        "dz_injected": dz_true.tolist(),
        "dz_fit_recovered": cal.dz.tolist(),
        "dz_fit_err": cal.dz_err.tolist(),
        "closure_residual": resp.closure.tolist(),
        "closure_err": resp.closure_err.tolist(),
        "closure_sigma": closure_pulls.tolist(),
        "fit_chi2": [f.chi2 for f in cal.fits],
        "fit_dof": [f.dof for f in cal.fits],
        "max_abs_ngamma_pull": float(np.max(np.abs(ng_pulls))),
        "max_abs_m_fit_pull": float(np.max(np.abs(m_fit_pulls))),
        "max_abs_dz_fit_pull": float(np.max(np.abs(dz_fit_pulls))),
        "mc_pull_check": {
            "n_realisations": 20,
            "n_tiles": 16,
            "N_gamma_pull_mean": float(np.mean(mc_ng_pulls)),
            "N_gamma_pull_std": float(np.std(mc_ng_pulls, ddof=1)),
            "m_const_pull_mean": float(np.mean(mc_m_pulls)),
            "m_const_pull_std": float(np.std(mc_m_pulls, ddof=1)),
            "m_fit_pull_mean": float(np.mean(mc_m_fit_pulls)),
            "m_fit_pull_std": float(np.std(mc_m_fit_pulls, ddof=1)),
            "closure_pull_mean": float(np.mean(mc_cl_pulls)),
            "closure_pull_std": float(np.std(mc_cl_pulls, ddof=1)),
            "dz_fit_pull_mean": float(np.mean(mc_dz_pulls)),
            "dz_fit_pull_std": float(np.std(mc_dz_pulls, ddof=1)),
        },
        "bimodal_tail_diagnostic": {
            "dz_injected": dz_bimodal_inj,
            "dz_2param_unimodal": fit_2par.dz,
            "dz_2param_bias": fit_2par.dz - dz_bimodal_inj,
            "dz_3param_with_G": fit_3par.dz,
            "dz_3param_bias": fit_3par.dz - dz_bimodal_inj,
        },
    }
    plot_data = {
        "z_grid": z_grid,
        "z_slices": z_slices,
        "nz_phot": nz_phot,
        "nz_eff_true": nz_eff_true,
        "n_gamma_true": n_gamma_true,
        "n_gamma_phot_true": n_gamma_phot_true,
        "m_true": m_true,
        "dz_true": dz_true,
        "cal": cal,
    }
    return summary, plot_data


def check_sampling_zslice() -> dict:
    """Verify `sampling.make_zslice_arms` against GalSim gnomonic projection and star invariance."""
    import galsim

    naxis = 4000
    scale_deg = 0.185768447408928 / 3600.0
    wcs = TanWcs(
        crval1=150.83395654,
        crval2=33.0,
        crpix1=0.5 * naxis,
        crpix2=0.5 * naxis,
        cd1_1=-scale_deg,
        cd1_2=0.0,
        cd2_1=0.0,
        cd2_2=scale_deg,
    )
    ra_c, dec_c = wcs.pixel_to_sky(0.5 * (naxis - 1), 0.5 * (naxis - 1))
    tile = TileGeometry(
        tile_id="253.246",
        naxis1=naxis,
        naxis2=naxis,
        wcs=wcs,
        pixel_scale=wcs.pixel_scale_arcsec,
        tangent_center=(float(ra_c), float(dec_c)),
        ra_bounds=(float(ra_c - 0.15), float(ra_c + 0.15)),
        dec_bounds=(float(dec_c - 0.15), float(dec_c + 0.15)),
    )
    rng = np.random.default_rng(7)
    n_gal, n_star = 8000, 1000
    q = np.clip(rng.uniform(0.1, 1.0, size=n_gal), Q_MIN, Q_MAX).astype(np.float32)
    galaxies = GalaxyParentPool(
        parent_id=np.arange(1, n_gal + 1, dtype=np.int64),
        z_true=np.clip(rng.gamma(2.4, 0.35, size=n_gal), 0.02, 2.5).astype(np.float32),
        mag_r=rng.uniform(19.0, 25.0, size=n_gal).astype(np.float32),
        hlr=(rng.lognormal(np.log(0.4), 0.4, size=n_gal) * np.sqrt(q)).astype(np.float32),
        sersic_n=np.clip(rng.uniform(0.5, 5.0, size=n_gal), SERSIC_N_MIN, SERSIC_N_MAX).astype(
            np.float32
        ),
        q=q,
        pa_deg=rng.uniform(0.0, 180.0, size=n_gal).astype(np.float32),
    )
    stars = StarParentPool(
        parent_id=np.arange(1, n_star + 1, dtype=np.int64),
        mag_r=rng.uniform(17.0, 24.5, size=n_star).astype(np.float32),
        pointing_ra=-25.0,
        pointing_dec=-31.0,
        source_file="synthetic",
    )

    base = sample_tile_balrog(tile, galaxies, stars, seed=42)
    g_in = 0.025
    arms = make_zslice_arms(
        base,
        blending.UNIONS_Z_SLICES,
        tangent_center=tile.tangent_center,
        g_in=g_in,
        background="minus",
    )
    is_star = base["object_type"] == int(ObjectType.STAR)
    slices = assign_shear_slices(base, blending.UNIONS_Z_SLICES)

    c0 = galsim.CelestialCoord(ra_c * galsim.degrees, dec_c * galsim.degrees)
    mat_p = galsim.Shear(g1=+g_in, g2=0.0).getMatrix()
    mat_m = galsim.Shear(g1=-g_in, g2=0.0).getMatrix()

    max_pos_err_deg = 0.0
    max_star_shift_deg = 0.0
    arm = arms["1p_z2"]
    max_star_shift_deg = float(
        max(
            np.max(np.abs(arm["ra"][is_star] - base["ra"][is_star])),
            np.max(np.abs(arm["dec"][is_star] - base["dec"][is_star])),
        )
    )
    # Check 20 galaxies inside slice 2 and 20 outside slice 2 against GalSim
    for idx in np.concatenate((np.flatnonzero(slices == 2)[:20], np.flatnonzero(slices == 0)[:20])):
        c = galsim.CelestialCoord(
            float(base["ra"][idx]) * galsim.degrees, float(base["dec"][idx]) * galsim.degrees
        )
        u, v = c0.project(c, projection="gnomonic")
        mat = mat_p if slices[idx] == 2 else mat_m
        u_s, v_s = mat @ np.array([u.rad, v.rad])
        c_s = c0.deproject(u_s * galsim.radians, v_s * galsim.radians, projection="gnomonic")
        max_pos_err_deg = max(
            max_pos_err_deg,
            abs(float(arm["ra"][idx]) - (c_s.ra.deg % 360.0)),
            abs(float(arm["dec"][idx]) - c_s.dec.deg),
        )

    return {
        "n_arms_minus_mode": len(arms),
        "n_objects": len(base),
        "max_pos_err_vs_galsim_deg": max_pos_err_deg,
        "max_star_shift_deg": max_star_shift_deg,
    }


def check_tile_scaling_and_forecast() -> dict:
    """Measure empirical `1 / sqrt(N_tiles)` error scaling and compute UNIONS tile forecasts."""
    z_slices = list(blending.UNIONS_Z_SLICES)
    z_grid = np.linspace(0.0, 3.0, 301)
    nz_phot = _unions_like_nz_phot(z_grid)
    _, _, n_gamma_true, _, _, g_tpl = _inject_blending_truth(z_grid, nz_phot, z_slices)
    g_templates = [g_tpl, None, None, None]
    n_per_bin_tile = np.array([1018, 1405, 1374, 3125])

    tile_counts = [10, 25, 50, 100]
    emp_m_err = []
    emp_dz_err = []
    for nt in tile_counts:
        arms = _simulate_matched_campaign(
            n_tiles=nt,
            n_per_bin_tile=n_per_bin_tile,
            z_grid=z_grid,
            nz_phot=nz_phot,
            n_gamma_true=n_gamma_true,
            z_slices=z_slices,
            g_in=0.025,
            sigma_e_arm=0.036,
            seed=4000 + nt,
        )
        cal = blending.calibrate_blending(
            arms,
            z_slices,
            z_grid,
            g_in=0.025,
            background="minus",
            g_template=g_templates,
            n_samples=4000,
            seed=42,
        )
        emp_m_err.append(cal.m_err.tolist())
        emp_dz_err.append(cal.dz_err.tolist())

    # Forecast tile counts anchored to the 25-tile UNIONS pilot (`skills_2-zslice25`).
    targets_m = [0.005, 0.003, 0.002, 0.001]
    targets_dz = [0.005, 0.003, 0.002, 0.001]
    n_ref = UNIONS_PILOT25["n_tiles"]
    sig_m_bins = np.array(UNIONS_PILOT25["bin_m_fit_err"])
    sig_dz_bins = np.array(UNIONS_PILOT25["bin_dz_fit_err"])

    forecast_m = {}
    for tm in targets_m:
        per_bin = blending.tiles_required(sig_m_bins, n_ref, tm)
        non_tomo = blending.tiles_required(UNIONS_PILOT25["non_tomo_m_err"], n_ref, tm)
        forecast_m[f"{tm:.3f}"] = {
            "non_tomo_tiles": float(non_tomo),
            "per_bin_tiles": [float(v) for v in per_bin],
            "worst_bin_tiles": float(np.max(per_bin)),
        }

    forecast_dz = {}
    for tdz in targets_dz:
        per_bin = blending.tiles_required(sig_dz_bins, n_ref, tdz)
        forecast_dz[f"{tdz:.3f}"] = {
            "per_bin_tiles": [float(v) for v in per_bin],
            "worst_bin_tiles": float(np.max(per_bin)),
        }

    return {
        "empirical_tile_counts": tile_counts,
        "empirical_m_err": emp_m_err,
        "empirical_dz_err": emp_dz_err,
        "pilot25_anchor": UNIONS_PILOT25,
        "forecast_tiles_for_sigma_m": forecast_m,
        "forecast_tiles_for_sigma_dz": forecast_dz,
    }


def make_figure(plot_data: dict, scaling: dict) -> None:
    """Plot synthetic recovery, effective n(z), parameter recovery, and tile-count scaling."""
    cal: blending.BlendingCalibration = plot_data["cal"]
    z = plot_data["z_grid"]
    z_slices = plot_data["z_slices"]
    z_mid = np.array([0.5 * (lo + hi) for lo, hi in z_slices])
    delta_true = plot_data["n_gamma_true"] - plot_data["n_gamma_phot_true"]
    resp = cal.response

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))

    # Panel A: Delta N_gamma^alpha for Bins 1 and 3 (highest dz shift & largest negative m)
    ax = axes[0, 0]
    ax.axhline(0.0, color="#5b6470", lw=0.8, ls="--")
    for idx, (b, label) in enumerate([(0, "Bin 1 ($\\Delta\\bar{z} = +0.019$)"), (2, "Bin 3 ($m = -0.022$)")]):
        c = f"C{idx}"
        offset = (-0.03 if idx == 0 else 0.03)
        ax.errorbar(
            z_mid + offset,
            cal.delta_N_gamma[b],
            yerr=resp.N_gamma_err[b],
            fmt="o",
            color=c,
            label=f"{label}: recovered",
        )
        ax.plot(z_mid + offset, delta_true[b], ls=":", marker="s", ms=4, mfc="white", color=c, label=f"{label}: injected")
        fit_delta = cal.fits[b].pred_map[1:] - cal.N_gamma_phot[b]
        ax.plot(z_mid + offset, fit_delta, ls="-", color=c, alpha=0.8)
    ax.set_xlabel("True-redshift slice centre $z_\\alpha$")
    ax.set_ylabel("$\\Delta N_\\gamma^\\alpha = N_\\gamma^\\alpha - N_\\gamma^{\\alpha,\\mathrm{mcal}}$")
    ax.set_title("Slice shear response excess (25 tiles)")
    ax.legend(ncol=1, loc="lower right")

    # Panel B: Photometric vs effective n(z) for all 4 bins
    ax = axes[0, 1]
    for b in range(4):
        c = f"C{b}"
        ax.plot(z, cal.nz_phot[b], ls="--", color=c, alpha=0.55)
        ax.plot(z, cal.nz_eff[b], ls="-", color=c, label=f"Bin {b + 1}")
        ax.plot(z, plot_data["nz_eff_true"][b], ls=":", color=c, alpha=0.9)
    ax.set_xlim(0.0, 2.0)
    ax.set_xlabel("Redshift $z$")
    ax.set_ylabel("$n(z)$")
    ax.set_title("Photometric (dashed) vs effective $n_{\\rm eff}(z)$ (solid)")
    ax.legend(loc="upper right")

    # Panel C: Injected vs recovered (m, Delta z_bar) per bin
    ax = axes[1, 0]
    x = np.arange(1, 5)
    ax.axhline(0.0, color="#5b6470", lw=0.8, ls="--")
    ax.errorbar(
        x - 0.14,
        cal.m * 1e3,
        yerr=cal.m_err * 1e3,
        fmt="o",
        color="C0",
        label="Recovered fit $m_i$",
    )
    ax.scatter(x - 0.14, plot_data["m_true"] * 1e3, marker="x", s=55, color="C0", zorder=5, label="Injected $m_i$")
    ax.errorbar(
        x + 0.14,
        cal.dz * 1e3,
        yerr=cal.dz_err * 1e3,
        fmt="s",
        color="C1",
        label="Recovered $\\Delta\\bar{z}_i$",
    )
    ax.scatter(x + 0.14, plot_data["dz_true"] * 1e3, marker="x", s=55, color="C1", zorder=5, label="Injected $\\Delta\\bar{z}_i$")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Bin {i}" for i in x])
    ax.set_ylabel("Bias ($\\times 10^{-3}$)")
    ax.set_title("Joint $(m_i, \\Delta\\bar{z}_i)$ recovery on 25 synthetic tiles")
    ax.legend(ncol=2, loc="upper right")

    # Panel D: Tile-count scaling (empirical synthetic + UNIONS pilot25 Bin 1 anchor)
    ax = axes[1, 1]
    nt = np.array(scaling["empirical_tile_counts"], dtype=float)
    emp_m_b1 = np.array(scaling["empirical_m_err"])[:, 0] * 1e3
    emp_dz_b1 = np.array(scaling["empirical_dz_err"])[:, 0] * 1e3
    nt_grid = np.geomspace(8.0, 1500.0, 200)

    ax.loglog(nt, emp_m_b1, "o", color="C0", label="Synthetic Bin 1 $\\sigma_m$")
    ax.loglog(nt, emp_dz_b1, "s", color="C1", label="Synthetic Bin 1 $\\sigma_{\\Delta\\bar{z}}$")
    ax.loglog(
        nt_grid,
        UNIONS_PILOT25["bin_m_fit_err"][0] * 1e3 * np.sqrt(25.0 / nt_grid),
        "-",
        color="C0",
        label="UNIONS pilot Bin 1 $\\sigma_m \\propto N^{-1/2}$",
    )
    ax.loglog(
        nt_grid,
        UNIONS_PILOT25["bin_dz_fit_err"][0] * 1e3 * np.sqrt(25.0 / nt_grid),
        "--",
        color="C1",
        label="UNIONS pilot Bin 1 $\\sigma_{\\Delta\\bar{z}} \\propto N^{-1/2}$",
    )
    ax.loglog(
        nt_grid,
        UNIONS_PILOT25["non_tomo_m_err"] * 1e3 * np.sqrt(25.0 / nt_grid),
        ":",
        color="C2",
        label="UNIONS pilot non-tomo $\\sigma_m$",
    )
    ax.axhline(2.0, color="#5b6470", lw=0.8, ls="-.")
    ax.set_xlabel("Number of tiles $N_{\\rm tiles}$")
    ax.set_ylabel("Uncertainty ($\\times 10^{-3}$)")
    ax.set_title("Precision scaling with tile count")
    ax.legend(loc="lower left")

    fig.tight_layout()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS_DIR / "blending_validation.png")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    print("1/4 Checking numerical parity against CosmoStat/sp_validation...")
    parity = check_sp_validation_parity()
    print("    parity:", json.dumps(parity, indent=2))

    print("2/4 Running 25-tile synthetic recovery and 20-realisation jackknife pull check...")
    recovery, plot_data = check_synthetic_recovery_and_pulls()
    print("    recovery max pulls:", recovery["max_abs_ngamma_pull"], recovery["max_abs_m_fit_pull"], recovery["max_abs_dz_fit_pull"])
    print("    mc pull check:", json.dumps(recovery["mc_pull_check"], indent=2))

    print("3/4 Checking z-slice sampling against GalSim...")
    sampling_check = check_sampling_zslice()
    print("    sampling:", json.dumps(sampling_check, indent=2))

    print("4/4 Measuring tile-count scaling and UNIONS precision forecasts...")
    scaling = check_tile_scaling_and_forecast()

    make_figure(plot_data, scaling)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = {
        "sp_validation_parity": parity,
        "synthetic_recovery": recovery,
        "sampling_zslice": sampling_check,
        "tile_scaling": scaling,
        "wall_total_s": time.perf_counter() - t0,
    }
    out_path = RESULTS_DIR / "blending_validation.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {out_path} and {PLOTS_DIR / 'blending_validation.png'} in {results['wall_total_s']:.1f}s")


if __name__ == "__main__":
    main()
