"""Validation suite for `narcissus.redshift.calibration`.

Checks every part of `narcissus.redshift.calibration` against established reference codes
and closed-form expectations, using a clustered multi-band mock built from
`narcissus.cosmology.theory` and `narcissus.fields.lognormal`:

  1. Single-SOM Euclidean training, assignment, Ward grouping, gold selection,
     and weighted n(z) against `CosmoStat/sp_validation` (`src/sp_validation/nz/calibration.py`).
  2. Noise-aware `AsinhMetric` distances, BMU assignment, Gaussian `fuzzy_prob`,
     and two-SOM transfer matrix against `AndresaCampos/sompz_y6` (`NoiseSOM.py`,
     `functions_sompz.py`).
  3. Differentiable soft assignment (Euclidean, asinh, `fuzzy_prob`) zero-point
     Jacobians against central finite differences.
  4. Clustered lightcone mock (`narcissus.cosmology.theory` + `narcissus.fields.lognormal`) with
     known truth per colour cell: 1-SOM and 2-SOM recovery (weighted vs unweighted),
     empirical patch sample variance vs `sample_variance_lambda`, and 3sDir ensemble
     mean/variance against exact closed-form Dirichlet moments.
  5. Cosmic-shear `C_ell` against CAMB, exact JAX `jvp` vs finite differences,
     and WL-mode compression against `CosmoStat/sp_validation` (`modes.py`).
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import camb
import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology import theory
from narcissus.fields import lognormal, sht
from narcissus.redshift import calibration as rz

ROOT = Path(__file__).resolve().parents[1]
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
FIGURES_DIR = ROOT / "docs" / "figures"
RESULTS_DIR = ROOT / "validation" / "results"

REF_ROOT = Path(os.environ.get("REDSHIFT_REF_ROOT", "/scratch/cdaley/redshift-scope-repos"))
SP_NZ_DIR = REF_ROOT / "sp_validation" / "src" / "sp_validation" / "nz"
SOMPZ_DIR = REF_ROOT / "sompz_y6" / "sompz"


# ---------------------------------------------------------------------------
# Reference code loaders (no extra dependencies beyond numpy/scipy)
# ---------------------------------------------------------------------------


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_sompz_oracles():
    """Load verbatim `AsinhMetric`, `NoiseSOM`, and `calculate_pcchat` from `sompz_y6`."""
    ns_noise: dict = {"np": np}
    tree_noise = ast.parse((SOMPZ_DIR / "NoiseSOM.py").read_text())
    wanted_noise = {"NoiseSOM", "AsinhMetric", "LinearMetric", "hFunc"}
    selected = [n for n in tree_noise.body if isinstance(n, ast.ClassDef) and n.name in wanted_noise]
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOMPZ_DIR / "NoiseSOM.py"), "exec"), ns_noise)

    ns_func: dict = {"np": np}
    tree_func = ast.parse((SOMPZ_DIR / "functions_sompz.py").read_text())
    wanted_func = {"calculate_pcchat"}
    selected_f = [n for n in tree_func.body if isinstance(n, ast.FunctionDef) and n.name in wanted_func]
    exec(
        compile(ast.Module(body=selected_f, type_ignores=[]), str(SOMPZ_DIR / "functions_sompz.py"), "exec"),
        ns_func,
    )
    return ns_noise["NoiseSOM"], ns_noise["AsinhMetric"], ns_func["calculate_pcchat"]


def _analytic_3sdir_moments(counts_cz, superphenotypes, lambda_z, deep_counts_T=None, lambda_bar=None):
    """Exact closed-form mean and variance of f_z and f_cz under 3sDir."""
    m_cz = np.asarray(counts_cz, dtype=np.float64)
    sup = np.asarray(superphenotypes, dtype=np.int32)
    lam_z = np.asarray(lambda_z, dtype=np.float64)
    n_t = int(sup.max()) + 1
    n_z = m_cz.shape[1]

    m_tz = np.zeros((n_t, n_z), dtype=np.float64)
    np.add.at(m_tz, sup, m_cz)
    m_t_z = m_tz.sum(axis=1)
    m_t1 = m_t_z if deep_counts_T is None else np.asarray(deep_counts_T, dtype=np.float64)
    m_z = m_cz.sum(axis=0)
    lam_bar = float((lam_z * m_z).sum() / m_z.sum()) if lambda_bar is None else float(lambda_bar)
    lam_t = np.where(m_t_z > 0, (m_tz @ lam_z) / np.where(m_t_z > 0, m_t_z, 1.0), 1.0)

    a0 = m_t1.sum() / lam_bar
    p_t = m_t1 / m_t1.sum()
    p_z_t = np.divide(m_tz, m_t_z[:, None], out=np.zeros_like(m_tz), where=m_t_z[:, None] > 0)
    a_t = m_t_z / lam_t

    mean_fz = p_t @ p_z_t
    var_step1 = ((p_t[:, None] * (p_z_t**2)).sum(axis=0) - mean_fz**2) / (a0 + 1.0)
    e_ft2 = p_t * (a0 * p_t + 1.0) / (a0 + 1.0)
    var_z_t = p_z_t * (1.0 - p_z_t) / (a_t[:, None] + 1.0)
    var_fz = var_step1 + (e_ft2[:, None] * var_z_t).sum(axis=0)

    p_c_z = np.divide(m_cz, m_z[None, :], out=np.zeros_like(m_cz), where=m_z[None, :] > 0)
    mean_fcz = p_c_z * mean_fz[None, :]
    var_c_z = p_c_z * (1.0 - p_c_z) / (m_z[None, :] + 1.0)
    var_fcz = (p_c_z**2) * var_fz[None, :] + (mean_fz[None, :] ** 2 + var_fz[None, :]) * var_c_z
    return mean_fz, var_fz, mean_fcz, var_fcz


# ---------------------------------------------------------------------------
# 1. Check against CosmoStat/sp_validation (SOM + direct calibration)
# ---------------------------------------------------------------------------


def validate_against_sp_validation(sp_cal) -> dict:
    rng = np.random.default_rng(101)

    # Synthetic 5-band ugriz magnitudes driven by latent redshift + SED type
    n_cal, n_src = 3000, 20000
    z_cal = rng.uniform(0.08, 1.35, size=n_cal)
    sed_cal = rng.normal(0, 1, size=n_cal)
    mag_cal = np.column_stack([
        22.0 + 1.8 * z_cal + 0.6 * sed_cal + rng.normal(0, 0.12, n_cal),
        21.2 + 1.4 * z_cal + 0.3 * sed_cal + rng.normal(0, 0.08, n_cal),
        20.6 + 1.1 * z_cal + 0.0 * sed_cal + rng.normal(0, 0.06, n_cal),
        20.1 + 0.8 * z_cal - 0.2 * sed_cal + rng.normal(0, 0.06, n_cal),
        19.8 + 0.6 * z_cal - 0.35 * sed_cal + rng.normal(0, 0.08, n_cal),
    ])

    z_src = rng.uniform(0.08, 1.35, size=n_src)
    sed_src = rng.normal(0, 1, size=n_src)
    mag_src = np.column_stack([
        22.0 + 1.8 * z_src + 0.6 * sed_src + rng.normal(0, 0.12, n_src),
        21.2 + 1.4 * z_src + 0.3 * sed_src + rng.normal(0, 0.08, n_src),
        20.6 + 1.1 * z_src + 0.0 * sed_src + rng.normal(0, 0.06, n_src),
        20.1 + 0.8 * z_src - 0.2 * sed_src + rng.normal(0, 0.06, n_src),
        19.8 + 0.6 * z_src - 0.35 * sed_src + rng.normal(0, 0.08, n_src),
    ])

    # Exact parity on Euclidean SOM training given identical starting code
    x_cal = sp_cal.features(mag_cal)
    center, scale = x_cal.mean(0), x_cal.std(0)
    x_std = (x_cal - center) / scale
    side, epochs = 15, 30

    # Reproduce sp_validation's exact PCA + jitter initial code
    _, s, v = np.linalg.svd(x_std, full_matrices=False)
    grid = np.stack(
        np.meshgrid(np.linspace(-2, 2, side), np.linspace(-2, 2, side)), axis=-1
    ).reshape(-1, 2)
    init_code = grid @ (v[:2] * s[:2, None] / np.sqrt(len(x_std)))
    init_code = init_code + np.random.default_rng(42).normal(0, 0.001, init_code.shape)

    sp_model = sp_cal.train(mag_cal, side=side, epochs=epochs, seed=42, workers=1)
    jax_som = rz.train_som(
        x_cal, (side, side), metric="euclidean", epochs=epochs,
        standardize=True, wrap=False, init=init_code,
    )

    code_max_diff = float(np.max(np.abs(np.asarray(jax_som.code) - sp_model["code"])))
    sp_dist, sp_cell = sp_cal.assign(mag_src, sp_model, workers=1)
    jax_cell, jax_dsq = rz.assign_som(jax_som, sp_cal.features(mag_src))
    assign_match = float(np.mean(np.asarray(jax_cell) == sp_cell))
    dist_max_diff = float(np.max(np.abs(np.sqrt(np.asarray(jax_dsq)) - sp_dist)))

    # Ward grouping, gold selection, deposit, direct_calibrate
    n_groups = 40
    sp_group_map = sp_cal.group_cells(sp_model, n_groups=n_groups)
    jax_group_map = rz.group_som_cells(jax_som, n_groups=n_groups)
    group_match = float(np.mean(jax_group_map == sp_group_map))

    # Build BPZ photo-z with a small outlier subset so gold QC exercises rejection
    cal_photoz = np.clip(z_cal + rng.normal(0, 0.05, n_cal), 0.05, 1.45)
    src_photoz = np.clip(z_src + rng.normal(0, 0.05, n_src), 0.05, 1.45)
    src_weight = rng.uniform(0.3, 2.5, size=n_src)
    edges = np.array([0.1, 0.45, 0.75, 1.05, 1.35])
    n_bins = len(edges) - 1
    z_grid = np.linspace(0.0, 2.0, 201)

    _, sp_cal_cell = sp_cal.assign(mag_cal, sp_model, workers=1)
    cal_group = sp_group_map[sp_cal_cell]
    src_group = sp_group_map[sp_cell]
    # Corrupt one group's spec-z so gold selection rejects it
    corrupt_g = int(cal_group[0])
    z_cal_qc = z_cal.copy()
    z_cal_qc[cal_group == corrupt_g] = np.clip(z_cal_qc[cal_group == corrupt_g] + 0.6, 0.05, 1.95)

    prelim = np.full(n_src, -1, dtype=np.int32)
    in_range = (src_photoz >= edges[0]) & (src_photoz < edges[-1])
    prelim[in_range] = np.searchsorted(edges, src_photoz[in_range], side="right") - 1
    cal_bins = np.full(n_cal, -1, dtype=np.int32)
    c_in = (cal_photoz >= edges[0]) & (cal_photoz < edges[-1])
    cal_bins[c_in] = np.searchsorted(edges, cal_photoz[c_in], side="right") - 1

    sp_thresh = sp_cal.gold_threshold(z_cal_qc, cal_photoz)
    jax_thresh = rz.gold_threshold(z_cal_qc, cal_photoz)
    sp_res = sp_cal.calibrate(
        prelim, src_group, src_weight, src_photoz,
        z_cal_qc, cal_photoz, cal_group, edges, n_groups, z_grid,
        threshold=sp_thresh,
    )
    jax_res = rz.direct_calibrate(
        src_group, prelim, src_weight, z_cal_qc, cal_group,
        n_bins, n_groups, z_grid,
        source_photoz=src_photoz, cal_bins=cal_bins, threshold=jax_thresh,
    )

    return {
        "som_code_max_abs_diff": code_max_diff,
        "som_assign_match_fraction": assign_match,
        "som_distance_max_abs_diff": dist_max_diff,
        "ward_group_match_fraction": group_match,
        "gold_threshold_abs_diff": abs(jax_thresh - sp_thresh),
        "gold_mask_exact_match": bool(np.array_equal(np.asarray(jax_res.gold), sp_res["gold"])),
        "nz_max_abs_diff": float(np.max(np.abs(np.asarray(jax_res.nz) - sp_res["bin_hists"]))),
        "cal_weights_max_abs_diff": float(np.max(np.abs(np.asarray(jax_res.cal_weights) - sp_res["cal_weights"]))),
        "mean_z_max_abs_diff": float(
            np.max(np.abs(np.asarray(jax_res.mean_z) - np.array([b["mean"] for b in sp_res["bins"]])))
        ),
        "gold_fraction_max_abs_diff": float(
            np.max(np.abs(np.asarray(jax_res.gold_fraction) - np.array([b["gold_fraction"] for b in sp_res["bins"]])))
        ),
    }


# ---------------------------------------------------------------------------
# 2. Check against AndresaCampos/sompz_y6 (NoiseSOM, AsinhMetric, fuzzyProb, pcchat)
# ---------------------------------------------------------------------------


def validate_against_sompz_y6() -> dict:
    NoiseSOM, AsinhMetric, calculate_pcchat = _load_sompz_oracles()
    rng = np.random.default_rng(202)

    n_cells = 16 * 16
    n_bands = 4
    n_obj = 500
    cells = np.exp(rng.uniform(1.0, 6.0, size=(n_cells, n_bands)))
    fluxes = np.exp(rng.uniform(1.0, 6.0, size=(n_obj, n_bands)))
    errors = 0.05 * fluxes + 1.5
    # Add negative fluxes and very high S/N objects
    fluxes[:20, 0] = rng.uniform(-5.0, -0.1, size=20)
    fluxes[20:30, 2] = 2000.0
    errors[20:30, 2] = 1.0

    ref_metric = AsinhMetric(lnScaleSigma=0.4, lnScaleStep=0.02, maxSigma=3.0)
    ref_som = NoiseSOM(ref_metric, None, None, None, shape=(16, 16), initialize=cells)
    ref_dsq = ref_metric(cells, fluxes, errors).T  # (n_obj, n_cells)
    jax_dsq = np.asarray(rz.asinh_distance_sq(cells, fluxes, errors, ln_scale_sigma=0.4, ln_scale_step=0.02, max_sigma=3.0))

    dsq_max_abs = float(np.max(np.abs(jax_dsq - ref_dsq)))
    dsq_max_rel = float(np.max(np.abs(jax_dsq - ref_dsq) / np.maximum(np.abs(ref_dsq), 1e-12)))

    jax_som = rz.SOM(
        code=jnp.asarray(cells), shape=(16, 16),
        center=jnp.zeros(n_bands), scale=jnp.ones(n_bands), metric="asinh",
    )
    jax_bmu, jax_best = rz.assign_som(jax_som, fluxes, errors=errors, batch_size=64)
    ref_bmu = np.argmin(ref_dsq, axis=1)
    bmu_match = float(np.mean(np.asarray(jax_bmu) == ref_bmu))

    # fuzzyProb comparison (both marginalised and maxScale)
    inv_vars = 1.0 / (errors * errors)
    ref_fp = ref_som.fuzzyProb(fluxes, inv_vars, maxScale=False).T
    jax_fp = np.asarray(rz.fuzzy_prob(cells, fluxes, errors, max_scale=False, normalize=False))
    fp_max_abs = float(np.max(np.abs(jax_fp - ref_fp)))
    fp_max_rel = float(np.max(np.abs(jax_fp - ref_fp) / np.maximum(ref_fp, 1e-12)))

    ref_fp_max = ref_som.fuzzyProb(fluxes, inv_vars, maxScale=True).T
    jax_fp_max = np.asarray(rz.fuzzy_prob(cells, fluxes, errors, max_scale=True, normalize=False))
    fp_maxscale_abs = float(np.max(np.abs(jax_fp_max - ref_fp_max)))

    # Transfer matrix pcchat parity
    n_deep, n_wide = 64, 32
    pair_d = rng.integers(0, n_deep, size=10000)
    pair_w = rng.integers(0, n_wide, size=10000)
    pair_wt = rng.uniform(0.1, 3.0, size=10000)
    ref_pcchat = calculate_pcchat(n_deep, n_wide, pair_d, pair_w, pair_wt)
    jax_pcchat = np.asarray(rz.transfer_matrix(pair_d, pair_w, n_deep, n_wide, weights=pair_wt, normalize="wide"))
    pcchat_max_abs = float(np.max(np.abs(jax_pcchat - ref_pcchat)))

    # Two-SOM n(z) parity against explicit sompz_y6 formula
    z_edges = np.linspace(0.0, 2.0, 51)
    dz = np.diff(z_edges)
    deep_c = rng.integers(0, n_deep, size=5000)
    deep_z = rng.uniform(0.05, 1.95, size=5000)
    deep_w = rng.uniform(0.5, 2.0, size=5000)
    # Reference per-cell histograms matching sompz_y6.get_deep_histograms
    ref_hists_deep = np.zeros((n_deep, len(z_edges) - 1))
    for c in range(n_deep):
        m = deep_c == c
        if np.any(m):
            ref_hists_deep[c] = np.histogram(deep_z[m], z_edges, weights=deep_w[m], density=True)[0]
    wide_cell_w = rng.uniform(0.0, 1.0, size=(4, n_wide))
    wide_cell_w /= wide_cell_w.sum(axis=1, keepdims=True)
    ref_nz = np.zeros((4, len(z_edges) - 1))
    for b in range(4):
        w_c = (ref_pcchat * wide_cell_w[b][None, :]).sum(axis=1)
        h = (ref_hists_deep * w_c[:, None]).sum(axis=0)
        ref_nz[b] = h / np.sum(h * dz)

    jax_deep_nz = rz.deep_cell_nz(deep_z, deep_c, n_deep, z_edges=z_edges, weights=deep_w)
    jax_nz = np.asarray(rz.twosom_nz(wide_cell_w, jax_pcchat, jax_deep_nz, z_edges=z_edges))
    twosom_max_abs = float(np.max(np.abs(jax_nz - ref_nz)))

    return {
        "asinh_dsq_max_abs_diff": dsq_max_abs,
        "asinh_dsq_max_rel_diff": dsq_max_rel,
        "asinh_bmu_match_fraction": bmu_match,
        "fuzzy_prob_max_abs_diff": fp_max_abs,
        "fuzzy_prob_max_rel_diff": fp_max_rel,
        "fuzzy_prob_maxscale_max_abs_diff": fp_maxscale_abs,
        "pcchat_max_abs_diff": pcchat_max_abs,
        "twosom_nz_max_abs_diff": twosom_max_abs,
    }


# ---------------------------------------------------------------------------
# 3. Differentiable zero-point Jacobians against central finite differences
# ---------------------------------------------------------------------------


def validate_zeropoint_derivatives() -> dict:
    rng = np.random.default_rng(303)
    n_obj = 300
    n_bands = 4
    z_true = rng.uniform(0.15, 1.35, size=n_obj)
    # Power-law SED fluxes (mag zp=30) with redshift-dependent colours
    mags = np.column_stack([
        22.5 + 1.6 * z_true + rng.normal(0, 0.08, n_obj),
        21.8 + 1.1 * z_true + rng.normal(0, 0.06, n_obj),
        21.3 + 0.7 * z_true + rng.normal(0, 0.06, n_obj),
        21.0 + 0.4 * z_true + rng.normal(0, 0.08, n_obj),
    ])
    fluxes = 10.0 ** (-0.4 * (mags - 30.0))
    errors = 0.06 * fluxes + 15.0
    weights = rng.uniform(0.5, 2.0, size=n_obj)

    som_e = rz.train_som(mags, (5, 5), metric="euclidean", epochs=15, key=jax.random.PRNGKey(5))
    som_a = rz.train_som(fluxes, (5, 5), metric="asinh", errors=errors, epochs=15, key=jax.random.PRNGKey(6))

    # Assign each cell a smooth mean redshift from the objects
    c_e, _ = rz.assign_som(som_e, mags)
    c_a, _ = rz.assign_som(som_a, fluxes, errors=errors)
    z_cell_e = jnp.asarray([z_true[np.asarray(c_e) == c].mean() if np.any(np.asarray(c_e) == c) else 0.7 for c in range(25)])
    z_cell_a = jnp.asarray([z_true[np.asarray(c_a) == c].mean() if np.any(np.asarray(c_a) == c) else 0.7 for c in range(25)])

    m_j = jnp.asarray(mags)
    f_j = jnp.asarray(fluxes)
    e_j = jnp.asarray(errors)
    w_j = jnp.asarray(weights)

    def meanz_euclid(dzp):
        cw = rz.soft_cell_weights(som_e, m_j + dzp[None, :], w_j, temperature=0.5, batch_size=100)
        return jnp.sum(cw * z_cell_e) / jnp.sum(cw)

    def meanz_asinh(dzp):
        fac = 10.0 ** (-0.4 * dzp)
        cw = rz.soft_cell_weights(som_a, f_j * fac[None, :], w_j, errors=e_j, temperature=2.0, batch_size=100)
        return jnp.sum(cw * z_cell_a) / jnp.sum(cw)

    def meanz_fuzzy(dzp):
        fac = 10.0 ** (-0.4 * dzp)
        cw = rz.soft_cell_weights(
            som_a, f_j * fac[None, :], w_j, errors=e_j, use_fuzzy_prob=True, batch_size=100
        )
        return jnp.sum(cw * z_cell_a) / jnp.sum(cw)

    out = {}
    dzp0 = jnp.zeros(n_bands)
    eps = 1e-6
    for label, fn in [("euclidean", meanz_euclid), ("asinh", meanz_asinh), ("fuzzy_prob", meanz_fuzzy)]:
        ad = np.asarray(jax.grad(fn)(dzp0))
        fd = np.array([
            float((fn(dzp0.at[k].set(eps)) - fn(dzp0.at[k].set(-eps))) / (2 * eps))
            for k in range(n_bands)
        ])
        rel = float(np.max(np.abs(ad - fd) / np.maximum(np.abs(fd), 1e-12)))
        out[label] = {
            "ad": ad.tolist(),
            "fd": fd.tolist(),
            "max_rel_diff": rel,
            "max_abs_diff": float(np.max(np.abs(ad - fd))),
        }
    return out


# ---------------------------------------------------------------------------
# 4. Clustered lightcone mock (narcissus) + 2-SOM recovery + 3sDir exact test
# ---------------------------------------------------------------------------


def validate_lightcone_mock_and_3sdir():
    """Build a clustered multi-band mock on a `narcissus` lognormal lightcone."""
    rng = np.random.default_rng(404)
    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)

    # 16 redshift shells z in [0.1, 1.7], dz = 0.10: generate at nside = 128 and average
    # over nside = 16 patches (64 fine pixels per patch, area ~13.4 deg^2 as in Sanchez+2020)
    z_edges_sv = np.linspace(0.1, 1.7, 17)
    z_mid_sv = 0.5 * (z_edges_sv[:-1] + z_edges_sv[1:])
    shells = [
        theory.RadialWindow(
            za=np.linspace(z_edges_sv[k], z_edges_sv[k + 1], 17),
            wa=np.ones(17),
            zeff=float(z_mid_sv[k]),
        )
        for k in range(len(z_mid_sv))
    ]
    nside_fine, nside_patch = 128, 16
    lmax_lc = 2 * nside_fine
    cls_shells = theory.shell_cls(cosmo, shells, lmax=lmax_lc, matter_type="cb")
    n_shells = len(shells)
    n_lat = 2 * sht.nalm(lmax_lc) - (lmax_lc + 1)
    latents = jax.random.normal(jax.random.PRNGKey(404), (n_shells, n_lat))
    deltas_fine = np.asarray(lognormal.lognormal_shells(cls_shells, latents, nside_fine, lmax=lmax_lc, ncorr=3))
    deltas_patch = np.stack([hp.ud_grade(d, nside_patch) for d in deltas_fine], axis=0)
    sv_emp = np.var(deltas_patch, axis=1)
    patch_area_deg2 = 41252.96125 / (12 * nside_patch * nside_patch)
    counts_ref = np.full(n_shells, 2500.0)
    _, sv_th_band = rz.sample_variance_lambda(cosmo, z_edges_sv, patch_area_deg2, counts_ref, lmax=lmax_lc)
    lam_sv_full, sv_th_full = rz.sample_variance_lambda(cosmo, z_edges_sv, patch_area_deg2, counts_ref, lmax=800)

    # ---- Known-truth multi-band mock: 8-band deep + 4-band wide + paired Balrog ----
    n_deep_cells = 16 * 16
    n_wide_cells = 8 * 8
    n_bins = 4
    z_edges = np.linspace(0.0, 2.0, 81)
    z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])
    dz_h = np.diff(z_edges)

    # Generate realistic 8-band deep (ugrizJHK) & 4-band wide (griz) fluxes from (z, rest-frame type)
    def sample_pop(n_gal):
        z = np.clip(rng.gamma(3.0, 0.25, size=n_gal), 0.04, 1.92)
        sed = rng.normal(0.0, 1.0, size=n_gal)  # blue -> red
        m_r = 21.0 + 1.8 * z + 0.5 * rng.normal(size=n_gal)
        # 8 bands: u, g, r, i, z, J, H, K
        mags_8 = np.column_stack([
            m_r + 1.3 + 1.1 * z + 0.55 * sed,
            m_r + 0.6 + 0.65 * z + 0.30 * sed,
            m_r,
            m_r - 0.35 - 0.35 * z - 0.20 * sed,
            m_r - 0.60 - 0.65 * z - 0.35 * sed,
            m_r - 0.90 - 0.95 * z - 0.45 * sed,
            m_r - 1.10 - 1.15 * z - 0.55 * sed,
            m_r - 1.25 - 1.30 * z - 0.60 * sed,
        ])
        flux_true = 10.0 ** (-0.4 * (mags_8 - 30.0))
        return z, flux_true, m_r

    # Deep noise (8 bands) and wide noise (bands 1..4 = g, r, i, z)
    deep_err_floor = np.array([3.0, 2.0, 2.0, 2.5, 4.0, 6.0, 8.0, 10.0])
    wide_err_floor = np.array([22.0, 18.0, 24.0, 42.0])

    def observe_deep(flux_8):
        sig = np.sqrt((0.02 * flux_8) ** 2 + deep_err_floor[None, :] ** 2)
        return flux_8 + rng.normal(0.0, sig), sig

    def observe_wide(flux_8):
        f4 = flux_8[:, 1:5]
        sig = np.sqrt((0.04 * f4) ** 2 + wide_err_floor[None, :] ** 2)
        return f4 + rng.normal(0.0, sig), sig

    # Train deep (8-band, 16x16) and wide (4-band, 8x8) asinh SOMs
    z_tr, f_tr, _ = sample_pop(20_000)
    f_d_tr, e_d_tr = observe_deep(f_tr)
    f_w_tr, e_w_tr = observe_wide(f_tr)

    deep_som = rz.train_som(f_d_tr, (16, 16), metric="asinh", errors=e_d_tr, epochs=20, key=jax.random.PRNGKey(41))
    wide_som = rz.train_som(f_w_tr, (8, 8), metric="asinh", errors=e_w_tr, epochs=20, key=jax.random.PRNGKey(42))

    # Deep calibration sample (40,000 galaxies with known z, overlap weight, and wide-observed bin)
    z_deep, f_deep_true, mr_deep = sample_pop(40_000)
    f_deep_obs, e_deep_obs = observe_deep(f_deep_true)
    deep_cells, _ = rz.assign_som(deep_som, f_deep_obs, errors=e_deep_obs, min_error=0.01)
    # Brightness-dependent shear weight (strong z-dependent weighting!)
    deep_overlap_weights = 1.0 / (1.0 + np.exp((mr_deep - 23.0) / 0.7))

    # Paired Balrog-like sample (80,000 injections) with the same shear-weight law
    z_pair, f_pair_true, mr_pair = sample_pop(80_000)
    f_pd, e_pd = observe_deep(f_pair_true)
    f_pw, e_pw = observe_wide(f_pair_true)
    pair_deep_c, _ = rz.assign_som(deep_som, f_pd, errors=e_pd, min_error=0.01)
    pair_wide_c, _ = rz.assign_som(wide_som, f_pw, errors=e_pw, min_error=0.01)
    pair_weights = 1.0 / (1.0 + np.exp((mr_pair - 23.0) / 0.7))

    # Wide survey catalogue (120,000 galaxies) with the SAME shear-weight law
    z_wide_true, f_wide_true, mr_wide = sample_pop(120_000)
    f_w_obs, e_w_obs = observe_wide(f_wide_true)
    wide_cells, _ = rz.assign_som(wide_som, f_w_obs, errors=e_w_obs, min_error=0.01)
    wide_weights = 1.0 / (1.0 + np.exp((mr_wide - 23.0) / 0.7))

    # Partition wide SOM cells into 4 equal-weight tomographic bins ordered by mean z
    pcchat_init = np.asarray(rz.transfer_matrix(pair_deep_c, pair_wide_c, n_deep_cells, n_wide_cells, weights=pair_weights))
    deep_nz_init = np.asarray(rz.deep_cell_nz(z_deep, deep_cells, n_deep_cells, z_edges=z_edges, weights=deep_overlap_weights))
    deep_mean_z = deep_nz_init @ (z_mid * dz_h)
    wide_cell_mean_z = pcchat_init.T @ deep_mean_z
    order_w = np.argsort(wide_cell_mean_z)
    wc_tot = np.bincount(np.asarray(wide_cells), weights=wide_weights, minlength=n_wide_cells)
    cum_w = np.cumsum(wc_tot[order_w]) / wc_tot.sum()
    wide_cell_to_bin = np.zeros(n_wide_cells, dtype=np.int32)
    for rank, cid in enumerate(order_w):
        wide_cell_to_bin[cid] = min(int(cum_w[rank] * n_bins), n_bins - 1)
    wide_bins = wide_cell_to_bin[np.asarray(wide_cells)]

    # Ground-truth weighted n(z) per tomographic bin
    true_nz = np.zeros((n_bins, len(z_mid)))
    true_mean_z = np.zeros(n_bins)
    for b in range(n_bins):
        m = wide_bins == b
        true_nz[b] = np.histogram(z_wide_true[m], z_edges, weights=wide_weights[m], density=True)[0]
        true_mean_z[b] = np.average(z_wide_true[m], weights=wide_weights[m])

    # Observe deep calibrators at wide noise too (for bin-conditioning and 1-SOM direct calibration)
    f_cal_w, e_cal_w = observe_wide(f_deep_true)
    cal_wide_c, _ = rz.assign_som(wide_som, f_cal_w, errors=e_cal_w, min_error=0.01)
    cal_wide_bins = wide_cell_to_bin[np.asarray(cal_wide_c)]

    # Full weighted + bin-conditioned 2-SOM recovery (DES SOMPZ recipe)
    res_2som = rz.twosom_calibrate(
        wide_cells, wide_bins, pair_deep_c, pair_wide_c, deep_cells, z_deep,
        n_deep_cells, n_wide_cells, n_bins,
        wide_weights=wide_weights, pair_weights=pair_weights,
        deep_weights=deep_overlap_weights, deep_wide_bins=cal_wide_bins, z_edges=z_edges,
    )
    est_mean_2som = np.asarray(res_2som.nz) @ (z_mid * dz_h)

    # Unweighted transfer + unweighted p(z|c) (dropping weights, showing +0.02-0.04 bias)
    res_2som_unw = rz.twosom_calibrate(
        wide_cells, wide_bins, pair_deep_c, pair_wide_c, deep_cells, z_deep,
        n_deep_cells, n_wide_cells, n_bins,
        wide_weights=wide_weights, pair_weights=None, deep_weights=None, z_edges=z_edges,
    )
    est_mean_2som_unw = np.asarray(res_2som_unw.nz) @ (z_mid * dz_h)

    # Direct 1-SOM calibration on wide photometry alone (using wide-observed deep sample as spec-z,
    # carrying the calibrators' own shear/overlap weights just like wide sources)
    res_1som = rz.direct_calibrate(
        wide_cells, wide_bins, wide_weights, z_deep, cal_wide_c,
        n_bins, n_wide_cells, z_mid, cal_bins=cal_wide_bins, cal_weights=deep_overlap_weights,
    )
    est_mean_1som = np.asarray(res_1som.mean_z)

    # ---- 3sDir closed-form variance test with realistic sample variance from narcissus.cosmology.theory ----
    z_edges_3s = np.linspace(0.1, 1.7, 17)
    z_mid_3s = 0.5 * (z_edges_3s[:-1] + z_edges_3s[1:])
    counts_cz = np.zeros((n_deep_cells, len(z_mid_3s)), dtype=np.float64)
    z_bin_d = np.searchsorted(z_edges_3s, z_deep, side="right") - 1
    in_3s = (z_bin_d >= 0) & (z_bin_d < len(z_mid_3s))
    np.add.at(counts_cz, (np.asarray(deep_cells)[in_3s], z_bin_d[in_3s]), 1.0)
    sup = rz.build_superphenotypes(counts_cz, z_mid_3s, n_super=4)
    overlap_metric = rz.superphenotype_overlap(counts_cz, sup)

    counts_z_3s = counts_cz.sum(axis=0)
    lam_sv_3s, sv_3s = rz.sample_variance_lambda(cosmo, z_edges_3s, patch_area_deg2, counts_z_3s, lmax=800)
    lam_sv_np = np.asarray(lam_sv_3s)
    lam_ones = np.ones_like(lam_sv_np)

    n_draws = 20_000
    f_cz_shot = np.asarray(rz.sample_3sdir(counts_cz, sup, lam_ones, jax.random.PRNGKey(51), n_draws=n_draws))
    f_cz_sv = np.asarray(rz.sample_3sdir(counts_cz, sup, lam_sv_np, jax.random.PRNGKey(52), n_draws=n_draws))

    mean_fz_sh, var_fz_sh, _, var_fcz_sh = _analytic_3sdir_moments(counts_cz, sup, lam_ones)
    mean_fz_sv, var_fz_sv, _, var_fcz_sv = _analytic_3sdir_moments(counts_cz, sup, lam_sv_np)

    emp_fz_sh = f_cz_shot.sum(axis=1)
    emp_fz_sv = f_cz_sv.sum(axis=1)

    # Conditional f_{c|z} variance comparison (confirming Step 3 stays pure shot noise!)
    fc_z_sh = f_cz_shot / np.where(emp_fz_sh[:, None, :] > 0, emp_fz_sh[:, None, :], 1.0)
    fc_z_sv = f_cz_sv / np.where(emp_fz_sv[:, None, :] > 0, emp_fz_sv[:, None, :], 1.0)
    pop_mask = counts_cz >= 20
    cond_var_ratio = float(np.median(fc_z_sv.var(axis=0, ddof=1)[pop_mask] / fc_z_sh.var(axis=0, ddof=1)[pop_mask]))

    # Convert 2000 3sDir draws to tomographic n(z) ensemble for WL-modes validation
    nz_ens_3s = np.asarray(rz.twosom_nz_from_fcz(f_cz_sv[:2000], res_2som.p_c_given_b, z_edges=z_edges_3s))

    summary = {
        "lightcone_patch_area_deg2": patch_area_deg2,
        "lightcone_sv_emp_over_theory_median": float(np.median(sv_emp / np.asarray(sv_th_band))),
        "lightcone_sv_emp": sv_emp.tolist(),
        "lightcone_sv_theory_band": np.asarray(sv_th_band).tolist(),
        "lightcone_sv_theory_full": np.asarray(sv_th_full).tolist(),
        "true_mean_z": true_mean_z.tolist(),
        "twosom_weighted_mean_z": est_mean_2som.tolist(),
        "twosom_weighted_delta_mean_z": (est_mean_2som - true_mean_z).tolist(),
        "twosom_unweighted_delta_mean_z": (est_mean_2som_unw - true_mean_z).tolist(),
        "onesom_delta_mean_z": (est_mean_1som - true_mean_z).tolist(),
        "3sdir_superphenotype_overlap": overlap_metric,
        "3sdir_lambda_z": lam_sv_np.tolist(),
        "3sdir_shot_mean_fz_max_abs_err": float(np.max(np.abs(emp_fz_sh.mean(0) - mean_fz_sh))),
        "3sdir_shot_std_fz_max_rel_err": float(
            np.max(np.abs(emp_fz_sh.std(0, ddof=1) - np.sqrt(var_fz_sh)) / np.sqrt(var_fz_sh))
        ),
        "3sdir_sv_mean_fz_max_abs_err": float(np.max(np.abs(emp_fz_sv.mean(0) - mean_fz_sv))),
        "3sdir_sv_std_fz_max_rel_err": float(
            np.max(np.abs(emp_fz_sv.std(0, ddof=1) - np.sqrt(var_fz_sv)) / np.sqrt(var_fz_sv))
        ),
        "3sdir_sv_fcz_std_median_rel_err": float(
            np.median(
                np.abs(f_cz_sv.std(0, ddof=1)[pop_mask] - np.sqrt(var_fcz_sv[pop_mask]))
                / np.sqrt(var_fcz_sv[pop_mask])
            )
        ),
        "3sdir_cond_f_c_given_z_var_ratio_sv_over_shot": cond_var_ratio,
        "3sdir_var_inflation_median": float(np.median(emp_fz_sv.var(0, ddof=1) / emp_fz_sh.var(0, ddof=1))),
    }
    plot_data = {
        "z_mid": z_mid,
        "true_nz": true_nz,
        "twosom_nz": np.asarray(res_2som.nz),
        "twosom_unw_nz": np.asarray(res_2som_unw.nz),
        "z_mid_3s": z_mid_3s,
        "emp_std_sh": emp_fz_sh.std(0, ddof=1),
        "ana_std_sh": np.sqrt(var_fz_sh),
        "emp_std_sv": emp_fz_sv.std(0, ddof=1),
        "ana_std_sv": np.sqrt(var_fz_sv),
        "nz_ens_3s": nz_ens_3s,
    }
    return summary, plot_data


# ---------------------------------------------------------------------------
# 5. Cosmic-shear Cls vs CAMB + WL-modes vs sp_validation
# ---------------------------------------------------------------------------


def validate_wl_modes_and_camb(sp_modes, z_3s, nz_ens_3s):
    cosmo = theory.Cosmology(
        omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649,
        sigma_8=None, A_s=2.1e-9, w0=-1.0, m_nu=0.06,
    )
    # 5a. Compare cosmic_shear_cls against CAMB on 4 smooth tomographic bins
    z_camb = np.linspace(0.01, 2.5, 250)
    nz_camb = np.stack([
        np.exp(-0.5 * ((z_camb - mu) / sig) ** 2)
        for mu, sig in [(0.35, 0.10), (0.65, 0.13), (0.95, 0.16), (1.30, 0.20)]
    ])
    nz_camb /= np.trapezoid(nz_camb, z_camb, axis=-1)[:, None]
    ell_cmp = np.array([30, 50, 100, 200, 400, 700, 1000, 1500], dtype=int)

    pars = camb.set_params(
        H0=100.0 * cosmo.h,
        ombh2=cosmo.omega_b * cosmo.h**2,
        omch2=(cosmo.omega_m - cosmo.omega_b - cosmo.m_nu / 93.14 / cosmo.h**2) * cosmo.h**2,
        mnu=cosmo.m_nu,
        omk=0.0,
        ns=cosmo.n_s,
        As=cosmo.A_s,
        lmax=1500,
        Want_CMB=False,
    )
    pars.NonLinear = camb.model.NonLinear_both
    pars.NonLinearModel.set_params(halofit_version="mead2020")
    pars.SourceTerms.limber_windows = True
    pars.SourceWindows = [
        camb.sources.SplinedSourceWindow(z=z_camb, W=nz_camb[b], source_type="lensing")
        for b in range(4)
    ]
    res_camb = camb.get_results(pars)
    camb_dict = res_camb.get_source_cls_dict(lmax=1500, raw_cl=True)
    camb_cls = np.zeros((4, 4, len(ell_cmp)))
    for i in range(4):
        for j in range(4):
            key = f"W{i + 1}xW{j + 1}" if f"W{i + 1}xW{j + 1}" in camb_dict else f"W{j + 1}xW{i + 1}"
            camb_cls[i, j] = camb_dict[key][ell_cmp]

    # Compare both cloelib mead2020 and built-in Halofit
    pk_cloe = theory.make_cloelib_pk(z_max=2.6, nonlinear_model="mead2020", matter_type="total")
    cls_cloe = np.asarray(rz.cosmic_shear_cls(cosmo, z_camb, nz_camb, ell_cmp.astype(float), pk_fn=pk_cloe))
    cls_hf = np.asarray(rz.cosmic_shear_cls(cosmo, z_camb, nz_camb, ell_cmp.astype(float)))

    # Note: CAMB WxW is C_ell^{phi phi} * [l(l+1)]^2 / 4 = C_ell^{kappa kappa}; convert to shear EE by (l+2)(l-1)/(l(l+1))
    shear_conv = (ell_cmp + 2.0) * (ell_cmp - 1.0) / (ell_cmp * (ell_cmp + 1.0))
    camb_shear = camb_cls * shear_conv[None, None, :]
    rel_cloe = np.abs(cls_cloe - camb_shear) / np.abs(camb_shear)
    rel_hf = np.abs(cls_hf - camb_shear) / np.abs(camb_shear)

    # 5b. WL-modes on the 4-bin 3sDir ensemble: JAX exact JVP vs sp_validation finite differences
    ell_wl = np.geomspace(30.0, 1500.0, 20)
    nz_mean_3s = nz_ens_3s.mean(axis=0)
    cls_mean = rz.cosmic_shear_cls(cosmo, z_3s, nz_mean_3s, ell_wl, pk_fn=pk_cloe)
    cov_wl = rz.gaussian_shear_covariance(
        cls_mean, ell_wl, f_sky=0.12, n_gal_arcmin2=np.array([1.5, 1.5, 1.5, 1.5]), sigma_e=0.26
    )

    t0 = time.perf_counter()
    metric_jax = rz.cosmic_shear_metric(cosmo, z_3s, ell_wl, cov_wl, pk_fn=pk_cloe)
    modes_jax = rz.fit_nz_modes(z_3s, nz_ens_3s, metric_jax, threshold=0.01)
    t_jax = time.perf_counter() - t0

    # Wrap exact same precomputed theory in sp_validation.nz.modes.observable_metric (central FD)
    precomp = rz._precompute_shear_kernel(cosmo, z_3s, ell_wl, pk_fn=pk_cloe)
    ii, jj = np.triu_indices(4)

    def np_theory(nz):
        c = rz._cosmic_shear_from_precomp(jnp.asarray(nz, dtype=jnp.float64), *precomp[:7], 0.0, precomp[7])
        return np.asarray(c[ii, jj].reshape(-1))

    modes_sp_fine = sp_modes.fit(
        z_3s, nz_ens_3s, sp_modes.observable_metric(np_theory, np.asarray(cov_wl), step=1e-4), threshold=0.01
    )
    modes_sp_default = sp_modes.fit(
        z_3s, nz_ens_3s, sp_modes.observable_metric(np_theory, np.asarray(cov_wl), step=0.1), threshold=0.01
    )

    # Exact fisher_metric parity between narcissus and sp_validation
    rng = np.random.default_rng(505)
    d_dim = nz_ens_3s.shape[1] * nz_ens_3s.shape[2]
    r_mat = rng.normal(size=(12, d_dim))
    f_mat = r_mat.T @ r_mat
    modes_f_jax = rz.fit_nz_modes(z_3s, nz_ens_3s, rz.fisher_metric(f_mat), threshold=0.01)
    modes_f_sp = sp_modes.fit(z_3s, nz_ens_3s, sp_modes.fisher_metric(f_mat), threshold=0.01)

    eig_jax = np.asarray(modes_jax.eigenvalues)
    eig_sp_fine = modes_sp_fine.eigenvalues
    eig_sp_def = modes_sp_default.eigenvalues
    k_cmp = min(len(eig_jax), len(eig_sp_fine), 10)

    # Mode-shape cosine similarity for kept modes
    cos_sim = [
        float(
            abs(np.sum(np.asarray(modes_jax.decoder[k]) * modes_sp_fine.decoder[k]))
            / (np.linalg.norm(np.asarray(modes_jax.decoder[k])) * np.linalg.norm(modes_sp_fine.decoder[k]))
        )
        for k in range(min(modes_jax.n_modes, modes_sp_fine.n_modes))
    ]

    summary = {
        "camb_cloelib_median_rel_diff": float(np.median(rel_cloe)),
        "camb_cloelib_max_rel_diff": float(np.max(rel_cloe)),
        "camb_halofit_median_rel_diff": float(np.median(rel_hf)),
        "camb_halofit_max_rel_diff": float(np.max(rel_hf)),
        "fisher_metric_eig_max_rel_diff_vs_sp": float(
            np.max(np.abs(np.asarray(modes_f_jax.eigenvalues[:10]) - modes_f_sp.eigenvalues[:10])
                   / np.maximum(modes_f_sp.eigenvalues[:10], 1e-12))
        ),
        "wl_modes_n_kept_jax": int(modes_jax.n_modes),
        "wl_modes_n_kept_sp_fine": int(modes_sp_fine.n_modes),
        "wl_modes_total_chi2_jax": float(modes_jax.chi2_left[0]),
        "wl_modes_total_chi2_sp_fine": float(modes_sp_fine.chi2_left[0]),
        "wl_modes_total_chi2_sp_step01": float(modes_sp_default.chi2_left[0]),
        "wl_modes_top10_eig_max_rel_diff_vs_sp_fine": float(
            np.max(np.abs(eig_jax[:k_cmp] - eig_sp_fine[:k_cmp]) / np.maximum(eig_sp_fine[:k_cmp], 1e-12))
        ),
        "wl_modes_top10_eig_max_rel_diff_vs_sp_step01": float(
            np.max(np.abs(eig_jax[:k_cmp] - eig_sp_def[:k_cmp]) / np.maximum(eig_sp_def[:k_cmp], 1e-12))
        ),
        "wl_modes_decoder_min_abs_cosine": float(min(cos_sim)),
        "wl_modes_jax_fit_seconds": t_jax,
    }
    plot_data = {
        "chi2_left_jax": np.asarray(modes_jax.chi2_left),
        "chi2_left_sp_fine": modes_sp_fine.chi2_left,
        "chi2_left_sp_def": modes_sp_default.chi2_left,
        "n_kept": int(modes_jax.n_modes),
        "decoder": np.asarray(modes_jax.decoder),
        "z_3s": z_3s,
    }
    return summary, plot_data


# ---------------------------------------------------------------------------
# Figure generation
# ---------------------------------------------------------------------------


def make_validation_figure(mock_plot, wl_plot, zp_res):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))

    # Panel 1: 2-SOM recovery on the 4-bin mock (weighted vs unweighted)
    ax = axes[0, 0]
    z = mock_plot["z_mid"]
    for b in range(4):
        c = f"C{b}"
        ax.fill_between(z, 0, mock_plot["true_nz"][b], color=c, alpha=0.18)
        ax.plot(z, mock_plot["true_nz"][b], color=c, lw=1.6, label="Truth" if b == 0 else None)
        ax.plot(z, mock_plot["twosom_nz"][b], color=c, ls="--", lw=1.5, label="2-SOM (weighted)" if b == 0 else None)
        ax.plot(z, mock_plot["twosom_unw_nz"][b], color=c, ls=":", lw=1.3, label="2-SOM (unweighted)" if b == 0 else None)
    ax.set_xlim(0.0, 1.8)
    ax.set_xlabel("$z$")
    ax.set_ylabel("$n(z)$")
    ax.set_title("Two-SOM recovery on 4-bin mock")
    ax.legend(loc="upper right")

    # Panel 2: 3sDir sample-variance separation vs exact closed-form analytic std
    ax = axes[0, 1]
    z3 = mock_plot["z_mid_3s"]
    ax.plot(z3, mock_plot["ana_std_sv"], color="C0", lw=1.8, label=r"3sDir analytic ($\lambda_z > 1$)")
    ax.plot(z3, mock_plot["emp_std_sv"], "o", color="C0", ms=4.5, label="3sDir empirical (20k draws)")
    ax.plot(z3, mock_plot["ana_std_sh"], color="C1", lw=1.8, label=r"Shot noise analytic ($\lambda_z = 1$)")
    ax.plot(z3, mock_plot["emp_std_sh"], "s", color="C1", ms=4.0, label="Shot noise empirical")
    ax.set_yscale("log")
    ax.set_xlabel("$z$")
    ax.set_ylabel(r"$\sigma(f_z)$")
    ax.set_title("3sDir: shot noise vs sample variance")
    ax.legend(loc="upper right")

    # Panel 3: WL-modes discarded chi2 fraction
    ax = axes[1, 0]
    c_jax = wl_plot["chi2_left_jax"]
    c_sp = wl_plot["chi2_left_sp_fine"]
    c_def = wl_plot["chi2_left_sp_def"]
    k = np.arange(min(20, len(c_jax)))
    ax.semilogy(k, np.maximum(c_jax[k] / c_jax[0], 1e-12), "o-", color="C0", label="JAX exact JVP")
    ax.semilogy(k, np.maximum(c_sp[k] / c_sp[0], 1e-12), "--", color="C1", label=r"sp_validation FD ($h=10^{-4}$)")
    ax.semilogy(k, np.maximum(c_def[k] / c_def[0], 1e-12), ":", color="C2", label=r"sp_validation FD ($h=0.1$)")
    ax.axhline(0.01, color="0.4", ls="--", lw=0.9)
    ax.axvline(wl_plot["n_kept"], color="0.4", ls=":", lw=0.9)
    ax.set_xticks(np.arange(0, len(k), 2))
    ax.set_xlabel("Modes kept")
    ax.set_ylabel(r"Discarded $\Delta\chi^2 / \Delta\chi^2_{\mathrm{tot}}$")
    ax.set_title(f"WL-mode compression ({wl_plot['n_kept']} modes < 1%)")
    ax.legend(loc="upper right")

    # Panel 4: Differentiable zero-point derivatives (AD vs FD)
    ax = axes[1, 1]
    bands = np.arange(4)
    width = 0.24
    for idx, (label, nice) in enumerate([("euclidean", "Soft Euclidean"), ("asinh", "Soft asinh"), ("fuzzy_prob", "Gaussian fuzzyProb")]):
        ad = np.array(zp_res[label]["ad"])
        fd = np.array(zp_res[label]["fd"])
        x = bands + (idx - 1) * width
        ax.bar(x, ad, width=width, color=f"C{idx}", alpha=0.8, label=nice)
        ax.plot(x, fd, "ko", ms=3.5, label="Central FD" if idx == 0 else None)
    ax.axhline(0.0, color="0.4", lw=0.8)
    ax.set_xticks(bands)
    ax.set_xticklabels(["$g$", "$r$", "$i$", "$z$"])
    ax.set_ylabel(r"$\partial\langle z\rangle / \partial\delta_{\mathrm{ZP}}$ [mag$^{-1}$]")
    ax.set_title("Zero-point response: JAX autodiff vs FD")
    ax.legend(loc="best")

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / "redshift_validation.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def main():
    sp_cal = _load_module("sp_validation_nz_calibration", SP_NZ_DIR / "calibration.py")
    sp_modes = _load_module("sp_validation_nz_modes", SP_NZ_DIR / "modes.py")

    t0 = time.perf_counter()
    res_sp = validate_against_sp_validation(sp_cal)
    print("1. sp_validation:", json.dumps(res_sp, indent=2))

    res_sompz = validate_against_sompz_y6()
    print("2. sompz_y6:", json.dumps(res_sompz, indent=2))

    res_zp = validate_zeropoint_derivatives()
    print("3. zero-point derivatives:", json.dumps({k: v["max_rel_diff"] for k, v in res_zp.items()}, indent=2))

    res_mock, mock_plot = validate_lightcone_mock_and_3sdir()
    print("4. mock + 3sDir:", json.dumps(
        {k: v for k, v in res_mock.items() if not isinstance(v, list)}, indent=2
    ))

    res_wl, wl_plot = validate_wl_modes_and_camb(sp_modes, mock_plot["z_mid_3s"], mock_plot["nz_ens_3s"])
    print("5. WL-modes + CAMB:", json.dumps(res_wl, indent=2))

    make_validation_figure(mock_plot, wl_plot, res_zp)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "elapsed_seconds": time.perf_counter() - t0,
        "sp_validation": res_sp,
        "sompz_y6": res_sompz,
        "zeropoint_derivatives": res_zp,
        "lightcone_mock_and_3sdir": res_mock,
        "wl_modes_and_camb": res_wl,
    }
    out_json = RESULTS_DIR / "redshift_validation.json"
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {out_json} in {payload['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
