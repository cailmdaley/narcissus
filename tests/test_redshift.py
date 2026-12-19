"""Unit tests for `narcissus.redshift.calibration` (SOM, direct calibration, two-SOM, 3sDir, WL-modes)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology import theory
from narcissus.redshift import calibration as rz

pytestmark = pytest.mark.decision("redshift_calibration.photometric_nz_method")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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

    mean_fz = p_t @ p_z_t  # (n_z,)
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
# 1. SOM training & assignment
# ---------------------------------------------------------------------------


def test_euclidean_som_train_and_assign_parity():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(600, 5))
    x[:, 1] += 2.0 * x[:, 0]

    som = rz.train_som(x, (6, 6), metric="euclidean", epochs=25, key=jax.random.PRNGKey(0))
    assert som.code.shape == (36, 5)
    assert som.shape == (6, 6)

    cells_full, dsq_full = rz.assign_som(som, x, batch_size=None)
    cells_chunk, dsq_chunk = rz.assign_som(som, x, batch_size=73)
    np.testing.assert_array_equal(cells_full, cells_chunk)
    np.testing.assert_allclose(dsq_full, dsq_chunk, rtol=1e-13, atol=1e-13)

    # Check exact distances against brute force
    xs = (x - np.asarray(som.center)) / np.asarray(som.scale)
    d2_ref = np.sum((xs[:, None, :] - np.asarray(som.code)[None, :, :]) ** 2, axis=-1)
    np.testing.assert_array_equal(cells_full, np.argmin(d2_ref, axis=1))
    np.testing.assert_allclose(dsq_full, np.min(d2_ref, axis=1), rtol=1e-13, atol=1e-13)

    # Toroidal training runs cleanly and lowers quantization error
    som_init = rz.SOM(
        code=rz._init_som_code(jnp.asarray(xs), (6, 6), "pca", jax.random.PRNGKey(1), False, None),
        shape=(6, 6),
        center=som.center,
        scale=som.scale,
        metric="euclidean",
        wrap=True,
    )
    _, dsq0 = rz.assign_som(som_init, x)
    som_wrap = rz.train_som(x, (6, 6), metric="euclidean", epochs=25, wrap=True, key=jax.random.PRNGKey(1))
    _, dsq1 = rz.assign_som(som_wrap, x)
    assert float(jnp.mean(dsq1)) < float(jnp.mean(dsq0))


def test_euclidean_soft_assignment_and_gradients():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(120, 4))
    w = rng.uniform(0.5, 2.0, size=120)
    som = rz.train_som(x, (4, 4), epochs=15, key=jax.random.PRNGKey(2))

    probs = rz.assign_som(som, x, soft=True, temperature=0.5)
    np.testing.assert_allclose(probs.sum(axis=-1), 1.0, atol=1e-14)
    probs_chunk = rz.assign_som(som, x, soft=True, temperature=0.5, batch_size=29)
    np.testing.assert_allclose(probs, probs_chunk, rtol=1e-13, atol=1e-13)

    # Low temperature recovers hard BMUs
    cells_hard, _ = rz.assign_som(som, x)
    probs_cold = rz.assign_som(som, x, soft=True, temperature=1e-3)
    np.testing.assert_array_equal(np.argmax(probs_cold, axis=-1), cells_hard)

    # soft_cell_weights parity + gradient wrt zero-point shift
    scw = rz.soft_cell_weights(som, x, w, temperature=0.5, batch_size=31)
    np.testing.assert_allclose(scw, w @ np.asarray(probs), rtol=1e-13, atol=1e-13)

    x_j = jnp.asarray(x)
    w_j = jnp.asarray(w)
    cell_z = jnp.linspace(0.2, 1.4, som.n_cells)

    def mean_z_of_zp(dzp):
        cw = rz.soft_cell_weights(som, x_j + dzp[None, :], w_j, temperature=0.5, batch_size=31)
        return jnp.sum(cw * cell_z) / jnp.sum(cw)

    dzp0 = jnp.zeros(4)
    grad_ad = jax.grad(mean_z_of_zp)(dzp0)
    eps = 1e-6
    grad_fd = np.array([
        float((mean_z_of_zp(dzp0.at[k].set(eps)) - mean_z_of_zp(dzp0.at[k].set(-eps))) / (2 * eps))
        for k in range(4)
    ])
    np.testing.assert_allclose(grad_ad, grad_fd, rtol=1e-7, atol=1e-9)


def test_asinh_metric_and_fuzzy_prob_exact_and_differentiable():
    rng = np.random.default_rng(19)
    cells = np.exp(rng.uniform(0.0, 5.0, size=(25, 4)))
    fluxes = np.exp(rng.uniform(0.0, 5.0, size=(40, 4)))
    errors = 0.05 * fluxes + 0.5
    # Include negative flux (non-detection) and very high S/N (> 500)
    fluxes[0, 0] = -1.2
    fluxes[1, 2] = 5000.0
    errors[1, 2] = 1.0

    dsq = rz.asinh_distance_sq(cells, fluxes, errors, ln_scale_sigma=0.4, ln_scale_step=0.02, max_sigma=3.0)

    # Explicit NumPy reference following Sánchez+2020 Appendix A / NoiseSOM.AsinhMetric
    n_s = int(np.ceil(3.0 * 0.4 / 0.02))
    ln_s = np.linspace(-1.2, 1.2, n_s)
    s_grid = np.exp(ln_s)
    pen = (ln_s / 0.4) ** 2
    vf = fluxes / errors
    vn = cells[None, :, :] / errors[:, None, :]
    df = np.arcsinh(vf)
    w = np.minimum(np.exp(2.0 * np.minimum(vf - 4.0, 10.0)), 1000.0)
    h = np.hypot(1.0, vf)
    dsq_ref = np.full((len(fluxes), len(cells)), np.inf)
    for sk, pk in zip(s_grid, pen):
        vns = sk * vn
        dn = (np.arcsinh(vns) + w[:, None, :] * np.log(2.0 * vns)) / (1.0 + w[:, None, :])
        d = (dn - df[:, None, :]) * h[:, None, :]
        dsq_ref = np.minimum(dsq_ref, np.sum(d * d, axis=-1) + pk)

    np.testing.assert_allclose(dsq, dsq_ref, rtol=1e-13, atol=1e-12)

    # fuzzy_prob exact check
    fp_raw = rz.fuzzy_prob(cells, fluxes, errors, normalize=False)
    iv = 1.0 / (errors**2)
    snn = np.einsum("ck,ck,ik->ic", cells, cells, iv)
    snt = np.einsum("ck,ik,ik->ic", cells, fluxes, iv)
    stt = np.einsum("ik,ik,ik->i", fluxes, fluxes, iv)
    chisq = stt[:, None, None] - 2.0 * s_grid[None, None, :] * snt[:, :, None] + (s_grid**2)[None, None, :] * snn[:, :, None] + pen[None, None, :]
    chisq -= chisq.min(axis=(1, 2), keepdims=True)
    fp_ref = np.sum(np.exp(-0.5 * chisq), axis=-1)
    np.testing.assert_allclose(fp_raw, fp_ref, rtol=1e-12, atol=1e-13)

    # Batch asinh training keeps code strictly positive even with negative fluxes
    som = rz.train_som(fluxes, (4, 4), metric="asinh", errors=errors, epochs=10, key=jax.random.PRNGKey(3))
    assert np.all(np.asarray(som.code) > 0)
    assert np.all(np.isfinite(np.asarray(som.code)))

    # Gradients of soft asinh and fuzzy_prob wrt flux scale (zero-point shift) are finite & match FD
    f_j = jnp.asarray(fluxes)
    e_j = jnp.asarray(errors)
    z_cell = jnp.linspace(0.3, 1.5, som.n_cells)

    for use_fp in (False, True):
        def loss(dmag):
            factor = 10.0 ** (-0.4 * dmag)
            cw = rz.soft_cell_weights(
                som, f_j * factor[None, :], errors=e_j, temperature=2.0,
                use_fuzzy_prob=use_fp, batch_size=13,
            )
            return jnp.sum(cw * z_cell) / jnp.sum(cw)

        dm0 = jnp.zeros(4)
        g_ad = jax.grad(loss)(dm0)
        assert np.all(np.isfinite(g_ad))
        eps = 1e-6
        g_fd = np.array([
            float((loss(dm0.at[k].set(eps)) - loss(dm0.at[k].set(-eps))) / (2 * eps))
            for k in range(4)
        ])
        np.testing.assert_allclose(g_ad, g_fd, rtol=1e-6, atol=1e-8)


# ---------------------------------------------------------------------------
# 2. Direct calibration (KiDS / UNIONS)
# ---------------------------------------------------------------------------


def test_deposit_conserves_moments_and_direct_calibrate():
    rng = np.random.default_rng(23)
    z = rng.uniform(0.05, 1.95, size=500)
    w = rng.uniform(0.1, 3.0, size=500)

    for grid in (np.linspace(0.0, 2.0, 41), np.sort(np.r_[0.0, rng.uniform(0.01, 1.99, 30), 2.0])):
        h = rz.deposit_nz(z, w, grid)
        mass = float(jnp.trapezoid(h, grid))
        mean = float(jnp.trapezoid(h * grid, grid)) / mass
        np.testing.assert_allclose(mass, w.sum(), rtol=1e-13)
        np.testing.assert_allclose(mean, (z @ w) / w.sum(), rtol=1e-13)

    # Synthetic 1-SOM direct calibration with one corrupted outlier group rejected by gold QC
    n_groups = 12
    n_bins = 2
    z_grid = np.linspace(0.0, 2.0, 101)

    true_group_z = np.linspace(0.2, 1.4, n_groups)
    src_g = rng.integers(0, n_groups, size=6000)
    src_b = (src_g >= 6).astype(np.int32)
    src_w = rng.uniform(0.5, 2.0, size=6000)
    src_pz = np.clip(true_group_z[src_g] + rng.normal(0, 0.04, size=6000), 0.02, 1.98)

    cal_g = rng.integers(0, n_groups, size=1200)
    cal_b = (cal_g >= 6).astype(np.int32)
    cal_z = np.clip(true_group_z[cal_g] + rng.normal(0, 0.03, size=1200), 0.02, 1.98)
    cal_pz = np.clip(cal_z + rng.normal(0, 0.04, size=1200), 0.02, 1.98)
    # Corrupt group 11's spec-z by +0.8 so gold selection drops it
    cal_z[cal_g == 11] = np.clip(cal_z[cal_g == 11] + 0.8, 0.02, 1.98)

    res = rz.direct_calibrate(
        src_g, src_b, src_w, cal_z, cal_g, n_bins, n_groups, z_grid,
        source_photoz=src_pz, cal_bins=cal_b, cal_photoz=cal_pz, floor=0.4, nmad_factor=5.0,
    )
    assert not bool(res.gold[1, 11])
    assert bool(np.all(res.gold[0, :6]))
    assert bool(np.all(res.gold[1, 6:11]))
    np.testing.assert_allclose(jnp.trapezoid(res.nz, z_grid, axis=-1), 1.0, rtol=1e-12)

    # True mean redshift of surviving gold sources recovered within sampling error
    for k in range(n_bins):
        kept = (src_b == k) & np.asarray(res.gold[k])[src_g]
        true_mean = float(np.average(true_group_z[src_g[kept]], weights=src_w[kept]))
        assert abs(float(res.mean_z[k]) - true_mean) < 0.015


# ---------------------------------------------------------------------------
# 3. Two-SOM & 3sDir
# ---------------------------------------------------------------------------


def test_twosom_known_cell_nz_recovery():
    rng = np.random.default_rng(31)
    n_deep, n_wide, n_bins = 16, 8, 2
    z_edges = np.linspace(0.0, 2.0, 41)
    z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])

    # Known true p(z | c) for each deep cell (Gaussian peaks)
    mu_c = np.linspace(0.25, 1.55, n_deep)
    sig_c = 0.08
    # Known transfer p(c_hat | c): each deep cell scatters to nearby wide cells
    logits = -0.5 * ((np.arange(n_wide)[None, :] * 2.0 + 0.5 - np.arange(n_deep)[:, None]) / 1.8) ** 2
    p_chat_given_c = np.exp(logits)
    p_chat_given_c /= p_chat_given_c.sum(axis=1, keepdims=True)
    # Non-uniform deep abundance and non-uniform selection/shear weight per wide cell
    p_c = np.linspace(1.0, 2.0, n_deep)
    p_c /= p_c.sum()
    wide_cell_to_bin = (np.arange(n_wide) >= 4).astype(np.int32)

    # Generate large paired (Balrog) sample with non-uniform weights
    n_pair = 40_000
    pair_c = rng.choice(n_deep, size=n_pair, p=p_c)
    u = rng.uniform(size=n_pair)
    cdf = np.cumsum(p_chat_given_c[pair_c], axis=1)
    pair_chat = (u[:, None] > cdf).sum(axis=1)
    # Weight depends on deep cell (like shear response * weight / n_inj)
    w_deep_factor = np.linspace(0.5, 2.5, n_deep)
    pair_w = w_deep_factor[pair_c] * rng.uniform(0.8, 1.2, size=n_pair)

    # Generate wide sample from the same joint distribution
    n_wide_obj = 40_000
    w_true_c = rng.choice(n_deep, size=n_wide_obj, p=p_c)
    u2 = rng.uniform(size=n_wide_obj)
    w_chat = (u2[:, None] > np.cumsum(p_chat_given_c[w_true_c], axis=1)).sum(axis=1)
    w_bins = wide_cell_to_bin[w_chat]
    w_weights = w_deep_factor[w_true_c] * rng.uniform(0.8, 1.2, size=n_wide_obj)
    w_true_z = np.clip(rng.normal(mu_c[w_true_c], sig_c), 0.001, 1.999)

    # Deep redshift sample
    n_cal = 12_000
    cal_c = rng.choice(n_deep, size=n_cal, p=p_c)
    cal_z = np.clip(rng.normal(mu_c[cal_c], sig_c), 0.001, 1.999)

    res = rz.twosom_calibrate(
        w_chat, w_bins, pair_c, pair_chat, cal_c, cal_z, n_deep, n_wide, n_bins,
        wide_weights=w_weights, pair_weights=pair_w, z_edges=z_edges,
    )
    assert res.nz.shape == (n_bins, len(z_mid))
    dz = np.diff(z_edges)
    np.testing.assert_allclose(np.sum(np.asarray(res.nz) * dz[None, :], axis=-1), 1.0, rtol=1e-12)

    for b in range(n_bins):
        in_b = w_bins == b
        true_mean = float(np.average(w_true_z[in_b], weights=w_weights[in_b]))
        est_mean = float(np.sum(np.asarray(res.nz[b]) * z_mid * dz))
        assert abs(est_mean - true_mean) < 0.015


def test_3sdir_matches_exact_analytic_moments():
    rng = np.random.default_rng(43)
    n_deep, n_z, n_super = 18, 12, 3
    # Build counts with overlapping superphenotypes AND some zero entries
    centers = np.linspace(1.0, n_z - 2.0, n_deep)
    z_idx = np.arange(n_z, dtype=float)
    probs = np.exp(-0.5 * ((z_idx[None, :] - centers[:, None]) / 1.8) ** 2)
    probs[probs < 0.05] = 0.0
    counts_cz = rng.poisson(25.0 * probs).astype(np.float64)
    counts_cz[0, :] = 0.0  # empty phenotype cell
    sup = rz.build_superphenotypes(counts_cz, np.linspace(0.1, 1.2, n_z), n_super)

    # Case A: lambda_z = 1 (pure shot noise)
    lam_ones = np.ones(n_z)
    n_draws = 30_000
    f_cz_shot = rz.sample_3sdir(counts_cz, sup, lam_ones, jax.random.PRNGKey(10), n_draws=n_draws)
    assert np.all(np.isfinite(f_cz_shot))
    np.testing.assert_allclose(f_cz_shot.sum(axis=(1, 2)), 1.0, atol=1e-12)
    np.testing.assert_array_equal(f_cz_shot[:, 0, :], 0.0)

    mean_fz_a, var_fz_a, mean_fcz_a, var_fcz_a = _analytic_3sdir_moments(counts_cz, sup, lam_ones)
    emp_fz_a = np.asarray(f_cz_shot.sum(axis=1))
    np.testing.assert_allclose(emp_fz_a.mean(axis=0), mean_fz_a, atol=2e-3, rtol=2e-2)
    np.testing.assert_allclose(emp_fz_a.var(axis=0, ddof=1), var_fz_a, rtol=0.06, atol=1e-7)

    # Case B: lambda_z > 1 (sample variance dominates over shot noise)
    lam_sv = np.linspace(15.0, 4.0, n_z)
    f_cz_sv = rz.sample_3sdir(counts_cz, sup, lam_sv, jax.random.PRNGKey(11), n_draws=n_draws)
    mean_fz_b, var_fz_b, mean_fcz_b, var_fcz_b = _analytic_3sdir_moments(counts_cz, sup, lam_sv)
    emp_fz_b = np.asarray(f_cz_sv.sum(axis=1))
    emp_fcz_b = np.asarray(f_cz_sv)

    np.testing.assert_allclose(emp_fz_b.mean(axis=0), mean_fz_b, atol=3e-3, rtol=3e-2)
    np.testing.assert_allclose(emp_fz_b.var(axis=0, ddof=1), var_fz_b, rtol=0.06, atol=1e-7)
    mask_pos = counts_cz > 5
    np.testing.assert_allclose(emp_fcz_b.var(axis=0, ddof=1)[mask_pos], var_fcz_b[mask_pos], rtol=0.08, atol=1e-8)

    # Verify separation: Var(f_z) increases strongly with lambda_z, while conditional f_{c|z} stays pure shot noise
    assert np.all(emp_fz_b.var(axis=0) > 3.0 * emp_fz_a.var(axis=0))
    f_c_given_z_shot = np.asarray(f_cz_shot) / np.where(emp_fz_a[:, None, :] > 0, emp_fz_a[:, None, :], 1.0)
    f_c_given_z_sv = emp_fcz_b / np.where(emp_fz_b[:, None, :] > 0, emp_fz_b[:, None, :], 1.0)
    np.testing.assert_allclose(
        f_c_given_z_sv.var(axis=0, ddof=1)[mask_pos],
        f_c_given_z_shot.var(axis=0, ddof=1)[mask_pos],
        rtol=0.06,
        atol=1e-6,
    )

    # Streamed sample_3sdir_nz matches twosom_nz_from_fcz and keeps unit integral
    p_cb = rng.uniform(0.0, 1.0, size=(2, n_deep))
    p_cb /= p_cb.sum(axis=1, keepdims=True)
    z_edges = np.linspace(0.0, 1.2, n_z + 1)
    nz_stream = rz.sample_3sdir_nz(
        counts_cz, sup, lam_sv, p_cb, jax.random.PRNGKey(12),
        n_draws=250, z_edges=z_edges, batch_size=80,
    )
    assert nz_stream.shape == (250, 2, n_z)
    dz = np.diff(z_edges)
    np.testing.assert_allclose(np.sum(np.asarray(nz_stream) * dz[None, None, :], axis=-1), 1.0, rtol=1e-12)


def test_sample_variance_lambda_from_theory():
    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
    z_edges = np.linspace(0.2, 1.0, 5)
    counts_z = np.full(4, 2000.0)
    lam_small, sv_small = rz.sample_variance_lambda(cosmo, z_edges, area_deg2=1.0, counts_z=counts_z, lmax=600)
    lam_large, sv_large = rz.sample_variance_lambda(cosmo, z_edges, area_deg2=4.0, counts_z=counts_z, lmax=600)
    assert np.all(sv_small > 0)
    assert np.all(lam_small > 1.0)
    assert np.all(sv_small > sv_large)  # smaller patch has larger sample variance
    assert float(sv_small[0]) > float(sv_small[-1])  # SV decreases with redshift


# ---------------------------------------------------------------------------
# 4. WL-modes & cosmic-shear observable metric
# ---------------------------------------------------------------------------


def test_wl_modes_linear_exact_and_cosmic_shear():
    rng = np.random.default_rng(53)
    z = np.linspace(0.02, 2.0, 60)
    n_bin = 3
    means = np.array([0.4, 0.8, 1.2])
    sigmas = np.array([0.12, 0.16, 0.20])

    # Generate 150 correlated n(z) realisations (shift + width + smooth bumps)
    n_real = 150
    reals = np.empty((n_real, n_bin, len(z)))
    for r in range(n_real):
        dz_shift = rng.normal(0, 0.015, size=n_bin) + rng.normal(0, 0.01)
        ds_scale = 1.0 + rng.normal(0, 0.04, size=n_bin)
        for b in range(n_bin):
            nz = np.exp(-0.5 * ((z - means[b] - dz_shift[b]) / (sigmas[b] * ds_scale[b])) ** 2)
            nz /= np.trapezoid(nz, z)
            reals[r, b] = nz

    # Exact parity between observable_metric (JAX jvp) and fisher_metric on a linear observable
    d_dim = n_bin * len(z)
    m_mat = rng.normal(size=(20, d_dim))
    cov_lin = np.eye(20) * 0.25
    fisher_lin = m_mat.T @ np.linalg.solve(cov_lin, m_mat)

    def linear_theory(nz):
        return jnp.asarray(m_mat) @ nz.reshape(-1)

    modes_f = rz.fit_nz_modes(z, reals, rz.fisher_metric(fisher_lin), threshold=0.01)
    modes_j = rz.fit_nz_modes(z, reals, rz.observable_metric(linear_theory, cov_lin), threshold=0.01)
    np.testing.assert_allclose(modes_j.eigenvalues, modes_f.eigenvalues, rtol=1e-11, atol=1e-12)
    assert modes_j.n_modes == modes_f.n_modes

    # Encoded amplitudes have unit covariance under the ensemble
    u = np.asarray(modes_j.encode(reals))
    np.testing.assert_allclose(np.cov(u, rowvar=False), np.eye(modes_j.n_modes), atol=1e-10)
    # Round-trip encode(decode(u)) == u
    u_test = rng.normal(size=(5, modes_j.n_modes))
    np.testing.assert_allclose(modes_j.encode(modes_j.decode(u_test)), u_test, atol=1e-11)

    # Cosmic-shear observable + metric using narcissus.cosmology.theory
    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
    ell = np.geomspace(30.0, 1500.0, 16)
    nz_mean = reals.mean(axis=0)
    cls = rz.cosmic_shear_cls(cosmo, z, nz_mean, ell)
    assert cls.shape == (n_bin, n_bin, len(ell))
    np.testing.assert_allclose(cls, jnp.swapaxes(cls, 0, 1), rtol=1e-13)
    assert np.all(cls > 0)

    # Scale invariance in nz
    cls_scaled = rz.cosmic_shear_cls(cosmo, z, 3.7 * nz_mean, ell)
    np.testing.assert_allclose(cls_scaled, cls, rtol=1e-13)

    # Exact JAX JVP vs central finite differences
    direction = jnp.asarray(reals[0] - nz_mean)
    _, jvp_ad = jax.jvp(lambda n: rz.cosmic_shear_cls(cosmo, z, n, ell), (jnp.asarray(nz_mean),), (direction,))
    eps = 1e-5
    jvp_fd = (
        rz.cosmic_shear_cls(cosmo, z, nz_mean + eps * direction, ell)
        - rz.cosmic_shear_cls(cosmo, z, nz_mean - eps * direction, ell)
    ) / (2.0 * eps)
    np.testing.assert_allclose(jvp_ad, jvp_fd, rtol=1e-6, atol=1e-16)

    # Full WL-modes compression with cosmic_shear_metric
    cov_shear = rz.gaussian_shear_covariance(cls, ell, f_sky=0.1, n_gal_arcmin2=np.array([2.0, 2.0, 2.0]))
    metric_shear = rz.cosmic_shear_metric(cosmo, z, ell, cov_shear)
    modes_wl = rz.fit_nz_modes(z, reals, metric_shear, threshold=0.01)
    assert 1 <= modes_wl.n_modes <= 6
    assert float(modes_wl.chi2_left[modes_wl.n_modes] / modes_wl.chi2_left[0]) < 0.01
    # NLA IA shifts the signal
    cls_ia = rz.cosmic_shear_cls(cosmo, z, nz_mean, ell, a_ia=1.0)
    assert float(cls_ia[0, 0, 5]) != float(cls[0, 0, 5])
