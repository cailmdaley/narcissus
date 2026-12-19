"""Property, invariant, and exact float64 JVP/VJP/FD gradient tests for ``narcissus.redshift.frostz``."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import narcissus
from narcissus.redshift import frostz

pytestmark = pytest.mark.decision("redshift_calibration.photometric_nz_method")

jax.config.update("jax_enable_x64", True)


def _synthetic_problem(
    seed: int = 0,
    *,
    n_obj: int = 12,
    n_templates: int = 18,
    n_bands: int = 5,
    n_groups: int = 3,
    n_z: int = 35,
):
    """Build a small realistic synthetic frostz grid, params, and photometry in float64."""
    rng = np.random.default_rng(seed)
    wave_um = np.geomspace(0.095, 1.18, 96)
    zg = np.expm1(np.linspace(np.log1p(0.01), np.log1p(2.2), n_z))

    # Smooth power-law + 4000A break templates spanning blue to red
    slopes = np.linspace(-1.5, 2.5, n_templates)
    break_strength = np.linspace(0.05, 0.9, n_templates)
    t0 = np.zeros((n_templates, len(wave_um)), dtype=np.float64)
    for k in range(n_templates):
        cont = (wave_um / 0.5) ** slopes[k]
        step = 1.0 + break_strength[k] * (1.0 / (1.0 + np.exp(-(wave_um - 0.40) / 0.015)))
        t0[k] = cont * step

    # Broad Gaussian-like filters spanning 0.35..0.95 um
    centers = np.linspace(0.36, 0.92, n_bands)
    filters = []
    for c in centers:
        lam = np.linspace(c - 0.12, c + 0.12, 80)
        trans = np.exp(-0.5 * ((lam - c) / 0.045) ** 2)
        filters.append((lam, trans))

    grid = frostz.build_grid(
        wave_um,
        t0,
        filters,
        zg=zg,
        n_groups=n_groups,
        lmin_um=0.0912,
        lmax_um=1.2,
        knot_step=0.15,
        dtype=jnp.float64,
    )

    params = frostz.FrostzParams(
        a=jnp.asarray(rng.normal(0.0, 0.05, (grid.n_templates, grid.n_knots))),
        a0=jnp.asarray(rng.normal(0.0, 0.05, (grid.n_knots,))),
        g=jnp.asarray(rng.normal(0.0, 0.04, (grid.n_bands,))),
        ln_alpha=jnp.asarray(rng.normal(0.0, 0.08, (grid.n_bands,))),
        ln_sig=jnp.asarray(np.log(0.03) + rng.normal(0.0, 0.1, (grid.n_bands,))),
        ln_w=jnp.asarray(rng.normal(0.0, 0.25, (grid.n_templates,))),
        pc=jnp.asarray(rng.normal(0.0, 0.2, (n_groups,))),
        pd=jnp.asarray(rng.normal(0.0, 0.1, (n_groups,))),
        p_al=jnp.asarray(np.log(2.0) + rng.normal(0.0, 0.1, (n_groups,))),
        p_z0=jnp.asarray(0.5 + rng.normal(0.0, 0.1, (n_groups,))),
        p_zk=jnp.asarray(0.1 + rng.normal(0.0, 0.03, (n_groups,))),
        p_db=jnp.asarray(rng.normal(0.0, 0.1, (n_groups,))),
    )

    # Synthesize photometry from true templates + noise
    phi = np.asarray(frostz.template_fluxes(grid, params))
    z_idx = rng.integers(3, n_z - 3, size=n_obj)
    k_idx = rng.integers(0, n_templates, size=n_obj)
    amp = np.exp(rng.uniform(-1.0, 2.5, size=n_obj))
    true_flux = amp[:, None] * phi[z_idx, k_idx, :]
    err = np.maximum(0.06 * true_flux, 1e-3)
    flux = np.maximum(true_flux + rng.normal(0.0, 0.35 * err), 0.2 * err)
    ok = np.ones((n_obj, n_bands), dtype=bool)
    ok[0, 0] = False
    ok[1, -1] = False
    ref_mag = frostz.reference_magnitude(flux, ok, band_priority=(2, 1, 3, 0))
    z_true = jnp.asarray(zg[z_idx], dtype=jnp.float64)
    return (
        grid,
        params,
        jnp.asarray(flux, dtype=jnp.float64),
        jnp.asarray(err, dtype=jnp.float64),
        jnp.asarray(ok, dtype=bool),
        ref_mag,
        z_true,
        z_idx,
        k_idx,
    )


def _tree_dot(a, b) -> float:
    return float(
        sum(
            jnp.sum(x * y)
            for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b), strict=True)
        )
    )


def _scale_tangent(rng: np.random.Generator, a: jax.Array) -> jax.Array:
    """Draw a unit-L2-normalized random direction scaled to the RMS of ``a``."""
    arr = np.asarray(a, dtype=np.float64)
    v = rng.standard_normal(arr.shape)
    norm = float(np.linalg.norm(v))
    if norm > 0.0:
        v = v / norm
    mag = max(float(np.linalg.norm(arr)) / max(math.sqrt(arr.size), 1.0), 1e-2)
    return jnp.asarray(v * mag, dtype=jnp.float64)


def _check_jvp_vjp_fd(
    fn, x, rng: np.random.Generator, *, step: float = 1e-6, rtol_fd: float = 1e-6, atol_fd: float = 1e-7
):
    """Verify JVP/VJP adjoint transpose identity and central finite-difference parity."""
    dx = jax.tree_util.tree_map(lambda a: _scale_tangent(rng, a), x)
    y, jvp_out = jax.jvp(fn, (x,), (dx,))
    _, vjp_fn = jax.vjp(fn, x)
    dy = jax.tree_util.tree_map(lambda a: jnp.asarray(rng.standard_normal(a.shape)), y)
    (vjp_out,) = vjp_fn(dy)

    lhs = _tree_dot(jvp_out, dy)
    rhs = _tree_dot(dx, vjp_out)
    assert np.isfinite(lhs) and np.isfinite(rhs)
    np.testing.assert_allclose(lhs, rhs, rtol=1e-11, atol=1e-13)

    x_plus = jax.tree_util.tree_map(lambda a, da: a + step * da, x, dx)
    x_minus = jax.tree_util.tree_map(lambda a, da: a - step * da, x, dx)
    fd_out = jax.tree_util.tree_map(lambda yp, ym: (yp - ym) / (2.0 * step), fn(x_plus), fn(x_minus))
    fd_dot = _tree_dot(fd_out, dy)
    np.testing.assert_allclose(lhs, fd_dot, rtol=rtol_fd, atol=atol_fd)


def test_lazy_export():
    assert narcissus.redshift.frostz is frostz


@pytest.mark.parametrize("prior", ["flat", "learnt"])
@pytest.mark.parametrize("use_vol", [False, True])
def test_posterior_normalization_and_scale_invariance(prior, use_vol):
    grid, params, flux, err, ok, ref_mag, *_ = _synthetic_problem(seed=11)
    vol = frostz.GeometricVolumePrior(z_cap=0.15, gamma=2.0) if use_vol else None
    tw = jnp.exp(grid.lntw)

    ln_pz = frostz.log_posterior_z(grid, params, flux, err, ok, ref_mag, prior=prior, volume_prior=vol)
    pz = jnp.exp(ln_pz)
    np.testing.assert_allclose(np.asarray(jnp.sum(pz * tw[None, :], axis=1)), 1.0, rtol=1e-12, atol=1e-13)

    # Global positive rescaling of (flux, err) leaves likelihood and posterior invariant (for fixed ref_mag)
    scale = 7.35
    ln_pz_scaled = frostz.log_posterior_z(
        grid, params, scale * flux, scale * err, ok, ref_mag, prior=prior, volume_prior=vol
    )
    np.testing.assert_allclose(np.asarray(ln_pz_scaled), np.asarray(ln_pz), rtol=1e-12, atol=1e-12)


def test_zeropoint_flux_duality():
    """Scaling (f_b, e_b) by exp(dg_b) while shifting g_b -> g_b + dg_b leaves P(z|f) identical."""
    grid, params, flux, err, ok, ref_mag, *_ = _synthetic_problem(seed=23)
    dg = jnp.asarray([0.12, -0.08, 0.05, -0.15, 0.09], dtype=jnp.float64)
    mult = jnp.exp(dg)[None, :]
    params_shifted = frostz.FrostzParams(
        a=params.a,
        a0=params.a0,
        g=params.g + dg,
        ln_alpha=params.ln_alpha,
        ln_sig=params.ln_sig,
        ln_w=params.ln_w,
        pc=params.pc,
        pd=params.pd,
        p_al=params.p_al,
        p_z0=params.p_z0,
        p_zk=params.p_zk,
        p_db=params.p_db,
    )
    ln_pz_base = frostz.log_posterior_z(grid, params, flux, err, ok, prior="flat")
    ln_pz_dual = frostz.log_posterior_z(grid, params_shifted, flux * mult, err * mult, ok, prior="flat")
    np.testing.assert_allclose(np.asarray(ln_pz_dual), np.asarray(ln_pz_base), rtol=1e-12, atol=1e-12)


def test_masked_band_invariance_and_zero_grad():
    """NaN/inf/garbage in masked bands change neither posterior nor gradients (including params)."""
    grid, params, flux, err, ok, ref_mag, *_ = _synthetic_problem(seed=31)
    flux_corrupt = flux.at[0, 0].set(jnp.nan).at[1, -1].set(jnp.inf)
    err_corrupt = err.at[0, 0].set(jnp.inf).at[1, -1].set(jnp.nan)

    ln_base = frostz.log_posterior_z(grid, params, flux, err, ok, ref_mag, prior="learnt")
    ln_corrupt = frostz.log_posterior_z(grid, params, flux_corrupt, err_corrupt, ok, ref_mag, prior="learnt")
    np.testing.assert_allclose(np.asarray(ln_corrupt), np.asarray(ln_base), rtol=1e-13, atol=1e-13)

    grad_f, grad_e, grad_p = jax.grad(
        lambda f, e, p: jnp.sum(frostz.log_posterior_z(grid, p, f, e, ok, ref_mag, prior="learnt")),
        argnums=(0, 1, 2),
    )(flux_corrupt, err_corrupt, params)
    assert np.all(np.isfinite(np.asarray(grad_f)))
    assert np.all(np.isfinite(np.asarray(grad_e)))
    for leaf in jax.tree_util.tree_leaves(grad_p):
        assert np.all(np.isfinite(np.asarray(leaf)))
    assert float(grad_f[0, 0]) == 0.0 and float(grad_f[1, -1]) == 0.0
    assert float(grad_e[0, 0]) == 0.0 and float(grad_e[1, -1]) == 0.0


def test_edge_cases_z_zero_all_masked_and_single_band():
    """z=0 grid node, all-masked objects, and single-band objects remain finite with finite grads."""
    grid, params, flux, err, ok, ref_mag, *_ = _synthetic_problem(seed=37, n_obj=4)
    # Set zg[0] = 0.0
    zg0 = grid.zg.at[0].set(0.0)
    grid0 = frostz.FrostzGrid(
        zg=zg0,
        lntw=jnp.log(frostz.trap_weights(zg0)),
        ln_t0=grid.ln_t0,
        H=grid.H,
        R=grid.R,
        grp=grid.grp,
        n_groups=grid.n_groups,
        m0=grid.m0,
    )
    ok_edge = ok.at[0, :].set(False).at[1, :].set(False).at[1, 2].set(True)

    ln_pz = frostz.log_posterior_z(grid0, params, flux, err, ok_edge, ref_mag, prior="learnt")
    assert np.all(np.isfinite(np.asarray(ln_pz)))
    grad_p = jax.grad(
        lambda p: jnp.sum(frostz.log_posterior_z(grid0, p, flux, err, ok_edge, ref_mag, prior="learnt"))
    )(params)
    for leaf in jax.tree_util.tree_leaves(grad_p):
        assert np.all(np.isfinite(np.asarray(leaf)))


def test_geometric_volume_prior_properties():
    """Geometric volume prior suppresses z < z_cap and preserves ratios for z >= z_cap."""
    grid, params, flux, err, ok, *_ = _synthetic_problem(seed=41)
    z_cap = 0.20
    vol = frostz.GeometricVolumePrior(z_cap=z_cap, gamma=2.0)

    ln_flat = frostz.log_posterior_z(grid, params, flux, err, ok, prior="flat")
    ln_vol = frostz.log_posterior_z(grid, params, flux, err, ok, prior="flat", volume_prior=vol)

    above = np.asarray(grid.zg) >= z_cap
    below = np.asarray(grid.zg) < z_cap
    assert np.any(above) and np.any(below)

    # Above z_cap, difference ln_vol - ln_flat is a per-object constant (normalization shift only)
    diff_above = np.asarray(ln_vol - ln_flat)[:, above]
    np.testing.assert_allclose(
        diff_above - diff_above[:, :1], 0.0, atol=1e-12
    )

    # Below z_cap, total probability mass strictly decreases
    tw = np.asarray(jnp.exp(grid.lntw))
    mass_flat_low = (np.exp(np.asarray(ln_flat)) * tw[None, :])[:, below].sum(axis=1)
    mass_vol_low = (np.exp(np.asarray(ln_vol)) * tw[None, :])[:, below].sum(axis=1)
    assert np.all(mass_vol_low <= mass_flat_low + 1e-14)
    assert np.any(mass_vol_low < mass_flat_low)


def test_noiseless_template_recovery():
    """Noiseless fluxes from template k* at z* recover z_ml and k_best accurately."""
    grid, params, _, _, _, _, _, z_idx, k_idx = _synthetic_problem(seed=53, n_obj=8)
    phi = frostz.template_fluxes(grid, params)
    flux = 3.5 * phi[z_idx, k_idx, :]
    err = 0.01 * flux
    ok = jnp.ones_like(flux, dtype=bool)
    params_tiny_floor = frostz.FrostzParams(
        a=params.a,
        a0=params.a0,
        g=params.g,
        ln_alpha=jnp.zeros_like(params.ln_alpha),
        ln_sig=jnp.full_like(params.ln_sig, np.log(1e-3)),
        ln_w=jnp.zeros_like(params.ln_w),
        pc=params.pc,
        pd=params.pd,
        p_al=params.p_al,
        p_z0=params.p_z0,
        p_zk=params.p_zk,
        p_db=params.p_db,
    )
    ln_pz, aux = frostz.log_posterior_z(
        grid, params_tiny_floor, flux, err, ok, prior="flat", return_aux=True
    )
    sm = frostz.posterior_summaries(ln_pz, grid.zg)
    zg = np.asarray(grid.zg)
    np.testing.assert_allclose(np.asarray(sm["z_ml"]), zg[z_idx], atol=1e-12)
    np.testing.assert_array_equal(np.asarray(aux["k_best"]), k_idx)


@pytest.mark.parametrize("prior", ["flat", "learnt"])
def test_exact_gradients_wrt_params_and_photometry(prior):
    """Exact float64 JVP/VJP transpose & FD parity wrt zero-points, fluxes, template & prior params."""
    rng = np.random.default_rng(101 if prior == "flat" else 102)
    grid, params, flux, err, ok, ref_mag, z_true, *_ = _synthetic_problem(seed=71)
    vol = frostz.GeometricVolumePrior(z_cap=0.15, gamma=2.0)

    # 1. Gradients of posterior_z wrt all FrostzParams + fluxes
    def post_fn(inputs):
        p, f = inputs
        return frostz.posterior_z(grid, p, f, err, ok, ref_mag, prior=prior, volume_prior=vol)

    _check_jvp_vjp_fd(post_fn, (params, flux), rng)

    # 2. Gradients of training_loss + prior_penalty wrt all FrostzParams
    def loss_fn(p):
        loss, _ = frostz.training_loss(
            grid, p, flux, err, ok, z_true, ref_mag, prior=prior, volume_prior=vol
        )
        return loss + frostz.prior_penalty(p, n_train=float(flux.shape[0]))

    _check_jvp_vjp_fd(loss_fn, params, rng)


def test_exact_jacrev_photometry_to_tomographic_nz():
    """End-to-end jax.jacrev from band zero-points g and fluxes -> P(z) -> stacked tomographic n(z)."""
    rng = np.random.default_rng(202)
    grid, params, flux, err, ok, ref_mag, *_ = _synthetic_problem(seed=83, n_obj=16)
    tw = jnp.exp(grid.lntw)
    edges = jnp.asarray([0.1, 0.45, 0.85, 1.5], dtype=jnp.float64)
    vol = frostz.GeometricVolumePrior(z_cap=0.12, gamma=2.0)

    def nz_from_zp_and_flux(inputs):
        g, f = inputs
        p = frostz.FrostzParams(
            a=params.a,
            a0=params.a0,
            g=g,
            ln_alpha=params.ln_alpha,
            ln_sig=params.ln_sig,
            ln_w=params.ln_w,
            pc=params.pc,
            pd=params.pd,
            p_al=params.p_al,
            p_z0=params.p_z0,
            p_zk=params.p_zk,
            p_db=params.p_db,
        )
        ln_pz = frostz.log_posterior_z(grid, p, f, err, ok, ref_mag, prior="learnt", volume_prior=vol)
        pz = jnp.exp(ln_pz)
        sm = frostz.posterior_summaries(ln_pz, grid.zg, tw)
        nz_bins, _ = frostz.tomographic_nz(pz, tw, sm["zmean"], edges, temperature=0.04)
        return nz_bins

    # Verify full Jacobian via jax.jacrev is finite and non-trivial
    jac_g, jac_f = jax.jacrev(nz_from_zp_and_flux)((params.g, flux))
    assert jac_g.shape == (3, grid.n_z, grid.n_bands)
    assert jac_f.shape == (3, grid.n_z, flux.shape[0], grid.n_bands)
    assert np.all(np.isfinite(np.asarray(jac_g)))
    assert np.all(np.isfinite(np.asarray(jac_f)))
    assert float(jnp.linalg.norm(jac_g)) > 1e-4

    # Verify exact JVP/VJP/FD parity through the whole chain
    _check_jvp_vjp_fd(nz_from_zp_and_flux, (params.g, flux), rng)

    # Verify each tomographic n_b(z) integrates to 1
    nz_bins = nz_from_zp_and_flux((params.g, flux))
    np.testing.assert_allclose(
        np.asarray(jnp.sum(nz_bins * tw[None, :], axis=1)), 1.0, rtol=1e-12, atol=1e-12
    )


def test_tomographic_weights_integrate_the_posterior_between_grid_points():
    from scipy.stats import norm

    zg = np.linspace(0.0, 2.0, 401)
    mean, sigma = np.array([0.4, 0.71, 1.1]), np.array([0.05, 0.1, 0.2])
    pz = norm.pdf(zg, mean[:, None], sigma[:, None])
    edges = np.array([0.1013, 0.5027, 0.7041, 1.2999])  # off the grid, whose step is 0.005
    weights = np.asarray(frostz.tomographic_weights(pz, zg, edges))
    expected = np.diff(norm.cdf(edges, mean[:, None], sigma[:, None]), axis=1)
    np.testing.assert_allclose(weights, expected, atol=3e-4)

    # exact for a density that is linear between coarse grid points
    coarse, triangle = np.array([0.0, 1.0, 2.0]), np.array([[0.0, 1.0, 0.0]])
    np.testing.assert_allclose(frostz.tomographic_weights(triangle, coarse, [0.0, 0.5, 1.5, 2.0]), [[0.125, 0.75, 0.125]], atol=1e-14)

    # the derivative with respect to an edge is the density there
    slope = jax.jacfwd(lambda e: frostz.tomographic_weights(pz, zg, jnp.array([0.1013, e])))(0.5027)[:, 0]
    np.testing.assert_allclose(slope, norm.pdf(0.5027, mean, sigma), rtol=1e-2)


def test_shot_noise_matrix_is_the_covariance_of_weighted_poisson_counts():
    """Variance of weighted overdensities of Poisson samples in cells of the sky, N_ab / cell area."""
    rng = np.random.default_rng(3)
    n_cells, n_gal = 20000, 400000
    u = rng.uniform(size=n_gal)
    weights = np.stack([u, 1.0 - u, (u > 0.5).astype(float)], axis=1)
    cell = rng.integers(0, n_cells, n_gal)
    delta = np.stack([np.bincount(cell, w, n_cells) for w in weights.T]) / (weights.sum(axis=0)[:, None] / n_cells) - 1.0
    area = 0.3
    noise = np.asarray(frostz.shot_noise_matrix(weights, area))
    np.testing.assert_allclose(np.cov(delta) * area / n_cells, noise, atol=4 * np.sqrt(2 / n_cells) * noise.max())
    assert noise[0, 1] > 0.2 * noise[0, 0]
    hard = np.asarray(frostz.shot_noise_matrix(np.eye(2)[(u > 0.3).astype(int)], area))
    np.testing.assert_allclose(hard, np.diag(area / np.bincount((u > 0.3).astype(int))), rtol=1e-12)


def test_params_npz_roundtrip_and_batch_invariance(tmp_path):
    """params.npz roundtrip and batch_size invariance in evaluate_catalog."""
    grid, params, flux, err, ok, ref_mag, z_true, *_ = _synthetic_problem(seed=97, n_obj=11)
    p_path = tmp_path / "params.npz"
    params.to_npz(p_path)
    loaded = frostz.FrostzParams.from_npz(p_path, dtype=jnp.float64)
    for a, b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(loaded), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    res_full = frostz.evaluate_catalog(
        grid, params, flux, err, ok, ref_mag, prior="learnt", batch_size=32, z_true=np.asarray(z_true), return_pz=True
    )
    res_small = frostz.evaluate_catalog(
        grid, params, flux, err, ok, ref_mag, prior="learnt", batch_size=4, z_true=np.asarray(z_true), return_pz=True
    )
    for k in ("z50", "zmean", "z16", "z84", "z_ml", "odds", "pit", "chi2_min", "pz"):
        np.testing.assert_allclose(res_small[k], res_full[k], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(res_small["k_best"], res_full["k_best"])
