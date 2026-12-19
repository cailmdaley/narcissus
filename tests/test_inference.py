"""Tests for `narcissus.inference`: transforms, samplers (NUTS, MCLMC, Nautilus), and NPE."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import kstest

from narcissus.inference import sample, transforms, unconstrain

pytestmark = pytest.mark.decision("end_to_end_studies.inference_sampler")

jax.config.update("jax_enable_x64", True)


def _correlated_gaussian_5d():
    """Return (mu, cov, inv_cov, log_z_true, log_density) for a 5D correlated Gaussian."""
    rng = np.random.default_rng(0)
    d = 5
    mu = jnp.array([1.0, -0.5, 2.0, 0.3, -1.2])
    a = rng.normal(size=(d, d))
    cov = jnp.asarray(a @ a.T + np.eye(d))
    inv_cov = jnp.linalg.inv(cov)
    log_z_true = float(0.5 * d * jnp.log(2.0 * jnp.pi) + 0.5 * jnp.linalg.slogdet(cov)[1])

    def log_density(x):
        r = x - mu
        return -0.5 * (r @ inv_cov @ r)

    return mu, cov, inv_cov, log_z_true, log_density


def test_transforms_roundtrip_and_jacobian():
    lo = jnp.array([-2.0, 0.1, 10.0, -5.0])
    hi = jnp.array([3.0, 0.9, 25.0, 5.0])
    u = jnp.array([-12.0, -0.7, 0.0, 8.5])

    x = transforms.to_box(u, lo, hi)
    assert bool(jnp.all((x > lo) & (x < hi)))
    np.testing.assert_allclose(transforms.from_box(x, lo, hi), u, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(transforms.to_box(transforms.from_box(x, lo, hi), lo, hi), x, rtol=1e-12, atol=1e-12)

    # Log-Jacobian determinant matches jax.jacfwd
    _, ld_ref = jnp.linalg.slogdet(jax.jacfwd(transforms.to_box)(u, lo, hi))
    np.testing.assert_allclose(transforms.log_det_to_box(u, lo, hi), ld_ref, rtol=1e-12, atol=1e-12)

    # Scalar inputs
    u_s = jnp.array(1.3)
    x_s = transforms.to_box(u_s, 0.2, 0.8)
    np.testing.assert_allclose(transforms.from_box(x_s, 0.2, 0.8), u_s, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        transforms.log_det_to_box(u_s, 0.2, 0.8),
        jnp.log(jnp.abs(jax.grad(transforms.to_box)(u_s, 0.2, 0.8))),
        rtol=1e-12,
        atol=1e-12,
    )

    # unconstrain on a dict with mixed scalar, array, bounded, and unbounded leaves
    example = {
        "omega_m": jnp.array(0.315),
        "b": jnp.array([1.4, 2.0]),
        "latent": jnp.array([0.5, -1.2, 0.3]),
    }
    bounds = {
        "omega_m": (0.15, 0.55),
        "b": (0.5, 3.5),
    }

    def log_p(params):
        return (
            -0.5 * ((params["omega_m"] - 0.3) / 0.05) ** 2
            - 0.5 * jnp.sum((params["b"] - 1.5) ** 2)
            - 0.5 * jnp.sum(params["latent"] ** 2)
        )

    log_p_u, to_params, to_u = unconstrain(log_p, bounds, example)
    u0 = to_u(example)
    assert u0.shape == (6,)
    recovered = to_params(u0)
    for k in example:
        np.testing.assert_allclose(recovered[k], example[k], rtol=1e-12, atol=1e-12)

    # Batched to_params preserves leading (chain, draw) axes
    u_batch = jnp.broadcast_to(u0, (2, 4, 6))
    rec_batch = to_params(u_batch)
    assert rec_batch["omega_m"].shape == (2, 4)
    assert rec_batch["b"].shape == (2, 4, 2)
    assert rec_batch["latent"].shape == (2, 4, 3)

    # Log-Jacobian of unconstrain matches jax.jacfwd
    u_test = jnp.array([-3.0, 2.5, -0.4, 1.1, -0.8, 0.2])
    flat_map = lambda v: jax.flatten_util.ravel_pytree(to_params(v))[0]
    _, ld_uncon = jnp.linalg.slogdet(jax.jacfwd(flat_map)(u_test))
    np.testing.assert_allclose(log_p_u(u_test) - log_p(to_params(u_test)), ld_uncon, rtol=1e-12, atol=1e-12)

    # Gradients stay finite even deep in the tails (no hard prior walls)
    u_extreme = jnp.array([-15.0, 15.0, -15.0, 0.0, 0.0, 0.0])
    grad_extreme = jax.grad(log_p_u)(u_extreme)
    assert bool(jnp.all(jnp.isfinite(grad_extreme)))


@pytest.mark.parametrize("method", ["nuts", "mclmc", "nautilus"])
def test_sample_5d_correlated_gaussian(method):
    pytest.importorskip("blackjax")
    if method == "nautilus":
        pytest.importorskip("nautilus")
    mu, cov, _, log_z_true, log_density = _correlated_gaussian_5d()
    init = jnp.zeros(5)
    key = jax.random.key(42)

    if method == "nuts":
        samples, diag = sample(
            log_density,
            init,
            key,
            method="nuts",
            num_warmup=400,
            num_samples=1000,
            num_chains=4,
            is_mass_matrix_diagonal=False,
        )
        assert samples.shape == (4, 1000, 5)
        assert float(jnp.max(diag["rhat"])) < 1.03
        assert float(jnp.min(diag["ess"])) > 500
        assert diag["divergences"] == 0
    elif method == "mclmc":
        samples, diag = sample(
            log_density,
            init,
            key,
            method="mclmc",
            num_warmup=1500,
            num_samples=4000,
            num_chains=4,
        )
        assert samples.shape == (4, 4000, 5)
        assert float(jnp.max(diag["rhat"])) < 1.05
        assert float(jnp.min(diag["ess"])) > 200
    else:
        samples, diag = sample(
            log_density,
            init,
            key,
            method="nautilus",
            num_samples=2000,
            num_chains=2,
            n_live=400,
            n_eff=4000,
        )
        assert samples.shape == (2, 2000, 5)
        assert abs(diag["log_z"] - log_z_true) < 0.15
        assert diag["ess"] > 2000

    flat = np.asarray(samples).reshape(-1, 5)
    mean_est = flat.mean(axis=0)
    cov_est = np.cov(flat, rowvar=False)
    std_true = np.sqrt(np.diag(np.asarray(cov)))

    # Mean within 0.12 sigma of truth; covariance within Monte Carlo error
    assert float(np.max(np.abs(mean_est - np.asarray(mu)) / std_true)) < 0.12
    assert float(np.max(np.abs(cov_est - np.asarray(cov)))) < 0.45


def test_sample_dict_position_recipe_interface():
    """Verify sample() works on recipe-style log_density(theta, latents, data, cond) with dict positions."""
    pytest.importorskip("blackjax")
    pytest.importorskip("nautilus")
    data = jnp.array([1.2, -0.4, 0.8])
    cond = {"sigma_obs": 0.5, "sigma_prior": 2.0}

    def recipe_log_density(theta, latents, data_arg, cond_arg):
        # Conjugate hierarchical normal: theta["mu"] ~ N(0, sigma_prior^2),
        # latents["z"] ~ N(0, I), data ~ N(theta["mu"] + 0.5 * latents["z"], sigma_obs^2)
        lp_theta = -0.5 * (theta["mu"] / cond_arg["sigma_prior"]) ** 2
        lp_z = -0.5 * jnp.sum(latents["z"] ** 2)
        pred = theta["mu"] + 0.5 * latents["z"]
        lp_data = -0.5 * jnp.sum(((data_arg - pred) / cond_arg["sigma_obs"]) ** 2)
        return lp_theta + lp_z + lp_data

    # Exact marginal posterior for mu: data_i | mu ~ N(mu, sigma_obs^2 + 0.25)
    eff_var = cond["sigma_obs"] ** 2 + 0.25
    post_var_mu = 1.0 / (1.0 / cond["sigma_prior"] ** 2 + len(data) / eff_var)
    post_mean_mu = post_var_mu * float(jnp.sum(data)) / eff_var

    log_density = lambda pos: recipe_log_density(pos["theta"], pos["latents"], data, cond)
    init = {"theta": {"mu": jnp.array(0.0)}, "latents": {"z": jnp.zeros(3)}}

    for method, kw in [
        ("nuts", dict(num_warmup=300, num_samples=600, num_chains=2, is_mass_matrix_diagonal=False)),
        ("mclmc", dict(num_warmup=1000, num_samples=2000, num_chains=2)),
        ("nautilus", dict(num_samples=1000, num_chains=2, n_live=300, n_eff=2000)),
    ]:
        samples, diag = sample(log_density, init, jax.random.key(7), method=method, **kw)
        assert set(samples.keys()) == {"theta", "latents"}
        assert samples["theta"]["mu"].shape == (kw["num_chains"], kw["num_samples"])
        assert samples["latents"]["z"].shape == (kw["num_chains"], kw["num_samples"], 3)
        mu_draws = np.asarray(samples["theta"]["mu"]).ravel()
        assert abs(mu_draws.mean() - post_mean_mu) < 0.08
        assert abs(mu_draws.std() - np.sqrt(post_var_mu)) < 0.08
        assert set(diag["rhat"].keys()) == {"theta", "latents"}


def test_mclmc_10000d_standard_normal():
    pytest.importorskip("blackjax")
    d = 10_000
    log_density = lambda x: -0.5 * jnp.sum(x * x)
    init = jax.random.normal(jax.random.key(0), (d,))

    samples, diag = sample(
        log_density,
        init,
        jax.random.key(1),
        method="mclmc",
        num_warmup=800,
        num_samples=1000,
        num_chains=2,
    )
    assert samples.shape == (2, 1000, d)
    var_est = np.asarray(jnp.var(samples, axis=(0, 1)))
    assert abs(float(var_est.mean()) - 1.0) < 0.04
    assert float(var_est.std()) < 0.10
    assert float(jnp.median(diag["rhat"])) < 1.02
    assert float(jnp.median(diag["ess"])) > 400


def test_npe_linear_gaussian_posterior_and_coverage():
    pytest.importorskip("flowjax")
    pytest.importorskip("optax")
    from narcissus.inference import coverage, fit_posterior

    k = jax.random.key(123)
    k_a, k_tr_th, k_tr_n, k_te_th, k_te_n, k_fit, k_cov, k_samp = jax.random.split(k, 8)
    p, m = 3, 5
    sigma_n = 0.5
    A = jax.random.normal(k_a, (m, p)) * 0.8

    n_train, n_test = 6000, 500
    theta_train = jax.random.normal(k_tr_th, (n_train, p))
    d_train = theta_train @ A.T + sigma_n * jax.random.normal(k_tr_n, (n_train, m))
    theta_test = jax.random.normal(k_te_th, (n_test, p))
    d_test = theta_test @ A.T + sigma_n * jax.random.normal(k_te_n, (n_test, m))

    post = fit_posterior(
        theta_train,
        d_train,
        k_fit,
        flow_layers=4,
        nn_width=32,
        nn_depth=1,
        learning_rate=1e-3,
        max_epochs=80,
        max_patience=10,
        batch_size=256,
    )

    # Analytic Gaussian posterior p(theta | d)
    post_prec = jnp.eye(p) + (A.T @ A) / (sigma_n**2)
    post_cov = jnp.linalg.inv(post_prec)
    post_means = (d_test @ A) @ post_cov.T / (sigma_n**2)
    _, logdet_cov = jnp.linalg.slogdet(post_cov)

    # Check sample mean & covariance against analytic posterior on a test point
    draws = post.sample(k_samp, d_test[0], sample_shape=(4000,))
    assert draws.shape == (4000, p)
    np.testing.assert_allclose(draws.mean(axis=0), post_means[0], atol=0.12)
    np.testing.assert_allclose(jnp.cov(draws.T), post_cov, atol=0.08)

    # Check log_prob against exact analytic posterior density on held-out pairs
    lp_flow = jax.vmap(post.log_prob)(theta_test, d_test)
    diff = theta_test - post_means
    lp_true = -0.5 * (
        p * jnp.log(2.0 * jnp.pi)
        + logdet_cov
        + jnp.einsum("ni,ij,nj->n", diff, post_prec, diff)
    )
    kl = float(jnp.mean(lp_true - lp_flow))
    assert abs(kl) < 0.08
    assert float(jnp.median(jnp.abs(lp_flow - lp_true))) < 0.20

    # Coverage and SBC rank calibration on held-out simulations
    cov_res = coverage(post, theta_test, d_test, k_cov, num_samples=256, num_levels=51)
    assert cov_res["ranks"].shape == (n_test, p)
    assert cov_res["hpd_levels"].shape == (n_test,)
    assert cov_res["nominal"].shape == (51,)
    assert cov_res["empirical"].shape == (51,)

    ranks = np.asarray(cov_res["ranks"])
    for j in range(p):
        ks = kstest(ranks[:, j], "uniform")
        assert ks.pvalue > 0.01, f"Marginal rank {j} failed uniformity: KS p={ks.pvalue:.4f}"

    nom = np.asarray(cov_res["nominal"])
    emp = np.asarray(cov_res["empirical"])
    assert float(np.max(np.abs(emp - nom))) < 0.08


def test_unconstrain_and_sample_validate_bounds_and_kwargs():
    """`unconstrain` rejects half-bounded/inverted bounds; `sample` rejects bad NUTS kwargs and non-finite Nautilus bounds."""
    lp = lambda p: -0.5 * jnp.sum(p["x"] ** 2)
    ex = {"x": jnp.array(0.5)}
    with pytest.raises(ValueError, match="Half-bounded"):
        unconstrain(lp, {"x": (0.0, jnp.inf)}, ex)
    with pytest.raises(ValueError, match="Half-bounded"):
        unconstrain(lp, {"x": (-jnp.inf, 1.0)}, ex)
    with pytest.raises(ValueError, match="low < high"):
        unconstrain(lp, {"x": (1.0, 0.5)}, ex)
    with pytest.raises(ValueError, match="low < high"):
        unconstrain(lp, {"x": (0.5, 0.5)}, ex)
    with pytest.raises(ValueError, match="example"):
        unconstrain(lp, {"x": (-jnp.inf, jnp.inf)})

    with pytest.raises(TypeError, match="Unexpected keyword argument"):
        sample(lambda x: -0.5 * jnp.sum(x**2), jnp.zeros(2), jax.random.key(0), method="nuts", bad_kwarg=1)

    with pytest.raises(ValueError, match="finite"):
        sample(
            lambda p: -0.5 * (p["a"] ** 2 + p["b"] ** 2),
            {"a": jnp.array(0.5), "b": jnp.array(0.5)},
            jax.random.key(0),
            method="nautilus",
            bounds={"a": (0.0, 1.0)},
        )
